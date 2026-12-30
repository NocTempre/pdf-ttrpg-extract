"""How a book's text is put to a model: planned, priced, sent, collected (D172).

Every task takes the same four steps, whatever it asks:

    plan      the requests, what the book's outline leaves unread taken out
    ask       those with a stored answer set apart (D165); the rest is what is paid for
    send      the requests written, the rest sent, and the batch's record beside them
    collect   the answers stored beside the requests, and the record closed

The command that sends a batch and the service that puts money aside for it
make the same `Asked`, so a batch is priced by the requests it sends. Whether
the answers can then be used is `runs.py`'s to say.

What differs between tasks is in `TASKS`: the module that owns the request,
and the words for it. Nothing here prints; `Refused` holds what a command says.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import carry, outline, paths, runs, store, tagger
from .calibration import Calibration
from .models import Block, PageRequest, RawTagResult


class Refused(ValueError):
    """Why nothing was sent, or nothing stored."""


@dataclass(frozen=True)
class Task:
    """One kind of question about a book. Its module owns the request: `spec`,
    `build_requests`, `verify_all`, and where it has its own way of leaving
    blocks out, `leave_out`."""

    name: str
    module: str
    noun: str
    what: str = ""
    unit: str = "page(s)"
    whole: bool = False  # it reads every block, also those the outline leaves unread

    @property
    def folder(self) -> str:
        """The folder of a book its runs lie in."""
        return "tags" if self.name == "tag" else self.name

    def home(self, root: Path, book: str, version: str, run: str) -> Path:
        """The folder of one run. The entry tagger keeps one of each prompt version."""
        if self.name == "tag":
            return paths.tags_dir(root, book, version)
        return getattr(paths, f"{self.name}_dir")(root, book, version, run)

    def kind(self, root: Path, cal: Calibration | None) -> Any:
        """The module, bound to what it reads beside the extraction. Without
        `cal` it can only read answers."""
        module = importlib.import_module(f".{self.module}", __package__)
        if self.whole:
            return module.bound(root)
        if self.name == "reread" and cal is not None:
            from . import compact

            made, why = compact.stored(root, cal)
            if made is None:
                raise Refused(f"REFUSED: {cal.book.book}: {why}; nothing was sent")
            return module.bound(made)
        return module


SECTIONS = "run(s) of sections"
TASKS = {
    t.name: t
    for t in (
        Task("outline", "outline", "outline", unit="request(s)"),
        Task("tag", "prompt", "tag"),
        Task("parts", "modelparts", "rule-parts", "rule parts"),
        Task("ties", "modelties", "tie", "ties"),
        Task("fixes", "modelfixes", "corrections", "the LLM corrections", whole=True),
        Task("depicts", "modeldepicts", "picture", "what the pictures show", "picture(s)", whole=True),
        Task("sort", "sorting", "sorting", "kinds"),
        Task("audience", "audience", "audience", "audiences", SECTIONS),
        Task("compact", "compact", "compaction", "the terse lines of each section", SECTIONS),
        Task("reread", "reread", "second reading", "what the terse lines lose", SECTIONS),
    )
}


# --------------------------------------------------------------------------
# What would be asked
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """The requests of a task for a book, before any is set apart or sent."""

    task: Task
    spec: tagger.PromptSpec
    max_tokens: int
    requests: tuple[PageRequest, ...]
    outline: str | None = None  # the outline run it goes by
    no_outline: str = ""  # why it goes by none, of a task that should
    unread: Mapping[str, Sequence[Block]] = field(default_factory=dict)  # reason -> the blocks taken out
    record: Mapping[str, Any] = field(default_factory=dict)  # what else its batch's record says


def plan(
    root: Path, cal: Calibration, name: str, *, kind: Any = None, pages: Iterable[int] | None = None, only: Iterable[str] | None = None,
    read_all: bool = False, outline_run: str | None = None, contents: Sequence[int] = (), skipped: Sequence[int] = (),
) -> Plan:
    """The requests of a task, for the whole book unless told otherwise.
    `kind` stands in for the task's own module, for a task asked with a list
    of the person's choosing. `contents` and `skipped` are the outline's."""
    task, book = TASKS[name], cal.book.book
    if name == "tag":  # its requests are written by a command of their own
        requests = store.read_jsonl(paths.tags_dir(root, book, tagger.TAG_SPEC.version) / "requests.jsonl", PageRequest)
        return Plan(task, tagger.TAG_SPEC, tagger.DEFAULT_MAX_TOKENS, requests)
    if name == "outline":
        request = outline.build_request(cal, contents, skipped)
        said = {"contents_pages": list(contents), "skipped_pages": list(skipped)}
        return Plan(task, outline.spec(), outline.DEFAULT_MAX_TOKENS, (request,), record=said)
    kind = kind or task.kind(root, cal)
    requests = tuple(kind.build_requests(cal, pages, only))
    why, note, by_reason = None, "", {}
    if not (read_all or task.whole):
        why, note = outline.left_unread(root, cal, outline_run)
        if why is not None:
            from . import modelparts

            for block in (b for r in requests for b in r.blocks if b.id in why):
                by_reason.setdefault(why[block.id], []).append(block)
            requests = tuple(getattr(kind, "leave_out", modelparts.leave_out)(requests, why))
    run = note if why is not None else None
    unread = dict(sorted(by_reason.items()))
    said = {"outline": run, "left_unread": {reason: len(blocks) for reason, blocks in unread.items()}, **getattr(kind, "batch_extra", {})}
    return Plan(task, kind.spec(), kind.DEFAULT_MAX_TOKENS, requests, run, "" if run else note, unread, said)


@dataclass(frozen=True)
class Asked:
    """A plan, put to one model: what earlier answers give, and what is left to pay for."""

    plan: Plan
    model: str
    connection: str
    effort: str | None
    held: tuple[RawTagResult, ...]
    left: tuple[PageRequest, ...]

    @property
    def size(self) -> dict[str, int]:
        """What would be sent, in the numbers a price is made from."""
        return tagger.estimate(self.left, self.plan.spec)


def ask(root: Path, cal: Calibration, made: Plan, model: str | None, connection: str = "", effort: str | None = None) -> Asked:
    """`made`, with the requests set apart that a stored answer of an earlier extraction fits (`carry.answers`)."""
    held = carry.answers(root, cal, made.task.name, made.task.folder, made.spec, made.requests, model=model, connection=connection, effort=effort) if model else ()
    return Asked(made, model or "", connection, effort, tuple(held), carry.left(made.requests, held))


# --------------------------------------------------------------------------
# A batch: sent, and collected
# --------------------------------------------------------------------------


def put_by_stale(root: Path, cal: Calibration, task: Task, home: Path) -> bool:
    """Move a run answered on another extraction to the runs set aside, before
    this extraction's is written in its place: its answers were paid for, and
    those to the same questions are used again (D165). Whether one was."""
    run = runs.held_to(cal, home)
    if run.why != runs.OTHER_EXTRACTION:
        return False
    runs.put_by(root, cal.book.book, task.name, home, paths.book_dir(root, cal.book.book))
    return True


def send(cal: Calibration, asked: Asked, worker: Any, home: Path, max_tokens: int, force: bool = False) -> str:
    """Write the requests, send what is left of them, and write the batch's
    record. The batch's id. A run with nothing to send is collected at once,
    like one that is asked in turns."""
    made, batch_file = asked.plan, home / "batch.json"
    if batch_file.exists() and not force:
        raise Refused(f"a batch is already submitted for {made.task.name} with this model and prompt version; collect it, or pass --force to submit again")
    store.write_jsonl(home / "requests.jsonl", made.requests)
    (home / carry.CARRIED).unlink(missing_ok=True)
    if asked.held:
        store.write_jsonl(home / carry.CARRIED, asked.held)
    if asked.left or not asked.held:
        ident = worker.submit(asked.left)
    else:
        (home / "answers.jsonl").unlink(missing_ok=True)
        ident = f"turns-carried-{store.jsonl_digest(asked.held)[:12]}"
    store.write_json(batch_file, {
        "batch_id": ident,
        "model": asked.model,
        **({"connection": asked.connection} if asked.connection else {}),
        "effort": asked.effort,
        "max_tokens": max_tokens,
        "requests": len(made.requests),
        "requests_sha": store.jsonl_digest(made.requests),
        "extraction": cal.book.extraction_id,
        **made.record,
        **({"carried": len(asked.held)} if asked.held else {}),
    })
    return ident


@dataclass(frozen=True)
class Collected:
    """How far a batch is, and once it has ended, its answers in request order and the tokens it used."""

    status: str
    requests: tuple[PageRequest, ...]
    raws: tuple[RawTagResult, ...] | None = None  # None while it is out
    usage: Mapping[str, int] | None = None
    progress: str = ""  # `status` without the batch's name
    waits: str = ""  # why a model that answers at once gives no more now


def out(home: Path, task: Task, extraction: str | None = None) -> tuple[dict, tuple[PageRequest, ...]]:
    """(the record of the batch in `home`, its requests), for the answers to
    be put beside. Refused when they would answer other requests, or another
    `extraction` when one is given."""
    if not (home / "batch.json").exists():
        raise Refused(f"no submitted {task.noun} batch to collect for this model")
    batch: dict = store.read_json(home / "batch.json")  # type: ignore[assignment]
    requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
    # A record of the entry tagger's from before it named its requests says nothing; `runs.look` will not use its answers.
    named = batch.get("requests_sha")
    if named != store.jsonl_digest(requests) and not (named is None and task.name == "tag"):
        raise Refused(f"REFUSED: the requests file changed after the batch was submitted; nothing was stored. Submit these requests with {task.name} --force.")
    if extraction is not None and batch.get("extraction") != extraction:
        raise Refused(f"REFUSED: the {task.noun} batch was made from another extraction of this book; nothing was stored")
    return batch, requests


def collect(home: Path, batch: Mapping[str, Any], requests: tuple[PageRequest, ...], worker: Any, minutes: float) -> Collected:
    """Ask how far the batch of `out` is, and store its answers when it has
    ended. A model that answers at once is asked for `minutes` first (D127)."""
    held = carry.held(home)
    left, ident = carry.left(requests, held), batch["batch_id"]
    said, usage = "", {"input_tokens": 0, "output_tokens": 0}
    raws = held
    if left or not held:
        away = ""
        if hasattr(worker, "work"):
            away = worker.work(left, minutes * 60)
            status = worker.progress(left)
        else:
            status = worker.status(ident)
        said = f"batch {ident}: {status}" + (f"; it waits: {away}" if away and not status.ended else "")
        if not status.ended:
            return Collected(said, requests, progress=str(status), waits=away)
        # Passing the requests gives request order and an error row for any page the batch never answered.
        raws = carry.merged(requests, held, worker.collect(ident, left))
        usage = getattr(worker, "last_usage", None)
    store.write_jsonl(home / "raw.jsonl", raws)
    named = batch.get("requests_sha")
    # What the batch spent is kept with the batch, not only said.
    store.write_json(home / "batch.json", {**batch, **({"collected_sha": named} if named else {}), **({"usage": usage} if usage else {})})
    return Collected(said, requests, tuple(raws), usage)
