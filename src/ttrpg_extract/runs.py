"""Every answer a model was paid for, kept until a person deletes it (D129).

A run is one folder: its record (`batch.json`), what was asked
(`requests.jsonl`) and what came back (`raw.jsonl`, or `answers.jsonl` while a
model that answers at once is not through). The runs in a book's own folder
are in use: the document and the tags are made from them. A run that gives way
to another is set aside, moved to

    _service/runs/<book>/<task>/<stamp>/

and can be put back in use from there. Nothing here deletes a run but `drop`.

This module alone says whether a run's answers can be used, and why not
(`Run.why`, D171): they are there, they were made from the book's present
extraction, and they were collected for the requests beside them. Where
several can be used the newest is (`in_use`).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from . import paths, store
from .models import Block, PageRequest, RawTagResult

if TYPE_CHECKING:
    from .calibration import Calibration

NOTE = "place.json"
"""Beside a stored run: where it lay in its book's folder, and when it was answered."""

Kept = Sequence[tuple[str, str]]
"""(task, the folder of a book its runs lie in)."""


NOT_COLLECTED = "not collected"
NO_RECORD = "nothing stored says which requests its answers were collected for"
OTHER_EXTRACTION = "made from another extraction"
OTHER_REQUESTS = "the responses were not collected for the requests on disk"


# --------------------------------------------------------------------------
# Whether a run can be used
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """A run as it is stored. `why` is '' when its answers can be used; only then are they to be read."""

    name: str  # "<prompt version>/<run>"; of the entry tagger's batch, the version alone
    home: Path
    why: str
    batch: Mapping

    @property
    def model(self) -> str:
        return str(self.batch.get("model", ""))

    @cached_property
    def requests(self) -> tuple[PageRequest, ...]:
        return store.read_jsonl(self.home / "requests.jsonl", PageRequest)

    @cached_property
    def raws(self) -> tuple[RawTagResult, ...]:
        return store.read_jsonl(self.home / "raw.jsonl", RawTagResult)


def blocks_differ(blocks: Mapping[str, Block], requests: Sequence[PageRequest]) -> int:
    """Blocks of `requests` that are not the extraction's block of the same
    id: what says a run was made from another extraction when it names none."""
    return sum(blocks.get(b.id) != b for r in requests for b in (*r.blocks, *r.context_before, *r.context_after))


def _collected_for(sha: str, home: Path) -> bool:
    """Whether answers collected for the requests of digest `sha` are to those on disk. Answers
    are matched to requests by id alone, so any others would pair with
    questions the model was never asked."""
    asked = home / "requests.jsonl"
    # The digest is of the file as it was written; one written before a request gained a field reads otherwise.
    return sha == hashlib.sha256(asked.read_bytes()).hexdigest() or sha == store.jsonl_digest(store.read_jsonl(asked, PageRequest))


def look(home: Path, name: str = "", extraction: str | None = None, blocks: Callable[[], Mapping[str, Block]] | None = None) -> Run:
    """The run in a folder, held to this extraction, or to none when it is
    None. `blocks` gives the extraction's, for a run that names no
    extraction, as the entry tagger's first ones do not."""
    held = home / "batch.json"
    batch: Mapping = store.read_json(held) if held.exists() else {}  # type: ignore[assignment]
    if not (home / "raw.jsonl").exists():
        return Run(name or home.name, home, NOT_COLLECTED, batch)
    if not batch or not (home / "requests.jsonl").exists():
        return Run(name or home.name, home, NO_RECORD, batch)
    run, named = Run(name or home.name, home, "", batch), batch.get("extraction")
    if extraction is not None and (named != extraction if named else blocks is None or blocks_differ(blocks(), run.requests)):
        return Run(run.name, home, OTHER_EXTRACTION, batch)
    if not (sha := batch.get("collected_sha")):
        return Run(run.name, home, NO_RECORD, batch)
    return run if _collected_for(sha, home) else Run(run.name, home, OTHER_REQUESTS, batch)


def held_to(cal: Calibration, home: Path, name: str = "") -> Run:
    """The run in a folder, held to the book's present extraction."""
    return look(home, name, cal.book.extraction_id, lambda: cal.by_id)


def every(root: Path, cal: Calibration, folder: str) -> tuple[Run, ...]:
    """Every run in a folder of the book (`sort`, `outline`, `tags`), by name, those that cannot be used among them."""
    top = paths.book_dir(root, cal.book.book) / folder
    versions = sorted(p for p in top.iterdir() if p.is_dir()) if top.is_dir() else []
    homes = versions if folder == "tags" else [p for v in versions for p in sorted(v.iterdir()) if p.is_dir()]
    return tuple(held_to(cal, p, p.relative_to(top).as_posix()) for p in homes)


def newest(found: Sequence[Run]) -> list[Run]:
    """Those that can be used, the newest answers first."""
    return sorted((r for r in found if not r.why), key=lambda r: -(r.home / "raw.jsonl").stat().st_mtime)


def in_use(root: Path, cal: Calibration, folder: str) -> tuple[Run | None, str]:
    """(the newest run that can be used, ''), or (None, why none can; '' when none is collected)."""
    found = every(root, cal, folder)
    usable = newest(found)
    return (usable[0], "") if usable else (None, "; ".join(dict.fromkeys(r.why for r in found if r.why != NOT_COLLECTED)))


# --------------------------------------------------------------------------
# Runs as a person sees them: in use, on their way, set aside
# --------------------------------------------------------------------------


def turns(batch: Path) -> bool:
    """Whether a batch is asked in turns, of a model that answers at once."""
    return str(store.read_json(batch).get("batch_id", "")).startswith("turns-")  # type: ignore[union-attr]


def live(home: Path, feature: str, folder: str) -> list[Path]:
    """The folders of a book's runs in use or on their way, for one task."""
    deep = "*/" if feature == "tag" else "*/*/"
    return sorted({p.parent for name in ("batch.json", "raw.jsonl") for p in (home / folder).glob(deep + name)})


def out(run: Path) -> bool:
    """Whether a batch of it is at the API: sent, not answered, and not asked in turns."""
    return (run / "batch.json").exists() and not (run / "raw.jsonl").exists() and not turns(run / "batch.json")


def shelf(root: Path, book: str, feature: str) -> Path:
    return root / "_service" / "runs" / book / feature


def _when(run: Path) -> float:
    held = run / "batch.json"
    noted = store.read_json(held).get("answered_at") if held.exists() else None  # type: ignore[union-attr]
    return float(noted) if noted else next((p.stat().st_mtime for p in (run / "raw.jsonl", run / "answers.jsonl", held) if p.exists()), time.time())


def shelve(root: Path, book: str, feature: str, run: Path, home: Path, empty: bool = False, whole: bool = False) -> str:
    """Move a run out of `home`, the book's folder it lies in. Its name on
    the shelf, or '' for one with no answer in it, unless `empty`: a batch
    that may have been billed though its answers cannot be had. `whole`: it
    goes with its whole book, which is started over, and not to be asked again (D165)."""
    if not empty and not any((run / name).exists() for name in ("raw.jsonl", "answers.jsonl")):
        return ""
    when, to = _when(run), shelf(root, book, feature)
    to.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(when))
    ident = next(i for n in range(1, 10_000) if not (to / (i := f"{stamp}-{n}")).exists())
    store.write_json(run / NOTE, {"at": run.relative_to(home).as_posix(), "when": when, "shelved": time.time(), "whole": whole})
    os.replace(run, to / ident)
    return ident


def put_by(root: Path, book: str, feature: str, run: Path, home: Path) -> str:
    """Move a run's own files to the shelf and leave its folder, which may
    hold other runs, before a run of another extraction is written there."""
    part = run / "put-by"
    part.mkdir(exist_ok=True)
    for name in ("batch.json", "requests.jsonl", "raw.jsonl", "answers.jsonl", "carried.jsonl"):
        if (run / name).exists():
            os.replace(run / name, part / name)
    ident = shelve(root, book, feature, part, home, whole=True)
    note = shelf(root, book, feature) / ident / NOTE
    store.write_json(note, {**store.read_json(note), "at": run.relative_to(home).as_posix()})  # type: ignore[dict-item]
    return ident


def stored(root: Path, book: str, feature: str, ident: str) -> Path:
    """The folder of one stored run; ValueError when there is none of that name."""
    top = shelf(root, book, feature)
    if not top.is_dir() or ident not in {p.name for p in top.iterdir()}:
        raise ValueError("no such stored run")
    return top / ident


def restore(root: Path, book: str, feature: str, ident: str, home: Path) -> Path:
    """Put a stored run back where it lay. Its file's time is now, so that what is made from it is made again."""
    run = stored(root, book, feature, ident)
    note: dict = store.read_json(run / NOTE)  # type: ignore[assignment]
    back = home / str(note["at"])
    shutil.rmtree(back, ignore_errors=True)  # the runs in use were put away before; what is left holds no answer
    back.parent.mkdir(parents=True, exist_ok=True)
    os.replace(run, back)
    (back / NOTE).unlink()
    if (back / "batch.json").exists():
        store.write_json(back / "batch.json", {**store.read_json(back / "batch.json"), "answered_at": note["when"]})  # type: ignore[dict-item]
    if (back / "raw.jsonl").exists():
        os.utime(back / "raw.jsonl")
    return back


def drop(root: Path, book: str, feature: str, ident: str) -> None:
    shutil.rmtree(stored(root, book, feature, ident))


def told(run: Path, feature: str, state: str, ident: str = "") -> dict:
    """What a person needs to tell one run from another. No word of the book."""
    held = run / "batch.json"
    batch: dict = store.read_json(held) if held.exists() else {}  # type: ignore[assignment]
    answers = next((run / n for n in ("raw.jsonl", "answers.jsonl") if (run / n).exists()), None)
    got = sum(1 for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()) if answers else 0
    return {
        "id": ident, "feature": feature, "state": state, "model": str(batch.get("model", "")) or run.name, "connection": str(batch.get("connection", "")),
        "effort": batch.get("effort") or "", "answers": got, "requests": batch.get("requests"), "when": _when(run),
        "spend_id": str(batch.get("spend_id", "")), "usage": batch.get("usage"),
    }


def listed(root: Path, book: str, home: Path, kept: Kept) -> list[dict]:
    """Every run of a book, by task: those in use or on their way first, then the stored ones, newest first."""
    found = []
    for feature, folder in kept:
        for run in live(home, feature, folder):
            found.append(told(run, feature, "in use" if (run / "raw.jsonl").exists() else "at the API" if out(run) else "being answered"))
        top = shelf(root, book, feature)
        for run in sorted(top.iterdir(), reverse=True) if top.is_dir() else ():
            found.append(told(run, feature, "stored" if (run / "raw.jsonl").exists() else "stored, not complete", run.name))
    return found


def adopt(root: Path, kept: Kept) -> int:
    """Take in what was set aside before there was a shelf, where the next one set aside would have written over it."""
    count = 0
    for cleared in sorted((root / "_service" / "cleared").glob("*")):
        for feature, folder in kept:
            for home in (cleared / feature, cleared / "all" / "book"):
                count += sum(bool(shelve(root, cleared.name, feature, run, home)) for run in live(home, feature, folder))
    return count
