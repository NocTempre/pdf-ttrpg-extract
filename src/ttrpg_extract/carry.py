"""What is kept of a book's stored work when the book is extracted again (D165).

Two things are carried from one extraction to another, each by its own test,
and nothing is carried on the strength of a block's id: ids are renumbered by
any change before them.

- **A model's answer** goes with its question. A request of the new extraction
  that reads, letter for letter, as one already answered did (block ids apart)
  asks the same thing of the same model, so the stored answer is taken, its
  ids written as the new request has them, and nothing is sent. The answer is
  then verified against the new request like any other, so a quote that is not
  in its block is dropped as always.
- **A ruling, a known finding, a reader's class or a redaction** goes with its
  block. A block is unchanged when the new extraction holds exactly one block
  with the same label, text, table shape and place (`matched`). A ruling about
  how blocks stand to each other also needs them to stand so still.

What fits neither test is left behind and counted, never guessed at.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from . import paths, runs, store
from .calibration import Calibration, CoherenceError
from .models import BBox, Block, BookBlocks, BookProfile, Ledger, PageRequest, RawTagResult, SrdReading, SrdRedaction
from .profile import AUTHORED, AUTHORED_BY_BLOCK

ID = re.compile(r"#/[a-z_]+/[0-9]+")
STRAY = "#/not_shown/0"
"""Written for an id an answer cites that its request never showed: the same number may name a block of the new request."""

PLACE_TOL = 2.0
"""Points. Every edge of an unchanged block is within this of where it was: under a fifth of a line of body text."""

SHARED = 0.9
"""Or the two boxes share this much of the ground they cover together: a large table's edge moves further than a line's."""

CARRIED = "carried.jsonl"
"""Beside a run's requests: the answers taken from earlier runs. What is not in it is asked."""


# --------------------------------------------------------------------------
# Answers: the same question is not asked twice
# --------------------------------------------------------------------------


def question(request: PageRequest, spec: Any) -> tuple[str, tuple[str, ...]]:
    """(a digest of what a model is shown by `request`, its block ids in the
    order they are first shown). Two requests with one digest differ in the
    ids alone, and the ids at the same place stand for the same thing. The
    system prompt and the tool are the prompt version's and are not in it."""
    from .tagger import _text_of

    text = _text_of(spec.render(request))
    ids = tuple(dict.fromkeys(ID.findall(text)))
    place = {i: n for n, i in enumerate(ids)}
    text = ID.sub(lambda m: f"{m[0].rsplit('/', 1)[0]}/<{place[m[0]]}>", text)
    whole = json.dumps([request.page, text, request.image.sha256 if request.image is not None else None])
    return hashlib.sha256(whole.encode("utf-8")).hexdigest(), ids


def _with_ids(value: Any, ids: Mapping[str, str], stray: str | None) -> Any:
    """`value` with every block id in its strings replaced; one not in `ids` becomes `stray`, or stays when that is None."""
    if isinstance(value, str):
        return ID.sub(lambda m: ids.get(m[0], m[0] if stray is None else stray), value)
    if isinstance(value, Mapping):
        return {_with_ids(k, ids, stray): _with_ids(v, ids, stray) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_with_ids(v, ids, stray) for v in value)
    return value


@dataclass(frozen=True)
class _Run:
    folder: Path
    batch: dict
    live: bool
    whole: bool  # set aside with the whole book, to extract it again
    shelved: float


def _runs(root: Path, book: str, feature: str, folder: str) -> list[_Run]:
    """Every run of a task with its answers collected, in the book's folder or on the shelf, newest first."""
    found = []
    top = runs.shelf(root, book, feature)
    live = [(p, True) for p in runs.live(paths.book_dir(root, book), feature, folder)]
    for home, is_live in (*live, *((p, False) for p in (sorted(top.iterdir()) if top.is_dir() else ()))):
        if not all((home / name).exists() for name in ("batch.json", "requests.jsonl", "raw.jsonl")):
            continue
        note: dict = store.read_json(home / runs.NOTE) if (home / runs.NOTE).exists() else {}  # type: ignore[assignment]
        found.append(_Run(home, store.read_json(home / "batch.json"), is_live, bool(note.get("whole")), float(note.get("shelved", 0.0))))  # type: ignore[arg-type]
    return sorted(found, key=lambda r: -runs._when(r.folder))


def any_answered(root: Path, book: str, feature: str, folder: str) -> bool:
    """Whether a run of the task is stored whose answers might be taken."""
    return bool(_runs(root, book, feature, folder))


def _of(cal: Calibration, run: _Run, requests: Sequence[PageRequest]) -> bool:
    """Whether a run was made from this extraction. A run of the entry tagger names none and shows its blocks as they are."""
    named = run.batch.get("extraction")
    return named == cal.book.extraction_id if named else all(cal.by_id.get(b.id) == b for r in requests for b in r.blocks)


def answers(
    root: Path, cal: Calibration, feature: str, folder: str, spec: Any, requests: Sequence[PageRequest], *, model: str, connection: str = "", effort: str | None = None
) -> tuple[RawTagResult, ...]:
    """The stored answers that `requests` need not be asked for: to the same
    question, by the same model at the same connection, effort and prompt.

    A person who has a task done again wants it asked again. So nothing is
    taken once this extraction has an answered run of its own, unless the
    whole book was set aside after it."""
    mine = [
        r for r in _runs(root, cal.book.book, feature, folder)
        if r.batch.get("model") == model and (r.batch.get("connection") or "") == (connection or "") and (r.batch.get("effort") or None) == (effort or None)
    ]
    whole = max((r.shelved for r in mine if r.whole), default=None)
    taken: dict[str, tuple[RawTagResult, tuple[str, ...]]] = {}
    for run in mine:
        old = store.read_jsonl(run.folder / "requests.jsonl", PageRequest)
        if run.batch.get("collected_sha") != store.jsonl_digest(old):
            continue
        if not run.whole and (run.live or whole is None or run.shelved > whole) and _of(cal, run, old):
            return ()
        raws = {r.request_id: r for r in store.read_jsonl(run.folder / "raw.jsonl", RawTagResult) if r.error is None and r.payload is not None}
        for request in old:
            raw = raws.get(request.request_id)
            if raw is None or raw.prompt_version.split("+")[0] != spec.version:
                continue
            key, ids = question(request, spec)
            taken.setdefault(key, (raw, ids))
    if not taken:
        return ()
    out = []
    for request in requests:
        key, ids = question(request, spec)
        if key in taken:
            raw, old_ids = taken[key]
            out.append(raw.model_copy(update={"request_id": request.request_id, "payload": _with_ids(raw.payload, dict(zip(old_ids, ids)), STRAY)}))
    return tuple(out)


def left(requests: Sequence[PageRequest], held: Iterable[RawTagResult]) -> tuple[PageRequest, ...]:
    """The requests still to be asked."""
    answered = {r.request_id for r in held}
    return tuple(r for r in requests if r.request_id not in answered)


def held(home: Path) -> tuple[RawTagResult, ...]:
    """What a run took from earlier ones when it was sent."""
    return store.read_jsonl(home / CARRIED, RawTagResult) if (home / CARRIED).exists() else ()


def merged(requests: Sequence[PageRequest], *parts: Iterable[RawTagResult]) -> tuple[RawTagResult, ...]:
    """The answers carried and the answers collected, in request order."""
    by_id = {r.request_id: r for part in parts for r in part}
    return tuple(by_id[r.request_id] for r in requests if r.request_id in by_id)


# --------------------------------------------------------------------------
# Blocks: which are unchanged
# --------------------------------------------------------------------------


def _near(a: BBox, b: BBox) -> bool:
    if all(abs(getattr(a, edge) - getattr(b, edge)) <= PLACE_TOL for edge in ("x0", "top", "x1", "bottom")):
        return True
    both = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.bottom, b.bottom) - max(a.top, b.top))
    return both > 0 and both >= SHARED * (a.width * a.height + b.width * b.height - both)


def _same_place(a: Block, b: Block) -> bool:
    return all(_near(s.bbox, t.bbox) for s, t in zip(a.spans, b.spans))


def matched(old: BookBlocks, new: BookBlocks) -> dict[str, str]:
    """Old block id -> the id of the same block in the new extraction, for
    each block that has exactly one there and is the only one to claim it.
    Text printed twice at one place matches nothing. A block that hangs from
    another matches only with it."""

    def key(b: Block) -> tuple:
        return b.label, b.text, b.furniture, b.heading_level, b.table_shape, tuple(s.page for s in b.spans)

    there: dict[tuple, list[Block]] = defaultdict(list)
    for block in new.blocks:
        there[key(block)].append(block)
    found: dict[str, str] = {}
    for block in old.blocks:
        same = [b for b in there.get(key(block), ()) if _same_place(block, b)]
        if len(same) == 1:
            found[block.id] = same[0].id
    claimed = Counter(found.values())
    found = {a: b for a, b in found.items() if claimed[b] == 1}
    parents = {b.id: b.parent_id for b in new.blocks}
    while adrift := [b.id for b in old.blocks if b.id in found and (found.get(b.parent_id) if b.parent_id else None) != parents[found[b.id]]]:
        for i in adrift:
            del found[i]
    return found


# --------------------------------------------------------------------------
# What names blocks: rulings, the ledger, readings, redactions
# --------------------------------------------------------------------------

AFTER = {"apart_ids": False, "unfused_ids": True}
"""Rulings on a block and the one before it: of any kind, or (True) of its own label. They hold while that one is still before it."""


@dataclass
class Carried:
    """What was carried to a new extraction. Ids and counts only."""

    from_extraction: str
    to_extraction: str
    blocks: int  # of the earlier extraction
    unchanged: int
    kept: Counter[str] = field(default_factory=Counter)  # what -> how many
    left: list[dict] = field(default_factory=list)  # what was left behind: {"what", "ids"}

    def record(self) -> dict:
        return {"from": self.from_extraction, "to": self.to_extraction, "blocks": self.blocks, "unchanged": self.unchanged, "kept": dict(sorted(self.kept.items())), "left": self.left}

    def render(self) -> str:
        lost = Counter(x["what"] for x in self.left)
        return (
            f"carried   from extraction {self.from_extraction}: {self.unchanged} of its {self.blocks} block(s) are unchanged\n"
            f"          kept {', '.join(f'{n} {what}' for what, n in sorted(self.kept.items())) or 'no ruling (it held none that fit)'}\n"
            f"          left behind {', '.join(f'{n} {what}' for what, n in sorted(lost.items())) or 'nothing'}"
        )


class _Blocks:
    """The two extractions side by side."""

    def __init__(self, old: BookBlocks, new: BookBlocks) -> None:
        self.ids = matched(old, new)
        self.known = {b.id for b in old.blocks}
        self.order = {b.id: b.order for b in new.blocks}
        self.old, self.new = self._before(old), self._before(new)

    @staticmethod
    def _before(book: BookBlocks) -> dict[bool, dict[str, str | None]]:
        """By whether only its own label counts: block id -> the block before it, furniture apart."""
        out: dict[bool, dict[str, str | None]] = {False: {}, True: {}}
        last: dict[str | None, str] = {}
        for b in book.blocks:
            if b.furniture:
                continue
            out[False][b.id], out[True][b.id] = last.get(None), last.get(b.label)
            last[None] = last[b.label] = b.id
        return out

    def fits(self, name: str, ids: Sequence[str]) -> bool:
        """Whether a ruling of the field `name` on these blocks still says what it said."""
        if not ids or any(i not in self.ids for i in ids):
            return False
        now = [self.order[self.ids[i]] for i in ids]
        if now != sorted(now):
            return False
        if name in AFTER:
            before, after = self.old[AFTER[name]].get(ids[0]), self.new[AFTER[name]].get(self.ids[ids[0]])
            return (self.ids.get(before) if before else None) == after
        return True


def _plain(item: Any) -> Any:
    return item.model_dump() if isinstance(item, BaseModel) else item


def _named(value: Any, known: set[str]) -> list[str]:
    """The block ids an item names, in its order: whole strings only, so the words of a reason name nothing."""
    if isinstance(value, str):
        return [value] if value in known else []
    if isinstance(value, Mapping):
        return [i for pair in value.items() for v in pair for i in _named(v, known)]
    return [i for v in value for i in _named(v, known)] if isinstance(value, (list, tuple)) else []


def _swapped(value: Any, ids: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return ids.get(value, value)
    if isinstance(value, Mapping):
        return {_swapped(k, ids): _swapped(v, ids) for k, v in value.items()}
    return type(value)(_swapped(v, ids) for v in value) if isinstance(value, (list, tuple)) else value


def profile(old: BookBlocks, was: BookProfile, new: BookBlocks, learned: BookProfile) -> tuple[BookProfile, Carried]:
    """`learned` with what a person ruled in the earlier profile: all that
    names no block, and each ruling whose blocks are unchanged. The learned
    values are the new extraction's own."""
    side = _Blocks(old, new)
    said = Carried(old.extraction_id, new.extraction_id, len(old.blocks), len(side.ids))
    keep: dict[str, Any] = {name: getattr(was, name) for name in AUTHORED}
    if was.folio_offset:  # an offset of 0 is the default and says nothing
        keep["folio_offset"] = was.folio_offset
    out = learned.model_copy(update=keep)
    for name in AUTHORED_BY_BLOCK:
        value = getattr(was, name)
        items = list(value.items()) if isinstance(value, Mapping) else list(value)
        fit, lost = [], []
        for item in items:
            ids = _named(_plain(item), side.known)
            (fit if side.fits(name, ids) else lost).append((item, ids))
        if fit:
            made = [_swapped(_plain(item), side.ids) for item, _ in fit]
            trial = BookProfile.model_validate({**out.model_dump(), name: dict(made) if isinstance(value, Mapping) else made})
            try:  # what the profile's own checks refuse is not carried
                Calibration(new, trial)
            except CoherenceError:
                lost, fit = [*lost, *fit], []
            else:
                out = trial
        if fit:
            said.kept[name] += len(fit)
        said.left.extend({"what": name, "ids": ids} for _, ids in lost)
    return out, said


def _key(key: str, side: _Blocks) -> str | None:
    """A ledger's key in the new extraction's ids; None when it names no block or one that changed."""
    ids = ID.findall(key)
    return _with_ids(key, side.ids, None) if ids and all(i in side.ids for i in ids) else None


def _ledger(was: Ledger, side: _Blocks, said: Carried) -> Ledger:
    known: dict[str, tuple[str, ...]] = {}
    for gate, keys in was.known.items():
        now = {k: _key(k, side) for k in keys}
        known[gate] = tuple(sorted(v for v in now.values() if v is not None))
        said.kept["known findings"] += len(known[gate])
        said.left.extend({"what": "known findings", "ids": ID.findall(k)} for k, v in now.items() if v is None)
    waivers = []
    for waiver in was.waivers:
        if (key := _key(waiver.key, side)) is not None:
            waivers.append(waiver.model_copy(update={"key": key}))
            said.kept["waivers"] += 1
        else:
            said.left.append({"what": "waivers", "ids": ID.findall(waiver.key)})
    return was.model_copy(update={"extraction": said.to_extraction, "known": known, "waivers": tuple(waivers)})


def _read(was: SrdReading, side: _Blocks, said: Carried) -> SrdReading:
    """A reader's classes on the blocks that are unchanged: their sentences are, too."""
    said.kept["blocks read for an SRD"] += sum(i in side.ids for i in was.asked)
    said.left.extend({"what": "blocks read for an SRD", "ids": [i]} for i in was.asked if i not in side.ids)
    return was.model_copy(update={
        "extraction": said.to_extraction,
        **{name: {side.ids[i]: v for i, v in getattr(was, name).items() if i in side.ids} for name in ("asked", "blocks", "sentences")},
    })


def _redacted(was: SrdRedaction, side: _Blocks, said: Carried) -> SrdRedaction:
    """The redactions on unchanged blocks. The names looked for stay, so what is no longer reworded is still looked for."""
    fit = [r for r in was.rewordings if r.id in side.ids]
    lost = [r.id for r in was.rewordings if r.id not in side.ids] + [i for name in ("rows", "columns") for i in getattr(was, name) if i not in side.ids]
    said.left.extend({"what": "redactions", "ids": [i]} for i in lost)
    made = was.model_copy(update={
        "extraction": said.to_extraction,
        "rewordings": tuple(r.model_copy(update={"id": side.ids[r.id]}) for r in fit),
        **{name: {side.ids[i]: v for i, v in getattr(was, name).items() if i in side.ids} for name in ("rows", "columns")},
    })
    said.kept["redactions"] += len(fit) + len(made.rows) + len(made.columns)
    return made


# --------------------------------------------------------------------------
# From the folder of the earlier extraction
# --------------------------------------------------------------------------

_SRD = (("readings", SrdReading, _read), ("readings-second", SrdReading, _read), ("redactions", SrdRedaction, _redacted))


def keep_copy(root: Path, book: str) -> None:
    """Before a book's extraction is written over: a copy of it and of what a person ruled on it, under `earlier/<extraction>/`."""
    import shutil

    home = paths.book_dir(root, book)
    if not (home / "profile.json").exists():
        return
    to = paths.earlier_dir(root, book, store.load_blocks(root, book).extraction_id)
    for name in ("blocks.json", "profile.json", "ledger.json", *(f"srd/{kind}" for kind, _, _ in _SRD)):
        at = home / name
        if at.is_dir():
            shutil.copytree(at, to / name, dirs_exist_ok=True)
        elif at.exists():
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(at, to / name)


def earlier(root: Path, book: str, new: BookBlocks) -> Path | None:
    """The folder that holds the book as it was extracted before: the copy
    the stored profile names, or, with no profile, the book as the service
    set it aside to be started over. None when there is none of this book."""
    held = paths.profile_path(root, book)
    if held.exists():
        was = store.read_model(held, BookProfile).extraction
        home = paths.earlier_dir(root, book, was) if was and was != new.extraction_id else None
    else:
        home = root / "_service" / "cleared" / paths.check_alias(book) / "all" / "book"
    if home is None or not all((home / name).exists() for name in ("blocks.json", "profile.json")):
        return None
    return home if store.read_model(home / "blocks.json", BookBlocks).fingerprint == new.fingerprint else None


def over(root: Path, home: Path, new: BookBlocks, learned: BookProfile) -> tuple[BookProfile, Carried] | None:
    """Carry what `home` holds to the new extraction: the profile is given
    back, the ledger, readings and redactions are written into the book's
    folder. None when that profile was not of the extraction beside it."""
    old, was = store.read_model(home / "blocks.json", BookBlocks), store.read_model(home / "profile.json", BookProfile)
    if was.extraction not in ("", old.extraction_id):
        return None
    made, said = profile(old, was, new, learned)
    side, book = _Blocks(old, new), new.book
    if (home / "ledger.json").exists():
        ledger = store.read_model(home / "ledger.json", Ledger)
        if ledger.extraction in ("", old.extraction_id):
            store.save_ledger(root, _ledger(ledger, side, said))
    for kind, model, change in _SRD:
        for file in sorted((home / "srd" / kind).glob("*.json")):
            stored = store.read_model(file, model)
            if stored.extraction == old.extraction_id:
                store.write_model(paths.srd_dir(root, book) / kind / file.name, change(stored, side, said))
    said.kept = +said.kept
    store.write_json(paths.carried_path(root, book), said.record())
    return made, said


# --------------------------------------------------------------------------
# Two extractions of one book, side by side
# --------------------------------------------------------------------------


def compared(old: BookBlocks, new: BookBlocks) -> str:
    """What differs between two extractions of one PDF, in counts and pages."""
    ids = matched(old, new)
    gone = [b for b in old.blocks if b.id not in ids]
    came = [b for b in new.blocks if b.id not in set(ids.values())]
    order = {b.id: b.order for b in new.blocks}
    now = [order[ids[b.id]] for b in old.blocks if b.id in ids]
    moved = sum(a > b for a, b in zip(now, now[1:]))
    boxes = {b.id: b for b in new.blocks}
    exact = sum(boxes[ids[b.id]].spans == b.spans for b in old.blocks if b.id in ids)
    pages = sorted({s.page for b in (*gone, *came) for s in b.spans})

    def by_label(blocks: Sequence[Block]) -> str:
        return ", ".join(f"{n} {label}" for label, n in Counter(b.label for b in blocks).most_common()) or "none"

    return "\n".join([
        f"blocks    {len(old.blocks)} (Docling {old.docling_version}) against {len(new.blocks)} (Docling {new.docling_version}); {len(ids)} unchanged, {exact} of them at the very same place",
        f"only in the first   {by_label(gone)}",
        f"only in the second  {by_label(came)}",
        f"order     the unchanged blocks are read in {'the same order' if not moved else f'another order at {moved} place(s)'}",
        f"pages     {len(pages)} of {len(new.page_sizes)} differ" + (f", first p{', p'.join(map(str, pages[:20]))}" if pages else ""),
        "not checked: which of the two is right on a page where they differ",
    ])
