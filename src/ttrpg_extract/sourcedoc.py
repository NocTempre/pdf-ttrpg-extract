"""The source document: a book's flow as one Markdown file, an entry for each
printed block with a line of metadata before it, and a manifest of every
block of the extraction that is not printed, with the reason.

What it holds is the owner's ruling (D100):

- Furniture (running heads, folios, a purchaser's stamp) and blocks ruled
  `skip` are listed in the manifest with their page and box and no words.
  The folio of a page is metadata of the entries on it.
- The parts the book's outline leaves unread (names, licence, index,
  contents) are listed with their kind and are not printed.
- A paragraph the extraction broke at a column, a page, or a table is one
  entry, under its first block's id, naming every block it holds
  (`srd.mend`).
- The text is printed as repaired: a row of leader dots the profile rules
  is left out, a symbol is printed by the name the profile gives it, a word
  broken at a line's end is made whole, a figure is joined to its raised
  ending. Each repair is named, with its count, in the entry's metadata.
  An unreadable run nothing names is printed as `srd.MARK`.

The book profile's rulings are the corrections made to the extraction, and
they travel with it, in full (D105, D107). Each entry's metadata holds a
record of every block it holds, lettering after: its page and spans; each
ruling that names it (an override of its kind with the reason, `furniture_ids`,
`apart_ids`, `join_ids` with the block it goes on from, a page in
`unread_pages` with the page's kind); for a block joined onto the one before
it, that block, whether the rule or the profile joined them, what they are
apart by (a page, a column, or a line), and the printed blocks the join
passed over; and what the profile's values changed in its text (symbols
named, signs, leader rows, unread runs, and the code points). The entry
keeps the counts of the repairs `srd.mend` made on the joined text (words
made whole, ordinals). A manifest row carries the rulings of its block in
full too, and the manifest holds the whole profile with where each ruling
landed.

The composition is `srd.compose` with nothing cut and `srd.mend` after it,
so the words are the ones every SRD prints. A table is written as a CSV file
beside the document, `assets/tables/<n>.csv`, and the entry links it; its
metadata names the file, its rows, and a digest of it. Pictures are outside
the flow; each is an entry of its own at its place in the reading order,
linking its crop from the PDF, `assets/pictures/<n>.png` (`pictures`), or
written as a placeholder when it has none, with why. Lettering inside a picture is part
of the picture (D18): its blocks are named in the picture's metadata and its
words are not printed, since a watermark can stand there and nothing outside
the flow is searched for a purchaser's line.

A metadata line is an HTML comment holding one JSON object, which a Markdown
viewer does not show (no `>` is written inside it, so nothing closes it):

    <!-- {"id":"#/texts/12","kind":"text","folio":12,"under":"#/texts/10","holds":["#/texts/13"],"repairs":{"join_ids":1},"blocks":[{"id":"#/texts/12","page":14,"spans":[[14,45.0,100.0,284.0,158.0]],"fixes":[{"ruling":"override","action":"body","reason":"..."}]},{"id":"#/texts/13","page":14,"spans":[...],"joined":{"to":"#/texts/12","by":"join_ids","across":"column","over":[]},"fixes":[{"ruling":"join_ids","first":"#/texts/12"}]}]} -->

`check` reads the written file back and compares it three ways: each entry
against the entry at its place (kind, words, a table's cells read from its
file, ids, the whole record); each block an entry names against the block's
own text in the extraction, found in order in the entry's words; and every
block of the extraction in the file or in the manifest exactly once. Each
ruling is looked for, whole, on the record of the block it names, and each
join against the joins `srd.mend` made. The whole file and every table file
are also searched for the book's purchaser's lines.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import audit, containers, gates, srd, srdmd, tagstore, textnorm
from .calibration import Calibration

VERSION = 4
"""The version of the file's layout: what a metadata line holds and how.
2: a `tags=` field, the tag store's items (D103). 3: a `fix=`
field, the profile's rulings that name the entry's blocks, and the rulings in
full in the manifest."""

PICTURE = "![picture]()"
"""What a picture's entry prints. The image itself is the asset library's."""

FURNITURE = "furniture"
SKIP = "skip"
LETTERING = "lettering of a picture that is not an entry"

ASSETS = "assets"
"""The folder beside the document that holds the files its entries link."""
_META = re.compile("^<!-- (\\{.*\\}) -->$")
_TABLE_LINK = re.compile("^\\[table\\]\\((" + ASSETS + "/[^()\\s]+)\\)$")
_PICTURE_LINK = re.compile("^!\\[picture\\]\\((" + ASSETS + "/[^()\\s]+)\\)$")
_HEADER = re.compile("^<!-- source-document (.*) -->$")
_BRACKETED = re.compile("\\[[^\\]]*\\]")

Box = tuple[int, float, float, float, float]  # page, x0, top, x1, bottom


@dataclass(frozen=True)
class Entry:
    """One entry of the file: a printed node, or a picture."""

    order: int  # the reading-order place of its first block
    ids: tuple[str, ...]  # the blocks it holds, its own id first
    kind: str  # an `srd.NodeKind`, or "picture"
    spans: tuple[Box, ...]
    folio: int
    under: str | None  # the heading of the container its first block stands in
    node: srd.Node | None = None  # None for a picture
    lettering: tuple[str, ...] = ()  # a picture: the blocks of lettering inside it, not printed
    repairs: tuple[tuple[str, int], ...] = ()
    unfinished: bool = False  # ends with no sentence end and goes on in nothing `srd.mend` finds
    tags: tuple[str, ...] = ()  # the tag store's items on its blocks (`tagstore.Item.text`)
    blocks: tuple[Mapping[str, object], ...] = ()  # a record of each block it holds, lettering after (`block_record`)
    asset: Mapping[str, object] | None = None  # a table's or a picture's file beside the document: where, digest, and its size; or a picture's why none

    @property
    def marks(self) -> int:
        return self.node.marks if self.node is not None else 0

    @property
    def fixes(self) -> tuple[str, ...]:
        """The names of the rulings its records hold: plain on its first
        block, with the block on any other (`join_ids@#/texts/13`)."""
        return tuple(
            ruling_name(f) if n == 0 else f"{ruling_name(f)}@{r['id']}" for n, r in enumerate(self.blocks) for f in r.get("fixes", ())  # type: ignore[union-attr]
        )


@dataclass(frozen=True)
class Listed:
    """A block of the extraction that is not printed, beside the file."""

    block_id: str
    page: int
    box: tuple[float, float, float, float]
    reason: str
    fixes: tuple[Mapping[str, object], ...] = ()  # the profile's rulings that name it, in full (`block_rulings`)


@dataclass(frozen=True)
class Source:
    """What the file holds, what stands beside it, and what it was made from."""

    book: str
    extraction: str
    blocks: int  # every block of the extraction
    entries: tuple[Entry, ...]
    listed: tuple[Listed, ...]
    made_from: Mapping[str, str] = field(default_factory=dict)
    mended: srd.Mended | None = None
    grid_mismatch: tuple[str, ...] = ()
    miscounted: tuple[str, ...] = ()
    items: tuple[tagstore.Item, ...] = ()  # the tag store's items the entries carry
    rulings: Mapping[str, object] = field(default_factory=dict)  # the profile's rulings in full, each with where it landed (`rulings_of`)
    fused: tuple[tuple[str, str], ...] = ()  # (part before a page turn, part after) of each table or picture made one entry (`fuse`)


def entry_tags(held: Sequence[str], at: Mapping[str, Sequence[tagstore.Item]]) -> tuple[str, ...]:
    """The items an entry carries, from those on each block it holds (`at`:
    block id -> items). An item is printed plain when the entry holds one
    block, or when it stands on every block the entry holds and names no
    sentence; otherwise with the block it stands on, since a sentence number
    or a tag of one block says nothing of the others."""
    out: set[str] = set()
    texts = {b: {i.text() for i in at.get(b, ())} for b in held}
    for b in held:
        for item in at.get(b, ()):
            plain = item.text()
            if len(held) == 1 or (not item.sentences and all(plain in texts[o] for o in held)):
                out.add(plain)
            else:
                out.add(item.text(qualify=True))
    return tuple(sorted(out))


def block_rulings(cal: Calibration, unread: Mapping[str, str] | None = None) -> dict[str, tuple[dict[str, object], ...]]:
    """Block id -> the profile's rulings that name it, in full: an override
    with its action, reason, and `name_words`; `furniture_ids`; `apart_ids`;
    `join_ids` on the block a ruled join carries on in, with the block it
    goes on from; `fuse_ids` likewise on the part of a table or picture after
    a page turn, `fuse_header_rows` with how many rows of such a part print
    the header again, `unfused_ids`, and `split_rows` with the first cell of the
    row and how many printed rows it is read as; and `unread_pages` on a block of a ruled
    page that is left unread as that page's kind, with the page and the kind."""
    unread = unread or {}
    out: dict[str, list[dict[str, object]]] = {}
    for o in cal.profile.overrides:
        out.setdefault(o.block_id, []).append(
            {"ruling": "override", "action": o.action, "reason": o.reason, **({"name_words": o.name_words} if o.name_words is not None else {})}
        )
    for block_id in cal.profile.furniture_ids:
        out.setdefault(block_id, []).append({"ruling": "furniture_ids"})
    for block_id in cal.profile.apart_ids:
        out.setdefault(block_id, []).append({"ruling": "apart_ids"})
    for first, second in cal.profile.join_ids:
        out.setdefault(second, []).append({"ruling": "join_ids", "first": first})
    for first, second in cal.profile.fuse_ids:
        out.setdefault(second, []).append({"ruling": "fuse_ids", "first": first})
    for first, second in cal.profile.fuse_wide_ids:
        out.setdefault(second, []).append({"ruling": "fuse_wide_ids", "first": first})
    for block_id, n in cal.profile.fuse_header_rows:
        out.setdefault(block_id, []).append({"ruling": "fuse_header_rows", "rows": n})
    for block_id in cal.profile.unfused_ids:
        out.setdefault(block_id, []).append({"ruling": "unfused_ids"})
    for split in cal.profile.split_rows:
        out.setdefault(split.block_id, []).append({"ruling": "split_rows", "row": split.cells[0][0], "column": split.cells[0][1], "into": len(split.cells[0][2])})
    pages = cal.profile.unread_pages
    for block in cal.book.blocks:
        if block.page in pages and unread.get(block.id) == pages[block.page]:
            out.setdefault(block.id, []).append({"ruling": "unread_pages", "page": block.page, "kind": pages[block.page]})
    return {k: tuple(v) for k, v in out.items()}


def ruling_name(ruling: Mapping[str, object]) -> str:
    """A ruling's short name: `override:<action>`, or the profile field."""
    return f"override:{ruling['action']}" if ruling["ruling"] == "override" else str(ruling["ruling"])


def joined_how(cal: Calibration, first: str, second: str, between: Sequence[str]) -> dict[str, object]:
    """How a block came to be joined onto the one before it: that block, by
    the rule (`srd.mend`), by the profile's `join_ids`, or by its `fuse_ids`
    (the part of a table or picture after a page turn), what they are
    apart by (a page, a column, or only a line), and the printed blocks of
    the flow between them that the join passed over."""
    a, b = cal.by_id[first], cal.by_id[second]
    across = "page" if a.page != b.page else "column" if abs(b.bbox.x0 - a.bbox.x0) >= srd.COLUMN_APART else "line"
    return {"to": first, "by": joined_by(cal, first, second), "across": across, "over": list(between)}


def joined_by(cal: Calibration, first: str, second: str) -> str:
    """Which joined `second` onto `first`: the profile's `fuse_wide_ids`,
    its `fuse_ids`, its `join_ids`, or the rule (`srd.mend`)."""
    if (first, second) in cal.wide:
        return "fuse_wide_ids"
    if cal.fuse.get(first) == second:
        return "fuse_ids"
    return "join_ids" if cal.join.get(first) == second else "rule"


def block_record(
    cal: Calibration,
    block_id: str,
    fixes: Sequence[Mapping[str, object]] = (),
    node: srd.Node | None = None,
    joined: Mapping[str, object] | None = None,
    lettering: bool = False,
) -> dict[str, object]:
    """One block of an entry, in full: where it stands, the profile's
    rulings that name it, how it was joined, and what the profile's values
    changed in its text before any join (`node`: its own node of
    `srd.compose`): symbols printed by name, signs, ligatures written out,
    rows of leader dots left out, unreadable runs printed as `srd.MARK`, and the code points of the
    characters the profile names. No words of the book."""
    block = cal.by_id[block_id]
    rec: dict[str, object] = {"id": block_id, "page": block.page, "spans": [list(_box(s)) for s in block.spans]}
    if lettering:
        rec["lettering"] = True
    if joined is not None:
        rec["joined"] = dict(joined)
    if fixes:
        rec["fixes"] = [dict(f) for f in fixes]
    if node is not None:
        values: dict[str, object] = {
            k: n for k, n in (("glyph_names", node.symbols), ("glyph_signs", node.signs), ("leader_run", node.leaders), ("marks", node.marks)) if n
        }
        spelled = sum(ch in cal.letters for ch in block.text)
        if spelled:
            values["glyph_letters"] = spelled
        points = Counter(f"U+{ord(ch):04X}" for ch in block.text if ch in cal.glyphs or ch in cal.signs or ch in cal.letters)
        if points:
            values["code_points"] = dict(sorted(points.items()))
        if values:
            rec["values"] = values
    return rec


def asset_path(block_id: str, suffix: str) -> str:
    """Where a block's file stands, relative to the document: `assets/tables/5.csv` for `#/tables/5`."""
    return f"{ASSETS}/{block_id.removeprefix('#/')}{suffix}"


def table_csv(rows: Sequence[Sequence[str]]) -> str:
    """A table's cells as CSV, row by row, as the entry prints them."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def read_csv(text: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(row) for row in csv.reader(io.StringIO(text)))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def rulings_of(
    cal: Calibration, entries: Sequence[Entry], listed: Sequence[Listed], joined: Sequence[tuple[str, str]], fused: Sequence[tuple[str, str]] = ()
) -> dict[str, object]:
    """The profile's rulings in full, for the manifest: each ruling that
    names a block with where that block landed (`entry <id>`, `listed
    <reason>`, or `nowhere` when the extraction does not hold it), an
    override with its reason, a ruled join with whether it was made, and
    the values that act on characters or pages as the profile holds them."""
    where: dict[str, str] = {}
    for e in entries:
        for b in (*e.ids, *e.lettering):
            where[b] = f"entry {e.ids[0]}"
    for x in listed:
        where[x.block_id] = f"listed {x.reason}"
    made = {tuple(pair) for pair in joined}
    p = cal.profile
    return {
        "overrides": [
            {"block": o.block_id, "action": o.action, "reason": o.reason, **({"name_words": o.name_words} if o.name_words is not None else {}), "at": where.get(o.block_id, "nowhere")}
            for o in p.overrides
        ],
        "furniture_ids": [{"block": b, "at": where.get(b, "nowhere")} for b in p.furniture_ids],
        "apart_ids": [{"block": b, "at": where.get(b, "nowhere")} for b in p.apart_ids],
        "join_ids": [{"first": a, "second": b, "joined": (a, b) in made, "at": where.get(b, "nowhere")} for a, b in p.join_ids],
        "fuse_ids": [{"first": a, "second": b, "fused": (a, b) in set(fused), "at": where.get(b, "nowhere")} for a, b in p.fuse_ids],
        "fuse_wide_ids": [{"first": a, "second": b, "fused": (a, b) in set(fused), "at": where.get(b, "nowhere")} for a, b in p.fuse_wide_ids],
        "fuse_header_rows": [{"block": b, "rows": n, "at": where.get(b, "nowhere")} for b, n in p.fuse_header_rows],
        "unfused_ids": [{"block": b, "at": where.get(b, "nowhere")} for b in p.unfused_ids],
        "split_rows": [{"block": s.block_id, "cells": [[r, c, list(n)] for r, c, n in s.cells], "at": where.get(s.block_id, "nowhere")} for s in p.split_rows],
        "unread_pages": {str(k): v for k, v in sorted(p.unread_pages.items())},
        "glyph_names": dict(p.glyph_names),
        "glyph_signs": dict(p.glyph_signs),
        "glyph_letters": dict(p.glyph_letters),
        "leader_run": p.leader_run,
        "ink_names": dict(p.ink_names),
        "folio_offset": p.folio_offset,
    }


def fuse(cal: Calibration, entries: Sequence[Entry]) -> tuple[list[Entry], tuple[tuple[str, str], ...]]:
    """The entries with each table or picture the profile's `fuse_ids` rules
    one across a page turn made one entry, and the pairs fused. A fused
    entry holds every part's blocks in order and stands at the first part's
    place. A table's rows are its parts' rows in order; a part's first row
    that repeats the first part's header row is left out of the rows and
    said on the part (`header_repeated`); the rows a part prints its header
    again with in other words, as the profile's `fuse_header_rows` counts
    them, are left out and kept whole on the part (`header_rows`); and the
    file's record names each part's rows. A picture's parts are cropped and set side by side when its
    image is written (`pictures`). A ruling whose part after the turn is not
    an entry of the same kind (it is listed, or the kinds differ) fuses
    nothing; the manifest says so."""
    by_first = {e.ids[0]: e for e in entries}
    taken: set[str] = set()
    fused: list[tuple[str, str]] = []
    out: list[Entry] = []
    for e in sorted(entries, key=lambda x: x.order):
        if e.ids[0] in taken:
            continue
        chain = [e]
        wide = (e.ids[0], cal.fuse.get(e.ids[0], "")) in cal.wide
        while e.kind in ("table", "picture"):
            nxt = by_first.get(cal.fuse.get(chain[-1].ids[0], ""))
            if nxt is None or nxt.kind != e.kind or nxt.ids[0] in taken or nxt is e:
                break
            if ((chain[-1].ids[0], nxt.ids[0]) in cal.wide) != wide:
                break  # a chain goes on by rows or by columns throughout
            if wide and (nxt.node is None or e.node is None or len(nxt.node.rows) != len(e.node.rows)):
                break  # the same rows under new columns: as many rows, or nothing is fused
            fused.append((chain[-1].ids[0], nxt.ids[0]))
            taken.add(nxt.ids[0])
            chain.append(nxt)
        out.append(e if len(chain) == 1 else _fused(chain, wide, cal.header_rows))
    return out, tuple(fused)


def _key_columns(rows: Sequence[Sequence[str]], own: Sequence[Sequence[str]]) -> int:
    """How many leading columns `own` repeats from `rows` on every row: the
    labels a table too wide for the page prints again on each page."""
    k = 0
    while all(len(r) > k and len(o) > k and r[k] == o[k] for r, o in zip(rows, own)) and any(len(o) > k + 1 for o in own):
        k += 1
    return k


def _fused(chain: Sequence[Entry], wide: bool = False, heads: Mapping[str, int] | None = None) -> Entry:
    first = chain[0]
    ids = tuple(i for e in chain for i in e.ids)
    spans = tuple(s for e in chain for s in e.spans)
    repairs: Counter[str] = Counter()
    for e in chain:
        repairs.update(dict(e.repairs))
    if first.kind == "picture":
        return dataclasses.replace(first, ids=ids, spans=spans, lettering=tuple(b for e in chain for b in e.lettering))
    assert first.node is not None
    header = first.node.rows[:1]
    rows: list[tuple[str, ...]] = []
    parts: list[dict[str, object]] = []
    for e in chain:
        assert e.node is not None
        own = list(e.node.rows)
        part: dict[str, object] = {"id": e.ids[0]}
        if wide:
            # The same rows under new columns: each row goes on with the part's cells after the labels it repeats.
            k = 0 if e is first else _key_columns(rows, own)
            cells = [tuple(o[k:]) for o in own]
            start = max((len(r) for r in rows), default=0) if e is not first else 0
            widths = [len(c) for c in cells]
            if e is first:
                rows = [tuple(c) for c in cells]
            else:
                rows = [tuple((*r, *("",) * (start - len(r)), *c)) for r, c in zip(rows, cells)]
                part["key_columns"] = k
            part["columns"] = [start, start + max(widths, default=0)]
            if len(set(widths)) > 1:
                part["widths"] = widths
            parts.append(part)
            continue
        ruled = (heads or {}).get(e.ids[0]) if e is not first else None
        if ruled:
            part["header_rows"] = [list(r) for r in own[:ruled]]
            own = own[ruled:]
        elif ruled is None and e is not first and own and tuple(own[:1]) == header:
            own = own[1:]
            part["header_repeated"] = True
        part["rows"] = [len(rows), len(rows) + len(own)]
        rows.extend(own)
        parts.append(part)
    nodes = [e.node for e in chain if e.node is not None]
    node = dataclasses.replace(
        first.node,
        rows=tuple(rows),
        marks=sum(n.marks for n in nodes),
        symbols=sum(n.symbols for n in nodes),
        inkless=sum(n.inkless for n in nodes),
        signs=sum(n.signs for n in nodes),
        leaders=sum(n.leaders for n in nodes),
    )
    asset = {"file": asset_path(first.ids[0], ".csv"), "rows": len(rows), "sha256": _digest(table_csv(rows)), "parts": parts}
    if turned := sorted({int(e.asset["turned"]) for e in chain if e.asset and e.asset.get("turned")}):
        asset["turned"] = turned[0] if len(turned) == 1 else turned
    order = [k for k, _ in first.repairs] + [k for e in chain[1:] for k, _ in e.repairs]
    return dataclasses.replace(
        first, ids=ids, spans=spans, node=node, asset=asset, repairs=tuple((k, repairs[k]) for k in dict.fromkeys(order)), unfinished=False
    )


def profile_digest(cal: Calibration) -> str:
    """A digest of the book's profile: a ruling in it changes the file
    without changing the extraction id, so the file says which profile."""
    # A field most profiles leave empty: a file made before there was one is still made from the same profile.
    unset = {"split_rows"} if not cal.profile.split_rows else None
    return hashlib.sha256(cal.profile.model_dump_json(exclude=unset).encode("utf-8")).hexdigest()[:16]


def _box(span) -> Box:
    b = span.bbox
    return (span.page, round(b.x0, 1), round(b.top, 1), round(b.x1, 1), round(b.bottom, 1))


def make(
    cal: Calibration,
    unread: Mapping[str, str] | None = None,
    inks: Mapping[str, Sequence[str | None]] | None = None,
    made_from: Mapping[str, str] | None = None,
    items: Sequence[tagstore.Item] = (),
) -> Source:
    """The book's source document. `unread`: block id -> the kind of the part
    the outline leaves unread, or why it is left out (`outline.unread`).
    `items`: the tag store's, each carried by every entry that holds its
    block; a picture's entry carries those on its lettering too."""
    unread = dict(unread or {})
    comp = srd.compose(cal, unread, None, inks)
    mended = srd.mend(cal, comp)
    own = {n.block_id: n for n in comp.nodes}  # each block's node before any join: what the profile's values did to it
    place = {n.block_id: k for k, n in enumerate(comp.nodes)}
    goes_on_from = {second: first for first, second in mended.joined}
    order = {b.id: b.order for b in cal.book.blocks}
    found = containers.contain(cal)
    heading_of = {c.container_id: c.heading_id for c in found}
    container_of = containers.by_block(found)
    ruled = {second for first, second in mended.joined if cal.join.get(first) == second}

    def spans(ids: Sequence[str]) -> tuple[Box, ...]:
        return tuple(_box(s) for i in ids for s in cal.by_id[i].spans)

    def under(block_id: str) -> str | None:
        cid = container_of.get(block_id)
        return heading_of.get(cid) if cid is not None else None

    entries: list[Entry] = []
    open_end = set(mended.unfinished)
    for node in mended.comp.nodes:
        ids = (node.block_id, *node.joined)
        joins_ruled = sum(1 for i in node.joined if i in ruled)
        counts = (
            ("join", len(node.joined) - joins_ruled),
            ("join_ids", joins_ruled),
            ("whole_word", node.words),
            ("ordinal", node.ordinals),
            ("leader_run", node.leaders),
            ("glyph_names", node.symbols),
            ("glyph_signs", node.signs),
            ("glyph_letters", sum(ch in cal.letters for i in ids for ch in cal.by_id[i].text)),
        )
        first = cal.by_id[node.block_id]
        asset = None
        if node.kind == "table":
            asset = {"file": asset_path(node.block_id, ".csv"), "rows": len(node.rows), "sha256": _digest(table_csv(node.rows))}
            if node.block_id in cal.turned:
                asset["turned"] = cal.turned[node.block_id]  # read off a page that prints it turned, and set upright (D131)
        entries.append(
            Entry(
                order[node.block_id], ids, node.kind, spans(ids), cal.folio(first.page), under(node.block_id), node,
                repairs=tuple((k, n) for k, n in counts if n), unfinished=ids[-1] in open_end, asset=asset,
            )
        )

    listed: list[Listed] = []

    def list_out(block, reason: str) -> None:
        b = block.bbox
        listed.append(Listed(block.id, block.page, (round(b.x0, 1), round(b.top, 1), round(b.x1, 1), round(b.bottom, 1)), reason))

    # Pictures, at their place in the reading order. Lettering goes with the
    # picture Docling filed it under (`Calibration._inside_picture`), which may
    # come after it in reading order; lettering of a picture that is not an
    # entry (ruled furniture or skip) is listed, never moved to another picture.
    last_flow: str | None = None
    pictures: dict[str, list] = {}
    picture_order: list[str] = []
    letters_of: list = []
    for block in cal.book.blocks:
        kind = cal.kind(block)
        if kind in ("furniture", "skip"):
            list_out(block, FURNITURE if kind == "furniture" else SKIP)
        elif kind == "picture" and block.label == "picture":
            pictures[block.id] = [block, [], unread.get(last_flow) if last_flow is not None else None, last_flow]
            picture_order.append(block.id)
        elif kind == "picture":
            letters_of.append(block)
        else:
            last_flow = block.id
    for block in letters_of:
        if block.parent_id in pictures:
            pictures[block.parent_id][1].append(block)
        else:
            list_out(block, LETTERING)
    for pid in picture_order:
        block, letters, part, before = pictures[pid]
        if part is not None:  # a picture inside a part the outline leaves unread goes with it
            list_out(block, part)
            for letter in letters:
                list_out(letter, part)
            continue
        ids = (block.id,)
        # A picture stands in the container of the flow block before it in reading order.
        entries.append(Entry(block.order, ids, "picture", spans(ids), cal.folio(block.page), under(before) if before else None, lettering=tuple(b.id for b in letters)))
    for block_id, reason in mended.comp.left_out.items():
        list_out(cal.by_id[block_id], reason)
    # A ruled page's picture and lettering are listed with the part of the flow
    # before them, so the rulings are read from every listed reason, as `check` reads them.
    fixes_at = block_rulings(cal, {**unread, **{x.block_id: x.reason for x in listed}})
    entries, fused = fuse(cal, entries)

    def records(e: Entry) -> tuple[dict[str, object], ...]:
        out = []
        for n, b in enumerate(e.ids):
            how = None
            if n:
                before = goes_on_from.get(b, e.ids[n - 1])
                between = [comp.nodes[k].block_id for k in range(place[before] + 1, place[b])] if before in place and b in place else []
                how = joined_how(cal, before, b, between)
            out.append(block_record(cal, b, fixes_at.get(b, ()), own.get(b), how))
        out.extend(block_record(cal, b, fixes_at.get(b, ()), lettering=True) for b in e.lettering)
        return tuple(out)

    entries = [dataclasses.replace(e, blocks=records(e)) for e in entries]
    listed = [dataclasses.replace(x, fixes=fixes_at.get(x.block_id, ())) for x in listed]
    if items:
        at: dict[str, list[tagstore.Item]] = {}
        for item in items:
            at.setdefault(item.block, []).append(item)
        entries = [dataclasses.replace(e, tags=entry_tags((*e.ids, *e.lettering), at)) for e in entries]
    entries.sort(key=lambda e: e.order)
    listed.sort(key=lambda x: order[x.block_id])
    return Source(
        cal.book.book,
        cal.book.extraction_id,
        len(cal.book.blocks),
        tuple(entries),
        tuple(listed),
        dict(made_from or {}),
        mended,
        mended.comp.grid_mismatch,
        mended.comp.miscounted,
        tuple(items),
        rulings_of(cal, entries, listed, mended.joined, fused),
        fused,
    )


# --------------------------------------------------------------------------
# Writing and reading
# --------------------------------------------------------------------------


def meta(entry: Entry) -> dict[str, object]:
    """The entry's metadata in full: its id, kind, folio, and the heading it
    stands under; the blocks it holds after its first, and a picture's
    lettering; the counts of its repairs; a table's file; the tag store's
    items; and a record of every block (`block_record`)."""
    out: dict[str, object] = {"id": entry.ids[0], "kind": entry.kind, "folio": entry.folio, "under": entry.under}
    if len(entry.ids) > 1:
        out["holds"] = list(entry.ids[1:])
    if entry.lettering:
        out["lettering"] = list(entry.lettering)
    if entry.repairs:
        out["repairs"] = dict(entry.repairs)
    if entry.marks:
        out["marks"] = entry.marks
    if entry.unfinished:
        out["unfinished"] = True
    if entry.asset is not None:
        out["asset"] = dict(entry.asset)
    if entry.tags:
        out["tags"] = list(entry.tags)
    out["blocks"] = [dict(r) for r in entry.blocks]
    return out


def meta_line(entry: Entry) -> str:
    """The entry's metadata as an HTML comment holding one JSON object on one
    line. A `>` is written escaped, so nothing in it can close the comment."""
    return "<!-- " + json.dumps(meta(entry), ensure_ascii=False, separators=(",", ":")).replace(">", "\\u003e") + " -->"


def parse_meta(line: str) -> dict[str, object] | None:
    match = _META.match(line)
    if match is None:
        return None
    try:
        out = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def held_of(meta: Mapping[str, object] | None) -> list[str]:
    """The blocks a read-back metadata line says its entry holds: its id,
    the blocks after it, then a picture's lettering."""
    if not meta:
        return []
    return [str(meta.get("id", "")), *(str(b) for b in meta.get("holds", ()) or ()), *(str(b) for b in meta.get("lettering", ()) or ())]  # type: ignore[union-attr]


def with_pictures(source: Source, assets: Mapping[str, Mapping[str, object]]) -> Source:
    """The source with each picture entry's image (`pictures.Picture.asset`):
    its file, digest, pixel size, and resolution, or no file and why."""
    entries = tuple(dataclasses.replace(e, asset=dict(assets[e.ids[0]])) if e.kind == "picture" and e.ids[0] in assets else e for e in source.entries)
    return dataclasses.replace(source, entries=entries)


def body_of(entry: Entry) -> str:
    if entry.node is None:
        if entry.asset is not None and entry.asset.get("file"):
            return f"![picture]({entry.asset['file']})"
        return PICTURE
    if entry.asset is not None and entry.node.kind == "table":
        return f"[table]({entry.asset['file']})"
    return srdmd.block_of(entry.node)


def header(source: Source) -> str:
    pairs = [f"v={VERSION}", f"book={source.book}", f"extraction={source.extraction}"]
    pairs.extend(f"{k}={v}" for k, v in sorted(source.made_from.items()))
    return f"<!-- source-document {' '.join(pairs)} -->"


def write(source: Source, out: Path, title: str = "") -> None:
    """The source document as one Markdown file: a title line, a header
    comment that says what it was made from, then an entry for each node and
    picture in reading order, its metadata line first."""
    parts = [f"# {srdmd.escape(title or source.book)}", header(source)]
    parts.extend(f"{meta_line(e)}\n{body_of(e)}" for e in source.entries)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    # The table files are made again with the document; a file of an earlier
    # run that no entry links is taken away with the folder.
    tables = out.parent / ASSETS / "tables"
    if tables.is_dir():
        shutil.rmtree(tables)
    for e in source.entries:
        if e.asset is not None and e.node is not None and e.node.kind == "table":
            path = out.parent / str(e.asset["file"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(table_csv(e.node.rows), encoding="utf-8", newline="\n")


Read = tuple[dict[str, object] | None, srdmd.Block]


def read(path: Path) -> tuple[dict[str, str] | None, tuple[Read, ...]]:
    """(the header's pairs, each entry of a written file as (its metadata,
    its block)). An entry with no metadata line has None for it. A table's
    link is read as `("table", <its file>, ())`; its cells are in the file."""
    head: dict[str, str] | None = None
    out: list[Read] = []
    for raw in path.read_text(encoding="utf-8").split("\n\n"):
        raw = raw.strip("\n")
        if not raw or raw.startswith("# "):
            continue
        match = _HEADER.match(raw)
        if match is not None:
            head = dict(pair.partition("=")[::2] for pair in match.group(1).split(" "))
            continue
        first, _, rest = raw.partition("\n")
        meta = parse_meta(first)
        if meta is None:
            rest = raw
        link, shot = _TABLE_LINK.match(rest), _PICTURE_LINK.match(rest)
        if rest == PICTURE:
            block: srdmd.Block = ("picture", "", ())
        elif shot:
            block = ("picture", shot.group(1), ())
        elif link:
            block = ("table", link.group(1), ())
        else:
            block = srdmd.parse_block(rest)
        out.append((meta, block))
    return head, tuple(out)


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """The written file against the source and the extraction."""

    entries: int
    read: int
    same: int  # entries read back as written: metadata ids, kind, words, cells
    first_wrong: str | None
    blocks_compared: int  # blocks of text an entry names
    found_exact: int  # whose own text stands, folded, in the entry's words, in order
    found_loose: int  # found once hyphens, bracketed names, and signs are set aside, in an entry a repair touched
    not_found: tuple[str, ...]  # whose text stands nowhere in the entry's words
    total: int  # every block of the extraction
    accounted: int  # in the file or in the manifest, once
    missing: tuple[str, ...]  # in neither
    doubled: tuple[str, ...]  # more than once
    purchaser: int | None  # purchaser's lines found in the written file; None when the book has none to look for
    in_order: bool = True  # the printed entries stand in the order `srd.mend` gives its nodes
    items: int = 0  # the tag store's items
    carried: int = 0  # found on an entry of the file that holds their block, as the file's metadata says
    beside: Mapping[str, int] = field(default_factory=dict)  # items whose block no entry holds, by why the block is not printed
    not_carried: tuple[str, ...] = ()  # blocks of items an entry holds and does not carry
    unbacked: tuple[str, ...] = ()  # entries that carry an item the store does not hold on the block the item says
    rulings: int = 0  # the profile's rulings that name a block the extraction holds
    rulings_carried: int = 0  # named in the read-back metadata of the entry that holds the block, or on its manifest row
    rulings_not_carried: tuple[str, ...] = ()  # blocks whose ruling is in neither
    joins: int = 0  # blocks `srd.mend` joined onto the block before them
    joins_carried: int = 0  # whose record names that block and whether the rule or the profile joined them
    joins_wrong: tuple[str, ...] = ()  # blocks whose record says otherwise, or a join the mend did not make
    fuses: int = 0  # pairs the profile's `fuse_ids` and `fuse_wide_ids` rule one table or one picture across a page turn
    fused: Mapping[str, int] = field(default_factory=dict)  # of them, made one entry, by kind
    tables: int = 0  # table entries, each with its file
    tables_back: int = 0  # whose file is there, holds the digest its entry names, and reads back as the entry's cells
    pictures: int = 0  # picture entries that link an image
    pictures_back: int = 0  # whose file is there with the digest its entry names
    no_image: Mapping[str, int] = field(default_factory=dict)  # picture entries with no image, by why
    stray_files: tuple[str, ...] = ()  # table and picture files beside the document that no entry links

    @property
    def clean(self) -> bool:
        return (
            self.same == self.entries == self.read
            and not self.not_found
            and not self.missing
            and not self.doubled
            and not self.purchaser
            and self.in_order
            and not self.rulings_not_carried
            and not self.not_carried
            and not self.unbacked
            and not self.joins_wrong
            and self.tables_back == self.tables
            and self.pictures_back == self.pictures
            and not self.stray_files
        )


def _entry_text(entry: Entry) -> str:
    node = entry.node
    assert node is not None
    if node.kind == "table":
        return "\n".join(" | ".join(row) for row in node.rows)
    return node.text


def _loose(text: str, signs: Sequence[str] = ()) -> str:
    for sign in signs:
        text = text.replace(sign, " ")
    return textnorm.fold(_BRACKETED.sub("", text)).replace("-", "")


def compare_blocks(cal: Calibration, entries: Sequence[Entry]) -> tuple[int, int, int, tuple[str, ...]]:
    """(blocks compared, found exactly, found loosely, not found): each block
    of text an entry names, its own text in the extraction against the
    entry's words, in order. Exactly: folded, with the entry's marks set
    aside. Loosely, only in an entry a repair touched: with hyphens,
    bracketed names, and the profile's signs set aside too, and with the
    ligatures the profile names written out, since a word made
    whole loses a hyphen, a named symbol adds a bracket, and a symbol printed
    as a sign adds the sign where the extraction has a character it could not
    read."""
    compared = exact = loose = 0
    missing: list[str] = []
    signs = tuple(v for v in cal.profile.glyph_signs.values() if v)
    for entry in entries:
        if entry.node is None:
            continue
        for ids, text in _pieces(entry):
            words = text.replace(srd.MARK, " ")
            folded, loosened = textnorm.fold(words), _loose(words, signs)
            at = at_loose = 0
            for block_id in ids:
                own = cal.by_id[block_id].text
                if block_id in cal.splits or (block_id in cal.turned and cal.by_id[block_id].label == "table"):
                    own = "\n".join(" | ".join(row) for row in srd.table_rows(cal, cal.by_id[block_id]))
                want = textnorm.fold(own)
                if not want:
                    continue
                compared += 1
                hit = folded.find(want, at)
                if hit >= 0:
                    exact += 1
                    at = hit + len(want)
                    continue
                if entry.repairs:
                    want_loose = _loose(cal.spelled(own), signs)
                    hit = loosened.find(want_loose, at_loose)
                    if hit >= 0:
                        loose += 1
                        at_loose = hit + len(want_loose)
                        continue
                missing.append(block_id)
    return compared, exact, loose, tuple(missing)


def _pieces(entry: Entry) -> tuple[tuple[tuple[str, ...], str], ...]:
    """(blocks, the entry's text they stand in): the whole entry for its
    blocks, or for a fused table each part's rows, its header row again
    where the part printed it, or the rows it printed its header with in
    other words (`fuse`)."""
    parts = (entry.asset or {}).get("parts") if entry.kind == "table" else None
    if not parts or entry.node is None:
        return ((entry.ids, _entry_text(entry)),)
    rows = entry.node.rows
    out = []
    for p in parts:  # type: ignore[union-attr]
        if "columns" in p:
            k, (start, end) = int(p.get("key_columns", 0)), p["columns"]  # type: ignore[misc]
            widths = p.get("widths") or [end - start] * len(rows)  # type: ignore[union-attr]
            text = "\n".join(" | ".join((*r[:k], *r[start : start + w])) for r, w in zip(rows, widths))
        else:
            lead = tuple(tuple(r) for r in p.get("header_rows", ())) or (rows[:1] if p.get("header_repeated") else ())  # type: ignore[union-attr]
            text = "\n".join(" | ".join(r) for r in (lead + rows[p["rows"][0] : p["rows"][1]]))  # type: ignore[index]
        out.append(((str(p["id"]),), text))
    return tuple(out)


def account(source: Source) -> Counter[str]:
    """Block id -> how many times the file and the manifest hold it: an
    entry's blocks, a picture's lettering, and every listed block. Each block
    of the extraction must be held once."""
    seen: Counter[str] = Counter()
    for entry in source.entries:
        seen.update(entry.ids)
        seen.update(entry.lettering)
    seen.update(x.block_id for x in source.listed)
    return seen


def check(cal: Calibration, source: Source, path: Path) -> Check:
    """The written file read back and compared with the source, the
    extraction, and the book's purchaser's lines."""
    _, entries_read = read(path)
    same = 0
    first_wrong = None
    tables = tables_back = shots = shots_back = 0
    no_image: Counter[str] = Counter()
    table_text: list[str] = []
    for entry, (meta, block) in zip(source.entries, entries_read):
        file_ok = True
        if entry.node is None:
            image = str(entry.asset["file"]) if entry.asset is not None and entry.asset.get("file") else ""
            want: srdmd.Block = ("picture", image, ())
            if image:
                shots += 1
                held = path.parent / image
                file_ok = held.is_file() and hashlib.sha256(held.read_bytes()).hexdigest()[:16] == entry.asset["sha256"]  # type: ignore[index]
                shots_back += file_ok
            else:
                no_image[str(entry.asset.get("why", "")) if entry.asset is not None else "no image: none was asked for"] += 1
        elif entry.node.kind == "table" and entry.asset is not None:
            tables += 1
            want = ("table", str(entry.asset["file"]), ())
            held = path.parent / str(entry.asset["file"])
            text = held.read_text(encoding="utf-8") if held.is_file() else None
            file_ok = text is not None and _digest(text) == entry.asset["sha256"] and read_csv(text) == tuple(tuple(r) for r in entry.node.rows)
            tables_back += file_ok
            if text is not None:
                table_text.append(text)
        else:
            want = (entry.node.kind, entry.node.text, ())
        if want == block and file_ok and meta == parse_meta(meta_line(entry)):
            same += 1
        elif first_wrong is None:
            first_wrong = entry.ids[0]
    linked = {str(e.asset["file"]) for e in source.entries if e.asset is not None and e.asset.get("file")}
    # A crop the picture record holds is kept for a later run, though no entry links it today: it is not stray.
    record = path.parent / ASSETS / "pictures.json"
    if record.is_file():
        linked |= {str(a["file"]) for a in json.loads(record.read_text(encoding="utf-8")).get("pictures", {}).values() if a.get("file")}
    stray = tuple(
        sorted(
            f.relative_to(path.parent).as_posix()
            for sub in ("tables", "pictures")
            if (path.parent / ASSETS / sub).is_dir()
            for f in (path.parent / ASSETS / sub).rglob("*")
            if f.is_file() and f.relative_to(path.parent).as_posix() not in linked
        )
    )
    if first_wrong is None and len(entries_read) != len(source.entries):
        first_wrong = source.entries[len(entries_read)].ids[0] if len(entries_read) < len(source.entries) else "after the last entry"
    compared, exact, loose, not_found = compare_blocks(cal, source.entries)
    seen = account(source)
    every = [b.id for b in cal.book.blocks]
    missing = tuple(i for i in every if seen[i] == 0)
    doubled = tuple(sorted(i for i, n in seen.items() if n > 1))
    accounted = sum(1 for i in every if seen[i] == 1)
    # The file as written, and its words with the Markdown escaping taken out:
    # a backslash before a character of a purchaser's line hides it from the first.
    unescaped = "\n".join(text or "\n".join(" ".join(r) for r in rows) for _, (_, text, rows) in entries_read)
    # A table's cells are in its file, as written and as read back.
    cells = "\n".join(" ".join(row) for text in table_text for row in read_csv(text))
    purchaser = gates.stamp_lines_in(cal, path.read_text(encoding="utf-8") + "\n" + unescaped + "\n" + "\n".join(table_text) + "\n" + cells)
    # A part after a page turn that `fuse` made one with the part before stands in that entry, not at its own node.
    after_turn = {second for _, second in source.fused}
    in_order = source.mended is None or [e.ids[0] for e in source.entries if e.node is not None] == [n.block_id for n in source.mended.comp.nodes if n.block_id not in after_turn]
    carried, beside, not_carried = carried_items(source, entries_read)
    ruled, ruled_carried, ruled_missing = carried_rulings(cal, source, entries_read)
    joins, joins_carried, joins_wrong = carried_joins(cal, source, entries_read)
    return dataclasses.replace(
        Check(
        len(source.entries), len(entries_read), same, first_wrong, compared, exact, loose, not_found, len(every), accounted, missing, doubled, purchaser, in_order,
        len(source.items), carried, beside, not_carried, backed_items(source, entries_read),
    ),
        rulings=ruled,
        rulings_carried=ruled_carried,
        rulings_not_carried=ruled_missing,
        joins=joins,
        joins_carried=joins_carried,
        joins_wrong=joins_wrong,
        fuses=len(cal.profile.fuse_ids) + len(cal.profile.fuse_wide_ids),
        fused=dict(Counter("wide table" if (a, b) in cal.wide else cal.by_id[a].label for a, b in source.fused)),
        tables=tables,
        tables_back=tables_back,
        pictures=shots,
        pictures_back=shots_back,
        no_image=dict(no_image),
        stray_files=stray,
    )


def backed_items(source: Source, entries_read: Sequence[Read]) -> tuple[str, ...]:
    """Entries, by id, that carry an item the store does not hold where the
    item says: a plain item must stand on every block the entry holds, and
    one that names its block on that block, as the written file's own
    metadata gives the blocks."""
    on: dict[str, set[str]] = {}
    for item in source.items:
        on.setdefault(item.block, set()).add(item.text())
    out: list[str] = []
    for meta, _ in entries_read:
        if not meta or not meta.get("tags"):
            continue
        held = held_of(meta)
        for text in meta["tags"]:  # type: ignore[union-attr]
            base, hat, rest = text.partition("^")
            if hat:
                block, _, check = rest.partition("~")
                ok = block in held and f"{base}~{check}" in on.get(block, set())
            else:
                ok = all(text in on.get(b, set()) for b in held)
            if not ok:
                out.append(held[0] if held else "?")
                break
    return tuple(out)


def carried_rulings(cal: Calibration, source: Source, entries_read: Sequence[Read]) -> tuple[int, int, tuple[str, ...]]:
    """(rulings that name a block of the extraction, of them carried, blocks
    of those not carried): each ruling, whole (an override's action, reason,
    and name words; a ruled join's first block; a ruled page and its kind),
    looked for in the read-back record of its block, on the entry the file
    says holds it, or on the block's manifest row. The rulings are taken
    from the profile again, not from the source, so a ruling the source
    dropped or changed is found."""
    on_record: dict[str, list] = {}
    for meta, _ in entries_read:
        held = set(held_of(meta))
        for rec in (meta or {}).get("blocks", ()) or ():  # type: ignore[union-attr]
            if isinstance(rec, dict) and rec.get("id") in held:
                on_record[str(rec["id"])] = list(rec.get("fixes", ()))
    on_row = {x.block_id: [dict(f) for f in x.fixes] for x in source.listed}
    unread = {x.block_id: x.reason for x in source.listed}
    known = {b.id for b in cal.book.blocks}
    total = carried = 0
    missing: list[str] = []
    for block_id, rulings in block_rulings(cal, unread).items():
        if block_id not in known:
            continue
        for ruling in rulings:
            total += 1
            ok = ruling in (on_record[block_id] if block_id in on_record else on_row.get(block_id, []))
            carried += ok
            if not ok:
                missing.append(block_id)
    return total, carried, tuple(dict.fromkeys(missing))


def carried_joins(cal: Calibration, source: Source, entries_read: Sequence[Read]) -> tuple[int, int, tuple[str, ...]]:
    """(joins `srd.mend` made and parts `fuse` fused, of them carried, blocks
    wrong): each block joined onto the one before it is looked for in the
    read-back record of its entry, which must name that block and say whether
    the profile's `fuse_ids`, its `join_ids`, or the rule joined them; a
    record that says a block was joined where no such join was made is wrong
    too."""
    made = {second: first for first, second in source.mended.joined} if source.mended else {}
    made.update({second: first for first, second in source.fused})
    said: dict[str, Mapping[str, object]] = {}
    for meta, _ in entries_read:
        for rec in (meta or {}).get("blocks", ()) or ():  # type: ignore[union-attr]
            if isinstance(rec, dict) and isinstance(rec.get("joined"), dict):
                said[str(rec["id"])] = rec["joined"]
    carried = 0
    wrong: list[str] = []
    for second, first in made.items():
        how = said.get(second)
        by = joined_by(cal, first, second)
        if how is not None and how.get("to") == first and how.get("by") == by:
            carried += 1
        else:
            wrong.append(second)
    wrong.extend(b for b in said if b not in made)
    return len(made), carried, tuple(dict.fromkeys(wrong))


def carried_items(source: Source, entries_read: Sequence[Read]) -> tuple[int, dict[str, int], tuple[str, ...]]:
    """(items carried, items beside the file by why their block is not
    printed, blocks of items not carried): each item of the store looked for
    on the entry the written file says holds its block, read from the file's
    own metadata (`id`, `holds`, `lettering`, `tags`), plain or with its block."""
    holder: dict[str, int] = {}
    carries: list[set[str]] = []
    for n, (meta, _) in enumerate(entries_read):
        for block_id in held_of(meta):
            holder[block_id] = n
        carries.append(set((meta or {}).get("tags", ()) or ()))  # type: ignore[arg-type]
    why = {x.block_id: x.reason for x in source.listed}
    carried = 0
    beside: Counter[str] = Counter()
    missing: list[str] = []
    for item in source.items:
        n = holder.get(item.block)
        if n is None:
            beside[why.get(item.block, "not in the extraction")] += 1
        elif item.text() in carries[n] or item.text(qualify=True) in carries[n]:
            carried += 1
        else:
            missing.append(item.block)
    return carried, dict(beside), tuple(dict.fromkeys(missing))


# --------------------------------------------------------------------------
# Reports: structural, ids and counts only
# --------------------------------------------------------------------------


def _first(ids: Sequence[str], n: int = 5) -> str:
    return "" if not ids else " (" + ", ".join(ids[:n]) + (", ..." if len(ids) > n else "") + ")"


def render(source: Source, found: Check) -> str:
    by_reason = Counter(x.reason for x in source.listed)
    kinds = Counter(e.kind for e in source.entries)
    repairs: Counter[str] = Counter()
    for e in source.entries:
        repairs.update(dict(e.repairs))
    held = sum(len(e.ids) for e in source.entries)
    lettering = sum(len(e.lettering) for e in source.entries)
    marks = sum(e.marks for e in source.entries)
    lines = [
        f"extraction  {source.blocks} block(s); made from " + ", ".join(f"{k} {v}" for k, v in sorted(source.made_from.items())),
        f"file        {len(source.entries)} entr(y/ies) holding {held} block(s) and {lettering} block(s) of lettering inside pictures, by kind: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())),
        "beside it   " + (", ".join(f"{n} {r}" for r, n in sorted(by_reason.items())) or "nothing"),
        "repairs     " + (", ".join(f"{n} {k}" for k, n in sorted(repairs.items())) or "none") + f"; {marks} unreadable run(s) nothing names, printed as {srd.MARK}",
        f"read back   {found.same} of {found.entries} entr(y/ies) are the entry at their place, ids, words and cells; {found.read} in the file" + (f"; first that is not: {found.first_wrong}" if found.first_wrong else ""),
        f"extraction  checked {found.blocks_compared} block(s) of text against their entry: {found.found_exact} found exactly, {found.found_loose} found once hyphens, bracketed names, and signs are set aside, {len(found.not_found)} not found{_first(found.not_found)}",
        f"accounted   {found.accounted} of {found.total} block(s) once, in the file or beside it; {len(found.missing)} in neither{_first(found.missing)}; {len(found.doubled)} more than once{_first(found.doubled)}",
        "purchaser   " + ("no purchaser's line is known for this book" if found.purchaser is None else f"{found.purchaser} purchaser's line(s) found in the written file or its words unescaped"),
    ]
    if source.items or found.items:
        lines.append(
            f"tags        {found.carried} of {found.items} tag item(s) carried by the entry that holds their block; "
            + (", ".join(f"{n} beside the file ({why})" for why, n in sorted(found.beside.items())) or "none beside the file")
            + f"; {len(found.not_carried)} block(s) whose items an entry holds and does not carry{_first(found.not_carried)}"
            + f"; {len(found.unbacked)} entr(y/ies) carrying an item the store does not hold there{_first(found.unbacked)}"
        )
    lines.append(
        f"rulings     {found.rulings_carried} of {found.rulings} profile ruling(s) that name a block carried whole, reason and all, on that block's record in the entry or manifest row that holds it"
        + f"{_first(found.rulings_not_carried)}; the manifest holds every ruling in full"
    )
    lines.append(
        f"joins       {found.joins_carried} of {found.joins} block(s) joined onto the block before them, each named with that block and by rule or ruling; "
        + f"{len(found.joins_wrong)} said otherwise{_first(found.joins_wrong)}"
    )
    made = sum(found.fused.values())
    lines.append(
        f"fused       {made} of {found.fuses} pair(s) the profile rules one across a page turn made one entry"
        + (" (" + ", ".join(f"{n} {k}" for k, n in sorted(found.fused.items())) + ")" if made else "")
        + f"; {found.fuses - made} not, their part after the turn being listed or of another kind"
    )
    lines.append(
        f"assets      {found.tables_back} of {found.tables} table(s) written as CSV beside the file and read back as their entry's cells; "
        + f"{found.pictures_back} of {found.pictures} picture(s) linked to their image, each found by its digest"
        + (f" ({whole} the one picture under the page, as the PDF holds it, its crop beside it; the rest cropped from the page)" if (whole := sum(1 for e in source.entries if e.asset is not None and e.asset.get("crop"))) else ", each cropped from the page")
        + (f" ({painted} with a purchaser's line painted out)" if (painted := sum(1 for e in source.entries if e.asset is not None and e.asset.get("painted"))) else "")
        + "; " + (", ".join(f"{n} with no image ({why})" for why, n in sorted(found.no_image.items())) or "every picture has its image")
        + f"; {len(found.stray_files)} file(s) no entry links{_first(found.stray_files)}"
    )
    if ruled := source.rulings.get("split_rows"):
        into = sum(len(s["cells"][0][2]) for s in ruled)  # type: ignore[union-attr,index]
        lines.append(f"split rows  {len(ruled)} row(s) of the extraction's tables read as the {into} printed rows they hold, as the profile rules")  # type: ignore[arg-type]
    turned = [e.ids[0] for e in source.entries if e.asset is not None and e.asset.get("turned")]
    if turned:
        tables = sum(1 for e in source.entries if e.kind == "table" and e.asset is not None and e.asset.get("turned"))
        lines.append(
            f"turned      {len(turned)} table(s) and picture(s) printed turned on the page, read upright{_first(turned)}; "
            + f"the cells of {tables} table(s) are the extraction's, read off a turned page, and are not checked against the page"
        )
    layered = [e for e in source.entries if e.asset is not None and e.asset.get("layers")]
    if layered:
        lines.append(f"layers      {sum(len(e.asset['layers']) for e in layered)} picture(s) as the PDF holds them, beside the crops of {len(layered)} picture(s)")  # type: ignore[index]
    if not found.in_order:
        lines.append("order       the printed entries do not stand in the order of the mended composition")
    if m := source.mended:
        lines.append(
            f"not mended  {len(m.unfinished)} paragraph(s) end with no sentence end and go on in nothing the rule finds, marked unfinished; "
            f"{m.words_left} word(s) broken at a line's end left as they are, {m.ordinals_left} figure(s) left apart from a raised ending"
        )
    if source.grid_mismatch:
        lines.append(f"grid        {len(source.grid_mismatch)} table(s) whose cells, read from the text, do not make the extraction's rows and columns{_first(source.grid_mismatch)}")
    if source.miscounted:
        lines.append(f"miscounted  {len(source.miscounted)} block(s) whose marks do not count out against their unreadable runs: no symbol in them is printed by name{_first(source.miscounted)}")
    lines.append("not done    tags only as the stores hold them, none made here; headings in two levels only (display and body-size), since heading ranks are not built; a picture is cropped from the page, not taken from its image stream, and a purchaser's line drawn as pixels cannot be seen")
    return "\n".join(lines)


def placed(source: Source) -> dict[str, audit.Placed]:
    """Where each block of the extraction went, for the audit a run writes
    (D111): the entry that prints it, with the entry's tags and the rulings
    on the block, or why it is only listed."""
    out: dict[str, audit.Placed] = {}
    for row in source.listed:
        rulings = tuple(f"ruling {ruling_name(f)}" for f in row.fixes)
        out[row.block_id] = audit.Placed(f"{audit.SOURCE}:listed", f"listed: {row.reason}", rulings, f"listed: {row.reason}")
    for entry in source.entries:
        fixes = {str(r["id"]): tuple(f"ruling {ruling_name(f)}" for f in r.get("fixes", ())) for r in entry.blocks}  # type: ignore[union-attr]
        held = (*entry.ids, *(i for i in entry.lettering if i not in entry.ids))
        for n, block_id in enumerate(held):
            part = "" if len(held) == 1 else f", block {n + 1} of {len(held)}"
            name = entry.kind.replace("_", " ") + (f" {n + 1}/{len(held)}" if len(held) > 1 else "")
            out[block_id] = audit.Placed(
                f"{audit.SOURCE}:{entry.kind}", f"entry {entry.ids[0]}{part}", (*entry.tags, *fixes.get(block_id, ())), name
            )
    return out


def manifest(source: Source, found: Check) -> dict:
    """What stands beside the file, and what the checks found: ids, counts,
    pages, and boxes. No words of the book."""
    m = source.mended
    return {
        "version": VERSION,
        "book": source.book,
        "extraction": source.extraction,
        "made_from": dict(source.made_from),
        "blocks": source.blocks,
        "entries": len(source.entries),
        "listed": [{"id": x.block_id, "page": x.page, "box": list(x.box), "reason": x.reason, **({"fixes": [dict(f) for f in x.fixes]} if x.fixes else {})} for x in source.listed],
        "rulings": dict(source.rulings),
        "joined": [list(pair) for pair in m.joined] if m else [],
        "unfinished": list(m.unfinished) if m else [],
        "words_left": m.words_left if m else 0,
        "ordinals_left": m.ordinals_left if m else 0,
        "grid_mismatch": list(source.grid_mismatch),
        "miscounted": list(source.miscounted),
        "check": {
            "entries": found.entries,
            "read": found.read,
            "same": found.same,
            "first_wrong": found.first_wrong,
            "blocks_compared": found.blocks_compared,
            "found_exact": found.found_exact,
            "found_loose": found.found_loose,
            "not_found": list(found.not_found),
            "total": found.total,
            "accounted": found.accounted,
            "missing": list(found.missing),
            "doubled": list(found.doubled),
            "purchaser_lines_found": found.purchaser,
            "in_order": found.in_order,
            "tag_items": found.items,
            "tag_items_carried": found.carried,
            "tag_items_beside": dict(found.beside),
            "tag_items_not_carried": list(found.not_carried),
            "tag_items_unbacked": list(found.unbacked),
            "rulings": found.rulings,
            "rulings_carried": found.rulings_carried,
            "rulings_not_carried": list(found.rulings_not_carried),
            "joins": found.joins,
            "joins_carried": found.joins_carried,
            "joins_wrong": list(found.joins_wrong),
            "fuses": found.fuses,
            "fused": dict(found.fused),
            "tables": found.tables,
            "tables_back": found.tables_back,
            "pictures": found.pictures,
            "pictures_back": found.pictures_back,
            "no_image": dict(found.no_image),
            "stray_files": list(found.stray_files),
            "clean": found.clean,
        },
    }
