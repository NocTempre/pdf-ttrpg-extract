"""A build's composition laid out as a PDF, from settings given to it.

`lay_out` is the one way a build is written as a PDF. What it draws is
decided by its parameters, never by the kind of build:

- `design`: the book's design (`design.read`), or None for the plain layout
  (a letter page, one column, a serif).
- `pdf`: the book's PDF, which lends the design its font programs and its
  furniture (`designkit.take`); only the file the stream was read from, by
  its digest. Without it the design is set in named faces with no furniture.
- `art`: "none", or "kept": the pictures of the book whose caption is
  printed, or both passages around them, from the crops the `source` step
  stored for this extraction (digest-checked; a purchaser's line painted out).
- `furniture`: in the design, its furniture, running heads and folios; when
  False, the plain foot line in their place.
- `columns`: columns to an upright page; by default the design's, or one.

Every type is judged against the ground it is printed on as drawn, not as
the book holds it: furniture the PDF does not lend, or the build does not
ask for, leaves its type on the bare page (`design.as_drawn`).

The written file is checked here, so no caller can skip it: every node
placed once inside the frame, its words read back, every page searched for
a purchaser's line, no font no step chose, and every kept picture drawn.

`preview` is the same layout of as few nodes as fill its first pages,
drawn as pictures, each beside the book's page it begins with: what a
person setting up a build looks at before the whole build is run.

`Settings` is how a build asks for these, apart from what it prints (the
sort's `Recipe`): the export command's `--layout`, a build record's
`layout`, and the Build tab's choices (D147). `unready` says what a book
lacks for them; a build asked for with settings that have no data behind
them for a book is refused, never laid out otherwise.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import design as designs
from . import designkit, gates, paths, srd, srdpdf
from .calibration import Calibration

Art = Literal["none", "kept"]
ARTS: tuple[Art, ...] = ("none", "kept")

DESIGNS: Mapping[str, str] = {
    "plain": "a letter page in a serif, one column",
    "book": "the book's own page, frame, columns, type and colours, with its fonts and furniture taken from its PDF",
}
"""How a build is laid out (`Settings.design`)."""
ART_WORDS: Mapping[str, str] = {
    "none": "no pictures",
    "kept": "the book's pictures whose caption, or both passages around them, are printed, from the crops the source step made",
}
"""Which of the book's pictures a build prints (`Settings.art`)."""
MOST_COLUMNS = 3


@dataclass(frozen=True)
class Settings:
    """How a build is laid out (D147): the design, its art, its furniture
    and its columns. The plain layout draws no furniture, so `furniture`
    is held True there, and one plain column is no setting at all."""

    design: str = "plain"
    art: str = "none"
    furniture: bool = True
    columns: int | None = None  # None: the design's, or one

    @classmethod
    def of(cls, held: Mapping | str | None) -> Settings:
        """From a build record, the Build tab or `--layout`: a mapping, the
        word plain or book, its settings as JSON, or None (plain). Anything
        else is refused, with why."""
        if held is None:
            return PLAIN
        if isinstance(held, str):
            text = held.strip()
            if text in DESIGNS:
                return cls(design=text)
            try:
                held = json.loads(text)
            except ValueError:
                raise ValueError(f"a layout is plain, book, or its settings as JSON, not {text[:40]!r}") from None
        if not isinstance(held, Mapping):
            raise ValueError("a layout's settings are a mapping of design, art, furniture and columns")
        if unknown := sorted(set(held) - {"design", "art", "furniture", "columns"}):
            raise ValueError(f"no such layout setting: {', '.join(map(str, unknown))[:60]}")
        laid, art, furniture, columns = held.get("design", "plain"), held.get("art", "none"), held.get("furniture", True), held.get("columns")
        if laid not in DESIGNS:
            raise ValueError(f"a layout's design is one of {', '.join(DESIGNS)}")
        if art not in ART_WORDS:
            raise ValueError(f"a layout's art is one of {', '.join(ART_WORDS)}")
        if not isinstance(furniture, bool):
            raise ValueError("a layout's furniture is true or false")
        if columns is not None and (isinstance(columns, bool) or not isinstance(columns, int) or not 1 <= columns <= MOST_COLUMNS):
            raise ValueError(f"a layout's columns are 1 to {MOST_COLUMNS}, or none for the design's own")
        if laid == "plain" and columns == 1:
            columns = None
        return cls(laid, art, furniture or laid == "plain", columns)

    def settings(self) -> dict:
        """As a build record and `--layout` hold them."""
        return dataclasses.asdict(self)

    def tag(self) -> str:
        """A short name for a build's files, '' for the plain layout, so
        builds laid out otherwise do not overwrite each other's files."""
        parts = [*(["book"] if self.design == "book" else []), *(["art"] if self.art == "kept" else []), *(["bare"] if not self.furniture else []), *([f"{self.columns}col"] if self.columns else [])]
        return "-".join(parts)

    def describe(self) -> str:
        """In words, after a build's title; '' for the plain layout."""
        said = [*(["in the book's design"] if self.design == "book" else []), *(["with its pictures"] if self.art == "kept" else []), *(["without its page furniture"] if not self.furniture else []), *([f"in {self.columns} column{'s' if self.columns > 1 else ''}"] if self.columns else [])]
        return ", ".join(said)


PLAIN = Settings()


def unready(cal: Calibration, root: Path, settings: Settings) -> str:
    """What the book lacks for these settings, or '': the design is read
    from the stream of this extraction; kept art needs the crops the source
    step stored for it."""
    from . import pictures

    if settings.design == "book":
        read, why = read_design(cal, root)
        if read is None:
            return f"its design is not read: {why}"
    if settings.art == "kept":
        record = paths.source_dir(root, cal.book.book) / "assets" / pictures.RECORD
        held = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        if held.get("extraction") != cal.book.extraction_id:
            return "its pictures are not cropped for this extraction: the source step crops them, with the book's PDF"
    return ""


NO_CROP = "no crop is stored for this extraction: run source with the book's PDF first"
NOT_AMONG_KEPT = "neither its caption nor both passages around it are printed"
PART = "part of a picture fused across a page turn: printed with its first part"


@dataclass(frozen=True)
class Kept:
    """The pictures a build prints and those it leaves out."""

    after: Mapping[str, tuple[srd.Unit, ...]] = field(default_factory=dict)  # node id -> pictures printed after it ('' before the first)
    images: Mapping[str, bytes] = field(default_factory=dict)  # file name -> bytes
    left_out: Mapping[str, str] = field(default_factory=dict)  # picture block id -> why
    painted: int = 0  # purchaser's lines painted out of the crops printed

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(u.node_ids[0] for units in self.after.values() for u in units)


@dataclass(frozen=True)
class Built:
    """What `lay_out` wrote and what the checks of the written file found."""

    out: Path
    layout: srd.Layout
    placed: srd.Placement
    back: srd.ReadBack
    texts: tuple[str, ...]  # each page's text inside the frame
    purchaser_lines: int | None  # found on any page, every word read; None when the book has none to look for
    strays: tuple[str, ...]  # fonts of the file no step chose
    art_drawn: int
    kept: Kept
    sheet: designkit.Sheet | None
    report: Mapping[str, object]
    moved: tuple[str, ...] | None = None  # as printed: the units not drawn where the book prints them (`_moved`); None in a layout of its own
    unheld_faults: tuple[str, ...] = ()  # as printed: units with no place in the book (a replacement) outside the frame or their column, or over another
    pushed: tuple[str, ...] = ()  # as printed: units of a converted page drawn lower down their column than the book prints them

    @property
    def clean(self) -> bool:
        """Nothing lost, twice, outside its frame or its column, over anything
        else, unread, astray, stray or unpainted: every gate of the written
        file. As printed, the book's own places are the gate in place of the
        frame, the columns and overlaps (a book prints past its frame, and
        runs text around a picture): every unit drawn where the book prints
        it, on the page laid out from that page, and no page spilled; and a
        unit the book gives no place (a replacement) kept to the frame, its
        column and its room as in a layout of its own."""
        layout, placed, back = self.layout, self.placed, self.back
        if self.moved is not None:
            return (
                not layout.failures
                and placed.placed_once == placed.nodes
                and not self.moved
                and not self.unheld_faults
                and not layout.spill
                and not placed.rows_wrong
                and not back.words_astray
                and back.text_found == back.text_nodes
                and back.cells_found == back.cells
                and not self.purchaser_lines
                and not self.strays
            )
        return (
            not layout.failures
            and placed.placed_once == placed.nodes
            and not placed.rows_wrong
            and not placed.outside
            and not placed.off_column
            and not placed.overlaps
            and not back.words_astray
            and back.text_found == back.text_nodes
            and back.cells_found == back.cells
            and not self.purchaser_lines
            and not self.strays
            and self.art_drawn == len(self.kept.ids)
        )


PITCH_TOLERANCE = 0.3  # points a node's printed line step may differ from its role's and be set in the role's

_FIXED_SPACES = ((1.0, "\u2003"), (0.5, "\u2002"), (1 / 3, "\u2004"), (0.25, "\u2005"), (1 / 6, "\u2006"), (0.1, "\u200a"))
"""The spaces the layout engine sets as a share of an em, whatever the font (measured)."""


def fixed_gap(points: float, size: float) -> str:
    """Fixed spaces as near `points` wide at `size` as a few of them come: the room between a bullet and its item's text."""
    import itertools

    want = max(0.0, points / size)
    whole = max(0, int(want) - 1)  # whole ems first; the rest from the finer spaces
    want -= whole
    best = (want, "")
    for counts in itertools.product(range(3), range(2), range(3), range(2), range(2), range(5)):
        em = sum(n * share for n, (share, _c) in zip(counts, _FIXED_SPACES))
        if abs(em - want) < best[0]:
            best = (abs(em - want), "".join(c * n for n, (_s, c) in zip(counts, _FIXED_SPACES)))
    return "\u2003" * whole + best[1]


def _as_printed(cal: Calibration, comp: srd.Composition, design: designs.Design, kit, got, kept, splits, report: dict, baselines: Mapping[str, Sequence[tuple[float, float]]], corrections: Mapping[str, Correction] = {}):
    """(`comp`, `kept`, `splits`) set as the book prints each node
    (`designkit.printed`): its size, colour and line step where its role's
    are not the book's; set in the middle or to the right where the book
    sets it so; its bullet and the room after it; each line that stands in
    from the node's others set in by fixed spaces; words the page clips away
    or prints as a folio taken out. A picture printed after a node left
    with no words comes after the node before it."""
    import dataclasses

    def size_of(n: srd.Node) -> float:
        kind = design.types.get(design.role(n.kind, n.block_id)) or design.types.get("body")
        return n.look[0] if n.look else (kind.size if kind else 10.0)

    def own(n: srd.Node) -> srd.Node:
        look = got.looks.get(n.id)
        role = design.role(n.kind, n.block_id)
        kind = design.types.get(role) or design.types.get("body")
        share = design.spaces[role][0] if role in design.spaces else design.leading
        size = look[0] if look else (kind.size if kind else 0.0)
        step = _pitch(baselines.get(n.id, ()))
        pitch = step if step and abs(step - share * size) > PITCH_TOLERANCE else 0.0
        fix = corrections.get(n.id)
        if fix is not None and fix.pitch:
            pitch = round((pitch or share * size) + fix.pitch, 2)  # what a comparison with the book found still to move
        return dataclasses.replace(n, look=look, pitch=pitch) if look or pitch else n

    # Every line begins where the book prints it (`_indents`), so none is set in the middle or to the right of its column.
    # A replacement is set by its role's rules where it is set: its catalog page's lines are not its lines here.
    comp = dataclasses.replace(comp, nodes=tuple(n if n.stands_for else dataclasses.replace(own(n), align="left") for n in comp.nodes))
    listed = design.types.get("list") or design.types.get("body")
    program = next(iter(kit.programs.get(listed.font, [])), None) if listed is not None else None

    def gap(lead: str) -> str:
        """The room from the bullet to the hang, in fixed spaces; a space where the design has no hang."""
        if not design.hang or listed is None or program is None:
            return " "
        if lead.endswith(" "):
            return ""  # a number printed with its space
        return fixed_gap(design.hang - program.engine().text_length(lead, fontsize=listed.size), listed.size) or " "

    inserts: dict[str, list[tuple[int, str]]] = {k: [(0, lead + gap(lead))] for k, lead in got.leads.items()}
    nodes = {n.id: n for n in comp.nodes}
    indents = _indents(cal, comp, design, got.starts, got.leads, baselines)
    for k, lines in indents.items():
        if nodes[k].stands_for:
            continue
        for offset, points in lines:
            room = fixed_gap(points, size_of(nodes[k]))
            if room:
                inserts.setdefault(k, []).append((offset, room))
    order = [n.id for n in comp.nodes]
    comp, splits = _as_printed_text(comp, inserts, got.furniture, splits)
    kept_ids = {n.id for n in comp.nodes}
    emptied = sorted(set(order) - kept_ids)
    if emptied and kept.after:
        earlier, last_kept = {}, None
        for ident in order:
            if ident in kept_ids:
                last_kept = ident
            else:
                earlier[ident] = last_kept
        after: dict = {}
        for k, v in kept.after.items():
            to = k if k in kept_ids or k not in earlier else (earlier[k] or "")
            after[to] = (*after.get(to, ()), *v) if to in after else v
        kept = dataclasses.replace(kept, after=after)
    report["printed_text"] = {
        "leads": len(got.leads), "furniture_cut": sum(len(v) for v in got.furniture.values()), "emptied": emptied[:20], "emptied_count": len(emptied),
        "looks": sum(1 for n in comp.nodes if n.look), "pitches": sum(1 for n in comp.nodes if n.pitch),
        "lines_set_in": sum(len(v) for v in indents.values()),
    }
    # Words the page clips away that the extraction read: taken out where found, and named where not (GOTCHAS).
    report["unseen"] = {"letters_cut": sum(got.unseen.values()), "nodes": len(got.unseen), "letters_left": sum(got.unseen_left.values()), "left_in": sorted(got.unseen_left)[:20]}
    return comp, kept, splits


def _as_printed_text(comp: srd.Composition, inserts: Mapping[str, Sequence[tuple[int, str]]], furniture: Mapping[str, Sequence[tuple[int, int]]], splits: Mapping[str, Sequence[tuple[int, int, bool]]]):
    """(`comp`, `splits`) with each node's `inserts` (offset, text) put in
    its text (a bullet and the room after it; the room a printed line stands
    in by) and the words of `furniture` taken out, every offset moved with
    them: a line, a part or an emphasis that begins at an insert begins with
    it. A node left with no words is no node."""
    import dataclasses

    out, moved = [], dict(splits)
    for n in comp.nodes:
        cut = []
        for s, e in sorted(furniture.get(n.id, ())):
            while e < len(n.text) and n.text[e].isspace():
                e += 1  # the space after the words goes with them
            if cut and s < cut[-1][1]:
                cut[-1] = (cut[-1][0], max(cut[-1][1], e))
            else:
                cut.append((s, e))
        put = sorted(inserts.get(n.id, ()))
        if not cut and not put:
            out.append(n)
            continue

        def at(offset: int, with_insert: bool = False) -> int:
            """`offset` in the text as printed: less what was cut before it, after what was put before it
            (and at it, `with_insert`)."""
            gone = sum(min(e, offset) - s for s, e in cut if s < offset)
            added = sum(len(t) for p, t in put if p < offset or (with_insert and p == offset))
            return offset - gone + added

        text, pieces, last = n.text, [], 0
        marks = sorted({*(s for s, _e in cut), *(e for _s, e in cut), *(p for p, _t in put), 0, len(text)})
        for a, b in zip(marks, marks[1:]):
            pieces += [t for p, t in put if p == a]
            if not any(s <= a < e for s, e in cut):
                pieces.append(text[a:b])
        pieces += [t for p, t in put if p == len(text) and len(text) not in marks[:-1]]
        text = "".join(pieces)
        inside = lambda o: not any(s <= o < e for s, e in cut)  # noqa: E731
        if not text.strip():
            moved.pop(n.id, None)
            continue  # nothing of it is seen on the page: no node
        out.append(
            dataclasses.replace(
                n,
                text=text,
                emphasis=tuple((at(s, True), at(e), f) for s, e, f in n.emphasis if inside(s)),
                breaks=tuple((at(o), h) for o, h in n.breaks if inside(o) and 0 < at(o) < len(text)),
                keep=tuple((at(s), at(e)) for s, e in n.keep if inside(s) and at(e) > at(s)),  # what is set unbroken moves with its words
            )
        )
        if n.id in moved:
            moved[n.id] = tuple((at(o), k, h) for o, k, h in moved[n.id])
    return dataclasses.replace(comp, nodes=tuple(out)), moved


INDENT_MIN = 1.5  # points a printed line may stand in from where its node's lines begin and be set there


LINE_MATCH = 6.0  # points a run's foot may stand from a line's baseline and be that line's


def _indents(cal: Calibration, comp: srd.Composition, design: designs.Design, starts: Mapping[str, Sequence[tuple[int, int, float, float]]], leads: Mapping[str, str], book_lines: Mapping[str, Sequence[tuple[float, float]]] = {}) -> dict[str, list[tuple[int, float]]]:
    """Node id -> (offset, points) of each printed line that stands in from
    where the layout begins the node's lines in that span: the span's own
    left edge, or its column's (as `_held`): no role's hang is set as
    printed. A list item's lines after its first, a line around a picture,
    a first line set in, a line set in the middle or to the right of its
    column."""
    out: dict[str, list[tuple[int, float]]] = {}
    for n in comp.nodes:
        lines = starts.get(n.id)
        block = cal.by_id.get(n.block_id)
        if not lines or block is None:
            continue
        seen_span: set[int] = set()
        printed = book_lines.get(n.id, ()) if n.span == 0 else ()
        for offset, k, left, foot in lines:
            if k == n.span and printed:
                near = min(printed, key=lambda bl: abs(bl[0] - foot))
                if abs(near[0] - foot) <= LINE_MATCH:
                    left = near[1]  # the first letter's edge, as the book's reader measures it: a run can begin with a space
            span = block.spans[k] if k < len(block.spans) else None
            if span is None:
                continue
            col_left, _right, across = _room(cal, design, span.page, span.bbox)
            base = span.bbox.x0 if not across and abs(span.bbox.x0 - col_left) > 1.0 else col_left
            first = k not in seen_span
            seen_span.add(k)
            want = base
            if left - want > INDENT_MIN:
                out.setdefault(n.id, []).append((offset, left - want))
    return out


def _room(cal: Calibration, design: designs.Design, page: int, box) -> tuple[float, float, bool]:
    """(left, right, across) of where the book sets a block of `page` whose
    box is `box`: its column, or the frame where it stands in two columns."""
    frame = design.frame(cal.folio(page) % 2)
    width = (frame[2] - frame[0] - (design.columns - 1) * design.gutter) / design.columns
    lefts = [frame[0] + k * (width + design.gutter) for k in range(design.columns)]
    if design.columns > 1 and box.x1 > lefts[0] + width + design.gutter / 2 and box.x0 < lefts[1] - design.gutter / 2:
        return frame[0], frame[2], True
    k = min(range(design.columns), key=lambda k: abs(box.x0 - lefts[k]))
    return lefts[k], lefts[k] + width, False


def _expand_codes(nodes: Sequence[srd.Node], codes: Mapping[str, str]) -> tuple[list[srd.Node], dict[str, list[tuple[int, int, str]]]]:
    """`nodes` with each code of the profile's `codes` the book's file
    printed unexpanded written as the label it stands for, every offset
    after it moved with it; and node id -> (start, end, label) of each label
    put in, for its font to be found (`_label_fonts`)."""
    import dataclasses

    out: list[srd.Node] = []
    put: dict[str, list[tuple[int, int, str]]] = {}
    pattern = re.compile("|".join(re.escape(c) for c in sorted(codes, key=len, reverse=True))) if codes else None
    for n in nodes:
        found = list(pattern.finditer(n.text)) if pattern is not None and n.text else []
        if not found:
            out.append(n)
            continue
        pieces, at, shifts, labels = [], 0, [], []
        added = 0
        for m in found:
            label = codes[m.group()]
            pieces += [n.text[at : m.start()], label]
            labels.append((m.start() + added, m.start() + added + len(label), label))
            shifts.append((m.start(), m.end(), len(label) - (m.end() - m.start())))
            added += shifts[-1][2]
            at = m.end()
        pieces.append(n.text[at:])

        def moved(o: int) -> int:
            out = o
            for s, e, d in shifts:
                if e <= o:
                    out += d
                elif s < o:
                    out -= o - s  # inside a code: where its label begins
            return out

        out.append(
            dataclasses.replace(
                n,
                text="".join(pieces),
                emphasis=tuple((moved(s), moved(e), f) for s, e, f in n.emphasis),
                breaks=tuple((moved(o), h) for o, h in n.breaks),
                keep=tuple((moved(s), moved(e)) for s, e in n.keep),
            )
        )
        put[n.id] = labels
    return out, put


def _label_fonts(nodes: Sequence[srd.Node], put: Mapping[str, Sequence[tuple[int, int, str]]]) -> list[srd.Node]:
    """`nodes` with each label `_expand_codes` put in set in the font the
    book sets the same words in most often elsewhere, where it sets them
    apart from their role's font."""
    import dataclasses

    if not put:
        return list(nodes)
    seen: dict[str, Counter[str]] = {}
    for n in nodes:
        for s, e, f in n.emphasis:
            seen.setdefault(n.text[s:e].strip(), Counter())[f] += 1
    out = []
    for n in nodes:
        labels = put.get(n.id)
        if labels:
            extra = tuple((s, e, seen[label].most_common(1)[0][0]) for s, e, label in labels if label in seen and not any(a < e and s < b for a, b, _f in n.emphasis))
            n = dataclasses.replace(n, emphasis=tuple(sorted((*n.emphasis, *extra))))
        out.append(n)
    return out


def _split(cal: Calibration, comp: srd.Composition, splits: Mapping[str, Sequence[tuple[int, int, bool]]], whole: Collection[str] = ()) -> tuple[srd.Composition, dict[str, str]]:
    """(`comp` with each node of `splits` made a node a span of its block, the
    last part's id by the node's id): each part its own words, emphasis and
    breaks, its span, and the page that prints it, unless the node is set on
    another page than its block's (a replacement), which keeps it. A part
    after a broken word ends the part before with its hyphen. A node of
    `whole` (a page flowed again) is not parted where it goes on on the same
    page: the book's line ends there, and the frame's rules say where the
    line goes."""
    import dataclasses

    out: list[srd.Node] = []
    last: dict[str, str] = {}
    for n in comp.nodes:
        cuts = splits.get(n.id)
        if not cuts:
            out.append(n)
            continue
        block = cal.by_id[n.block_id]
        moved = n.page != block.page
        if n.id in whole and not moved:
            kept, joined, was = [], list(n.breaks), block.spans[0].page
            for at, span, hyphen in cuts:
                if block.spans[span].page == was:
                    joined.append((at, hyphen))  # goes on on the same page: a line end, not a part
                else:
                    kept.append((at, span, hyphen))
                was = block.spans[span].page
            cuts = tuple(kept)
            n = dataclasses.replace(n, breaks=tuple(sorted(set(joined))))
            if not cuts:
                out.append(n)
                continue
        bounds = [(0, 0, False), *cuts, (len(n.text), -1, False)]
        for i, ((start, span, _h), (end, _s, hyphen)) in enumerate(zip(bounds, bounds[1:])):
            text = n.text[start:end].rstrip() + ("-" if hyphen and end < len(n.text) else "")
            part = dataclasses.replace(
                n,
                id=n.id if i == 0 else f"{n.id}~s{i}",
                text=text,
                page=n.page if moved else block.spans[span].page,
                span=span,
                opens=n.opens and i == 0,
                emphasis=tuple((max(s, start) - start, min(e, end) - start, f) for s, e, f in n.emphasis if s < end and e > start),
                breaks=tuple((o - start, h) for o, h in n.breaks if start < o < end),
                keep=tuple((max(s, start) - start, min(e, end) - start) for s, e in n.keep if s < end and e > start),
            )
            out.append(part)
            last[n.id] = part.id
    return dataclasses.replace(comp, nodes=tuple(out)), last


def _baselines(pdf: Path, cal: Calibration, nodes: Sequence[srd.Node], design: designs.Design | None = None) -> dict[str, list[tuple[float, float]]]:
    """Node id -> (baseline, left) of each line the book prints of it, top
    down, on the page and in the span it is laid out from: each line's
    first span's origin and the left edge of its first letter, of the
    lines whose middle stands in the span's box. A baseline does not move
    with the letters a line begins with, as the middle of their ink does;
    a left edge is the letter's, not a space's before it."""
    import pymupdf

    out: dict[str, float] = {}
    lines: dict[int, list] = {}
    furniture: dict[int, list] = {}  # the folio or running head a block's box can hold: no line of the block
    for f in cal.book.blocks:
        if f.label in ("page_header", "page_footer"):
            for s in f.spans:
                furniture.setdefault(s.page, []).append(s.bbox)
    places = [*design.heads, *design.folios] if design is not None else []  # where the design prints them, read into a block or not

    def at_furniture(page: int, box) -> bool:
        mx, my = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        side = cal.folio(page) % 2
        return any(f.x0 - 1 <= mx <= f.x1 + 1 and f.top - 1 <= my <= f.bottom + 1 for f in furniture.get(page, ())) or any(
            p.parity == side and p.box[0] - 2 <= mx <= p.box[2] + 2 and p.box[1] - 2 <= my <= p.box[3] + 2 for p in places
        )
    with pymupdf.open(str(pdf)) as doc:
        for n in nodes:
            block = cal.by_id.get(n.block_id)
            if n.kind == "table" or block is None or n.span >= len(block.spans):
                continue
            span = block.spans[n.span]
            if span.page != n.page or not 1 <= span.page <= doc.page_count:
                continue
            if span.page not in lines:
                lines[span.page] = [
                    (ln["bbox"], ln["spans"][0]["origin"][1], next(c["bbox"][0] for s in ln["spans"] for c in s["chars"] if not c["c"].isspace()))
                    for b in doc[span.page - 1].get_text("rawdict")["blocks"]
                    for ln in b.get("lines", ())
                    if any(not c["c"].isspace() for s in ln["spans"] for c in s["chars"])
                    and not at_furniture(span.page, ln["bbox"])
                ]
            b = span.bbox
            mine = sorted({(round(base, 2), round(left, 2)) for box, base, left in lines[span.page] if b.x0 - 1 <= (box[0] + box[2]) / 2 <= b.x1 + 1 and b.top - 1 <= (box[1] + box[3]) / 2 <= b.bottom + 1})
            if mine:
                out[n.id] = mine
    return out


def _pitch(lines: Sequence[tuple[float, float]]) -> float:
    """The median step from one baseline to the next, of two lines or more; 0 for one."""
    steps = sorted(b - a for (a, _l), (b, _r) in zip(lines, lines[1:]) if b - a > 0.5)
    return round(steps[len(steps) // 2], 2) if steps else 0.0


def _baseline_offsets(sheet, nodes: Sequence[srd.Node]) -> dict[str, float]:
    """Node id -> points from the top of the node's first line box to that
    line's baseline, as the layout engine sets the node's role (and look)."""
    import dataclasses
    import io

    import pymupdf

    probes: dict[tuple, float | None] = {}
    out: dict[str, float] = {}
    for n in nodes:
        if n.kind == "table" or not n.text:
            continue
        key = (n.kind, sheet.setter.role(n), n.look)
        if key not in probes:
            probe = dataclasses.replace(n, id="probe", text="Hxg", emphasis=(), breaks=(), align="", opens=False)
            story = pymupdf.Story(html=f"<body>{srd.node_html(probe, setter=sheet.setter)}</body>", user_css=sheet.css, archive=sheet.archive())
            held = io.BytesIO()
            writer = pymupdf.DocumentWriter(held)
            device = writer.begin_page(pymupdf.Rect(0, 0, 600, 600))
            story.place(pymupdf.Rect(0, 0, 600, 600))
            story.draw(device)
            writer.end_page()
            writer.close()
            with pymupdf.open("pdf", held.getvalue()) as doc:
                spans = [s for b in doc[0].get_text("dict")["blocks"] for ln in b.get("lines", ()) for s in ln["spans"] if s["text"].strip()]
            probes[key] = spans[0]["origin"][1] if spans else None
        if probes[key] is not None:
            out[n.id] = probes[key]
    return out


def _panels(pdf: Path, cal: Calibration, comp: srd.Composition, units: Sequence[srd.Unit], design: designs.Design, held: Mapping[str, srdpdf.Held]) -> tuple:
    """Each shape the book draws behind its blocks (`designkit.panels`),
    with the unit it belongs to: the smallest whose printed box it holds the
    middle of, or that holds its middle (a band behind a heading, a table's
    rules); the top left corner the unit is printed at, as the layout
    measures it (`Held`). A shape that belongs to none is drawn where the
    book prints it, on the page laid out from that page."""
    pages = sorted({n.page for n in comp.nodes})
    found = designkit.panels(pdf, design, cal, pages)
    if not found:
        return ()
    nodes = {n.id: n for n in comp.nodes}
    art = {srd.art_id(b.id): b for b in cal.book.blocks if b.label == "picture"}
    boxes: dict[int, list] = {}
    for unit in units:
        first = unit.node_ids[0]
        h = held.get(first)
        if h is None or h.top is None:
            continue
        node = nodes.get(first)
        block = art.get(first) if node is None else cal.by_id.get(node.block_id)
        if block is None:
            continue
        span = block.spans[node.span] if node is not None and node.span < len(block.spans) else block.spans[0]
        if node is not None and span.page != node.page:
            continue
        frame = design.frame(cal.folio(span.page) % 2)
        width = (frame[2] - frame[0] - (design.columns - 1) * design.gutter) / design.columns
        left = frame[0] if h.wide else h.left if h.left is not None else frame[0] + (h.column or 0) * (width + design.gutter)
        element = srd.chunk_id(first, 0) if unit.kind == "table" else first
        if unit.kind == "picture":
            left = span.bbox.x0  # a picture is placed at its own left edge
        boxes.setdefault(span.page, []).append((span.bbox, element, left, h.top))
    out = []
    for page, pieces in found.items():
        for piece in pieces:
            x0, y0, x1, y1 = piece.rect
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            owners = [
                (b.width * b.height, element, left, top)
                for b, element, left, top in boxes.get(page, ())
                if (x0 - 1 <= (b.x0 + b.x1) / 2 <= x1 + 1 and y0 - 1 <= (b.top + b.bottom) / 2 <= y1 + 1) or (b.x0 - 1 <= mx <= b.x1 + 1 and b.top - 1 <= my <= b.bottom + 1)
            ]
            if owners:
                _area, element, left, top = min(owners, key=lambda o: o[0])
                out.append(designkit.Panel(piece, element, left, top))
            elif boxes.get(page):
                # Where the book prints it, on the page laid out from its page: the page its first unit is drawn on.
                out.append(designkit.Panel(piece, boxes[page][0][1], moves=False))
    return tuple(out)


@dataclass(frozen=True)
class Correction:
    """Points a piece laid out as printed is still to move, found by
    comparing an earlier layout with the book (`asprinted.fit`): its first
    line down (`top`), its lines right (`left`), and the step from one of
    its lines to the next (`pitch`)."""

    top: float = 0.0
    left: float = 0.0
    pitch: float = 0.0
    scale: float = 1.0  # a picture: drawn this much of the size the book prints it, to make room for a replacement
    flow: bool = False  # text: from here to the end of its page, set by the frame's rules from where the book begins it, a held picture the foot of its columns


def in_printed_order(units: Sequence[srd.Unit], held: Mapping[str, srdpdf.Held]) -> list[srd.Unit]:
    """The units in the order the book prints them: by page, then a piece
    across the frame or a column before the next column, then down. A unit
    with no place on its page keeps its place after the unit before it. A
    picture comes after the block it follows in reading order, which can
    begin on the page after the picture's."""
    keyed, last = [], (0, 0, 0.0)
    for at, unit in enumerate(units):
        h = held.get(unit.node_ids[0])
        if h is not None and h.top is not None:
            last = (h.page, 0 if h.wide else (h.column or 0), h.top)
        elif h is not None and h.page > last[0]:
            last = (h.page, 0, 0.0)
        keyed.append((last, at, unit))
    return [unit for _key, _at, unit in sorted(keyed, key=lambda k: (k[0], k[1]))]


def _held(cal: Calibration, comp: srd.Composition, units: Sequence[srd.Unit], design: designs.Design, root: Path, drop: Collection[int], baselines: Mapping[str, Sequence[tuple[float, float]]] | None = None, offsets: Mapping[str, float] | None = None, corrections: Mapping[str, Correction] | None = None) -> dict[str, srdpdf.Held]:
    """Where the book prints each unit (`srdpdf.Held`): its page less the
    pages dropped before it; for a block on the page that prints it, in one
    column, that column and the top of its first line's box: the book's
    baseline of that line less the engine's from the top of the box, where
    both are known (`_baselines`, `_baseline_offsets`); else the middle of
    its first printed line less half the line box of its role. Else the
    spacing of its role."""
    import json

    drop = sorted(set(drop))
    stream = paths.stream_dir(root, cal.book.book)
    runs: dict[int, list] = {}

    def runs_on(page: int) -> list:
        if page not in runs:
            path = stream / f"page-{page:04d}.json"
            runs[page] = json.loads(path.read_text(encoding="utf-8"))["text"] if path.exists() else []
        return runs[page]

    def out_page(page: int) -> int:
        return page - sum(1 for d in drop if d < page)

    nodes = {n.id: n for n in comp.nodes}
    art = {srd.art_id(b.id): b for b in cal.book.blocks if b.label == "picture"}
    body = design.types.get("body")
    held: dict[str, srdpdf.Held] = {}
    begun: set[str] = set()  # blocks a replacement already begins in the place of
    flowing = None  # the book page whose text is flowed again, from a unit corrected so
    last_page = None
    for unit in units:
        first = unit.node_ids[0]
        node = nodes.get(first)
        block = art.get(first) if node is None else cal.by_id.get(node.block_id)
        span = block.spans[node.span] if node is not None and block is not None and node.span < len(block.spans) else block.spans[0] if block is not None else None
        page = node.page if node is not None else span.page if span is not None else last_page
        if page is None:
            continue
        last_page = page
        role = design.role(node.kind, node.block_id) if node is not None else "body"
        kind = design.types.get(role) or body
        space = design.spaces[role][1] if role in design.spaces else design.spacing
        if node is not None and flowing == page:
            held[first] = srdpdf.Held(out_page(page), space=space, printed=False)  # after the unit that begins the flow
            continue
        fix = (corrections or {}).get(first)
        if node is not None and fix is not None and fix.flow:
            flowing = page
        standing = cal.by_id.get(node.stands_for) if node is not None and node.stands_for and node.stands_for not in begun else None
        if standing is not None and standing.spans and standing.spans[0].page == page:
            # A replacement begins where the block it replaces stood, in its column, and goes on by the frame's rules.
            begun.add(node.stands_for)
            frame = design.frame(cal.folio(page) % 2)
            width = (frame[2] - frame[0] - (design.columns - 1) * design.gutter) / design.columns
            lefts = [frame[0] + k * (width + design.gutter) for k in range(design.columns)]
            b = standing.spans[0].bbox
            column = min(range(design.columns), key=lambda k: abs(b.x0 - lefts[k]))
            mids = [(r[1] + r[3]) / 2 for r in runs_on(page) if r[4].strip() and b.x0 - 1 <= (r[0] + r[2]) / 2 <= b.x1 + 1 and b.top - 1 <= (r[1] + r[3]) / 2 <= b.bottom + 1]
            share = design.spaces[role][0] if role in design.spaces else design.leading
            top = (min(mids) if mids else b.top + share * (kind.size if kind else 10.0) / 2) - share * (kind.size if kind else 10.0) / 2
            held[first] = srdpdf.Held(out_page(page), column, round(top, 2), space, printed=False)
            continue
        if span is None or span.page != page:
            held[first] = srdpdf.Held(out_page(page), space=space)
            continue
        frame = design.frame(cal.folio(span.page) % 2)
        width = (frame[2] - frame[0] - (design.columns - 1) * design.gutter) / design.columns
        lefts = [frame[0] + k * (width + design.gutter) for k in range(design.columns)]
        b = span.bbox
        column = min(range(design.columns), key=lambda k: abs(b.x0 - lefts[k]))
        across = design.columns > 1 and b.x1 > lefts[0] + width + design.gutter / 2 and b.x0 < lefts[1] - design.gutter / 2  # it stands in two columns
        if not across and abs(b.x0 - lefts[column]) > width / 2:
            held[first] = srdpdf.Held(out_page(page), space=space)
            continue
        if node is None:
            top = b.top
        elif baselines and offsets and baselines.get(first) and first in offsets:
            top = baselines[first][0][0] - offsets[first]
        else:
            mids = [(r[1] + r[3]) / 2 for r in runs_on(span.page) if r[4].strip() and b.x0 - 1 <= (r[0] + r[2]) / 2 <= b.x1 + 1 and b.top - 1 <= (r[1] + r[3]) / 2 <= b.bottom + 1]
            share = design.spaces[role][0] if role in design.spaces else design.leading
            top = (min(mids) if mids else (b.top + b.bottom) / 2) - share * (kind.size if kind else 10.0) / 2
        indent = b.x0 - (frame[0] if across else lefts[column]) if node is not None else 0.0  # in from the column, or out past it
        left = round(b.x0, 2) if node is None or (abs(indent) > 1.0 and not across) else None  # a picture: its own left edge
        fix = (corrections or {}).get(first)
        if fix is not None:
            # What a comparison of an earlier layout with the book found still to move (`asprinted.fit`).
            top += fix.top
            if fix.left and not across and node is not None:
                left = round((left if left is not None else lefts[column]) + fix.left, 2)
        scale = fix.scale if fix is not None and node is None else 1.0
        flows = fix is not None and fix.flow and node is not None
        held[first] = srdpdf.Held(out_page(page), 0 if across else column, round(top, 2), space, wide=across, left=left, scale=scale, printed=not flows)
    return held


def read_design(cal: Calibration, root: Path) -> tuple[designs.Design | None, str]:
    """(the book's design, '') or (None, why there is none) from what is stored under the data directory `root`."""
    try:
        return designs.read(cal, paths.stream_dir(root, cal.book.book)), ""
    except designs.DesignError as error:
        return None, str(error)


def kept_art(cal: Calibration, comp: srd.Composition, home: Path, pages: Collection[int] = ()) -> Kept:
    """The pictures of the book's flow whose caption is printed, or the
    passages before and after them both (one, at the start or end of the
    book), each put after the last printed node before it; their crops from
    what `source` stored under `home` for this extraction, by digest. A picture `source` took whole
    from the PDF is printed as its crop of the page, whose purchaser's lines
    were painted out; the picture as the PDF holds it is not. A picture
    standing on one of `pages` (the book's pages a build lays out each on a
    page of its own) is printed whatever is printed around it: the passage
    after it may begin a page that is not laid out."""
    from . import pictures

    pages = set(pages)

    node_of: dict[str, str] = {}
    for node in comp.nodes:
        node_of.setdefault(node.block_id, node.id)
        for joined in node.joined:
            node_of.setdefault(joined, node.id)
    flow = reading_order(cal)
    record = pictures.stored(home, cal.book.extraction_id, _groups(home, cal), NO_CROP)
    crops = {p.block_id: p for p in record}
    parts = {str(x["id"]) for p in record for x in p.parts[1:]}
    after: dict[str, list[srd.Unit]] = {}
    images: dict[str, bytes] = {}
    left_out: dict[str, str] = {}
    painted = 0
    for at, block in enumerate(flow):
        if not _picture(cal, block):
            continue
        if block.id in parts:
            left_out[block.id] = PART
            continue
        captions = [b.id for b in flow if b.label == "caption" and b.parent_id == block.id]
        for near in (at - 1, at + 1):
            if 0 <= near < len(flow) and flow[near].label == "caption" and flow[near].parent_id in (None, block.id):
                captions.append(flow[near].id)
        before = next((b.id for b in reversed(flow[:at]) if not _picture(cal, b) and b.label != "caption"), None)
        following = next((b.id for b in flow[at + 1 :] if not _picture(cal, b) and b.label != "caption"), None)
        around = [b for b in (before, following) if b is not None]
        if block.page not in pages and not (any(c in node_of for c in captions) or (around and all(b in node_of for b in around))):
            left_out[block.id] = NOT_AMONG_KEPT
            continue
        crop = crops.get(block.id)
        if crop is None or crop.file is None:
            left_out[block.id] = crop.why if crop is not None and crop.why else NO_CROP
            continue
        held = crop.crop or {"file": crop.file, "px": list(crop.px), "dpi": crop.dpi, "painted": crop.painted}
        data = (home / str(held["file"])).read_bytes()
        px, dpi = (int(held["px"][0]), int(held["px"][1])), int(held.get("dpi") or 0)
        width = px[0] * 72.0 / dpi if dpi else block.bbox.x1 - block.bbox.x0
        height = width * px[1] / px[0] if px[0] else block.bbox.bottom - block.bbox.top
        anchor = next((node_of[b.id] for b in reversed(flow[:at]) if b.id in node_of), "")
        name = f"{srd.art_id(block.id)}{Path(str(held['file'])).suffix or '.png'}"
        images[name] = data
        painted += int(held.get("painted") or 0)
        after.setdefault(anchor, []).append(srd.Unit("picture", (srd.art_id(block.id),), image=name, size=(width, height)))
    return Kept({k: tuple(v) for k, v in after.items()}, images, left_out, painted)


def reading_order(cal: Calibration) -> list:
    """The flow's blocks and the book's pictures, in reading order: a picture
    is no flow block (`Calibration.flow`), and stands where the book reads
    it, as the source document puts it. Lettering inside a picture is not
    among them; neither is furniture or what the profile skips."""
    return [b for b in cal.book.blocks if b.id in cal.flow_index or _picture(cal, b)]


def _picture(cal: Calibration, block) -> bool:
    return block.label == "picture" and cal.kind(block) == "picture"


def _groups(home: Path, cal: Calibration) -> list[tuple[str, ...]]:
    """Each picture of the flow as `source` stored it: a fused one with its parts, the rest alone."""
    import json

    from . import pictures

    path = home / "assets" / pictures.RECORD
    held = json.loads(path.read_text(encoding="utf-8")).get("pictures", {}) if path.is_file() else {}
    out = []
    for block in cal.book.blocks:
        if not _picture(cal, block):
            continue
        parts = held.get(block.id, {}).get("parts", ())
        out.append(tuple(str(x["id"]) for x in parts) if parts else (block.id,))
    return out


def lay_out(
    cal: Calibration,
    comp: srd.Composition,
    out: Path,
    *,
    root: Path,
    title: str = "",
    foot: str = "",
    folios: Mapping[int, int] | None = None,
    design: designs.Design | None = None,
    pdf: Path | None = None,
    why_no_pdf: str = "",
    art: Art = "none",
    furniture: bool = True,
    columns: int | None = None,
    first_folio: int = 1,
    art_pages: Collection[int] = (),
    as_printed: bool = False,
    drop_pages: Collection[int] = (),
    corrections: Mapping[str, Correction] | None = None,
    converted: Collection[int] = (),
) -> Built:
    """Write `comp` to `out` as a PDF with these settings, and check the
    written file. `root` is the data directory the book's stream and stored
    crops are read from; `folios` is book page -> its printed number, for
    the page a heading points back to; `first_folio` is the folio of the
    first page written, whose side (left or right) it decides; `art_pages`
    are book pages whose pictures are printed whatever passages around them
    are (`kept_art`). `as_printed` (with a design): each page of the book
    begins a page of the file, the folios run on from `first_folio` with
    `drop_pages` left out, each block keeps the book's line breaks and
    begins in its printed column no higher than its printed top, and a block
    set on another page than the one that prints it (a replacement) stands
    the design's spacing below what comes before it (`srdpdf.Held`)."""
    if as_printed and design is None:
        raise ValueError("a layout as printed needs the book's design")
    if art not in ARTS:
        raise ValueError(f"art is one of {', '.join(ARTS)}")
    book = cal.book.book
    kept = kept_art(cal, comp, paths.source_dir(root, book), art_pages) if art == "kept" else Kept()
    sheet = None
    report: dict[str, object] = {"layout": "plain" if design is None else "book", "art": art, "furniture": furniture if design is not None else None}
    if design is not None:
        # A code the book's file printed unexpanded is the label it stands for (the profile's `codes`).
        expanded, labels = _expand_codes(comp.nodes, cal.profile.codes)
        comp = dataclasses.replace(comp, nodes=tuple(expanded))
        # Words the book sets in another font inside a paragraph (bold, italic) keep it: their spans, and their fonts' programs.
        got = designkit.printed(design, paths.stream_dir(root, book), comp.nodes, cal)
        spans, breaks, splits, found = got.spans, got.breaks, got.splits, got.counts
        if not as_printed:
            breaks, splits = {}, {}
        comp = dataclasses.replace(comp, nodes=tuple(dataclasses.replace(n, emphasis=spans.get(n.id, n.emphasis), breaks=() if n.stands_for else breaks.get(n.id, ())) if n.id in spans or n.id in breaks else n for n in comp.nodes))
        comp = dataclasses.replace(comp, nodes=tuple(_label_fonts(comp.nodes, labels)))
        if labels:
            report["codes"] = {"nodes": len(labels), "labels": sum(len(v) for v in labels.values())}
        kit = designkit.take(pdf, design, cal, paths.stream_dir(root, book), why_no_pdf or "no PDF was given", furniture=furniture, also={f for ss in spans.values() for _s, _e, f in ss})
        if as_printed:
            lines = _baselines(pdf, cal, comp.nodes, design) if pdf is not None else {}
            comp, kept, splits = _as_printed(cal, comp, design, kit, got, kept, splits, report, lines, corrections or {})
        if splits:
            comp, last = _split(cal, comp, splits, {k for k, c in (corrections or {}).items() if c.flow})
            # A picture printed after a block the book continues elsewhere comes after its last part.
            kept = dataclasses.replace(kept, after={last.get(k, k): v for k, v in kept.after.items()})
            report["parts"] = {"nodes": len(splits), "parts": sum(len(v) for v in splits.values())}
        report["emphasis"] = {"runs": found, "nodes": len(spans)}
        why = "the build asks for no furniture" if not furniture else kit.why if kit.pdf is None else "; ".join(sorted(set(kit.furniture_refused.values())))
        drawn = designs.as_drawn(design, [d.item for d in kit.furniture], why)
        fitted = designkit.measure(design, kit, paths.stream_dir(root, book), cal)
        if fitted is not None:
            # The measure the book's own breaks agree with, in its body program; as printed, where every line is
            # broken where the book breaks it, as wide as its longest line, so that no line is broken again.
            drawn = designs.with_measure(drawn, max(fitted[0], fitted[3]) if as_printed else fitted[0])
            report["measure"] = {"points": fitted[0], "lines": fitted[1], "breaks_otherwise": fitted[2], "longest_line": fitted[3]}
        setter = designkit.Typesetter(drawn, kit, margins=not as_printed)
        sheet = designkit.Sheet(drawn, kit, setter, designkit.marks(drawn, comp.nodes), title, furniture=furniture, foot=foot, first_folio=first_folio)
        report.update(design=designs.summary(drawn), kit=designkit.kit_summary(kit), characters=setter.counts(designkit.text_of(drawn, comp.nodes)))
    columns = columns or (design.columns if design is not None else 1)
    # As printed, each node is a piece of its own, so that each begins where the book prints it.
    units = srd.units(comp, folios, **({"per": 1} if as_printed else {}), setter=sheet.setter if sheet is not None else None, art=kept.after)
    held = None
    if as_printed and sheet is not None:
        lines = _baselines(pdf, cal, comp.nodes, design) if pdf is not None else {}  # again: the nodes are split into their spans now
        held = _held(cal, comp, units, design, root, drop_pages, lines, _baseline_offsets(sheet, comp.nodes), corrections)  # the columns as the book sets them: the measure fitted to its lines is wider (`with_measure`)
        units = in_printed_order(units, held)
        sheet.panels = _panels(pdf, cal, comp, units, design, held) if pdf is not None else ()
        report["as_printed"] = {"units": len(held), "where_printed": sum(1 for h in held.values() if h.top is not None), "breaks": sum(len(n.breaks) for n in comp.nodes), "by_baseline": len(lines), "panels": len(sheet.panels)}
    layout = srdpdf.lay_out(units, out, title=title, foot=foot, columns=columns, sheet=sheet, images=kept.images, held=held)
    if held is not None:
        report["as_printed"]["spill"] = dict(layout.spill)
        report["as_printed"]["panels_drawn"] = sheet.panels_drawn
    placed = srd.placement(comp, layout)
    texts = srdpdf.page_texts(out, layout)
    back = srd.read_back(comp, layout, texts, srdpdf.page_words(out, layout))
    # Every word of every page is searched, running heads, folios and furniture with the rest.
    purchaser = gates.stamp_lines_in(cal, "\n".join(srdpdf.page_texts(out, whole=True)))
    strays: tuple[str, ...] = ()
    if sheet is not None:
        found = designkit.fonts_in(out)
        strays = designkit.stray_fonts(found, sheet.kit, sheet.setter)
        report.update(fonts_in_the_file=found, fonts_no_step_chose=list(strays))
    if sheet is not None:
        report["emphasis"] = {**report.get("emphasis", {}), "set": dict(sheet.setter.emphasised)}  # type: ignore[dict-item]
    pushed: tuple[str, ...] = ()
    moved = None
    if held is not None:
        moved, pushed = _moved(held, layout, sheet, units, {p - sum(1 for d in drop_pages if d < p) for p in converted})
    unheld: tuple[str, ...] = ()
    if moved is not None and held is not None:
        free = {k for k, h in held.items() if h.top is None or not h.printed} | set(pushed)  # pushed down its column, it must still stand clear
        unheld = tuple(dict.fromkeys(i for i in (*placed.outside_ids, *placed.off_column_ids, *placed.overlap_ids) if i in free or i.split("~", 1)[0] in free))
        report["as_printed"]["moved"] = {"count": len(moved), "ids": list(moved[:20])}
        report["as_printed"]["pushed"] = {"count": len(pushed), "ids": list(pushed[:20])}
        report["as_printed"]["unheld_faults"] = list(unheld[:20])
        report["as_printed"]["pictures_shrunk"] = {k: h.scale for k, h in held.items() if h.scale < 1.0}
    art_drawn = drawn_art(out, layout, kept.ids)
    report["pictures"] = {"printed": len(kept.ids), "drawn": art_drawn, "painted_lines": kept.painted, "left_out": dict(Counter(kept.left_out.values()).most_common())}
    return Built(out, layout, placed, back, texts, purchaser, strays, art_drawn, kept, sheet, report, moved, unheld, pushed)


MOVED_TOLERANCE = 2.0  # points a unit's top may stand from where the book prints it and be where it prints it


def _moved(held: Mapping[str, srdpdf.Held], layout: srd.Layout, sheet, units: Sequence[srd.Unit], converted: Collection[int] = ()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(moved, pushed): the units with a place on their page (`Held.top`)
    not drawn there: on another page than the one laid out from their page,
    or more than `MOVED_TOLERANCE` from their top. A unit of a `converted`
    page (written page numbers) drawn on its page lower down its column is
    pushed, not moved: what was set in above it is longer than what it
    replaced."""
    first = {}
    for p in layout.positions:
        if p.opened:
            first.setdefault(p.element_id, p)
    laid_from = getattr(sheet, "laid_from", {}) or {}
    start = min((h.page for h in held.values()), default=1)
    out, pushed = [], []
    for unit in units:
        ident = unit.node_ids[0]
        h = held.get(ident)
        if h is None or h.top is None or h.scale < 1.0:
            continue  # a picture drawn smaller for a replacement keeps its foot, not its top (`pictures_shrunk`)
        pos = first.get(srd.chunk_id(ident, 0) if unit.kind == "table" else ident)
        if pos is None or laid_from.get(pos.page, pos.page) != h.page - start + 1 or abs(pos.y0 - h.top) > MOVED_TOLERANCE:
            if pos is not None and h.page in converted and laid_from.get(pos.page, pos.page) == h.page - start + 1 and pos.y0 > h.top:
                pushed.append(ident)
            else:
                out.append(ident)
    return tuple(out), tuple(pushed)


def drawn_art(pdf: Path, layout: srd.Layout, ids: Sequence[str]) -> int:
    """How many of the pictures `ids` the file draws where the layout says it put them: an image inside each one's place."""
    import pymupdf

    if not ids:
        return 0
    where = {p.element_id: p for p in layout.positions if p.opened and p.element_id in set(ids)}
    found = 0
    with pymupdf.open(str(pdf)) as doc:
        for element in ids:
            p = where.get(element)
            if p is None:
                continue
            page = doc[p.page - 1]
            box = pymupdf.Rect(p.x0, p.y0, p.x1, p.y1) + (-1, -1, 1, 1)
            rects = [r for x in page.get_images(full=True) for r in page.get_image_rects(x[0])]
            found += any(box.contains(r) and r.width > 1 and r.height > 1 for r in rects)
    return found


def render(built: Built) -> str:
    """The console's lines: counts and names, no book text."""
    lines = []
    if built.sheet is not None:
        lines.append(designkit.render(built.sheet.kit, built.report.get("characters", {}), built.sheet.dressed, built.strays))
    pictures_ = built.report["pictures"]
    if built.report["art"] == "kept" or pictures_["left_out"]:
        gone = ", ".join(f"{n} {why}" for why, n in pictures_["left_out"].items())
        lines.append(f"pictures    {pictures_['printed']} printed, {pictures_['drawn']} found drawn in their places" + (f"; left out: {gone}" if gone else ""))
    return "\n".join(lines)



PREVIEW_PAGES = 3
PREVIEW_DPI = 60
_FIRST_NODES = 40  # nodes laid out for each page asked for, at first; doubled until the pages are full


@dataclass(frozen=True)
class Preview:
    """The first pages of a build, as pictures, and the checks of the layout they come from."""

    pages: tuple[Path, ...]  # each built page, a PNG
    sources: tuple[Path | None, ...]  # beside each, the book's page its first node was read from, its purchaser's lines painted out; None without the PDF
    nodes: int  # the nodes laid out: the composition's first ones, as many as fill the pages
    built: Built
    why_no_source: str = ""


def preview(cal: Calibration, comp: srd.Composition, name: str, *, root: Path, pages: int = PREVIEW_PAGES, dpi: int = PREVIEW_DPI, **settings) -> Preview:
    """The first `pages` pages of the build `lay_out` would write with these
    `settings`, laid out from the composition's first nodes, as few as fill
    them (and one page more, so the last shown is full), and drawn at `dpi`
    under the book's folder in the data directory `root`
    (`srd/preview/NAME/`). With the book's PDF (`settings['pdf']`), the
    book's page each one begins with is drawn beside it, every purchaser's
    line painted out: only the PDF the stream was read from, by its digest.
    The settings' checks are the layout's (`Built.clean`)."""
    import hashlib
    import json

    import pymupdf

    from . import pictures

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("a preview's name holds small letters, figures and hyphens only")
    home = paths.srd_dir(root, cal.book.book) / "preview" / name
    home.mkdir(parents=True, exist_ok=True)
    for old in home.glob("*.png"):
        old.unlink()
    count = min(len(comp.nodes), _FIRST_NODES * pages)
    while True:
        part = dataclasses.replace(comp, nodes=comp.nodes[:count])
        built = lay_out(cal, part, home / f"{name}.pdf", root=root, **{"title": name, "foot": name, **settings})
        if built.layout.pages > pages or count >= len(comp.nodes):
            break
        count = min(len(comp.nodes), count * 2)
    # The book's page beside each: that of the first node on the page, begun there or run over from the one before.
    node_page = {n.id: n.page for n in part.nodes}
    first: dict[int, str] = {}
    for p in built.layout.positions:
        if p.element_id in node_page and p.page not in first:
            first[p.page] = p.element_id
    drawn, sources, why = [], [], ""
    pdf = settings.get("pdf")
    if pdf is not None:
        record = paths.stream_dir(root, cal.book.book) / "document.json"
        recorded = str(json.loads(record.read_text(encoding="utf-8")).get("pdf", {}).get("sha256", "")) if record.is_file() else ""
        with open(pdf, "rb") as held:
            digest = hashlib.file_digest(held, "sha256").hexdigest()
        if not recorded or digest != recorded:
            pdf, why = None, "the PDF is not the one the stream was read from (its digest differs, or no stream records one)"
    with pymupdf.open(str(built.out)) as doc:
        for number in range(1, min(pages, doc.page_count) + 1):
            out = home / f"page-{number}.png"
            doc[number - 1].get_pixmap(dpi=dpi).save(str(out))
            drawn.append(out)
            book_page = node_page.get(first.get(number, ""))
            if pdf is None or book_page is None:
                sources.append(None)
                why = why or ("no PDF was given" if pdf is None else "")
                continue
            image, _painted, not_drawn = pictures.page_painted(cal, pdf, book_page, dpi)
            if image is None:
                sources.append(None)
                why = why or not_drawn
                continue
            source = home / f"page-{number}-book-p{book_page}.png"
            image.save(source)
            sources.append(source)
    return Preview(tuple(drawn), tuple(sources), len(part.nodes), built, why)
