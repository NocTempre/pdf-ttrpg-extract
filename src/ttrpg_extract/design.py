"""The book's own page design, read from what is stored (D146).

A version of a book (`export`) can be laid out plain, or in the book's own
design: its page size and margins, its columns, the type each kind of text is
set in, and the furniture its pages repeat (backgrounds, bars, frames, the
badge behind a folio), so that the build's text reads as if the book's pages
had been a template it was poured into. This module reads that design from
what the tool already stores, with no model and no PDF:

- the extraction's blocks and the profile (`Calibration`): page size, the
  frame the text stands in on each side of a spread, columns and gutter,
  where running heads and folios stand;
- the stream (`stream.py`, version 1 or 2): the font, size and colour each
  kind of text is set in, each heading's own style, and the pictures and
  shapes the pages repeat at one place.

Every value says what it was read from, and what could not be read is named
in `missing` and left to the plain layout. What needs the PDF itself (the
font programs, the furniture's pixels and outlines) is `designkit`.

Pages are told apart as the book prints them: a page whose folio is odd is a
right-hand page (parity 1), as `Calibration.folio` gives the folio.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median

from . import gates, stream
from .calibration import Calibration
from .models import Block

ROLES = ("body", "list", "caption", "table", "heading", "section", "head", "folio")
"""The kinds of text a design sets: running text, list items, captions, table cells, the two kinds of heading `srd` prints, running heads and folios.
A heading set in a style of its own has a role of its own besides, named for that style (`s<n>`)."""

FURNITURE_PAGES = 3
FURNITURE_SHARE = 0.25
"""A picture or shape is furniture when it stands at one place (`PLACE_ROUNDING`) on this many of the pages of one side or more, and on this share of them."""
PLACE_ROUNDING = 1.0
"""Points a place is rounded to before two are the same."""
GROUND = stream.GROUND
"""Share of the page a piece of furniture covers from which it is the page's ground."""
PAGE_COLOUR_SHARE = 0.5
"""Share of the pages a fill over the whole page must cover before it is the page's colour."""
COLUMN_LINES = 2
"""A text block of at least this many lines is running text, whose width says how many columns the page has."""
JUSTIFIED_SHARE = 0.75
"""Share of the lines (each block's last one apart) that end at the block's right edge from which the text is justified."""
FLUSH = 2.0
"""Points from the block's right edge within which a line ends flush."""
LEADING = (1.0, 1.6)
"""The least and most line height, as a share of the body size, taken from the book."""
SANS = re.compile(r"sans|arial|helvetica|myriad|calibri|cronos|gill|futura|verdana|segoe|frutiger|univers|franklin|tahoma|lato|roboto|avenir|din|trebuchet|century ?gothic|optima", re.I)
"""Words in a font's name that make the named font it falls back to a sans serif; any other falls back to a serif."""
MONO = re.compile(r"mono|courier|consol|typewriter", re.I)
FOLIO = re.compile(r"[0-9]{1,4}|[ivxlc]{1,7}", re.I)


@dataclass(frozen=True)
class Type:
    """What one kind of text is set in."""

    font: str  # the PDF's name for the font; '' when none was read
    size: float
    colour: str  # '#rrggbb'
    bold: bool = False
    italic: bool = False
    family: str = "serif"  # the named font it falls back to: serif, sans-serif or monospace
    embedded: bool = False  # the PDF holds the font's program
    source: str = ""


@dataclass(frozen=True)
class Furniture:
    """A picture or a shape that one side of the book's pages repeats at one place."""

    kind: str  # 'image' or 'shape'
    ident: str  # the picture's id, as the stream names it; for a shape, its place and paint
    parity: int  # 1: right-hand pages; 0: left-hand
    box: tuple[float, float, float, float]  # where it stands, in points from the top left of the page; it can stand past the page
    pages: int  # pages of that side it stands there on
    of: int  # pages of that side
    page: int  # a page of the book it stands on, where its pixels or outline are read (`designkit`)
    ground: bool = False  # it covers the page
    paint: tuple[str | None, str | None] = (None, None)  # a shape's fill and stroke

    @property
    def source(self) -> str:
        return f"stream: at this place on {self.pages} of {self.of} {'right' if self.parity else 'left'}-hand pages"


@dataclass(frozen=True)
class Place:
    """Where a running head or a folio stands on pages of one side."""

    parity: int
    box: tuple[float, float, float, float]
    align: str  # 'left', 'center' or 'right'
    pages: int
    source: str = ""


@dataclass(frozen=True)
class Design:
    book: str
    extraction: str
    pdf_sha256: str
    page: tuple[float, float]
    frames: Mapping[int, tuple[float, float, float, float]]  # parity -> the frame the text stands in (x0, top, x1, bottom); one size on both sides
    columns: int
    gutter: float
    leading: float  # line height, as a share of the body size
    spacing: float  # points between one paragraph and the next
    justified: bool
    types: Mapping[str, Type]
    styles: Mapping[str, str] = field(default_factory=dict)  # heading block id -> its role, when it is set in a style of its own
    page_colour: str | None = None
    furniture: tuple[Furniture, ...] = ()
    heads: tuple[Place, ...] = ()
    folios: tuple[Place, ...] = ()
    sources: Mapping[str, str] = field(default_factory=dict)  # each value above that is not a Type, Furniture or Place -> what it was read from
    missing: tuple[str, ...] = ()  # what could not be read, and is the plain layout's
    read_types: Mapping[str, Type] = field(default_factory=dict)  # the types as the book prints them, before any was judged against a ground
    colours: Mapping[str, str] = field(default_factory=dict)  # furniture id -> the colour it shows: a shape's fill, a picture's mean colour

    def frame(self, parity: int) -> tuple[float, float, float, float]:
        return self.frames.get(parity % 2) or next(iter(self.frames.values()))

    def role(self, kind: str, block_id: str = "") -> str:
        """The role a node of `srd`'s kind is set in: a heading's own style when it has one."""
        if block_id in self.styles:
            return self.styles[block_id]
        return {"text": "body", "list_item": "list", "caption": "caption", "table": "table", "heading": "heading", "section_heading": "section"}.get(kind, "body")


class DesignError(ValueError):
    """There is no design to read: what is stored does not say it."""


# --------------------------------------------------------------------------
# Reading


def read(cal: Calibration, stream_dir: Path) -> Design:
    """The book's design, from its blocks and profile and its stored stream.
    Refused (`DesignError`) when the stream is not stored, or was counted
    from another extraction: every style in it is counted by the blocks."""
    made_path, document_path = stream_dir / "style.json", stream_dir / "document.json"
    if not made_path.is_file() or not document_path.is_file():
        raise DesignError("the PDF's stream is not stored for this book (run `stream`)")
    made = json.loads(made_path.read_text(encoding="utf-8"))
    if made.get("extraction") != cal.book.extraction_id:
        raise DesignError("the stored stream's style was counted from another extraction (run `stream` again)")
    document = json.loads(document_path.read_text(encoding="utf-8"))
    pages = {}
    for path in sorted(stream_dir.glob("page-*.json")):
        held = json.loads(path.read_text(encoding="utf-8"))
        pages[int(held["page"])] = held
    missing: list[str] = []
    sources: dict[str, str] = {}
    parity = {p: cal.folio(p) % 2 for p in cal.book.page_sizes}

    owned = _owners(cal, pages)
    body_pages = _body_pages(cal)
    size, said = _page_size(cal, body_pages)
    sources["page"] = said
    frames, columns, gutter, said = _frames(cal, body_pages, parity, size)
    sources.update(said)
    types, styles = _types(cal, made, document, owned)
    for role in ("body",):
        if role not in types:
            missing.append("the type of running text: no letters stand in a text block")
    leading, spacing, justified, said = _measure(cal, pages, types.get("body"), body_pages)
    sources.update(said)
    stamps = gates.stamp_lines(cal)
    heads, folios, head_type, folio_type, said = _furniture_text(cal, document, owned, parity, stamps)
    sources.update(said)
    if head_type:
        types["head"] = head_type
    if folio_type:
        types["folio"] = folio_type
    if not heads:
        missing.append("running heads: no running head block stands at one place on either side")
    if not folios:
        missing.append("folios: no folio block stands at one place on either side")
    furniture = _repeats(document, pages, parity, size)
    colour, said = _page_colour(made)
    sources["page_colour"] = said
    colours = _colours(stream_dir, made, document, furniture)
    read_types = dict(types)
    types, faint = _legible(types, _page_grounds(colours, furniture, colour), furniture, heads, folios)
    if faint:
        sources["colours_replaced"] = f"stream: {len(faint)} type(s) printed on a panel or band that is not furniture, set in the body's colour: {', '.join(faint)}"
    return Design(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        pdf_sha256=str(document.get("pdf", {}).get("sha256", "")),
        page=size,
        frames=frames,
        columns=columns,
        gutter=gutter,
        leading=leading,
        spacing=spacing,
        justified=justified,
        types=types,
        styles=styles,
        page_colour=colour,
        furniture=furniture,
        heads=heads,
        folios=folios,
        sources=sources,
        missing=tuple(missing),
        read_types=read_types,
        colours=colours,
    )


def as_drawn(design: Design, drawn: Sequence[Furniture], why: str = "") -> Design:
    """The design as it will be drawn, with `drawn` its only furniture: each
    type judged again against the ground it will stand on. Type the book
    prints white on a band reads on the band, and the band is drawn only
    when the PDF lends it, the stamp gate lets it through and the build
    asks for furniture; without it the type is set in the body's colour.
    `why` says why less is drawn than the book holds."""
    drawn = tuple(dict.fromkeys(drawn))
    if set(drawn) == set(design.furniture):
        return design
    shown = {f.ident: c for f, c in ((f, design.colours.get(f.ident)) for f in drawn) if c}
    types, faint = _legible(design.read_types or design.types, _page_grounds(shown, drawn, design.page_colour), drawn, design.heads, design.folios)
    sources = {k: v for k, v in design.sources.items() if k != "colours_replaced"}
    sources["furniture_drawn"] = f"{len(drawn)} of the {len(design.furniture)} piece(s) of furniture read" + (f": {why}" if why else "")
    if faint:
        sources["colours_replaced"] = f"stream: {len(faint)} type(s) printed on furniture that is not drawn, or on a panel that is not furniture, set in the body's colour: {', '.join(faint)}"
    return replace(design, types=types, furniture=tuple(drawn), sources=sources)


def _owners(cal: Calibration, pages: Mapping[int, Mapping]) -> dict[str, Counter[int]]:
    """Block id -> the letters of each text style that stand inside it, upright: a run is the smallest block's around its middle, as `stream.style` counts."""
    boxes: dict[int, list[tuple[float, float, float, float, float, str]]] = defaultdict(list)
    for block in cal.book.blocks:
        for span in block.spans:
            b = span.bbox
            boxes[span.page].append((b.x0, b.top, b.x1, b.bottom, b.width * b.height, block.id))
    out: dict[str, Counter[int]] = defaultdict(Counter)
    for n, page in pages.items():
        here = boxes.get(n, ())
        turned = {int(k) for k, _ in page.get("turns", ())}
        for k, (x0, top, x1, bottom, text, style) in enumerate(page["text"]):
            if k in turned:
                continue
            x, y = (x0 + x1) / 2, (top + bottom) / 2
            around = [(area, ident) for a, b, c, d, area, ident in here if a - 1 <= x <= c + 1 and b - 1 <= y <= d + 1]
            if around:
                out[min(around)[1]][int(style)] += sum(ch.isalnum() for ch in text)
    return out


def _body_pages(cal: Calibration) -> dict[int, list[Block]]:
    """Page -> its running text blocks, for the pages that hold two or more: the pages whose frame says where text stands."""
    found: dict[int, list[Block]] = defaultdict(list)
    for block in cal.flow:
        if block.label == "text" and cal.kind(block) == "body" and cal.lines(block) >= COLUMN_LINES:
            found[block.page].append(block)
    return {p: b for p, b in found.items() if len(b) >= 2}


def _page_size(cal: Calibration, body: Mapping[int, Sequence[Block]]) -> tuple[tuple[float, float], str]:
    sizes = Counter((round(w, 1), round(h, 1)) for p, (w, h) in cal.book.page_sizes.items() if not body or p in body)
    (w, h), n = sizes.most_common(1)[0]
    return (w, h), f"blocks: {w} by {h} points on {n} of {sum(sizes.values())} page(s) of running text"


def _frames(cal: Calibration, body: Mapping[int, Sequence[Block]], parity: Mapping[int, int], size: tuple[float, float]):
    """(frames by side, columns, gutter, sources): where running text stands, side by side, and how it is set in columns."""
    edges: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    counts: Counter[int] = Counter()
    gaps: list[float] = []
    for page, blocks in body.items():
        flow = [b for b in cal.page_flow(page) if cal.kind(b) != "picture"]
        x0 = min(b.bbox.x0 for b in flow)
        x1 = max(b.bbox.x1 for b in flow)
        top = min(b.bbox.top for b in flow)
        bottom = max(b.bbox.bottom for b in flow)
        edges[parity[page]].append((x0, top, x1, bottom))
        width = median(b.bbox.width for b in blocks)
        n = max(1, min(3, round((x1 - x0) / max(width, 1.0))))
        counts[n] += 1
        if n > 1:
            starts = sorted({round(b.bbox.x0) for b in blocks})
            groups: list[list[Block]] = []
            for start in starts:
                mine = [b for b in blocks if round(b.bbox.x0) == start]
                if groups and start - min(b.bbox.x0 for b in groups[-1]) < width / 2:
                    groups[-1].extend(mine)
                else:
                    groups.append(mine)
            for left, right in zip(groups, groups[1:]):
                gap = min(b.bbox.x0 for b in right) - median(b.bbox.x1 for b in left)
                if gap > 0:
                    gaps.append(gap)
    sources: dict[str, str] = {}
    if not edges:
        frame = (54.0, 54.0, size[0] - 54.0, size[1] - 54.0)
        sources["frame"] = "plain: no page holds two blocks of running text"
        sources["columns"] = "plain: no page holds two blocks of running text"
        return {0: frame, 1: frame}, 1, 14.0, sources
    every = [e for side in edges.values() for e in side]
    width = median(e[2] - e[0] for e in every)
    top = median(e[1] for e in every)
    height = median(e[3] for e in every) - top
    frames: dict[int, tuple[float, float, float, float]] = {}
    for side, held in edges.items():
        left = median(e[0] for e in held)
        frames[side] = (round(left, 1), round(top, 1), round(left + width, 1), round(top + height, 1))
    for side in (0, 1):
        if side not in frames:
            other = frames[1 - side]
            left = size[0] - other[2]
            frames[side] = (round(left, 1), other[1], round(left + width, 1), other[3])
    columns, n = counts.most_common(1)[0]
    gutter = round(median(gaps), 1) if columns > 1 and gaps else 14.0
    sides = ", ".join(f"{len(edges.get(s, ()))} {'right' if s else 'left'}-hand" for s in (1, 0))
    sources["frame"] = f"blocks: the median edges of running text on {sides} page(s)" + ("; the other side mirrored" if len(edges) < 2 else "")
    sources["columns"] = f"blocks: {columns} column(s) on {n} of {sum(counts.values())} page(s), by the width of blocks of {COLUMN_LINES} lines or more"
    sources["gutter"] = f"blocks: the median gap between columns on {len(gaps)} pair(s)" if columns > 1 and gaps else "plain: no gap between columns was measured"
    return frames, columns, gutter, sources


def _type(document: Mapping, style: int, source: str) -> Type:
    s = document["styles"][style]
    font = str(s.get("font") or "")
    held = document.get("fonts", {}).get(font, {})
    family = "monospace" if MONO.search(font) else "sans-serif" if SANS.search(font) or SANS.search(str(held.get("family") or "")) else "serif"
    return Type(
        font=font if font != "?" else "",
        size=float(s["size"]),
        colour=_rgb(s.get("colour")),
        bold=int(held.get("weight") or 400) >= 600 or bool(re.search(r"bold|black|heavy|semibold|demi", font, re.I)),
        italic=bool(held.get("italic")) or bool(re.search(r"italic|oblique|-it\b", font, re.I)),
        family=family,
        embedded=bool(held.get("embedded")) and font not in ("", "?"),
        source=source,
    )


def _rgb(colour: str | None) -> str:
    return (colour or "#000000")[:7]


def _style_index(document: Mapping, font: str, size: float, colour: str | None) -> int | None:
    for i, s in enumerate(document["styles"]):
        if s["font"] == font and s["size"] == size and s["colour"] == colour and not s.get("invisible"):
            return i
    return None


def _types(cal: Calibration, made: Mapping, document: Mapping, owned: Mapping[str, Counter[int]]) -> tuple[dict[str, Type], dict[str, str]]:
    """The type of each role, by the letters inside blocks of each kind; and each heading's own style."""
    types: dict[str, Type] = {}
    for role, kinds in (("body", ("text",)), ("list", ("list_item",)), ("caption", ("caption",)), ("table", ("table",))):
        for kind in kinds:
            held = made.get("by_kind", {}).get(kind)
            if not held or not held.get("set_in"):
                continue
            top = held["set_in"][0]
            index = _style_index(document, top["font"], top["size"], top["colour"])
            if index is not None:
                types[role] = _type(document, index, f"stream: {round(100 * top['share'], 1)}% of the {held['letters']} letters of {kind} blocks")
                break
    styles: dict[str, str] = {}
    heading_letters: dict[str, Counter[int]] = {"heading": Counter(), "section": Counter()}
    for block in cal.flow:
        kind = cal.kind(block)
        if kind not in ("heading", "section_heading") or not owned.get(block.id):
            continue
        style, letters = owned[block.id].most_common(1)[0]
        role = f"s{style}"
        if role not in types:
            types[role] = _type(document, style, "stream: the style most of the heading's letters are set in")
        styles[block.id] = role
        heading_letters["heading" if kind == "heading" else "section"][style] += letters
    for role, counted in heading_letters.items():
        if counted:
            style, letters = counted.most_common(1)[0]
            types[role] = _type(document, style, f"stream: {letters} of the {sum(counted.values())} letters of {role}s that have letters")
    body = types.get("body")
    if body is not None:
        types.setdefault("list", body)
        types.setdefault("caption", body)
        types.setdefault("table", Type(**{**body.__dict__, "size": round(body.size * 0.9, 1), "source": "the body's type, a tenth smaller: no table letters were read"}))
    return types, styles


def _measure(cal: Calibration, pages: Mapping[int, Mapping], body: Type | None, blocks: Mapping[int, Sequence[Block]]):
    """(leading, paragraph spacing, justified, sources), from the running text's blocks and the stream's runs inside them."""
    sources: dict[str, str] = {}
    line = cal.profile.body_line_height
    if body is not None and body.size > 0:
        leading = min(LEADING[1], max(LEADING[0], line / body.size))
        sources["leading"] = f"profile: a body line {line} points high over {body.size}-point type"
    else:
        leading = 1.25
        sources["leading"] = "plain: no body type was read"
    gaps: list[float] = []
    flush = lines = 0
    for page, held in blocks.items():
        ordered = sorted(held, key=lambda b: (round(b.bbox.x0), b.bbox.top))
        for a, b in zip(ordered, ordered[1:]):
            if abs(a.bbox.x0 - b.bbox.x0) < 5 and 0 <= b.bbox.top - a.bbox.bottom <= 2 * line:
                gaps.append(b.bbox.top - a.bbox.bottom)
        runs = pages.get(page, {}).get("text", ())
        for block in held:
            box = block.bbox
            ends: dict[int, float] = {}
            for x0, top, x1, bottom, _text, _style in runs:
                if box.x0 - 1 <= (x0 + x1) / 2 <= box.x1 + 1 and box.top - 1 <= (top + bottom) / 2 <= box.bottom + 1:
                    key = round(((top + bottom) / 2) / max(line / 2, 1.0))
                    ends[key] = max(ends.get(key, 0.0), x1)
            if len(ends) >= 3:
                kept = [ends[k] for k in sorted(ends)][:-1]
                lines += len(kept)
                flush += sum(1 for e in kept if box.x1 - e <= FLUSH)
    spacing = round(median(gaps), 1) if gaps else round(0.4 * line, 1)
    sources["spacing"] = f"blocks: the median gap between {len(gaps)} pair(s) of paragraphs in one column" if gaps else "plain: no two paragraphs stand one under the other"
    justified = bool(lines) and flush >= JUSTIFIED_SHARE * lines
    sources["justified"] = f"stream: {flush} of {lines} line(s) end at their block's right edge" if lines else "plain: no line of running text was read"
    return leading, spacing, justified, sources


def _furniture_text(cal: Calibration, document: Mapping, owned: Mapping[str, Counter[int]], parity: Mapping[int, int], stamps: frozenset[str]):
    """(running heads, folios, their types, sources): the furniture blocks that are a folio (a number and nothing else) or a running head (any other words at the top of the page), a purchaser's line never one of them."""
    heads: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    folios: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    head_styles: Counter[int] = Counter()
    folio_styles: Counter[int] = Counter()
    stamped = 0
    for block in cal.book.blocks:
        if cal.kind(block) != "furniture" or not block.text.strip() or not owned.get(block.id):
            continue
        if stamps and gates.stamps_in(stamps, block.text):
            stamped += 1
            continue
        if gates.holds_stamp_mark(block.text):
            stamped += 1
            continue
        page_w, page_h = cal.book.page_sizes[block.page]
        box = block.bbox
        if FOLIO.fullmatch(block.text.strip()):
            folios[parity[block.page]].append((box.x0, box.top, box.x1, box.bottom))
            folio_styles.update(owned[block.id])
        elif block.label == "page_header" or box.bottom <= 0.15 * page_h:
            heads[parity[block.page]].append((box.x0, box.top, box.x1, box.bottom))
            head_styles.update(owned[block.id])
    sources: dict[str, str] = {}

    def places(found: Mapping[int, list], what: str) -> tuple[Place, ...]:
        out = []
        for side, boxes in sorted(found.items()):
            if len(boxes) < 2:
                continue
            box = tuple(round(median(b[i] for b in boxes), 1) for i in range(4))
            page_w = cal.book.page_sizes[next(iter(cal.book.page_sizes))][0]
            middle = (box[0] + box[2]) / 2
            align = "center" if abs(middle - page_w / 2) < 0.1 * page_w or what == "folio" else "left" if middle < page_w / 2 else "right"
            out.append(Place(side, box, align, len(boxes), f"blocks: the median box of {len(boxes)} {what} block(s) on {'right' if side else 'left'}-hand pages"))  # type: ignore[arg-type]
        return tuple(out)

    head_type = _type(document, head_styles.most_common(1)[0][0], f"stream: the style of most letters of {sum(len(v) for v in heads.values())} running head block(s)") if head_styles else None
    folio_type = _type(document, folio_styles.most_common(1)[0][0], f"stream: the style of most letters of {sum(len(v) for v in folios.values())} folio block(s)") if folio_styles else None
    sources["purchaser_lines_set_aside"] = f"blocks: {stamped} furniture block(s) holding a purchaser's line, never read for a style or a place"
    return places(heads, "running head"), places(folios, "folio"), head_type, folio_type, sources


def _repeats(document: Mapping, pages: Mapping[int, Mapping], parity: Mapping[int, int], size: tuple[float, float]) -> tuple[Furniture, ...]:
    """Every picture and filled or stroked shape that stands at one place on enough pages of one side."""
    sides = Counter(parity.get(n, n % 2) for n in pages)
    found: dict[tuple, set[int]] = defaultdict(set)

    def key(box) -> tuple[float, ...]:
        return tuple(round(v / PLACE_ROUNDING) * PLACE_ROUNDING for v in box)

    for ident, image in document.get("images", {}).items():
        if not image.get("file"):
            continue
        for at in image.get("at", ()):
            n = int(at[0])
            found[("image", ident, parity.get(n, n % 2), key(at[1:5]), None, None)].add(n)
    for n, page in pages.items():
        for x0, top, x1, bottom, fill, stroke in page.get("shapes", ()):
            found[("shape", "", parity.get(n, n % 2), key((x0, top, x1, bottom)), fill, stroke)].add(n)
    out = []
    area = size[0] * size[1] or 1.0
    for (kind, ident, side, box, fill, stroke), on in found.items():
        of = sides.get(side, 0)
        if len(on) < FURNITURE_PAGES or len(on) < FURNITURE_SHARE * of:
            continue
        cover = max(0.0, min(box[2], size[0]) - max(box[0], 0)) * max(0.0, min(box[3], size[1]) - max(box[1], 0)) / area
        name = ident or f"{','.join(str(v) for v in box)}:{fill}:{stroke}"
        out.append(Furniture(kind, name, side, box, len(on), of, min(on), cover >= GROUND, (fill, stroke)))  # type: ignore[arg-type]
    return tuple(sorted(out, key=lambda f: (f.parity, not f.ground, f.kind, f.box)))


def _luminance(colour: str) -> float:
    r, g, b = (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    """The contrast of two colours, as WCAG measures it: 1 (none) to 21."""
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


LEGIBLE = 3.0
"""The least contrast between a type's colour and the ground it is set on (WCAG's for large text)."""


def _mean(path: Path) -> str | None:
    """The mean colour of a stored picture, or None when it cannot be read."""
    from PIL import Image

    try:
        with Image.open(path) as held:
            r, g, b = held.convert("RGB").resize((1, 1)).getpixel((0, 0))  # type: ignore[misc]
    except (OSError, ValueError):
        return None
    return f"#{r:02x}{g:02x}{b:02x}"


def _colours(stream_dir: Path, made: Mapping, document: Mapping, furniture: Sequence[Furniture]) -> dict[str, str]:
    """Furniture id -> the colour it shows: a shape's fill, a picture's mean colour."""
    small = {r["id"]: r.get("small") for r in made.get("repeated", ())}
    out: dict[str, str] = {}
    for f in furniture:
        if f.kind == "shape" and f.paint[0]:
            out[f.ident] = _rgb(f.paint[0])
        elif f.kind == "image":
            held = small.get(f.ident) or document.get("images", {}).get(f.ident, {}).get("file")
            seen = _mean(stream_dir / held) if held else None
            if seen:
                out[f.ident] = seen
    return out


def _page_grounds(colours: Mapping[str, str], furniture: Sequence[Furniture], colour: str | None) -> dict[str, str]:
    """`colours`, and 'page<side>' -> the ground of the page on each side: the picture under it, else the page's fill, else white."""
    out = dict(colours)
    for side in (0, 1):
        ground = next((colours.get(f.ident) for f in furniture if f.parity == side and f.ground and colours.get(f.ident)), None)
        out[f"page{side}"] = ground or colour or "#ffffff"
    return out


def _legible(types: Mapping[str, Type], grounds: Mapping[str, str], furniture: Sequence[Furniture], heads: Sequence[Place], folios: Sequence[Place]) -> tuple[dict[str, Type], list[str]]:
    """Each type that reads too faintly on the ground it will be set on, set
    in the body's colour: white letters printed on a coloured band or panel
    that is not furniture would stand on the bare page. A running head or a
    folio is set on the furniture under its place, when there is some."""
    body = types.get("body")
    out, faint = dict(types), []

    def under(place: Place) -> str:
        x, y = (place.box[0] + place.box[2]) / 2, (place.box[1] + place.box[3]) / 2
        found = [f for f in furniture if f.parity == place.parity and not f.ground and f.box[0] <= x <= f.box[2] and f.box[1] <= y <= f.box[3] and f.ident in grounds]
        # The smallest piece around it is the one it is printed on.
        found.sort(key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        return grounds[found[0].ident] if found else grounds[f"page{place.parity}"]

    for role, kind in list(types.items()):
        if role == "head" and heads:
            ground = [under(p) for p in heads]
        elif role == "folio" and folios:
            ground = [under(p) for p in folios]
        else:
            ground = [grounds["page0"], grounds["page1"]]
        worst = min(contrast(kind.colour, g) for g in ground)
        if worst >= LEGIBLE:
            continue
        better = body.colour if body is not None and min(contrast(body.colour, g) for g in ground) >= LEGIBLE else ("#000000" if _luminance(ground[0]) > 0.18 else "#ffffff")
        out[role] = Type(**{**kind.__dict__, "colour": better, "source": f"{kind.source}; {kind.colour} on {ground[0]} reads too faintly (contrast {worst:.1f}), set in {better}"})
        faint.append(role)
    return out, faint


def _page_colour(made: Mapping) -> tuple[str | None, str]:
    held = made.get("page_colours", {})
    pages = made.get("pages", 0)
    for colour, share in held.items():
        if colour and not colour.lower().startswith("#ffffff") and pages and share >= PAGE_COLOUR_SHARE * pages:
            return _rgb(colour), f"stream: a fill over the whole page, {share} page(s) of it in {pages}"
    return None, "stream: no fill covers half the pages or more"


# --------------------------------------------------------------------------
# The report


def summary(design: Design) -> dict:
    """What the design holds, for the export's report: numbers, names of fonts and colours, and what each was read from."""
    return {
        "page": list(design.page),
        "frames": {("right" if k else "left"): list(v) for k, v in sorted(design.frames.items())},
        "columns": design.columns,
        "gutter": design.gutter,
        "leading": round(design.leading, 3),
        "spacing": design.spacing,
        "justified": design.justified,
        "types": {role: {k: v for k, v in t.__dict__.items()} for role, t in sorted(design.types.items())},
        "headings_in_their_own_style": len(design.styles),
        "page_colour": design.page_colour,
        "furniture": [{"kind": f.kind, "id": f.ident if f.kind == "image" else None, "side": "right" if f.parity else "left", "box": list(f.box), "ground": f.ground, "paint": list(f.paint), "source": f.source} for f in design.furniture],
        "heads": [{"side": "right" if p.parity else "left", "box": list(p.box), "align": p.align, "source": p.source} for p in design.heads],
        "folios": [{"side": "right" if p.parity else "left", "box": list(p.box), "align": p.align, "source": p.source} for p in design.folios],
        "sources": dict(design.sources),
        "missing": list(design.missing),
    }


def render(design: Design) -> str:
    """Counts and measures only."""
    body = design.types.get("body")
    images = sum(1 for f in design.furniture if f.kind == "image")
    shapes = sum(1 for f in design.furniture if f.kind == "shape")
    lines = [
        f"design      page {design.page[0]:g} by {design.page[1]:g}; {design.columns} column(s), gutter {design.gutter:g}; "
        + (f"body {body.size:g} pt {'(embedded)' if body.embedded else '(not embedded)'}, leading {design.leading:.2f}, {'justified' if design.justified else 'ragged'}" if body else "no body type"),
        f"            {len(design.types)} type(s), {len(design.styles)} heading(s) in their own style; furniture: {images} picture place(s), {shapes} shape place(s); "
        f"{len(design.heads)} running head place(s), {len(design.folios)} folio place(s)",
    ]
    lines += [f"            not read: {m}" for m in design.missing]
    return "\n".join(lines)
