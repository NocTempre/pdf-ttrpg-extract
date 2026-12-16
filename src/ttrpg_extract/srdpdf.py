"""Drawing a composed SRD as a PDF.

The layout engine is PyMuPDF's `Story`, which lays out HTML. It is imported
when a function here is called and not before, so the rest of the tool does
not need it (it is in the `integration` extra).

Two things about that engine were measured before this was written (D73), and
the code is shaped by them:

- One long story with many tables in it lays out pages that hold less and
  less, and does not finish. So the document is laid out in pieces
  (`srd.Unit`), one story to a piece.
- A table's cells do not wrap below their longest word, so a table of
  many columns can be wider than any page. Such a table is put on a page
  turned on its side, and failing that on a page made as wide as it needs:
  an odd size of page loses no cell, and a cell off the page is lost.
- `Story.place` can report that it filled past the foot of the rectangle it
  was given, when a table stands at the foot; once by a whole page, and what
  was drawn there was lost. So a table is never left to the engine to break:
  it is measured first in a rectangle of its own, moved to a new page when it
  fits one, and cut between rows by this code when it does not.

An upright page can be laid out in columns (D87). Pieces run down a column,
then the next column, then the next page. A table too wide for a column and
not for the frame ends the columns where it comes: it is laid across the
frame under the lowest thing in any of them, and the columns begin again
under it. A turned or wider page has one column.

Nothing is trusted from what was asked: where each element went is read back
from the engine (`Story.element_positions`) and checked by `srd.placement`,
and where the file's words stand is read from the file (`page_words`).

The pages can be laid out in a book's own design (`designkit.Sheet`, D146):
its page size, the frame of each side of a spread, its gutter, its type, its
font programs; once every page is written, the sheet draws the book's
furniture under each upright page and its running head and folio over it, in
place of the foot line. A page turned or widened for a table stays bare.
"""

from __future__ import annotations

import io
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import srd

PAGE = "letter"
MARGIN = 54.0
GUTTER = 14.0  # between two columns of a page
GAP = 4.0  # between one piece and the next
MIN_ROOM = 30.0  # less than this left in a column: the next piece begins the next one
KEEP_WITH_NEXT = 72.0  # a piece that begins with a heading is not begun in less room than this
HEAD_AND_TABLE = 200.0  # of a table under a bare heading, as much as this is kept with the heading
PAGE_CAP = 20_000
WIDER_PAGES = (1000.0, 1300.0, 1700.0, 2300.0, 3200.0)  # widths, in points, of the pages a table is tried on when it fits no page turned on its side
_TALL = 1_000_000.0
_SHRINKS = 4  # times a piece is laid out again in a shorter rectangle before what it did is taken
_FOOT_SIZE = 8.0
PICTURE_HEIGHT = 0.8
"""The most of a frame's height a picture is drawn at: room is left for its caption under it."""


class Sheet(Protocol):
    """A book's design for the layout (`designkit.Sheet`)."""

    page: tuple[float, float]
    gutter: float
    css: str
    setter: srd.Setter

    def frame(self, page: int) -> tuple[float, float, float, float]: ...

    def archive(self): ...

    def dress(self, doc, positions: Sequence[srd.Position]) -> Mapping[str, int]: ...


HELD_REACH = 0.8  # share of the gutter a line laid out as printed may run into
HELD_SHRINK = 0.8  # the smallest share of its size a picture is drawn at to stand where the book prints it


@dataclass(frozen=True)
class Held:
    """Where the book prints a unit, for a layout that holds the book's pages:
    its page in the written file (the book's, less the pages left out before
    it), and for a unit printed where the book prints it, the column and the
    top of its first line's box; else the points to leave above it."""

    page: int
    column: int | None = None
    top: float | None = None
    space: float = 0.0
    wide: bool = False  # the book prints it across the frame's columns
    left: float | None = None  # where its lines begin, when the book sets them in from the column's edge
    printed: bool = True  # False: a replacement begun where the block it replaces stood, and kept to the frame's rules from there
    scale: float = 1.0  # a picture drawn smaller than the book prints it, its foot and middle kept: room made for a replacement


def lay_out(
    units: Sequence[srd.Unit],
    out: Path,
    *,
    title: str = "",
    css: str = srd.CSS,
    foot: str = "",
    columns: int = 1,
    sheet: Sheet | None = None,
    images: Mapping[str, bytes] | None = None,
    held: Mapping[str, Held] | None = None,
) -> srd.Layout:
    """Write `units` to `out` as a PDF and say where everything went.

    `foot` is printed small at the foot of every page with the page number,
    outside the frame the pieces are laid out in. `columns` is how many
    columns an upright page has. With a `sheet`, the pages are the book's
    design and its style sheet replaces `css`, and the sheet dresses them
    in place of the foot line. `images`: file name -> bytes of each picture
    a unit's markup names.

    `held`: unit's first node id -> where the book prints it (`Held`). A
    unit of a later page of the book begins a page of its own, a page of the
    book with nothing laid out on it is written empty, and a unit printed
    where the book prints it begins in its column no higher than its top;
    another stands its space below what comes before it. The layout's
    `spill` says how many pages more than one each page of the book took."""
    import pymupdf

    if columns < 1:
        raise ValueError("a page has at least one column")
    started = time.time()
    upright = pymupdf.paper_rect(PAGE) if sheet is None else pymupdf.Rect(0, 0, *sheet.page)
    turned = pymupdf.Rect(0, 0, upright.height, upright.width)
    # Pages a table is tried on, in order: upright, turned on its side, then turned and wider and wider.
    boxes = (upright, turned, *(pymupdf.Rect(0, 0, width, upright.width) for width in WIDER_PAGES))
    gutter = GUTTER if sheet is None else sheet.gutter
    archive = sheet.archive() if sheet is not None else None
    if images:
        archive = archive if archive is not None else pymupdf.Archive()
        for name, data in images.items():
            archive.add(data, name)
    css = sheet.css if sheet is not None else css
    setter = sheet.setter if sheet is not None else None

    def frame_of(page_box, number: int):
        """The frame of page `number`: the sheet's for its side of the spread on an upright page; the margin's on any other."""
        if sheet is not None and page_box is upright:
            return pymupdf.Rect(sheet.frame(number))
        return page_box + (MARGIN, MARGIN, -MARGIN, -MARGIN)

    def make(markup: str):
        return pymupdf.Story(html=f"<body>{markup}</body>", user_css=css, archive=archive)

    box = upright
    frame = first = frame_of(box, 1)
    frames: dict[int, tuple[float, float, float, float]] = {}  # the frame of every page that is not upright, or whose side's frame is not the first page's
    turned_pages: list[int] = []
    filled: dict[int, list[list[float]]] = {}  # page -> the rectangles drawn in
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    positions: list[srd.Position] = []
    failures: list[tuple[str, str]] = []
    chunks: dict[str, list[tuple[int, int]]] = {}
    classes: dict[str, tuple] = {}  # table node id -> what `table_class` found
    # `band` is where the columns being filled begin on the page; `feet` is where each of them will go on from.
    state = {"dev": None, "pages": 0, "top": frame.y0, "col": 0, "band": frame.y0, "feet": [frame.y0] * columns, "wide": False, "across": 0, "blank": 0.0, "source": None, "began": 1, "indent": 0.0, "printed": False}
    spill: dict[int, int] = {}
    first_source = [0]  # as printed: the page the first unit is laid out from

    def across() -> int:
        """How many columns stand side by side where pieces are being placed."""
        return 1 if state["wide"] or box is not upright else columns

    def strip(within, n: int, k: int) -> tuple[float, float]:
        """(left, right) of column `k` of `n` in the frame `within`."""
        if n == 1:
            return within.x0, within.x1
        width = (within.width - gutter * (n - 1)) / n
        left = within.x0 + k * (width + gutter)
        return left, left + width

    def column():
        """The column pieces are being placed in, from where its band begins to the foot of the frame;
        in from its left edge where the book sets the piece so (`Held.left`)."""
        left, right = strip(frame, across(), state["col"])
        if state["printed"]:
            # As printed, every line ends where the book breaks it: a line a little longer in the engine's
            # measure than the book's goes on into the gutter, short of the next column, and is not broken again.
            right += gutter * HELD_REACH
        return pymupdf.Rect(left + state["indent"], state["band"], right, frame.y1)

    def open_page() -> None:
        nonlocal frame
        if state["dev"] is None:
            if state["pages"] >= PAGE_CAP:
                raise RuntimeError(f"the layout passed {PAGE_CAP} pages; stopped")
            if held and state["source"] is not None and sheet is not None and hasattr(sheet, "laid_from"):
                sheet.laid_from[state["pages"] + 1] = state["source"] - first_source[0] + 1  # its side and folio are its source page's
            state["dev"] = writer.begin_page(box)
            state["pages"] += 1
            frame = frame_of(box, state["pages"])
            state["top"] = state["band"] = frame.y0
            state["col"] = 0
            state["feet"] = [frame.y0] * columns
            if box is not upright or tuple(frame) != tuple(first):
                frames[state["pages"]] = tuple(frame)
            if box is not upright:
                turned_pages.append(state["pages"])

    def close_page() -> None:
        if state["dev"] is not None:
            writer.end_page()
            state["dev"] = None
            state["col"] = 0

    def advance() -> None:
        """What is left of this column is not used: what comes next begins the next column, or the next page."""
        if state["dev"] is not None and state["col"] + 1 < across():
            state["col"] += 1
            state["top"] = state["band"]
        else:
            close_page()

    def whole_column() -> bool:
        """At the top of a column as tall as the frame: there is no more room to be had by moving on."""
        return state["dev"] is None or state["top"] <= state["band"] <= frame.y0

    def end_band(leaves_blank: bool = False) -> None:
        """End the columns here: what comes next begins under the lowest thing in any of them."""
        if state["dev"] is None:
            return
        low = max(state["feet"])
        if leaves_blank:
            state["blank"] += sum(low - f for f in state["feet"])
        state["top"] = state["band"] = low
        state["col"] = 0
        state["feet"] = [low] * columns
        if frame.y1 - low < MIN_ROOM and not state["printed"]:
            close_page()

    def turn(to) -> None:
        """Pages from here on have the size `to`: upright, or another size for a table too wide for an upright page."""
        nonlocal box, frame
        if box is not to:
            close_page()
            box = to
            frame = frame_of(box, state["pages"] + 1)

    def stage(page, wide: bool = False) -> None:
        """What comes next goes on a page of the size `page`: in a column of it, or (`wide`) across its frame."""
        turn(page)
        wide = wide and columns > 1 and box is upright
        if wide != state["wide"]:
            end_band(leaves_blank=wide)
            state["wide"] = wide

    # A picture held where the book prints it is the foot of the columns it stands in, for text that is not
    # held line by line (a page flowed again round a replacement): known before the text, drawn after it.
    standing: dict[int, list[tuple[float, float, float, float]]] = {}
    for u in units if held else ():
        h = held.get(u.node_ids[0])
        if u.kind == "picture" and h is not None and h.top is not None and h.left is not None and u.size[0] > 0 and u.size[1] > 0:
            s = min(1.0, (upright.width - h.left) / u.size[0], (upright.height - h.top) / u.size[1])
            w, ht = u.size[0] * s, u.size[1] * s
            standing.setdefault(h.page, []).append((h.left + (w - w * h.scale) / 2, h.top + ht - ht * h.scale, h.left + (w + w * h.scale) / 2, h.top + ht))

    def foot(col=None) -> float:
        """Where the column being filled ends: the frame's foot, or a held picture's top below what is there."""
        limit = frame.y1
        if held and not state["printed"] and state["dev"] is not None and state["pages"] == state["began"]:
            x0, x1 = (col.x0, col.x1) if col is not None else strip(frame, across(), state["col"])
            for p in standing.get(state["source"], ()):
                if p[0] < x1 and x0 < p[2] and p[1] >= state["top"]:
                    limit = min(limit, p[1] - GAP)
        return limit

    def room() -> float:
        return foot() - state["top"] if state["dev"] is not None else frame.height

    def drew(col, top: float, foot_of_piece: float) -> None:
        """Note what was drawn: where its column goes on from, and the rectangle the file's words are checked against."""
        feet = state["feet"]
        feet[state["col"]] = max(feet[state["col"]], foot_of_piece + GAP)
        runs = filled.setdefault(state["pages"], [])
        if runs and runs[-1][0] == col.x0 and runs[-1][2] == col.x1 and runs[-1][1] <= top <= runs[-1][3] + GAP + 1:
            runs[-1][3] = max(runs[-1][3], foot_of_piece)  # the next piece down the same column
        else:
            runs.append([col.x0, top, col.x1, foot_of_piece])

    def settle(foot_of_piece: float) -> None:
        state["top"] = foot_of_piece + GAP
        if frame.y1 - state["top"] < MIN_ROOM and not state["printed"]:  # as printed, the book says where the next piece begins
            advance()

    def placed(story, col) -> list[srd.Position]:
        """Where the engine says the last `place` put each element, and the rectangle that was asked for."""
        page, got = state["pages"], []
        asked = (col.x0, state["top"], col.x1, frame.y1)

        def note(pos) -> None:
            if pos.id:
                x0, y0, x1, y1 = pos.rect
                got.append(srd.Position(pos.id, page, x0, y0, x1, y1, bool(pos.open_close & 1), asked))

        story.element_positions(note)
        return got

    def measure(markup: str, element_id: str, within=None) -> tuple[float, float]:
        """(height, right edge) of `markup` laid out by itself at the width of `within`, or of the column being filled."""
        left, right_edge = (within.x0, within.x1) if within is not None else strip(frame, across(), 0)
        story = make(markup)
        _, done = story.place(pymupdf.Rect(left, 0, right_edge, _TALL))
        right = [0.0]

        def note(pos) -> None:
            if pos.id == element_id:
                right[0] = max(right[0], pos.rect[2])

        story.element_positions(note)
        return pymupdf.Rect(done).height, right[0]

    def place_text(unit: srd.Unit) -> None:
        story = make(unit.html)
        while unit.opens and not state["printed"] and state["dev"] is not None and room() < KEEP_WITH_NEXT and not whole_column():
            advance()  # more than once under a table laid across the frame, where every column is as short as the first
        more = 1
        while more:
            open_page()
            col = column()
            at_top = whole_column()
            # As printed, text goes where the book prints it, past the frame where it does (the frame is the
            # common reach of the book's pages, and a line box stands below its letters' feet): to the page's foot.
            limit = box.y1 if state["printed"] else foot(col)
            low = limit
            for _ in range(_SHRINKS):
                # A second `place` before a `draw` lays the same content out again (measured, D73), so a
                # placement that ran past the foot is asked for again in a rectangle that ends above
                # the element that ran over, which then begins the next column.
                more, done = story.place(pymupdf.Rect(col.x0, state["top"], col.x1, low))
                got = placed(story, col)
                over = [p.y0 for p in got if p.y1 > limit + srd.FRAME_TOLERANCE]
                if not over or min(over) - 0.5 <= state["top"] + 1:
                    break
                low = min(over) - 0.5
            done = pymupdf.Rect(done)
            if more and done.height <= 0:
                # Nothing of it fits what is left of the column. Nothing was drawn, so nothing is lost by asking again in the next.
                if at_top:
                    failures.append((unit.node_ids[0], "nothing of the piece fits a whole page; it and the rest of its piece are not drawn"))
                    return
                advance()
                continue
            positions.extend(got)
            story.draw(state["dev"])
            drew(col, state["top"], done.y1)
            if more:
                advance()
            else:
                settle(done.y1)

    def table_class(unit: srd.Unit, node_id: str):
        """(type size, page size, across the frame): the largest type the
        whole table fits a column of an upright page in; failing that, the
        frame of an upright page, across its columns; failing that, a page
        turned on its side; failing that, the smallest type on the first
        wider page it fits, so that no cell is drawn off the page. The widest
        page with the smallest type when it fits none, which the frame check
        then names."""
        if node_id in classes:
            return classes[node_id]
        probe = srd.chunk_id(node_id, 0)
        tries = []
        if columns > 1:
            left, right_edge = strip(first, columns, 0)
            tries.append((upright, pymupdf.Rect(left, 0, right_edge, _TALL), False, srd.TABLE_CLASSES))
        for page in boxes:
            sizes = srd.TABLE_CLASSES if page in (upright, turned) else srd.TABLE_CLASSES[-1:]
            tries.append((page, first if page is upright else frame_of(page, 0), columns > 1 and page is upright, sizes))
        found = (srd.TABLE_CLASSES[-1], boxes[-1], False)
        for page, within, wide, sizes in tries:
            fits = next((cls for cls in sizes if measure(srd.table_html(probe, unit.rows, cls, setter), probe, within)[1] <= within.x1 + srd.FRAME_TOLERANCE), None)
            if fits is not None:
                found = (fits, page, wide)
                break
        classes[node_id] = found
        return found

    def place_table(unit: srd.Unit) -> None:
        node_id = unit.node_ids[0]
        rows = unit.rows
        cls, page, wide = table_class(unit, node_id)
        stage(page, wide or (page is upright and printed_across(unit)))
        state["across"] += state["wide"]
        pieces = chunks.setdefault(node_id, [])

        def height(start: int, count: int) -> float:
            element = srd.chunk_id(node_id, start)
            return measure(srd.table_html(element, rows[start : start + count], cls, setter), element)[0]

        start = 0
        whole = height(0, len(rows))
        if whole <= frame.height:
            # It fits a column, and it may be not what is left of this one: kept whole, in the first place it fits.
            while state["dev"] is not None and whole > room() and not whole_column():
                advance()
        while start < len(rows):
            open_page()
            col = column()
            left = len(rows) - start
            count = left if (start == 0 and whole <= room()) or height(start, left) <= room() else 0
            if not count:
                low, high = 0, left  # the most rows that fit: `low` rows fit, `high` do not
                while high - low > 1:
                    mid = (low + high) // 2
                    if height(start, mid) <= room():
                        low = mid
                    else:
                        high = mid
                count = low
            if not count:
                if not whole_column():
                    advance()
                    continue
                count = 1  # one row taller than a page: drawn, and the frame check will name it
            element = srd.chunk_id(node_id, start)
            story = make(srd.table_html(element, rows[start : start + count], cls, setter))
            more, done = story.place(pymupdf.Rect(col.x0, state["top"], col.x1, frame.y1))
            positions.extend(placed(story, col))
            story.draw(state["dev"])
            drew(col, state["top"], pymupdf.Rect(done).y1)
            if more:
                failures.append((node_id, f"the rows from {start} did not all go where they were measured to fit"))
            pieces.append((start, count))
            start += count
            if start < len(rows):
                advance()
            else:
                settle(pymupdf.Rect(done).y1)
        turn(upright)

    def printed_where(unit: srd.Unit) -> bool:
        """The book says where the unit stands on its page (`held`)."""
        h = held.get(unit.node_ids[0]) if held else None
        return bool(h and h.top is not None and h.printed)

    def printed_across(unit: srd.Unit) -> bool:
        """The book prints the unit across the frame (`held`)."""
        h = held.get(unit.node_ids[0]) if held else None
        return bool(h and h.wide)

    def place_picture(unit: srd.Unit) -> None:
        """A picture whole, in a column: as wide as the book prints it, made
        smaller to fit the column and `PICTURE_HEIGHT` of the frame; begun in
        the next column when what is left of this one cannot hold it. One the
        book prints across the frame is laid across it (`held`)."""
        stage(upright, printed_across(unit))
        element = unit.node_ids[0]
        left, right = strip(frame, across(), 0)
        width, height = unit.size
        if width <= 0 or height <= 0:
            failures.append((element, "the picture has no size"))
            return
        scale = min(1.0, (right - left) / width, (1.0 if held else PICTURE_HEIGHT) * frame.height / height)
        width, height = width * scale, height * scale
        if held and state["dev"] is not None and HELD_SHRINK * height <= room() - GAP < height:
            # Where the book prints it: drawn a little smaller to stand there, not on the next page.
            width, height = width * (room() - GAP) / height, room() - GAP
        while state["dev"] is not None and room() < height + GAP and not whole_column():
            advance()  # more than once under a table laid across the frame, where every column is as short as the first
        open_page()
        col = column()
        story = make(srd.picture_html(element, unit.image, width, height))
        more, done = story.place(pymupdf.Rect(col.x0, state["top"], col.x1, frame.y1))
        if more:
            failures.append((element, "the picture does not fit a whole column; it is not drawn"))
            return
        positions.extend(placed(story, col))
        story.draw(state["dev"])
        done = pymupdf.Rect(done)
        if held and printed_where(unit):
            # As printed, a picture stands where the book prints it and the text goes on where the book sets it:
            # text the book runs around a picture's outline stands inside the picture's box.
            filled.setdefault(state["pages"], []).append([col.x0, state["top"], col.x1, done.y1])
            return
        drew(col, state["top"], done.y1)
        settle(done.y1)

    def float_picture(unit: srd.Unit, h: Held) -> None:
        """Draw a picture at (`h.left`, `h.top`) as large as the book prints it, made smaller only to stay on the page."""
        element = unit.node_ids[0]
        width, height = unit.size
        if width <= 0 or height <= 0:
            failures.append((element, "the picture has no size"))
            return
        open_page()
        scale = min(1.0, (box.width - h.left) / width, (box.height - h.top) / height)
        full_w, full_h = width * scale, height * scale
        w, ht = full_w * h.scale, full_h * h.scale  # smaller where a replacement needs the room: its foot and middle stay
        rect = pymupdf.Rect(h.left + (full_w - w) / 2, h.top + full_h - ht, h.left + (full_w + w) / 2, h.top + full_h)
        story = make(srd.picture_html(element, unit.image, rect.width, rect.height))
        more, done = story.place(rect + (0, 0, 1, 1))
        if more:
            failures.append((element, "the picture does not fit where the book prints it; it is not drawn"))
            return
        positions.extend(placed(story, rect))
        story.draw(state["dev"])
        filled.setdefault(state["pages"], []).append([rect.x0, rect.y0, rect.x1, rect.y1])

    def hold(unit: srd.Unit) -> None:
        """Begin the unit where the book prints it (`held`)."""
        h = held.get(unit.node_ids[0]) if held else None
        state["indent"] = 0.0
        if h is None:
            return
        if state["source"] is None:
            state["source"] = first_source[0] = h.page
        while state["source"] < h.page:
            if state["pages"] < state["began"]:
                open_page()  # a page of the book with nothing laid out on it is written empty
            if state["pages"] > state["began"]:
                spill[state["source"]] = state["pages"] - state["began"]
            close_page()
            state["source"] += 1
            state["began"] = state["pages"] + 1
        stage(upright, h.wide)  # across the frame, or back in the columns under what was
        open_page()
        # Where the book begins it, when that is not above what is already there; the gap kept after a piece
        # (`settle`) is the book's to give, so a piece the book sets right under the last one is set there.
        # The book can print a piece above the frame's top (a title over the page): on a band at the frame's top, no higher than the book prints it.
        band = min(state["band"], h.top) if h.top is not None and state["band"] <= frame.y0 + 0.5 and not any(filled.get(state["pages"], ())) else state["band"]
        if h.wide and h.top is not None:
            state["top"] = max(state["top"] - GAP, band, h.top)
        elif h.column is not None and h.top is not None and h.column < across():
            if h.column != state["col"]:
                # Another column of the band, before this one too: a picture the book prints beside the text before it.
                state["col"] = h.column
                state["top"] = max(band, state["feet"][h.column] - GAP, h.top)
            else:
                state["top"] = max(state["top"] - GAP, band, h.top)
        else:
            state["top"] += max(0.0, h.space - GAP)
        if h.left is not None and h.column == state["col"]:
            state["indent"] = h.left - strip(frame, across(), state["col"])[0]

    for at, unit in enumerate(units):
        if held and unit.kind == "picture" and printed_where(unit) and held[unit.node_ids[0]].left is not None and state["source"] == held[unit.node_ids[0]].page:
            # A picture printed on the page being filled stands where the book prints it, as large, before or
            # after the text around it: the flow goes on from where it was.
            float_picture(unit, held[unit.node_ids[0]])
            continue
        # Only a piece the book gives a place on its page is set as printed: past the frame, into the gutter,
        # whatever room is left. A piece set in another's place (a replacement) keeps every rule of the frame.
        state["printed"] = bool(held) and printed_where(unit)
        if held:
            hold(unit)
        if unit.kind == "table":
            place_table(unit)
            continue
        if unit.kind == "picture":
            place_picture(unit)
            continue
        following = units[at + 1] if at + 1 < len(units) else None
        heads_table = unit.bare and following is not None and following.kind == "table" and not state["printed"]  # as printed, the book has placed the two
        if heads_table and columns > 1:
            # A heading with a table right under it goes where the table goes: its column, across the frame, or
            # its turned page. It is begun where the whole table can follow it when the two fit a column, since
            # a table that fits a column is moved to one whole; and where some of the table can, when they do not.
            cls, page, wide = table_class(following, following.node_ids[0])
            stage(page, wide)
            element = srd.chunk_id(following.node_ids[0], 0)
            under, _ = measure(srd.table_html(element, following.rows, cls, setter), element)
            head, _ = measure(unit.html, unit.node_ids[0])
            need = head + GAP + under
            if need > frame.height:
                need = KEEP_WITH_NEXT + min(under, HEAD_AND_TABLE)
            while state["dev"] is not None and room() < need and not whole_column():
                advance()
        else:
            stage(upright, printed_across(unit))
            if heads_table and state["dev"] is not None:
                # A heading with a table right under it: begun where some of the table can follow it.
                element = srd.chunk_id(following.node_ids[0], 0)
                under, _ = measure(srd.table_html(element, following.rows, "", setter), element)
                if room() < KEEP_WITH_NEXT + min(under, HEAD_AND_TABLE):
                    close_page()
        place_text(unit)
    if held and state["source"] is not None and state["pages"] > state["began"]:
        spill[state["source"]] = state["pages"] - state["began"]
    close_page()
    if state["pages"] == 0:
        writer.begin_page(upright)
        writer.end_page()
        state["pages"] = 1
    writer.close()

    doc = pymupdf.open("pdf", buffer.getvalue())
    dressed = None
    if sheet is not None:
        dressed = dict(sheet.dress(doc, positions))
    else:
        for number, page in enumerate(doc, 1):
            line = f"{foot}   {number}" if foot else str(number)
            page.insert_text((MARGIN, page.rect.y1 - MARGIN / 2), line, fontsize=_FOOT_SIZE, fontname="helv", color=(0.5, 0.5, 0.5))
    if title:
        doc.set_metadata({"title": title})
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out), garbage=3, deflate=True)
    doc.close()
    if held:
        # As printed, text stands where the book prints it, past the frame where the book's does: a page's
        # frame is the reach of the frame and of all it holds, read back and judged as far.
        for p in positions:
            was = frames.get(p.page, tuple(first))
            reach = (min(was[0], p.x0), min(was[1], p.y0), max(was[2], p.x1), max(was[3], p.y1))
            if reach != tuple(was):
                frames[p.page] = tuple(round(v, 2) for v in reach)
    return srd.Layout(
        pages=state["pages"],
        frame=tuple(first),
        frames=frames,
        positions=tuple(positions),
        chunks={k: tuple(v) for k, v in chunks.items()},
        failures=tuple(failures),
        seconds=time.time() - started,
        columns=columns,
        filled={page: tuple(tuple(r) for r in runs) for page, runs in filled.items()},
        across=state["across"],
        blank=state["blank"],
        turned_pages=tuple(turned_pages) if sheet is not None else None,
        dressed=dressed,
        spill=spill,
    )


READ_BEYOND = 3.0
"""Points past a page's frame the words of a page in a book's design are read: its running head and folio stand further out."""


def _clip(page, layout: srd.Layout | None = None, number: int = 0):
    """The page less the foot line; in a book's design, the page's frame and a little more, its furniture's words apart."""
    import pymupdf

    if layout is not None and layout.dressed is not None:
        return pymupdf.Rect(layout.frames.get(number, layout.frame)) + (-READ_BEYOND, -READ_BEYOND, READ_BEYOND, READ_BEYOND)
    return page.rect + (0, 0, 0, -MARGIN * 0.75)


def page_texts(pdf: Path, layout: srd.Layout | None = None, whole: bool = False) -> tuple[str, ...]:
    """The text of each page of a written file, inside the frame: the foot line, or a design's running head and folio, is not read. `whole`: every word of the page."""
    import pymupdf

    with pymupdf.open(str(pdf)) as doc:
        if whole or layout is None or layout.dressed is None:
            return tuple(page.get_text() if whole else page.get_text(clip=_clip(page, layout, n)) for n, page in enumerate(doc, 1))
        return tuple(" ".join(w[4] for w in _inside(page, _clip(page, layout, n))) for n, page in enumerate(doc, 1))


def _inside(page, clip) -> list:
    """The page's words whose middle stands inside `clip`: a clip takes every
    word that touches it, and a folio whose line box touches the frame is no
    word of the running text."""
    return [w for w in page.get_text("words", clip=clip) if clip.y0 <= (w[1] + w[3]) / 2 <= clip.y1 and clip.x0 <= (w[0] + w[2]) / 2 <= clip.x1]


def page_words(pdf: Path, layout: srd.Layout | None = None) -> tuple[tuple[tuple[float, float, float, float], ...], ...]:
    """The box of every word of each page of a written file, the foot line or a design's furniture apart: where the words stand, and not what they are."""
    import pymupdf

    with pymupdf.open(str(pdf)) as doc:
        return tuple(tuple((w[0], w[1], w[2], w[3]) for w in _inside(page, _clip(page, layout, n))) for n, page in enumerate(doc, 1))
