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
"""

from __future__ import annotations

import io
import time
from collections.abc import Sequence
from pathlib import Path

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


def lay_out(units: Sequence[srd.Unit], out: Path, *, title: str = "", css: str = srd.CSS, foot: str = "", columns: int = 1) -> srd.Layout:
    """Write `units` to `out` as a PDF and say where everything went.

    `foot` is printed small at the foot of every page with the page number,
    outside the frame the pieces are laid out in. `columns` is how many
    columns an upright page has."""
    import pymupdf

    if columns < 1:
        raise ValueError("a page has at least one column")
    started = time.time()
    upright = pymupdf.paper_rect(PAGE)
    turned = pymupdf.Rect(0, 0, upright.height, upright.width)
    # Pages a table is tried on, in order: upright, turned on its side, then turned and wider and wider.
    boxes = (upright, turned, *(pymupdf.Rect(0, 0, width, upright.width) for width in WIDER_PAGES))
    box = upright
    frame = box + (MARGIN, MARGIN, -MARGIN, -MARGIN)
    frames: dict[int, tuple[float, float, float, float]] = {}  # the frame of every page that is not upright
    filled: dict[int, list[list[float]]] = {}  # page -> the rectangles drawn in
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    positions: list[srd.Position] = []
    failures: list[tuple[str, str]] = []
    chunks: dict[str, list[tuple[int, int]]] = {}
    classes: dict[str, tuple] = {}  # table node id -> what `table_class` found
    # `band` is where the columns being filled begin on the page; `feet` is where each of them will go on from.
    state = {"dev": None, "pages": 0, "top": frame.y0, "col": 0, "band": frame.y0, "feet": [frame.y0] * columns, "wide": False, "across": 0, "blank": 0.0}

    def across() -> int:
        """How many columns stand side by side where pieces are being placed."""
        return 1 if state["wide"] or box is not upright else columns

    def strip(within, n: int, k: int) -> tuple[float, float]:
        """(left, right) of column `k` of `n` in the frame `within`."""
        if n == 1:
            return within.x0, within.x1
        width = (within.width - GUTTER * (n - 1)) / n
        left = within.x0 + k * (width + GUTTER)
        return left, left + width

    def column():
        """The column pieces are being placed in, from where its band begins to the foot of the frame."""
        left, right = strip(frame, across(), state["col"])
        return pymupdf.Rect(left, state["band"], right, frame.y1)

    def open_page() -> None:
        if state["dev"] is None:
            if state["pages"] >= PAGE_CAP:
                raise RuntimeError(f"the layout passed {PAGE_CAP} pages; stopped")
            state["dev"] = writer.begin_page(box)
            state["pages"] += 1
            state["top"] = state["band"] = frame.y0
            state["col"] = 0
            state["feet"] = [frame.y0] * columns
            if box is not upright:
                frames[state["pages"]] = tuple(frame)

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
        if frame.y1 - low < MIN_ROOM:
            close_page()

    def turn(to) -> None:
        """Pages from here on have the size `to`: upright, or another size for a table too wide for an upright page."""
        nonlocal box, frame
        if box is not to:
            close_page()
            box = to
            frame = box + (MARGIN, MARGIN, -MARGIN, -MARGIN)

    def stage(page, wide: bool = False) -> None:
        """What comes next goes on a page of the size `page`: in a column of it, or (`wide`) across its frame."""
        turn(page)
        wide = wide and columns > 1 and box is upright
        if wide != state["wide"]:
            end_band(leaves_blank=wide)
            state["wide"] = wide

    def room() -> float:
        return frame.y1 - state["top"] if state["dev"] is not None else frame.height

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
        if frame.y1 - state["top"] < MIN_ROOM:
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
        story = pymupdf.Story(html=f"<body>{markup}</body>", user_css=css)
        _, done = story.place(pymupdf.Rect(left, 0, right_edge, _TALL))
        right = [0.0]

        def note(pos) -> None:
            if pos.id == element_id:
                right[0] = max(right[0], pos.rect[2])

        story.element_positions(note)
        return pymupdf.Rect(done).height, right[0]

    def place_text(unit: srd.Unit) -> None:
        story = pymupdf.Story(html=f"<body>{unit.html}</body>", user_css=css)
        while unit.opens and state["dev"] is not None and room() < KEEP_WITH_NEXT and not whole_column():
            advance()  # more than once under a table laid across the frame, where every column is as short as the first
        more = 1
        while more:
            open_page()
            col = column()
            at_top = whole_column()
            foot = frame.y1
            for _ in range(_SHRINKS):
                # A second `place` before a `draw` lays the same content out again (measured, D73), so a
                # placement that ran past the foot is asked for again in a rectangle that ends above
                # the element that ran over, which then begins the next column.
                more, done = story.place(pymupdf.Rect(col.x0, state["top"], col.x1, foot))
                got = placed(story, col)
                over = [p.y0 for p in got if p.y1 > frame.y1 + srd.FRAME_TOLERANCE]
                if not over or min(over) - 0.5 <= state["top"] + 1:
                    break
                foot = min(over) - 0.5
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
            left, right_edge = strip(upright + (MARGIN, MARGIN, -MARGIN, -MARGIN), columns, 0)
            tries.append((upright, pymupdf.Rect(left, 0, right_edge, _TALL), False, srd.TABLE_CLASSES))
        for page in boxes:
            sizes = srd.TABLE_CLASSES if page in (upright, turned) else srd.TABLE_CLASSES[-1:]
            tries.append((page, page + (MARGIN, MARGIN, -MARGIN, -MARGIN), columns > 1 and page is upright, sizes))
        found = (srd.TABLE_CLASSES[-1], boxes[-1], False)
        for page, within, wide, sizes in tries:
            fits = next((cls for cls in sizes if measure(srd.table_html(probe, unit.rows, cls), probe, within)[1] <= within.x1 + srd.FRAME_TOLERANCE), None)
            if fits is not None:
                found = (fits, page, wide)
                break
        classes[node_id] = found
        return found

    def place_table(unit: srd.Unit) -> None:
        node_id = unit.node_ids[0]
        rows = unit.rows
        cls, page, wide = table_class(unit, node_id)
        stage(page, wide)
        state["across"] += state["wide"]
        pieces = chunks.setdefault(node_id, [])

        def height(start: int, count: int) -> float:
            element = srd.chunk_id(node_id, start)
            return measure(srd.table_html(element, rows[start : start + count], cls), element)[0]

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
            story = pymupdf.Story(html=f"<body>{srd.table_html(element, rows[start : start + count], cls)}</body>", user_css=css)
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

    for at, unit in enumerate(units):
        if unit.kind == "table":
            place_table(unit)
            continue
        following = units[at + 1] if at + 1 < len(units) else None
        heads_table = unit.bare and following is not None and following.kind == "table"
        if heads_table and columns > 1:
            # A heading with a table right under it goes where the table goes: its column, across the frame, or
            # its turned page. It is begun where the whole table can follow it when the two fit a column, since
            # a table that fits a column is moved to one whole; and where some of the table can, when they do not.
            cls, page, wide = table_class(following, following.node_ids[0])
            stage(page, wide)
            element = srd.chunk_id(following.node_ids[0], 0)
            under, _ = measure(srd.table_html(element, following.rows, cls), element)
            head, _ = measure(unit.html, unit.node_ids[0])
            need = head + GAP + under
            if need > frame.height:
                need = KEEP_WITH_NEXT + min(under, HEAD_AND_TABLE)
            while state["dev"] is not None and room() < need and not whole_column():
                advance()
        else:
            stage(upright)
            if heads_table and state["dev"] is not None:
                # A heading with a table right under it: begun where some of the table can follow it.
                element = srd.chunk_id(following.node_ids[0], 0)
                under, _ = measure(srd.table_html(element, following.rows, ""), element)
                if room() < KEEP_WITH_NEXT + min(under, HEAD_AND_TABLE):
                    close_page()
        place_text(unit)
    close_page()
    if state["pages"] == 0:
        writer.begin_page(upright)
        writer.end_page()
        state["pages"] = 1
    writer.close()

    doc = pymupdf.open("pdf", buffer.getvalue())
    for number, page in enumerate(doc, 1):
        line = f"{foot}   {number}" if foot else str(number)
        page.insert_text((MARGIN, page.rect.y1 - MARGIN / 2), line, fontsize=_FOOT_SIZE, fontname="helv", color=(0.5, 0.5, 0.5))
    if title:
        doc.set_metadata({"title": title})
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out), garbage=3, deflate=True)
    doc.close()
    return srd.Layout(
        pages=state["pages"],
        frame=tuple(upright + (MARGIN, MARGIN, -MARGIN, -MARGIN)),
        frames=frames,
        positions=tuple(positions),
        chunks={k: tuple(v) for k, v in chunks.items()},
        failures=tuple(failures),
        seconds=time.time() - started,
        columns=columns,
        filled={page: tuple(tuple(r) for r in runs) for page, runs in filled.items()},
        across=state["across"],
        blank=state["blank"],
    )


def _clip(page):
    """The page less the foot line."""
    return page.rect + (0, 0, 0, -MARGIN * 0.75)


def page_texts(pdf: Path) -> tuple[str, ...]:
    """The text of each page of a written file, inside the frame: the foot line is not read."""
    import pymupdf

    with pymupdf.open(str(pdf)) as doc:
        return tuple(page.get_text(clip=_clip(page)) for page in doc)


def page_words(pdf: Path) -> tuple[tuple[tuple[float, float, float, float], ...], ...]:
    """The box of every word of each page of a written file, the foot line apart: where the words stand, and not what they are."""
    import pymupdf

    with pymupdf.open(str(pdf)) as doc:
        return tuple(tuple((w[0], w[1], w[2], w[3]) for w in page.get_text("words", clip=_clip(page))) for page in doc)
