"""Synthetic books for tests.

No test may use a real book or embed book text. Build pages here instead:
invented words on a plausible two-column letter page.

    b = BookBuilder()
    h = b.heading("Tumbling")
    p = b.text("Tumbling lets a character roll past a foe.")
    b.column_turn()
    b.page_turn()
    book = b.build()
"""

from __future__ import annotations

from ttrpg_extract.models import BBox, Block, BlockLabel, BookBlocks, BookProfile, Fingerprint, PageRequest, Span

PAGE_W, PAGE_H = 612.0, 792.0
MARGIN_TOP, MARGIN_BOTTOM = 54.0, 738.0
COLUMNS = ((54.0, 294.0), (318.0, 558.0))
BODY_LINE = 11.0
HEADING_LINE = 18.0
GAP = 4.0
CHARS_PER_LINE = 48

FINGERPRINT = Fingerprint(page_count=1, title="Synthetic Rulebook")


class BookBuilder:
    """Lays blocks down a column, top to bottom, with explicit turns.

    `column_turn` from the last column is a page turn. Count pages from the
    built book (`build().fingerprint.page_count`), not by hand.
    """

    def __init__(self, book: str = "synth") -> None:
        self.book = book
        self.page = 1
        self.col = 0
        self.y = MARGIN_TOP
        self.blocks: list[Block] = []
        self._n = 0

    # -- placement -------------------------------------------------------

    def column_turn(self) -> None:
        if self.col + 1 < len(COLUMNS):
            self.col += 1
            self.y = MARGIN_TOP
        else:
            self.page_turn()

    def page_turn(self) -> None:
        self.page += 1
        self.col = 0
        self.y = MARGIN_TOP

    def gap(self, points: float) -> None:
        """Extra vertical space before the next block (a pitch break)."""
        self.y += points

    def add(
        self,
        text: str,
        label: BlockLabel = "text",
        *,
        height: float | None = None,
        furniture: bool = False,
        heading_level: int | None = None,
        table_shape: tuple[int, int] | None = None,
        bbox: BBox | None = None,
        parent_id: str | None = None,
    ) -> Block:
        if bbox is None:
            if height is None:
                lines = max(1, -(-len(text) // CHARS_PER_LINE))
                height = lines * BODY_LINE
            x0, x1 = COLUMNS[self.col]
            bbox = BBox(x0=x0, top=self.y, x1=x1, bottom=self.y + height)
            self.y = bbox.bottom + GAP
        prefix = "tables" if label == "table" else "pictures" if label == "picture" else "texts"
        block = Block(
            id=f"#/{prefix}/{self._n}",
            order=self._n,
            label=label,
            spans=(Span(page=self.page, bbox=bbox),),
            text=text,
            furniture=furniture,
            heading_level=heading_level,
            table_shape=table_shape,
            parent_id=parent_id,
        )
        self._n += 1
        self.blocks.append(block)
        return block

    # -- shapes ----------------------------------------------------------

    def text(self, text: str) -> Block:
        return self.add(text)

    def heading(self, text: str, level: int = 1) -> Block:
        return self.add(text, "section_header", height=HEADING_LINE, heading_level=level)

    def table(self, rows: list[list[str]]) -> Block:
        text = "\n".join(" | ".join(r) for r in rows)
        shape = (len(rows), max(len(r) for r in rows))
        return self.add(text, "table", height=len(rows) * BODY_LINE, table_shape=shape)

    def caption(self, text: str, parent: Block | None = None) -> Block:
        """A caption. `parent` is the float Docling filed it under, if any."""
        return self.add(text, "caption", height=BODY_LINE, parent_id=parent.id if parent else None)

    def footer(self, text: str) -> Block:
        """A running footer, placed in the bottom margin without moving the cursor."""
        box = BBox(x0=COLUMNS[0][0], top=PAGE_H - 36.0, x1=COLUMNS[-1][1], bottom=PAGE_H - 26.0)
        return self.add(text, "page_footer", furniture=True, bbox=box)

    # -- results ---------------------------------------------------------

    def build(self) -> BookBlocks:
        pages = {b.page for b in self.blocks} or {1}
        return BookBlocks(
            book=self.book,
            fingerprint=Fingerprint(page_count=max(pages), title=FINGERPRINT.title),
            docling_version="0.0.0-synthetic",
            page_sizes={p: (PAGE_W, PAGE_H) for p in range(1, max(pages) + 1)},
            blocks=tuple(self.blocks),
        )


def profile_for(book: BookBlocks, **changes: object) -> BookProfile:
    """A profile matching BookBuilder's page design."""
    base = dict(
        book=book.book,
        fingerprint=book.fingerprint,
        body_line_height=BODY_LINE,
        heading_floor=15.0,
        pitch_break=24.0,
    )
    base.update(changes)
    return BookProfile(**base)


def request_for(book: BookBlocks, page: int, context: int = 2) -> PageRequest:
    """The request the pipeline would send for one page."""
    body = [b for b in book.blocks if not b.furniture]
    here = tuple(b for b in body if b.page == page)
    before = tuple(b for b in body if b.page == page - 1)[-context:] if context else ()
    return PageRequest(
        request_id=f"{book.book}-p{page:04d}",
        book=book.book,
        page=page,
        blocks=here,
        context_before=before,
    )
