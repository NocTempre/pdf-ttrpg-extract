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


# -- a book's design, drawn ---------------------------------------------------

PARAGRAPH = (
    "A vorl tumbles past the gribble and lands where the hero stands, ready to roll again. "
    "Roll two dice for each vorl that tumbles; the higher one wins the round."
)
"""Running text three lines long, with no j, k, q, x or z: a font cut to the letters a page prints holds none of them."""

_LETTERS = "abcdefghilmnoprstuvwy"


def word(n: int) -> str:
    """An invented word for `n`, of letters a page of `PARAGRAPH`s prints:
    each paragraph ends in one of its own, so no two read alike."""
    out, n = "", n + len(_LETTERS) ** 2
    while n:
        n, r = divmod(n, len(_LETTERS))
        out = _LETTERS[r] + out
    return out.capitalize()


PICTURE_H = 60.0


def designed_book(pages: int = 6, *, furniture: bool = True, stamp: str | None = None, pictures: bool = False) -> BookBlocks:
    """A book of two full columns: on each page a heading and paragraphs down
    both columns, and (`furniture`) a running head at the top, outside, and a
    folio alone in the outer bottom corner. Six pages put three on each side,
    as many as a repeat needs to be furniture. `stamp`: a line printed at the
    foot of every page, inside, as a purchaser's line is. `pictures`: on
    each of the first two pages, a picture after the second paragraph and
    another after the fourth; the first of all has a caption under it."""
    b = BookBuilder("vorlbook")
    n = 0
    for page in range(1, pages + 1):
        right = page % 2 == 1
        if furniture:
            b.add("Of Vorls", "page_header", furniture=True, bbox=BBox(x0=470.0 if right else 54.0, top=26.0, x1=558.0 if right else 142.0, bottom=38.0))
            b.add(str(page), "page_footer", furniture=True, bbox=BBox(x0=540.0 if right else 54.0, top=752.0, x1=558.0 if right else 72.0, bottom=764.0))
        if stamp:
            b.add(stamp, "page_footer", furniture=True, bbox=BBox(x0=54.0 if right else 330.0, top=772.0, x1=282.0 if right else 558.0, bottom=782.0))
        b.heading(f"Tumbling Rules {word(page)}")
        for col in range(2):
            here = 0
            while b.y + 4 * BODY_LINE <= MARGIN_BOTTOM:
                b.text(f"{PARAGRAPH} {word(n)} wins.")
                n, here = n + 1, here + 1
                if pictures and page <= 2 and col == 0 and here in (2, 4):
                    picture = b.add("", "picture", height=PICTURE_H)
                    if page == 1 and here == 2:
                        b.caption(f"The vorl {word(n)} at rest.", parent=picture)
            if col == 0:
                b.column_turn()
                b.gap(BODY_LINE)  # off the first heading's baseline: one line across both columns reads as one run
                b.heading(f"Rolling Again {word(page)}")
        b.page_turn()
    return b.build()


def draw_design(book: BookBlocks, path, *, embedded: bool = True, ground: bytes | None = None, band: bool = False, unseen: str | None = None) -> None:
    """Draw `book`'s blocks on pages of its size, each block's words in its
    box: headings in a bold red, the rest in black, running text justified.
    `embedded`: in fonts the PDF holds, cut to the letters printed; else in
    fonts it only names. `ground`: a picture under every page; `band`: a red
    band at the top of every page, behind the running head, which is then
    white. `unseen`: a block of these words is not drawn as text, as a line
    printed in a picture's pixels is not."""
    import pymupdf

    doc = pymupdf.open()
    xref = 0
    red = (0.5, 0.05, 0.1)
    fonts = {False: pymupdf.Font("tiro"), True: pymupdf.Font("tibo")}
    for n in range(1, book.fingerprint.page_count + 1):
        w, h = book.page_sizes[n]
        page = doc.new_page(width=w, height=h)
        if ground is not None:
            xref = page.insert_image(page.rect, xref=xref) if xref else page.insert_image(page.rect, stream=ground)
        if band:
            page.draw_rect(pymupdf.Rect(0, 20, w, 44), color=None, fill=red)
        writers: dict[tuple, pymupdf.TextWriter] = {}
        for block in book.blocks:
            for span in block.spans:
                if span.page != n or block.text == unseen:
                    continue
                if block.label == "picture":
                    page.draw_rect(pymupdf.Rect(span.bbox.x0, span.bbox.top, span.bbox.x1, span.bbox.bottom), color=None, fill=(0.6, 0.6, 0.6))
                    continue
                heading = block.label in ("section_header", "title")
                size = 12.0 if heading else 9.0
                colour = red if heading else (1.0, 1.0, 1.0) if band and block.label == "page_header" else (0.0, 0.0, 0.0)
                box = pymupdf.Rect(span.bbox.x0, span.bbox.top, span.bbox.x1, span.bbox.bottom + 8)
                align = 0 if heading or block.furniture else 3
                if embedded:
                    writer = writers.setdefault(colour, pymupdf.TextWriter(page.rect, color=colour))
                    writer.fill_textbox(box, block.text, font=fonts[heading], fontsize=size, align=align)
                else:
                    left = page.insert_textbox(box, block.text, fontname="tibo" if heading else "tiro", fontsize=size, color=colour, align=align)
                    assert left >= 0, f"{block.id} does not fit its box"
        for colour, writer in writers.items():
            writer.write_text(page, color=colour)
    if embedded:
        doc.subset_fonts()
    doc.set_metadata({"title": book.fingerprint.title})  # as the extraction's fingerprint names it
    doc.save(str(path))


def ground_picture() -> bytes:
    """A small parchment-coloured picture, to lay under a page."""
    import io

    from PIL import Image

    held = io.BytesIO()
    Image.new("RGB", (60, 80), (240, 228, 200)).save(held, "JPEG")
    return held.getvalue()


def stored_design(root, book: BookBlocks, *, pdf_name: str = "vorlbook.pdf", **drawing):
    """`book` drawn as a PDF (`draw_design`, with `drawing`) under
    `root`/_pdfs, and stored under the data directory `root` as the pipeline
    stores a book: its extraction naming that PDF, its profile, and the
    stream read from the PDF. Returns (the calibration, the PDF's path)."""
    from pathlib import Path

    from ttrpg_extract import paths, store, stream
    from ttrpg_extract.calibration import Calibration

    root = Path(root)
    pdf = root / "_pdfs" / pdf_name
    pdf.parent.mkdir(parents=True, exist_ok=True)
    draw_design(book, pdf, **drawing)
    store.save_extraction(root, book.book, {"origin": {"filename": pdf_name}}, book)
    store.save_profile(root, profile_for(book))
    cal = Calibration(store.load_blocks(root, book.book), store.load_profile(root, book.book))
    out = paths.stream_dir(root, book.book)
    stream.read(pdf, out)
    stream.style(out, cal.book)
    return cal, pdf


def store_crops(root, book: BookBlocks, ids, px: tuple[int, int] = (300, 120), dpi: int = 150, whole: bool = False, profile: str = "") -> None:
    """A crop of each picture of `ids`, stored as the `source` step stores
    them for the book's extraction: an image of `px` at `dpi`, of one flat
    colour. `whole`: each taken whole from the PDF, as `source` takes a
    picture that is alone under its box: the file is the picture as the PDF
    holds it (red), and the crop of the page (blue) stands beside it.
    `profile`: the profile digest the record names, as `source` writes it."""
    import hashlib
    import io
    from pathlib import Path

    from PIL import Image

    from ttrpg_extract import paths, pictures

    home = paths.source_dir(Path(root), book.book)
    made = []
    for block_id in ids:
        held = io.BytesIO()
        Image.new("RGB", px, (90, 120, 160)).save(held, "PNG")
        rel = pictures.file_of(block_id)
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_bytes(held.getvalue())
        digest = hashlib.sha256(held.getvalue()).hexdigest()[:16]
        if not whole:
            made.append(pictures.Picture(block_id, rel, sha256=digest, px=px, dpi=dpi))
            continue
        layer = io.BytesIO()
        Image.new("RGB", px, (200, 30, 30)).save(layer, "PNG")
        layer_rel = rel.replace(".png", "-layer.png")
        (home / layer_rel).write_bytes(layer.getvalue())
        crop = {"file": rel, "sha256": digest, "px": list(px), "dpi": dpi}
        made.append(pictures.Picture(block_id, layer_rel, sha256=hashlib.sha256(layer.getvalue()).hexdigest()[:16], px=px, dpi=dpi, crop=crop))
    pictures.store(home, book.extraction_id, made, profile)
