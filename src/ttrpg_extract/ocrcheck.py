"""A written book read back by OCR: what its ink says, not its text layer.

A layout checks itself against the text it put in the file (`srd.read_back`).
That reads the file's text layer, which holds words a reader never sees:
text under a picture, in white, clipped away. OCR reads the rendered page
instead, so it says what a reader of the written book sees: each piece
expected on a page is read there, each piece set in by a conversion is read
there, and each piece the conversion took out is read nowhere on it.

A piece is read when most of its runs of three words are found in what OCR
read off its page and the page after (a piece the book goes on with over
the page), the page's lines read down each half of the page; a piece taken
out is seen still when most of its runs that no piece shown there also
holds are found on its own page. Nothing here
prints the book's words: the report is ids and counts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import ocr

READ = 0.6  # share of a piece's runs of three words found on its pages for the piece to be read there
SEEN = 0.5  # share found on its page for a piece taken out to be seen there still
DPI = 150


@dataclass(frozen=True)
class Expected:
    """A piece the written book should show, or should not."""

    node_id: str
    page: int  # the book page it is laid out from
    text: str
    kind: str  # 'kept' (the book's own), 'put' (set in by a conversion), 'cleared' (taken out by it)


@dataclass(frozen=True)
class PageCheck:
    page: int  # the book page
    written: tuple[int, ...]  # the pages of the written file laid out from it
    kept: int
    kept_read: int
    put: int
    put_read: int
    cleared: int
    cleared_seen: int
    unread: tuple[str, ...]  # pieces expected and not read
    seen: tuple[str, ...]  # pieces taken out and read still


@dataclass(frozen=True)
class OcrCheck:
    engine: str
    dpi: int
    pages: tuple[PageCheck, ...]

    @property
    def ok(self) -> bool:
        return all(p.put_read == p.put and not p.cleared_seen for p in self.pages)

    def summary(self) -> dict[str, object]:
        def total(name: str) -> int:
            return sum(getattr(p, name) for p in self.pages)

        return {
            "engine": self.engine,
            "dpi": self.dpi,
            "pages": len(self.pages),
            "kept": total("kept"),
            "kept_read": total("kept_read"),
            "put": total("put"),
            "put_read": total("put_read"),
            "cleared": total("cleared"),
            "cleared_seen": total("cleared_seen"),
            "unread": {p.page: list(p.unread) for p in self.pages if p.unread},
            "seen": {p.page: list(p.seen) for p in self.pages if p.seen},
        }


def shingles(text: str) -> set[tuple[str, ...]]:
    """The runs of three words of `text`, in lower case, letters and digits
    only; the words themselves for a piece of fewer than three."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 3:
        return {(w,) for w in words}
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def share(piece: str, page: set[tuple[str, ...]]) -> float:
    """How much of a piece's runs of three words a page's reading holds; 1 for a piece of no words."""
    own = shingles(piece)
    if not own:
        return 1.0
    words = {w for s in page for w in s}
    found = sum(1 for s in own if (s in page if len(s) == 3 else s[0] in words))
    return found / len(own)


def read_pages(pdf: Path, pages: Sequence[int], engine: ocr.Engine, dpi: int = DPI) -> dict[int, set[tuple[str, ...]]]:
    """Written page -> the runs of three words OCR reads off it."""
    import pymupdf
    from PIL import Image

    out: dict[int, set[tuple[str, ...]]] = {}
    with pymupdf.open(str(pdf)) as doc:
        for number in pages:
            if not 1 <= number <= doc.page_count:
                continue
            pix = doc[number - 1].get_pixmap(dpi=dpi)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            # The engine gives the lines of a page across its columns; a piece is read down its column.
            middle = pix.width / 2
            lines = sorted(engine(image), key=lambda line: ((line.box[0] + line.box[2]) / 2 >= middle, line.box[1]))
            out[number] = shingles(" ".join(line.text for line in lines))
    return out


def check(pdf: Path, expected: Sequence[Expected], written: Mapping[int, Sequence[int]], engine: ocr.Engine, dpi: int = DPI) -> OcrCheck:
    """Each book page's pieces against what OCR reads off the pages written
    from it (`written`: book page -> written pages) and from the page after."""
    pages = sorted({p for ps in written.values() for p in ps})
    read = read_pages(pdf, pages, engine, dpi)
    by_page: dict[int, list[Expected]] = {}
    for e in expected:
        by_page.setdefault(e.page, []).append(e)
    order = sorted(written)
    out = []
    for at, page in enumerate(order):
        own: set[tuple[str, ...]] = set().union(*(read.get(w, set()) for w in written[page]))
        after = set().union(*(read.get(w, set()) for w in written[order[at + 1]])) if at + 1 < len(order) else set()
        counts = {"kept": [0, 0], "put": [0, 0], "cleared": [0, 0]}
        unread, seen = [], []
        shown = set().union(*(shingles(e.text) for e in by_page.get(page, ()) if e.kind != "cleared"))
        for e in by_page.get(page, ()):
            c = counts[e.kind]
            c[0] += 1
            if e.kind == "cleared":
                # Only what no piece shown on the page also says tells a piece taken out: a heading its replacement repeats is not it.
                distinct = shingles(e.text) - shown
                if distinct and sum(1 for x in distinct if x in own) / len(distinct) >= SEEN:
                    c[1] += 1
                    seen.append(e.node_id)
            elif share(e.text, own | after) >= READ:
                c[1] += 1
            else:
                unread.append(e.node_id)
        out.append(PageCheck(page, tuple(written[page]), *counts["kept"], *counts["put"], *counts["cleared"], tuple(unread), tuple(seen)))
    return OcrCheck(getattr(engine, "name", "engine"), dpi, tuple(out))
