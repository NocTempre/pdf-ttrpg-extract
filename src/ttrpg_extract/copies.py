"""Two files of one document (D136).

Two files with the same bytes are one book. Two files whose bytes differ are
still one document when every page prints the same words once the lines that
stand on most pages are set aside: running heads, folios, and a purchaser's
line, which is what a second purchase of the same book changes. A revision
changes words on some page, so it stays a book of its own; when most of its
pages are the same it is said to be another version.

A document with too few words to tell (a scan with no text layer) is told
only by its bytes.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

REPEATED = 0.5
"""A line on at least this share of a document's pages stands on most pages and is set aside."""

LEAST_LETTERS = 500
"""A document whose kept lines hold fewer letters than this is told by its bytes alone."""

SAME, VERSION, OTHER = "same", "version", "other"


def page_lines(pdf: Path) -> list[list[str]] | None:
    """Each page's lines as the PDF's text layer gives them, spaces made one; None when the file cannot be read."""
    try:
        import pypdfium2
    except ImportError:
        return None
    try:
        doc = pypdfium2.PdfDocument(str(pdf))
    except Exception:  # noqa: BLE001 - any file pdfium refuses is one it cannot tell
        return None
    try:
        pages = []
        for index in range(len(doc)):
            page = doc[index]
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_range()
            finally:
                textpage.close()
                page.close()
            pages.append([" ".join(line.split()) for line in text.splitlines() if line.strip()])
        return pages
    except Exception:  # noqa: BLE001
        return None
    finally:
        doc.close()


def fingerprint(pages: Sequence[Sequence[str]] | None) -> list[str] | None:
    """A digest of each page's lines, those on most pages set aside; None when
    there are too few letters to tell the document by."""
    if not pages:
        return None
    on = Counter(line for page in pages for line in set(page))
    most = max(2, REPEATED * len(pages))
    kept = [[line for line in page if on[line] < most] for page in pages]
    if sum(sum(c.isalpha() for c in line) for page in kept for line in page) < LEAST_LETTERS:
        return None
    return [hashlib.sha256("\n".join(page).encode("utf-8")).hexdigest()[:16] for page in kept]


def compare(a: Sequence[str], b: Sequence[str]) -> tuple[str, int]:
    """(`same`, `version` or `other`; how many pages of the longer differ).
    Another version shares at least half the pages of the longer document."""
    if list(a) == list(b):
        return SAME, 0
    longer = max(len(a), len(b))
    shared = sum((Counter(a) & Counter(b)).values())
    return (VERSION if shared * 2 >= longer else OTHER), longer - shared
