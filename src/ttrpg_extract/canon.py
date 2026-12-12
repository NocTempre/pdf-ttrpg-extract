"""The canon: hard pages that are run every time the prompt changes.

A canon file names pages by book alias and printed folio, with the reason
each one has teeth. It holds no book text. A run tags the canon pages plus a
seeded random draw; a new class of error found in the draw is promoted into
the canon by adding its page to the file.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

from pydantic import Field

from .calibration import Calibration
from .models import Model


class CanonPage(Model):
    book: str
    folio: int = Field(description="Printed folio, as a reader would cite it.")
    why: str = Field(min_length=1, description="What makes the page hard.")


def load(path: Path) -> tuple[CanonPage, ...]:
    """Read a canon file: a TOML document with one [[page]] table per page."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return tuple(CanonPage.model_validate(row) for row in data.get("page", ()))


def pdf_pages(canon: tuple[CanonPage, ...], cal: Calibration) -> tuple[int, ...]:
    """The PDF pages of this book's canon entries, sorted. A folio that falls
    outside the book is an error: a canon that silently shrinks tests nothing."""
    book = cal.book.book
    offset = cal.profile.folio_offset
    pages = sorted({row.folio + offset for row in canon if row.book == book})
    known = set(cal.book.page_sizes)
    missing = [p for p in pages if p not in known]
    if missing:
        raise ValueError(f"canon folios outside {book!r} (pdf pages {missing}); check the profile's folio_offset")
    return tuple(pages)


def random_draw(cal: Calibration, count: int, seed: int, exclude: tuple[int, ...] = ()) -> tuple[int, ...]:
    """`count` pages drawn at random from the pages that have flow blocks,
    excluding the canon's own. Seeded, so a run can be repeated exactly."""
    excluded = set(exclude)
    pool = sorted({b.page for b in cal.flow} - excluded)
    if count >= len(pool):
        return tuple(pool)
    return tuple(sorted(random.Random(seed).sample(pool, count)))
