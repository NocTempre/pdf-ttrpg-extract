"""What a book prints, composed: loaded, cut, put together in one order (D173).

    calibration   a book's blocks through its profile, its turned tables with them
    ready         everything a build by some settings reads, or why it cannot be made
    make          the book cut by those settings and composed
    compose       the steps every printing takes: compose, terse lines, mend, redact

The order of the steps is kept here: terse lines go in before mending, since
mending joins the blocks they stand for (D148), and redactions are applied to
what will be printed (D144). `export`, `preview`, `srd` and `source` read a
book by this module and write files; nothing here writes or prints. What a
person should be told is in `Composed.said` and `NotReady`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import outline, paths, store, stream
from .calibration import Calibration
from .models import SrdReading, SrdRedaction, SymbolInks

if TYPE_CHECKING:
    from . import compact, sorting, srd, srdcut, srdredact


class NotReady(ValueError):
    """Why the book cannot be made so, in words for a person."""


# --------------------------------------------------------------------------
# What is stored with a book
# --------------------------------------------------------------------------


def calibration(root: Path, book: str) -> Calibration:
    """A book's blocks through its profile, with the tables and pictures its PDF prints turned (D131)."""
    blocks = store.load_blocks(root, book)
    return Calibration(blocks, store.load_profile(root, book), stream.turned(paths.stream_dir(root, book), blocks))


def navigation_of(root: Path, cal: Calibration) -> dict | None:
    """The book's navigation record, or None when it has none or it was made from another extraction."""
    found = paths.navigation_path(root, cal.book.book)
    nav = store.read_json(found) if found.exists() else None
    return nav if isinstance(nav, dict) and nav.get("extraction") == cal.book.extraction_id else None


def sections(root: Path, cal: Calibration) -> dict[str, tuple[str, ...]]:
    """Each block's bookmark titles, outermost first (`navigation.sections`), from the PDF's own bookmarks."""
    from . import navigation

    return navigation.sections(cal, navigation_of(root, cal), navigation.bookmarks_of(paths.stream_dir(root, cal.book.book)))


def left_unread(root: Path, cal: Calibration, name: str | None = None) -> tuple[dict[str, str], str, str]:
    """(what is left unread, the outline run it goes by or 'none', the line
    that says so): by the book's outline, and where none can be used by the
    pages the profile rules unread alone (D170). `NotReady` when a run was
    named and cannot be used."""
    unread, note = outline.left_unread(root, cal, name)
    if unread is not None:
        return unread, note, f"unread      by outline run {note}: {len(unread)} block(s)"
    if name is not None:
        raise NotReady(note)
    unread = {b.id: cal.unread_pages[b.page] for b in cal.flow if b.page in cal.unread_pages}
    return unread, "none", f"unread      {note}; {len(unread)} block(s) on pages the profile rules unread"


def symbol_inks(root: Path, cal: Calibration) -> tuple[dict, str]:
    """(block id -> the ink of each named symbol in it, a note). Inks read for
    another extraction are placed on its blocks, and the build does not mix.
    With none stored, symbols are printed by name alone and the note says so."""
    file = paths.srd_inks_path(root, cal.book.book)
    if not file.exists():
        return {}, "none stored: a named symbol is printed with no word for its ink (srd-inks reads them from the PDF)"
    stored = store.read_model(file, SymbolInks)
    if stored.book != cal.book.book or stored.extraction != cal.book.extraction_id:
        raise NotReady("the stored symbol inks were read for another book or another extraction")
    placed = sum(1 for row in stored.blocks.values() for ink in row if ink is not None)
    return dict(stored.blocks), f"{placed} symbol(s) with an ink in {len(stored.blocks)} block(s), {sum(stored.unplaced.values())} with none"


def _stored(home: Path, cal: Calibration, model: type, what: str) -> list:
    """Every file of a folder of the book, in the order of their names. One
    made from another extraction names that one's blocks and sentences."""
    found = []
    for file in sorted(home.glob("*.json")) if home.is_dir() else ():
        one = store.read_model(file, model)
        if one.book != cal.book.book or one.extraction != cal.book.extraction_id:
            raise NotReady(f"the {what} {file.stem} was made from another book or another extraction")
        found.append(one)
    return found


def srd_readings(root: Path, cal: Calibration) -> tuple[list[SrdReading], str]:
    """(the book's stored readings, a note)."""
    found = _stored(paths.srd_readings_dir(root, cal.book.book), cal, SrdReading, "reading")
    return found, f"{len(found)} stored reading(s), asked about {len({i for r in found for i in r.asked})} block(s)"


def srd_redactions(root: Path, cal: Calibration) -> tuple[list[SrdRedaction], str]:
    """(the book's stored redactions, a note)."""
    found = _stored(paths.srd_redactions_dir(root, cal.book.book), cal, SrdRedaction, "redaction")
    return found, f"{len(found)} stored redaction(s), {len({n for r in found for n in r.names})} name(s) listed"


# --------------------------------------------------------------------------
# A build by a recipe
# --------------------------------------------------------------------------

REDACTIONS, COMPACT, REREAD, SORT = "redactions", "compact", "reread", "sort"


def wants(recipe: sorting.Recipe) -> tuple[str, ...]:
    """The stored work a build by `recipe` is made from, in the order a
    person is told what is missing. The service asks this of the files and
    `ready` of what is in them."""
    return (*((REDACTIONS,) if recipe.redact else ()), *((COMPACT, REREAD) if recipe.compact else ()), SORT)


def readings_do(recipe: sorting.Recipe) -> bool:
    """Whether stored readings stand in for a sorting: only where a passage
    nobody read is printed, for without a sorting none was."""
    return recipe.labels and recipe.unread


@dataclass(frozen=True)
class Ready:
    """A book, and all that a build of it reads."""

    root: Path
    cal: Calibration
    recipe: sorting.Recipe
    found: sorting.Sorted | None
    run: str  # the sorting run it is cut by; '' when stored readings do
    readings: Sequence[SrdReading]
    inks: Mapping[str, Any]
    unread: Mapping[str, str]
    said: str  # what is left unread, in words
    redactions: Sequence[SrdRedaction] | None = None
    compaction: compact.Compaction | None = None

    @property
    def book(self) -> str:
        return self.cal.book.book


def ready(root: Path, book: str, recipe: sorting.Recipe, layout: Any) -> Ready:
    """The book, when it can be cut by these settings and laid out by
    `layout`; `NotReady` otherwise. A build with the stored redactions is
    Markdown only, so its layout is not looked at (D144)."""
    from . import booklayout, sorting

    if book not in paths.stored_books(root):
        raise NotReady(f"{book} has no extraction and profile")
    cal = calibration(root, book)
    try:
        unread, _run, said = left_unread(root, cal)
        found, run = sorting.stored(root, cal)
        readings = srd_readings(root, cal)[0] if recipe.labels else []
        inks, _note = symbol_inks(root, cal)
        redactions, compaction = None, None
        for want in wants(recipe):
            if want == REDACTIONS:
                redactions, _note = srd_redactions(root, cal)
                if not redactions:
                    raise NotReady("it has no stored redaction (srd-redact stores one)")
            elif want == COMPACT:  # terse lines come from a stored, verified run, or the build is refused (D148)
                from . import compact

                compaction, why = compact.stored(root, cal)
                if compaction is None:
                    raise NotReady(why)
            elif want == REREAD and compaction is not None and compaction.read is None:  # every section would print the book's words under a title that says terse lines
                raise NotReady(f"its terse lines (run {compaction.run}) are not read again yet (`reread`)")
            elif want == SORT and found is None and not (readings and readings_do(recipe)):
                raise NotReady(run)
        if not recipe.redact and (why := booklayout.unready(cal, root, layout)):  # a setting with no data behind it refuses (D147)
            raise NotReady(why)
    except NotReady as why:
        raise NotReady(f"{book}: {why}") from None
    return Ready(root, cal, recipe, found, run if found is not None else "", readings, inks, unread, said, redactions, compaction)


# --------------------------------------------------------------------------
# The steps of a printing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Composed:
    comp: srd.Composition  # what is printed
    printed: int  # nodes before mending: the accounting of blocks is of these
    mended: srd.Mended
    made: srdcut.Made | None  # the cut, when there was one
    terse: compact.Applied | None
    applied: srdredact.Applied | None  # the redactions, with the footnotes they need
    said: tuple[str, ...]


def compose(
    cal: Calibration, unread: Mapping[str, str] | None, made: srdcut.Made | None, inks: Mapping[str, Any],
    compaction: compact.Compaction | None = None, redactions: Sequence[SrdRedaction] | None = None,
) -> Composed:
    """One book composed, with what `unread` names and `made` cuts left out."""
    from . import srd

    comp = srd.compose(cal, unread, made.cut if made is not None else None, inks)
    said, terse, applied = [srd.render_composition(comp)], None, None
    if compaction is not None:
        from . import compact

        terse = compact.apply(cal, comp, made.cut, compaction)
        said.append(compact.render_applied(compaction, terse))
        comp = terse.comp
    # The accounting above is of blocks; from here a paragraph the extraction broke in two is one node.
    printed, mended = len(comp.nodes), srd.mend(cal, comp)
    comp = mended.comp
    if redactions is not None and comp.nodes:
        from . import srdredact

        applied = srdredact.apply(comp, redactions)
        comp = applied.comp
    return Composed(comp, printed, mended, made, terse, applied, tuple(said))


def make(book: Ready) -> Composed:
    """A build's book: cut by its recipe, then composed. An export and its preview both lay out this."""
    from . import sorting

    over = sections(book.root, book.cal) if book.recipe.subjects else None
    made = sorting.cut(book.cal, book.found, book.recipe, book.readings, over)
    return compose(book.cal, book.unread, made, book.inks, book.compaction, book.redactions)
