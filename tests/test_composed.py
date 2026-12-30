"""A book is loaded, cut and composed in one order, and says why it cannot be (D173)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ttrpg_extract import booklayout, composed, paths, sorting, store
from ttrpg_extract.models import SrdReading, SymbolInks

from test_service import MODEL, answered, asking, place, put  # noqa: F401
from test_sorting import RULE, ruled_book

SRD, GMS = sorting.recipe_of("srd"), sorting.Recipe(kinds=frozenset({"rule"}), readers=frozenset({"anyone"}), labels=True)


def ready(root, recipe=SRD):
    return composed.ready(root, "vorls", recipe, booklayout.PLAIN)


def test_a_build_is_composed_with_what_is_ruled_unread_left_out_and_writes_nothing(tmp_path):
    _cal, page, _home = ruled_book(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    book = ready(tmp_path)
    made = composed.make(book)
    text = " ".join(book.cal.by_id[n.block_id].text for n in made.comp.nodes)
    assert RULE in text and "Quibble" not in text and book.cal.unread_pages[page] in made.comp.left_out.values()
    assert "2 block(s) on pages the profile rules unread" in book.said and made.said and made.applied is None and made.terse is None
    assert sorted(tmp_path.rglob("*")) == before


def test_a_book_that_cannot_be_made_says_why(tmp_path):
    with pytest.raises(composed.NotReady, match="vorls has no extraction and profile"):
        ready(tmp_path)
    cal, _page, home = ruled_book(tmp_path)
    for recipe, why in ((replace(SRD, redact=True), "no stored redaction"), (sorting.recipe_of("terse") if "terse" in sorting.PRESETS else replace(GMS, headings="walls", compact=True), "no compaction")):
        with pytest.raises(composed.NotReady, match=why):
            ready(tmp_path, recipe)
    store.write_model(paths.srd_inks_path(tmp_path, "vorls"), SymbolInks(book="vorls", extraction="another", pages=2, blocks={}, unplaced={}))
    with pytest.raises(composed.NotReady, match="vorls: the stored symbol inks were read for another"):
        ready(tmp_path)


def test_stored_readings_stand_in_for_a_sorting_only_where_what_nobody_read_is_printed(tmp_path):
    cal, _page, home = ruled_book(tmp_path)
    (home / "raw.jsonl").unlink()
    with pytest.raises(composed.NotReady, match="have not been sorted"):
        ready(tmp_path)
    folder = paths.srd_readings_dir(tmp_path, "vorls")
    folder.mkdir(parents=True)
    store.write_model(folder / "a.json", SrdReading(book="vorls", extraction=cal.book.extraction_id, source="reader one", pages=(1,), asked={}, blocks={}))
    assert ready(tmp_path).run == ""
    with pytest.raises(composed.NotReady, match="have not been sorted"):
        ready(tmp_path, GMS)


def test_the_page_says_a_second_reading_is_of_other_terse_lines(place):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF a")
    s, _c = asking(place)
    s.once()
    compact, reread = (paths.book_dir(s.root, "aaa") / f / "v" for f in ("compact", "reread"))
    terse = next(p.recipe for p in sorting.PRESETS.values() if p.recipe.compact)
    answered(s.root, compact / "one", "aaa")
    answered(s.root, reread / "m", "aaa", compaction="v/old")
    answered(s.root, paths.book_dir(s.root, "aaa") / "sort" / "v" / "m", "aaa")
    assert "of other terse lines than those in use (v/one)" in s.builds.unsorted("aaa", "custom", terse.settings())
    answered(s.root, reread / "m", "aaa", compaction="v/one")
    assert s.builds.unsorted("aaa", "custom", terse.settings()) == ""
