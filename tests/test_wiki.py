"""A TiddlyWiki of one book or several: synthetic books only."""

from __future__ import annotations

import json

import pytest
import re
from datetime import datetime, timezone

from synth import BookBuilder, profile_for

from ttrpg_extract import navigation, sourcedoc, wiki
from ttrpg_extract.calibration import Calibration

def line(b: BookBuilder, text: str) -> None:
    """One short narrow line of body size: a body-size heading, under the display heading above it."""
    block = b.add(text, "text", height=11.0)
    box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
    b.blocks[-1] = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})


WHEN = datetime(2026, 12, 15, 9, 30, 5, 123000, tzinfo=timezone.utc)


def written(tmp_path, alias: str, second: str):
    """A book of two display headings, each with an "Abilities" under it,
    and an index; written as its source document."""
    b = BookBuilder(alias)
    b.heading("Vorl Lore")
    b.text("Every vorl tumbles; a grey vorl tumbles twice.")
    b.heading("Grey Vorls")
    line(b, "Abilities")
    b.text("A grey vorl may Tumble ''twice'' a day // see the [[gate]].")
    b.table([["Roll", "Result"], ["1", "Tumbles"], ["2", "Sits"]])
    b.page_turn()
    b.heading(second)
    b.text("They keep to the gate in every weather and are seldom seen apart from it.")
    line(b, "Abilities")
    b.text("A tarrow keeps the gate and never tumbles.")
    b.page_turn()
    index_head = b.heading("Index")
    index_line = b.text("Tumbles 1 Gate 2")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    unread = {index_head.id: "index", index_line.id: "index"}
    source = sourcedoc.make(cal, unread, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    out = tmp_path / alias / "source" / f"{alias}.md"
    sourcedoc.write(source, out, title=f"{alias}: source document")
    _, entries = sourcedoc.read(out)
    return wiki.Book(alias, f"The Book of {second}", cal, entries, out.parent, navigation.make(cal, None, unread))


def test_each_section_and_term_is_a_tiddler_and_every_value_is_a_string(tmp_path):
    one = written(tmp_path, "vv", "Tarrows")
    made = wiki.make([one], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    assert all(isinstance(v, str) for t in made.tiddlers for v in t.values()), "TiddlyWiki reads every field as a string"
    assert {t["created"] for t in made.tiddlers} == {"20261215093005123"}, "YYYYMMDDhhmmssXXX, UTC"
    assert len(by) == len(made.tiddlers), "no two tiddlers share a title"
    # The same heading twice is told apart by the heading above it.
    assert {"Abilities (Grey Vorls)", "Abilities (Tarrows)"} <= set(by) and "Abilities" not in by
    assert by["Abilities (Grey Vorls)"]["tags"] == "[[Grey Vorls]]" and by["Grey Vorls"]["tags"] == "[[The Book of Tarrows]]"
    assert by["Grey Vorls"]["list"] == "[[Abilities (Grey Vorls)]]" and by[wiki.ROOT]["list"] == "[[The Book of Tarrows]]"
    assert '<<toc-selective-expandable tag:"""The Book of Tarrows""">>' in by["The Book of Tarrows"]["text"]
    text = by["Abilities (Grey Vorls)"]["text"]
    assert text.startswith(wiki.PRAGMA + "\n\n"), "CamelCase words do not link"
    assert "'" + wiki.JOIN + "'twice'" + wiki.JOIN + "'" in text and "/" + wiki.JOIN + "/" in text and "[" + wiki.JOIN + "[gate]" + wiki.JOIN + "]" in text, "markup in the book's words is broken"
    assert "|!Roll|!Result|\n|1|Tumbles|\n|2|Sits|" in text
    assert "''See:'' [[Gate]] · [[Tumbles]]" in text, "links to the index's terms its words name"
    assert by["Tumbles"]["tags"] == wiki.INDEX and "* [[Abilities (Grey Vorls)]], page 1" in by["Tumbles"]["text"]
    assert by[wiki.INDEX]["text"] == "* [[Gate]]\n* [[Tumbles]]"
    assert by["Abilities (Grey Vorls)"]["book"] == "vv" and by["Abilities (Grey Vorls)"]["page"] == "1"
    report = wiki.render(made, [one])
    assert "vorl" not in report.lower() and "tarrow" not in report.lower() and "2 index term(s)" in report


def test_two_books_share_their_index_terms(tmp_path):
    made = wiki.make([written(tmp_path, "vv", "Tarrows"), written(tmp_path, "ww", "Snibbets")], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    assert by[wiki.ROOT]["list"] == "[[The Book of Tarrows]] [[The Book of Snibbets]]"
    # "Grey Vorls" stands in both books, under the same heading: told apart by book and folio.
    assert {"Grey Vorls (The Book of Tarrows, p. 1)", "Grey Vorls (The Book of Snibbets, p. 1)"} <= set(by)
    assert by["Tumbles"]["text"].count("* [[") == 4 and by["Tumbles"]["text"].count("(The Book of Snibbets") == 2, "one term, its sections in each book"


def test_markup_at_a_line_start_and_a_pipe_in_a_cell_are_kept_as_printed():
    assert wiki.plain("!Bold claim\n* not a list\nplain") == f"{wiki.JOIN}!Bold claim\n{wiki.JOIN}* not a list\nplain"
    assert wiki.plain("A <b> tag and 3 < 4 and R&amp; done") == f"A <{wiki.JOIN}b> tag and 3 < 4 and R&{wiki.JOIN}amp; done"
    made = wiki.Made()
    assert wiki._table([["a|b", "c"]], made) == f"|!a{wiki.PIPE}b|!c|" and made.counts["pipes"] == 1
    # TiddlyWiki 5.4.1 merged a cell of "~" into the one above and dropped a "^"; a joiner keeps each as printed.
    assert wiki._table([["h", "i"], ["~", "^"], ["<", ", x"]], made).splitlines()[1:] == [f"|{wiki.JOIN}~|{wiki.JOIN}^|", f"|{wiki.JOIN}<|{wiki.JOIN}, x|"]
    # It read "<<x" broken once as the tag <x>, and three quotes as bold after the first: each character of a doubled mark is broken.
    assert wiki.plain("<<x>>") == f"<{wiki.JOIN}<{wiki.JOIN}x>{wiki.JOIN}>" and wiki.plain("'" * 3) == f"'{wiki.JOIN}'{wiki.JOIN}'"
    assert re.sub(wiki.JOIN, "", wiki.plain("x ''y'' //z// [[w]]")) == "x ''y'' //z// [[w]]", "only an invisible joiner is added"


def test_the_wiki_is_written_as_a_json_array(tmp_path):
    made = wiki.make([written(tmp_path, "vv", "Tarrows")], WHEN)
    wiki.write(made, tmp_path / "out" / "vv.tiddlers.json")
    held = json.loads((tmp_path / "out" / "vv.tiddlers.json").read_text(encoding="utf-8"))
    assert isinstance(held, list) and held == made.tiddlers


def test_the_command_refuses_a_book_with_no_source_and_writes_the_wiki_and_its_record(tmp_path):
    from synth import BookBuilder as Builder

    from ttrpg_extract import cli, paths, store

    one = written(tmp_path / "made", "vv", "Tarrows")
    root = tmp_path / "data"
    store.save_extraction(root, "vv", {}, one.cal.book)
    store.save_profile(root, one.cal.profile)
    assert cli.main(["--data-dir", str(root), "wiki", "--book", "vv"]) == cli.EXIT_REFUSED, "no source document yet"
    home = paths.source_dir(root, "vv")
    home.mkdir(parents=True)
    for f in (tmp_path / "made" / "vv" / "source").rglob("*"):
        if f.is_file():
            (home / f.relative_to(tmp_path / "made" / "vv" / "source")).parent.mkdir(parents=True, exist_ok=True)
            (home / f.relative_to(tmp_path / "made" / "vv" / "source")).write_bytes(f.read_bytes())
    store.write_json(paths.navigation_path(root, "vv"), dict(one.navigation))
    # The program's own vendor folder holds the empty file wherever the installer ran, so the test names one that is not there.
    assert cli.main(["--data-dir", str(root), "wiki", "--book", "vv", "--name", "lore", "--empty", str(tmp_path / "no-such.html")]) == cli.EXIT_OK
    record = store.read_json(paths.exports_dir(root) / "lore.json")
    held = json.loads((paths.exports_dir(root) / "lore.tiddlers.json").read_text(encoding="utf-8"))
    assert record["files"] == ["lore.tiddlers.json"] and record["terms"] == 2 and any(t["title"] == "Tumbles" for t in held)
    empty = tmp_path / "empty.html"
    empty.write_text(EMPTY, encoding="utf-8")
    assert cli.main(["--data-dir", str(root), "wiki", "--book", "vv", "--name", "lore", "--empty", str(empty)]) == cli.EXIT_OK
    assert store.read_json(paths.exports_dir(root) / "lore.json")["files"] == ["lore.html", "lore.tiddlers.json"]
    assert stores((paths.exports_dir(root) / "lore.html").read_text(encoding="utf-8"))[1][-3]["text"] == "vv"
    empty.write_text("<html>no store</html>", encoding="utf-8")
    assert cli.main(["--data-dir", str(root), "wiki", "--book", "vv", "--name", "lore", "--empty", str(empty)]) == cli.EXIT_REFUSED
    assert Builder  # the synthetic builder is the only source of words here


EMPTY = '<!doctype html><html><body><script class="tiddlywiki-tiddler-store" type="application/json">[{"title":"$:/core"}]</script><div id="storeArea" style="display:none;"></div></body></html>'
"""The shape of TiddlyWiki's empty file (5.2 and later), without its core."""


def stores(page):
    """Each tiddler store of a TiddlyWiki file, read as TiddlyWiki reads it."""
    import re

    return [json.loads(m) for m in re.findall(r'<script class="tiddlywiki-tiddler-store" type="application/json">(.*?)</script>', page, re.S)]


def test_one_html_file_holds_the_tiddlers_in_a_store_of_their_own_and_no_word_ends_its_script():
    made = wiki.Made(tiddlers=[{"title": "Contents", "text": "</script><script>alert(1)</script> and \u2028"}], counts={})
    page = wiki.as_html(made, EMPTY, "Vorls")
    core, own = stores(page)
    assert core == [{"title": "$:/core"}] and page.index("tiddler-store", page.index("$:/core")) < page.index('id="storeArea"')
    assert own[0]["text"] == "</script><script>alert(1)</script> and \u2028" and page.count("</script>") == 2
    assert {t["title"]: t["text"] for t in own[1:]} == {"$:/SiteTitle": "Vorls", "$:/SiteSubtitle": "made from the books' own text", "$:/DefaultTiddlers": "[[Contents]]"}
    with pytest.raises(ValueError):
        wiki.as_html(made, "<html><body></body></html>", "Vorls")


def test_a_section_under_a_table_that_names_its_thing_takes_the_heading_above(tmp_path):
    from ttrpg_extract.models import BlockOverride

    b = BookBuilder("sn")
    b.heading("Snibbets")
    named = b.table([["Grey Snibbet", "Level 2"], ["Moves", "9"]])
    line(b, "Habits")
    b.text("A grey snibbet hums when it is left alone with a gate.")
    line(b, "Hums")
    b.text("Its hum carries to the next gate and no farther than that.")
    built = b.build()
    cal = Calibration(built, profile_for(built, overrides=(BlockOverride(block_id=named.id, action="name_table", reason="a name over its fields"),)))
    source = sourcedoc.make(cal, {}, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    out = tmp_path / "sn" / "source" / "sn.md"
    sourcedoc.write(source, out, title="sn: source document")
    _, entries = sourcedoc.read(out)
    made = wiki.make([wiki.Book("sn", "Sn", cal, entries, out.parent, None)], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    # The named table opens a container of its own (containers) with no tiddler: it and what
    # stands under it go to the section it is printed in.
    assert by["Habits"]["tags"] == by["Hums"]["tags"] == "Snibbets" and by["Snibbets"]["list"] == "Habits Hums" and by["Sn"]["list"] == "Snibbets"
    assert "|!Grey Snibbet|!Level 2|" in by["Snibbets"]["text"], "the table stays in the section it is printed in"


def _named(field: str) -> list[str]:
    """The titles a tags or list field names: [[with spaces]] or bare."""
    return [a or b for a, b in re.findall(r"\[\[([^\]]+)\]\]|(?<!\S)([^\s\[\]]+)", field)]


def test_every_link_tag_and_list_entry_names_a_tiddler(tmp_path):
    made = wiki.make([written(tmp_path, "vv", "Tarrows"), written(tmp_path, "ww", "Snibbets")], WHEN)
    titles = {t["title"] for t in made.tiddlers}
    links = [m for t in made.tiddlers for m in re.findall(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", t["text"])]
    named = [n for t in made.tiddlers for f in ("tags", "list") for n in _named(t.get(f, ""))]
    assert links and named and set(links) <= titles and set(named) <= titles
