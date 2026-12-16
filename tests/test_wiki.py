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
    assert {"Abilities (Grey Vorls)", "Abilities (Tarrows)"} <= set(by)
    # ... and gathered under its bare name, which each of them links to.
    assert by["Abilities"]["tags"] == f"[[{wiki.SHARED}]]" and by["Abilities"]["text"].endswith("''Every section of this name:'' [[Abilities (Grey Vorls)]] · [[Abilities (Tarrows)]]")
    assert by["Abilities (Tarrows)"]["text"].endswith("''Every section of this name:'' [[Abilities]]") and by[wiki.SHARED]["text"] == "* [[Abilities]]"
    assert by["Abilities (Grey Vorls)"]["tags"] == "[[Grey Vorls]]" and by["Grey Vorls"]["tags"] == "[[The Book of Tarrows]]"
    assert by["Grey Vorls"]["list"] == "[[Abilities (Grey Vorls)]]" and by[wiki.ROOT]["list"] == "[[The Book of Tarrows]]"
    assert '<<toc-selective-expandable tag:"""The Book of Tarrows""">>' in by["The Book of Tarrows"]["text"]
    text = by["Abilities (Grey Vorls)"]["text"]
    assert text.startswith(wiki.PRAGMA + "\n\n"), "CamelCase words do not link"
    assert "'" + wiki.JOIN + "'twice'" + wiki.JOIN + "'" in text and "/" + wiki.JOIN + "/" in text and "[" + wiki.JOIN + "[gate]" + wiki.JOIN + "]" in text, "markup in the book's words is broken"
    assert "|!Roll|!Result|\n|1|Tumbles|\n|2|Sits|" in text
    assert "''See:'' [[Gate]] · [[Tumbles]]" in text, "links to the index's terms its words name"
    assert by["Tumbles"]["tags"] == wiki.INDEX and "* [[Abilities (Grey Vorls)]], page 1" in by["Tumbles"]["text"]
    # A section that names a term and is not where the index points is named in the term, apart from the index's own.
    assert by["Tumbles"]["text"].endswith("''Named in:'' [[Abilities (Tarrows)]]") and "Grey Vorls)]]" not in by["Tumbles"]["text"].split("Named in")[1]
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
    # A heading in both books is gathered across them, a line a book.
    assert by["Grey Vorls"]["text"].endswith("''Every section of this name:''\n\n* //The Book of Tarrows//: [[Grey Vorls (The Book of Tarrows, p. 1)]]\n* //The Book of Snibbets//: [[Grey Vorls (The Book of Snibbets, p. 1)]]")
    assert by["Tumbles"]["text"].endswith("''Named in:''\n\n* //The Book of Tarrows//: [[Abilities (Tarrows)]]\n* //The Book of Snibbets//: [[Abilities (Snibbets)]]")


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


def contents_book(tmp_path, short: bool = False):
    """Contents on page 1, two parts that name each other, and an index whose one term is also a heading;
    `short`: a short form said in the first part, printed in the second, and an index term for its words."""
    b = BookBuilder("cb")
    contents_head = b.heading("Contents")
    contents_line = b.text("Tumbling 3 Vorl Herding 4")
    b.page_turn()
    b.text("A page of credits.")
    b.page_turn()
    b.heading("TUMBLING")
    b.text("A vorl tumbles past the gate; vorl herding brings it home at dusk.")
    if short:
        b.text("Each vorl has Vorl Points (VP) that a fall takes away.")
    b.page_turn()
    b.heading("Vorl Herding")
    b.text("Grey vorls are herded at dusk, and tumbling ones are herded twice.")
    if short:
        b.text("A herded vorl gets back 2 VPs at dusk.")
    b.page_turn()
    index_head = b.heading("Index")
    index_line = b.text("Tumbling 3 Vorl, Grey 4" + (" Vorl Points 3" if short else ""))
    built = b.build()
    cal = Calibration(built, profile_for(built))
    unread = {contents_head.id: "contents", contents_line.id: "contents", index_head.id: "index", index_line.id: "index"}
    source = sourcedoc.make(cal, unread, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    out = tmp_path / "cb" / "source" / "cb.md"
    sourcedoc.write(source, out, title="cb: source document")
    _, entries = sourcedoc.read(out)
    from ttrpg_extract import abbreviations

    record = abbreviations.record(cal, abbreviations.read(cal)) if short else None
    return wiki.Book("cb", "Contents Book", cal, entries, out.parent, navigation.make(cal, None, unread), record)


def test_a_heading_its_words_name_links_back_and_a_term_is_joined_to_the_heading_of_its_name(tmp_path):
    made = wiki.make([contents_book(tmp_path)], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    tumbling, herding, term = by["TUMBLING"]["text"], by["Vorl Herding"]["text"], by["Tumbling"]["text"]
    assert "''See:'' [[Vorl Herding]]" in tumbling and "[[Tumbling]]" not in tumbling.split("''See:''")[1].split("\n")[0], "a section does not see its own name"
    assert tumbling.endswith("''Index:'' [[Tumbling]]"), "the section links to the term of its name"
    assert "''See:'' [[Tumbling]]" in herding and herding.endswith("''Named in:'' [[TUMBLING]]"), "the heading named lists the section that names it"
    assert term.startswith(wiki.PRAGMA + "\n\n* [[TUMBLING]], page 3\n\n''Every section of this name:'' [[TUMBLING]]"), "the term holds the heading of its name"
    assert term.endswith("''Named in:'' [[Vorl Herding]]")
    assert made.counts["joined"] == 1 and made.counts["names"] == 0 and made.counts["back"] == 2
    # The index finds "Vorl, Grey" turned about at its comma, which no whole-word match of the section's words does:
    # the section links back to it all the same.
    assert "* [[Vorl Herding]], page 4" in by["Vorl, Grey"]["text"] and "[[Vorl, Grey]]" not in herding.split("''See:''")[1].split("\n")[0]
    assert "''Indexed under:'' [[Vorl, Grey]]" in herding and made.counts["indexed"] == 1


def test_every_link_from_a_section_is_answered_by_its_target(tmp_path):
    for books in ([written(tmp_path / "a", "vv", "Tarrows"), written(tmp_path / "a", "ww", "Snibbets")], [contents_book(tmp_path / "b")],
                  [contents_book(tmp_path / "c", short=True)], [with_keywords(contents_book(tmp_path / "d", short=True))]):
        made = wiki.make(books, WHEN)
        by = {t["title"]: t for t in made.tiddlers}
        pairs = [(t["title"], target) for t in made.tiddlers if "''See:''" in t["text"]
                 for target in re.findall(r"\[\[([^\]|]+)\]\]", t["text"].split("''See:''")[1].split("\n")[0])]
        # ... and every link from a term or a gathered name, the index's own included.
        pairs += [(t["title"], target) for t in made.tiddlers if any(g in t.get("tags", "") for g in (wiki.INDEX, wiki.SHARED, wiki.ABBREVIATIONS, wiki.KEYWORDS))
                  for target in re.findall(r"\[\[([^\]|]+)\]\]", t["text"])]
        assert pairs and all(f"[[{source}]]" in by[target]["text"] for source, target in pairs), [p for p in pairs if f"[[{p[0]}]]" not in by[p[1]]["text"]]


def test_a_short_form_is_a_tiddler_linked_both_ways_with_where_it_is_said_and_printed(tmp_path):
    made = wiki.make([contents_book(tmp_path, short=True)], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    vp = by["VP"]
    assert vp["tags"] == wiki.ABBREVIATIONS and by[wiki.ABBREVIATIONS]["text"] == "* [[VP]]" and made.counts["abbreviations"] == 1
    assert "* Vorl Points ([[Vorl Points]]); said in [[TUMBLING]], page 3" in vp["text"], "what it stands for, its gathered name, and where it is said"
    assert vp["text"].endswith("''Printed in:'' [[Vorl Herding]]"), "a plural is printed too; the section that says it is not listed again"
    assert by["TUMBLING"]["text"].endswith("''Abbreviations:'' [[VP]]") and "''Abbreviations:'' [[VP]]" in by["Vorl Herding"]["text"]
    assert by["Vorl Points"]["text"].endswith("''Short form:'' [[VP]]"), "the term its words name links to the short form"
    report = wiki.render(made, [contents_book(tmp_path / "again", short=True)])
    assert "1 abbreviation(s)" in report and "VP" not in report and "vorl" not in report.lower()


def with_keywords(book):
    """The book with keyword rows as `snips.rows` gives them: "dusk" defined in Vorl Herding and printed under
    TUMBLING, and "tumbling", which the index already holds, printed in Vorl Herding."""
    import dataclasses

    block = {b.text.split(";")[0].split(",")[0]: b.id for b in book.cal.flow}
    tumbles, herded = block["A vorl tumbles past the gate"], block["Grey vorls are herded at dusk"]
    rows = [{"text": "dusk", "block": tumbles, "basis": "first", "folio": "3"},
            {"text": "Dusk", "block": herded, "basis": "defined", "folio": "4"},
            {"text": "tumbling", "block": herded, "basis": "index", "folio": "4"}]
    return dataclasses.replace(book, keywords=rows)


def test_a_keyword_the_tag_store_located_is_gathered_and_linked_both_ways(tmp_path):
    made = wiki.make([with_keywords(contents_book(tmp_path, short=True))], WHEN)
    by = {t["title"]: t for t in made.tiddlers}
    assert by["dusk"]["tags"] == wiki.KEYWORDS and by[wiki.KEYWORDS]["text"] == "* [[dusk]]"
    assert by["dusk"]["text"] == wiki.PRAGMA + "\n\n''Defined in:'' [[Vorl Herding]], page 4\n\n''Keyword in:'' [[TUMBLING]]"
    assert "''Keywords:'' [[dusk]]" in by["TUMBLING"]["text"] and "''Keywords:'' [[dusk]]" in by["Vorl Herding"]["text"]
    # "tumbling" joins the index term; the section that prints it names it already, so nothing is listed twice.
    assert made.counts["keywords"] == 1 and made.counts["keywords joined"] == 1 and "Keyword in" not in by["Tumbling"]["text"]
    assert "[[Tumbling]]" not in by["Vorl Herding"]["text"].split("''Keywords:''")[1]
    book = contents_book(tmp_path / "none")
    assert "no tag store: cb" in wiki.render(wiki.make([book], WHEN), [book]), "a book without a tag store is built without keywords"


def test_the_command_reads_the_keywords_of_a_book_with_a_tag_store(tmp_path):
    import test_snips

    from ttrpg_extract import cli, paths, store

    built, ids = test_snips.book()
    store.save_extraction(tmp_path, "vorls", {"origin": {}}, built)
    store.save_profile(tmp_path, profile_for(built))
    cal = Calibration(store.load_blocks(tmp_path, "vorls"), store.load_profile(tmp_path, "vorls"))
    source = sourcedoc.make(cal, {}, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    sourcedoc.write(source, paths.source_dir(tmp_path, "vorls") / "vorls.md", title="vorls: source document")

    def built_wiki():
        assert cli.main(["--data-dir", str(tmp_path), "wiki", "--book", "vorls", "--name", "vaults", "--empty", str(tmp_path / "none.html")]) == cli.EXIT_OK
        out = paths.exports_dir(tmp_path)
        return {t["title"]: t for t in json.loads((out / "vaults.tiddlers.json").read_text(encoding="utf-8"))}, store.read_json(out / "vaults.json")

    by, record = built_wiki()
    assert record["books"]["vorls"]["keywords"] is False and wiki.KEYWORDS not in by, "no tag store: built without keywords"
    test_snips.write_store(tmp_path, cal, ids)
    by, record = built_wiki()
    assert record["books"]["vorls"]["keywords"] is True and record["version"] == wiki.VERSION
    assert by[wiki.KEYWORDS]["text"] == "* [[gribble key]]\n* [[gribble wall]]"
    assert "''Defined in:'' [[VAULTS]], page" in by["gribble wall"]["text"] and "''Keywords:'' [[gribble key]] · [[gribble wall]]" in by["VAULTS"]["text"]
