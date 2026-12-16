"""The book's own navigation matched to its blocks: synthetic books and hand-made streams only."""

from __future__ import annotations

import json

from synth import BookBuilder, profile_for

from ttrpg_extract import navigation
from ttrpg_extract.calibration import Calibration


def test_a_title_loses_its_leaders_folios_and_cell_marks():
    assert navigation.title("Tumbling . . . . . . . 12") == "Tumbling"
    assert navigation.title("Vorl Herding …… 3, 14") == "Vorl Herding", "every folio at the end goes"
    assert navigation.title("Learning | Vorls 4") == "Learning Vorls"
    assert navigation.title("2: Grey Tumbling 9") == "2: Grey Tumbling", "a chapter's number stays: it is in the heading too"
    assert navigation.key("0-Level Vorls & Tarrows") == navigation.key("0 level vorls and tarrows")


def test_an_index_line_gives_each_term_its_folios():
    assert navigation.entries("Vorl, Grey 9, 22 Tumbling 14-16 Tarrow 3") == [("Vorl, Grey", (9, 22)), ("Tumbling", (14,)), ("Tarrow", (3,))]
    assert navigation.entries("12 34") == [], "numbers alone name nothing"


def book():
    """Contents on page 1, three parts, and an index on the last page."""
    b = BookBuilder()
    contents_head = b.heading("Contents")
    contents_line = b.text("Tumbling 3 Vorl Herding 4 The Grey Gate 9")
    b.page_turn()
    b.text("A page of credits.")
    b.page_turn()
    tumbling = b.heading("TUMBLING")
    b.text("A vorl tumbles past the gate and lands on its feet.")
    b.page_turn()
    herding = b.heading("Vorl Herding")
    b.text("Grey vorls are herded at dusk; a tarrow keeps them.")
    b.page_turn()
    index_head = b.heading("Index")
    index_line = b.text("Vorl, Grey 4 Tarrow 4 Tumbling 3 Gate see Grey Gate 3")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    unread = {contents_head.id: "contents", contents_line.id: "contents", index_head.id: "index", index_line.id: "index"}
    return cal, unread, dict(tumbling=tumbling, herding=herding)


def test_contents_lines_and_an_index_are_matched_without_a_stream():
    cal, unread, x = book()
    made = navigation.make(cal, None, unread)
    by = {r["title"]: r for r in made["contents"]}
    assert by["Tumbling"]["heading"] == x["tumbling"].id and by["Tumbling"]["how"] == "same", "letters compared, case aside"
    assert by["Vorl Herding"]["heading"] == x["herding"].id and by["Vorl Herding"]["page"] == 4
    assert by["The Grey Gate"]["why"] == "a page the book does not have"
    assert made["headings"] == 2 and made["headings_named"] == 2 and made["headings_not_named"] == []
    refs = {r["term"]: r for r in made["index"]}
    assert refs["Vorl, Grey"]["how"] == "turned about" and refs["Tarrow"]["how"] == "as printed" and refs["Tumbling"]["page"] == 3
    assert refs["Gate see Grey Gate"]["why"].startswith("a cross-reference")
    report = navigation.render(made)
    assert "3 entr(y/ies): 0 from links on contents pages, 0 bookmark(s), 3 from contents lines; 2 name a heading" in report
    assert "no stream" in report and "vorl" not in report.lower() and "tumbl" not in report.lower(), "counts and ids only"


def test_links_bookmarks_and_labels_come_from_the_stream(tmp_path):
    cal, unread, x = book()
    out = tmp_path / "stream"
    out.mkdir()
    bookmarks = [{"title": "Tumbling", "level": 0, "page": 3}, {"title": "Vorl Herding", "level": 0, "page": 1}, {"title": "Nowhere", "level": 1, "page": None}]
    (out / "document.json").write_text(json.dumps({"bookmarks": bookmarks, "labels": {"4": "iv"}}), encoding="utf-8")
    run = lambda x0, top, words: [x0, top, x0 + 6 * len(words), top + 10, words, 0]  # noqa: E731
    contents = {"page": 1, "text": [run(54, 80, "Tumbling"), run(260, 80, "3"), run(54, 92, "Vorl Herding . . . . 4")], "links": [[50, 79, 280, 90, 3, None], [50, 91, 280, 102, 4, None]]}
    (out / "page-0001.json").write_text(json.dumps(contents), encoding="utf-8")
    # The index's links lie over the folio alone: the term is the words before it on its line.
    # A second folio of a term takes its words; a link on a line with no words is dropped and counted.
    index = {"page": 5, "text": [run(54, 80, "Vorl, Grey"), run(200, 80, "4"), run(54, 92, "Tumbling"), run(200, 92, "3,"), run(214, 92, "4"), run(200, 120, "9")],
             "links": [[198, 79, 210, 90, 4, None], [198, 91, 210, 102, 3, None], [212, 91, 222, 102, 4, None], [198, 119, 210, 130, 5, None]]}
    (out / "page-0005.json").write_text(json.dumps(index), encoding="utf-8")
    made = navigation.make(cal, out, unread)
    links = [r for r in made["contents"] if r["source"] == "link"]
    assert [(r["title"], r["page"], r.get("heading")) for r in links] == [("Tumbling", 3, x["tumbling"].id), ("Vorl Herding", 4, x["herding"].id)]
    assert not [r for r in made["contents"] if r["source"] == "line"], "a contents page with links is read by its links"
    marks = {r["title"]: r for r in made["contents"] if r["source"] == "bookmark"}
    assert marks["Vorl Herding"]["heading"] == x["herding"].id and marks["Vorl Herding"]["how"] == "same, elsewhere in the book", "a bookmark to the wrong page"
    assert marks["Nowhere"]["why"] == "a page the book does not have" and marks["Tumbling"]["level"] == 0
    refs = [(r["source"], r["term"], r["page"], r.get("how")) for r in made["index"]]
    assert refs == [("link", "Vorl, Grey", 4, "turned about"), ("link", "Tumbling", 3, "as printed"), ("link", "Tumbling", 4, None)]
    assert made["index_dropped"] == {"a link with no words on its line": 1}
    labelled = navigation.make(cal, out, {k: v for k, v in unread.items() if v == "contents"})
    assert labelled["index"] == [] and labelled["index_pages"] == []


def test_a_term_is_held_as_whole_words():
    from ttrpg_extract import textnorm

    assert textnorm.holds_words("Investigate the Gate", "gate") and not textnorm.holds_words("Investigate it", "gate")
    assert textnorm.holds_words("P ROFICIENCIES of a vorl", "Proficiencies"), "a run seam inside a word still holds it"
    assert textnorm.holds_words("Grey-Vorl herding", "grey vorl") and not textnorm.holds_words("Greyvorlish", "grey vorl")
    assert not textnorm.holds_words("anything", "") and not textnorm.holds_words("anything", " - ")
    assert textnorm.holds_words("two grey vorls", "Grey Vorl") and textnorm.holds_words("the gates", "gate") and not textnorm.holds_words("gatekeeper", "gate"), "a plural, and nothing longer"


def test_an_index_term_ends_at_the_figures_after_it_and_a_contents_title_keeps_its_own():
    assert navigation.entry_term("Vorl, Grey 2 20 hp 33") == "Vorl, Grey"
    assert navigation.entry_term("Vorl Tumbling 33% Delayed") == "Vorl Tumbling 33% Delayed", "words follow the figure: it is the term's"

    def run(x, y, t):
        return [x, y, x + 6 * len(t), y + 10, t]

    page = {"page": 2, "text": [run(54, 80, "Chapter 3: Tumbling"), run(260, 80, "12")], "links": [[50, 79, 280, 90, 12, None]]}
    assert navigation._contents_links(page) == [("Chapter 3: Tumbling 12", 12)]
    assert navigation.title("Chapter 3: Tumbling 12") == "Chapter 3: Tumbling"
