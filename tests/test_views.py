"""The readable views of a book (D127), over made-up files."""

from __future__ import annotations

import json

from test_service import make, place, put  # noqa: F401
from ttrpg_extract import paths, store, views


def line(x0, top, text, wide=200.0, tall=10.0, score=0.99):
    return {"box": [x0, top, x0 + wide, top + tall], "text": text, "weak": score < 0.8, "found": []}


def said(lines):
    return [p["text"] for p in views.paragraphs(lines)]


def entry(kind, text, n=1, page=1, **more):
    ident = more.pop("id", f"#/texts/{n}")
    meta = {"id": ident, "kind": kind, "folio": page, "blocks": [{"id": ident, "page": page, "spans": [[page, 50.0, 100.0, 250.0, 180.0]]}], **more}
    return f"<!-- {json.dumps(meta)} -->\n{text}\n\n"


def book(place, **settings):  # noqa: F811
    """A service with one book whose document, table, picture, OCR and records are written here."""
    put(place, "Aaa.pdf", b"%PDF a")
    s, _ = make(place, panel_password="a word", **settings)
    s.once()
    source = paths.source_dir(s.root, "aaa")
    (source / "assets" / "tables").mkdir(parents=True, exist_ok=True)
    (source / "assets" / "tables" / "0.csv").write_text('Level,Vorls\n1,"2, or 3"\n', encoding="utf-8", newline="")
    (source / "aaa.md").write_text(
        "# aaa\n\n" + entry("heading", "## Tumbling", 1) + entry("text", "A vorl\\_tumbles \\* twice.", 2, under="#/texts/1") + entry("list_item", "- One vorl.", 3)
        + entry("table", "[table](assets/tables/0.csv)", id="#/tables/0", under="#/texts/1", asset={"file": "assets/tables/0.csv", "rows": 2})
        + entry("picture", "![picture](assets/pictures/0.png)", id="#/pictures/0", under="#/texts/1", asset={"file": "assets/pictures/0.png", "px": [40, 30]})
        + entry("picture", "![picture]()", id="#/pictures/1", page=2, asset={"file": None, "why": "no crop"}), encoding="utf-8")
    read = paths.ocr_dir(s.root, "aaa")
    read.mkdir(exist_ok=True)
    (read / "page-0001.json").write_text(json.dumps({"page": 1, "size": [612.0, 792.0], "lines": [[50, 100, 250, 112, "A vorl tumbles", 0.99], [50, 113, 250, 125, "twice.", 0.5], [300, 600, 500, 612, "Marginal", 0.9]]}), encoding="utf-8")
    (read / "page-0002.json").write_text(json.dumps({"page": 2, "size": [612.0, 792.0], "lines": []}), encoding="utf-8")
    store.write_json(paths.readings_path(s.root, "aaa"), {"pages": 2, "lines": {"compared": 3, "agreed": 2}, "findings": [
        {"kind": "outside", "page": 1, "id": None, "box": [300, 600, 500, 612], "lines": 1, "agreed": 0, "letters": 8, "snippet": "Marginal"},
        {"kind": "no_text", "page": 1, "id": "#/tables/0", "box": [0, 0, 1, 1], "lines": 1, "agreed": 0, "letters": 8, "snippet": "Level"},
        {"kind": "unseen", "page": 1, "id": "#/texts/3", "box": [50, 100, 250, 180], "lines": 0, "agreed": 0, "letters": 0, "snippet": ""}]})
    store.write_json(paths.abbreviations_path(s.root, "aaa"), {"abbreviations": {"VT": {"printed": 4, "senses": [{"words": "Vorl Tumble", "by": "initials", "at": [{"id": "#/texts/2", "page": 1, "folio": 1}]}]}}, "unexplained": {"TRW": 3, "QX": 9}, "ordinary": {"the": 999}})
    return s


def test_ocr_lines_become_paragraphs_column_by_column():
    page = [line(50, 40, "A title across both", 460, 24), line(50, 100, "Left one"), line(310, 100, "Right one"), line(50, 112, "goes on."), line(310, 112, "goes on too."),
            line(50, 160, "Left two"), line(310, 170, "Right two"), line(50, 300, "A foot across", 460)]
    assert said(page) == ["A title across both", "Left one goes on.", "Left two", "Right one goes on too.", "Right two", "A foot across"]
    assert views.paragraphs(page)[0]["level"] == 2 and views.paragraphs(page)[1]["level"] == 0


def test_a_first_line_set_in_and_a_list_item_begin_a_paragraph():
    assert said([line(50, 100, "One"), line(50, 112, "ends."), line(62, 124, "Two begins", 188), line(50, 136, "and ends.")]) == ["One ends.", "Two begins and ends."]
    assert said([line(50, 100, "• one thing"), line(60, 112, "in two lines", 190), line(50, 124, "• another")]) == ["• one thing in two lines", "• another"]
    assert said([line(50, 100, "a long-"), line(50, 112, "bow")]) == ["a long-bow"], "what the page prints at the line's end stays"


def test_nothing_read_is_no_error_and_no_line_is_lost():
    assert views.paragraphs([]) == []
    heap = [line(13 * (i * 7 % 41), 9 * (i * 5 % 37), f"w{i}", 30 + i % 50, 8 + i % 9) for i in range(120)]
    assert sorted(" ".join(said(heap)).split()) == sorted(x["text"] for x in heap)


def test_a_page_is_given_as_it_reads_with_its_table_and_picture_in_place(place):  # noqa: F811
    s = book(place)
    page = views.page_of(s, "aaa", 1)
    assert [(e["kind"], e["plain"]) for e in page["entries"]] == [("heading", "Tumbling"), ("text", "A vorl_tumbles * twice."), ("list_item", "One vorl."), ("table", ""), ("picture", "")]
    assert page["entries"][3]["rows"] == [["Level", "Vorls"], ["1", "2, or 3"]] and page["entries"][4]["file"] == "assets/pictures/0.png"
    assert page["entries"][3]["found"] == ["table with no text in the extract"] and page["entries"][2]["found"] == ["text where OCR reads nothing"]
    read = page["ocr"]
    assert [p["text"] for p in read["text"]] == ["A vorl tumbles twice.", "Marginal"] and read["unseen"] == 1
    assert read["text"][0]["weak"] and read["text"][1]["found"] == ["print the extract has in no block"]
    assert views.page_of(s, "aaa", 2)["ocr"]["text"] == [] and views.page_of(s, "aaa", 3)["ocr"] is None


def test_the_whole_books_tables_pictures_abbreviations_and_differences(place):  # noqa: F811
    s = book(place)
    (table,) = views.whole(s, "aaa", "tables")["rows"]
    assert table["under"] == "Tumbling" and len(table["rows"]) == 2 and table["places"] == [{"page": 1, "box": [50.0, 100.0, 250.0, 180.0], "size": [612.0, 792.0]}]
    assert [(p["file"], p["places"][0]["page"], p["why"]) for p in views.whole(s, "aaa", "pictures")["rows"]] == [("assets/pictures/0.png", 1, ""), (None, 2, "no crop")]
    short = views.whole(s, "aaa", "abbreviations")
    assert short["rows"] == [{"short": "VT", "words": "Vorl Tumble", "printed": 4, "at": [[1, 1]]}] and short["unexplained"] == [("QX", 9), ("TRW", 3)] and "ordinary" not in json.dumps(short)
    assert [(r["page"], r["kind"]) for r in views.whole(s, "aaa", "readings")["rows"]][0] == (1, "print the extract has in no block")
    assert views.whole(s, "aaa", "blocks") is None and views.whole(s, "zzz", "tables") is None


def test_a_book_without_ocr_has_its_other_views(place):  # noqa: F811
    s = book(place)
    for path in (paths.readings_path(s.root, "aaa"), paths.abbreviations_path(s.root, "aaa"), *paths.ocr_dir(s.root, "aaa").iterdir()):
        path.unlink()
    assert views.whole(s, "aaa", "readings") | {"rows": []} == {"book": "aaa", "what": "readings", "file": "", "rows": [], "pages": 0, "unread": [], "compared": {}}
    assert views.whole(s, "aaa", "abbreviations")["file"] == "" and views.whole(s, "aaa", "tables")["rows"][0]["places"][0]["size"], "the printed table is shown without OCR too"
    assert views.page_of(s, "aaa", 1)["ocr"] is None


def test_a_table_file_outside_the_document_is_not_read(place):  # noqa: F811
    s = book(place)
    source = paths.source_dir(s.root, "aaa")
    (source.parent / "other.csv").write_text("a,b\n")
    (source / "aaa.md").write_text(entry("table", "[table](x)", id="#/tables/0", asset={"file": "../other.csv"}), encoding="utf-8")
    assert views.page_of(s, "aaa", 1)["entries"][0]["rows"] == []


def test_art_the_extraction_missed_is_listed_beside_the_pictures(place):  # noqa: F811
    s = book(place)
    assert views.whole(s, "aaa", "pictures")["missed"] == []
    home = paths.stream_dir(s.root, "aaa")
    home.mkdir(parents=True, exist_ok=True)
    store.write_json(home / "style.json", {"version": 2, "missed": [{"page": 1, "box": [10, 20, 200, 300], "id": "ab", "file": "images/ab.jpg", "px": [400, 600], "small": "small/ab.jpg"}]})
    (missed,) = views.whole(s, "aaa", "pictures")["missed"]
    assert missed == {"file": "images/ab.jpg", "small": "small/ab.jpg", "px": [400, 600], "places": [{"page": 1, "box": [10, 20, 200, 300], "size": [612.0, 792.0]}]}
