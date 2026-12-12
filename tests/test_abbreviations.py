"""Abbreviations: where a book says what a short form stands for, and which it never says."""

import pytest

from synth import BookBuilder
from ttrpg_extract import abbreviations as ab
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.profile import learn_profile


@pytest.mark.parametrize(
    "text, found",
    [
        ("Each walker has Vorl Points (VP) to spend.", [("VP", "Vorl Points", "initials")]),
        ("Walkers spend Vorl Points (VPs) freely.", [("VP", "Vorl Points", "initials")]),
        ("Look up the VP (vorl points) first.", [("VP", "vorl points", "initials")]),
        ("VP: Vorl Points", [("VP", "Vorl Points", "initials")]),
        ("VP: Vorl Points of the walker", [("VP", "Vorl Points", "initials")]),
        ("It keeps a zone of wend (ZOW) about it.", [("ZOW", "zone of wend", "initials")]),
        ("It keeps a zone of wend (ZW) about it.", [("ZW", "zone of wend", "initials")]),
        ("From Tales of the Gribble Wall (ToGW), page 3.", [("ToGW", "Tales of the Gribble Wall", "initials")]),
        ("Roll under the Morble (ML) now.", [("ML", "Morble", "letters")]),
        ("Gain experience points (XP) at once.", [("XP", "experience points", "letters")]),
        # The initials of three words are asked before the letters of two.
        ("Use the carting cargo figure (CCF) here.", [("CCF", "carting cargo figure", "initials")]),
    ],
)
def test_a_definition_is_read_in_each_way_it_is_printed(text, found):
    assert ab.defined_in(text) == found


@pytest.mark.parametrize(
    "text",
    [
        "A gribble wall (Wend) is low.",  # the words do not spell it
        "A wendish one (Wend) is low.",  # a word in brackets, though the letters fit
        "Roll on the vorl index (VI).",  # initials would say so, but see below: one sense is enough to keep it
        "Some morble men (men) pass.",
        "The walker tumbles. (VP) is next.",
        "Vorl points, then others (VP) follow.",
    ],
)
def test_what_only_stands_beside_a_bracket_is_no_definition(text):
    if "(VI)" in text:
        assert ab.defined_in(text) == [("VI", "vorl index", "initials")]  # a Roman number only where no initials say otherwise
        assert ab.defined_in("Roll on the violet (VI).") == []
    else:
        assert ab.defined_in(text) == []


def book(name, *texts):
    b = BookBuilder(book=name)
    for t in texts:
        b.text(t)
    blocks = b.build()
    return Calibration(blocks, learn_profile(blocks))


def test_a_books_record_says_where_each_is_said_and_what_it_never_explains():
    cal = book("one", "Vorl Points (VP) pay for a vault.", "Spend 2 VP, or 3 VPs.", "ZK 1, ZK 2, ZK 3 and VI, VI, VI.", "WEND! WEND! WEND! The wend of Wend, a wend.")
    rec = ab.record(cal, ab.read(cal))
    assert rec["extraction"] == cal.book.extraction_id
    vp = rec["abbreviations"]["VP"]
    assert vp["printed"] == 3 and [s["words"] for s in vp["senses"]] == ["Vorl Points"]
    assert vp["senses"][0]["at"] == [{"id": cal.flow[0].id, "page": 1, "folio": 1}]
    assert rec["unexplained"] == {"ZK": 3}  # no Roman number, and no word set in capitals


def test_the_library_points_at_other_books_and_keeps_two_senses_and_two_cases_apart():
    cals = [
        book("one", "Vorl Points (VP) pay for a vault.", "Vorl-Point (VP) again."),
        book("two", "A vaulting pole (VP) helps."),
        book("three", "VP 1, VP 2, VP 3."),
        book("four", "Ten verdigris pennies (vp) is the price."),
    ]
    lib = ab.merge([ab.record(c, ab.read(c)) for c in cals])
    vp = lib["abbreviations"]["VP"]
    assert [(s["words"], s["books"]) for s in vp["senses"]] == [("Vorl Points", ["one"]), ("vaulting pole", ["two"])]
    assert vp["unexplained_in"] == ["three"] and vp["other_case"] == ["vp"]
    assert lib["abbreviations"]["vp"]["senses"][0]["books"] == ["four"]
    table = ab.rows(lib)
    assert all(len(r) == len(table[0]) for r in table)
    assert all(len(line) <= 120 for line in ab.render(lib).split("\n"))


def test_a_word_in_capitals_in_one_book_is_known_by_the_other_books_printings():
    cals = [book("one", "WEND 1, WEND 2, WEND 3."), book("two", "The wend, a Wend, one wend, more wend."), book("three", "ZK 1, ZK 2, ZK 3.")]
    records = [ab.record(c, ab.read(c)) for c in cals]
    assert records[0]["unexplained"] == {"WEND": 3}  # alone, the book cannot say
    assert list(ab.merge(records)["abbreviations"]) == ["ZK"]


def test_the_command_writes_a_record_a_book_and_the_library(tmp_path, capsys):
    from ttrpg_extract import cli, paths, store

    for name, text in (("one", "Vorl Points (VP) pay for a vault."), ("two", "VP 1, VP 2, VP 3.")):
        cal = book(name, text)
        store.save_extraction(tmp_path, name, {}, cal.book)
        store.save_profile(tmp_path, cal.profile)
    (tmp_path / "A note.md").write_text("not a book")
    (tmp_path / "_service").mkdir()
    (tmp_path / "three").mkdir()  # no extraction yet
    assert cli.main(["--data-dir", str(tmp_path), "abbreviations"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "2 read" in out and all(len(line) <= 120 for line in out.split("\n") if not line.startswith("written"))
    assert store.read_json(paths.abbreviations_path(tmp_path, "one"))["abbreviations"]["VP"]["printed"] == 1
    lib = store.read_json(tmp_path / "abbreviations.json")
    assert lib["abbreviations"]["VP"]["unexplained_in"] == ["two"]
    assert (tmp_path / "abbreviations.csv").read_text(encoding="utf-8-sig").startswith("short form,stands for")

    # One book read again leaves the other's record in the library; a record of another extraction is left out and said.
    stale = store.read_json(paths.abbreviations_path(tmp_path, "one")) | {"extraction": "another"}
    store.write_json(paths.abbreviations_path(tmp_path, "one"), stale)
    assert cli.main(["--data-dir", str(tmp_path), "abbreviations", "--book", "two"]) == cli.EXIT_OK
    assert "1 record(s) left out" in capsys.readouterr().out
    assert list(store.read_json(tmp_path / "abbreviations.json")["books"]) == ["two"]
    assert cli.main(["--data-dir", str(tmp_path), "abbreviations", "--book", "none"]) == cli.EXIT_REFUSED
