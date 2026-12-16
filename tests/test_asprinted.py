"""A layout as printed, compared with the book and corrected by the tool itself."""

from __future__ import annotations

import dataclasses

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pypdfium2")

import synth  # noqa: E402
from test_booklayout import composition  # noqa: E402

from ttrpg_extract import asprinted, booklayout  # noqa: E402


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("book")
    cal, pdf = synth.stored_design(root, synth.designed_book(pictures=True), ground=synth.ground_picture(), band=True)
    synth.store_crops(root, cal.book, [b.id for b in cal.book.blocks if b.label == "picture"][:3])
    design, why = booklayout.read_design(cal, root)
    assert why == ""
    return root, cal, pdf, design


def test_the_fit_ends_with_every_page_of_the_book_where_it_prints_it_and_says_so(tmp_path, stored):
    root, cal, pdf, design = stored
    built, history, _fixes = asprinted.fit(cal, composition(cal), tmp_path / "fit.pdf", root=root, design=design, pdf=pdf, art="kept", first_folio=cal.folio(1))
    last = history[-1]
    assert built.out == tmp_path / "fit.pdf" and built.out.exists()
    assert not list(tmp_path.glob("fit.round*.pdf")), "the rounds' files are not left behind"
    assert last.exact == len(last.pages) == len(cal.book.page_sizes)
    assert built.report["as_printed_fit"]["rounds"] == len(history)


def test_a_piece_set_lower_than_the_book_moves_up_and_its_step_is_changed():
    # Laid out at 100, 120, 140; the book prints the same lines at 98, 116, 134: two up, and a step of 18, not 20.
    compared = asprinted.Compared((), {"n1": ((100.0, 0.0, 98.0), (120.0, 0.0, 116.0), (140.0, 0.0, 134.0))})
    fixes, most = asprinted.corrections(compared, {})
    assert fixes["n1"].top == -2.0 and fixes["n1"].pitch == -2.0 and fixes["n1"].left == 0.0 and most >= 2.0
    again, _ = asprinted.corrections(compared, fixes)
    assert again["n1"].top == -4.0, "a correction adds to the one the layout was made with"


def test_lines_that_are_where_the_book_prints_them_ask_for_nothing():
    compared = asprinted.Compared((), {"n1": ((100.0, 0.1, 100.1), (120.0, 0.1, 120.1))})
    fixes, most = asprinted.corrections(compared, {})
    assert fixes == {} and most == 0.0


def test_a_line_right_of_the_book_moves_left_only_where_all_its_lines_agree():
    agree = asprinted.Compared((), {"n1": ((100.0, -3.0, 100.0), (120.0, -3.0, 120.0))})
    assert asprinted.corrections(agree, {})[0]["n1"].left == -3.0
    disagree = asprinted.Compared((), {"n1": ((100.0, -3.0, 100.0), (120.0, 9.0, 120.0))})
    assert "n1" not in asprinted.corrections(disagree, {})[0]


def test_a_bullet_hung_before_its_line_is_one_line_with_it_and_a_line_of_the_next_column_is_not(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 100), "-", fontsize=10)  # a lead the base-14 font holds
    page.insert_text((52, 100), "A vorl tumbles", fontsize=10)
    page.insert_text((40, 130), "The long line of the first column", fontsize=10)
    page.insert_text((225, 130), "Next column", fontsize=10)
    words = [line.words for line in asprinted.lines_of(page, lambda _x, _y: True)]
    assert "- A vorl tumbles" in words
    assert "The long line of the first column" in words and "Next column" in words


def test_the_best_round_is_kept_when_a_later_one_is_worse():
    good = asprinted.Compared((asprinted.PageScore(1, 10, 10, 10, 0.1, 0.1),))
    worse = asprinted.Compared((asprinted.PageScore(1, 10, 10, 9, 0.1, 0.1),))
    assert good.score > worse.score


def test_a_picture_a_replacement_runs_over_is_made_smaller_from_its_top():
    from types import SimpleNamespace

    from ttrpg_extract import srd

    positions = (
        srd.Position("n9", 1, 220, 300, 390, 430, True, (220, 300, 390, 560)),  # the replacement, down to 430
        srd.Position("a3", 1, 30, 400, 390, 560, True, (30, 400, 390, 560)),  # a picture from 400 to 560
    )
    built = SimpleNamespace(unheld_faults=("n9",), layout=SimpleNamespace(positions=positions), sheet=None, out=None)
    fixes, most = asprinted.room_for(built, {})
    assert most == pytest.approx(430 + asprinted.ROOM_GAP - 400)
    assert fixes["a3"].scale == pytest.approx((160 - 34) / 160, abs=0.001)
    clear = SimpleNamespace(unheld_faults=(), layout=SimpleNamespace(positions=positions), sheet=None, out=None)
    assert asprinted.room_for(clear, {}) == ({}, 0.0)


def test_a_page_a_replacement_runs_over_is_flowed_again_and_its_columns_end_level():
    from types import SimpleNamespace

    from ttrpg_extract import srd

    positions = (
        srd.Position("n1", 1, 30, 100, 210, 300, True, (30, 100, 210, 560)),  # the left column ends at 300
        srd.Position("n9", 1, 220, 100, 390, 430, True, (220, 100, 390, 560)),  # a replacement down to 430
        srd.Position("a3", 1, 30, 400, 390, 560, True, (30, 400, 390, 560)),  # a picture under both, from 400
    )
    built = SimpleNamespace(unheld_faults=("n9",), layout=SimpleNamespace(positions=positions), sheet=None, out=None)
    fixes, most = asprinted.room_for(built, {})
    assert fixes["n1"].flow  # the column with room takes the rest of the page
    assert "a3" not in fixes and most == pytest.approx((300 + 430) / 2 - 300)  # level at 365: above the picture, which keeps its size
    lower = SimpleNamespace(unheld_faults=("n9",), layout=SimpleNamespace(positions=(positions[0], dataclasses.replace(positions[1], y1=560), positions[2])), sheet=None, out=None)
    fixes, _most = asprinted.room_for(lower, {})
    level = (300 + 560) / 2 + asprinted.ROOM_GAP
    assert fixes["n1"].flow and fixes["a3"].scale == pytest.approx((560 - level) / 160, abs=0.001)
