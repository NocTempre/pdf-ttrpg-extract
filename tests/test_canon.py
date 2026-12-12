from pathlib import Path

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import canon
from ttrpg_extract.calibration import Calibration

REPO = Path(__file__).resolve().parents[1]


def cal_with_pages(n: int, **profile_changes) -> Calibration:
    b = BookBuilder()
    for page in range(n):
        b.text(f"Invented prose for page {page + 1}.")
        b.page_turn()
    b.text("Last page.")
    book = b.build()
    return Calibration(book, profile_for(book, **profile_changes))


def write_canon(tmp_path, rows) -> Path:
    path = tmp_path / "canon.toml"
    path.write_text(
        "".join(f'[[page]]\nbook = "{b}"\nfolio = {f}\nwhy = "{w}"\n\n' for b, f, w in rows), encoding="utf-8"
    )
    return path


def test_shipped_canon_parses_and_every_page_says_why():
    rows = canon.load(REPO / "canon" / "acks.toml")
    assert len(rows) >= 6
    assert all(r.why and r.folio > 0 for r in rows)
    assert len({(r.book, r.folio) for r in rows}) == len(rows)


def test_pdf_pages_applies_the_folio_offset_and_filters_by_book(tmp_path):
    path = write_canon(tmp_path, [("synth", 3, "a"), ("synth", 1, "b"), ("other", 2, "c"), ("synth", 3, "dup")])
    cal = cal_with_pages(8, folio_offset=2)
    assert canon.pdf_pages(canon.load(path), cal) == (3, 5)


def test_a_folio_outside_the_book_is_an_error(tmp_path):
    path = write_canon(tmp_path, [("synth", 40, "beyond the last page")])
    with pytest.raises(ValueError, match="folio_offset"):
        canon.pdf_pages(canon.load(path), cal_with_pages(4))


def test_random_draw_is_seeded_and_avoids_the_canon():
    cal = cal_with_pages(20)
    first = canon.random_draw(cal, 5, seed=7, exclude=(1, 2, 3))
    assert first == canon.random_draw(cal, 5, seed=7, exclude=(1, 2, 3))
    assert first != canon.random_draw(cal, 5, seed=8, exclude=(1, 2, 3))
    assert len(first) == 5 and not set(first) & {1, 2, 3}
    assert list(first) == sorted(first)


def test_random_draw_returns_the_whole_pool_when_asked_for_more():
    cal = cal_with_pages(3)
    assert canon.random_draw(cal, 99, seed=1) == (1, 2, 3, 4)
