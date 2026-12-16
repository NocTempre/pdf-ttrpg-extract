"""A written book read back by OCR: what a reader sees of each piece."""

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("PIL")

from ttrpg_extract import ocr, ocrcheck  # noqa: E402


class Fake:
    """An engine that 'reads' the text drawn on each page, as two columns read across, as OCR gives them."""

    name = "fake"
    models: dict[str, str] = {}

    def __init__(self, pages: list[list[tuple[float, float, str]]]) -> None:
        self.pages = pages
        self.at = 0

    def __call__(self, image):
        lines = self.pages[self.at]
        self.at += 1
        scale = image.width / 400
        return [ocr.Line((x * scale, y * scale, (x + 150) * scale, (y + 10) * scale), text, 0.9) for x, y, text in sorted(lines, key=lambda t: (t[1], t[0]))]


def written(tmp_path, pages: int = 2):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=400, height=300)
    path = tmp_path / "w.pdf"
    doc.save(str(path))
    return path


def test_each_piece_shown_is_read_down_its_column_and_a_piece_taken_out_is_not_seen(tmp_path):
    left = ["The vorl tumbles past", "the gribble and lands", "where the hero stands"]
    right = ["Bog Hound AC 6 HD 2", "MV 120 ML 8 XP 20", "Treasure none"]
    engine = Fake([[*((20, 20 + 15 * i, t) for i, t in enumerate(left)), *((220, 20 + 15 * i, t) for i, t in enumerate(right))]])
    expected = [
        ocrcheck.Expected("n1", 1, " ".join(left), "kept"),
        ocrcheck.Expected("n2", 1, " ".join(right), "put"),
        ocrcheck.Expected("b9", 1, "Bog Hound AC 13, HP 9, ATK 1 bite +2 Treasure", "cleared"),
    ]
    found = ocrcheck.check(written(tmp_path, 1), expected, {1: [1]}, engine)
    page = found.pages[0]
    assert (page.kept_read, page.put_read, page.cleared_seen) == (1, 1, 0) and found.ok
    assert found.summary()["put_read"] == 1


def test_a_piece_taken_out_and_still_drawn_is_seen(tmp_path):
    engine = Fake([[(20, 20, "Bog Hound AC 13, HP 9, ATK 1 bite +2")]])
    expected = [ocrcheck.Expected("b9", 1, "Bog Hound AC 13, HP 9, ATK 1 bite +2", "cleared")]
    found = ocrcheck.check(written(tmp_path, 1), expected, {1: [1]}, engine)
    assert found.pages[0].seen == ("b9",) and not found.ok


def test_a_piece_the_book_goes_on_with_over_the_page_is_read_across_both(tmp_path):
    engine = Fake([[(20, 20, "The vorl tumbles past the gribble")], [(20, 20, "and lands where the hero stands")]])
    expected = [ocrcheck.Expected("n1", 1, "The vorl tumbles past the gribble and lands where the hero stands", "kept")]
    found = ocrcheck.check(written(tmp_path, 2), expected, {1: [1], 2: [2]}, engine)
    assert found.pages[0].kept_read == 1


def test_a_piece_not_drawn_is_named_unread(tmp_path):
    engine = Fake([[(20, 20, "Something else entirely here")]])
    found = ocrcheck.check(written(tmp_path, 1), [ocrcheck.Expected("n1", 1, "The vorl tumbles past the gribble", "put")], {1: [1]}, engine)
    assert found.pages[0].unread == ("n1",) and not found.ok
