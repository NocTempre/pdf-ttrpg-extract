import pytest

from ttrpg_extract import copies

WORDS = "The vorl hides in the third wall and the warden keeps the key of the gate"


def pages(stamp: str, n: int = 6, changed: dict[int, str] | None = None) -> list[list[str]]:
    """Synthetic pages: a running head and a purchaser's line on every page, and words of their own."""
    changed = changed or {}
    return [["Book of Vorls", stamp, changed.get(i, f"{WORDS} on page {i}. " * 3), str(i)] for i in range(1, n + 1)]


def test_the_same_document_with_another_purchasers_line_is_the_same():
    a, b = copies.fingerprint(pages("Sold to A. Reader #1")), copies.fingerprint(pages("Sold to B. Other #2"))
    assert a is not None and copies.compare(a, b) == (copies.SAME, 0)


def test_a_revision_is_another_version_and_a_different_book_is_other():
    first = copies.fingerprint(pages("Sold to A #1"))
    revised = copies.fingerprint(pages("Sold to A #1", changed={2: "The vorl now hides in the fourth wall, by the errata. " * 3}))
    assert copies.compare(first, revised) == (copies.VERSION, 1)
    longer = copies.fingerprint(pages("Sold to A #1", n=8))
    assert copies.compare(first, longer) == (copies.VERSION, 2)
    other = copies.fingerprint([["Mistcalling", "x", f"Warden rules {i} " * 20, str(i)] for i in range(1, 7)])
    assert copies.compare(first, other)[0] == copies.OTHER


def test_a_document_with_too_few_words_is_told_by_its_bytes_alone():
    assert copies.fingerprint([[], [], []]) is None and copies.fingerprint(None) is None
    assert copies.fingerprint([["Book", "x"], ["Book", "y"]]) is None


def test_a_file_pdfium_cannot_read_gives_no_lines(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF not really")
    assert copies.page_lines(bad) is None


def test_the_lines_of_a_real_pdf_are_read_page_by_page(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page()
        page.insert_text((72, 72), f"Vorls   page {i}")
    doc.save(tmp_path / "v.pdf")
    assert copies.page_lines(tmp_path / "v.pdf") == [["Vorls page 0"], ["Vorls page 1"]]
