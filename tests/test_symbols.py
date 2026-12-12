"""The ink of a named symbol, placed on the extraction's blocks by position."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract import symbols
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Block

ZORB, BLIM = "", ""  # private-use characters: symbols an extraction cannot read
RED, BLACK = "#AA0000", "#000000"
NAMES = {"U+E001": "zorb", "U+E002": "blim"}


def at(block: Block, share: float, ch: str, ink: str, page: int | None = None) -> tuple[int, symbols.Inked]:
    """One printing of `ch` in `ink`, `share` of the way across the block's box."""
    box = block.bbox
    x = box.x0 + share * (box.x1 - box.x0)
    y = (box.top + box.bottom) / 2
    return (page or block.page), ((x, y - 1.0, x + 2.0, y + 1.0), ch, ink)


def placed(cal: Calibration, *printings: tuple[int, symbols.Inked], unusable: dict[int, str] | None = None):
    inked: dict[int, list[symbols.Inked]] = {}
    for page, one in printings:
        inked.setdefault(page, []).append(one)
    return symbols.place(cal, inked, unusable or {}, len(cal.book.page_sizes))


def cal_of(b: BookBuilder) -> Calibration:
    book = b.build()
    return Calibration(book, profile_for(book, glyph_names=NAMES))


def test_a_symbol_printed_in_one_ink_inside_its_block_has_that_ink_whatever_the_order():
    b = BookBuilder()
    hit = b.text(f"A hop deals 2 {ZORB} harm, 1 {BLIM} harm, and 4 {ZORB} harm.")
    plain = b.text("A vault deals no harm at all.")
    cal = cal_of(b)
    found = placed(cal, at(hit, 0.9, ZORB, RED), at(hit, 0.5, BLIM, BLACK), at(hit, 0.2, ZORB, RED))
    assert found.blocks == {hit.id: (RED, BLACK, RED)} and found.unplaced == {} and plain.id not in found.blocks
    assert (found.book, found.extraction) == (cal.book.book, cal.book.extraction_id)
    report = symbols.render(cal, found)
    assert "3 named symbol(s) in 1 block(s)" in report and f"2 {RED}" in report and "no ink      0" in report


def test_a_symbol_in_two_inks_is_placed_only_when_the_pdf_holds_the_blocks_symbols_in_the_blocks_order():
    b = BookBuilder()
    hit = b.text(f"A hop deals 2 {ZORB} harm, 1 {BLIM} harm, and 4 {ZORB} harm.")
    cal = cal_of(b)
    in_order = placed(cal, at(hit, 0.2, ZORB, RED), at(hit, 0.5, BLIM, BLACK), at(hit, 0.9, ZORB, BLACK))
    assert in_order.blocks == {hit.id: (RED, BLACK, BLACK)} and in_order.unplaced == {}
    # One printing more than the text holds: which ink stands where cannot be told, and is not guessed.
    extra = placed(cal, at(hit, 0.1, ZORB, BLACK), at(hit, 0.2, ZORB, RED), at(hit, 0.5, BLIM, BLACK), at(hit, 0.9, ZORB, BLACK))
    assert extra.blocks == {hit.id: (None, BLACK, None)} and extra.unplaced == {symbols.TWO_INKS: 2}


def test_a_symbol_the_page_does_not_hold_inside_the_block_has_no_ink_and_the_reason_is_counted():
    b = BookBuilder()
    hit = b.text(f"A hop deals 2 {ZORB} harm.")
    other = b.text(f"A vault deals 3 {ZORB} harm.")
    b.page_turn()
    late = b.text(f"A leap deals 5 {BLIM} harm.")
    cal = cal_of(b)
    # The only printing on the first page stands inside the second block; the last page could not be compared.
    found = placed(cal, at(other, 0.5, ZORB, RED), at(late, 0.5, BLIM, BLACK), unusable={late.page: "the PDF page is rotated 90 degrees"})
    assert found.blocks == {hit.id: (None,), other.id: (RED,), late.id: (BLACK,)} or found.blocks[late.id] == (None,)
    assert found.blocks[hit.id] == (None,) and found.blocks[other.id] == (RED,) and found.blocks[late.id] == (None,)
    assert found.unplaced == {symbols.NOT_FOUND: 1, symbols.PAGE_UNREAD: 1}
    assert found.unusable == {late.page: "the PDF page is rotated 90 degrees"}
