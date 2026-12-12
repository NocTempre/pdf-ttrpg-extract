from __future__ import annotations

from synth import PAGE_H, PAGE_W, BookBuilder, profile_for

from ttrpg_extract import readings
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox
from ttrpg_extract.ocr import Line, Reading

PROSE = "The vorl of Hesk is reckoned by the 9 th wend, and a tarrow pays 12 ilmar."


def line_in(block, text, *, page=None, row=0, score=0.99, height=9.0):
    """One OCR line inside a block's first box on a page."""
    span = next(s for s in block.spans if page is None or s.page == page)
    top = span.bbox.top + 1.0 + row * (height + 1.0)
    return Line((span.bbox.x0 + 1.0, top, span.bbox.x1 - 1.0, top + height), text, score)


def reading(lines, pages=1, size=(PAGE_W, PAGE_H)):
    return Reading({"engine": "synthetic"}, {p: size for p in range(1, pages + 1)}, {p: tuple(lines.get(p, ())) for p in range(1, pages + 1)})


def cal_of(b, **changes):
    book = b.build()
    return Calibration(book, profile_for(book, **changes))


def test_spacing_punctuation_and_repeated_cells_are_not_disagreements():
    """What a word comparison of a clean page lists, and none of it a defect."""
    b = BookBuilder()
    body = b.text(PROSE)
    table = b.table([["Velmire Prov.", "Velmire Prov."], ["Varn", "Dusk"]])  # a cell that spans both columns, said twice
    found = readings.compare(
        cal_of(b),
        reading({1: [line_in(body, "The vorl of Hesk is reckoned by the 9th wend"), line_in(body, "and a tarrow pays 12ilmar", row=1),
                     line_in(table, "Velmire Prov."), line_in(table, "Dusk", row=1)]}),
    )
    assert (found.agreed, found.compared) == (4, 4) and found.findings == () and found.unread == ()


def test_a_table_with_no_text_and_lettering_on_a_picture_are_listed_where_ocr_reads_them():
    b = BookBuilder()
    empty = b.add("", "table", height=60.0, table_shape=(0, 0))
    picture = b.add("", "picture", height=80.0)
    held = b.add("Velmire Gate", bbox=BBox(x0=picture.bbox.x0, top=picture.bbox.top, x1=picture.bbox.x1, bottom=picture.bbox.top + 12.0), parent_id=picture.id)
    found = readings.compare(
        cal_of(b),
        reading({1: [line_in(empty, "Roll"), line_in(empty, "1-2 Zorp", row=1), line_in(held, "Velmire Gate"), line_in(picture, "Kestle Moor", row=4)]}),
    )
    kinds = {(f.kind, f.block_id): f for f in found.findings}
    assert set(kinds) == {(readings.NO_TEXT, empty.id), (readings.LETTERING, picture.id)}
    assert kinds[readings.NO_TEXT, empty.id].lines == 2 and kinds[readings.LETTERING, picture.id].lines == 1, "the lettering Docling read is its own block's"
    assert found.by_kind == {readings.NO_TEXT: 1, readings.LETTERING: 1}


def test_an_undecodable_run_is_listed_until_the_profile_names_its_symbol():
    b = BookBuilder()
    body = b.text("The vorl deals  to each tarrow.")
    lines = reading({1: [line_in(body, "The vorl deals fire to each tarrow.")]})
    assert [f.kind for f in readings.compare(cal_of(b), lines).findings] == [readings.UNDECODABLE]
    assert readings.compare(cal_of(b, glyph_names={"U+E001": "fire"}), lines).findings == ()


def test_ink_in_no_block_is_listed_once_a_page_and_furniture_never():
    b = BookBuilder()
    body = b.text(PROSE)
    foot = b.footer("Invented Press order 1187")
    b.page_turn()
    b.text("Hollin tarrow.")  # the footer was missed on this page
    cal = cal_of(b)
    stray = Line((54.0, 500.0, 200.0, 510.0), "Errata for the wend", 0.99)
    stray2 = Line((54.0, 520.0, 200.0, 530.0), "and the ilmar", 0.99)
    found = readings.compare(
        cal,
        reading({1: [line_in(body, "The vorl of Hesk"), line_in(foot, "Invented Press order 1187"), stray, stray2],
                 2: [line_in(foot, "Invented Press order 1187", page=1)]}, pages=2),
    )
    (outside,) = [f for f in found.findings if f.kind == readings.OUTSIDE]
    assert outside.page == 1 and outside.lines == 2 and outside.block_id is None and outside.box == (54.0, 500.0, 200.0, 530.0)
    assert found.furniture == 2
    assert "Invented" not in readings.render(found) and "Invented" not in str(readings.record(cal, reading({}, 2), found))


def test_a_block_ocr_sees_nothing_of_is_listed_only_when_every_page_of_it_was_read():
    b = BookBuilder()
    body = b.text(PROSE)
    cal = cal_of(b)
    assert [(f.kind, f.block_id) for f in readings.compare(cal, reading({1: []})).findings] == [(readings.UNSEEN, body.id)]
    none = readings.compare(cal, Reading({}, {}, {}))
    assert none.findings == () and none.unread == (1,)


def test_one_misread_line_is_counted_and_a_block_mostly_misread_is_listed():
    b = BookBuilder()
    body = b.add(PROSE, height=60.0)
    right, wrong = "The vorl of Hesk", "Tne vor1 of Hcsk"
    one = readings.compare(cal_of(b), reading({1: [line_in(body, t, row=n) for n, t in enumerate((right, right, wrong))]}))
    assert one.findings == () and one.blocks[body.id].agreed == 2 and one.compared == 3
    most = readings.compare(cal_of(b), reading({1: [line_in(body, t, row=n) for n, t in enumerate((right, wrong, wrong))]}))
    assert [(f.kind, f.block_id) for f in most.findings] == [(readings.DIFFERS, body.id)]


def test_a_weak_line_and_a_page_of_another_size_are_compared_with_nothing():
    b = BookBuilder()
    body = b.text(PROSE)
    weak = readings.compare(cal_of(b), reading({1: [line_in(body, "The vorl"), line_in(body, "xx ii vv", score=0.5, row=1)]}))
    assert weak.weak == 1 and weak.compared == 1
    other = readings.compare(cal_of(b), reading({1: [line_in(body, "Zzz")]}, size=(PAGE_W + 9, PAGE_H)))
    assert other.other_size == (1,) and other.pages == () and other.findings == ()


def test_what_is_printed_and_stored_holds_no_more_than_a_snippet():
    b = BookBuilder()
    empty = b.add("", "table", height=60.0, table_shape=(0, 0))
    cal, lines = cal_of(b), reading({1: [line_in(empty, PROSE)]})
    found = readings.compare(cal, lines)
    (f,) = found.findings
    assert len(f.snippet) <= 40 and PROSE not in readings.render(found)
    stored = readings.record(cal, lines, found)
    assert stored["extraction"] == cal.book.extraction_id and stored["by_kind"] == {"no_text": 1} and PROSE not in str(stored)


def test_a_line_read_across_two_columns_is_compared_with_both_and_is_not_outside():
    b = BookBuilder()
    left = b.text("The vorl of Hesk is reckoned by the wend")
    b.column_turn()
    right = b.text("and a tarrow pays twelve ilmar")
    (x0, top), (x1, bottom) = (left.bbox.x0, left.bbox.top), (right.bbox.x1, left.bbox.top + 10.0)
    line = lambda text: Line((x0, top, x1, bottom), text, 0.99)  # noqa: E731
    good = readings.compare(cal_of(b), reading({1: [line("The vorl of Hesk and a tarrow pays")]}))
    assert good.findings == () and good.across == (1, 1) and (good.agreed, good.compared) == (1, 1)
    bad = readings.compare(cal_of(b), reading({1: [line("and a tarrow pays The vorl of Hesk")]}))
    assert bad.findings == () and bad.across == (0, 1), "the columns are read left to right"


def at(b, label, text, x0, top, x1, bottom):
    """A block at a place of the test's choosing."""
    return b.add(text, label, bbox=BBox(x0=x0, top=top, x1=x1, bottom=bottom), table_shape=(0, 0) if label == "table" else None)


def test_a_line_read_across_a_label_and_its_value_is_theirs_and_the_empty_table_behind_them_is_loose():
    b = BookBuilder()
    table = at(b, "table", "", 70.0, 100.0, 400.0, 200.0)
    at(b, "text", "Ilmar:", 72.0, 110.0, 102.0, 119.0)
    at(b, "text", "Wend (grey)", 300.0, 110.0, 360.0, 119.0)
    at(b, "text", "Tarrow:", 72.0, 130.0, 102.0, 139.0)
    at(b, "text", "Nine", 300.0, 130.0, 330.0, 139.0)
    line = lambda top, text: Line((72.0, top, 360.0, top + 9.0), text, 0.99)  # noqa: E731
    both = readings.compare(cal_of(b), reading({1: [line(110.0, "Ilmar: Wend (grey)"), line(130.0, "Tarrow: Nine")]}))
    assert [(f.kind, f.block_id, f.agreed, f.lines) for f in both.findings] == [("loose", table.id, 2, 2)] and both.across == (2, 2)
    lost = readings.compare(cal_of(b), reading({1: [line(110.0, "Ilmar: Wend (grey)"), line(130.0, "Hesk: Seven")]}))
    assert [(f.kind, f.block_id) for f in lost.findings if f.kind == "no_text"] == [("no_text", table.id)]


def test_a_line_printed_up_the_page_is_compared_from_its_foot():
    b = BookBuilder()
    at(b, "text", "Wend", 100.0, 100.0, 110.0, 160.0)
    at(b, "text", "Ilmar:", 100.0, 400.0, 110.0, 440.0)
    up = Line((99.0, 100.0, 111.0, 440.0), "Ilmar: Wend", 0.99)
    found = readings.compare(cal_of(b), reading({1: [up]}))
    assert found.findings == () and found.across == (1, 1)


def test_a_number_on_a_map_whose_block_is_smaller_than_the_line_is_not_lettering():
    b = BookBuilder()
    at(b, "picture", "", 70.0, 100.0, 400.0, 300.0)
    small = at(b, "text", "28", 200.0, 200.0, 208.0, 207.0)
    found = readings.compare(cal_of(b), reading({1: [Line((196.0, 196.0, 212.0, 211.0), "28", 0.99)]}))
    assert found.findings == () and found.blocks[small.id].agreed == 1


def test_the_printed_page_number_is_not_outside_and_another_number_is():
    b = BookBuilder()
    b.text(PROSE)
    foot = lambda text: Line((560.0, 762.0, 575.0, 774.0), text, 0.99)  # noqa: E731
    cal = cal_of(b, folio_offset=-26)
    assert [f.kind for f in readings.compare(cal, reading({1: [foot("27")]})).findings] == ["unseen"]
    assert [f.kind for f in readings.compare(cal, reading({1: [foot("28")]})).findings] == ["outside", "unseen"]


def test_a_block_where_ocr_is_unsure_is_not_called_unseen():
    b = BookBuilder()
    body = b.text(PROSE)
    found = readings.compare(cal_of(b), reading({1: [line_in(body, "Tne v0rl of Hcsk", score=0.6)]}))
    assert found.findings == () and (found.unsure, found.weak) == (1, 1)


def test_an_undecodable_block_says_whether_it_lost_a_letter():
    b = BookBuilder()
    dots = b.text("Vorls of Hesk \ufffd\ufffd\ufffd\ufffd 12")
    lost = b.text("The tarrow pays \ufffdfty ilmar")
    found = readings.compare(cal_of(b), reading({1: [line_in(dots, "Vorls of Hesk .... 12"), line_in(lost, "The tarrow pays fifty ilmar")]}))
    assert {f.block_id: (f.kind, f.agreed, f.lines) for f in found.findings} == {
        dots.id: ("undecodable", 1, 1),
        lost.id: ("undecodable", 0, 1),
    }


def test_a_ligature_decoded_to_one_letter_disagrees_until_the_profile_spells_it():
    b = BookBuilder()
    body = b.add("Vorls a\u01a9ack. Wends a\u01a9ack. Ilmars a\u01a9ack.", height=40.0)
    lines = reading({1: [line_in(body, t, row=i) for i, t in enumerate(("Vorls attack.", "Wends attack.", "Ilmars attack."))]})
    assert [(f.kind, f.agreed, f.lines) for f in readings.compare(cal_of(b), lines).findings] == [("differs", 0, 3)]
    assert readings.compare(cal_of(b, glyph_letters={"U+01A9": "tt"}), lines).findings == ()
