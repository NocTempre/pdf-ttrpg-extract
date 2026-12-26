"""A table's cells against the text its page holds (D159), on invented tables."""

from __future__ import annotations

import csv

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import cellcheck, cli, paths, sourcedoc, srd, store, stream
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, Block, BookBlocks, BookProfile, Fingerprint, RowSplit, Span

SIZE, LEAD, LETTER = 10.0, 12.0, 5.0
COLS = (100.0, 220.0, 320.0)
TOP, LEFT, RIGHT = 100.0, 95.0, 420.0
PAGE = (612.0, 792.0)


def run(x, y, text, style=0, each=LETTER):
    """A run of text whose line stands at `y`."""
    return [x, y - 4, x + each * len(text), y + 4, text, style]


def printed(rows, pitch=LEAD, top=TOP):
    """Rows of cells as runs, a line each; a cell of several lines is a tuple."""
    out, y = [], top + 6
    for row in rows:
        cells = [c if isinstance(c, tuple) else (c,) for c in row]
        for x, lines in zip(COLS, cells):
            out += [run(x, y + i * LEAD, t) for i, t in enumerate(lines) if t]
        y += (max(map(len, cells)) - 1) * LEAD + pitch
    return out


def cell(text, row, col, box, rows=1, cols=1):
    return {
        "text": text, "start_row_offset_idx": row, "end_row_offset_idx": row + rows, "start_col_offset_idx": col, "end_col_offset_idx": col + cols,
        "bbox": {"l": box[0], "t": box[1], "r": box[2], "b": box[3], "coord_origin": "TOPLEFT"},
    }


def table(grid, bands, foot, ref="#/tables/0"):
    """The saved table: `grid` as Docling read it, `bands` the (top, foot) of each of its rows."""
    edges = (*COLS, RIGHT)
    cells = [cell(t, r, c, (edges[c], *(bands[r][0],), edges[c + 1] - 5, bands[r][1])) for r, row in enumerate(grid) for c, t in enumerate(row)]
    return {
        "self_ref": ref, "prov": [{"page_no": 1, "bbox": {"l": LEFT, "t": TOP, "r": RIGHT, "b": foot, "coord_origin": "TOPLEFT"}}],
        "data": {"num_rows": len(grid), "num_cols": len(grid[0]), "table_cells": cells},
    }


def check(grid, bands, runs, foot, *, shapes=(), others=(), turn=0, **page):
    return cellcheck.check_table(table(grid, bands, foot), 1, {"text": runs, "shapes": [[*s, "#eeeeee", None] for s in shapes], **page}, {0: SIZE}, height=PAGE[1], turn=turn, others=others)


ROWS = [("Vorl", "10", "1.5"), ("Quell", "25", "2.5"), ("Brindle", "40", "3.5"), ("Tarrow", "55", "4.5")]
BANDS = [(100, 112), (112, 124), (124, 136), (136, 148)]


def test_a_table_whose_cells_are_the_page_has_no_defect():
    found = check(ROWS, BANDS, printed(ROWS), 148)
    assert found.why_not == "" and not any(found.counts().values()) and not found.undecided


def test_two_printed_rows_in_one_row_of_the_grid_are_found():
    grid = [ROWS[0], ("Quell Brindle", "25 40", "2.5 3.5"), ROWS[3]]
    found = check(grid, [(100, 112), (112, 136), (136, 148)], printed(ROWS), 148)
    assert [(m.row, m.lines) for m in found.merged] == [(1, 2)]
    assert set(found.merged[0].reasons) == {"values", "aligned"}
    assert found.counts() == {"merged_rows": 1, "cut_phrases": 0, "joined_columns": 0, "left_out": 0}


def test_a_header_that_swallowed_the_table_is_a_merged_row():
    rows = [("Name", "Weight", "Cost"), *ROWS]
    grid = [tuple(" ".join(r[c] for r in rows) for c in range(3))]
    found = check(grid, [(100, 160)], printed(rows), 160)
    assert [(m.row, m.lines) for m in found.merged] == [(0, 5)]


def test_a_row_whose_cells_wrap_is_one_row():
    rows = [("Vorl", "10", ("moves at", "night")), (("Quell of", "the deep"), "25", ("sleeps by", "day")), ROWS[2]]
    grid = [("Vorl", "10", "moves at night"), ("Quell of the deep", "25", "sleeps by day"), ROWS[2]]
    found = check(grid, [(100, 124), (124, 148), (148, 160)], printed(rows), 160)
    assert not found.merged and not found.undecided


def test_wrapped_figures_that_break_off_are_no_second_row():
    rows = [("Vorl", ("1,000-", "2,000"), ("30-", "40"))]
    found = check([("Vorl", "1,000- 2,000", "30- 40")], [(100, 124)], printed(rows), 124)
    assert not found.merged


def words_only(pitch):
    rows = [("Vorl", "sleeps by day"), ("Quell", "moves at night")]
    grid = [("Vorl Quell", "sleeps by day moves at night", "")]
    return grid, printed(rows, pitch=pitch)


def test_rows_of_words_alone_are_undecided_until_their_spacing_or_a_band_parts_them():
    grid, runs = words_only(LEAD)
    close = check(grid, [(100, 124)], runs, 124)
    assert not close.merged and close.undecided == (0,)
    grid, runs = words_only(20)
    assert [m.reasons for m in check(grid, [(100, 132)], runs, 132).merged] == [("spaced",)]
    grid, runs = words_only(LEAD)
    # A band drawn a cell at a time, ending between the two lines (at 106 and 118).
    shaded = check(grid, [(100, 124)], runs, 124, shapes=[(95, 100, 220, 112), (220, 100, 420, 112)])
    assert [m.reasons for m in shaded.merged] == [("ruled",)] and not shaded.undecided
    # An underline as short as a word parts nothing.
    assert not check(grid, [(100, 124)], runs, 124, shapes=[(100, 111, 130, 112)]).merged


def test_a_value_left_out_is_found_though_another_row_prints_the_same():
    rows = [("Vorl", "10", "1,300"), ("Quell", "25", "1,300")]
    grid = [("Vorl", "10", "1,300"), ("Quell", "25", "")]
    found = check(grid, [(100, 112), (112, 124)], printed(rows), 124)
    assert found.counts() == {"merged_rows": 0, "cut_phrases": 0, "joined_columns": 0, "left_out": 1}
    assert 112 < found.left_out[0][1] < 124  # the second row's


def test_a_value_just_outside_the_table_is_left_out_and_a_neighbour_blocks_words_are_not():
    outside = run(424, 106, "1.5")
    runs = [r for r in printed(ROWS) if r[4] != "1.5"] + [outside]
    grid = [("Vorl", "10", ""), *ROWS[1:]]
    assert len(check(grid, BANDS, runs, 148).left_out) == 1
    assert not check(grid, BANDS, runs, 148, others=[(422, 90, 600, 300)]).left_out


def test_a_phrase_cut_between_two_columns_is_found():
    runs = printed(ROWS[1:], top=112) + [run(100, 106, "Giant hunting vorl"), run(320, 106, "1.5")]
    grid = [("Giant", "hunting vorl", "1.5"), *ROWS[1:]]
    found = check(grid, BANDS, runs, 148)
    assert found.cut == (0,) and not found.merged and not found.left_out


def test_columns_joined_in_two_rows_are_found_and_a_wide_space_in_one_is_not():
    grid = [("Vorl 10", "", "1.5"), ("Quell 25", "", "2.5"), *ROWS[2:]]
    assert check(grid, BANDS, printed(ROWS), 148).joined == ((0, 0), (1, 0))
    assert not check([grid[0], *ROWS[1:]], BANDS, printed(ROWS), 148).joined


def test_a_line_the_pdf_holds_as_one_run_is_placed_by_its_height_and_asked_nothing_of_columns():
    # "Vorl 10 1.5" in one run from the first column to the last: its letters say nothing of where each word stands.
    runs = [[100, 102 + i * 12, 340, 110 + i * 12, " ".join(r), 0] for i, r in enumerate(ROWS)]
    assert not any(check(ROWS, BANDS, runs, 148).counts().values())
    grid = [ROWS[0], ("Quell Brindle", "25 40", "2.5 3.5"), ROWS[3]]
    assert [m.row for m in check(grid, [(100, 112), (112, 136), (136, 148)], runs, 148).merged] == [1]


def test_a_word_in_two_runs_and_a_word_the_extraction_cut_are_one_word():
    # The page holds the ligature as a run of its own; Docling reads "Th row".
    runs = [run(100, 106, "Th"), run(110.2, 106, "row"), run(220, 106, "10"), run(320, 106, "1.5")] + printed(ROWS[1:], top=112)
    assert not any(check([("Th row", "10", "1.5"), *ROWS[1:]], BANDS, runs, 148).counts().values())


def test_text_that_no_reader_sees_is_not_the_pages():
    runs = printed(ROWS) + [run(150, 106, "ghost", style=1), run(150, 118, "cutaway"), run(150, 130, "sideways")]
    found = check(ROWS, BANDS, runs, 148, clipped=[len(runs) - 2], turns=[[len(runs) - 1, 90]])
    assert not found.left_out


@pytest.mark.parametrize("turn", (90, 180, 270))
def test_a_table_printed_turned_is_checked_as_it_reads(turn):
    """The same table and the same merged row, set turned on the page: Docling reads the page as it stands."""
    back = (360 - turn) % 360
    grid = [ROWS[0], ("Quell Brindle", "25 40", "2.5 3.5"), ROWS[3]]
    upright = table(grid, [(100, 112), (112, 136), (136, 148)], 148)
    # Turning about the origin leaves the page; a shift brings it back on.
    dx, dy = {90: (0, 700), 180: (600, 700), 270: (600, 0)}[turn]

    def set_(box):
        x0, y0, x1, y1 = cellcheck._upright(tuple(box), back)
        return [x0 + dx, y0 + dy, x1 + dx, y1 + dy]

    def boxed(b):
        x0, y0, x1, y1 = set_((b["l"], b["t"], b["r"], b["b"]))
        return {"l": x0, "t": y0, "r": x1, "b": y1, "coord_origin": "TOPLEFT"}

    data = upright["data"]
    high, wide = data["num_rows"], data["num_cols"]
    cells = []
    for c in data["table_cells"]:
        r, k, _, _ = cellcheck._place(c["start_row_offset_idx"], c["start_col_offset_idx"], 1, 1, high, wide, back)
        cells.append({**c, "bbox": boxed(c["bbox"]), "start_row_offset_idx": r, "end_row_offset_idx": r + 1, "start_col_offset_idx": k, "end_col_offset_idx": k + 1})
    if turn != 180:
        high, wide = wide, high
    item = {**upright, "prov": [{"page_no": 1, "bbox": boxed(upright["prov"][0]["bbox"])}], "data": {"num_rows": high, "num_cols": wide, "table_cells": cells}}
    runs = [[*set_(r[:4]), *r[4:]] for r in printed(ROWS) if r[4] != "4.5"] + [[*set_(run(320, 142, "4.5")[:4]), "4.5x", 0]]
    page = {"text": runs, "shapes": [], "turns": [[i, turn] for i in range(len(runs))]}
    found = cellcheck.check_table(item, 1, page, {0: SIZE}, height=PAGE[1], turn=turn)
    assert (found.rows, found.cols) == (3, 3)
    assert [(m.row, m.lines) for m in found.merged] == [(1, 2)]
    # The cuts name the cells of the extraction's own grid; read upright they are the printed rows.
    text = [["" for _ in range(wide)] for _ in range(high)]
    for c in cells:
        text[c["start_row_offset_idx"]][c["start_col_offset_idx"]] = c["text"]
    marked = srd._mark_rows("\n".join(" | ".join(r) for r in text), [RowSplit(block_id="t", cells=found.merged[0].cuts)])
    assert srd._rows_apart(srd.upright(srd.cells(marked), turn)) == tuple(ROWS)
    # The place of a left-out word is given on the page as it stands.
    assert [list(b) for b in found.left_out] == [[round(v, 1) for v in runs[-1][:4]]]


def test_the_cells_of_a_turned_table_stand_where_srd_reads_them():
    from ttrpg_extract import srd

    grid = [[f"{r}{c}" for c in range(4)] for r in range(3)]
    for turn in (90, 180, 270):
        read = srd.upright(grid, turn)
        for r in range(3):
            for c in range(4):
                row, col, _, _ = cellcheck._place(r, c, 1, 1, 3, 4, turn)
                assert read[row][col] == grid[r][c]


def test_words_printed_twice_in_one_place_are_one_though_the_second_run_is_cut_elsewhere():
    # An outline and its fill: the fill ends without the space, or stands in two runs.
    again = [run(100.3, 106.2, "Vorl"), run(320.3, 118.2, "2."), run(330.3, 118.2, "5")]
    runs = [run(100, 106, "Vorl ")] + printed(ROWS)[1:] + again
    assert not any(check(ROWS, BANDS, runs, 148).counts().values())


def test_two_labels_in_one_first_cell_are_two_rows():
    grid = [("Size: Gait:", "Large (vorl) slow", ""), ("Wit:", "none", "")]
    runs = [run(100, 106, "Size:"), run(220, 106, "Large (vorl)"), run(100, 118, "Gait:"), run(220, 118, "slow"), run(100, 130, "Wit:"), run(220, 130, "none")]
    found = check(grid, [(100, 124), (124, 136)], runs, 136)
    assert [(m.row, m.reasons) for m in found.merged] == [(0, ("labels",))]


def test_one_entry_whose_values_stack_is_listed_apart_and_is_no_defect():
    rows = [("Vorl", ("10", "25"), ("2.5", "3.5")), ("Quell", "25", "4.5")]
    grid = [("Vorl", "10 25", "2.5 3.5"), ("Quell", "25", "4.5")]
    found = check(grid, [(100, 124), (124, 136)], printed(rows), 136)
    assert found.stacked == (0,) and not found.merged and not found.undecided
    assert "1 row(s) of one entry" in cellcheck.gate([found]).note and cellcheck.gate([found]).status == "pass"


def test_heads_of_two_narrow_columns_are_no_cut_phrase():
    grid = [("Weight", "Title", "Cost"), *ROWS[1:]]
    runs = printed(ROWS[1:], top=112) + [run(184.3, 106, "Weight"), run(220, 106, "Title"), run(320, 106, "Cost")]
    assert not check(grid, BANDS, runs, 148).cut  # 0.57 of the type size apart


@pytest.mark.parametrize("mark", (".", "\ufffd"))
def test_a_list_with_leaders_is_a_contents_list_and_is_counted_as_not_checked(mark):
    grid = [(f"{a}{mark * 12}{b}", "", c) for a, b, c in ROWS]
    found = check(grid, BANDS, printed(ROWS), 148)
    assert found.why_not == "a contents or index list" and "1 a contents or index list" in cellcheck.gate([found]).note


def test_a_table_whose_words_are_blocks_of_text_too_is_checked():
    # Docling can hold the words of a table a second time, as text items over it.
    over = [(98, 101 + i * 12, 345, 111 + i * 12) for i in range(4)]
    grid = [ROWS[0], ("Quell Brindle", "25 40", "2.5 3.5"), ROWS[3]]
    found = check(grid, [(100, 112), (112, 136), (136, 148)], printed(ROWS), 148, others=over)
    assert [m.row for m in found.merged] == [1]


def test_text_in_other_letters_than_the_page_prints_is_not_checked():
    # The font's codes are its own, and Docling read the picture of the page.
    runs = [run(r[0], (r[1] + r[3]) / 2, "".join(chr(ord(c) + 9) for c in r[4])) for r in printed(ROWS)]
    found = check(ROWS, BANDS, runs, 148)
    assert "other letters" in found.why_not and not any(found.counts().values())
    assert "other letters" in cellcheck.gate([found]).note


def cuts(grid, bands, runs, foot, **more):
    """Each merged row's cuts by column, or why it is left whole."""
    return [{c: n for _, c, n in m.cuts} or m.whole for m in check(grid, bands, runs, foot, **more).merged]


def test_a_merged_row_is_cut_where_its_printed_rows_end():
    rows = [("Vorl of the Fen", "10", "—"), ("Quell", "25", "2.5"), ("Brindle Hart", "40", "3.5")]
    grid = [("Vorl of the Fen Quell Brindle Hart", "10 25 40", "— 2.5 3.5")]
    assert cuts(grid, [(100, 136)], printed(rows), 136) == [{0: (4, 1, 2), 1: (1, 1, 1), 2: (1, 1, 1)}]


def test_a_second_part_of_an_entry_has_no_name_and_is_a_row():
    rows = [("Vorl", "10", "1.5"), ("", "25", "2.5"), ("Quell", "40", "3.5")]
    assert cuts([("Vorl Quell", "10 25 40", "1.5 2.5 3.5")], [(100, 136)], printed(rows), 136) == [{0: (1, 0, 1), 1: (1, 1, 1), 2: (1, 1, 1)}]


def test_a_wrapped_line_stays_with_the_row_above_only_when_it_stands_nearer_to_it():
    def runs(wrap):
        lines = [(106, ("Vorl", "10", "red")), (wrap, ("", "", "and blue")), (134, ("Quell", "25", "green"))]
        return [run(x, y, t) for y, row in lines for x, t in zip(COLS, row) if t]

    grid = [("Vorl Quell", "10 25", "red and blue green")]
    assert cuts(grid, [(100, 140)], runs(116), 140) == [{0: (1, 1), 1: (1, 1), 2: (3, 1)}]
    # A wrap above its own row's middle line could belong to either.
    assert cuts(grid, [(100, 140)], runs(124), 140) == ["a line fills only some of the cells"]


def test_a_row_is_left_whole_when_the_cut_is_not_certain():
    two = printed(ROWS[1:3], top=112)
    band = [(112, 136)]
    # A value of the second row is in no cell: which row lost it is not said by the cells.
    lost = [r for r in two if r[4] != "3.5"]
    assert cuts([("Quell Brindle", "25 40", "2.5")], band, lost, 136, shapes=[(95, 124, 420, 136)]) == ["a line fills only some of the cells"]
    # Docling put the words in another order than they are printed in.
    assert cuts([("Brindle Quell", "25 40", "2.5 3.5")], band, two, 136) == ["a cell's words are not those printed, in their order"]
    assert cellcheck._count(["Quell", "*", "Brindle"], [["Quell"], ["Brindle"]], cellcheck._key) is None, "a mark where a row ends could belong to either"
    assert cellcheck._count(["QuellBrindle"], [["Quell"], ["Brindle"]], cellcheck._key) is None, "no word is cut"


@pytest.mark.parametrize("columns, top", (
    ((("Vorl of the", "far Fen"), ("10", "25")), False),  # lower case under a capital
    ((("Quell and", "Brindle"), ("10", "25")), False),  # a joining word at a line's end
    ((("Vorl (one,", "two, or", "three)"), ("10", "25", "40")), False),  # a bracket open over three lines
    ((("Terrain", "(Land)"), ("Loss", "Limit")), False),  # a bracket under a head
    ((("Total", "Loss"), ("Highest", "Limit")), True),  # a head of two lines, with no figure
))
def test_lines_that_fill_every_cell_can_be_one_entry_wrapped(columns, top):
    assert cellcheck._wraps(columns, top)


@pytest.mark.parametrize("columns, top", (
    ((("Vorl", "Quell"), ("10", "25")), False),
    ((("Total", "Loss"), ("Highest", "Limit")), False),  # the same two lines under a head may be rows
    ((("Name", "Vorl"), ("Cost", "10")), True),  # a head and the first row
    ((("Vorl", "or"), ("10", "25")), False),  # an entry's second way
    ((("N/A", "3"), ("claw", "horn")), False),
))
def test_rows_do_not_read_as_a_wrap(columns, top):
    assert not cellcheck._wraps(columns, top)


def test_two_numbers_in_the_first_cell_are_two_rows_though_the_rest_went_elsewhere():
    runs = [run(100, 106, "11-12"), run(100, 118, "13-14"), run(220, 106, "Vorl")]
    found = check([("11-12 13-14", "Vorl", "")], [(100, 124)], runs, 124)
    assert [m.reasons for m in found.merged] == [("numbers",)] and not found.merged[0].cuts


ROLLS = [("11-12", "Vorl", "red"), ("13-14", "Quell", "blue"), ("15-16", "Brindle", "green"), ("17-18", "Tarrow", "grey")]
DEALT = [ROLLS[0], ("", "Quell", ""), ("13-14 15-16", "Brindle", "blue green"), ROLLS[3]]
"""Four printed rows, and four of the grid: a cell of the second went into a row of its own, and the rest into the third's."""
DEALT_BANDS = [(100, 112), (112, 124), (112, 136), (136, 148)]
TOGETHER = ((1, 1, (1, 0)), (2, 0, (1, 1)), (2, 1, (0, 1)), (2, 2, (1, 1)))


def test_a_printed_row_dealt_out_between_two_rows_is_put_together():
    found = check(DEALT, DEALT_BANDS, printed(ROLLS), 148)
    assert [(m.row, m.cuts) for m in found.merged] == [(2, TOGETHER)]
    assert [s.cells for s in cellcheck.splits([found])] == [TOGETHER]


def test_rows_with_a_word_of_one_another_that_is_in_no_cell_are_left():
    grid = [*DEALT[:2], ("13-14 15-16", "Brindle", "blue"), DEALT[3]]  # the last word is lost
    found = check(grid, DEALT_BANDS, printed(ROLLS), 148)
    assert found.left_out and found.merged and not any(m.cuts for m in found.merged)


def test_a_new_ruling_takes_the_place_of_an_earlier_one_on_its_cells():
    old = RowSplit(block_id="a", cells=((2, 0, (1, 1)),))
    other, apart = RowSplit(block_id="b", cells=((2, 0, (1, 1)),)), RowSplit(block_id="a", cells=((5, 0, (1, 1)),))
    new = RowSplit(block_id="a", cells=((1, 0, (1, 0)), (2, 0, (1, 1))))
    assert cellcheck.ruled((old, other, apart), (new,)) == (other, apart, new)

# -- the book and the command -------------------------------------------------


def stored(root, name, grid, bands, rows, *, with_stream=True, size=PAGE):
    """A book of one table under the data directory, as `extract`, `profile` and `stream` leave it."""
    item = table(grid, bands, 148)
    block = Block(id="#/tables/0", order=0, label="table", spans=(Span(page=1, bbox=BBox(x0=LEFT, top=TOP, x1=RIGHT, bottom=148)),), text="\n".join(" | ".join(r) for r in grid), table_shape=(len(grid), 3))
    book = BookBlocks(book=name, docling_version="0", fingerprint=Fingerprint(page_count=1, title="Synth"), page_sizes={1: PAGE}, blocks=(block,))
    profile = BookProfile(book=name, fingerprint=book.fingerprint, extraction=book.extraction_id, body_line_height=12, heading_floor=18, pitch_break=20)
    store.save_extraction(root, name, {"tables": [item]}, book)
    store.save_profile(root, profile)
    if with_stream:
        held = paths.stream_dir(root, name)
        store.write_json(held / "document.json", {"version": stream.VERSION, "pdf": {"sha256": "0" * 64, "pages": 1}, "styles": [{"size": SIZE, "invisible": False}]})
        store.write_json(held / "page-0001.json", {"page": 1, "size": list(size), "rotation": 0, "text": printed(rows), "turns": [], "clipped": [], "shapes": []})
    return Calibration(book, profile)


MERGED = [ROWS[0], ("Quell Brindle", "25 40", "2.5 3.5"), ROWS[3]]
MERGED_BANDS = [(100, 112), (112, 136), (136, 148)]


def test_the_command_checks_the_whole_library_and_prints_no_word_of_it(tmp_path, capsys):
    stored(tmp_path, "bad", MERGED, MERGED_BANDS, ROWS)
    stored(tmp_path, "good", ROWS, BANDS, ROWS)
    stored(tmp_path, "bare", ROWS, BANDS, ROWS, with_stream=False)
    assert cli.main(["--data-dir", str(tmp_path), "cells"]) == cli.EXIT_GATE
    said = capsys.readouterr().out
    assert "1 of 2 table(s) checked in 2 book(s) have a defect" in said and "1 book(s) with no stream: bare" in said
    assert not any(word in said for row in ROWS for word in row[:1])
    with open(tmp_path / "cells.csv", encoding="utf-8-sig", newline="") as fh:
        listed = list(csv.DictReader(fh))
    assert [(r["book"], r["table"], r["merged_rows"]) for r in listed] == [("bad", "#/tables/0", "1")]
    held = store.read_json(paths.cells_path(tmp_path, "bad"))
    assert held["tables"][0]["merged_rows"] == [{"row": 1, "lines": 2, "reasons": ["values", "aligned"], "cuts": [[1, 0, [1, 1]], [1, 1, [1, 1]], [1, 2, [1, 1]]]}]
    assert not paths.cells_path(tmp_path, "bare").exists()


def test_the_command_passes_a_sound_book_and_refuses_one_it_cannot_check(tmp_path, capsys):
    stored(tmp_path, "good", ROWS, BANDS, ROWS)
    stored(tmp_path, "bare", ROWS, BANDS, ROWS, with_stream=False)
    assert cli.main(["--data-dir", str(tmp_path), "cells", "--book", "good"]) == cli.EXIT_OK
    assert "gate cells" in capsys.readouterr().out
    assert cli.main(["--data-dir", str(tmp_path), "cells", "--book", "bare"]) == cli.EXIT_REFUSED
    assert cli.main(["--data-dir", str(tmp_path), "cells", "--book", "none"]) == cli.EXIT_REFUSED


def test_a_page_of_another_size_is_said_and_not_passed(tmp_path):
    cal = stored(tmp_path, "odd", MERGED, MERGED_BANDS, ROWS, size=(500.0, 700.0))
    held = paths.stream_dir(tmp_path, "odd")
    found = cellcheck.check_book(cal, store.read_json(paths.docling_json_path(tmp_path, "odd")), store.read_json(held / "document.json"), lambda n: store.read_json(held / "page-0001.json"))
    report = cellcheck.gate(found)
    assert (report.total, report.checked) == (1, 0) and "another size" in report.note


def test_the_gate_names_a_finding_by_table_and_defect(tmp_path):
    cal = stored(tmp_path, "bad", MERGED, MERGED_BANDS, ROWS)
    held = paths.stream_dir(tmp_path, "bad")
    found = cellcheck.check_book(cal, store.read_json(paths.docling_json_path(tmp_path, "bad")), store.read_json(held / "document.json"), lambda n: store.read_json(held / "page-0001.json"))
    report = cellcheck.gate(found)
    assert report.status == "fail" and [(f.key, f.count) for f in report.findings] == [("merged_rows|#/tables/0", 1)]


def test_splits_are_written_to_read_first_and_ruled_only_when_asked(tmp_path, capsys):
    before = stored(tmp_path, "bad", MERGED, MERGED_BANDS, ROWS)
    run_ = ["--data-dir", str(tmp_path), "cells", "--splits"]
    assert cli.main(["--data-dir", str(tmp_path), "cells", "--apply"]) == cli.EXIT_REFUSED
    assert cli.main(run_) == cli.EXIT_GATE
    assert store.load_profile(tmp_path, "bad") == before.profile
    shown = paths.row_splits_path(tmp_path, "bad").read_text(encoding="utf-8")
    assert "- as extracted: Quell Brindle | 25 40 | 2.5 3.5" in shown and "- row 2: Brindle | 40 | 3.5" in shown
    said = capsys.readouterr().out
    assert "1 merged row(s) of 1 table(s) can be split, 0 left whole: nothing changed" in said and "Brindle" not in said

    assert cli.main([*run_, "--apply"]) == cli.EXIT_OK
    assert "1 merged row(s) the profiles split" in capsys.readouterr().out
    blocks = store.load_blocks(tmp_path, "bad")
    after = Calibration(blocks, store.load_profile(tmp_path, "bad"))
    assert blocks == before.book, "the stored text and its ids stay as they are"
    assert srd.compose(before).nodes[0].rows == tuple(MERGED)
    assert srd.compose(after).nodes[0].rows == tuple(ROWS)
    source = sourcedoc.make(after, {})
    assert sourcedoc.compare_blocks(after, source.entries) == (1, 1, 0, ())
    # Run again, nothing is left to split and nothing is ruled twice.
    assert cli.main([*run_, "--apply"]) == cli.EXIT_OK
    assert len(store.load_profile(tmp_path, "bad").split_rows) == 1


def test_rows_cut_together_are_listed_ruled_and_read_as_the_printed_rows(tmp_path, capsys):
    before = stored(tmp_path, "bad", DEALT, DEALT_BANDS, ROLLS)
    # The lower row was ruled by itself before.
    alone = RowSplit(block_id="#/tables/0", cells=TOGETHER[1:])
    store.save_profile(tmp_path, before.profile.model_copy(update={"split_rows": (alone,)}))
    run_ = ["--data-dir", str(tmp_path), "cells", "--splits"]
    assert cli.main(run_) == cli.EXIT_GATE
    shown = paths.row_splits_path(tmp_path, "bad").read_text(encoding="utf-8")
    assert shown.count("rows 1 to 2: 2 printed rows") == 1
    assert "- as extracted:  | Quell | \n" in shown and "- row 1: 13-14 | Quell | blue" in shown and "- row 2: 15-16 | Brindle | green" in shown
    assert cli.main([*run_, "--apply"]) == cli.EXIT_OK
    after = Calibration(before.book, store.load_profile(tmp_path, "bad"))
    assert [s.cells for s in after.profile.split_rows] == [TOGETHER], "in place of the earlier ruling"
    assert srd.compose(after).nodes[0].rows == tuple(ROLLS)
    assert sourcedoc.compare_blocks(after, sourcedoc.make(after, {}).entries) == (1, 1, 0, ())


@pytest.mark.parametrize("turn", (90, 270))
def test_rows_of_a_turned_table_cut_together_are_its_printed_rows(turn):
    upright = [("Name", "Cost"), ("Quell", "25 40"), ("Brindle Hask", "55")]
    b = BookBuilder()
    back = [list(r) for r in srd.upright(upright, 360 - turn)]
    t = b.table(back)
    where = {cellcheck._place(r, c, 1, 1, 2, 3, turn)[:2]: (r, c) for r in range(2) for c in range(3)}
    cells = tuple((*where[at], n) for at, n in {(1, 0): (1, 0, 0), (1, 1): (1, 1, 0), (2, 0): (0, 1, 1), (2, 1): (0, 0, 1)}.items())
    built = b.build()
    cal = Calibration(built, profile_for(built).model_copy(update={"split_rows": (RowSplit(block_id=t.id, cells=cells),)}), {t.id: turn})
    assert srd.table_rows(cal, cal.by_id[t.id]) == (("Name", "Cost"), ("Quell", "25"), ("Brindle", "40"), ("Hask", "55"))
