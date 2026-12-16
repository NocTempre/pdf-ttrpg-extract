"""The SRD composition and its two checks: every flow block printed or left out with a reason."""

from __future__ import annotations

import pytest
from synth import PAGE_H, BookBuilder, profile_for

from ttrpg_extract import srd
from ttrpg_extract.calibration import Calibration, CoherenceError
from ttrpg_extract.models import BBox, BlockOverride

PROSE = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others."
RUNNING = "Sold to a synthetic reader, order no"
PAGES = (
    "Vaulting lets a roller hop over a low gribble wall.",
    "A walker may tumble past one snibbet in each round.",
    "The brindle leap carries a roller across a narrow ditch.",
    "Quorling is the trade of the folk of the salt marsh.",
)


def cal_for(b: BookBuilder, *overrides: BlockOverride) -> Calibration:
    book = b.build()
    return Calibration(book, profile_for(book, overrides=tuple(overrides)))


def by_block(comp: srd.Composition) -> dict[str, srd.Node]:
    return {n.block_id: n for n in comp.nodes}


def test_every_flow_block_is_printed_or_left_out_with_a_reason():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    body = b.text(PROSE)
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    blank = b.text("   ")
    b.footer("Glimmer Press 12")  # furniture: not in the flow, so not counted either way
    item = b.add("Mud hop: over a ditch.", "list_item")
    cal = cal_for(b)
    comp = srd.compose(cal)
    assert comp.flow == len(cal.flow) == len(comp.nodes) + len(comp.left_out)
    assert comp.left_out == {blank.id: srd.NO_TEXT}
    nodes = by_block(comp)
    assert [nodes[x.id].kind for x in (h, body, table, item)] == ["heading", "text", "table", "list_item"]
    assert nodes[h.id].opens and not nodes[body.id].opens
    assert nodes[table.id].rows == (("Roll", "Result"), ("1", "Zorp")) and comp.grid_mismatch == ()
    assert "DOES NOT ADD UP" not in srd.render_composition(comp)


def test_a_block_named_unread_is_left_out_with_that_reason():
    b = BookBuilder()
    b.heading("Wall Hop")
    body = b.text(PROSE)
    back = b.text("Wall hop, 12. Zorp, 14.")
    comp = srd.compose(cal_for(b), {back.id: "index"})
    assert comp.left_out == {back.id: "index"} and body.id in by_block(comp)
    assert "1 index" in srd.render_composition(comp)


def _running(b: BookBuilder, line: str) -> None:
    """Four pages, each with a sentence of its own and `line` as furniture at one height, numbered."""
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    for n, sentence in enumerate(PAGES):
        if n:
            b.page_turn()
        b.text(sentence)
        b.add(f"{line} {n}", "page_footer", furniture=True, bbox=place)


def test_a_block_that_holds_a_purchasers_line_is_not_printed_even_when_a_person_ruled_on_it():
    from ttrpg_extract import gates

    b = BookBuilder()
    _running(b, RUNNING)
    merged = b.text(f"The last line of the page. {RUNNING} 77")
    ruling = BlockOverride(block_id=merged.id, action="body", reason="read on the page")
    cal = cal_for(b, ruling)
    assert gates.stamp_lines(cal) and gates.stamp_lines_in(cal, f"A page. {RUNNING} 3") == 1
    comp = srd.compose(cal)
    assert comp.left_out == {merged.id: gates.STAMP_LINE}
    assert all("synthetic" not in n.text for n in comp.nodes)
    assert gates.stamp_lines_in(cal, " ".join(n.text for n in comp.nodes)) == 0


def test_prose_that_names_the_book_as_its_running_head_does_is_printed_once_a_person_ruled_on_it():
    from ttrpg_extract import gates

    HEAD = "The Gribble Vaulters Handbook"
    b = BookBuilder()
    _running(b, HEAD)
    naming = b.text(f"{HEAD} is for rollers who have vaulted a wall before and want to vault a higher one.")
    cal = cal_for(b)
    assert gates.stamp_lines(cal) == frozenset() and gates.stamp_lines_in(cal, HEAD) is None  # no purchaser's line to look for
    # Not ruled on: the tool cannot tell it from a running line joined to prose, and leaves it out, counted.
    assert srd.compose(cal).left_out == {naming.id: gates.REPEATING_LINE}
    # Read and ruled body, as the repeats gate asks: it is prose, and it is printed.
    ruled = cal_for(b, BlockOverride(block_id=naming.id, action="body", reason="read on the page: it names the book"))
    comp = srd.compose(ruled)
    assert comp.left_out == {} and naming.id in by_block(comp)


def test_unreadable_characters_are_printed_as_a_mark_and_counted():
    b = BookBuilder()
    b.heading("Wall Hop")
    holed = b.text("A glimmer hop costs �� zorps and  gribbles.")
    only = b.text("���")
    comp = srd.compose(cal_for(b))
    nodes = by_block(comp)
    assert nodes[holed.id].text == f"A glimmer hop costs {srd.MARK} zorps and {srd.MARK} gribbles." and nodes[holed.id].marks == 2
    assert nodes[only.id].text == srd.MARK  # a block that is all gap is still printed, as a gap
    assert comp.marks == 3 and comp.left_out == {}
    assert "3 run(s) in 2 block(s)" in srd.render_composition(comp)


def test_the_words_are_printed_as_the_book_has_them_and_escaped():
    b = BookBuilder()
    quoted = b.text("A roller says “vault” if 1–6 < 7 & the wall is low.")
    table = b.table([["Roll", "a < b"], ["1", "Zorp & Blim"]])
    comp = srd.compose(cal_for(b))
    node = by_block(comp)[quoted.id]
    assert node.text == "A roller says “vault” if 1–6 < 7 & the wall is low."  # quotes and dashes are the book's
    assert "1–6 &lt; 7 &amp; the wall" in srd.node_html(node)
    markup = srd.table_html("n1r0", by_block(comp)[table.id].rows)
    assert "<td>a &lt; b</td>" in markup and "<td>Zorp &amp; Blim</td>" in markup


def test_a_table_whose_text_does_not_make_the_grid_the_extraction_counts_is_listed():
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Zorp | Blim"]])  # a cell that holds the joiner reads as two
    comp = srd.compose(cal_for(b))
    assert comp.grid_mismatch == (table.id,)
    assert "1 of 1 read from the text in other rows or columns" in srd.render_composition(comp)
    # The short row is padded, so the table is still a grid.
    assert srd.table_html("n0r0", by_block(comp)[table.id].rows).count("<td>") == 6


def test_a_heading_begins_a_piece_and_a_table_is_a_piece_of_its_own():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(PROSE)
    b.text(PROSE)
    b.text(PROSE)
    b.heading("Moat Vault")
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.text(PROSE)
    cal = cal_for(b)
    comp = srd.compose(cal)
    units = srd.units(comp, {1: 12}, per=2)
    assert [(u.kind, len(u.node_ids), u.opens, u.bare) for u in units] == [
        ("text", 2, True, False),  # the heading and one paragraph: cut at two nodes
        ("text", 2, False, False),
        ("text", 1, True, True),  # a heading with a table right under it
        ("table", 1, False, False),
        ("text", 1, False, False),
    ]
    assert [i for u in units for i in u.node_ids] == [n.id for n in comp.nodes]  # every node in one piece, in order
    assert 'class="src">p. 12<' in units[0].html and units[3].rows == by_block(comp)[table.id].rows


def test_a_table_ruled_to_open_with_a_name_opens_a_section():
    b = BookBuilder()
    b.text(PROSE)
    named = b.table([["Mud Hop", "Reach: 9 paces"]])
    comp = srd.compose(cal_for(b, BlockOverride(block_id=named.id, action="name_table", reason="read on the page")))
    assert by_block(comp)[named.id].opens and by_block(comp)[named.id].kind == "table"


def _comp() -> srd.Composition:
    nodes = (
        srd.Node("n0", "#/texts/0", 1, "heading", text="Wall Hop", opens=True),
        srd.Node("n1", "#/texts/1", 1, "text", text="A glimmer hop costs nine zorps."),
        srd.Node("n2", "#/tables/2", 1, "table", rows=(("Roll", "Result"), ("1", "Zorp"), ("2", "Blim"))),
    )
    return srd.Composition("synth", 3, nodes, {})


def _pos(element: str, page: int = 1, box=(60.0, 60.0, 500.0, 80.0), opened: bool = True) -> srd.Position:
    return srd.Position(element, page, *box, opened)


FRAME = (54.0, 54.0, 558.0, 738.0)


def test_placement_passes_a_layout_that_put_each_node_once_inside_the_frame():
    layout = srd.Layout(1, FRAME, (_pos("n0"), _pos("n1"), _pos("n1", opened=False), _pos("n2r0"), _pos("n2r2", page=2)), {"n2": ((0, 2), (2, 1))})
    got = srd.placement(_comp(), layout)
    assert (got.nodes, got.placed_once, got.not_placed, got.placed_twice, got.rows_wrong, got.outside) == (3, 3, (), (), (), {})
    assert got.cut_tables == 1


def test_placement_names_a_node_that_was_lost_doubled_or_cut_short():
    layout = srd.Layout(1, FRAME, (_pos("n0"), _pos("n0", page=2), _pos("n2r0")), {"n2": ((0, 2),)})
    got = srd.placement(_comp(), layout)
    assert got.not_placed == ("n1",) and got.placed_twice == ("n0",) and got.rows_wrong == ("n2",)
    assert got.placed_once == 1  # the table's one piece was placed once; its missing row is the other finding


def test_placement_names_an_element_past_any_side_of_its_page_frame():
    turned = (54.0, 54.0, 738.0, 558.0)
    layout = srd.Layout(
        2,
        FRAME,
        (_pos("n0"), _pos("n1", box=(60.0, 700.0, 500.0, 760.0)), _pos("n2r0", page=2, box=(60.0, 60.0, 700.0, 80.0))),
        {"n2": ((0, 3),)},
    )
    got = srd.placement(_comp(), layout)
    assert got.outside == {"foot": 1, "right": 1} and got.outside_ids == ("n1", "n2r0")
    # The same table on a page turned on its side is inside that page's frame.
    wide = srd.Layout(2, FRAME, layout.positions, layout.chunks, frames={2: turned})
    assert srd.placement(_comp(), wide).outside == {"foot": 1} and wide.wider_pages == ()
    assert srd.Layout(2, FRAME, (), {}, frames={2: (54.0, 54.0, 946.0, 558.0)}).wider_pages == (2,)


def test_placement_names_an_element_past_its_column_though_it_is_inside_the_frame():
    left, right = (54.0, 54.0, 299.0, 738.0), (313.0, 54.0, 558.0, 738.0)

    def at(element, box, within, opened=True):
        return srd.Position(element, 1, *box, opened, within)

    good = srd.Layout(1, FRAME, (at("n0", (54.0, 60.0, 299.0, 80.0), left), at("n1", (54.0, 84.0, 299.0, 120.0), left), at("n2r0", (313.0, 60.0, 500.0, 120.0), right)), {"n2": ((0, 3),)}, columns=2)
    got = srd.placement(_comp(), good)
    assert (got.outside, got.off_column, got.off_column_ids, got.overlaps, got.overlap_ids) == ({}, {}, (), 0, ())
    # The paragraph runs 100 points past its column, over the table in the next: inside the frame, and named twice over.
    bad = srd.Layout(1, FRAME, (good.positions[0], at("n1", (54.0, 84.0, 399.0, 120.0), left), at("n1", (54.0, 84.0, 399.0, 120.0), left, opened=False), good.positions[2]), good.chunks, columns=2)
    got = srd.placement(_comp(), bad)
    assert got.outside == {} and got.off_column == {"right": 2} and got.off_column_ids == ("n1",)
    assert got.overlaps == 2 and got.overlap_ids == ("n2r0", "n1")  # its two reports against the table; never an element against itself
    # A piece reported above where it was asked to begin stands over the piece before it.
    high = srd.Layout(1, FRAME, (good.positions[0], at("n1", (54.0, 70.0, 299.0, 120.0), (54.0, 84.0, 299.0, 738.0))), {}, columns=2)
    got = srd.placement(_comp(), high)
    assert got.off_column == {"top": 1} and got.overlaps == 1
    # Edges that touch are not over each other, and a layout that did not say where it asked is not held to it.
    plain = srd.Layout(1, FRAME, (_pos("n0", box=(60.0, 60.0, 500.0, 80.0)), _pos("n1", box=(60.0, 80.5, 500.0, 99.0))), {})
    assert (srd.placement(_comp(), plain).overlaps, srd.placement(_comp(), plain).off_column) == (0, {})


def test_astray_counts_the_words_of_the_file_that_stand_in_no_rectangle_drawn_in():
    filled = {1: ((54.0, 54.0, 299.0, 400.0), (313.0, 54.0, 558.0, 300.0)), 2: ((54.0, 54.0, 558.0, 200.0),)}
    layout = srd.Layout(2, FRAME, (), {}, columns=2, filled=filled)
    words = (
        (
            (54.0, 60.0, 90.0, 70.0),  # in the first column
            (313.0, 290.0, 400.0, 302.0),  # in the second, its box a little past the last line
            (280.0, 100.0, 330.0, 110.0),  # out of the first column, across the room between, into the second
            (290.0, 200.0, 310.0, 210.0),  # out of the first column into the room between
            (313.0, 350.0, 400.0, 360.0),  # under everything drawn in the second
        ),
        ((54.0, 60.0, 558.0, 70.0), (54.0, 60.0, 600.0, 70.0)),
        ((54.0, 60.0, 90.0, 70.0),),  # a page nothing was drawn on
    )
    assert srd.astray(layout, words) == (8, 5, (1, 2, 3))
    assert srd.astray(layout, ((), ())) == (0, 0, ())
    comp = _comp()
    assert srd.read_back(comp, layout, ("", "")).words is None  # no boxes given: not read, and said so
    got = srd.read_back(comp, layout, ("", ""), words[:2])
    assert (got.words, got.words_astray, got.astray_pages) == (7, 4, (1, 2))
    text = srd.render_checks(comp, layout, srd.placement(comp, layout), got, None)
    assert "4 of 7 word(s) of the file inside no rectangle" in text and "2 to an upright page" in text
    assert "was not read" in srd.render_checks(comp, layout, srd.placement(comp, layout), srd.read_back(comp, layout, ("", "")), None)


def test_read_back_finds_words_through_ligatures_and_line_breaks_and_names_what_is_missing():
    comp = _comp()
    layout = srd.Layout(2, FRAME, (_pos("n0"), _pos("n1"), _pos("n2r0", page=2)), {"n2": ((0, 3),)})
    texts = ("Wall Hop p. 12\nA glimmer hop costs\nnine zorps.\n", "Roll\nResult\n1\nZorp\n")
    got = srd.read_back(comp, layout, texts)
    assert (got.text_nodes, got.text_found, got.text_missing) == (2, 2, ())
    # The row of 2 and Blim is not on the table's page. The 2 of "p. 12" on another page does not stand in for it.
    assert (got.cells, got.cells_found, got.tables_missing_a_cell) == (6, 4, ("n2",))
    one = srd.Composition("synth", 1, (srd.Node("n0", "#/texts/0", 1, "text", text="The first fine ruffian"),), {})
    here = srd.Layout(1, FRAME, (_pos("n0"),), {})
    assert srd.read_back(one, here, ("The ﬁrst ﬁne ruﬃan",)).text_found == 1
    assert srd.read_back(one, here, ("The first fine",)).text_missing == ("n0",)
    assert srd.read_back(one, here, ("Nothing here.", "", "", "The first fine ruffian")).text_missing == ("n0",)  # far from where it was put
    assert srd.read_back(one, srd.Layout(1, FRAME, (), {}), ("The first fine ruffian",)).text_missing == ("n0",)  # never placed


def test_read_back_reads_a_node_that_runs_over_a_page_and_cells_in_their_order():
    one = srd.Composition("synth", 1, (srd.Node("n0", "#/texts/0", 1, "text", text="A glimmer hop costs nine zorps."),), {})
    over = srd.Layout(2, FRAME, (_pos("n0"), _pos("n0", page=2, opened=False)), {})
    assert srd.read_back(one, over, ("A glimmer hop", "costs nine zorps.")).text_found == 1
    # The engine reports a paragraph that runs over only where it begins: the page after is read too, and counted.
    begun = srd.Layout(3, FRAME, (_pos("n0"),), {})
    got = srd.read_back(one, begun, ("A glimmer hop", "costs nine zorps.", ""))
    assert (got.text_found, got.ran_over) == (1, 1)
    assert srd.read_back(one, begun, ("A glimmer hop costs nine zorps.", "", "")).ran_over == 0
    assert srd.read_back(one, begun, ("A glimmer", "", "", "hop costs nine zorps.")).text_missing == ("n0",)  # not three pages on
    table = srd.Composition("synth", 1, (srd.Node("n0", "#/tables/0", 1, "table", rows=(("1", "Zorp"), ("2", "Blim"), ("3", "Quorl"))),), {})
    cut = srd.Layout(2, FRAME, (_pos("n0r0"), _pos("n0r2", page=2)), {"n0": ((0, 2), (2, 1))})
    assert srd.read_back(table, cut, ("1\nZorp\n2\nBlim\n", "3\nQuorl\n")).cells_found == 6
    assert srd.read_back(table, cut, ("Blim\n2\nZorp\n1\n", "3\nQuorl\n")).cells_found == 3  # out of order: after the 1, nothing of the first piece follows
    # A row no piece holds is counted and not found.
    lost = srd.Layout(1, FRAME, (_pos("n0r0"),), {"n0": ((0, 2),)})
    got = srd.read_back(table, lost, ("1\nZorp\n2\nBlim\n",))
    assert (got.cells, got.cells_found, got.tables_missing_a_cell) == (6, 4, ("n0",))


def test_read_back_counts_the_marks_that_came_back():
    comp = srd.Composition("synth", 1, (srd.Node("n0", "#/texts/0", 1, "text", text=f"It costs {srd.MARK} zorps.", marks=1),), {})
    here = srd.Layout(1, FRAME, (_pos("n0"),), {})
    assert (srd.read_back(comp, here, (f"It costs {srd.MARK} zorps.",)).marks_found, comp.marks) == (1, 1)
    assert srd.read_back(comp, here, ("It costs zorps.",)).marks_found == 0



def test_the_reports_are_structural_and_hold_no_word_of_the_book():
    comp = _comp()
    layout = srd.Layout(1, FRAME, (_pos("n0"), _pos("n2r0")), {"n2": ((0, 3),)}, failures=(("n1", "nothing of the piece fits a whole page"),))
    placed = srd.placement(comp, layout)
    back = srd.read_back(comp, layout, ("Wall Hop",))
    text = srd.render_composition(comp) + srd.render_checks(comp, layout, placed, back, 0)
    assert "#/texts/1" in text and "1 not placed" in text and "0 of the book's purchaser's lines" in text
    for word in ("Wall", "glimmer", "Zorp", "Blim"):
        assert word not in text
    assert "nothing was looked for, which is not a pass" in srd.render_checks(comp, layout, placed, back, None)


# --------------------------------------------------------------------------
# Paragraphs and words the extraction broke
# --------------------------------------------------------------------------

BROKEN = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the"


def test_a_block_goes_on_with_the_sentence_before_by_how_the_two_end_and_begin():
    assert srd.runs_on("He may hop over the", "wall at once.", False)
    assert not srd.runs_on("He may hop over it.", "wall at once.", False)  # the first ends
    assert not srd.runs_on("Hop to", "the wall.", False)  # two words are a label or a cell, not a paragraph
    assert not srd.runs_on("He holds one snibbet; or", "two snibbets in a mud hop", False)  # an item of a list ends so
    assert srd.runs_on("The judge will make a", "Zorbil throw for the roller.", False)
    assert not srd.runs_on("The judge will then roll", "Zorbil throws are made in the open.", False)  # a capital, and nothing holds the first open
    assert not srd.runs_on("Brindle, Quorl, Snibbet,", "Notes: each of these is a trade.", False)  # a label opens an entry of its own
    assert srd.runs_on("The roller gains a", "+4 to the hop.", False)
    assert not srd.runs_on("Each hop costs the roller", "12 paces of the move.", False)
    assert srd.runs_on("Each hop costs the roller", "12 paces of the move.", True)
    assert not srd.runs_on("the sum of the roll and", "7", True)  # one figure is a cell of a table read as lines
    # A figure and a colon open an entry of a list, and so does a sign that only Unicode calls lower case.
    assert not srd.runs_on("Each hop costs the roller", "4: a mud hop of 12 paces.", True)
    assert not srd.runs_on("Each hop costs the roller", "6 th level: two mud hops.", True)
    assert not srd.runs_on("He may hop over the", "ª only on a mud wall.", False) and not srd.runs_on("He may hop over the", "ψ a gribble.", False)
    assert not srd.runs_on("lands on the far side of the", "* Only on a mud wall.", True) and not srd.runs_on("lands on the far side of the", f"{srd.MARK} Hop", True)


def test_a_paragraph_broken_at_a_column_end_or_by_a_table_is_printed_as_one():
    b = BookBuilder()
    b.heading("Wall Hop")
    first = b.text(BROKEN)
    b.column_turn()
    second = b.text("others to come over, each in turn and none before the one who leads the file. Each hop costs the roller")
    floated = b.table([["Roll", "Result"], ["1", "Zorp"]])
    third = b.text("12 paces of the move, and no more.")
    after = b.text("Quorling is a trade.")
    cal = cal_for(b)
    comp = srd.compose(cal)
    made = srd.mend(cal, comp)
    nodes = by_block(made.comp)
    assert made.joined == ((first.id, second.id), (second.id, third.id)) and made.half_cut == () and made.unfinished == ()
    assert nodes[first.id].text == f"{BROKEN} others to come over, each in turn and none before the one who leads the file. Each hop costs the roller 12 paces of the move, and no more."
    assert nodes[first.id].joined == (second.id, third.id) and second.id not in nodes and third.id not in nodes
    # What stood between follows the paragraph, and nothing else moves or changes.
    assert [n.block_id for n in made.comp.nodes][1:] == [first.id, floated.id, after.id]
    assert made.comp.flow == comp.flow and made.comp.left_out == comp.left_out and len(comp.nodes) == len(made.comp.nodes) + 2
    assert "2 paragraph(s) the extraction broke in two are printed as one" in srd.render_mended(made)


def test_a_join_the_profile_rules_out_is_not_made_and_the_paragraph_is_counted_as_unfinished():
    b = BookBuilder()
    first = b.text(BROKEN)
    second = b.text("others to come over.")
    book = b.build()
    cal = Calibration(book, profile_for(book, apart_ids=(second.id,)))
    made = srd.mend(cal, srd.compose(cal))
    assert made.joined == () and made.unfinished == (first.id,) and len(made.comp.nodes) == 2


def test_a_pair_the_profile_names_is_joined_over_what_stands_between_and_a_wrong_pair_is_refused():
    b = BookBuilder()
    first = b.text("Each hop costs the roller a part of the move. A roller who leads the file may then call the")
    between = b.text("Quorling is a trade.")
    floated = b.table([["Roll", "Result"], ["1", "Zorp"]])
    second = b.text("Others to come over, each in turn.")
    book = b.build()
    plain = Calibration(book, profile_for(book))
    assert srd.mend(plain, srd.compose(plain)).joined == ((first.id, between.id),)  # the rule takes the block that follows, which is wrong here
    cal = Calibration(book, profile_for(book, join_ids=((first.id, second.id),)))
    made = srd.mend(cal, srd.compose(cal))
    nodes = by_block(made.comp)
    assert made.joined == ((first.id, second.id),) and made.unfinished == ()
    assert nodes[first.id].text.endswith("may then call the Others to come over, each in turn.") and second.id not in nodes
    assert [n.block_id for n in made.comp.nodes] == [first.id, between.id, floated.id]
    # One half cut: named and not joined, as with a pair the rule finds.
    cut = srd.Cut(sentences={second.id: {1: "read as lore"}})
    assert srd.mend(cal, srd.compose(cal, None, cut)).half_cut == ((first.id, second.id),)  # the second block is gone with its one sentence
    cut = srd.Cut(sentences={first.id: {2: "read as lore"}})
    assert srd.mend(cal, srd.compose(cal, None, cut)).half_cut == ((first.id, second.id),)
    for wrong in (((first.id, "#/texts/999"),), ((first.id, first.id),), ((first.id, second.id), (first.id, between.id))):
        with pytest.raises(CoherenceError):
            Calibration(book, profile_for(book, join_ids=wrong))


def test_a_figure_is_joined_to_a_raised_ending_set_apart_from_it_only_where_the_ending_is_its_own():
    b = BookBuilder()
    b.text("A roller of 4 th level hops twice, one of 7 th level three times, and one of 12 th level at will.")
    b.text("Hops are made at 4 th and 5 th and 6 th and 7 th rank.")
    text = b.text("At 2 nd, 3 rd, 4 th, 11 th and 22 nd level the roller hops. A snibbet weighs 1 st and a roller of 1 st level or 21 st-level carries 1 st each. Rolls of 3 th or 1/2 th are no figures.")
    table = b.table([["Level", "Hop"], ["9 th", "12 th hop"]])
    cal = cal_for(b)
    made = srd.mend(cal, srd.compose(cal))
    nodes = by_block(made.comp)
    assert nodes[text.id].text == "At 2nd, 3rd, 4th, 11th and 22nd level the roller hops. A snibbet weighs 1 st and a roller of 1st level or 21st-level carries 1 st each. Rolls of 3 th or 1/2 th are no figures."
    assert nodes[table.id].rows[1] == ("9th", "12th hop")
    # "st" is also a unit of weight: joined only before a word the book counts by rank three times or more
    # (here "level"), and never on the word of a joining word, though "and" follows a rank three times here.
    # "3 th" is no ending of 3. Both are left and counted; "1/2 th" is not looked at.
    assert srd._counted_things(cal) == frozenset({"level"})
    assert (made.ordinals_joined, made.ordinals_left) == (16, 3)
    assert "16 figure(s) joined to a raised ending" in srd.render_mended(made)


def test_a_pair_with_one_half_cut_is_not_joined_and_is_named():
    b = BookBuilder()
    first = b.text(BROKEN)
    second = b.text("others to come over. A walker may not.")
    cal = cal_for(b)
    cut = srd.Cut(sentences={second.id: {1: "read as lore"}})
    made = srd.mend(cal, srd.compose(cal, None, cut))
    nodes = by_block(made.comp)
    assert made.joined == () and made.half_cut == ((first.id, second.id),)
    assert nodes[first.id].text == BROKEN and nodes[second.id].text == "A walker may not."
    assert "1 pair(s) the rule would join where a cut took" in srd.render_mended(made) and first.id in srd.render_mended(made)
    # Both halves cut: nothing is half printed, and nothing is named.
    both = srd.Cut(blocks={first.id: "read as lore"}, sentences={second.id: {1: "read as lore"}})
    assert srd.mend(cal, srd.compose(cal, None, both)).half_cut == ()


def test_a_word_broken_at_a_line_end_is_made_whole_only_as_the_book_prints_it_elsewhere():
    b = BookBuilder()
    b.text("A snibbet stands by each gribble-wall. The gribble-wall is low.")
    broken = b.text("Hop the snib- bet, then the gribble- wall, with a one- or two-footed leap past the zorb- quil.")
    table = b.table([["Roll", "Result"], ["1", "snib- bet"]])
    cal = cal_for(b)
    made = srd.mend(cal, srd.compose(cal))
    nodes = by_block(made.comp)
    assert nodes[broken.id].text == "Hop the snibbet, then the gribble-wall, with a one- or two-footed leap past the zorb- quil."
    assert nodes[table.id].rows == (("Roll", "Result"), ("1", "snibbet"))
    assert (made.words_joined, made.words_left) == (3, 1)  # the suspended hyphen is the book's own and is not counted


ZORB, BLIM, LOZ, DOT = "", "", "", "�"  # characters an extraction cannot read
NAMES = {"U+E001": "zorb"}
INKS = {"#AA0000": "glim", "#000000": "drab"}


def test_a_symbol_the_profile_names_is_printed_by_its_name_with_the_word_for_its_ink():
    b = BookBuilder()
    hit = b.text(f"A hop deals 2 {ZORB} harm and 1 {ZORB} harm, or 3 {BLIM} harm.")
    book = b.build()
    plain = Calibration(book, profile_for(book, glyph_names=NAMES))
    node = by_block(srd.compose(plain))[hit.id]
    assert node.text == f"A hop deals 2 [zorb] harm and 1 [zorb] harm, or 3 {srd.MARK} harm."
    assert (node.symbols, node.inkless, node.marks) == (2, 0, 1)  # the profile names no ink, so none is missing
    inked = Calibration(book, profile_for(book, glyph_names=NAMES, ink_names=INKS))
    comp = srd.compose(inked, inks={hit.id: ("#AA0000", "#000000")})
    assert by_block(comp)[hit.id].text == f"A hop deals 2 [glim zorb] harm and 1 [drab zorb] harm, or 3 {srd.MARK} harm."
    assert (comp.symbols, comp.inkless, comp.marks) == (2, 0, 1)
    # An ink that was not read, or that the profile has no word for, is not guessed: the name stands alone and is counted.
    comp = srd.compose(inked, inks={hit.id: ("#AA0000", None)})
    assert by_block(comp)[hit.id].text == f"A hop deals 2 [glim zorb] harm and 1 [zorb] harm, or 3 {srd.MARK} harm."
    assert (comp.symbols, comp.inkless) == (2, 1)
    assert srd.compose(inked).inkless == 2 and srd.compose(inked, inks={hit.id: ("#123456", "#123456")}).inkless == 2
    assert "2 run(s) printed by the name the profile gives the symbol, 1 of them with no word for the ink" in srd.render_composition(comp)


def test_a_cut_sentence_takes_its_symbols_with_it_and_the_names_keep_their_places():
    b = BookBuilder()
    two = b.text(f"A hop deals 2 {ZORB} harm. A vault deals 4 {ZORB} harm.")
    book = b.build()
    cal = Calibration(book, profile_for(book, glyph_names=NAMES, ink_names=INKS))
    comp = srd.compose(cal, None, srd.Cut(sentences={two.id: {1: "read as lore"}}), {two.id: ("#AA0000", "#000000")})
    node = by_block(comp)[two.id]
    assert node.text == "A vault deals 4 [drab zorb] harm." and (node.symbols, node.inkless, node.marks) == (1, 0, 0)


def test_a_named_symbol_that_opens_a_table_cell_is_printed_and_a_nameless_one_is_still_a_bullet():
    b = BookBuilder()
    table = b.table([["Hop", "Harm"], ["Mud hop", f"{ZORB} 1d6"], ["Wall hop", f"{BLIM} 1d4"]])
    book = b.build()
    node = by_block(srd.compose(Calibration(book, profile_for(book, glyph_names=NAMES))))[table.id]
    assert node.rows == (("Hop", "Harm"), ("Mud hop", "[zorb] 1d6"), ("Wall hop", "1d4")) and (node.symbols, node.marks) == (1, 0)
    # With no name for it, the first one is taken for a bullet too, as before.
    assert by_block(srd.compose(Calibration(book, profile_for(book))))[table.id].rows[1] == ("Mud hop", "1d6")


def test_a_bullet_is_printed_as_its_sign_and_a_row_of_leader_dots_is_left_out_where_the_profile_says_so():
    b = BookBuilder()
    line = b.text(f"Hop cost: {DOT * 6} 3 zorps {LOZ} Vault cost: {DOT * 3} 5 zorps")
    table = b.table([["Hop", "Cost"], [f"Mud hop {DOT * 5}", "3"]])
    book = b.build()
    comp = srd.compose(Calibration(book, profile_for(book, glyph_signs={"U+E003": "*"}, leader_run=5)))
    node = by_block(comp)[line.id]
    assert node.text == f"Hop cost: 3 zorps * Vault cost: {srd.MARK} 5 zorps"  # the short run is not taken for a row of dots
    assert (node.signs, node.leaders, node.marks, node.symbols) == (1, 1, 1, 0)
    assert by_block(comp)[table.id].rows[1] == ("Mud hop", "3") and comp.leaders == 2
    assert "1 printed as a sign; 2 row(s) of leader dots left out" in srd.render_composition(comp)
    untouched = by_block(srd.compose(Calibration(book, profile_for(book))))[line.id]
    assert untouched.marks == 3 and untouched.text.count(srd.MARK) == 3


def test_a_mended_paragraph_keeps_its_symbols_and_their_counts():
    b = BookBuilder()
    first = b.text(f"Each hop deals 2 {ZORB} harm to the roller, and a roller who leads the file may then call the")
    second = b.text(f"others to come over, each taking 1 {ZORB} harm in turn.")
    book = b.build()
    cal = Calibration(book, profile_for(book, glyph_names=NAMES))
    made = srd.mend(cal, srd.compose(cal))
    node = by_block(made.comp)[first.id]
    assert made.joined == ((first.id, second.id),) and node.symbols == 2 and node.text.count("[zorb]") == 2 and node.marks == 0


UPRIGHT = (("Vorl", "Tumbles"), ("Grey", "6"), ("Tarrow", "4"))


def test_a_table_printed_turned_is_read_upright():
    # Docling reads the page as it stands: a table turned to read down the page comes as its columns, last row first.
    down = (("Tarrow", "Grey", "Vorl"), ("4", "6", "Tumbles"))
    up = (("Tumbles", "6", "4"), ("Vorl", "Grey", "Tarrow"))
    assert srd.upright(down, 270) == srd.upright(up, 90) == srd.upright(tuple(r[::-1] for r in UPRIGHT[::-1]), 180) == UPRIGHT
    assert srd.upright((("a", "b"), ("c",)), 0) == (("a", "b"), ("c", "")) and srd.upright((("", ""), ("x", "")), 270) == (("", "x"),)
    b = BookBuilder()
    table = b.table([list(r) for r in down])
    built = b.build()
    cal = Calibration(built, profile_for(built), {table.id: 270})
    comp = srd.compose(cal)
    assert by_block(comp)[table.id].rows == UPRIGHT and not comp.grid_mismatch, "the shape is the extraction's before it is turned"
    # A column to cut is found in the grid as the extraction reads it, so it is cut before the table is turned.
    cut = srd.Cut(blocks={}, sentences={}, asked=frozenset(), columns={table.id: (2, 3)})
    assert by_block(srd.compose(cal, {}, cut))[table.id].rows == UPRIGHT[1:]


def test_a_kept_run_is_set_unbroken_and_the_offsets_after_it_move_with_it():
    from ttrpg_extract import srd as srd_mod

    node = srd_mod.Node("n1", "b1", 1, "text", text="D 1d6 (cut/pierce) then more", emphasis=((0, 1, "Bold"), (19, 23, "Bold")), keep=((6, 18),))
    text, emphasis, _breaks = srd_mod._unbroken(node)
    assert text == "D 1d6 (cut/\u2060pierce) then more"
    assert "(cut/⁠pierce)" in text and " " not in text[6:19]
    assert text[emphasis[1][0]:emphasis[1][1]] == "then" and text[emphasis[0][0]:emphasis[0][1]] == "D"
