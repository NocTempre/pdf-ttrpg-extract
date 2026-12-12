"""The SRD drawn as a PDF: every node once, inside its page frame, and found again in the file."""

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")

from ttrpg_extract import srd, srdpdf  # noqa: E402

LINE = "A glimmer hop carries the hero to any wall the hero can see from where the hero stands. "


def composition(items: int, *, tall_at: int = -1, wide_at: int = -1) -> srd.Composition:
    """`items` sections of a heading and a paragraph of one to four lines,
    a small table under every fifth, and a tall or a wide table where asked.
    Every piece carries a token of its own, so the file can be searched for
    each one."""
    nodes: list[srd.Node] = []

    def add(kind, **fields) -> None:
        n = len(nodes)
        nodes.append(srd.Node(f"n{n}", f"#/texts/{n}", 1 + n // 40, kind, **fields))

    for i in range(items):
        add("heading", text=f"Glimmer Hop {i}x", opens=True)
        add("text", text=LINE * (1 + i % 4) + f"zend{i}z")
        if i % 5 == 0:
            add("table", rows=(("Roll", "Result"), ("1", "Zorp"), ("2", f"Blim, a cell long enough to wrap inside its column when the page is narrow, quorl{i}q")))
        if i == tall_at:
            add("table", rows=tuple((str(r), f"Zorp {r}", f"tall{r}e") for r in range(120)))
        if i == wide_at:
            add("table", rows=tuple(tuple(f"wide{r}x{c}e gribble" for c in range(15)) for r in range(6)))
    return srd.Composition("synth", len(nodes), tuple(nodes), {})


def drawn(comp: srd.Composition, tmp_path, per: int, columns: int = 1):
    out = tmp_path / "srd" / "synth.pdf"
    layout = srdpdf.lay_out(srd.units(comp, per=per), out, title="synthetic", foot="synth", columns=columns)
    texts = srdpdf.page_texts(out)
    return layout, srd.placement(comp, layout), srd.read_back(comp, layout, texts, srdpdf.page_words(out)), "".join(texts)


def clean(layout, placed, back) -> bool:
    """Nothing lost, nothing twice, nothing outside its page or its column, nothing over anything else."""
    return (
        layout.failures == ()
        and (placed.placed_once, placed.not_placed, placed.placed_twice, placed.rows_wrong) == (placed.nodes, (), (), ())
        and (placed.outside, placed.off_column, placed.overlaps) == ({}, {}, 0)
        and (back.text_found, back.cells_found, back.words_astray) == (back.text_nodes, back.cells, 0)
        and back.words > 0
    )


MIDDLE = 306.0  # of an upright page, where the room between two columns is


@pytest.mark.parametrize("per", [1, 3, 12, 50])
def test_every_node_is_drawn_once_inside_the_frame_whatever_the_size_of_a_piece(tmp_path, per):
    comp = composition(120)
    layout, placed, back, text = drawn(comp, tmp_path, per)
    assert layout.failures == () and layout.pages > 10
    assert (placed.placed_once, placed.not_placed, placed.placed_twice, placed.rows_wrong, placed.outside) == (len(comp.nodes), (), (), (), {})
    assert (back.text_found, back.cells_found) == (back.text_nodes, back.cells)
    # Searched for in the file itself, not in what the engine reported: each token once.
    assert [text.count(f"Glimmer Hop {i}x") for i in range(120)] == [1] * 120
    assert [text.count(f"zend{i}z") for i in range(120)] == [1] * 120
    assert [text.count(f"quorl{i}q") for i in range(0, 120, 5)] == [1] * 24


def test_a_table_taller_than_what_is_left_of_the_page_is_cut_between_rows_and_loses_none(tmp_path):
    comp = composition(8, tall_at=3)  # begun in the middle of a page
    layout, placed, back, text = drawn(comp, tmp_path, 12)
    tall = next(n for n in comp.nodes if len(n.rows) == 120)
    pieces = layout.chunks[tall.id]
    assert len(pieces) > 1 and sum(rows for _, rows in pieces) == 120 and placed.rows_wrong == () and placed.cut_tables == 1
    assert [text.count(f"tall{r}e") for r in range(120)] == [1] * 120
    assert placed.outside == {} and layout.failures == ()


def test_a_table_too_wide_for_an_upright_page_goes_on_a_page_turned_on_its_side(tmp_path):
    comp = composition(8, wide_at=2)
    layout, placed, back, text = drawn(comp, tmp_path, 12)
    assert len(layout.frames) == 1 and layout.wider_pages == () and placed.outside == {}
    assert back.cells_found == back.cells
    with pymupdf.open(str(tmp_path / "srd" / "synth.pdf")) as doc:
        sizes = [(round(p.rect.width), round(p.rect.height)) for p in doc]
    assert sizes[next(iter(layout.frames)) - 1] == (792, 612) and sizes.count((612, 792)) == len(sizes) - 1
    assert "Glimmer Hop 7x" in text  # the pages after it are upright again and hold the rest


def test_a_table_too_wide_for_a_page_on_its_side_gets_a_page_as_wide_as_it_needs_and_loses_no_cell(tmp_path):
    nodes = (
        srd.Node("n0", "#/texts/0", 1, "heading", text="Wall Hop", opens=True),
        srd.Node("n1", "#/tables/1", 1, "table", rows=tuple(tuple(f"unbreakable{r}x{c}end" for c in range(27)) for r in range(9))),
        srd.Node("n2", "#/texts/2", 1, "text", text=LINE + "zend0z"),
    )
    comp = srd.Composition("synth", 3, nodes, {})
    layout, placed, back, text = drawn(comp, tmp_path, 12)
    assert len(layout.wider_pages) == 1 and placed.outside == {} and layout.failures == ()
    assert (back.cells_found, back.cells) == (243, 243)
    assert [text.count(f"unbreakable{r}x{c}end") for r in range(9) for c in range(27)] == [1] * 243
    with pymupdf.open(str(tmp_path / "srd" / "synth.pdf")) as doc:
        sizes = [(round(p.rect.width), round(p.rect.height)) for p in doc]
    assert sizes[0] == (612, 792) and sizes[-1] == (612, 792)  # upright before the table and after it
    assert sizes[layout.wider_pages[0] - 1][0] > 792 and sizes[layout.wider_pages[0] - 1][1] == 612


def test_markup_in_the_words_is_printed_as_words_and_a_mark_comes_back(tmp_path):
    nodes = (
        srd.Node("n0", "#/texts/0", 1, "heading", text="Wall <b>Hop</b> & Vault", opens=True),
        srd.Node("n1", "#/texts/1", 1, "text", text=f"If 1 < 2 & 3 > 2, it costs {srd.MARK} zorps.", marks=1),
        srd.Node("n2", "#/tables/2", 1, "table", rows=(("a < b", "Zorp & Blim"), ("</td>", srd.MARK)), marks=1),
    )
    comp = srd.Composition("synth", 3, nodes, {})
    layout, placed, back, text = drawn(comp, tmp_path, 12)
    assert "Wall <b>Hop</b> & Vault" in text and "</td>" in text
    assert (placed.placed_once, back.text_found, back.cells_found, back.marks_found) == (3, 2, 4, 2)


AT_THE_FOOT = (
    "l3h0l2l1l4t4s0t1s0t4l2l2t2t3l1t1h0t1l4t4t3s0h0t1h0t1l4s0l4s0l1t2t3l4t1t2l3l2t4l1h0t2l1l2s0t2t1t1l3l3s0t4l2l3l4l2t4h0l2t2s0t3l2t1h0t2s0t3h0h0"
    "t1l3t2h0h0l4l3l2l3s0t3l4t3h0t1t1t3l2t2l4t3t4l1l2s0h0l3l2t2t1t4h0t4t3t3t4s0s0t2h0s0l2t4l3t3t1t3t4l2t2l4l2t3l2l1t1l3t2l3t2h0l2h0l4s0h0t4l1t4h0"
)
"""An arrangement found by search (D73): a letter for each node's kind and a digit for its lines of text. Laid
out, one of its paragraphs begins exactly at the foot of a page."""


def test_a_paragraph_that_begins_at_the_foot_of_a_page_is_not_drawn_past_it(tmp_path, monkeypatch):
    kinds = {"t": "text", "l": "list_item", "h": "heading", "s": "section_heading"}
    nodes = []
    for i in range(0, len(AT_THE_FOOT), 2):
        kind, lines, n = kinds[AT_THE_FOOT[i]], int(AT_THE_FOOT[i + 1]), i // 2
        text = LINE * lines + f"zend{n}z" if lines else f"Glimmer Hop {n}x"
        nodes.append(srd.Node(f"n{n}", f"#/texts/{n}", 1, kind, text=text, opens=not lines))
    comp = srd.Composition("synth", len(nodes), tuple(nodes), {})
    out = tmp_path / "srd" / "foot.pdf"
    # The engine left to itself: one placement and no second try. On this text it draws past the foot.
    # If this stops failing in a later engine, the guard in `srdpdf.place_text` has nothing left to do.
    monkeypatch.setattr(srdpdf, "_SHRINKS", 1)
    assert srd.placement(comp, srdpdf.lay_out(srd.units(comp), out)).outside.get("foot")
    monkeypatch.undo()
    layout = srdpdf.lay_out(srd.units(comp), out)
    placed, back = srd.placement(comp, layout), srd.read_back(comp, layout, srdpdf.page_texts(out))
    assert (placed.outside, placed.placed_once, back.text_found, layout.failures) == ({}, len(nodes), len(nodes), ())


@pytest.mark.parametrize("per", [1, 12])
def test_two_columns_hold_every_node_once_in_fewer_pages(tmp_path, per):
    comp = composition(120)
    one, placed_one, back_one, _ = drawn(comp, tmp_path, per)
    assert clean(one, placed_one, back_one)  # the checks added for columns say nothing against a page of one
    layout, placed, back, text = drawn(comp, tmp_path, per, columns=2)
    assert clean(layout, placed, back) and layout.columns == 2 and layout.across == 0
    assert layout.pages < one.pages
    left = sum(1 for p in layout.positions if p.opened and p.x1 < MIDDLE)
    right = sum(1 for p in layout.positions if p.opened and p.x0 > MIDDLE)
    assert left > 100 and right > 100 and left + right == sum(1 for p in layout.positions if p.opened)
    assert [text.count(f"Glimmer Hop {i}x") for i in range(120)] == [1] * 120
    assert [text.count(f"zend{i}z") for i in range(120)] == [1] * 120
    assert [text.count(f"quorl{i}q") for i in range(0, 120, 5)] == [1] * 24


def test_a_tall_table_that_fits_a_column_is_cut_from_one_column_into_the_next(tmp_path):
    comp = composition(8, tall_at=3)
    layout, placed, back, text = drawn(comp, tmp_path, 12, columns=2)
    tall = next(n for n in comp.nodes if len(n.rows) == 120)
    pieces = layout.chunks[tall.id]
    assert clean(layout, placed, back) and len(pieces) > 1 and sum(rows for _, rows in pieces) == 120
    assert [text.count(f"tall{r}e") for r in range(120)] == [1] * 120
    where = [next(p for p in layout.positions if p.element_id == srd.chunk_id(tall.id, start) and p.opened) for start, _ in pieces]
    # Two pieces of it stand side by side on one page: it went on in the next column, and not on the next page.
    assert any(a.page == b.page and a.x1 < MIDDLE < b.x0 for a, b in zip(where, where[1:]))


def test_a_table_too_wide_for_a_column_is_laid_across_the_frame_and_the_columns_begin_again_under_it(tmp_path):
    nodes: list[srd.Node] = []

    def add(kind, **fields) -> None:
        nodes.append(srd.Node(f"n{len(nodes)}", f"#/texts/{len(nodes)}", 1, kind, **fields))

    for i in range(2):
        add("heading", text=f"Glimmer Hop {i}x", opens=True)
        add("text", text=LINE * 3 + f"zend{i}z")
    add("heading", text="Wall Hop 2x", opens=True)  # a bare heading: it goes with its table
    add("table", rows=tuple(tuple(f"middle{r}x{c}end" for c in range(8)) for r in range(5)))  # eight words that do not break
    for i in range(3, 40):
        add("heading", text=f"Glimmer Hop {i}x", opens=True)
        add("text", text=LINE * 3 + f"zend{i}z")
    comp = srd.Composition("synth", len(nodes), tuple(nodes), {})
    layout, placed, back, text = drawn(comp, tmp_path, 12, columns=2)
    assert clean(layout, placed, back) and layout.across == 1 and layout.frames == {}
    opened = {p.element_id: p for p in layout.positions if p.opened}
    head, table = opened["n4"], opened[srd.chunk_id("n5", 0)]
    assert table.x0 < MIDDLE < table.x1 and table.page == 1  # across both columns
    assert head.page == 1 and head.y1 <= table.y0 and head.within[2] == layout.frame[2]  # its heading is across the frame too, above it
    order = [n.id for n in comp.nodes]
    before = [opened[i] for i in order[:4]]
    after = [opened[i] for i in order[6:] if opened[i].page == 1]
    assert all(p.y1 <= head.y0 for p in before)
    assert after and all(p.y0 >= table.y1 for p in after)
    assert any(p.x1 < MIDDLE for p in after) and any(p.x0 > MIDDLE for p in after)  # two columns again under it
    # One column stood empty beside the two sections above the table: that room is counted and not hidden.
    assert layout.blank > 100


def test_a_table_too_wide_for_the_frame_still_gets_a_turned_page_and_the_columns_come_back_after_it(tmp_path):
    comp = composition(40, wide_at=2)
    layout, placed, back, text = drawn(comp, tmp_path, 12, columns=2)
    assert clean(layout, placed, back) and len(layout.frames) == 1 and layout.across == 0
    side = next(iter(layout.frames))
    with pymupdf.open(str(tmp_path / "srd" / "synth.pdf")) as doc:
        sizes = [(round(p.rect.width), round(p.rect.height)) for p in doc]
    assert sizes[side - 1] == (792, 612) and sizes.count((612, 792)) == len(sizes) - 1
    assert any(p.page > side and p.x0 > MIDDLE for p in layout.positions)
    assert all(p.page != side or p.within[2] - p.within[0] > 600 for p in layout.positions)  # one column on the turned page


def test_a_bare_heading_goes_to_the_turned_page_with_the_table_under_it(tmp_path):
    nodes: list[srd.Node] = []

    def add(kind, **fields) -> None:
        nodes.append(srd.Node(f"n{len(nodes)}", f"#/texts/{len(nodes)}", 1, kind, **fields))

    for i in range(3):
        add("heading", text=f"Glimmer Hop {i}x", opens=True)
        add("text", text=LINE * 3 + f"zend{i}z")
    add("heading", text="Wall Hop 3x", opens=True)  # n6: nothing under it but its table
    add("table", rows=tuple(tuple(f"wide{r}x{c}e gribble" for c in range(15)) for r in range(6)))  # n7: too wide for an upright frame
    for i in range(4, 30):
        add("heading", text=f"Glimmer Hop {i}x", opens=True)
        add("text", text=LINE * 3 + f"zend{i}z")
    comp = srd.Composition("synth", len(nodes), tuple(nodes), {})
    layout, placed, back, text = drawn(comp, tmp_path, 12, columns=2)
    assert clean(layout, placed, back) and len(layout.frames) == 1 and layout.across == 0
    side = next(iter(layout.frames))
    opened = {p.element_id: p for p in layout.positions if p.opened}
    head, table = opened["n6"], opened[srd.chunk_id("n7", 0)]
    assert (head.page, table.page) == (side, side) and head.y1 <= table.y0
    assert {p.element_id for p in layout.positions if p.page == side} == {"n6", srd.chunk_id("n7", 0)}  # the page holds the two and no more
    assert opened["n5"].page == side - 1 and opened["n8"].page == side + 1
    assert any(p.page > side and p.x0 > MIDDLE for p in layout.positions)  # two columns again after it
    assert text.count("Wall Hop 3x") == 1


def test_a_paragraph_that_runs_from_one_column_into_the_next_comes_back_whole(tmp_path):
    nodes = (
        srd.Node("n0", "#/texts/0", 1, "heading", text="Wall Hop", opens=True),
        srd.Node("n1", "#/texts/1", 1, "text", text=LINE * 45 + "zend0z"),
    )
    comp = srd.Composition("synth", 2, nodes, {})
    layout, placed, back, text = drawn(comp, tmp_path, 12, columns=2)
    assert clean(layout, placed, back) and layout.pages == 1 and back.ran_over == 0
    words = srdpdf.page_words(tmp_path / "srd" / "synth.pdf")[0]
    assert sum(1 for w in words if w[2] < MIDDLE) > 200 and sum(1 for w in words if w[0] > MIDDLE) > 200


def test_the_arrangement_that_ends_at_the_foot_is_drawn_inside_its_columns_too(tmp_path):
    kinds = {"t": "text", "l": "list_item", "h": "heading", "s": "section_heading"}
    nodes = []
    for i in range(0, len(AT_THE_FOOT), 2):
        kind, lines, n = kinds[AT_THE_FOOT[i]], int(AT_THE_FOOT[i + 1]), i // 2
        text = LINE * lines + f"zend{n}z" if lines else f"Glimmer Hop {n}x"
        nodes.append(srd.Node(f"n{n}", f"#/texts/{n}", 1, kind, text=text, opens=not lines))
    comp = srd.Composition("synth", len(nodes), tuple(nodes), {})
    for columns in (2, 3):
        layout, placed, back, _ = drawn(comp, tmp_path, 12, columns=columns)
        assert clean(layout, placed, back), columns


def test_a_word_wider_than_its_column_runs_into_the_next_and_is_named(tmp_path):
    """The engine does not break a word with no place to break. In a column
    the word stays inside the page frame, so the frame check passes; the
    column check and the reading of the file's words are what name it."""
    nodes = (
        srd.Node("n0", "#/texts/0", 1, "heading", text="Wall Hop", opens=True),
        srd.Node("n1", "#/texts/1", 1, "text", text=LINE + "zorp" * 21 + " zend0z"),
        srd.Node("n2", "#/texts/2", 1, "text", text=LINE * 60 + "zend2z"),  # fills the column beside it
    )
    comp = srd.Composition("synth", 3, nodes, {})
    layout, placed, back, _ = drawn(comp, tmp_path, 12, columns=2)
    assert placed.outside == {} and layout.failures == ()
    assert placed.off_column.get("right") and placed.off_column_ids == ("n1",)
    assert back.words_astray == 1 and back.astray_pages == (1,)
    # At one column the same word fits the frame and nothing is named.
    layout, placed, back, _ = drawn(comp, tmp_path, 12)
    assert clean(layout, placed, back)


def test_fewer_than_one_column_is_refused(tmp_path):
    with pytest.raises(ValueError):
        srdpdf.lay_out((), tmp_path / "srd" / "none.pdf", columns=0)


def test_nothing_to_print_still_writes_one_page(tmp_path):
    out = tmp_path / "srd" / "empty.pdf"
    layout = srdpdf.lay_out((), out)
    assert layout.pages == 1 and out.is_file() and srdpdf.page_texts(out) == ("",)
