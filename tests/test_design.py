"""A book's design, read from what is stored of it: each value with what it was read from."""

from __future__ import annotations

import pytest

pytest.importorskip("pymupdf")

import synth  # noqa: E402

from ttrpg_extract import design, paths  # noqa: E402

RED = "#800d1a"


def read(tmp_path, book=None, **drawing):
    book = book or synth.designed_book()
    cal, _pdf = synth.stored_design(tmp_path, book, **drawing)
    return design.read(cal, paths.stream_dir(tmp_path, book.book))


def test_a_two_column_book_gives_its_page_frame_columns_gutter_and_types(tmp_path):
    book = synth.designed_book()
    d = read(tmp_path, book)
    foot = max(b.bbox.bottom for b in book.blocks if not b.furniture)
    assert d.page == (612.0, 792.0) and d.columns == 2 and d.gutter == pytest.approx(24.0)
    assert d.frame(0) == d.frame(1) == pytest.approx((54.0, 54.0, 558.0, foot))
    assert d.justified and d.leading == pytest.approx(11.0 / 9.0, abs=0.01)
    body, heading = d.types["body"], d.types["heading"]
    assert (body.size, body.colour, body.bold, body.embedded, body.family) == (9.0, "#000000", False, True, "serif")
    assert (heading.size, heading.colour, heading.bold, heading.embedded) == (12.0, RED, True, True)
    # Every value says where it was read from.
    for key in ("page", "frame", "columns", "gutter", "leading", "spacing", "justified"):
        assert d.sources[key], key
    assert all(t.source for t in d.types.values())


def test_the_running_head_and_folio_are_placed_on_each_side_where_the_book_prints_them(tmp_path):
    d = read(tmp_path)
    heads = {p.parity: p for p in d.heads}
    folios = {p.parity: p for p in d.folios}
    assert heads[1].box == pytest.approx((470.0, 26.0, 558.0, 38.0)) and heads[0].box == pytest.approx((54.0, 26.0, 142.0, 38.0))
    assert folios[1].box[0] == 540.0 and folios[0].box[0] == 54.0
    assert all(p.pages == 3 and p.source for p in (*d.heads, *d.folios))


def test_a_picture_under_every_page_and_a_band_on_every_page_are_furniture_and_the_head_on_the_band_stays_white(tmp_path):
    d = read(tmp_path, ground=synth.ground_picture(), band=True)
    kinds = sorted((f.kind, f.parity, f.ground) for f in d.furniture)
    assert kinds == [("image", 0, True), ("image", 1, True), ("shape", 0, False), ("shape", 1, False)]
    band = next(f for f in d.furniture if f.kind == "shape")
    assert band.box == pytest.approx((0.0, 20.0, 612.0, 44.0)) and band.paint[0] == RED and band.pages == band.of == 3
    # The head is white on the band, which is drawn on every page with it: it stays white.
    assert d.types["head"].colour == "#ffffff" and "colours_replaced" not in d.sources


def test_white_type_on_a_band_that_is_not_furniture_is_set_in_the_body_colour(tmp_path):
    # Four pages put two on each side: too few for the band to be furniture, so it is not drawn,
    # and the head's white would fall on the white page.
    d = read(tmp_path, synth.designed_book(pages=4), band=True)
    assert d.furniture == ()
    assert d.types["head"].colour == d.types["body"].colour == "#000000"
    assert "head" in d.sources["colours_replaced"] and "too faintly" in d.types["head"].source


def test_a_book_whose_fonts_are_only_named_says_so_for_every_type(tmp_path):
    d = read(tmp_path, embedded=False)
    assert d.columns == 2 and d.types["body"].size == 9.0
    assert {t.embedded for t in d.types.values()} == {False}


def test_a_book_with_no_style_read_or_one_read_from_another_extraction_is_refused(tmp_path):
    book = synth.designed_book()
    cal, _pdf = synth.stored_design(tmp_path, book)
    out = paths.stream_dir(tmp_path, book.book)
    other = synth.designed_book(pages=4)
    with pytest.raises(design.DesignError):
        design.read(type(cal)(other, synth.profile_for(other)), out)
    (out / "style.json").unlink()
    with pytest.raises(design.DesignError):
        design.read(cal, out)


def test_a_purchasers_line_at_the_foot_is_never_read_for_a_folio_or_a_head(tmp_path):
    stamp = "Copy for reader@example.invalid"
    d = read(tmp_path, synth.designed_book(stamp=stamp))
    assert "purchaser_lines_set_aside" in d.sources
    assert [p.box[1] for p in d.folios] == [752.0, 752.0]  # not the stamp's band at 772


def test_the_frame_top_is_where_most_pages_begin_not_where_a_page_under_a_picture_does():
    assert design._commonest([27.0, 27.4, 26.8, 75.0, 93.0, 27.2, 111.0]) == 27.0
    # Two as common: the higher one, so a page that opens high is inside the frame.
    assert design._commonest([36.0, 36.2, 27.0, 26.9]) == 27.0


def test_a_design_given_a_measure_keeps_its_left_edge_and_the_step_between_columns():
    base = design.Design(book="b", extraction="e", pdf_sha256="", page=(420.0, 595.0), frames={0: (36.0, 27.0, 392.0, 565.0), 1: (27.0, 27.0, 383.0, 565.0)}, columns=2, gutter=12.0, leading=1.6, spacing=4.0, justified=False, types={})
    wider = design.with_measure(base, 175.0)
    # Columns were 172 wide, a step of 184 from one left edge to the next; the step stays.
    assert wider.gutter == pytest.approx(9.0)
    assert wider.frame(0) == pytest.approx((36.0, 27.0, 36.0 + 2 * 175.0 + 9.0, 565.0))
    assert wider.frame(1)[0] == 27.0


def test_a_frame_read_from_letter_boxes_opens_by_half_the_line_box_and_paragraphs_close_by_all_of_it():
    frames, spacing, said = design.line_box({0: (36.0, 27.0, 392.0, 565.0)}, 20.0, 18.0, 9.0)
    assert frames[0] == (36.0, 22.5, 392.0, 569.5) and spacing == 11.0 and said
    # Letters as tall as the line: nothing moves.
    assert design.line_box({0: (36.0, 27.0, 392.0, 565.0)}, 20.0, 9.0, 9.0)[:2] == ({0: (36.0, 27.0, 392.0, 565.0)}, 20.0)


def test_a_running_head_inside_the_frame_is_text_and_not_furniture():
    assert design._within((27.0, 27.5, 42.2, 37.2), (27.0, 22.9, 383.8, 572.9))
    assert not design._within((27.0, 576.0, 41.9, 585.7), (27.0, 22.9, 383.8, 572.9))
