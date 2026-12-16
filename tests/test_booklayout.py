"""A build laid out from settings: the plain layout or the book's design, art or none, furniture or none."""

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pypdfium2")

import dataclasses  # noqa: E402
import unicodedata  # noqa: E402

import synth  # noqa: E402

from ttrpg_extract import booklayout, srd  # noqa: E402


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A book of two columns with four pictures, in embedded fonts, a picture
    under every page and a band behind the running head; crops stored for
    three of the pictures."""
    root = tmp_path_factory.mktemp("book")
    book = synth.designed_book(pictures=True)
    cal, pdf = synth.stored_design(root, book, ground=synth.ground_picture(), band=True)
    shown = [b.id for b in cal.book.blocks if b.label == "picture"]
    synth.store_crops(root, cal.book, shown[:3])
    design, why = booklayout.read_design(cal, root)
    assert why == "" and design is not None
    return root, cal, pdf, design, shown


def composition(cal, without: frozenset[str] = frozenset()) -> srd.Composition:
    """The flow's words as nodes, as `srd.compose` makes them: no node for a picture, nor for the blocks `without`."""
    nodes = []
    for block in cal.flow:
        if block.label == "picture" or block.id in without:
            continue
        kind = {"section_header": "heading", "caption": "caption"}.get(block.label, "text")
        nodes.append(srd.Node(f"n{len(nodes)}", block.id, block.page, kind, text=block.text, opens=kind == "heading"))
    return srd.Composition(cal.book.book, len(nodes), tuple(nodes), {})


def around(cal, picture: str) -> frozenset[str]:
    """The passages before and after a picture in reading order."""
    flow = [b.id for b in booklayout.reading_order(cal)]
    at = flow.index(picture)
    return frozenset((flow[at - 1], flow[at + 1]))


def built(tmp_path, stored, name: str, *, without=frozenset(), **settings) -> booklayout.Built:
    root, cal, pdf, design, _shown = stored
    return booklayout.lay_out(cal, composition(cal, without), tmp_path / f"{name}.pdf", root=root, title="Vorls", foot=name, **{"design": design, "pdf": pdf, **settings})


def test_art_none_prints_no_picture_of_the_book(tmp_path, stored):
    made = built(tmp_path, stored, "none")
    assert made.clean and made.kept.ids == () and made.art_drawn == 0 and made.report["pictures"]["printed"] == 0


def test_art_kept_prints_each_picture_whose_caption_or_passages_are_printed_and_says_why_of_the_rest(tmp_path, stored):
    _root, cal, _pdf, _design, (first, second, third, fourth) = stored
    made = built(tmp_path, stored, "kept", art="kept", without=around(cal, third))
    assert made.clean, (made.layout.failures, made.placed)
    assert made.kept.ids == (srd.art_id(first), srd.art_id(second)) and made.art_drawn == 2
    assert made.kept.left_out == {third: booklayout.NOT_AMONG_KEPT, fourth: booklayout.NO_CROP}
    assert made.report["pictures"]["left_out"] == {booklayout.NOT_AMONG_KEPT: 1, booklayout.NO_CROP: 1}
    # Each drawn once, as wide as the book prints it (300 pixels at 150 a inch: 144 points), in a column, in the order of the flow.
    places = [p for p in made.layout.positions if p.element_id.startswith("a") and p.opened]
    assert [p.element_id for p in places] == list(made.kept.ids)
    assert all(p.x1 - p.x0 <= 246.0 and (p.page, p.y0) >= (1, 54.0) for p in places)
    with pymupdf.open(str(made.out)) as doc:
        widths = sorted(round(r.width) for page in doc for x in page.get_images(full=True) if (x[2], x[3]) == (300, 120) for r in page.get_image_rects(x[0]))
    assert widths == [144, 144]


def test_a_caption_alone_keeps_its_picture(tmp_path, stored):
    _root, cal, _pdf, _design, (first, *_rest) = stored
    made = built(tmp_path, stored, "caption", art="kept", without=around(cal, first) - {next(b.id for b in cal.flow if b.label == "caption")})
    assert srd.art_id(first) in made.kept.ids and made.clean


def test_the_plain_layout_prints_the_kept_pictures_too(tmp_path, stored):
    made = built(tmp_path, stored, "plain", art="kept", design=None, pdf=None)
    assert made.clean and made.report["layout"] == "plain" and made.art_drawn == 3 and made.sheet is None  # nothing cut: every picture with a crop


def test_a_picture_taller_than_the_frame_is_drawn_smaller_inside_it(tmp_path):
    book = synth.designed_book(pictures=True)
    cal, pdf = synth.stored_design(tmp_path, book)
    shown = [b.id for b in cal.book.blocks if b.label == "picture"]
    synth.store_crops(tmp_path, cal.book, shown[:1], px=(200, 4000))
    design, _ = booklayout.read_design(cal, tmp_path)
    made = booklayout.lay_out(cal, composition(cal), tmp_path / "tall.pdf", root=tmp_path, design=design, pdf=pdf, art="kept")
    (place,) = [p for p in made.layout.positions if p.element_id == srd.art_id(shown[0]) and p.opened]
    left, top, right, bottom = design.frame(place.page % 2)
    assert made.clean and made.art_drawn == 1 and place.y1 - place.y0 == pytest.approx(0.8 * (bottom - top), abs=1.0)


def test_with_no_furniture_the_pages_get_the_plain_foot_line_and_white_type_is_set_to_read_on_the_bare_page(tmp_path, stored):
    made = built(tmp_path, stored, "bare", furniture=False)
    dressed = made.layout.dressed
    assert made.clean and dressed["furniture"] == 0 and dressed["heads"] == dressed["folios"] == 0 and dressed["feet"] == made.layout.pages
    assert made.report["kit"]["furniture_drawn"] == 0 and made.report["design"]["types"]["head"]["colour"] == "#000000"
    with pymupdf.open(str(made.out)) as doc:
        assert all(not page.get_images() and not page.get_drawings() for page in doc)
        assert all(f"bare   {n}" in page.get_text() for n, page in enumerate(doc, 1))


def test_a_running_head_the_book_prints_white_on_a_band_has_ink_when_the_band_is_not_drawn(tmp_path, stored):
    # No PDF lends the band: the head stands on the bare page, and is set in the body's colour.
    made = built(tmp_path, stored, "nopdf", pdf=None)
    _root, _cal, _pdf, design, _shown = stored
    head = next(p for p in design.heads if p.parity == 1)
    assert made.clean and made.layout.dressed["heads"] == made.layout.pages and made.layout.dressed["furniture"] == 0
    with pymupdf.open(str(made.out)) as doc:
        pix = doc[0].get_pixmap(dpi=72, clip=pymupdf.Rect(*head.box), colorspace=pymupdf.csGRAY)
        assert min(pix.samples) < 128


def test_the_settings_are_checked(tmp_path, stored):
    with pytest.raises(ValueError):
        built(tmp_path, stored, "wrong", art="all")


def test_a_preview_lays_out_as_few_nodes_as_fill_its_pages_and_draws_the_book_page_beside_each(tmp_path, stored):
    root, cal, pdf, design, _shown = stored
    comp = composition(cal)
    seen = booklayout.preview(cal, comp, "look", root=root, pages=2, design=design, pdf=pdf, art="kept")
    assert len(seen.pages) == len(seen.sources) == 2 and all(p.is_file() for p in (*seen.pages, *seen.sources))
    assert seen.built.clean and seen.built.layout.pages > 2 and seen.nodes < len(comp.nodes)
    assert all(p.parent == root / cal.book.book / "srd" / "preview" / "look" for p in seen.pages)
    assert seen.sources[0].name == "page-1-book-p1.png"
    plain = booklayout.preview(cal, comp, "plain", root=root, pages=1)
    assert plain.sources == (None,) and plain.why_no_source == "no PDF was given" and plain.built.report["layout"] == "plain"
    with pytest.raises(ValueError):
        booklayout.preview(cal, comp, "../up", root=root)


def test_the_book_page_beside_a_preview_has_its_purchasers_line_painted_out(tmp_path):
    from PIL import Image

    stamp = "Copy for reader@example.invalid"
    book = synth.designed_book(stamp=stamp)
    cal, pdf = synth.stored_design(tmp_path, book)
    design, _ = booklayout.read_design(cal, tmp_path)
    seen = booklayout.preview(cal, composition(cal), "stamp", root=tmp_path, pages=1, dpi=72, design=design, pdf=pdf)
    with Image.open(seen.sources[0]) as page:
        line = page.convert("L").crop((54, 770, 282, 784))  # where page 1 prints the line, at 72 dots an inch
        assert line.getextrema()[0] >= 250
    with pymupdf.open(str(pdf)) as held:
        drawn = held[0].get_pixmap(dpi=72, clip=pymupdf.Rect(54, 770, 282, 784), colorspace=pymupdf.csGRAY)
        assert min(drawn.samples) < 128  # the book's page prints it


def test_a_build_is_not_clean_when_any_gate_of_the_written_file_finds_something(tmp_path, stored):
    made = built(tmp_path, stored, "gates")
    assert made.clean
    for placed in ({"overlaps": 1}, {"off_column": {"right": 1}}, {"outside": {"foot": 1}}):
        assert not dataclasses.replace(made, placed=dataclasses.replace(made.placed, **placed)).clean
    assert not dataclasses.replace(made, back=dataclasses.replace(made.back, words_astray=1)).clean
    assert not dataclasses.replace(made, strays=("Charis SIL",)).clean
    assert not dataclasses.replace(made, purchaser_lines=1).clean


def test_a_picture_taken_whole_is_printed_as_its_painted_crop_of_the_page(tmp_path):
    book = synth.designed_book(pictures=True)
    cal, pdf = synth.stored_design(tmp_path, book)
    (first, *_rest) = [b.id for b in cal.book.blocks if b.label == "picture"]
    synth.store_crops(tmp_path, cal.book, [first], whole=True)
    home = tmp_path / cal.book.book / "source"
    kept = booklayout.kept_art(cal, composition(cal), home)
    (data,) = kept.images.values()
    assert data == (home / "assets" / "pictures" / f"{first.rsplit('/', 1)[-1]}.png").read_bytes()  # the crop, not the layer


def test_a_preview_draws_no_page_of_another_copy_of_the_book(tmp_path):
    book = synth.designed_book(stamp="Copy for reader@example.invalid")
    cal, pdf = synth.stored_design(tmp_path, book)
    other = tmp_path / "other.pdf"
    synth.draw_design(synth.designed_book(stamp="Copy for someone@example.invalid"), other)  # same pages and title, another purchaser
    design, _ = booklayout.read_design(cal, tmp_path)
    seen = booklayout.preview(cal, composition(cal), "other", root=tmp_path, pages=1, design=design, pdf=other)
    assert seen.sources == (None,) and "digest" in seen.why_no_source
    assert seen.built.report["kit"]["pdf"] is False  # nor does it lend fonts or furniture


def test_in_the_design_only_the_pages_turned_for_a_wide_table_are_counted_turned(tmp_path, stored):
    root, cal, pdf, design, _shown = stored
    comp = composition(cal)
    wide = srd.Node("nwide", comp.nodes[3].block_id, 1, "table", rows=tuple(tuple(f"wide{r}x{c}e gribble snorkel" for c in range(24)) for r in range(6)))
    comp = dataclasses.replace(comp, nodes=(*comp.nodes[:4], wide, *comp.nodes[4:]), flow=comp.flow + 1)
    left, top, right, bottom = design.frame(1)
    design = dataclasses.replace(design, frames={1: (left - 6, top, right - 6, bottom), 0: (left + 6, top, right + 6, bottom)})  # each side's frame toward the spine
    made = booklayout.lay_out(cal, comp, tmp_path / "wide.pdf", root=root, design=design, pdf=pdf)
    with pymupdf.open(str(made.out)) as doc:
        other = tuple(n for n, page in enumerate(doc, 1) if abs(page.rect.width - design.page[0]) > 1)
    assert other and made.layout.turned_pages == other and made.layout.dressed["other_pages"] == len(other)
    assert len(made.layout.frames) > len(other)  # the frames of the other side of the spread are there too
    assert f"{len(other)} page" in srd.render_checks(comp, made.layout, made.placed, made.back, None)


def test_layout_settings_are_taken_from_a_word_json_or_a_record_and_anything_else_is_refused():
    assert booklayout.Settings.of(None) == booklayout.PLAIN == booklayout.Settings.of("plain") == booklayout.Settings.of({"columns": 1})
    book = booklayout.Settings.of("book")
    assert book.settings() == {"design": "book", "art": "none", "furniture": True, "columns": None} and book.tag() == "book"
    held = booklayout.Settings.of('{"design": "book", "art": "kept", "furniture": false, "columns": 2}')
    assert booklayout.Settings.of(held.settings()) == held and held.tag() == "book-art-bare-2col"
    assert held.describe() == "in the book's design, with its pictures, without its page furniture, in 2 columns"
    assert booklayout.Settings.of({"furniture": False}).furniture is True, "the plain layout draws no furniture to leave out"
    assert booklayout.PLAIN.tag() == "" and booklayout.PLAIN.describe() == ""
    for bad in ("grand", '{"design": "grand"}', {"art": "all"}, {"furniture": "no"}, {"columns": 4}, {"columns": True}, {"frames": 2}, ["book"]):
        with pytest.raises(ValueError):
            booklayout.Settings.of(bad)


def test_a_page_laid_out_on_its_own_keeps_its_pictures_and_its_folio_and_side(tmp_path, stored):
    _root, cal, _pdf, design, (first, second, *_rest) = stored
    page = cal.by_id[first].page
    comp = composition(cal)
    # The page's own blocks only: the passage after its last picture may stand on the next page.
    alone = dataclasses.replace(comp, nodes=tuple(n for n in comp.nodes if n.page == page and n.block_id not in around(cal, second)))
    folio = 7
    made = booklayout.lay_out(cal, alone, tmp_path / "alone.pdf", root=_root, design=design, pdf=_pdf, art="kept", first_folio=folio, art_pages=(page,))
    assert set(made.kept.ids) >= {srd.art_id(first), srd.art_id(second)}
    without = booklayout.lay_out(cal, alone, tmp_path / "rule.pdf", root=_root, design=design, pdf=_pdf, art="kept", first_folio=folio)
    assert srd.art_id(second) not in without.kept.ids  # without the page held, its passages decide
    # Its folio is the one given, at the place of that folio's side.
    side = folio % 2
    place = next(p for p in design.folios if p.parity == side)
    with pymupdf.open(str(made.out)) as doc:
        assert doc[0].get_text("text", clip=pymupdf.Rect(*place.box)).strip() == str(folio)


def lines_on(page) -> list[tuple[str, float, float]]:
    """(words, left of the first letter, baseline) of each line of a page."""
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            chars = [c for s in line["spans"] for c in s["chars"]]
            inked = [c for c in chars if not c["c"].isspace()]
            if inked:
                words = unicodedata.normalize("NFKC", "".join(c["c"] for c in chars))  # the engine sets ligatures
                out.append((" ".join(words.split()), round(inked[0]["bbox"][0], 1), round(line["spans"][0]["origin"][1], 1)))
    return out


def test_a_book_laid_out_as_printed_puts_every_line_where_the_book_prints_it(tmp_path, stored):
    root, cal, pdf, design, _shown = stored
    made = booklayout.lay_out(cal, composition(cal), tmp_path / "printed.pdf", root=root, design=design, pdf=pdf, art="kept", first_folio=cal.folio(1), as_printed=True)
    assert made.clean, (made.moved, made.layout.spill, made.layout.failures)
    assert made.moved == () and not made.layout.spill
    book, built_ = pymupdf.open(str(pdf)), pymupdf.open(str(made.out))
    assert built_.page_count == book.page_count
    for k in range(book.page_count):
        frame = design.frame(cal.folio(k + 1) % 2)
        inside = lambda line: frame[1] - 3 <= line[2] <= frame[3] + 3  # noqa: E731  (running heads and folios are the dressing's)
        want = [line for line in lines_on(book[k]) if inside(line)]
        got = [line for line in lines_on(built_[k]) if inside(line)]
        assert len(got) == len(want), (k + 1, len(got), len(want))
        for words, left, base in want:  # the book repeats its lines: each is looked for where the book prints it
            assert any(g[0] == words and abs(g[1] - left) <= 1.0 and abs(g[2] - base) <= 1.0 for g in got), (k + 1, words, (left, base))


def test_fixed_spaces_make_the_room_asked_for():
    for points, size in ((9.0, 9.5), (18.0, 11.0), (57.0, 24.0), (3.3, 11.0), (140.0, 11.0)):
        room = booklayout.fixed_gap(points, size)
        width = sum(dict((c, s) for s, c in booklayout._FIXED_SPACES)[c] for c in room) * size
        assert abs(width - points) <= 0.06 * size, (points, size, room)


def test_text_put_in_and_cut_out_moves_every_offset_with_it():
    node = srd.Node("n1", "#/texts/1", 1, "text", text="129 Ab cd ef", emphasis=((7, 9, "Bold"),), breaks=((10, False),))
    comp = srd.Composition("b", 1, (node,), {})
    out, splits = booklayout._as_printed_text(comp, {"n1": [(0, "• "), (10, " ")]}, {"n1": [(0, 3)]}, {"n1": ((7, 1, False),)})
    got = out.nodes[0]
    assert got.text == "• Ab cd  ef"
    assert got.text[got.emphasis[0][0] : got.emphasis[0][1]] == "cd"
    assert got.text[got.breaks[0][0] :] == " ef"  # a line that begins at an insert begins with it
    assert got.text[splits["n1"][0][0] :] == "cd  ef"
    gone, _ = booklayout._as_printed_text(comp, {}, {"n1": [(0, 12)]}, {})
    assert gone.nodes == ()  # nothing of it is seen: no node


def test_a_line_step_is_the_median_of_its_baselines():
    assert booklayout._pitch([(10.0, 0), (28.0, 0), (46.1, 0), (64.0, 0)]) == 18.0
    assert booklayout._pitch([(10.0, 0), (36.0, 0)]) == 26.0  # a heading of two lines
    assert booklayout._pitch([(10.0, 0)]) == 0.0


def test_a_replacement_begins_where_the_block_it_replaces_stood_and_keeps_the_frame(tmp_path, stored):
    root, cal, pdf, design, _shown = stored
    comp = composition(cal)
    nodes = list(comp.nodes)
    gone = next(i for i, n in enumerate(nodes) if n.page == 1 and n.kind == "text" and i > 3)
    source = next(n for n in nodes if n.page == 3 and n.kind == "text")
    nodes[gone] = dataclasses.replace(source, id="r1", page=1, stands_for=nodes[gone].block_id)
    made = booklayout.lay_out(cal, dataclasses.replace(comp, nodes=tuple(nodes)), tmp_path / "swap.pdf", root=root, design=design, pdf=pdf, art="kept", first_folio=cal.folio(1), as_printed=True)
    stood = cal.by_id[comp.nodes[gone].block_id].spans[0].bbox
    at = next(p for p in made.layout.positions if p.element_id == "r1" and p.opened)
    assert at.page == 1 and abs(at.x0 - stood.x0) <= 3 and abs(at.y0 - stood.top) <= 6
    assert made.clean, (made.moved, made.unheld_faults, made.layout.spill)


def test_what_is_set_unbroken_moves_with_its_words_when_words_before_it_are_cut():
    node = srd.Node("n1", "b1", 1, "text", text="hp 4, \\AT (short sword), D 1d6", keep=((10, 23),))
    comp = srd.Composition("book", 1, (node,), {})
    out, _ = booklayout._as_printed_text(comp, {}, {"n1": ((6, 7),)}, {})
    n = out.nodes[0]
    assert [n.text[s:e] for s, e in n.keep] == ["(short sword)"]


def test_a_code_printed_unexpanded_is_its_label_in_the_font_the_book_gives_that_label():
    bold = srd.Node("n0", "b0", 1, "text", text="ATK 1 (claw)", emphasis=((0, 3, "Vorl-Bold"),))
    coded = srd.Node("n1", "b1", 2, "text", text="hp 4, \\AT (bite), AL N", emphasis=((18, 20, "Vorl-Bold"),), keep=((10, 16),))
    out, put = booklayout._expand_codes([bold, coded], {"\\AT": "ATK"})
    n = out[1]
    assert n.text == "hp 4, ATK (bite), AL N" and put == {"n1": [(6, 9, "ATK")]}
    assert [n.text[s:e] for s, e, _f in n.emphasis] == ["AL"] and [n.text[s:e] for s, e in n.keep] == ["(bite)"]
    n = booklayout._label_fonts(out, put)[1]
    assert (6, 9, "Vorl-Bold") in n.emphasis
