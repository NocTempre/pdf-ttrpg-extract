"""What a book's PDF lends its design (font programs, furniture), and a build laid out with it."""

from __future__ import annotations

import json

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pypdfium2")

import synth  # noqa: E402
from test_srdpdf import clean  # noqa: E402

from ttrpg_extract import cli, design, designkit, paths, sorting, srd, srdpdf, store  # noqa: E402
from ttrpg_extract.models import RawTagResult  # noqa: E402

STRANGE = "A quiz to jinx a vorl."  # q, z, j and x: letters the book never prints, so its fonts were cut without them


@pytest.fixture(scope="module")
def designed(tmp_path_factory):
    """A book of two columns in embedded fonts cut to what it prints, a
    picture under every page and a band behind the running head."""
    root = tmp_path_factory.mktemp("designed")
    book = synth.designed_book()
    cal, pdf = synth.stored_design(root, book, ground=synth.ground_picture(), band=True)
    return root, cal, pdf, design.read(cal, paths.stream_dir(root, book.book))


def take(root, cal, pdf, d):
    return designkit.take(pdf, d, cal, paths.stream_dir(root, cal.book.book), "no PDF")


def composition(cal, extra: str = "") -> srd.Composition:
    """Every flow block of the book as a node of its own, and `extra` as a last paragraph."""
    nodes = []
    for block in cal.flow:
        heading = block.label == "section_header"
        nodes.append(srd.Node(f"n{len(nodes)}", block.id, block.page, "heading" if heading else "text", text=block.text, opens=heading))
    if extra:
        last = nodes[-1]
        nodes.append(srd.Node(f"n{len(nodes)}", last.block_id, last.page, "text", text=extra))
    return srd.Composition(cal.book.book, len(nodes), tuple(nodes), {})


def laid_out(tmp_path, root, cal, pdf, d, extra: str = ""):
    kit = take(root, cal, pdf, d)
    setter = designkit.Typesetter(d, kit)
    comp = composition(cal, extra)
    sheet = designkit.Sheet(d, kit, setter, designkit.marks(d, comp.nodes), "Vorls")
    out = tmp_path / "srd" / "vorls.pdf"
    layout = srdpdf.lay_out(srd.units(comp, setter=setter), out, title="Vorls", foot="vorls", columns=d.columns, sheet=sheet)
    back = srd.read_back(comp, layout, srdpdf.page_texts(out, layout), srdpdf.page_words(out, layout))
    return comp, kit, setter, sheet, out, layout, srd.placement(comp, layout), back


def test_a_font_cut_to_the_letters_printed_is_used_for_those_and_the_named_font_sets_the_rest(designed):
    root, cal, pdf, d = designed
    kit = take(root, cal, pdf, d)
    body, heading = (kit.programs[d.types[r].font][0] for r in ("body", "heading"))
    assert kit.refused == {} and 0.9 <= body.width <= 1.1 and 0.9 <= heading.width <= 1.1
    # The cut font may keep a slot for a letter it never printed; a slot with no ink is not a glyph.
    body.draws("aqvz")
    assert body.inks["a"] and body.inks["v"] and not body.inks["q"] and not body.inks["z"]
    setter = designkit.Typesetter(d, kit)
    assert setter.runs("body", "A quiz vorl") == [(body.family, "A "), ("named", "q"), (body.family, "ui"), ("named", "z "), (body.family, "vorl")]
    counts = setter.counts([("body", STRANGE)])
    assert counts["not_in_the_book_font"] == 4 and counts["distinct_not_in_the_book_font"] == 4


def test_a_build_in_the_book_design_places_every_node_once_in_two_columns_and_dresses_every_page(tmp_path, designed):
    root, cal, pdf, d = designed
    comp, kit, setter, sheet, out, layout, placed, back = laid_out(tmp_path, root, cal, pdf, d, extra=STRANGE)
    assert clean(layout, placed, back) and layout.columns == 2 and layout.turned_pages == ()
    # Both columns of the design's frame are filled, inside the frame.
    left, top, right, bottom = d.frame(1)
    assert {p.x0 < 306.0 for p in layout.positions} == {True, False}
    assert all(left - 1 <= p.x0 and p.x1 <= right + 1 and top - 1 <= p.y0 and p.y1 <= bottom + 1 for p in layout.positions)
    dressed = layout.dressed
    assert dressed["pages"] == layout.pages and dressed["heads"] == dressed["folios"] == layout.pages and dressed["other_pages"] == 0
    assert dressed["furniture"] == 2 * layout.pages  # the picture and the band on each page
    assert designkit.stray_fonts(designkit.fonts_in(out), kit, setter) == ()
    counts = setter.counts(designkit.text_of(d, comp.nodes))
    assert counts["characters"]["named"] == 4  # q, z, j and x of the last paragraph, and nothing else
    with pymupdf.open(str(out)) as doc:
        grounds = set()
        for number, page in enumerate(doc, 1):
            pictures = [i for i in page.get_images(full=True) if (i[2], i[3]) == (60, 80)]
            assert len(pictures) == 1
            grounds.add(pictures[0][0])
            (rect,) = page.get_image_rects(pictures[0][0])
            assert rect.height == pytest.approx(792.0, abs=1.0)
            bands = [g for g in page.get_drawings() if g.get("fill") and abs(g["rect"].y0 - 20.0) < 1 and abs(g["rect"].y1 - 44.0) < 1]
            assert len(bands) == 1
            side = number % 2
            head = next(p for p in d.heads if p.parity == side)
            folio = next(p for p in d.folios if p.parity == side)
            assert page.get_text("text", clip=pymupdf.Rect(*head.box)).strip()
            assert page.get_text("text", clip=pymupdf.Rect(*folio.box)).strip() == str(number)
        assert len(grounds) == 1  # one picture, drawn on every page
    words = "".join(srdpdf.page_texts(out, layout))
    assert words.count("quiz to jinx") == 1


def test_a_book_whose_fonts_are_only_named_is_set_in_the_named_fonts_and_nothing_else(tmp_path):
    book = synth.designed_book()
    cal, pdf = synth.stored_design(tmp_path / "data", book, embedded=False)
    d = design.read(cal, paths.stream_dir(tmp_path / "data", book.book))
    comp, kit, setter, sheet, out, layout, placed, back = laid_out(tmp_path, tmp_path / "data", cal, pdf, d)
    assert kit.programs == {} and set(kit.refused.values()) == {"the PDF does not hold its program"}
    assert {font for font, _chars in setter.runs("body", "A vorl")} == {"named"}
    assert clean(layout, placed, back) and layout.dressed["furniture"] == 0 and layout.dressed["heads"] == layout.pages
    found = designkit.fonts_in(out)
    assert found and designkit.stray_fonts(found, kit, setter) == ()
    assert all(name.startswith(("Nimbus", "Times")) for name in found)


def test_a_pdf_other_than_the_one_the_design_was_read_from_lends_nothing(tmp_path, designed):
    root, cal, _pdf, d = designed
    other = tmp_path / "other.pdf"
    synth.draw_design(synth.designed_book(pages=4), other)
    kit = designkit.take(other, d, cal, paths.stream_dir(root, cal.book.book), "no PDF")
    assert kit.why and kit.programs == {} and kit.furniture == []
    setter = designkit.Typesetter(d, kit)
    assert {font for font, _chars in setter.runs("body", "A vorl")} == {"named"}


@pytest.mark.parametrize("as_text", [True, False])
def test_a_picture_is_drawn_again_only_when_every_purchasers_line_is_text_in_the_pdf(tmp_path, as_text):
    stamp = "Copy for reader@example.invalid"
    book = synth.designed_book(stamp=stamp)
    cal, pdf = synth.stored_design(tmp_path, book, ground=synth.ground_picture(), band=True, unseen=None if as_text else stamp)
    d = design.read(cal, paths.stream_dir(tmp_path, book.book))
    kit = take(tmp_path, cal, pdf, d)
    kinds = sorted(drawn.item.kind for drawn in kit.furniture)
    if as_text:
        assert kinds == ["image", "image", "shape", "shape"] and kit.furniture_refused == {}
    else:
        # Read by the extraction but not text in the PDF: it may be in the picture's pixels.
        assert kinds == ["shape", "shape"] and kit.furniture_refused
        assert all("purchaser's line" in why for why in kit.furniture_refused.values())


def stored_answers(root, cal) -> None:
    """Every passage of the book sorted as a rule anyone may read."""
    requests = sorting.build_requests(cal)
    home = paths.sort_dir(root, cal.book.book, sorting.version(), "m")
    store.write_jsonl(home / "requests.jsonl", requests)
    groups = lambda r: [{"passages": list(sorting.numbered(r)), "sentences": [], "kind": "rule", "reader": "anyone"}]  # noqa: E731
    store.write_jsonl(home / "raw.jsonl", [RawTagResult(request_id=r.request_id, model="m", prompt_version=sorting.version(), payload={"groups": groups(r)}) for r in requests])
    store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests)})


def test_export_lays_out_plain_by_default_and_in_the_book_design_when_asked(tmp_path, monkeypatch):
    book = synth.designed_book()
    cal, _pdf = synth.stored_design(tmp_path, book, ground=synth.ground_picture(), band=True)
    stored_answers(tmp_path, cal)
    report = lambda tag="": store.read_json(paths.srd_dir(tmp_path, book.book) / f"{book.book}-player{tag}.report.json")  # noqa: E731
    export = ["--data-dir", str(tmp_path), "export", "--book", book.book, "--kind", "player", "--name", "vorl-player"]
    monkeypatch.delenv(paths.PDF_DIR_ENV, raising=False)
    assert cli.main(export) == cli.EXIT_OK
    plain = report()
    assert plain["layout"] == "plain" and plain["columns"] == 1 and "design" not in plain
    # The book's design, the PDF found in the folder the environment names; its files are named for it, beside the plain ones.
    monkeypatch.setenv(paths.PDF_DIR_ENV, str(tmp_path / "_pdfs"))
    assert cli.main([*export, "--layout", "book"]) == cli.EXIT_OK
    styled = report("-book")
    assert styled["layout"] == "book" and styled["columns"] == 2 and styled["fonts_no_step_chose"] == []
    assert styled["kit"]["furniture_drawn"] == 4 and styled["design"]["columns"] == 2 and styled["art"] == "none"
    assert (paths.exports_dir(tmp_path) / "vorl-player.pdf").is_file() and report()["layout"] == "plain"
    assert store.read_json(paths.exports_dir(tmp_path) / "vorl-player.json")["layout"] == {"design": "book", "art": "none", "furniture": True, "columns": None}
    # Each book's own PDF, as the service gives it.
    monkeypatch.delenv(paths.PDF_DIR_ENV)
    assert cli.main([*export, "--layout", '{"design": "book", "furniture": false}', "--pdfs", json.dumps({book.book: str(_pdf)})]) == cli.EXIT_OK
    assert report("-book-bare")["kit"]["pdf"] is True and report("-book-bare")["furniture"] is False
    # No PDF to take from: the design is still read, set in named fonts, with no furniture and type that reads on the bare page, and the build says it is short.
    assert cli.main([*export, "--layout", "book"]) == cli.EXIT_GATE
    bare = report("-book")
    assert bare["layout"] == "book" and bare["kit"]["pdf"] is False and bare["kit"]["furniture_drawn"] == 0 and bare["layout_short"] is True
    assert bare["design"]["types"]["head"]["colour"] == "#000000"


def test_export_refuses_settings_a_book_has_no_data_for_and_writes_nothing(tmp_path, capsys):
    book = synth.designed_book()
    cal, _pdf = synth.stored_design(tmp_path, book)
    stored_answers(tmp_path, cal)
    export = ["--data-dir", str(tmp_path), "export", "--book", book.book, "--kind", "player", "--name", "vorl-refused"]
    assert cli.main([*export, "--layout", '{"art": "kept"}']) == cli.EXIT_REFUSED
    assert "its pictures are not cropped for this extraction" in capsys.readouterr().out
    (paths.stream_dir(tmp_path, book.book) / "style.json").unlink()
    assert cli.main([*export, "--layout", "book"]) == cli.EXIT_REFUSED
    assert "its design is not read" in capsys.readouterr().out
    assert not (paths.exports_dir(tmp_path) / "vorl-refused.json").exists() and not list(paths.srd_dir(tmp_path, book.book).glob("*.pdf"))
    with pytest.raises(SystemExit):
        cli.main([*export, "--layout", '{"design": "book", "frames": 2}'])


def test_the_preview_command_cuts_as_export_does_and_draws_the_first_pages_beside_the_books(tmp_path, monkeypatch):
    monkeypatch.delenv(paths.PDF_DIR_ENV, raising=False)
    book = synth.designed_book()
    cal, pdf = synth.stored_design(tmp_path, book)
    preview = ["--data-dir", str(tmp_path), "preview", "--book", book.book, "--kind", "player", "--pages", "2", "--name", "tab"]
    assert cli.main([*preview, "--layout", "book"]) == cli.EXIT_REFUSED, "no sort run and no readings: nothing to cut by"
    stored_answers(tmp_path, cal)
    assert cli.main([*preview, "--layout", "book", "--pdfs", json.dumps({book.book: str(pdf)})]) == cli.EXIT_OK
    home = paths.srd_dir(tmp_path, book.book) / "preview" / "tab"
    said = store.read_json(home / "preview.json")
    assert said["pages"] == ["page-1.png", "page-2.png"] and all(x and (home / x).is_file() for x in said["sources"])
    assert said["clean"] is True and said["layout"]["design"] == "book" and said["kind"] == "player" and 0 < said["nodes"] <= said["of"]
    assert cli.main([*preview, "--layout", "book"]) == cli.EXIT_OK
    said = store.read_json(home / "preview.json")
    assert said["short"] is True and said["clean"] is False and said["sources"] == [None, None], "no PDF: the design is drawn without its loan, as the build would report"


def test_a_redacted_build_is_refused_a_layout_and_a_preview(tmp_path, capsys):
    from ttrpg_extract import sorting

    book = synth.designed_book()
    cal, _pdf = synth.stored_design(tmp_path, book)
    stored_answers(tmp_path, cal)
    redacted = json.dumps({**sorting.PRESETS["srd"].recipe.settings(), "redact": True})
    asked = ["--data-dir", str(tmp_path), "export", "--book", book.book, "--kind", "custom", "--settings", redacted, "--name", "hidden"]
    assert cli.main([*asked, "--layout", "book"]) == cli.EXIT_REFUSED
    assert "Markdown only" in capsys.readouterr().out and not (paths.exports_dir(tmp_path) / "hidden.json").exists()
    shown = ["--data-dir", str(tmp_path), "preview", "--book", book.book, "--kind", "custom", "--settings", redacted]
    assert cli.main(shown) == cli.EXIT_REFUSED and "no pages to preview" in capsys.readouterr().out


def test_export_and_preview_cut_by_subjects_alike_in_the_books_design(tmp_path, monkeypatch):
    from ttrpg_extract import sorting

    monkeypatch.delenv(paths.PDF_DIR_ENV, raising=False)
    book = synth.designed_book()
    cal, pdf = synth.stored_design(tmp_path, book)
    stored_answers(tmp_path, cal)
    held = paths.stream_dir(tmp_path, book.book) / "document.json"
    record = store.read_json(held)
    pages = sorted({b.spans[0].page for b in cal.flow})
    record["bookmarks"] = [{"level": 1, "title": "Grey Vorls" if n == pages[0] else f"Part {n}", "page": n} for n in pages]  # a bookmark names what no heading does
    store.write_json(held, record)
    settings = sorting.PRESETS["player"].recipe.settings()
    narrow = {**settings, "subjects": ["grey vorls"]}  # the first page's section of six, named by its bookmark only
    common = ["--data-dir", str(tmp_path), "--book", book.book, "--layout", "book", "--pdfs", json.dumps({book.book: str(pdf)})]
    printed = {}
    for name, asked in (("whole", settings), ("narrow", narrow)):
        assert cli.main([common[0], common[1], "export", *common[2:], "--kind", "custom", "--settings", json.dumps(asked), "--name", name]) == cli.EXIT_OK
        printed[name] = store.read_json(paths.exports_dir(tmp_path) / f"{name}.json")["books"][book.book]["printed"]
        assert cli.main([common[0], common[1], "preview", *common[2:], "--kind", "custom", "--settings", json.dumps(asked), "--name", name]) == cli.EXIT_OK
        assert store.read_json(paths.srd_dir(tmp_path, book.book) / "preview" / name / "preview.json")["of"] == printed[name], "the preview cuts as the build does"
    assert 0 < printed["narrow"] < printed["whole"], "subjects reach the cut through export and preview both"


def _stream(tmp_path, runs_by_page, styles):
    """A stored stream of the runs given: page -> [(x0, top, x1, bottom, text, style)]."""
    out = tmp_path / "stream"
    out.mkdir()
    fonts = {s["font"]: {"embedded": True} for s in styles}
    (out / "document.json").write_text(json.dumps({"styles": styles, "fonts": fonts}), encoding="utf-8")
    for page, runs in runs_by_page.items():
        (out / f"page-{page:04d}.json").write_text(json.dumps({"page": page, "text": [list(r) for r in runs]}), encoding="utf-8")
    return out


def test_words_the_book_sets_in_another_font_inside_a_paragraph_are_spans_of_that_font(tmp_path):
    b = synth.BookBuilder()
    para = b.text("The Vorl bites for 1d10 damage.")
    built = b.build()
    cal = design.Calibration(built, synth.profile_for(built))  # type: ignore[attr-defined]
    styles = [{"font": "Body-Medium", "size": 10.0}, {"font": "Body-Bold", "size": 10.0}]
    x0, top = para.bbox.x0, para.bbox.top
    stream_dir = _stream(tmp_path, {1: [(x0, top, x0 + 30, top + 9, "The ", 0), (x0 + 30, top, x0 + 60, top + 9, "Vorl", 1), (x0 + 60, top, x0 + 120, top + 9, " bites for ", 0), (x0 + 120, top, x0 + 140, top + 9, "1d10", 1), (x0 + 140, top, x0 + 190, top + 9, " damage.", 0), (x0 + 190, top, x0 + 200, top + 9, "zz", 1)]}, styles)
    d = design.Design(book="synth", extraction=cal.book.extraction_id, pdf_sha256="", page=(612.0, 792.0), frames={0: (54, 54, 558, 738)}, columns=1, gutter=0, leading=1.2, spacing=4, justified=False, types={"body": design.Type("Body-Medium", 10.0, "#000000")})
    nodes = srd.compose(cal).nodes
    spans, counts = designkit.emphasis(d, stream_dir, nodes, cal)
    (node,) = [n for n in nodes if n.block_id == para.id]
    assert [node.text[s:e] for s, e, _f in spans[node.id]] == ["Vorl", "1d10"]
    assert {f for _s, _e, f in spans[node.id]} == {"Body-Bold"}
    assert counts == {"found": 2, "not found": 1}  # a run its node does not hold is counted, not guessed


def test_the_measure_is_the_width_the_books_own_line_breaks_agree_with(tmp_path):
    helv = pymupdf.Font("helv")
    words = "the vorl bites and the moss grows over every stone in the pit".split()
    # Lines filled greedily to 150 points in this font: each says the measure is at least its width, and less than it with the next word.
    lines, line = [], []
    for w in words * 40:
        if line and helv.text_length(" ".join([*line, w]), fontsize=10) > 150:
            lines.append(" ".join(line))
            line = []
        line.append(w)
    b = synth.BookBuilder()
    runs, k = {}, 0
    while k + 6 <= len(lines):
        para = b.add(" ".join(lines[k : k + 6]), height=6 * 12.0)
        for n in range(6):
            top = para.bbox.top + n * 12
            runs.setdefault(para.page, []).append((para.bbox.x0, top, para.bbox.x0 + 140, top + 9, lines[k + n] + " ", 0))
        k += 6
    built = b.build()
    cal = design.Calibration(built, synth.profile_for(built))  # type: ignore[attr-defined]
    stream_dir = _stream(tmp_path, runs, [{"font": "Helv", "size": 10.0}])
    d = design.Design(book="synth", extraction=cal.book.extraction_id, pdf_sha256="", page=(612.0, 792.0), frames={0: (54, 54, 558, 738)}, columns=1, gutter=0, leading=1.2, spacing=4, justified=False, types={"body": design.Type("Helv", 10.0, "#000000")})
    kit = designkit.Kit(None, programs={"Helv": [designkit.Program("Helv", "x", helv.buffer, "bhelv")]})
    fitted = designkit.measure(d, kit, stream_dir, cal)
    assert fitted is not None
    width, counted, wrong, longest_line = fitted
    assert wrong == 0 and counted >= 50
    longest = max(helv.text_length(t, fontsize=10) for t in lines[:k])
    one_more = min(helv.text_length(f"{a} {c.split()[0]}", fontsize=10) for a, c in zip(lines[:k], lines[1:k]))
    assert longest <= width < one_more
