"""What the PDF itself holds (D128), read from a PDF written here byte by byte."""

from __future__ import annotations

import io
import json
import os

import pytest

from ttrpg_extract import cli, paths, store, stream
from ttrpg_extract.models import BBox, Block, BookBlocks, Fingerprint, Span

pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")

PAGES = 4
TITLE = "The Book of Vorls"


def jpeg(colour=(200, 180, 150)) -> bytes:
    held = io.BytesIO()
    Image.new("RGB", (24, 32), colour).save(held, "JPEG")
    return held.getvalue()


def pdf(picture: bytes, extra: bytes = b"") -> bytes:
    """Four pages of 300 by 400 points whose crop box starts at (50, 40). On each a
    picture over the whole page; on the first a form moved by (60, 100) and
    scaled by 2 that holds text, a red bar, invisible text, and two links."""
    form = b"BT /F1 10 Tf 0.5 0 0 rg 1 0 0 1 10 20 Tm (Tumbling) Tj ET"
    ground = b"q 300 0 0 400 50 40 cm /Im1 Do Q\n"
    first = ground + b"1 0 0 rg 60 60 100 12 re f\nq 2 0 0 2 60 100 cm /Fm1 Do Q\nBT /F1 9 Tf 0 g 1 0 0 1 70 300 Tm (A vorl tumbles.) Tj ET\nBT 3 Tr /F1 9 Tf 1 0 0 1 70 280 Tm (hidden) Tj ET\n" + extra
    made: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>",
        b"<< /Type /Pages /Count %d /Kids [%s] >>" % (PAGES, b" ".join(b"%d 0 R" % (10 + i * 2) for i in range(PAGES))),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>",
        b"<< /Type /XObject /Subtype /Image /Width 24 /Height 32 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (len(picture), picture),
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /Font << /F1 3 0 R >> >> /Length %d >>\nstream\n%s\nendstream" % (len(form), form),
        b"<< /Type /Outlines /First 7 0 R /Last 7 0 R /Count 1 >>",
        b"<< /Title (Chapter of Vorls) /Parent 6 0 R /Dest [12 0 R /Fit] >>",
        b"<< /Title (%s) >>" % TITLE.encode(),
        b"<< >>",
    ]
    for i in range(PAGES):
        body = first if i == 0 else ground
        links = b" /Annots [<< /Type /Annot /Subtype /Link /Rect [70 300 150 310] /Dest [12 0 R /Fit] >> << /Type /Annot /Subtype /Link /Rect [70 200 150 210] /A << /S /URI /URI (https://tarrow.example/x) >> >>]" if i == 0 else b""
        made.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 500] /CropBox [50 40 350 440] /Contents %d 0 R%s /Resources << /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R /Fm1 5 0 R >> >> >>" % (11 + i * 2, links))
        made.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body))
    out, at = b"%PDF-1.5\n", []
    for n, body in enumerate(made, 1):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(made) + 1) + b"".join(b"%010d 00000 n \n" % x for x in at)
    return out + b"trailer\n<< /Size %d /Root 1 0 R /Info 8 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(made) + 1, table)


@pytest.fixture
def book(tmp_path):
    """(the PDF, the folder its stream goes to, the picture put in it)."""
    picture, file = jpeg(), tmp_path / "x.pdf"
    file.write_bytes(pdf(picture))
    return file, tmp_path / "book" / "stream", picture


def blocks(pages=PAGES) -> BookBlocks:
    """A heading over the text in the form and a paragraph over the other."""
    def one(n, label, box):
        return Block(id=f"#/texts/{n}", order=n, label=label, spans=(Span(page=1, bbox=BBox(x0=box[0], top=box[1], x1=box[2], bottom=box[3])),), text="x")

    return BookBlocks(book="synth", docling_version="0", fingerprint=Fingerprint(page_count=pages, title=""), page_sizes={p: (300.0, 400.0) for p in range(1, pages + 1)}, blocks=(one(0, "section_header", (20, 270, 130, 325)), one(1, "text", (15, 120, 130, 145))))


def test_text_is_stored_with_its_font_size_and_colour_where_it_stands(book):
    file, out, _ = book
    document = stream.read(file, out)
    page = json.loads((out / "page-0001.json").read_text(encoding="utf-8"))
    runs = {r[4]: r for r in page["text"]}
    say = {text: document["styles"][run[5]] for text, run in runs.items()}
    assert set(runs) == {"Tumbling", "A vorl tumbles.", "hidden"} and page["size"] == [300, 400] and page["origin"] == [50, 40]
    assert (say["Tumbling"]["font"], say["Tumbling"]["size"], say["Tumbling"]["colour"]) == ("Times-Bold", 20, "#800000"), "the form's scale counts"
    assert say["A vorl tumbles."]["size"] == 9 and say["A vorl tumbles."]["colour"] == "#000000" and not say["A vorl tumbles."]["invisible"] and say["hidden"]["invisible"]
    x0, top, x1, bottom = runs["Tumbling"][:4]  # 60 + 2 * 10 from the left of the sheet; its foot at 100 + 2 * 20 from below
    assert 29 <= x0 <= 33 and 298 <= bottom <= 310 and 12 <= bottom - top <= 24 and x1 > x0 + 60
    assert document["fonts"]["Times-Bold"]["letters"] == len("Tumbling" "Avorltumbles" "hidden")


def test_a_picture_is_kept_once_byte_for_byte_with_every_place(book):
    file, out, picture = book
    document = stream.read(file, out)
    ((ident, held),) = document["images"].items()
    assert (out / held["file"]).read_bytes() == picture and held["file"] == f"images/{ident}.jpg" and held["px"] == [24, 32]
    assert held["at"] == [[p, 0, 0, 300, 400] for p in range(1, PAGES + 1)] and len(list((out / "images").iterdir())) == 1


def test_links_bookmarks_metadata_and_shapes(book):
    file, out, _ = book
    document = stream.read(file, out)
    page = json.loads((out / "page-0001.json").read_text(encoding="utf-8"))
    assert page["links"] == [[20, 130, 100, 140, 2, None], [20, 230, 100, 240, None, "https://tarrow.example/x"]]
    assert document["bookmarks"] == [{"title": "Chapter of Vorls", "level": 0, "page": 2}] and document["metadata"]["Title"] == TITLE
    assert [(s[4], s[5]) for s in page["shapes"]] == [("#ff0000", None)] and page["shapes"][0][:4] == pytest.approx([10, 368, 110, 380], abs=1)
    assert document["pdf"]["pages"] == PAGES and len(document["pdf"]["sha256"]) == 64


def test_shapes_beyond_the_most_listed_are_counted(book, monkeypatch):
    monkeypatch.setattr(stream, "SHAPES_MAX", 0)
    file, out, _ = book
    assert stream.read(file, out)["shapes_not_listed"] == 1
    assert json.loads((out / "page-0001.json").read_text(encoding="utf-8"))["shapes_not_listed"] == 1


def test_the_style_says_what_each_kind_is_set_in_and_what_repeats(book):
    file, out, _ = book
    stream.read(file, out)
    made = stream.style(out, blocks())
    assert made["extraction"] == blocks().extraction_id
    assert [(k, v["set_in"][0]["size"], v["set_in"][0]["colour"]) for k, v in made["by_kind"].items()] == [("section_header", 20, "#800000"), ("text", 9, "#000000")]
    (ground,) = made["repeated"]
    assert (ground["use"], ground["pages"], ground["covers"]) == ("background", PAGES, 1.0) and Image.open(out / ground["small"]).size == (24, 32)
    assert made["shape_colours"] == {"#ff0000": pytest.approx(0.01, abs=0.002)} and made["letters"] == 26 and made["letters_in_no_block"] == len("hidden")


def test_a_stopped_run_leaves_nothing_that_looks_finished(book):
    file, out, _ = book

    def stop(n, of):
        if n == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        stream.read(file, out, stop)
    assert not out.exists()
    stream.read(file, out)
    assert (out / "document.json").exists() and not (out / "style.json").exists() and not out.with_name("stream.part").exists()


def test_the_command_stores_it_and_refuses_another_books_pdf(book, tmp_path, capsys):
    file, _, _ = book
    root = tmp_path / "data"
    for name, pages in (("synth", PAGES), ("longer", PAGES + 3)):
        store.save_extraction(root, name, {"origin": {"filename": "x.pdf"}}, blocks(pages).model_copy(update={"book": name}))
    words = ["--data-dir", str(root), "stream", "--pdf", str(file), "--book"]
    assert cli.main([*words, "synth"]) == 0 and stream.finished(paths.stream_dir(root, "synth"), paths.blocks_path(root, "synth"))
    said = capsys.readouterr().out
    assert "26 letters in 3 text style(s) of 1 font(s)" in said and "vorl" not in said.lower(), "counts only"
    assert cli.main([*words, "longer"]) == 2 and not paths.stream_dir(root, "longer").exists()
    (tmp_path / "no.pdf").write_bytes(b"not one")
    assert cli.main(["--data-dir", str(root), "stream", "--book", "synth", "--pdf", str(tmp_path / "no.pdf")]) == 2 and stream.finished(paths.stream_dir(root, "synth"), paths.blocks_path(root, "synth")), "what was stored stays"
    held = paths.stream_dir(root, "longer")
    held.mkdir(parents=True)
    (held / "document.json").write_text("its own", encoding="utf-8")
    assert cli.main([*words, "longer"]) == 2 and (held / "document.json").read_text(encoding="utf-8") == "its own", "another book's PDF replaces nothing"
    newer = paths.blocks_path(root, "synth").stat().st_mtime + 5
    os.utime(paths.blocks_path(root, "synth"), (newer, newer))
    assert not stream.finished(paths.stream_dir(root, "synth"), paths.blocks_path(root, "synth")), "a later extraction wants a new count"


def test_a_picture_that_cannot_be_read_costs_only_itself(book, monkeypatch):
    import pypdfium2

    def broken(*_, **__):
        raise pypdfium2.PdfiumError("no data")

    monkeypatch.setattr(pypdfium2.PdfImage, "get_data", broken)
    file, out, _ = book
    document = stream.read(file, out)
    assert document["images"] == {} and document["images_not_read"] == PAGES
    assert "4 picture(s) could not be read" in stream.render(document, stream.style(out, blocks()))


def test_text_over_a_picture_belongs_to_the_smaller_block(book):
    file, out, _ = book
    stream.read(file, out)
    over = blocks()
    ground = over.blocks[0].model_copy(update={"id": "#/pictures/0", "label": type(over.blocks[0].label)("picture"), "spans": (Span(page=1, bbox=BBox(x0=0, top=0, x1=300, bottom=400)),)})
    made = stream.style(out, over.model_copy(update={"blocks": (ground, *(b.model_copy(update={"order": b.order + 1}) for b in over.blocks))}))
    assert {k: v["letters"] for k, v in made["by_kind"].items()} == {"picture": len("hidden"), "section_header": len("Tumbling"), "text": len("Avorltumbles")}


def test_a_table_printed_turned_and_art_in_no_picture_block_are_found(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    for k in range(4):
        page.insert_text((60 + 14 * k, 30), f"Row {k} of vorls", fontsize=9, rotate=270)  # reads down the page
    page.insert_text((60, 200), "A vorl tumbles past.", fontsize=9)
    page.insert_image(pymupdf.Rect(150, 240, 290, 390), stream=jpeg(), keep_proportion=False)  # art, in no picture block
    page.insert_image(pymupdf.Rect(20, 240, 28, 248), stream=jpeg(), keep_proportion=False)  # too small to list
    page.insert_image(pymupdf.Rect(20, 300, 140, 390), stream=jpeg((20, 90, 200)), keep_proportion=False)  # art a picture block holds
    page.insert_image(pymupdf.Rect(30, 310, 80, 340), stream=jpeg((200, 20, 20)), keep_proportion=False)  # and art set over it
    doc.save(str(tmp_path / "x.pdf"))

    def one(ident, label, box):
        return Block(id=ident, order=0, label=label, spans=(Span(page=1, bbox=BBox(x0=box[0], top=box[1], x1=box[2], bottom=box[3])),), text="x")

    made = BookBlocks(book="synth", docling_version="0", fingerprint=Fingerprint(page_count=1, title=""), page_sizes={1: (300.0, 400.0)}, blocks=(
        one("#/tables/0", "table", (50, 20, 120, 140)), one("#/texts/0", "text", (55, 190, 200, 205)), one("#/pictures/0", "picture", (18, 298, 142, 392))))
    out = tmp_path / "stream"
    stream.read(tmp_path / "x.pdf", out)
    style = stream.style(out, made)
    assert json.loads((out / "page-0001.json").read_text(encoding="utf-8"))["turns"] == [[k, 270] for k in range(4)]
    assert style["turned"] == {"#/tables/0": 270} and stream.turned(out, made) == {"#/tables/0": 270}
    assert style["turned_pages"] == {}, "the page's own text stands upright"
    assert list(style["layers"]) == ["#/pictures/0"] and len(style["layers"]["#/pictures/0"]) == 2, "both pictures it is made of, in the order drawn"
    assert stream.layers(out, made) == style["layers"] and style["whole"] == {}, "a block of two pictures is not one picture"
    (missed,) = style["missed"]
    assert missed["page"] == 1 and missed["box"] == [150.0, 240.0, 290.0, 390.0] and missed["small"].endswith(".jpg") and (out / missed["small"]).is_file()
    counted = json.loads((out / "style.json").read_text(encoding="utf-8"))
    (out / "style.json").write_text(json.dumps({**counted, "extraction": "another"}), encoding="utf-8")
    assert stream.turned(out, made) == {}, "turns counted from another extraction are not used"
    (out / "style.json").write_text(json.dumps({**counted, "version": 1}), encoding="utf-8")
    assert stream.turned(out, made) == {} and not stream.finished(out, tmp_path / "x.pdf"), "a stream of an older version is read again"


@pytest.mark.parametrize(("m", "way"), [
    ((80, 0, 0, 40, 0, 0), 1), ((-80, 0, 0, 40, 0, 0), 2), ((-80, 0, 0, -40, 0, 0), 3), ((80, 0, 0, -40, 0, 0), 4),
    ((0, -80, -40, 0, 0, 0), 5), ((0, -80, 40, 0, 0, 0), 6), ((0, 80, 40, 0, 0, 0), 7), ((0, 80, -40, 0, 0, 0), 8), ((60, 60, -30, 30, 0, 0), 0),
])
def test_how_a_picture_is_put_on_the_page_is_named_as_exif_names_it(m, way):
    assert stream.placed_as(m) == way


def test_a_cmyk_picture_is_shown_as_pdfium_draws_it_and_kept_as_held(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    held = io.BytesIO()
    Image.new("CMYK", (24, 32), (0, 255, 255, 0)).save(held, "JPEG")  # red, in inks
    doc = pymupdf.open()
    doc.new_page(width=300, height=400).insert_image(pymupdf.Rect(20, 20, 200, 300), stream=held.getvalue(), keep_proportion=False)
    doc.save(str(tmp_path / "x.pdf"))
    document = stream.read(tmp_path / "x.pdf", tmp_path / "stream")
    (image,) = document["images"].values()
    assert image["file"].endswith(".jpg") and image["small"] == image["file"].replace("images/", "small/")
    r, g, b = Image.open(tmp_path / "stream" / image["small"]).getpixel((5, 5))
    assert r > 200 and g < 80 and b < 80


def test_a_picture_is_turned_with_its_page_and_not_by_its_lettering(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for turn in (0, 90):
        page = doc.new_page(width=300, height=400)
        page.insert_image(pymupdf.Rect(20, 20, 280, 200), stream=jpeg(), keep_proportion=False)
        page.insert_text((270, 190), "Drawn by Tessaly Vey", fontsize=9, rotate=90)  # a credit line up the side of the art
        for k in range(3):  # the page's own text: upright, or printed on its side
            page.insert_text((40, 300 + 14 * k) if turn == 0 else (60 + 14 * k, 380), "A vorl tumbles past the gate.", fontsize=9, rotate=turn)
        if turn:
            page.insert_text((150, 395), "361", fontsize=9)  # a folio drawn upright in the margin of a turned page
            page.insert_image(pymupdf.Rect(140, 380, 175, 398), stream=jpeg(), keep_proportion=False, overlay=False)
    doc.save(str(tmp_path / "x.pdf"))

    def one(ident, label, page, box):
        return Block(id=ident, order=0, label=label, spans=(Span(page=page, bbox=BBox(x0=box[0], top=box[1], x1=box[2], bottom=box[3])),), text="x")

    made = BookBlocks(book="synth", docling_version="0", fingerprint=Fingerprint(page_count=2, title=""), page_sizes={1: (300.0, 400.0), 2: (300.0, 400.0)}, blocks=(
        one("#/pictures/0", "picture", 1, (18, 18, 282, 202)), one("#/pictures/1", "picture", 2, (18, 18, 282, 202)),
        one("#/texts/0", "text", 1, (35, 285, 260, 335)), one("#/texts/1", "text", 2, (50, 200, 100, 385)), one("#/pictures/2", "picture", 2, (138, 378, 177, 399))))
    out = tmp_path / "stream"
    stream.read(tmp_path / "x.pdf", out)
    style = stream.style(out, made)
    assert style["turned_pages"] == {"2": 90} and style["turned"] == {"#/pictures/1": 90}, "art on an upright page stays as printed, its credit line turned or not"


def test_a_picture_that_would_be_the_whole_of_two_blocks_on_a_page_is_taken_for_neither():
    from synth import BookBuilder

    b = BookBuilder()
    one = b.add("", "picture")
    two = b.add("", "picture")
    b.page_turn()
    three = b.add("", "picture")
    built = b.build()
    assert stream._once(built, {one.id: "p1", two.id: "p1", three.id: "p1"}) == {three.id: "p1"}, "on another page it is that one's whole"


def test_a_run_drawn_outside_its_clip_is_listed_as_clipped(tmp_path):
    """A page cut from a spread keeps the facing page's text under a clip:
    stored with the rest, and listed by its index under `clipped`."""
    file = tmp_path / "x.pdf"
    file.write_bytes(pdf(jpeg(), b"q 50 40 150 200 re W n BT /F1 9 Tf 0 g 1 0 0 1 260 380 Tm (Facing) Tj ET BT /F1 9 Tf 0 g 1 0 0 1 80 150 Tm (Kept) Tj ET Q\n"))
    out = tmp_path / "book" / "stream"
    stream.read(file, out)
    page = json.loads((out / "page-0001.json").read_text(encoding="utf-8"))
    texts = [r[4] for r in page["text"]]
    clipped = {texts[i] for i in page["clipped"]}
    assert "Facing" in clipped and "Kept" not in clipped and "A vorl tumbles." not in clipped


def test_a_files_title_is_read_without_its_pages(tmp_path):
    good, bad = tmp_path / "good.pdf", tmp_path / "bad.pdf"
    good.write_bytes(pdf(jpeg()))
    bad.write_bytes(b"%PDF not a pdf")
    assert stream.file_title(good) == TITLE and stream.file_title(bad) == "" and stream.file_title(tmp_path / "gone.pdf") == ""
