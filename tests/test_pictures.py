"""Pictures cropped from the book's PDF (D107): the crop is the picture's box,
a purchaser's line inside it is painted out, a PDF of another book or a page
of another size gets no crop, and what was written is found again by digest.
The PDF is made here; no book is read."""

from __future__ import annotations

import json
import math

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pypdfium2")

from synth import FINGERPRINT, PAGE_H, PAGE_W, BookBuilder, profile_for  # noqa: E402

from ttrpg_extract import gates, pictures  # noqa: E402
from ttrpg_extract.calibration import Calibration  # noqa: E402
from ttrpg_extract.models import BBox, BookBlocks  # noqa: E402

RUNNING = "Sold to a synthetic reader, order no"
PAGES = (
    "Vaulting lets a roller hop over a low gribble wall.",
    "A walker may tumble past one snibbet in each round.",
    "The brindle leap carries a roller across a narrow ditch.",
    "Quorling is the trade of the folk of the salt marsh.",
)
FOOT = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
ART = BBox(x0=0.0, top=PAGE_H - 200.0, x1=300.0, bottom=PAGE_H - 2.0)  # a picture that runs to the page's foot, over the stamp


def book():
    b = BookBuilder()
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PAGES[n])
        b.add(f"{RUNNING} {n}", "page_footer", furniture=True, bbox=FOOT)
    art = b.add("", "picture", bbox=ART)
    built = b.build()
    return Calibration(built, profile_for(built)), art


def pdf(path, pages=4, width=PAGE_W, title=FINGERPRINT.title):
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page(width=width, height=PAGE_H)
        if n == pages - 1:
            page.draw_rect(pymupdf.Rect(ART.x0, ART.top, ART.x1, ART.bottom), color=None, fill=(0.2, 0.4, 0.8))
        page.insert_text((FOOT.x0 + 1, FOOT.bottom - 1), f"{RUNNING} {n}", fontsize=5)
    doc.set_metadata({"title": title})
    doc.save(str(path))
    doc.close()
    return path


def test_a_picture_is_cropped_to_its_box_and_the_purchasers_line_in_it_is_painted_out(tmp_path):
    cal, art = book()
    assert gates.stamp_lines(cal) and art.page == 4
    made, why = pictures.crop_all(cal, pdf(tmp_path / "book.pdf"), [(art.id,)], tmp_path)
    assert why == "" and len(made) == 1
    shot = made[0]
    assert shot.file == pictures.file_of(art.id) and shot.dpi == pictures.DPI and shot.painted >= 1
    scale = pictures.DPI / 72  # the crop takes every pixel the box touches
    assert shot.px == (math.ceil(ART.x1 * scale) - math.floor(ART.x0 * scale), math.ceil(ART.bottom * scale) - math.floor(ART.top * scale))
    from PIL import Image

    image = Image.open(tmp_path / shot.file).convert("RGB")
    # The art is blue; where the stamp was printed, the crop is the page's white.
    assert image.getpixel((int(250 * scale), int(50 * scale))) == (51, 102, 204)
    stamp_x, stamp_y = int((FOOT.x0 + 20) * scale), int((FOOT.top + 3 - ART.top) * scale)
    assert image.getpixel((stamp_x, stamp_y)) == (255, 255, 255)
    # What was written is found again by its digest, and a changed file is not linked.
    again = pictures.stored(tmp_path, cal.book.extraction_id, [(art.id,)], "no PDF")
    assert again == made
    from ttrpg_extract import sourcedoc

    record = json.loads((tmp_path / "assets" / pictures.RECORD).read_text(encoding="utf-8"))
    assert record["profile"] == sourcedoc.profile_digest(cal), "the record names the profile the purchaser's lines were found with (D153)"
    (tmp_path / shot.file).write_bytes(b"not the crop")
    lost = pictures.stored(tmp_path, cal.book.extraction_id, [(art.id,)], "no PDF")
    assert lost[0].file is None and lost[0].why == "no PDF"
    assert pictures.stored(tmp_path, "another extraction", [(art.id,)], "no PDF")[0].file is None


def test_a_pdf_of_another_book_or_a_page_of_another_size_gets_no_crop(tmp_path):
    cal, art = book()
    made, why = pictures.crop_all(cal, pdf(tmp_path / "short.pdf", pages=3), [(art.id,)], tmp_path)
    assert made == () and "not the one the book was extracted from" in why
    made, why = pictures.crop_all(cal, pdf(tmp_path / "wide.pdf", width=PAGE_W + 40), [(art.id,)], tmp_path)
    assert why == "" and made[0].file is None and made[0].why.startswith("no crop: the PDF page is")


def test_the_pdf_is_found_by_the_name_docling_recorded_only_when_one_file_has_it(tmp_path):
    shelf = tmp_path / "shelf"
    (shelf / "a").mkdir(parents=True)
    (shelf / "a" / "Book.pdf").write_bytes(b"%PDF")
    assert pictures.find_pdf(shelf, "Book.pdf") == (shelf / "a" / "Book.pdf",)
    (shelf / "b").mkdir()
    (shelf / "b" / "Book.pdf").write_bytes(b"%PDF")
    assert len(pictures.find_pdf(shelf, "Book.pdf")) == 2


def test_a_purchasers_line_that_crosses_the_pictures_edge_is_found_on_the_whole_page_and_painted(tmp_path):
    b = BookBuilder()
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PAGES[n])
        if n < 3:  # the extraction holds the stamp on three pages and missed it on the fourth
            b.add(f"{RUNNING} {n}", "page_footer", furniture=True, bbox=FOOT)
    narrow = BBox(x0=0.0, top=PAGE_H - 200.0, x1=60.0, bottom=PAGE_H - 2.0)  # the stamp runs on past its right edge
    art = b.add("", "picture", bbox=narrow)
    built = b.build()
    cal = Calibration(built, profile_for(built))
    assert gates.stamp_lines(cal)
    made, why = pictures.crop_all(cal, pdf(tmp_path / "book.pdf"), [(art.id,)], tmp_path)
    assert why == "" and made[0].file is not None and made[0].painted == 1
    from PIL import Image

    image = Image.open(tmp_path / made[0].file).convert("RGB")
    scale = pictures.DPI / 72
    # Every pixel of the crop on the stamp's line is the page's white.
    y = int((FOOT.top + 3 - narrow.top) * scale)
    assert {image.getpixel((x, y)) for x in range(int(FOOT.x0 * scale), image.size[0])} == {(255, 255, 255)}


def test_a_pdf_whose_name_holds_brackets_is_found(tmp_path):
    (tmp_path / "Book [v2].pdf").write_bytes(b"%PDF")
    (tmp_path / "Book 2.pdf").write_bytes(b"%PDF")
    assert pictures.find_pdf(tmp_path, "Book [v2].pdf") == (tmp_path / "Book [v2].pdf",)


def test_one_pdf_takes_a_copy_shelved_twice_and_refuses_two_that_differ(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "Book.pdf").write_bytes(b"%PDF same")
    assert pictures.one_pdf(tmp_path, "Book.pdf") == (tmp_path / "a" / "Book.pdf", "")
    (tmp_path / "b" / "Book.pdf").write_bytes(b"%PDF other")
    assert pictures.one_pdf(tmp_path, "Book.pdf")[0] is None and "they differ" in pictures.one_pdf(tmp_path, "Book.pdf")[1]
    assert pictures.one_pdf(tmp_path, None) == (None, "Docling recorded no file name")
    assert pictures.one_pdf(tmp_path, "Other.pdf")[0] is None


def test_a_picture_fused_across_a_spread_is_one_image_of_its_parts_side_by_side(tmp_path):
    b = BookBuilder()
    b.text(PAGES[0])
    b.page_turn()
    left = b.add("", "picture", bbox=BBox(x0=300.0, top=100.0, x1=PAGE_W, bottom=400.0))
    b.page_turn()
    right = b.add("", "picture", bbox=BBox(x0=0.0, top=120.0, x1=250.0, bottom=400.0))
    built = b.build()
    cal = Calibration(built, profile_for(built).model_copy(update={"fuse_ids": ((left.id, right.id),)}))
    doc = pymupdf.open()
    for n in range(3):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        if n == 1:
            page.draw_rect(pymupdf.Rect(300, 100, PAGE_W, 400), color=None, fill=(0.8, 0.2, 0.2))
        if n == 2:
            page.draw_rect(pymupdf.Rect(0, 120, 250, 400), color=None, fill=(0.2, 0.6, 0.2))
    doc.set_metadata({"title": FINGERPRINT.title})
    doc.save(str(tmp_path / "spread.pdf"))
    doc.close()
    made, why = pictures.crop_all(cal, tmp_path / "spread.pdf", [(left.id, right.id)], tmp_path)
    assert why == "" and len(made) == 1 and made[0].block_id == left.id and made[0].file == pictures.file_of(left.id)
    scale = pictures.DPI / 72
    (wa, ha), (wb, hb) = [p["px"] for p in made[0].parts]
    assert [p["id"] for p in made[0].parts] == [left.id, right.id]
    assert made[0].parts[0]["at"] == [0, 0] and made[0].parts[1]["at"] == [wa, round(20 * scale)]
    assert made[0].px == (wa + wb, max(ha, round(20 * scale) + hb))
    from PIL import Image

    image = Image.open(tmp_path / made[0].file).convert("RGB")
    assert image.getpixel((wa // 2, ha // 2)) == (204, 51, 51) and image.getpixel((wa + wb // 2, ha // 2)) == (51, 153, 51)
    assert image.getpixel((wa + wb // 2, 2)) == (255, 255, 255)  # above the lower part, the page's white
    # The crop is linked again for the same parts, and not for a picture made of other parts.
    assert pictures.stored(tmp_path, cal.book.extraction_id, [(left.id, right.id)], "no PDF") == made
    other = pictures.stored(tmp_path, cal.book.extraction_id, [(left.id,)], "no PDF")[0]
    assert other.file is None and "other parts" in other.why


def test_a_picture_printed_turned_is_turned_back_and_says_so(tmp_path):
    cal, art = book()
    turned = Calibration(cal.book, profile_for(cal.book), {art.id: 270})
    (shot,), why = pictures.crop_all(turned, pdf(tmp_path / "book.pdf"), [(art.id,)], tmp_path)
    scale = pictures.DPI / 72
    wide, high = math.ceil(ART.x1 * scale) - math.floor(ART.x0 * scale), math.ceil(ART.bottom * scale) - math.floor(ART.top * scale)
    assert why == "" and shot.px == (high, wide) and shot.asset()["turned"] == 270
    assert pictures.stored(tmp_path, cal.book.extraction_id, [(art.id,)], "no PDF")[0].turned == 270


def test_a_page_cut_from_a_spread_is_cropped_and_its_purchasers_line_painted(tmp_path):
    cal, art = book()
    doc = pymupdf.open()
    for n in range(4):
        page = doc.new_page(width=PAGE_W + 100, height=PAGE_H)
        page.set_cropbox(pymupdf.Rect(100, 0, PAGE_W + 100, PAGE_H))  # the right part of a spread: its box starts at x 100
        if n == 3:
            page.draw_rect(pymupdf.Rect(ART.x0, ART.top, ART.x1, ART.bottom), color=None, fill=(0.2, 0.4, 0.8))
        page.insert_text((FOOT.x0 + 1, FOOT.bottom - 1), f"{RUNNING} {n}", fontsize=5)
    doc.set_metadata({"title": FINGERPRINT.title})
    doc.save(str(tmp_path / "spread.pdf"))
    (shot,), why = pictures.crop_all(cal, tmp_path / "spread.pdf", [(art.id,)], tmp_path)
    assert why == "" and shot.file and shot.painted >= 1
    from PIL import Image

    scale = pictures.DPI / 72
    image = Image.open(tmp_path / shot.file).convert("RGB")
    assert image.getpixel((int(250 * scale), int(50 * scale))) == (51, 102, 204)
    assert image.getpixel((int((FOOT.x0 + 20) * scale), int((FOOT.top + 3 - ART.top) * scale))) == (255, 255, 255)


def test_the_pictures_a_picture_is_made_of_are_kept_beside_its_crop_as_the_pdf_holds_them(tmp_path):
    import io

    from PIL import Image

    from ttrpg_extract import stream

    cal, art = book()
    held = io.BytesIO()
    shown = Image.new("RGB", (40, 20), (255, 255, 255))
    shown.paste((255, 0, 0), (0, 0, 10, 10))  # red at its top left
    shown.save(held, "PNG")
    doc = pymupdf.open()
    for n in range(4):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        if n == 3:
            page.insert_image(pymupdf.Rect(ART.x0, ART.top, ART.x1, ART.bottom), stream=held.getvalue(), keep_proportion=False, rotate=90)
        page.insert_text((FOOT.x0 + 1, FOOT.bottom - 1), f"{RUNNING} {n}", fontsize=5)
    doc.set_metadata({"title": FINGERPRINT.title})
    doc.save(str(tmp_path / "layered.pdf"))
    out = tmp_path / "stream"
    stream.read(tmp_path / "layered.pdf", out)
    layers = stream.style(out, cal.book)["layers"]
    assert list(layers) == [art.id]
    (shot,), why = pictures.crop_all(cal, tmp_path / "layered.pdf", [(art.id,)], tmp_path, layers=layers)
    (layer,) = shot.asset()["layers"]
    assert why == "" and shot.file and layer["file"].endswith("-1.png") and layer["px"] == [20, 40], "its own pixels, turned as the page puts it"
    image = Image.open(tmp_path / layer["file"])
    assert image.mode == "RGB" and image.getpixel((1, 38)) == (255, 0, 0), "its own top left at the bottom left, as it is printed"
    assert pictures.stored(tmp_path, cal.book.extraction_id, [(art.id,)], "no PDF")[0].layers == shot.layers
    # One picture under the page that holds the whole box is that picture; the crop as printed stands beside it.
    whole = stream.style(out, cal.book)["whole"]
    assert whole == {art.id: layer["id"]}
    (taken,), _ = pictures.crop_all(cal, tmp_path / "layered.pdf", [(art.id,)], tmp_path, layers=layers, whole=whole)
    asset = taken.asset()
    assert asset["file"] == layer["file"] and asset["px"] == [20, 40] and asset["crop"]["file"] == pictures.file_of(art.id) and asset["crop"]["px"] == list(shot.px)
    again = pictures.stored(tmp_path, cal.book.extraction_id, [(art.id,)], "no PDF")[0]
    assert again.file == layer["file"] and again.crop == asset["crop"]
    # Lettering on it (text filed under it, not furniture) is not printed in the document: the crop, which shows it, stays the file.
    lettered = BookBlocks.model_validate({**cal.book.model_dump(), "blocks": [*cal.book.model_dump()["blocks"], {**art.model_dump(), "id": "#/texts/99", "label": "text", "text": "Vorl of the Gate", "parent_id": art.id}]})
    cal2 = Calibration(lettered, cal.profile)
    assert [b.id for b in cal2.lettering()] == ["#/texts/99"]
    (kept,), _ = pictures.crop_all(cal2, tmp_path / "layered.pdf", [(art.id,)], tmp_path, layers=layers, whole=whole)
    assert kept.file == pictures.file_of(art.id) and kept.crop is None and kept.layers and kept.layers[0]["id"] == layer["id"]
