"""What the PDF itself holds, stored as it is (D128).

Docling gives blocks of text and where they stand. The file says more, and
none of it needs a guess: the font, size and colour of every run of text, the
pictures as they were put in, coloured shapes, links, bookmarks, page labels
and metadata. This reads all of that once, with no model and no card, and
stores it beside the extraction:

    stream/document.json     the file, its metadata, bookmarks, labels, fonts,
                             text styles, and each picture with where it stands
    stream/page-0001.json    the runs of text, pictures, shapes and links of a page
    stream/images/<id>.jpg   each picture once, as the PDF holds it
    stream/style.json        the book's style: which text style each kind of
                             block is set in, its colours, and what repeats;
                             the tables and pictures printed turned on the
                             page, the pictures each picture block is made of,
                             and the pictures no picture block holds

The words are the PDF's and are not corrected, and a purchaser's line is among
them. A font is named and measured and never copied out: fonts are licensed
apart from the book. A mask that cuts a picture's outline is a second stream
and is not applied, so such a picture shows the ground it was cut from.

Boxes are points from the top left corner of the page's crop box, as the
blocks' are (x0, top, x1, bottom). A run of text set turned on the page (a
landscape table printed on a portrait page, with no turn in the page's own
record) is listed under the page's `turns` with how far it is turned, in
degrees counter-clockwise as the PDF measures: 270 reads down the page (D131).
A run that its clip path leaves no part of is listed under the page's
`clipped`: it is in the file and no reader sees it, as a page cut from a
spread keeps the facing page's text, clipped away (version 3).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .models import BookBlocks

VERSION = 3
"""2: the turn of each run of text, the blocks printed turned, each picture block's pictures, the pictures no picture block holds (D131)."""

SHAPES_MAX = 2000
"""Shapes listed on one page. A drawn map holds tens of thousands; the rest are counted and not listed."""

REPEATS = 0.1
"""Share of the pages a picture stands on from which it is part of the book's style and not of its content."""

GROUND = 0.8

TURNED_LETTERS = 12
"""A table or picture is said to be printed turned when at least this many of its letters are turned..."""
TURNED_SHARE = 0.8
TURNED_PAGE_LETTERS = 50
"""A page is printed on its side when at least this many letters of its own text, not of a table, picture or running line, are turned one way: two turned captions beside upright maps (12 letters) are not, a turned map's legend (59) is (D131)."""
"""...and this share of them are turned the same way: a map with one river named down the page is not turned."""
MISSED_AREA = 0.02
"""A picture smaller than this share of the page (a bullet, a rule, a corner) is not listed as missed."""
LAYER_SHARE = 0.5
"""A picture is one a picture block is made of when this share of it lies in the block, or this share of the block
lies in it and it is at most LAYER_SPILL times the block's size (art that bleeds past what the block holds)."""
LAYER_SPILL = 4.0
WHOLE_SHARE = 0.9
"""A picture block made of one picture that holds at least this share of it is that picture: it is taken whole (D131)."""
MISSED_LETTERS = 1.0
"""Letters per 1000 square points inside a picture under which it is art and not the ground of a panel of text
(measured on 103 books: below it, chapter art and illustrations; above it, the panels behind sidebars and tables)."""
"""Share of the page a repeated picture covers from which it is a background."""

Matrix = tuple[float, float, float, float, float, float]


class StreamError(ValueError):
    """The PDF cannot be read."""


def _times(a: Matrix, b: Matrix) -> Matrix:
    """`a`, then `b`."""
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


def _moved(box: tuple[float, float, float, float], m: Matrix) -> tuple[float, float, float, float]:
    left, bottom, right, top = box
    at = [(x * m[0] + y * m[2] + m[4], x * m[1] + y * m[3] + m[5]) for x in (left, right) for y in (bottom, top)]
    return min(p[0] for p in at), min(p[1] for p in at), max(p[0] for p in at), max(p[1] for p in at)


def _clipped_away(raw, obj, at: Matrix, box: Sequence[float], placed: Callable) -> bool:
    """Whether the object's clip path leaves nothing of `box` (placed): it
    stands outside the box of one of the clip's paths. A box is all that is
    looked at, so a run a curved clip hides is not found."""
    clip = raw.FPDFPageObj_GetClipPath(obj)
    if not clip:
        return False
    for i in range(raw.FPDFClipPath_CountPaths(clip)):
        xs, ys = [], []
        for j in range(raw.FPDFClipPath_CountPathSegments(clip, i)):
            segment = raw.FPDFClipPath_GetPathSegment(clip, i, j)
            x, y = ctypes.c_float(), ctypes.c_float()
            raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
            xs.append(x.value)
            ys.append(y.value)
        if not xs:
            continue
        x0, y0, x1, y1 = placed(_moved((min(xs), min(ys), max(xs), max(ys)), at))
        if box[2] <= x0 + 0.5 or box[0] >= x1 - 0.5 or box[3] <= y0 + 0.5 or box[1] >= y1 - 0.5:
            return True
    return False


def _hex(raw, obj, get: Callable) -> str | None:
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if not get(obj, r, g, b, a) or not a.value:
        return None
    return f"#{r.value:02x}{g.value:02x}{b.value:02x}" + (f"{a.value:02x}" if a.value < 255 else "")


def objects(page, textpage, form=None, at: Matrix = (1, 0, 0, 1, 0, 0), depth: int = 0):
    """(object, the matrix its coordinates are in) for every object of a page,
    those inside forms with every form's matrix. pdfium gives a nested
    object's box in its own form's measure."""
    import pypdfium2.raw as raw

    for obj in page.get_objects(max_depth=1, form=form, textpage=textpage):
        if obj.type == raw.FPDF_PAGEOBJ_FORM:
            if depth < 15:
                yield from objects(page, textpage, obj.raw, _times(obj.get_matrix().get(), at), depth + 1)
        else:
            yield obj, at


def pages(pdf_path: Path) -> int:
    import pypdfium2

    try:
        with pypdfium2.PdfDocument(str(pdf_path)) as pdf:
            return len(pdf)
    except pypdfium2.PdfiumError as error:
        raise StreamError(f"the PDF cannot be opened: {error}") from None


def read(pdf_path: Path, out: Path, say: Callable[[int, int], None] | None = None) -> dict:
    """Read the whole PDF into `out`. It is written beside and moved into
    place, so a stopped run leaves nothing that looks finished."""
    import pypdfium2
    import pypdfium2.raw as raw

    try:
        pdf = pypdfium2.PdfDocument(str(pdf_path))
    except pypdfium2.PdfiumError as error:
        raise StreamError(f"the PDF cannot be opened: {error}") from None
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    (part / "images").mkdir(parents=True)
    styles: dict[tuple, int] = {}
    letters: Counter[int] = Counter()
    fonts: dict[str, dict] = {}
    images: dict[str, dict] = {}
    shapes_left, unread, total = 0, 0, len(pdf)
    try:
        for index in range(total):
            page, n = pdf[index], index + 1
            textpage = page.get_textpage()
            left, bottom, right, top = page.get_cropbox()

            def placed(box, left=left, top=top) -> list[float]:
                return [round(box[0] - left, 2), round(top - box[3], 2), round(box[2] - left, 2), round(top - box[1], 2)]

            runs, pictures, shapes, more, turns = [], [], [], 0, []
            clipped: list[int] = []
            for obj, at in objects(page, textpage):
                try:
                    box = placed(_moved(obj.get_bounds(), at))
                except pypdfium2.PdfiumError:
                    continue  # an object with no extent
                if obj.type == raw.FPDF_PAGEOBJ_TEXT:
                    text = obj.extract()
                    if not text.strip():
                        continue
                    font, m = obj.get_font(), _times(obj.get_matrix().get(), at)
                    name = font.get_base_name() or font.get_family_name() or "?"
                    size = round(obj.get_font_size() * (m[2] ** 2 + m[3] ** 2) ** 0.5, 1)
                    if name not in fonts:
                        angle = ctypes.c_int()
                        raw.FPDFFont_GetItalicAngle(font, angle)
                        fonts[name] = {"family": font.get_family_name(), "weight": font.get_weight(), "italic": angle.value != 0, "embedded": bool(font.is_embedded), "letters": 0}
                    unseen = raw.FPDFTextObj_GetTextRenderMode(obj) == raw.FPDF_TEXTRENDERMODE_INVISIBLE
                    style = styles.setdefault((name, size, _hex(raw, obj, raw.FPDFPageObj_GetFillColor), unseen), len(styles))
                    count = sum(c.isalnum() for c in text)
                    letters[style] += count
                    fonts[name]["letters"] += count
                    turn = round(math.degrees(math.atan2(m[1], m[0])) / 90) % 4 * 90
                    if turn:
                        turns.append([len(runs), turn])
                    if _clipped_away(raw, obj, at, box, placed):
                        clipped.append(len(runs))
                    runs.append([*box, text, style])
                elif obj.type == raw.FPDF_PAGEOBJ_IMAGE:
                    ident = _picture(obj, part / "images", images)
                    if ident is None:
                        unread += 1
                        continue
                    images[ident]["at"].append([n, *box])
                    pictures.append([*box, ident])
                elif obj.type == raw.FPDF_PAGEOBJ_PATH:
                    fill, stroke = _painted(raw, obj)
                    if fill is None and stroke is None:
                        continue
                    if len(shapes) < SHAPES_MAX:
                        shapes.append([*box, fill, stroke])
                    else:
                        more += 1
            shapes_left += more
            _write(part / f"page-{n:04d}.json", {
                "page": n, "size": [round(right - left, 2), round(top - bottom, 2)], "origin": [round(left, 2), round(bottom, 2)], "rotation": page.get_rotation(),
                "text": runs, "turns": turns, "clipped": clipped, "images": pictures, "shapes": shapes, "shapes_not_listed": more, "links": _links(pdf, page, placed),
            })
            textpage.close()
            page.close()
            if say:
                say(n, total)
        document = {
            "version": VERSION,
            "pdf": {"sha256": _digest(pdf_path), "bytes": pdf_path.stat().st_size, "pages": total, "version": pdf.get_version()},
            "reader": f"pdfium {pypdfium2.version.PDFIUM_INFO}",
            "metadata": {k: v for k, v in pdf.get_metadata_dict().items() if v},
            "tagged": bool(raw.FPDFCatalog_IsTagged(pdf)),
            "labels": {str(i + 1): label for i in range(total) if (label := pdf.get_page_label(i))},
            "bookmarks": _bookmarks(pdf),
            "fonts": fonts,
            "styles": [{"font": f, "size": s, "colour": c, "invisible": unseen, "letters": letters[i]} for (f, s, c, unseen), i in styles.items()],
            "images": images,
            "shapes_not_listed": shapes_left,
            "images_not_read": unread,
        }
    finally:
        pdf.close()
    _write(part / "document.json", document)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(part, out)
    return document


def _painted(raw, obj) -> tuple[str | None, str | None]:
    """(the colour a shape is filled with, the colour it is drawn with), None where it is not."""
    mode, drawn = ctypes.c_int(), ctypes.c_int()
    if not raw.FPDFPath_GetDrawMode(obj, mode, drawn):
        return None, None
    return (_hex(raw, obj, raw.FPDFPageObj_GetFillColor) if mode.value else None, _hex(raw, obj, raw.FPDFPageObj_GetStrokeColor) if drawn.value else None)


def _picture(obj, folder: Path, images: dict[str, dict]) -> str | None:
    """Store a picture once, by its bytes, as the PDF holds it: a JPEG stays the
    same JPEG. One held as bare points is stored as a PNG of the same points.
    None for one whose bytes cannot be had: a broken picture costs the book
    that picture and nothing else."""
    import pypdfium2

    try:
        ident = picture_id(obj)
        if ident in images:
            return ident
        px = list(obj.get_px_size())
        filters = obj.get_filters(skip_simple=True)
    except (pypdfium2.PdfiumError, OSError, ValueError):
        return None
    ending = {("DCTDecode",): "jpg", ("JPXDecode",): "jp2"}.get(tuple(filters))
    entry: dict = {"file": None, "px": px, "filters": obj.get_filters(), "at": []}
    try:
        if ending:
            name = f"{ident}.{ending}"
            (folder / name).write_bytes(bytes(obj.get_data(decode_simple=True)))
            if ending == "jpg":
                from PIL import Image

                with Image.open(folder / name) as held:
                    inks = held.mode == "CMYK"
                if inks:
                    # A CMYK JPEG's inks can be held inverted, by the file or by the PDF's own decode: what it
                    # looks like is taken from pdfium, which draws the page, and not from the file.
                    shown = obj.get_bitmap(render=False).to_pil().convert("RGB")
                    shown.thumbnail((480, 480))
                    (folder.parent / "small").mkdir(exist_ok=True)
                    shown.save(folder.parent / "small" / f"{ident}.jpg", quality=80)
                    entry["small"] = f"small/{ident}.jpg"
        else:
            name = f"{ident}.png"
            obj.get_bitmap(render=False).to_pil().save(folder / name)
        entry["file"] = f"images/{name}"
    except (pypdfium2.PdfiumError, OSError, ValueError) as error:
        entry["why"] = str(error)[:120]
    images[ident] = entry
    return ident


def _links(pdf, page, placed) -> list[list]:
    """[x0, top, x1, bottom, the page it goes to or None, the address or None] for every link."""
    import pypdfium2.raw as raw

    out, place, link = [], ctypes.c_int(0), raw.FPDF_LINK()
    while raw.FPDFLink_Enumerate(page, place, link):
        box = raw.FS_RECTF()
        if not raw.FPDFLink_GetAnnotRect(link, box):
            continue
        action = raw.FPDFLink_GetAction(link)
        dest = raw.FPDFLink_GetDest(pdf, link) or (raw.FPDFAction_GetDest(pdf, action) if action else None)
        to = raw.FPDFDest_GetDestPageIndex(pdf, dest) if dest else -1
        url = None
        if action and raw.FPDFAction_GetType(action) == raw.PDFACTION_URI:
            size = raw.FPDFAction_GetURIPath(pdf, action, None, 0)
            held = ctypes.create_string_buffer(size)
            raw.FPDFAction_GetURIPath(pdf, action, held, size)
            url = held.value.decode("utf-8", errors="replace")
        out.append([*placed((box.left, min(box.bottom, box.top), box.right, max(box.bottom, box.top))), to + 1 if to >= 0 else None, url])
    return out


def _bookmarks(pdf) -> list[dict]:
    out = []
    for mark in pdf.get_toc(max_depth=15):
        dest = mark.get_dest()
        index = dest.get_index() if dest else None
        out.append({"title": mark.get_title(), "level": mark.level, "page": index + 1 if index is not None else None})
    return out


def title(document: Mapping) -> str:
    """The PDF's own title, as its metadata gives it, without a word processor's mark; '' when it gives none worth showing."""
    said = " ".join(str(document.get("metadata", {}).get("Title", "")).split())
    said = re.sub(r"^microsoft word - |\.(docx?|indd|pdf|qxd|rtf|pages)$", "", said, flags=re.I)
    return said[:120] if len(said) > 3 and not said.lower().startswith("untitled") else ""


def file_title(pdf: Path) -> str:
    """The title a PDF file's metadata gives (`title`), read without reading a
    page, so a book is named as soon as it comes; '' when the file gives none
    or cannot be read."""
    try:
        import pypdfium2

        doc = pypdfium2.PdfDocument(str(pdf))
    except Exception:  # noqa: BLE001 - a file pdfium refuses has no title to give
        return ""
    try:
        return title({"metadata": {"Title": doc.get_metadata_value("Title") or ""}})
    except Exception:  # noqa: BLE001
        return ""
    finally:
        doc.close()


def _digest(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# The book's style


def style(out: Path, blocks: BookBlocks) -> dict:
    """Which text style each kind of block is set in, the colours of text and
    shapes, the pictures that repeat, the tables and pictures printed turned,
    and the pictures no picture block holds. Every number is counted from
    the stored stream; a style is said to belong to a kind by the letters
    that stand inside blocks of that kind."""
    document = json.loads((out / "document.json").read_text(encoding="utf-8"))
    kinds: dict[int, Counter[str]] = defaultdict(Counter)
    pages: dict[int, set[int]] = defaultdict(set)
    spots: dict[int, list] = defaultdict(list)
    held: dict[int, list] = defaultdict(list)  # the tables and pictures of a page, by id
    for block in blocks.blocks:
        label = str(getattr(block.label, "value", block.label))
        for span in block.spans:
            b = span.bbox
            spots[span.page].append((b.x0, b.top, b.x1, b.bottom, label))
            if label in ("table", "picture"):
                held[span.page].append((b.x0, b.top, b.x1, b.bottom, block.id, label))
    turned: dict[str, Counter[int]] = defaultdict(Counter)  # the letters inside each table and picture, by how they are turned
    flow: dict[int, Counter[int]] = defaultdict(Counter)  # the letters of each page's own text, not of a table, picture, or running line, by how they are turned
    places: list[tuple[int, list, str]] = []  # every picture put on a page, with the letters inside it
    total = document["pdf"]["pages"]
    again = {ident for ident, image in document["images"].items() if len({p[0] for p in image["at"]}) >= max(3, REPEATS * total)}
    layers: dict[str, list[str]] = defaultdict(list)  # each picture block's pictures, in the order they are drawn
    holds: dict[str, set[str]] = defaultdict(set)  # the pictures that hold nearly all of a picture block
    fills: Counter[str] = Counter()
    ground: Counter[str] = Counter()
    seen = apart = 0
    for path in sorted(out.glob("page-*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        n, (wide, high) = page["page"], page["size"]
        here, mine = spots.get(n, ()), held.get(n, ())
        turns = dict(page.get("turns", ()))
        inside = [0] * len(page["images"])
        for k, (x0, top, x1, bottom, text, i) in enumerate(page["text"]):
            x, y, count = (x0 + x1) / 2, (top + bottom) / 2, sum(c.isalnum() for c in text)
            pages[i].add(n)
            for a, b, c, d, ident, label in mine:
                if a - 1 <= x <= c + 1 and b - 1 <= y <= d + 1:
                    turned[ident][turns.get(k, 0)] += count
            for m, (a, b, c, d, _) in enumerate(page["images"]):
                if a <= x <= c and b <= y <= d:
                    inside[m] += count
            # The smallest block around it: a heading drawn over a picture is the heading's.
            around = [((c - a) * (d - b), k) for a, b, c, d, k in here if a - 1 <= x <= c + 1 and b - 1 <= y <= d + 1]
            kind = min(around)[1] if around else None
            if kind not in (None, "table", "picture", "page_header", "page_footer"):
                flow[n][turns.get(k, 0)] += count
            seen += count
            if kind is None:
                apart += count
            else:
                kinds[i][kind] += count
        for a, b, c, d, ident in page["images"]:
            if ident in again:
                continue
            for s in mine:
                if s[5] != "picture" or ident in layers[s[4]]:
                    continue
                spill = (c - a) * (d - b) / max(1e-6, (s[2] - s[0]) * (s[3] - s[1]))
                if _share((a, b, c, d), s[:4]) >= LAYER_SHARE or (_share(s[:4], (a, b, c, d)) >= LAYER_SHARE and spill <= LAYER_SPILL):
                    layers[s[4]].append(ident)
                    if _share(s[:4], (a, b, c, d)) >= WHOLE_SHARE:
                        holds[s[4]].add(ident)
        for (a, b, c, d, ident), letters in zip(page["images"], inside):
            area = (c - a) * (d - b)
            if area >= MISSED_AREA * wide * high and letters * 1000 < MISSED_LETTERS * area:
                caught = any(_share((a, b, c, d), s[:4]) > 0.5 for s in mine if s[5] == "picture")
                if not caught:
                    places.append((n, [round(v, 2) for v in (a, b, c, d)], ident))
        for x0, top, x1, bottom, fill, _ in page["shapes"]:
            if fill:
                part = max(0.0, min(x1, wide) - max(x0, 0)) * max(0.0, min(bottom, high) - max(top, 0)) / (wide * high or 1)
                (ground if part >= GROUND else fills)[fill] += round(part * 10000)
    styles = [
        {**s, "pages": len(pages[i]), "kinds": dict(kinds[i].most_common())}
        for i, s in enumerate(document["styles"])
    ]
    by_kind: dict[str, dict] = {}
    for kind in sorted({k for c in kinds.values() for k in c}):
        most = sorted(((c[kind], i) for i, c in kinds.items() if c[kind]), reverse=True)
        whole = sum(n for n, _ in most)
        by_kind[kind] = {"letters": whole, "set_in": [{**{k: document["styles"][i][k] for k in ("font", "size", "colour")}, "share": round(n / whole, 3)} for n, i in most[:4]]}
    repeated = []
    for ident, image in document["images"].items():
        on = {p[0] for p in image["at"]}
        if len(on) >= max(3, REPEATS * total):
            sizes = {p: json.loads((out / f"page-{p:04d}.json").read_text(encoding="utf-8"))["size"] for p in sorted(on)[:5]}
            covers = max((min(x1, sizes[p][0]) - max(x0, 0)) * (min(bottom, sizes[p][1]) - max(top, 0)) / (sizes[p][0] * sizes[p][1] or 1) for p, x0, top, x1, bottom in image["at"] if p in sizes)
            repeated.append({"id": ident, "file": image["file"], "px": image["px"], "pages": len(on), "covers": round(covers, 3), "use": "background" if covers >= GROUND else "ornament", "small": image.get("small") or _small(out, ident, image["file"])})
    missed = [
        {"page": n, "box": box, "id": ident, "file": document["images"][ident]["file"], "px": document["images"][ident]["px"], "small": document["images"][ident].get("small") or _small(out, ident, document["images"][ident]["file"], 360)}
        for n, box, ident in places if ident not in again
    ]
    tables = {ident for boxes in held.values() for *_, ident, label in boxes if label == "table"}
    turns = {ident: turn for ident, by in turned.items() if ident in tables and (turn := _way(by))}
    # A picture's own lettering does not say how it stands: a credit line or a
    # map's labels run every way over art printed upright. A picture is turned
    # only on a page whose own text is turned, the page printed on its side, and
    # not when the letters over it mostly stand another way, as a folio drawn
    # upright in the margin of a turned page does (D131).
    sideways = {n: turn for n, by in flow.items() if (turn := _way(by, TURNED_PAGE_LETTERS))}
    for n, boxes in held.items():
        for *_, ident, label in boxes:
            over = turned.get(ident)
            if label == "picture" and n in sideways and (not over or over.most_common(1)[0][0] == sideways[n]):
                turns[ident] = sideways[n]
    inks: Counter[str] = Counter()
    for s in document["styles"]:
        inks[s["colour"] or "none"] += s["letters"]
    made = {
        "version": VERSION, "extraction": blocks.extraction_id, "pdf_sha256": document["pdf"]["sha256"], "pages": total,
        "letters": seen, "letters_in_no_block": apart,
        "by_kind": by_kind,
        "styles": sorted(styles, key=lambda s: -s["letters"]),
        "fonts": dict(sorted(document["fonts"].items(), key=lambda x: -x[1]["letters"])),
        "text_colours": dict(inks.most_common()),
        "shape_colours": {c: round(n / 10000, 2) for c, n in fills.most_common(40)},
        "page_colours": {c: round(n / 10000, 2) for c, n in ground.most_common(10)},
        "repeated": sorted(repeated, key=lambda x: -x["pages"]),
        "turned": turns,
        "turned_pages": {str(n): t for n, t in sorted(sideways.items())},
        "layers": {k: v for k, v in layers.items() if v},
        "whole": _once(blocks, {k: v[0] for k, v in layers.items() if len(v) == 1 and v[0] in holds[k]}),
        "missed": missed,
        "images": len(document["images"]), "bookmarks": len(document["bookmarks"]),
    }
    _write(out / "style.json", made)
    return made


def _once(blocks: BookBlocks, whole: Mapping[str, str]) -> dict[str, str]:
    """`whole` without a picture that would be the whole of two picture blocks
    on one page: it would print twice, so each keeps its crop."""
    page = {b.id: b.page for b in blocks.blocks}
    seen = Counter((page.get(k), v) for k, v in whole.items())
    return {k: v for k, v in whole.items() if seen[(page.get(k), v)] == 1}


def _share(a: tuple, b: tuple) -> float:
    """The share of box `a` that box `b` covers."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def _small(out: Path, ident: str, file: str | None, side: int = 480) -> str | None:
    """A small image of a picture to look at: a browser shows no JPEG 2000, and a
    background is large. A PNG keeps what is clear in it; at 360 pixels a JPEG
    (a picture the extraction missed, of which a book can have hundreds)."""
    from PIL import Image

    if not file:
        return None
    name = f"{ident}.png" if side >= 480 else f"{ident}.jpg"
    try:
        with Image.open(out / file) as held:
            held.thumbnail((side, side))
            (out / "small").mkdir(exist_ok=True)
            if name.endswith(".png"):
                held.convert("RGBA" if "A" in held.getbands() else "RGB").save(out / "small" / name)
            else:
                held.convert("RGB").save(out / "small" / name, quality=80)
    except (OSError, ValueError):
        return None
    return f"small/{name}"


def _version(path: Path) -> int:
    """The version a stored file was written by, from its first bytes: the record is written with it first."""
    try:
        with path.open("rb") as held:
            head = held.read(64).decode("utf-8", "replace")
    except OSError:
        return 0
    found = re.match(r'\{"version": (\d+)', head)
    return int(found.group(1)) if found else 0


def _counted(out: Path, blocks: BookBlocks, key: str) -> dict:
    """What `style` counted under `key`; empty when the stream is not read, is
    of an older version, or was counted from another extraction."""
    path = out / "style.json"
    if _version(path) != VERSION:
        return {}
    made = json.loads(path.read_text(encoding="utf-8"))
    return dict(made.get(key, {})) if made.get("extraction") == blocks.extraction_id else {}


def turned(out: Path, blocks: BookBlocks) -> dict[str, int]:
    """Each table and picture printed turned on its page: block id -> degrees."""
    return {k: int(v) for k, v in _counted(out, blocks, "turned").items()}


def layers(out: Path, blocks: BookBlocks) -> dict[str, list[str]]:
    """Each picture block's pictures as the PDF puts them on the page, in the order they are drawn: block id -> ids."""
    return {k: list(v) for k, v in _counted(out, blocks, "layers").items()}


def placed_as(m: Matrix) -> int:
    """How a picture put on the page by matrix `m` shows there, numbered as
    EXIF numbers a photo's orientation: 1 as it is held, 2-8 mirrored or
    turned by quarter turns, 0 slanted. The picture's own right and down
    are each followed onto the page (whose down is the PDF's minus y)."""
    def way(v: tuple[float, float]) -> tuple[str, int] | None:
        if abs(v[1]) <= 1e-3 * abs(v[0]):
            return ("x", 1 if v[0] > 0 else -1)
        if abs(v[0]) <= 1e-3 * abs(v[1]):
            return ("y", 1 if v[1] > 0 else -1)
        return None

    right, down = way((m[0], -m[1])), way((-m[2], m[3]))
    return {
        (("x", 1), ("y", 1)): 1, (("x", -1), ("y", 1)): 2, (("x", -1), ("y", -1)): 3, (("x", 1), ("y", -1)): 4,
        (("y", 1), ("x", 1)): 5, (("y", 1), ("x", -1)): 6, (("y", -1), ("x", -1)): 7, (("y", -1), ("x", 1)): 8,
    }.get((right, down), 0)  # type: ignore[arg-type]


def _way(letters: Counter[int], least: int = TURNED_LETTERS) -> int:
    """How most of these letters are turned, when enough of them are, or 0."""
    if not letters:
        return 0
    turn, most = letters.most_common(1)[0]
    return turn if most >= least and most >= TURNED_SHARE * sum(letters.values()) else 0


def whole(out: Path, blocks: BookBlocks) -> dict[str, str]:
    """Each picture block that is one picture under the page, which holds nearly all of it: block id -> picture id."""
    return {k: str(v) for k, v in _counted(out, blocks, "whole").items()}


def picture_id(obj) -> str:
    """A picture's id: the digest of its bytes as the PDF holds them, as `read` names it."""
    return hashlib.sha256(bytes(obj.get_data(decode_simple=False))).hexdigest()[:16]


def finished(out: Path, blocks: Path) -> bool:
    """Whether all of it is stored by this version, and the style not counted from an extraction older than the book's."""
    style = out / "style.json"
    return (
        _version(out / "document.json") == VERSION and _version(style) == VERSION
        and blocks.exists() and style.stat().st_mtime >= blocks.stat().st_mtime
    )


def render(document: Mapping, made: Mapping) -> str:
    """Counts only."""
    held = [i for i in document["images"].values() if i["file"]]
    lines = [
        f"stream      {made['pages']} page(s), {made['letters']} letters in {len(made['styles'])} text style(s) of {len(made['fonts'])} font(s); {made['letters_in_no_block']} letters in no block of the extraction",
        f"            {made['images']} picture(s), {len(held)} stored; {len(made['repeated'])} repeat over the book; {made['bookmarks']} bookmark(s); {document['shapes_not_listed']} shape(s) counted and not listed"
        + (f"; {document['images_not_read']} picture(s) could not be read" if document["images_not_read"] else ""),
        f"            {len(made['turned'])} table(s) or picture(s) printed turned on the page; {len(made.get('turned_pages', ()))} page(s) whose text is printed turned, their text read as the extraction reads it; {len(made['missed'])} picture(s) the PDF puts on a page that no picture block holds",
    ]
    return "\n".join(lines)
