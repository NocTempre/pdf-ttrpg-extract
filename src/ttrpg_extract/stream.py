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
                             block is set in, its colours, and what repeats

The words are the PDF's and are not corrected, and a purchaser's line is among
them. A font is named and measured and never copied out: fonts are licensed
apart from the book. A mask that cuts a picture's outline is a second stream
and is not applied, so such a picture shows the ground it was cut from.

Boxes are points from the top left corner of the page's crop box, as the
blocks' are (x0, top, x1, bottom).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

from .models import BookBlocks

VERSION = 1

SHAPES_MAX = 2000
"""Shapes listed on one page. A drawn map holds tens of thousands; the rest are counted and not listed."""

REPEATS = 0.1
"""Share of the pages a picture stands on from which it is part of the book's style and not of its content."""

GROUND = 0.8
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


def _hex(raw, obj, get: Callable) -> str | None:
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if not get(obj, r, g, b, a) or not a.value:
        return None
    return f"#{r.value:02x}{g.value:02x}{b.value:02x}" + (f"{a.value:02x}" if a.value < 255 else "")


def _objects(page, textpage, form=None, at: Matrix = (1, 0, 0, 1, 0, 0), depth: int = 0):
    """(object, the matrix its coordinates are in) for every object of a page,
    those inside forms with every form's matrix. pdfium gives a nested
    object's box in its own form's measure."""
    import pypdfium2.raw as raw

    for obj in page.get_objects(max_depth=1, form=form, textpage=textpage):
        if obj.type == raw.FPDF_PAGEOBJ_FORM:
            if depth < 15:
                yield from _objects(page, textpage, obj.raw, _times(obj.get_matrix().get(), at), depth + 1)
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

            runs, pictures, shapes, more = [], [], [], 0
            for obj, at in _objects(page, textpage):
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
                "text": runs, "images": pictures, "shapes": shapes, "shapes_not_listed": more, "links": _links(pdf, page, placed),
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
        held = bytes(obj.get_data(decode_simple=False))
        ident = hashlib.sha256(held).hexdigest()[:16]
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


def _digest(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# The book's style


def style(out: Path, blocks: BookBlocks) -> dict:
    """Which text style each kind of block is set in, the colours of text and
    shapes, and the pictures that repeat. Every number is counted from the
    stored stream; a style is said to belong to a kind by the letters that
    stand inside blocks of that kind."""
    document = json.loads((out / "document.json").read_text(encoding="utf-8"))
    kinds: dict[int, Counter[str]] = defaultdict(Counter)
    pages: dict[int, set[int]] = defaultdict(set)
    spots: dict[int, list] = defaultdict(list)
    for block in blocks.blocks:
        for span in block.spans:
            b = span.bbox
            spots[span.page].append((b.x0, b.top, b.x1, b.bottom, str(getattr(block.label, "value", block.label))))
    fills: Counter[str] = Counter()
    ground: Counter[str] = Counter()
    seen = apart = 0
    for path in sorted(out.glob("page-*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        n, (wide, high) = page["page"], page["size"]
        here = spots.get(n, ())
        for x0, top, x1, bottom, text, i in page["text"]:
            x, y, count = (x0 + x1) / 2, (top + bottom) / 2, sum(c.isalnum() for c in text)
            pages[i].add(n)
            # The smallest block around it: a heading drawn over a picture is the heading's.
            around = [((c - a) * (d - b), k) for a, b, c, d, k in here if a - 1 <= x <= c + 1 and b - 1 <= y <= d + 1]
            kind = min(around)[1] if around else None
            seen += count
            if kind is None:
                apart += count
            else:
                kinds[i][kind] += count
        for x0, top, x1, bottom, fill, _ in page["shapes"]:
            if fill:
                part = max(0.0, min(x1, wide) - max(x0, 0)) * max(0.0, min(bottom, high) - max(top, 0)) / (wide * high or 1)
                (ground if part >= GROUND else fills)[fill] += round(part * 10000)
    total = document["pdf"]["pages"]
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
            repeated.append({"id": ident, "file": image["file"], "px": image["px"], "pages": len(on), "covers": round(covers, 3), "use": "background" if covers >= GROUND else "ornament", "small": _small(out, ident, image["file"])})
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
        "images": len(document["images"]), "bookmarks": len(document["bookmarks"]),
    }
    _write(out / "style.json", made)
    return made


def _small(out: Path, ident: str, file: str | None) -> str | None:
    """A small PNG of a picture to look at: a browser shows no JPEG 2000, and a background is large."""
    from PIL import Image

    if not file:
        return None
    try:
        with Image.open(out / file) as held:
            held.thumbnail((480, 480))
            (out / "small").mkdir(exist_ok=True)
            held.convert("RGBA" if "A" in held.getbands() else "RGB").save(out / "small" / f"{ident}.png")
    except (OSError, ValueError):
        return None
    return f"small/{ident}.png"


def finished(out: Path, blocks: Path) -> bool:
    """Whether all of it is stored, and the style not counted from an extraction older than the book's."""
    style = out / "style.json"
    return (out / "document.json").exists() and style.exists() and blocks.exists() and style.stat().st_mtime >= blocks.stat().st_mtime


def render(document: Mapping, made: Mapping) -> str:
    """Counts only."""
    held = [i for i in document["images"].values() if i["file"]]
    lines = [
        f"stream      {made['pages']} page(s), {made['letters']} letters in {len(made['styles'])} text style(s) of {len(made['fonts'])} font(s); {made['letters_in_no_block']} letters in no block of the extraction",
        f"            {made['images']} picture(s), {len(held)} stored; {len(made['repeated'])} repeat over the book; {made['bookmarks']} bookmark(s); {document['shapes_not_listed']} shape(s) counted and not listed"
        + (f"; {document['images_not_read']} picture(s) could not be read" if document["images_not_read"] else ""),
    ]
    return "\n".join(lines)
