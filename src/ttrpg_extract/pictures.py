"""Pictures cropped from the book's PDF for the source document (D107).

Each picture entry of the source document gets its image: the PDF page
rendered at `DPI` and cut to the picture's box from the extraction, saved as
`assets/pictures/<n>.png` beside the document. The box is Docling's; the PDF
gives only the pixels, so the crop is the same under either of the scope
proposal's options for where assets come from (R4): a crop from Docling's
box, or a crop where no image stream is found. Image streams, deduplication,
type, and colour are the asset library's (work package 5) and are not here.

A purchaser's line printed inside a picture's box is painted out of the
pixels before the crop is saved, as the audit masks a page (`audit._Pdf`):
the box of every block of the extraction that holds one, and of every line
of the PDF's text layer inside the crop that holds one. The text layer inside
the crop is then read again with the painted boxes left out; if a purchaser's
line still stands there, no image is written and the picture says why. A
line drawn as pixels, not text, cannot be seen here.

A page whose coordinates cannot be compared with the extraction's (rotated,
not at the origin, or of another size: `audit._Pdf.unusable`) gets no crop,
and neither does a PDF that is not the one the book was extracted from (page
count and title, as the audit checks).

What was written is stored beside the pictures, `assets/pictures.json`, with
the extraction it was made from, so a later run of `source` without the PDF
links the same files after checking each one's digest.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from pathlib import Path

from . import audit, gates
from .calibration import Calibration

DPI = 150
"""Pixels per inch of a crop: enough to read a map's lettering, a fifth of a full page's size at print resolution."""
FOLDER = "pictures"
RECORD = "pictures.json"
_MASK_RGB = (255, 255, 255)  # a purchaser's line is painted out in the page's own white, not the audit's grey


@dataclass(frozen=True)
class Picture:
    """What the source document says of one picture's image: its file
    (relative to the document) with digest, pixel size, and resolution, and
    how many purchaser's lines were painted out of it; or no file and why."""

    block_id: str
    file: str | None
    why: str = ""
    sha256: str = ""
    px: tuple[int, int] = (0, 0)
    dpi: int = 0
    painted: int = 0
    parts: tuple[Mapping[str, object], ...] = ()  # a picture fused across a page turn: each part's id, pixel size, and where it is set in the image
    turned: int = 0  # degrees the page prints it turned, which the image is turned back (D131)
    layers: tuple[Mapping[str, object], ...] = ()  # the pictures it is made of, each as the PDF holds it (D131)
    crop: Mapping[str, object] | None = None  # the page cut to its box, when `file` is the one picture it is (D131)

    def asset(self) -> dict[str, object]:
        if self.file is None:
            return {"file": None, "why": self.why}
        out: dict[str, object] = {"file": self.file, "sha256": self.sha256, "px": list(self.px), "dpi": self.dpi}
        if self.painted:
            out["painted"] = self.painted
        if self.parts:
            out["parts"] = [dict(p) for p in self.parts]
        if self.turned:
            out["turned"] = self.turned
        if self.layers:
            out["layers"] = [dict(x) for x in self.layers]
        if self.crop:
            out["crop"] = dict(self.crop)
        return out


def file_of(block_id: str) -> str:
    """`assets/pictures/12.png` for `#/pictures/12`."""
    return f"assets/{FOLDER}/{block_id.rsplit('/', 1)[-1]}.png"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def origin_name(docling_json: Path) -> str | None:
    """The file name Docling recorded for the PDF the book was extracted from."""
    if not docling_json.is_file():
        return None
    doc = json.loads(docling_json.read_text(encoding="utf-8"))
    name = (doc.get("origin") or {}).get("filename")
    return str(name) if name else None


def find_pdf(folder: Path, name: str) -> tuple[Path, ...]:
    """Every file under `folder` with that name, compared whole (a name may
    hold brackets, which a glob would read as a class); the caller takes one
    only when there is exactly one."""
    return tuple(sorted(p for p in folder.rglob("*") if p.name == name and p.is_file()))


def one_pdf(folder: Path, name: str | None) -> tuple[Path | None, str]:
    """(the book's PDF under `folder`, '') or (None, why none): the file with
    the name Docling recorded, when exactly one has it or when every file
    that has it holds the same bytes (one copy shelved twice)."""
    if not name:
        return None, "Docling recorded no file name"
    found = find_pdf(folder, name)
    if not found:
        return None, "no file under the folder has the name Docling recorded"
    if len(found) > 1 and len({hashlib.sha256(f.read_bytes()).digest() for f in found}) > 1:
        return None, f"{len(found)} files under the folder have the name Docling recorded and they differ"
    return found[0], ""


def _stamped_boxes(cal: Calibration, stamps: frozenset[str]) -> dict[int, list[audit.Box]]:
    """Page -> the boxes there of the extraction's blocks that hold a purchaser's line."""
    out: dict[int, list[audit.Box]] = {}
    if not stamps:
        return out
    for b in cal.book.blocks:
        if b.text and gates.stamps_in(stamps, b.text):
            for s in b.spans:
                out.setdefault(s.page, []).append((s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom))
    return out


def stamped_lines(stamps: frozenset[str], words: Sequence[audit.Word]) -> list[audit.Box]:
    """The box of every line of the page's text layer that holds a purchaser's
    line, read over the whole page, so a line that crosses a picture's edge
    is found whole."""
    if not stamps:
        return []
    return [_line_box(line) for line in audit.reading_lines(words) if gates.stamps_in(stamps, " ".join(w[1] for w in line))]


def _line_box(words: Sequence[audit.Word]) -> audit.Box:
    return (min(w[0][0] for w in words), min(w[0][1] for w in words), max(w[0][2] for w in words), max(w[0][3] for w in words))


def page_painted(cal: Calibration, pdf_path: Path, page_no: int, dpi: int = 72):
    """(the whole page drawn at `dpi` with every purchaser's line painted
    out, lines painted, '') or (None, 0, why not): the PDF must be the one the
    book was extracted from, and a page where a line holding one is left
    unpainted is not drawn. The lines are found as a crop finds them: the
    extraction's blocks that hold one, and the page's own text lines."""
    image, _, painted, why = part_painted(cal, pdf_path, page_no, None, dpi / 72.0)
    return image, painted, why


def page_part(page, box: audit.Box | None, scale: float):
    """(a PDF page's `box`, or all of it, drawn at `scale` pixels to the
    point; the box the picture holds, which is `box` to the pixel). Measured
    from the page's top left corner."""
    w, h = page.get_size()
    x0, top, x1, bottom = (0.0, 0.0, w, h) if box is None else (max(0.0, box[0]), max(0.0, box[1]), min(w, box[2]), min(h, box[3]))
    if x1 - x0 < 1 or bottom - top < 1:
        raise ValueError("the box is not on the page")
    image = page.render(scale=scale, crop=(x0, h - bottom, w - x1, top)).to_pil().convert("RGB")
    left, up = math.ceil(x0 * scale) / scale, math.ceil(top * scale) / scale
    return image, (left, up, left + image.width / scale, up + image.height / scale)


def part_painted(cal: Calibration, pdf_path: Path, page_no: int, box: audit.Box | None, scale: float):
    """(`box` of a page, or all of it, drawn with every purchaser's line on
    the page painted out; the box it holds; lines painted; '') or (None, None,
    0, why not), as `page_painted` refuses a page."""
    from PIL import ImageDraw  # lazy, with pypdfium2

    pdf = audit._Pdf(pdf_path)
    try:
        fp = cal.book.fingerprint
        if pdf.page_count != fp.page_count or pdf.title != fp.title:
            return None, None, 0, "the PDF is not the one the book was extracted from"
        size = cal.book.page_sizes.get(page_no)
        why = "the extraction holds no size for the page" if size is None else pdf.unusable(page_no, size, moved=True)
        if why:
            return None, None, 0, why
        words = pdf.words(page_no, size[1], pdf.origin(page_no))
        stamps = gates.stamp_lines(cal)
        paint = _stamped_boxes(cal, stamps).get(page_no, []) + stamped_lines(stamps, words)
        left = [w for w in words if not audit.is_covered(w[0], paint)]
        if stamps and any(gates.stamps_in(stamps, " ".join(w[1] for w in line)) for line in audit.reading_lines(left)):
            return None, None, 0, "a purchaser's line on the page could not be painted out"
        page = pdf._doc[page_no - 1]
        try:
            image, held = page_part(page, box, scale)
        finally:
            page.close()
        pad = audit.MASK_PAD
        draw = ImageDraw.Draw(image)
        for x0, top, x1, bottom in paint:
            if audit.intersect((x0 - pad, top - pad, x1 + pad, bottom + pad), held) is not None:
                draw.rectangle([math.floor((x0 - pad - held[0]) * scale), math.floor((top - pad - held[1]) * scale), math.ceil((x1 + pad - held[0]) * scale), math.ceil((bottom + pad - held[1]) * scale)], fill=_MASK_RGB)
        return image, held, len(paint), ""
    finally:
        pdf.close()


def crop_all(
    cal: Calibration, pdf_path: Path, groups: Iterable[Sequence[str]], out_dir: Path, dpi: int = DPI,
    layers: Mapping[str, Sequence[str]] | None = None, whole: Mapping[str, str] | None = None,
) -> tuple[tuple[Picture, ...], str]:
    """Crop every picture in `groups` from the PDF into
    `out_dir/assets/pictures/`, replacing what an earlier run wrote there,
    and store the record. A group is a picture entry's parts: one picture,
    or the parts of one the profile fuses across a page turn, each cropped
    and set side by side in one image, their tops as the pages print them
    (`sourcedoc.fuse`); a group with a part that has no crop has none.
    Returns the pictures and '', or no pictures and why the PDF cannot be
    used. Counts and ids only; no words of the book."""
    from PIL import ImageDraw  # lazy, with pypdfium2

    pdf = audit._Pdf(pdf_path)
    try:
        fp = cal.book.fingerprint
        if pdf.page_count != fp.page_count or pdf.title != fp.title:
            return (), (
                f"the PDF is not the one the book was extracted from: it has {pdf.page_count} page(s) and the extraction's "
                f"fingerprint has {fp.page_count}, or their titles differ"
            )
        folder = out_dir / "assets" / FOLDER
        if folder.is_dir():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        wanted = [tuple(g) for g in dict.fromkeys(tuple(g) for g in groups)]
        group_of = {pid: g for g in wanted for pid in g}
        held: dict[str, tuple[object, int]] = {}  # a part of a fused picture, cropped, until its group is whole
        failed: dict[tuple[str, ...], str] = {}
        by_page: dict[int, list[str]] = {}
        for pid in group_of:
            by_page.setdefault(cal.by_id[pid].page, []).append(pid)
        scale = dpi / 72.0
        stamps = gates.stamp_lines(cal)
        by_block = _stamped_boxes(cal, stamps)
        done: dict[tuple[str, ...], Picture] = {}

        def save(group: tuple[str, ...], cut, painted: int, parts: tuple[Mapping[str, object], ...] = ()) -> None:
            # A picture printed turned on its page (a map set landscape on a portrait page) is turned back
            # to read upright; the parts of one fused across a page turn are set as the pages print them.
            turn = cal.turned.get(group[0], 0) if len(group) == 1 else 0
            if turn:
                cut = cut.rotate((360 - turn) % 360, expand=True)
            buf = io.BytesIO()
            cut.save(buf, format="PNG")
            data = buf.getvalue()
            rel = file_of(group[0])
            (out_dir / rel).write_bytes(data)
            done[group] = Picture(group[0], rel, sha256=_digest(data), px=cut.size, dpi=dpi, painted=painted, parts=parts, turned=turn)

        reached: dict[tuple[str, ...], set[str]] = {}

        def part_done(pid: str, cut, painted: int, why: str) -> None:
            group = group_of[pid]
            if why:
                failed.setdefault(group, why)
            else:
                held[pid] = (cut, painted)
            reached.setdefault(group, set()).add(pid)
            if len(reached[group]) < len(group):
                return
            parts = [held.pop(p) for p in group if p in held]
            if group in failed:
                done[group] = Picture(group[0], None, failed[group])
            elif len(group) == 1:
                save(group, parts[0][0], parts[0][1])
            else:
                image, placed = stitch(cal, group, [c for c, _ in parts], dpi)
                save(group, image, sum(n for _, n in parts), placed)

        for page_no, pids in sorted(by_page.items()):
            size = cal.book.page_sizes.get(page_no)
            # A page cut from a spread starts where the cut is: the render and the blocks are both
            # measured from there, and the words are moved to match.
            why = "the extraction holds no size for the page" if size is None else pdf.unusable(page_no, size, moved=True)
            if why:
                for pid in pids:
                    part_done(pid, None, 0, f"no crop: {why}")
                continue
            words = pdf.words(page_no, size[1], pdf.origin(page_no))
            stamped = by_block.get(page_no, []) + stamped_lines(stamps, words)
            page = pdf._doc[page_no - 1]
            try:
                image = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
            for pid in pids:
                b = cal.by_id[pid].bbox
                box = (b.x0, b.top, b.x1, b.bottom)
                inside = [w for w in words if audit.intersect(w[0], box) is not None]
                paint = [s for s in stamped if audit.intersect(s, box) is not None]
                left = [w for w in inside if not audit.is_covered(w[0], paint)]
                if stamps and any(gates.stamps_in(stamps, " ".join(w[1] for w in line)) for line in audit.reading_lines(left)):
                    part_done(pid, None, 0, "no crop: a purchaser's line stands in the picture's box and could not be painted out")
                    continue
                piece = image.copy()
                draw = ImageDraw.Draw(piece)
                for x0, top, x1, bottom in paint:
                    pad = audit.MASK_PAD
                    draw.rectangle([math.floor((x0 - pad) * scale), math.floor((top - pad) * scale), math.ceil((x1 + pad) * scale), math.ceil((bottom + pad) * scale)], fill=_MASK_RGB)
                cut = piece.crop((math.floor(box[0] * scale), math.floor(box[1] * scale), math.ceil(box[2] * scale), math.ceil(box[3] * scale)))
                part_done(pid, cut, len({tuple(p) for p in paint}), "")
        found = _layers(cal, pdf, {g[0]: list((layers or {}).get(g[0], ())) for g in wanted if len(g) == 1}, out_dir)
        # A picture with lettering on it (text filed under it that is not furniture) is not taken whole:
        # its words are not printed in the document (D18), so the crop, which shows them, stays its file.
        lettered = {b.parent_id for b in cal.lettering()}
        pictures = tuple(
            _taken(cal, done[g], found.get(g[0], ()), None if g[0] in lettered else (whole or {}).get(g[0])) if done[g].file else done[g]
            for g in wanted
        )
        from .sourcedoc import profile_digest

        store(out_dir, cal.book.extraction_id, pictures, profile_digest(cal))
        return pictures, ""
    finally:
        pdf.close()


def _taken(cal: Calibration, cut: Picture, layers: Sequence[Mapping[str, object]], whole: str | None) -> Picture:
    """A picture with its layers; one that is a single picture under the page
    is that picture, as the PDF holds it, and its crop stands beside it: the
    picture itself is wanted, and the crop as printed is kept (D131). One
    with lettering on it is not given as `whole` (`crop_all`)."""
    one = next((x for x in layers if x["id"] == whole), None) if whole else None
    if one is None:
        return dataclasses.replace(cut, layers=tuple(layers))
    box = cal.by_id[cut.block_id].bbox
    across = box.height if cal.turned.get(cut.block_id, 0) in (90, 270) else box.width
    px = (int(one["px"][0]), int(one["px"][1]))  # type: ignore[index]
    crop = {"file": cut.file, "sha256": cut.sha256, "px": list(cut.px), "dpi": cut.dpi, **({"painted": cut.painted} if cut.painted else {})}
    return dataclasses.replace(
        cut, file=str(one["file"]), sha256=str(one["sha256"]), px=px, dpi=round(px[0] * 72 / max(across, 1e-6)), painted=0, layers=tuple(layers), crop=crop,
    )


def _layers(cal: Calibration, pdf, wanted: Mapping[str, Sequence[str]], out_dir: Path) -> dict[str, tuple[dict[str, object], ...]]:
    """Each picture's own pictures, beside its crop: a picture block is often
    one picture under lettering, or pictures set over one another, and the
    PDF holds each whole. Each is the PDF's own pixels, decoded by pdfium (a
    CMYK JPEG is not shown inverted) and turned or mirrored as the page puts
    it; one cut out by a mask, or set slanted, is drawn by pdfium as the
    page shows it, with what is clear in it. One the page prints turned is
    turned back with the crop. No words are in them. A JPEG is written as a
    JPEG, any other as a PNG (D131)."""
    from . import stream

    on: dict[int, list[str]] = {}
    for pid, idents in wanted.items():
        if idents:
            on.setdefault(cal.by_id[pid].page, []).append(pid)
    out: dict[str, tuple[dict[str, object], ...]] = {}
    for page_no, pids in sorted(on.items()):
        page = pdf._doc[page_no - 1]
        textpage = page.get_textpage()
        try:
            drawn: dict[str, object] = {}
            for obj, at in stream.objects(page, textpage):
                if obj.type != pdf._raw.FPDF_PAGEOBJ_IMAGE:
                    continue
                try:
                    ident = stream.picture_id(obj)
                    if ident in drawn or not any(ident in wanted[p] for p in pids):
                        continue
                    drawn[ident] = (alone(obj, at), obj.get_filters(skip_simple=True))
                except Exception:  # a picture pdfium cannot draw costs only itself  # noqa: BLE001
                    continue
            for pid in pids:
                made = []
                for k, ident in enumerate(wanted[pid]):
                    if ident not in drawn:
                        continue
                    image, filters = drawn[ident]  # type: ignore[misc]
                    if image.mode == "RGBA" and image.getextrema()[3][0] == 255:
                        image = image.convert("RGB")
                    turn = cal.turned.get(pid, 0)
                    if turn:
                        image = image.rotate((360 - turn) % 360, expand=True)
                    photo = image.mode == "RGB" and any(f in ("DCTDecode", "JPXDecode") for f in filters)
                    rel = file_of(pid).removesuffix(".png") + f"-{k + 1}." + ("jpg" if photo else "png")
                    buf = io.BytesIO()
                    image.save(buf, format="JPEG", quality=92) if photo else image.save(buf, format="PNG")
                    (out_dir / rel).write_bytes(buf.getvalue())
                    made.append({"id": ident, "file": rel, "sha256": _digest(buf.getvalue()), "px": list(image.size)})
                if made:
                    out[pid] = tuple(made)
        finally:
            textpage.close()
            page.close()
    return out


def alone(obj, at):
    """One picture of a page as the page shows it, and nothing else of the
    page: the PDF's own pixels decoded by pdfium (a CMYK JPEG is not shown
    inverted), turned or mirrored as the page puts it; one cut out by a mask,
    or set slanted, drawn by pdfium with what is clear in it. `at` is the
    matrix of the forms it stands in (`stream.objects`). No text of the page
    is drawn into it."""
    from PIL import Image

    from . import stream

    flips = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
             6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}
    shown = obj.get_bitmap(render=True, scale_to_original=True).to_pil()
    w, h = shown.size
    # pdfium leaves a picture's outermost pixels part clear where they fall between the page's;
    # one with clear pixels inside is cut out by a mask.
    masked = shown.mode == "RGBA" and w > 4 and h > 4 and shown.crop((2, 2, w - 2, h - 2)).getchannel("A").getextrema()[0] < 255
    way = stream.placed_as(stream._times(obj.get_matrix().get(), at))
    if not masked and way:
        shown = obj.get_bitmap(render=False).to_pil().convert("RGB")
        if way in flips:
            shown = shown.transpose(flips[way])
    return shown


def stitch(cal: Calibration, group: Sequence[str], cuts: Sequence, dpi: int):
    """(one image, each part's place in it): the parts of a picture fused
    across a page turn set side by side in order, each as high as the page
    prints it against the highest part's top, on the page's white."""
    from PIL import Image  # lazy, with pypdfium2

    scale = dpi / 72.0
    top = min(cal.by_id[p].bbox.top for p in group)
    placed: list[dict[str, object]] = []
    x = 0
    for pid, cut in zip(group, cuts):
        y = round((cal.by_id[pid].bbox.top - top) * scale)
        placed.append({"id": pid, "px": list(cut.size), "at": [x, y]})
        x += cut.size[0]
    height = max(int(p["at"][1]) + int(p["px"][1]) for p in placed)  # type: ignore[index]
    image = Image.new("RGB", (x, height), _MASK_RGB)
    for part, cut in zip(placed, cuts):
        image.paste(cut, tuple(part["at"]))  # type: ignore[arg-type]
    return image, tuple(placed)


def store(out_dir: Path, extraction: str, pictures: Sequence[Picture], profile: str = "") -> None:
    """Write the record. `profile` (`sourcedoc.profile_digest`) names the
    profile whose purchaser's lines were painted out, so a step that sends a
    crop can refuse one cut before a ruling (D153)."""
    record = {"extraction": extraction, **({"profile": profile} if profile else {}), "pictures": {p.block_id: p.asset() for p in pictures}}
    path = out_dir / "assets" / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def stored(out_dir: Path, extraction: str, groups: Iterable[Sequence[str]], why_none: str) -> tuple[Picture, ...]:
    """The pictures an earlier run wrote for this extraction, each kept only
    while its file is there with the digest the record names and it was
    made of the same parts; any other picture has no file and `why_none`."""
    path = out_dir / "assets" / RECORD
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    held: Mapping[str, Mapping[str, object]] = record.get("pictures", {}) if record.get("extraction") == extraction else {}
    out = []
    for group in dict.fromkeys(tuple(g) for g in groups):
        pid = group[0]
        a = held.get(pid)
        parts = tuple(a.get("parts", ())) if a else ()
        same = a is not None and [str(x["id"]) for x in parts] == (list(group) if len(group) > 1 else [])
        if a and a.get("file") and same:
            f = out_dir / str(a["file"])
            if f.is_file() and _digest(f.read_bytes()) == a.get("sha256"):
                kept = tuple(x for x in a.get("layers", ()) if (out_dir / str(x["file"])).is_file() and _digest((out_dir / str(x["file"])).read_bytes()) == x["sha256"])  # type: ignore[union-attr, index]
                crop = a.get("crop")
                if crop and not ((out_dir / str(crop["file"])).is_file() and _digest((out_dir / str(crop["file"])).read_bytes()) == crop["sha256"]):  # type: ignore[index]
                    crop = None
                out.append(Picture(pid, str(a["file"]), sha256=str(a["sha256"]), px=tuple(a["px"]), dpi=int(a["dpi"]), painted=int(a.get("painted", 0)), parts=parts, turned=int(a.get("turned", 0)), layers=kept, crop=crop))  # type: ignore[arg-type]
                continue
        if a and not a.get("file") and same:
            out.append(Picture(pid, None, str(a.get("why", why_none))))
            continue
        out.append(Picture(pid, None, why_none if a is None or same else "no image: the crop stored was made of other parts; crop again from the PDF"))
    return tuple(out)
