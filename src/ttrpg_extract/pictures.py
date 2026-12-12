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

    def asset(self) -> dict[str, object]:
        if self.file is None:
            return {"file": None, "why": self.why}
        out: dict[str, object] = {"file": self.file, "sha256": self.sha256, "px": list(self.px), "dpi": self.dpi}
        if self.painted:
            out["painted"] = self.painted
        if self.parts:
            out["parts"] = [dict(p) for p in self.parts]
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


def crop_all(
    cal: Calibration, pdf_path: Path, groups: Iterable[Sequence[str]], out_dir: Path, dpi: int = DPI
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
            buf = io.BytesIO()
            cut.save(buf, format="PNG")
            data = buf.getvalue()
            rel = file_of(group[0])
            (out_dir / rel).write_bytes(data)
            done[group] = Picture(group[0], rel, sha256=_digest(data), px=cut.size, dpi=dpi, painted=painted, parts=parts)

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
            why = "the extraction holds no size for the page" if size is None else pdf.unusable(page_no, size)
            if why:
                for pid in pids:
                    part_done(pid, None, 0, f"no crop: {why}")
                continue
            words = pdf.words(page_no, size[1])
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
        pictures = tuple(done[g] for g in wanted)
        store(out_dir, cal.book.extraction_id, pictures)
        return pictures, ""
    finally:
        pdf.close()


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


def store(out_dir: Path, extraction: str, pictures: Sequence[Picture]) -> None:
    record = {"extraction": extraction, "pictures": {p.block_id: p.asset() for p in pictures}}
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
                out.append(Picture(pid, str(a["file"]), sha256=str(a["sha256"]), px=tuple(a["px"]), dpi=int(a["dpi"]), painted=int(a.get("painted", 0)), parts=parts))  # type: ignore[arg-type]
                continue
        if a and not a.get("file") and same:
            out.append(Picture(pid, None, str(a.get("why", why_none))))
            continue
        out.append(Picture(pid, None, why_none if a is None or same else "no image: the crop stored was made of other parts; crop again from the PDF"))
    return tuple(out)
