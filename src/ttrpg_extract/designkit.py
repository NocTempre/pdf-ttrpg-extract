"""What the book's own PDF lends a layout in its design (D146).

`design` reads the design from what is stored. Two things it names are only
in the PDF, and are taken from it while a version is laid out and never
written anywhere but into that version's file, which lives under the data
directory:

- The font programs. A font is licensed apart from the book, so its program
  is held in memory and never stored (D128). A program is used only when the
  PDF holds it (one the PDF only names is the reader's own font), and for
  each character only when the program draws it: a subset holds the glyphs
  its pages print and no others, and some subsets keep a slot for every
  glyph with nothing in it, so each character is drawn on its own and looked
  at (`inked`). A program whose widths do not fit where the page set its own
  letters maps characters to the wrong glyphs and is not used. A character
  none of the font's programs draws is set in a named font (Times, Helvetica
  or Courier, as built into the layout engine) and counted.
- The furniture: each picture is drawn alone by pdfium (`pictures.alone`),
  so no text of the page is in it, and each shape from its own outline. No
  text object of the PDF is ever copied: running heads and folios are the
  build's own words.

The PDF must be the one the stream was read from (its digest).
"""

from __future__ import annotations

import ctypes
import hashlib
import html
import io
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from . import design as designs
from . import gates, textnorm
from .calibration import Calibration

NAMED = {"serif": ("Times", ("tiro", "tibo", "tiit", "tibi")), "sans-serif": ("Helvetica", ("helv", "hebo", "heit", "hebi")), "monospace": ("Courier", ("cour", "cobo", "coit", "cobi"))}
"""The named font each family falls back to: its name, and the layout engine's names for the clones of it the engine holds (regular, bold, italic, bold italic: Nimbus Roman, Sans and Mono).
They are given to the style sheet as faces of their own: the engine's own `serif` is another font."""
FONT_PAGES = 8
"""Pages a font's programs are looked for on: those that print most of its letters. A PDF can hold one subset a page."""
WIDTHS = (0.85, 1.2)
"""The least and most a program's width of the page's own runs may be, as a share of where the page set them, before it maps characters to the wrong glyphs."""
WIDTH_RUNS = 200
"""Runs of a font a program's widths are measured on, at most."""
_CELL, _GLYPH = 40, 20


@dataclass
class Program:
    """One font program the PDF holds, by the name the PDF gives it."""

    name: str
    digest: str
    data: bytes
    family: str  # its name in the layout's markup
    font: object = None  # the engine's font, made when first asked for
    inks: dict[str, bool] = field(default_factory=dict)  # character -> whether the program draws it
    width: float | None = None  # its median width of the page's runs, as a share of their boxes

    def engine(self):
        import pymupdf

        if self.font is None:
            self.font = pymupdf.Font(fontbuffer=self.data)
        return self.font

    def draws(self, chars: Iterable[str]) -> None:
        """Look at the characters not yet looked at (`inked`)."""
        new = [c for c in dict.fromkeys(chars) if c not in self.inks]
        if new:
            seen = inked(self.engine(), new)
            self.inks.update({c: c in seen for c in new})


@dataclass
class Drawn:
    """A piece of furniture as it is drawn: a picture's bytes, or a shape's outline and paint."""

    item: designs.Furniture
    z: int  # where it is drawn on its page, among the others
    rect: tuple[float, float, float, float] = (0, 0, 0, 0)
    image: bytes = b""
    paths: tuple[tuple[tuple[str, tuple[float, ...]], ...], ...] = ()  # subpaths: ('m'|'l'|'c'|'h', points)
    fill: tuple[float, float, float] | None = None
    stroke: tuple[float, float, float] | None = None
    fill_alpha: float = 1.0
    stroke_alpha: float = 1.0
    width: float = 1.0
    even_odd: bool = False


@dataclass
class Kit:
    pdf: Path | None
    why: str = ""  # why there is no PDF to take from
    programs: dict[str, list[Program]] = field(default_factory=dict)  # font name -> its programs, most letters first
    refused: dict[str, str] = field(default_factory=dict)  # font name -> why none of its programs is used
    furniture: list[Drawn] = field(default_factory=list)
    furniture_refused: dict[str, str] = field(default_factory=dict)  # furniture id -> why it is not drawn


def inked(font, chars: Sequence[str]) -> set[str]:
    """The characters `font` draws something for, and that the written file
    reads back as themselves: each is drawn by itself, its cell looked at and
    its text read. A program can give a character a glyph that is empty, as
    a subset that keeps every slot does; that one draws nothing. A glyph two
    characters share can be written as the other one (a subset's dash read
    back as a soft hyphen); that one does not read back. White space is
    never inked and is not asked about."""
    import pymupdf
    from PIL import Image

    asked = [c for c in dict.fromkeys(chars) if not c.isspace() and font.has_glyph(ord(c))]
    if not asked:
        return set()
    across = 32
    rows = -(-len(asked) // across)
    doc = pymupdf.open()
    page = doc.new_page(width=across * _CELL, height=rows * _CELL)
    writer = pymupdf.TextWriter(page.rect)
    for i, c in enumerate(asked):
        writer.append(((i % across) * _CELL + 10, (i // across) * _CELL + 27), c, font=font, fontsize=_GLYPH)
    writer.write_text(page)
    written = pymupdf.open("pdf", doc.tobytes())
    page = written[0]
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    read: dict[int, str] = defaultdict(str)
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                for ch in span["chars"]:
                    x, y = (ch["origin"][0] - 10) / _CELL, (ch["origin"][1] - 27) / _CELL
                    read[round(y) * across + round(x)] += ch["c"]
    found = set()
    for i, c in enumerate(asked):
        x, y = (i % across) * _CELL, (i // across) * _CELL
        if image.crop((x, y, x + _CELL, y + _CELL)).getextrema()[0] < 200 and textnorm.fold(read.get(i, "")) == textnorm.fold(c) != "":
            found.add(c)
    written.close()
    doc.close()
    return found


# --------------------------------------------------------------------------
# Taking from the PDF


def take(pdf_path: Path | None, design: designs.Design, cal: Calibration, stream_dir: Path, why: str = "", furniture: bool = True) -> Kit:
    """The font programs and (`furniture`) the furniture of `design` from the
    book's PDF; an empty kit, with why, when there is no PDF or it is not
    the one the stream was read from."""
    if pdf_path is None:
        return Kit(None, why or "no PDF was given")
    with open(pdf_path, "rb") as held:
        digest = hashlib.file_digest(held, "sha256").hexdigest()
    if digest != design.pdf_sha256:
        return Kit(None, "the PDF is not the one the stream was read from (its digest differs)")
    import pypdfium2

    kit = Kit(pdf_path)
    pdf = pypdfium2.PdfDocument(str(pdf_path))
    try:
        _fonts(pdf, design, stream_dir, kit)
        if furniture:
            _furniture(pdf, design, cal, stream_dir, kit)
    finally:
        pdf.close()
    return kit


def _letters(stream_dir: Path) -> tuple[list[dict], dict[str, Counter[int]]]:
    """(the stream's text styles, font name -> letters on each page)."""
    document = json.loads((stream_dir / "document.json").read_text(encoding="utf-8"))
    styles = document["styles"]
    on: dict[str, Counter[int]] = defaultdict(Counter)
    for path in sorted(stream_dir.glob("page-*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        for *_, text, style in page["text"]:
            on[styles[style]["font"]][int(page["page"])] += sum(c.isalnum() for c in text)
    return styles, on


def _fonts(pdf, design: designs.Design, stream_dir: Path, kit: Kit) -> None:
    import pypdfium2.raw as raw

    from . import stream

    wanted = {t.font for t in design.types.values() if t.font}
    for t in design.types.values():
        if t.font and not t.embedded:
            kit.refused[t.font] = "the PDF does not hold its program"
    wanted -= set(kit.refused)
    if not wanted:
        return
    styles, on = _letters(stream_dir)
    pages: dict[int, set[str]] = defaultdict(set)
    for name in wanted:
        for page, _ in on.get(name, Counter()).most_common(FONT_PAGES):
            pages[page].add(name)
    seen: set[int] = set()
    found: dict[str, dict[str, Program]] = defaultdict(dict)
    for number in sorted(pages):
        page = pdf[number - 1]
        textpage = page.get_textpage()
        try:
            for obj, _at in stream.objects(page, textpage):
                if obj.type != raw.FPDF_PAGEOBJ_TEXT:
                    continue
                font = obj.get_font()
                handle = ctypes.cast(font.raw, ctypes.c_void_p).value or 0
                if handle in seen:
                    continue
                seen.add(handle)
                name = font.get_base_name() or font.get_family_name() or "?"
                if name not in wanted or not font.is_embedded:
                    continue
                size = ctypes.c_size_t()
                raw.FPDFFont_GetFontData(font.raw, None, 0, ctypes.byref(size))
                if not size.value:
                    continue
                buffer = (ctypes.c_uint8 * size.value)()
                if not raw.FPDFFont_GetFontData(font.raw, buffer, size.value, ctypes.byref(size)):
                    continue
                data = bytes(buffer)
                key = hashlib.sha256(data).hexdigest()[:16]
                if key not in found[name]:
                    found[name][key] = Program(name, key, data, f"b{key[:10]}")
        finally:
            textpage.close()
            page.close()
    for name in sorted(wanted):
        held = list(found.get(name, {}).values())
        usable = []
        for program in held:
            try:
                program.engine()
            except Exception:  # a program the engine cannot read is not used  # noqa: BLE001
                continue
            usable.append(program)
        if not usable:
            kit.refused[name] = "no program of it could be read from the PDF" if not held else "the layout engine cannot read its program"
            continue
        _widths(usable, name, styles, on, stream_dir)
        good = [p for p in usable if p.width is None or WIDTHS[0] <= p.width <= WIDTHS[1]]
        if not good:
            kit.refused[name] = f"its widths do not fit where the page set its letters ({min(p.width or 0 for p in usable):.2f} of the page's)"
            continue
        kit.programs[name] = good


def _widths(programs: Sequence[Program], name: str, styles: Sequence[Mapping], on: Mapping[str, Counter[int]], stream_dir: Path) -> None:
    """Each program's median width of the page's own upright runs of its font that it draws every letter of, as a share of their boxes."""
    ratios: dict[str, list[float]] = defaultdict(list)
    for page, _ in on.get(name, Counter()).most_common(FONT_PAGES):
        held = json.loads((stream_dir / f"page-{page:04d}.json").read_text(encoding="utf-8"))
        turned = {int(k) for k, _ in held.get("turns", ())}
        for k, (x0, _top, x1, _bottom, text, style) in enumerate(held["text"]):
            if k in turned or styles[style]["font"] != name or len(text.strip()) < 8 or x1 - x0 <= 0:
                continue
            for program in programs:
                if len(ratios[program.digest]) >= WIDTH_RUNS:
                    continue
                program.draws(text)
                if all(c.isspace() or program.inks.get(c) for c in text):
                    ratios[program.digest].append(program.engine().text_length(text, fontsize=styles[style]["size"]) / (x1 - x0))
    for program in programs:
        program.width = round(median(ratios[program.digest]), 3) if ratios[program.digest] else None


def _rgb(colour: str | None) -> tuple[tuple[float, float, float] | None, float]:
    if not colour:
        return None, 1.0
    alpha = int(colour[7:9], 16) / 255 if len(colour) >= 9 else 1.0
    return tuple(int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)), alpha  # type: ignore[return-value]


def _furniture(pdf, design: designs.Design, cal: Calibration, stream_dir: Path, kit: Kit) -> None:
    """Each piece of furniture, read from a page it stands on, in the order the page draws it."""
    import pypdfium2
    import pypdfium2.raw as raw

    from . import pictures, stream

    if not design.furniture:
        return
    images_ok, why = _stamps_are_text(cal, stream_dir)
    by_page: dict[int, list[designs.Furniture]] = defaultdict(list)
    for item in design.furniture:
        if item.kind == "image" and not images_ok:
            kit.furniture_refused[item.ident] = why
            continue
        by_page[item.page].append(item)
    for number, items in sorted(by_page.items()):
        page = pdf[number - 1]
        textpage = page.get_textpage()
        left, bottom, right, top = page.get_cropbox()

        def placed(box, left=left, top=top) -> tuple[float, float, float, float]:
            return (box[0] - left, top - box[3], box[2] - left, top - box[1])

        def point(x: float, y: float, m, left=left, top=top) -> tuple[float, float]:
            return (x * m[0] + y * m[2] + m[4] - left, top - (x * m[1] + y * m[3] + m[5]))

        left_items = list(items)
        try:
            for z, (obj, at) in enumerate(stream.objects(page, textpage)):
                if not left_items:
                    break
                if obj.type not in (raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH):
                    continue
                try:
                    box = placed(stream._moved(obj.get_bounds(), at))
                except pypdfium2.PdfiumError:
                    continue
                key = tuple(round(v / designs.PLACE_ROUNDING) * designs.PLACE_ROUNDING for v in box)
                if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
                    match = next((i for i in left_items if i.kind == "image" and i.box == key), None)
                    if match is None or stream.picture_id(obj) != match.ident:
                        continue
                    try:
                        shown = pictures.alone(obj, at)
                    except Exception as error:  # noqa: BLE001
                        kit.furniture_refused[match.ident] = f"pdfium could not draw it: {str(error)[:60]}"
                        left_items.remove(match)
                        continue
                    held = io.BytesIO()
                    if shown.mode == "RGB" and any(f in ("DCTDecode", "JPXDecode") for f in obj.get_filters(skip_simple=True)):
                        shown.save(held, format="JPEG", quality=90)
                    else:
                        shown.save(held, format="PNG")
                    kit.furniture.append(Drawn(match, z, box, held.getvalue()))
                    left_items.remove(match)
                else:
                    fill, stroke = stream._painted(raw, obj)
                    match = next((i for i in left_items if i.kind == "shape" and i.box == key and i.paint == (fill, stroke)), None)
                    if match is None:
                        continue
                    m = stream._times(obj.get_matrix().get(), at)
                    paths, current = [], []
                    for k in range(raw.FPDFPath_CountSegments(obj)):
                        segment = raw.FPDFPath_GetPathSegment(obj, k)
                        x, y = ctypes.c_float(), ctypes.c_float()
                        raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
                        kind = raw.FPDFPathSegment_GetType(segment)
                        p = point(x.value, y.value, m)
                        if kind == raw.FPDF_SEGMENT_MOVETO:
                            if current:
                                paths.append(tuple(current))
                            current = [("m", p)]
                        elif kind == raw.FPDF_SEGMENT_BEZIERTO:
                            current.append(("c", p))
                        else:
                            current.append(("l", p))
                        if raw.FPDFPathSegment_GetClose(segment):
                            current.append(("h", ()))
                    if current:
                        paths.append(tuple(current))
                    mode, drawn = ctypes.c_int(), ctypes.c_int()
                    raw.FPDFPath_GetDrawMode(obj, ctypes.byref(mode), ctypes.byref(drawn))
                    width = ctypes.c_float(1.0)
                    raw.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(width))
                    scale = abs(m[0] * m[3] - m[1] * m[2]) ** 0.5
                    fill_rgb, fill_alpha = _rgb(fill)
                    stroke_rgb, stroke_alpha = _rgb(stroke)
                    kit.furniture.append(Drawn(match, z, box, paths=tuple(_cubics(p) for p in paths), fill=fill_rgb, stroke=stroke_rgb, fill_alpha=fill_alpha, stroke_alpha=stroke_alpha, width=width.value * scale, even_odd=mode.value == 1))
                    left_items.remove(match)
        finally:
            textpage.close()
            page.close()
        for item in left_items:
            kit.furniture_refused[item.ident] = "not found again on the page it was read from"
    kit.furniture.sort(key=lambda d: (d.item.parity, d.item.page != _first_page(design, d.item.parity), d.item.page, d.z))


def _first_page(design: designs.Design, parity: int) -> int:
    """The page of one side most of its furniture is read from: pieces read from it keep its order, and come first."""
    held = Counter(f.page for f in design.furniture if f.parity == parity)
    return held.most_common(1)[0][0] if held else 0


def _cubics(path: Sequence[tuple[str, tuple]]) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """A subpath with each run of three bezier points made one curve: pdfium gives a cubic's two control points and its end as three segments."""
    out: list[tuple[str, tuple[float, ...]]] = []
    held: list[tuple[float, float]] = []
    for kind, p in path:
        if kind == "c":
            held.append(p)
            if len(held) == 3:
                out.append(("c", (*held[0], *held[1], *held[2])))
                held = []
            continue
        out.append((kind, tuple(p)))
    return tuple(out)


def _stamps_are_text(cal: Calibration, stream_dir: Path) -> tuple[bool, str]:
    """Whether every purchaser's line the extraction holds is also text in
    the PDF's own stream, on every page a block holds one: then it is drawn
    as text, and no picture drawn alone holds it. A line the extraction read
    that the stream does not hold may be in a picture's pixels, so no
    picture is taken as furniture."""
    stamps = gates.stamp_lines(cal)
    if not stamps:
        return True, ""
    on = {b.page for b in cal.book.blocks if gates.stamps_in(stamps, b.text)}
    for page in sorted(on):
        path = stream_dir / f"page-{page:04d}.json"
        if not path.is_file():
            continue
        text = "\n".join(r[4] for r in json.loads(path.read_text(encoding="utf-8"))["text"])
        if not gates.stamps_in(stamps, text):
            return False, f"a purchaser's line on page {page} is not text in the PDF, so it may be in a picture"
    return True, ""


# --------------------------------------------------------------------------
# Setting text


class Typesetter:
    """The markup of the design's types: the style sheet, the programs it
    names, and each text's characters, each set in the first of its role's
    programs that draws it, else in the named font, as a span of its own.
    `counts` says how many were set in each."""

    def __init__(self, design: designs.Design, kit: Kit) -> None:
        self.design = design
        self.kit = kit
        self._named: dict[str, object] = {}

    def programs(self, role: str) -> list[Program]:
        kind = self.design.types.get(role) or self.design.types.get("body")
        return self.kit.programs.get(kind.font, []) if kind is not None else []

    @staticmethod
    def face(kind: designs.Type) -> str:
        """The engine's name for the named font a type falls back to, in its weight and slant."""
        return NAMED.get(kind.family, NAMED["serif"])[1][int(kind.bold) + 2 * int(kind.italic)]

    def named(self, kind: designs.Type):
        import pymupdf

        code = self.face(kind)
        if code not in self._named:
            self._named[code] = pymupdf.Font(code)
        return self._named[code]

    def faces(self) -> list[str]:
        """The named faces some role falls back to."""
        return sorted({self.face(k) for k in self.design.types.values()})

    def runs(self, role: str, text: str) -> list[tuple[str, str]]:
        """`text` cut into runs of (who sets it, characters): a program's family, 'named', or 'engine' for a character no named font holds either."""
        kind = self.design.types.get(role) or self.design.types.get("body") or designs.Type("", 10.0, "#000000")
        programs = self.programs(role)
        for program in programs:
            program.draws(text)
        named = self.named(kind)
        out: list[tuple[str, str]] = []
        for c in text:
            if c.isspace() and out:
                who = out[-1][0]
            else:
                who = next((p.family for p in programs if p.inks.get(c)), "")
                if not who:
                    who = "named" if c.isspace() or named.has_glyph(ord(c)) else "engine"
            if out and out[-1][0] == who:
                out[-1] = (who, out[-1][1] + c)
            else:
                out.append((who, c))
        return out

    def role(self, node) -> str:
        """The role an `srd.Node` is set in."""
        return self.design.role(node.kind, node.block_id)

    def role_class(self, role: str) -> str:
        return "r-" + role

    def text(self, role: str, text: str) -> str:
        """`text` as markup, escaped, each run its programs do not set in a span of the named font."""
        first = self.programs(role)[:1]
        out = []
        for who, chars in self.runs(role, text):
            escaped = html.escape(chars)
            if first and who == first[0].family:
                out.append(escaped)
            elif who in ("named", "engine"):
                out.append(f'<span class="n-{role}">{escaped}</span>' if first else escaped)
            else:
                out.append(f'<span style="font-family:{who}">{escaped}</span>')
        return "".join(out)

    def css(self) -> str:
        """The style sheet: a face for every program, and a class for every role."""
        d = self.design
        rules = [f"@font-face{{font-family:{p.family};src:url({p.family}.font)}}" for ps in self.kit.programs.values() for p in ps]
        rules += [f"@font-face{{font-family:n{code};src:url(n{code}.font)}}" for code in self.faces()]
        body = d.types.get("body")

        def face(role: str, kind: designs.Type) -> str:
            first = self.programs(role)[:1]
            return f"font-family:{first[0].family if first else 'n' + self.face(kind)};font-weight:normal;font-style:normal"

        if body is not None:
            rules.append(f"body{{{face('body', body)};font-size:{body.size:g}pt;line-height:{d.leading:.3f};color:{body.colour}{';text-align:justify' if d.justified else ''}}}")
            rules.append(f"p{{margin:0 0 {d.spacing:g}pt 0}}")
        for role, kind in sorted(d.types.items()):
            rules.append(f".{self.role_class(role)}{{{face(role, kind)};font-size:{kind.size:g}pt;color:{kind.colour}}}")
            rules.append(f".n-{role}{{font-family:n{self.face(kind)};font-weight:normal;font-style:normal}}")
        rules += [
            "h2{margin:10pt 0 3pt 0;text-align:left}",
            "h3{margin:7pt 0 2pt 0;text-align:left}",
            ".li{margin-left:12pt}",
            ".src{color:#888888;font-size:7pt;font-weight:normal}",
            "table{border:0.5pt solid #777777}",
            "td{border:0.5pt solid #777777;padding:1.5pt 3pt;text-align:left}",
        ]
        table = d.types.get("table")
        if table is not None:
            for name, share in (("t8", 8 / 9), ("t7", 7 / 9), ("t6", 6 / 9)):
                rules.append(f".{name}{{font-size:{table.size * share:.1f}pt}}")
        return "".join(rules)

    def archive(self):
        import pymupdf

        archive = pymupdf.Archive()
        for programs in self.kit.programs.values():
            for p in programs:
                archive.add(p.data, f"{p.family}.font")
        for code in self.faces():
            archive.add(pymupdf.Font(code).buffer, f"n{code}.font")
        return archive

    def counts(self, texts: Iterable[tuple[str, str]]) -> dict:
        """Characters by who set them, over (role, text) pairs: the role's first program, another program of its font, the named font, or the engine's own; and the characters no program drew."""
        by: Counter[str] = Counter()
        missing: Counter[str] = Counter()
        for role, text in texts:
            first = self.programs(role)[:1]
            for who, chars in self.runs(role, text):
                n = sum(1 for c in chars if not c.isspace())
                key = "font" if first and who == first[0].family else who if who in ("named", "engine") else "other_program"
                by[key] += n
                if key in ("named", "engine") and first:
                    missing.update(c for c in chars if not c.isspace())
        return {"characters": dict(by), "not_in_the_book_font": sum(missing.values()), "distinct_not_in_the_book_font": len(missing)}


# --------------------------------------------------------------------------
# Dressing the pages


@dataclass(frozen=True)
class Dressed:
    """What was drawn around the text of a written file."""

    pages: int  # pages in the design's size
    furniture: int  # pieces drawn, over all pages
    heads: int
    folios: int
    other_pages: int  # pages of another size (a table turned or widened), left bare
    feet: int = 0  # pages given the plain foot line, as a build with no furniture is


def dress(doc, design: designs.Design, kit: Kit, setter: Typesetter, heads: Mapping[int, str], first_folio: int = 1, furniture: bool = True, foot: str = "") -> Dressed:
    """Draw the furniture of each page's side under what is on it, and its
    running head and folio over it. `heads` is page -> the words of its
    running head. With no `furniture`, the page's colour and the plain foot
    line (`foot` and the page's number) under the frame, and nothing else:
    a running head and a folio are furniture too."""
    import pymupdf

    xrefs: dict[int, int] = {}
    drawn = counted_heads = counted_folios = bare = pages = feet = 0
    size = design.page
    for number, page in enumerate(doc, 1):
        upright = abs(page.rect.width - size[0]) <= 1 and abs(page.rect.height - size[1]) <= 1
        if not furniture:
            frame = design.frame(number % 2) if upright else (_FOOT_ROOM, 0.0, page.rect.width - _FOOT_ROOM, page.rect.height - _FOOT_ROOM)
            page.wrap_contents()
            line = f"{foot}   {number}" if foot else str(number)
            page.insert_text((frame[0], (frame[3] + page.rect.height) / 2 + _FOOT_SIZE / 3), line, fontsize=_FOOT_SIZE, fontname="helv", color=(0.5, 0.5, 0.5))
            feet += 1
        if not upright:
            bare += 1
            continue
        pages += 1
        # The layout leaves its own matrix in force at the end of the page: what is added under and over must not inherit it.
        page.wrap_contents()
        side = number % 2
        mine = [d for d in kit.furniture if d.item.parity == side] if furniture else []
        if design.page_colour and not any(d.item.ground for d in mine):
            ground = page.new_shape()
            ground.draw_rect(page.rect)
            ground.finish(fill=_rgb(design.page_colour)[0], color=None, width=0)
            ground.commit(overlay=False)
        for piece in reversed(mine):
            if piece.image:
                key = id(piece)
                if key in xrefs:
                    page.insert_image(pymupdf.Rect(piece.rect), xref=xrefs[key], overlay=False, keep_proportion=False)
                else:
                    xrefs[key] = page.insert_image(pymupdf.Rect(piece.rect), stream=piece.image, overlay=False, keep_proportion=False)
            else:
                shape = page.new_shape()
                for subpath in piece.paths:
                    start = last = None
                    for kind, p in subpath:
                        if kind == "m":
                            start = last = pymupdf.Point(p)
                        elif kind == "l" and last is not None:
                            shape.draw_line(last, pymupdf.Point(p))
                            last = pymupdf.Point(p)
                        elif kind == "c" and last is not None:
                            end = pymupdf.Point(p[4], p[5])
                            shape.draw_bezier(last, pymupdf.Point(p[0], p[1]), pymupdf.Point(p[2], p[3]), end)
                            last = end
                        elif kind == "h" and last is not None and start is not None and last != start:
                            shape.draw_line(last, start)
                            last = start
                shape.finish(fill=piece.fill, color=piece.stroke, width=piece.width if piece.stroke else 0, even_odd=piece.even_odd,
                             fill_opacity=piece.fill_alpha, stroke_opacity=piece.stroke_alpha, closePath=False)
                shape.commit(overlay=False)
            drawn += 1
        if not furniture:
            continue
        place = next((p for p in design.heads if p.parity == side), None)
        words = heads.get(number, "")
        if place is not None and words:
            counted_heads += _write(page, setter, "head", words, place, design.frame(side))
        place = next((p for p in design.folios if p.parity == side), None)
        if place is not None:
            counted_folios += _write(page, setter, "folio", str(first_folio + number - 1), place, design.frame(side))
    return Dressed(pages, drawn, counted_heads, counted_folios, bare, feet)


_FOOT_SIZE = 8.0
_FOOT_ROOM = 54.0  # the margin of a page turned or widened for a table, as the plain layout leaves


def _write(page, setter: Typesetter, role: str, words: str, place: designs.Place, frame: tuple[float, float, float, float]) -> int:
    """Write `words` at `place` in the role's type, each run in its program or the named font; long words are cut to the frame with an ellipsis. 1 when written."""
    import pymupdf

    kind = setter.design.types.get(role) or setter.design.types.get("body")
    if kind is None:
        return 0
    fonts = {p.family: p.engine() for p in setter.programs(role)}

    def runs(text: str):
        return [(fonts.get(who) or setter.named(kind), chars) for who, chars in setter.runs(role, text)]

    def width(text: str) -> float:
        return sum(font.text_length(chars, fontsize=kind.size) for font, chars in runs(text))

    room = (frame[2] - place.box[0]) if place.align == "left" else (place.box[2] - frame[0]) if place.align == "right" else frame[2] - frame[0]
    text = " ".join(words.split())
    while text and width(text) > room:
        cut = text.rsplit(" ", 1)[0] if " " in text else text[:-1]
        text = cut.rstrip(" ,;:") + "…" if cut != text else ""
        if text.endswith("……"):
            text = text[:-1]
    if not text:
        return 0
    wide = width(text)
    middle = (place.box[0] + place.box[2]) / 2
    x = place.box[0] if place.align == "left" else place.box[2] - wide if place.align == "right" else middle - wide / 2
    y = place.box[3] - 0.22 * kind.size
    writer = pymupdf.TextWriter(page.rect, color=designs_rgb(kind.colour))
    at = pymupdf.Point(x, y)
    for font, chars in runs(text):
        _, at = writer.append(at, chars, font=font, fontsize=kind.size)
    writer.write_text(page)
    return 1


def designs_rgb(colour: str) -> tuple[float, float, float]:
    return tuple(int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))  # type: ignore[return-value]


def fonts_in(pdf: Path) -> dict[str, int]:
    """Each font the written file draws with, by its name without a subset's tag -> pages it is on."""
    import pymupdf

    out: Counter[str] = Counter()
    with pymupdf.open(str(pdf)) as doc:
        for page in doc:
            for f in {f[3].split("+", 1)[-1] for f in page.get_fonts()}:
                out[f] += 1
    return dict(out)


def stray_fonts(found: Mapping[str, int], kit: Kit, setter: Typesetter) -> tuple[str, ...]:
    """The fonts of a written file that no step chose: neither a program the
    kit took, nor a named font. The engine draws with its own fallback when
    a glyph was missing that the programs were measured to hold."""
    chosen = set()
    for programs in kit.programs.values():
        for p in programs:
            chosen.add(str(getattr(p.engine(), "name", "")).split("+", 1)[-1])
    named = {"Nimbus Roman", "Nimbus Sans", "Nimbus Mono PS", "Nimbus Mono", "Times", "Helvetica", "Courier", "Symbol", "ZapfDingbats"}

    def known(name: str) -> bool:
        return any(name == c or name.startswith(c) or c.startswith(name) for c in chosen if c) or any(name.startswith(n) for n in named)

    return tuple(sorted(name for name in found if not known(name)))


def marks(design: designs.Design, nodes: Sequence) -> list[tuple[str, str]]:
    """(element id, words) of each heading a running head carries: the
    chapter's, as the book sets it. That is the largest size of heading that
    opens two printed sections or more, and any larger (a title set once);
    when no size opens two, every heading of the largest."""
    def size(node) -> float:
        kind = design.types.get(design.role(node.kind, node.block_id))
        return kind.size if kind is not None else 0.0

    heads = [n for n in nodes if n.kind in ("heading", "section_heading") and n.text.strip()]
    if not heads:
        return []
    counted = Counter(size(n) for n in heads)
    twice = [s for s, n in counted.items() if n >= 2]
    level = max(twice) if twice else max(counted)
    return [(n.id, n.text) for n in heads if size(n) >= level]


def text_of(design: designs.Design, nodes: Iterable) -> Iterable[tuple[str, str]]:
    """(role, text) of every node and cell, for counting who sets each character."""
    for node in nodes:
        role = design.role(node.kind, node.block_id)
        if node.kind == "table":
            for row in node.rows:
                for cell in row:
                    yield role, cell
        else:
            yield role, node.text


def kit_summary(kit: Kit) -> dict:
    return {
        "pdf": kit.pdf is not None,
        "why_no_pdf": kit.why or None,
        "fonts": {name: [{"digest": p.digest, "bytes": len(p.data), "width_on_the_page": p.width} for p in ps] for name, ps in sorted(kit.programs.items())},
        "fonts_not_used": dict(sorted(kit.refused.items())),
        "furniture_drawn": len(kit.furniture),
        "furniture_not_drawn": dict(kit.furniture_refused),
    }


def render(kit: Kit, counts: Mapping, dressed: Dressed | None, strays: Sequence[str]) -> str:
    """Counts only."""
    chars = counts.get("characters", {})
    lines = [
        "kit         " + (f"from the PDF: {sum(len(v) for v in kit.programs.values())} font program(s) of {len(kit.programs)} font(s) used, {len(kit.refused)} font(s) not; "
                          f"{len(kit.furniture)} piece(s) of furniture, {len(kit.furniture_refused)} not drawn" if kit.pdf else f"no PDF: {kit.why}; every type in a named font, no furniture"),
        f"            characters: {chars.get('font', 0)} in the book's font, {chars.get('other_program', 0)} in another program of it, {chars.get('named', 0)} in a named font, {chars.get('engine', 0)} left to the engine; "
        f"{counts.get('distinct_not_in_the_book_font', 0)} distinct one(s) the book's fonts do not draw",
    ]
    if dressed is not None:
        lines.append(f"            dressed {dressed.pages} page(s): {dressed.furniture} piece(s) of furniture, {dressed.heads} running head(s), {dressed.folios} folio(s); {dressed.other_pages} page(s) of another size left bare")
    if strays:
        lines.append(f"            FONTS NO STEP CHOSE in the file: {len(strays)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The sheet a layout is given


@dataclass
class Sheet:
    """A book's design as `srdpdf.lay_out` takes it: the page and its frame on
    each side, the style sheet and font programs, and the dressing of each
    page once it is written. `marks` are the element id and words of each
    display heading in order: a page's running head is the last one begun on
    it or before it, and the build's title before the first."""

    design: designs.Design
    kit: Kit
    setter: Typesetter
    marks: Sequence[tuple[str, str]] = ()
    title: str = ""
    furniture: bool = True  # draw the furniture, running heads and folios; without, the plain foot line
    foot: str = ""
    dressed: Dressed | None = None
    _css: str = ""

    @property
    def page(self) -> tuple[float, float]:
        return self.design.page

    @property
    def gutter(self) -> float:
        return self.design.gutter

    @property
    def css(self) -> str:
        if not self._css:
            self._css = self.setter.css()
        return self._css

    def frame(self, page: int) -> tuple[float, float, float, float]:
        return self.design.frame(page % 2)

    def archive(self):
        return self.setter.archive()

    def heads(self, pages: int, positions: Sequence) -> dict[int, str]:
        begun: dict[str, int] = {}
        for p in positions:
            if p.opened:
                begun.setdefault(p.element_id, p.page)
        order = [(begun[e], words) for e, words in self.marks if e in begun]
        out, current, at = {}, self.title, 0
        for n in range(1, pages + 1):
            while at < len(order) and order[at][0] <= n:
                current = order[at][1]
                at += 1
            out[n] = current
        return out

    def dress(self, doc, positions: Sequence) -> dict[str, int]:
        import dataclasses

        self.dressed = dress(doc, self.design, self.kit, self.setter, self.heads(doc.page_count, positions), furniture=self.furniture, foot=self.foot)
        return dataclasses.asdict(self.dressed)
