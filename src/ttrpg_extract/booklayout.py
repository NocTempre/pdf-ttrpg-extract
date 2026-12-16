"""A build's composition laid out as a PDF, from settings given to it.

`lay_out` is the one way a build is written as a PDF. What it draws is
decided by its parameters, never by the kind of build:

- `design`: the book's design (`design.read`), or None for the plain layout
  (a letter page, one column, a serif).
- `pdf`: the book's PDF, which lends the design its font programs and its
  furniture (`designkit.take`); only the file the stream was read from, by
  its digest. Without it the design is set in named faces with no furniture.
- `art`: "none", or "kept": the pictures of the book whose caption is
  printed, or both passages around them, from the crops the `source` step
  stored for this extraction (digest-checked; a purchaser's line painted out).
- `furniture`: in the design, its furniture, running heads and folios; when
  False, the plain foot line in their place.
- `columns`: columns to an upright page; by default the design's, or one.

Every type is judged against the ground it is printed on as drawn, not as
the book holds it: furniture the PDF does not lend, or the build does not
ask for, leaves its type on the bare page (`design.as_drawn`).

The written file is checked here, so no caller can skip it: every node
placed once inside the frame, its words read back, every page searched for
a purchaser's line, no font no step chose, and every kept picture drawn.

`preview` is the same layout of as few nodes as fill its first pages,
drawn as pictures, each beside the book's page it begins with: what a
person setting up a build looks at before the whole build is run.

`Settings` is how a build asks for these, apart from what it prints (the
sort's `Recipe`): the export command's `--layout`, a build record's
`layout`, and the Build tab's choices (D147). `unready` says what a book
lacks for them; a build asked for with settings that have no data behind
them for a book is refused, never laid out otherwise.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import design as designs
from . import designkit, gates, paths, srd, srdpdf
from .calibration import Calibration

Art = Literal["none", "kept"]
ARTS: tuple[Art, ...] = ("none", "kept")

DESIGNS: Mapping[str, str] = {
    "plain": "a letter page in a serif, one column",
    "book": "the book's own page, frame, columns, type and colours, with its fonts and furniture taken from its PDF",
}
"""How a build is laid out (`Settings.design`)."""
ART_WORDS: Mapping[str, str] = {
    "none": "no pictures",
    "kept": "the book's pictures whose caption, or both passages around them, are printed, from the crops the source step made",
}
"""Which of the book's pictures a build prints (`Settings.art`)."""
MOST_COLUMNS = 3


@dataclass(frozen=True)
class Settings:
    """How a build is laid out (D147): the design, its art, its furniture
    and its columns. The plain layout draws no furniture, so `furniture`
    is held True there, and one plain column is no setting at all."""

    design: str = "plain"
    art: str = "none"
    furniture: bool = True
    columns: int | None = None  # None: the design's, or one

    @classmethod
    def of(cls, held: Mapping | str | None) -> Settings:
        """From a build record, the Build tab or `--layout`: a mapping, the
        word plain or book, its settings as JSON, or None (plain). Anything
        else is refused, with why."""
        if held is None:
            return PLAIN
        if isinstance(held, str):
            text = held.strip()
            if text in DESIGNS:
                return cls(design=text)
            try:
                held = json.loads(text)
            except ValueError:
                raise ValueError(f"a layout is plain, book, or its settings as JSON, not {text[:40]!r}") from None
        if not isinstance(held, Mapping):
            raise ValueError("a layout's settings are a mapping of design, art, furniture and columns")
        if unknown := sorted(set(held) - {"design", "art", "furniture", "columns"}):
            raise ValueError(f"no such layout setting: {', '.join(map(str, unknown))[:60]}")
        laid, art, furniture, columns = held.get("design", "plain"), held.get("art", "none"), held.get("furniture", True), held.get("columns")
        if laid not in DESIGNS:
            raise ValueError(f"a layout's design is one of {', '.join(DESIGNS)}")
        if art not in ART_WORDS:
            raise ValueError(f"a layout's art is one of {', '.join(ART_WORDS)}")
        if not isinstance(furniture, bool):
            raise ValueError("a layout's furniture is true or false")
        if columns is not None and (isinstance(columns, bool) or not isinstance(columns, int) or not 1 <= columns <= MOST_COLUMNS):
            raise ValueError(f"a layout's columns are 1 to {MOST_COLUMNS}, or none for the design's own")
        if laid == "plain" and columns == 1:
            columns = None
        return cls(laid, art, furniture or laid == "plain", columns)

    def settings(self) -> dict:
        """As a build record and `--layout` hold them."""
        return dataclasses.asdict(self)

    def tag(self) -> str:
        """A short name for a build's files, '' for the plain layout, so
        builds laid out otherwise do not overwrite each other's files."""
        parts = [*(["book"] if self.design == "book" else []), *(["art"] if self.art == "kept" else []), *(["bare"] if not self.furniture else []), *([f"{self.columns}col"] if self.columns else [])]
        return "-".join(parts)

    def describe(self) -> str:
        """In words, after a build's title; '' for the plain layout."""
        said = [*(["in the book's design"] if self.design == "book" else []), *(["with its pictures"] if self.art == "kept" else []), *(["without its page furniture"] if not self.furniture else []), *([f"in {self.columns} column{'s' if self.columns > 1 else ''}"] if self.columns else [])]
        return ", ".join(said)


PLAIN = Settings()


def unready(cal: Calibration, root: Path, settings: Settings) -> str:
    """What the book lacks for these settings, or '': the design is read
    from the stream of this extraction; kept art needs the crops the source
    step stored for it."""
    from . import pictures

    if settings.design == "book":
        read, why = read_design(cal, root)
        if read is None:
            return f"its design is not read: {why}"
    if settings.art == "kept":
        record = paths.source_dir(root, cal.book.book) / "assets" / pictures.RECORD
        held = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        if held.get("extraction") != cal.book.extraction_id:
            return "its pictures are not cropped for this extraction: the source step crops them, with the book's PDF"
    return ""


NO_CROP = "no crop is stored for this extraction: run source with the book's PDF first"
NOT_AMONG_KEPT = "neither its caption nor both passages around it are printed"
PART = "part of a picture fused across a page turn: printed with its first part"


@dataclass(frozen=True)
class Kept:
    """The pictures a build prints and those it leaves out."""

    after: Mapping[str, tuple[srd.Unit, ...]] = field(default_factory=dict)  # node id -> pictures printed after it ('' before the first)
    images: Mapping[str, bytes] = field(default_factory=dict)  # file name -> bytes
    left_out: Mapping[str, str] = field(default_factory=dict)  # picture block id -> why
    painted: int = 0  # purchaser's lines painted out of the crops printed

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(u.node_ids[0] for units in self.after.values() for u in units)


@dataclass(frozen=True)
class Built:
    """What `lay_out` wrote and what the checks of the written file found."""

    out: Path
    layout: srd.Layout
    placed: srd.Placement
    back: srd.ReadBack
    texts: tuple[str, ...]  # each page's text inside the frame
    purchaser_lines: int | None  # found on any page, every word read; None when the book has none to look for
    strays: tuple[str, ...]  # fonts of the file no step chose
    art_drawn: int
    kept: Kept
    sheet: designkit.Sheet | None
    report: Mapping[str, object]

    @property
    def clean(self) -> bool:
        """Nothing lost, twice, outside its frame or its column, over anything
        else, unread, astray, stray or unpainted: every gate of the written file."""
        layout, placed, back = self.layout, self.placed, self.back
        return (
            not layout.failures
            and placed.placed_once == placed.nodes
            and not placed.rows_wrong
            and not placed.outside
            and not placed.off_column
            and not placed.overlaps
            and not back.words_astray
            and back.text_found == back.text_nodes
            and back.cells_found == back.cells
            and not self.purchaser_lines
            and not self.strays
            and self.art_drawn == len(self.kept.ids)
        )


def read_design(cal: Calibration, root: Path) -> tuple[designs.Design | None, str]:
    """(the book's design, '') or (None, why there is none) from what is stored under the data directory `root`."""
    try:
        return designs.read(cal, paths.stream_dir(root, cal.book.book)), ""
    except designs.DesignError as error:
        return None, str(error)


def kept_art(cal: Calibration, comp: srd.Composition, home: Path) -> Kept:
    """The pictures of the book's flow whose caption is printed, or the
    passages before and after them both (one, at the start or end of the
    book), each put after the last printed node before it; their crops from
    what `source` stored under `home` for this extraction, by digest. A picture `source` took whole
    from the PDF is printed as its crop of the page, whose purchaser's lines
    were painted out; the picture as the PDF holds it is not."""
    from . import pictures

    node_of: dict[str, str] = {}
    for node in comp.nodes:
        node_of.setdefault(node.block_id, node.id)
        for joined in node.joined:
            node_of.setdefault(joined, node.id)
    flow = reading_order(cal)
    record = pictures.stored(home, cal.book.extraction_id, _groups(home, cal), NO_CROP)
    crops = {p.block_id: p for p in record}
    parts = {str(x["id"]) for p in record for x in p.parts[1:]}
    after: dict[str, list[srd.Unit]] = {}
    images: dict[str, bytes] = {}
    left_out: dict[str, str] = {}
    painted = 0
    for at, block in enumerate(flow):
        if not _picture(cal, block):
            continue
        if block.id in parts:
            left_out[block.id] = PART
            continue
        captions = [b.id for b in flow if b.label == "caption" and b.parent_id == block.id]
        for near in (at - 1, at + 1):
            if 0 <= near < len(flow) and flow[near].label == "caption" and flow[near].parent_id in (None, block.id):
                captions.append(flow[near].id)
        before = next((b.id for b in reversed(flow[:at]) if not _picture(cal, b) and b.label != "caption"), None)
        following = next((b.id for b in flow[at + 1 :] if not _picture(cal, b) and b.label != "caption"), None)
        around = [b for b in (before, following) if b is not None]
        if not (any(c in node_of for c in captions) or (around and all(b in node_of for b in around))):
            left_out[block.id] = NOT_AMONG_KEPT
            continue
        crop = crops.get(block.id)
        if crop is None or crop.file is None:
            left_out[block.id] = crop.why if crop is not None and crop.why else NO_CROP
            continue
        held = crop.crop or {"file": crop.file, "px": list(crop.px), "dpi": crop.dpi, "painted": crop.painted}
        data = (home / str(held["file"])).read_bytes()
        px, dpi = (int(held["px"][0]), int(held["px"][1])), int(held.get("dpi") or 0)
        width = px[0] * 72.0 / dpi if dpi else block.bbox.x1 - block.bbox.x0
        height = width * px[1] / px[0] if px[0] else block.bbox.bottom - block.bbox.top
        anchor = next((node_of[b.id] for b in reversed(flow[:at]) if b.id in node_of), "")
        name = f"{srd.art_id(block.id)}{Path(str(held['file'])).suffix or '.png'}"
        images[name] = data
        painted += int(held.get("painted") or 0)
        after.setdefault(anchor, []).append(srd.Unit("picture", (srd.art_id(block.id),), image=name, size=(width, height)))
    return Kept({k: tuple(v) for k, v in after.items()}, images, left_out, painted)


def reading_order(cal: Calibration) -> list:
    """The flow's blocks and the book's pictures, in reading order: a picture
    is no flow block (`Calibration.flow`), and stands where the book reads
    it, as the source document puts it. Lettering inside a picture is not
    among them; neither is furniture or what the profile skips."""
    return [b for b in cal.book.blocks if b.id in cal.flow_index or _picture(cal, b)]


def _picture(cal: Calibration, block) -> bool:
    return block.label == "picture" and cal.kind(block) == "picture"


def _groups(home: Path, cal: Calibration) -> list[tuple[str, ...]]:
    """Each picture of the flow as `source` stored it: a fused one with its parts, the rest alone."""
    import json

    from . import pictures

    path = home / "assets" / pictures.RECORD
    held = json.loads(path.read_text(encoding="utf-8")).get("pictures", {}) if path.is_file() else {}
    out = []
    for block in cal.book.blocks:
        if not _picture(cal, block):
            continue
        parts = held.get(block.id, {}).get("parts", ())
        out.append(tuple(str(x["id"]) for x in parts) if parts else (block.id,))
    return out


def lay_out(
    cal: Calibration,
    comp: srd.Composition,
    out: Path,
    *,
    root: Path,
    title: str = "",
    foot: str = "",
    folios: Mapping[int, int] | None = None,
    design: designs.Design | None = None,
    pdf: Path | None = None,
    why_no_pdf: str = "",
    art: Art = "none",
    furniture: bool = True,
    columns: int | None = None,
) -> Built:
    """Write `comp` to `out` as a PDF with these settings, and check the
    written file. `root` is the data directory the book's stream and stored
    crops are read from; `folios` is book page -> its printed number, for
    the page a heading points back to."""
    if art not in ARTS:
        raise ValueError(f"art is one of {', '.join(ARTS)}")
    book = cal.book.book
    kept = kept_art(cal, comp, paths.source_dir(root, book)) if art == "kept" else Kept()
    sheet = None
    report: dict[str, object] = {"layout": "plain" if design is None else "book", "art": art, "furniture": furniture if design is not None else None}
    if design is not None:
        kit = designkit.take(pdf, design, cal, paths.stream_dir(root, book), why_no_pdf or "no PDF was given", furniture=furniture)
        why = "the build asks for no furniture" if not furniture else kit.why if kit.pdf is None else "; ".join(sorted(set(kit.furniture_refused.values())))
        drawn = designs.as_drawn(design, [d.item for d in kit.furniture], why)
        setter = designkit.Typesetter(drawn, kit)
        sheet = designkit.Sheet(drawn, kit, setter, designkit.marks(drawn, comp.nodes), title, furniture=furniture, foot=foot)
        report.update(design=designs.summary(drawn), kit=designkit.kit_summary(kit), characters=setter.counts(designkit.text_of(drawn, comp.nodes)))
    columns = columns or (design.columns if design is not None else 1)
    units = srd.units(comp, folios, setter=sheet.setter if sheet is not None else None, art=kept.after)
    layout = srdpdf.lay_out(units, out, title=title, foot=foot, columns=columns, sheet=sheet, images=kept.images)
    placed = srd.placement(comp, layout)
    texts = srdpdf.page_texts(out, layout)
    back = srd.read_back(comp, layout, texts, srdpdf.page_words(out, layout))
    # Every word of every page is searched, running heads, folios and furniture with the rest.
    purchaser = gates.stamp_lines_in(cal, "\n".join(srdpdf.page_texts(out, whole=True)))
    strays: tuple[str, ...] = ()
    if sheet is not None:
        found = designkit.fonts_in(out)
        strays = designkit.stray_fonts(found, sheet.kit, sheet.setter)
        report.update(fonts_in_the_file=found, fonts_no_step_chose=list(strays))
    art_drawn = drawn_art(out, layout, kept.ids)
    report["pictures"] = {"printed": len(kept.ids), "drawn": art_drawn, "painted_lines": kept.painted, "left_out": dict(Counter(kept.left_out.values()).most_common())}
    return Built(out, layout, placed, back, texts, purchaser, strays, art_drawn, kept, sheet, report)


def drawn_art(pdf: Path, layout: srd.Layout, ids: Sequence[str]) -> int:
    """How many of the pictures `ids` the file draws where the layout says it put them: an image inside each one's place."""
    import pymupdf

    if not ids:
        return 0
    where = {p.element_id: p for p in layout.positions if p.opened and p.element_id in set(ids)}
    found = 0
    with pymupdf.open(str(pdf)) as doc:
        for element in ids:
            p = where.get(element)
            if p is None:
                continue
            page = doc[p.page - 1]
            box = pymupdf.Rect(p.x0, p.y0, p.x1, p.y1) + (-1, -1, 1, 1)
            rects = [r for x in page.get_images(full=True) for r in page.get_image_rects(x[0])]
            found += any(box.contains(r) and r.width > 1 and r.height > 1 for r in rects)
    return found


def render(built: Built) -> str:
    """The console's lines: counts and names, no book text."""
    lines = []
    if built.sheet is not None:
        lines.append(designkit.render(built.sheet.kit, built.report.get("characters", {}), built.sheet.dressed, built.strays))
    pictures_ = built.report["pictures"]
    if built.report["art"] == "kept" or pictures_["left_out"]:
        gone = ", ".join(f"{n} {why}" for why, n in pictures_["left_out"].items())
        lines.append(f"pictures    {pictures_['printed']} printed, {pictures_['drawn']} found drawn in their places" + (f"; left out: {gone}" if gone else ""))
    return "\n".join(lines)



PREVIEW_PAGES = 3
PREVIEW_DPI = 60
_FIRST_NODES = 40  # nodes laid out for each page asked for, at first; doubled until the pages are full


@dataclass(frozen=True)
class Preview:
    """The first pages of a build, as pictures, and the checks of the layout they come from."""

    pages: tuple[Path, ...]  # each built page, a PNG
    sources: tuple[Path | None, ...]  # beside each, the book's page its first node was read from, its purchaser's lines painted out; None without the PDF
    nodes: int  # the nodes laid out: the composition's first ones, as many as fill the pages
    built: Built
    why_no_source: str = ""


def preview(cal: Calibration, comp: srd.Composition, name: str, *, root: Path, pages: int = PREVIEW_PAGES, dpi: int = PREVIEW_DPI, **settings) -> Preview:
    """The first `pages` pages of the build `lay_out` would write with these
    `settings`, laid out from the composition's first nodes, as few as fill
    them (and one page more, so the last shown is full), and drawn at `dpi`
    under the book's folder in the data directory `root`
    (`srd/preview/NAME/`). With the book's PDF (`settings['pdf']`), the
    book's page each one begins with is drawn beside it, every purchaser's
    line painted out: only the PDF the stream was read from, by its digest.
    The settings' checks are the layout's (`Built.clean`)."""
    import hashlib
    import json

    import pymupdf

    from . import pictures

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("a preview's name holds small letters, figures and hyphens only")
    home = paths.srd_dir(root, cal.book.book) / "preview" / name
    home.mkdir(parents=True, exist_ok=True)
    for old in home.glob("*.png"):
        old.unlink()
    count = min(len(comp.nodes), _FIRST_NODES * pages)
    while True:
        part = dataclasses.replace(comp, nodes=comp.nodes[:count])
        built = lay_out(cal, part, home / f"{name}.pdf", root=root, **{"title": name, "foot": name, **settings})
        if built.layout.pages > pages or count >= len(comp.nodes):
            break
        count = min(len(comp.nodes), count * 2)
    # The book's page beside each: that of the first node on the page, begun there or run over from the one before.
    node_page = {n.id: n.page for n in part.nodes}
    first: dict[int, str] = {}
    for p in built.layout.positions:
        if p.element_id in node_page and p.page not in first:
            first[p.page] = p.element_id
    drawn, sources, why = [], [], ""
    pdf = settings.get("pdf")
    if pdf is not None:
        record = paths.stream_dir(root, cal.book.book) / "document.json"
        recorded = str(json.loads(record.read_text(encoding="utf-8")).get("pdf", {}).get("sha256", "")) if record.is_file() else ""
        with open(pdf, "rb") as held:
            digest = hashlib.file_digest(held, "sha256").hexdigest()
        if not recorded or digest != recorded:
            pdf, why = None, "the PDF is not the one the stream was read from (its digest differs, or no stream records one)"
    with pymupdf.open(str(built.out)) as doc:
        for number in range(1, min(pages, doc.page_count) + 1):
            out = home / f"page-{number}.png"
            doc[number - 1].get_pixmap(dpi=dpi).save(str(out))
            drawn.append(out)
            book_page = node_page.get(first.get(number, ""))
            if pdf is None or book_page is None:
                sources.append(None)
                why = why or ("no PDF was given" if pdf is None else "")
                continue
            image, _painted, not_drawn = pictures.page_painted(cal, pdf, book_page, dpi)
            if image is None:
                sources.append(None)
                why = why or not_drawn
                continue
            source = home / f"page-{number}-book-p{book_page}.png"
            image.save(source)
            sources.append(source)
    return Preview(tuple(drawn), tuple(sources), len(part.nodes), built, why)
