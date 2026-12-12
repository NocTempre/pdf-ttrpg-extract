"""Extract: one Docling conversion per book, and the blocks derived from it.

`convert` runs Docling once and returns the exported document as a plain dict
(the store saves it as `docling.json`). `blocks_from_docling` is a pure function
over that dict: every block id is Docling's own `self_ref`, every box is
converted to top-origin points here and nowhere else, and the order is
Docling's reading order (the body tree), never list position.

Docling and pypdfium2 are imported inside the functions that need them, so the
package imports, and every other stage runs, without either installed.

The shape read here is what docling 2.150.1 / docling-core 2.107.0 export
(DoclingDocument schema 1.11.0):

- `body` and `furniture` are tree roots; a node lists `children` as
  `{"$ref": "#/texts/12"}`. Items live in `texts`, `tables`, `pictures`, ...;
  `groups` (lists, inline runs) only hold children.
- Page furniture sits inline among the body's children, marked by
  `content_layer: "furniture"`; the `furniture` root is a legacy container.
- A caption or footnote is a child of its table or picture, so it follows that
  item in the order even when printed above it. Text printed inside a picture
  is a child of the picture, on the body layer.
- An item's `prov` holds one entry per placement: `page_no` and a `bbox` with
  `l`, `t`, `r`, `b` and its own `coord_origin`. Item boxes are BOTTOMLEFT;
  table cell boxes in the same file are TOPLEFT.
- A table's `data` holds `num_rows`, `num_cols`, `table_cells`, and `grid`
  (rows of cells, a spanning cell repeated in every slot it covers).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import Any

from .models import BBox, Block, BlockLabel, BookBlocks, Fingerprint, Span


class ExtractionError(RuntimeError):
    """The Docling document is not shaped the way this stage can trust."""


# -- labels ----------------------------------------------------------------

# Docling item label -> BlockLabel. Anything absent becomes "other": the block
# is still emitted, and the report counts it.
_LABELS: dict[str, BlockLabel] = {
    "text": "text",
    "paragraph": "text",
    "section_header": "section_header",
    "title": "title",
    "list_item": "list_item",
    "table": "table",
    "document_index": "table",
    "caption": "caption",
    "footnote": "footnote",
    "picture": "picture",
    "chart": "picture",
    "formula": "formula",
    "code": "code",
    "page_header": "page_header",
    "page_footer": "page_footer",
}

_FURNITURE_LABELS = frozenset({"page_header", "page_footer"})
_BODY_LAYER = "body"
_ROOTS = ("body", "furniture")
_CONTAINERS = frozenset({"groups"})  # collections whose nodes only hold children


# -- geometry: the one place boxes change origin -----------------------------


def to_top_origin(bbox: Mapping[str, Any], page_height: float) -> BBox:
    """A Docling box as top-origin points.

    The box names its own origin. BOTTOMLEFT measures `t` and `b` up from the
    page's bottom edge, so each is mirrored through the page height; TOPLEFT is
    already top-origin. Any other origin, or a box that comes out upside down
    (which is what a wrong origin field looks like), is an error rather than a
    guess.
    """
    try:
        left, t, right, b = float(bbox["l"]), float(bbox["t"]), float(bbox["r"]), float(bbox["b"])
        origin = bbox["coord_origin"]
    except KeyError as exc:
        raise ExtractionError(f"bbox is missing {exc.args[0]!r}") from None
    if origin == "TOPLEFT":
        top, bottom = t, b
    elif origin == "BOTTOMLEFT":
        top, bottom = page_height - t, page_height - b
    else:
        raise ExtractionError(f"unknown coord_origin {origin!r}")
    if top > bottom or left > right:
        raise ExtractionError(f"bbox is inverted for origin {origin}: l={left} t={t} r={right} b={b}")
    return BBox(x0=left, top=top, x1=right, bottom=bottom)


def _page_sizes(doc: Mapping[str, Any]) -> dict[int, tuple[float, float]]:
    """page -> (width, height). Keys are ints in memory and strings on disk."""
    out: dict[int, tuple[float, float]] = {}
    for key, page in (doc.get("pages") or {}).items():
        number = int(key)
        if "page_no" in page and int(page["page_no"]) != number:
            raise ExtractionError(f"page keyed {key!r} says page_no {page['page_no']!r}")
        out[number] = (float(page["size"]["width"]), float(page["size"]["height"]))
    return dict(sorted(out.items()))


# -- the tree walk -----------------------------------------------------------


def _resolve(doc: Mapping[str, Any], ref: str) -> Mapping[str, Any]:
    """The node a `#/collection/index` reference points at."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ExtractionError(f"not a document reference: {ref!r}")
    node: Any = doc
    try:
        for part in ref[2:].split("/"):
            node = node[int(part)] if isinstance(node, list) else node[part]
    except (KeyError, IndexError, ValueError, TypeError):
        raise ExtractionError(f"reference {ref} does not resolve") from None
    if not isinstance(node, Mapping):
        raise ExtractionError(f"reference {ref} is not a node")
    if node.get("self_ref") != ref:
        raise ExtractionError(f"reference {ref} resolves to a node calling itself {node.get('self_ref')!r}")
    return node


def _child_refs(node: Mapping[str, Any]) -> list[str]:
    refs = []
    for child in node.get("children") or ():
        if not isinstance(child, Mapping) or "$ref" not in child:
            raise ExtractionError(f"{node.get('self_ref')}: child is not a $ref: {child!r}")
        refs.append(child["$ref"])
    return refs


def _annexes(picture: Mapping[str, Any]) -> frozenset[str]:
    """The picture's own captions and footnotes: its children, but not text
    printed inside it."""
    return frozenset(
        r["$ref"] for key in ("captions", "footnotes") for r in picture.get(key) or () if isinstance(r, Mapping) and "$ref" in r
    )


def _is_item(ref: str) -> bool:
    return ref[2:].split("/", 1)[0] not in _CONTAINERS


class _Found:
    """One item in reading order, with what its position in the tree says."""

    __slots__ = ("item", "under_furniture", "inside_picture")

    def __init__(self, item: Mapping[str, Any], under_furniture: bool, inside_picture: bool) -> None:
        self.item = item
        self.under_furniture = under_furniture
        self.inside_picture = inside_picture


def _reading_order(doc: Mapping[str, Any]) -> Iterator[_Found]:
    """Every item reachable from the body root, then from the furniture root,
    depth first in child order: Docling's reading order.

    Children of every node are followed, not only of groups, so a caption
    under its table and text inside a picture are both reached. A reference
    met twice means the tree is not a tree, and is an error.
    """
    if not isinstance(doc.get("body"), Mapping):
        raise ExtractionError("document has no body tree")
    seen: set[str] = set()
    for root_name in _ROOTS:
        root = doc.get(root_name)
        if root is None:
            continue
        # Each frame: remaining child refs, whether the parent is already inside
        # a picture, and (when the parent is itself a picture) the children that
        # annotate it rather than sit inside it. None: the parent is no picture.
        stack: list[tuple[Iterator[str], bool, frozenset[str] | None]] = [(iter(_child_refs(root)), False, None)]
        while stack:
            refs, parent_inside, annexes = stack[-1]
            ref = next(refs, None)
            if ref is None:
                stack.pop()
                continue
            if ref in seen:
                raise ExtractionError(f"{ref} is reached twice in the document tree")
            seen.add(ref)
            node = _resolve(doc, ref)
            inside = parent_inside or (annexes is not None and ref not in annexes)
            if _is_item(ref):
                yield _Found(node, root_name == "furniture", inside)
            stack.append((iter(_child_refs(node)), inside, _annexes(node) if ref.startswith("#/pictures/") else None))


def _all_item_refs(doc: Mapping[str, Any]) -> list[str]:
    """Every item the document lists, reachable or not."""
    refs = []
    for name, value in doc.items():
        if name in _CONTAINERS or not isinstance(value, list):
            continue
        refs.extend(v["self_ref"] for v in value if isinstance(v, Mapping) and "self_ref" in v)
    return refs


# -- item content --------------------------------------------------------------


def _cell_text(cell: Mapping[str, Any]) -> str:
    """A cell's text on one line, so a break inside a cell cannot add a row."""
    return " ".join(str(cell.get("text") or "").split())


def _grid(data: Mapping[str, Any]) -> list[list[str]]:
    """Cell texts by row. Docling's exported `grid` when present; otherwise the
    same grid rebuilt from `table_cells` the way Docling builds it."""
    if data.get("grid") is not None:
        return [[_cell_text(cell) for cell in row] for row in data["grid"]]
    rows, cols = int(data.get("num_rows") or 0), int(data.get("num_cols") or 0)
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in data.get("table_cells") or ():
        text = _cell_text(cell)
        for i in range(min(cell["start_row_offset_idx"], rows), min(cell["end_row_offset_idx"], rows)):
            for j in range(min(cell["start_col_offset_idx"], cols), min(cell["end_col_offset_idx"], cols)):
                grid[i][j] = text
    return grid


def _has_table_data(item: Mapping[str, Any]) -> bool:
    data = item.get("data")
    return isinstance(data, Mapping) and any(key in data for key in ("grid", "table_cells", "num_rows"))


def _table(item: Mapping[str, Any]) -> tuple[str, tuple[int, int]]:
    """(text, (rows, cols)) for an item carrying table data."""
    data = item["data"]
    grid = _grid(data)
    shape = (len(grid), max((len(row) for row in grid), default=0))
    declared = (data.get("num_rows"), data.get("num_cols"))
    if None not in declared and shape != (0, 0) and (int(declared[0]), int(declared[1])) != shape:
        raise ExtractionError(f"{item.get('self_ref')}: table says {declared} but its grid is {shape}")
    if any(len(row) != shape[1] for row in grid):
        raise ExtractionError(f"{item.get('self_ref')}: table grid is ragged")
    return "\n".join(" | ".join(row) for row in grid), shape


def _block(found: _Found, order: int, page_sizes: Mapping[int, tuple[float, float]]) -> Block:
    item = found.item
    ref = item["self_ref"]
    spans = []
    for prov in item["prov"]:
        page = int(prov["page_no"])
        if page not in page_sizes:
            raise ExtractionError(f"{ref} is placed on page {page}, which the document does not describe")
        try:
            bbox = to_top_origin(prov["bbox"], page_sizes[page][1])
        except ExtractionError as exc:
            raise ExtractionError(f"{ref} on page {page}: {exc}") from None
        spans.append(Span(page=page, bbox=bbox))

    raw_label = str(item.get("label"))
    label: BlockLabel = _LABELS.get(raw_label, "other")
    text, shape = "", None
    if _has_table_data(item):  # by structure, whatever the label says
        text, shape = _table(item)
    elif label != "picture":
        # Docling's cleaned text: a list item's bullet or number is in `marker`
        # and `orig`, not here.
        text = str(item.get("text") or "")
    level = item.get("level") if label == "section_header" else None
    # Docling files a caption or footnote under its float, and orders it after
    # the float even when it is printed above. The parent link is the only
    # reliable record of which float a caption labels.
    parent = item.get("parent")
    parent_ref = parent.get("$ref") if isinstance(parent, Mapping) else None
    # "#/tables/3" is an item; "#/body" is a root and "#/groups/2" a container.
    is_item_ref = isinstance(parent_ref, str) and parent_ref.count("/") == 2 and _is_item(parent_ref)
    parent_id = parent_ref if is_item_ref else None
    return Block(
        id=ref,
        order=order,
        label=label,
        spans=tuple(spans),
        text=text,
        # Off the body layer in any way (furniture, background, invisible,
        # notes) means "not part of the page's prose"; the block is still emitted.
        furniture=(
            found.under_furniture
            or raw_label in _FURNITURE_LABELS
            or item.get("content_layer", _BODY_LAYER) != _BODY_LAYER
        ),
        heading_level=int(level) if level is not None else None,
        table_shape=shape,
        parent_id=parent_id,
    )


# -- public: pure derivation -----------------------------------------------------


def blocks_from_docling(doc: dict, book: str, fingerprint: Fingerprint, docling_version: str) -> BookBlocks:
    """The book's blocks, derived from one exported Docling document.

    Pure and deterministic: no Docling import, and the same dict gives the
    same `BookBlocks`. Items without provenance have no place on a page; they
    are skipped, take no ordinal, and are counted by `extraction_report`.
    Furniture is emitted where Docling's tree holds it, flagged, never dropped.
    """
    page_sizes = _page_sizes(doc)
    blocks = []
    for found in _reading_order(doc):
        if not found.item.get("prov"):
            continue
        blocks.append(_block(found, len(blocks), page_sizes))
    return BookBlocks(
        book=book,
        fingerprint=fingerprint,
        docling_version=docling_version,
        page_sizes=page_sizes,
        blocks=tuple(blocks),
    )


def extraction_report(blocks: BookBlocks, *, doc: dict | None = None) -> dict:
    """Numbers an operator can check an extraction by, with no book text.

    `skipped_no_provenance` and everything under `"source"` need the Docling
    document the blocks came from, because `BookBlocks` does not carry it:
    items skipped for having no provenance, items the tree never reaches,
    Docling's own labels and content layers. Without `doc` both are None, which
    means "not measured", not zero.
    """
    by_label = Counter(b.label for b in blocks.blocks)
    by_page = Counter(b.page for b in blocks.blocks)
    multi = [b for b in blocks.blocks if len(b.spans) > 1]
    report: dict[str, Any] = {
        "book": blocks.book,
        "docling_version": blocks.docling_version,
        "fingerprint_page_count": blocks.fingerprint.page_count,
        "pages_extracted": len(blocks.page_sizes),
        "pages_without_blocks": [p for p in blocks.page_sizes if p not in by_page],
        "blocks": len(blocks.blocks),
        "by_label": dict(sorted(by_label.items())),
        "by_page": dict(sorted(by_page.items())),
        "furniture": sum(1 for b in blocks.blocks if b.furniture),
        "multi_span": len(multi),
        "cross_page": sum(1 for b in multi if len({s.page for s in b.spans}) > 1),
        "tables": [
            {"id": b.id, "page": b.page, "rows": b.table_shape[0], "cols": b.table_shape[1]}
            for b in blocks.blocks
            if b.table_shape is not None
        ],
        "skipped_no_provenance": None,
        "source": None,
    }
    if doc is not None:
        found = list(_reading_order(doc))
        reached = {f.item["self_ref"] for f in found}
        skipped = [f.item["self_ref"] for f in found if not f.item.get("prov")]
        placed = [f for f in found if f.item.get("prov")]
        if [f.item["self_ref"] for f in placed] != [b.id for b in blocks.blocks]:
            raise ExtractionError("these blocks were not derived from this Docling document")
        report["skipped_no_provenance"] = len(skipped)
        report["source"] = {
            "skipped_no_provenance_ids": skipped,
            "unreachable": sorted(ref for ref in _all_item_refs(doc) if ref not in reached),
            "inside_picture": sum(1 for f in placed if f.inside_picture),
            "docling_labels": dict(sorted(Counter(str(f.item.get("label")) for f in placed).items())),
            "unmapped_labels": dict(
                sorted(Counter(str(f.item.get("label")) for f in placed if f.item.get("label") not in _LABELS).items())
            ),
            "content_layers": dict(
                sorted(Counter(str(f.item.get("content_layer", _BODY_LAYER)) for f in placed).items())
            ),
        }
    return report


# -- public: the two functions that touch a PDF ------------------------------------


def docling_version() -> str:
    """The installed Docling version, read from package metadata (no import)."""
    from importlib import metadata

    try:
        return metadata.version("docling")
    except metadata.PackageNotFoundError:
        raise ExtractionError("docling is not installed (pip install 'ttrpg-extract[extract]')") from None


def fingerprint(pdf_path: str | PathLike[str]) -> Fingerprint:
    """Page count plus the PDF metadata title ("" when absent), for the whole
    file. Never a file hash: storefront watermarks make each copy differ."""
    import pypdfium2

    pdf = pypdfium2.PdfDocument(str(Path(pdf_path)))
    try:
        return Fingerprint(page_count=len(pdf), title=pdf.get_metadata_value("Title") or "")
    finally:
        pdf.close()


DEVICES = ("auto", "cpu", "cuda", "mps")
"""Where Docling runs its layout and table models. "auto" is Docling's own
choice. The device is not part of `extraction_id`, but the blocks are, so a
device that moves a box or reorders a block yields another extraction; the
device used is recorded beside the extraction (`store.save_extraction`)."""


_TEXT_REGIONS = frozenset({"text", "list_item", "section_header", "title", "caption", "footnote"})
Region = tuple[str, float, tuple[float, float, float, float]]
"""What the layout model proposes: (label, how sure it is, (left, top, right, bottom))."""


def doubled_regions(regions: Sequence[Region]) -> list[int]:
    """The places in `regions` of text regions that lie over ground the layout
    model also read as two or more separate text regions, and read at least as
    surely.

    Docling gives each line of the PDF to the region that covers most of it.
    The model's boxes can stand a few points high, so a paragraph's last line
    lies partly outside its own box and wholly inside a region laid over the
    column: that region then takes the last line of every paragraph, and the
    heading above them, as one block."""

    def area(b: tuple[float, float, float, float]) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def shared(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))

    size = [area(box) if label in _TEXT_REGIONS else 0.0 for label, _, box in regions]
    over: list[int] = []
    for i in sorted(range(len(regions)), key=size.__getitem__):  # the small first, so that what is left out counts for nothing in a larger one
        _, sure, box = regions[i]
        inside = [j for j, (_, _, other) in enumerate(regions) if j != i and j not in over and 0 < size[j] <= 0.9 * size[i] and shared(other, box) >= 0.9 * size[j]]
        apart: list[int] = []
        for j in sorted(inside, key=lambda j: -size[j] * regions[j][1]):  # a paragraph before a heading read inside it
            if all(shared(regions[j][2], regions[k][2]) < 0.3 * min(size[j], size[k]) for k in apart):
                apart.append(j)
        ground = sum(size[j] for j in apart)
        if len(apart) >= 2 and ground > 0.6 * size[i] and sum(size[j] * regions[j][1] for j in apart) >= sure * ground:
            over.append(i)
    return sorted(over)


@contextmanager
def _without_doubled_regions() -> Iterator[dict[int, int]]:
    """While it is open, Docling's layout leaves out the regions
    `doubled_regions` names. Gives page -> how many, for every page it saw."""
    from docling.utils.layout_postprocessor import LayoutPostprocessor

    seen: dict[int, int] = {}
    real = LayoutPostprocessor.__init__

    def init(self: Any, page: Any, clusters: Any, *args: Any, **kwargs: Any) -> None:
        over = set(doubled_regions([(c.label.value, c.confidence, (c.bbox.l, c.bbox.t, c.bbox.r, c.bbox.b)) for c in clusters]))
        seen[page.page_no] = len(over)
        real(self, page, [c for i, c in enumerate(clusters) if i not in over], *args, **kwargs)

    LayoutPostprocessor.__init__ = init  # type: ignore[method-assign]
    try:
        yield seen
    finally:
        LayoutPostprocessor.__init__ = real  # type: ignore[method-assign]


def convert(
    pdf_path: str | PathLike[str], *, pages: tuple[int, int] | None = None, device: str = "auto"
) -> dict:
    """Run Docling on a PDF and return the exported document as a plain dict.

    `pages` is an inclusive 1-based (first, last) range for piloting a few
    pages; block ids from a pilot are not the ids of a whole-book run. The
    books are born-digital, so OCR is off and the PDF's own text is used;
    table structure is on. Anything short of a fully successful conversion
    raises: a partial document must not become the saved extraction.

    The result is passed through JSON once so that it is exactly what a later
    load of `docling.json` returns (page keys become strings, as on disk).
    """
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    kwargs: dict[str, Any] = {}
    if pages is not None:
        first, last = (int(p) for p in pages)
        if not 1 <= first <= last:
            raise ValueError(f"pages must be an inclusive 1-based (first, last) range, got {pages!r}")
        kwargs["page_range"] = (first, last)

    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    if device != "auto":
        try:
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        except ImportError:  # Docling releases before the module moved
            from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions
        options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice(device))
        # Docling falls back to the CPU when the named device is absent
        # (docling.utils.accelerator_utils.decide_device). The record beside
        # the extraction would then name a device that did no work, so refuse.
        import torch

        present = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
        if not present[device]:
            raise ExtractionError(f"device {device} is not available to PyTorch here; nothing was converted")
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    with _without_doubled_regions() as seen:
        result = converter.convert(Path(pdf_path), raises_on_error=True, **kwargs)
    if result.status != ConversionStatus.SUCCESS:
        raise ExtractionError(f"Docling conversion ended as {result.status.value}, not success")
    if not seen:
        raise ExtractionError("this Docling's layout does not pass through the step that leaves doubled regions out; nothing was saved")
    if any(seen.values()):
        print(f"layout    {sum(seen.values())} region(s) laid over separate paragraphs left out, on {sum(map(bool, seen.values()))} of {len(seen)} page(s)", file=sys.stderr)
    return json.loads(json.dumps(result.document.export_to_dict()))


def convert_isolated(
    pdf_path: str | PathLike[str],
    scratch: str | PathLike[str],
    *,
    pages: tuple[int, int] | None = None,
    device: str = "auto",
    attempts: int = 3,
    run: Any = None,
) -> dict:
    """`convert`, run in a child process and retried when the child dies.

    Docling's native PDF parser can crash the interpreter outright (observed:
    intermittent heap corruption on Windows, the same page passing on one run
    and dying on the next). A crash cannot be caught in-process, so the
    conversion runs in a child that writes its result to `scratch`, and a
    child that exits abnormally is run again. `scratch` holds book text: the
    caller passes a path inside the data directory, and it is removed here.

    A child that fails with a Python error is not retried: that is a real
    refusal (bad page range, unsuccessful conversion), not a crash.
    """
    import subprocess
    import sys

    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    run = run or subprocess.run
    scratch = Path(scratch)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-X", "utf8", "-m", "ttrpg_extract.extract", str(Path(pdf_path)), str(scratch)]
    if pages is not None:
        command += [str(int(pages[0])), str(int(pages[1]))]
    if device != "auto":
        command += ["--device", device]
    codes: list[int] = []
    try:
        for _ in range(max(1, attempts)):
            scratch.unlink(missing_ok=True)
            done = run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if done.returncode == 0 and scratch.exists():
                with open(scratch, encoding="utf-8") as fh:
                    return json.load(fh)
            codes.append(done.returncode)
            if done.returncode == _CHILD_REFUSED:
                break
        raise ExtractionError(f"Docling conversion failed in {len(codes)} attempt(s); child exit codes {codes}")
    finally:
        scratch.unlink(missing_ok=True)


_CHILD_REFUSED = 3


def _child_main(argv: list[str]) -> int:
    """Entry point of the conversion child: convert, write JSON, exit."""
    device = "auto"
    if "--device" in argv:
        at = argv.index("--device")
        device, argv = argv[at + 1], argv[:at] + argv[at + 2 :]
    pdf, out = argv[0], Path(argv[1])
    pages = (int(argv[2]), int(argv[3])) if len(argv) >= 4 else None
    try:
        doc = convert(pdf, pages=pages, device=device)
    except Exception:  # noqa: BLE001 - reported to the parent as an exit code
        return _CHILD_REFUSED
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    tmp.replace(out)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_child_main(sys.argv[1:]))
