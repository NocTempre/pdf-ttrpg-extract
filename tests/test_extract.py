"""Extraction: blocks derived from a Docling document.

The unit tests build small dicts shaped like the real export of docling
2.150.1 (DoclingDocument 1.11.0) and need neither Docling nor a PDF. One
integration test writes a synthetic two-column PDF of invented words under
`tmp_path` and runs the real conversion on it; it skips when Docling or the
PDF writer is not installed.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ttrpg_extract import extract
from ttrpg_extract.extract import ExtractionError, blocks_from_docling, extraction_report, to_top_origin
from ttrpg_extract.models import BBox, Fingerprint

FP = Fingerprint(page_count=2, title="Synthetic Rulebook")
VERSION = "0.0.0-synthetic"
LETTER = (612.0, 792.0)


# -- hand-built Docling documents ------------------------------------------------


def bl(left: float, t: float, right: float, b: float) -> dict:
    """A box as Docling gives item boxes: measured up from the page bottom, t > b."""
    return {"l": left, "t": t, "r": right, "b": b, "coord_origin": "BOTTOMLEFT"}


def tl(left: float, t: float, right: float, b: float) -> dict:
    """A box measured down from the page top, as Docling gives table cells."""
    return {"l": left, "t": t, "r": right, "b": b, "coord_origin": "TOPLEFT"}


def prov(page: int = 1, bbox: dict | None = None) -> dict:
    return {"page_no": page, "bbox": bbox or bl(54.0, 700.0, 294.0, 680.0), "charspan": [0, 0]}


class Doc:
    """Builds the dict `DoclingDocument.export_to_dict()` would give."""

    def __init__(self, pages: dict[int, tuple[float, float]] | None = None) -> None:
        pages = pages or {1: LETTER, 2: LETTER}
        self.d: dict = {
            "schema_name": "DoclingDocument",
            "version": "1.11.0",
            "name": "synthetic",
            "furniture": self._root("furniture"),
            "body": self._root("body"),
            "groups": [],
            "texts": [],
            "pictures": [],
            "tables": [],
            "key_value_items": [],
            "form_items": [],
            "pages": {str(n): {"size": {"width": w, "height": h}, "page_no": n} for n, (w, h) in pages.items()},
        }

    @staticmethod
    def _root(name: str) -> dict:
        return {"self_ref": f"#/{name}", "children": [], "content_layer": name, "name": "_root_", "label": "unspecified"}

    def node(self, ref: str) -> dict:
        target = self.d
        for part in ref[2:].split("/"):
            target = target[int(part)] if isinstance(target, list) else target[part]
        return target

    def _add(self, collection: str, parent: str, node: dict) -> str:
        ref = f"#/{collection}/{len(self.d[collection])}"
        node = {"self_ref": ref, "parent": {"$ref": parent}, "children": [], **node}
        self.d[collection].append(node)
        self.node(parent)["children"].append({"$ref": ref})
        return ref

    def text(self, text: str, label: str = "text", *, parent: str = "#/body", provs=None, layer: str = "body", **more) -> str:
        provs = [prov()] if provs is None else provs
        return self._add("texts", parent, {"content_layer": layer, "label": label, "prov": provs, "orig": text, "text": text, **more})

    def group(self, label: str = "list", *, parent: str = "#/body") -> str:
        return self._add("groups", parent, {"content_layer": "body", "name": label, "label": label})

    def picture(self, *, parent: str = "#/body", provs=None) -> str:
        provs = [prov()] if provs is None else provs
        return self._add("pictures", parent, {"content_layer": "body", "label": "picture", "prov": provs, "captions": []})

    def table(self, cells: list[dict], rows: int, cols: int, *, grid: bool = True, label: str = "table", provs=None) -> str:
        data: dict = {"table_cells": cells, "num_rows": rows, "num_cols": cols}
        if grid:  # Docling exports the grid as well: a spanning cell fills every slot it covers
            empty = {"text": ""}
            data["grid"] = [[empty for _ in range(cols)] for _ in range(rows)]
            for c in cells:
                for i in range(c["start_row_offset_idx"], c["end_row_offset_idx"]):
                    for j in range(c["start_col_offset_idx"], c["end_col_offset_idx"]):
                        data["grid"][i][j] = c
        provs = [prov()] if provs is None else provs
        return self._add("tables", "#/body", {"content_layer": "body", "label": label, "prov": provs, "data": data})

    def reorder(self, parent: str, refs: list[str]) -> None:
        """Set a node's reading order explicitly, independent of list position."""
        assert sorted(refs) == sorted(c["$ref"] for c in self.node(parent)["children"])
        self.node(parent)["children"] = [{"$ref": r} for r in refs]


def cell(text: str, row: int, col: int, *, row_span: int = 1, col_span: int = 1) -> dict:
    return {
        "bbox": tl(60.0 + 80 * col, 400.0 + 16 * row, 130.0 + 80 * col, 412.0 + 16 * row),
        "row_span": row_span,
        "col_span": col_span,
        "start_row_offset_idx": row,
        "end_row_offset_idx": row + row_span,
        "start_col_offset_idx": col,
        "end_col_offset_idx": col + col_span,
        "text": text,
        "column_header": row == 0,
        "row_header": False,
        "row_section": False,
    }


def build(doc: Doc | dict):
    return blocks_from_docling(doc.d if isinstance(doc, Doc) else doc, "synth", FP, VERSION)


def by_id(book) -> dict:
    return {b.id: b for b in book.blocks}


# -- reading order -----------------------------------------------------------------


def test_reading_order_follows_the_tree_not_list_position():
    d = Doc()
    last = d.text("Zarrow closes the page.")  # texts/0, but read last
    lst = d.group("list")
    inner = d.group("inline", parent=lst)
    item_b = d.text("vendle", "list_item", parent=lst)  # texts/1
    frag = d.text("orrin", parent=inner)  # texts/2
    item_a = d.text("tassik", "list_item", parent=lst)  # texts/3
    head = d.text("Quillon Rules", "section_header", level=1)  # texts/4
    table = d.table([cell("Murn", 0, 0)], 1, 1)
    d.reorder(lst, [item_a, inner, item_b])
    d.reorder("#/body", [head, lst, table, last])

    book = build(d)

    assert [b.id for b in book.blocks] == [head, item_a, frag, item_b, table, last]
    assert [b.id for b in book.blocks] == ["#/texts/4", "#/texts/3", "#/texts/2", "#/texts/1", "#/tables/0", "#/texts/0"]
    assert [b.order for b in book.blocks] == [0, 1, 2, 3, 4, 5]
    assert not any(b.id.startswith("#/groups/") for b in book.blocks)


def test_children_of_items_are_followed_caption_under_its_table_and_text_inside_a_picture():
    d = Doc()
    table = d.table([cell("Murn", 0, 0)], 1, 1)
    caption = d.text("Table of murn", "caption", parent=table)
    picture = d.picture()
    label = d.text("Orrin Keep", parent=picture)
    figure_caption = d.text("Figure of orrin", "caption", parent=picture)
    d.node(picture)["captions"] = [{"$ref": figure_caption}]
    after = d.text("Vendle follows.")

    book = build(d)

    assert [b.id for b in book.blocks] == [table, caption, picture, label, figure_caption, after]
    assert by_id(book)[caption].label == "caption"
    # Text printed inside the picture is a block like any other, and is counted;
    # the picture's own caption is not "inside" it.
    assert by_id(book)[label].label == "text" and not by_id(book)[label].furniture
    assert extraction_report(book, doc=d.d)["source"]["inside_picture"] == 1


def test_block_id_is_docling_self_ref_verbatim():
    d = Doc()
    refs = [d.text("Orrin."), d.picture(), d.table([cell("Murn", 0, 0)], 1, 1)]
    assert [b.id for b in build(d).blocks] == refs == ["#/texts/0", "#/pictures/0", "#/tables/0"]


# -- geometry ------------------------------------------------------------------------


def test_bottom_origin_box_is_mirrored_through_the_page_height():
    # A 13-point line whose upper edge is 82 points below the top of a 792-point page.
    assert to_top_origin(bl(54.0, 710.0, 174.0, 697.0), 792.0) == BBox(x0=54.0, top=82.0, x1=174.0, bottom=95.0)


def test_top_origin_box_passes_through():
    assert to_top_origin(tl(54.0, 82.0, 174.0, 95.0), 792.0) == BBox(x0=54.0, top=82.0, x1=174.0, bottom=95.0)


def test_both_origins_describe_the_same_box_on_each_pages_own_height():
    d = Doc({1: (612.0, 792.0), 2: (500.0, 600.0)})
    a = d.text("Orrin.", provs=[prov(1, bl(54.0, 710.0, 174.0, 697.0))])
    b = d.text("Orrin.", provs=[prov(1, tl(54.0, 82.0, 174.0, 95.0))])
    c = d.text("Vendle.", provs=[prov(2, bl(40.0, 518.0, 160.0, 505.0))])  # 600 - 518 = 82
    e = d.text("Vendle.", provs=[prov(2, tl(40.0, 82.0, 160.0, 95.0))])

    blocks = by_id(build(d))

    assert blocks[a].bbox == blocks[b].bbox == BBox(x0=54.0, top=82.0, x1=174.0, bottom=95.0)
    assert blocks[c].bbox == blocks[e].bbox == BBox(x0=40.0, top=82.0, x1=160.0, bottom=95.0)
    for block in blocks.values():
        assert block.bbox.top < block.bbox.bottom and block.bbox.height == 13.0


@pytest.mark.parametrize(
    "bbox, message",
    [
        ({"l": 1.0, "t": 9.0, "r": 5.0, "b": 2.0, "coord_origin": "CENTER"}, "unknown coord_origin"),
        ({"l": 1.0, "t": 9.0, "r": 5.0, "b": 2.0}, "missing 'coord_origin'"),
        (tl(1.0, 9.0, 5.0, 2.0), "inverted"),  # bottom-origin numbers under a top-origin flag
        (bl(1.0, 2.0, 5.0, 9.0), "inverted"),
        (bl(5.0, 9.0, 1.0, 2.0), "inverted"),
    ],
)
def test_a_box_that_cannot_be_trusted_is_an_error(bbox, message):
    with pytest.raises(ExtractionError, match=message):
        to_top_origin(bbox, 792.0)


def test_a_bad_box_is_reported_with_its_block_and_page():
    d = Doc()
    d.text("Orrin.")
    bad = d.text("Vendle.", provs=[prov(2, tl(1.0, 9.0, 5.0, 2.0))])
    with pytest.raises(ExtractionError, match=rf"{bad} on page 2: bbox is inverted"):
        build(d)


def test_placement_on_a_page_the_document_does_not_describe_is_an_error():
    d = Doc({1: LETTER})
    d.text("Orrin.", provs=[prov(3)])
    with pytest.raises(ExtractionError, match="page 3"):
        build(d)


def test_page_sizes_come_from_the_documents_pages():
    d = Doc({1: (612.0, 792.0), 2: (500.0, 600.0)})
    d.text("Orrin.")
    assert build(d).page_sizes == {1: (612.0, 792.0), 2: (500.0, 600.0)}


# -- spans and provenance ------------------------------------------------------------


def test_one_span_per_provenance_entry_first_is_primary():
    d = Doc()
    ref = d.text(
        "A paragraph that turns the page.",
        provs=[prov(1, bl(318.0, 322.0, 558.0, 79.0)), prov(2, bl(54.0, 717.0, 294.0, 513.0))],
    )
    block = by_id(build(d))[ref]

    assert [s.page for s in block.spans] == [1, 2]
    assert block.page == 1
    assert block.bbox == BBox(x0=318.0, top=470.0, x1=558.0, bottom=713.0)
    assert block.spans[1].bbox == BBox(x0=54.0, top=75.0, x1=294.0, bottom=279.0)


def test_item_without_provenance_is_skipped_counted_and_takes_no_ordinal():
    d = Doc()
    first = d.text("Orrin.")
    ghost = d.text("Unplaced.", provs=[])
    absent = d.text("Unplaced too.")
    del d.node(absent)["prov"]
    last = d.text("Vendle.")

    book = build(d)

    assert [(b.id, b.order) for b in book.blocks] == [(first, 0), (last, 1)]
    report = extraction_report(book, doc=d.d)
    assert report["skipped_no_provenance"] == 2
    assert report["source"]["skipped_no_provenance_ids"] == [ghost, absent]
    assert extraction_report(book)["skipped_no_provenance"] is None  # not measurable from the blocks alone


# -- labels and furniture ------------------------------------------------------------


@pytest.mark.parametrize(
    "docling_label, expected",
    [
        ("text", "text"),
        ("paragraph", "text"),
        ("section_header", "section_header"),
        ("title", "title"),
        ("list_item", "list_item"),
        ("caption", "caption"),
        ("footnote", "footnote"),
        ("formula", "formula"),
        ("code", "code"),
        ("page_header", "page_header"),
        ("page_footer", "page_footer"),
        ("checkbox_selected", "other"),
        ("a_label_docling_adds_next_year", "other"),
    ],
)
def test_label_mapping(docling_label, expected):
    d = Doc()
    ref = d.text("Orrin vendle.", docling_label)
    block = by_id(build(d))[ref]
    assert block.label == expected
    assert block.text == "Orrin vendle."  # an unmapped label still yields its block


def test_unmapped_labels_are_counted_by_name():
    d = Doc()
    d.text("Orrin.", "checkbox_selected")
    d.text("Vendle.", "checkbox_selected")
    d.text("Tassik.")
    report = extraction_report(build(d), doc=d.d)
    assert report["by_label"] == {"other": 2, "text": 1}
    assert report["source"]["unmapped_labels"] == {"checkbox_selected": 2}
    assert report["source"]["docling_labels"] == {"checkbox_selected": 2, "text": 1}


def test_heading_level_only_for_section_headers():
    d = Doc()
    head = d.text("Quillon Rules", "section_header", level=2)
    title = d.text("The Book of Orrin", "title")
    body = d.text("Vendle.")
    blocks = by_id(build(d))
    assert (blocks[head].heading_level, blocks[title].heading_level, blocks[body].heading_level) == (2, None, None)


def test_furniture_by_label_by_layer_and_by_root_is_flagged_and_kept_in_place():
    d = Doc()
    header = d.text("Orrin Compendium", "page_header", layer="furniture")
    body = d.text("Vendle tassik.")
    layer_only = d.text("margin tab", "text", layer="furniture")
    label_only = d.text("7", "page_footer", layer="body")
    watermark = d.text("faint mark", "text", layer="background")
    tail = d.text("Zarrow.")
    legacy = d.text("old footer", "text", parent="#/furniture", layer="body")

    book = build(d)

    # Where Docling's tree holds them; the furniture root is read after the body.
    assert [b.id for b in book.blocks] == [header, body, layer_only, label_only, watermark, tail, legacy]
    assert [b.order for b in book.blocks] == list(range(7))
    assert {b.id: b.furniture for b in book.blocks} == {
        header: True,
        body: False,
        layer_only: True,
        label_only: True,
        watermark: True,
        tail: False,
        legacy: True,
    }
    report = extraction_report(book, doc=d.d)
    assert report["furniture"] == 5
    assert report["source"]["content_layers"] == {"background": 1, "body": 4, "furniture": 2}


# -- tables and pictures ---------------------------------------------------------------


def test_table_text_and_shape():
    d = Doc()
    cells = [
        cell("Murn", 0, 0),
        cell("Quill", 0, 1),
        cell("Tass", 0, 2),
        cell("orrin", 1, 0),
        cell("3", 1, 1),
        cell("-", 1, 2),
        cell("vendle", 2, 0),
        # (2, 1) is an empty slot
        cell("12", 2, 2),
    ]
    ref = d.table(cells, 3, 3)
    block = by_id(build(d))[ref]

    assert block.label == "table"
    assert block.text == "Murn | Quill | Tass\norrin | 3 | -\nvendle |  | 12"
    assert block.table_shape == (3, 3)


def test_spanning_cell_fills_every_slot_and_cell_breaks_cannot_add_rows():
    d = Doc()
    cells = [cell("Murn\nof  Quill", 0, 0, col_span=2), cell("orrin", 1, 0), cell("3", 1, 1)]
    ref = d.table(cells, 2, 2)
    block = by_id(build(d))[ref]

    assert block.text == "Murn of Quill | Murn of Quill\norrin | 3"
    assert block.table_shape == (2, 2)
    assert len(block.text.split("\n")) == block.table_shape[0]


def test_grid_rebuilt_from_cells_matches_the_exported_grid():
    cells = [cell("Murn", 0, 0, col_span=2), cell("orrin", 1, 0), cell("3", 1, 1), cell("tall", 0, 2, row_span=2)]
    with_grid, without = Doc(), Doc()
    with_grid.table(copy.deepcopy(cells), 2, 3, grid=True)
    without.table(copy.deepcopy(cells), 2, 3, grid=False)

    a, b = build(with_grid).blocks[0], build(without).blocks[0]

    assert a == b
    assert a.text == "Murn | Murn | tall\norrin | 3 | tall"


def test_table_of_contents_arrives_as_a_table():
    d = Doc()
    ref = d.table([cell("Orrin", 0, 0), cell("12", 0, 1)], 1, 2, label="document_index")
    block = by_id(build(d))[ref]
    assert (block.label, block.table_shape, block.text) == ("table", (1, 2), "Orrin | 12")


def test_table_whose_grid_disagrees_with_its_declared_shape_is_an_error():
    d = Doc()
    ref = d.table([cell("Murn", 0, 0), cell("Quill", 0, 1)], 1, 2)
    d.node(ref)["data"]["num_cols"] = 3
    with pytest.raises(ExtractionError, match="grid"):
        build(d)


def test_picture_has_empty_text_and_no_shape():
    d = Doc()
    ref = d.picture()
    d.node(ref)["text"] = "should never be read"
    block = by_id(build(d))[ref]
    assert (block.label, block.text, block.table_shape) == ("picture", "", None)


# -- a tree that is not a tree ------------------------------------------------------------


def test_unresolvable_reference_is_an_error():
    d = Doc()
    d.text("Orrin.")
    d.d["body"]["children"].append({"$ref": "#/texts/9"})
    with pytest.raises(ExtractionError, match="#/texts/9 does not resolve"):
        build(d)


def test_reference_reached_twice_is_an_error():
    d = Doc()
    ref = d.text("Orrin.")
    d.d["body"]["children"].append({"$ref": ref})
    with pytest.raises(ExtractionError, match="reached twice"):
        build(d)


def test_cycle_is_an_error_not_a_hang():
    d = Doc()
    outer = d.group()
    inner = d.group(parent=outer)
    d.node(inner)["children"].append({"$ref": outer})
    with pytest.raises(ExtractionError, match="reached twice"):
        build(d)


def test_document_without_a_body_is_an_error():
    d = Doc()
    del d.d["body"]
    with pytest.raises(ExtractionError, match="no body"):
        build(d)


def test_item_the_tree_never_reaches_is_not_a_block_and_is_counted():
    d = Doc()
    kept = d.text("Orrin.")
    orphan = d.text("Left behind.")
    d.reorder("#/body", [kept, orphan])
    d.d["body"]["children"] = [{"$ref": kept}]

    book = build(d)

    assert [b.id for b in book.blocks] == [kept]
    assert extraction_report(book, doc=d.d)["source"]["unreachable"] == [orphan]


# -- determinism ------------------------------------------------------------------------


def _mixed() -> Doc:
    d = Doc()
    d.text("Orrin Compendium", "page_header", layer="furniture")
    d.text("Quillon Rules", "section_header", level=1)
    lst = d.group()
    d.text("tassik", "list_item", parent=lst)
    d.text("vendle", "list_item", parent=lst)
    d.table([cell("Murn", 0, 0), cell("Quill", 0, 1), cell("orrin", 1, 0), cell("3", 1, 1)], 2, 2)
    d.picture(provs=[prov(1, bl(318.0, 600.0, 518.0, 480.0))])
    d.text("A paragraph that turns.", provs=[prov(1, bl(318.0, 322.0, 558.0, 79.0)), prov(2, bl(54.0, 717.0, 294.0, 513.0))])
    d.text("Unplaced.", provs=[])
    d.text("2", "page_footer", layer="furniture", provs=[prov(2, bl(540.0, 42.0, 545.0, 34.0))])
    return d


def test_same_dict_same_blocks_and_the_dict_is_not_changed():
    d = _mixed()
    before = copy.deepcopy(d.d)

    first, second = build(d), build(copy.deepcopy(d.d))

    assert first == second
    assert first.model_dump_json() == second.model_dump_json()
    assert d.d == before


def test_blocks_survive_the_documents_trip_through_json():
    """`docling.json` is reloaded from disk; in memory the page keys may be ints."""
    d = _mixed()
    in_memory = dict(d.d, pages={int(k): v for k, v in d.d["pages"].items()})
    assert build(in_memory) == build(json.loads(json.dumps(d.d))) == build(d)


# -- report -----------------------------------------------------------------------------


def test_report_is_numbers_and_ids_only():
    d = _mixed()
    book = build(d)

    report = extraction_report(book)

    assert report == {
        "book": "synth",
        "docling_version": VERSION,
        "fingerprint_page_count": 2,
        "pages_extracted": 2,
        "pages_without_blocks": [],
        "blocks": 8,
        "by_label": {"list_item": 2, "page_footer": 1, "page_header": 1, "picture": 1, "section_header": 1, "table": 1, "text": 1},
        "by_page": {1: 7, 2: 1},
        "furniture": 2,
        "multi_span": 1,
        "cross_page": 1,
        "tables": [{"id": "#/tables/0", "page": 1, "rows": 2, "cols": 2}],
        "skipped_no_provenance": None,  # not measured without the document
        "source": None,
    }
    words = {w for b in book.blocks for w in b.text.split() if len(w) > 2}
    assert not words & set(json.dumps(extraction_report(book, doc=d.d)).replace('"', " ").split())


def test_report_with_the_document_counts_what_the_blocks_cannot_show():
    d = _mixed()
    report = extraction_report(build(d), doc=d.d)
    assert report["skipped_no_provenance"] == 1
    assert report["source"] == {
        "skipped_no_provenance_ids": ["#/texts/5"],
        "unreachable": [],
        "inside_picture": 0,
        "docling_labels": {"list_item": 2, "page_footer": 1, "page_header": 1, "picture": 1, "section_header": 1, "table": 1, "text": 1},
        "unmapped_labels": {},
        "content_layers": {"body": 6, "furniture": 2},
    }


def test_report_refuses_a_document_the_blocks_did_not_come_from():
    other = _mixed()
    other.text("One more.")
    with pytest.raises(ExtractionError, match="not derived"):
        extraction_report(build(_mixed()), doc=other.d)


def test_report_names_pages_that_hold_no_block():
    d = Doc({1: LETTER, 2: LETTER, 3: LETTER})
    d.text("Orrin.", provs=[prov(1)])
    d.text("Vendle.", provs=[prov(3)])
    assert extraction_report(build(d))["pages_without_blocks"] == [2]


# -- the functions that touch Docling or a PDF ----------------------------------------------


def test_importing_the_module_loads_neither_docling_nor_pypdfium2():
    code = (
        "import sys, ttrpg_extract.extract as e\n"
        "e.blocks_from_docling\n"
        "loaded = [m for m in ('docling', 'docling_core', 'pypdfium2') if m in sys.modules]\n"
        "sys.exit(repr(loaded) if loaded else 0)\n"
    )
    src = str(Path(extract.__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=src)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("pages", [(0, 2), (3, 2), (-1, -1)])
def test_convert_rejects_a_bad_page_range_before_touching_docling(pages, tmp_path):
    with pytest.raises(ValueError, match="1-based"):
        extract.convert(tmp_path / "never-opened.pdf", pages=pages)


def test_fingerprint_of_a_pdf_without_a_metadata_title_has_an_empty_title(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pypdfium2")
    path = tmp_path / "untitled.pdf"
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=PAGE_W, height=PAGE_H)
    doc.save(str(path))
    doc.close()

    assert extract.fingerprint(path) == Fingerprint(page_count=3, title="")
    assert extract.fingerprint(str(path)) == extract.fingerprint(path)


def test_docling_version_is_the_installed_package_version():
    pytest.importorskip("docling")
    from importlib import metadata

    assert extract.docling_version() == metadata.version("docling") != ""


# -- integration: a real conversion of a synthetic PDF ----------------------------------------

TITLE = "Grimoire of Velmire"
HEADINGS = ("Tossel Reckoning", "Murth Ladder", "Kestle Warding", "Hollin Tarrow")
TABLE_ROWS = (("Feldane", "Obrik", "Varn"), ("sallow", "3", "12"), ("perrin", "5", "18"), ("dusk", "8", "-"), ("ombra", "11", "30"))
WORDS = (
    "brannock velmire tossel quandry murth feldane obrik sallow perrin dusk ombra "
    "kestle varn hollin tarrow wend ilmar frosk dunnel yarrow pell corvane"
).split()
PAGE_W, PAGE_H = LETTER
COLUMNS = ((54.0, 294.0), (318.0, 558.0))
TOP, BOTTOM = 72.0, 720.0
FOOTER_BASELINE = 756.0


def _sentence(seed: int, count: int) -> str:
    words = " ".join(WORDS[(seed * 7 + i * 5 + i // 3) % len(WORDS)] for i in range(count))
    return words[0].upper() + words[1:] + "."


def write_synthetic_pdf(pymupdf, path: Path) -> int:
    """Two letter pages, two columns: headings, paragraphs (one runs over the
    column turn, one over the page turn), a ruled 5x3 table, and a running
    footer with a folio on each page. Invented words only. Returns the page count."""
    doc = pymupdf.open()
    font = pymupdf.Font("helv")
    at = {"page": None, "col": 0, "y": TOP}

    def new_page() -> None:
        at["page"] = doc.new_page(width=PAGE_W, height=PAGE_H)
        at["col"], at["y"] = 0, TOP
        at["page"].insert_text((54, FOOTER_BASELINE), TITLE, fontsize=8, fontname="helv")
        at["page"].insert_text((540, FOOTER_BASELINE), str(doc.page_count), fontsize=8, fontname="helv")

    def turn() -> None:
        if at["col"] == 0:
            at["col"], at["y"] = 1, TOP
        else:
            new_page()

    def heading(text: str) -> None:
        if at["y"] + 40 > BOTTOM:
            turn()
        at["y"] += 6
        at["page"].insert_text((COLUMNS[at["col"]][0], at["y"] + 14), text, fontsize=14, fontname="hebo")
        at["y"] += 24

    def paragraph(text: str) -> None:
        width = COLUMNS[0][1] - COLUMNS[0][0]
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and font.text_length(trial, 10) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
        for ln in lines:
            if at["y"] + 13 > BOTTOM:
                turn()
            at["page"].insert_text((COLUMNS[at["col"]][0], at["y"] + 10), ln, fontsize=10, fontname="helv")
            at["y"] += 13
        at["y"] += 7

    def table(rows) -> None:
        x0, x1 = COLUMNS[at["col"]]
        row_h, y, page = 16.0, at["y"], at["page"]
        col_w = (x1 - x0) / len(rows[0])
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                page.insert_text((x0 + c * col_w + 4, y + r * row_h + 11.5), value, fontsize=9, fontname="hebo" if r == 0 else "helv")
        for r in range(len(rows) + 1):
            page.draw_line((x0, y + r * row_h), (x1, y + r * row_h), width=0.6)
        for c in range(len(rows[0]) + 1):
            page.draw_line((x0 + c * col_w, y), (x0 + c * col_w, y + row_h * len(rows)), width=0.6)
        at["y"] = y + row_h * len(rows) + 10

    new_page()
    heading(HEADINGS[0])
    paragraph(_sentence(1, 60))
    paragraph(_sentence(2, 45))
    heading(HEADINGS[1])
    paragraph(_sentence(3, 50))
    table(TABLE_ROWS)
    paragraph(_sentence(4, 70))
    paragraph(_sentence(5, 160))  # runs over the column turn
    heading(HEADINGS[2])
    paragraph(_sentence(6, 80))
    paragraph(_sentence(7, 260))  # runs over the page turn
    heading(HEADINGS[3])
    paragraph(_sentence(8, 60))
    paragraph(_sentence(9, 40))
    doc.set_metadata({"title": TITLE})
    pages = doc.page_count
    doc.save(str(path))
    doc.close()
    return pages


@pytest.mark.docling
def test_real_conversion_of_a_synthetic_two_column_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("docling")
    pytest.importorskip("pypdfium2")
    from docling_core.types.doc import ContentLayer, DoclingDocument

    pdf = tmp_path / "synthetic.pdf"
    assert write_synthetic_pdf(pymupdf, pdf) == 2

    fp = extract.fingerprint(pdf)
    assert fp == Fingerprint(page_count=2, title=TITLE)

    doc = extract.convert(pdf)
    assert doc == json.loads(json.dumps(doc)), "convert returns exactly what a reload of docling.json gives"
    book = blocks_from_docling(doc, "synth", fp, extract.docling_version())
    assert book == blocks_from_docling(json.loads(json.dumps(doc)), "synth", fp, extract.docling_version())

    # Pages and ids.
    assert book.page_sizes == {1: LETTER, 2: LETTER}
    ids = [b.id for b in book.blocks]
    assert len(ids) == len(set(ids)) and len(ids) >= 12
    assert [b.order for b in book.blocks] == list(range(len(ids)))

    # Order is Docling's own: its iterator over every layer gives the same ids.
    reference = DoclingDocument.model_validate(doc)
    theirs = [
        item.self_ref
        for item, _ in reference.iterate_items(included_content_layers=set(ContentLayer), traverse_pictures=True)
        if getattr(item, "prov", None)
    ]
    assert ids == theirs

    # Every box lies on its page, right way up.
    for block in book.blocks:
        for span in block.spans:
            width, height = book.page_sizes[span.page]
            box = span.bbox
            assert -2.0 <= box.x0 < box.x1 <= width + 2.0, block.id
            assert -2.0 <= box.top < box.bottom <= height + 2.0, block.id

    # Top-origin: things sit where they were drawn, measured from the top.
    def one(text: str):
        found = [b for b in book.blocks if b.text == text]
        assert len(found) == 1, f"{len(found)} blocks with a known text of {len(text)} characters"
        return found[0]

    first_heading = one(HEADINGS[0])  # drawn first, with its baseline 92 points down page 1
    assert first_heading.page == 1 and 70.0 < first_heading.bbox.top < first_heading.bbox.bottom < 100.0
    assert first_heading.bbox.x0 < COLUMNS[0][1]
    footers = [b for b in book.blocks if b.text == TITLE]
    assert sorted(b.page for b in footers) == [1, 2]
    for footer in footers:  # drawn on a baseline 36 points above the bottom edge
        assert FOOTER_BASELINE - 12.0 < footer.bbox.top < footer.bbox.bottom < FOOTER_BASELINE + 4.0
        assert footer.furniture

    # Reading order: headings as written, left column before right, page 1 before page 2.
    positions = [one(h).order for h in HEADINGS]
    assert positions == sorted(positions)
    assert book.blocks[0].id == first_heading.id
    assert [b.page for b in book.blocks] == sorted(b.page for b in book.blocks)
    third = one(HEADINGS[2])  # top of the right column on page 1
    assert third.page == 1 and third.bbox.x0 > COLUMNS[0][1]
    body_pages = {b.page for b in book.blocks if not b.furniture}
    assert body_pages == {1, 2}

    # The table: one block, with the grid as drawn.
    tables = [b for b in book.blocks if b.label == "table"]
    assert len(tables) == 1
    assert tables[0].table_shape == (5, 3)
    assert tables[0].text == "\n".join(" | ".join(row) for row in TABLE_ROWS)
    assert tables[0].page == 1 and tables[0].bbox.x1 < COLUMNS[1][0]

    # The report agrees, and nothing was skipped or orphaned.
    report = extraction_report(book, doc=doc)
    assert report["blocks"] == len(ids)
    assert report["fingerprint_page_count"] == report["pages_extracted"] == 2
    assert report["tables"] == [{"id": tables[0].id, "page": 1, "rows": 5, "cols": 3}]
    assert report["furniture"] >= 2
    assert report["skipped_no_provenance"] == 0
    assert report["source"]["unreachable"] == []
    assert report["source"]["unmapped_labels"] == {}

    # A pilot of page 2 alone: only that page, and the fingerprint is still the whole file's.
    pilot = blocks_from_docling(extract.convert(pdf, pages=(2, 2)), "synth", extract.fingerprint(pdf), extract.docling_version())
    assert pilot.page_sizes == {2: LETTER}
    assert pilot.blocks and {s.page for b in pilot.blocks for s in b.spans} == {2}
    assert pilot.fingerprint.page_count == 2


def test_parent_link_is_kept_for_children_of_items_only():
    d = Doc()
    plain = d.text("vendle orrin")
    table = d.table([cell("murn", 0, 0)], 1, 1)
    caption = d.text("Table of murn", "caption", parent=table)
    lst = d.group("list")
    item = d.text("tassik", "list_item", parent=lst)
    blocks = by_id(build(d))
    assert blocks[caption].parent_id == table
    assert blocks[plain].parent_id is None  # hangs from the body root
    assert blocks[item].parent_id is None  # hangs from a group, not an item
    assert blocks[table].parent_id is None


class _FakeChild:
    """Stands in for subprocess.run: exits with scripted codes, and writes the
    result file only on a zero exit, as the real child does."""

    def __init__(self, codes, payload):
        self.codes, self.payload, self.calls = list(codes), payload, []

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        code = self.codes.pop(0)
        if code == 0:
            Path(command[6]).write_text(json.dumps(self.payload), encoding="utf-8")
        return type("Done", (), {"returncode": code})()


def test_isolated_conversion_retries_a_crashed_child_and_cleans_up(tmp_path):
    scratch = tmp_path / "book" / "docling.partial.json"
    child = _FakeChild([127, 0], {"name": "vendle"})
    doc = extract.convert_isolated("book.pdf", scratch, pages=(2, 3), run=child)
    assert doc == {"name": "vendle"}
    assert len(child.calls) == 2 and child.calls[0][-2:] == ["2", "3"]
    assert not scratch.exists()  # book text does not outlive the call


def test_isolated_conversion_gives_up_after_its_attempts_and_names_the_exit_codes(tmp_path):
    child = _FakeChild([127, 127, 127], {})
    with pytest.raises(ExtractionError, match=r"3 attempt.*\[127, 127, 127\]"):
        extract.convert_isolated("book.pdf", tmp_path / "s.json", run=child)


def test_isolated_conversion_does_not_retry_a_refusal(tmp_path):
    child = _FakeChild([3, 0], {})
    with pytest.raises(ExtractionError, match=r"1 attempt"):
        extract.convert_isolated("book.pdf", tmp_path / "s.json", run=child)
    assert len(child.calls) == 1


def test_isolated_conversion_passes_a_chosen_device_to_the_child(tmp_path):
    child = _FakeChild([0], {"name": "vendle"})
    extract.convert_isolated("book.pdf", tmp_path / "s.json", device="cuda", run=child)
    assert child.calls[0][-2:] == ["--device", "cuda"]
    child = _FakeChild([0], {"name": "vendle"})
    extract.convert_isolated("book.pdf", tmp_path / "s.json", run=child)
    assert "--device" not in child.calls[0]


def test_an_unknown_device_is_refused_before_any_child_runs(tmp_path):
    child = _FakeChild([0], {})
    with pytest.raises(ValueError, match="device"):
        extract.convert_isolated("book.pdf", tmp_path / "s.json", device="rocm", run=child)
    assert child.calls == []


@pytest.mark.docling
def test_a_device_pytorch_does_not_have_is_refused_rather_than_run_on_the_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    with pytest.raises(ExtractionError, match="device cuda is not available"):
        extract.convert(tmp_path / "missing.pdf", device="cuda")


def test_a_region_over_separate_paragraphs_is_left_out_and_others_stay():
    paragraphs = [("text", 0.76, (36, 129, 576, 224)), ("text", 0.73, (36, 237, 577, 332)), ("section_header", 0.62, (36, 113, 100, 124))]
    over = ("text", 0.68, (36, 112, 577, 340))
    assert extract.doubled_regions([*paragraphs, over]) == [3]
    assert extract.doubled_regions(paragraphs) == []
    # Surer than what lies in it, over one paragraph only, mostly over empty ground, or no text at all: it stays.
    assert extract.doubled_regions([*paragraphs, ("text", 0.9, over[2])]) == []
    assert extract.doubled_regions([paragraphs[0], over]) == []
    assert extract.doubled_regions([*paragraphs, ("text", 0.5, (36, 112, 577, 700))]) == []
    assert extract.doubled_regions([*paragraphs, ("table", 0.5, over[2])]) == []
    # A heading read inside a paragraph, and surer, does not stand in the paragraph's place.
    assert extract.doubled_regions([*paragraphs, over, ("section_header", 0.9, (36, 237, 300, 249))]) == [3]
    # Of two such regions, one inside the other, both go.
    assert extract.doubled_regions([*paragraphs, over, ("text", 0.6, (36, 112, 577, 400))]) == [3, 4]
