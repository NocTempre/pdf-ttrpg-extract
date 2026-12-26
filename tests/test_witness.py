"""Other readings of a table beside the extraction's (D167), on invented tables, a stand-in detector and a stand-in reader."""

from __future__ import annotations

import csv
import hashlib

import pytest
from test_cellcheck import BANDS, COLS, LEFT, MERGED, MERGED_BANDS, PAGE, RIGHT, ROWS, SIZE, TOP, check, printed, stored, table

from ttrpg_extract import cellcheck, cli, ocr, paths, store, witness
from ttrpg_extract.witness import Cell, Grid, Seen

EDGES = (*COLS, RIGHT)


def boxes(high=4, wide=3, top=TOP, lead=12.0, score=0.9):
    """A box round each printed cell."""
    return [Seen((EDGES[c] - 2, top + r * lead, EDGES[c + 1] - 8, top + (r + 1) * lead - 1), score) for r in range(high) for c in range(wide)]


def there(rows=ROWS, foot=148, bands=BANDS, turn=0):
    return cellcheck.read_table(table(rows, bands, foot), 1, {"text": printed(rows)}, {0: SIZE}, height=PAGE[1])[1]


def test_the_boxes_part_rows_the_extraction_merged():
    assert check(MERGED, MERGED_BANDS, printed(ROWS), 148).merged
    held = cellcheck.read_table(table(MERGED, MERGED_BANDS, 148), 1, {"text": printed(ROWS)}, {0: SIZE}, height=PAGE[1])[1]
    grid, found = witness.judged("#/tables/0", 1, boxes(), held, {"text": printed(ROWS)}, 0)
    assert [tuple(r) for r in grid.lines()] == ROWS and not any(found.counts().values())
    assert all(w.cell is None or w.cell.row < 3 for w in held.words), "the extraction's own reading is left as it was"


def test_a_box_drawn_twice_is_one_cell_and_a_row_in_no_box_is_a_defect():
    twice = [*boxes(), Seen((EDGES[0], TOP, EDGES[1] - 9, TOP + 11), 0.5)]
    assert witness.judged("t", 1, twice, there(), {"text": printed(ROWS)}, 0)[0].lines() == [list(r) for r in ROWS]
    short = [s for s in boxes() if s.box[1] < TOP + 36]
    grid, found = witness.judged("t", 1, short, there(), {"text": printed(ROWS)}, 0)
    assert grid.rows == 3 and [m.row for m in found.merged] == [2], "its words go to the nearest box, and the check says so"
    grid, found = witness.judged("t", 1, [s for s in boxes() if s.box[1] < TOP + 24], there(), {"text": printed(ROWS)}, 0)
    assert grid.rows == 2 and len(found.left_out) == 3
    assert witness.judged("t", 1, [], there(), {"text": printed(ROWS)}, 0)[0] == Grid(0, 0)


def test_a_title_over_the_columns_is_one_cell():
    words = [cellcheck._Word(t, t.lower(), (x, 101, x + 5 * len(t), 109)) for t, x in (("Tools", 190), ("of", 218), ("Vorl", 231))]
    held = there()
    held = cellcheck.Printed(held.table, held.size, tuple(words) + tuple(w for w in held.words if w.y > 112))
    grid = witness.grid_of(boxes(), held)[0]
    assert grid.cells[0].text == "Tools of Vorl" and grid.cells[0].cols == 2 and grid.rows == 4


class Boxes:
    """Sees every cell of a crop, or none in a crop taller than `tall` pixels."""

    def __init__(self, scale, tall=10**6, tops=(TOP - witness.PAD,)):
        self.scale, self.tall, self.sizes = scale, tall, []

    def __call__(self, image):
        self.sizes.append(image.size)
        if image.height > self.tall:
            return []
        k, left = self.scale, LEFT - witness.PAD
        lines = max(1, round((image.height / k) / 12.0))
        return [(((b.box[0] - left) * k, r * 12.0 * k, (b.box[2] - left) * k, (r + 1) * 12.0 * k - 1), 0.8) for r in range(lines) for b in boxes(1)] + [((0, 0, 5, 5), 0.01)]


def test_a_table_too_full_for_the_detector_is_looked_at_in_halves():
    pil = pytest.importorskip("PIL.Image")
    held = there()
    image = pil.new("RGB", (round((RIGHT - LEFT + 6) * 2), round((148 - TOP + 6) * 2)))
    whole, halves, blind = Boxes(2), Boxes(2, tall=70), Boxes(2, tall=1)
    assert witness.look(whole, image, held, 2) and len(whole.sizes) == 1
    seen = witness.look(halves, image, held, 2)
    assert len(halves.sizes) == 3 and witness._held(held.words, seen) == len(held.words)
    assert witness.look(blind, image, held, 2) == [] and len(blind.sizes) > 3


def test_the_marks_a_vision_model_writes_are_read_as_a_grid():
    told = "<fcel>Vorl<lcel><nl><fcel>a<fcel>1<nl><ucel><fcel>2<nl></s>"
    grid = witness.grid_from_otsl(told)
    assert grid == Grid(3, 2, (Cell(0, 0, 1, 2, "Vorl"), Cell(1, 0, 2, 1, "a"), Cell(1, 1, 1, 1, "1"), Cell(2, 1, 1, 1, "2")))
    assert grid.lines() == [["Vorl", "Vorl"], ["a", "1"], ["a", "2"]]
    assert witness.grid_from_otsl("no table here") is None


def test_two_grids_are_alike_by_what_stands_where():
    assert witness.alike(ROWS, [*ROWS, ("", "", "")]) == 1
    assert witness.alike(ROWS, [(a, "", b, c) for a, b, c in ROWS]) == 1, "an empty column says nothing"
    assert witness.alike(ROWS, MERGED) < 0.5
    assert witness.alike([], []) == 0


def test_lines_of_ocr_stand_in_for_text_that_cannot_be_read():
    lines = [ocr.Line((x, TOP + 12 * r + 1, x + 20, TOP + 12 * r + 9), t, 0.9) for r, row in enumerate(ROWS) for x, t in zip(COLS, row)]
    held = witness.from_ocr([*lines, ocr.Line((10, 10, 40, 20), "Elsewhere", 0.9)], (LEFT, TOP, RIGHT, 148), 0)
    assert len(held.words) == 12 and witness.grid_of(boxes(), held)[0].lines() == [list(r) for r in ROWS]
    assert witness.from_ocr([], (LEFT, TOP, RIGHT, 148), 0) is None


@pytest.mark.parametrize("turn", (0, 90, 180, 270))
def test_a_crop_is_turned_to_read_upright(turn):
    pil = pytest.importorskip("PIL.Image")
    page = pil.new("RGB", PAGE_PIXELS := (612, 792), "white")
    on_page = (100.0, 200.0, 160.0, 400.0)
    page.paste("red", (100, 200, 160, 400))
    # the corner that is first when the table is read upright
    corner = {0: (100, 200), 90: (100, 390), 180: (150, 390), 270: (150, 200)}[turn]
    page.paste("blue", (*corner, corner[0] + 10, corner[1] + 10))
    part = witness.crop(page, cellcheck._upright(on_page, turn), turn, 1.0)
    assert part.size == ((206, 66) if turn in (90, 270) else (66, 206)) and PAGE_PIXELS == page.size
    assert part.getpixel((7, 7)) == (0, 0, 255)


def told(rows):
    return "".join("".join(f"<fcel>{c}" for c in row) + "<nl>" for row in rows)


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Two books with PDFs, and stand-ins for both models."""
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pypdfium2")
    pytest.importorskip("PIL")
    root, shelf = tmp_path / "data", tmp_path / "pdfs"
    shelf.mkdir()
    for name, grid, bands in (("bad", MERGED, MERGED_BANDS), ("good", ROWS, BANDS)):
        stored(root, name, grid, bands, ROWS)
        doc = pymupdf.open()
        doc.new_page(width=PAGE[0], height=PAGE[1]).insert_text((72, 700), name)
        doc.save(shelf / f"{name}.pdf")
        held = paths.stream_dir(root, name) / "document.json"
        record = store.read_json(held)
        record["pdf"]["sha256"] = hashlib.sha256((shelf / f"{name}.pdf").read_bytes()).hexdigest()
        store.write_json(held, record)
        saved = store.read_json(paths.docling_json_path(root, name))
        store.write_json(paths.docling_json_path(root, name), {**saved, "origin": {"filename": f"{name}.pdf"}})
    asked = []

    class Reader:
        def __init__(self, folder, cuda=False, threads=None):
            pass

        def __call__(self, image):
            asked.append(image.size)
            return told(ROWS)

    monkeypatch.setattr(witness, "fetch", lambda model: tmp_path)
    monkeypatch.setattr(witness, "CellBoxes", lambda folder, threads=None: Boxes(witness.DPI / 72))
    monkeypatch.setattr(witness, "TableReader", Reader)
    return root, shelf, asked


def test_the_command_stores_the_evidence_and_prints_counts_alone(library, capsys):
    root, shelf, asked = library
    before = {b: paths.blocks_path(root, b).read_bytes() + paths.profile_path(root, b).read_bytes() for b in ("bad", "good")}
    call = ["--data-dir", str(root), "witness", "--pdf-dir", str(shelf)]
    assert cli.main(call) == cli.EXIT_OK
    said = capsys.readouterr().out
    assert "1 faulty, boxes clean" in said and "1 sound, same grid" in said and not asked
    assert not any(row[0] in said for row in ROWS)
    assert cli.main([*call, "--read"]) == cli.EXIT_OK
    assert len(asked) == 1, "only the table that something is wrong with is asked about"
    assert "faulty, boxes clean: both 0" not in (said := capsys.readouterr().out) and "faulty, boxes clean: boxes 1" in said
    assert cli.main([*call, "--read"]) == cli.EXIT_OK and len(asked) == 1, "a table read before is not read again"
    kept = store.read_json(paths.witness_path(root, "bad"))["tables"][0]
    assert witness.grid_from(kept["boxes"]).lines() == [list(r) for r in ROWS] and kept["reading"]["with"] == "boxes"
    with open(root / "witness.csv", encoding="utf-8-sig", newline="") as fh:
        listed = list(csv.DictReader(fh))
    assert [(r["book"], r["rows"], r["boxes_rows"], r["reading_with"]) for r in listed] == [("bad", "3", "4", "boxes"), ("good", "4", "4", "")]
    assert before == {b: paths.blocks_path(root, b).read_bytes() + paths.profile_path(root, b).read_bytes() for b in ("bad", "good")}


def test_a_book_with_another_pdf_or_none_is_named_and_not_looked_at(library, capsys):
    root, shelf, _ = library
    (shelf / "good.pdf").unlink()
    (shelf / "bad.pdf").write_bytes(b"another")
    assert cli.main(["--data-dir", str(root), "witness", "--pdf-dir", str(shelf)]) == cli.EXIT_REFUSED
    said = capsys.readouterr().out
    assert "of another PDF: bad" in said and "has the name Docling recorded: good" in said
    assert cli.main(["--data-dir", str(root), "witness", "--book", "nowhere"]) == cli.EXIT_REFUSED


def test_a_model_file_with_another_digest_is_refused(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    (tmp_path / "inference.onnx").write_bytes(b"other")
    monkeypatch.setattr(hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    with pytest.raises(witness.WitnessError, match="not the file"):
        witness.fetch(witness.CELLS)
