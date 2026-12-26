"""Witness: other readings of a table, made here, beside the extraction's (D167).

Docling reads each table once. This reads the same place on the page again
with tools that share nothing with it, and stores what they say as evidence:
it changes no block, no cell and no ruling.

    boxes    a detector (PaddleOCR's RT-DETR-L for table cells) draws a box
             round every cell it sees. It reads no letter: the words put in
             the boxes are the ones the PDF holds.
    reading  a small vision model (PaddleOCR-VL) writes the table out. Its
             words are its own and can be wrong, so its rows and columns are
             evidence and its text is only compared.

Each grid made of the boxes is judged by the rules the extraction's own cells
are judged by (`cellcheck.judge`), on the same printed words.

Where the PDF holds a page's text in other letters than it prints, the words
put in the boxes are the stored OCR reading's, when the book has one, and the
record says so: no check is made of those. A grid with no defect is not proof:
the check has no rule for one printed row cut in two, nor for a value under
the wrong head, so what the two witnesses and the extraction agree on is
counted beside it.

What is stored holds the book's words, so it is written under the data
directory; what is printed holds ids and counts. The models are fetched once,
each at a fixed revision whose file must have the digest given here. Neither
is imported or fetched when this module is.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Protocol

from . import cellcheck, ocr, srd
from .calibration import Calibration
from .cellcheck import SAME_LINE, Box, Printed, TableCheck

if TYPE_CHECKING:
    from PIL.Image import Image

VERSION = 1
PAD = 3.0  # points around a table's box that are shown to a witness
DPI = 200
AGREES = 0.9
"""Two readings say the same when this share of their filled slots is alike: the vision model misreads a letter here and there."""
SURE = 0.3
"""The least score a cell's box is taken at."""
SAME_BOX = 0.6
"""Two boxes are one cell when the smaller lies in the other by this share."""
HELD = 0.9
"""The share of a table's printed words its boxes must hold. The detector gives 300 boxes at most and is unsure long
before that, so a table that falls short is cut between two printed lines and looked at in halves."""
HALVINGS = 3


@dataclass(frozen=True)
class Seen:
    """A box the detector drew, upright, in points."""

    box: Box
    score: float


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    rows: int
    cols: int
    text: str
    box: Box | None = None


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int
    cells: tuple[Cell, ...] = field(default=())

    def lines(self) -> list[list[str]]:
        """Row by row, a cell that runs over several slots in each of them, as the extraction writes one."""
        out = [[""] * self.cols for _ in range(self.rows)]
        for c in self.cells:
            for i in range(c.row, min(c.row + c.rows, self.rows)):
                for j in range(c.col, min(c.col + c.cols, self.cols)):
                    out[i][j] = c.text
        return out


class Detector(Protocol):
    def __call__(self, image: "Image") -> list[tuple[Box, float]]: ...


class Reader(Protocol):
    def __call__(self, image: "Image") -> str: ...


def key(text: str) -> str:
    return "".join(map(cellcheck._key, text.split()))


def slots(rows: Sequence[Sequence[str]]) -> frozenset[tuple[int, int, str]]:
    """What a grid says: (row, column, letters and figures) of each filled slot, empty rows and columns not counted."""
    keyed = [[key(c) for c in row] for row in rows]
    keyed = [row for row in keyed if any(row)]
    cols = [j for j in range(max(map(len, keyed), default=0)) if any(j < len(row) and row[j] for row in keyed)]
    return frozenset((i, n, row[j]) for i, row in enumerate(keyed) for n, j in enumerate(cols) if j < len(row) and row[j])


def alike(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]]) -> float:
    """The share of all slots two grids fill that they fill alike, 0 to 1."""
    one, two = slots(a), slots(b)
    return len(one & two) / len(one | two) if one | two else 0.0


# -- the grid of the boxes ----------------------------------------------------


def _shared(a: Box, b: Box) -> float:
    """The share of the smaller box that lies in the other."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    least = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / least if w > 0 and h > 0 and least > 0 else 0.0


def _bands(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The rows (or columns) boxes stand in, from their extents along one axis.
    The narrowest boxes come first, so one that runs over several rows finds
    them made and makes none of its own."""
    bands: list[list[tuple[float, float]]] = []
    for low, high in sorted(spans, key=lambda s: s[1] - s[0]):
        middle = (low + high) / 2
        held = False
        for band in bands:
            a, b = median(s[0] for s in band), median(s[1] for s in band)
            if a <= middle <= b or low <= (a + b) / 2 <= high:
                held = True
                if a <= middle <= b and low <= (a + b) / 2 <= high and high - low <= 1.6 * (b - a):
                    band.append((low, high))
                    break
        if not held:
            bands.append([(low, high)])
    return sorted((median(s[0] for s in band), median(s[1] for s in band)) for band in bands)


def _over(low: float, high: float, bands: Sequence[tuple[float, float]]) -> tuple[int, int]:
    """(first band, how many) a box runs over: those whose middle it holds, or the nearest."""
    held = [i for i, (a, b) in enumerate(bands) if low <= (a + b) / 2 <= high]
    if held:
        return held[0], held[-1] - held[0] + 1
    return min(range(len(bands)), key=lambda i: abs(sum(bands[i]) - low - high)), 1


def grid_of(seen: Sequence[Seen], printed: Printed) -> tuple[Grid, list[cellcheck._Cell], list[cellcheck._Word]]:
    """The boxes laid out as rows and columns, the page's own words in them.
    Returns the grid, and its cells and words as `cellcheck.judge` takes them."""
    kept: list[Seen] = []
    for one in sorted(seen, key=lambda s: -s.score):
        if all(_shared(one.box, k.box) < SAME_BOX for k in kept):
            kept.append(one)
    words = [replace(w, cell=None) for w in printed.words]
    if not kept:
        return Grid(0, 0), [], words
    rows, cols = _bands([(k.box[1], k.box[3]) for k in kept]), _bands([(k.box[0], k.box[2]) for k in kept])
    slots: dict[tuple[int, int], cellcheck._Cell] = {}
    cells: list[cellcheck._Cell] = []
    for one in sorted(kept, key=lambda k: -k.score):
        (row, high), (col, wide) = _over(one.box[1], one.box[3], rows), _over(one.box[0], one.box[2], cols)
        taken = slots.get((row, col))
        if taken is not None:  # two boxes in one slot are two parts of one cell
            b = taken.box
            taken.box = (min(b[0], one.box[0]), min(b[1], one.box[1]), max(b[2], one.box[2]), max(b[3], one.box[3]))
            continue
        cell = cellcheck._Cell(row, col, high, wide, one.box, [])
        cells.append(cell)
        for i in range(row, row + high):
            for j in range(col, col + wide):
                slots.setdefault((i, j), cell)
    for word in words:
        x, y = (word.box[0] + word.box[2]) / 2, word.y
        inside = [c for c in cells if cellcheck._inside(x, y, c.box)]
        near = inside or [c for c in cells if cellcheck._inside(x, y, c.box, printed.size)]
        if near:
            word.cell = min(near, key=lambda c: cellcheck._away(word, c))
            word.cell.words.append(word)
    # A row that is one phrase from end to end is a title set over the columns, not a phrase in several of them.
    for row in range(len(rows)):
        mine = sorted((c for c in cells if c.row == row and c.words), key=lambda c: c.col)
        line = sorted((w for c in mine for w in c.words), key=lambda w: w.box[0])
        if len(mine) < 2 or any(c.rows != 1 for c in mine) or max(w.y for w in line) - min(w.y for w in line) > SAME_LINE * printed.size:
            continue
        if all(b.box[0] - a.box[2] <= cellcheck.WORD_SPACE * printed.size * 1.5 for a, b in zip(line, line[1:])):
            first, last = mine[0], mine[-1]
            first.cols = last.col + last.cols - first.col
            first.box = (first.box[0], first.box[1], last.box[2], last.box[3])
            first.words = line
            for word in line:
                word.cell = first
            for other in mine[1:]:
                other.words = []
    # Rows and columns that hold no word are none of the table's: an ornament, a frame.
    used_rows = sorted({c.row for c in cells if c.words})
    used_cols = sorted({c.col for c in cells if c.words})
    out = []
    cells = [c for c in cells if c.words]
    for c in cells:
        c.rows = sum(c.row <= r < c.row + c.rows for r in used_rows)
        c.cols = sum(c.col <= k < c.col + c.cols for k in used_cols)
        c.row, c.col = used_rows.index(c.row), used_cols.index(c.col)
        c.text = _text(c.words, printed.size)
        out.append(Cell(c.row, c.col, c.rows, c.cols, c.text, c.box))
    out.sort(key=lambda c: (c.row, c.col))
    return Grid(len(used_rows), len(used_cols), tuple(out)), cells, words


def _text(words: Sequence[cellcheck._Word], size: float) -> str:
    lines: list[list[cellcheck._Word]] = []
    for word in sorted(words, key=lambda w: w.y):
        if lines and word.y - lines[-1][0].y <= SAME_LINE * size:
            lines[-1].append(word)
        else:
            lines.append([word])
    return " ".join(w.text for line in lines for w in sorted(line, key=lambda w: w.box[0]))


def look(detector: Detector, image: "Image", printed: Printed, scale: float) -> list[Seen]:
    """The cells the detector sees in a table's crop (`PAD` points around its
    box, upright, `scale` pixels a point). Where too few of the printed words
    are in a box, the crop is cut at the widest space between two printed
    lines near its middle and each half looked at by itself; the halves are
    taken only when they hold more words than the whole did."""
    left, top = printed.table[0] - PAD, printed.table[1] - PAD
    keyed = [w for w in printed.words if w.key]

    def piece(low: float, high: float, depth: int) -> list[Seen]:
        down = round((low - top) * scale)
        part = image if depth == 0 else image.crop((0, down, image.width, round((high - top) * scale)))
        if part.width < 8 or part.height < 8:
            return []
        seen = [
            Seen((left + b[0] / scale, top + (b[1] + down) / scale, left + b[2] / scale, top + (b[3] + down) / scale), score)
            for b, score in detector(part) if score >= SURE and b[2] > b[0] and b[3] > b[1]
        ]
        mine = [w for w in keyed if low <= w.y <= high]
        held = _held(mine, seen)
        if depth >= HALVINGS or held >= HELD * len(mine):
            return seen
        ys = sorted(w.y for w in mine)
        third = (high - low) / 3
        gaps = [(b - a, (a + b) / 2) for a, b in zip(ys, ys[1:]) if low + third <= (a + b) / 2 <= high - third]
        if not gaps or max(gaps)[0] < SAME_LINE * printed.size:
            return seen
        cut = max(gaps)[1]
        halves = piece(low, cut, depth + 1) + piece(cut, high, depth + 1)
        return halves if _held(mine, halves) > held else seen

    return piece(top, top + image.height / scale, 0)


def _held(words: Sequence[cellcheck._Word], seen: Sequence[Seen]) -> int:
    return sum(any(cellcheck._inside((w.box[0] + w.box[2]) / 2, w.y, s.box) for s in seen) for w in words)


def judged(ref: str, page_no: int, seen: Sequence[Seen], printed: Printed, page: Mapping, turn: int) -> tuple[Grid, TableCheck]:
    grid, cells, words = grid_of(seen, printed)
    return grid, cellcheck.judge(ref, page_no, grid.rows, grid.cols, cells, words, printed.size, printed.table, page, turn)


# -- the vision model's table -------------------------------------------------

_TOKEN = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)>")


def grid_from_otsl(text: str) -> Grid | None:
    """The table a vision model wrote as OTSL marks, or None when it wrote none.
    `lcel` goes on with the cell to its left, `ucel` with the one above."""
    text = re.sub(r"</?s>|<\|[^|]*\|>", "", text)
    parts = _TOKEN.split(text)
    rows: list[list[tuple[str, str]]] = [[]]
    for mark, words in zip(parts[1::2], parts[2::2]):
        if mark == "nl":
            rows.append([])
        else:
            rows[-1].append((mark, " ".join(words.split())))
    rows = [r for r in rows if r]
    if not rows:
        return None
    wide = max(map(len, rows))
    marks = [[r[j][0] if j < len(r) else "ecel" for j in range(wide)] for r in rows]
    cells = []
    for i, r in enumerate(rows):
        for j, (mark, words) in enumerate(r):
            if mark in ("lcel", "ucel", "xcel"):
                continue
            cols = 1
            while j + cols < wide and marks[i][j + cols] == "lcel":
                cols += 1
            high = 1
            while i + high < len(rows) and marks[i + high][j] == "ucel":
                high += 1
            cells.append(Cell(i, j, high, cols, words))
    return Grid(len(rows), wide, tuple(cells))


# -- the models ---------------------------------------------------------------


class WitnessError(ValueError):
    """A witness that cannot be asked."""


@dataclass(frozen=True)
class Model:
    """Where a model is published, and the digest its weights must have."""

    repo: str
    revision: str
    weights: str
    sha256: str
    files: tuple[str, ...]


CELLS = Model(
    "PaddlePaddle/RT-DETR-L_wireless_table_cell_det_onnx", "94c021be206064f0136ef1383fbd4b68b168fa61",
    "inference.onnx", "47515940ec5c37156e09aa9acb20c4e7e22456cad6ce49473661f1762fb46a78", ("inference.onnx",),
)
READING = Model(
    "PaddlePaddle/PaddleOCR-VL-1.6", "806a2faf97cd343d5b5072a34f38bcb8dc3fe2be",
    "model.safetensors", "85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db", ("*.json", "*.jinja", "tokenizer.model", "model.safetensors"),
)


def fetch(model: Model) -> Path:
    """The folder of a model's files, fetched the first time. No file of code is taken."""
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(model.repo, revision=model.revision, allow_patterns=list(model.files)))
    digest = hashlib.sha256()
    with open(folder / model.weights, "rb") as fh:
        while part := fh.read(1 << 24):
            digest.update(part)
    if digest.hexdigest() != model.sha256:
        raise WitnessError(f"{model.repo}: {model.weights} is not the file this tool was tried with")
    return folder


class CellBoxes:
    """PaddleOCR's table cell detector, on the processor."""

    SIDE = 640  # the size the model looks at every picture in

    def __init__(self, folder: Path, threads: int | None = None) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads or ocr._own_cores() or 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(str(folder / CELLS.weights), options, providers=["CPUExecutionProvider"])
        self._takes = [i.name for i in self._session.get_inputs()]

    def __call__(self, image: "Image") -> list[tuple[Box, float]]:
        import numpy
        from PIL import Image as pil

        side = self.SIDE
        pixels = numpy.asarray(image.convert("RGB").resize((side, side), pil.Resampling.BICUBIC), numpy.float32).transpose(2, 0, 1)[None] / 255
        given = {
            "image": pixels, "im_shape": numpy.array([[side, side]], numpy.float32),
            "scale_factor": numpy.array([[side / image.height, side / image.width]], numpy.float32),
        }
        found = self._session.run(None, {name: given[name] for name in self._takes})[0]
        return [(tuple(float(v) for v in row[2:6]), float(row[1])) for row in found]  # type: ignore[misc]


class TableReader:
    """PaddleOCR-VL, asked for a table. On the card it runs there or not at all."""

    ASKED = "Table Recognition:"
    LONGEST = 4000  # tokens; a table that needs more is cut short, and its last row may be a part of one

    def __init__(self, folder: Path, cuda: bool = False, threads: int | None = None) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.utils import logging

        logging.set_verbosity_error()
        logging.disable_progress_bar()
        if cuda and not torch.cuda.is_available():
            raise WitnessError("the card was asked for and PyTorch does not see one")
        if not cuda and (threads or ocr._own_cores()):
            torch.set_num_threads(threads or ocr._own_cores() or 1)
        self._torch, self._device = torch, "cuda" if cuda else "cpu"
        self._model = AutoModelForImageTextToText.from_pretrained(folder, dtype=torch.bfloat16, trust_remote_code=False).eval().to(self._device)
        self._processor = AutoProcessor.from_pretrained(folder, trust_remote_code=False)

    def __call__(self, image: "Image") -> str:
        asked = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": self.ASKED}]}]
        given = self._processor.apply_chat_template(asked, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            made = self._model.generate(**given, max_new_tokens=self.LONGEST, do_sample=False)
        return self._processor.decode(made[0][given["input_ids"].shape[1]:], skip_special_tokens=True)


# -- a book -------------------------------------------------------------------


def from_ocr(lines: Iterable[ocr.Line], table: Box, turn: int) -> Printed | None:
    """What a stored OCR reading holds in a table's place, each line of it as
    one word, for a page whose own text cannot be read. None when it holds nothing."""
    words = []
    for line in lines:
        box = cellcheck._upright(line.box, turn)
        if cellcheck._inside((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, table, 1.0):
            words.append(cellcheck._Word(line.text, key(line.text), box))
    return Printed(table, median(w.box[3] - w.box[1] for w in words), tuple(words)) if words else None


def crop(page: "Image", table: Box, turn: int, scale: float) -> "Image":
    """A table's place on its page's picture, `PAD` points wider, turned upright. `table` is upright already."""
    box = cellcheck._upright((table[0] - PAD, table[1] - PAD, table[2] + PAD, table[3] + PAD), (360 - turn) % 360)
    part = page.crop(tuple(round(v * scale) for v in box))  # type: ignore[arg-type]
    return part.rotate((360 - turn) % 360, expand=True) if turn else part


def _defects(check: TableCheck) -> dict[str, int]:
    return {kind: n for kind, n in check.counts().items() if n}


def _stored(grid: Grid) -> dict:
    return {"rows": grid.rows, "cols": grid.cols, "cells": [[c.row, c.col, c.rows, c.cols, c.text] for c in grid.cells]}


def grid_from(stored: Mapping) -> Grid:
    return Grid(stored["rows"], stored["cols"], tuple(Cell(*c) for c in stored["cells"]))


def read_book(
    cal: Calibration,
    doc: Mapping,
    document: Mapping,
    page_of: Callable[[int], Mapping | None],
    image_of: Callable[[int, float], "Image | None"],
    detector: Detector,
    *,
    lines: Mapping[int, Sequence[ocr.Line]] | None = None,
    pages: Iterable[int] | None = None,
) -> list[dict]:
    """The detector's grid for every table that can be given words: one record a
    table, in the order of the flow. `image_of(page, scale)` draws a page, or
    gives None for one whose places are not the extraction's; `lines` is the
    stored OCR reading, by page."""
    printed: dict[str, Printed] = {}
    wanted = None if pages is None else set(pages)
    out, scale = [], DPI / 72
    drawn: dict[int, "Image | None"] = {}
    for found in cellcheck.check_book(cal, doc, document, page_of, printed):
        n, turn = found.page, cal.turned.get(found.block_id, 0)
        if wanted is not None and n not in wanted:
            continue
        one: dict = {"id": found.block_id, "page": n, "folio": cal.folio(n), "turned": turn}
        out.append(one)
        block = cal.by_id[found.block_id]
        rows = srd.table_rows(cal, block)
        one["docling"] = {"rows": len(rows), "cols": max(map(len, rows), default=0)}
        there, words = printed.get(found.block_id), "pdf"
        if there is None:
            one["docling"]["not_checked"] = found.why_not
            if lines and len(block.spans) == 1 and found.why_not != cellcheck.CONTENTS:
                b = block.spans[0].bbox
                there, words = from_ocr(lines.get(n, ()), cellcheck._upright((b.x0, b.top, b.x1, b.bottom), turn), turn), "ocr"
        else:
            one["docling"] |= {"defects": _defects(found), "open": len(found.undecided) + len(found.stacked)}
        if there is None:
            one["not_seen"] = "no words to put in its cells"
            continue
        if n not in drawn:
            drawn = {n: image_of(n, scale)}
        page = drawn[n]
        if page is None:
            one["not_seen"] = "on a page the PDF holds at another size, place or turn"
            continue
        seen = look(detector, crop(page, there.table, turn, scale), there, scale)
        if words == "pdf":
            grid, check = judged(found.block_id, n, seen, there, page_of(n) or {}, turn)
            one["boxes"] = {"words": words, "defects": _defects(check), **_stored(grid)}
        else:
            grid = grid_of(seen, there)[0]
            one["boxes"] = {"words": words, **_stored(grid)}
        one["boxes"]["score"] = round(mean(s.score for s in seen), 3) if seen else 0.0
        one["alike"] = round(alike(rows, grid.lines()), 3)
    return out


def doubtful(one: Mapping) -> bool:
    """Whether a third reading of the table could settle something."""
    if "boxes" not in one:
        return False
    held = one["docling"]
    return bool(held.get("not_checked") or held.get("defects") or held.get("open") or one["alike"] < 1)


def ask_reader(cal: Calibration, tables: Sequence[dict], image_of: Callable[[int, float], "Image | None"], reader: Reader, *, most: int, say: Callable[[int, int], None] | None = None, keep: Callable[[], None] | None = None) -> int:
    """The vision model's reading of the doubtful tables that have none, at
    most `most` of them spread over the book. Each is added to its record as it
    is made, and `keep` called, so a stopped run goes on where it stopped."""
    left = [one for one in tables if doubtful(one) and "reading" not in one]
    have = sum("reading" in one for one in tables)
    room = max(0, most - have)
    if len(left) > room:
        left = [left[i * len(left) // room] for i in range(room)] if room else []
    for k, one in enumerate(left, 1):
        block, turn, scale = cal.by_id[one["id"]], one["turned"], DPI / 72
        page = image_of(one["page"], scale)
        if page is None:
            continue
        b = block.spans[0].bbox
        began = time.monotonic()
        grid = grid_from_otsl(reader(crop(page, cellcheck._upright((b.x0, b.top, b.x1, b.bottom), turn), turn, scale)))
        one["reading"] = {"seconds": round(time.monotonic() - began, 1), **(_stored(grid) if grid else {"rows": 0, "cols": 0, "cells": []})}
        told = grid.lines() if grid else []
        by = {"docling": alike(told, srd.table_rows(cal, block)), "boxes": alike(told, grid_from(one["boxes"]).lines())}
        with_ = [name for name, share in by.items() if share >= AGREES]
        one["reading"] |= {"alike": {name: round(share, 3) for name, share in by.items()}, "with": "both" if len(with_) == 2 else with_[0] if with_ else "neither"}
        if keep is not None:
            keep()
        if say is not None:
            say(k, len(left))
    return len(left)


def record(cal: Calibration, pdf_sha256: str, tables: Sequence[Mapping]) -> dict:
    return {
        "version": VERSION, "extraction": cal.book.extraction_id, "pdf_sha256": pdf_sha256, "dpi": DPI,
        "splits": len(cal.profile.split_rows), "models": {"boxes": CELLS.sha256[:16], "reading": READING.sha256[:16]}, "tables": list(tables),
    }


def same_source(made: object, now: Mapping) -> bool:
    """Whether a stored record was made from what `now` would be made from."""
    return isinstance(made, dict) and all(made.get(k) == v for k, v in now.items() if k != "tables")


# -- what is told of it -------------------------------------------------------

COLUMNS = (
    "book", "folio", "page", "table", "turned", "rows", "cols", "defects", "open", "not_checked", "boxes_rows", "boxes_cols", "boxes_defects", "boxes_words",
    "score", "alike", "reading_rows", "reading_cols", "reading_with", "seconds",
)


def rows(book: str, made: Mapping) -> list[tuple]:
    out = []
    for t in made["tables"]:
        held, seen, told = t["docling"], t.get("boxes", {}), t.get("reading", {})
        out.append((
            book, t["folio"], t["page"], t["id"], t["turned"], held["rows"], held["cols"], sum(held.get("defects", {}).values()), held.get("open", 0),
            held.get("not_checked", ""), seen.get("rows", ""), seen.get("cols", ""), sum(seen.get("defects", {}).values()) if "defects" in seen else "",
            seen.get("words", ""), seen.get("score", ""), t.get("alike", ""), told.get("rows", ""), told.get("cols", ""), told.get("with", ""), told.get("seconds", ""),
        ))
    return out


def outcome(one: Mapping) -> str:
    """How the detector's grid stands to the extraction's, by the check's own rules."""
    held = one["docling"]
    if "boxes" not in one:
        return "not seen"
    if "defects" not in held:
        return "unreadable text, words from OCR"
    before, after = sum(held["defects"].values()), sum(one["boxes"]["defects"].values())
    if not before:
        return "sound, boxes have a defect" if after else "sound, same grid" if one["alike"] == 1 else "sound, another grid"
    return "faulty, boxes clean" if not after else "faulty, boxes have fewer" if after < before else "faulty, boxes no better"


def render(made: Mapping[str, Mapping]) -> str:
    """Counts over the books: no word of any."""
    tables = [t for one in made.values() for t in one["tables"]]
    said = Counter(map(outcome, tables))
    out = [f"witness     {len(tables)} table(s) in {len(made)} book(s)"]
    out += [f"  {n:>5} {what}" for what, n in sorted(said.items())]
    told = [t for t in tables if "reading" in t]
    if told:
        out.append(f"  vision model: {len(told)} read, {median(t['reading']['seconds'] for t in told):.0f} s each in the middle; its reading is with")
        by = Counter((outcome(t), t["reading"]["with"]) for t in told)
        for what in sorted({w for w, _ in by}):
            out.append(f"    {what}: " + ", ".join(f"{who} {n}" for who in ("both", "docling", "boxes", "neither") if (n := by[what, who])))
    return "\n".join(out)
