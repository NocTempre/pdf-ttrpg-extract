"""Cells: do a table's cells hold what the page prints, row by row (D159).

Docling's table model says how many rows and columns a table has, and its
matcher then puts every word of the table in one of those cells. Where the
model says too few rows, two or more printed rows share one row of the grid;
where a column's edge is off, a phrase is cut between two cells; a word that
fits no row and no column is left out. None of it raises an error. This
compares the saved cells (`docling.json`) with the saved text of the page
(`stream/`), both already on disk: no model, no PDF, and nothing is changed.

Four defects, each counted by table:

- MERGED ROWS. A row of the grid holds two or more printed rows. A cell that
  wraps also stands on several lines, so several lines are not enough. At
  least two cells must have text on the same two lines (but for the last), and
  one of these must hold (`REASONS`):
    values   two cells each print a plain value on both lines;
    aligned  every filled cell has text on both lines and one prints a plain
             value on both, or the filled cells stand on the same three lines
             or more and on no other;
    spaced   a cell's lines stand further apart than lines of one paragraph;
    ruled    a shaded band or a drawn line ends between the two lines;
    labels   the first cell's line ends in a colon and another line follows;
    numbers  the first cell prints a plain value, such as a die range, on each
             of its lines, though the other cells stand on one: the rest of
             the second row is in another row of the grid, or in none.
  A row whose every cell runs over several shared lines with none of these is
  counted as undecided, not passed. So is, apart, a row whose first cell is
  one line while its other cells stack values: one entry printed over several
  lines (a creature and its parts), or two rows of which one lost its name.
- CUT PHRASES. Two words a space apart on one printed line are in cells of two
  columns.
- JOINED COLUMNS. In two rows or more, one cell of the same column holds words
  of one line with a column's gap between them.
- LEFT-OUT WORDS. A word stands in the table's box, or beside it on one of its
  lines and in no block, and no cell holds it.

A word is matched to a cell by its letters and figures, the nearest cell
first, and each word of a cell is used once: a value missing from one row is
missed though another row prints the same value.

Words printed twice in one place, an outline and its fill, are one. A list
whose rows run out in leaders is a contents or index list and no table of
rules: it is not checked, and counted. Nor is a table whose text the PDF holds
in other letters than it prints, which no cell can match.

What cannot be checked is said: a table with no cells, on more than one page
or on a page the stream does not hold at the same size, and a book with no
stream. A run of text whose letters stand too far apart to be one phrase holds
several columns; its words are placed by their line only, and it takes no
part in the two checks of columns. Marks with no letter or figure (a dash, a
tick) are not compared.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import median

from . import textnorm
from .calibration import Calibration
from .extract import ExtractionError, to_top_origin
from .models import Finding, GateReport, RowSplit

VERSION = 6
GATE = "cells"
KINDS = ("merged_rows", "cut_phrases", "joined_columns", "left_out")
REASONS = ("values", "aligned", "spaced", "ruled", "labels", "numbers")

# All in units of the table's type size, so no book has numbers of its own.
SAME_LINE = 0.45
"""Two words are on one printed line when their middles are at most this far apart."""
PARAGRAPH = 1.75
"""Lines of one paragraph stand about 1.2 sizes apart; further than this, they are two rows' lines."""
WORD_SPACE = 0.54
"""The widest gap that is a space inside a phrase: a space is given a letter's width where a run holds several words.
In three books read against their pages, cut phrases stood at most 0.53 apart and the heads of two narrow columns 0.55 or more."""
FRAGMENT = 0.12
"""Runs closer than this, with no space between, are pieces of one word (a ligature is a run of its own)."""
COLUMN_GAP = 2.0
"""The least gap that is a column's and not a wide space of a justified line."""
WIDE_RUN = 0.7
"""A run whose letters take more than this each holds gaps: it is several columns' text in one object."""
BESIDE = 3.0
"""How far beside the table's box a word in no block is looked for."""
RULE_SHARE = 0.5
"""A band or line parts two rows when its edge runs along at least this share of the table."""
LEADER_ROWS = 1 / 3
"""A table with leaders in this share of its rows is a contents or index list."""
READABLE = 0.5
"""A font can give its letters other codes than their own, and the extraction then read the page's picture. When cells
hold less than this share of a table's words, the words are not the page's: 0.40 at most in such books, 0.8 or more in others."""
PAGE_TOLERANCE = 1.0  # points

# A plain value: one figure, with what may stand on it. "2,000-" goes on in the next line and is none.
_VALUE = re.compile(r"[-+±×x$]?\d[\d,./+×x%-]*(?:d\d+(?:[-+]\d+)?)?[a-z%'\"+*]{0,4}", re.IGNORECASE)
# Dots that lead the eye to a page number; a font can leave them unreadable.
_LEADERS = re.compile(r"(?:[.\u2026\u00b7_\ufffd]\s?){5,}")
# A word no entry ends in.
_GOES_ON = re.compile(r"(?<![/\w])(?!^)(?:and|or|of|per|the|a|an|to|for|by)$", re.IGNORECASE)
_BREAKS_OFF = ("-", ",", "/", "+", "x", "×")

Box = tuple[float, float, float, float]


@dataclass(eq=False)
class _Word:
    text: str
    key: str  # its letters and figures, folded; empty for a mark
    box: Box
    wide: bool = False
    cell: "_Cell | None" = None

    @property
    def y(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass(eq=False)
class _Cell:
    row: int
    col: int
    rows: int
    cols: int
    box: Box
    left: list[str]  # the keys of its words that no printed word has taken yet
    words: list[_Word] = field(default_factory=list)
    text: str = ""  # as the extraction holds it
    at: tuple[tuple[int, int], ...] = ()  # the (row, column)s of the extraction's grid it fills


Cut = tuple[int, int, tuple[int, ...]]
"""(row, column of the extraction's grid, the words of that cell that go to each printed row, in order)."""


@dataclass(frozen=True)
class MergedRow:
    row: int  # of the grid, upright, from 0
    lines: int  # printed lines that at least two of its cells share
    reasons: tuple[str, ...]
    cuts: tuple[Cut, ...] = ()  # how to part it into its printed rows, when that is certain (`_part`)
    whole: str = ""  # or why it is left whole


@dataclass(frozen=True)
class TableCheck:
    block_id: str
    page: int
    rows: int = 0
    cols: int = 0
    why_not: str = ""  # why it was not checked; empty when it was
    merged: tuple[MergedRow, ...] = ()
    undecided: tuple[int, ...] = ()
    stacked: tuple[int, ...] = ()  # rows of one entry whose other cells stack values
    cut: tuple[int, ...] = ()  # the row of each cut phrase
    joined: tuple[tuple[int, int], ...] = ()  # (row, column)
    parted: int = 0  # merged rows the profile splits: found, and no defect of what is printed from it
    left_out: tuple[Box, ...] = ()  # where each word stands on the page

    def counts(self) -> dict[str, int]:
        return dict(zip(KINDS, (len(self.merged), len(self.cut), len(self.joined), len(self.left_out))))


def _key(text: str) -> str:
    return "".join(ch for ch in textnorm.fold(text) if ch.isalnum())


def _upright(box: Box, turn: int) -> Box:
    """A box on a page read as it is printed turned: `turn` degrees counter-clockwise, as the stream measures."""
    x0, top, x1, bottom = box
    if turn == 270:  # reads down the page
        return (top, -x1, bottom, -x0)
    if turn == 90:  # reads up it
        return (-bottom, x0, -top, x1)
    if turn == 180:
        return (-x1, -bottom, -x0, -top)
    return box


def _place(row: int, col: int, rows: int, cols: int, high: int, wide: int, turn: int) -> tuple[int, int, int, int]:
    """(row, column, rows spanned, columns spanned) as the table reads upright: the cells' side of `srd.upright`."""
    if turn == 270:
        return wide - col - cols, row, cols, rows
    if turn == 90:
        return col, high - row - rows, cols, rows
    if turn == 180:
        return high - row - rows, wide - col - cols, rows, cols
    return row, col, rows, cols


def _inside(x: float, y: float, box: Box, slack: float = 0.0) -> bool:
    return box[0] - slack <= x <= box[2] + slack and box[1] - slack <= y <= box[3] + slack


def _away(word: _Word, cell: _Cell) -> tuple[float, float]:
    """How far a word's middle is from a cell: outside its box, then from its middle. A wide run's words are placed by height alone."""
    x, y, b = (word.box[0] + word.box[2]) / 2, word.y, cell.box
    dx = 0.0 if word.wide else max(b[0] - x, x - b[2], 0.0)
    dy = max(b[1] - y, y - b[3], 0.0)
    return dx + dy, (0.0 if word.wide else abs(x - (b[0] + b[2]) / 2)) + abs(y - (b[1] + b[3]) / 2)


def _words(runs: Sequence[tuple[Box, str]], size: float) -> list[_Word]:
    """The printed words. A run's words are placed along it by their letters;
    pieces of one word that the PDF holds as several runs are put together."""
    out: list[_Word] = []
    last: tuple[Box, bool] | None = None  # the run before: its box, and whether it ended in a space
    seen: list[tuple[Box, str]] = []
    for box, text in runs:
        shown = text.strip()
        # The same words printed twice in one place (an outline and its fill, a
        # shadow) are printed once, also when the second run is cut elsewhere.
        if not shown or any(shown in t and abs(b[1] - box[1]) < 1 and b[0] - 1 < box[0] and box[2] < b[2] + 1 for b, t in seen[-40:]):
            continue
        seen.append((box, text))
        each = (box[2] - box[0]) / len(shown)
        wide = len(shown) > 2 and each > WIDE_RUN * size
        made = [
            _Word(m.group(), _key(m.group()), (box[0] + m.start() * each, box[1], box[0] + m.end() * each, box[3]), wide)
            for m in re.finditer(r"\S+", shown)
        ]
        if last and out and not last[1] and not text[:1].isspace() and not wide and not out[-1].wide:
            before = last[0]
            if abs((before[1] + before[3]) / 2 - (box[1] + box[3]) / 2) <= SAME_LINE * size and -FRAGMENT * size <= box[0] - before[2] <= FRAGMENT * size:
                a, b = out.pop(), made.pop(0)
                joined = a.text + b.text
                out.append(_Word(joined, _key(joined), (a.box[0], min(a.box[1], b.box[1]), b.box[2], max(a.box[3], b.box[3]))))
        out.extend(made)
        last = (box, text[-1:].isspace())
    return out


def _assign(words: Sequence[_Word], cells: Sequence[_Cell]) -> None:
    """Give each printed word the cell that holds it: a whole word of the cell
    first, nearest first, then letters run together or cut apart."""
    holders: dict[str, list[_Cell]] = defaultdict(list)
    for cell in cells:
        for key in set(cell.left):
            holders[key].append(cell)
    pairs = sorted(
        ((*_away(w, c), i, j) for i, w in enumerate(words) if w.key for j, c in enumerate(holders.get(w.key, ()))),
    )
    for _, _, i, j in pairs:
        word = words[i]
        cell = holders[word.key][j]
        if word.cell is None and word.key in cell.left:
            cell.left.remove(word.key)
            word.cell = cell
    rest = {id(c): "".join(c.left) for c in cells}
    loose = [(i, w) for i, w in enumerate(words) if w.key and w.cell is None]
    pairs = sorted((-len(w.key), *_away(w, c), i, j) for i, w in loose for j, c in enumerate(cells) if w.key in rest[id(c)])
    for _, _, _, i, j in pairs:
        word, cell = words[i], cells[j]
        if word.cell is None and word.key in rest[id(cell)]:
            rest[id(cell)] = rest[id(cell)].replace(word.key, "\0", 1)
            word.cell = cell
    for word in words:
        if word.cell is not None:
            word.cell.words.append(word)


def _lines(words: Iterable[_Word], size: float) -> list[float]:
    """The middles of the printed lines these words stand on, top to bottom."""
    out: list[list[float]] = []
    for y in sorted(w.y for w in words):
        if out and y - out[-1][0] <= SAME_LINE * size:
            out[-1].append(y)
        else:
            out.append([y])
    return [sum(ys) / len(ys) for ys in out]


def _is_value(words: Sequence[_Word]) -> bool:
    text = "".join(w.text for w in words)
    return len(words) <= 2 and _VALUE.fullmatch(text) is not None and not text.endswith(_BREAKS_OFF)


def _row(cells: Sequence[_Cell], size: float, parted: Callable[[float, float], bool]) -> tuple[int, tuple[str, ...], str]:
    """(the lines at least two cells share, why they are several printed rows,
    and when they are not said to be: "undecided", "stacked" or nothing)."""
    lines = _lines((w for c in cells for w in c.words), size)
    if len(lines) < 2 or len(cells) < 2:
        return len(lines), (), ""
    on: list[dict[int, list[_Word]]] = []  # each cell's words by line
    for cell in cells:
        by: dict[int, list[_Word]] = defaultdict(list)
        for word in cell.words:
            by[min(range(len(lines)), key=lambda k: abs(lines[k] - word.y))].append(word)
        on.append(by)
    first = on[min(range(len(cells)), key=lambda i: cells[i].col)] if any(c.col == 0 for c in cells) else {}
    shared = [k for k in range(len(lines)) if sum(k in by for by in on) >= 2]
    reasons: set[str] = set()
    for a, b in zip(shared, shared[1:]):
        both = [by for by in on if a in by and b in by]
        if len(both) < 2:
            continue
        values = sum(_is_value(by[a]) and _is_value(by[b]) for by in both)
        if values >= 2:
            reasons.add("values")
        if values and len(both) == len(on):
            reasons.add("aligned")
        if any(lines[q] - lines[p] > PARAGRAPH * size for by in both for p, q in zip(sorted(by), sorted(by)[1:]) if a <= p and q <= b):
            reasons.add("spaced")
        if any(parted(lines[k], lines[k + 1]) for k in range(a, b)):
            reasons.add("ruled")
        if a in first and b in first and max(first[a], key=lambda w: w.box[2]).text.endswith(":"):
            reasons.add("labels")
    if len(first) >= 2 and all(map(_is_value, first.values())):
        reasons.add("numbers")
    if len(shared) >= 3 and all(set(by) == set(shared) for by in on):
        reasons.add("aligned")
    if reasons and len(first) == 1 and reasons <= {"values", "spaced"}:
        return len(shared), (), "stacked"
    undecided = not reasons and len(shared) >= 2 and all(len(by) >= 2 for by in on)
    return len(shared), tuple(r for r in REASONS if r in reasons), "undecided" if undecided else ""


def _part(filled: Sequence[_Cell], marks: Sequence[_Word], size: float) -> tuple[tuple[Cut, ...], str]:
    """(where to cut the cells of a merged row, "") when its printed rows are
    certain, or ((), why not). `filled` is every cell with text of the row, or
    of several rows of the grid whose words stand on one another's lines: the
    printed rows are then dealt out anew, each column's words in their order.

    A printed row starts on a line where every filled column has text; the
    first may be blank there when a plain value stands on the line (a second
    part of the entry named above). Any other line must be the wrap of one
    column: that column alone has text on it and on the line before, no plain
    value, and it stands nearer the line above than the one below. A cell is
    cut between its own words, never inside one, and only when its words are,
    letter by letter and mark by mark, those printed in its place. Last, the
    lines must not read as one entry's (`_wraps`)."""
    several = len({c.row for c in filled}) > 1
    if any(" | " in c.text or "\n" in c.text for c in filled):
        return (), "a cell holds the sign that parts cells"
    if any(c.rows != 1 or (several and c.cols != 1) for c in filled):
        return (), "a cell runs over several rows of the grid"
    cols = sorted({c.col for c in filled})
    if any(not c.words for c in filled) or len(cols) < 2:
        return (), "a cell's text is not found on the page"
    lines = _lines((w for c in filled for w in c.words), size)
    by_cell: dict[int, dict[int, list[_Word]]] = {}
    on: dict[int, dict[int, list[tuple[_Word, int]]]] = {col: defaultdict(list) for col in cols}  # each column's words by line, with the row that holds them
    for cell in filled:
        mine = by_cell[id(cell)] = defaultdict(list)
        for word in (*cell.words, *(m for m in marks if _inside((m.box[0] + m.box[2]) / 2, m.y, cell.box))):
            k = min(range(len(lines)), key=lambda k: abs(lines[k] - word.y))
            mine[k].append(word)
            on[cell.col][k].append((word, cell.row))
    starts: list[int] = []
    for k in range(len(lines)):
        has = [c for c in cols if k in on[c]]
        blank = [c for c in cols if k not in on[c]]
        if not blank or (blank == [0] and len(has) >= 2 and any(_is_value([w for w, _ in on[c][k]]) for c in has)):
            starts.append(k)
            continue
        wraps = k and len(has) == 1 and k - 1 in on[has[0]] and not _is_value([w for w, _ in on[has[0]][k]])
        if not wraps or (k + 1 < len(lines) and lines[k] - lines[k - 1] >= lines[k + 1] - lines[k]):
            return (), "a line fills only some of the cells"
    if len(starts) < 2 or starts[0] != 0:
        return (), "no second line fills the cells"
    bounds = list(zip(starts, (*starts[1:], len(lines))))
    for col in cols:
        held = [row for a, b in bounds for k in range(a, b) for _, row in sorted(on[col].get(k, ()), key=lambda w: w[0].box[0])]
        if held != sorted(held):
            return (), "a cell's words are not those printed, in their order"
    cuts: list[Cut] = []
    columns: dict[int, list[str]] = {col: [""] * len(bounds) for col in cols}
    for cell in sorted(filled, key=lambda c: c.row):
        printed = [[w.text for k in range(a, b) for w in sorted(by_cell[id(cell)].get(k, ()), key=lambda w: w.box[0])] for a, b in bounds]
        counts = _count(cell.text.split(), printed, _letters) or _count(cell.text.split(), printed, _key)
        if counts is None:
            return (), "a cell's words are not those printed, in their order"
        cuts += [(row, col, counts) for row, col in cell.at]
        words, ends = cell.text.split(), [sum(counts[: k + 1]) for k in range(len(counts))]
        for n, (a, b) in enumerate(zip([0, *ends], ends)):
            columns[cell.col][n] = " ".join([*columns[cell.col][n].split(), *words[a:b]])
    if _wraps([columns[col] for col in cols], top=min(c.row for c in filled) == 0):
        return (), "its lines read as one entry that wraps"
    return tuple(sorted(cuts)), ""


def _together(cells: Sequence[_Cell], size: float) -> dict[int, tuple[int, ...]]:
    """Row of the grid -> the rows, itself included, whose words stand on one
    another's printed lines, directly or through a row between: what the
    extraction dealt out among neighbours must be put right as a whole."""
    lines = _lines((w for c in cells for w in c.words), size)
    group: dict[int, set[int]] = {c.row: {c.row} for c in cells}
    first: dict[int, int] = {}
    for cell in cells:
        for word in cell.words:
            line = min(range(len(lines)), key=lambda k: abs(lines[k] - word.y))
            other = group[first.setdefault(line, cell.row)]
            mine = group[cell.row]
            if other is not mine:
                other |= mine
                for row in mine:
                    group[row] = other
    return {row: tuple(sorted(rows)) for row, rows in group.items()}


def _wraps(columns: Sequence[Sequence[str]], top: bool) -> bool:
    """Whether lines that fill every cell are still the lines of one row: cells
    can wrap side by side, as the heads of narrow columns and paragraphs set
    beside each other do. `columns` holds each cell's text by printed row.
    A bracket opened on one line and closed on a later one, a line that ends in
    a joining word, one that opens in lower case under one that does not, or
    one that opens with a bracket under one that does not, says the text goes
    on. In the table's top row, a line with figures in less than a third of its
    cells is more of the head."""
    for column in columns:
        for o, c in ("()", "[]"):
            more = [t.count(o) - t.count(c) for t in column]
            if any(m > 0 and min(more[k + 1 :], default=0) < 0 for k, m in enumerate(more)):
                return True
        for a, b in zip(column, column[1:]):
            if not a or not b:
                continue
            capital = next((ch for ch in a if ch.isalpha()), "").isupper()
            # "or" alone names an entry's second way, on a line of its own.
            if _GOES_ON.search(a) or (b[0].islower() and capital and b != "or") or (b[0] in "([" and a[0] not in "(["):
                return True
    return top and any(sum(any(ch.isdigit() for ch in t) for t in line) < len(line) / 3 for line in list(zip(*columns))[1:])


def _letters(text: str) -> str:
    return "".join(textnorm.fold(text).split())


def _count(held: Sequence[str], printed: Sequence[Sequence[str]], spell: Callable[[str], str]) -> tuple[int, ...] | None:
    """How many of the cell's words each printed row takes, or None: when the
    two do not spell the same, when a row would end inside a word, and when a
    word that spells nothing (a mark, where only letters and figures are
    compared) stands where one row ends, since it could belong to either."""
    if "".join(map(spell, held)) != "".join(spell(t) for row in printed for t in row):
        return None
    counts, n, far, end = [], 0, 0, 0
    for row in printed[:-1]:
        end += sum(len(spell(t)) for t in row)
        took = n
        while n < len(held) and far < end:
            far += len(spell(held[n]))
            n += 1
        if far != end or (n < len(held) and not spell(held[n])):
            return None
        counts.append(n - took)
    return (*counts, len(held) - n)


def _columns(words: Sequence[_Word], size: float) -> tuple[list[int], list[tuple[int, int]]]:
    """(the row of each phrase cut between two columns, the (row, column) of each cell that joins two)."""
    cut: list[int] = []
    gaps: list[tuple[int, int]] = []
    lines: list[list[_Word]] = []
    for word in sorted(words, key=lambda w: w.y):
        if lines and word.y - lines[-1][0].y <= SAME_LINE * size:
            lines[-1].append(word)
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda w: w.box[0])
        for a, b in zip(line, line[1:]):
            if a.cell is None or b.cell is None or a.wide or b.wide:
                continue
            gap = b.box[0] - a.box[2]
            if a.cell is b.cell:
                if gap > COLUMN_GAP * size and a.cell.cols == 1:
                    gaps.append((a.cell.row, a.cell.col))
            elif gap <= WORD_SPACE * size and a.cell.row == b.cell.row and max(len(a.key), len(b.key)) >= 3:
                # Letters: figures of two narrow columns can stand a space apart.
                if any(ch.isalpha() for ch in a.key) and any(ch.isalpha() for ch in b.key):
                    cut.append(a.cell.row)
    often = Counter(col for _, col in set(gaps))
    return cut, sorted({(row, col) for row, col in gaps if often[col] >= 2})


def _parter(shapes: Sequence[Box], table: Box) -> Callable[[float, float], bool]:
    """Whether an edge of a band or a drawn line runs along the table between two heights."""
    edges: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for x0, top, x1, bottom in shapes:
        left, right = max(x0, table[0]), min(x1, table[2])
        if right > left:
            for y in {round(top), round(bottom)}:
                edges[y].append((left, right))
    ruled: list[int] = []
    for y, parts in edges.items():
        length, end = 0.0, table[0]
        for left, right in sorted(parts):  # a band is often drawn a cell at a time
            length += max(0.0, right - max(left, end))
            end = max(end, right)
        if length >= RULE_SHARE * (table[2] - table[0]):
            ruled.append(y)
    return lambda a, b: any(a < y < b for y in ruled)


CONTENTS = "a contents or index list"
"""Why a list with leaders is not checked."""


@dataclass(frozen=True)
class Printed:
    """What a table's page prints in its place, read upright: what any grid for the table is judged by."""

    table: Box
    size: float  # its median type size
    words: tuple[_Word, ...]


def check_table(item: Mapping, page_no: int, page: Mapping, sizes: Mapping[int, float], *, height: float, turn: int = 0, others: Sequence[Box] = ()) -> TableCheck:
    """`read_table` for a caller that wants the finding alone."""
    return read_table(item, page_no, page, sizes, height=height, turn=turn, others=others)[0]


def read_table(item: Mapping, page_no: int, page: Mapping, sizes: Mapping[int, float], *, height: float, turn: int = 0, others: Sequence[Box] = ()) -> tuple[TableCheck, Printed | None]:
    """One table of the saved Docling document against its page of the stream,
    and what the page prints there (None when it was not checked).

    `sizes` gives the type size of each text style that shows, by the stream's
    number for it; `others` the boxes of the page's other blocks, whose words
    are not the table's."""
    ref = str(item["self_ref"])
    data = item.get("data") or {}
    high, wide = int(data.get("num_rows") or 0), int(data.get("num_cols") or 0)
    held = [c for c in data.get("table_cells") or () if c.get("bbox")]
    if not high or not wide or not held:
        return TableCheck(ref, page_no, high, wide, why_not="no cells with a place"), None

    led = {int(c.get("start_row_offset_idx", 0)) for c in held if _LEADERS.search(str(c.get("text") or ""))}
    if len(led) >= max(3, LEADER_ROWS * high):
        return TableCheck(ref, page_no, high, wide, why_not=CONTENTS), None

    def boxed(bbox: Mapping) -> Box:
        b = to_top_origin(bbox, height)
        return _upright((b.x0, b.top, b.x1, b.bottom), turn)

    try:
        table = boxed(item["prov"][0]["bbox"])
        cells = []
        for c in held:
            r0, c0, r1, c1 = (int(c[k]) for k in ("start_row_offset_idx", "start_col_offset_idx", "end_row_offset_idx", "end_col_offset_idx"))
            row, col, rows, cols = _place(r0, c0, r1 - r0, c1 - c0, high, wide, turn)
            text = str(c.get("text") or "")
            at = tuple((i, j) for i in range(r0, r1) for j in range(c0, c1))
            cells.append(_Cell(row, col, rows, cols, boxed(c["bbox"]), [k for t in text.split() if (k := _key(t))], text=text, at=at))
    except (KeyError, IndexError, TypeError, ExtractionError):
        return TableCheck(ref, page_no, high, wide, why_not="cells that cannot be read"), None
    if turn in (90, 270):
        high, wide = wide, high

    turns, clipped = dict(page.get("turns", ())), set(page.get("clipped", ()))
    near = [
        (k, _upright(tuple(run[:4]), turn), run) for k, run in enumerate(page["text"])  # type: ignore[arg-type]
        if run[5] in sizes and k not in clipped and turns.get(k, 0) == turn
    ]
    elsewhere = [_upright(b, turn) for b in others]
    middle = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
    inner = [(b, run) for _, b, run in near if _inside(*middle(b), table, 1.0)]
    if not inner:
        return TableCheck(ref, page_no, high, wide, why_not="no text of the page in its box"), None
    size = median(sizes[run[5]] for _, run in inner for _ in range(len(run[4].strip()) or 1)) or 1.0
    around = (table[0] - BESIDE * size, table[1], table[2] + BESIDE * size, table[3])
    runs = [(b, str(run[4])) for _, b, run in near if _inside(*middle(b), around)]
    words = _words(runs, size)
    _assign(words, cells)
    # The extraction can hold a table's words a second time as blocks of text:
    # a word is another block's only when no cell of the table holds it.
    words = [w for w in words if w.cell is not None or not any(_inside(*middle(w.box), o) for o in elsewhere)]
    keyed = [w for w in words if w.key]
    if sum(w.cell is not None for w in keyed) < READABLE * len(keyed):
        return TableCheck(ref, page_no, high, wide, why_not="text the PDF holds in other letters than it prints"), None

    return judge(ref, page_no, high, wide, cells, words, size, table, page, turn), Printed(table, size, tuple(words))


def judge(
    ref: str, page_no: int, high: int, wide: int, cells: Sequence[_Cell], words: Sequence[_Word], size: float, table: Box, page: Mapping, turn: int
) -> TableCheck:
    """A grid of `high` rows and `wide` columns, its words already given to its cells, by the defects this check knows."""
    middle = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
    by_row: dict[int, list[_Cell]] = defaultdict(list)
    for cell in cells:
        if cell.rows == 1 and cell.words:
            by_row[cell.row].append(cell)
    parted = _parter([_upright(tuple(s[:4]), turn) for s in page.get("shapes", ())], table)  # type: ignore[misc]
    marks = [w for w in words if not w.key]
    together = _together([c for mine in by_row.values() for c in mine], size)
    dealt: dict[tuple[int, ...], tuple[tuple[Cut, ...], str]] = {}
    merged, open_rows = [], defaultdict(list)
    for row, mine in sorted(by_row.items()):
        lines, reasons, open_ = _row(mine, size, parted)
        if reasons:
            near_by = together[row]
            if near_by not in dealt:
                dealt[near_by] = ((), "")
                if len(near_by) > 1 and near_by[-1] - near_by[0] == len(near_by) - 1:
                    filled = [c for c in cells if c.text.strip() and any(c.row <= n < c.row + c.rows for n in near_by)]
                    ys = [y for c in filled for y in (w.y for w in c.words)]
                    if not any(w.key and w.cell is None and _inside(*middle(w.box), table, 1.0) and any(abs(w.y - y) <= SAME_LINE * size for y in ys) for w in words):
                        dealt[near_by] = _part(filled, marks, size)
            cuts, whole = dealt[near_by]
            if not cuts:
                cuts, whole = _part([c for c in cells if c.row <= row < c.row + c.rows and c.text.strip()], marks, size)
            merged.append(MergedRow(row, lines, reasons, cuts, whole))
        elif open_:
            open_rows[open_].append(row)
    cut, joined = _columns(words, size)
    taken = [w.y for w in words if w.cell is not None]
    lost = [
        w for w in words
        if w.key and w.cell is None and not textnorm.is_unreadable(w.text[0])
        and (_inside(*middle(w.box), table, 1.0) or any(abs(w.y - y) <= SAME_LINE * size for y in taken))
    ]
    back = (360 - turn) % 360
    return TableCheck(
        ref, page_no, high, wide, merged=tuple(merged), undecided=tuple(open_rows["undecided"]), stacked=tuple(open_rows["stacked"]), cut=tuple(sorted(cut)), joined=tuple(joined),
        left_out=tuple(tuple(round(v, 1) for v in _upright(w.box, back)) for w in lost),  # type: ignore[misc]
    )


def check_book(cal: Calibration, doc: Mapping, document: Mapping, page_of: Callable[[int], Mapping | None], printed: dict[str, Printed] | None = None) -> tuple[TableCheck, ...]:
    """Every table of the flow. `document` is the stream's record of the book
    and `page_of` gives a page of it, or None. `printed`, when given, is filled
    with what the page prints in the place of each table that was checked."""
    sizes = {i: float(s["size"]) or 1.0 for i, s in enumerate(document["styles"]) if not s.get("invisible")}
    items = {str(t.get("self_ref")): t for t in doc.get("tables") or ()}
    spots: dict[int, list[tuple[str, Box]]] = defaultdict(list)
    for block in cal.book.blocks:
        for span in block.spans:
            if block.label != "picture":  # a table can stand on a picture
                spots[span.page].append((block.id, (span.bbox.x0, span.bbox.top, span.bbox.x1, span.bbox.bottom)))
    out: list[TableCheck] = []
    pages: dict[int, Mapping | None] = {}
    for block in cal.flow:
        if cal.kind(block) != "table":
            continue
        item, n = items.get(block.id), block.page
        if item is None:
            out.append(TableCheck(block.id, n, why_not="not among the saved document's tables"))
            continue
        if len(block.spans) != 1:
            out.append(TableCheck(block.id, n, why_not="on more than one page"))
            continue
        if n not in pages:
            pages = {n: page_of(n)}
        page = pages[n]
        wide, high = cal.book.page_sizes[n]
        if page is None:
            out.append(TableCheck(block.id, n, why_not="on a page the stream does not hold"))
            continue
        if page.get("rotation") or abs(page["size"][0] - wide) > PAGE_TOLERANCE or abs(page["size"][1] - high) > PAGE_TOLERANCE:
            out.append(TableCheck(block.id, n, why_not="on a page the stream holds at another size or turn"))
            continue
        b = block.spans[0].bbox
        area = (b.x1 - b.x0) * (b.bottom - b.top)
        # A larger block around the table does not own its words; one inside it, or beside it, does.
        others = [o for ident, o in spots[n] if ident != block.id and (o[2] - o[0]) * (o[3] - o[1]) < area or ident != block.id and not _around(o, (b.x0, b.top, b.x1, b.bottom))]
        found, there = read_table(item, n, page, sizes, height=high, turn=cal.turned.get(block.id, 0), others=others)
        if printed is not None and there is not None:
            printed[block.id] = there
        ruled = {s.cells for s in cal.profile.split_rows if s.block_id == block.id}
        still = tuple(m for m in found.merged if m.cuts not in ruled)
        out.append(replace(found, merged=still, parted=len(found.merged) - len(still)))
    return tuple(out)


def _around(outer: Box, inner: Box) -> bool:
    return _inside(inner[0], inner[1], outer, 1.0) and _inside(inner[2], inner[3], outer, 1.0)


def gate(found: Sequence[TableCheck]) -> GateReport:
    """One finding a table and defect, keyed '<defect>|<block id>'."""
    findings = [
        Finding(gate=GATE, key=f"{kind}|{t.block_id}", page=t.page, block_id=t.block_id, count=n, snippet=f"{n} in {t.rows} x {t.cols}")
        for t in found for kind, n in t.counts().items() if n
    ]
    findings.sort(key=lambda f: (f.page or 0, f.key))
    checked = [t for t in found if not t.why_not]
    note = f"checked {len(checked)} of {len(found)} tables against the text the PDF holds"
    for why, n in sorted(Counter(t.why_not for t in found if t.why_not).items()):
        note += f"; not checkable: {n} {why}"
    if undecided := sum(len(t.undecided) for t in checked):
        note += f"; {undecided} row(s) undecided: every cell runs over several lines and nothing says they are several rows"
    if stacked := sum(len(t.stacked) for t in checked):
        note += f"; {stacked} row(s) of one entry over several lines"
    if parted := sum(t.parted for t in checked):
        note += f"; {parted} merged row(s) the profile splits"
    return GateReport(gate=GATE, status="fail" if findings else "pass", total=len(found), checked=len(checked), findings=tuple(findings), note=note)


def splits(found: Sequence[TableCheck]) -> tuple[RowSplit, ...]:
    """The rulings that part the merged rows whose printed rows are certain
    and that the profile does not split yet, one for the rows cut together."""
    return tuple(RowSplit(block_id=t.block_id, cells=cuts) for t in found for cuts in dict.fromkeys(m.cuts for m in t.merged if m.cuts))


def ruled(before: Sequence[RowSplit], new: Sequence[RowSplit]) -> tuple[RowSplit, ...]:
    """The profile's rulings with the `new` ones: an earlier ruling on a cell
    that a new one cuts gives way to it, so that no cell is cut twice."""
    taken = {(s.block_id, row, col) for s in new for row, col, _ in s.cells}
    return (*(s for s in before if not any((s.block_id, row, col) in taken for row, col, _ in s.cells)), *new)


def render_splits(cal: Calibration, found: Sequence[TableCheck]) -> str:
    """Every merged row not split yet, as the extraction holds it and as the
    printed rows it would be read as, or why it is left whole: to read against
    the page. It holds the book's words, so it is written under the data
    directory and not printed."""
    out = [f"# {cal.book.book}: rows of the extraction's tables that hold several printed rows", ""]
    for t in found:
        cells = [row.split(" | ") for row in cal.by_id[t.block_id].text.split("\n")]
        shown: set[tuple[Cut, ...]] = set()
        for m in t.merged:
            if m.cuts and m.cuts in shown:
                continue  # listed with the row it is cut together with
            shown.add(m.cuts)
            place = {(r, c): _place(r, c, 1, 1, len(cells), len(cells[0]), cal.turned.get(t.block_id, 0))[:2] for r, c, _ in m.cuts}
            held = sorted({row for row, _ in place.values()}) or [m.row]
            named = f"row {held[0]}" if len(held) == 1 else f"rows {held[0]} to {held[-1]}"
            out += [f"## {t.block_id}, page {t.page} (folio {cal.folio(t.page)}), {named}: " + (f"left whole, {m.whole}" if m.whole else f"{len(m.cuts[0][2])} printed rows"), ""]
            if m.whole:
                continue
            cols = sorted({col for _, col in place.values()})
            order = sorted(m.cuts, key=lambda cut: place[cut[0], cut[1]])

            def line(words: Callable[[Cut], Sequence[str]], within: Sequence[int]) -> str:
                return " | ".join(" ".join(w for cut in order if place[cut[0], cut[1]][1] == col and place[cut[0], cut[1]][0] in within for w in words(cut)) for col in cols)

            out += ["- as extracted: " + line(lambda cut: cells[cut[0]][cut[1]].split(), [row]) for row in held]
            for k in range(len(order[0][2])):
                out.append(f"- row {k + 1}: " + line(lambda cut: cells[cut[0]][cut[1]].split()[sum(cut[2][:k]) : sum(cut[2][: k + 1])], held))
            out.append("")
    return "\n".join(out) + "\n"


def record(cal: Calibration, document: Mapping, found: Sequence[TableCheck]) -> dict:
    """What `cells` stores of a book: ids, counts and places, and no words."""
    return {
        "version": VERSION, "extraction": cal.book.extraction_id, "pdf_sha256": document["pdf"]["sha256"],
        "tables": [
            {
                "id": t.block_id, "page": t.page, "folio": cal.folio(t.page), "rows": t.rows, "cols": t.cols, "turned": cal.turned.get(t.block_id, 0),
                **({"not_checked": t.why_not} if t.why_not else {
                    "merged_rows": [{"row": m.row, "lines": m.lines, "reasons": list(m.reasons), **({"whole": m.whole} if m.whole else {"cuts": [[r, c, list(n)] for r, c, n in m.cuts]})} for m in t.merged],
                    "split": t.parted, "undecided": list(t.undecided), "stacked": list(t.stacked), "cut_phrases": list(t.cut), "joined_columns": [list(j) for j in t.joined], "left_out": [list(b) for b in t.left_out],
                }),
            }
            for t in found
        ],
    }


COLUMNS = ("book", "folio", "page", "table", "rows", "cols", "turned", *KINDS, "undecided", "stacked", "not_checked")


def rows(book: str, made: Mapping) -> list[tuple]:
    """A book's record as rows of the library's list: the tables with a defect, a row left open, or no check."""
    out = []
    for t in made["tables"]:
        counts = [len(t.get(kind, ())) for kind in KINDS]
        open_, why = [len(t.get(k, ())) for k in ("undecided", "stacked")], t.get("not_checked", "")
        if any(counts) or any(open_) or why:
            out.append((book, t["folio"], t["page"], t["id"], t["rows"], t["cols"], t["turned"], *counts, *open_, why))
    return out


def render(made: Mapping[str, Mapping], limit: int) -> str:
    """The library's counts, a line a book, then the tables with the most defects."""
    lines, worst, sums = [], [], Counter()
    for book, one in made.items():
        tables = one["tables"]
        checked = [t for t in tables if "not_checked" not in t]
        counts = Counter({kind: sum(len(t[kind]) for t in checked) for kind in KINDS})
        bad = sum(any(t[kind] for kind in KINDS) for t in checked)
        lines.append(f"  {book:<12} {bad:>4} of {len(checked)} table(s) with a defect" + (f", {len(tables) - len(checked)} not checked" if len(checked) < len(tables) else "") + ": " + _counts(counts))
        sums.update(counts)
        sums.update(tables=len(tables), checked=len(checked), bad=bad, undecided=sum(len(t["undecided"]) for t in checked), stacked=sum(len(t["stacked"]) for t in checked), split=sum(t["split"] for t in checked), turned=sum(bool(t["turned"]) for t in checked))
        worst += [(sum(len(t[k]) for k in KINDS), book, t) for t in checked if any(t[k] for k in KINDS)]
    head = [
        f"cells       {sums['bad']} of {sums['checked']} table(s) checked in {len(made)} book(s) have a defect; {sums['tables'] - sums['checked']} table(s) not checked"
        + "".join(f"; {n} {why}" for why, n in sorted(Counter(t["not_checked"] for one in made.values() for t in one["tables"] if "not_checked" in t).items())),
        f"            {_counts(sums)}; {sums['undecided']} row(s) undecided; {sums['stacked']} row(s) of one entry over several lines; {sums['turned']} table(s) checked as printed turned"
        + (f"; {sums['split']} merged row(s) the profiles split" if sums["split"] else ""),
    ]
    worst.sort(key=lambda w: (-w[0], w[1], w[2]["page"], w[2]["id"]))
    tail = [f"  {book:<12} p{t['page']:<4} folio {t['folio']:<4} {t['rows']:>3} x {t['cols']:<3} {t['id']:<14} " + _counts({k: len(t[k]) for k in KINDS}) for _, book, t in worst[:limit]]
    return "\n".join(head + lines + ([f"the {len(tail)} table(s) with the most"] + tail if tail else []))


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{counts[kind]} {kind.replace('_', ' ')}" for kind in KINDS if counts[kind]) or "none"
