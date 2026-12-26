"""A system reference document, first step: a book's text laid out fresh.

This module composes; `srdpdf` draws. Nothing here needs a PDF library, so the
accounting is tested wherever the tool is.

Every block of the flow becomes a node that is printed or is left out with a
reason, and the two add up to the flow (`compose`). A node is printed in the
words the extraction holds: nothing is reworded, and nothing is chosen by a
model. Where the extraction holds characters that are not text, the node
prints `MARK` in their place, so a gap is seen and never passes as correct.

By itself `compose` does not tell a rule from an example, a note, or lore, so
it leaves none of them out, and says so in its report. Given a `Cut` (made by
`srdcut` from labels, tables' header rows, and stored readings) it leaves out
the blocks and the whole sentences the cut names, each with its reason, and
decides nothing itself. Either way it does not rank headings, and it reads a
table's cells from the block's text, which is as right as the extraction's
grid.

After a layout, two checks read what was made (`placement`, `read_back`): each
node is placed once and inside the page frame, and its words are found again
in the text of the written file.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from . import containers, gates, textnorm
from .calibration import Calibration
from .models import Block, Container, RowSplit

MARK = "[?]"
"""Printed where the extraction holds characters that are not text. ASCII, so
that it comes back from the written file as it went in."""

NO_TEXT = "holds no text"
HEADS_NOTHING = "a heading with nothing printed under it"

GONE_MIN = 60
"""Letters, in the comparison form, a left-out text needs before the written
file is searched for it: a shorter one may stand elsewhere in the book by
right."""

TEXT_NODES_PER_UNIT = 12
"""The most nodes of running text laid out as one piece. A long piece is
slower to place and harder to check; a table is always a piece of its own."""

TABLE_CLASSES = ("", "t8", "t7", "t6")
"""Type sizes a table is tried in, largest first, until it fits the width."""

_CELL_JOIN = " | "

NodeKind = Literal["heading", "section_heading", "text", "list_item", "caption", "table"]

FRAME_TOLERANCE = 1.0
"""Points an element may stand past its page frame before it is named."""


@dataclass(frozen=True)
class Node:
    """One block of the flow as it is printed."""

    id: str  # the element id in the layout: 'n<place in the flow>'
    block_id: str
    page: int  # the page of the book it was read from
    kind: NodeKind
    text: str = ""  # its words, with a MARK for each run of unreadable characters the glyphs gate lists and the profile does not name
    rows: tuple[tuple[str, ...], ...] = ()  # a table: its cells, row by row
    marks: int = 0
    symbols: int = 0  # runs printed as the word the profile gives their symbol
    inkless: int = 0  # of those, runs printed with no word for the ink though the profile names inks
    signs: int = 0  # runs printed as the typographic sign the profile gives them, such as a bullet
    leaders: int = 0  # runs the profile takes for a row of leader dots, left out
    opens: bool = False  # opens a section: a heading, or a table ruled to open with a name
    joined: tuple[str, ...] = ()  # blocks whose words were joined onto this one's (`mend`), in order
    words: int = 0  # words broken at a line's end that `mend` made whole in this node
    ordinals: int = 0  # figures `mend` joined to their raised ending in this node
    emphasis: tuple[tuple[int, int, str], ...] = ()  # (start, end, font) of `text` the book sets in another font than its role's: bold, italic (`designkit.emphasis`)
    breaks: tuple[tuple[int, bool], ...] = ()  # (offset, hyphen) of each line the book begins in `text`, kept by a layout as printed (`designkit.printed`)
    align: str = ""  # 'left' in a layout as printed, where each line begins where the book prints it; '' as the role has it
    look: tuple[float, str] | None = None  # (size, colour) the book sets the whole node in where its role has another, kept by a layout as printed
    pitch: float = 0.0  # points from one line to the next where the book sets the node's lines so and its role would not, kept by a layout as printed
    span: int = 0  # which of its block's spans it is: a block the book continues in another column or on another page is a node a span, as printed
    stands_for: str = ""  # a replacement: the block whose place it takes (`convert.swapped`), where a layout as printed begins it
    keep: tuple[tuple[int, int], ...] = ()  # (start, end) of `text` set on one line, unbroken: a stat's label and value (`statshape.kept`)


@dataclass(frozen=True)
class Composition:
    """What a book's flow becomes: nodes in reading order, and every block
    that is not a node with the reason."""

    book: str
    flow: int
    nodes: tuple[Node, ...]
    left_out: Mapping[str, str]  # block id -> reason
    grid_mismatch: tuple[str, ...] = ()  # tables whose cells, read from the text, do not make the extraction's (rows, columns)
    cut: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    """Block id -> reason -> letters of the sentences cut from it, for a block
    that is still printed. The letters printed and the letters cut are the
    block's line."""
    read: int | None = None
    """Blocks of the flow some reading was asked about. None: this composition
    was made with no cut, and leaves out nothing by label or by reading."""
    gone: tuple[tuple[str, str], ...] = ()
    """(block id, comparison form) of each text a cut left out, whole block or
    sentence, of `GONE_MIN` letters or more: what the written file is searched
    for, and must not hold."""

    @property
    def marks(self) -> int:
        return sum(n.marks for n in self.nodes)

    inks: Mapping[str, Sequence[str | None]] = field(default_factory=dict)
    """Block id -> the ink of each named symbol in its text, in order, as it
    was read from the PDF (`symbols.place`); what `compose` was given."""
    miscounted: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()  # tables printed without a column the cut names
    """Blocks whose marks do not count out against their unreadable runs: no
    symbol in them is printed by name."""

    @property
    def symbols(self) -> int:
        return sum(n.symbols for n in self.nodes)

    @property
    def inkless(self) -> int:
        return sum(n.inkless for n in self.nodes)

    @property
    def signs(self) -> int:
        return sum(n.signs for n in self.nodes)

    @property
    def leaders(self) -> int:
        return sum(n.leaders for n in self.nodes)


@dataclass(frozen=True)
class Cut:
    """What a composition leaves out beyond the first step, each with its
    reason: whole blocks, and sentences of a block by number, from 1, as
    `sentences` cuts the block's line. `srdcut.cut` makes one and
    checks every number against the block; `compose` applies it and decides
    nothing."""

    blocks: Mapping[str, str] = field(default_factory=dict)  # block id -> reason
    sentences: Mapping[str, Mapping[int, str]] = field(default_factory=dict)  # block id -> sentence number -> reason
    asked: frozenset[str] = frozenset()  # blocks some reading was asked about
    columns: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    """Table block id -> (the column left out, counting from 0; the cells of a
    row that has it). A row with another number of cells is printed as it is."""


@dataclass(frozen=True)
class Unit:
    """A piece handed to the layout: a run of text nodes that flows over
    pages as it must, or one table, which is measured and kept whole where a
    page can hold it, or one picture, kept whole and made smaller to fit a
    column. A picture is no node: its id is its own (`art_id`)."""

    kind: Literal["text", "table", "picture"]
    node_ids: tuple[str, ...]
    html: str = ""  # text: one element per node, each with the node's id
    rows: tuple[tuple[str, ...], ...] = ()  # table: its cells, not escaped
    opens: bool = False  # begins with a heading: kept with what follows it
    bare: bool = False  # holds headings only
    image: str = ""  # picture: the file name the layout's archive holds it under
    size: tuple[float, float] = (0.0, 0.0)  # picture: its width and height as the book prints it, in points


def art_id(block_id: str) -> str:
    """The element id of a picture the layout prints: `a12` for `#/pictures/12`."""
    return "a" + block_id.rsplit("/", 1)[-1]


def picture_html(element_id: str, image: str, width: float, height: float) -> str:
    """A picture as one element, drawn at `width` by `height` points."""
    return f'<p id="{element_id}" class="art"><img src="{html.escape(image)}" width="{width:.2f}" height="{height:.2f}"></p>'


def printed(cal: Calibration, block: Block) -> tuple[str, int]:
    """(the block's text as it is printed, marks in it): every run of
    unreadable characters the glyphs gate lists becomes `MARK`, and a run it
    counts as a list marker is dropped as `textnorm.readable` drops it. A
    letter the profile says stands for a ligature is written out
    (`Calibration.spelled`). Line breaks stay, so a table keeps its rows."""
    listed, _ = gates.unreadable_listed(cal, block)
    text = block.text
    if listed:
        chars = list(text)
        for start, length in reversed(listed):
            chars[start : start + length] = list(f" {MARK} ")
        text = "".join(chars)
    return cal.spelled(textnorm.readable(text)), len(listed)


@dataclass(frozen=True)
class Names:
    """What stands for each `MARK` of a block's printed text, in order."""

    words: tuple[str | None, ...] = ()  # what is printed in the mark's place, or None: the mark stays
    kinds: tuple[str, ...] = ()  # NAMED, NO_INK, SIGN, or LEADER for each word; '' where the mark stays

    def __len__(self) -> int:
        return len(self.words)

    @property
    def any(self) -> bool:
        return any(word is not None for word in self.words)


NAMED = "symbol named"
NO_INK = "symbol named with no word for its ink"
SIGN = "sign"
LEADER = "row of leader dots left out"


def symbol_names(cal: Calibration, block: Block, inks: Sequence[str | None] = ()) -> Names:
    """What the book's profile says stands for each `MARK` of the block's
    printed text, or None where it says nothing about some character of the
    run. Three things a profile can say:

    - a symbol has a name (`Calibration.glyphs`): the name is printed in
      brackets, so that a reader sees a symbol stood there. Where the profile
      names inks (`Calibration.inks`), the ink's word goes before the
      symbol's: `inks` holds the ink of each named symbol of the block's
      text, in order. A symbol whose ink is not held, or has no word, is
      named alone and counted as one with no ink. Symbols side by side are
      named one after another;
    - a character is a typographic sign, such as a bullet
      (`Calibration.signs`): the sign is printed;
    - a run of unreadable characters of some length is a row of leader dots
      (`Calibration.leader_run`): nothing is printed, since the row only
      filled a line the fresh layout does not have."""
    listed, _ = gates.unreadable_listed(cal, block)
    order = {at: n for n, at in enumerate(i for i, ch in enumerate(block.text) if ch in cal.glyphs)}
    words: list[str | None] = []
    kinds: list[str] = []
    for start, length in listed:
        run = block.text[start : start + length]
        dots = run[1:] if run[0] == "\x08" else run
        if cal.leader_run and len(dots) >= cal.leader_run and set(dots) == {"�"}:
            words.append("")
            kinds.append(LEADER)
            continue
        if not all(ch in cal.glyphs or ch in cal.signs for ch in run):
            words.append(None)
            kinds.append("")
            continue
        said: list[str] = []
        kind = SIGN
        for at in range(start, start + length):
            ch = block.text[at]
            if ch in cal.signs:
                said.append(cal.signs[ch])
                continue
            ink = cal.inks.get(inks[order[at]] or "") if order[at] < len(inks) else None
            kind = NO_INK if kind == NO_INK or (ink is None and cal.inks) else NAMED
            said.append(f"[{ink} {cal.glyphs[ch]}]" if ink else f"[{cal.glyphs[ch]}]")
        words.append(" ".join(said))
        kinds.append(kind)
    return Names(tuple(words), tuple(kinds))


def name_marks(text: str, names: Names, first: int = 0) -> tuple[str, Counter[str]]:
    """(`text` with what the profile says in place of its marks, how many
    marks went by kind): the i-th `MARK` of `text` is the run `first + i` of
    `names`. Nothing else is changed, but that a row of leader dots takes one
    of the two spaces around it with it. Where the marks do not count out
    against `names`, nothing is done: the book printed the mark's own
    characters."""
    done: Counter[str] = Counter()
    if not names.any or MARK not in text:
        return text, done
    parts = text.split(MARK)
    if first + len(parts) - 1 > len(names):
        return text, done
    out = [parts[0]]
    for i, part in enumerate(parts[1:]):
        word = names.words[first + i]
        if word is None:
            out.append(MARK + part)
            continue
        done[names.kinds[first + i]] += 1
        if not word and out[-1].endswith(" ") and part.startswith(" "):
            part = part[1:]
        out.append(word + part)
    return "".join(out), done


def _went(done: Mapping[str, int]) -> dict[str, int]:
    """A node's counts of the marks that went, from `name_marks`."""
    return {"symbols": done.get(NAMED, 0) + done.get(NO_INK, 0), "inkless": done.get(NO_INK, 0), "signs": done.get(SIGN, 0), "leaders": done.get(LEADER, 0)}


def upright(rows: Sequence[Sequence[str]], turn: int) -> tuple[tuple[str, ...], ...]:
    """The rows of a table printed turned on its page, as they read upright.
    Docling reads the page as it stands, so a table turned to read down the
    page (270) comes as its columns, last row first; one turned to read up it
    (90), as its columns, first row last; one upside down (180), both
    reversed. A short row is filled out with empty cells first (D131)."""
    width = max((len(r) for r in rows), default=0)
    grid = [list(r) + [""] * (width - len(r)) for r in rows]
    high = len(grid)
    if turn == 270:
        out = [[grid[j][width - 1 - i] for j in range(high)] for i in range(width)]
    elif turn == 90:
        out = [[grid[high - 1 - j][i] for j in range(high)] for i in range(width)]
    elif turn == 180:
        out = [row[::-1] for row in grid[::-1]]
    else:
        out = grid
    return tuple(tuple(r) for r in out if any(c.strip() for c in r))


_ROW_END = "\0"
"""Where a printed row ends inside a cell that holds several; no text holds it."""

_RULING = "\1"
"""Before the number of the ruling a cell is cut by, at the end of the cell; no text holds it."""


def _mark_rows(text: str, splits: Sequence[RowSplit]) -> str:
    """A table's text with `_ROW_END` between the printed rows of each cell the
    profile splits, and the ruling's number after them. A text whose cells do
    not hold the words a ruling counts (a character written out as two words)
    is returned as it is: the table then stands as the extraction has it, and
    `sourcedoc.check` finds that."""
    grid = [row.split(_CELL_JOIN) for row in text.split("\n")]
    for number, split in enumerate(splits):
        for row, col, counts in split.cells:
            words = grid[row][col].split() if row < len(grid) and col < len(grid[row]) else []
            if len(words) != sum(counts):
                return text
            ends = [sum(counts[: k + 1]) for k in range(len(counts))]
            grid[row][col] = f" {_ROW_END} ".join(" ".join(words[a:b]) for a, b in zip([0, *ends], ends)) + f" {_RULING}{number}"
    return "\n".join(_CELL_JOIN.join(row) for row in grid)


def _rows_apart(rows: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """The rows whose cells `_mark_rows` marked, as the printed rows they hold,
    in the place of the ruling's first row. A cell that holds nothing stays
    empty in each."""
    ruled: dict[str, list[list[list[str]]]] = {}
    out: list[tuple[str, ...] | str] = []
    for row in rows:
        number = next((cell.rsplit(_RULING, 1)[1] for cell in row if _RULING in cell), None)
        if number is None:
            out.append(tuple(row))
            continue
        if number not in ruled:
            out.append(number)
        ruled.setdefault(number, []).append([[p.strip() for p in cell.rsplit(_RULING, 1)[0].split(_ROW_END)] if _RULING in cell else [] for cell in row])
    done: list[tuple[str, ...]] = []
    for one in out:
        if isinstance(one, tuple):
            done.append(one)
            continue
        held = ruled[one]
        high = max(len(cell) for row in held for cell in row)
        done += [tuple(" ".join(row[c][k] for row in held if row[c] and row[c][k]) for c in range(len(held[0]))) for k in range(high)]
    return tuple(done)


def table_rows(cal: Calibration, block: Block) -> tuple[tuple[str, ...], ...]:
    """A table's own text as the rows the page prints: the rows the profile
    splits apart (D163, D166), and a table printed turned upright (D131)."""
    rows = cells(_mark_rows(block.text, cal.splits.get(block.id, ())))
    return _rows_apart(upright(rows, cal.turned[block.id]) if block.id in cal.turned else rows)


def cells(text: str) -> tuple[tuple[str, ...], ...]:
    """A table block's text as rows of cells. A row that holds nothing is not a row."""
    return tuple(tuple(_one_line(c) for c in row.split(_CELL_JOIN)) for row in text.split("\n") if row.strip())


def _one_line(text: str) -> str:
    """Whitespace collapsed and nothing else changed: the book's own quotes and dashes are printed."""
    return " ".join(text.split())


def line_of(cal: Calibration, block: Block) -> tuple[str, int]:
    """(a text block's words as one printed line, marks in it): what a node
    prints, what a reader is shown, and what sentence numbers count in."""
    text, marks = printed(cal, block)
    return _one_line(text), marks


LABEL_INSIDE = re.compile("(?<=\\s)EXAMPLES?(?:\\s*\\(cont\\.?\\))?(?:\\s*:)?(?:\\s*#?\\s*\\d+)?\\s*:|(?<=[.!?)\"”’] )Examples?(?:\\s*#?\\s*\\d+)?\\s*:")
"""An example label that stands inside a line and not at its start: the
extraction joined a caption, an attribution, or the paragraph before to the
example. A sentence begins there, so the example can be cut and the rest kept."""


def sentences(line: str) -> tuple[tuple[int, int], ...]:
    """The sentences of a block's printed line, as they are numbered for a
    reader and cut by number: `textnorm.sentences`, and a sentence also
    begins at an example label inside the line."""
    return textnorm.sentences(line, LABEL_INSIDE)


def compose(
    cal: Calibration,
    unread: Mapping[str, str] | None = None,
    cut: Cut | None = None,
    inks: Mapping[str, Sequence[str | None]] | None = None,
) -> Composition:
    """The flow as nodes. A block is left out when it holds no text, when it
    holds a purchaser's line or a repeating line no one has ruled on
    (`gates.not_to_print`), or when `unread` names it (block id -> reason:
    what a stored outline leaves unread, when the operator asks for that).
    With no `cut`, nothing else is left out.

    With a `cut`, a block it names is left out with the cut's reason; the
    sentences it names are taken out of a block's line and the rest is
    printed, the letters cut counted by reason; a block with every sentence
    cut is left out; and a heading is left out when blocks stand under it and
    none of them is printed (`HEADS_NOTHING`), unless it is a title as tall as
    the book's display size with a section printed below it
    (`_heading_nothing`). A sentence is cut whole or not at all: no word
    inside one is changed."""
    held = gates.not_to_print(cal)
    unread = unread or {}
    inks = inks or {}
    miscounted: list[str] = []
    less_a_column: list[str] = []
    nodes: list[Node] = []
    left_out: dict[str, str] = {}
    mismatched: list[str] = []
    letters_cut: dict[str, dict[str, int]] = {}
    gone: list[tuple[str, str]] = []

    def look_for(block_id: str, text: str) -> None:
        key = textnorm.fold(text)
        if len(key) >= GONE_MIN:
            gone.append((block_id, key))

    for place, block in enumerate(cal.flow):
        kind = cal.kind(block)
        if block.id in held:
            left_out[block.id] = held[block.id]
            continue
        if block.id in unread:
            left_out[block.id] = unread[block.id]
            continue
        text, marks = printed(cal, block)
        if not text.strip():
            left_out[block.id] = NO_TEXT
            continue
        # The word for each mark, where the profile names the symbol. A reader was shown the marks and
        # sentence numbers count in the line that holds them, so the words go in after the cut.
        names = symbol_names(cal, block, inks.get(block.id, ())) if marks and (cal.glyphs or cal.signs or cal.leader_run) else Names()
        if names.any and text.count(MARK) != len(names):
            miscounted.append(block.id)
            names = Names()
        if cut is not None and block.id in cut.blocks:
            left_out[block.id] = cut.blocks[block.id]
            whole = name_marks(text, names)[0]
            # A table is looked for by its first two rows, cell after cell, as a page's text holds them.
            look_for(block.id, " ".join(c for row in cells(whole)[:2] for c in row) if kind == "table" else _one_line(whole))
            continue
        named = block.id in cal.name_tables
        if kind == "table":
            whole, went = name_marks(_mark_rows(text, cal.splits.get(block.id, ())), names)
            rows = cells(whole)
            if block.table_shape is not None and (len(rows), max(len(r) for r in rows)) != tuple(block.table_shape):
                mismatched.append(block.id)
            if cut is not None and block.id in cut.columns:
                column, width = cut.columns[block.id]
                rows = tuple(tuple(c for i, c in enumerate(row) if i != column) if len(row) == width else row for row in rows)
                less_a_column.append(block.id)
            if block.id in cal.turned:
                # After the cut: a column to cut is found in the grid as the extraction reads it (`srdcut`).
                rows = upright(rows, cal.turned[block.id])
            rows = _rows_apart(rows)
            nodes.append(Node(f"n{place}", block.id, block.page, "table", rows=rows, marks=marks - sum(went.values()), opens=named, **_went(went)))
            continue
        if kind in ("heading", "section_heading", "caption"):
            node_kind: NodeKind = kind
        else:
            node_kind = "list_item" if block.label == "list_item" else "text"
        line = _one_line(text)
        named_gone = cut.sentences.get(block.id) if cut is not None else None
        went: Counter[str] = Counter()
        if named_gone:
            kept: list[str] = []
            letters: Counter[str] = Counter()
            for number, (start, end) in enumerate(sentences(line), 1):
                reason = named_gone.get(number)
                piece, done = name_marks(line[start:end], names, line[:start].count(MARK))
                if reason is None:
                    kept.append(piece)
                    went.update(done)
                else:
                    letters[reason] += end - start
                    look_for(block.id, piece)
            rest = "".join(kept).strip()
            if not rest:
                left_out[block.id] = letters.most_common(1)[0][0]
                continue
            if letters:
                letters_cut[block.id] = dict(letters)
            line, marks = rest, rest.count(MARK)
        else:
            line, went = name_marks(line, names)
            line = line.strip()
            marks -= sum(went.values())
        nodes.append(Node(f"n{place}", block.id, block.page, node_kind, text=line, marks=marks, opens=kind in ("heading", "section_heading"), **_went(went)))
    if cut is None:
        return Composition(cal.book.book, len(cal.flow), tuple(nodes), left_out, tuple(mismatched), inks=inks, miscounted=tuple(miscounted))
    for heading_id in _heading_nothing(cal, left_out):
        left_out[heading_id] = HEADS_NOTHING
    nodes = [n for n in nodes if n.block_id not in left_out]
    return Composition(
        cal.book.book,
        len(cal.flow),
        tuple(nodes),
        left_out,
        tuple(mismatched),
        cut=letters_cut,
        read=sum(1 for b in cal.flow if b.id in cut.asked),
        gone=tuple(gone),
        inks=inks,
        miscounted=tuple(miscounted),
        columns=tuple(i for i in less_a_column if i not in left_out),
    )


def _heading_nothing(cal: Calibration, left_out: Mapping[str, str]) -> tuple[str, ...]:
    """The headings still printed that have blocks under them and none of
    those printed. Under a display heading: its own blocks and the blocks
    under the body-size lines below it (`containers.spans`); under a
    body-size heading: its own. A heading with no block under it at all is
    not one of these, and neither is a table ruled to open with a name.

    A display heading at least as tall as the book's `heading_floor` is the
    title of what follows it when the display headings after it are shorter
    than the floor: lines the extraction labelled as headings at body size,
    the sections of an entry. Such a title is not one of these while a block
    under one of those sections is printed, up to the next heading as tall
    as the floor or the next table ruled to open with a name. Rank between
    two headings on the same side of the floor is not in the layout the tool
    reads, and is not guessed (`srdcut.untitled` counts where it mattered)."""
    found = containers.contain(cal)
    spans = containers.spans(found)
    headings = {c.heading_id for c in found if c.heading_id is not None and c.heading_kind != "name_table"}
    tall = tall_headings(cal)
    out: list[str] = []
    for place, c in enumerate(found):
        if c.heading_id is None or c.heading_kind == "name_table" or c.heading_id in left_out:
            continue
        under = [i for i in (c.block_ids if c.parent_id is not None else spans.get(c.container_id, ())) if i not in headings]
        if not under or not all(i in left_out for i in under):
            continue
        if c.heading_id in tall and _section_printed(found[place + 1 :], spans, headings, tall, left_out):
            continue
        out.append(c.heading_id)
    return tuple(out)


def titles_over_print(cal: Calibration, left_out: Mapping[str, str]) -> frozenset[str]:
    """The headings as tall as the book's `heading_floor` that stand over a
    printed section: a block is printed under one of the display headings
    shorter than the floor that follow it (`_heading_nothing`). Whether the
    heading's own blocks are printed, left out, or none is not asked."""
    found = containers.contain(cal)
    spans = containers.spans(found)
    headings = {c.heading_id for c in found if c.heading_id is not None and c.heading_kind != "name_table"}
    tall = tall_headings(cal)
    return frozenset(c.heading_id for place, c in enumerate(found) if c.heading_id in tall and _section_printed(found[place + 1 :], spans, headings, tall, left_out))


def tall_headings(cal: Calibration) -> frozenset[str]:
    """The display headings of the flow whose box is at least as tall as the
    book's learned `heading_floor`. A heading the extraction labelled at body
    size is a display heading by its label and is not one of these."""
    floor = cal.profile.heading_floor
    return frozenset(b.id for b in cal.flow if cal.kind(b) == "heading" and b.id not in cal.name_tables and b.bbox.height >= floor)


def _section_printed(
    after: Sequence[Container], spans: Mapping[str, tuple[str, ...]], headings: set[str], tall: frozenset[str], left_out: Mapping[str, str]
) -> bool:
    """True when a block is printed under one of the display headings shorter
    than the floor that follow a title, before the next heading as tall as
    the floor, the next table ruled to open with a name, or a container with
    no heading."""
    for c in after:
        if c.parent_id is not None:
            continue  # inside the span of the display heading above it
        if c.heading_kind != "heading" or c.heading_id in tall:
            return False
        if any(i not in headings and i not in left_out for i in spans.get(c.container_id, ())):
            return True
    return False


# --------------------------------------------------------------------------
# Paragraphs and words the extraction broke
# --------------------------------------------------------------------------

_PROSE = ("text", "list_item")
_NOT_PROSE = ("heading", "section_heading", "caption", "table")
_ENDS = re.compile("[.!?:;…)\"”’\\]]$")
_LIST_TAIL = re.compile(";\\s*(?:and|or|and/or)$")
_RUNS_ON = frozenset("a an the of in on to at by for with from and or as than that is are be per into upon".split())
_OPENS_A_RUN = "+-(±×\"'“‘"
_OPENS_AN_ENTRY = re.compile("[A-Z][^.:!?]{0,47}:(?:\\s|$)")
# "4: ...", "6 th level: ...": a figure, at most three words, and a colon open an entry of a list.
_NUMBERED_ENTRY = re.compile("\\d+(?:\\s?(?:st|nd|rd|th))?(?:\\s+[^\\s.:!?]+){0,3}:(?:\\s|$)")
_SUSPENDED = frozenset(("and", "or", "to", "nor"))
# "9 th": a raised ending the extraction set apart from its figure.
_ORDINAL = re.compile("(?<![\\w/.,-])(\\d+) (st|nd|rd|th)\\b")
_NEXT_WORD = re.compile("[ -]([A-Za-z]{2,})")
COUNTED_MIN = 3
_BROKEN_WORD = re.compile("\\b([A-Za-z]{2,})- ([a-z]{2,})\\b")
_WORD = re.compile("[A-Za-z]+(?:-[A-Za-z]+)?")

COLUMN_APART = 20.0
"""Points between the left edges of two blocks of one page before they are
taken to stand in two columns."""

WIDE = 0.9
"""Of the book's column width: a block at least this wide, of more than
`WIDE_LETTERS` letters, is a paragraph and not a short line of a list of
values, when the ones that end with no sentence end are counted."""
WIDE_LETTERS = 80


def runs_on(first: str, second: str, across: bool) -> bool:
    """True when `second` goes on with the sentence `first` breaks off in.

    `first` must hold three words or more, end with no sentence end, and not
    end as an item of a list does ("...; or"). Then `second` goes on when it
    begins in lower case; or begins with a capital, `first` ends in a comma
    or in a word no sentence ends on ("a", "the", "of"), and `second` does
    not open with a label and a colon, which opens an entry of its own; or
    begins with a figure or a sign, holds two words or more, and either
    `first` ends as just said or `across` is true: `first` is a paragraph as
    wide as a column, and the two stand in two columns, on two pages, or
    with a table or a heading between them. A footnote's mark or an
    unreadable character opens no continuation.

    Text decides, with that one bit of geometry, so the rule is the same in
    every book; a wrong join on a page is ruled in the book's profile
    (`apart_ids`). The rule was read against every join it makes in four
    books: a table the extraction read as lines of text is where it is
    wrong, and the short-line conditions are for that."""
    first, second = first.rstrip(), second.lstrip()
    if not second or len(first.split()) < 3 or _ENDS.search(first) or _LIST_TAIL.search(first):
        return False
    opening = second[0]
    # A sign that Unicode files under lower case (an ordinal mark, a Greek letter used as a
    # footnote sign) opens a note or an entry, never the rest of a sentence.
    if opening.isascii() and opening.islower():
        return True
    held = first.endswith(",") or first.rsplit(None, 1)[-1].casefold() in _RUNS_ON
    if opening.isupper():
        return held and not _OPENS_AN_ENTRY.match(second)
    if opening.isdigit() or opening in _OPENS_A_RUN:
        if _NUMBERED_ENTRY.match(second):
            return False
        return (held or across) and len(second.split()) >= 2 and not second.startswith(MARK)
    return False


@dataclass(frozen=True)
class Mended:
    """A composition with the breaks of the extraction taken out again, and
    what was and was not done."""

    comp: Composition
    joined: tuple[tuple[str, str], ...] = ()  # (the block a paragraph breaks off in, the block it goes on in), now one node
    half_cut: tuple[tuple[str, str], ...] = ()
    """Such pairs where a cut took the sentence's one half and not the other:
    not joined, and half a sentence is printed or half is gone."""
    unfinished: tuple[str, ...] = ()  # paragraphs that end with no sentence end and were joined to nothing
    words_joined: int = 0  # words broken at a line's end, made whole
    words_left: int = 0  # such words left: the whole word stands nowhere else in the book
    ordinals_joined: int = 0  # a figure and its raised ending set apart (9 th), printed as one
    ordinals_left: int = 0  # such a pair left: the ending is not the figure's, or it may be a unit (1 st)


def _vocabulary(cal: Calibration) -> Counter[str]:
    """How often each word, and each pair of words with a hyphen, stands
    unbroken in the book's flow, in lower case."""
    seen: Counter[str] = Counter()
    for block in cal.flow:
        seen.update(w.casefold() for w in _WORD.findall(_BROKEN_WORD.sub(" ", cal.spelled(block.text))))
    return seen


def _whole_words(text: str, seen: Mapping[str, int]) -> tuple[str, int, int]:
    """(`text` with each word broken at a line's end made whole, how many
    were, how many were left). "encoun- ter" becomes the word the book prints
    elsewhere, "encounter" or "well-known", whichever stands there more often;
    where neither stands anywhere, nothing is changed: no word is guessed."""
    done = left = 0

    def whole(match: re.Match[str]) -> str:
        nonlocal done, left
        head, tail = match.group(1), match.group(2)
        if tail in _SUSPENDED:  # "one- or two-handed": the hyphen is the book's, and nothing is broken
            return match.group(0)
        solid, pair = seen.get((head + tail).casefold(), 0), seen.get(f"{head}-{tail}".casefold(), 0)
        if not solid and not pair:
            left += 1
            return match.group(0)
        done += 1
        return head + tail if solid >= pair else f"{head}-{tail}"

    return _BROKEN_WORD.sub(whole, text), done, left


def _takes(figure: str) -> str:
    if int(figure) % 100 in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(int(figure) % 10, "th")


def _counted_things(cal: Calibration) -> frozenset[str]:
    """Words the book counts by rank: each stands `COUNTED_MIN` times or more
    right after a figure with "nd", "rd" or "th" set apart from it. They say
    where a figure before "st" is a rank and not a weight."""
    after: Counter[str] = Counter()
    for block in cal.flow:
        for match in _ORDINAL.finditer(block.text):
            word = _NEXT_WORD.match(block.text, match.end())
            if word and match.group(2) != "st" and match.group(2) == _takes(match.group(1)):
                after[word.group(1).casefold()] += 1
    # "1 st and", "1 st to": a word that joins says nothing of what is counted, and a weight stands before one as often.
    return frozenset(word for word, times in after.items() if times >= COUNTED_MIN and word not in _RUNS_ON)


def _ordinals(text: str, counted: frozenset[str] = frozenset()) -> tuple[str, int, int]:
    """(`text` with each figure joined to the raised ending the extraction
    set apart from it, how many were, how many were left). Joined only where
    the ending is the one the figure takes (2 nd, 3 rd, 4 th, 11 th). "st" is
    also written for a unit of weight, so a figure before it is joined only
    where the next word is one the book counts by rank elsewhere (`counted`),
    and is left as it is everywhere else."""
    done = left = 0

    def whole(match: re.Match[str]) -> str:
        nonlocal done, left
        figure, ending = match.group(1), match.group(2)
        word = _NEXT_WORD.match(match.string, match.end())
        if ending != _takes(figure) or (ending == "st" and (word is None or word.group(1).casefold() not in counted)):
            left += 1
            return match.group(0)
        done += 1
        return figure + ending

    return _ORDINAL.sub(whole, text), done, left


def mend(cal: Calibration, comp: Composition) -> Mended:
    """`comp` with each paragraph the extraction broke in two printed as one,
    and each word broken at a line's end made whole.

    The extraction ends a block where a column or a page ends, and where a
    table or a heading floats into a paragraph; the sentence then goes on in
    the next block of running text. Such a pair (`runs_on`), on one page or
    on two that follow, is printed as one node at the first block's place,
    and what stood between follows it. Nothing else moves, and no word is
    changed but a broken one (`_whole_words`).

    This is done to the nodes after the cut, never to a block's line: a
    reader was shown each block's sentences by number, and those numbers
    must stay what they were. So where a cut took one half of a sentence
    that the book breaks over two blocks and not the other, the pair is not
    joined and is named (`half_cut`): the readers ruled on two halves."""
    flow = list(cal.flow)
    at = {n.block_id: i for i, n in enumerate(comp.nodes)}
    nodes: list[Node | None] = list(comp.nodes)
    held = gates.not_to_print(cal)
    widths = sorted(b.bbox.width for b in flow if cal.kind(b) not in _NOT_PROSE and len(b.text) > 200)
    column = widths[len(widths) // 2] if widths else 0.0
    prose = [b for b in flow if cal.kind(b) not in _NOT_PROSE and b.text.strip() and b.id not in held]
    place = {b.id: i for i, b in enumerate(flow)}
    root: dict[str, int] = {}  # block id -> the node it was joined into
    joined: list[tuple[str, str]] = []
    half_cut: list[tuple[str, str]] = []
    unfinished: list[str] = []
    ruled_on = frozenset(cal.join.values())  # blocks the profile says go on from a block named there
    for first, second in zip(prose, prose[1:]):
        ruled = first.id in cal.join
        if ruled:  # the profile says where this paragraph goes on: the rule is not asked
            second = cal.by_id[cal.join[first.id]]
        a_line, b_line = line_of(cal, first)[0], line_of(cal, second)[0]
        if not ruled:
            if _ENDS.search(a_line.rstrip()):
                continue
            paragraph = first.bbox.width >= WIDE * column and len(a_line) > WIDE_LETTERS
            apart = second.page != first.page or abs(second.bbox.x0 - first.bbox.x0) >= COLUMN_APART or place[second.id] > place[first.id] + 1
            if (
                second.page - first.page not in (0, 1)
                or second.id in cal.apart
                or second.id in ruled_on
                or not runs_on(a_line, b_line, apart and paragraph)
            ):
                if first.id in at and paragraph and not _LIST_TAIL.search(a_line.rstrip()):
                    unfinished.append(first.id)
                continue
        if not b_line.strip() or (second.id in at and nodes[at[second.id]] is None):
            continue
        a_node = nodes[root.get(first.id, at[first.id])] if first.id in at else None
        b_node = nodes[at[second.id]] if second.id in at else None
        a_spans, b_spans = sentences(a_line), sentences(b_line)
        tail, head = a_line[a_spans[-1][0] :].strip(), b_line[: b_spans[0][1]].strip()
        if cal.glyphs or cal.signs or cal.leader_run:  # the nodes hold what the profile says of each mark: compare with the sentence as it is printed
            a_names = symbol_names(cal, first, comp.inks.get(first.id, ()))
            b_names = symbol_names(cal, second, comp.inks.get(second.id, ()))
            if a_line.count(MARK) == len(a_names):
                tail = name_marks(tail, a_names, a_line.count(MARK) - tail.count(MARK))[0].strip()
            if b_line.count(MARK) == len(b_names):
                head = name_marks(head, b_names)[0].strip()
        tail_kept = a_node is not None and a_node.text.endswith(tail)
        head_kept = b_node is not None and b_node.text.startswith(head)
        if not tail_kept and not head_kept:
            continue
        if not (tail_kept and head_kept) or a_node is None or b_node is None:
            half_cut.append((first.id, second.id))
            continue
        home = root.get(first.id, at[first.id])
        nodes[home] = Node(
            a_node.id,
            a_node.block_id,
            a_node.page,
            a_node.kind,
            text=f"{a_node.text} {b_node.text}",
            marks=a_node.marks + b_node.marks,
            symbols=a_node.symbols + b_node.symbols,
            inkless=a_node.inkless + b_node.inkless,
            signs=a_node.signs + b_node.signs,
            leaders=a_node.leaders + b_node.leaders,
            opens=a_node.opens,
            joined=(*a_node.joined, second.id),
        )
        nodes[at[second.id]] = None
        root[second.id] = home
        joined.append((first.id, second.id))
    seen = _vocabulary(cal)
    counted = _counted_things(cal)
    out: list[Node] = []
    words_joined = words_left = ordinals_joined = ordinals_left = 0
    for node in nodes:
        if node is None:
            continue
        if node.kind == "table":
            rows = []
            words = ordinals = 0
            for row in node.rows:
                cells_ = []
                for cell in row:
                    cell, done, left = _whole_words(cell, seen)
                    words, words_left = words + done, words_left + left
                    cell, done, left = _ordinals(cell, counted)
                    ordinals, ordinals_left = ordinals + done, ordinals_left + left
                    cells_.append(cell)
                rows.append(tuple(cells_))
            words_joined, ordinals_joined = words_joined + words, ordinals_joined + ordinals
            out.append(
                Node(node.id, node.block_id, node.page, node.kind, rows=tuple(rows), marks=node.marks, symbols=node.symbols, inkless=node.inkless, signs=node.signs, leaders=node.leaders, opens=node.opens, words=words, ordinals=ordinals)
            )
            continue
        text, words, left = _whole_words(node.text, seen)
        words_joined, words_left = words_joined + words, words_left + left
        text, ordinals, left = _ordinals(text, counted)
        ordinals_joined, ordinals_left = ordinals_joined + ordinals, ordinals_left + left
        out.append(
            Node(node.id, node.block_id, node.page, node.kind, text=text, marks=node.marks, symbols=node.symbols, inkless=node.inkless, signs=node.signs, leaders=node.leaders, opens=node.opens, joined=node.joined, words=words, ordinals=ordinals)
        )
    mended = Composition(comp.book, comp.flow, tuple(out), comp.left_out, comp.grid_mismatch, cut=comp.cut, read=comp.read, gone=comp.gone, inks=comp.inks, miscounted=comp.miscounted, columns=comp.columns)
    return Mended(mended, tuple(joined), tuple(half_cut), tuple(unfinished), words_joined, words_left, ordinals_joined, ordinals_left)


def render_mended(made: Mended) -> str:
    return (
        f"mended      {len(made.joined)} paragraph(s) the extraction broke in two are printed as one; "
        f"{made.words_joined} word(s) broken at a line's end made whole, {made.words_left} left as the whole word stands nowhere else in the book; "
        f"{made.ordinals_joined} figure(s) joined to a raised ending set apart from them (9 th), {made.ordinals_left} left where the ending is not the figure's or may be a unit of weight (1 st)\n"
        f"not mended  {len(made.half_cut)} pair(s) the rule would join where a cut took the end of the first or the start of the second{_ids([pair[0] for pair in made.half_cut])}: not joined, to be read; "
        f"{len(made.unfinished)} paragraph(s) end with no sentence end and go on in nothing the rule finds; "
        "a table's note joined to the paragraph after it is as the extraction has it"
    )


# --------------------------------------------------------------------------
# Markup
# --------------------------------------------------------------------------

CSS = (
    "body{font-family:serif;font-size:10pt;line-height:1.25}"
    "h2{font-size:15pt;margin:10pt 0 3pt 0}"
    "h3{font-size:11pt;margin:7pt 0 2pt 0}"
    "p{margin:0 0 4pt 0}"
    ".li{margin-left:12pt}"
    ".cap{font-style:italic;font-size:9pt}"
    ".src{color:#888888;font-size:7pt;font-weight:normal}"
    "table{border:0.5pt solid #777777;font-size:9pt}"
    "td{border:0.5pt solid #777777;padding:1.5pt 3pt}"
    ".t8{font-size:8pt}.t7{font-size:7pt}.t6{font-size:6pt}"
)

_TAGS = {"heading": "h2", "section_heading": "h3"}
_CLASSES = {"list_item": "li", "caption": "cap"}


class Setter(Protocol):
    """How a layout in a book's design sets each node (`designkit.Typesetter`):
    the role it is set in, the class of that role, and its words as markup."""

    def role(self, node: Node) -> str: ...

    def role_class(self, role: str) -> str: ...

    def text(self, role: str, text: str, emphasis: Sequence[tuple[int, int, str]] = (), breaks: Sequence[tuple[int, bool]] = ()) -> str: ...


def node_html(node: Node, folio: int | None = None, setter: Setter | None = None) -> str:
    """One element for a text node, its words escaped. A heading carries the
    page of the book it was read from, small, so the fresh page points back.
    With a `setter`, the element has its role's class and the words are its
    markup."""
    tag = _TAGS.get(node.kind, "p")
    cls = _CLASSES.get(node.kind)
    role = setter.role(node) if setter is not None else ""
    if setter is not None:
        cls = " ".join(c for c in (cls, setter.role_class(role)) if c)
    # As printed ('left'), each line begins where the book prints it, by what its text holds: no role's hang.
    style = ";".join(([f"text-align:{node.align}"] if node.align else []) + (["margin-left:0", "text-indent:0"] if node.align == "left" else []) + ([f"font-size:{node.look[0]:g}pt", f"color:{node.look[1]}"] if node.look else []) + ([f"line-height:{node.pitch:g}pt"] if node.pitch else []))
    attrs = f'id="{node.id}"' + (f' class="{cls}"' if cls else "") + (f' style="{style}"' if style else "")
    words = (lambda t: setter.text(role, t)) if setter is not None else html.escape
    src = f' <span class="src">{words(f"p. {folio}")}</span>' if node.opens and folio is not None and folio > 0 else ""
    text, emphasis, breaks = _unbroken(node)
    body = setter.text(role, text, emphasis, breaks) if setter is not None else html.escape(text)
    return f"<{tag} {attrs}>{body}{src}</{tag}>"


JOINER = "\u2060"  # a word joiner: no line breaks after the slash it follows


def _unbroken(node: Node) -> tuple[str, tuple[tuple[int, int, str], ...], tuple[tuple[int, bool], ...]]:
    """(text, emphasis, breaks) of `node` with each run of `keep` set
    unbroken: its spaces no-break spaces, a joiner after each slash, the
    offsets after it moved with it."""
    if not node.keep:
        return node.text, node.emphasis, node.breaks
    keep = sorted(node.keep)
    out, shift, at = [], [0] * (len(node.text) + 1), 0
    added = 0
    for i, ch in enumerate(node.text):
        shift[i] = added
        inside = any(start <= i < end for start, end in keep)
        if inside and ch == " ":
            out.append("\u00a0")
        elif inside and ch == "/" and i + 1 < len(node.text) and any(start <= i + 1 < end for start, end in keep):
            out.append("/" + JOINER)
            added += 1
        else:
            out.append(ch)
    shift[len(node.text)] = added

    def moved(offset: int) -> int:
        return offset + shift[min(max(offset, 0), len(node.text))]

    return "".join(out), tuple((moved(s), moved(e), f) for s, e, f in node.emphasis), tuple((moved(o), h) for o, h in node.breaks)


def table_html(element_id: str, rows: Sequence[Sequence[str]], cls: str = "", setter: Setter | None = None) -> str:
    """A table of the rows given, every row padded to the widest, every cell
    escaped. No row is drawn as a header: which row is one is not known.
    With a `setter`, the cells are set in the role of tables."""
    width = max(len(r) for r in rows)
    words = (lambda t: setter.text("table", t)) if setter is not None else html.escape
    body = "".join("<tr>" + "".join(f"<td>{words(c)}</td>" for c in (*r, *("",) * (width - len(r)))) + "</tr>" for r in rows)
    if setter is not None:
        cls = " ".join(c for c in (setter.role_class("table"), cls) if c)
    attrs = f'id="{element_id}"' + (f' class="{cls}"' if cls else "")
    return f"<table {attrs}>{body}</table>"


def chunk_id(node_id: str, start: int) -> str:
    """The element id of the rows of a table from row `start` on, as one piece."""
    return f"{node_id}r{start}"


def units(
    comp: Composition, folios: Mapping[int, int] | None = None, per: int = TEXT_NODES_PER_UNIT, setter: Setter | None = None, art: Mapping[str, Sequence[Unit]] | None = None
) -> tuple[Unit, ...]:
    """The nodes as pieces for the layout, in order. A heading begins a
    piece; a table is a piece of its own; running text is cut every `per`
    nodes. A `setter` sets the text in a book's design. `art`: node id ->
    the pictures to print after that node ('' for before the first)."""
    folios = folios or {}
    art = art or {}
    out: list[Unit] = list(art.get("", ()))
    run: list[Node] = []

    def close() -> None:
        if run:
            out.append(
                Unit(
                    "text",
                    tuple(n.id for n in run),
                    html="".join(node_html(n, folios.get(n.page), setter) for n in run),
                    opens=run[0].opens,
                    bare=all(n.opens for n in run),
                )
            )
            run.clear()

    for node in comp.nodes:
        if node.kind == "table":
            close()
            out.append(Unit("table", (node.id,), rows=node.rows, opens=node.opens))
            out.extend(art.get(node.id, ()))
            continue
        if run and (len(run) >= per or (node.opens and not run[-1].opens)):
            close()
        run.append(node)
        if node.id in art:
            close()
            out.extend(art[node.id])
    close()
    return tuple(out)


# --------------------------------------------------------------------------
# What the layout made, checked
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Position:
    """Where the layout says it put one element, or one part of an element
    that runs over a page."""

    element_id: str
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    opened: bool  # the element begins here
    within: tuple[float, float, float, float] | None = None
    """The rectangle the layout asked the engine to put it in: a column of
    the page from where the piece began down to the foot, or the same across
    the frame. None when the layout did not say."""


@dataclass(frozen=True)
class Layout:
    """What `srdpdf.lay_out` did: pages written, where each element went, how
    each table was cut into pieces, and what it could not do."""

    pages: int
    frame: tuple[float, float, float, float]
    positions: tuple[Position, ...]
    chunks: Mapping[str, tuple[tuple[int, int], ...]]  # table node id -> (first row, rows) of each piece
    failures: tuple[tuple[str, str], ...] = ()  # (element or node id, what went wrong)
    seconds: float = 0.0
    frames: Mapping[int, tuple[float, float, float, float]] = field(default_factory=dict)
    """Page -> its frame, for every page that is not upright: one turned on
    its side, or made wider, for a table too wide for an upright page."""
    columns: int = 1  # columns to an upright page
    filled: Mapping[int, tuple[tuple[float, float, float, float], ...]] = field(default_factory=dict)
    """Page -> the rectangles something was drawn in: the width asked for, and
    from where each run of pieces began to where the engine said it ended."""
    across: int = 0  # tables laid across the frame of a page of columns, too wide for one column
    blank: float = 0.0  # points of column left empty above those tables, where one column stood lower than another
    turned_pages: tuple[int, ...] | None = None
    """The pages turned on their side or made wider for a table. None: every
    page in `frames` is one, as in the plain layout; in a book's design
    `frames` holds the frame of the other side of the spread too."""
    dressed: Mapping[str, int] | None = None
    spill: Mapping[int, int] = field(default_factory=dict)  # page of the book -> pages more than one it took, in a layout that holds pages
    """What was drawn around the text in a book's design (`designkit.Dressed`):
    the furniture, running heads and folios. None for the plain layout, whose
    only furniture is the foot line."""

    @property
    def wider_pages(self) -> tuple[int, ...]:
        """The pages made wider than a page turned on its side."""
        pages = self.frames if self.turned_pages is None else {p: self.frames[p] for p in self.turned_pages}
        return tuple(page for page, f in sorted(pages.items()) if f[2] - f[0] > self.frame[3] - self.frame[1] + FRAME_TOLERANCE)


@dataclass(frozen=True)
class Placement:
    """Each node against where the layout put it."""

    nodes: int
    placed_once: int
    not_placed: tuple[str, ...]
    placed_twice: tuple[str, ...]
    rows_wrong: tuple[str, ...]  # tables whose pieces do not hold each row once
    outside: Mapping[str, int] = field(default_factory=dict)  # side of the frame -> elements past it
    outside_ids: tuple[str, ...] = ()
    cut_tables: int = 0  # tables drawn in more than one piece
    off_column: Mapping[str, int] = field(default_factory=dict)  # side of the rectangle asked for -> elements past it
    off_column_ids: tuple[str, ...] = ()
    overlaps: int = 0  # pairs of elements on one page whose rectangles lie over each other
    overlap_ids: tuple[str, ...] = ()


def _sides(p: Position, box: tuple[float, float, float, float]) -> list[str]:
    x0, y0, x1, y1 = box
    return [
        name
        for name, past in (("left", p.x0 < x0 - FRAME_TOLERANCE), ("top", p.y0 < y0 - FRAME_TOLERANCE), ("right", p.x1 > x1 + FRAME_TOLERANCE), ("foot", p.y1 > y1 + FRAME_TOLERANCE))
        if past
    ]


def _drawn_openings(positions: Sequence[Position]) -> list[Position]:
    """The openings of elements, less any that stands inside an earlier
    opening of the same element on its page: the engine reports a run set
    in a span of its own inside an element (a sign its font lacks) as the
    element opened again, where nothing was drawn twice."""
    out: list[Position] = []
    for p in positions:
        if not p.opened:
            continue
        if any(o.element_id == p.element_id and o.page == p.page and o.x0 - 0.5 <= p.x0 and p.x1 <= o.x1 + 0.5 and o.y0 - 0.5 <= p.y0 and p.y1 <= o.y1 + 0.5 for o in out):
            continue
        out.append(p)
    return out


def placement(comp: Composition, layout: Layout) -> Placement:
    """Every node placed once, every table row in one piece, and every
    element inside the frame on all four sides. Read from the positions the
    layout engine reported, not from what was asked of it.

    On a page of columns an element can stand inside the frame and over its
    neighbour, so two more things are read: each element against the
    rectangle it was asked into (its column), and each pair of elements on a
    page against each other. The second does not go by what was asked."""
    opened = Counter(p.element_id for p in _drawn_openings(layout.positions))
    once, missing, twice, rows_wrong, cut = 0, [], [], [], 0
    for node in comp.nodes:
        if node.kind != "table":
            n = opened.get(node.id, 0)
        else:
            pieces = layout.chunks.get(node.id, ())
            cut += len(pieces) > 1
            covered = [r for start, rows in pieces for r in range(start, start + rows)]
            if covered != list(range(len(node.rows))):
                rows_wrong.append(node.id)
            counts = [opened.get(chunk_id(node.id, start), 0) for start, _ in pieces]
            n = 0 if not counts or min(counts) == 0 else max(counts)
        if n == 1:
            once += 1
        elif n == 0:
            missing.append(node.id)
        else:
            twice.append(node.id)
    outside: Counter[str] = Counter()
    offenders: dict[str, None] = {}
    off: Counter[str] = Counter()
    strays: dict[str, None] = {}
    by_page: dict[int, list[Position]] = {}
    for p in layout.positions:
        for name in _sides(p, layout.frames.get(p.page, layout.frame)):
            outside[name] += 1
            offenders[p.element_id] = None
        for name in _sides(p, p.within) if p.within is not None else ():
            off[name] += 1
            strays[p.element_id] = None
        by_page.setdefault(p.page, []).append(p)
    pairs, over = 0, {}
    for here in by_page.values():
        here.sort(key=lambda p: p.y0)
        for at, a in enumerate(here):
            for b in here[at + 1 :]:
                if b.y0 >= a.y1 - FRAME_TOLERANCE:
                    break  # sorted by top: nothing further begins above the foot of `a`
                if b.element_id != a.element_id and min(a.x1, b.x1) - max(a.x0, b.x0) > FRAME_TOLERANCE and min(a.y1, b.y1) - b.y0 > FRAME_TOLERANCE:
                    pairs += 1
                    over[a.element_id] = over[b.element_id] = None
    return Placement(len(comp.nodes), once, tuple(missing), tuple(twice), tuple(rows_wrong), dict(outside), tuple(offenders), cut, dict(off), tuple(strays), pairs, tuple(over))


@dataclass(frozen=True)
class ReadBack:
    """The nodes against the text of the written file."""

    text_nodes: int
    text_found: int
    text_missing: tuple[str, ...]
    cells: int
    cells_found: int
    tables_missing_a_cell: tuple[str, ...]
    marks_composed: int
    marks_found: int
    ran_over: int = 0  # text nodes found only with the page after the one they begin on
    words: int | None = None  # words of the file looked at for where they stand; None when no word boxes were given
    words_astray: int = 0  # of them, words inside no rectangle the layout drew in on their page
    astray_pages: tuple[int, ...] = ()


WORD_TOLERANCE = (1.5, 4.0)
"""Points, across and down, a word of the written file may stand past the
rectangle it was drawn in: its box is its type's full height, and the
rectangle is the lines'. Half the room between two columns is far more."""


def astray(layout: Layout, page_words: Sequence[Sequence[tuple[float, float, float, float]]]) -> tuple[int, int, tuple[int, ...]]:
    """(words looked at, words inside none of the rectangles the layout drew
    in on their page, the pages of those). A word that runs out of its column
    into the room between columns, or on into the next column, is inside
    none. Read from the file's own word boxes."""
    dx, dy = WORD_TOLERANCE
    seen = lost = 0
    pages: list[int] = []
    for number, words in enumerate(page_words, 1):
        boxes = layout.filled.get(number, ())
        here = 0
        for x0, y0, x1, y1 in words:
            mid = (y0 + y1) / 2
            here += not any(x0 >= bx0 - dx and x1 <= bx1 + dx and by0 - dy <= mid <= by1 + dy for bx0, by0, bx1, by1 in boxes)
        seen += len(words)
        lost += here
        if here:
            pages.append(number)
    return seen, lost, tuple(pages)


_PAGES_RUN_OVER = 2
"""How many pages after the one a text node begins on its words are looked for."""


def read_back(
    comp: Composition, layout: Layout, page_texts: Sequence[str], page_words: Sequence[Sequence[tuple[float, float, float, float]]] | None = None
) -> ReadBack:
    """Each node's words looked for in the text read from the written file,
    on the pages the layout says it put the node on, in the comparison form
    (`textnorm.fold`: ligatures expanded, quotes and dashes unified, spaces
    and case ignored). A table's cells are looked for in their order, each
    after the one before it. A node whose words do not come back was drawn
    with a glyph the type lacks, was drawn off the page, or was not drawn.

    The engine reports a paragraph that runs over a page only on the page it
    begins on (measured, D73), so a text node not found there is looked for
    with the next page added, and the one after; `ran_over` counts the nodes
    found that way.

    A short node is found wherever its letters stand on its page, so this is
    the weaker of the two checks; it is the one that reads the file."""
    folded = [textnorm.fold(t) for t in page_texts]
    pages: dict[str, set[int]] = {}
    for p in layout.positions:
        pages.setdefault(p.element_id, set()).add(p.page)

    def on(element_id: str, further: int = 0) -> str:
        where = pages.get(element_id)
        if not where:
            return ""
        return "".join(folded[n - 1] for n in range(min(where), max(where) + 1 + further) if 0 < n <= len(folded))

    missing, found, ran_over = [], 0, 0
    cells_all = cells_found = 0
    tables_missing: list[str] = []
    for node in comp.nodes:
        if node.kind != "table":
            key = textnorm.fold(node.text)
            further = next((n for n in range(_PAGES_RUN_OVER + 1) if key in on(node.id, n)), None)
            if further is None or node.id not in pages:
                missing.append(node.id)
            else:
                found += 1
                ran_over += further > 0
            continue
        short = False
        drawn = {r for start, count in layout.chunks.get(node.id, ()) for r in range(start, start + count)}
        for start, count in layout.chunks.get(node.id, ()):
            hay, cursor = on(chunk_id(node.id, start)), 0
            for row in node.rows[start : start + count]:
                for cell in row:
                    key = textnorm.fold(cell)
                    if not key:
                        continue
                    cells_all += 1
                    at = hay.find(key, cursor)
                    if at < 0:
                        short = True
                    else:
                        cells_found += 1
                        cursor = at + len(key)
        for n, row in enumerate(node.rows):
            if n not in drawn:
                filled = sum(1 for cell in row if textnorm.fold(cell))
                cells_all += filled
                short = short or bool(filled)
        if short:
            tables_missing.append(node.id)
    text_nodes = sum(1 for n in comp.nodes if n.kind != "table")
    marks = sum(t.count(textnorm.fold(MARK)) for t in folded)
    seen, lost, lost_on = (None, 0, ()) if page_words is None else astray(layout, page_words)
    return ReadBack(text_nodes, found, tuple(missing), cells_all, cells_found, tuple(tables_missing), comp.marks, marks, ran_over, seen, lost, lost_on)


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

_IDS_SHOWN = 6


def _ids(ids: Sequence[str]) -> str:
    return "" if not ids else " (" + ", ".join(ids[:_IDS_SHOWN]) + (", ..." if len(ids) > _IDS_SHOWN else "") + ")"


def render_composition(comp: Composition) -> str:
    """Structural: counts and ids, no words of the book."""
    kinds = Counter(n.kind for n in comp.nodes)
    reasons = Counter(comp.left_out.values())
    marked = [n.block_id for n in comp.nodes if n.marks]
    lines = [
        f"flow        {comp.flow} block(s): {len(comp.nodes)} printed, {len(comp.left_out)} left out"
        + ("" if len(comp.nodes) + len(comp.left_out) == comp.flow else "  DOES NOT ADD UP"),
        "printed     " + ", ".join(f"{kinds[k]} {k}" for k in ("heading", "section_heading", "text", "list_item", "caption", "table") if kinds[k]),
        "left out    " + (", ".join(f"{n} {reason}" for reason, n in sorted(reasons.items())) or "none"),
        f"unreadable  {comp.marks} run(s) in {len(marked)} block(s) printed as {MARK}{_ids(marked)}",
        f"symbols     {comp.symbols} run(s) printed by the name the profile gives the symbol, {comp.inkless} of them with no word for the ink; "
        f"{comp.signs} printed as a sign; {comp.leaders} row(s) of leader dots left out; "
        f"{len(comp.miscounted)} block(s) whose marks do not count out, printed as marks{_ids(comp.miscounted)}",
        f"tables      {len(comp.grid_mismatch)} of {kinds['table']} read from the text in other rows or columns than the extraction counts{_ids(comp.grid_mismatch)}",
    ]
    if comp.read is None:
        lines.append(
            "not done    no rule is told from an example, a note, or lore, so none is left out; headings are not ranked; "
            "a table's cells are as right as the extraction's grid"
        )
        return "\n".join(lines)
    by_reason: Counter[str] = Counter()
    for reasons_of in comp.cut.values():
        by_reason.update(reasons_of)
    lines += [
        f"cut         sentence(s) taken out of {len(comp.cut)} block(s) that are still printed: "
        + (", ".join(f"{n} letter(s) {reason}" for reason, n in sorted(by_reason.items())) or "none"),
        f"read        {comp.read} of {comp.flow} block(s) of the flow were shown to a reader; in the other {comp.flow - comp.read} "
        "only a label or a table's header leaves anything out, so an example with no label, lore, and a note are printed there",
        "not done    lore inside a sentence that also states a rule is printed, since a sentence is cut whole or not at all; "
        "headings are not ranked; a table's cells are as right as the extraction's grid",
    ]
    return "\n".join(lines)


def render_checks(comp: Composition, layout: Layout, placed: Placement, back: ReadBack, repeating_found: int | None) -> str:
    """Structural: what the two checks read from the layout and the file."""
    blocks = {n.id: n.block_id for n in comp.nodes}

    def named(ids: Sequence[str]) -> str:
        return _ids([blocks.get(i, i) for i in ids])

    outside = ", ".join(f"{n} past the {side}" for side, n in sorted(placed.outside.items())) or "none"
    off = ", ".join(f"{n} past the {side}" for side, n in sorted(placed.off_column.items())) or "none"
    words = (
        "where the file's words stand was not read"
        if back.words is None
        else f"{back.words_astray} of {back.words} word(s) of the file inside no rectangle the layout drew in" + _ids([f"page {p}" for p in back.astray_pages])
    )
    lines = [
        f"layout      {layout.pages} page(s) in {layout.seconds:.0f} s; {placed.cut_tables} table(s) cut between rows, over pages or columns; "
        f"{len(layout.frames) if layout.turned_pages is None else len(layout.turned_pages)} page(s) not upright for a table too wide for one, {len(layout.wider_pages)} of them made wider than a page on its side",
        *(
            [f"columns     {layout.columns} to an upright page; {layout.across} table(s) laid across the frame, too wide for a column; {layout.blank:.0f} point(s) of column left empty above them"]
            if layout.columns > 1
            else []
        ),
        f"placed      {placed.placed_once} of {placed.nodes} node(s) once; {len(placed.not_placed)} not placed{named(placed.not_placed)}; "
        f"{len(placed.placed_twice)} more than once{named(placed.placed_twice)}; {len(placed.rows_wrong)} table(s) with a row missing or doubled{named(placed.rows_wrong)}",
        f"frame       outside the page frame: {outside}{named(placed.outside_ids)}",
        f"column      outside the rectangle asked for: {off}{named(placed.off_column_ids)}; {placed.overlaps} pair(s) of elements over each other{named(placed.overlap_ids)}; {words}",
        f"failures    {len(layout.failures)}" + "".join(f"\n            {blocks.get(i, i)}: {what}" for i, what in layout.failures[:_IDS_SHOWN]),
        f"read back   {back.text_found} of {back.text_nodes} text node(s) found again in the file's text, {back.ran_over} of them running over a page{named(back.text_missing)}; "
        f"{back.cells_found} of {back.cells} table cell(s), {len(back.tables_missing_a_cell)} table(s) short of one{named(back.tables_missing_a_cell)}",
        f"marks       {back.marks_found} {MARK} found in the file's text for {back.marks_composed} composed",
        "repeats     "
        + (
            "the book has no purchaser's line among its repeating lines: nothing was looked for, which is not a pass"
            if repeating_found is None
            else f"{repeating_found} of the book's purchaser's lines found in the file's text"
        ),
        "not checked what the page looks like; whether a short node's words are its own (they are found wherever they stand on its page); "
        "where on the next page a paragraph that runs over is drawn (the engine does not say)",
    ]
    return "\n".join(lines)
