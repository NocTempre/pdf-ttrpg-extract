"""Tables: one index entry per lookup table, plus a shape listing.

A lookup table is recorded as ONE entry of kind `table`, never one instance per
cell. Cell semantics are not read here at all: the table's text is never parsed
for meaning, only its shape is reported. Docling's table structure is the least
reliable input, so `table_shapes` lists every table for a spot-check against
the printed page.

A table block may also be a list of labelled values that the layout model
drew as a grid: one `Label: value` line per row, a bullet in a column of its
own, a row of leader dots between label and value. `labelled_values` reads
such a block by that typography alone, as (label, value) rows. The bullets
are decoration and the entry's term is the key every row shares.

What a block is comes from `Calibration` only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import textnorm
from .calibration import Calibration
from .models import Attachment, Block, Entry, TableShape

_FALLBACK_PREFIX = "table@"


CELL_JOIN = " | "
LABEL_MAX_WORDS = 6
LABEL_MAX_CHARS = 60
# What may stand between a label's colon and its value without being text:
# space, and a run of at least two leader characters (or one ellipsis).
_LEADERS = re.compile(r"^\s*(?:[.\u00b7_\u2026]{2,}|\u2026)?\s*")


def label_value(cell: str) -> tuple[str, str] | None:
    """A cell that prints `Label: value`, as (label, value), or None.

    The label is what stands before the first colon: at most 6 words and 60
    characters, with a letter in it. Leader dots after the colon are not
    text, whether the extraction kept them as dots or as characters it could
    not decode. The value is what is left and must not be empty."""
    head, colon, rest = cell.partition(":")
    if not colon:
        return None
    label = textnorm.clean(head)
    value = textnorm.clean(_LEADERS.sub("", textnorm.readable(rest), count=1))
    if not value or not any(ch.isalpha() for ch in label):
        return None
    if len(label) > LABEL_MAX_CHARS or len(label.split()) > LABEL_MAX_WORDS:
        return None
    return label, value


def labelled_values(block: Block) -> tuple[tuple[str, str], ...] | None:
    """The rows of a table block that is a list of labelled values, or None
    when it is a grid or does not read as one.

    A cell with no letter or digit is a list marker and is dropped. Every row
    must then hold exactly one cell, that cell must read as `Label: value`,
    and there must be at least two rows: one row is a sentence, not a list."""
    if block.label != "table":
        return None
    pairs: list[tuple[str, str]] = []
    for row in block.text.split("\n"):
        filled = [cell for cell in row.split(CELL_JOIN) if any(ch.isalnum() for ch in textnorm.clean(cell))]
        if not filled:
            continue
        if len(filled) != 1:
            return None
        pair = label_value(filled[0])
        if pair is None:
            return None
        pairs.append(pair)
    return tuple(pairs) if len(pairs) >= 2 else None


NAME_TABLE_MAX_ROWS = 3
# A field's label inside a cell: a colon that ends the cell or stands before a space.
_LABEL_COLON = re.compile(r":(?:\s|$)")


def has_label(cell: str) -> bool:
    """True when the cell opens with a field's label: at most 6 words with a
    letter in them, then a colon. The value may stand in the same cell, in the
    next one, or be missing."""
    colon = _LABEL_COLON.search(cell)
    if colon is None:
        return False
    head = cell[: colon.start()]
    return any(ch.isalpha() for ch in head) and len(head.split()) <= LABEL_MAX_WORDS


def opening_cell(block: Block) -> str:
    """The first cell of a table block that holds anything, cleaned; empty
    when there is none."""
    for row in block.text.splitlines():
        for cell in row.split(CELL_JOIN):
            text = textnorm.clean(cell)
            if text:
                return text
    return ""


def ruled_name(cal: Calibration, block: Block) -> str:
    """What a table ruled to open with a name is called: its first cell, or
    the first N words of it when the ruling says the cell holds more than the
    name (`BlockOverride.name_words`). Always words the cell prints, in order."""
    cell = opening_cell(block)
    words = cal.name_words.get(block.id)
    return cell if words is None else " ".join(cell.split()[:words])


def name_of_fields(block: Block) -> str | None:
    """The name a table block opens with, when the block is a name set beside
    the labelled fields of the thing named; else None.

    Some books print a thing's name on the line of its fields: a spell's name
    and level over its range and duration. The layout model draws the lot as
    a grid of one to three rows, so the name is the first cell of a table and
    not a heading. Read by typography alone:

    - the block is a table of at most 3 rows;
    - its first filled cell is at most 6 words, with a letter, no digit and
      no colon;
    - another cell opens with a field's label (`has_label`).

    A short table with no labelled cell is left alone: nothing in it says its
    first cell is a name and not the head of a column."""
    if block.label != "table":
        return None
    rows = [row for row in block.text.split("\n") if row.strip()]
    if not rows or len(rows) > NAME_TABLE_MAX_ROWS:
        return None
    if block.table_shape is not None and block.table_shape[0] > NAME_TABLE_MAX_ROWS:
        return None
    cells = [c for c in (textnorm.clean(cell) for row in rows for cell in row.split(CELL_JOIN)) if c]
    if len(cells) < 2:
        return None
    name = cells[0]
    if len(name.split()) > LABEL_MAX_WORDS or len(name) > LABEL_MAX_CHARS:
        return None
    if ":" in name or any(ch.isdigit() for ch in name) or not any(ch.isalpha() for ch in name):
        return None
    if not any(has_label(cell) for cell in cells[1:]):
        return None
    return name


def _fallback_term(block_id: str) -> str:
    return f"{_FALLBACK_PREFIX}{block_id}"


def _is_fallback(entry: Entry) -> bool:
    """True when the entry's term is the structural fallback for one of its blocks."""
    return any(entry.term == _fallback_term(bid) for bid in entry.block_ids)


def _claimed(entries: tuple[Entry, ...] | list[Entry]) -> set[str]:
    """Every block an entry claims, as body or as attachment."""
    out: set[str] = set()
    for e in entries:
        out.update(e.block_ids)
        out.update(a.block_id for a in e.attachments)
    return out


def _shape(block: Block) -> tuple[int, int]:
    """(rows, cols) as Docling reported, else counted from the block's own text
    layout (rows by newline, cols by the ' | ' joiner). Structure only."""
    if block.table_shape is not None:
        return block.table_shape
    lines = [ln for ln in block.text.split("\n") if ln.strip()]
    cols = max((len(ln.split(" | ")) for ln in lines), default=0)
    return len(lines), cols


def _tables(cal: Calibration) -> tuple[Block, ...]:
    return tuple(b for b in cal.flow if cal.kind(b) == "table")


@dataclass(frozen=True)
class _Plan:
    """What the structure says about one unclaimed table."""

    caption: Block | None
    title: str  # empty when the structural fallback applies


def _plan(cal: Calibration, table: Block, taken: set[str]) -> _Plan:
    """Caption, else heading above on the page, else nothing (the fallback).

    A table ruled to open with a name (`Calibration.name_tables`) is called by
    its first cell, and keeps a caption as an attachment. A table with no
    caption that stands under such a ruled table on its page borrows that
    first cell, as it would a display heading: the ruled table is the nearer
    name, and the heading further up is another thing's.

    `taken` holds blocks that are not available as this table's caption
    (claimed by an entry, or already given to an earlier table)."""
    flow = cal.flow
    i = cal.flow_index[table.id]
    caption: Block | None = None
    # Docling records which float a caption hangs from. Where it does, that
    # link decides, and position is not consulted: Docling orders a caption
    # after its float even when it is printed above, so adjacency would hand
    # each table its neighbour's caption.
    for b in flow:
        if b.parent_id == table.id and cal.kind(b) == "caption" and b.id not in taken:
            caption = b
            break

    def free(b: Block) -> bool:
        """An unlinked caption on the table's page that nobody has taken:
        adjacency may place it."""
        return cal.kind(b) == "caption" and b.parent_id is None and b.id not in taken and b.page == table.page

    if caption is None and i > 0 and free(flow[i - 1]):
        caption = flow[i - 1]
    if caption is None and i + 1 < len(flow) and free(flow[i + 1]):
        # A caption that sits right above the next table labels that table.
        follows_table = (
            i + 2 < len(flow) and cal.kind(flow[i + 2]) == "table" and flow[i + 2].page == flow[i + 1].page
        )
        if not follows_table:
            caption = flow[i + 1]
    own = ruled_name(cal, table) if table.id in cal.name_tables else ""
    if caption is not None:
        return _Plan(caption, own or textnorm.clean(caption.text))
    if own:
        return _Plan(None, own)
    for j in range(i - 1, -1, -1):
        b = flow[j]
        if b.page != table.page:
            break
        if b.id in cal.name_tables:
            title = ruled_name(cal, b)
            if title:
                return _Plan(None, title)
            break
        if cal.kind(b) == "heading":
            title = textnorm.clean(b.text)
            if title:
                return _Plan(None, title)
            break
    return _Plan(None, "")


def _title_in_prose_first(cal: Calibration, title: str, table_index: int, exclude: set[str]) -> bool:
    """The folded title occurs in a prose block earlier in the flow than the table."""
    if not title:
        return False
    for b in cal.flow[:table_index]:
        if b.id in exclude or cal.kind(b) != "body":
            continue
        if textnorm.contains(b.text, title):
            return True
    return False


def _anchor_index(cal: Calibration, entry: Entry) -> int | None:
    """Flow position of the entry's first table block, else of its first block."""
    idx = [cal.flow_index[b] for b in entry.block_ids if b in cal.flow_index]
    if not idx:
        return None
    tables = [cal.flow_index[b] for b in entry.block_ids if b in cal.flow_index and cal.kind(cal.by_id[b]) == "table"]
    return min(tables) if tables else idx[0]


def _plans(cal: Calibration, entries: tuple[Entry, ...]) -> dict[str, _Plan]:
    """A plan for every table not claimed by an entry, assigned in flow order so
    each caption is used at most once."""
    claimed = _claimed(entries)
    taken = set(claimed)
    plans: dict[str, _Plan] = {}
    for t in _tables(cal):
        if t.id in claimed:
            continue
        plan = _plan(cal, t, taken)
        if plan.caption is not None:
            taken.add(plan.caption.id)
        plans[t.id] = plan
    return plans


def with_tables(cal: Calibration, entries: tuple[Entry, ...] | list[Entry]) -> tuple[Entry, ...]:
    """The full entry list: given entries (table entries annotated) plus one new
    `kind="table"` entry per table block that no given entry claims. Returned in
    flow order of each entry's first block."""
    entries = tuple(entries)
    claimed = _claimed(entries)
    out: list[Entry] = []

    for e in entries:
        if e.kind == "table" and not _is_fallback(e):
            at = _anchor_index(cal, e)
            flag = at is not None and _title_in_prose_first(cal, e.term, at, set(e.block_ids))
            if flag != e.title_in_prose_first:
                e = e.model_copy(update={"title_in_prose_first": flag})
        elif e.kind == "table" and e.title_in_prose_first:
            e = e.model_copy(update={"title_in_prose_first": False})
        out.append(e)

    plans = _plans(cal, entries)
    for t in _tables(cal):
        if t.id in claimed:
            continue
        plan = plans[t.id]
        term = plan.title or _fallback_term(t.id)
        attach = (Attachment(block_id=plan.caption.id, role="caption"),) if plan.caption is not None else ()
        out.append(
            Entry(
                entry_id=f"{cal.book.book}:{t.id}",
                book=cal.book.book,
                term=term,
                kind="table",
                block_ids=(t.id,),
                attachments=attach,
                pages=tuple(sorted({s.page for s in t.spans})),
                quote=textnorm.snippet(plan.title) if plan.title else "",
                stop="end_of_claim",
                seams=0,
                # Only a caption is the table's own title. A heading borrowed
                # from above names the whole section, whose prose repeats it
                # as a matter of course; flagging that would be noise.
                title_in_prose_first=plan.caption is not None
                and _title_in_prose_first(cal, plan.title, cal.flow_index[t.id], {t.id}),
            )
        )

    n = len(cal.flow)
    block_order = {b.id: i for i, b in enumerate(cal.book.blocks)}

    def key(item: tuple[int, Entry]) -> tuple[int, int, int]:
        pos, e = item
        first = e.block_ids[0]
        if first in cal.flow_index:
            return (0, cal.flow_index[first], pos)
        return (1, block_order.get(first, n), pos)

    return tuple(e for _, e in sorted(enumerate(out), key=key))


def table_shapes(cal: Calibration, entries: tuple[Entry, ...] | list[Entry] = ()) -> tuple[TableShape, ...]:
    """Every table block in the book, in flow order, with its shape, the entry
    that claims it (first in `entries` order), and a title snippet."""
    entries = tuple(entries)
    owner: dict[str, Entry] = {}
    for e in entries:
        for bid in e.block_ids:
            owner.setdefault(bid, e)
    plans = _plans(cal, entries)

    shapes: list[TableShape] = []
    for t in _tables(cal):
        rows, cols = _shape(t)
        e = owner.get(t.id)
        if e is not None:
            title = "" if e.term == _fallback_term(t.id) or _is_fallback(e) else e.term
        else:
            title = plans[t.id].title
        shapes.append(
            TableShape(
                block_id=t.id,
                page=t.page,
                rows=rows,
                cols=cols,
                entry_id=e.entry_id if e is not None else None,
                title=textnorm.snippet(title) if title else "",
            )
        )
    return tuple(shapes)
