"""Heading containers: every block of the flow under the nearest heading above it.

A container is made from the layout alone. It runs from one heading to the
next heading of either kind, so every table, caption, and body block of the
flow is in exactly one container, and the blocks before a book's first
heading are in one container that has no heading.

Held is not claimed. A container says which heading a block stands under; it
does not say the block defines anything, and it never reaches the gates: the
residue gate counts what an entry claims, as before. `cover` reports the two
counts side by side and never adds them.

What a container cannot know is whether its heading is one. A line the
calibration reads as a heading by shape opens a container whether or not it
heads anything, and takes the blocks under it from the heading above. So a
container that a body-size heading opens names its parent: the container of
the nearest display heading above it. A display heading's `span` is its own
blocks, the body-size lines under it, and the blocks under those, in reading
order: every block of the flow down to the next display heading, the same
whether a body-size line under it is read as a heading or ruled body. Display headings are
not ranked among themselves: the extraction gives every one the same level.
`cover` counts the containers opened by a line the `labels` gate lists.

A table ruled to open with a name (`name_table`, see the `names` gate) opens
a container as a display heading does: it ends the container above, has no
parent, and is the parent of the body-size lines under it. It stays a table
for the index, so it stands in its own container as the first held block,
and the container is called by the table's first cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from . import gates, tables
from .calibration import Calibration
from .models import Block, Container, Entry, Instance

HEADING_KINDS = ("heading", "section_heading")


def container_id(book: str, heading_id: str | None) -> str:
    return f"{book}:under:{heading_id or ''}"


def _container(cal: Calibration, heading: Block | None, blocks: Sequence[Block], above: Block | None) -> Container:
    members = ([heading] if heading is not None and heading not in blocks else []) + list(blocks)
    return Container(
        container_id=container_id(cal.book.book, heading.id if heading is not None else None),
        book=cal.book.book,
        heading_id=heading.id if heading is not None else None,
        heading_kind=None if heading is None else "name_table" if heading.id in cal.name_tables else cal.kind(heading),
        parent_id=container_id(cal.book.book, above.id) if above is not None else None,
        block_ids=tuple(b.id for b in blocks),
        pages=tuple(sorted({s.page for b in members for s in b.spans})),
    )


def contain(cal: Calibration) -> tuple[Container, ...]:
    """One container for each heading of the flow, in reading order, and one
    before them for the blocks that stand under no heading, when there are
    any. A heading right over another heading holds no block. A container a
    body-size heading opens names the container of the nearest display
    heading above it as its parent. A table ruled to open with a name opens a
    container as a display heading does, and is its first block."""
    out: list[Container] = []
    heading: Block | None = None
    display: Block | None = None  # the nearest display heading so far
    above: Block | None = None  # the parent of the container being filled
    run: list[Block] = []
    for block in cal.flow:
        kind = cal.kind(block)
        named = block.id in cal.name_tables
        if kind in HEADING_KINDS or named:
            if heading is not None or run:
                out.append(_container(cal, heading, run, above))
            heading, run = block, ([block] if named else [])
            above = display if kind == "section_heading" else None
            if kind == "heading" or named:
                display = block
        else:
            run.append(block)
    if heading is not None or run:
        out.append(_container(cal, heading, run, above))
    return tuple(out)


def spans(found: Sequence[Container]) -> dict[str, tuple[str, ...]]:
    """Container id -> its own blocks, each body-size line that opens a
    container under it, and the blocks under that line, in reading order,
    for every container that has no parent. The line is in the span because
    it may be a label with its value and no heading at all. A container with
    a parent is inside its parent's span and has none of its own."""
    out: dict[str, list[str]] = {}
    for c in found:
        run = out.setdefault(c.parent_id or c.container_id, [])
        if c.parent_id is not None and c.heading_id is not None:
            run.append(c.heading_id)
        run.extend(c.block_ids)
    return {cid: tuple(ids) for cid, ids in out.items()}


def children(found: Sequence[Container]) -> dict[str, tuple[str, ...]]:
    """Container id -> the containers under it, in reading order."""
    out: dict[str, list[str]] = {}
    for c in found:
        if c.parent_id is not None:
            out.setdefault(c.parent_id, []).append(c.container_id)
    return {cid: tuple(ids) for cid, ids in out.items()}


def headings_over(cal: Calibration, found: Sequence[Container] | None = None) -> dict[str, tuple[str, ...]]:
    """Each block's headings, outermost first: the first line of the heading
    of its container and of each container above that one. A heading is
    under itself."""
    found = contain(cal) if found is None else found
    by_id = {c.container_id: c for c in found}
    over: dict[str, tuple[str, ...]] = {}
    for c in found:
        path, at = [], c
        while at is not None:
            if at.heading_id and at.heading_id in cal.by_id:
                path.append(" ".join(cal.by_id[at.heading_id].text.split("\n")[0].split()))
            at = by_id.get(at.parent_id) if at.parent_id else None
        over[c.container_id] = tuple(reversed(path))
    return {block: over.get(cid, ()) for block, cid in by_block(found).items()}


def by_block(found: Sequence[Container]) -> dict[str, str]:
    """Block id -> the container it is in. A heading is in the container it
    opens."""
    out: dict[str, str] = {}
    for c in found:
        if c.heading_id is not None:
            out[c.heading_id] = c.container_id
        for block_id in c.block_ids:
            out[block_id] = c.container_id
    return out


def claimed_blocks(entries: Sequence[Entry], instances: Sequence[Instance]) -> set[str]:
    """The blocks an entry's body, an entry's attachment, or an instance
    claims: the residue gate's own reading of claimed."""
    claimed: set[str] = set()
    for entry in entries:
        claimed.update(entry.block_ids)
        claimed.update(a.block_id for a in entry.attachments)
    claimed.update(i.block_id for i in instances)
    return claimed


def entries_in(found: Sequence[Container], entries: Sequence[Entry]) -> dict[str, tuple[str, ...]]:
    """Container id -> the entries that have a body block or an attachment in
    it, in the order the entries were given."""
    where = by_block(found)
    out: dict[str, list[str]] = {}
    for entry in entries:
        seen: set[str] = set()
        for block_id in (*entry.block_ids, *(a.block_id for a in entry.attachments)):
            cid = where.get(block_id)
            if cid is not None and cid not in seen:
                seen.add(cid)
                out.setdefault(cid, []).append(entry.entry_id)
    return {cid: tuple(ids) for cid, ids in out.items()}


def spread(found: Sequence[Container], entries: Sequence[Entry]) -> tuple[str, ...]:
    """The entries whose body blocks stand in more than one container."""
    where = by_block(found)
    return tuple(e.entry_id for e in entries if len({where[b] for b in e.block_ids if b in where}) > 1)


@dataclass(frozen=True)
class Cover:
    """What the containers of one book hold, in counts. Claimed is counted
    among the held blocks on pages a request asked about, as the residue gate
    counts it: a page nobody asked the model about cannot say what was left
    out on it. Claimed is never added to held."""

    containers: int
    display: int  # opened by a display heading
    body_size: int  # opened by a body-size heading
    named: int  # opened by a table ruled to open with a name, which it also holds
    empty: int  # hold no block
    under_display: int  # opened by a body-size heading and under a display heading's container
    spans_empty: int  # display headings whose span holds no block
    largest_span: int
    blocks: int  # every table, caption, and body block of the flow
    held: int  # under a heading
    held_asked: int  # of the held, on a page a request asked about
    held_claimed: int  # of those, claimed by an entry, an attachment, or an instance
    no_heading: int  # before the first heading
    largest: int  # blocks in the largest container that has a heading
    entries: int
    entries_spread: int  # entries with body blocks in more than one container
    by_listed_line: int  # containers opened by a line the labels gate lists
    by_listed_line_blocks: int

    @property
    def held_unclaimed(self) -> int:
        return self.held_asked - self.held_claimed

    @property
    def held_not_asked(self) -> int:
        return self.held - self.held_asked


def cover(
    cal: Calibration,
    found: Sequence[Container],
    entries: Sequence[Entry],
    instances: Sequence[Instance],
    tagged: Iterable[int] | None = None,
) -> Cover:
    """`tagged` is the pages a request asked about; None reads every page as
    asked. A block belongs to its primary page, as in the residue gate."""
    claimed = claimed_blocks(entries, instances)
    asked = None if tagged is None else set(tagged)
    listed = gates.field_lines(cal)
    headed = [c for c in found if c.heading_id is not None]
    loose = [b for c in found if c.heading_id is None for b in c.block_ids]
    held = [b for c in headed for b in c.block_ids]
    by_line = [c for c in headed if c.heading_id in listed]
    roots = [c for c in headed if c.heading_kind in ("heading", "name_table")]
    # A span is counted by the blocks it holds, not by the lines in it.
    in_span: dict[str, int] = {}
    for c in headed:
        key = c.parent_id or c.container_id
        in_span[key] = in_span.get(key, 0) + len(c.block_ids)
    tops = [c for c in headed if c.heading_kind == "heading"]
    held_asked = [b for b in held if asked is None or cal.by_id[b].page in asked]
    return Cover(
        under_display=sum(1 for c in headed if c.parent_id is not None),
        spans_empty=sum(1 for c in tops if not in_span.get(c.container_id)),
        largest_span=max((in_span.get(c.container_id, 0) for c in roots), default=0),
        containers=len(found),
        display=sum(1 for c in headed if c.heading_kind == "heading"),
        body_size=sum(1 for c in headed if c.heading_kind == "section_heading"),
        named=sum(1 for c in headed if c.heading_kind == "name_table"),
        empty=sum(1 for c in found if not c.block_ids),
        blocks=len(held) + len(loose),
        held=len(held),
        held_asked=len(held_asked),
        held_claimed=sum(1 for b in held_asked if b in claimed),
        no_heading=len(loose),
        largest=max((len(c.block_ids) for c in headed), default=0),
        entries=len(entries),
        entries_spread=len(spread(found, entries)),
        by_listed_line=len(by_line),
        by_listed_line_blocks=sum(len(c.block_ids) for c in by_line),
    )


def render_cover(c: Cover) -> str:
    """The cover as lines for a console: counts only."""
    lines = [
        f"held      {c.held} of {c.blocks} block(s) stand under a heading, in {c.containers} container(s): "
        f"{c.display} opened by a display heading, {c.body_size} by a body-size one, "
        + (f"{c.named} by a table ruled to open with a name, " if c.named else "")
        + f"{c.empty} holding no block; largest {c.largest}",
        f"  {c.under_display} of the {c.body_size} body-size container(s) are under a display heading's"
        + (" or such a table's" if c.named else "")
        + "; with those, "
        f"{c.spans_empty} of {c.display} display heading(s) hold no block and the largest holds {c.largest_span}; display headings are not ranked among themselves",
        f"  of the held, {c.held_asked} are on a page a request asked about: {c.held_claimed} of those are claimed by an entry, "
        f"an attachment, or an instance and {c.held_unclaimed} by none"
        + (f"; the other {c.held_not_asked} are on pages no request asked about and are counted neither way" if c.held_not_asked else ""),
    ]
    if c.no_heading:
        lines.append(f"  under no heading: {c.no_heading} block(s) before the first heading")
    lines.append(f"  {c.entries_spread} of {c.entries} entries have body blocks under more than one heading")
    lines.append(
        "  not checked: whether each heading is one"
        + (
            f"; {c.by_listed_line} container(s), holding {c.by_listed_line_blocks} block(s), are opened by a line the labels gate lists"
            if c.by_listed_line
            else ""
        )
    )
    return "\n".join(lines)
