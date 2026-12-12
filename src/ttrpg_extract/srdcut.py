"""What a system reference document leaves out of a book's text, and how it is known.

An SRD holds no examples, no designer's notes, no lore, and no content tables
(goal 6). Three things say a block or a sentence is one of those, in the
order they are trusted:

- **A label the block opens with** (`example_label`). The book says so
  itself, and no one reads the block.
- **A table's own header row** (`template_table`): a column headed with the
  word, or a header that is the word and a name. No one reads the table.
  A header row also says which column of a table of levels names each level
  (`level_titles`): that column is left out and the rest of the table printed.
- **A stored reading** (`SrdReading`). A reader (a person, a reader agent, a
  model pass) is shown blocks as the SRD would print them, each with its
  sentences numbered (`ask`), and answers with block ids, sentence numbers,
  and one of five classes. `take` reads the answers against the ask: an id
  the ask did not show, a class it did not offer, and a number the block
  does not have are dropped and counted, never repaired. No word a reader
  wrote is printed, and a reader cannot change a word: an answer can only
  take a whole block or a whole sentence out.

`cut` puts the three together for `srd.compose`. `check` then reads the
written file: no text that was left out may be found in it, and no example
label.

What this cannot do: a setting's name inside a sentence that also states a
rule stays, because a sentence is cut whole or not at all; a block no reading
was asked about is printed unless a label or a header catches it; and whether
a table of dice rolls states a rule or is content is a reader's call, counted
by class in the report so it can be looked at.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from . import gates, srd, textnorm
from .calibration import Calibration
from .models import Block, SrdAsk, SrdClass, SrdReading

CLASSES: tuple[SrdClass, ...] = ("example", "lore", "note", "content", "novel")

EXAMPLE_LABEL = "opens with an example label"
TEMPLATE_TABLE = "a table of templates, by its header row"
READ_AS: Mapping[str, str] = {
    "example": "read as an example",
    "lore": "read as lore",
    "note": "read as a designer's note or an explanation",
    "content": "read as a content table or what belongs to one",
    "novel": "read as an entry that is the game's own invention",
}

_EXAMPLE = re.compile(r"\s*(?:[A-Z]+ ){0,2}EXAMPLES?(?:\s*\(cont\.?\))?(?:\s*:)?(?:\s*#?\s*\d+)?\s*:|\s*Examples?(?:\s*#?\s*\d+)?\s*:")
_EXAMPLE_IN_FILE = re.compile("\\bEXAMPLES?(?:\\s*\\(cont\\.?\\))?(?:\\s*:)?(?:\\s*#?\\s*\\d+)?\\s*:|(?:^\\s*|(?<=[.!?)\"”’] ))Examples?(?:\\s*#?\\s*\\d+)?\\s*:", re.MULTILINE)
_MAY_BE_EXAMPLE = re.compile(r"\s*(?:[A-Z]+ ){0,2}EXAMP[A-Z]*\b|\s*Examples?\b")
_TEMPLATE = ("template", "templates")
_ENDS_TEMPLATE = re.compile(r"\btemplates?$")
_NAMES_TEMPLATE = re.compile(r"\btemplates?\b", re.IGNORECASE)
_TEMPLATE_LABEL = re.compile(r"\s*templates?\s*:", re.IGNORECASE)
_NAME_LABEL = re.compile(r"\s*[A-Z][^.:!?]{1,47}:\s+\S")

TABLE_ROWS_SHOWN = 8
"""Rows of a table a reader is shown: its header and enough to tell what it lists."""


def example_label(text: str) -> bool:
    """True when the text opens with a label that calls it an example: the
    word in capitals before a colon, with a word or two before it, a number,
    or a mark that it continues; or the word alone, capitalised, before a
    colon. "For example," inside a rule is no label."""
    return _EXAMPLE.match(text) is not None


def template_table(text: str) -> bool:
    """True when a table block's first row says it lists templates: a cell
    that is the word alone, with or without a colon, or two or more cells
    that all hold one phrase ending in the word (a title drawn across the
    columns)."""
    filled = [c for c in (cell.strip().lower().rstrip(":").strip() for cell in text.split("\n", 1)[0].split(" | ")) if c]
    if any(c in _TEMPLATE for c in filled):
        return True
    return len(filled) >= 2 and len(set(filled)) == 1 and _ENDS_TEMPLATE.search(filled[0]) is not None


def level_titles(text: str) -> tuple[int, int] | None:
    """(the column that names each level, the cells of its row), for a table
    block's text whose first or second row is the header of a table of levels:
    one cell that is the word "title" alone, with a cell "level" and a cell
    "experience" in the same row. None otherwise: a table whose rows are
    keyed by a title (ranks, offices) has no such row, and is not one."""
    for row in srd.cells(text)[:2]:
        heads = [" ".join(c.lower().split()) for c in row]
        if heads.count("title") == 1 and "level" in heads and "experience" in heads:
            return heads.index("title"), len(row)
    return None


def by_label(cal: Calibration) -> dict[str, str]:
    """Block id -> reason, for the flow blocks a label or a header row leaves
    out. No reading is needed for these."""
    out: dict[str, str] = {}
    for block in cal.flow:
        if block.label == "table":
            if template_table(block.text):
                out[block.id] = TEMPLATE_TABLE
        elif example_label(block.text):
            out[block.id] = EXAMPLE_LABEL
    return out


def after_labels(cal: Calibration, after: int) -> tuple[str, ...]:
    """Each flow block that opens with an example label and up to `after`
    blocks that follow it, stopping at a heading or at the next label: what a
    reader is shown to say where a labelled example ends. A bare label that is
    a heading is followed into the blocks under it. A block that opens with
    the word and is no label by the rule (misspelt, or with no colon) is
    shown the same way, for the reader to call: the rule is not widened for
    one book's spelling."""
    flow = cal.flow
    out: list[str] = []
    for place, block in enumerate(flow):
        if block.label == "table" or not _MAY_BE_EXAMPLE.match(block.text):
            continue
        out.append(block.id)
        for nxt in flow[place + 1 : place + 1 + after]:
            if nxt.label != "table" and _MAY_BE_EXAMPLE.match(nxt.text):
                break
            if cal.kind(nxt) in ("heading", "section_heading"):
                break
            out.append(nxt.id)
    return tuple(dict.fromkeys(out))


def around_templates(cal: Calibration, around: int) -> tuple[str, ...]:
    """Each table a header row leaves out as a table of templates with the
    `around` flow blocks before and after it, and each other block that names
    templates (a heading or a line, or a table by its first row): what a
    reader is shown to say what belongs to a left-out table. Its heading, its
    opening line, its notes line, and the rest of a table cut at a page stand
    beside it with nothing in them that the header rule reads. A line that
    opens with the word as a label is shown with the same blocks on each side:
    there the template is given in lines and no table was left out."""
    known = by_label(cal)
    flow = cal.flow
    out: list[str] = []
    for place, block in enumerate(flow):
        # a line that opens with the word as a label is a template given in lines, not in a table
        if known.get(block.id) == TEMPLATE_TABLE or (block.label != "table" and _TEMPLATE_LABEL.match(block.text)):
            out.extend(b.id for b in flow[max(0, place - around) : place + 1 + around])
        elif _NAMES_TEMPLATE.search(block.text.split("\n", 1)[0] if block.label == "table" else block.text):
            out.append(block.id)
    return tuple(dict.fromkeys(out))


def labels_inside(cal: Calibration) -> tuple[str, ...]:
    """The flow blocks whose printed line holds an example label after its
    start, and that no label or header row already leaves out: where the
    example ends in such a block is a reader's call, by sentence."""
    known = by_label(cal)
    return tuple(
        b.id for b in cal.flow if b.label != "table" and b.id not in known and srd.LABEL_INSIDE.search(srd.line_of(cal, b)[0]) is not None
    )


def bare_headings(cal: Calibration, comp: srd.Composition) -> tuple[str, ...]:
    """The headings a composition prints with nothing printed before the next
    printed heading (or the end of the book), where a block that stands
    between the two was left out by the cut: a label, a header row, a reading,
    or a heading with nothing under it. `srd.HEADS_NOTHING` does not take
    these, because no block stands under such a heading by its own container:
    the next block is another heading. Whether it headed only what is gone, or
    is the heading of a chapter whose first section is gone, is a reader's
    call (`ask` with these and the blocks beside them).

    A heading as tall as the book's `heading_floor` with a block printed
    under a shorter display heading that follows it is not one of these
    (`srd.titles_over_print`): the layout says it is the title of a section
    that is printed, which is why `srd.compose` keeps such a heading, and no
    reader is needed to say so."""
    mine = {EXAMPLE_LABEL, TEMPLATE_TABLE, srd.HEADS_NOTHING, *READ_AS.values()}
    printed = {n.block_id: n.kind for n in comp.nodes}
    titles = srd.titles_over_print(cal, comp.left_out)
    out: list[str] = []
    open_heading: str | None = None
    cut_between = False
    for block in cal.flow:
        kind = printed.get(block.id)
        if kind is None:
            cut_between = cut_between or comp.left_out.get(block.id) in mine
            continue
        if open_heading is not None and cut_between and kind in ("heading", "section_heading"):
            if open_heading not in titles:
                out.append(open_heading)
        open_heading, cut_between = (block.id if kind in ("heading", "section_heading") else None), False
    if open_heading is not None and cut_between and open_heading not in titles:
        out.append(open_heading)
    return tuple(out)


def untitled(cal: Calibration, comp: srd.Composition) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The display headings left out as a heading with nothing printed under
    it (`srd.HEADS_NOTHING`) where the next printed block of the flow is a
    display heading on the same side of the book's `heading_floor`: those at
    least as tall as the floor, and those shorter. The layout gives no rank
    between the two headings of such a pair, so the tool cannot tell a title
    whose sections are printed below it from a heading whose whole part is
    gone; across the floor it can, and `srd.compose` keeps the title."""
    tall = srd.tall_headings(cal)
    printed = {n.block_id: n.kind for n in comp.nodes}
    over: list[str] = []
    under: list[str] = []
    waiting: list[str] = []
    for block in cal.flow:
        kind = printed.get(block.id)
        if kind is None:
            if comp.left_out.get(block.id) == srd.HEADS_NOTHING and cal.kind(block) == "heading":
                waiting.append(block.id)
            continue
        if kind == "heading" and cal.kind(block) == "heading":
            for heading_id in waiting:
                if (heading_id in tall) == (block.id in tall):
                    (over if heading_id in tall else under).append(heading_id)
        waiting = []
    return tuple(over), tuple(under)


def beside(cal: Calibration, block_ids: Iterable[str], around: int) -> tuple[str, ...]:
    """Each named flow block with the `around` blocks before and after it, in
    reading order."""
    wanted = set(block_ids)
    flow = cal.flow
    out: list[str] = []
    for place, block in enumerate(flow):
        if block.id in wanted:
            out.extend(b.id for b in flow[max(0, place - around) : place + 1 + around])
    return tuple(dict.fromkeys(out))


# --------------------------------------------------------------------------
# Asking a reader, and reading the answers against what was asked
# --------------------------------------------------------------------------


def _shown(cal: Calibration, block: Block) -> tuple[str, int] | None:
    """(what a reader is shown for the block, sentences in it), or None for a
    block that holds no text."""
    if block.label == "table":
        text, _ = srd.printed(cal, block)
        rows = srd.cells(text)
        if not rows:
            return None
        lines = [" | ".join(row) for row in rows[:TABLE_ROWS_SHOWN]]
        if len(rows) > TABLE_ROWS_SHOWN:
            lines.append(f"({len(rows) - TABLE_ROWS_SHOWN} more row(s))")
        return "\n".join(lines), 1
    line, _ = srd.line_of(cal, block)
    if not line:
        return None
    spans = srd.sentences(line)
    return " ".join(f"[{n}] {line[a:b].strip()}" for n, (a, b) in enumerate(spans, 1)), len(spans)


def ask(
    cal: Calibration,
    *,
    pages: Iterable[int] | None = None,
    blocks: Iterable[str] | None = None,
    left_out: Mapping[str, str] | None = None,
) -> tuple[str, SrdAsk]:
    """(the text a reader is shown, what was shown): the flow blocks on
    `pages`, or the ones `blocks` names, in reading order, each headed by its
    id, page, and kind, with its sentences numbered from 1. A block that
    holds a purchaser's line, or a repeating line no one ruled on, is never
    shown and is counted. A block a label already leaves out is shown, marked,
    so the reader sees what stands around it; with `left_out` (a
    composition's), every block it names is marked with its reason. Where the
    blocks shown do not follow one another in the book, a line says so."""
    wanted_pages = None if pages is None else set(pages)
    wanted_blocks = None if blocks is None else set(blocks)
    held = gates.not_to_print(cal)
    known = {**by_label(cal), **(left_out or {})}
    shown: dict[str, int] = {}
    held_back = 0
    out: list[str] = []
    last: int | None = None
    for place, block in enumerate(cal.flow):
        if wanted_blocks is not None:
            if block.id not in wanted_blocks:
                continue
        elif wanted_pages is not None and block.page not in wanted_pages:
            continue
        if block.id in held:
            held_back += 1
            continue
        what = _shown(cal, block)
        if what is None:
            continue
        text, count = what
        if last is not None and place != last + 1:
            out.append("(blocks of the book between these are not shown)\n")
        last = place
        shown[block.id] = count
        mark = f" | already left out: {known[block.id]}" if block.id in known else ""
        out.append(f"## {block.id} | p{block.page} | {cal.kind(block)}{mark}\n{text}\n")
    asked = SrdAsk(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        pages=tuple(sorted({cal.by_id[i].page for i in shown})),
        blocks=shown,
        held_back=held_back,
    )
    return "\n".join(out), asked


def take(asked: SrdAsk, lines: Iterable[str], source: str) -> SrdReading:
    """A reader's answers read against the ask. Each answer is a JSON object
    on a line of its own: `{"id": block id, "class": one of CLASSES}` for a
    whole block, with `"sentences": [numbers]` for some of its sentences. An
    answer is dropped, and counted by why, when it is no such object, names a
    block the ask did not show, a class not offered, or a sentence number the
    block does not have; nothing is repaired. A block answered whole keeps
    its first class; sentences of a block also answered whole are dropped."""
    blocks: dict[str, SrdClass] = {}
    sentences: dict[str, dict[int, SrdClass]] = {}
    dropped: Counter[str] = Counter()
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError:
            answer = None
        if not isinstance(answer, dict) or not isinstance(answer.get("id"), str):
            dropped["not an answer"] += 1
            continue
        block_id, cls, numbers = answer["id"], answer.get("class"), answer.get("sentences")
        if block_id not in asked.blocks:
            dropped["a block the ask did not show"] += 1
            continue
        if cls not in CLASSES:
            dropped["a class the ask did not offer"] += 1
            continue
        count = asked.blocks[block_id]
        if numbers is None or numbers == []:
            whole = True
        elif isinstance(numbers, list) and all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= count for n in numbers):
            whole = set(numbers) == set(range(1, count + 1))
        else:
            dropped["a sentence number the block does not have"] += 1
            continue
        if whole:
            if blocks.setdefault(block_id, cls) != cls:
                dropped["a block answered twice with different classes"] += 1
            continue
        named = sentences.setdefault(block_id, {})
        for n in numbers:
            if named.setdefault(n, cls) != cls:
                dropped["a sentence answered twice with different classes"] += 1
    for block_id in [i for i in sentences if i in blocks]:
        dropped["sentences of a block also answered whole"] += 1
        del sentences[block_id]
    return SrdReading(
        book=asked.book,
        extraction=asked.extraction,
        source=source,
        pages=asked.pages,
        asked=dict(asked.blocks),
        blocks=blocks,
        sentences={i: dict(sorted(named.items())) for i, named in sentences.items()},
        dropped=dict(dropped),
    )


# --------------------------------------------------------------------------
# The cut, and the check of the written file
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Made:
    """A cut and what was counted while making it."""

    cut: srd.Cut
    by_label: int
    by_reading: int  # whole blocks a reading named and no label had
    sentence_blocks: int
    stale: int  # blocks whose sentences are no longer the ones the reader was shown: their sentence answers are not used
    names_kept: int = 0  # first sentences a reading named that are printed all the same: they carry the entry's name


def name_label(sentence: str) -> bool:
    """True when a sentence opens with an entry's name before a colon: at most
    six words and 48 characters, capitalised, with no end of sentence in them,
    and text after the colon ("Glimmer Hop: The roller ..."). An example
    label is not a name."""
    return _NAME_LABEL.match(sentence) is not None and len(sentence.split(":", 1)[0].split()) <= 6 and not example_label(sentence)


def cut(cal: Calibration, readings: Sequence[SrdReading] = ()) -> Made:
    """Labels and header rows first, then the readings in the order given;
    a block or a sentence keeps the first reason it gets. A reading's
    sentence numbers are used only when the block's line still has as many
    sentences as the reader was shown. The caller refuses a reading made
    from another extraction before this is called.

    A first sentence that opens with the entry's name (`name_label`) is not
    cut while a later sentence of the block is printed: a sentence is cut
    whole or not at all, and without it the rest stands under no name. What
    else the sentence says is printed with it, and it is counted. A first
    sentence read as content is cut all the same: there the name is the name
    of a ready-made thing, which is what an SRD leaves out."""
    blocks = by_label(cal)
    labelled = len(blocks)
    sentences: dict[str, dict[int, str]] = {}
    asked: set[str] = set()
    stale = 0
    flow = {b.id: b for b in cal.flow}
    for reading in readings:
        asked.update(i for i in reading.asked if i in flow)
        for block_id, cls in reading.blocks.items():
            if block_id in flow:
                blocks.setdefault(block_id, READ_AS[cls])
        for block_id, named in reading.sentences.items():
            block = flow.get(block_id)
            if block is None or block.label == "table":
                stale += 1
                continue
            if len(srd.sentences(srd.line_of(cal, block)[0])) != reading.asked.get(block_id):
                stale += 1
                continue
            mine = sentences.setdefault(block_id, {})
            for number, cls in named.items():
                mine.setdefault(number, READ_AS[cls])
    for block_id in [i for i in sentences if i in blocks]:
        del sentences[block_id]
    names_kept = 0
    for block_id in [i for i, named in sentences.items() if named.get(1) not in (None, READ_AS["content"])]:
        line = srd.line_of(cal, flow[block_id])[0]
        spans = srd.sentences(line)
        if len(sentences[block_id]) < len(spans) and name_label(line[spans[0][0] : spans[0][1]]):
            del sentences[block_id][1]
            names_kept += 1
            if not sentences[block_id]:
                del sentences[block_id]
    columns: dict[str, tuple[int, int]] = {}
    for block in cal.flow:
        if block.label == "table" and block.id not in blocks and cal.kind(block) == "table":
            found = level_titles(srd.printed(cal, block)[0])
            if found is not None:
                columns[block.id] = found
    made = srd.Cut(blocks=blocks, sentences=sentences, asked=frozenset(asked), columns=columns)
    return Made(made, labelled, len(blocks) - labelled, len(sentences), stale, names_kept)


@dataclass(frozen=True)
class Check:
    """The written file searched for what the cut left out."""

    looked_for: int
    found: tuple[str, ...]  # block ids whose left-out text is in the file more often than printed blocks hold it
    labels: int  # example labels in the file's text
    by_right: tuple[str, ...] = ()  # block ids whose left-out text is in the file only as often as printed blocks hold the same words


def check(comp: srd.Composition, page_texts: Sequence[str]) -> Check:
    """Each left-out text of `srd.GONE_MIN` letters or more looked for in the
    whole text of the written file, in the comparison form, and the example
    labels counted in it. A shorter left-out text is not looked for: it may
    stand elsewhere in the book by right.

    A longer one may too: a book repeats a line or the head of a table from
    one entry to the next, and an entry can be left out while its twin is
    printed. So a text found in the file is counted there and in the printed
    nodes, each node by itself. Found as often as printed nodes hold it, it is
    in the file by right; found more often, something left out was written."""
    whole = textnorm.fold("\n".join(page_texts))
    hits = [(block_id, key) for block_id, key in comp.gone if key in whole]
    found: list[str] = []
    by_right: list[str] = []
    if hits:
        held = [textnorm.fold(node.text if not node.rows else " ".join(c for row in node.rows for c in row)) for node in comp.nodes]
        for block_id, key in hits:
            printed = sum(text.count(key) for text in held)
            (found if whole.count(key) > printed else by_right).append(block_id)
    labels = sum(len(_EXAMPLE_IN_FILE.findall(text)) for text in page_texts)
    return Check(len(comp.gone), tuple(dict.fromkeys(found)), labels, tuple(dict.fromkeys(i for i in by_right if i not in found)))


@dataclass(frozen=True)
class Agreement:
    """Two readings of the same blocks, sentence by sentence."""

    blocks: int  # blocks both were asked about
    sentences: int  # sentences in those blocks
    both: int  # sentences both took out
    only_first: int
    only_second: int
    same_class: int  # of `both`, called the same class


def agreement(first: SrdReading, second: SrdReading) -> Agreement:
    """Where two readings were shown the same block with the same number of
    sentences: how many sentences each took out, and how many both did. A
    block called whole counts as each of its sentences."""

    def named(reading: SrdReading, block_id: str, count: int) -> dict[int, str]:
        if block_id in reading.blocks:
            return dict.fromkeys(range(1, count + 1), reading.blocks[block_id])
        return dict(reading.sentences.get(block_id, {}))

    shared = [i for i, n in first.asked.items() if second.asked.get(i) == n]
    both = only_first = only_second = same = total = 0
    for block_id in shared:
        count = first.asked[block_id]
        total += count
        a, b = named(first, block_id, count), named(second, block_id, count)
        both += len(a.keys() & b.keys())
        same += sum(1 for n in a.keys() & b.keys() if a[n] == b[n])
        only_first += len(a.keys() - b.keys())
        only_second += len(b.keys() - a.keys())
    return Agreement(len(shared), total, both, only_first, only_second, same)


def render(
    made: Made, comp: srd.Composition, checked: Check | None, bare: Sequence[str] | None = None, lost: tuple[Sequence[str], Sequence[str]] | None = None
) -> str:
    """Structural: counts and ids, no word of the book."""
    reasons = Counter(comp.left_out.values())
    mine = (EXAMPLE_LABEL, TEMPLATE_TABLE, srd.HEADS_NOTHING, *READ_AS.values())
    lines = [
        "cut by      " + (", ".join(f"{reasons[r]} {r}" for r in mine if reasons[r]) or "nothing"),
        f"readings    {made.by_reading} whole block(s) and sentence(s) of {made.sentence_blocks} block(s) by a reading; "
        f"{made.stale} block(s) whose sentences are no longer the ones a reader was shown, not used; "
        f"{made.names_kept} first sentence(s) a reading named printed all the same, since each carries its entry's name and more of the entry is printed",
    ]
    lines.append(f"columns     {len(comp.columns)} table(s) of levels printed without the column that names each level, by the header row")
    if bare is not None:
        lines.append(
            f"bare        {len(bare)} heading(s) printed with nothing printed before the next heading and a left-out block between"
            + ("" if not bare else " (" + ", ".join(bare[:6]) + (", ..." if len(bare) > 6 else "") + "); a reader says which headed only what is gone")
        )
    if lost is not None:
        over, under = lost
        lines.append(
            f"untitled    {len(over)} heading(s) as tall as the book's display size left out with nothing printed under them, where the next printed block is another as tall"
            + ("" if not over else " (" + ", ".join(over[:6]) + (", ..." if len(over) > 6 else "") + ")")
            + f"; {len(under)} shorter ones before a shorter one; which of two such headings stands over the other is not in the layout, and is not checked"
        )
    if checked is not None:
        lines.append(
            f"gone        {len(checked.found)} of {checked.looked_for} left-out text(s) found in the file's text"
            + ("" if not checked.found else " (" + ", ".join(checked.found[:6]) + (", ..." if len(checked.found) > 6 else "") + ")")
            + f"; {len(checked.by_right)} more stand in the file only as often as a printed block holds the same words"
            + f"; {checked.labels} example label(s) in the file's text"
        )
    return "\n".join(lines)


REACH_MIN_BLOCKS = 60  # an ask shorter than this says nothing by where its answers stop
REACH_SHARE = 0.75  # answers that all stand before this share of the ask are said to stop early


def reach(reading: SrdReading) -> tuple[int, int]:
    """(place of the last block with an answer, blocks shown), counting from 1
    in the order the ask showed them; 0 when no block has an answer. A reader
    that stopped reading and a stretch with nothing to leave out look the
    same here: it says where to look, not what happened."""
    named = reading.blocks.keys() | reading.sentences.keys()
    last = 0
    for place, block_id in enumerate(reading.asked, 1):
        if block_id in named:
            last = place
    return last, len(reading.asked)


def render_take(reading: SrdReading) -> str:
    """Structural: what a reading holds after it was read against its ask."""
    classes = Counter(reading.blocks.values())
    in_sentences = Counter(cls for named in reading.sentences.values() for cls in named.values())
    last, shown = reach(reading)
    early = shown >= REACH_MIN_BLOCKS and last < REACH_SHARE * shown
    return "\n".join(
        [
            f"asked       {len(reading.asked)} block(s) on {len(reading.pages)} page(s)",
            "whole       " + (", ".join(f"{classes[c]} {c}" for c in CLASSES if classes[c]) or "none"),
            f"sentences   in {len(reading.sentences)} block(s): " + (", ".join(f"{in_sentences[c]} {c}" for c in CLASSES if in_sentences[c]) or "none"),
            "dropped     " + (", ".join(f"{n} {why}" for why, n in sorted(reading.dropped.items())) or "none"),
            f"reach       the last answer is for block {last} of {shown} shown"
            + ("; ANSWERS STOP EARLY: nothing after it has an answer, which a reader that stopped reading and pages with nothing to leave out both give" if early else ""),
        ]
    )
