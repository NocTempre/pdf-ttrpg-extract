"""A composition written as Markdown, and the written file read back.

`srd` composes and `srdpdf` draws pages; this module writes the same nodes as
one text file, which needs no layout and no PDF library. One node is one
block of the file, with an empty line between blocks:

    ## a heading <sub>p. 12</sub>      (the page of the book it was read from)
    ### a body-size heading
    a paragraph
    - an item of a list
    *a caption*
    | a | table |                      (its first row drawn as the header row)
    | --- | --- |

Markdown has no table without a header row, so a table's first row is drawn
as one. Which row of a table is its header is not known here, as in the PDF.

Every character Markdown would read as markup is written with a backslash
before it, so the words are the node's words. `read` undoes exactly what
`write` did, and `read_back` compares the blocks read from the written file
with the nodes, one by one and in order: a node missing, doubled, moved or
changed is found. The searches for left-out text and for example labels run
on the same read-back text (`plain`).

A composition that went through `srdredact.apply` holds a footnote's number
after each rewording. It is written as `[^3]`, and the footnotes follow the
last node, each as `[^3]: the original with REDACTED over each name`. A
bracket of the book's own is written with a backslash, so a mark is never
mistaken for one. `read` gives the nodes' blocks only, with each mark put
back as the composition holds it; `notes` gives the footnotes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import srd
from .srdredact import NOTE, NOTE_CLOSE, NOTE_OPEN, without_notes

_SPECIAL = re.compile("([\\\\`*_<>#\\[\\]|~&])")
_LINE_START = re.compile("^(?:([-+=])(?=\\s|$)|(\\d+)([.)])(?=\\s))")
_UNESCAPE = re.compile("\\\\(.)")
_POINTER = re.compile(" <sub>p\\. (\\d+)</sub>$")
_CELL_EDGE = re.compile("(?<!\\\\)\\|")
_RULE_ROW = re.compile("^\\|(?: --- \\|)+$")
_NOTE_WRITTEN = re.compile("(?<!\\\\)\\[\\^(\\d+)\\]")
_NOTE_BLOCK = re.compile("^\\[\\^(\\d+)\\]: ")

_PREFIX = {"heading": "## ", "section_heading": "### ", "list_item": "- "}

Block = tuple[str, str, tuple[tuple[str, ...], ...]]  # (kind, text, rows)


def escape(text: str) -> str:
    """`text` so that Markdown prints it as it is: a backslash before each
    character it would read as markup, and before a sign or a number's point
    that would open a list at the start of a line."""
    text = _SPECIAL.sub("\\\\\\1", text)

    def start(match: re.Match[str]) -> str:
        if match.group(1):
            return "\\" + match.group(1)
        return f"{match.group(2)}\\{match.group(3)}"

    return NOTE.sub("[^\\1]", _LINE_START.sub(start, text))


def unescape(text: str) -> str:
    """What `escape` wrote, as it was. A footnote's mark is put back first:
    the brackets of the book's own carry a backslash and a mark's do not."""
    return _UNESCAPE.sub("\\1", _NOTE_WRITTEN.sub(f"{NOTE_OPEN}\\1{NOTE_CLOSE}", text))


def _row(cells: Sequence[str], width: int) -> str:
    padded = (*cells, *("",) * (width - len(cells)))
    return "| " + " | ".join(escape(c) for c in padded) + " |"


def block_of(node: srd.Node, folio: int | None = None) -> str:
    """One node as its block of the file."""
    if node.kind == "table":
        width = max(len(r) for r in node.rows)
        lines = [_row(node.rows[0], width), "|" + " --- |" * width]
        lines.extend(_row(r, width) for r in node.rows[1:])
        return "\n".join(lines)
    text = escape(node.text)
    if node.kind == "caption":
        return f"*{text}*"
    pointer = f" <sub>p. {folio}</sub>" if node.opens and folio is not None and folio > 0 else ""
    return f"{_PREFIX.get(node.kind, '')}{text}{pointer}"


def write(
    comp: srd.Composition, out: Path, folios: Mapping[int, int] | None = None, title: str = "", notes: Sequence[tuple[int, str]] = ()
) -> None:
    """The composition as one Markdown file: a title line, then a block for
    each node in order, then a block for each footnote."""
    folios = folios or {}
    blocks = [f"# {escape(title or comp.book)}"]
    blocks.extend(block_of(n, folios.get(n.page)) for n in comp.nodes)
    blocks.extend(f"[^{number}]: {escape(text)}" for number, text in notes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8", newline="\n")


def read(path: Path) -> tuple[Block, ...]:
    """The blocks of a written file, each as (kind, words, rows), with the
    markup `write` put in taken out again. The title line is not a block."""
    out: list[Block] = []
    for raw in path.read_text(encoding="utf-8").split("\n\n"):
        raw = raw.strip("\n")
        if not raw or raw.startswith("# ") or _NOTE_BLOCK.match(raw):
            continue
        out.append(parse_block(raw))
    return tuple(out)


def parse_block(raw: str) -> Block:
    """One block of a written file as (kind, words, rows): what `block_of`
    wrote, with its markup taken out again."""
    if raw.startswith("| "):
        lines = [line for line in raw.split("\n") if not _RULE_ROW.match(line)]
        rows = tuple(tuple(unescape(c.strip()) for c in _CELL_EDGE.split(line)[1:-1]) for line in lines)
        return ("table", "", rows)
    kind = "text"
    for name, prefix in _PREFIX.items():
        if raw.startswith(prefix):
            kind, raw = name, raw[len(prefix) :]
            break
    else:
        if len(raw) > 1 and raw.startswith("*") and raw.endswith("*") and not raw.endswith("\\*"):
            kind, raw = "caption", raw[1:-1]
    return (kind, unescape(_POINTER.sub("", raw)), ())


def notes(path: Path) -> dict[int, str]:
    """The footnotes of a written file: number -> words."""
    out: dict[int, str] = {}
    for raw in path.read_text(encoding="utf-8").split("\n\n"):
        raw = raw.strip("\n")
        match = _NOTE_BLOCK.match(raw)
        if match:
            out[int(match.group(1))] = unescape(raw[match.end() :])
    return out


def plain(blocks: Sequence[Block]) -> str:
    """The words of the blocks read back, a block to a line, a table's cells
    one after another, without the footnotes' marks: what the searches of
    the written file run on."""
    return "\n".join(without_notes(" ".join(c for row in rows for c in row) if kind == "table" else text) for kind, text, rows in blocks)


@dataclass(frozen=True)
class ReadBack:
    """The written file's blocks against the nodes."""

    nodes: int
    blocks: int
    same: int  # blocks that are the node at their place: its kind, its words, its cells
    first_wrong: str | None = None  # the block id of the first node that is not


def read_back(comp: srd.Composition, blocks: Sequence[Block]) -> ReadBack:
    """Each node against the block at its place in the written file. A table
    row is compared padded to the table's width, as it was written."""
    same = 0
    first_wrong = None
    for node, block in zip(comp.nodes, blocks):
        if node.kind == "table":
            width = max(len(r) for r in node.rows)
            want: Block = ("table", "", tuple((*r, *("",) * (width - len(r))) for r in node.rows))
        else:
            want = (node.kind, node.text, ())
        if want == block:
            same += 1
        elif first_wrong is None:
            first_wrong = node.block_id
    if first_wrong is None and len(blocks) != len(comp.nodes):
        first_wrong = comp.nodes[len(blocks)].block_id if len(blocks) < len(comp.nodes) else "after the last node"
    return ReadBack(len(comp.nodes), len(blocks), same, first_wrong)


def render(back: ReadBack) -> str:
    return (
        f"read back   {back.same} of {back.nodes} node(s) are the block at their place in the written file, words and cells; "
        f"{back.blocks} block(s) in the file"
        + (f"; first that is not: {back.first_wrong}" if back.first_wrong else "")
        + "\nnot done    a table's first row is drawn as its header row, since Markdown has no table without one: which row is a header is not known"
    )
