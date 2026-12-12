"""The extraction beside the OCR reading of the same pages (D113).

Every OCR line is placed in the block whose boxes cover at least half of it
(the audit's coverage rule), and the two readings of that block are compared.
Nothing here decides which reading is right, and nothing is corrected: a
finding names a place where they disagree, for the step that looks at the page.

What is compared is letters and digits only, without spaces. The engine drops
and adds spaces and punctuation on a clean page, and the extraction repeats the
words of a cell that spans columns and cuts "9th" in two; a comparison of words
lists all of those and they are not defects. So an OCR line agrees when its
letters stand in the block's letters, in one run.

Six classes are listed, each a place where one reading has something the other
cannot have:

- `no_text`: a table the extraction holds no text for, where OCR reads some.
- `loose`: such a table most of whose lines stand in other blocks inside it: no
  word is missing, and the rows and columns are.
- `lettering`: lines inside a picture that no other block holds.
- `undecodable`: a block whose text holds characters that are not text and that
  the profile names no symbol for, where OCR reads the ink.
  When every line agrees, what was lost is a symbol or a row of dots and no
  letter, and the finding says so.
- `outside`: lines inside no block's box. The page's own printed number is not one.
- `unseen`: a block with text in whose boxes OCR reads nothing. One where it
  reads only what it is unsure of is counted apart.

The engine can read one line straight across columns, or across a label and its
value. Such a line lies in several blocks and in none by half, or only in the
empty table or the picture behind them. So a line its own block does not hold
is compared with the blocks in its row, in order, and agrees when it is made of
a piece of each in turn.

Any other line that does not agree is counted on its block and not listed: on
a clean page OCR misreads a few words itself, and a list of those would bury
the six. A block most of whose lines disagree is listed as `differs`.

The comparison cannot see a wrong structure whose words are right: two tables
joined, a title classed as a page header.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from . import audit, gates, textnorm
from .calibration import Calibration
from .models import Block
from .ocr import Line, Reading

NO_TEXT = "no_text"
LOOSE = "loose"
LETTERING = "lettering"
UNDECODABLE = "undecodable"
OUTSIDE = "outside"
UNSEEN = "unseen"
DIFFERS = "differs"
CLASSES = (NO_TEXT, LOOSE, UNDECODABLE, DIFFERS, OUTSIDE, UNSEEN, LETTERING)

SCORE_MIN = 0.8
"""A line the engine scores lower is counted and compared with nothing: art read as letters."""

LETTERS_MIN = 2
"""Letters and digits a line needs to be compared: one alone stands in any block."""

DIFFERS_LINES = 3
DIFFERS_SHARE = 0.5
"""A block is listed as `differs` when it has this many compared lines and more than this share disagree."""


@dataclass(frozen=True)
class Finding:
    """One place where the two readings disagree."""

    kind: str
    page: int
    block_id: str | None  # None for `outside`
    box: audit.Box  # around the OCR lines, or the block's own box for `unseen`
    lines: int  # OCR lines there
    letters: int  # letters and digits OCR reads there
    snippet: str = ""  # at most 40 characters of what OCR reads
    agreed: int = 0  # of the lines, those whose letters the block holds: all of them, and an `undecodable` block has lost no letter


@dataclass(frozen=True)
class Placed:
    """The OCR lines of one block, page by page in the order its spans list them."""

    lines: tuple[tuple[int, Line], ...]
    compared: int
    agreed: int


@dataclass
class Comparison:
    """The two readings of a book, compared."""

    pages: tuple[int, ...]  # pages with an OCR reading of the extraction's own page size
    unread: tuple[int, ...]  # pages of the extraction with none
    other_size: tuple[int, ...]  # pages read at another size: compared with nothing
    findings: tuple[Finding, ...]
    blocks: Mapping[str, Placed]
    across: tuple[int, int] = (0, 0)  # lines read across several blocks: (agreed, compared)
    weak: int = 0  # lines under SCORE_MIN
    unsure: int = 0  # blocks with text where OCR reads only such lines: compared with nothing
    furniture: int = 0  # lines in, or standing where, furniture stands: compared with nothing
    by_kind: Mapping[str, int] = field(default_factory=dict)

    @property
    def compared(self) -> int:
        return sum(p.compared for p in self.blocks.values()) + self.across[1]

    @property
    def agreed(self) -> int:
        return sum(p.agreed for p in self.blocks.values()) + self.across[0]


def letters(text: str) -> str:
    """The letters and digits of a text, folded, with nothing between them."""
    folded = unicodedata.normalize("NFKD", textnorm.fold(text))
    return "".join(ch for ch in folded if ch.isalnum())


def _in_turn(line: str, texts: Sequence[str]) -> list[int] | None:
    """Which of `texts` the line is made of, when it is a piece of each in turn
    with some left out; None when it is not.
    Taking the longest piece each time misses nothing: any end of a piece of
    the next text is a piece of it too."""
    used = []
    for i, text in enumerate(texts):
        low, high = 0, len(line)  # a shorter start of a piece is a piece, so the longest is found by halving
        while low < high:
            mid = (low + high + 1) // 2
            low, high = (mid, high) if line[:mid] in text else (low, mid - 1)
        if low:
            used.append(i)
        line = line[low:]
    return None if line else used


def _beside(line: audit.Box, box: audit.Box) -> bool:
    """Whether a block's box stands in the line's own row (its column, for a
    line printed up the page), and is not one the line only brushes."""
    if not audit.intersect(line, box):
        return False
    i = 0 if _upright(line) else 1
    shared = min(line[i + 2], box[i + 2]) - max(line[i], box[i])
    return shared * 2 >= min(line[i + 2] - line[i], box[i + 2] - box[i])


def _upright(line: audit.Box) -> bool:
    return line[3] - line[1] > 1.5 * (line[2] - line[0])


def _spelled(line: Line, parts: Sequence[tuple[str, str, audit.Box]]) -> list[str]:
    """The ids of the blocks in the line's own row, out of (id, letters, box),
    that spell it out in turn; none when they do not. A line printed up or down
    the page is tried from both ends."""
    i = 1 if _upright(line.box) else 0
    row = sorted((x for x in parts if _beside(line.box, x[2])), key=lambda x: x[2][i])
    for order in (row, row[::-1]) if i else (row,):
        used = _in_turn(letters(line.text), [text for _, text, _ in order])
        if used:
            return list(dict.fromkeys(order[k][0] for k in used))
    return []


def _boxes(block: Block, page: int) -> list[audit.Box]:
    return [(s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom) for s in block.spans if s.page == page]


def _unnamed(cal: Calibration, block: Block) -> bool:
    """Whether the block holds an unreadable run the profile names no symbol for."""
    runs, _ = gates.unreadable_listed(cal, block)
    return any(ch not in cal.glyphs for start, length in runs for ch in block.text[start : start + length])


def _around(lines: Sequence[Line]) -> audit.Box:
    return (
        min(x.box[0] for x in lines),
        min(x.box[1] for x in lines),
        max(x.box[2] for x in lines),
        max(x.box[3] for x in lines),
    )


def _finding(kind: str, page: int, block_id: str | None, lines: Sequence[Line], mine: str = "") -> Finding:
    text = " ".join(x.text for x in lines)
    agreed = sum(1 for x in lines if letters(x.text) in mine)
    return Finding(kind, page, block_id, _around(lines), len(lines), len(letters(text)), textnorm.snippet(text), agreed)


def compare(cal: Calibration, reading: Reading) -> Comparison:
    """Place every OCR line in a block and name where the readings disagree."""
    sizes = cal.book.page_sizes
    tolerance = audit.SIZE_TOLERANCE
    other = tuple(
        p for p in sorted(reading.lines) if p in sizes and any(abs(a - b) > tolerance for a, b in zip(sizes[p], reading.sizes[p]))
    )
    pages = tuple(p for p in sorted(reading.lines) if p in sizes and p not in other)
    unread = tuple(p for p in sorted(sizes) if p not in reading.lines)

    masked = {b.id for b in cal.book.blocks if cal.kind(b) in ("furniture", "skip") and b.label != "picture"}
    zone = [box for b in cal.book.blocks if b.id in masked for p in {s.page for s in b.spans} for box in _boxes(b, p)]
    classes = frozenset(audit.furniture_class(b.text) for b in cal.book.blocks if b.id in masked)
    on: dict[int, list[tuple[Block, list[audit.Box]]]] = {}
    for block in cal.book.blocks:
        for page in sorted({s.page for s in block.spans}):
            on.setdefault(page, []).append((block, _boxes(block, page)))

    held: dict[str, list[tuple[int, Line]]] = {}
    findings: list[Finding] = []
    weak = furniture = across = across_agreed = 0
    own = {b.id: letters(textnorm.readable(cal.spelled(b.text))) for b in cal.book.blocks if b.id not in masked}
    texts = {
        page: [(b.id, own[b.id], box) for b, boxes in blocks if b.label != "picture" and own.get(b.id) for box in boxes]
        for page, blocks in on.items()
    }
    crossed: set[str] = set()  # blocks a line read across them was found in
    hollow = {b.id for b in cal.book.blocks if b.label != "picture" and not own.get(b.id, "x") and not textnorm.unreadable_runs(b.text)}
    elsewhere: Counter[str] = Counter()  # by such a block: lines inside it that another block holds
    dim: set[str] = set()  # blocks a line under SCORE_MIN stands on
    unsure = 0
    for page in pages:
        outside: list[Line] = []
        for line in reading.lines[page]:
            if line.score < SCORE_MIN:
                weak += 1
                dim.update(i for i, _, box in texts.get(page, ()) if _beside(line.box, box))
                continue
            if len(letters(line.text)) < LETTERS_MIN:
                continue
            here = [(b, boxes) for b, boxes in on.get(page, ()) if audit.is_covered(line.box, boxes)]
            if any(b.id in masked for b, _ in here):
                furniture += 1
                continue
            # Text printed on a picture is the text block's; of two such blocks, the smaller is the nearer.
            block = min(here, key=lambda x: (x[0].label == "picture", sum(map(audit.box_area, x[1])), x[0].order))[0] if here else None
            if block is not None and letters(line.text) in own[block.id]:
                elsewhere.update(b.id for b, _ in here if b.id in hollow)
            else:
                spelled = _spelled(line, texts.get(page, ()))
                if spelled or block is not None and block.id not in hollow:
                    elsewhere.update(b.id for b, _ in here if b.id in hollow)
                if len(spelled) == 1:
                    held.setdefault(spelled[0], []).append((page, line))
                    continue
                if spelled:
                    across += 1
                    across_agreed += 1
                    crossed.update(spelled)
                    continue
            if block is None:
                parts = [(b, boxes) for b, boxes in on.get(page, ()) if b.id not in masked and any(audit.intersect(line.box, x) for x in boxes)]
                if len(parts) > 1 and audit.is_covered(line.box, [x for _, boxes in parts for x in boxes]):
                    across += 1
                    crossed.update(b.id for b, _ in parts)
                elif letters(line.text) == str(cal.folio(page)) or audit.is_covered(line.box, zone) or audit._matches_furniture(line.text, classes):
                    furniture += 1
                else:
                    outside.append(line)
                continue
            held.setdefault(block.id, []).append((page, line))
        if outside:
            findings.append(_finding(OUTSIDE, page, None, outside))

    placed: dict[str, Placed] = {}
    read = set(pages)
    for block in cal.book.blocks:
        if block.id in masked:
            continue
        rows = held.get(block.id, [])
        mine = own[block.id]
        if block.label == "picture":
            for page in sorted({p for p, _ in rows}):
                findings.append(_finding(LETTERING, page, block.id, [x for p, x in rows if p == page]))
            continue
        if elsewhere[block.id] > len(rows):
            box = _boxes(block, block.page)[0]
            findings.append(Finding(LOOSE, block.page, block.id, box, elsewhere[block.id] + len(rows), 0, agreed=elsewhere[block.id]))
            if rows:
                placed[block.id] = Placed(tuple(rows), len(rows), 0)
            continue
        if not rows:
            # A part on a page with no reading could hold the lines.
            if len(mine) >= LETTERS_MIN and block.id not in crossed and all(s.page in read for s in block.spans):
                if block.id in dim:
                    unsure += 1
                    continue
                box = _boxes(block, block.page)[0]
                findings.append(Finding(UNSEEN, block.page, block.id, box, 0, 0))
            continue
        agreed = sum(1 for _, x in rows if letters(x.text) in mine)
        placed[block.id] = Placed(tuple(rows), len(rows), agreed)
        kind = (
            NO_TEXT
            if block.id in hollow
            else UNDECODABLE
            if _unnamed(cal, block)
            else DIFFERS
            if len(rows) >= DIFFERS_LINES and len(rows) - agreed > DIFFERS_SHARE * len(rows)
            else None
        )
        if kind is not None:
            for page in sorted({p for p, _ in rows}):
                findings.append(_finding(kind, page, block.id, [x for p, x in rows if p == page], mine))

    findings.sort(key=lambda f: (f.page, CLASSES.index(f.kind), f.box[1], f.box[0]))
    return Comparison(
        pages=pages,
        unread=unread,
        other_size=other,
        findings=tuple(findings),
        blocks=placed,
        across=(across_agreed, across),
        weak=weak,
        unsure=unsure,
        furniture=furniture,
        by_kind=Counter(f.kind for f in findings),
    )


def render(found: Comparison, limit: int = 40) -> str:
    """The comparison as console lines: ids, counts, boxes, and snippets of at most 40 characters."""
    out = [
        f"readings    {len(found.pages)} page(s) compared, {len(found.unread)} with no OCR reading, "
        f"{len(found.other_size)} read at another size and not compared",
        f"lines       {found.agreed} of {found.compared} OCR line(s) stand in their block's text ({found.across[1]} read across columns); "
        f"{found.furniture} in furniture and {found.weak} under a score of {SCORE_MIN} compared with nothing",
        "disagree    " + (", ".join(f"{found.by_kind[k]} {k}" for k in CLASSES if found.by_kind.get(k)) or "nowhere"),
        f"undecodable {sum(f.kind == UNDECODABLE and f.agreed == f.lines for f in found.findings)} of them in blocks that lost no letter; "
        f"{found.unsure} block(s) where OCR was sure of nothing",
    ]
    for f in found.findings[:limit]:
        where = f.block_id or "no block"
        box = ", ".join(f"{v:.0f}" for v in f.box)
        out.append(f"  p{f.page} {f.kind} {where} [{box}] {f.lines} line(s), {f.letters} letter(s) {f.snippet!r}")
    if len(found.findings) > limit:
        out.append(f"  and {len(found.findings) - limit} more, in readings.json")
    return "\n".join(out)


def record(cal: Calibration, reading: Reading, found: Comparison) -> dict:
    """What is stored: the two readings it was made from, the findings, and
    every block whose lines do not all agree. The lines stay in the OCR files."""
    return {
        "version": 1,
        "extraction": cal.book.extraction_id,
        "ocr": dict(reading.made_from),
        "pages": len(found.pages),
        "unread": list(found.unread),
        "other_size": list(found.other_size),
        "lines": {"compared": found.compared, "agreed": found.agreed, "across": list(found.across), "furniture": found.furniture, "weak": found.weak},
        "unsure": found.unsure,
        "by_kind": {k: found.by_kind[k] for k in CLASSES if found.by_kind.get(k)},
        "findings": [
            {"kind": f.kind, "page": f.page, "id": f.block_id, "box": [round(v, 1) for v in f.box], "lines": f.lines,
             "agreed": f.agreed, "letters": f.letters, "snippet": f.snippet}
            for f in found.findings
        ],
        "blocks": {i: [p.agreed, p.compared] for i, p in found.blocks.items() if p.agreed < p.compared},
    }
