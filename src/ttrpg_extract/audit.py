"""The visual audit: every block drawn on its page, and what no block covers.

The residue gate accounts for every *extracted* block. Nothing in the build
looks at content the page prints and Docling never turned into a block. This
module closes that gap for a human reader: one HTML file per page with the
page image, one rectangle per block coloured by what the build did with it,
and, when the source PDF is given, a second set of rectangles for text and
images the PDF holds and no block covers.

What is checked, and by which rule (all sizes in points):

- TEXT GAP. Every word of the PDF's own text layer (pypdfium2; a word is a
  run of characters between whitespace, boxed by its glyphs' tight boxes) is
  compared with the union of every block box on the page. A word is a gap
  when less than `COVER_MIN` (half) of its box area lies inside that union.
  Uncovered words on one line are merged into one box, and stacked lines
  into one box, so a missed paragraph reads as one rectangle.
- IMAGE GAP. Every image object on the page, at any depth of form nesting,
  is placed through its matrix and the matrices of its enclosing forms,
  clipped to the page, and compared with the union of the page's `picture`
  block boxes by the same half-area rule. An image under `IMAGE_MIN_SIDE`
  (4 pt) on either side is ignored and counted. An uncovered image whose
  stream bytes occur on two or more pages of the extraction is page
  decoration (a background, a header band): it is drawn and counted as a
  repeated image, listed once in the index, and is not an image gap.

What is not checked: vector artwork (path objects), text drawn as outlines,
a page whose rotation, origin, or size differs from the extraction's (it is
drawn without its image and reported as not checked), and everything when no
PDF is given.
The report says which of these applied; a page that was not checked never
reads as a page without gaps.

Three layers are drawn over the blocks, each from a source that can be
checked and none of them estimated:

- TITLE. What names a block: a heading's own box; a table's header cells;
  for a block that opens an entry or begins with a run-in label, the words
  of the PDF text layer that print the entry's term or the label. A title
  that is not found is counted and nothing is drawn for it. An opening the
  layout shows (`openings.py`) that no entry holds is drawn in its own
  colour: a place where something starts and nothing claimed it.
- BOLD KEYWORD. A run of words the PDF sets in a bold font inside a block
  whose text is mostly not bold: a keyword the page itself stresses. Bold
  is read from the font of each character (its weight, its name, or the
  font's force-bold flag). A block set in bold throughout has none, and a
  title already marked is not marked twice.
- TABLE GRID. The lines between a table's rows and columns, from the cell
  boxes of the saved Docling document. Without that document, or when its
  table does not lie where the block does, no grid is drawn and the page
  says so. A list of labelled values (`tables.labelled_values`) is drawn
  with one column line, where the PDF text layer shows its values begin:
  the bullet column the layout model drew is decoration.
- TAGS. What the build decided about each block (the entry and its term,
  the block's place in it, attachments, uses, the layout cue), as hover
  text, as a column of the block table, and as a short label on the page.
  Each use an instance cites is underlined where the PDF prints its quote.

Furniture and recorded skips are masked: painted over in the page image
and never printed in a page file, since the furniture of a purchased PDF
includes the buyer's watermark. Each distinct furniture text is listed once,
at the head of `index.html`. A text gap that matches a furniture text or
sits where furniture sits on another page is masked the same way.

Only this module's two PDF helpers import pypdfium2 and Pillow, lazily; the
geometry is plain tuples and runs without either.
"""

from __future__ import annotations

import hashlib
import html
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Container, Iterable, Mapping, Sequence

from . import gates, modelparts, openings, paths, ruleparts, tables, textnorm
from .calibration import CAPTURABLE, Calibration
from .models import Block, Entry, Instance, ModelPart, RulePart

if TYPE_CHECKING:  # the build result is read by attribute, never constructed here
    from PIL.Image import Image

    from .pipeline import BuildResult

# -- rules, stated once ---------------------------------------------------------------

COVER_MIN = 0.5  # share of a word's or image's area that must lie inside the covering boxes
IMAGE_MIN_SIDE = 4.0  # points; a smaller image is a rule or an ornament, counted and not reported
MASK_PAD = 1.5  # points added round a masked box, so ascenders and descenders are hidden too
SIZE_TOLERANCE = 0.5  # points by which the PDF page may differ from the extraction's page size
WORD_GAP = 1.0  # line heights: uncovered words closer than this on one line are one gap
LINE_GAP = 1.0  # line heights: uncovered lines closer than this, one above the other, are one gap
MIN_LINE = 6.0  # points: the least line height those two distances are measured in
TILE_TOLERANCE = 1.0  # points: image tiles that meet or overlap within this are one box
REPEAT_PAGES = 2  # an uncovered image on this many extracted pages is decoration
FURNITURE_PART_MIN = 8  # folded characters a gap must share with a furniture text to be withheld
SNIPPET_MAX = textnorm.SNIPPET_MAX

GAP_RULE = (
    f"text: a text-layer word is a gap when under {COVER_MIN:.0%} of its box lies inside the union of the page's "
    f"block boxes; image: an image object at least {IMAGE_MIN_SIDE:g} pt on both sides is a gap when under "
    f"{COVER_MIN:.0%} of its box (clipped to the page) lies inside the union of the page's picture-block boxes; "
    f"an uncovered image whose bytes occur on {REPEAT_PAGES} or more extracted pages is a repeated image, not a gap; "
    "vector artwork is not checked"
)

Box = tuple[float, float, float, float]  # x0, top, x1, bottom: top-origin points, as models.BBox
Matrix = tuple[float, float, float, float, float, float]  # a, b, c, d, e, f of a PDF transform
Word = tuple[Box, str]

# Block states, in the order they are decided; the first that fits wins.
MASKED = "masked"
PICTURE = "picture"
UNTAGGED = "untagged"
ENTRY = "entry"  # written 'entry:<kind>'
ATTACHMENT = "attachment"
INSTANCE_ONLY = "instance_only"
HEADING = "heading"
UNCLAIMED = "unclaimed"

ENTRY_KINDS = ("mechanic", "table", "stat_block", "sidebar")
STATES: tuple[str, ...] = (
    MASKED,
    PICTURE,
    UNTAGGED,
    *(f"{ENTRY}:{kind}" for kind in ENTRY_KINDS),
    ATTACHMENT,
    INSTANCE_ONLY,
    HEADING,
    UNCLAIMED,
)

STATE_LABEL: dict[str, str] = {
    MASKED: "MASKED: furniture or recorded skip (text hidden)",
    PICTURE: "picture, or lettering inside a picture",
    UNTAGGED: "page not tagged (no model was asked)",
    f"{ENTRY}:mechanic": "entry body: mechanic",
    f"{ENTRY}:table": "entry body: table",
    f"{ENTRY}:stat_block": "entry body: stat block",
    f"{ENTRY}:sidebar": "entry body: sidebar",
    ATTACHMENT: "attachment of an entry (example, note, caption)",
    INSTANCE_ONLY: "INSTANCE ONLY: cited by an instance, held by no entry",
    HEADING: "heading no entry holds",
    UNCLAIMED: "UNCLAIMED: capturable, tagged page, nothing claims it",
}
STATE_SHORT: dict[str, str] = {
    MASKED: "MASKED",
    PICTURE: "picture",
    UNTAGGED: "page not tagged",
    f"{ENTRY}:mechanic": "entry: mechanic",
    f"{ENTRY}:table": "entry: table",
    f"{ENTRY}:stat_block": "entry: stat block",
    f"{ENTRY}:sidebar": "entry: sidebar",
    ATTACHMENT: "attachment",
    INSTANCE_ONLY: "INSTANCE ONLY",
    HEADING: "heading, unheld",
    UNCLAIMED: "UNCLAIMED",
}
SOURCE = "source"  # written 'source:<kind>'
SOURCE_LABEL: dict[str, str] = {
    f"{SOURCE}:heading": "printed: heading",
    f"{SOURCE}:section_heading": "printed: section heading",
    f"{SOURCE}:text": "printed: text",
    f"{SOURCE}:list_item": "printed: list item",
    f"{SOURCE}:caption": "printed: caption",
    f"{SOURCE}:table": "printed: table, as a file",
    f"{SOURCE}:picture": "printed: picture, as a file, with its lettering",
    f"{SOURCE}:listed": "LISTED beside the file, not printed (contents, index, names)",
    f"{SOURCE}:missing": "MISSING: in no entry and not listed",
}
"""The states of a block in the audit a `source` run writes (D111): what the
source document did with it, whether or not an index was built."""
STATE_LABEL.update(SOURCE_LABEL)
STATE_SHORT.update({state: state.partition(":")[2].replace("_", " ") for state in SOURCE_LABEL})
MISSING = f"{SOURCE}:missing"
SOURCE_STATES = (MASKED, *SOURCE_LABEL)


def _order(states: Iterable[str]) -> tuple[str, ...]:
    """The states a legend or total names: a source run's, or the build's."""
    return SOURCE_STATES if any(x.startswith(f"{SOURCE}:") for x in states) else STATES


@dataclass(frozen=True)
class Placed:
    """Where the source document put one block (`sourcedoc.placed`)."""

    state: str
    owner: str = ""  # the entry that holds it, or why it is only listed
    tags: tuple[str, ...] = ()  # its entry's stored tags, and the rulings on the block
    label: str = ""  # drawn on the page


TEXT_GAP_LABEL = "TEXT GAP: words in the PDF that no block covers"
IMAGE_GAP_LABEL = "IMAGE GAP: an image in the PDF that no picture block covers"
REPEATED_LABEL = "repeated image, no picture block (page decoration)"
FLAG_LABEL = "FLAG: the block's text holds undecodable characters (a lone bullet at the start of a list item or table cell is not counted)"
TITLE_LABEL = "TITLE: a heading, a table's header cells, or the printed term or run-in label of a block"
MISSED_LABEL = "OPENING WITH NO ENTRY: the layout shows something starts here and no entry holds it"
GRID_LABEL = "table rows and columns, from the saved extraction's cells"
USE_LABEL = "use: the quote of an instance, where the PDF prints it"
BOLD_LABEL = "BOLD KEYWORD: words set in bold inside text that is not"
BOLD_WEIGHT = 600  # a font weight from which a character is bold
BOLD_SHARE = 0.5  # a block with this share of its lettered words in bold is set in bold: nothing stands out
FORCE_BOLD = 0x40000  # the PDF font descriptor flag
_BOLD_NAME = re.compile(r"bold|black|heavy", re.IGNORECASE)
PART_LABELS = {
    "effect": "EFFECT: a value with what it is of or applies to",
    "value": "VALUE: a number, dice, a target, an ordinal, with its unit, rate, or bound",
    "condition": "CONDITION: a when / if / unless / until clause",
    "limit": "LIMIT: a cannot / only / do not / up to clause",
    "aside": "ASIDE: words in parentheses",
    "term": "TERM: a name, a label, or a word the book has registered",
    "reference": "REFERENCE: a pointer to a page or chapter",
}
MODEL_LABELS = {
    "effect": "MODEL EFFECT: located by a model, quote found again",
    "value": "MODEL VALUE",
    "condition": "MODEL CONDITION",
    "limit": "MODEL LIMIT",
    "qualification": "MODEL QUALIFICATION: words that narrow a rule to some cases",
    "term": "MODEL TERM: a word the game gives a meaning of its own",
}
# Drawn in this order, so a value lies on its effect and an effect on its clause.
_PART_ORDER = ("aside", "limit", "condition", "effect", "term", "reference", "value")
UNIQUE_MIN_LETTERS = 8  # a span this long, printed once on the page, is placed where it is printed
ALIGN_DRIFT = 12  # letters a span may sit from its count when the page reads a superscript out of line
KEYWORDS_SHOWN = 8
GRID_TOLERANCE = 2.0  # points by which a saved table box may differ from its block's box
TAG_LABEL_MAX = 30  # characters of a tag label drawn on the page

_DIGITS = re.compile(r"\d+")


class AuditError(ValueError):
    """The audit was asked for something it must not or cannot write."""


# --------------------------------------------------------------------------------------
# Geometry: pure functions over plain tuples
# --------------------------------------------------------------------------------------


def top_origin(lbrt: Sequence[float], page_height: float) -> Box:
    """A pypdfium2 box (left, bottom, right, top; measured up from the page's
    bottom edge) as a top-origin `Box`. The only origin change in the audit:
    each vertical edge is mirrored through the page height, as extract.py
    does for Docling's boxes."""
    left, bottom, right, top = lbrt
    return (min(left, right), page_height - max(bottom, top), max(left, right), page_height - min(bottom, top))


def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersect(a: Box, b: Box) -> Box | None:
    """The overlap of two boxes, or None when they share no area."""
    x0, top, x1, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, top, x1, bottom) if x0 < x1 and top < bottom else None


def covered_fraction(box: Box, covers: Iterable[Box]) -> float:
    """The share of `box`'s area inside the union of `covers`, 0.0 to 1.0.

    The union is exact: overlapping covers are not counted twice. A box with
    no area (a glyph pdfium gave no extent) is covered when its centre lies
    in a cover."""
    covers = list(covers)
    total = box_area(box)
    if total <= 0.0:
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        return 1.0 if any(c[0] <= cx <= c[2] and c[1] <= cy <= c[3] for c in covers) else 0.0
    parts = [p for p in (intersect(box, c) for c in covers) if p is not None]
    if not parts:
        return 0.0
    if len(parts) == 1:
        return box_area(parts[0]) / total
    xs = sorted({v for p in parts for v in (p[0], p[2])})
    ys = sorted({v for p in parts for v in (p[1], p[3])})
    covered = 0.0
    for xa, xb in zip(xs, xs[1:]):
        mx = (xa + xb) / 2.0
        column = [p for p in parts if p[0] < mx < p[2]]
        for ya, yb in zip(ys, ys[1:]):
            my = (ya + yb) / 2.0
            if any(p[1] < my < p[3] for p in column):
                covered += (xb - xa) * (yb - ya)
    return min(1.0, covered / total)


def is_covered(box: Box, covers: Iterable[Box], threshold: float = COVER_MIN) -> bool:
    """The coverage rule: at least `threshold` of the box inside the covers."""
    return covered_fraction(box, covers) >= threshold


def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def uncovered_words(words: Sequence[Word], covers: Sequence[Box], threshold: float = COVER_MIN) -> list[Word]:
    """The words that fail the coverage rule, in the order given.
    Whitespace-only words are never gaps."""
    return [w for w in words if w[1].strip() and not is_covered(w[0], covers, threshold)]


@dataclass(frozen=True)
class GapRun:
    """Uncovered words merged into one rectangle."""

    box: Box
    words: int
    lines: int
    text: str


def _same_line(line: Box, word: Box) -> bool:
    """True when `word` continues `line`: they overlap vertically by half the
    lower of the two, and the space between them is under `WORD_GAP` line
    heights."""
    height = max(line[3] - line[1], word[3] - word[1], MIN_LINE)
    overlap = min(line[3], word[3]) - max(line[1], word[1])
    lower = min(line[3] - line[1], word[3] - word[1])
    if overlap < 0.5 * lower or overlap < 0.0:
        return False
    return max(line[0], word[0]) - min(line[2], word[2]) <= WORD_GAP * height


def _stacks(upper: Box, line: Box) -> bool:
    """True when `line` sits directly under `upper`: they share half the
    narrower one's width and are under `LINE_GAP` line heights apart."""
    height = max(line[3] - line[1], MIN_LINE)
    shared = min(upper[2], line[2]) - max(upper[0], line[0])
    narrower = min(upper[2] - upper[0], line[2] - line[0])
    return shared >= 0.5 * narrower and shared > 0.0 and line[1] - upper[3] <= LINE_GAP * height


def merge_words(words: Sequence[Word]) -> tuple[GapRun, ...]:
    """Merge words into lines and stacked lines into runs, so a paragraph is
    one box. Words that are a column gutter apart are never joined. Runs come
    back top to bottom, then left to right."""
    lines: list[tuple[Box, list[Word]]] = []
    for word in words:
        for i in range(len(lines) - 1, -1, -1):
            if _same_line(lines[i][0], word[0]):
                lines[i] = (_union(lines[i][0], word[0]), [*lines[i][1], word])
                break
        else:
            lines.append((word[0], [word]))
    lines.sort(key=lambda ln: (ln[0][1], ln[0][0]))

    runs: list[tuple[Box, Box, list[list[Word]]]] = []  # whole box, last line's box, lines
    for box, members in lines:
        for i in range(len(runs) - 1, -1, -1):
            if _stacks(runs[i][1], box):
                runs[i] = (_union(runs[i][0], box), box, [*runs[i][2], members])
                break
        else:
            runs.append((box, box, [members]))
    out = [
        GapRun(
            box=whole,
            words=sum(len(ln) for ln in held),
            lines=len(held),
            text=" ".join(w[1] for ln in held for w in sorted(ln, key=lambda w: w[0][0])),
        )
        for whole, _, held in runs
    ]
    return tuple(sorted(out, key=lambda r: (r.box[1], r.box[0])))


def merge_tiles(boxes: Sequence[Box], tolerance: float = TILE_TOLERANCE) -> tuple[tuple[Box, int], ...]:
    """Image tiles laid edge to edge in one row or one column, as one box and
    a count. A header band cut into a dozen strips is one finding."""
    groups: list[tuple[Box, int]] = []

    def meets(gap: float, extent: float) -> bool:
        # Edge to edge, or overlapping by a sliver: never one box inside another.
        return -0.25 * extent <= gap <= tolerance

    for box in sorted(boxes, key=lambda b: (round(b[1]), b[0])):
        for i, (g, n) in enumerate(groups):
            row = (
                abs(g[1] - box[1]) <= tolerance
                and abs(g[3] - box[3]) <= tolerance
                and meets(box[0] - g[2], box[2] - box[0])
            )
            col = (
                abs(g[0] - box[0]) <= tolerance
                and abs(g[2] - box[2]) <= tolerance
                and meets(box[1] - g[3], box[3] - box[1])
            )
            if row or col:
                groups[i] = (_union(g, box), n + 1)
                break
        else:
            groups.append((box, 1))
    return tuple(groups)


def place_image(matrices: Sequence[Matrix]) -> tuple[tuple[float, float, float, float], float, float]:
    """Where an image lands on the page. `matrices` is the image's own matrix
    followed by the matrix of each form that encloses it, innermost first; an
    image fills the unit square of its own space. Returns the bounds as
    (left, bottom, right, top) in bottom-origin page points, and the lengths
    in points of the image's width and height axes, which stay right when
    the image is rotated and a bounding box does not."""
    points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    for a, b, c, d, e, f in matrices:
        points = [(a * x + c * y + e, b * x + d * y + f) for x, y in points]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys)), math.dist(points[0], points[1]), math.dist(points[0], points[2])


def dpi(pixels: int, points: float) -> float | None:
    """Effective resolution: pixels over inches on the page. None when the
    image has no extent."""
    return pixels / (points / 72.0) if points > 0.0 else None


# --------------------------------------------------------------------------------------
# Blocks: state and metadata
# --------------------------------------------------------------------------------------


def undecodable(text: str) -> int:
    """How many characters of `text` are not text (`textnorm.is_unreadable`),
    counted on the raw text, before any cleaning. The glyphs gate reads the
    same definition, so the two cannot disagree about a character."""
    return sum(length for _, length in textnorm.unreadable_runs(text))


def _letters(text: str) -> str:
    """The letters and digits of `text`, folded: what a printed title and a
    term share whatever the spacing, case, and punctuation between them."""
    return "".join(ch for ch in textnorm.fold(text) if ch.isalnum())


def reading_lines(words: Sequence[Word]) -> list[list[Word]]:
    """Words as lines, top to bottom, each line left to right. A word joins a
    line when the two overlap by at least half the height of the shorter, so
    a superscript or a bullet stays on the line it is printed on."""
    lines: list[tuple[list[float], list[Word]]] = []
    for word in sorted(words, key=lambda w: (w[0][1], w[0][0])):
        top, bottom = word[0][1], word[0][3]
        for span, members in lines:
            shared = min(bottom, span[1]) - max(top, span[0])
            if shared > 0 and shared >= 0.5 * min(bottom - top, span[1] - span[0]):
                members.append(word)
                span[0], span[1] = min(span[0], top), max(span[1], bottom)
                break
        else:
            lines.append(([top, bottom], [word]))
    lines.sort(key=lambda line: line[0][0])
    return [sorted(members, key=lambda w: w[0][0]) for _, members in lines]


def locate(lines: Sequence[Sequence[Word]], needle: str, *, opening: bool) -> tuple[Box, ...]:
    """Where `needle` is printed among `lines`: one box per line it runs over,
    or () when it is not there. Letters and digits are compared and nothing
    else. With `opening` the needle must be the first letters printed (a
    bullet before it has none); otherwise its first occurrence is taken.
    Nothing is estimated: a needle that is not found has no box."""
    target = _letters(needle)
    if not target:
        return ()
    flat = [(n, word, _letters(word[1])) for n, line in enumerate(lines) for word in line]
    joined = "".join(key for _, _, key in flat)
    start = (0 if joined.startswith(target) else -1) if opening else joined.find(target)
    if start < 0:
        return ()
    end, at = start + len(target), 0
    per_line: dict[int, Box] = {}
    for n, word, key in flat:
        if key and at < end and at + len(key) > start:
            per_line[n] = _union(per_line[n], word[0]) if n in per_line else word[0]
        at += len(key)
    return tuple(per_line[n] for n in sorted(per_line))


def locate_spans(
    lines: Sequence[Sequence[Word]], text: str, spans: Sequence[tuple[int, int]]
) -> list[tuple[Box, ...]]:
    """Where character spans of `text` are printed among `lines`: for each
    span one box per line it runs over, or () when it is not placed.

    Letters and digits are compared and nothing else, so a span is placed by
    counting. The words in `lines` are a stretch of `text` (all of it, or the
    part on this page), and the span's letters must be printed at the same
    count from where that stretch begins. A span that runs past the stretch
    (the block goes on to another page) is placed as far as it is printed
    here.

    Two cases where the words do not line up with the text are still placed,
    because the letters are there to be read: when the page holds exactly the
    text's letters in a slightly different order (a superscript read out of
    its line), the occurrence within `ALIGN_DRIFT` letters of the count is
    taken; and when nothing lines up, a span of `UNIQUE_MIN_LETTERS` letters
    or more that is printed exactly once. Nothing else is placed, and nothing
    is estimated."""
    flat = [(n, word, _letters(word[1])) for n, line in enumerate(lines) for word in line]
    joined = "".join(key for _, _, key in flat)
    whole = _letters(text)
    shift = whole.find(joined) if joined else -1
    loose = shift < 0 and bool(joined)
    drift = ALIGN_DRIFT if loose and len(joined) == len(whole) else 0
    out: list[tuple[Box, ...]] = []
    for begin, finish in spans:
        target = _letters(text[begin:finish])
        at = stop = -1
        if target and shift >= 0:
            lead = len(_letters(text[:begin])) - shift
            first, last = max(lead, 0), min(lead + len(target), len(joined))
            if first < last and joined[first:last] == target[first - lead : last - lead]:
                at, stop = first, last
        if at < 0 and target and drift:
            lead = len(_letters(text[:begin]))
            near = [m.start() for m in re.finditer(f"(?={re.escape(target)})", joined) if abs(m.start() - lead) <= drift]
            if near:
                at = min(near, key=lambda found: abs(found - lead))
                stop = at + len(target)
        if at < 0 and loose and len(target) >= UNIQUE_MIN_LETTERS and joined.count(target) == 1:
            at = joined.find(target)
            stop = at + len(target)
        if at < 0:
            out.append(())
            continue
        count = 0
        per_line: dict[int, Box] = {}
        for n, word, key in flat:
            if key and count < stop and count + len(key) > at:
                per_line[n] = _union(per_line[n], word[0]) if n in per_line else word[0]
            count += len(key)
        out.append(tuple(per_line[n] for n in sorted(per_line)))
    return out


def part_title(text: str, part: RulePart) -> str:
    """One rule part as a hover title: its role, its printed words, and its
    parse. Every piece is cut to 40 characters."""
    lines = [f"{part.role.upper()} {textnorm.snippet(text[part.start : part.end])}"]
    lines.extend(f"{name}: {textnorm.snippet(words)}" for name, words in part.detail)
    return "\n".join(lines)


def _has_parts(block: Block, kind: str) -> bool:
    """Rule parts are read in running text: not in a table's cells, where a
    signed number is a column entry, and not in a heading."""
    return block.label != "table" and kind not in ("heading", "section_heading")


@dataclass(frozen=True)
class TableGrid:
    """One table's cells on one page, as the saved extraction holds them."""

    box: Box  # the table's own box on the page
    columns: tuple[float, ...]  # x of each line between two columns
    rows: tuple[float, ...]  # y of each line between two rows
    header_bottom: float | None  # y of the line under the header rows
    header_cells: tuple[Box, ...]
    cells: int


def _between(cells: Sequence[tuple[int, int, int, int, Box, bool]], count: int, lo: int, hi: int, near: int, far: int) -> dict[int, float]:
    """index -> the coordinate midway between the cells that end at that
    index and the cells that start at it. An index with cells on one side
    only has no line."""
    out: dict[int, float] = {}
    for i in range(1, count):
        ends = [c[4][far] for c in cells if c[hi] == i]
        starts = [c[4][near] for c in cells if c[lo] == i]
        if ends and starts:
            out[i] = (max(ends) + min(starts)) / 2
    return out


def table_grids(doc: Mapping, page_sizes: Mapping[int, tuple[float, float]]) -> dict[str, dict[int, TableGrid]]:
    """Cell geometry of every table in a saved Docling document: block id ->
    page -> grid. A table or a cell that cannot be read is left out; nothing
    is guessed in its place."""
    from .extract import ExtractionError, to_top_origin  # the one place boxes change origin

    def as_box(bbox: Mapping, height: float) -> Box:
        b = to_top_origin(bbox, height)
        return (b.x0, b.top, b.x1, b.bottom)

    out: dict[str, dict[int, TableGrid]] = {}
    for table in doc.get("tables") or ():
        try:
            ref = str(table["self_ref"])
            data = table["data"]
            provs = [
                (int(p["page_no"]), as_box(p["bbox"], page_sizes[int(p["page_no"])][1])) for p in table.get("prov") or ()
            ]
            on_page: dict[int, list[tuple[int, int, int, int, Box, bool]]] = {}
            for cell in data.get("table_cells") or ():
                if not cell.get("bbox"):
                    continue
                for page, table_box in provs:
                    try:
                        box = as_box(cell["bbox"], page_sizes[page][1])
                    except ExtractionError:
                        continue
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if (
                        table_box[0] - GRID_TOLERANCE <= cx <= table_box[2] + GRID_TOLERANCE
                        and table_box[1] - GRID_TOLERANCE <= cy <= table_box[3] + GRID_TOLERANCE
                    ):
                        on_page.setdefault(page, []).append(
                            (
                                int(cell["start_row_offset_idx"]),
                                int(cell["end_row_offset_idx"]),
                                int(cell["start_col_offset_idx"]),
                                int(cell["end_col_offset_idx"]),
                                box,
                                bool(cell.get("column_header")),
                            )
                        )
                        break
            n_rows, n_cols = int(data["num_rows"]), int(data["num_cols"])
        except (KeyError, TypeError, ValueError, ExtractionError):
            continue
        for page, table_box in provs:
            cells = on_page.get(page)
            if not cells:
                continue
            row_lines = _between(cells, n_rows, 0, 1, 1, 3)
            header_rows = {r for c in cells if c[5] for r in range(c[0], c[1])}
            out.setdefault(ref, {})[page] = TableGrid(
                box=table_box,
                columns=tuple(_between(cells, n_cols, 2, 3, 0, 2).values()),
                rows=tuple(row_lines.values()),
                header_bottom=row_lines.get(max(header_rows) + 1) if header_rows else None,
                header_cells=tuple(c[4] for c in cells if c[5]),
                cells=len(cells),
            )
    return out


def emphasis_runs(
    lines: Sequence[Sequence[Word]], bold: Iterable[Box], skip: Sequence[Box] = ()
) -> tuple[Box, ...]:
    """Runs of bold words inside text that is not bold, one box per run of
    neighbours on a line. `bold` holds the boxes of the bold words.

    Nothing is returned when `BOLD_SHARE` or more of the lettered words are
    bold: the block is set in bold and no word in it stands out. A word whose
    centre lies in a `skip` box (a title already marked) ends a run and is
    not part of one. A run needs a letter or a digit."""
    stressed = set(bold)
    lettered = [word for line in lines for word in line if _letters(word[1])]
    if not lettered or sum(1 for word in lettered if word[0] in stressed) >= BOLD_SHARE * len(lettered):
        return ()
    runs: list[Box] = []
    for line in lines:
        run: list[Word] = []
        for word in (*line, None):
            if word is not None and word[0] in stressed and not _inside(word, skip):
                run.append(word)
                continue
            if any(_letters(w[1]) for w in run):
                box = run[0][0]
                for w in run[1:]:
                    box = _union(box, w[0])
                runs.append(box)
            run = []
    return tuple(runs)


SPLIT_PAD = 1.5  # points left of the leftmost value at which the label | value line is drawn


def value_split(lines: Sequence[Sequence[Word]], rows: int) -> float | None:
    """x of the line between the labels and the values of a list of labelled
    values: just left of the leftmost value. A printed line counts when it
    holds a word that ends its label with a colon and a lettered word after
    it. There must be exactly `rows` such lines, or nothing is returned."""
    starts: list[float] = []
    for line in lines:
        at = next((i for i, word in enumerate(line) if word[1].rstrip().endswith(":")), None)
        if at is None:
            continue
        after = [word for word in line[at + 1 :] if _letters(word[1])]
        if not after:
            return None
        starts.append(after[0][0][0])
    return min(starts) - SPLIT_PAD if rows and len(starts) == rows else None


@dataclass(frozen=True)
class Claims:
    """Who claims each block: what the tags of the audit are read from."""

    body: Mapping[str, tuple[tuple[Entry, int], ...]]  # block id -> (entry, the block's place in its body)
    attached: Mapping[str, tuple[tuple[Entry, str], ...]]  # block id -> (entry, role)
    uses: Mapping[str, tuple[Instance, ...]]
    cues: Mapping[str, str]  # block id -> the layout cue on it
    missed: frozenset[str]  # cue blocks on tagged pages that no entry answers
    vocabulary: ruleparts.Vocabulary = ruleparts.EMPTY  # what the book's own text registers (`ruleparts.learn`)
    # What the model tier located and the code found again: block id -> (part, the models that located it).
    located: Mapping[str, tuple[tuple[ModelPart, str], ...]] = field(default_factory=dict)
    model_read: frozenset[str] = frozenset()  # ids of the blocks a model run read
    plain: ruleparts.Vocabulary = ruleparts.EMPTY  # the vocabulary without the model's terms


def claims(
    cal: Calibration,
    entries: Sequence[Entry],
    instances: Sequence[Instance],
    tagged_pages: Iterable[int],
    model_runs: Sequence[modelparts.Run] = (),
) -> Claims:
    """Gather, per block, the entries that hold it, the instances that cite
    it, and the cue the layout puts on it.

    A cue is answered when an entry holds the block, as body or attachment.
    A heading is also answered by an entry that holds the block right under
    it, since an entry may open under its heading without holding it.

    The vocabulary rule parts are read with is learned here, once, from every
    block of running text in the extraction (not only the pages drawn), with
    the headings and the terms of the entries as names the layout gives.

    `model_runs` are collected rule-parts batches. Their verified terms
    join the vocabulary, so the local reader marks every printing of them
    on every page. `plain` is the vocabulary without them: agreement of
    the two tiers is counted against what the local reader finds alone."""
    tagged = set(tagged_pages)
    body: dict[str, list[tuple[Entry, int]]] = {}
    attached: dict[str, list[tuple[Entry, str]]] = {}
    for entry in entries:
        for at, block_id in enumerate(entry.block_ids):
            body.setdefault(block_id, []).append((entry, at))
        for a in entry.attachments:
            attached.setdefault(a.block_id, []).append((entry, a.role))
    uses: dict[str, list[Instance]] = {}
    for instance in instances:
        uses.setdefault(instance.block_id, []).append(instance)
    found = openings.cues(cal)
    missed = {b for b, fate in openings.fates(cal, entries, tagged).items() if fate == "none"}
    # Headings are in the flow and outside capture, so the two are read from the flow: a loop over the capturable
    # blocks never meets a heading.
    running, heads = [], [entry.term for entry in entries]
    for block in cal.flow:
        kind = cal.kind(block)
        if kind in ("heading", "section_heading"):
            heads.append(textnorm.clean(block.text))
        elif kind in CAPTURABLE and block.label != "table":
            running.append(textnorm.clean(block.text))
    by_span: dict[tuple[str, int, int, str], list[str]] = {}
    for run in model_runs:
        for parts_page in run.pages:
            for part in parts_page.parts:
                if part.block_id in cal.by_id:
                    by_span.setdefault((part.block_id, part.start, part.end, part.role), []).append(run.model)
    located: dict[str, list[tuple[ModelPart, str]]] = {}
    terms: list[str] = []
    for (block_id, start, end, role), models in sorted(by_span.items()):
        part = ModelPart(block_id=block_id, role=role, start=start, end=end)
        located.setdefault(block_id, []).append((part, ", ".join(dict.fromkeys(models))))
        if role == "term":
            terms.append(textnorm.clean(cal.by_id[block_id].text)[start:end])
    plain = ruleparts.learn(running, names=heads)
    return Claims(
        located={k: tuple(v) for k, v in located.items()},
        model_read=frozenset().union(*(run.read for run in model_runs)) & frozenset(cal.by_id),
        plain=plain,
        body={k: tuple(v) for k, v in body.items()},
        attached={k: tuple(v) for k, v in attached.items()},
        uses={k: tuple(v) for k, v in uses.items()},
        cues=dict(found),
        missed=frozenset(missed),
        vocabulary=ruleparts.learn(running, names=heads, located=terms) if terms else plain,
    )


def block_tags(block: Block, who: Claims) -> tuple[str, ...]:
    """What the build decided about one block, one line per decision. Terms
    are cut to 40 characters."""
    out: list[str] = []
    for entry, at in who.body.get(block.id, ()):
        n = len(entry.block_ids)
        where = "opens here" if at == 0 else f"block {at + 1} of {n}"
        out.append(
            f'{entry.kind} "{textnorm.snippet(entry.term)}": {where}'
            + (f"; ends by {entry.stop}" if at == n - 1 else "")
        )
    for entry, role in who.attached.get(block.id, ()):
        out.append(f'{role} of "{textnorm.snippet(entry.term)}"')
    terms = list(dict.fromkeys(textnorm.snippet(i.term) for i in who.uses.get(block.id, ())))
    if terms:
        out.append("uses: " + "; ".join(terms[:6]) + (f"; +{len(terms) - 6} more" if len(terms) > 6 else ""))
    cue = who.cues.get(block.id)
    if cue:
        out.append(f"layout cue: {cue}" + (", NO ENTRY HOLDS IT" if block.id in who.missed else ""))
    if block.label == "table":
        pairs = tables.labelled_values(block)
        if pairs is not None:
            out.append(f"labelled values: {len(pairs)} row(s) of label | value, keyed by the entry's term; markers dropped")
        elif gates._one_cell_rows(block):
            out.append("one filled cell per row, not read as label and value")
    else:
        roles = Counter(part.role for part in ruleparts.find(textnorm.clean(block.text), who.vocabulary))
        if roles:
            out.append("rule parts: " + ", ".join(f"{roles[r]} {r}" for r in PART_LABELS if roles[r]))
    return tuple(out)


def tag_label(block: Block, who: Claims) -> str:
    """The one tag drawn on the page for a block, or '' when it has none."""
    held = who.body.get(block.id)
    if held:
        entry, at = held[0]
        return textnorm.snippet((f"{entry.kind}: " if at == 0 else "... ") + entry.term, TAG_LABEL_MAX)
    attached = who.attached.get(block.id)
    if attached:
        return textnorm.snippet(f"{attached[0][1]} of {attached[0][0].term}", TAG_LABEL_MAX)
    uses = who.uses.get(block.id)
    return f"{len(uses)} use(s), no entry" if uses else ""


def block_states(
    cal: Calibration,
    entries: Sequence[Entry],
    instances: Sequence[Instance],
    tagged_pages: Iterable[int],
) -> dict[str, str]:
    """One state per block id, by the first rule that fits:

    1. `masked`: furniture or a recorded skip.
    2. `picture`: a picture, or lettering printed inside one.
    3. `untagged`: the block's page was never sent to a model. It is not
       unclaimed: nobody was asked.
    4. `entry:<kind>`: an entry's body (the first entry that holds it).
    5. `attachment`: an entry's example, note, or caption.
    6. `instance_only`: an instance cites it and no entry holds it.
    7. `heading`: a heading in the flow that no entry holds.
    8. `unclaimed`: what is left, which is exactly the residue gate's finding:
       capturable, on a tagged page, in no entry and no instance.
    """
    tagged = set(tagged_pages)
    body: dict[str, str] = {}
    attached: set[str] = set()
    for entry in entries:
        for block_id in entry.block_ids:
            body.setdefault(block_id, entry.kind)
        attached.update(a.block_id for a in entry.attachments)
    cited = {i.block_id for i in instances}

    states: dict[str, str] = {}
    for block in cal.book.blocks:
        kind = cal.kind(block)
        if kind in ("furniture", "skip"):
            state = MASKED
        elif kind == "picture":
            state = PICTURE
        elif block.page not in tagged:
            state = UNTAGGED
        elif block.id in body:
            state = f"{ENTRY}:{body[block.id]}"
        elif block.id in attached:
            state = ATTACHMENT
        elif block.id in cited:
            state = INSTANCE_ONLY
        elif kind in ("heading", "section_heading"):
            state = HEADING
        else:
            state = UNCLAIMED
        states[block.id] = state
    return states


def furniture_class(text: str) -> str:
    """What makes two furniture blocks the same: their folded text with the
    digits removed, so a running head or a watermark is one class however
    many pages carry it, and every bare folio is one class."""
    return _DIGITS.sub("", textnorm.fold(text))


def _matches_furniture(text: str, classes: Iterable[str]) -> bool:
    """True when gap text is furniture Docling missed on this page: the same
    class, a piece of one at least `FURNITURE_PART_MIN` characters long, or
    text at least half made of one."""
    mine = furniture_class(text)
    if not any(ch.isalpha() for ch in mine):
        return False
    for known in classes:
        if not any(ch.isalpha() for ch in known):
            continue
        if mine == known:
            return True
        if len(mine) >= FURNITURE_PART_MIN and mine in known:
            return True
        if len(known) >= FURNITURE_PART_MIN and known in mine and 2 * len(known) >= len(mine):
            return True
    return False


# --------------------------------------------------------------------------------------
# The report: structural only
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gap:
    """Content the PDF holds and no block covers. `snippet` is at most 40
    characters and is empty for an image and for a withheld text gap."""

    kind: str  # 'text' or 'image'
    page: int
    box: Box
    count: int  # words in a text gap; image objects in an image gap
    lines: int = 0
    snippet: str = ""
    withheld: bool = False  # the text is furniture Docling missed here; it is masked, not shown
    note: str = ""  # image: pixel size, resolution, and any non-picture block it lies under


@dataclass(frozen=True)
class PageAudit:
    page: int
    file: str
    blocks: int
    states: Mapping[str, int]
    flagged: tuple[str, ...]  # ids of blocks whose text holds undecodable characters
    gaps_checked: bool
    unchecked_reason: str = ""
    text_words: int = 0  # words in the PDF text layer of this page
    text_gaps: tuple[Gap, ...] = ()
    image_objects: int = 0
    image_gaps: tuple[Gap, ...] = ()
    repeated_images: int = 0
    small_images: int = 0
    titles_wanted: int = 0  # blocks that open an entry or begin with a run-in label
    titles_found: int = 0  # of those, the ones whose term or label the PDF text layer prints
    uses_wanted: int = 0  # instances on this page
    uses_found: int = 0  # of those, the ones whose quote the PDF text layer prints
    missed_openings: tuple[str, ...] = ()  # ids of cue blocks no entry holds
    tables: int = 0
    tables_drawn: int = 0  # tables whose cells the saved extraction gave
    value_lists: int = 0  # tables read as labelled values
    value_splits: int = 0  # of those, the ones whose label | value line the PDF text layer placed
    bold_runs: int = 0  # runs of bold words inside text that is not bold
    parts_wanted: int = 0  # rule parts read from the text of the blocks that begin on this page
    parts_found: int = 0  # rule parts the PDF text layer placed on this page
    model_parts: int = 0  # parts a model located in blocks that begin on this page, each quote found again
    model_found: int = 0  # of those, the ones the PDF text layer placed
    model_agreement: Mapping[str, int] = field(default_factory=dict)  # how they meet the local reading
    model_local: tuple[int, int] = (0, 0)  # local parts in blocks a model read: (no model part overlaps, all)

    @property
    def needs_look(self) -> tuple[str, ...]:
        """Why a reader should open this page first: a gap, an unclaimed
        block, or an opening the layout shows that no entry holds. Empty when
        it has none. Flagged blocks have their own column and do not put a
        page here: one undecodable bullet per list item would put every page
        here."""
        reasons = []
        if self.text_gaps:
            reasons.append(f"{len(self.text_gaps)} text gap(s)")
        if self.image_gaps:
            reasons.append(f"{len(self.image_gaps)} image gap(s)")
        if self.states.get(UNCLAIMED):
            reasons.append(f"{self.states[UNCLAIMED]} unclaimed")
        if self.states.get(MISSING):
            reasons.append(f"{self.states[MISSING]} missing from the source document")
        if self.missed_openings:
            reasons.append(f"{len(self.missed_openings)} opening(s) with no entry")
        return tuple(reasons)


@dataclass(frozen=True)
class AuditReport:
    """What the audit wrote and found, as ids, counts, coordinates, and
    snippets of at most 40 characters. It holds no furniture text.

    Per-page state counts count a block on every page it has a box on;
    `states` counts each block once."""

    book: str
    extraction: str
    prompt_version: str | None
    out_dir: str
    tagged_pages: tuple[int, ...]
    pages: tuple[PageAudit, ...]
    blocks: int
    states: Mapping[str, int]
    pdf_given: bool
    gap_rule: str
    furniture_classes: int
    repeated_image_classes: int = 0
    notes: tuple[str, ...] = field(default=())
    docling_given: bool = False
    keywords: tuple[tuple[str, int], ...] = ()  # the cases and names the book registers, most seen first
    units: int = 0  # words the book registers as units of its numbers
    model_runs: tuple[tuple[str, int, int, int], ...] = ()  # (model, pages answered, parts claimed, marks kept)
    model_dropped: Mapping[str, int] = field(default_factory=dict)  # why a located part was dropped -> times
    model_terms: int = 0  # terms the model tier added to the vocabulary

    @property
    def model_status(self) -> str:
        """One sentence on what the model tier located and how it meets the
        local reading. Counts only."""
        if not self.model_runs:
            return "no model was asked for rule parts: every part drawn is read locally"
        # A located term marks every printing in its block, so marks can outnumber the parts located.
        runs = ", ".join(
            f"{model} on {pages} page(s) located {claimed}, {kept} mark(s) kept" for model, pages, claimed, kept in self.model_runs
        )
        dropped = ", ".join(f"{n} {why}" for why, n in sorted(self.model_dropped.items())) or "none"
        meets: Counter[str] = Counter()
        for page in self.pages:
            meets.update(page.model_agreement)
        alone = (sum(p.model_local[0] for p in self.pages), sum(p.model_local[1] for p in self.pages))
        total = sum(p.model_parts for p in self.pages)
        return (
            f"model parts: {runs} (dropped: {dropped}); {total} distinct on the pages drawn, "
            + ", ".join(f"{meets[k]} {k}" for k in modelparts.AGREEMENT)
            + f" against the local reading without the model's terms; {alone[0]} of {alone[1]} local part(s) "
            f"in the blocks a model read have no model part on them; {self.model_terms} model term(s) joined the vocabulary"
        )

    @property
    def marks_status(self) -> str:
        """One sentence on what the title, use, and grid layers could draw."""
        titles = (sum(p.titles_found for p in self.pages), sum(p.titles_wanted for p in self.pages))
        uses = (sum(p.uses_found for p in self.pages), sum(p.uses_wanted for p in self.pages))
        parts = (sum(p.parts_found for p in self.pages), sum(p.parts_wanted for p in self.pages))
        grids = (sum(p.tables_drawn for p in self.pages), sum(p.tables for p in self.pages))
        missed = sum(len(p.missed_openings) for p in self.pages)
        text = (
            f"terms and labels located {titles[0]} of {titles[1]}, uses located {uses[0]} of {uses[1]}; "
            f"bold keyword runs marked {sum(p.bold_runs for p in self.pages)}; "
            f"rule parts located {parts[0]} of {parts[1]}"
            if self.pdf_given
            else f"terms, labels ({titles[1]}), uses ({uses[1]}), rule parts ({parts[1]}) and bold keywords NOT located: they are read from the PDF text layer and no PDF was given"
        )
        tables = (
            f"table grids drawn {grids[0]} of {grids[1]}"
            if self.docling_given
            else f"table grids NOT drawn ({grids[1]} table(s)): the saved Docling document was not given"
        )
        lists = (sum(p.value_splits for p in self.pages), sum(p.value_lists for p in self.pages))
        if lists[1]:
            tables += f"; lists of labelled values with the label | value line placed {lists[0]} of {lists[1]}"
        return f"{text}; {tables}; {missed} opening(s) the layout shows with no entry; {self.keyword_status}; {self.model_status}"

    @property
    def keyword_status(self) -> str:
        """The keywords the extraction registers and matches, most seen first."""
        if not self.keywords:
            return f"no case or name is seen twice in this extraction, so no keyword is registered; {self.units} unit(s)"
        shown = ", ".join(f"{textnorm.snippet(k, 24)} {n}" for k, n in self.keywords[:KEYWORDS_SHOWN])
        more = f", and {len(self.keywords) - KEYWORDS_SHOWN} more" if len(self.keywords) > KEYWORDS_SHOWN else ""
        return (
            f"{len(self.keywords)} keyword(s) registered from this extraction's own text (cases of values, names) "
            f"and {self.units} unit(s): {shown}{more}"
        )

    @property
    def pages_rendered(self) -> int:
        return len(self.pages)

    @property
    def pages_gap_checked(self) -> int:
        return sum(1 for p in self.pages if p.gaps_checked)

    @property
    def gaps_checked(self) -> bool:
        """True only when every rendered page was compared with the PDF."""
        return bool(self.pages) and self.pages_gap_checked == len(self.pages)

    @property
    def text_gaps(self) -> tuple[Gap, ...]:
        return tuple(g for p in self.pages for g in p.text_gaps)

    @property
    def image_gaps(self) -> tuple[Gap, ...]:
        return tuple(g for p in self.pages for g in p.image_gaps)

    @property
    def flagged(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for p in self.pages:
            seen.update(dict.fromkeys(p.flagged))
        return tuple(seen)

    @property
    def gap_status(self) -> str:
        """One sentence on what the gap check covered."""
        if not self.pdf_given:
            return "gaps NOT checked: no PDF was given, so nothing was compared with the page"
        if self.gaps_checked:
            return f"gaps checked on all {len(self.pages)} rendered page(s)"
        return f"gaps checked on {self.pages_gap_checked} of {len(self.pages)} rendered page(s); the rest were NOT checked"


def summary(report: AuditReport) -> dict:
    """The audit as numbers, safe to print or diff."""
    return {
        "book": report.book,
        "extraction": report.extraction,
        "prompt_version": report.prompt_version,
        "pages_rendered": report.pages_rendered,
        "pages_tagged": len(report.tagged_pages),
        "pages_gap_checked": report.pages_gap_checked,
        "gaps_checked": report.gaps_checked,
        "blocks": report.blocks,
        "states": dict(report.states),
        "text_gaps": len(report.text_gaps),
        "image_gaps": len(report.image_gaps),
        "repeated_images": sum(p.repeated_images for p in report.pages),
        "small_images": sum(p.small_images for p in report.pages),
        "flagged": len(report.flagged),
        "furniture_classes": report.furniture_classes,
        "titles": [sum(p.titles_found for p in report.pages), sum(p.titles_wanted for p in report.pages)],
        "uses": [sum(p.uses_found for p in report.pages), sum(p.uses_wanted for p in report.pages)],
        "table_grids": [sum(p.tables_drawn for p in report.pages), sum(p.tables for p in report.pages)],
        "value_lists": [sum(p.value_splits for p in report.pages), sum(p.value_lists for p in report.pages)],
        "bold_runs": sum(p.bold_runs for p in report.pages),
        "rule_parts": [sum(p.parts_found for p in report.pages), sum(p.parts_wanted for p in report.pages)],
        "keywords": len(report.keywords),
        "model_parts": [sum(p.model_found for p in report.pages), sum(p.model_parts for p in report.pages)],
        "missed_openings": sum(len(p.missed_openings) for p in report.pages),
        "needs_look": [p.page for p in report.pages if p.needs_look],
    }


def _box_text(box: Box) -> str:
    return "(" + ", ".join(f"{v:.1f}" for v in box) + ")"


def render_report(report: AuditReport) -> str:
    """The report as console lines. Structural: no furniture text, and a gap's
    snippet is at most 40 characters."""
    s = summary(report)
    lines = [
        f"audit     {report.book} extraction {report.extraction}"
        + (f" prompt {report.prompt_version}" if report.prompt_version else ""),
        f"pages     {s['pages_rendered']} rendered, {_ranges(report.tagged_pages) or 'none'} tagged",
        f"gaps      {report.gap_status}",
        f"blocks    {s['blocks']}",
    ]
    for state in _order(report.states):
        if report.states.get(state):
            lines.append(f"  {report.states[state]:>5}  {state}")
    lines.append(
        f"found     {s['text_gaps']} text gap(s), {s['image_gaps']} image gap(s), "
        f"{s['repeated_images']} repeated image(s), {s['flagged']} flagged block(s)"
    )
    for page in report.pages:
        if not page.gaps_checked and page.unchecked_reason and report.pdf_given:
            lines.append(f"  p{page.page} NOT checked: {page.unchecked_reason}")
        for gap in (*page.text_gaps, *page.image_gaps):
            what = "withheld (furniture)" if gap.withheld else repr(gap.snippet) if gap.kind == "text" else gap.note
            unit = "word(s)" if gap.kind == "text" else "image(s)"
            lines.append(f"  p{gap.page} {gap.kind} gap {_box_text(gap.box)} {gap.count} {unit} {what}")
        for block_id in page.flagged:
            lines.append(f"  p{page.page} flagged {block_id}")
        for block_id in page.missed_openings:
            lines.append(f"  p{page.page} opening with no entry {block_id}")
    lines.extend(f"marks     {part}" for part in report.marks_status.split("; "))
    look = s["needs_look"]
    lines.append("look at   " + (_ranges(look) if look else "no page needs a look"))
    lines.extend(f"note      {n}" for n in report.notes)
    lines.append(f"written   {report.out_dir}")
    return "\n".join(lines)


def _ranges(pages: Iterable[int]) -> str:
    """Page numbers as compact ranges: 28-30, 72."""
    out: list[str] = []
    run: list[int] = []
    for page in sorted(set(pages)):
        if run and page == run[-1] + 1:
            run.append(page)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
        run = [page]
    if run:
        out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ", ".join(out)


# --------------------------------------------------------------------------------------
# The PDF: the only code that touches pypdfium2 and Pillow
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Image:
    """One image object, placed. `box` is top-origin and not yet clipped."""

    box: Box
    px: tuple[int, int]
    size_pt: tuple[float, float]  # lengths of the image's width and height axes on the page
    digest: str

    @property
    def resolution(self) -> str:
        dx, dy = dpi(self.px[0], self.size_pt[0]), dpi(self.px[1], self.size_pt[1])
        text = f"{self.px[0]}x{self.px[1]} px"
        return text + (f", {dx:.0f}x{dy:.0f} dpi" if dx is not None and dy is not None else ", dpi unknown")


class _Pdf:
    """A source PDF opened read-only through pypdfium2."""

    def __init__(self, pdf_path: str | os.PathLike[str]) -> None:
        import pypdfium2  # lazy: the package imports without it

        self._raw = pypdfium2.raw
        self._doc = pypdfium2.PdfDocument(str(Path(pdf_path)))

    def close(self) -> None:
        self._doc.close()

    @property
    def page_count(self) -> int:
        return len(self._doc)

    @property
    def title(self) -> str:
        return self._doc.get_metadata_value("Title") or ""

    def unusable(self, page_no: int, size: tuple[float, float], moved: bool = False) -> str:
        """Why this page's own coordinates cannot be compared with the
        extraction's, or '' when they can: the page must be unrotated, start
        at the origin (unless `moved`: the caller places words from `origin`),
        and have the size the extraction recorded."""
        page = self._doc[page_no - 1]
        try:
            if page.get_rotation():
                return f"the PDF page is rotated {page.get_rotation()} degrees"
            left, bottom, right, top = page.get_bbox()
            if not moved and (abs(left) > SIZE_TOLERANCE or abs(bottom) > SIZE_TOLERANCE):
                return f"the PDF page box starts at ({left:.1f}, {bottom:.1f}), not at the origin"
            if abs((right - left) - size[0]) > SIZE_TOLERANCE or abs((top - bottom) - size[1]) > SIZE_TOLERANCE:
                return (
                    f"the PDF page is {right - left:.1f} x {top - bottom:.1f} pt, "
                    f"the extraction recorded {size[0]:.1f} x {size[1]:.1f}"
                )
            return ""
        finally:
            page.close()

    def _bold(self, textpage: object, index: int) -> bool:
        """Whether one character is set in a bold font: by the font's weight,
        its name, or its force-bold flag."""
        import ctypes

        if self._raw.FPDFText_GetFontWeight(textpage, index) >= BOLD_WEIGHT:
            return True
        buffer, flags = ctypes.create_string_buffer(256), ctypes.c_int(0)
        length = self._raw.FPDFText_GetFontInfo(textpage, index, buffer, 256, ctypes.byref(flags))
        name = buffer.raw[: max(0, min(length, 256) - 1)].decode("utf-8", "replace") if length else ""
        return bool(flags.value & FORCE_BOLD) or bool(_BOLD_NAME.search(name))

    def origin(self, page_no: int) -> tuple[float, float]:
        """Where the page's box starts: (0, 0) on most pages; on a page cut from a spread, where the cut is."""
        page = self._doc[page_no - 1]
        try:
            left, bottom, _, _ = page.get_bbox()
            return left, bottom
        finally:
            page.close()

    def words(self, page_no: int, page_height: float, origin: tuple[float, float] = (0.0, 0.0)) -> list[Word]:
        """The text layer as words with top-origin boxes. A word is a run of
        characters between whitespace; its box is the union of its glyphs'
        tight boxes. Characters pdfium generates with no glyph are dropped.
        `origin`: where the page's box starts, measured from (`origin`)."""
        return [(box, text) for box, text, _ in self.styled_words(page_no, page_height, origin)]

    def styled_words(self, page_no: int, page_height: float, origin: tuple[float, float] = (0.0, 0.0)) -> list[tuple[Box, str, bool]]:
        """`words`, each with whether every one of its characters is bold."""
        page = self._doc[page_no - 1]
        textpage = page.get_textpage()
        ox, oy = origin
        try:
            out: list[tuple[Box, str, bool]] = []
            chars: list[str] = []
            box: list[float] | None = None
            heavy = True
            pending = 0  # a high surrogate waiting for its pair

            def flush() -> None:
                nonlocal chars, box, heavy
                if chars and box is not None:
                    out.append((top_origin((box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy), page_height), "".join(chars), heavy))
                chars, box, heavy = [], None, True

            for i in range(textpage.count_chars()):
                code = self._raw.FPDFText_GetUnicode(textpage, i)
                if 0xD800 <= code <= 0xDBFF:
                    pending = code
                    continue
                if 0xDC00 <= code <= 0xDFFF:
                    code = 0x10000 + ((pending - 0xD800) << 10) + (code - 0xDC00) if pending else 0xFFFD
                pending = 0
                ch = chr(code)
                if ch.isspace() or code in (0x0000, 0x0002, 0xFFFE, 0xFFFF):
                    flush()
                    continue
                chars.append(ch)
                heavy = heavy and self._bold(textpage, i)
                try:
                    left, bottom, right, top = textpage.get_charbox(i)
                except Exception:  # pdfium could not box the glyph: keep the character, not a box
                    continue
                if box is None:
                    box = [left, bottom, right, top]
                else:
                    box = [min(box[0], left), min(box[1], bottom), max(box[2], right), max(box[3], top)]
            flush()
            return out
        finally:
            textpage.close()
            page.close()

    def inked(self, page_no: int, page_height: float, wanted: Container[str]) -> list[tuple[Box, str, str]]:
        """Each character of `wanted` in the text layer, in the layer's own
        order: its top-origin box, the character, and the ink it is filled
        with, written '#RRGGBB'. A character pdfium gives no box or no fill
        for is left out."""
        import ctypes

        page = self._doc[page_no - 1]
        textpage = page.get_textpage()
        try:
            out: list[tuple[Box, str, str]] = []
            for i in range(textpage.count_chars()):
                ch = chr(self._raw.FPDFText_GetUnicode(textpage, i))
                if ch not in wanted:
                    continue
                red, green, blue, alpha = (ctypes.c_uint(0) for _ in range(4))
                if not self._raw.FPDFText_GetFillColor(textpage, i, ctypes.byref(red), ctypes.byref(green), ctypes.byref(blue), ctypes.byref(alpha)):
                    continue
                try:
                    box = textpage.get_charbox(i)
                except Exception:  # pdfium could not box the glyph: it cannot be placed on a block
                    continue
                out.append((top_origin(box, page_height), ch, f"#{red.value:02X}{green.value:02X}{blue.value:02X}"))
            return out
        finally:
            textpage.close()
            page.close()

    def images(self, page_no: int, page_height: float) -> list[_Image]:
        """Every image object on the page, inside forms too, placed through
        its own matrix and each enclosing form's."""
        page = self._doc[page_no - 1]
        try:
            out: list[_Image] = []
            for obj in page.get_objects(filter=[self._raw.FPDF_PAGEOBJ_IMAGE], max_depth=15):
                chain: list[Matrix] = []
                node = obj
                while node is not None:
                    chain.append(tuple(node.get_matrix().get()))
                    node = node.container
                bounds, width, height = place_image(chain)
                px = tuple(int(v) for v in obj.get_px_size())
                try:
                    data = bytes(obj.get_data(decode_simple=False))
                except Exception:  # no readable stream: the identity is the pixel size alone
                    data = b""
                digest = hashlib.sha1(data + f"|{px[0]}x{px[1]}".encode()).hexdigest()[:12]
                out.append(_Image(box=top_origin(bounds, page_height), px=px, size_pt=(width, height), digest=digest))
            return out
        finally:
            page.close()

    def image(self, page_no: int, scale: float) -> "Image":
        """The page as it is printed, nothing masked: for a reader that
        keeps no picture, such as OCR. A picture that is kept or sent comes
        from `render`."""
        page = self._doc[page_no - 1]
        try:
            return page.render(scale=scale).to_pil().convert("RGB")
        finally:
            page.close()

    def render(self, page_no: int, scale: float, masks: Sequence[Box], path: Path, jpeg: int | None = None) -> None:
        """The page as a PNG, or a JPEG of quality `jpeg`, with every mask
        painted into the pixels, so the file itself cannot be read where it
        is masked."""
        from PIL import ImageDraw  # lazy, with pypdfium2

        image = self.image(page_no, scale)
        draw = ImageDraw.Draw(image)
        for x0, top, x1, bottom in masks:
            draw.rectangle(
                [
                    math.floor((x0 - MASK_PAD) * scale),
                    math.floor((top - MASK_PAD) * scale),
                    math.ceil((x1 + MASK_PAD) * scale),
                    math.ceil((bottom + MASK_PAD) * scale),
                ],
                fill=_MASK_RGB,
            )
        tmp = path.with_name(path.name + ".tmp")
        if jpeg is None:
            image.save(tmp, format="PNG")
        else:
            image.save(tmp, format="JPEG", quality=jpeg)
        os.replace(tmp, path)


_MASK_RGB = (43, 43, 43)


# --------------------------------------------------------------------------------------
# One page, assembled
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    """One block as the page table shows it."""

    n: int
    block: Block
    kind: str
    state: str
    owner: str  # entry id, or how many instances cite it
    boxes: tuple[Box, ...]  # the block's boxes on this page
    elsewhere: tuple[int, ...]  # other pages it has a box on
    chars: int
    words: int
    lines: int | None
    bad: int
    shape: str
    image: str
    snippet: str
    tags: tuple[str, ...] = ()
    label: str = ""


@dataclass(frozen=True)
class _Mark:
    """One thing drawn over a block: a title, or the quote of a use."""

    box: Box
    css: str
    title: str = ""


@dataclass(frozen=True)
class _ImageMark:
    box: Box
    count: int
    note: str


@dataclass
class _Page:
    page: int
    size: tuple[float, float]
    rows: list[_Row]
    png: str | None = None
    checked: bool = False
    unchecked_reason: str = ""
    text_words: int = 0
    text_gaps: list[Gap] = field(default_factory=list)
    image_objects: int = 0
    image_gaps: list[Gap] = field(default_factory=list)
    repeated: list[_ImageMark] = field(default_factory=list)
    small_images: int = 0
    masks: list[Box] = field(default_factory=list)
    titles: list[_Mark] = field(default_factory=list)
    uses: list[_Mark] = field(default_factory=list)
    grids: list[TableGrid] = field(default_factory=list)
    titles_wanted: int = 0
    titles_found: int = 0
    uses_wanted: int = 0
    uses_found: int = 0
    missed: list[str] = field(default_factory=list)
    tables: int = 0
    tables_drawn: int = 0
    value_lists: int = 0
    value_splits: int = 0
    emphasis: list[_Mark] = field(default_factory=list)
    parts: list[_Mark] = field(default_factory=list)
    parts_wanted: int = 0
    parts_found: int = 0
    part_texts: list[str] = field(default_factory=list)
    model: list[_Mark] = field(default_factory=list)
    model_parts: int = 0
    model_found: int = 0
    model_agreement: Counter[str] = field(default_factory=Counter)
    model_uncovered: int = 0
    model_local: int = 0


def _span_boxes(block: Block, page: int) -> tuple[Box, ...]:
    return tuple((s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom) for s in block.spans if s.page == page)


def _estimated_lines(cal: Calibration, block: Block, kind: str) -> int | None:
    """Lines of body-size text, estimated as box height over the profile's
    body line height, per box. None where that estimate means nothing: a
    display heading is set larger, a table has rows, a picture has neither,
    and furniture may run up the margin."""
    if kind not in ("body", "caption", "section_heading") or block.label in ("picture", "table"):
        return None
    line = cal.profile.body_line_height
    if line <= 0:
        return None
    return sum(max(1, round(s.bbox.height / line)) for s in block.spans)


def _owner(block: Block, entries_of: Mapping[str, list[str]], cited: Mapping[str, int]) -> str:
    held = entries_of.get(block.id, [])
    if held:
        return held[0] + (f" (+{len(held) - 1})" if len(held) > 1 else "")
    return f"{cited[block.id]} instance(s)" if cited.get(block.id) else ""


def _picture_note(boxes: Sequence[Box], images: Sequence[_Image] | None, page_box: Box, why_not: str) -> str:
    """The image objects that lie under a picture block: an image belongs to
    the picture when at least half of the image is inside the picture's box.
    Never the reverse, or the page background would be every ornament's
    resolution."""
    if images is None:
        return f"not checked ({why_not})"
    found = []
    for image in images:
        visible = intersect(image.box, page_box)
        if visible is not None and is_covered(visible, boxes):
            found.append(image.resolution)
    if not found:
        return "unknown (no image object under the box)"
    shown = "; ".join(found[:3]) + (f"; +{len(found) - 3} more" if len(found) > 3 else "")
    return shown if len(found) == 1 else f"{len(found)} images: {shown}"


def _rows(
    cal: Calibration,
    page: int,
    states: Mapping[str, str],
    entries_of: Mapping[str, list[str]],
    cited: Mapping[str, int],
    images: Sequence[_Image] | None,
    why_not: str,
    who: Claims,
    placed: Mapping[str, Placed] | None = None,
) -> list[_Row]:
    width, height = cal.book.page_sizes[page]
    rows: list[_Row] = []
    for block in cal.book.blocks:
        boxes = _span_boxes(block, page)
        if not boxes:
            continue
        kind, state = cal.kind(block), states[block.id]
        masked = state == MASKED
        if block.label == "picture":
            shape = " + ".join(f"{b[2] - b[0]:.0f}x{b[3] - b[1]:.0f} pt" for b in boxes)
            image = _picture_note(boxes, images, (0.0, 0.0, width, height), why_not)
        elif block.label == "table" and block.table_shape is not None:
            r, c = block.table_shape
            shape, image = f"{r}x{c} = {r * c} cells", ""
        else:
            shape, image = "", ""
        rows.append(
            _Row(
                n=len(rows) + 1,
                block=block,
                kind=kind,
                state=state,
                owner=_owner(block, entries_of, cited) if placed is None else "" if masked else placed[block.id].owner,
                boxes=boxes,
                elsewhere=tuple(sorted({s.page for s in block.spans} - {page})),
                chars=len(block.text),
                words=len(textnorm.clean(block.text).split()),
                lines=_estimated_lines(cal, block, kind),
                bad=sum(length for _, length in gates.unreadable_listed(cal, block)[0]),
                shape=shape,
                image=image,
                snippet="" if masked else textnorm.snippet(block.text),
                # A masked block carries its state and nothing else.
                tags=() if masked else block_tags(block, who) if placed is None else placed[block.id].tags,
                label="" if masked else "UNCLAIMED" if state == UNCLAIMED else tag_label(block, who) if placed is None else placed[block.id].label,
            )
        )
    return rows


def _inside(word: Word, boxes: Sequence[Box]) -> bool:
    x, y = (word[0][0] + word[0][2]) / 2, (word[0][1] + word[0][3]) / 2
    return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)


def _block_lines(words: Sequence[Word], boxes: Sequence[Box]) -> list[list[Word]]:
    """A block's printed words as lines in the block's own reading order: box
    by box as its spans list them, top to bottom inside each. A block that
    runs from the foot of one column to the head of the next has two boxes on
    the page, and read by height alone its second half would come first. A
    word inside two boxes belongs to the first."""
    left = list(words)
    lines: list[list[Word]] = []
    for box in boxes:
        mine = [w for w in left if _inside(w, (box,))]
        left = [w for w in left if not _inside(w, (box,))]
        lines.extend(reading_lines(mine))
    return lines


def _mark_page(
    page: _Page,
    who: Claims,
    grids: Mapping[str, Mapping[int, TableGrid]],
    words: Sequence[Word] | None,
    bold: Iterable[Box] = (),
    counted: set[tuple[str, int]] | None = None,
) -> None:
    """Fill the page's title, use, bold-keyword, and grid layers. `words` is
    the PDF text layer of the page, or None when there is none to read: then
    only what needs no text layer is drawn (headings, table headers), and
    what does is counted as wanted and not found. `bold` holds the boxes of
    the words the PDF sets in bold. `counted` is shared by the pages of one
    audit, so a rule part that runs over a page turn is drawn on both pages
    and counted as found once."""
    counted = set() if counted is None else counted
    stressed = set(bold)
    for row in page.rows:
        block = row.block
        if row.state in (MASKED, PICTURE):
            continue
        first = block.spans[0].page == page.page
        missed = block.id in who.missed
        css = "t-missed" if missed else "t-title"
        if missed and first:
            page.missed.append(block.id)
        lines: list[list[Word]] | None = None
        if words is not None:
            lines = _block_lines(words, row.boxes)
        titled: tuple[Box, ...] = ()

        if block.label == "table":
            page.tables += 1
            grid = grids.get(block.id, {}).get(page.page)
            if grid is not None and not all(abs(a - b) <= GRID_TOLERANCE for a, b in zip(grid.box, row.boxes[0])):
                grid = None
            pairs = tables.labelled_values(block)
            if pairs is not None:
                # The column the layout model drew holds the bullets. The one
                # line that matters is where the values begin, and only the
                # printed words can say where that is.
                page.value_lists += 1
                split = value_split(lines, len(pairs)) if lines is not None else None
                if split is not None:
                    page.value_splits += 1
                if grid is not None or split is not None:
                    base = grid if grid is not None else TableGrid(row.boxes[0], (), (), None, (), 0)
                    grid = replace(
                        base, columns=() if split is None else (split,), header_bottom=None, header_cells=()
                    )
            if grid is not None:
                page.tables_drawn += 1
                page.grids.append(grid)
                page.titles.extend(_Mark(box, "t-title") for box in grid.header_cells)
        elif row.kind in ("heading", "section_heading"):
            if first:
                page.titles.extend(_Mark(box, css) for box in row.boxes)
        elif first:
            opened = [entry for entry, at in who.body.get(block.id, ()) if at == 0]
            label = openings.run_in_label(block.text)
            if opened or label:
                page.titles_wanted += 1
                found: tuple[Box, ...] = ()
                if lines is not None:
                    tries = [(entry.term, True) for entry in opened]
                    tries += [(label, True)] if label else []
                    tries += [(entry.term, False) for entry in opened]
                    for needle, opening in tries:
                        found = locate(lines, needle, opening=opening)
                        if found:
                            break
                if found:
                    page.titles_found += 1
                    page.titles.extend(_Mark(box, css) for box in found)
                    titled = found

        if lines is not None and block.label != "table" and row.kind not in ("heading", "section_heading"):
            page.emphasis.extend(_Mark(box, "t-bold") for box in emphasis_runs(lines, stressed, titled))

        if _has_parts(block, row.kind):
            text = textnorm.clean(block.text)
            parts = ruleparts.find(text, who.vocabulary)
            if first:
                page.parts_wanted += len(parts)
                page.part_texts.append(text)
            if lines is not None and parts:
                placed = locate_spans(lines, text, [(part.start, part.end) for part in parts])
                for n, (part, boxes) in enumerate(zip(parts, placed)):
                    if boxes:
                        if (block.id, n) not in counted:
                            counted.add((block.id, n))
                            page.parts_found += 1
                        page.parts.extend(_Mark(box, f"p-{part.role}", part_title(text, part)) for box in boxes)
            if block.id in who.model_read:
                # Agreement is counted against the local reading without the model's own terms.
                alone = ruleparts.find(text, who.plain)
                located = who.located.get(block.id, ())
                if first:
                    page.model_parts += len(located)
                    page.model_agreement.update(modelparts.agreement(alone, part) for part, _ in located)
                    page.model_local += sum(1 for p in alone if p.role not in ("aside", "reference"))
                    page.model_uncovered += modelparts.uncovered(alone, [part for part, _ in located])
                if lines is not None and located:
                    placed = locate_spans(lines, text, [(part.start, part.end) for part, _ in located])
                    for n, ((part, by), boxes) in enumerate(zip(located, placed)):
                        if not boxes:
                            continue
                        if (block.id + " model", n) not in counted:
                            counted.add((block.id + " model", n))
                            page.model_found += 1
                        title = (
                            f"MODEL {part.role.upper()} {textnorm.snippet(text[part.start : part.end])}\n"
                            f"located by: {by}\nlocal reading: {modelparts.agreement(alone, part)}"
                        )
                        page.model.extend(_Mark(box, f"m-{part.role}", title) for box in boxes)

        for instance in who.uses.get(block.id, ()):
            if instance.page != page.page:
                continue
            page.uses_wanted += 1
            found = locate(lines, instance.quote, opening=False) if lines is not None else ()
            if found:
                page.uses_found += 1
                title = f'use of "{textnorm.snippet(instance.term)}"'
                page.uses.extend(_Mark(box, "u-use", title) for box in found)


def _find_gaps(
    page: _Page,
    words: Sequence[Word],
    images: Sequence[_Image],
    repeated_digests: frozenset[str],
    furniture_zone: Sequence[Box],
    furniture_classes: frozenset[str],
) -> None:
    """Fill in the page's text gaps, image gaps, and repeated images."""
    page_box: Box = (0.0, 0.0, *page.size)
    covers = [box for row in page.rows for box in row.boxes]
    pictures = [box for row in page.rows if row.block.label == "picture" for box in row.boxes]

    visible: list[Word] = []  # what the page shows: a word wholly off the page is not on it
    for box, text in words:
        if box_area(box) <= 0.0:
            if is_covered(box, [page_box]):
                visible.append((box, text))
        elif (clipped := intersect(box, page_box)) is not None:
            visible.append((clipped, text))
    page.text_words = sum(1 for _, text in visible if text.strip())
    # A word a masked box claims is masked whole: the coverage rule asks for
    # half a word, so a box drawn tight can leave the other half showing.
    hidden = list(page.masks)
    page.masks.extend(box for box, _ in visible if is_covered(box, hidden))
    loose = uncovered_words(visible, covers)
    # A missed word standing where another page's furniture stands is that
    # furniture (a watermark keeps its place); it is merged apart from prose.
    prose: list[Word] = []
    in_zone: list[Word] = []
    for word in loose:
        (in_zone if is_covered(word[0], furniture_zone) else prose).append(word)
    for group, zone in ((prose, False), (in_zone, True)):
        for run in merge_words(group):
            withheld = zone or _matches_furniture(run.text, furniture_classes)
            page.text_gaps.append(
                Gap(
                    kind="text",
                    page=page.page,
                    box=run.box,
                    count=run.words,
                    lines=run.lines,
                    snippet="" if withheld else textnorm.snippet(run.text),
                    withheld=withheld,
                )
            )
            if withheld:
                page.masks.append(run.box)
    page.text_gaps.sort(key=lambda g: (g.box[1], g.box[0]))

    page.image_objects = len(images)
    open_images: list[tuple[Box, _Image]] = []
    for image in images:
        clipped = intersect(image.box, page_box)
        if clipped is None:
            continue
        if min(clipped[2] - clipped[0], clipped[3] - clipped[1]) < IMAGE_MIN_SIDE:
            page.small_images += 1
        elif not is_covered(clipped, pictures):
            open_images.append((clipped, image))

    for repeated in (False, True):
        chosen = [(box, im) for box, im in open_images if (im.digest in repeated_digests) == repeated]
        for box, count in merge_tiles([box for box, _ in chosen]):
            inside = sorted(
                ((b, im) for b, im in chosen if b == box or (count > 1 and intersect(b, box) == b)),
                key=lambda pair: (pair[0][1], pair[0][0]),
            )
            first = inside[0][1]
            note = first.resolution if count == 1 else f"{count} images, first {first.resolution}"
            if repeated:
                page.repeated.append(_ImageMark(box=box, count=count, note=note))
                continue
            under = sorted(
                (row for row in page.rows if row.block.label != "picture" and row.state != MASKED),
                key=lambda row: -covered_fraction(box, row.boxes),
            )
            under = [row for row in under if covered_fraction(box, row.boxes) >= COVER_MIN][:2]
            if under:
                note += "; under " + ", ".join(row.block.id for row in under)
            page.image_gaps.append(Gap(kind="image", page=page.page, box=box, count=count, note=note))
    page.image_gaps.sort(key=lambda g: (g.box[1], g.box[0]))


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------

_CSS = """
body{font:14px/1.4 system-ui,Segoe UI,Arial,sans-serif;margin:16px;color:#111;background:#fafafa}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:18px 0 6px}
p{margin:4px 0}a{color:#0b4f9e}
.warn{background:#fff2cc;border:2px solid #b58900;padding:6px 10px;font-weight:600}
.ok{background:#e8f3e8;border:1px solid #6a9a6a;padding:6px 10px}
.wrap{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}
.sheet{flex:1 1 560px;max-width:920px;min-width:420px}
.side{flex:1 1 560px;min-width:420px;overflow-x:auto}
svg.page{width:100%;height:auto;border:1px solid #666;background:#fff;display:block}
table{border-collapse:collapse;font-size:12px;background:#fff}
th,td{border:1px solid #bbb;padding:2px 5px;text-align:left;vertical-align:top;white-space:nowrap}
td.wrap-ok{white-space:normal;min-width:230px}th{background:#eee;position:sticky;top:0}
td.num{text-align:right}
tr:target td{background:#fff3a6;outline:2px solid #b58900}
tr.loud td{font-weight:600}
.flag{background:#000;color:#fff;font-weight:700;padding:0 4px;border-radius:2px}
.legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:2px 14px;font-size:12px;margin:6px 0}
.legend span{display:flex;align-items:center;gap:6px}
svg.sw{width:30px;height:14px;flex:none;vertical-align:middle}
.zero{color:#888}
#hide:checked ~ .wrap .ov{display:none}
#l-title:not(:checked) ~ .wrap .l-title{display:none}
#l-grid:not(:checked) ~ .wrap .l-grid{display:none}
#l-uses:not(:checked) ~ .wrap .l-uses{display:none}
#l-bold:not(:checked) ~ .wrap .l-bold{display:none}
#l-parts:not(:checked) ~ .wrap .l-parts{display:none}
#l-model:not(:checked) ~ .wrap .l-model{display:none}
#l-tags:not(:checked) ~ .wrap .l-tags{display:none}
#l-fill:not(:checked) ~ .wrap .b:not(.s-masked){fill-opacity:0}
label{margin-right:14px}
.blank{fill:#fff}
.b{stroke-width:1.2;vector-effect:non-scaling-stroke;pointer-events:all}
.l-title,.l-grid,.l-tags,.l-bold{pointer-events:none}
.t-bold{fill:#19c37d;fill-opacity:.45;stroke:#0a7d4d;stroke-width:1;vector-effect:non-scaling-stroke;mix-blend-mode:multiply}
.t-title{fill:#ffe600;fill-opacity:.55;mix-blend-mode:multiply}
.l-parts rect{pointer-events:none;vector-effect:non-scaling-stroke}
.l-parts .p-effect,.l-parts .p-value,.l-parts .p-term,.l-parts .p-reference{pointer-events:all}
.l-model rect{fill:none;stroke-width:1.5;stroke-dasharray:5 2;vector-effect:non-scaling-stroke;pointer-events:stroke}
.m-effect{stroke:#c2255c}
.m-value{stroke:#862e9c}
.m-condition{stroke:#5f3dc4}
.m-limit{stroke:#d9480f}
.m-qualification{stroke:#2b8a3e;stroke-width:2.2}
.m-term{stroke:#0b7285}
.p-effect{fill:#ff6b9d;fill-opacity:.45;mix-blend-mode:multiply}
.p-value{fill:none;stroke:#a61e4d;stroke-width:1.6}
.p-condition{fill:#b197fc;fill-opacity:.45;mix-blend-mode:multiply}
.p-limit{fill:#ff922b;fill-opacity:.4;mix-blend-mode:multiply}
.p-aside{fill:none;stroke:#555;stroke-width:1;stroke-dasharray:3 2}
.p-term{fill:#3bc9db;fill-opacity:.4;mix-blend-mode:multiply}
.p-reference{fill:none;stroke:#1864ab;stroke-width:1.2;stroke-dasharray:4 2}
.t-missed{fill:#ff3b30;fill-opacity:.4;stroke:#b00000;stroke-width:1.4;vector-effect:non-scaling-stroke;mix-blend-mode:multiply}
.gr{stroke:#e8590c;stroke-width:1.6;vector-effect:non-scaling-stroke;fill:none}
.gr-row{stroke-width:.7;stroke-opacity:.65}
.gr-head{stroke-width:3}
.u-use{stroke:#7a3ff2;stroke-width:1.6;vector-effect:non-scaling-stroke}
.tg{font:5.2px Arial,sans-serif;fill:#00306b;stroke:#fff;stroke-width:1.7;paint-order:stroke}
.tg-loud{fill:#a33a00;font-weight:bold}
td.tags{white-space:normal;min-width:240px}
.s-masked{fill:#2b2b2b;stroke:#000;stroke-width:1}
.s-picture{fill:#7f7f7f;fill-opacity:.15;stroke:#6b6b6b}
.s-untagged{fill:none;stroke:#8a8a8a;stroke-dasharray:5 3}
.s-entry-mechanic{fill:#0072b2;fill-opacity:.2;stroke:#0072b2}
.s-entry-table{fill:#56b4e9;fill-opacity:.28;stroke:#2a8fc9}
.s-entry-stat_block{fill:#009e73;fill-opacity:.22;stroke:#009e73}
.s-entry-sidebar{fill:#cc79a7;fill-opacity:.25;stroke:#b0528a}
.s-attachment{fill:#f0e442;fill-opacity:.35;stroke:#8a7f00;stroke-dasharray:7 2}
.s-instance_only{fill:#e69f00;fill-opacity:.1;stroke:#e69f00;stroke-width:2.2;stroke-dasharray:2 2}
.s-heading{fill:none;stroke:#000;stroke-dasharray:1 2.5}
.s-source-heading{fill:#d55e00;fill-opacity:.2;stroke:#d55e00}
.s-source-section_heading{fill:#e69f00;fill-opacity:.25;stroke:#b87d00}
.s-source-text{fill:#0072b2;fill-opacity:.13;stroke:#0072b2}
.s-source-list_item{fill:#009e73;fill-opacity:.17;stroke:#009e73}
.s-source-caption{fill:#f0e442;fill-opacity:.35;stroke:#8a7f00}
.s-source-table{fill:#56b4e9;fill-opacity:.28;stroke:#2a8fc9}
.s-source-picture{fill:#cc79a7;fill-opacity:.2;stroke:#b0528a}
.s-source-listed{fill:#7f7f7f;fill-opacity:.2;stroke:#555;stroke-dasharray:5 3}
.s-source-missing,.s-unclaimed{fill:#d55e00;fill-opacity:.38;stroke:#d55e00;stroke-width:3.2}
.g-text{fill:url(#hatch);stroke:#c800c8;stroke-width:3}
.g-image{fill:url(#cross);stroke:#c800c8;stroke-width:3;stroke-dasharray:9 3}
.g-withheld{fill:#2b2b2b;stroke:#c800c8;stroke-width:3}
.g-repeated{fill:none;stroke:#6b4423;stroke-width:1.2;stroke-dasharray:1 3}
.n{font:5px Arial,sans-serif;fill:#000;stroke:#fff;stroke-width:1.6;paint-order:stroke;text-anchor:end}
.gl{font:bold 6px Arial,sans-serif;fill:#7a007a;stroke:#fff;stroke-width:2;paint-order:stroke}
.fl{font:bold 7px Arial,sans-serif;fill:#fff;stroke:#000;stroke-width:2.2;paint-order:stroke}
"""

_DEFS = (
    '<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    '<rect width="7" height="7" fill="#c800c8" fill-opacity=".1"/>'
    '<rect width="1.3" height="7" fill="#c800c8" fill-opacity=".75"/></pattern>'
    '<pattern id="cross" width="12" height="12" patternUnits="userSpaceOnUse">'
    '<rect width="12" height="12" fill="#c800c8" fill-opacity=".06"/>'
    '<path d="M0 0L12 12M12 0L0 12" stroke="#c800c8" stroke-width=".9" stroke-opacity=".6"/></pattern></defs>'
)


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _css_class(state: str) -> str:
    return "s-" + state.replace(":", "-")


def _rect(box: Box, css: str, title: str = "", pad: float = 0.0) -> str:
    x0, top, x1, bottom = box
    inner = f"<title>{_e(title)}</title>" if title else ""
    return (
        f'<rect class="{css}" x="{x0 - pad:.2f}" y="{top - pad:.2f}" '
        f'width="{max(0.0, x1 - x0) + 2 * pad:.2f}" height="{max(0.0, bottom - top) + 2 * pad:.2f}">{inner}</rect>'
    )


def _swatch(css: str) -> str:
    return f'<svg class="sw" viewBox="0 0 30 14">{_rect((2.0, 2.0, 28.0, 12.0), css)}</svg>'


def _row_title(row: _Row) -> str:
    parts = [f"#{row.n} {row.block.id}", STATE_LABEL[row.state], f"label {row.block.label}, kind {row.kind}"]
    if row.owner:
        parts.append(row.owner)
    if row.block.label == "picture":
        parts.append(f"{row.shape}; image: {row.image}")
    elif row.shape:
        parts.append(row.shape)
    else:
        parts.append(
            f"{row.chars} chars, {row.words} words" + (f", about {row.lines} line(s)" if row.lines is not None else "")
        )
    if row.bad:
        parts.append(f"FLAG: {row.bad} undecodable character(s)")
    parts.extend(f"TAG {tag}" for tag in row.tags)
    if row.snippet:
        parts.append(row.snippet)
    return "\n".join(parts)


def _page_svg(page: _Page) -> str:
    width, height = page.size
    out = [
        f'<svg class="page" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.2f} {height:.2f}">',
        _DEFS,
    ]
    if page.png:
        out.append(f'<image href="{_e(page.png)}" x="0" y="0" width="{width:.2f}" height="{height:.2f}"/>')
    else:
        out.append(f'<rect class="blank" x="0" y="0" width="{width:.2f}" height="{height:.2f}"/>')
    # Masks sit outside the overlay group: hiding the overlay never unmasks.
    for row in page.rows:
        if row.state == MASKED:
            out.extend(_rect(box, "b s-masked", _row_title(row), MASK_PAD) for box in row.boxes)
    for gap in page.text_gaps:
        if gap.withheld:
            out.append(_rect(gap.box, "g-withheld", "TEXT GAP in a furniture position: text withheld", MASK_PAD))
    out.append('<g class="ov">')
    for mark in page.repeated:
        out.append(_rect(mark.box, "g-repeated", f"{REPEATED_LABEL}\n{mark.note}"))
    for row in page.rows:
        for box in row.boxes:
            if row.state != MASKED:
                out.append(f'<a href="#r{row.n}">{_rect(box, "b " + _css_class(row.state), _row_title(row))}</a>')
            out.append(f'<text class="n" x="{box[0] - 1:.2f}" y="{box[1] + 5:.2f}">{row.n}</text>')
            if row.bad:
                out.append(f'<text class="fl" x="{box[2] - 5:.2f}" y="{box[1] + 7:.2f}">!</text>')
    out.append('<g class="l-grid">')
    for grid in page.grids:
        x0, top, x1, bottom = grid.box
        for y in grid.rows:
            out.append(f'<line class="gr gr-row" x1="{x0:.2f}" y1="{y:.2f}" x2="{x1:.2f}" y2="{y:.2f}"/>')
        for x in grid.columns:
            out.append(f'<line class="gr" x1="{x:.2f}" y1="{top:.2f}" x2="{x:.2f}" y2="{bottom:.2f}"/>')
        if grid.header_bottom is not None:
            y = grid.header_bottom
            out.append(f'<line class="gr gr-head" x1="{x0:.2f}" y1="{y:.2f}" x2="{x1:.2f}" y2="{y:.2f}"/>')
    out.append('</g><g class="l-title">')
    out.extend(_rect(mark.box, mark.css, pad=0.6) for mark in page.titles)
    out.append('</g><g class="l-bold">')
    out.extend(_rect(mark.box, mark.css, pad=0.6) for mark in page.emphasis)
    out.append('</g><g class="l-parts">')
    for role in _PART_ORDER:
        out.extend(_rect(m.box, m.css, m.title, pad=0.8) for m in page.parts if m.css == f"p-{role}")
    out.append('</g><g class="l-model">')
    for role in MODEL_LABELS:
        out.extend(_rect(m.box, m.css, m.title, pad=1.6) for m in page.model if m.css == f"m-{role}")
    out.append('</g><g class="l-uses">')
    for mark in page.uses:
        x0, _, x1, bottom = mark.box
        out.append(
            f'<line class="u-use" x1="{x0:.2f}" y1="{bottom + 0.9:.2f}" x2="{x1:.2f}" y2="{bottom + 0.9:.2f}">'
            f"<title>{_e(mark.title)}</title></line>"
        )
    out.append('</g><g class="l-tags">')
    for row in page.rows:
        if row.label and row.boxes:
            box = row.boxes[0]
            loud = " tg-loud" if row.state in (UNCLAIMED, INSTANCE_ONLY) else ""
            out.append(f'<text class="tg{loud}" x="{box[0] + 1:.2f}" y="{box[1] - 1.1:.2f}">{_e(row.label)}</text>')
    out.append("</g>")
    for i, gap in enumerate(page.image_gaps, 1):
        out.append(f'<a href="#i{i}">{_rect(gap.box, "g-image", f"IMAGE GAP I{i}: {gap.note}")}</a>')
        out.append(f'<text class="gl" x="{gap.box[0] + 2:.2f}" y="{gap.box[1] + 8:.2f}">IMG GAP I{i}</text>')
    for i, gap in enumerate(page.text_gaps, 1):
        if not gap.withheld:
            title = f"TEXT GAP G{i}: {gap.count} word(s), {gap.lines} line(s)\n{gap.snippet}"
            out.append(f'<a href="#g{i}">{_rect(gap.box, "g-text", title)}</a>')
        out.append(f'<text class="gl" x="{gap.box[0]:.2f}" y="{gap.box[1] - 1.5:.2f}">GAP G{i}</text>')
    out.append("</g></svg>")
    return "".join(out)


def _legend(page: _Page, pdf_given: bool) -> str:
    counts = Counter(row.state for row in page.rows)
    items = []
    for state in _order(counts):
        n = counts.get(state, 0)
        items.append(
            f'<span class="{"zero" if not n else ""}">{_swatch("b " + _css_class(state))}'
            f"{_e(STATE_LABEL[state])}: {n}</span>"
        )
    if pdf_given:
        for css, label, n in (
            ("g-text", TEXT_GAP_LABEL, len(page.text_gaps)),
            ("g-image", IMAGE_GAP_LABEL, len(page.image_gaps)),
            ("g-repeated", REPEATED_LABEL, sum(m.count for m in page.repeated)),
        ):
            items.append(f'<span class="{"zero" if not n else ""}">{_swatch(css)}{_e(label)}: {n}</span>')
    for css, label, n in (
        ("t-title", TITLE_LABEL, sum(1 for m in page.titles if m.css == "t-title")),
        ("t-missed", MISSED_LABEL, len(page.missed)),
        ("t-bold", BOLD_LABEL, len(page.emphasis)),
        *((f"p-{role}", label, sum(1 for m in page.parts if m.css == f"p-{role}")) for role, label in PART_LABELS.items()),
        *(
            (f"m-{role}", label, sum(1 for m in page.model if m.css == f"m-{role}"))
            for role, label in MODEL_LABELS.items()
            if page.model
        ),
    ):
        items.append(f'<span class="{"zero" if not n else ""}">{_swatch(css)}{_e(label)}: {n}</span>')
    for css, label, n in (("gr", GRID_LABEL, page.tables_drawn), ("u-use", USE_LABEL, page.uses_found)):
        items.append(
            f'<span class="{"zero" if not n else ""}"><svg class="sw" viewBox="0 0 30 14">'
            f'<line class="{css}" x1="2" y1="7" x2="28" y2="7"/></svg>{_e(label)}: {n}</span>'
        )
    flagged = sum(1 for row in page.rows if row.bad)
    items.append(
        f'<span class="{"zero" if not flagged else ""}"><span class="flag">!</span>{_e(FLAG_LABEL)}: {flagged}</span>'
    )
    return '<div class="legend">' + "".join(items) + "</div>"


def _block_table(page: _Page) -> str:
    head = (
        "<tr><th>#</th><th>block</th><th>label</th><th>kind</th><th>state</th><th>entry</th>"
        "<th>x, top, w, h (pt)</th><th>chars</th><th>words</th>"
        '<th title="box height over the body line height of the book profile; blank where that means nothing">'
        "lines (est.)</th><th>shape</th><th>image</th><th>undecodable</th><th>tags</th>"
        "<th>snippet (40 max)</th></tr>"
    )
    body = []
    for row in page.rows:
        where = "; ".join(f"{b[0]:.1f}, {b[1]:.1f}, {b[2] - b[0]:.1f}, {b[3] - b[1]:.1f}" for b in row.boxes)
        if row.elsewhere:
            where += f" (also p. {_ranges(row.elsewhere)})"
        text_like = row.block.label not in ("picture", "table")
        bad = f'<span class="flag">! {row.bad}</span>' if row.bad else "0" if row.block.label != "picture" else ""
        loud = row.state in (UNCLAIMED, INSTANCE_ONLY, MISSING) or row.bad
        body.append(
            f'<tr id="r{row.n}"{' class="loud"' if loud else ""}><td class="num">{row.n}</td><td>{_e(row.block.id)}</td>'
            f"<td>{_e(row.block.label)}</td><td>{_e(row.kind)}</td>"
            f"<td>{_swatch('b ' + _css_class(row.state))} {_e(STATE_SHORT[row.state])}</td>"
            f"<td>{_e(row.owner)}</td><td>{_e(where)}</td>"
            f'<td class="num">{row.chars if text_like else ""}</td><td class="num">{row.words if text_like else ""}</td>'
            f'<td class="num">{row.lines if row.lines is not None else ""}</td>'
            f"<td>{_e(row.shape)}</td><td class=\"wrap-ok\">{_e(row.image)}</td><td>{bad}</td>"
            f'<td class="tags">{"<br>".join(_e(tag) for tag in row.tags)}</td>'
            f"<td>{_e(row.snippet) if row.state != MASKED else '(masked)'}</td></tr>"
        )
    return "<table>" + head + "".join(body) + "</table>"


def _gap_tables(page: _Page) -> str:
    out = []
    if page.text_gaps:
        withheld = "(withheld: furniture missed on this page)"
        rows = "".join(
            f'<tr id="g{i}" class="loud"><td>G{i}</td><td>{_e(_box_text(g.box))}</td><td class="num">{g.count}</td>'
            f'<td class="num">{g.lines}</td><td>{withheld if g.withheld else _e(g.snippet)}</td></tr>'
            for i, g in enumerate(page.text_gaps, 1)
        )
        out.append(
            "<h2>Text gaps</h2><table><tr><th>gap</th><th>box x0, top, x1, bottom (pt)</th><th>words</th>"
            f"<th>lines</th><th>snippet (40 max)</th></tr>{rows}</table>"
        )
    if page.image_gaps:
        rows = "".join(
            f'<tr id="i{i}" class="loud"><td>I{i}</td><td>{_e(_box_text(g.box))}</td><td class="num">{g.count}</td>'
            f"<td>{_e(g.note)}</td></tr>"
            for i, g in enumerate(page.image_gaps, 1)
        )
        out.append(
            "<h2>Image gaps</h2><table><tr><th>gap</th><th>box x0, top, x1, bottom (pt)</th><th>images</th>"
            f"<th>pixels, resolution, and any block it lies under</th></tr>{rows}</table>"
        )
    if page.repeated:
        rows = "".join(
            f'<tr><td>{_e(_box_text(m.box))}</td><td class="num">{m.count}</td><td>{_e(m.note)}</td></tr>'
            for m in page.repeated
        )
        out.append(
            "<h2>Repeated images (page decoration, no picture block)</h2><table><tr>"
            f"<th>box x0, top, x1, bottom (pt)</th><th>images</th><th>pixels, resolution</th></tr>{rows}</table>"
        )
    return "".join(out)


def _gap_banner(page: _Page, pdf_given: bool) -> str:
    if not pdf_given:
        return (
            '<p class="warn">Gaps NOT checked: no PDF was given. The blocks are drawn on a blank page; '
            "nothing here says the page prints nothing else.</p>"
        )
    if not page.checked:
        return (
            f'<p class="warn">Gaps NOT checked on this page: {_e(page.unchecked_reason)}. The page image is left '
            "out, because masks could not be placed on it; the blocks are drawn on a blank page.</p>"
        )
    found = len(page.text_gaps) + len(page.image_gaps)
    return (
        f'<p class="{"warn" if found else "ok"}">Gaps checked: {page.text_words} text-layer word(s) and '
        f"{page.image_objects} image object(s) compared with the blocks; {len(page.text_gaps)} text gap(s), "
        f"{len(page.image_gaps)} image gap(s), {sum(m.count for m in page.repeated)} repeated image(s), "
        f"{page.small_images} image(s) under {IMAGE_MIN_SIDE:g} pt ignored. Vector artwork is not checked.</p>"
    )


def _marks_banner(page: _Page, pdf_given: bool, docling_given: bool) -> str:
    """What the title, use, and grid layers drew on this page and what they
    could not. A layer that had no source says so; it never reads as a page
    with nothing to draw."""
    if pdf_given and page.checked:
        text = (
            f"Terms and run-in labels located in the PDF text layer: {page.titles_found} of {page.titles_wanted}. "
            f"Uses located: {page.uses_found} of {page.uses_wanted}. Bold keyword runs marked: {len(page.emphasis)}. "
            f"Rule parts located: {page.parts_found} of {page.parts_wanted} (hover an effect, a value, a term, or a reference for its parse)."
            + (
                f" Parts a model located, each quote found again in its block: {page.model_found} of {page.model_parts} "
                "(dashed outlines; hover an outline's edge for the model and how it meets the local reading)."
                if page.model_parts
                else ""
            )
        )
    else:
        why = "no PDF was given" if not pdf_given else "this page could not be compared with the PDF"
        text = (
            f"Terms, run-in labels ({page.titles_wanted}), uses ({page.uses_wanted}), rule parts ({page.parts_wanted}) and bold keywords NOT located: {why}. "
            "Headings and table headers are still drawn."
        )
    if docling_given:
        tables = f"Table grids drawn: {page.tables_drawn} of {page.tables}."
    else:
        tables = f"Table grids NOT drawn ({page.tables} table(s)): the saved Docling document was not given."
    if page.value_lists:
        tables += (
            f" Lists of labelled values: {page.value_lists}; "
            f"label | value line placed from the PDF text layer: {page.value_splits}."
        )
    short = (
        page.titles_found < page.titles_wanted
        or page.uses_found < page.uses_wanted
        or page.tables_drawn < page.tables
        or page.value_splits < page.value_lists
        or page.missed
    )
    missed = f" Openings the layout shows that no entry holds: {len(page.missed)}." if page.missed else ""
    return f'<p class="{"warn" if short else "ok"}">{_e(text)} {_e(tables)}{_e(missed)}</p>'


def _file(page: int, ext: str) -> str:
    return f"page-{page:04d}.{ext}"


_LAYERS = (
    ("l-fill", "block colours"),
    ("l-title", "titles"),
    ("l-grid", "table grids"),
    ("l-bold", "bold keywords"),
    ("l-parts", "rule parts"),
    ("l-model", "model parts"),
    ("l-uses", "uses"),
    ("l-tags", "tag labels"),
)


def _page_html(
    cal: Calibration,
    page: _Page,
    tagged: bool,
    pdf_given: bool,
    before: int | None,
    after: int | None,
    docling_given: bool = False,
) -> str:
    nav = ['<a href="index.html">index</a>']
    if before is not None:
        nav.append(f'<a href="{_file(before, "html")}">previous (p. {before})</a>')
    if after is not None:
        nav.append(f'<a href="{_file(after, "html")}">next (p. {after})</a>')
    title = f"{cal.book.book} p. {page.page} audit"
    asked = (
        "drawn from the source document: a colour says what it did with the block"
        if any(row.state.startswith(f"{SOURCE}:") for row in page.rows)
        else "sent to a model (tagged)"
        if tagged
        else "NOT sent to a model: its blocks read page not tagged, never unclaimed"
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>"
        f"<h1>{_e(cal.book.book)}: PDF page {page.page} (folio {cal.folio(page.page)})</h1>"
        f"<p>{' | '.join(nav)}</p>"
        f"<p>Extraction {_e(cal.book.extraction_id)}. This page was {asked}. {len(page.rows)} block(s).</p>"
        f"{_gap_banner(page, pdf_given)}{_marks_banner(page, pdf_given, docling_given)}"
        "<p>Hover a block for its tags; the block table lists them. Layers:</p>"
        '<input type="checkbox" id="hide"> <label for="hide">hide the overlay (masks stay)</label>'
        + "".join(
            f'<input type="checkbox" id="{ident}" checked> <label for="{ident}">{_e(name)}</label>'
            for ident, name in _LAYERS
        )
        +
        f'<div class="wrap"><div class="sheet">{_page_svg(page)}</div>'
        f'<div class="side">{_legend(page, pdf_given)}{_gap_tables(page)}'
        f"<h2>Blocks</h2>{_block_table(page)}</div></div></body></html>\n"
    )


def _index_html(
    report: AuditReport,
    furniture: Sequence[tuple[str, int, int, str]],
    repeated: Sequence[tuple[str, str, int]],
) -> str:
    order = sorted(report.pages, key=lambda p: (not p.needs_look, p.page))
    named = _order(report.states)
    shown = [s for s in named if any(p.states.get(s) for p in report.pages)]
    head = (
        "<tr><th>page</th><th>needs a look</th><th>blocks</th>"
        + "".join(f"<th>{_e(s)}</th>" for s in shown)
        + "<th>text gaps</th><th>image gaps</th><th>repeated images</th><th>flagged</th>"
        "<th>openings with no entry</th><th>titles located</th><th>table grids</th><th>gap check</th></tr>"
    )
    rows = []
    for p in order:
        cells = "".join(f'<td class="num">{p.states.get(s, 0) or ""}</td>' for s in shown)
        check = "checked" if p.gaps_checked else "NOT checked" + (f": {p.unchecked_reason}" if p.unchecked_reason else "")
        rows.append(
            f'<tr{' class="loud"' if p.needs_look else ""}><td><a href="{_e(p.file)}">p. {p.page}</a></td>'
            f"<td>{_e('; '.join(p.needs_look)) if p.needs_look else ''}</td>"
            f'<td class="num">{p.blocks}</td>{cells}'
            f'<td class="num">{len(p.text_gaps) or ""}</td><td class="num">{len(p.image_gaps) or ""}</td>'
            f'<td class="num">{p.repeated_images or ""}</td><td class="num">{len(p.flagged) or ""}</td>'
            f'<td class="num">{len(p.missed_openings) or ""}</td>'
            f'<td class="num">{p.titles_found} of {p.titles_wanted}</td>'
            f'<td class="num">{p.tables_drawn} of {p.tables}</td>'
            f"<td>{_e(check)}</td></tr>"
        )
    totals = ", ".join(f"{report.states[s]} {s}" for s in named if report.states.get(s)) or "none"
    furniture_rows = "".join(
        f'<tr><td class="num">{i}</td><td class="num">{pages}</td><td class="num">{blocks}</td><td>{_e(snip)}</td></tr>'
        for i, (_, pages, blocks, snip) in enumerate(furniture, 1)
    )
    repeated_rows = "".join(
        f'<tr><td>{_e(digest)}</td><td>{_e(what)}</td><td class="num">{pages}</td></tr>' for digest, what, pages in repeated
    )
    look = [p.page for p in report.pages if p.needs_look]
    status = report.gap_status[0].upper() + report.gap_status[1:]
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{_e(report.book)} audit</title><style>{_CSS}</style></head><body>"
        f"<h1>Visual audit: {_e(report.book)}</h1>"
        f"<p>Extraction {_e(report.extraction)}. Prompt version: {_e(report.prompt_version or 'not given')}. "
        f"Pages rendered: {report.pages_rendered} ({_e(_ranges(p.page for p in report.pages) or 'none')}). "
        f"Pages tagged: {_e(_ranges(report.tagged_pages) or 'none')}.</p>"
        f'<p class="{"ok" if report.gaps_checked else "warn"}">{_e(status)}.</p>'
        f"<p>Layers: {_e(report.marks_status)}.</p>"
        f"<p>Gap rule: {_e(report.gap_rule)}.</p>"
        f"<p>Totals: {report.blocks} block(s): {_e(totals)}. {len(report.text_gaps)} text gap(s), "
        f"{len(report.image_gaps)} image gap(s), {len(report.flagged)} flagged block(s). "
        f"Pages that need a look: {_e(_ranges(look) or 'none')}.</p>"
        + "".join(f"<p>{_e(n)}</p>" for n in report.notes)
        + "<h2>Masked text, listed once</h2>"
        "<p>Furniture and recorded skips are painted over on every page and printed nowhere else. "
        "A class is one text once folded, digits ignored.</p>"
        + (
            "<table><tr><th>class</th><th>pages</th><th>blocks</th><th>snippet (40 max)</th></tr>"
            f"{furniture_rows}</table>"
            if furniture
            else "<p>No furniture or skipped blocks in this extraction.</p>"
        )
        + (
            "<h2>Repeated images, listed once</h2><p>Images on two or more extracted pages that no picture block "
            "covers: page decoration. Drawn dotted on each page, not counted as gaps.</p>"
            f"<table><tr><th>image</th><th>pixels</th><th>pages</th></tr>{repeated_rows}</table>"
            if repeated
            else ""
        )
        + "<h2>Pages</h2><p>Pages that need a look come first.</p>"
        f"<table>{head}{''.join(rows)}</table></body></html>\n"
    )


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def _furniture_classes(cal: Calibration) -> list[tuple[str, int, int, str]]:
    """(class, pages, blocks, snippet) for each distinct masked text in the
    extraction, in first-seen order."""
    seen: dict[str, tuple[set[int], int, str]] = {}
    for block in cal.book.blocks:
        if cal.kind(block) not in ("furniture", "skip") or block.label == "picture":
            continue
        key = furniture_class(block.text)
        pages, count, snip = seen.get(key, (set(), 0, textnorm.snippet(block.text)))
        pages.update(s.page for s in block.spans)
        seen[key] = (pages, count + 1, snip)
    return [(key, len(pages), count, snip) for key, (pages, count, snip) in seen.items()]


def read_inks(
    pdf_path: str | os.PathLike[str], page_sizes: Mapping[int, tuple[float, float]], wanted: Container[str]
) -> tuple[dict[int, list[tuple[Box, str, str]]], dict[int, str]]:
    """(page -> each character of `wanted` on it with its box and ink, page ->
    why the page could not be read): the source PDF's text layer, for the
    pages the extraction holds. A page whose coordinates cannot be compared
    with the extraction's is not read, so no ink is placed from it."""
    pdf = _Pdf(pdf_path)
    try:
        inked: dict[int, list[tuple[Box, str, str]]] = {}
        unusable: dict[int, str] = {}
        for page in sorted(page_sizes):
            why = "the PDF has no such page" if page > pdf.page_count else pdf.unusable(page, page_sizes[page])
            if why:
                unusable[page] = why
                continue
            found = pdf.inked(page, page_sizes[page][1], wanted)
            if found:
                inked[page] = found
        return inked, unusable
    finally:
        pdf.close()


def write_audit(
    cal: Calibration,
    result: BuildResult,
    tagged_pages: Iterable[int],
    out_dir: str | os.PathLike[str],
    *,
    pdf_path: str | os.PathLike[str] | None = None,
    pages: Iterable[int] | None = None,
    scale: float = 2.0,
    prompt_version: str | None = None,
    docling: Mapping | None = None,
    model_runs: Sequence[modelparts.Run] = (),
    placed: Mapping[str, Placed] | None = None,
    jpeg: int | None = None,
    repo_root: Path = paths.REPO_ROOT,
) -> AuditReport:
    """Write the visual audit package for one book and return what it found.

    `cal` is the book's blocks read through its profile. `result` is a
    `pipeline.BuildResult`; only its `entries` and `instances` are read, so
    any object with those two attributes serves.
    `tagged_pages` are the PDF pages that were sent to a model: a block on any
    other page has the state `untagged`, never `unclaimed`.

    `out_dir` receives `index.html`, `page-NNNN.html`, and, with a PDF,
    `page-NNNN.png`. It holds page images and snippets of book text, so a
    directory inside the repository is refused before anything is created.

    `pdf_path` is the source PDF. With it, each page is rendered at `scale`
    pixels per point and compared with the blocks (see the module docstring
    for the rules). It must be the extracted book: a different page count or
    title is refused. Without it nothing is compared, the blocks are drawn on
    a blank page, and the report and every file say that gaps were not
    checked.

    `pages` limits the audit to those PDF pages; each must be a page of the
    extraction. The default is every page the extraction holds, which for a
    page-range pilot is the pilot's pages.

    `prompt_version` is printed in the index header when given.

    `docling` is the saved Docling document the blocks were made from. With
    it, each table is drawn with the lines between its rows and columns and
    its header cells as titles. A table whose saved box does not lie where
    its block does is drawn without them and counted. Without it no grid is
    drawn and every file says so.

    `placed` says where the source document put each block (D111). With it a
    block's colour, owner and tags are the source document's and not the
    build's; a block it does not name is drawn as missing, the loudest state.

    `jpeg` writes page images as JPEGs of that quality instead of PNGs.
    """
    out = Path(out_dir).expanduser().resolve()
    if paths._in_repo(out, repo_root):
        raise paths.DataDirError(f"audit directory must be outside the repository ({repo_root})")
    if scale <= 0:
        raise AuditError(f"scale must be positive, got {scale!r}")

    book = cal.book
    tagged = set(tagged_pages)
    wanted = sorted(book.page_sizes) if pages is None else sorted(set(pages))
    strangers = [p for p in wanted if p not in book.page_sizes]
    if strangers:
        raise AuditError(f"page(s) {_ranges(strangers)} are not in the extraction of {book.book!r}")

    entries: Sequence[Entry] = tuple(result.entries)
    instances: Sequence[Instance] = tuple(result.instances)
    states = block_states(cal, entries, instances, tagged)
    if placed is not None:
        placed = {b.id: placed.get(b.id, Placed(MISSING, label="MISSING")) for b in book.blocks}
        states = {i: MASKED if state == MASKED else placed[i].state for i, state in states.items()}
    entries_of: dict[str, list[str]] = {}
    for entry in entries:
        for block_id in (*entry.block_ids, *(a.block_id for a in entry.attachments)):
            if entry.entry_id not in entries_of.setdefault(block_id, []):
                entries_of[block_id].append(entry.entry_id)
    cited = Counter(i.block_id for i in instances)
    who = claims(cal, entries, instances, tagged, model_runs)
    grids = table_grids(docling, book.page_sizes) if docling is not None else {}

    classes = _furniture_classes(cal)
    class_keys = frozenset(key for key, *_ in classes)
    zone = [
        (s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom)
        for b in book.blocks
        if states[b.id] == MASKED
        for s in b.spans
    ]

    pdf: _Pdf | None = None
    notes: list[str] = []
    repeated_list: list[tuple[str, str, int]] = []
    built: list[_Page] = []
    try:
        images_by_page: dict[int, list[_Image]] = {}
        unusable: dict[int, str] = {}
        repeated_digests: frozenset[str] = frozenset()
        seen_on: dict[str, set[int]] = {}
        what: dict[str, str] = {}
        if pdf_path is not None:
            pdf = _Pdf(pdf_path)
            if pdf.page_count != book.fingerprint.page_count or pdf.title != book.fingerprint.title:
                raise AuditError(
                    f"the PDF is not the one {book.book!r} was extracted from: it has {pdf.page_count} page(s) "
                    f"and the extraction's fingerprint has {book.fingerprint.page_count}, or their titles differ"
                )
            # Repetition is judged over every extracted page, not only the
            # ones rendered, so one page audited alone still knows decoration.
            for p in sorted(book.page_sizes):
                unusable[p] = pdf.unusable(p, book.page_sizes[p])
                if unusable[p]:
                    continue
                images_by_page[p] = pdf.images(p, book.page_sizes[p][1])
                for image in images_by_page[p]:
                    seen_on.setdefault(image.digest, set()).add(p)
                    what.setdefault(image.digest, f"{image.px[0]}x{image.px[1]} px")
            repeated_digests = frozenset(d for d, on in seen_on.items() if len(on) >= REPEAT_PAGES)
            if len(book.page_sizes) < REPEAT_PAGES:
                notes.append("one extracted page: no image can be told as repeated decoration, so each is an image gap")

        out.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        counted_parts: set[tuple[str, int]] = set()
        for p in wanted:
            images = images_by_page.get(p) if pdf is not None else None
            why_not = "no PDF" if pdf is None else "the PDF page cannot be compared"
            page = _Page(
                page=p, size=book.page_sizes[p], rows=_rows(cal, p, states, entries_of, cited, images, why_not, who, placed)
            )
            page.masks = [box for row in page.rows if row.state == MASKED for box in row.boxes]
            words: list[Word] | None = None
            bold: list[Box] = []
            if pdf is not None:
                page.unchecked_reason = unusable[p]
                page.checked = not unusable[p]
                if page.checked:
                    styled = pdf.styled_words(p, page.size[1])
                    words = [(box, text) for box, text, _ in styled]
                    bold = [box for box, _, heavy in styled if heavy]
                    _find_gaps(page, words, images or [], repeated_digests, zone, class_keys)
                    used.update(im.digest for im in images or [] if im.digest in repeated_digests)
                    page.png = _file(p, "png" if jpeg is None else "jpg")
                    pdf.render(p, scale, page.masks, out / page.png, jpeg)
            if page.png is None:
                # No image for a page that was not compared: masks placed by
                # coordinates that do not fit it would hide nothing. An image
                # left by an earlier run would be shown by nothing, so it goes.
                for ext in ("png", "jpg"):
                    (out / _file(p, ext)).unlink(missing_ok=True)
            _mark_page(page, who, grids, words, bold, counted_parts)
            built.append(page)
        if pdf is not None:
            repeated_list = sorted((d, what[d], len(seen_on[d])) for d in repeated_digests if d in used)
    finally:
        if pdf is not None:
            pdf.close()

    audits: list[PageAudit] = []
    for i, page in enumerate(built):
        before = built[i - 1].page if i else None
        after = built[i + 1].page if i + 1 < len(built) else None
        _write_text(
            out / _file(page.page, "html"),
            _page_html(cal, page, page.page in tagged, pdf_path is not None, before, after, docling is not None),
        )
        audits.append(
            PageAudit(
                page=page.page,
                file=_file(page.page, "html"),
                blocks=len(page.rows),
                states=dict(Counter(row.state for row in page.rows)),
                flagged=tuple(row.block.id for row in page.rows if row.bad),
                gaps_checked=page.checked,
                unchecked_reason=page.unchecked_reason if pdf_path is not None else "no PDF was given",
                text_words=page.text_words,
                text_gaps=tuple(page.text_gaps),
                image_objects=page.image_objects,
                image_gaps=tuple(page.image_gaps),
                repeated_images=sum(m.count for m in page.repeated),
                small_images=page.small_images,
                titles_wanted=page.titles_wanted,
                titles_found=page.titles_found,
                uses_wanted=page.uses_wanted,
                uses_found=page.uses_found,
                missed_openings=tuple(page.missed),
                tables=page.tables,
                tables_drawn=page.tables_drawn,
                value_lists=page.value_lists,
                value_splits=page.value_splits,
                bold_runs=len(page.emphasis),
                parts_wanted=page.parts_wanted,
                parts_found=page.parts_found,
                model_parts=page.model_parts,
                model_found=page.model_found,
                model_agreement=dict(page.model_agreement),
                model_local=(page.model_uncovered, page.model_local),
            )
        )

    drawn = {row.block.id: row.state for page in built for row in page.rows}
    report = AuditReport(
        book=book.book,
        extraction=book.extraction_id,
        prompt_version=prompt_version,
        out_dir=str(out),
        tagged_pages=tuple(sorted(tagged)),
        pages=tuple(audits),
        blocks=len(drawn),
        states=dict(Counter(drawn.values())),
        pdf_given=pdf_path is not None,
        gap_rule=GAP_RULE,
        furniture_classes=len(classes),
        repeated_image_classes=len(repeated_list),
        notes=tuple(notes),
        docling_given=docling is not None,
        keywords=tuple(sorted(who.vocabulary.keywords().items(), key=lambda item: (-item[1], item[0]))),
        units=len(who.vocabulary.units),
        model_runs=tuple(
            (
                run.model,
                sum(1 for p in run.pages if p.error is None),
                sum(p.claimed for p in run.pages),
                sum(len(p.parts) for p in run.pages),
            )
            for run in model_runs
        ),
        model_dropped=dict(sum((Counter(p.dropped) for run in model_runs for p in run.pages), Counter())),
        model_terms=len(who.vocabulary.located),
    )
    _write_text(out / "index.html", _index_html(report, classes, repeated_list))
    return report
