"""Per-book calibration learned from the book's own blocks.

Docling's export carries boxes, labels, and text, but no font face or size, so
every value here is inferred from geometry and repetition. Nothing is a global
constant: the only fixed numbers are ratios and shape tests (listed in
`THRESHOLDS`), each of which scales with a measurement taken from the book.

`learn_profile` returns the `BookProfile`; `learn_report` returns the evidence
behind each value (sample sizes, chosen value, fallbacks fired) as numbers and
at most 40-character snippets. Both are deterministic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median

from . import textnorm
from .calibration import Calibration
from .models import Block, BookBlocks, BookProfile

BODY_LABELS = ("text", "list_item")
HEADING_LABELS = ("section_header", "title")
_DOCLING_FURNITURE_LABELS = ("page_header", "page_footer")

# Every fixed number in this module. All are ratios of a measurement or shape
# tests; none is a distance in points tuned on one book.
THRESHOLDS = {
    "char_advance": 0.42,  # mean character advance as a share of the leading (text density)
    "step_heights": 12,  # the commonest distinct block heights whose differences are tried as the leading
    "step_window": (0.6, 1.6),  # a leading must lie within this band of the density estimate
    "step_tol": 0.10,  # a block fits when its height is within 0.10 x leading of the progression
    "step_min_share": 0.40,  # a leading must explain 40% of body blocks, else the estimate stands
    "display_ratio": 1.15,  # a heading is display-sized above 1.15 x the body line
    "heading_floor_fallback": 1.35,  # floor = 1.35 x body line when no headings teach it
    "heading_floor_min": 1.10,  # floor never below 1.10 x body line
    "pitch_min_samples": 5,  # fewer body-to-body gaps than this: fall back
    "pitch_ratio": 1.5,  # break >= 1.5 x the typical paragraph gap
    "pitch_line_share": 0.5,  # ... and >= typical gap + half a body line
    "pitch_fallback": 2.0,  # break = 2 x body line when gaps cannot be measured
    "band_vertical": 0.10,  # top / bottom margin band: outer 10% of page height
    "band_side": 0.08,  # side margin band (tabs): outer 8% of page width
    "furniture_height_lines": 3.0,  # a running line is at most 3 body lines tall
    "furniture_pages_per_parity": 24,  # pages sampled per parity
    "furniture_min_pages": 3,  # a line must repeat on 3 sampled pages of its parity
    "furniture_x_tol": 0.02,  # same position: within 2% of page width ...
    "furniture_y_tol": 0.01,  # ... and 1% of page height
    "aside_share": 0.15,  # a second line height needs 15% of body blocks
    "aside_distinct": 0.10,  # and differs from the body leading by more than 10%
    "folio_min_pages": 3,  # an offset must be printed on 3 pages
    "folio_share": 0.80,  # ... and on 80% of the pages that print a number in the margin
}
_T = THRESHOLDS

AUTHORED = ("glyph_names", "glyph_signs", "glyph_letters", "codes", "leader_run", "ink_names", "unread_pages")
"""Fields of a profile no learner fills, that name characters, inks, or pages of the PDF: they outlive an extraction."""

AUTHORED_BY_BLOCK = ("overrides", "apart_ids", "join_ids", "fuse_ids", "fuse_wide_ids", "fuse_header_rows", "unfused_ids", "split_rows", "turned_ids")
"""Fields no learner fills that name blocks: they hold for the extraction they were written from, and go to another with the blocks that are unchanged there (`carry`)."""

_DIGITS = re.compile(r"[0-9]+")
_NUMBER = re.compile(r"[0-9]{1,4}")


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def learn_profile(book: BookBlocks) -> BookProfile:
    """Learn a book's calibration from its own blocks. What names a block or a
    character (`overrides` and the other rulings) stays empty: those are
    authored."""
    return _learn(book)[0]


def learn_report(book: BookBlocks) -> dict:
    """The evidence behind each learned value, as numbers and short snippets."""
    return _learn(book)[1]


def printed_offset(book: BookBlocks) -> tuple[int | None, int, int]:
    """(PDF page less the number printed on it, pages that print that, pages
    that print a number): read from the blocks in the top and bottom margin
    that hold a number and nothing else. None when too few pages print one or
    they do not agree, as in a pamphlet that prints none."""
    seen: dict[int, set[int]] = {}
    for b in book.blocks:
        if not _NUMBER.fullmatch(b.text.strip()):
            continue
        for s in b.spans:
            edge = _T["band_vertical"] * book.page_sizes[s.page][1]
            if s.bbox.bottom <= edge or s.bbox.top >= book.page_sizes[s.page][1] - edge:
                seen.setdefault(s.page, set()).add(s.page - int(b.text))
    votes = Counter(offset for offsets in seen.values() for offset in offsets)
    if not votes:
        return None, 0, 0
    offset, pages = min(votes.items(), key=lambda x: (-x[1], abs(x[0]), x[0]))
    sure = pages >= _T["folio_min_pages"] and pages >= _T["folio_share"] * len(seen)
    return (offset if sure else None), pages, len(seen)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _docling_furniture(b: Block) -> bool:
    return b.furniture or b.label in _DOCLING_FURNITURE_LABELS


def _fits(height: float, line: float, offset: float) -> bool:
    """True when the height sits on the progression `offset + k * line`."""
    r = (height - offset) % line
    return min(r, line - r) <= _T["step_tol"] * line + 1e-9


def _fold_key(text: str) -> str | None:
    """Folded text with digits removed, so page numbers match across pages.
    A line of digits only keys as '#'. Text with neither letters nor digits has
    no key (stray glyphs are never learned as furniture)."""
    folded = textnorm.fold(text)
    if not folded:
        return None
    stripped = _DIGITS.sub("", folded)
    if stripped:
        return stripped
    return "#"


# ---------------------------------------------------------------------------
# body line height
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sample:
    """One body block as the learner sees it: its first box and its text length."""

    height: float
    width: float
    chars: int
    whole: bool  # one box holds all the text, so box and text describe the same lines


def _sample_of(b: Block) -> _Sample:
    return _Sample(b.bbox.height, b.bbox.width, len(b.text), len(b.spans) == 1)


def _density_line(samples: list[_Sample]) -> float | None:
    """The leading as text density implies it. A block of `chars` characters in
    a box `width` by `height` has width * height / chars of area per character;
    a character advances about `char_advance` of the leading and is one leading
    tall, so that area is char_advance * leading squared. Good to a few tens of
    percent, which is enough to tell a leading from its half or its double."""
    est = [
        math.sqrt(x.width * x.height / (_T["char_advance"] * x.chars))
        for x in samples
        if x.whole and x.chars > 0 and x.width > 0 and x.height > 0
    ]
    return float(median(est)) if est else None


def _best_offset(heights: list[float], line: float) -> tuple[int, float]:
    """How many heights sit on one progression of step `line`, and its offset:
    the densest window of the allowed width on the circle of height mod line."""
    width = 2 * _T["step_tol"] * line
    rs = sorted(h % line for h in heights)
    n = len(rs)
    ring = rs + [r + line for r in rs]
    best_count, best_offset = 0, 0.0
    j = 0
    for i in range(n):
        j = max(j, i)
        while j + 1 < i + n and ring[j + 1] - ring[i] <= width + 1e-9:
            j += 1
        if j - i + 1 > best_count:
            best_count, best_offset = j - i + 1, ((ring[i] + ring[j]) / 2) % line
    return best_count, best_offset


def _body_line(samples: list[_Sample]) -> tuple[float, dict]:
    """The body leading and the evidence for it.

    Docling boxes a paragraph from the top of its first line to the bottom of
    its last, so a block of k lines is `k * leading - c` tall for a constant c.
    Heights are therefore not multiples of anything, but they do step by the
    leading. Text density fixes the scale (which rules out half and double the
    leading); the step between the commonest heights fixes the value."""
    info: dict = {"samples": len(samples), "fallback": None, "offset": 0.0}
    if not samples:
        info["fallback"] = "no body blocks: default 12.0"
        info["chosen"] = 12.0
        return 12.0, info
    heights = [x.height for x in samples]
    density = _density_line(samples)
    if density is None:
        value = float(median(heights))
        info["fallback"] = "no body block with text and area: median block height"
        info["chosen"] = round(value, 2)
        return value, info
    info["density_estimate"] = round(density, 2)

    counts: dict[float, int] = {}
    for h in heights:
        counts[round(h, 1)] = counts.get(round(h, 1), 0) + 1
    top = [h for h, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: _T["step_heights"]]]
    lo, hi = (r * density for r in _T["step_window"])
    steps = sorted({round(abs(a - b), 1) for a in top for b in top if a != b})
    steps = [c for c in steps if lo <= c <= hi]
    info["distinct_heights"] = len(counts)
    info["steps_tried"] = len(steps)

    best: tuple[int, float, float] | None = None
    for step in steps:
        count, offset = _best_offset(heights, step)
        if best is None or (count, step) > (best[0], best[1]):
            best = (count, step, offset)
    if best is None or best[0] < _T["step_min_share"] * len(heights):
        info["fallback"] = "block heights show no regular step: leading estimated from text density"
        info["chosen"] = round(density, 2)
        return density, info
    count, step, offset = best
    info["chosen"] = round(step, 2)
    info["offset"] = round(offset, 2)
    info["coverage"] = count
    return step, info


# ---------------------------------------------------------------------------
# furniture
# ---------------------------------------------------------------------------


_PICTURE_KEY = "<picture>"
_MIRROR = {"left": "right", "right": "left"}


@dataclass(frozen=True)
class _Cand:
    block: Block
    side: str
    key: str
    marked: bool  # Docling already marked it
    xtol: float
    ytol: float
    page_width: float

    def place(self, mirrored: bool) -> tuple[str, float]:
        """(side, x0) as a pass compares them. A mirrored pass reads an even
        page as its reflection, so a foot set at the outer edge of every
        page lands in one place."""
        if mirrored and self.block.page % 2 == 0:
            return _MIRROR.get(self.side, self.side), self.page_width - self.block.bbox.x1
        return self.side, self.block.bbox.x0

    def same_place(self, other: "_Cand", mirrored: bool) -> bool:
        (side, x0), (other_side, other_x0) = self.place(mirrored), other.place(mirrored)
        if side != other_side or abs(x0 - other_x0) > self.xtol:
            return False
        if abs(self.block.bbox.top - other.block.bbox.top) > self.ytol:
            return False
        if self.key != _PICTURE_KEY:
            return True
        # A picture has no text to match, so its size must match too.
        a, b = self.block.bbox, other.block.bbox
        return abs(a.width - b.width) <= self.xtol and abs(a.height - b.height) <= self.ytol


def _side(b: Block, w: float, h: float, body_line: float) -> str | None:
    cy = (b.bbox.top + b.bbox.bottom) / 2
    if cy <= _T["band_vertical"] * h or cy >= (1 - _T["band_vertical"]) * h:
        if b.bbox.height > _T["furniture_height_lines"] * body_line:
            return None
        return "top" if cy <= h / 2 else "bottom"
    if b.bbox.x1 <= _T["band_side"] * w:
        return "left"
    if b.bbox.x0 >= (1 - _T["band_side"]) * w:
        return "right"
    return None


def _picture_side(b: Block, w: float, h: float) -> str | None:
    """The margin band a picture lies wholly inside, if any. A picture that
    reaches out of the band is artwork on the page, however often it repeats."""
    box = b.bbox
    if box.bottom <= _T["band_vertical"] * h:
        return "top"
    if box.top >= (1 - _T["band_vertical"]) * h:
        return "bottom"
    if box.x1 <= _T["band_side"] * w:
        return "left"
    if box.x0 >= (1 - _T["band_side"]) * w:
        return "right"
    return None


def _sample(pages: list[int]) -> list[int]:
    cap = _T["furniture_pages_per_parity"]
    if len(pages) <= cap:
        return pages
    idx = sorted({round(i * (len(pages) - 1) / (cap - 1)) for i in range(cap)})
    return [pages[i] for i in idx]


def _learn_furniture(book: BookBlocks, body_line: float) -> tuple[tuple[str, ...], dict]:
    report: dict = {"parity": {}, "fallback": None, "marked": 0}
    cands: list[_Cand] = []
    for b in book.blocks:
        if b.label == "table":
            continue
        size = book.page_sizes.get(b.page)
        if size is None:
            continue
        w, h = size
        if b.label == "picture":
            # An ornament or band that repeats in the margin: a folio device, a
            # running-head rule. It has no text, so it is known by place and size.
            side, key = _picture_side(b, w, h), _PICTURE_KEY
        else:
            side, key = _side(b, w, h, body_line), _fold_key(b.text)
        if side is None or key is None:
            continue
        cands.append(
            _Cand(b, side, key, _docling_furniture(b), _T["furniture_x_tol"] * w, _T["furniture_y_tol"] * h, w)
        )

    all_pages = sorted(set(book.page_sizes) | {b.page for b in book.blocks})
    ids: set[str] = set()
    passes: list[tuple[str, list[int], set[int], list[_Cand]]] = []
    sampled_all: set[int] = set()
    for parity in (1, 0):
        pages = [p for p in all_pages if p % 2 == parity]
        sampled = set(_sample(pages))
        sampled_all |= sampled
        passes.append(("odd" if parity else "even", pages, sampled, [c for c in cands if c.block.page % 2 == parity]))
    # A line set at one position on every page (a purchaser's watermark, a
    # centred folio) repeats across both parities. Mirrored lines fall into two
    # position clusters here, exactly as they do in their own parity's pass.
    passes.append(("both", all_pages, sampled_all, cands))
    # A foot set at the outer edge of every page sits left on one parity and
    # right on the other. Read with even pages reflected it is one place, so
    # a pilot of three pages can learn what each parity alone cannot.
    passes.append(("mirrored", all_pages, sampled_all, cands))
    for name, pages, sampled, pc in passes:
        mirrored = name == "mirrored"
        groups: dict[tuple[str, str], list[_Cand]] = {}
        for c in pc:
            if c.block.page in sampled:
                groups.setdefault((c.place(mirrored)[0], c.key), []).append(c)
        accepted = rejected = marked_by_docling = 0
        snippets: list[dict] = []
        anchors: list[_Cand] = []
        for (side, key), members in sorted(groups.items()):
            members.sort(key=lambda c: (c.block.bbox.top, c.place(mirrored)[1], c.block.page))
            clusters: list[list[_Cand]] = []
            for c in members:
                for cl in clusters:
                    if c.same_place(cl[0], mirrored):
                        cl.append(c)
                        break
                else:
                    clusters.append([c])
            for cl in clusters:
                support = len({c.block.page for c in cl})
                if support >= _T["furniture_min_pages"]:
                    accepted += 1
                    lead = cl[0]
                    anchors.append(lead)
                    if len(snippets) < 12:
                        from . import gates  # a purchaser's line is furniture too, and is never printed

                        marked = gates.holds_stamp_mark(lead.block.text)
                        shown = gates.NOT_SHOWN if marked else textnorm.snippet(lead.block.text)
                        snippets.append({"side": side, "support": support, "snippet": shown})
                else:
                    rejected += 1
        marked_here = 0
        for c in pc:
            for lead in anchors:
                if c.key == lead.key and c.same_place(lead, mirrored):
                    if c.marked:
                        marked_by_docling += 1
                    elif c.block.id not in ids:
                        ids.add(c.block.id)
                        marked_here += 1
                    break
        report["parity"][name] = {
            "pages": len(pages),
            "sampled": len(sampled),
            "candidates": len(pc),
            "groups_accepted": accepted,
            "groups_rejected": rejected,
            "blocks_marked": marked_here,
            "already_docling": marked_by_docling,
            "examples": snippets,
        }
    # Lettering printed inside a furniture picture (a folio number set in an
    # ornament) is part of that furniture.
    pictures = {b.id for b in book.blocks if b.label == "picture" and (b.id in ids or _docling_furniture(b))}
    inside = {b.id for b in book.blocks if b.parent_id in pictures and b.label != "picture" and not _docling_furniture(b)}
    report["pictures_marked"] = sum(1 for b in book.blocks if b.label == "picture" and b.id in ids)
    report["lettering_marked"] = len(inside - ids)
    ids |= inside
    # A margin picture that did not repeat stays a picture. Listed, because on
    # a short page range a real ornament can fall under the support floor.
    left = [c for c in cands if c.key == _PICTURE_KEY and not c.marked and c.block.id not in ids]
    report["margin_pictures_left"] = {"count": len(left), "pages": sorted({c.block.page for c in left})[:24]}
    order = {b.id: b.order for b in book.blocks}
    result = tuple(sorted(ids, key=lambda i: order[i]))
    report["marked"] = len(result)
    if not result:
        report["fallback"] = "nothing repeated: no furniture marked (no flat band)"
    return result, report


# ---------------------------------------------------------------------------
# headings, pitch, aside
# ---------------------------------------------------------------------------


def _heading_floor(book: BookBlocks, skip: frozenset[str], body_line: float) -> tuple[float, dict]:
    heights = [
        b.bbox.height
        for b in book.blocks
        if b.label in HEADING_LABELS and not _docling_furniture(b) and b.id not in skip and "\n" not in b.text
    ]
    display = [h for h in heights if h > _T["display_ratio"] * body_line]
    info: dict = {"labelled_headings": len(heights), "display_headings": len(display), "fallback": None}
    if not display:
        floor = _T["heading_floor_fallback"] * body_line
        info["fallback"] = f"no display-size labelled headings: {_T['heading_floor_fallback']} x body line"
    else:
        smallest = min(display)
        floor = max(body_line + 0.5 * (smallest - body_line), _T["heading_floor_min"] * body_line)
        info["smallest_display_height"] = round(smallest, 2)
    info["chosen"] = round(floor, 2)
    return floor, info


def _pitch_break(book: BookBlocks, cal: Calibration, skip: frozenset[str], body_line: float) -> tuple[float, dict]:
    seq = [b for b in sorted(book.blocks, key=lambda b: b.order) if not _docling_furniture(b) and b.id not in skip]
    gaps: list[float] = []
    for a, b in zip(seq, seq[1:]):
        if a.label not in BODY_LABELS or b.label not in BODY_LABELS:
            continue
        if a.page != b.page or b.bbox.top <= a.bbox.top:
            continue
        if min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0) <= 0:
            continue
        if cal.kind(a) != "body" or cal.kind(b) != "body":
            continue
        gap = b.bbox.top - a.bbox.bottom
        if gap >= 0:
            gaps.append(gap)
    info: dict = {"samples": len(gaps), "fallback": None}
    if len(gaps) < _T["pitch_min_samples"]:
        value = _T["pitch_fallback"] * body_line
        info["fallback"] = f"fewer than {_T['pitch_min_samples']} body gaps: {_T['pitch_fallback']} x body line"
    else:
        typical = float(median(gaps))
        value = max(_T["pitch_ratio"] * typical, typical + _T["pitch_line_share"] * body_line)
        info["typical_gap"] = round(typical, 2)
        info["gaps_at_or_above_break"] = sum(1 for g in gaps if g >= value)
    info["chosen"] = round(value, 2)
    return value, info


def _aside(
    book: BookBlocks, cal: Calibration, skip: frozenset[str], body_line: float, body_offset: float
) -> tuple[float | None, dict]:
    samples = [
        _sample_of(b)
        for b in book.blocks
        if b.label in BODY_LABELS and not _docling_furniture(b) and b.id not in skip and cal.kind(b) == "body"
    ]
    info: dict = {"samples": len(samples), "chosen": None}
    if not samples:
        return None, info
    need = max(2, math.ceil(_T["aside_share"] * len(samples)))
    # Blocks off the body's progression are set on some other leading; the
    # same reading, run on them alone, finds it.
    other = [x for x in samples if not _fits(x.height, body_line, body_offset)]
    if len(other) < need:
        return None, info
    value, sub = _body_line(other)
    if sub["fallback"] or sub["coverage"] < need or abs(value - body_line) <= _T["aside_distinct"] * body_line:
        return None, info
    info["chosen"] = round(value, 2)
    info["coverage"] = sub["coverage"]
    return value, info


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def _learn(book: BookBlocks) -> tuple[BookProfile, dict]:
    extraction = book.extraction_id

    def body_samples(skip: frozenset[str]) -> list[_Sample]:
        return [
            _sample_of(b)
            for b in book.blocks
            if b.label in BODY_LABELS and not _docling_furniture(b) and b.id not in skip
        ]

    # Pass 1: a provisional line height lets furniture be recognised by size;
    # pass 2 measures the body again with the learned furniture removed.
    provisional, _ = _body_line(body_samples(frozenset()))
    furniture, furniture_report = _learn_furniture(book, provisional)
    skip = frozenset(furniture)
    body, body_report = _body_line(body_samples(skip))
    floor, floor_report = _heading_floor(book, skip, body)
    offset, agree, numbered = printed_offset(book)

    def profile(pitch: float, aside: float | None) -> BookProfile:
        return BookProfile(
            book=book.book,
            extraction=extraction,
            fingerprint=book.fingerprint,
            body_line_height=round(body, 2),
            heading_floor=round(floor, 2),
            aside_line_height=None if aside is None else round(aside, 2),
            pitch_break=round(pitch, 2),
            furniture_ids=furniture,
            folio_offset=offset or 0,
        )

    # Pitch and aside are measured on what the consumer calls body, so a
    # provisional Calibration (whose pitch value is irrelevant to `kind`) filters.
    cal = Calibration(book, profile(_T["pitch_fallback"] * body, None))
    pitch, pitch_report = _pitch_break(book, cal, skip, body)
    aside, aside_report = _aside(book, cal, skip, body, body_report["offset"])
    final = profile(pitch, aside)

    notes = [
        f"{name}: {r['fallback']}"
        for name, r in (
            ("body_line_height", body_report),
            ("heading_floor", floor_report),
            ("pitch_break", pitch_report),
            ("furniture_ids", furniture_report),
        )
        if r.get("fallback")
    ]
    report = {
        "book": book.book,
        "blocks": len(book.blocks),
        "pages": len(book.page_sizes),
        "body_line_height": body_report,
        "heading_floor": floor_report,
        "pitch_break": pitch_report,
        "furniture_ids": furniture_report,
        "aside_line_height": aside_report,
        "folio_offset": {"value": offset or 0, "pages_agree": agree, "pages_numbered": numbered, **({} if offset is not None else {"fallback": "0: too few pages print a number, or they disagree"})},
        "notes": notes,
    }
    return final, report
