"""A layout as printed, compared with the book and corrected until it matches.

`booklayout.lay_out(as_printed=True)` places each piece from what the book
says of it: its page, column, baselines, line breaks and the edge of each
line's first letter. What the engine still sets otherwise (a line box's
leading, a font's metrics, a rounding) is found here by comparing the
written pages with the book's, line by line, and is given back to the next
layout as a correction of the piece that holds the line (`Correction`):
the tool converges on the printed page by itself, and the comparison it
ends with is its proof (`Compared`).
"""

from __future__ import annotations

import dataclasses
import difflib
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from . import booklayout, srd
from .calibration import Calibration
from .design import Design

EXACT = 2.0  # points a line may stand from where the book prints it and be where it prints it
SETTLED = 0.3  # points of correction below which a piece is left where it is
ROUNDS = 4  # layouts at most: the first, and as many corrected ones as still move a piece
SAME_LINE = 1.5  # points two pieces of a printed line may differ in their middles (a hung bullet and its text)
HUNG = 30.0  # points from one piece of a line to the next, at most, for them to be one line
LEAD = 4  # letters a piece hung before a line's text has at most (a bullet, a list's number); a longer one is a line of its own column
NEAR = 24.0  # points a line read the same may stand from the book's and be the book's line: further, it is another line of the same words
TRUSTED = 0.9  # share of a page's lines that must read the same for its pieces to be corrected from it


@dataclass(frozen=True)
class Line:
    """A line of a page: its words, the left edge of its first letter, and
    its baseline (named `middle` for where it stands down the page): what a
    layout as printed anchors a line to, which no font's ascent moves."""

    words: str
    left: float
    middle: float


@dataclass(frozen=True)
class PageScore:
    """One page of the book against the page laid out from it."""

    page: int
    book_lines: int
    built_lines: int
    same: int  # lines that read the same, in order
    dx_max: float
    dy_max: float
    spilled: int = 0  # pages the layout ran over onto after it
    tables: int = 0  # tables the book prints on it
    changed: bool = False  # a conversion set other pieces on it: its lines are not the book's to match

    @property
    def exact(self) -> bool:
        return self.same == self.book_lines == self.built_lines and self.dx_max <= EXACT and self.dy_max <= EXACT and not self.spilled

    @property
    def why(self) -> str:
        """What keeps the page from being exact, by what the comparison can
        tell: it ran over onto another page; a table on it (a table's cells
        are laid out by the layout's own rules); its lines read otherwise
        (the extraction's words, or a break); or its lines stand elsewhere."""
        if self.exact:
            return ""
        if self.changed:
            return "converted"
        if self.spilled:
            return "spill"
        if self.tables:
            return "table"
        if self.same < max(self.book_lines, self.built_lines):
            return "words"
        return "place"


@dataclass(frozen=True)
class Compared:
    """A written layout against the book: each page's score, and each piece's
    lines that read the same as the book's, top down, as (the line's middle
    as laid out, points right the book prints it, the book's middle), of the
    pages whose lines read the same as the book's but for a few and that
    spilled onto no other."""

    pages: tuple[PageScore, ...]
    offsets: Mapping[str, tuple[tuple[float, float, float], ...]] = field(default_factory=dict)
    differs: Mapping[int, tuple[tuple[str, str], ...]] = field(default_factory=dict)  # page -> ('book' or 'built', the line's words) of the lines that do not read the same

    @property
    def score(self) -> tuple[int, int, float]:
        """Better is larger: pages exact, lines the same, less offset."""
        same, _lines = self.lines
        return (self.exact, same, -sum(p.dy_max + p.dx_max for p in self.pages))

    @property
    def exact(self) -> int:
        return sum(1 for p in self.pages if p.exact)

    @property
    def lines(self) -> tuple[int, int]:
        """(lines that read the same, lines the book prints)."""
        return sum(p.same for p in self.pages), sum(p.book_lines for p in self.pages)

    def summary(self) -> dict[str, object]:
        same, lines = self.lines
        return {
            "pages": len(self.pages),
            "exact": self.exact,
            "lines_same": same,
            "lines": lines,
            "why": dict(Counter(p.why for p in self.pages if not p.exact)),
            "not_exact": [{"page": p.page, "why": p.why, "same": p.same, "book": p.book_lines, "built": p.built_lines, "dx": p.dx_max, "dy": p.dy_max} for p in self.pages if not p.exact][:40],
        }


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def lines_of(page, keep: Callable[[float, float], bool]) -> list[Line]:
    """The lines of a PyMuPDF page whose middle `keep` takes, column by column
    and down: the pieces of one printed line (a bullet hung before its text)
    joined into one."""
    found = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            chars = [c for s in line["spans"] for c in s["chars"]]
            inked = [c for c in chars if not c["c"].isspace()]
            if not inked:
                continue
            x0, y0, x1, y1 = line["bbox"]
            left = inked[0]["bbox"][0]  # the first letter's edge: room set by spaces is no part of the line
            if keep((left + x1) / 2, (y0 + y1) / 2):
                found.append((_norm("".join(c["c"] for c in chars)), left, line["spans"][0]["origin"][1], inked[-1]["bbox"][2]))
    found.sort(key=lambda f: (round(f[2]), f[1]))
    joined: list[list] = []
    for words, left, middle, right in found:
        if joined and abs(joined[-1][2] - middle) <= SAME_LINE and 0 <= left - joined[-1][3] < HUNG and len(joined[-1][0]) <= LEAD:
            joined[-1][0] += " " + words
            joined[-1][3] = right
        else:
            joined.append([words, left, middle, right])
    lines = [Line(_norm(w), round(left, 2), round(middle, 2)) for w, left, middle, _r in joined]
    return sorted(lines, key=lambda line: (round(line.left / 100), line.middle))


def compare(cal: Calibration, design: Design, book_pdf: Path, built: booklayout.Built, nodes: Sequence[srd.Node], *, changed: Collection[int] = (), dropped: Collection[int] = ()) -> Compared:
    """Each book page the layout was made from against the page laid out
    from it (after any page spilled before it, less the pages `dropped`),
    inside the frame; and each piece's lines that read the same, by where
    the layout put the piece. A page `changed` by a conversion is scored and
    named so, and corrects nothing."""
    dropped = set(dropped)
    import pymupdf

    pages = sorted({n.page for n in nodes} - dropped)
    if not pages:
        return Compared(())
    first = pages[0]
    ids = {n.block_id for n in nodes}
    spill = dict(built.layout.spill)
    by_page: dict[int, list[srd.Position]] = {}
    for p in built.layout.positions:
        by_page.setdefault(p.page, []).append(p)
    scores, offsets, differs = [], {}, {}
    with pymupdf.open(str(book_pdf)) as book, pymupdf.open(str(built.out)) as written:
        for page in range(first, pages[-1] + 1):
            if page in dropped:
                continue
            boxes = [s.bbox for b in cal.book.blocks if b.id in ids for s in b.spans if s.page == page]
            frame = design.frame(cal.folio(page) % 2)
            in_frame = lambda y, f=frame: f[1] - 3 <= y <= f[3] + 3  # noqa: E731  (the folio and running head are the dressing's)
            want = lines_of(book[page - 1], lambda x, y, bx=boxes: in_frame(y) and any(b.x0 - 2 <= x <= b.x1 + 2 and b.top - 2 <= y <= b.bottom + 2 for b in bx))
            k = page - first - sum(1 for d in dropped if first < d < page) + sum(v for s, v in spill.items() if s < page)
            got = lines_of(written[k], lambda _x, y: in_frame(y)) if k < written.page_count else []
            match = difflib.SequenceMatcher(a=[w.words for w in want], b=[g.words for g in got], autojunk=False)
            same = [(want[i + d], got[j + d]) for i, j, n in match.get_matching_blocks() for d in range(n)]
            dx = [abs(a.left - g.left) for a, g in same]
            dy = [abs(a.middle - g.middle) for a, g in same]
            tables = sum(1 for n in nodes if n.kind == "table" and n.page == page)
            scores.append(PageScore(page, len(want), len(got), len(same), round(max(dx, default=0.0), 1), round(max(dy, default=0.0), 1), spill.get(page, 0), tables, page in changed))
            differ = [(side, line.words) for tag, i1, i2, j1, j2 in match.get_opcodes() if tag != "equal" for side, line in [*(("book", w) for w in want[i1:i2]), *(("built", g) for g in got[j1:j2])]]
            if differ:
                differs[page] = tuple(differ)
            written_page = k + 1
            if spill.get(page) or page in changed or len(same) < TRUSTED * max(len(want), len(got)):
                continue  # not the same lines: nothing to correct from
            for a, g in same:
                owner = _owner(by_page.get(written_page, ()), g)
                if owner is not None and abs(a.middle - g.middle) <= NEAR and abs(a.left - g.left) <= NEAR:
                    offsets.setdefault(owner, []).append((g.middle, round(a.left - g.left, 2), a.middle))
    return Compared(tuple(scores), {k: tuple(sorted(v)) for k, v in offsets.items()}, differs)


def _owner(positions: Sequence[srd.Position], line: Line) -> str | None:
    """The piece whose placed box holds a line's middle; the smallest, where boxes hold one another."""
    # A line begins inside the box it is set in: a line of the next column begins at, or just past, this one's right edge.
    holding = [p for p in positions if p.y0 - 0.5 <= line.middle <= p.y1 + 0.5 and p.x0 - 2 <= line.left < p.x1 - 2 and not p.element_id.startswith("a")]
    if not holding:
        return None
    return min(holding, key=lambda p: (p.y1 - p.y0) * (p.x1 - p.x0)).element_id


def corrections(compared: Compared, before: Mapping[str, booklayout.Correction]) -> tuple[dict[str, booklayout.Correction], float]:
    """`before` with what the comparison found still to move, and the most
    any piece moves: its first line's offset down, its lines' offset right
    where they all agree, and the change of its step: from each two lines
    read the same one after the other, the book's distance less the
    layout's, over the lines the layout sets between them."""
    out = dict(before)
    most = 0.0
    for element, lines in compared.offsets.items():
        if not lines:
            continue
        built0, dx0, book0 = lines[0]
        right = median(dx for _m, dx, _b in lines)
        steps = [g2 - g1 for (g1, _x1, _b1), (g2, _x2, _b2) in zip(lines, lines[1:]) if g2 - g1 > SAME_LINE]
        unit = median(steps) if steps else 0.0
        changes = [((b2 - b1) - (g2 - g1)) / max(1, round((g2 - g1) / unit)) for (g1, _x1, b1), (g2, _x2, b2) in zip(lines, lines[1:]) if unit and g2 - g1 > SAME_LINE]
        step = median(changes) if changes else 0.0
        dy0 = book0 - built0
        top = dy0 if abs(dy0) > SETTLED else 0.0
        left = right if abs(right) > SETTLED and all(abs(dx - right) <= SETTLED for _m, dx, _b in lines) else 0.0
        pitch = step if abs(step) > SETTLED / 4 else 0.0
        if not (top or left or pitch):
            continue
        was = out.get(element, booklayout.Correction())
        out[element] = booklayout.Correction(round(was.top + top, 2), round(was.left + left, 2), round(was.pitch + pitch, 3))
        most = max(most, abs(top), abs(left), abs(pitch) * max(1, len(lines) - 1))
    return out, most


SMALLEST = 0.35  # the least share of its printed size a picture is drawn at to make room for a replacement
ROOM_GAP = 4.0  # points kept between a replacement's last line and the picture under it
FLOW_ROOM = 12.0  # points a column must have to spare above a picture for its page to be flowed again into it
COLUMN_SLACK = 20.0  # points by which pieces of one column may begin apart


def _columns(rects: Sequence[srd.Position]) -> list[list[srd.Position]]:
    """`rects` gathered by the column they stand in: by the left of the rectangle the layout asked for, else their own."""
    out: list[list[srd.Position]] = []
    for r in sorted(rects, key=lambda r: (r.within or (r.x0,))[0]):
        left = (r.within or (r.x0,))[0]
        if out and abs(left - (out[-1][0].within or (out[-1][0].x0,))[0]) <= COLUMN_SLACK:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def _spilled(pdf: Path, page: int, foot: float) -> float:
    """The height the words of the written `page` above `foot` take, column by column, added up."""
    import pymupdf

    with pymupdf.open(pdf) as doc:
        if page > doc.page_count:
            return 0.0
        lines: dict[tuple[int, int], list[float]] = {}
        for x0, y0, _x1, y1, _w, block, line, _n in doc[page - 1].get_text("words"):
            if y1 <= foot + 1:
                got = lines.setdefault((block, line), [x0, y0, y1])
                got[0], got[1], got[2] = min(got[0], x0), min(got[1], y0), max(got[2], y1)
    columns: list[list[list[float]]] = []
    for ln in sorted(lines.values()):
        if columns and ln[0] - columns[-1][0][0] <= COLUMN_SLACK:
            columns[-1].append(ln)
        else:
            columns.append([ln])
    return sum(max(ln[2] for ln in c) - min(ln[1] for ln in c) + ROOM_GAP for c in columns)


def room_for(built: booklayout.Built, before: Mapping[str, booklayout.Correction], flow_from: Collection[str] = ()) -> tuple[dict[str, booklayout.Correction], float]:
    """`before` with room made on each page where a replacement runs over a
    picture, the book's type kept at its size (the owner's ruling), and the
    most a picture's top moves, in points.

    First the page is flowed again from the last piece of the column with
    the most room above the picture, the picture the foot of its columns,
    and the picture drawn smaller, its foot and middle kept, to stand under
    the columns made level: its top where the mean of their feet is, as a
    justified column ends (the least it can give). Then, while the page
    still runs over onto a page of its own, the picture gives as much more
    as that page holds, shared among the columns it stands under."""
    out = dict(before)
    unheld = set(built.unheld_faults)
    positions = built.layout.positions
    laid = dict(getattr(built.sheet, "laid_from", {}) or {})
    pictures = [p for p in positions if p.opened and p.element_id.startswith("a")]
    text = [p for p in positions if not p.element_id.startswith("a")]
    most = 0.0

    def shrink(pic: srd.Position, top: float) -> None:
        nonlocal most
        height = pic.y1 - pic.y0
        was = out.get(pic.element_id, booklayout.Correction())
        if height <= 0 or top <= pic.y0:
            return
        scale = max(SMALLEST, round(was.scale * (pic.y1 - top) / height, 3))
        if scale < was.scale:
            out[pic.element_id] = dataclasses.replace(was, scale=scale)
            most = max(most, top - pic.y0)

    for pic in pictures:
        on = [t for t in text if t.page == pic.page and t.x0 < pic.x1 and pic.x0 < t.x1 and t.y0 < pic.y1]
        over = [t for t in on if (t.element_id in unheld or t.element_id.split("~", 1)[0] in unheld) and t.y1 > pic.y0]
        spills = laid.get(pic.page + 1) is not None and laid.get(pic.page + 1) == laid.get(pic.page)
        if not on or not (over or spills):
            continue
        columns = _columns(on)
        feet = [max(t.y1 for t in c) for c in columns]
        # What went over onto a page of its own goes back under the columns, as much as it took there: read off
        # the written page, as the layout gives no place for the rest of a piece it carries over.
        gone = _spilled(built.out, pic.page + 1, max(t.within[3] for t in on if t.within) if any(t.within for t in on) else pic.y1) if spills else 0.0
        level = (sum(feet) + gone) / len(feet)
        low = min(range(len(columns)), key=lambda k: feet[k])
        flowed = any(out.get(t.element_id, booklayout.Correction()).flow for t in on)
        if not flowed and len(columns) > 1 and level - feet[low] >= FLOW_ROOM:
            start = max(columns[low], key=lambda t: t.y1).element_id
            out[start] = dataclasses.replace(out.get(start, booklayout.Correction()), flow=True)
            most = max(most, level - feet[low])  # the column that takes the rest moves on this far
        elif not flowed and len(columns) > 1:
            level = max(feet) + gone  # no room to share: under the lowest column
        elif flowed and gone:
            # Lines come whole and paragraphs keep their space: columns made level still carried some over.
            level = max(level, pic.y0 - ROOM_GAP + gone / len(feet))
        shrink(pic, level + ROOM_GAP)
    # A page that still runs over is set again by the frame's rules from the first piece set in on it
    # (`flow_from`): what the book printed after it no longer holds its place.
    for page in sorted({p.page for p in text}):
        if not (laid.get(page + 1) is not None and laid.get(page + 1) == laid.get(page)):
            continue
        on = [t for t in text if t.page == page and t.opened]
        if any(out.get(t.element_id, booklayout.Correction()).flow for t in on):
            continue
        first = next((t.element_id for t in on if t.element_id in flow_from), None)
        if first is not None:
            out[first] = dataclasses.replace(out.get(first, booklayout.Correction()), flow=True)
            most = max(most, SETTLED + 1.0)
    return out, most


def fit(cal: Calibration, comp: srd.Composition, out: Path, *, design: Design, pdf: Path, rounds: int = ROUNDS, changed: Collection[int] = (), start: Mapping[str, booklayout.Correction] | None = None, flow_from: Collection[str] = (), **settings) -> tuple[booklayout.Built, list[Compared], dict[str, booklayout.Correction]]:
    """Lay `comp` out as printed, compare the written pages with the book's,
    and lay it out again with what the comparison found, until no piece
    moves more than `SETTLED` or `rounds` layouts are made. (the last
    layout, the comparison of each, the corrections the last was made with)."""
    import shutil

    fixes: dict[str, booklayout.Correction] = dict(start or {})  # corrections known before the first layout (a page set again from its top)
    history: list[Compared] = []
    best: tuple | None = None  # (score, round, layout, corrections)
    room = 0.0
    for n in range(max(1, rounds)):
        written = out.with_name(f"{out.stem}.round{n + 1}{out.suffix}")
        built = booklayout.lay_out(cal, comp, written, design=design, pdf=pdf, as_printed=True, corrections=fixes, converted=changed, **settings)
        compared = compare(cal, design, pdf, built, comp.nodes, changed=changed, dropped=settings.get("drop_pages", ()))
        history.append(compared)
        # A clean build first: a replacement over nothing, no page of the book carried onto another.
        ranked = (built.clean, len(built.unheld_faults) == 0, -sum(built.layout.spill.values()), *compared.score)
        if best is not None and ranked <= best[0] and not room:
            break  # no better than a round before: what is left is no matter of where pieces stand
        if best is None or ranked > best[0]:
            best = (ranked, n, built, fixes)
        fixes_next, most = corrections(compared, fixes)
        fixes_next, room = room_for(built, fixes_next, flow_from)  # making room goes on while it still finds some to make
        most = max(most, room)
        if most <= SETTLED:
            break
        fixes = fixes_next
    assert best is not None
    _score, n, built, fixes = best
    shutil.copyfile(built.out, out)  # the best round, which a later one may not have bettered
    for k in range(len(history)):
        out.with_name(f"{out.stem}.round{k + 1}{out.suffix}").unlink(missing_ok=True)
    report = dict(built.report)
    report["as_printed_fit"] = {"rounds": len(history), "kept": n + 1, "corrected": len(fixes), "scores": [c.summary() for c in history]}
    return dataclasses.replace(built, out=out, report=report), history, fixes
