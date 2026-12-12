"""The ink of a named symbol.

A book may print a symbol in more than one ink and mean something by the
ink: its legend heads one column of symbols for each. The saved extraction
holds a symbol as a character it cannot read and holds no ink at all, so a
fresh layout that printed the symbol's name from the character alone would
print two different things as one.

`place` puts the ink of each named symbol on the block that holds it. The
inks come from the source PDF's text layer (`audit.read_inks`); a block's
symbols are the characters its profile names (`Calibration.glyphs`), in the
order of its text. Position decides, and order only where it must:

- a symbol whose every printing inside the block's box is in one ink has
  that ink, whatever the order;
- a symbol the block holds in two inks has the ink at its place only when
  the PDF's symbols inside the box, in the layer's order, are the block's
  symbols in the block's order;
- otherwise it has no ink, and is counted by why.

Nothing is guessed: a symbol with no ink is printed by its name alone, and a
report counts it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from .calibration import Calibration
from .models import SymbolInks

EDGE = 2.0
"""Points a symbol's centre may stand outside a block's box and still be the block's."""

PAGE_UNREAD = "its page of the PDF could not be compared with the extraction"
NOT_FOUND = "no such symbol stands inside the block's box on the PDF page"
TWO_INKS = "the block holds the symbol in two inks and the PDF's order is not the block's"

Inked = tuple[tuple[float, float, float, float], str, str]  # top-origin box, character, ink


def place(cal: Calibration, inked: Mapping[int, Sequence[Inked]], unusable: Mapping[int, str], pages: int) -> SymbolInks:
    """The ink of every named symbol in the flow, block by block."""
    blocks: dict[str, tuple[str | None, ...]] = {}
    unplaced: Counter[str] = Counter()
    for block in cal.flow:
        wanted = [ch for ch in block.text if ch in cal.glyphs]
        if not wanted:
            continue
        found: list[tuple[str, str]] = []
        unread = False
        for span in block.spans:
            if span.page in unusable:
                unread = True
                continue
            box = span.bbox
            for (x0, top, x1, bottom), ch, ink in inked.get(span.page, ()):
                x, y = (x0 + x1) / 2, (top + bottom) / 2
                if box.x0 - EDGE <= x <= box.x1 + EDGE and box.top - EDGE <= y <= box.bottom + EDGE:
                    found.append((ch, ink))
        seen: dict[str, set[str]] = defaultdict(set)
        for ch, ink in found:
            seen[ch].add(ink)
        in_order = [ch for ch, _ in found] == wanted
        inks: list[str | None] = []
        for place_, ch in enumerate(wanted):
            if len(seen[ch]) == 1:
                inks.append(next(iter(seen[ch])))
            elif seen[ch] and in_order:
                inks.append(found[place_][1])
            else:
                inks.append(None)
                unplaced[TWO_INKS if seen[ch] else PAGE_UNREAD if unread else NOT_FOUND] += 1
        blocks[block.id] = tuple(inks)
    return SymbolInks(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        pages=pages,
        unusable={int(p): why for p, why in unusable.items()},
        blocks=blocks,
        unplaced=dict(unplaced),
    )


def render(cal: Calibration, inks: SymbolInks) -> str:
    """Structural: counts by ink and by why, no words of the book."""
    by_ink = Counter(ink for row in inks.blocks.values() for ink in row if ink is not None)
    total = sum(len(row) for row in inks.blocks.values())
    named = ", ".join(f"{n} {ink} ({cal.inks.get(ink, 'no word in the profile')})" for ink, n in sorted(by_ink.items())) or "none"
    left = ", ".join(f"{n}: {why}" for why, n in sorted(inks.unplaced.items())) or "none"
    lines = [
        f"symbols     {total} named symbol(s) in {len(inks.blocks)} block(s) of the flow",
        f"inks        {named}",
        f"no ink      {sum(inks.unplaced.values())} ({left})",
        f"pages       {inks.pages} read, {len(inks.unusable)} could not be compared with the extraction",
    ]
    return "\n".join(lines)
