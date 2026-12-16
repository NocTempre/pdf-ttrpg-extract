"""Every mechanical item a book prints, located by its game's notation (D149).

The first of three stages that convert a module to another game in place:
locate (here), resolve (`convert.plan`: each item's equivalent looked up, in
the book's own appendix or in the target game's books), apply
(`convert.apply`: the book's pages edited). Locating needs no model and no
ruling; it runs on every book as part of the import, and its items are tags
in the tag store (family `mechanic`, with the game in family `game`).

- **stats**: a stat line of any game in `games.toml`, with the blocks after
  it in its container down to the next heading, the next stat line, or the
  room's treasure: the creature's abilities. Its own heading is the nearest
  heading before it, its name what that heading names (a count such as `(3)`
  left off); its room the nearest heading set in capitals before it.
- **treasure**: the block a `Treasure` label opens and the list items after
  it, in the room it stands in.
- **notation**: any other block of running text that prints a game's marks
  (`statshape.marks`), with the brackets that hold nothing else.

Heading tests here are read from the text and the calibration's kinds, so
they hold for any book that sets entries in capitals; a page where they fail
takes a ruling, never a changed constant.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from . import statshape, textnorm
from .calibration import Calibration
from .models import Block, Located, MechItem

HEADINGS = ("heading", "section_heading")
_LABEL = re.compile(r"^\s*([A-Z][A-Za-z ]{1,28}?)\s*[:.](?=\s|$)")
_DIGITS = re.compile(r"(?<=\d)\s+(?=\d)")
_COUNT = re.compile(r"\s*\(\s*\d+\s*\)\s*$")
_STOP = frozenset({"THE", "OF", "A", "AN", "AND", "DUNGEON"})
# A creature's name line: a name and a count, nothing else (`Svetlana the Night Hag (1)`).
_NAME_LINE = re.compile(r"^[^\n:.]{2,48}\(\s*\d[\d\s]*\)\s*$")


# -- headings ------------------------------------------------------------------


def key(text: str) -> str:
    """A heading's text as a key: its first line folded (`textnorm.fold`),
    spaces between figures closed first, a closing colon gone."""
    first = _DIGITS.sub("", text.split("\n")[0]).rstrip(" :")
    return textnorm.fold(first)


def words(text: str) -> tuple[str, frozenset[str]]:
    """A heading's number (`17. THE SHRINE` -> `17`, '' when none) and the
    other words of its first line, upper case, `the`, `of` and the like and a
    count such as `(3)` left out."""
    first = _COUNT.sub("", _DIGITS.sub("", text.split("\n")[0].upper()))
    m = re.match(r"\s*(\d+)\s*\.", first)
    number = m.group(1) if m else ""
    rest = first[m.end():] if m else first
    return number, frozenset(_one(w) for w in re.findall(r"[^\W_]+", rest) if w not in _STOP and not w.isdigit())


def _one(word: str) -> str:
    """A word's singular, for comparing names: `CULTISTS` -> `CULTIST`."""
    return word[:-1] if len(word) > 3 and word.endswith("S") and not word.endswith("SS") else word


def names(a: str, b: str, *, strict: bool = False) -> bool:
    """True when two headings or names name the same thing: the same number
    (or none on either) and one's words all among the other's; `strict`: the
    same words (outside the entry of its room, where `SHADOW` alone would name
    `THE DARK SHADOW`)."""
    (n1, w1), (n2, w2) = words(a), words(b)
    if n1 != n2 or not w1 or not w2:
        return False
    return w1 == w2 if strict else (w1 <= w2 or w2 <= w1)


def capitals(text: str) -> bool:
    """Set in capitals: a word of three letters or more, and nearly every
    letter upper case. An entry opens at one (`ARMORY`, `4. CLOISTER`), never
    at a creature's line (`Deep Gnome (3)`) or a sub-line (`Level 5 Fighter`)."""
    first = text.split("\n")[0]
    letters = [c for c in first if c.isalpha()]
    if not re.search(r"[^\W\d_]{3,}", first) or not letters:
        return False
    return sum(c.isupper() for c in letters) >= 0.8 * len(letters)


def label_of(text: str) -> str | None:
    """The run-in label a block opens with (`Treasure: 5 barrels` -> `treasure`)."""
    m = _LABEL.match(text)
    return m.group(1).strip().lower() if m else None


def name_of(text: str) -> str:
    """What a creature's heading names: its first line, a count left off."""
    return _COUNT.sub("", text.split("\n")[0]).strip()


def is_heading(cal: Calibration, block: Block) -> bool:
    return cal.kind(block) in HEADINGS


def is_label(block: Block) -> bool:
    """A label heading (`Monsters:`, `Trap:`), or one that opens with a run-in label."""
    return block.text.strip().endswith(":") or label_of(block.text) is not None


def is_entry(cal: Calibration, block: Block) -> bool:
    """A heading that opens an entry: set in capitals, no label."""
    return is_heading(cal, block) and not block.text.strip().endswith(":") and label_of(block.text) is None and capitals(block.text)


def is_treasure(cal: Calibration, block: Block) -> bool:
    lab = label_of(block.text)
    return lab == "treasure" or (block.text.strip().lower().rstrip(":.") == "treasure")


def headings_before(cal: Calibration, block: Block, walk: int = 8, pages: int = 4) -> list[Block]:
    """The headings before `block` in reading order, nearest first, down to
    the first that opens an entry, at most `walk`, on its page or the
    `pages` - 1 before; label headings skipped."""
    flow = cal.flow
    out: list[Block] = []
    for b in reversed(flow[: cal.flow_index[block.id]]):
        if block.page - b.page >= pages:
            break
        # A line the calibration reads as a heading by its shape alone (a creature's italic tagline) names nothing.
        named = b.label in ("section_header", "title") or capitals(b.text) or _NAME_LINE.match(b.text.strip()) is not None
        if is_heading(cal, b) and named and not is_label(b) and not is_treasure(cal, b):
            out.append(b)
            if is_entry(cal, b) or len(out) == walk:
                break
    return out


# -- locate -------------------------------------------------------------------


def locate(cal: Calibration, games: Sequence[str] | None = None, *, skip_pages: Iterable[int] = ()) -> Located:
    """Every mechanical item of the book's running text in the games named
    (every game of `games.toml` when None)."""
    shapes = tuple(statshape.SHAPES[g] for g in games) if games else tuple(statshape.SHAPES.values())
    skip = set(skip_pages)
    flow = [b for b in cal.flow if b.page not in skip]
    items: list[MechItem] = []
    held: set[str] = set()

    def heads(block: Block) -> tuple[Block | None, Block | None]:
        before = headings_before(cal, block)
        own = before[0] if before else None
        room = next((h for h in before if is_entry(cal, h)), None)
        k = cal.flow_index[block.id]
        prev = cal.flow[k - 1] if k else None
        if prev is not None and not is_heading(cal, prev) and _NAME_LINE.match(prev.text.strip()):
            own = prev  # a name line set as body text names the stat line under it
        return own, room

    i = 0
    while i < len(flow):
        b = flow[i]
        game = None if is_heading(cal, b) else statshape.which(b.text, shapes)
        if game is None:
            i += 1
            continue
        run = [b]
        # A stat line broken before its first stat line block: the fragment before it that opens with a field.
        if i > 0 and not is_heading(cal, flow[i - 1]) and flow[i - 1].id not in held and flow[i - 1].page >= b.page - 1:
            frag = flow[i - 1].text.strip()
            shape = statshape.SHAPES[game]
            if len(frag) < 60 and any(pattern.match(frag) for _l, pattern in shape.fields):
                run.insert(0, flow[i - 1])
        j = i + 1
        while j < len(flow) and not is_heading(cal, flow[j]) and not _NAME_LINE.match(flow[j].text.strip()) and not is_treasure(cal, flow[j]) and statshape.which(flow[j].text, shapes) is None:
            if flow[j].page - b.page > 1:
                break
            run.append(flow[j])
            j += 1
        own, room = heads(run[0])
        own_name = name_of(own.text) if own is not None else ""
        if own is not None and not is_heading(cal, own):
            run.insert(0, own)  # a name line set as body text goes with its stats
            own = None
        items.append(MechItem(item_id=f"m:{run[0].id}", kind="stats", game=game, block_ids=tuple(x.id for x in run), page=run[0].page, name=own_name, heading_id=own.id if own else None, room_id=room.id if room else None))
        held.update(x.id for x in run)
        i = j
    for k, b in enumerate(flow):
        if b.id in held or not is_treasure(cal, b):
            continue
        run = [b]
        for nxt in flow[k + 1 :]:
            if nxt.id in held or is_heading(cal, nxt) or not (nxt.label == "list_item" or nxt.text.lstrip().startswith(("•", "-", "*"))):
                break
            run.append(nxt)
        _own, room = heads(b)
        items.append(MechItem(item_id=f"m:{b.id}", kind="treasure", game="", block_ids=tuple(x.id for x in run), page=b.page, room_id=room.id if room else None))
        held.update(x.id for x in run)
    for b in flow:
        if b.id in held or is_heading(cal, b):
            continue
        for shape in shapes:
            found = statshape.marks(b.text, shape)
            if not found:
                continue
            spans = statshape.cuttable(b.text, shape)
            _own, room = heads(b)
            items.append(
                MechItem(
                    item_id=f"m:{b.id}",
                    kind="notation",
                    game=shape.name,
                    block_ids=(b.id,),
                    page=b.page,
                    room_id=room.id if room else None,
                    marks=tuple(sorted({k for k, _s, _e in found})),
                    cuts=tuple(b.text[s:e] for s, e in spans),
                )
            )
            break
    items.sort(key=lambda it: cal.flow_index[it.block_ids[0]])
    return Located(book=cal.book.book, extraction=cal.book.extraction_id, items=tuple(items))


def render(found: Located) -> str:
    """Structural: counts by kind and game."""
    counts: dict[str, int] = {}
    for it in found.items:
        k = f"{it.kind}{'.' + it.game if it.game else ''}"
        counts[k] = counts.get(k, 0) + 1
    return f"mechanics {found.book} (extraction {found.extraction}): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))


def witness(cal: Calibration, found: Located, tagged: Iterable[str], *, skip_pages: Iterable[int] = ()) -> tuple[str, ...]:
    """Blocks a stored run tagged as a stat block (`role` `stat_block`) that no
    stats item holds, a heading and a creature's name line aside: on a page
    with an item, in reading order. The tag is a model's and decides nothing;
    each block is a case to rule on (D149)."""
    skip = set(skip_pages)
    held = {b for it in found.items for b in it.block_ids}
    pages = {it.page for it in found.items if it.kind == "stats"}
    out = []
    for bid in set(tagged):
        block = cal.by_id.get(bid)
        if block is None or block.page in skip or block.page not in pages or bid in held:
            continue
        if is_heading(cal, block) or _NAME_LINE.match(block.text.strip()):
            continue
        out.append(block)
    return tuple(b.id for b in sorted(out, key=lambda b: b.order))
