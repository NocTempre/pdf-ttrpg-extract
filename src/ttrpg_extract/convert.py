"""A module converted to another game in place: resolve and apply (D149).

`mechanics.locate` finds each mechanical item a book prints. Here each item
of the source game is given its equivalent in the target game, looked up in
catalogs in order, and the book's own pages are edited to print it.

**Catalogs.** A catalog is the entries of one extraction that print the
target game: the book's own appendix (donor pages), or a book of the target
game (a monster book) indexed the same way. An entry is a heading set in
capitals and the blocks under it; on a page whose rooms run across both
columns (`banded`), a block is under the last heading above it on the page,
left column first. Each block carries its part (stats, treasure, trap,
other) from the label it stands under; each stat line of the target game
opens a creature, named by its run-in label (`Gnome Maester: Spd 60', ...`).

**Resolvers**, first that answers wins, each answer with its provenance:
- `entry`: the item's own heading names an entry (an NPC by name): the
  entry's stats, and its treasure when the room prints none.
- `name`: the item's own heading names one creature in the entry of its room,
  or, when that entry has none, one creature in all the catalogs.
- `room`: the item's room names an entry: its creatures, in order, one to
  each item of the room the resolvers above left, when the counts agree;
  else all of them to the first item. The items' own headings go with them,
  since the creature they name is not the one set.
- `cut`: a bracket that holds only the source game's notation.
- A room's treasure for the entry's treasure.
Conversion by formula or by a model is not built: an item no lookup answers
is a case for the owner to rule on, one by one (D149), and so is a catalog
entry nothing took and a trap the catalog converts in prose.

**Apply** is the book laid out again in its own design (`booklayout`,
D146-D147), each page's blocks on a page of its own number, the
replacements in place of what they replace (D149, next slice).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from . import mechanics, statshape, textnorm
from .calibration import Calibration
from .mechanics import is_entry, is_heading, is_label, key, label_of, names
from .models import Block, ConvertCase, ConvertPlan, Located, MechItem, Replacement

PARTS = {
    "monsters": "stats", "monster": "stats", "stat line": "stats", "special abilities": "stats",
    "attributes": "stats", "saving throws": "stats", "class powers": "stats", "proficiencies": "stats",
    "languages": "stats", "spells": "stats", "equipment": "stats",
    "trap": "trap", "traps": "trap",
    "treasure": "treasure",
}
_RUN_IN = re.compile(r"^\s*([^:\n]{2,40}?)\s*:")


# -- catalogs -----------------------------------------------------------------


def _opens(text: str, shape: statshape.Shape) -> str | None:
    """The creature a block opens: its run-in name, when what follows the
    colon begins with one of the shape's fields (`Gargoyle: Spd 30', AC 4`)
    or points elsewhere (`Pleasant Peter: See page 238`); else None."""
    m = _RUN_IN.match(text)
    if m is None or m.group(1).strip().lower() in PARTS:
        return None
    rest = text[m.end():].lstrip()
    head = rest[:24]
    if re.match(r"see\s+page", rest, re.I) or any(pattern.match(head) for _label, pattern in shape.fields):
        return m.group(1).strip()
    return None


@dataclass(frozen=True)
class Creature:
    name: str
    block_ids: tuple[str, ...]


@dataclass(frozen=True)
class Entry:
    heading_id: str
    heading: str
    page: int
    block_ids: tuple[str, ...]
    parts: tuple[str, ...]  # per block: stats, trap, treasure, other, label
    creatures: tuple[Creature, ...] = ()

    def of(self, *wanted: str) -> tuple[str, ...]:
        return tuple(b for b, p in zip(self.block_ids, self.parts) if p in wanted)


@dataclass
class Catalog:
    book: str
    extraction: str
    pages: tuple[int, ...]
    entries: tuple[Entry, ...]
    banded: tuple[int, ...] = ()
    cal: Calibration | None = None

    @property
    def label(self) -> str:
        return f"{self.book}@{self.extraction}:{self.pages[0]}-{self.pages[-1]}" if self.pages else f"{self.book}@{self.extraction}"


def _column(cal: Calibration, block: Block) -> int:
    width = cal.book.page_sizes[block.page][0]
    return 0 if (block.bbox.x0 + block.bbox.x1) / 2 < width / 2 else 1


def banded(cal: Calibration, page: int) -> bool:
    """True when the page's entries run across both columns: every heading
    that opens an entry is in the left column, and under one of them the
    right column opens level (within a body line) with the left."""
    flow = cal.page_flow(page)
    heads = [b for b in flow if is_entry(cal, b)]
    if not heads or any(_column(cal, h) == 1 for h in heads):
        return False
    tol = cal.profile.body_line_height
    for h in heads:
        under = [b for b in flow if b.bbox.top > h.bbox.top]
        left = [b.bbox.top for b in under if _column(cal, b) == 0]
        right = [b.bbox.top for b in under if _column(cal, b) == 1]
        if left and right and abs(min(right) - min(left)) <= tol:
            return True
    return False


def catalog(cal: Calibration, game: str, pages: Iterable[int] | None = None) -> Catalog:
    """The entries of `pages` (every page when None) that hold the target
    game's stats, treasure or traps, read as `banded` says."""
    shape = statshape.SHAPES[game]
    wanted = sorted(set(pages)) if pages is not None else sorted(cal.book.page_sizes)
    bands = tuple(p for p in wanted if banded(cal, p))
    order: list[Block] = []
    for page in wanted:
        flow = list(cal.page_flow(page))
        if page in bands:
            tops = sorted(b.bbox.top for b in flow if is_entry(cal, b))

            def band(b: Block) -> int:
                return sum(1 for t in tops if t <= b.bbox.top + 0.5)

            flow.sort(key=lambda b: (band(b), 0 if is_entry(cal, b) else 1, _column(cal, b), b.bbox.top))
        order.extend(flow)
    entries: list[Entry] = []
    head: Block | None = None
    body: list[Block] = []

    def close() -> None:
        if head is None:
            return
        parts, part = [], "other"
        for b in body:
            if is_heading(cal, b) and b.text.strip().endswith(":"):
                part = PARTS.get(b.text.strip().rstrip(":").strip().lower(), part)
                parts.append("label")
                continue
            if statshape.is_stat_line(b.text, shape) or _opens(b.text, shape) is not None:
                part = "stats"
            else:
                lab = label_of(b.text)
                if lab is not None and lab in PARTS:
                    part = PARTS[lab]
                elif part == "treasure" and b.label != "list_item":
                    part = "other"  # a treasure is its labelled paragraph and its list
            parts.append(part)
        creatures: list[Creature] = []
        current: list[str] = []
        name = ""
        for b, p in zip(body, parts):
            opens = _opens(b.text, shape)
            if p == "stats" and (opens is not None or (not current and statshape.is_stat_line(b.text, shape))):
                if current:
                    creatures.append(Creature(name, tuple(current)))
                name = opens or head.text.split("\n")[0].strip()
                current = [b.id]
            elif current and p in ("stats", "other"):
                current.append(b.id)
            elif current:
                creatures.append(Creature(name, tuple(current)))
                current = []
        if current:
            creatures.append(Creature(name, tuple(current)))
        if any(p in ("stats", "treasure", "trap") for p in parts):
            entries.append(Entry(head.id, head.text.split("\n")[0].strip(), head.page, tuple(b.id for b in body), tuple(parts), tuple(creatures)))

    for block in order:
        if is_entry(cal, block):
            close()
            head, body = block, []
        elif head is not None:
            body.append(block)
    close()
    return Catalog(cal.book.book, cal.book.extraction_id, tuple(wanted), tuple(entries), bands, cal)


# -- resolve ----------------------------------------------------------------


def _points(cat: Catalog, cr: Creature) -> bool:
    """A creature the catalog gives only as a pointer (`Name: See page N`)."""
    return cat.cal is not None and len(cr.block_ids) == 1 and re.search(r":\s*see\s+page", cat.cal.by_id[cr.block_ids[0]].text, re.I) is not None


def _entry_named(catalogs: Sequence[Catalog], text: str) -> tuple[Catalog, Entry] | None:
    exact = [(c, e) for c in catalogs for e in c.entries if key(e.heading) == key(text)]
    found = exact or [(c, e) for c in catalogs for e in c.entries if names(text, e.heading)]
    return found[0] if len(found) == 1 else None


def _creature_named(catalogs: Sequence[Catalog], entry: tuple[Catalog, Entry] | None, name: str) -> tuple[Catalog, Creature] | None:
    if not name:
        return None
    if entry is not None:
        here = [cr for cr in entry[1].creatures if names(name, cr.name)]
        if len(here) == 1:
            return entry[0], here[0]
        if here:
            return None
    found = [(c, cr) for c in catalogs for e in c.entries for cr in e.creatures if names(name, cr.name, strict=True)]
    return found[0] if len(found) == 1 else None


def plan(
    cal: Calibration,
    located: Located,
    catalogs: Sequence[Catalog],
    *,
    source: str,
    target: str,
    drop_pages: Sequence[int] = (),
    ruled: dict[str, tuple[str, ...]] | None = None,
    tagged: Iterable[str] = (),
    inline: str = "stats",
) -> ConvertPlan:
    """Each item of `source` located in the book given its equivalent in
    `target` from `catalogs`, in order. `ruled`: item id -> the catalog block
    ids to set for it, an owner's ruling that wins over every resolver (the
    first catalog's book). `tagged`: the blocks a stored run tagged as a stat
    block; each that no item holds is a case (`mechanics.witness`)."""
    if located.extraction != cal.book.extraction_id:
        raise ValueError(f"the items were located on extraction {located.extraction}, the blocks are {cal.book.extraction_id}")
    ruled = dict(ruled or {})
    reps: list[Replacement] = []
    cases: list[ConvertCase] = []
    taken: set[tuple[str, str]] = set()  # (catalog label, entry heading) something took
    set_on: set[tuple[str, str, int]] = set()  # (catalog label, entry or creature, page) set already

    def case(kind: str, item: MechItem | None, block: Block, why: str) -> None:
        cases.append(ConvertCase(kind=kind, page=block.page, block_id=block.id, item_id=item.item_id if item else "", snippet=textnorm.snippet(block.text), why=why))

    from_shape, to_shape = statshape.SHAPES.get(source), statshape.SHAPES.get(target)

    def rep(item: MechItem, how: str, cat: Catalog, put: Sequence[str], clear: Sequence[str], why: str) -> None:
        # Only what stands for a stat the cleared blocks print is set in their place; the rest of the
        # entry (saves, powers, equipment) is left where the source prints it (D156, the owner's ruling).
        printed = frozenset().union(*(statshape.concepts(cal.by_id[b].text, from_shape) for b in clear if b in cal.by_id)) if from_shape is not None else frozenset()
        stands, covered = [], set()
        text = {b: cat.cal.by_id[b].text for b in put if cat.cal is not None and b in cat.cal.by_id}
        if inline == "all" or to_shape is None:
            stands = list(put)
        elif inline == "stats":
            # The short build: what comes up at the table, a monster's block; an entry's other lines are its own detail.
            stands = [b for b in put if b in text and statshape.is_stat_line(text[b], to_shape)]
        else:
            for b in put:  # in order: a block stands in for what it adds (a mount's stats after its rider's add nothing)
                got = statshape.concepts(text.get(b, ""), to_shape) & printed
                if got - covered:
                    stands.append(b)
                    covered |= got
        left = [b for b in put if b not in stands] if stands and how != "ruled" else []
        reps.append(Replacement(item_id=item.item_id, resolver=how, source_book=cat.book, source_extraction=cat.extraction, put_ids=tuple(b for b in put if b not in left), clear_ids=tuple(clear), left_ids=tuple(left), why=why))

    items = [it for it in located.items if it.game in (source, "")]
    by_room: dict[str, list[MechItem]] = {}
    treasure_rooms = {it.room_id for it in items if it.kind == "treasure" and it.room_id}
    left: list[MechItem] = []
    for it in items:
        if it.kind != "stats":
            continue
        first = cal.by_id[it.block_ids[0]]
        if it.item_id in ruled and catalogs:
            rep(it, "ruled", catalogs[0], ruled[it.item_id], it.block_ids, "an owner's ruling")
            continue
        room = _entry_named(catalogs, cal.by_id[it.room_id].text) if it.room_id else None
        own = _entry_named(catalogs, it.name) if it.name and it.heading_id and mechanics.capitals(it.name) else None
        if own is not None:
            cat, e = own
            put = e.of("stats", "other") + (e.of("treasure") if it.room_id not in treasure_rooms or it.room_id == it.heading_id else ())
            if (cat.label, e.heading_id, it.page) in set_on:
                case("again", it, first, f"{textnorm.snippet(e.heading, 30)!r} is set already on this page")
                continue
            set_on.add((cat.label, e.heading_id, it.page))
            rep(it, "entry", cat, put, it.block_ids, f"its heading names {textnorm.snippet(e.heading, 30)!r}")
            taken.add((cat.label, e.heading_id))
            continue
        if room is not None:
            by_room.setdefault(it.room_id, []).append(it)
            continue
        hit = _creature_named(catalogs, None, it.name)
        if hit is not None:
            cat, cr = hit
            if (cat.label, cr.block_ids[0], it.page) in set_on:
                case("again", it, first, f"{textnorm.snippet(cr.name, 30)!r} is set already on this page")
                continue
            set_on.add((cat.label, cr.block_ids[0], it.page))
            taken.update((cat.label, e.heading_id) for e in cat.entries if cr in e.creatures)
            rep(it, "name", cat, cr.block_ids, it.block_ids, f"its heading names the creature {textnorm.snippet(cr.name, 24)!r}")
            continue
        case("unpaired", it, first, "no heading before it names a catalog entry or creature")
    for room_id, waiting in by_room.items():
        cat, e = _entry_named(catalogs, cal.by_id[room_id].text)  # type: ignore[misc]
        taken.add((cat.label, e.heading_id))
        creatures = list(e.creatures)
        lead = tuple(b for b in e.of("stats", "other") if not any(b in cr.block_ids for cr in creatures))  # what stands before the first creature
        extra = e.of("treasure") if room_id not in treasure_rooms else ()

        def first_of(it: MechItem) -> Block:
            return cal.by_id[it.block_ids[0]]

        def clear_of(it: MechItem, keep_heading: bool = True) -> tuple[str, ...]:
            """The item's blocks; its own heading too only when nothing is set under it.
            A heading is a name, not a rule: kept, and listed when it names
            another creature than the one set (D149)."""
            own = it.heading_id if it.heading_id and it.heading_id != room_id and not keep_heading else None
            return ((own,) if own else ()) + it.block_ids

        if creatures and len(creatures) == len(waiting):
            # One creature to each item: by name where one name answers, the rest in order.
            order: list[Creature | None] = [None] * len(waiting)
            free = list(creatures)
            for n, it in enumerate(waiting):
                named_here = [cr for cr in free if names(it.name, cr.name)] if it.name else []
                if len(named_here) == 1:
                    order[n] = named_here[0]
                    free.remove(named_here[0])
            for n in range(len(waiting)):
                if order[n] is None:
                    order[n] = free.pop(0)
            for n, it in enumerate(waiting):
                cr = order[n]
                body_ids = cr.block_ids  # type: ignore[union-attr]
                if _points(cat, cr):  # `Name: See page N`: the entry it names, wherever it stands
                    pointed = _entry_named(catalogs, cr.name)  # type: ignore[union-attr]
                    if pointed is None:
                        case("pointer", it, first_of(it), f"the catalog points elsewhere for {textnorm.snippet(cr.name, 24)!r} and no entry is named so")  # type: ignore[union-attr]
                        continue
                    body_ids = pointed[1].of("stats", "other")
                    taken.add((pointed[0].label, pointed[1].heading_id))
                put = (lead if n == 0 else ()) + body_ids + (extra if n == len(waiting) - 1 else ())
                how = "name" if it.name and names(it.name, cr.name) else "room"  # type: ignore[union-attr]
                if how != "name" and it.heading_id and it.heading_id != room_id:
                    case("heading_differs", it, cal.by_id[it.heading_id], f"kept; the creature set is {textnorm.snippet(cr.name, 24)!r}")  # type: ignore[union-attr]
                rep(it, how, cat, put, clear_of(it), f"creature {n + 1} of {len(waiting)} of the entry its room names" + (f", by name {textnorm.snippet(cr.name, 24)!r}" if how == "name" else ""))  # type: ignore[union-attr]
        else:
            for n, it in enumerate(waiting):
                if n == 0:
                    if it.heading_id and it.heading_id != room_id:
                        case("heading_differs", it, cal.by_id[it.heading_id], f"kept; every creature of the room is set under it ({len(creatures)} for {len(waiting)})")
                    rep(it, "room", cat, lead + tuple(b for cr in creatures for b in cr.block_ids) + extra, clear_of(it), f"every creature of the entry its room names ({len(creatures)} for {len(waiting)})")
                else:
                    rep(it, "room", cat, (), clear_of(it, keep_heading=False), "set with the room's first item")
    for it in items:
        if it.kind == "treasure" and it.room_id:
            found = _entry_named(catalogs, cal.by_id[it.room_id].text)
            if found is not None and found[1].of("treasure"):
                cat, e = found
                rep(it, "room", cat, e.of("treasure"), it.block_ids, "the treasure of the entry its room names")
                taken.add((cat.label, e.heading_id))
        elif it.kind == "notation":
            block = cal.by_id[it.block_ids[0]]
            if it.cuts:
                reps.append(Replacement(item_id=it.item_id, resolver="cut", source_book=cal.book.book, source_extraction=cal.book.extraction_id, clear_ids=it.block_ids, cut=it.cuts, why="brackets that hold only the source game's notation"))
            spans = statshape.cuttable(block.text, statshape.SHAPES[it.game])
            rest = [k for k, s, e in statshape.marks(block.text, statshape.SHAPES[it.game]) if not any(cs <= s and e <= ce for cs, ce in spans)]
            if rest:
                case("prose", it, block, f"{len(rest)} mark(s) of {it.game} in prose: {', '.join(sorted(set(rest)))}")
    for bid in mechanics.witness(cal, located, tagged, skip_pages=drop_pages):
        case("tagged_only", None, cal.by_id[bid], "a stored run tagged it a stat block; no item holds it")
    for cat in catalogs:
        if cat.cal is None:
            continue
        for e in cat.entries:
            if (cat.label, e.heading_id) not in taken and e.of("stats"):
                case("catalog_unused", None, cat.cal.by_id[e.heading_id], f"{cat.book}: stats nothing took")
            for bid in e.of("trap"):
                case("catalog_prose", None, cat.cal.by_id[bid], f"{cat.book}: a trap in prose, to swap sentence by sentence")
    counts = {
        "items": len(items),
        **{f"by_{k}": sum(1 for r in reps if r.resolver == k) for k in ("entry", "name", "room", "cut", "ruled")},
        **{f"case_{k}": sum(1 for c in cases if c.kind == k) for k in ("unpaired", "again", "pointer", "heading_differs", "tagged_only", "prose", "catalog_unused", "catalog_prose")},
    }
    # A catalog page is left out only when nothing is left on it: every block of it set in the text, or a
    # heading of an entry all of whose blocks were. A page kept loses what was set elsewhere.
    own = [c for c in catalogs if c.book == cal.book.book and c.cal is not None]
    moved = {b for r in reps for b in r.put_ids}
    heads = {e.heading_id: e.block_ids for c in own for e in c.entries}
    taken: set[str] = set()
    kept_pages: set[int] = set()
    for page in sorted(set(drop_pages)):
        on = [b for b in cal.page_flow(page)]
        gone = {b.id for b in on if b.id in moved}
        gone |= {b.id for b in on if b.id in heads and heads[b.id] and all(x in moved for x in heads[b.id])}
        if any(b.id not in gone for b in on if b.text.strip()):
            kept_pages.add(page)
            taken |= gone
    counts["kept_pages"] = len(kept_pages)
    counts["left_blocks"] = sum(len(r.left_ids) for r in reps)
    return ConvertPlan(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        source_game=source,
        target_game=target,
        drop_pages=tuple(sorted(set(drop_pages) - kept_pages)),
        inline=inline,
        kept_pages=tuple(sorted(kept_pages)),
        taken_ids=tuple(sorted(taken)),
        catalogs=tuple(c.label for c in catalogs),
        replacements=tuple(reps),
        cases=tuple(cases),
        counts=counts,
    )


def render(p: ConvertPlan, cal: Calibration | None = None) -> str:
    """Structural: ids, pages, counts, snippets of at most 40 characters."""
    lines = [f"convert {p.book} (extraction {p.extraction}): {p.source_game} -> {p.target_game}; catalogs {', '.join(p.catalogs)}; pages left out {len(p.drop_pages)}"]
    lines.append("  " + ", ".join(f"{k} {v}" for k, v in p.counts.items()))
    for r in p.replacements:
        if r.resolver == "cut":
            continue
        where = f"p{cal.by_id[r.clear_ids[0]].page}" if cal else ""
        lines.append(f"  {r.resolver:5} {r.item_id} {where}: {len(r.clear_ids)} away, {len(r.put_ids)} set - {r.why}")
    for c in p.cases:
        lines.append(f"  case {c.kind} p{c.page} {c.block_id}: {c.snippet!r} - {c.why}")
    return "\n".join(lines)


# -- apply: the plan made a composition ----------------------------------------


@dataclass(frozen=True)
class Swapped:
    """A composition with a plan's replacements made: each item's blocks taken
    out, the source's blocks set in their place and given the item's page,
    cut brackets taken out of the text, and the dropped pages left out."""

    comp: "srd.Composition"
    touched: dict[int, tuple[str, ...]]  # book page -> the items replaced on it
    moved: int  # source nodes set in an item's place
    again: int  # of those, set a second time, under an id of their own
    cleared: int
    cut: int  # brackets taken out
    dropped: int  # nodes of dropped pages not set anywhere
    unplaced: tuple[str, ...]  # put ids with no node of their own (joined into another, or left out)
    uncut: tuple[str, ...]  # brackets the node's text does not hold as printed


def _cut_text(text: str, bracket: str) -> str | None:
    """`text` with `bracket` taken out and the space it leaves closed (no
    space doubled, none before a stop or comma); None when the text does not
    hold it as printed."""
    at = text.find(bracket)
    if at < 0:
        return None
    before, after = text[:at].rstrip(" "), text[at + len(bracket) :].lstrip(" ")
    if not before:
        return after
    if not after or after[0] in ".,;:)!?":
        return before + after
    return before + " " + after


def swapped(comp: "srd.Composition", p: ConvertPlan) -> Swapped:
    """`comp` (the whole book composed) with `p`'s replacements made, in
    reading order: each put block's node stands where the first block the
    replacement clears stood, carrying that block's page, so a layout that
    holds pages sets it on the page it replaces. A node set twice gets the
    id `<id>~<n>`."""
    import dataclasses

    from . import srd  # noqa: F401  (the type)

    by_block = {n.block_id: n for n in comp.nodes}
    shape = statshape.SHAPES.get(p.target_game)
    put_at: dict[str, list] = {}  # cleared block id -> nodes to set there
    clear: set[str] = set()
    cuts: dict[str, list[str]] = {}
    touched: dict[int, list[str]] = {}
    used: dict[str, int] = {}
    unplaced: list[str] = []
    moved = again = 0
    for r in p.replacements:
        if r.resolver == "cut":
            for bid in r.clear_ids:
                cuts.setdefault(bid, []).extend(r.cut)
                if bid in by_block:
                    touched.setdefault(by_block[bid].page, []).append(r.item_id)
            continue
        anchor = next((by_block[b] for b in r.clear_ids if b in by_block), None)
        if anchor is None:
            unplaced.extend(r.put_ids)
            continue
        touched.setdefault(anchor.page, []).append(r.item_id)
        clear.update(r.clear_ids)
        here = put_at.setdefault(anchor.block_id, [])
        for bid in r.put_ids:
            node = by_block.get(bid)
            if node is None:
                unplaced.append(bid)
                continue
            used[bid] = used.get(bid, 0) + 1
            nid = node.id if used[bid] == 1 else f"{node.id}~{used[bid]}"
            again += used[bid] > 1
            moved += 1
            # Set by the frame's rules, not the catalog page's line ends; a stat's label and value on one line.
            # The short build cuts a stat line to the fields a monster's block prints.
            if p.inline == "stats" and shape is not None and statshape.is_stat_line(node.text, shape):
                cut_down = statshape.trimmed(node.text, shape)
                if cut_down != node.text:
                    node = dataclasses.replace(node, text=cut_down, emphasis=())
            here.append(dataclasses.replace(node, id=nid, page=anchor.page, stands_for=anchor.block_id, breaks=(), align="", keep=statshape.kept(node.text, shape) if shape is not None else ()))
    put_blocks = {n.block_id for ns in put_at.values() for n in ns}
    drop = set(p.drop_pages)
    nodes, cut = [], 0
    uncut: list[str] = []
    dropped = 0
    taken = set(p.taken_ids)
    for n in comp.nodes:
        if n.block_id in put_at:
            nodes.extend(put_at[n.block_id])
        if n.block_id in clear or n.block_id in taken:
            continue  # taken away, or set in the text in its stead
        if n.page in drop:
            dropped += n.block_id not in put_blocks
            continue
        if n.block_id in cuts:
            text = n.text
            for bracket in cuts[n.block_id]:
                done = _cut_text(text, bracket)
                if done is None:
                    uncut.append(bracket)
                else:
                    text, cut = done, cut + 1
            n = dataclasses.replace(n, text=text, emphasis=())
        nodes.append(n)
    out = dataclasses.replace(comp, nodes=tuple(nodes))
    return Swapped(out, {k: tuple(v) for k, v in sorted(touched.items())}, moved, again, len(clear), cut, dropped, tuple(unplaced), tuple(uncut))
