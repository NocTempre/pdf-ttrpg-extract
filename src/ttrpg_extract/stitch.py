"""Stitch per-page definitions into whole entries.

The model tags one page at a time, so a verified definition is a list of
blocks on one page plus two hints: `continues` and `continued_from_previous`.
This stage joins those fragments across page turns. The hints only propose a
join; what a join may take is bounded by five deterministic ceilings read
through the one `Calibration`, and the earliest ceiling wins, so a noisy
signal can only miss a stop and never invent a later one.

Three passes:

1. Fragments. Each definition becomes its cited blocks on its own page, in
   flow order, without callouts, sidebar blocks, and captions that label a
   table.
   The claim is then bounded by the page, not by what the model happened to
   cite. Its span runs from its first body block to the last block it cited,
   and it is cut at the earliest block inside that span, after the first,
   that is a heading, a body-size section heading, or the opening of another
   definition on the page. The cut is read through the same signal function
   and the same transparency test as the page-turn ceilings of pass 2, so a
   callout the model roled never cuts (decision D9) and a sidebar's own
   heading does. Blocks at or past the cut leave the claim and stay
   unclaimed: no other entry is handed them, so residue shows them. The
   other two ceilings do not apply inside a claim: a table or a pitch gap
   between cited blocks on one page is the model's call.
   One opening does not cut: a list item that opens its own definition,
   inside a claim that began before the list (decision D25). The claim runs
   on past it and gives up only the blocks the other definitions hold.
   Two definitions that open on the same block cannot both be entries; the
   one given first keeps its claim and the other is dropped whole.
2. Seams. Pages are walked in ascending order. At each turn from page p to
   p + 1 the one entry that ran out of page p may take a tail, either the
   fragment the model flagged or, on sentence-shape evidence alone, the
   blocks above the earliest ceiling. A flagged tail is taken when the head
   was flagged too, when the sentence turns the page, or when the tail names
   the head's own term (decision D24).
3. Finish. Sidebar runs become their own nodes, callouts and table captions
   attach, and each entry gets its stop signal and seam count. An entry
   whose body is a table with nothing but headings beside it is of kind
   `table` whatever kind the model gave it (decision D26).

Which table a caption labels is decided as `tables.py` decides it (decision
D15): a caption Docling linked to a float labels that float and nothing else,
wherever it sits; only a caption with no link is placed by position, on the
table directly below it or else directly above it on the same page.

A body block taken from a claim, a hint that was not honoured, and every join
is a `StitchEvent`. Three things leave a claim without one: a cited block the
flow does not hold (furniture, a skip, a picture); a cited callout, or a cited
caption of a table the claim keeps, which become attachments; and a cited
callout past a cut, which is simply not attached. A cited caption whose table
is cut from the claim is trimmed with the table. Event entry ids are
resolved last, so a tail fragment trimmed in pass 1 and joined in pass 2
reports under the entry it ended up in; a definition that left no entry
reports under the id it would have had.

Instances are located, not stitched: `collect_instances` returns the verified
instances whose block is in the flow, and `instances_outside_flow` counts the
ones left out because their block is furniture, a skip, or a picture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from . import textnorm
from .calibration import Calibration
from .models import (
    Attachment,
    Block,
    BlockRole,
    Entry,
    EntryKind,
    Instance,
    StitchEvent,
    StitchOutcome,
    StitchResult,
    StopSignal,
    TaggedDefinition,
    VerifiedPage,
)

_CALLOUT_ROLES = ("example", "note")
_HEADING_KINDS = ("heading", "section_heading")


# --------------------------------------------------------------------------
# Working state. None of it leaves this module.
# --------------------------------------------------------------------------


@dataclass(eq=False)
class _Fragment:
    """One verified definition on its own page, as pass 1 leaves it."""

    page: int
    seq: int  # input order across the run; the tie-break everywhere
    definition: TaggedDefinition
    name: str  # id of the first cited block: names the fragment if it is dropped
    body: list[Block] = field(default_factory=list)
    callouts: list[Block] = field(default_factory=list)  # cited example/note blocks
    captions: dict[str, list[Block]] = field(default_factory=dict)  # table id -> cited captions that left the body to attach with it
    reach: Block | None = None  # the last block it cited, whatever its role: where its span ends
    stop: StopSignal | None = None  # the ceiling that took body blocks from it, if one did
    limit: int | None = None  # flow index of the earliest ceiling in its span: nothing at or past it is this fragment's
    owner: _Builder | None = None
    noted: bool = False  # an event already names this fragment


@dataclass(eq=False)
class _Builder:
    """An entry under construction: a head fragment plus what it was joined to."""

    entry_id: str
    head: _Fragment
    body: list[Block]
    continues: bool  # the hint on the last fragment joined
    stop: StopSignal | None  # set once a ceiling ended it; None while it may still run on

    @property
    def last_page(self) -> int:
        return self.body[-1].page


@dataclass(eq=False)
class _Ceiling:
    """The earliest stop on a page, and the body blocks above it."""

    index: int  # flow index of the stopping block; len(flow) when the page has no ceiling
    signal: StopSignal | None
    block: Block | None
    clear: list[Block]  # body blocks above the ceiling, callouts and sidebars left out


@dataclass(eq=False)
class _Note:
    """An event whose entry id is not known until every join is settled."""

    outcome: StitchOutcome
    target: _Fragment | _Builder
    page: int
    signal: StopSignal | None
    block_id: str | None


def _same_term(a: str, b: str) -> bool:
    """Two terms that are the same name once folded. An empty term names nothing."""
    folded = textnorm.fold(a)
    return bool(folded) and folded == textnorm.fold(b)


def _sentence_turns(last: Block, first: Block) -> bool:
    """The shape of a sentence that turned a page: no terminal punctuation
    before the turn, a lower-case opening after it."""
    return not textnorm.ends_sentence(last.text) and textnorm.opens_lowercase(first.text)


class _Stitcher:
    def __init__(self, cal: Calibration, pages: Iterable[VerifiedPage]) -> None:
        self.cal = cal
        self.book = cal.book.book
        self.flow = cal.flow
        self.idx = cal.flow_index
        # cal.page_flow rescans the whole flow; index the pages once.
        self.page_blocks: dict[int, list[Block]] = {}
        self.pos: dict[str, int] = {}
        for block in self.flow:
            on_page = self.page_blocks.setdefault(block.page, [])
            self.pos[block.id] = len(on_page)
            on_page.append(block)

        self.pages = sorted(pages, key=lambda vp: vp.page)
        for vp in self.pages:
            if vp.book != self.book:
                raise ValueError(f"page {vp.page} is tagged for book {vp.book!r}, calibration is for {self.book!r}")
        self.tagged = {vp.page for vp in self.pages}

        # First role stated for a block wins; a role for a block outside the
        # page's flow says nothing this stage can use.
        self.roles: dict[str, BlockRole] = {}
        for vp in self.pages:
            for tagged in vp.block_roles:
                i = self.idx.get(tagged.block_id)
                if i is not None and self.flow[i].page == vp.page:
                    self.roles.setdefault(tagged.block_id, tagged.role)

        self.frags: dict[int, list[_Fragment]] = {}  # page -> surviving fragments in flow order
        self.builders: list[_Builder] = []
        self.notes: list[_Note] = []
        self._seq = 0

    # -- what a block is, as far as stitching cares -----------------------

    def _is_callout(self, block: Block) -> bool:
        """An example or a note. The role decides whatever the block's kind:
        a callout never ends an entry, not even one whose label line is
        shaped like a heading."""
        return self.roles.get(block.id) in _CALLOUT_ROLES

    def _is_transparent(self, block: Block) -> bool:
        """Neither body nor ceiling: a carry passes over it. A callout always
        is. A sidebar block is unless its kind stops a passage by itself, so a
        sidebar's own heading still ends a carry."""
        role = self.roles.get(block.id)
        return role in _CALLOUT_ROLES or (role == "sidebar" and not self.cal.is_stop(block))

    def _is_caption(self, block: Block) -> bool:
        return self.cal.kind(block) == "caption" or self.roles.get(block.id) == "caption"

    def _neighbour(self, block: Block, step: int) -> Block | None:
        """The flow block `step` places away on the same page."""
        on_page = self.page_blocks[block.page]
        at = self.pos[block.id] + step
        return on_page[at] if 0 <= at < len(on_page) else None

    def _labelled_table(self, caption: Block) -> Block | None:
        """The table a caption labels, by the rule `tables.py` uses (decision
        D15). A caption Docling linked to a float labels that float only:
        Docling orders a caption after its float even when it is printed
        above, so position would hand each table its neighbour's caption. A
        linked caption whose parent is not a table in the flow labels no
        table. Only a caption with no link is placed by position: the table
        directly below it, else the table directly above it, on its own page.
        A table is never the caption of another table, whatever its role."""
        if self.cal.kind(caption) == "table":
            return None
        if caption.parent_id is not None:
            at = self.idx.get(caption.parent_id)
            parent = self.flow[at] if at is not None else None
            return parent if parent is not None and self.cal.kind(parent) == "table" else None
        for step in (1, -1):
            beside = self._neighbour(caption, step)
            if beside is not None and self.cal.kind(beside) == "table":
                return beside
        return None

    # -- events -----------------------------------------------------------

    def _note(
        self,
        outcome: StitchOutcome,
        target: _Fragment | _Builder,
        page: int,
        signal: StopSignal | None = None,
        block_id: str | None = None,
    ) -> None:
        if isinstance(target, _Fragment):
            target.noted = True
        self.notes.append(_Note(outcome, target, page, signal, block_id))

    def _trim(self, frag: _Fragment, block: Block, signal: StopSignal | None) -> None:
        self._note("trimmed", frag, block.page, signal, block.id)

    def _cut(self, frag: _Fragment, lost: list[Block], signal: StopSignal | None) -> None:
        """Record body blocks taken from a claim, in flow order. A table that
        goes takes with it the captions the claim cited for it: they left the
        body to be attached with that table, and now have nothing to attach
        with, so each gets its own event."""
        gone = list(lost)
        for block in lost:
            gone.extend(frag.captions.pop(block.id, ()))
        for block in sorted(gone, key=lambda b: self.idx[b.id]):
            self._trim(frag, block, signal)

    def _events(self) -> tuple[StitchEvent, ...]:
        events: list[StitchEvent] = []
        for note in self.notes:
            target = note.target
            if isinstance(target, _Builder):
                entry_id = target.entry_id
            elif target.owner is not None:
                entry_id = target.owner.entry_id
            elif target.name:
                entry_id = f"{self.book}:{target.name}"  # the entry it would have been
            else:
                continue  # a definition that cited nothing has no name to report under
            events.append(
                StitchEvent(outcome=note.outcome, entry_id=entry_id, page=note.page, signal=note.signal, block_id=note.block_id)
            )
        # Stable: by page, then in the order the decisions were made.
        return tuple(sorted(events, key=lambda e: e.page))

    # -- pass 1: fragments (rule 1) ---------------------------------------

    def _cited(self, definition: TaggedDefinition, page: int) -> list[Block]:
        """The definition's blocks that the page's flow holds, in flow order.
        Furniture, skips, and pictures are not in the flow and drop out here."""
        seen: set[str] = set()
        cited: list[Block] = []
        for block_id in definition.block_ids:
            i = self.idx.get(block_id)
            if i is None or block_id in seen or self.flow[i].page != page:
                continue
            seen.add(block_id)
            cited.append(self.flow[i])
        cited.sort(key=lambda b: self.idx[b.id])
        return cited

    def _fragment(self, definition: TaggedDefinition, page: int) -> _Fragment:
        """What the definition cited on its page, sorted into body, callouts,
        and what is neither. A cited sidebar block is its own node. A cited
        caption-role block that labels a table (`_labelled_table`) is never
        body: when it labels one of the claim's own tables it leaves silently,
        to be attached with that table in pass 3; otherwise it is released,
        with an event, to whichever entry holds the table it does label, and
        to residue when none does. Nothing is
        bounded here: `_bound` does that once every opening on the page is
        known."""
        cited = self._cited(definition, page)
        name = cited[0].id if cited else (definition.block_ids[0] if definition.block_ids else "")
        frag = _Fragment(page=page, seq=self._seq, definition=definition, name=name)
        self._seq += 1
        frag.reach = cited[-1] if cited else None

        body: list[Block] = []
        for block in cited:
            if self._is_callout(block):
                frag.callouts.append(block)
            elif self.roles.get(block.id) == "sidebar":
                self._trim(frag, block, None)  # a sidebar is its own node
            else:
                body.append(block)

        tables = {b.id for b in body if self.cal.kind(b) == "table"}
        for block in body:
            table = self._labelled_table(block) if self.roles.get(block.id) == "caption" else None
            if table is None:
                frag.body.append(block)
            elif table.id not in tables:
                self._trim(frag, block, None)  # it labels a table this claim does not hold
            else:
                frag.captions.setdefault(table.id, []).append(block)  # pass 3 attaches it with the table
        return frag

    def _settle_openings(self, frags: list[_Fragment]) -> list[_Fragment]:
        """One fragment per opening block; returns the fragments that keep a
        body. An entry is named by its first block, so two definitions that
        open on the same block cannot both be entries: the one given first
        keeps its claim and the other is dropped whole, every body block with
        an event. What is left of the loser is not made into an entry that
        opens where the model opened nothing."""
        owner: dict[str, _Fragment] = {}
        survivors: list[_Fragment] = []
        for frag in sorted(frags, key=lambda f: f.seq):
            if not frag.body:
                continue
            opening = frag.body[0]
            if opening.id not in owner:
                owner[opening.id] = frag
                survivors.append(frag)
                continue
            self._trim(frag, opening, "next_entry")  # it is another entry's opening
            self._cut(frag, [*frag.body[1:], *frag.captions.pop(opening.id, ())], None)
            frag.body = []
        return survivors

    def _bound(self, frag: _Fragment, openings: set[str], others: set[str]) -> None:
        """Cut a same-page claim at the earliest ceiling inside its span.

        The span runs from the block after the claim's first body block to
        the last block it cited. The ceilings are the three that do not
        depend on what was cited: a heading, a body-size section heading, and
        the opening of another definition on the page (`openings`, the
        claim's own left out). They are read through `_hard_signals` and
        `_is_transparent`, exactly as `_ceiling` reads them for a page turn,
        so the two passes cannot disagree about what stops a passage: a
        heading the claim never cited cuts it, a callout shaped like a
        heading does not (decision D9), a sidebar's own heading does.

        Body blocks at or past the cut are trimmed with an event naming the
        signal and stay unclaimed, and a table that goes takes its cited
        captions with it (`_cut`). `stop` is set only when a body block was
        cut; `limit` is set either way, so a callout cited past the ceiling
        is not attached by citation. A table or a pitch gap inside the span
        does not cut: within one page that is the model's call.

        One opening is not a ceiling (decision D25): a list item that opens
        its own definition, when the claim began before the list. A passage
        that introduces a list, whose items are each defined in their own
        right, runs on to whatever it cited after the list. The claim keeps
        its cited blocks on both sides and gives up, with an event each, the
        ones another definition on the page holds (`others`). The list label
        is Docling's, so this reads the page and not the model."""
        assert frag.reach is not None
        on_page = self.page_blocks[frag.page]
        span = on_page[self.pos[frag.body[0].id] + 1 : self.pos[frag.reach.id] + 1]
        before_list = frag.body[0].label != "list_item"
        nested = False
        for block in span:
            if self._is_transparent(block):
                continue
            hits = self._hard_signals(block, openings)
            if not hits:
                continue
            if hits == ["next_entry"] and before_list and block.label == "list_item":
                nested = True
                continue
            frag.limit = self.idx[block.id]
            kept = [b for b in frag.body if self.idx[b.id] < frag.limit]
            cut = frag.body[len(kept) :]
            if cut:
                frag.stop = hits[0]
                self._cut(frag, cut, hits[0])
                frag.body = kept
            break
        if nested:
            for block in [b for b in frag.body[1:] if b.id in others]:
                self._trim(frag, block, "next_entry")
            frag.body = [frag.body[0], *(b for b in frag.body[1:] if b.id not in others)]

    def _build_fragments(self) -> None:
        by_page: dict[int, list[_Fragment]] = {}
        for vp in self.pages:
            for definition in vp.definitions:
                by_page.setdefault(vp.page, []).append(self._fragment(definition, vp.page))
        for page, frags in by_page.items():
            alive = self._settle_openings(frags)
            # Every opening on the page is known before any claim is bounded.
            # A claim's first body block is never cut, so the set cannot
            # change under the walk: the whole page is consulted, as it is
            # for a carry.
            openings = {frag.body[0].id for frag in alive}
            cited = {frag.seq: {b.id for b in frag.body} for frag in alive}
            for frag in alive:
                others = {i for seq, ids in cited.items() if seq != frag.seq for i in ids}
                self._bound(frag, openings - {frag.body[0].id}, others)
            for frag in frags:
                if not frag.body and not frag.noted:
                    # Nothing was left to be a body and no event says why yet.
                    self._note("trimmed", frag, page, None, frag.name or None)
            alive.sort(key=lambda f: (self.idx[f.body[0].id], f.seq))
            self.frags[page] = alive

    # -- the five ceilings ------------------------------------------------

    def _hard_signals(self, block: Block, openings: set[str]) -> list[StopSignal]:
        """The ceilings that hold wherever the block stands: a heading, a
        body-size section heading, the opening of another entry. They bound a
        same-page claim (`_bound`) as well as a page-turn carry."""
        kind = self.cal.kind(block)
        hits: list[StopSignal] = []
        if kind == "heading":
            hits.append("heading")
        if kind == "section_heading":
            hits.append("section_heading")
        if block.id in openings:
            hits.append("next_entry")
        return hits

    def _signals(self, block: Block, prev_body: Block | None, openings: set[str]) -> list[StopSignal]:
        """Every ceiling this block is to a page-turn carry, each judged on
        its own: the hard signals, then the top of a table and a pitch break,
        which stop a carry but not a claim made on the page itself."""
        kind = self.cal.kind(block)
        hits = self._hard_signals(block, openings)
        if kind == "table":
            hits.append("table_top")
        elif self._is_caption(block):
            # A caption set directly over a table is the top of that table.
            below = self._neighbour(block, 1)
            if below is not None and self.cal.kind(below) == "table" and not self._is_transparent(below):
                hits.append("table_top")
        # Pitch is measured between flow-adjacent body blocks only. Across a
        # callout, sidebar, or caption the gap would be that block's height.
        if prev_body is not None and kind == "body" and self.cal.is_pitch_break(prev_body, block):
            hits.append("pitch_break")
        return hits

    def _ceiling(self, page: int, tail: _Fragment | None) -> _Ceiling:
        """Walk the page's flow from its first block to the earliest ceiling.

        Both the flagged join and the unflagged carry read the page through
        this one function. Openings are gathered for the whole page before the
        walk starts; `tail` is the fragment being joined, whose own opening is
        not a ceiling to itself.
        """
        openings = {f.body[0].id for f in self.frags.get(page, ()) if f is not tail}
        clear: list[Block] = []
        prev_body: Block | None = None
        for block in self.page_blocks.get(page, ()):
            if self._is_transparent(block):
                prev_body = None
                continue
            hits = self._signals(block, prev_body, openings)
            if hits:
                return _Ceiling(self.idx[block.id], hits[0], block, clear)
            if self._is_caption(block):
                prev_body = None  # a caption labels something else; a carry does not read it
                continue
            clear.append(block)
            prev_body = block
        return _Ceiling(len(self.flow), None, None, clear)

    # -- pass 2: seams (rules 2 and 3) ------------------------------------

    def _ran_out(self, builder: _Builder) -> bool:
        """True when the entry ran out of page: no ceiling ended it and only
        callouts and sidebar text stand between its last block and the foot."""
        if builder.stop is not None:
            return False
        last = builder.body[-1]
        after = self.page_blocks[last.page][self.pos[last.id] + 1 :]
        return all(self._is_transparent(b) for b in after)

    def _join(self, lead: _Builder, tail: _Fragment, kept: list[Block], ceiling: _Ceiling) -> None:
        cut = tail.body[len(kept) :]
        self._cut(tail, cut, ceiling.signal)
        if tail.limit is not None and tail.limit <= ceiling.index:
            lead.stop = tail.stop  # the tail's own pass-1 cut is the page's earliest ceiling
        elif cut or tail.stop is not None:
            lead.stop = ceiling.signal
        else:
            lead.stop = None
        # Nothing the tail cited at or past the ceiling is the entry's, body
        # or callout.
        if tail.limit is None or ceiling.index < tail.limit:
            tail.limit = ceiling.index
        lead.body.extend(kept)
        lead.continues = tail.definition.continues
        tail.owner = lead
        self._note("joined", lead, tail.page, None, kept[0].id)

    def _seam(self, page: int, evaluated: set[int]) -> None:
        """Settle the turn from `page` to the page after it."""
        here = [b for b in self.builders if b.last_page == page]
        lead = next((b for b in here if self._ran_out(b)), None)
        for builder in here:
            if builder.continues and builder is not lead:
                # Flagged to continue, but a ceiling or the end of its claim
                # ended it with page left below.
                self._note("flag_rejected", builder, page, builder.stop or "end_of_claim")

        after = page + 1
        tails = [f for f in self.frags.get(after, ()) if f.definition.continued_from_previous]
        evaluated.update(f.seq for f in tails)
        if lead is None:
            for tail in tails:
                self._note("flag_rejected", tail, after)
            return

        joined = False
        blocked: _Ceiling | None = None
        for tail in tails:
            ceiling = self._ceiling(after, tail)
            kept = [] if joined else [b for b in tail.body if self.idx[b.id] < ceiling.index]
            if not kept:
                self._note("flag_rejected", tail, after, ceiling.signal, ceiling.block.id if ceiling.block else None)
                blocked = blocked or ceiling
            elif (
                not lead.continues
                and not _sentence_turns(lead.body[-1], kept[0])
                and not _same_term(lead.head.definition.term, tail.definition.term)
            ):
                # One-sided, and nothing on the page backs it: the head was
                # not flagged, the sentence did not turn, and the tail does
                # not name the head's term (decision D24).
                self._note("flag_rejected", tail, after)
            else:
                self._join(lead, tail, kept, ceiling)
                joined = True
        if joined or not lead.continues:
            return

        # The head is flagged and nothing was joined to it.
        if blocked is not None:
            self._reject_lead(lead, page, blocked)
        elif after not in self.page_blocks or after not in self.tagged:
            # No page to carry onto, or a page whose openings are unknown.
            end = page == max(self.page_blocks)
            self._note("flag_rejected", lead, page, "end_of_book" if end else None)
        else:
            ceiling = self._ceiling(after, None)
            if not ceiling.clear:
                self._reject_lead(lead, page, ceiling)
            elif not _sentence_turns(lead.body[-1], ceiling.clear[0]):
                self._note("flag_rejected", lead, page)
            else:
                lead.body.extend(ceiling.clear)
                lead.continues = False
                lead.stop = ceiling.signal
                self._note("carry_unflagged", lead, after, ceiling.signal, ceiling.clear[0].id)

    def _reject_lead(self, lead: _Builder, page: int, ceiling: _Ceiling) -> None:
        self._note("flag_rejected", lead, page, ceiling.signal, ceiling.block.id if ceiling.block else None)
        if not ceiling.clear and ceiling.signal is not None:
            lead.stop = ceiling.signal  # the ceiling sat directly over the turn

    def _stitch_seams(self) -> None:
        evaluated: set[int] = set()
        for page in sorted(self.tagged):
            for frag in self.frags.get(page, ()):
                if frag.owner is not None:
                    continue  # already joined as a tail
                if frag.definition.continued_from_previous and frag.seq not in evaluated:
                    self._note("flag_rejected", frag, page)  # the page before was never tagged
                builder = _Builder(
                    entry_id=f"{self.book}:{frag.body[0].id}",
                    head=frag,
                    body=list(frag.body),
                    continues=frag.definition.continues,
                    stop=frag.stop,
                )
                frag.owner = builder
                self.builders.append(builder)
            self._seam(page, evaluated)

    # -- pass 3: sidebars, attachments, finish ----------------------------

    def _seams(self, body: list[Block]) -> int:
        """Turns crossed, counted along the flow between consecutive body blocks."""
        turns = 0
        for a, b in zip(body, body[1:]):
            for i in range(self.idx[a.id], self.idx[b.id]):
                if self.cal.turn(self.flow[i], self.flow[i + 1]) != "none":
                    turns += 1
        return turns

    def _ends_book(self, last: Block) -> bool:
        return all(self._is_transparent(b) for b in self.flow[self.idx[last.id] + 1 :])

    def _sidebar_term(self, run: list[Block]) -> str:
        first = run[0]
        if self.cal.kind(first) in _HEADING_KINDS:
            return textnorm.clean(first.text)
        above = self._neighbour(first, -1)
        if above is not None and self.cal.kind(above) in _HEADING_KINDS and self.cal.turn(above, first) == "none":
            return textnorm.clean(above.text)
        return textnorm.snippet(first.text)

    def _sidebar_entry(self, run: list[Block], stop: StopSignal | None) -> Entry:
        first = run[0]
        if stop is None:
            stop = "end_of_book" if run[-1] is self.flow[-1] else "end_of_claim"
        return Entry(
            entry_id=f"{self.book}:{first.id}",
            book=self.book,
            term=self._sidebar_term(run),
            kind="sidebar",
            block_ids=tuple(b.id for b in run),
            pages=tuple(sorted({s.page for b in run for s in b.spans})),
            # No model quote exists for a role-derived node: the opening of
            # the first block stands in, so a quote still occurs in its block.
            quote=textnorm.clean(first.text)[: textnorm.SNIPPET_MAX].strip(),
            stop=stop,
            seams=self._seams(run),
        )

    def _sidebars(self) -> list[Entry]:
        """Each run of consecutive sidebar-role blocks on one page is a node.
        A heading inside a run starts the next sidebar."""
        entries: list[Entry] = []
        run: list[Block] = []
        for block in self.flow:
            if self.roles.get(block.id) != "sidebar":
                if run:
                    entries.append(self._sidebar_entry(run, None))
                    run = []
                continue
            if run and block.page != run[-1].page:
                entries.append(self._sidebar_entry(run, None))
                run = []
            elif run and self.cal.kind(block) in _HEADING_KINDS:
                entries.append(self._sidebar_entry(run, self.cal.kind(block)))
                run = []
            run.append(block)
        if run:
            entries.append(self._sidebar_entry(run, None))
        return entries

    def _attachments(self) -> dict[str, list[Block]]:
        """Entry id -> attached blocks, each attached once.

        A callout goes to the entry whose fragment cited it, else the entry it
        sits in, else the entry it directly follows on the same page. A
        caption-role block goes to the entry whose body holds the table it
        labels (`_labelled_table`, decision D15), cited or not; a caption
        that labels no table in an entry attaches nowhere."""
        attached: dict[str, list[Block]] = {b.entry_id: [] for b in self.builders}
        taken: set[str] = set()
        in_body: dict[str, _Builder] = {}
        ends: dict[str, _Builder] = {}
        spans: list[tuple[int, int, _Builder]] = []
        for builder in self.builders:
            for block in builder.body:
                in_body[block.id] = builder
            ends[builder.body[-1].id] = builder
            spans.append((self.idx[builder.body[0].id], self.idx[builder.body[-1].id], builder))
        spans.sort(key=lambda s: (s[0], s[1]))

        def attach(builder: _Builder, block: Block) -> None:
            taken.add(block.id)
            attached[builder.entry_id].append(block)

        fragments = sorted((f for frags in self.frags.values() for f in frags), key=lambda f: f.seq)
        for frag in fragments:
            if frag.owner is None:
                continue
            for block in frag.callouts:
                within = frag.limit is None or self.idx[block.id] < frag.limit
                if within and block.id not in taken and block.id not in in_body:
                    attach(frag.owner, block)

        for block in self.flow:
            if block.id in taken or block.id in in_body:
                continue
            role = self.roles.get(block.id)
            owner: _Builder | None = None
            if role in _CALLOUT_ROLES:
                at = self.idx[block.id]
                # The innermost entry around it: a nested definition sits
                # inside the span of the passage that introduces its list.
                around = [(hi - lo, lo, b) for lo, hi, b in spans if lo < at < hi]
                owner = min(around, key=lambda s: s[:2])[2] if around else None
                if owner is None:
                    before = self._neighbour(block, -1)
                    while before is not None and self._is_callout(before):
                        before = self._neighbour(before, -1)
                    owner = ends.get(before.id) if before is not None else None
            elif role == "caption":
                table = self._labelled_table(block)
                owner = in_body.get(table.id) if table is not None else None
            if owner is not None:
                attach(owner, block)
        return attached

    def _kind(self, builder: _Builder) -> EntryKind:
        """The entry's kind. What a block is comes from the extraction, so a
        body that is a table with nothing but headings beside it is a table
        whatever the model called it (decision D26). Anything else keeps the
        model's kind: no label tells a stat block or a sidebar from prose."""
        kinds = {self.cal.kind(b) for b in builder.body}
        if "table" in kinds and kinds <= {"table", *_HEADING_KINDS}:
            return "table"
        return builder.head.definition.kind

    def _entry(self, builder: _Builder, attached: list[Block]) -> Entry:
        head = builder.head.definition
        stop = builder.stop
        if stop is None:
            stop = "end_of_book" if self._ends_book(builder.body[-1]) else "end_of_claim"
        attached = sorted(attached, key=lambda b: self.idx[b.id])
        return Entry(
            entry_id=builder.entry_id,
            book=self.book,
            term=head.term,
            kind=self._kind(builder),
            block_ids=tuple(b.id for b in builder.body),
            attachments=tuple(Attachment(block_id=b.id, role=self.roles[b.id]) for b in attached),
            pages=tuple(sorted({s.page for b in builder.body for s in b.spans})),
            quote=head.quote,
            stop=stop,
            seams=self._seams(builder.body),
        )

    def run(self) -> StitchResult:
        self._build_fragments()
        self._stitch_seams()
        attached = self._attachments()
        entries = [self._entry(b, attached[b.entry_id]) for b in self.builders]
        entries.extend(self._sidebars())
        entries.sort(key=lambda e: self.idx[e.block_ids[0]])
        return StitchResult(entries=tuple(entries), events=self._events())


# --------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------


def stitch(cal: Calibration, pages: Iterable[VerifiedPage]) -> StitchResult:
    """Join each page's verified definitions into whole entries, in flow order
    of their first block, with one event per decision that claimed less than
    the model asked for."""
    return _Stitcher(cal, pages).run()


def _instances(cal: Calibration, pages: Iterable[VerifiedPage]) -> tuple[tuple[Instance, ...], int]:
    """The instances whose block is in the flow, and the number whose block is
    not. One walk feeds both public functions, so the list and the count
    cannot disagree."""
    book = cal.book.book
    in_flow = cal.flow_index
    counts: dict[str, int] = {}
    instances: list[Instance] = []
    outside = 0
    for vp in sorted(pages, key=lambda p: p.page):
        if vp.book != book:
            raise ValueError(f"page {vp.page} is tagged for book {vp.book!r}, calibration is for {book!r}")
        for tagged in vp.instances:
            if tagged.block_id not in in_flow:
                outside += 1
                continue
            n = counts.get(tagged.block_id, 0)
            counts[tagged.block_id] = n + 1
            instances.append(
                Instance(
                    instance_id=f"{book}:{tagged.block_id}:{n}",
                    book=book,
                    term=tagged.term,
                    block_id=tagged.block_id,
                    page=vp.page,
                    quote=tagged.quote,
                )
            )
    return tuple(instances), outside


def collect_instances(cal: Calibration, pages: Iterable[VerifiedPage]) -> tuple[Instance, ...]:
    """One `Instance` per verified instance whose block is in the flow: pages
    ascending, input order within a page, numbered per block from 0.

    An instance on a block the calibration keeps out of the flow is not
    returned: furniture, an authored skip, a picture, or text printed inside
    a picture (`Calibration.lettering`). A profile override written after a
    page was tagged therefore reaches stored instances as it reaches
    definitions. `instances_outside_flow` gives the number left out."""
    return _instances(cal, pages)[0]


def instances_outside_flow(cal: Calibration, pages: Iterable[VerifiedPage]) -> int:
    """How many verified instances `collect_instances` left out because their
    block is not in the calibration's flow: furniture, a skip, a picture, or
    lettering inside one. A count for the build report, so the exclusion is
    never silent."""
    return _instances(cal, pages)[1]
