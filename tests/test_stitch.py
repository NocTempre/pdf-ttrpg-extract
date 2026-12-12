"""Stitch tests. Every page here is synthetic: invented words on BookBuilder's
two-column page, shaped like the failures the design rules record."""

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import textnorm
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import (
    Block,
    BlockOverride,
    StitchResult,
    TaggedDefinition,
    TaggedInstance,
    TaggedRole,
    VerifiedPage,
)
from ttrpg_extract.stitch import collect_instances, instances_outside_flow, stitch

# Body paragraphs. Each is two lines long and more than eight words, so none
# can be mistaken for a display heading or a body-size heading.
OPEN = "A glimmerstep lets the wanderer slip between two braced wardens and then"  # breaks off mid-sentence
FULL = "A glimmerstep lets the wanderer slip between two braced wardens unharmed."  # closes on a full stop
LOWER = "carry on toward the far ledge without drawing a single strike from either."  # opens lower-case
CAPITAL = "Wardens who brace against the ledge may answer a glimmerstep with a shove."
MORE = "Each warden passed this way loses its next answer until the round closes."
OTHER = "A stonehold is the stance a warden takes to stop a glimmerstep outright."
LATER = "Nothing in this paragraph belongs to the passage that crossed the page turn."
CALLOUT = "Example: Brakka slips past two wardens on the narrow span and reaches the far ledge with her lantern lit."
ASIDE = "The first printing called this manoeuvre a shimmerwalk, and older tables may still use that name today."
GRID = [["Roll", "Outcome"], ["1", "Stumble"], ["2", "Slip past"]]


# -- helpers ---------------------------------------------------------------


def cal_for(builder: BookBuilder, **profile_changes) -> Calibration:
    book = builder.build()
    return Calibration(book, profile_for(book, **profile_changes))


def narrow(builder: BookBuilder, block: Block) -> Block:
    """Shorten a block's box so it does not fill the measure: the shape of a
    body-size heading."""
    box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
    slim = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})
    builder.blocks[builder.blocks.index(block)] = slim
    return slim


def defn(term: str, blocks, *, continues: bool = False, prev: bool = False, kind: str = "mechanic") -> TaggedDefinition:
    return TaggedDefinition(
        term=term,
        kind=kind,
        block_ids=[b.id for b in blocks],
        quote=blocks[0].text[:12],
        continues=continues,
        continued_from_previous=prev,
    )


def vpage(page: int, defs=(), roles=(), instances=(), book: str = "synth") -> VerifiedPage:
    return VerifiedPage(
        request_id=f"{book}-p{page:04d}",
        book=book,
        page=page,
        definitions=tuple(defs),
        instances=tuple(instances),
        block_roles=tuple(TaggedRole(block_id=b.id, role=r) for b, r in roles),
    )


def ids(*blocks: Block) -> tuple[str, ...]:
    return tuple(b.id for b in blocks)


def eid(block: Block) -> str:
    return f"synth:{block.id}"


def entry_of(result: StitchResult, first: Block):
    return next(e for e in result.entries if e.entry_id == eid(first))


def outcomes(result: StitchResult) -> list[str]:
    return [e.outcome for e in result.events]


def events(result: StitchResult, outcome: str):
    return [e for e in result.events if e.outcome == outcome]


def run(cal: Calibration, pages, dropped=()) -> StitchResult:
    """Stitch, then check the invariants every result must hold. `dropped`
    names definitions that left no entry; their events may cite a missing id."""
    result = stitch(cal, pages)
    claimed: list[str] = []
    for entry in result.entries:
        assert entry.entry_id == f"{entry.book}:{entry.block_ids[0]}"
        assert list(entry.pages) == sorted(set(entry.pages))
        assert set(entry.pages) == {cal.by_id[b].page for b in entry.block_ids}
        assert [cal.flow_index[b] for b in entry.block_ids] == sorted(cal.flow_index[b] for b in entry.block_ids)
        claimed.extend(entry.block_ids)
        claimed.extend(a.block_id for a in entry.attachments)
    assert len(claimed) == len(set(claimed)), "a block sits in two entries"
    firsts = [cal.flow_index[e.block_ids[0]] for e in result.entries]
    assert firsts == sorted(firsts), "entries are not in flow order"
    known = {e.entry_id for e in result.entries} | {eid(b) for b in dropped}
    assert {e.entry_id for e in result.events} <= known
    return result


def head_page(builder: BookBuilder, last: str = OPEN):
    """Page 1: a heading and one paragraph that runs to the foot of the page."""
    h = builder.heading("Glimmerstep")
    a = builder.text(last)
    builder.footer("Synthetic Rulebook 1")  # furniture: not part of the flow
    builder.page_turn()
    return h, a


# -- the five ceilings -----------------------------------------------------

CEILINGS = ["heading", "section_heading", "next_entry", "table_top", "pitch_break"]


def ceiling_book(signal: str):
    """Page 1 breaks off mid-sentence. Page 2 holds two carry paragraphs, then
    the named ceiling, then a paragraph past it."""
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    c1 = b.text(MORE)
    if signal == "heading":
        stop = b.heading("Stonehold")
    elif signal == "section_heading":
        stop = narrow(b, b.add("Falling Hazards", height=11.0))
    elif signal == "next_entry":
        stop = b.text(OTHER)
    elif signal == "table_top":
        stop = b.table(GRID)
    else:
        b.gap(40)
        stop = b.text(CAPITAL)
    z = b.text(LATER)
    return b, h, a, c0, c1, stop, z


@pytest.mark.parametrize("signal", CEILINGS)
def test_each_ceiling_ends_an_unflagged_carry(signal):
    b, h, a, c0, c1, stop, z = ceiling_book(signal)
    cal = cal_for(b)
    assert cal.turn(a, c0) == "page"
    assert cal.kind(stop) == {"heading": "heading", "section_heading": "section_heading", "table_top": "table"}.get(signal, "body")
    if signal == "pitch_break":
        assert cal.is_pitch_break(c1, stop)
    page2 = [defn("Stonehold", [stop])] if signal == "next_entry" else []

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, page2)])

    entry = entry_of(result, h)
    assert entry.block_ids == ids(h, a, c0, c1)
    assert entry.stop == signal
    assert entry.pages == (1, 2) and entry.seams == 1
    (carry,) = events(result, "carry_unflagged")
    assert (carry.entry_id, carry.page, carry.signal, carry.block_id) == (eid(h), 2, signal, c0.id)
    assert outcomes(result) == ["carry_unflagged"]


@pytest.mark.parametrize("signal", CEILINGS)
def test_each_ceiling_trims_a_flagged_tail(signal):
    b, h, a, c0, c1, stop, z = ceiling_book(signal)
    cal = cal_for(b)
    # The pitch break's stopping block is itself body, so the model can cite it.
    tail = defn("Glimmerstep", [c0, c1, stop, z], prev=True)
    page2 = [tail] + ([defn("Stonehold", [stop])] if signal == "next_entry" else [])

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, page2)])

    entry = entry_of(result, h)
    assert entry.block_ids == ids(h, a, c0, c1)
    assert entry.stop == signal
    trimmed = events(result, "trimmed")
    assert [(e.entry_id, e.signal, e.block_id) for e in trimmed] == [(eid(h), signal, stop.id), (eid(h), signal, z.id)]
    (joined,) = events(result, "joined")
    assert (joined.entry_id, joined.page, joined.block_id) == (eid(h), 2, c0.id)
    # The blocks past the ceiling are in no entry's body except the next entry's own opening.
    others = [e for e in result.entries if e.entry_id != eid(h)]
    assert [e.block_ids for e in others] == ([ids(stop)] if signal == "next_entry" else [])


def test_earliest_ceiling_wins_over_a_later_heading():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    b.gap(40)
    far = b.text(MORE)
    grid = b.table(GRID)
    later = b.heading("Stonehold")
    cal = cal_for(b)
    assert cal.is_pitch_break(c0, far) and cal.kind(grid) == "table" and cal.kind(later) == "heading"

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2)])

    entry = entry_of(result, h)
    assert entry.block_ids == ids(h, a, c0)
    assert entry.stop == "pitch_break"


def test_earliest_ceiling_wins_for_a_flagged_tail():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    nxt = b.text(OTHER)
    grid = b.table(GRID)
    later = b.heading("Hazards")
    tail_end = b.text(LATER)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
            vpage(2, [defn("Glimmerstep", [c0, grid, tail_end], prev=True), defn("Stonehold", [nxt])]),
        ],
    )

    entry = entry_of(result, h)
    assert entry.block_ids == ids(h, a, c0)
    assert entry.stop == "next_entry"  # not the table, and not the heading after it
    assert {e.block_id for e in events(result, "trimmed")} == {grid.id, tail_end.id}
    assert {e.signal for e in events(result, "trimmed")} == {"next_entry"}


def test_a_block_that_is_two_ceilings_reports_the_first_named():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    top = b.heading("Stonehold")
    body = b.text(OTHER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [defn("Stonehold", [top, body])])])

    assert entry_of(result, h).block_ids == ids(h, a, c0)
    assert entry_of(result, h).stop == "heading"  # also the next entry's opening


def test_a_carry_runs_through_the_next_pages_column_turn():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    c1 = b.text(OPEN)
    b.column_turn()
    c2 = b.text(LOWER)
    b.heading("Stonehold")
    cal = cal_for(b)
    assert cal.turn(c1, c2) == "column"

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0, c1, c2)
    assert entry.seams == 2 and entry.pages == (1, 2) and entry.stop == "heading"


def test_a_rejected_tail_does_not_fall_back_to_a_carry():
    """The model named a tail and a ceiling refused it. The head then takes
    nothing, even though a sentence-shaped block stands above that ceiling."""
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    top = b.heading("Stonehold")
    below = b.text(MORE)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [defn("Glimmerstep", [below], prev=True)])],
    )

    assert entry_of(result, h).block_ids == ids(h, a)
    assert entry_of(result, h).stop == "end_of_claim"  # the heading did not sit directly over the turn
    assert entry_of(result, below).block_ids == ids(below)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("flag_rejected", eid(h), "heading", top.id),
        ("flag_rejected", eid(below), "heading", top.id),
    ]
    assert c0.id not in {i for e in result.entries for i in e.block_ids}


def test_openings_are_gathered_for_the_whole_page_before_the_carry():
    """The tail the model flagged sits below another entry's opening: the
    opening above it is a ceiling even though the tail is cited lower down."""
    b = BookBuilder()
    h, a = head_page(b)
    nxt = b.text(OTHER)
    c0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
            vpage(2, [defn("Glimmerstep", [c0], prev=True), defn("Stonehold", [nxt])]),
        ],
    )

    assert entry_of(result, h).block_ids == ids(h, a)
    assert entry_of(result, h).stop == "next_entry"
    assert entry_of(result, c0).block_ids == ids(c0)
    rejected = events(result, "flag_rejected")
    assert [(e.entry_id, e.page, e.signal, e.block_id) for e in rejected] == [
        (eid(h), 1, "next_entry", nxt.id),
        (eid(c0), 2, "next_entry", nxt.id),
    ]


# -- hints and ceilings ----------------------------------------------------


def test_both_flags_join_even_after_a_full_stop():
    """'Ended on a full stop with room below' is not evidence of an ending."""
    b = BookBuilder()
    h, a = head_page(b, last=FULL)
    c0 = b.text(CAPITAL)
    c1 = b.text(MORE)
    after = b.heading("Stonehold")
    cal = cal_for(b)
    assert textnorm.ends_sentence(a.text) and not textnorm.opens_lowercase(c0.text)

    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [defn("Glimmerstep cont.", [c0, c1], prev=True)])],
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0, c1)
    assert entry.term == "Glimmerstep" and entry.quote == h.text[:12]
    assert entry.stop == "end_of_claim"  # the claim ended above the heading; nothing was cut
    assert entry.pages == (1, 2) and entry.seams == 1
    assert outcomes(result) == ["joined"]


def test_both_flags_rejected_when_the_next_page_opens_with_a_heading():
    b = BookBuilder()
    h, a = head_page(b)
    top = b.heading("Stonehold")
    c0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [defn("Stonehold", [top, c0], prev=True)])],
    )

    assert entry_of(result, h).block_ids == ids(h, a)
    assert entry_of(result, h).stop == "heading"
    assert entry_of(result, top).block_ids == ids(top, c0)
    rejected = events(result, "flag_rejected")
    assert [(e.entry_id, e.page, e.signal, e.block_id) for e in rejected] == [
        (eid(h), 1, "heading", top.id),
        (eid(top), 2, "heading", top.id),
    ]
    assert outcomes(result) == ["flag_rejected", "flag_rejected"]


def test_flag_rejected_when_the_head_did_not_run_out_of_page():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(OPEN)
    below = b.text(CAPITAL)  # the page goes on below the claim
    b.page_turn()
    c0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [defn("Glimmerstep", [c0], prev=True)])],
    )

    assert entry_of(result, h).block_ids == ids(h, a)
    assert entry_of(result, h).stop == "end_of_claim"
    assert entry_of(result, c0).block_ids == ids(c0)
    rejected = events(result, "flag_rejected")
    assert [(e.entry_id, e.page, e.signal) for e in rejected] == [(eid(h), 1, "end_of_claim"), (eid(c0), 2, None)]
    assert below.id not in {i for e in result.entries for i in e.block_ids}


def test_unflagged_carry_needs_the_sentence_shape():
    for last, first, carried in [(OPEN, LOWER, True), (FULL, LOWER, False), (OPEN, CAPITAL, False)]:
        b = BookBuilder()
        h, a = head_page(b, last=last)
        c0 = b.text(first)
        b.heading("Stonehold")
        cal = cal_for(b)

        result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2)])

        (entry,) = result.entries
        if carried:
            assert entry.block_ids == ids(h, a, c0)
            assert entry.stop == "heading"
            assert outcomes(result) == ["carry_unflagged"]
        else:
            assert entry.block_ids == ids(h, a)
            assert entry.stop == "end_of_claim"
            (rejected,) = result.events
            assert (rejected.outcome, rejected.entry_id, rejected.page, rejected.signal) == ("flag_rejected", eid(h), 1, None)


def test_unflagged_carry_rejected_when_a_ceiling_sits_over_the_turn():
    b = BookBuilder()
    h, a = head_page(b)
    grid = b.table(GRID)
    b.text(LOWER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a) and entry.stop == "table_top"
    (rejected,) = result.events
    assert (rejected.outcome, rejected.signal, rejected.block_id) == ("flag_rejected", "table_top", grid.id)


def test_tail_flag_alone_joins_only_the_entry_that_ran_out_with_the_sentence_shape():
    def build(last: str, first: str, room_below: bool):
        b = BookBuilder()
        h = b.heading("Glimmerstep")
        a = b.text(last)
        if room_below:
            b.text(CAPITAL)
        b.page_turn()
        c0 = b.text(first)
        c1 = b.text(MORE)
        return b, h, a, c0, c1

    # The head is the last flow block of its page and the seam is a sentence.
    b, h, a, c0, c1 = build(OPEN, LOWER, room_below=False)
    result = run(cal_for(b), [vpage(1, [defn("Glimmerstep", [h, a])]), vpage(2, [defn("Tail", [c0, c1], prev=True)])])
    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0, c1) and entry.term == "Glimmerstep"
    assert outcomes(result) == ["joined"]

    # Otherwise the tail is its own entry.
    for last, first, room_below in [(FULL, LOWER, False), (OPEN, CAPITAL, False), (OPEN, LOWER, True)]:
        b, h, a, c0, c1 = build(last, first, room_below)
        result = run(cal_for(b), [vpage(1, [defn("Glimmerstep", [h, a])]), vpage(2, [defn("Tail", [c0, c1], prev=True)])])
        assert entry_of(result, h).block_ids == ids(h, a)
        assert entry_of(result, c0).block_ids == ids(c0, c1)
        assert entry_of(result, c0).term == "Tail"
        (rejected,) = result.events
        assert (rejected.outcome, rejected.entry_id, rejected.page) == ("flag_rejected", eid(c0), 2)


def test_tail_flag_with_no_tagged_page_before_it_is_rejected():
    b = BookBuilder()
    b.text(OPEN)
    b.page_turn()
    c0 = b.text(LOWER)
    result = run(cal_for(b), [vpage(2, [defn("Tail", [c0], prev=True)])])
    assert [e.block_ids for e in result.entries] == [ids(c0)]
    assert [(e.outcome, e.entry_id, e.page) for e in result.events] == [("flag_rejected", eid(c0), 2)]


def test_carry_refused_onto_a_page_that_was_never_tagged():
    """An untagged page has no known openings, so one ceiling is blind."""
    b = BookBuilder()
    h, a = head_page(b)
    b.text(LOWER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a) and entry.stop == "end_of_claim"
    assert [(e.outcome, e.signal) for e in result.events] == [("flag_rejected", None)]


def test_end_of_book():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(OPEN)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)])])

    (entry,) = result.entries
    assert entry.stop == "end_of_book"
    assert [(e.outcome, e.signal) for e in result.events] == [("flag_rejected", "end_of_book")]


def test_three_page_chain():
    b = BookBuilder()
    h, a = head_page(b, last=FULL)
    m0 = b.text(CAPITAL)
    m1 = b.text(OPEN)
    b.page_turn()
    t0 = b.text(LOWER)
    after = b.heading("Stonehold")
    t1 = b.text(LATER)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
            vpage(2, [defn("Glimmerstep", [m0, m1], continues=True, prev=True)]),
            vpage(3, [defn("Glimmerstep", [t0, after, t1], prev=True)]),
        ],
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, m0, m1, t0)
    assert entry.pages == (1, 2, 3) and entry.seams == 2
    assert entry.stop == "heading"
    assert [(e.outcome, e.page) for e in result.events] == [("joined", 2), ("trimmed", 3), ("trimmed", 3), ("joined", 3)]
    assert {e.entry_id for e in result.events} == {eid(h)}


def test_chain_of_an_unflagged_carry_then_a_flagged_tail():
    b = BookBuilder()
    h, a = head_page(b)
    m0 = b.text(LOWER)
    m1 = b.text(OPEN)
    b.page_turn()
    t0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2), vpage(3, [defn("Tail", [t0], prev=True)])],
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, m0, m1, t0)
    assert entry.seams == 2 and entry.stop == "end_of_book"
    assert outcomes(result) == ["carry_unflagged", "joined"]


def test_an_entry_that_ended_at_a_heading_collects_neither_the_next_column_nor_the_next_page():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    a2 = b.text(OPEN)
    b.column_turn()
    top = b.heading("Stonehold")
    x = b.text(LOWER)
    b.page_turn()
    c0 = b.text(LOWER)
    cal = cal_for(b)
    assert cal.turn(a2, top) == "column" and cal.kind(top) == "heading"

    # The model's claim ran through the heading into the second column and on.
    result = run(
        cal,
        [vpage(1, [defn("Glimmerstep", [h, a, a2, top, x], continues=True)]), vpage(2, [defn("Glimmerstep", [c0], prev=True)])],
    )

    entry = entry_of(result, h)
    assert entry.block_ids == ids(h, a, a2)
    assert entry.stop == "heading" and entry.seams == 0 and entry.pages == (1,)
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", "heading", top.id),
        ("trimmed", "heading", x.id),
        ("flag_rejected", "heading", None),
        ("flag_rejected", None, None),
    ]
    assert entry_of(result, c0).block_ids == ids(c0)


def test_a_claim_that_turns_a_column_counts_the_seam():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(OPEN)
    b.column_turn()
    x = b.text(LOWER)
    cal = cal_for(b)
    assert cal.turn(a, x) == "column"

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, x])])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, x) and entry.seams == 1 and entry.pages == (1,)


# -- rule 1: within a page -------------------------------------------------


def test_claim_is_put_in_flow_order_and_loses_furniture():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    foot = b.footer("Synthetic Rulebook 1")
    grid = b.table(GRID)
    c = b.text(MORE)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [c, grid, foot, h, a, a])])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, grid, c)  # the cited table stays
    assert entry.stop == "end_of_book" and result.events == ()


def test_heading_mid_claim_ends_the_entry_there():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    mid = narrow(b, b.add("Falling Hazards", height=11.0))
    c = b.text(MORE)
    cal = cal_for(b)
    assert cal.kind(mid) == "section_heading"

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, mid, c])])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a)
    assert entry.stop == "section_heading"
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", "section_heading", mid.id),
        ("trimmed", "section_heading", c.id),
    ]


def test_overlapping_claims_have_one_owner_each():
    """A claim ends at the opening of the next definition on its page. Nothing
    past that opening is the earlier claim's, opened by the neighbour or not."""
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    x = b.text(OTHER)
    y = b.text(MORE)
    cal = cal_for(b)

    for defs in (
        [defn("Glimmerstep", [h, a, x, y]), defn("Stonehold", [x, y])],
        [defn("Stonehold", [x, y]), defn("Glimmerstep", [h, a, x, y])],  # input order decides nothing here
    ):
        result = run(cal, [vpage(1, defs)])

        first, second = result.entries
        assert first.block_ids == ids(h, a) and first.stop == "next_entry"
        assert second.block_ids == ids(x, y)  # the neighbour keeps the paragraph under its own opening
        assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
            ("trimmed", eid(h), "next_entry", x.id),
            ("trimmed", eid(h), "next_entry", y.id),
        ]


@pytest.mark.parametrize("shape", ["heading", "section_heading"])
def test_a_heading_the_claim_did_not_cite_ends_it(shape):
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    mid = b.heading("Stonehold") if shape == "heading" else narrow(b, b.add("Falling Hazards", height=11.0))
    d = b.text(OTHER)
    cal = cal_for(b)
    assert cal.kind(mid) == shape

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, d])])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a)
    assert entry.stop == shape
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [("trimmed", eid(h), shape, d.id)]


def test_a_claim_cut_at_an_uncited_heading_does_not_carry_over_the_page():
    """The paragraph under the uncited heading ran to the foot of the page.
    It is not the claim's, so the claim did not run out of page."""
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    b.heading("Stonehold")
    d = b.text(OPEN)
    b.page_turn()
    c0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, d], continues=True)]), vpage(2)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a)
    assert entry.stop == "heading" and entry.pages == (1,) and entry.seams == 0
    assert [(e.outcome, e.page, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", 1, "heading", d.id),
        ("flag_rejected", 1, "heading", None),
    ]
    assert c0.id not in entry.block_ids


def test_a_neighbour_keeps_the_paragraph_under_its_own_heading():
    b = BookBuilder()
    h1 = b.heading("Glimmerstep")
    p1 = b.text(FULL)
    h2 = b.heading("Stonehold")
    p2 = b.text(OTHER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h1, p1, p2]), defn("Stonehold", [h2, p2])])])

    first, second = result.entries
    assert first.block_ids == ids(h1, p1)
    assert first.stop == "heading"  # also the neighbour's opening; the first-named signal is reported
    assert second.block_ids == ids(h2, p2)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(h1), "heading", p2.id),
    ]


def test_claims_do_not_interleave():
    """Two claims that share no block: the earlier one cited a paragraph on
    the far side of the later one's opening. It is left unclaimed."""
    b = BookBuilder()
    p1 = b.text(FULL)
    p2 = b.text(OTHER)
    p3 = b.text(MORE)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("glimmerstep", [p1, p3]), defn("stonehold", [p2])])])

    first, second = result.entries
    assert first.block_ids == ids(p1) and first.stop == "next_entry"
    assert second.block_ids == ids(p2)
    assert p3.id not in {i for e in result.entries for i in e.block_ids}
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(p1), "next_entry", p3.id),
    ]


def test_a_table_or_a_pitch_gap_inside_a_claim_does_not_cut_it():
    """Two of the five ceilings stop a carry only. Inside one page's claim a
    table the model skipped and a wide gap are the model's call."""
    b = BookBuilder()
    p1 = b.text(FULL)
    grid = b.table(GRID)
    b.gap(60)
    p2 = b.text(CAPITAL)
    cal = cal_for(b)
    assert cal.kind(grid) == "table" and cal.is_pitch_break(grid, p2)

    result = run(cal, [vpage(1, [defn("glimmerstep", [p1, p2])])])

    (entry,) = result.entries
    assert entry.block_ids == ids(p1, p2)
    assert result.events == ()


def test_an_uncited_callout_shaped_like_a_heading_does_not_cut_the_claim():
    """Decision D9 holds inside a page as it does across a turn."""
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    label = b.heading("Example of Play")
    body = b.text(CALLOUT)
    c = b.text(MORE)
    cal = cal_for(b)
    assert cal.kind(label) == "heading"

    roles = [(label, "example"), (body, "example")]
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, c])], roles=roles)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c)
    assert [x.block_id for x in entry.attachments] == [label.id, body.id]
    assert result.events == ()


def test_a_sidebars_own_heading_inside_a_claim_ends_it():
    """The same block ends a carry (see the sidebar tests): a claim on the
    page may not run past what a carry onto the page could not."""
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    title = b.heading("On Older Printings")
    pull = b.text(ASIDE)
    c = b.text(MORE)
    cal = cal_for(b)

    roles = [(title, "sidebar"), (pull, "sidebar")]
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, c])], roles=roles)])

    mechanic, sidebar = result.entries
    assert mechanic.block_ids == ids(h, a) and mechanic.stop == "heading"
    assert sidebar.block_ids == ids(title, pull) and sidebar.kind == "sidebar"
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [("trimmed", eid(h), "heading", c.id)]


def test_a_callout_cited_past_an_uncited_heading_is_not_attached_by_citation():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    h2 = b.heading("Stonehold")
    d = b.text(OTHER)
    box = b.text(CALLOUT)
    cal = cal_for(b)

    pages = [vpage(1, [defn("Glimmerstep", [h, a, box]), defn("Stonehold", [h2, d])], roles=[(box, "example")])]
    result = run(cal, pages)

    first, second = result.entries
    assert first.block_ids == ids(h, a) and first.attachments == ()
    assert first.stop == "end_of_claim"  # no body block was cut: the claim's own body ended above the heading
    assert [x.block_id for x in second.attachments] == [box.id]  # the entry it directly follows
    assert result.events == ()


def test_two_claims_opening_on_one_block_leave_one_entry():
    b = BookBuilder()
    a = b.text(FULL)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [a]), defn("Shimmerwalk", [a])])])

    (entry,) = result.entries
    assert entry.term == "Glimmerstep"
    assert [(e.outcome, e.entry_id, e.block_id) for e in result.events] == [("trimmed", eid(a), a.id)]


def test_the_later_of_two_claims_on_one_opening_is_dropped_whole():
    """An entry is named by its first block. The second claim's other blocks
    are not made into an entry that opens where the model opened nothing."""
    b = BookBuilder()
    a = b.text(FULL)
    x = b.text(CAPITAL)
    y = b.text(MORE)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [a, x]), defn("Shimmerwalk", [a, x, y])])])

    (entry,) = result.entries
    assert entry.term == "Glimmerstep" and entry.block_ids == ids(a, x)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(a), "next_entry", a.id),
        ("trimmed", eid(a), None, x.id),
        ("trimmed", eid(a), None, y.id),
    ]


def test_a_duplicate_claim_on_the_tails_first_block_does_not_block_the_join():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
            vpage(2, [defn("Glimmerstep", [c0], prev=True), defn("Shimmerwalk", [c0])]),
        ],
        dropped=[c0],  # the second claim left no entry; its event names the id it would have had
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0)
    assert [(e.outcome, e.entry_id, e.block_id) for e in result.events] == [
        ("trimmed", eid(c0), c0.id),
        ("joined", eid(h), c0.id),
    ]


# -- callouts, captions, sidebars -------------------------------------------


def test_callout_in_the_middle_and_at_the_end_attaches_and_ends_nothing():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    mid = b.text(CALLOUT)
    c = b.text(MORE)
    end = b.text("Note: a warden may not answer the same glimmerstep twice in a round.")
    nxt = b.heading("Stonehold")
    cal = cal_for(b)

    # Cited by the claim or not, a callout is an attachment and never body.
    for cited in ([h, a, mid, c, end], [h, a, c]):
        result = run(cal, [vpage(1, [defn("Glimmerstep", cited)], roles=[(mid, "example"), (end, "note")])])
        (entry,) = result.entries
        assert entry.block_ids == ids(h, a, c)
        assert [(x.block_id, x.role) for x in entry.attachments] == [(mid.id, "example"), (end.id, "note")]
        assert entry.stop == "end_of_claim" and result.events == ()


def test_callout_shaped_like_a_heading_does_not_end_its_entry():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    label = b.heading("Example of Play")
    body = b.text(CALLOUT)
    c = b.text(MORE)
    cal = cal_for(b)
    assert cal.kind(label) == "heading"

    roles = [(label, "example"), (body, "example")]
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, label, body, c])], roles=roles)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c)
    assert [x.block_id for x in entry.attachments] == [label.id, body.id]
    assert result.events == ()


def test_callout_inside_a_carry_is_neither_body_nor_ceiling():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    box = b.text(CALLOUT)  # three lines: wider than the pitch break if it were measured across
    c1 = b.text(MORE)
    stop = b.heading("Stonehold")
    cal = cal_for(b)
    assert cal.is_pitch_break(c0, c1), "the fixture must be able to trip a pitch measured across the callout"

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, roles=[(box, "example")])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0, c1)
    assert [(x.block_id, x.role) for x in entry.attachments] == [(box.id, "example")]
    assert entry.stop == "heading"


def test_callout_a_tail_cites_past_the_ceiling_is_not_attached():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    near = b.text(CALLOUT)
    b.heading("Stonehold")
    far = b.text(CALLOUT)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
            vpage(2, [defn("Glimmerstep", [c0, near, far], prev=True)], roles=[(near, "example"), (far, "example")]),
        ],
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0)
    assert [x.block_id for x in entry.attachments] == [near.id]  # the one above the heading only
    assert entry.stop == "end_of_claim" and outcomes(result) == ["joined"]


def test_callout_at_the_foot_of_the_page_does_not_stop_the_turn():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    box = b.text(CALLOUT)
    b.page_turn()
    top = b.text("Note: the span counts as narrow ground for every roll made upon it today.")
    c0 = b.text(CAPITAL)
    cal = cal_for(b)

    result = run(
        cal,
        [
            vpage(1, [defn("Glimmerstep", [h, a], continues=True)], roles=[(box, "example")]),
            vpage(2, [defn("Glimmerstep", [c0], prev=True)], roles=[(top, "note")]),
        ],
    )

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0)
    assert [x.block_id for x in entry.attachments] == [box.id, top.id]
    assert outcomes(result) == ["joined"]


def test_definition_made_only_of_a_callout_leaves_no_entry():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    box = b.text(CALLOUT)
    cal = cal_for(b)

    pages = [vpage(1, [defn("Glimmerstep", [h, a]), defn("Brakka", [box])], roles=[(box, "example")])]
    result = run(cal, pages, dropped=[box])

    (entry,) = result.entries
    assert [x.block_id for x in entry.attachments] == [box.id]
    assert [(e.outcome, e.entry_id, e.block_id) for e in result.events] == [("trimmed", eid(box), box.id)]


def test_caption_beside_an_entrys_table_attaches():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    cap = b.caption("Glimmerstep Outcomes")
    grid = b.table(GRID)
    cal = cal_for(b)
    assert cal.kind(cap) == "caption"

    for cited in ([h, a, cap, grid], [h, a, grid]):
        result = run(cal, [vpage(1, [defn("Glimmerstep", cited)], roles=[(cap, "caption")])])
        (entry,) = result.entries
        assert entry.block_ids == ids(h, a, grid)
        assert [(x.block_id, x.role) for x in entry.attachments] == [(cap.id, "caption")]

    # A table entry named by its caption opens on the table itself.
    result = run(cal, [vpage(1, [defn("Glimmerstep Outcomes", [cap, grid], kind="table")], roles=[(cap, "caption")])])
    (entry,) = result.entries
    assert entry.entry_id == eid(grid) and entry.kind == "table"
    assert [x.block_id for x in entry.attachments] == [cap.id]


def two_captioned_tables():
    """Docling's order for two captioned tables in a row: each float, then the
    caption filed under it, wherever the caption is printed (decision D15)."""
    b = BookBuilder()
    t1 = b.table(GRID)
    c1 = b.caption("Glimmerstep Outcomes", parent=t1)
    t2 = b.table([["Roll", "Stance"], ["1", "Braced"]])
    c2 = b.caption("Stonehold Stances", parent=t2)
    return b, t1, c1, t2, c2


def test_a_linked_caption_goes_to_its_parent_table_not_its_neighbour():
    b, t1, c1, t2, c2 = two_captioned_tables()
    cal = cal_for(b)
    assert c1.parent_id == t1.id and c2.parent_id == t2.id

    defs = [defn("Glimmerstep Outcomes", [t1], kind="table"), defn("Stonehold Stances", [t2], kind="table")]
    result = run(cal, [vpage(1, defs, roles=[(c1, "caption"), (c2, "caption")])])

    first, second = result.entries
    assert (first.block_ids, [x.block_id for x in first.attachments]) == (ids(t1), [c1.id])
    assert (second.block_ids, [x.block_id for x in second.attachments]) == (ids(t2), [c2.id])
    assert result.events == ()


def test_a_cited_caption_linked_to_another_table_is_released_to_it():
    """The model read the first table's caption as the heading of the second.
    It is neither the second claim's body nor its attachment."""
    b, t1, c1, t2, c2 = two_captioned_tables()
    cal = cal_for(b)

    defs = [defn("Glimmerstep Outcomes", [t1], kind="table"), defn("Stonehold Stances", [c1, t2, c2], kind="table")]
    result = run(cal, [vpage(1, defs, roles=[(c1, "caption"), (c2, "caption")])])

    first, second = result.entries
    assert (first.block_ids, [x.block_id for x in first.attachments]) == (ids(t1), [c1.id])
    assert (second.block_ids, [x.block_id for x in second.attachments]) == (ids(t2), [c2.id])
    assert second.entry_id == eid(t2)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [("trimmed", eid(t2), None, c1.id)]


def test_a_linked_caption_attaches_wherever_it_sits_on_the_page():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    grid = b.table(GRID)
    a = b.text(FULL)
    cap = b.caption("Glimmerstep Outcomes", parent=grid)  # not beside its table
    cal = cal_for(b)

    for cited in ([h, grid, a], [h, grid, a, cap]):
        result = run(cal, [vpage(1, [defn("Glimmerstep", cited)], roles=[(cap, "caption")])])
        (entry,) = result.entries
        assert entry.block_ids == ids(h, grid, a)
        assert [(x.block_id, x.role) for x in entry.attachments] == [(cap.id, "caption")]
        assert result.events == ()


def test_a_caption_linked_to_a_picture_is_not_the_caption_of_the_table_beside_it():
    b = BookBuilder()
    art = b.add("", "picture", height=40.0)
    cap = b.caption("The Narrow Span", parent=art)
    grid = b.table(GRID)
    cal = cal_for(b)
    assert cal.kind(art) == "picture" and cal.kind(cap) == "caption"
    assert cal.flow_index[cap.id] + 1 == cal.flow_index[grid.id]  # adjacent in the flow: position would place it

    # Uncited, it attaches nowhere.
    result = run(cal, [vpage(1, [defn("Glimmerstep Outcomes", [grid], kind="table")], roles=[(cap, "caption")])])
    (entry,) = result.entries
    assert entry.block_ids == ids(grid) and entry.attachments == ()

    # Cited, it labels no table, so the role lifts nothing: it is the model's body block.
    result = run(cal, [vpage(1, [defn("Glimmerstep Outcomes", [cap, grid], kind="table")], roles=[(cap, "caption")])])
    (entry,) = result.entries
    assert entry.block_ids == ids(cap, grid) and entry.attachments == ()


def test_an_unlinked_caption_is_placed_by_position_on_its_own_page_only():
    b = BookBuilder()
    over = b.caption("Glimmerstep Outcomes")
    t1 = b.table(GRID)
    a = b.text(FULL)
    t2 = b.table([["Roll", "Stance"], ["1", "Braced"]])
    under = b.caption("Stonehold Stances")
    b.page_turn()
    stray = b.caption("Stonehold Stances, continued")
    t3 = b.table([["Roll", "Hazard"], ["1", "Loose slab"]])
    b.page_turn()
    far = b.caption("Hazards, continued")
    cal = cal_for(b)
    assert all(c.parent_id is None for c in (over, under, stray, far))
    assert cal.flow_index[t3.id] + 1 == cal.flow_index[far.id] and cal.turn(t3, far) == "page"

    pages = [
        vpage(1, [defn("Glimmerstep", [t1, a, t2])], roles=[(over, "caption"), (under, "caption")]),
        vpage(2, [defn("Hazards", [t3], kind="table")], roles=[(stray, "caption")]),
        vpage(3, roles=[(far, "caption")]),
    ]
    result = run(cal, pages)

    first, second = result.entries
    assert [x.block_id for x in first.attachments] == [over.id, under.id]  # below it, else above it
    assert [x.block_id for x in second.attachments] == [stray.id]
    assert far.id not in {x.block_id for e in result.entries for x in e.attachments}  # next in the flow, on another page


def test_a_caption_cited_by_a_neighbour_still_labels_its_table():
    """The claim above the table swallowed the table's caption. The caption
    is released, so the table's entry opens on the table and takes it."""
    b = BookBuilder()
    a = b.text(FULL)
    cap = b.caption("Glimmerstep Outcomes")
    grid = b.table(GRID)
    cal = cal_for(b)

    defs = [defn("glimmerstep", [a, cap]), defn("Glimmerstep Outcomes", [cap, grid], kind="table")]
    result = run(cal, [vpage(1, defs, roles=[(cap, "caption")])])

    first, second = result.entries
    assert first.block_ids == ids(a) and first.attachments == ()
    assert first.stop == "end_of_claim"
    assert second.block_ids == ids(grid) and [x.block_id for x in second.attachments] == [cap.id]
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [("trimmed", eid(a), None, cap.id)]


def test_a_cited_caption_beside_a_table_nobody_claimed_is_not_the_claims_body():
    """The model roled a prose-shaped line as a caption and cited it without
    the table it labels. It is released; with no entry holding the table it
    is left for residue to show."""
    b = BookBuilder()
    a = b.text(FULL)
    line = b.text("Outcomes of a glimmerstep attempted across the narrow span, by the roll made.")
    grid = b.table(GRID)
    cal = cal_for(b)
    assert cal.kind(line) == "body"

    result = run(cal, [vpage(1, [defn("glimmerstep", [a, line])], roles=[(line, "caption")])])

    (entry,) = result.entries
    assert entry.block_ids == ids(a) and entry.attachments == ()
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [("trimmed", eid(a), None, line.id)]


def test_a_cited_caption_is_trimmed_with_its_table_when_a_ceiling_takes_the_table():
    # Inside a page: a heading nobody cited stands between the prose and the table.
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    b.heading("Stonehold")
    grid = b.table(GRID)
    cap = b.caption("Stonehold Stances", parent=grid)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, grid, cap])], roles=[(cap, "caption")])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a) and entry.attachments == () and entry.stop == "heading"
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", "heading", grid.id),
        ("trimmed", "heading", cap.id),
    ]

    # Across a turn: the top of the table is the ceiling of the flagged tail.
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    grid = b.table(GRID)
    cap = b.caption("Glimmerstep Outcomes", parent=grid)
    cal = cal_for(b)

    tail = defn("Glimmerstep", [c0, grid, cap], prev=True)
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [tail], roles=[(cap, "caption")])])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0) and entry.attachments == () and entry.stop == "table_top"
    assert [(e.signal, e.block_id) for e in events(result, "trimmed")] == [("table_top", grid.id), ("table_top", cap.id)]


def test_caption_over_a_table_is_the_top_of_that_table():
    b = BookBuilder()
    h, a = head_page(b)
    c0 = b.text(LOWER)
    cap = b.caption("Glimmerstep Outcomes")
    grid = b.table(GRID)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2)])

    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0)
    assert entry.stop == "table_top"
    (carry,) = result.events
    assert carry.outcome == "carry_unflagged" and carry.signal == "table_top"

    # A flagged tail that cites the caption loses it with the table it labels.
    tail = defn("Glimmerstep", [c0, cap, grid], prev=True)
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, [tail])])
    (entry,) = result.entries
    assert entry.block_ids == ids(h, a, c0) and entry.attachments == ()
    assert [(e.signal, e.block_id) for e in events(result, "trimmed")] == [("table_top", cap.id), ("table_top", grid.id)]


def test_sidebar_run_is_its_own_node():
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    bare = b.text(ASIDE)  # an untitled aside set inside the entry
    c = b.text(CAPITAL)
    title = b.heading("On Older Printings")
    s1 = b.text(ASIDE)
    s2 = b.text(MORE)
    cal = cal_for(b)

    roles = [(bare, "sidebar"), (s1, "sidebar"), (s2, "sidebar")]
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, bare, c, s1])], roles=roles)])

    mechanic, unnamed, named = result.entries
    assert mechanic.block_ids == ids(h, a, c)  # the cited sidebar blocks are not body; the untitled one ends nothing
    assert mechanic.stop == "end_of_claim"  # the heading over the second sidebar took no body block from it
    assert (named.kind, named.term, named.block_ids) == ("sidebar", "On Older Printings", ids(s1, s2))
    assert (unnamed.kind, unnamed.block_ids) == ("sidebar", ids(bare))
    assert unnamed.term == textnorm.snippet(ASIDE) and len(unnamed.term) <= 40
    assert textnorm.contains(s1.text, named.quote) and len(named.quote) <= 40
    assert named.attachments == () and named.pages == (1,)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(h), None, bare.id),
        ("trimmed", eid(h), None, s1.id),
    ]


def test_a_claim_that_runs_around_a_titled_sidebar_ends_at_its_title():
    """The title is a heading nobody cited and nobody roled. It ends the claim
    as it would end a carry; the paragraph beyond the sidebar is left over."""
    b = BookBuilder()
    h = b.heading("Glimmerstep")
    a = b.text(FULL)
    title = b.heading("On Older Printings")
    s1 = b.text(ASIDE)
    c = b.text(CAPITAL)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a, s1, c])], roles=[(s1, "sidebar")])])

    mechanic, sidebar = result.entries
    assert mechanic.block_ids == ids(h, a) and mechanic.stop == "heading"
    assert (sidebar.kind, sidebar.term, sidebar.block_ids) == ("sidebar", "On Older Printings", ids(s1))
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(h), None, s1.id),
        ("trimmed", eid(h), "heading", c.id),
    ]


def test_sidebar_runs_split_at_a_heading_and_at_a_page_turn():
    b = BookBuilder()
    s1 = b.text(ASIDE)
    title = b.heading("A Second Aside")
    s2 = b.text(MORE)
    b.page_turn()
    s3 = b.text(ASIDE)
    cal = cal_for(b)

    roles1 = [(s1, "sidebar"), (title, "sidebar"), (s2, "sidebar")]
    result = run(cal, [vpage(1, roles=roles1), vpage(2, roles=[(s3, "sidebar")])])

    assert [e.block_ids for e in result.entries] == [ids(s1), ids(title, s2), ids(s3)]
    assert [e.term for e in result.entries] == [textnorm.snippet(ASIDE), "A Second Aside", textnorm.snippet(ASIDE)]
    assert [e.stop for e in result.entries] == ["heading", "end_of_claim", "end_of_book"]


def test_sidebar_text_at_the_top_of_a_page_is_passed_over_by_a_carry():
    b = BookBuilder()
    h, a = head_page(b)
    pull = b.text(ASIDE)
    c0 = b.text(LOWER)
    b.heading("Stonehold")
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, roles=[(pull, "sidebar")])])

    mechanic, sidebar = result.entries
    assert mechanic.block_ids == ids(h, a, c0)
    assert sidebar.block_ids == ids(pull) and sidebar.kind == "sidebar"
    assert outcomes(result) == ["carry_unflagged"]


def test_a_sidebars_own_heading_still_ends_a_carry():
    b = BookBuilder()
    h, a = head_page(b)
    title = b.heading("On Older Printings")
    pull = b.text(ASIDE)
    b.text(LOWER)
    cal = cal_for(b)

    roles = [(title, "sidebar"), (pull, "sidebar")]
    result = run(cal, [vpage(1, [defn("Glimmerstep", [h, a], continues=True)]), vpage(2, roles=roles)])

    mechanic, sidebar = result.entries
    assert mechanic.block_ids == ids(h, a) and mechanic.stop == "heading"
    assert sidebar.block_ids == ids(title, pull) and sidebar.term == "On Older Printings"
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [("flag_rejected", "heading", title.id)]


# -- instances, determinism, coherence -------------------------------------


def test_instances_are_numbered_per_block_in_input_order():
    b = BookBuilder()
    a = b.text(FULL)
    c = b.text(MORE)
    b.page_turn()
    d = b.text(CAPITAL)
    cal = cal_for(b)

    page1 = vpage(1, instances=[inst("glimmerstep", c), inst("warden", a), inst("stonehold", c)])
    page2 = vpage(2, instances=[inst("glimmerstep", d)])
    found = collect_instances(cal, [page2, page1])

    assert [(i.instance_id, i.term, i.page) for i in found] == [
        (f"synth:{c.id}:0", "glimmerstep", 1),
        (f"synth:{a.id}:0", "warden", 1),
        (f"synth:{c.id}:1", "stonehold", 1),
        (f"synth:{d.id}:0", "glimmerstep", 2),
    ]
    assert found[0].quote == c.text[:9] and found[0].block_id == c.id and found[0].book == "synth"
    assert collect_instances(cal, [page1, page2]) == found


def inst(term: str, block: Block) -> TaggedInstance:
    return TaggedInstance(term=term, block_id=block.id, quote=block.text[:9])


OUTSIDE_FLOW = ["skip_override", "furniture_override", "running_footer", "picture", "lettering"]


@pytest.mark.parametrize("route", OUTSIDE_FLOW)
def test_an_instance_on_a_block_outside_the_flow_is_left_out_and_counted(route):
    """Stored tags outlive the profile: an override or a calibration rule that
    takes a block out of the flow takes the instances on it out of the index."""
    b = BookBuilder()
    a = b.text(FULL)
    art = b.add("", "picture", height=40.0)
    banner = b.add("Hollow Lantern", parent_id=art.id)  # text Docling filed under the picture
    imprint = b.text("Set in the ninth year of the charter by the press at the hollow lantern.")
    foot = b.footer("Synthetic Rulebook 1")
    c = b.text(MORE)
    book = b.build()

    out, action = {
        "skip_override": (imprint, "skip"),
        "furniture_override": (imprint, "furniture"),
        "running_footer": (foot, None),
        "picture": (art, None),
        "lettering": (banner, None),
    }[route]
    overrides = (BlockOverride(block_id=out.id, action=action, reason="imprint line"),) if action else ()
    cal = Calibration(book, profile_for(book, overrides=overrides))
    expected_kind = {"skip_override": "skip", "furniture_override": "furniture", "running_footer": "furniture"}.get(route, "picture")
    assert cal.kind(out) == expected_kind and out.id not in cal.flow_index
    assert cal.kind(a) == "body" and cal.kind(c) == "body"

    pages = [vpage(1, instances=[inst("lantern", out), inst("glimmerstep", a), inst("charter", out), inst("warden", c), inst("wanderer", a)])]
    found = collect_instances(cal, pages)

    assert [(i.instance_id, i.term) for i in found] == [
        (f"synth:{a.id}:0", "glimmerstep"),
        (f"synth:{c.id}:0", "warden"),
        (f"synth:{a.id}:1", "wanderer"),
    ]
    assert instances_outside_flow(cal, pages) == 2

    # Without the ruling the same stored tags are all located.
    if action:
        plain = Calibration(book, profile_for(book))
        assert len(collect_instances(plain, pages)) == 5 and instances_outside_flow(plain, pages) == 0


def test_a_body_override_brings_an_instance_on_lettering_back():
    b = BookBuilder()
    art = b.add("", "picture", height=40.0)
    banner = b.add("Hollow Lantern", parent_id=art.id)
    book = b.build()
    pages = [vpage(1, instances=[inst("lantern", banner)])]

    cal = Calibration(book, profile_for(book))
    assert banner in cal.lettering()
    assert collect_instances(cal, pages) == () and instances_outside_flow(cal, pages) == 1

    ruled = Calibration(book, profile_for(book, overrides=(BlockOverride(block_id=banner.id, action="body", reason="a real line"),)))
    assert ruled.kind(banner) == "body"
    assert [i.block_id for i in collect_instances(ruled, pages)] == [banner.id]
    assert instances_outside_flow(ruled, pages) == 0


def test_same_inputs_same_bytes_whatever_the_page_order():
    b, h, a, c0, c1, stop, z = ceiling_book("next_entry")
    box = b.text(CALLOUT)
    aside = b.text(ASIDE)
    cal = cal_for(b)
    pages = [
        vpage(1, [defn("Glimmerstep", [h, a], continues=True)]),
        vpage(2, [defn("Glimmerstep", [c0, c1, stop], prev=True), defn("Stonehold", [stop, z])], roles=[(box, "note"), (aside, "sidebar")]),
    ]

    first = run(cal, pages).model_dump_json()
    assert stitch(cal, pages).model_dump_json() == first
    assert stitch(cal_for(b), list(reversed(pages))).model_dump_json() == first
    assert len(stitch(cal, pages).entries) == 3


def test_pages_tagged_for_another_book_are_refused():
    b = BookBuilder()
    a = b.text(FULL)
    cal = cal_for(b)
    with pytest.raises(ValueError):
        stitch(cal, [vpage(1, [defn("Glimmerstep", [a])], book="another")])
    with pytest.raises(ValueError):
        collect_instances(cal, [vpage(1, book="another")])
    with pytest.raises(ValueError):
        instances_outside_flow(cal, [vpage(1, book="another")])


def test_nothing_tagged_gives_nothing():
    b = BookBuilder()
    b.text(FULL)
    cal = cal_for(b)
    assert stitch(cal, []) == StitchResult(entries=(), events=())
    assert collect_instances(cal, []) == ()
    assert instances_outside_flow(cal, []) == 0


# -- what the first model-tagged pages showed (decisions D24 to D26) --------

ITEM_A = "Brindle sense: a warden feels the mist thicken a full round before it closes."
ITEM_B = "Ledge craft: a warden may brace on a span no wider than its own lantern."
AFTER = "Further marks spent on these gifts are counted against the warden's first tally."


def test_a_tail_that_names_the_heads_term_joins_without_the_sentence_shape():
    """The head closed on a full stop at the foot of the page, so its page
    could not flag it. The next page opens with a paragraph the model marks as
    the rest of it, under the same term. The term is the backing."""
    b = BookBuilder()
    h, a = head_page(b, last=FULL)
    c0 = b.text(CAPITAL)
    nxt = b.text(OTHER)

    result = run(
        cal_for(b),
        [vpage(1, [defn("Glimmerstep", [h, a])]), vpage(2, [defn("glimmerstep", [c0], prev=True), defn("Stonehold", [nxt])])],
    )

    assert entry_of(result, h).block_ids == ids(h, a, c0)
    assert entry_of(result, h).pages == (1, 2)
    assert outcomes(result) == ["joined"]


def test_a_tail_under_another_term_still_needs_the_sentence_shape():
    b = BookBuilder()
    h, a = head_page(b, last=FULL)
    c0 = b.text(CAPITAL)

    result = run(cal_for(b), [vpage(1, [defn("Glimmerstep", [h, a])]), vpage(2, [defn("Stonehold", [c0], prev=True)])])

    assert entry_of(result, h).block_ids == ids(h, a)
    assert entry_of(result, c0).block_ids == ids(c0)
    assert outcomes(result) == ["flag_rejected"]


def test_a_tail_that_names_the_heads_term_is_still_held_by_the_ceilings():
    """Term agreement backs the join; it does not lift a ceiling."""
    b = BookBuilder()
    h, a = head_page(b, last=FULL)
    top = b.heading("Stonehold")
    c0 = b.text(CAPITAL)

    result = run(cal_for(b), [vpage(1, [defn("Glimmerstep", [h, a])]), vpage(2, [defn("Glimmerstep", [c0], prev=True)])])

    assert entry_of(result, h).block_ids == ids(h, a)
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [("flag_rejected", "heading", top.id)]


def test_list_items_defined_in_their_own_right_do_not_cut_the_passage_that_introduces_them():
    """A heading, a lead-in, a list whose items are each a definition, and a
    closing paragraph the passage cites. The passage keeps both sides."""
    b = BookBuilder()
    h = b.heading("Warden Gifts")
    lead = b.text(FULL)
    i1 = b.add(ITEM_A, "list_item")
    i2 = b.add(ITEM_B, "list_item")
    after = b.text(AFTER)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Warden Gifts", [h, lead, after]), defn("Brindle sense", [i1]), defn("Ledge craft", [i2])])],
    )

    parent = entry_of(result, h)
    assert parent.block_ids == ids(h, lead, after)
    assert parent.stop != "next_entry"
    assert entry_of(result, i1).block_ids == ids(i1)
    assert entry_of(result, i2).block_ids == ids(i2)
    assert result.events == ()


def test_the_introducing_passage_gives_up_the_items_another_definition_holds():
    b = BookBuilder()
    h = b.heading("Warden Gifts")
    lead = b.text(FULL)
    i1 = b.add(ITEM_A, "list_item")
    i2 = b.add(ITEM_B, "list_item")
    after = b.text(AFTER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Warden Gifts", [h, lead, i1, i2, after]), defn("Brindle sense", [i1])])])

    assert entry_of(result, h).block_ids == ids(h, lead, i2, after)
    assert entry_of(result, i1).block_ids == ids(i1)
    assert [(e.outcome, e.entry_id, e.signal, e.block_id) for e in result.events] == [
        ("trimmed", eid(h), "next_entry", i1.id),
    ]


def test_a_paragraph_that_opens_a_definition_still_cuts_and_so_does_a_heading_past_a_list():
    """Only a list item is passed over. A paragraph that opens another
    definition cuts as before, and a heading after the list still ends the
    passage."""
    b = BookBuilder()
    h = b.heading("Warden Gifts")
    lead = b.text(FULL)
    i1 = b.add(ITEM_A, "list_item")
    top = b.heading("Stonehold")
    after = b.text(AFTER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Warden Gifts", [h, lead, after]), defn("Brindle sense", [i1])])])

    assert entry_of(result, h).block_ids == ids(h, lead)
    assert [(e.outcome, e.signal, e.block_id) for e in result.events] == [("trimmed", "heading", after.id)]
    assert top.id not in {i for e in result.entries for i in e.block_ids}


def test_a_claim_that_begins_inside_a_list_is_cut_by_the_next_item():
    b = BookBuilder()
    i1 = b.add(ITEM_A, "list_item")
    i2 = b.add(ITEM_B, "list_item")
    after = b.text(AFTER)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Brindle sense", [i1, after]), defn("Ledge craft", [i2])])])

    assert entry_of(result, i1).block_ids == ids(i1)
    assert entry_of(result, i1).stop == "next_entry"


def test_a_callout_inside_a_nested_definition_attaches_to_it_not_to_the_passage_around_it():
    b = BookBuilder()
    h = b.heading("Warden Gifts")
    lead = b.text(FULL)
    i1 = b.add(ITEM_A, "list_item")
    more = b.add(ITEM_B, "list_item")
    note = b.text(CALLOUT)
    tail = b.add(MORE, "list_item")
    after = b.text(AFTER)
    cal = cal_for(b)

    result = run(
        cal,
        [vpage(1, [defn("Warden Gifts", [h, lead, after]), defn("Brindle sense", [i1, more, tail])], roles=[(note, "example")])],
    )

    assert [a.block_id for a in entry_of(result, i1).attachments] == [note.id]
    assert entry_of(result, h).attachments == ()


@pytest.mark.parametrize("said", ["mechanic", "table", "stat_block"])
def test_a_table_under_its_heading_is_a_table_whatever_the_model_called_it(said):
    b = BookBuilder()
    h = b.heading("Brindle Costs")
    grid = b.table(GRID)
    cal = cal_for(b)

    (entry,) = run(cal, [vpage(1, [defn("Brindle Costs", [h, grid], kind=said)])]).entries

    assert entry.kind == "table" and entry.block_ids == ids(h, grid)


def test_a_table_alone_is_a_table_and_prose_beside_a_table_keeps_the_models_kind():
    b = BookBuilder()
    grid = b.table(GRID)
    h = b.heading("Glimmerstep")
    p = b.text(FULL)
    other = b.table(GRID)
    cal = cal_for(b)

    result = run(cal, [vpage(1, [defn("Brindle Costs", [grid]), defn("Glimmerstep", [h, p, other])])])

    assert entry_of(result, grid).kind == "table"
    assert entry_of(result, h).kind == "mechanic"
