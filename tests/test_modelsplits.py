"""The split step: one request a pair the `splits` gate finds, every answer
re-checked against its request, and the rulings the answers would make."""

from __future__ import annotations

import base64

from synth import PAGE_W, BookBuilder, profile_for

from ttrpg_extract import modelsplits
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, RawTagResult

HEAD = ["Roll", "Gribble", "Snibbet"]


def book():
    """A table that runs past a page's foot and goes on, its header printed
    again in other words; a second pair that is two tables; and a picture
    printed across the spread of folios 4 and 5."""
    b = BookBuilder()
    b.heading("Marsh Hazards")
    first = b.table([HEAD, ["1", "Zorp", "Quell"], ["2", "Brindle", "Wick"], ["3", "Tamble", "Frob"]])
    b.page_turn()
    goes_on = b.table([["Roll (d6)", "Gribble", "Snibbet"], ["4", "Plonk", "Vash"], ["5", "Merrow", "Tisk"]])
    b.text("Quorling is the trade of the folk of the salt marsh.")
    ends = b.table([["Cost", "Item"], ["3", "Rope"]])
    b.page_turn()
    other = b.table([["Name", "Weight"], ["Zorp", "2"]])
    b.page_turn()
    left = b.add("", "picture", bbox=BBox(x0=300.0, top=100.0, x1=PAGE_W - 10.0, bottom=500.0))
    b.page_turn()
    right = b.add("", "picture", bbox=BBox(x0=10.0, top=110.0, x1=300.0, bottom=500.0))
    built = b.build()
    cal = Calibration(built, profile_for(built))
    return cal, dict(first=first, goes_on=goes_on, ends=ends, other=other, left=left, right=right)


def raw(request_id, **payload):
    return RawTagResult(request_id=request_id, prompt_version=modelsplits.version(), model="synthetic", payload=payload)


def test_the_gates_pairs_become_one_request_each_showing_both_parts_and_what_stands_before_them():
    cal, x = book()
    found = modelsplits.pairs(cal)
    assert [(p.kind, p.a, p.b) for p in found] == [
        ("table", x["first"].id, x["goes_on"].id),
        ("table", x["ends"].id, x["other"].id),
        ("picture", x["left"].id, x["right"].id),
    ]
    first, second, picture = modelsplits.build_requests(cal, found)
    assert [b.id for b in first.blocks] == [x["first"].id, x["goes_on"].id] and first.request_id == "synth-s00000"
    assert [b.text for b in first.context_before] == ["Marsh Hazards"] and first.context_after == ()
    text = modelsplits.render_table(first)
    assert "Part A: page 1, 4 row(s), 3 column(s)" in text and "Part B: page 2, 3 row(s)" in text
    assert "  1: Roll (d6) | Gribble | Snibbet" in text and "nothing; it opens the page's flow" in text
    assert "Quorling" in modelsplits.render_table(second)


def test_a_picture_request_carries_both_crops_and_where_each_stands():
    cal, x = book()
    picture = modelsplits.build_requests(cal, modelsplits.pairs(cal))[2]
    images = {x["left"].id: ("image/png", b"left"), x["right"].id: ("image/png", b"right")}
    content = modelsplits.render_picture_with(cal, images)(picture)
    assert "reaching the right edge" in content[0]["text"] and "reaching the left edge" in content[0]["text"]
    shown = [c for c in content if c["type"] == "image"]
    assert [base64.b64decode(c["source"]["data"]) for c in shown] == [b"left", b"right"]


def test_every_answer_is_rechecked_and_one_code_can_refute_is_dropped_not_repaired():
    cal, x = book()
    first, second, picture = modelsplits.build_requests(cal, modelsplits.pairs(cal))
    ok = modelsplits.verify(first, raw(first.request_id, outcome="rows_go_on", header_rows=1))
    assert (ok.outcome, ok.header_rows, ok.dropped) == ("rows_go_on", 1, None)
    too_many = modelsplits.verify(first, raw(first.request_id, outcome="rows_go_on", header_rows=3))
    assert too_many.outcome is None and too_many.dropped == "header_rows_out_of_range"
    sideways = modelsplits.verify(first, raw(first.request_id, outcome="columns_go_on", header_rows=0))
    assert sideways.outcome is None and sideways.dropped == "rows_differ"  # 4 rows against 3
    assert modelsplits.verify(second, raw(second.request_id, outcome="columns_go_on", header_rows=0)).outcome == "columns_go_on"
    assert modelsplits.verify(first, raw(first.request_id, outcome="one", header_rows=0)).dropped == "malformed"
    assert modelsplits.verify(first, raw(first.request_id, outcome="two_tables", header_rows=True)).dropped == "malformed"
    assert modelsplits.verify(picture, raw(picture.request_id, outcome="one_picture")).outcome == "one_picture"
    assert modelsplits.verify(picture, raw(picture.request_id, outcome="rows_go_on")).dropped == "malformed"
    failed = RawTagResult(request_id=first.request_id, prompt_version=modelsplits.version(), model="synthetic", payload=None, error="no tool call")
    assert modelsplits.verify(first, failed).failed == "no tool call"
    (missing,) = modelsplits.verify_all([first], [])
    assert missing.failed == "no response"


def test_the_answers_become_rulings_in_the_profiles_terms_with_header_rows_only_where_fusing_would_not_find_them():
    cal, x = book()
    found = modelsplits.pairs(cal)
    requests = modelsplits.build_requests(cal, found)
    answers = modelsplits.verify_all(
        requests,
        [
            raw(requests[0].request_id, outcome="rows_go_on", header_rows=1),
            raw(requests[1].request_id, outcome="two_tables", header_rows=0),
            raw(requests[2].request_id, outcome="one_picture"),
        ],
    )
    ruled = modelsplits.rulings(cal, found, answers)
    assert ruled["fuse_ids"] == [(x["first"].id, x["goes_on"].id), (x["left"].id, x["right"].id)]
    assert ruled["unfused_ids"] == [x["other"].id] and ruled["fuse_wide_ids"] == []
    # The header again in other words is not the first row exactly, so fusing would keep it: one row is proposed.
    assert ruled["fuse_header_rows"] == [(x["goes_on"].id, 1)]
    none = modelsplits.verify_all(requests[:1], [raw(requests[0].request_id, outcome="rows_go_on", header_rows=0)])
    assert modelsplits.rulings(cal, found[:1], none)["fuse_header_rows"] == []


def test_the_version_names_the_step_and_holds_still():
    assert modelsplits.version().startswith("splits1-") and modelsplits.version() == modelsplits.version()


def test_an_answer_on_a_part_with_no_text_is_dropped_and_header_rows_of_none_are_in_range():
    b = BookBuilder()
    a = b.table([HEAD, ["1", "Zorp", "Quell"]])
    b.page_turn()
    empty = b.add("", "table", height=40.0, table_shape=(0, 0))
    built = b.build()
    cal = Calibration(built, profile_for(built))
    (request,) = modelsplits.build_requests(cal, [modelsplits.Pair("table", a.id, empty.id)])
    assert modelsplits.verify(request, raw(request.request_id, outcome="rows_go_on", header_rows=0)).dropped == "part_without_text"
    cal2, x = book()
    first = modelsplits.build_requests(cal2, modelsplits.pairs(cal2))[0]
    assert modelsplits.verify(first, raw(first.request_id, outcome="rows_go_on", header_rows=0)).outcome == "rows_go_on"


def test_header_rows_are_proposed_against_the_first_part_of_the_chain_as_fusing_compares():
    """A table over three pages: the third part opens with the first part's
    header exactly, which fusing leaves out by itself, though the second
    part it follows opens with data."""
    b = BookBuilder()
    one = b.table([HEAD, ["1", "Zorp", "Quell"]])
    b.page_turn()
    two = b.table([["2", "Brindle", "Wick"], ["3", "Tamble", "Frob"]])
    b.page_turn()
    three = b.table([HEAD, ["4", "Plonk", "Vash"]])
    built = b.build()
    cal = Calibration(built, profile_for(built))
    chosen = [modelsplits.Pair("table", one.id, two.id), modelsplits.Pair("table", two.id, three.id)]
    requests = modelsplits.build_requests(cal, chosen)
    answers = modelsplits.verify_all(requests, [raw(requests[0].request_id, outcome="rows_go_on", header_rows=0), raw(requests[1].request_id, outcome="rows_go_on", header_rows=1)])
    ruled = modelsplits.rulings(cal, chosen, answers)
    assert ruled["fuse_ids"] == [(one.id, two.id), (two.id, three.id)] and ruled["fuse_header_rows"] == []


def test_rows_that_go_on_between_parts_of_different_widths_are_held_not_proposed():
    """D109: the extraction merged two columns of the first part; the page
    prints one table, but fused as extracted its rows would not line up."""
    b = BookBuilder()
    a = b.table([["Roll", "Thing and kind"], ["1", "Zorp beast"]])
    b.page_turn()
    wider = b.table([["Roll", "Thing", "Kind"], ["2", "Quell", "beast"]])
    built = b.build()
    cal = Calibration(built, profile_for(built))
    chosen = [modelsplits.Pair("table", a.id, wider.id)]
    (request,) = modelsplits.build_requests(cal, chosen)
    answers = modelsplits.verify_all([request], [raw(request.request_id, outcome="rows_go_on", header_rows=1)])
    ruled = modelsplits.rulings(cal, chosen, answers)
    assert ruled["fuse_ids"] == [] and ruled["fuse_header_rows"] == [] and ruled["held"] == [(wider.id, "columns_differ")]


def test_a_held_link_starts_the_chain_again_for_the_header_rows_after_it():
    """A table over three parts whose first link is held (the extraction
    merged two of the first part's columns): fusing would start at the
    second part, so the third part's first row, the second part's exactly,
    is left out by fusing itself and no count is proposed."""
    b = BookBuilder()
    one = b.table([["Roll", "Thing and kind"], ["1", "Zorp beast"]])
    b.page_turn()
    two = b.table([HEAD, ["2", "Quell", "Wick"]])
    b.page_turn()
    three = b.table([HEAD, ["3", "Plonk", "Vash"]])
    built = b.build()
    cal = Calibration(built, profile_for(built))
    chosen = [modelsplits.Pair("table", one.id, two.id), modelsplits.Pair("table", two.id, three.id)]
    requests = modelsplits.build_requests(cal, chosen)
    answers = modelsplits.verify_all(requests, [raw(requests[0].request_id, outcome="rows_go_on", header_rows=1), raw(requests[1].request_id, outcome="rows_go_on", header_rows=1)])
    ruled = modelsplits.rulings(cal, chosen, answers)
    assert ruled["held"] == [(two.id, "columns_differ")] and ruled["fuse_ids"] == [(two.id, three.id)] and ruled["fuse_header_rows"] == []
