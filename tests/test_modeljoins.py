"""The join trial: one paragraph a request, the blocks near it, and every
answer re-checked against the request before it is counted."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract import modeljoins
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import RawTagResult

BROKEN = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the"


def book():
    b = BookBuilder()
    early = b.text("Quorling is the trade of the folk of the salt marsh.")
    head = b.heading("Wall Hop")
    first = b.text(BROKEN)
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.column_turn()
    goes_on = b.text("others to come over, each in turn.")
    held = b.text("A snibbet may not hop.")
    for _ in range(4):
        b.page_turn()
    far = b.text("A page too far to be shown.")
    cal = Calibration(b.build(), profile_for(b.build()))
    return cal, dict(early=early, head=head, first=first, table=table, goes_on=goes_on, held=held, far=far)


def raw(request_id, **payload):
    return RawTagResult(request_id=request_id, prompt_version=modeljoins.version(), model="synthetic", payload=payload)


def test_a_request_shows_the_paragraph_and_the_blocks_near_it_but_not_what_is_left_out():
    cal, x = book()
    items = [modeljoins.Item((x["first"].id,), "unfinished")]
    (request,) = modeljoins.build_requests(cal, items, left_out=[x["held"].id])
    shown = [b.id for b in request.blocks]
    assert [b.id for b in request.context_before] == [x["first"].id] and request.request_id == "synth-j00000"
    assert shown == [x["early"].id, x["head"].id, x["table"].id, x["goes_on"].id]  # two before, then up to the page after next
    assert x["held"].id not in shown and x["far"].id not in shown and x["first"].id not in shown
    text = modeljoins.render_with(cal)(request)
    assert f"[{x['goes_on'].id}] page 1, body, right: others to come over" in text and text.startswith("The paragraph")


def test_an_answer_is_kept_only_when_its_id_was_shown_and_its_words_open_that_block():
    cal, x = book()
    (request,) = modeljoins.build_requests(cal, [modeljoins.Item((x["first"].id,), "unfinished")])
    rid = request.request_id
    good = modeljoins.verify(request, raw(rid, outcome="continues", block_id=x["goes_on"].id, opening_words="Others to come  over,"))
    assert (good.outcome, good.block_id, good.dropped) == ("continues", x["goes_on"].id, None)
    assert modeljoins.verify(request, raw(rid, outcome="continues", block_id=x["far"].id, opening_words="A page")).dropped == "unknown_block_id"
    assert modeljoins.verify(request, raw(rid, outcome="continues", block_id=x["goes_on"].id, opening_words="each in turn")).dropped == "words_not_at_start"
    assert modeljoins.verify(request, raw(rid, outcome="maybe", block_id="", opening_words="")).dropped == "malformed"
    assert modeljoins.verify(request, raw(rid, outcome="ends_here", block_id="", opening_words="")).outcome == "ends_here"
    failed = modeljoins.verify(request, RawTagResult(request_id=rid, prompt_version="v", model="m", payload=None, error="refusal"))
    assert failed.failed == "refusal" and failed.outcome is None


def test_controls_are_scored_against_what_is_known_and_unfinished_paragraphs_by_outcome():
    cal, x = book()
    items = [
        modeljoins.Item((x["first"].id,), "join_ids", expected=x["goes_on"].id),
        modeljoins.Item((x["first"].id,), "join_ids", expected=x["goes_on"].id),
        modeljoins.Item((x["first"].id,), "apart_ids", not_expected=x["goes_on"].id),
        modeljoins.Item((x["first"].id,), "unfinished"),
    ]
    requests = modeljoins.build_requests(cal, items)
    raws = [
        raw(requests[0].request_id, outcome="continues", block_id=x["goes_on"].id, opening_words="others"),
        raw(requests[1].request_id, outcome="not_shown", block_id="", opening_words=""),
        raw(requests[2].request_id, outcome="continues", block_id=x["goes_on"].id, opening_words="others"),
    ]
    answers = modeljoins.verify_all(requests, raws)
    scored = modeljoins.score(items, answers)
    assert scored["join_ids"] == {"right": 1, "not_shown": 1}
    assert scored["apart_ids"] == {"wrong": 1}
    assert scored["unfinished"] == {"failed": 1}  # no response came back for it


def test_the_version_changes_with_what_the_model_is_shown():
    assert modeljoins.version().startswith("joins1-") and modeljoins.version() == modeljoins.version()
