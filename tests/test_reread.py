"""The second reading of a compaction: what a request shows, what is kept of
an answer, and that a reading holds for exactly the lines it was shown.
Every word of text here is invented."""

from test_compact import GOOD, answer, book, one_request

from ttrpg_extract import compact, prompt, reread
from ttrpg_extract.models import RawTagResult


def compaction(cal, b, said=None):
    request = one_request(cal)
    page = compact.verify(request, answer(request, b, said))
    return compact.Compaction("v/run", {s.heading_id: s for s in page.sections})


def listed(request, losses=None, skip=()):
    losses = losses or {}
    sections = [{"block_id": h, "losses": losses.get(h, [])} for h in compact.by_heading(request) if h not in skip]
    return RawTagResult(request_id=request.request_id, prompt_version=reread.PROMPT_VERSION, model="reader", payload={"sections": sections})


def test_a_request_shows_each_checked_sections_sentences_lines_and_cuts_and_no_held_section():
    cal, b = book()
    made = compaction(cal, b, {"throws": ([([1, 2], "Deed: d20 + bonus."), ([4], "No deed twice.")], [(3, "example", None)]), "vaulting": GOOD["vaulting"]})
    (request,) = reread.build_requests(cal, made)
    assert list(compact.by_heading(request)) == [b["vaulting"].id]  # the first section fails a check, and is not read
    shown = reread.render(request)
    assert "[1] A warden may vault" in shown and "[3] To attempt a deed" in shown
    assert "(1) Vault a ditch ≤2 spans." in shown and '[3] repeat of the section headed "Throws"' in shown


def test_a_section_listed_with_nothing_lost_holds_for_exactly_the_lines_it_was_shown():
    cal, b = book()
    made = compaction(cal, b)
    (request,) = reread.build_requests(cal, made)
    page = reread.verify(request, listed(request))
    assert {s.heading_id: s.shown for s in page.sections} == {h: compact.section_digest(s) for h, s in made.sections.items()}
    assert all(not s.losses for s in page.sections)


def test_a_loss_is_kept_at_its_sentences_and_one_at_no_sentence_of_the_section_still_counts():
    cal, b = book()
    made = compaction(cal, b)
    (request,) = reread.build_requests(cal, made)
    losses = {b["throws"].id: [{"sentences": [2], "kind": "lost", "note": "the total that succeeds"}], b["vaulting"].id: [{"sentences": [9], "kind": "lost", "note": "x"}]}
    page = reread.verify(request, listed(request, losses))
    throws, vaulting = page.sections
    assert throws.losses[0].kind == "lost" and throws.losses[0].sentences == (2,)
    assert vaulting.losses[0].kind == reread.UNPLACED and page.dropped == {"loss_out_of_section": 1}


def test_a_section_not_listed_was_not_read_and_unknown_ids_are_dropped_and_counted():
    cal, b = book()
    made = compaction(cal, b)
    (request,) = reread.build_requests(cal, made)
    raw = listed(request, skip={b["vaulting"].id})
    raw.payload["sections"] += [{"block_id": "#/texts/999", "losses": []}, {"block_id": b["roll"].id, "losses": []}, raw.payload["sections"][0]]
    page = reread.verify(request, raw)
    assert [s.heading_id for s in page.sections] == [b["throws"].id]
    assert page.dropped == {"not_a_heading": 1, "repeated": 1, "unknown_block_id": 1}
    said = reread.render_summary([page])
    assert "1 of 2 section(s) listed, 1 not read" in said and "deed" not in said.lower()


def test_leaving_out_a_block_leaves_out_its_whole_section():
    cal, b = book()
    (request,) = reread.build_requests(cal, compaction(cal, b))
    (kept,) = reread.leave_out([request], [b["twice"].id])
    assert list(compact.by_heading(kept)) == [b["vaulting"].id]


def test_the_tool_offers_no_field_that_judges_and_the_prompt_holds_its_example():
    assert not prompt.verdict_fields(reread.tool_schema())
    assert reread.render(reread._example_request()) in reread.SYSTEM_PROMPT
