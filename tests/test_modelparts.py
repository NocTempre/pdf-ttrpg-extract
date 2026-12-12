"""The model tier for rule parts: a blind request, and a verifier that keeps
only what it finds again. Every word of text here is invented."""

from typing import get_args

from synth import BookBuilder, profile_for

from ttrpg_extract import modelparts, prompt, ruleparts
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import LocatedRole, ModelPart, PageParts, RawTagResult, RulePartRole

RULE = "When vaulting, a warden gains a +2 bonus to gribble throws against mired foes, but a mired warden gains +2 less."
PLAIN = "A hop that is mired cannot vault; remired hops may."


def page():
    b = BookBuilder()
    head = b.heading("Vaulting")
    rule = b.text(RULE)
    b.table([["Roll", "Result"], ["1", "Slip"]])
    plain = b.text(PLAIN)
    b.page_turn()
    b.heading("Only a heading")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    return cal, head, rule, plain


def answer(request, parts, error=None):
    payload = None if error else {"parts": parts}
    return RawTagResult(
        request_id=request.request_id, prompt_version=modelparts.PROMPT_VERSION, model="served", payload=payload, error=error
    )


def located(block, role, quote):
    return {"block_id": block.id, "role": role, "quote": quote}


# -- the request -----------------------------------------------------------


def test_a_request_holds_running_text_only_and_has_its_own_id():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)  # page 2 holds a heading alone: nothing to read
    assert request.request_id == "synth-r0001" and request.request_id != prompt.build_requests(cal)[0].request_id
    assert [b.id for b in request.blocks] == [rule.id, plain.id]
    assert request.context_before == () and request.context_after == () and request.cues == {}


def test_the_request_is_blind_to_the_local_reading():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    shown = modelparts.render(request)
    assert shown.count("<block ") == 2 and f'<block id="{rule.id}">\n{RULE}\n</block>' in shown
    # Nothing but the ids and the text: no cue, no label, no mark of what `ruleparts` read.
    stripped = shown.replace(RULE, "").replace(PLAIN, "")
    for word in (*get_args(RulePartRole), "cue", "local", "label"):
        assert word not in stripped
    assert ruleparts.find(RULE)  # the local reader does read parts here; none of it is in the request


def test_the_tool_can_carry_a_location_and_a_role_and_no_verdict():
    schema = modelparts.tool_schema()
    assert prompt.property_names(schema) == ("parts", "block_id", "role", "quote")
    assert prompt.verdict_fields(schema) == ()
    assert schema["properties"]["parts"]["items"]["properties"]["role"]["enum"] == list(get_args(LocatedRole))
    assert set(get_args(LocatedRole)) <= set(get_args(RulePartRole))
    assert modelparts.tool_definition()["name"] == modelparts.TOOL_NAME != prompt.TOOL_NAME


def test_the_example_in_the_system_prompt_is_one_the_verifier_keeps_whole():
    b = BookBuilder()
    block = b.text(modelparts._EXAMPLE_TEXT)
    book = b.build()
    (request,) = modelparts.build_requests(Calibration(book, profile_for(book)))
    got = modelparts.verify(request, answer(request, [located(block, r, q) for r, q in modelparts._EXAMPLE_PARTS]))
    assert got.dropped == {} and got.claimed == len(modelparts._EXAMPLE_PARTS)
    assert {role for role, _ in modelparts._EXAMPLE_PARTS} == set(get_args(LocatedRole))


def test_the_version_is_its_own_and_follows_the_prompt():
    assert modelparts.PROMPT_VERSION.startswith("parts1-") and modelparts.PROMPT_VERSION != prompt.PROMPT_VERSION
    tool = modelparts.tool_definition()
    assert modelparts.compute_version("a", tool, ["x"]) != modelparts.compute_version("b", tool, ["x"])
    assert modelparts.compute_version("a", tool, ["x"]) != modelparts.compute_version("a", tool, ["y"])


# -- verification ----------------------------------------------------------


def test_a_part_is_kept_only_when_its_quote_is_found_again():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    got = modelparts.verify(
        request,
        answer(
            request,
            [
                located(rule, "condition", "When vaulting"),
                located(rule, "qualification", "against mired foes"),
                located(rule, "effect", "a +2 bonus on gribble throws"),  # "on" is not what is printed
                located(rule, "term", "Gribble throws"),  # nor is the capital
                located(head, "term", "Vaulting"),  # a heading was not in the request
                {"block_id": "#/texts/999", "role": "term", "quote": "mired"},
                {"block_id": rule.id, "role": "verdict", "quote": "mired"},
                {"block_id": rule.id, "role": "term"},
                located(rule, "value", "  "),
                located(rule, "term", "a warden gains a +2 bonus to gribble throws against mired"),
            ],
        ),
    )
    assert [(p.role, RULE[p.start : p.end]) for p in got.parts] == [
        ("condition", "When vaulting"),
        ("qualification", "against mired foes"),
    ]
    assert got.claimed == 10 and got.error is None
    assert got.dropped == {"empty_quote": 1, "malformed": 2, "quote_not_found": 2, "too_long": 1, "unknown_block_id": 2}
    # An unknown id is never repaired: nothing was kept for the heading or the id that does not exist.
    assert {p.block_id for p in got.parts} == {rule.id}


def test_a_term_marks_every_printing_and_other_roles_one_per_location():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    got = modelparts.verify(
        request,
        answer(
            request,
            [
                located(rule, "term", "mired"),
                located(rule, "term", "mired"),  # the same term again adds nothing
                located(rule, "value", "+2"),  # printed twice, located once
                located(plain, "term", "mired"),  # not inside "remired"
                located(plain, "limit", "cannot vault"),
                located(plain, "limit", "cannot vault"),
            ],
        ),
    )
    terms = [(p.block_id, p.start) for p in got.parts if p.role == "term"]
    assert terms == [(rule.id, RULE.index("mired")), (rule.id, RULE.rindex("mired")), (plain.id, PLAIN.index("mired"))]
    values = [p.start for p in got.parts if p.role == "value"]
    assert values == [RULE.index("+2")] and got.ambiguous == 1
    assert got.dropped == {"repeated": 2}
    assert modelparts.printings(PLAIN, "mired") == [PLAIN.index("mired")]


def test_located_twice_marks_the_second_printing():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    got = modelparts.verify(request, answer(request, [located(rule, "value", "+2"), located(rule, "value", "+2")]))
    assert [p.start for p in got.parts] == [RULE.index("+2"), RULE.rindex("+2")] and got.ambiguous == 0 and got.dropped == {}


def test_a_failed_or_shapeless_response_is_an_error_page_with_no_parts():
    cal, *_ = page()
    (request,) = modelparts.build_requests(cal)
    assert modelparts.verify(request, answer(request, [], error="stop_reason: max_tokens")).error == "stop_reason: max_tokens"
    shapeless = RawTagResult(
        request_id=request.request_id, prompt_version=modelparts.PROMPT_VERSION, model="served", payload={"parts": "none"}
    )
    assert modelparts.verify(request, shapeless).error == "schema_invalid"
    (missing,) = modelparts.verify_all([request], [])
    assert missing.error == "no stored response" and missing.parts == ()
    assert PageParts.model_validate({"parts": [], "verdict": "fine"}).model_dump() == {"parts": []}


def test_the_summary_is_counts_only():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    pages = modelparts.verify_all(
        [request], [answer(request, [located(rule, "term", "mired"), located(rule, "term", "gribble"), located(rule, "term", "nowhere")])]
    )
    out = modelparts.render_summary(pages)
    assert "3 claimed, 3 marks kept" in out and "1 quote_not_found" in out and "3 term" in out
    assert "mired" not in out and "gribble" not in out


# -- what verified terms do next -------------------------------------------


def test_verified_terms_join_the_vocabulary_and_are_matched_on_other_text():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    pages = modelparts.verify_all([request], [answer(request, [located(rule, "term", "mired"), located(rule, "term", "vaulting")])])
    terms = modelparts.located_terms([request], pages)
    assert terms == ("vaulting", "mired", "mired")
    without = ruleparts.learn([RULE, PLAIN])
    assert [p for p in ruleparts.find(PLAIN, without) if p.role == "term"] == []
    with_terms = ruleparts.learn([RULE, PLAIN], located=terms)
    assert with_terms.located == {"mired", "vaulting"}
    found = [(PLAIN[p.start : p.end], dict(p.detail)) for p in ruleparts.find(PLAIN, with_terms) if p.role == "term"]
    # In its other forms too, and never inside a longer word.
    assert found == [
        ("mired", {"kind": "registered located", "keyword": "mired"}),
        ("vault", {"kind": "registered located", "keyword": "vaulting"}),
    ]


def test_agreement_is_overlap_with_the_local_reading_and_nothing_more():
    local = ruleparts.find(RULE)
    by_words = {RULE[p.start : p.end]: p for p in local}
    assert "When vaulting" in by_words and "+2" in by_words

    def part(role, quote):
        at = RULE.index(quote)
        return ModelPart(block_id="#/texts/1", role=role, start=at, end=at + len(quote))

    assert modelparts.agreement(local, part("condition", "When vaulting")) == "same role"
    assert modelparts.agreement(local, part("term", "vaulting")) == "other role"
    assert modelparts.agreement(local, part("qualification", "a mired warden")) == "model only"
    counted = [p for p in local if p.role not in ("aside", "reference")]
    assert modelparts.uncovered(local, []) == len(counted)
    assert modelparts.uncovered(local, [part("condition", "When vaulting")]) < len(counted)


def test_a_run_reads_the_blocks_of_the_pages_that_answered():
    cal, head, rule, plain = page()
    (request,) = modelparts.build_requests(cal)
    good = modelparts.Run("m", (request,), modelparts.verify_all([request], [answer(request, [])]))
    bad = modelparts.Run("m", (request,), modelparts.verify_all([request], [answer(request, [], error="expired")]))
    assert good.read == {rule.id, plain.id} and bad.read == frozenset()


def test_leave_out_drops_the_named_blocks_and_a_request_left_empty():
    b = BookBuilder()
    one, two = b.text("A mired warden suffers a -2 penalty."), b.text("The old road runs north.")
    b.page_turn()
    three = b.text("Friends of the road, listed by name.")
    built = b.build()
    requests = modelparts.build_requests(Calibration(built, profile_for(built)))
    kept = modelparts.leave_out(requests, [two.id, three.id])
    assert [[x.id for x in r.blocks] for r in kept] == [[one.id]] and kept[0].request_id == requests[0].request_id
    assert modelparts.leave_out(requests, []) == requests
