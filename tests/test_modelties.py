"""The model tier for ties: a blind request, a verifier that keeps only what
it finds again, and where its answers meet the linker's. Every word of text
here is invented."""

from synth import BookBuilder, profile_for

from ttrpg_extract import chunks, modelparts, modelties, prompt, ruleparts
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import ModelTie, RawTagResult

RULE = "When vaulting, a roller gets a +4 bonus on his gribble throws and gives an extra die of snib, but only at a run."
TWICE = "A hop costs 3 murths at dawn and 3 murths at dusk; a kick costs 5 murths at dawn."


def page(*texts):
    b = BookBuilder()
    b.heading("Vaulting")
    blocks = [b.text(t) for t in texts]
    b.table([["Roll", "Result"], ["1", "Slip"]])
    book = b.build()
    return Calibration(book, profile_for(book)), blocks


def answer(request, ties, error=None):
    payload = None if error else {"ties": ties}
    return RawTagResult(
        request_id=request.request_id, prompt_version=modelties.PROMPT_VERSION, model="served", payload=payload, error=error
    )


def located(block, value, of="", under=()):
    return {"block_id": block.id, "value": value, "of": of, "under": list(under)}


def words(text, tie):
    return (
        text[tie.value_start : tie.value_end],
        [text[a:b] for a, b in tie.of],
        [text[a:b] for a, b in tie.under],
    )


# -- the request -----------------------------------------------------------


def test_a_request_holds_the_blocks_of_the_parts_request_under_its_own_id():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    (parts,) = modelparts.build_requests(cal)
    assert request.request_id == "synth-t0001" != parts.request_id and request.blocks == parts.blocks
    (chosen,) = modelties.build_requests(cal, blocks=[twice.id])
    assert [b.id for b in chosen.blocks] == [twice.id]


def test_the_request_is_blind_to_the_local_reading_and_to_the_linker():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    shown = modelties.render(request)
    assert shown.count("<block ") == 2 and f'<block id="{rule.id}">\n{RULE}\n</block>' in shown
    stripped = shown.replace(RULE, "").replace(TWICE, "")
    for word in (*chunks.RULES, "value", "tie", "loose", "label", "cue"):
        assert word not in stripped
    assert chunks.link(RULE, ruleparts.find(RULE)).chunks  # the linker does tie here; none of it is in the request


def test_the_tool_carries_locations_and_no_verdict():
    schema = modelties.tool_schema()
    assert prompt.property_names(schema) == ("ties", "block_id", "value", "of", "under")
    assert prompt.verdict_fields(schema) == ()
    assert modelties.tool_definition()["name"] == modelties.TOOL_NAME
    assert modelties.TOOL_NAME not in (prompt.TOOL_NAME, modelparts.TOOL_NAME)


def test_the_example_in_the_system_prompt_is_one_the_verifier_keeps_whole():
    cal, (block,) = page(modelties._EXAMPLE_TEXT)
    (request,) = modelties.build_requests(cal)
    got = modelties.verify(request, answer(request, [located(block, *tie) for tie in modelties._EXAMPLE_TIES]))
    assert got.dropped == {} and got.under_dropped == {} and len(got.ties) == got.claimed == len(modelties._EXAMPLE_TIES)
    assert [words(modelties._EXAMPLE_TEXT, t) for t in got.ties] == [
        (value, [of] if of else [], list(under)) for value, of, under in modelties._EXAMPLE_TIES
    ]
    for value, of, under in modelties._EXAMPLE_TIES:
        assert f"value: {value} / of: {of or '(empty)'}" in modelties.SYSTEM_PROMPT


def test_the_version_is_its_own_and_follows_the_prompt():
    assert modelties.PROMPT_VERSION.startswith("ties1-")
    assert modelties.PROMPT_VERSION not in (modelparts.PROMPT_VERSION, prompt.PROMPT_VERSION)
    assert modelties.spec().version == modelties.PROMPT_VERSION and modelties.spec().tool_name == modelties.TOOL_NAME


# -- verification ----------------------------------------------------------


def test_an_entry_is_kept_only_when_its_quotes_are_found_again():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    got = modelties.verify(
        request,
        answer(
            request,
            [
                located(rule, "+4", "gribble throws", ["When vaulting", "only at a run", "while brelled", "a"]),
                located(rule, "an extra die", "snib"),
                located(rule, "+5", "gribble throws"),  # not printed
                located(rule, "+4 ", "gribble throw"),  # printed once and located twice; and its `of` ends inside a word
                located(rule, "", "snib"),
                located(rule, "an extra die", "points of snib"),  # located again, and its `of` is not printed
                located(twice, "5 murths", "kick", ["at dawn"]),  # `under` is printed twice in the block
                {"block_id": "#/texts/999", "value": "+4", "of": "bonus"},
                {"block_id": rule.id, "value": 4},
                located(rule, " ".join(["roller"] * 13)),
            ],
        ),
    )
    assert got.claimed == 10 and got.error is None
    assert [words(RULE, t) for t in got.ties[:2]] == [
        ("+4", ["gribble throws"], ["When vaulting", "only at a run"]),
        ("an extra die", ["snib"], []),
    ]
    assert words(TWICE, got.ties[2]) == ("5 murths", ["kick"], [])
    assert not any(t.by_order for t in got.ties)
    assert got.dropped == {
        "empty_value": 1,
        "malformed": 1,
        "repeated": 2,
        "too_long": 1,
        "unknown_block_id": 1,
        "value_not_found": 1,
    }
    assert got.under_dropped == {"ambiguous": 2, "not_found": 1}  # "a" and "at dawn" are each printed more than once


def test_a_value_printed_twice_is_placed_by_order_only_when_located_as_often():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    both = modelties.verify(
        request,
        answer(request, [located(twice, "3 murths", "hop", ["at dawn and"]), located(twice, "3 murths", "hop", ["at dusk"])]),
    )
    assert [(t.value_start, t.by_order) for t in both.ties] == [(TWICE.index("3 murths"), True), (TWICE.rindex("3 murths"), True)]
    assert words(TWICE, both.ties[1]) == ("3 murths", ["hop"], ["at dusk"])
    once = modelties.verify(request, answer(request, [located(twice, "3 murths", "hop")]))
    assert once.ties == () and once.dropped == {"value_ambiguous": 1}
    thrice = modelties.verify(request, answer(request, [located(twice, "3 murths", "hop")] * 3))
    assert thrice.ties == () and thrice.dropped == {"value_ambiguous": 3}


def test_an_of_printed_twice_keeps_every_printing():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    (tie,) = modelties.verify(request, answer(request, [located(twice, "5 murths", "costs")])).ties
    assert [a for a, _ in tie.of] == [TWICE.index("costs"), TWICE.rindex("costs")]
    (bare,) = modelties.verify(request, answer(request, [located(twice, "5 murths")])).ties
    assert bare.of == () and bare.under == ()


def test_a_failed_or_shapeless_response_is_an_error_page_with_no_ties():
    cal, _ = page(RULE)
    (request,) = modelties.build_requests(cal)
    assert modelties.verify(request, answer(request, [], error="stop_reason: max_tokens")).error == "stop_reason: max_tokens"
    shapeless = RawTagResult(request_id=request.request_id, prompt_version="x", model="served", payload={"parts": []})
    assert modelties.verify(request, shapeless).error == "schema_invalid"
    (missing,) = modelties.verify_all([request], [])
    assert missing.error == "no stored response" and missing.ties == ()


def test_the_summary_is_counts_only():
    cal, (rule, twice) = page(RULE, TWICE)
    (request,) = modelties.build_requests(cal)
    pages = modelties.verify_all(
        [request], [answer(request, [located(rule, "+4", "gribble throws", ["When vaulting"]), located(rule, "+9"), located(twice, "5 murths")])]
    )
    said = modelties.render_summary(pages)
    assert "3 claimed, 2 kept" in said and "1 with words, 1 left empty" in said and "1 value_not_found" in said
    for word in ("gribble", "vaulting", "murths"):
        assert word not in said


# -- where the two readings meet ---------------------------------------------


def mt(text, value, of="", under=(), nth=0):
    at = [i for i in range(len(text)) if text.startswith(value, i)][nth]
    spots = tuple((i, i + len(of)) for i in range(len(text)) if of and text.startswith(of, i))
    spans = tuple((text.index(u), text.index(u) + len(u)) for u in under)
    return ModelTie(block_id="b", value_start=at, value_end=at + len(value), by_order=False, of=spots, under=spans)


def meeting(text, ties):
    parts = ruleparts.find(text)
    met = modelties.meet(parts, chunks.link(text, parts), ties)
    return met, [(text[v.start : v.end], v.rule, v.outcome) for v in met.values]


def test_a_tied_value_meets_the_same_target_another_or_none():
    met, values = meeting(
        RULE, [mt(RULE, "+4", "gribble throws", ["When vaulting", "a roller"]), mt(RULE, "extra die", "snib", ["only at a run"])]
    )
    assert values == [("+4", "effect", "same target"), ("an extra die", "effect", "same target")]
    assert [v.exact for v in met.values] == [False, True]  # the linker's target is "bonus on his gribble throws", then "snib"
    # What the linker put with each chunk, and whether the model has it under a value of that chunk.
    assert met.attached == (("opens_sentence", True), ("opens_sentence", False), ("nearest_in_sentence", True))
    assert sorted(met.under) == sorted(
        [modelties.UNDER_OUTCOMES[0], modelties.UNDER_OUTCOMES[2], modelties.UNDER_OUTCOMES[0]]
    )
    _, other = meeting(RULE, [mt(RULE, "+4", "roller"), mt(RULE, "an extra die")])
    assert [o for _, _, o in other] == ["other target", "model names none"]


def test_an_under_the_reader_found_and_the_linker_put_elsewhere_is_told_apart():
    met, _ = meeting(RULE, [mt(RULE, "+4", "gribble throws", ["only at a run"])])
    assert met.under == (modelties.UNDER_OUTCOMES[1],) and met.attached == (("opens_sentence", False),)


def test_a_target_the_model_quoted_as_the_unit_is_its_own_outcome():
    text = "A roller may keep up to 4 Murths at once."
    _, unit = meeting(text, [mt(text, "4 Murths", "roller")])
    assert unit == [("4", "term_after", "target is the model's unit")]
    _, same = meeting(text, [mt(text, "4", "Murths")])
    assert same == [("4", "term_after", "same target")]


def test_a_loose_value_is_named_by_the_model_or_by_neither_or_not_located():
    text = "His Quorl lead is (73 - 48) 25 Murths."
    met, named = meeting(text, [mt(text, "73", "Quorl lead", ["His"]), mt(text, "lead")])
    assert named == [("73 - 48", None, "model alone names one"), ("25", "term_after", "not located")]
    assert met.model_only == 1 and met.under_on_loose == 1 and met.attached == () and met.under == ()
    _, neither = meeting(text, [mt(text, "73 - 48")])
    assert neither[0] == ("73 - 48", None, "neither names one")
    _, several = meeting(text, [mt(text, "73", "Quorl lead"), mt(text, "48", "Quorl lead")])
    assert several[0] == ("73 - 48", None, "located more than once")
    assert set(o for _, _, o in named + neither + several) <= set(modelties.OUTCOMES)


def test_a_name_inside_the_local_value_is_the_values_span_and_not_the_tie():
    book = [
        "A hop deals 1d6 points of snib. It lasts 3 murths.",
        "A kick deals 2d6 snib for 2 murths. A +1 bonus to gribble throws against tall murths.",
    ]
    vocabulary = ruleparts.learn(book)  # "murths" follows a number twice: the reader takes it for a unit

    def outcome(text, tie):
        parts = ruleparts.find(text, vocabulary)
        (value,) = modelties.meet(parts, chunks.link(text, parts), [tie]).values
        return text[value.start : value.end], value.rule, value.outcome

    loose = "Marro keeps 4 murths in the Tavvy."
    assert outcome(loose, mt(loose, "4", "murths")) == ("4 murths", None, "model's name is inside the local value")
    assert outcome(loose, mt(loose, "4 murths", "Marro")) == ("4 murths", None, "model alone names one")
    tied = "The Quorl of 5 murths is high."
    assert outcome(tied, mt(tied, "5", "murths")) == ("Quorl of 5 murths", "own_label", "model's name is inside the local value")
    assert outcome(tied, mt(tied, "5 murths", "Quorl")) == ("Quorl of 5 murths", "own_label", "same target")
    assert "model's name is inside the local value" in modelties.OUTCOMES
