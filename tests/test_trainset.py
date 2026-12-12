"""Fine-tuning examples: only responses that verified whole become examples."""

import json

from synth import BookBuilder, profile_for

from ttrpg_extract import prompt, trainset
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import RawTagResult


def book():
    b = BookBuilder()
    h = b.heading("Tumbling")
    body = b.text("Tumbling lets a walker roll past one foe each round without drawing a blow.")
    b.page_turn()
    b.text("A second page of invented prose that nothing claims at all.")
    b.page_turn()
    b.text("A third page, also invented.")
    built = b.build()
    return prompt.build_requests(Calibration(built, profile_for(built))), h, body


def raw(request, payload=None, error=None):
    return RawTagResult(request_id=request.request_id, prompt_version="v", model="m", payload=payload, error=error)


def test_a_page_that_verified_whole_becomes_an_example_in_the_shape_tag_local_sends():
    reqs, h, body = book()
    good = {"definitions": [{"term": "Tumbling", "block_ids": [h.id, body.id], "quote": "roll past one foe each round"}]}
    built = trainset.build(reqs[:1], [raw(reqs[0], good)])
    (example,) = built.examples
    system, user, answer = example["messages"]
    assert system["content"] == trainset.system_text() and system["content"].startswith(prompt.SYSTEM_PROMPT)
    assert user["content"] == prompt.render(reqs[0])
    assert json.loads(answer["content"]) == good


def test_errors_drops_missing_and_held_out_pages_are_left_out_and_counted():
    reqs, h, body = book()
    invented = {"definitions": [{"term": "Tumbling", "block_ids": ["#/texts/999"], "quote": "roll past"}]}
    built = trainset.build(reqs, [raw(reqs[0], invented), raw(reqs[1], error="finish_reason: length")], exclude=[reqs[2].page])
    assert built.examples == ()
    assert built.left_out == {
        "a claim was dropped by verification": 1,
        "error response": 1,
        "held out for evaluation": 1,
    }


def test_a_page_that_claims_nothing_is_an_example_and_counted_as_empty():
    reqs, *_ = book()
    built = trainset.build(reqs[1:2], [raw(reqs[1], {})])
    assert len(built.examples) == 1 and built.empty == 1
    assert "1 claiming nothing" in built.summary()


def test_an_answer_is_written_in_the_schema_property_order_and_unchanged():
    reqs, h, body = book()
    stored = {"definitions": [{"quote": "roll past one foe each round", "term": "Tumbling", "block_ids": [h.id, body.id]}]}
    (example,) = trainset.build(reqs[:1], [raw(reqs[0], stored)]).examples
    answer = json.loads(example["messages"][2]["content"])
    assert answer == stored
    assert list(answer["definitions"][0]) == ["term", "block_ids", "quote"]


def test_schema_order_keeps_keys_the_schema_does_not_name_after_the_named_ones():
    schema = {"properties": {"b": {}, "a": {"items": {"properties": {"y": {}, "x": {}}}}}}
    value = {"z": 1, "a": [{"x": 1, "y": 2}], "b": 3}
    ordered = trainset.schema_order(value, schema)
    assert list(ordered) == ["b", "a", "z"] and list(ordered["a"][0]) == ["y", "x"]
