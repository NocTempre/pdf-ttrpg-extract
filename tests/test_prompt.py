import json
import re
from typing import get_args

import pytest
from pydantic import BaseModel, Field
from synth import BookBuilder, profile_for, request_for

from ttrpg_extract import prompt
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import (
    BlockOverride,
    BlockRole,
    EntryKind,
    PageTags,
    TaggedDefinition,
    TaggedInstance,
    TaggedRole,
)

LONG = "Invented prose about the brindle tally that runs on for several lines so the page shows its own measure. " * 2


def three_pages() -> tuple[BookBuilder, dict[str, object]]:
    """Page 1: heading, prose, a picture, a footer. Page 2: prose, a caption,
    a table. Page 3: footer only. Page 4: one line of prose."""
    b = BookBuilder()
    named: dict[str, object] = {}
    named["head"] = b.heading("Glimmerwalk")
    named["body1"] = b.text(LONG)
    named["pic"] = b.add("", "picture", height=40.0)
    named["tail1"] = b.text("A warden who knows the glimmerwalk may cross")
    named["foot1"] = b.footer("Synthetic Rulebook 1")
    b.page_turn()
    named["open2"] = b.text("one span of mist each round without sinking.")
    named["cap"] = b.caption("Brindle Costs")
    named["table"] = b.table([["Spans", "Brindle"], ["1", "0"], ["2", "1"]])
    b.page_turn()
    named["foot3"] = b.footer("Synthetic Rulebook 3")
    b.page_turn()
    named["body4"] = b.text("Quillfast lets a scribe copy one sigil per turn.")
    return b, named


def cal_for(builder: BookBuilder, **profile_changes) -> Calibration:
    book = builder.build()
    return Calibration(book, profile_for(book, **profile_changes))


# -- build_requests --------------------------------------------------------


def test_one_request_per_page_with_citable_blocks():
    b, n = three_pages()
    cal = cal_for(b)
    requests = prompt.build_requests(cal)
    assert [r.request_id for r in requests] == ["synth-p0001", "synth-p0002", "synth-p0004"]
    assert [r.page for r in requests] == [1, 2, 4]
    assert all(r.book == "synth" for r in requests)
    for r in requests:
        assert r.blocks == cal.page_flow(r.page)


def test_citable_blocks_leave_out_furniture_pictures_and_skips():
    b, n = three_pages()
    skip = BlockOverride(block_id=n["cap"].id, action="skip", reason="synthetic ruling")
    requests = prompt.build_requests(cal_for(b, overrides=(skip,)))
    cited = {blk.id for r in requests for blk in (*r.blocks, *r.context_before)}
    assert not cited & {n["pic"].id, n["foot1"].id, n["foot3"].id, n["cap"].id}
    assert n["table"].id in cited


def test_context_is_the_last_two_flow_blocks_of_the_previous_page():
    b, n = three_pages()
    first, second, fourth = prompt.build_requests(cal_for(b))
    assert first.context_before == ()
    assert second.context_before == (n["body1"], n["tail1"])  # the picture between them is not flow
    assert fourth.context_before == ()  # page 3 holds only furniture


def test_context_is_never_citable():
    b, _ = three_pages()
    for r in prompt.build_requests(cal_for(b)):
        assert not {blk.id for blk in r.blocks} & {blk.id for blk in r.context_before}
        assert all(blk.page == r.page for blk in r.blocks)
        assert all(blk.page == r.page - 1 for blk in r.context_before)


def test_page_restriction_yields_the_same_requests_as_the_full_build():
    b, _ = three_pages()
    cal = cal_for(b)
    full = {r.page: r for r in prompt.build_requests(cal)}
    only = prompt.build_requests(cal, pages=[2])
    assert len(only) == 1
    # Byte-identical, context included, although page 1 was not requested.
    assert only[0].model_dump_json() == full[2].model_dump_json()
    assert only[0].context_before


def test_page_restriction_takes_any_iterable_and_ignores_empty_pages():
    b, _ = three_pages()
    cal = cal_for(b)
    assert [r.page for r in prompt.build_requests(cal, pages={4, 1})] == [1, 4]
    assert [r.page for r in prompt.build_requests(cal, pages=(p for p in (3, 9)))] == []
    assert prompt.build_requests(cal, pages=()) == ()


def test_requests_agree_with_the_shared_synthetic_fixture():
    b = BookBuilder()
    b.heading("Glimmerwalk")
    b.text(LONG)
    b.footer("Synthetic Rulebook 1")
    b.page_turn()
    b.text("Quillfast lets a scribe copy one sigil per turn.")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    assert prompt.build_requests(cal) == (request_for(book, 1), request_for(book, 2))


# -- render ----------------------------------------------------------------


def test_render_shows_each_citable_block_as_id_label_and_text():
    b, n = three_pages()
    second = prompt.build_requests(cal_for(b))[1]
    text = prompt.render(second)
    citable = text.split("</context>")[1]
    for blk in second.blocks:
        assert f'<block id="{blk.id}" label="{blk.label}">\n{blk.text}\n</block>' in citable
    assert "Spans | Brindle\n1 | 0\n2 | 1" in citable  # table text passes through untouched


def test_render_marks_context_as_not_citable_and_gives_it_no_ids():
    b, n = three_pages()
    second = prompt.build_requests(cal_for(b))[1]
    text = prompt.render(second)
    context, citable = text.split("</context>")
    assert context.startswith("<context")
    assert "NOT citable" in context
    assert "<citable" in citable and "<citable" not in context
    for blk in second.context_before:
        assert blk.text in context
        assert blk.text not in citable
        assert blk.id not in text
    assert "id=" not in context


def test_render_without_context_says_so():
    b, _ = three_pages()
    first = prompt.build_requests(cal_for(b))[0]
    context = prompt.render(first).split("</context>")[0]
    assert "<block" not in context
    assert "(no text before this page)" in context


def test_render_is_deterministic():
    b1, _ = three_pages()
    b2, _ = three_pages()
    one = [prompt.render(r) for r in prompt.build_requests(cal_for(b1))]
    two = [prompt.render(r) for r in prompt.build_requests(cal_for(b2))]
    assert one == two
    assert one == [prompt.render(r) for r in prompt.build_requests(cal_for(b1))]


def test_render_carries_nothing_but_the_page():
    """No book alias, request id, or timestamp: the user message is the only
    per-request part of a request and holds only blocks."""
    b, _ = three_pages()
    second = prompt.build_requests(cal_for(b))[1]
    text = prompt.render(second)
    assert second.request_id not in text
    assert "synth" not in text


# -- tool schema -----------------------------------------------------------

VERDICT_LIKE = {
    "verdict", "valid", "invalid", "pass", "passed", "fail", "failed", "correct", "incorrect",
    "confidence", "score", "certainty",
}  # fmt: skip


def walk_properties(node, path=()):
    """Yield (path, name) for every property at any depth, without relying on
    the module's own walker."""
    if isinstance(node, dict):
        for name, sub in node.get("properties", {}).items():
            yield path, name
            yield from walk_properties(sub, (*path, name))
        for key, sub in node.items():
            if key != "properties":
                yield from walk_properties(sub, path)
    elif isinstance(node, list):
        for sub in node:
            yield from walk_properties(sub, path)


def walk_nodes(node):
    if isinstance(node, dict) and ("type" in node or "anyOf" in node):
        yield node
        for sub in node.get("properties", {}).values():
            yield from walk_nodes(sub)
        if "items" in node:
            yield from walk_nodes(node["items"])
        for sub in node.get("anyOf", ()):
            yield from walk_nodes(sub)


def test_schema_has_no_verdict_like_field_anywhere():
    names = [name for _, name in walk_properties(prompt.tool_schema())]
    assert names, "the walk found no properties; it is not looking at the schema"
    for name in names:
        tokens = set(name.lower().split("_"))
        assert not tokens & VERDICT_LIKE, f"verdict-like field {name!r} in the tagger schema"
    assert prompt.verdict_fields(prompt.tool_schema()) == ()


def test_schema_is_derived_from_page_tags():
    schema = prompt.tool_schema()
    assert set(schema["properties"]) == set(PageTags.model_fields)
    for field, model in (("definitions", TaggedDefinition), ("instances", TaggedInstance), ("block_roles", TaggedRole)):
        item = schema["properties"][field]["items"]
        assert set(item["properties"]) == set(model.model_fields)
        assert set(item["required"]) == {n for n, f in model.model_fields.items() if f.is_required()}
    assert schema["properties"]["block_roles"]["items"]["properties"]["role"]["enum"] == list(get_args(BlockRole))
    assert schema["properties"]["definitions"]["items"]["properties"]["kind"]["enum"] == list(get_args(EntryKind))


def test_schema_is_cleaned_to_what_the_api_accepts():
    schema = prompt.tool_schema()
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text
    assert schema["type"] == "object"
    nodes = list(walk_nodes(schema))
    assert len(nodes) > 10
    for node in nodes:
        assert set(node) <= prompt.SCHEMA_KEYWORDS, f"unexpected keyword in {sorted(node)}"
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
    json.dumps(schema, sort_keys=True)  # serialisable, and stable under sorting
    assert prompt.tool_schema() == schema
    assert prompt.tool_schema() is not schema  # callers may add to their copy


def test_tool_definition_wraps_the_schema():
    tool = prompt.tool_definition()
    assert tool == {"name": prompt.TOOL_NAME, "description": prompt.TOOL_DESCRIPTION, "input_schema": prompt.tool_schema()}
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool["name"])


def test_verdict_guard_matches_whole_tokens_at_any_depth():
    doctored = prompt.tool_schema()
    item = doctored["properties"]["instances"]["items"]["properties"]
    item["passage"] = {"type": "string"}
    assert prompt.verdict_fields(doctored) == ()
    item["is_valid"] = {"type": "boolean"}
    doctored["properties"]["confidence"] = {"type": "string"}
    assert set(prompt.verdict_fields(doctored)) == {"is_valid", "confidence"}


def test_tool_schema_refuses_a_model_that_grew_a_verdict(monkeypatch):
    class Judged(BaseModel):
        block_id: str
        confidence: str = "high"

    class JudgingTags(BaseModel):
        block_roles: list[Judged] = Field(default_factory=list)

    monkeypatch.setattr(prompt, "PageTags", JudgingTags)
    with pytest.raises(prompt.SchemaError, match="confidence"):
        prompt.tool_schema()


def test_tool_schema_refuses_a_keyword_it_does_not_know(monkeypatch):
    class Bounded(BaseModel):
        block_ids: list[str] = Field(min_length=2)

    monkeypatch.setattr(prompt, "PageTags", Bounded)
    with pytest.raises(prompt.SchemaError, match="minItems"):
        prompt.tool_schema()


# -- schema round trip -----------------------------------------------------


def violations(schema, value, path="$"):
    """A validator for the JSON Schema subset the tool schema uses."""
    out = []
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return [f"{path}: not an object"]
        props = schema.get("properties", {})
        out += [f"{path}.{name}: missing" for name in schema.get("required", ()) if name not in value]
        for name, sub in value.items():
            if name in props:
                out += violations(props[name], sub, f"{path}.{name}")
            elif schema.get("additionalProperties") is False:
                out.append(f"{path}.{name}: not allowed")
    elif kind == "array":
        if not isinstance(value, list):
            return [f"{path}: not an array"]
        for i, sub in enumerate(value):
            out += violations(schema["items"], sub, f"{path}[{i}]")
    elif kind == "string":
        if not isinstance(value, str):
            return [f"{path}: not a string"]
    elif kind == "boolean":
        if not isinstance(value, bool):
            return [f"{path}: not a boolean"]
    else:
        return [f"{path}: schema type {kind!r} is not covered by this test"]
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: not in enum")
    return out


def example(schema, *, full: bool, pick: int = 0):
    """An instance built from the schema alone: every property when `full`,
    else only the required ones."""
    kind = schema["type"]
    if kind == "object":
        names = schema["properties"] if full else schema.get("required", ())
        return {name: example(schema["properties"][name], full=full, pick=pick) for name in names}
    if kind == "array":
        return [example(schema["items"], full=full, pick=pick), example(schema["items"], full=full, pick=pick + 1)]
    if kind == "boolean":
        return pick % 2 == 0
    if "enum" in schema:
        return schema["enum"][pick % len(schema["enum"])]
    return "zimble vorn" if pick % 2 == 0 else "#/texts/7"


def test_a_full_payload_valid_under_the_schema_parses_into_page_tags():
    schema = prompt.tool_schema()
    payload = example(schema, full=True)
    assert set(payload) == {"definitions", "instances", "block_roles"}
    assert violations(schema, payload) == []
    assert PageTags.model_validate(payload).model_dump() == payload


def test_a_minimal_payload_valid_under_the_schema_parses_into_page_tags():
    schema = prompt.tool_schema()
    assert violations(schema, {}) == []
    assert PageTags.model_validate({}).model_dump() == {"definitions": [], "instances": [], "block_roles": []}

    for field in ("definitions", "instances", "block_roles"):
        item = example(schema["properties"][field]["items"], full=False)
        payload = {field: [item]}
        assert violations(schema, payload) == []
        assert PageTags.model_validate(payload).model_dump(exclude_unset=True) == payload


def test_page_tags_dump_is_valid_under_the_schema():
    tags = PageTags(
        definitions=[
            TaggedDefinition(term="Glimmerwalk", kind="table", block_ids=["#/texts/1", "#/tables/2"], quote="Spans", continues=True)
        ],
        instances=[TaggedInstance(term="Brindle", block_id="#/texts/3", quote="a point of brindle")],
        block_roles=[TaggedRole(block_id="#/tables/2", role="table")],
    )
    assert violations(prompt.tool_schema(), tags.model_dump()) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"block_roles": [{"block_id": "#/texts/1", "role": "verdict"}]},
        {"definitions": [{"term": "Glimmerwalk", "block_ids": "#/texts/1", "quote": "x"}]},
        {"instances": [{"term": "Brindle", "block_id": "#/texts/3"}]},
        {"definitions": [{"term": "Glimmerwalk", "block_ids": [], "quote": "x", "valid": True}]},
        {"confidence": "high"},
    ],
)
def test_the_schema_rejects_what_it_should(payload):
    assert violations(prompt.tool_schema(), payload)


# -- system prompt and version --------------------------------------------


def test_system_prompt_is_one_constant_that_names_the_contract():
    text = prompt.SYSTEM_PROMPT
    assert isinstance(text, str) and "{" not in text and "}" not in text
    assert prompt.TOOL_NAME in text
    assert "<citable>" in text and "<context>" in text
    for field in ("definitions", "instances", "block_roles", "block_ids", "quote", "continues", "continued_from_previous"):
        assert field in text
    for role in get_args(BlockRole):
        assert role in text
    for kind in get_args(EntryKind):
        assert kind in text
    assert "A gap is a correct outcome" in text
    assert len(text) < 5000, "the system prompt is meant to stay concise"


def test_prompt_version_shape():
    assert re.fullmatch(r"tag1-[0-9a-f]{10}", prompt.PROMPT_VERSION)
    assert prompt.PROMPT_VERSION == prompt.current_version()


def test_version_changes_with_each_of_its_three_parts():
    tool = prompt.tool_definition()
    rendered = ["a page"]
    base = prompt.compute_version("system", tool, rendered)
    assert base == prompt.compute_version("system", prompt.tool_definition(), list(rendered))
    assert base != prompt.compute_version("system.", tool, rendered)
    assert base != prompt.compute_version("system", tool, ["a page "])
    changed = prompt.tool_definition()
    changed["input_schema"]["properties"]["instances"]["description"] = "reworded"
    assert base != prompt.compute_version("system", changed, rendered)


def test_prompt_version_follows_the_prompt_text(monkeypatch):
    monkeypatch.setattr(prompt, "SYSTEM_PROMPT", prompt.SYSTEM_PROMPT + " One more sentence.")
    assert prompt.current_version() != prompt.PROMPT_VERSION


def test_prompt_version_follows_the_rendering(monkeypatch):
    monkeypatch.setattr(prompt, "_CONTEXT_NOTE", "Reworded note.")
    assert prompt.current_version() != prompt.PROMPT_VERSION


def test_prompt_version_follows_the_no_context_rendering(monkeypatch):
    monkeypatch.setattr(prompt, "_NO_CONTEXT", "(nothing)")
    assert prompt.current_version() != prompt.PROMPT_VERSION


def test_prompt_version_follows_the_amount_of_context(monkeypatch):
    monkeypatch.setattr(prompt, "CONTEXT_BLOCKS", 3)
    assert prompt.current_version() != prompt.PROMPT_VERSION


def test_prompt_version_follows_the_tool(monkeypatch):
    monkeypatch.setattr(prompt, "TOOL_DESCRIPTION", "Reworded.")
    assert prompt.current_version() != prompt.PROMPT_VERSION


def test_prompt_version_follows_the_schema(monkeypatch):
    class Wider(PageTags):
        asides: list[str] = Field(default_factory=list)

    monkeypatch.setattr(prompt, "PageTags", Wider)
    assert prompt.current_version() != prompt.PROMPT_VERSION


# -- cues and the passage window ---------------------------------------------


def cued_pages() -> tuple[BookBuilder, dict[str, object]]:
    """Page 1: a chapter heading, a heading, prose, three run-in items, the
    last unfinished. Page 2: its remainder, a new run-in item, prose.
    Page 3: a heading and prose."""
    b = BookBuilder()
    n: dict[str, object] = {}
    n["chapter"] = b.heading("Wardens")
    n["head"] = b.heading("Glimmerwalk")
    n["lead"] = b.text(LONG)
    n["one"] = b.add("Mistfall: a warden adrift in mist sinks one span each round.", "list_item")
    n["two"] = b.add("Brindle Tally: each span crossed costs a point of brindle.", "list_item")
    n["three"] = b.add("Quillfast: a scribe who walks the glimmer may copy one sigil while she", "list_item")
    b.page_turn()
    n["rest"] = b.text("crosses, and no more than one in a turn.")
    n["four"] = b.add("Ropework: a thrown rope ends a mistfall at once.", "list_item")
    n["prose"] = b.text(LONG)
    b.page_turn()
    n["head3"] = b.heading("Sigils")
    n["body3"] = b.text(LONG)
    return b, n


def test_default_requests_carry_no_cues_and_a_fixed_window():
    b, n = cued_pages()
    for r in prompt.build_requests(cal_for(b)):
        assert (r.cues, r.context_after, r.context_elided, r.window) == ({}, (), 0, "fixed")
    assert "(not shown)" in prompt.render(prompt.build_requests(cal_for(b))[0]).split("<next")[1]


def test_cues_mark_the_openings_the_layout_shows_and_only_on_citable_blocks():
    b, n = cued_pages()
    first, second, third = prompt.build_requests(cal_for(b), cues=True)
    assert first.cues == {n["head"].id: "heading", n["one"].id: "label", n["two"].id: "label", n["three"].id: "label"}
    assert n["chapter"].id not in first.cues  # a heading with only a heading under it opens nothing
    assert second.cues == {n["four"].id: "label"}
    assert third.cues == {n["head3"].id: "heading"}
    text = prompt.render(first)
    assert f'<block id="{n["one"].id}" label="list_item" cue="label">' in text
    assert f'<block id="{n["lead"].id}" label="text">' in text
    assert "cue=" not in prompt.render(second).split("</context>")[0]


def test_a_passage_window_shows_the_passage_in_progress_under_its_heading():
    b, n = cued_pages()
    first, second, third = prompt.build_requests(cal_for(b), window="passage")
    assert first.context_before == ()
    # From the heading the items sit under, not from the last item alone.
    assert second.context_before == (n["head"], n["lead"], n["one"], n["two"], n["three"])
    assert second.context_elided == 0
    assert all(r.window == "passage" and r.cues == {} for r in (first, second, third))


def test_a_passage_window_keeps_the_opening_and_the_blocks_nearest_the_page(monkeypatch):
    monkeypatch.setattr(prompt, "WINDOW_BACK_MAX", 3)
    b, n = cued_pages()
    second = prompt.build_requests(cal_for(b), window="passage")[1]
    assert second.context_before == (n["head"], n["two"], n["three"])
    assert second.context_elided == 2
    context = prompt.render(second).split("</context>")[0]
    assert context.index("Glimmerwalk") < context.index("(2 block(s) between these are not shown)") < context.index("Brindle Tally")


def test_a_passage_window_without_an_opening_in_reach_is_the_fixed_one(monkeypatch):
    monkeypatch.setattr(prompt, "WINDOW_SEARCH", 1)
    b, n = cued_pages()
    third = prompt.build_requests(cal_for(b), window="passage")[2]
    assert third.context_before == (n["four"], n["prose"])  # the nearest label is out of reach
    assert third.context_elided == 0


def test_a_passage_window_looks_ahead_as_far_as_the_first_opening():
    b, n = cued_pages()
    first, second, third = prompt.build_requests(cal_for(b), window="passage")
    assert first.context_after == (n["rest"], n["four"])  # the remainder, then the next opening
    assert second.context_after == (n["head3"],)  # the next page opens with a heading
    assert third.context_after == ()
    assert "(no text after this page)" in prompt.render(third)
    after = prompt.render(first).split("<next")[1]
    assert "crosses, and no more than one in a turn." in after and "id=" not in after


def test_a_passage_window_never_shows_more_than_its_limit_after_the_page(monkeypatch):
    monkeypatch.setattr(prompt, "WINDOW_AHEAD_MAX", 1)
    b, n = cued_pages()
    assert prompt.build_requests(cal_for(b), window="passage")[0].context_after == (n["rest"],)


def test_context_is_never_citable_whatever_the_window():
    b, n = cued_pages()
    for r in prompt.build_requests(cal_for(b), cues=True, window="passage"):
        mine = {blk.id for blk in r.blocks}
        assert not mine & {blk.id for blk in (*r.context_before, *r.context_after)}
        assert set(r.cues) <= mine
        text = prompt.render(r)
        for blk in (*r.context_before, *r.context_after):
            assert f'id="{blk.id}"' not in text


def test_a_restricted_build_gives_the_same_request_with_cues_and_a_passage_window():
    b, _ = cued_pages()
    cal = cal_for(b)
    full = {r.page: r for r in prompt.build_requests(cal, cues=True, window="passage")}
    assert prompt.build_requests(cal, pages=[2], cues=True, window="passage") == (full[2],)


def test_the_model_is_never_shown_a_character_that_is_not_text():
    b = BookBuilder()
    b.heading("Vaulter")
    b.table([[chr(0x8D), "Key Attribute:" + chr(0xFFFD) * 12 + "CON"], [chr(0x8D), "Hit Dice: 1d6"]])
    b.add(chr(0x8D) + " Spikes deal 1d6 " + chr(0xE90B) + " damage.", "list_item")
    text = prompt.render(prompt.build_requests(cal_for(b), cues=True)[0])
    assert "| Key Attribute: CON\n| Hit Dice: 1d6" in text
    assert "Spikes deal 1d6 damage." in text
    assert not any(ch in text for ch in (chr(0x8D), chr(0xFFFD), chr(0xE90B)))


def test_the_version_covers_cues_windows_and_unreadable_characters():
    rendered = [prompt.render(r) for r in prompt._probe_requests()]
    joined = "\n".join(rendered)
    assert 'cue="heading"' in joined and 'cue="label"' in joined
    assert "(3 block(s) between these are not shown)" in joined
    assert "(not shown)" in joined and "(no text after this page)" in joined and "(no text before this page)" in joined
    assert chr(0xFFFD) not in joined and "Mistfall: a warden adrift sinks" in joined

