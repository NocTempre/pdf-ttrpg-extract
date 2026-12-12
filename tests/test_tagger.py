import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import prompt, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import PageRequest, PageTags, RawTagResult
from ttrpg_extract.tagger import AnthropicBatchTagger, BatchNotEnded, ReplayTagger, Tagger, estimate

SRC = Path(__file__).resolve().parents[1] / "src"
HAIKU = "claude-haiku-5-5"


def requests_for(pages: int = 3, book: str = "synth") -> tuple[PageRequest, ...]:
    b = BookBuilder(book)
    for page in range(1, pages + 1):
        if page > 1:
            b.page_turn()
        b.heading(f"Glimmerwalk {page}")
        b.text(f"A warden who knows glimmerwalk {page} may cross one span of mist each round.")
    built = b.build()
    return prompt.build_requests(Calibration(built, profile_for(built)))


def stored(request_id: str, payload: dict | None = None, error: str | None = None, version: str = "tag0-old") -> RawTagResult:
    return RawTagResult(request_id=request_id, prompt_version=version, model="some-model", payload=payload, error=error)


# -- a fake of the SDK's batches resource ----------------------------------


def tool_use(payload, name=prompt.TOOL_NAME):
    return NS(type="tool_use", id="toolu_x", name=name, input=payload)


def message(content, stop_reason="tool_use", model="served-model", **more):
    return NS(type="message", model=model, content=content, stop_reason=stop_reason, **more)


def succeeded(payload, **more):
    return NS(type="succeeded", message=message([tool_use(payload)], **more))


class FakeBatches:
    """Records calls; answers each request through `respond(custom_id, params)`
    and yields results in `order(ids)`."""

    def __init__(self, respond=None, order=reversed, statuses=("ended",)):
        self.respond = respond or (lambda custom_id, params: succeeded({"definitions": []}))
        self.order = order
        self.statuses = list(statuses)
        self.created: dict[str, list[dict]] = {}
        self.calls: list[str] = []

    def create(self, *, requests):
        self.calls.append("create")
        batch_id = f"msgbatch_{len(self.created) + 1:02d}"
        self.created[batch_id] = list(requests)
        return NS(id=batch_id, processing_status="in_progress")

    def retrieve(self, batch_id):
        self.calls.append("retrieve")
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        done = len(self.created.get(batch_id, ())) if status == "ended" else 0
        counts = NS(processing=len(self.created.get(batch_id, ())) - done, succeeded=done, errored=0, canceled=0, expired=0)
        return NS(id=batch_id, processing_status=status, request_counts=counts)

    def results(self, batch_id):
        self.calls.append("results")
        sent = {r["custom_id"]: r["params"] for r in self.created[batch_id]}
        for custom_id in self.order(list(sent)):
            result = self.respond(custom_id, sent[custom_id])
            if result is not None:
                yield NS(custom_id=custom_id, result=result)


def fake_client(**kwargs):
    batches = FakeBatches(**kwargs)
    return NS(messages=NS(batches=batches)), batches


def worker(model=HAIKU, **kwargs):
    fake_kwargs = {k: kwargs.pop(k) for k in ("respond", "order", "statuses") if k in kwargs}
    client, batches = fake_client(**fake_kwargs)
    return AnthropicBatchTagger(model, client=client, **kwargs), batches


# -- estimate --------------------------------------------------------------


def test_estimate_counts_requests_and_characters():
    requests = requests_for(3)
    got = estimate(requests)
    user = [len(prompt.render(r)) for r in requests]
    fixed = len(prompt.SYSTEM_PROMPT) + len(json.dumps(prompt.tool_definition(), sort_keys=True))
    assert got == {
        "requests": 3,
        "user_chars": sum(user),
        "largest_user_chars": max(user),
        "fixed_chars_per_request": fixed,
        "total_chars": sum(user) + 3 * fixed,
    }
    json.dumps(got, sort_keys=True)


def test_estimate_of_nothing_is_zero():
    got = estimate(())
    assert got["requests"] == 0 and got["user_chars"] == 0 and got["total_chars"] == 0 and got["largest_user_chars"] == 0


def test_estimate_takes_a_generator():
    requests = requests_for(2)
    assert estimate(r for r in requests) == estimate(requests)


# -- ReplayTagger ----------------------------------------------------------


def test_replay_returns_hits_in_request_order_and_errors_for_misses():
    requests = requests_for(3)
    first, second, third = (r.request_id for r in requests)
    hit1, hit3 = stored(first, {"definitions": []}), stored(third, {"instances": []})
    out = ReplayTagger([hit3, hit1]).tag(requests)
    assert [r.request_id for r in out] == [first, second, third]
    assert out[0] is hit1 and out[2] is hit3  # stored results come back unchanged, old prompt version and all
    miss = out[1]
    assert miss.payload is None and miss.error == "no stored result"
    assert miss.prompt_version == prompt.PROMPT_VERSION and miss.model == tagger.REPLAY_MODEL


def test_replay_returns_only_what_was_asked_for():
    requests = requests_for(3)
    replay = ReplayTagger(stored(r.request_id, {}) for r in requests)
    assert [r.request_id for r in replay.tag(requests[1:2])] == [requests[1].request_id]
    assert replay.tag(()) == ()


def test_replay_reads_a_jsonl_file(tmp_path):
    requests = requests_for(2)
    rows = [stored(requests[0].request_id, {"definitions": [{"term": "Glimmerwalk"}]}), stored(requests[1].request_id, error="expired")]
    path = tmp_path / "raw.jsonl"
    path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n\n", encoding="utf-8")
    for source in (path, str(path)):
        assert ReplayTagger(source).tag(requests) == tuple(rows)


def test_replay_of_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReplayTagger(tmp_path / "absent.jsonl")


def test_replay_prefers_a_later_record_but_never_an_error_over_a_response():
    (request,) = requests_for(1)
    rid = request.request_id
    failed, good, better = stored(rid, error="expired"), stored(rid, {"definitions": []}), stored(rid, {"instances": []})
    assert ReplayTagger([failed, good]).tag([request]) == (good,)
    assert ReplayTagger([good, failed]).tag([request]) == (good,)
    assert ReplayTagger([good, better]).tag([request]) == (better,)
    later_failure = stored(rid, error="errored: api_error")
    assert ReplayTagger([failed, later_failure]).tag([request]) == (later_failure,)


def test_taggers_satisfy_the_protocol():
    assert isinstance(ReplayTagger(()), Tagger)
    assert isinstance(AnthropicBatchTagger(HAIKU, client=object()), Tagger)


# -- AnthropicBatchTagger: construction and request shape -------------------


def test_model_is_required_and_has_no_default():
    with pytest.raises(TypeError):
        AnthropicBatchTagger()
    with pytest.raises(ValueError):
        AnthropicBatchTagger("")
    with pytest.raises(ValueError):
        AnthropicBatchTagger(HAIKU, tool_choice="any")


def test_params_force_the_one_tool():
    request = requests_for(1)[0]
    w, _ = worker(max_tokens=4321)
    params = w.params(request)
    assert set(params) == {"model", "max_tokens", "system", "tools", "tool_choice", "messages"}
    assert params["model"] == HAIKU and params["max_tokens"] == 4321
    assert params["system"] == [{"type": "text", "text": prompt.SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    assert params["tools"] == [{**prompt.tool_definition(), "strict": True}]
    assert params["tool_choice"] == {"type": "tool", "name": prompt.TOOL_NAME, "disable_parallel_tool_use": True}
    assert params["messages"] == [{"role": "user", "content": prompt.render(request)}]
    json.dumps(params)


def test_everything_but_the_user_message_is_identical_across_requests():
    """The cacheable prefix (tools, then system) must be the same bytes for
    every request; only the page differs."""
    w, _ = worker()
    one, two = (w.params(r) for r in requests_for(2))
    assert one["messages"] != two["messages"]
    for key in set(one) - {"messages"}:
        assert json.dumps(one[key], sort_keys=False) == json.dumps(two[key], sort_keys=False)


@pytest.mark.parametrize(
    ("model", "mode"),
    [
        ("claude-haiku-5-5", "forced"),
        ("claude-haiku-4-5", "forced"),
        ("claude-opus-5", "forced"),
        ("claude-sonnet-5", "forced"),
        ("some-future-model", "forced"),
        ("claude-sonnet-5-5", "auto"),
        ("claude-opus-5-5", "auto"),
        ("anthropic.claude-opus-5-5", "auto"),
        ("claude-fable-5-2", "auto"),
    ],
)
def test_tool_choice_follows_what_the_model_accepts(model, mode):
    w, _ = worker(model)
    assert w.tool_choice == mode
    choice = w.params(requests_for(1)[0])["tool_choice"]
    assert choice["disable_parallel_tool_use"] is True
    assert choice["type"] == ("tool" if mode == "forced" else "auto")
    assert ("name" in choice) == (mode == "forced")


def test_an_explicit_tool_choice_wins_over_the_lookup():
    assert worker("claude-sonnet-5-5", tool_choice="forced")[0].tool_choice == "forced"
    assert worker(HAIKU, tool_choice="auto")[0].tool_choice == "auto"


def test_strict_and_effort_are_optional():
    request = requests_for(1)[0]
    loose = worker(strict=False)[0].params(request)
    assert loose["tools"] == [prompt.tool_definition()]
    assert "output_config" not in loose
    assert worker(effort="low")[0].params(request)["output_config"] == {"effort": "low"}


# -- AnthropicBatchTagger: submit ------------------------------------------


def test_submit_sends_one_batch_keyed_by_request_id():
    requests = requests_for(3)
    w, batches = worker()
    batch_id = w.submit(requests)
    assert batch_id == "msgbatch_01" == w.last_batch_id
    assert batches.calls == ["create"]
    sent = batches.created[batch_id]
    assert [r["custom_id"] for r in sent] == [r.request_id for r in requests]
    assert [r["params"] for r in sent] == [w.params(r) for r in requests]
    assert all(set(r) == {"custom_id", "params"} for r in sent)


@pytest.mark.parametrize(
    "bad",
    [
        lambda rs: (),
        lambda rs: (rs[0], rs[0]),
        lambda rs: (rs[0].model_copy(update={"request_id": "my book-p0001"}),),
        lambda rs: (rs[0].model_copy(update={"request_id": "b" * 65}),),
        lambda rs: (rs[0].model_copy(update={"request_id": "#/texts/1"}),),
    ],
)
def test_submit_checks_ids_before_any_call(bad):
    w, batches = worker()
    with pytest.raises(ValueError):
        w.submit(bad(requests_for(2)))
    assert batches.calls == []
    assert w.last_batch_id is None


# -- AnthropicBatchTagger: status and collect -------------------------------


def test_status_reports_progress_and_only_says_ended_when_ended():
    requests = requests_for(2)
    w, _ = worker(statuses=("in_progress", "canceling", "ended"))
    batch_id = w.submit(requests)
    running, canceling, done = w.status(batch_id), w.status(batch_id), w.status(batch_id)
    assert (running.processing_status, running.ended, running.processing) == ("in_progress", False, 2)
    assert not canceling.ended
    assert (done.processing_status, done.ended, done.succeeded, done.processing) == ("ended", True, 2, 0)
    assert done.batch_id == batch_id
    assert "ended" not in str(running) and "ended" not in str(canceling)
    assert str(done).startswith("ended")


def test_collect_returns_request_order_whatever_order_the_api_yields():
    requests = requests_for(4)
    ids = [r.request_id for r in requests]
    payloads = {rid: {"definitions": [], "instances": [{"term": f"Brindle {i}"}]} for i, rid in enumerate(ids)}
    for order in (reversed, lambda xs: xs[2:] + xs[:2], sorted):
        w, _ = worker(respond=lambda rid, params: succeeded(payloads[rid]), order=order)
        out = w.collect(w.submit(requests))
        assert [r.request_id for r in out] == ids
        assert [r.payload for r in out] == [payloads[rid] for rid in ids]
        assert all(r.error is None and r.prompt_version == prompt.PROMPT_VERSION for r in out)
        assert all(r.model == "served-model" for r in out)


def test_collect_stores_the_tool_input_exactly_as_received():
    """No validation and no tidying here: an input that PageTags would
    reshape or reject is still stored as it came. verify.py decides."""
    (request,) = requests_for(1)
    odd = {
        "definitions": [{"term": "Glimmerwalk", "block_ids": "#/texts/0", "confidence": 0.9}],
        "unknown_key": [1, 2.5, None, True],
        "block_roles": [{"block_id": "#/texts/1", "role": "verdict"}],
    }
    w, _ = worker(respond=lambda rid, params: succeeded(odd))
    (raw,) = w.collect(w.submit([request]))
    assert raw.error is None
    assert raw.payload == odd
    assert raw.payload is not odd
    assert json.dumps(raw.payload, sort_keys=True) == json.dumps(odd, sort_keys=True)


def test_collect_finds_the_tool_call_after_thinking_and_text_blocks():
    (request,) = requests_for(1)
    payload = {"instances": []}
    content = [NS(type="thinking", thinking="", signature="sig"), NS(type="text", text="Recording."), tool_use(payload)]
    w, _ = worker(respond=lambda rid, params: NS(type="succeeded", message=message(content)))
    (raw,) = w.collect(w.submit([request]))
    assert raw.payload == payload and raw.error is None


def test_collect_reads_plain_mappings_too():
    (request,) = requests_for(1)
    as_dict = {
        "type": "succeeded",
        "message": {
            "model": "served-model",
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": prompt.TOOL_NAME, "input": {"definitions": []}}],
        },
    }
    w, _ = worker(respond=lambda rid, params: as_dict)
    (raw,) = w.collect(w.submit([request]))
    assert raw.payload == {"definitions": []} and raw.model == "served-model"


FULL = {"definitions": [{"term": "Glimmerwalk", "block_ids": ["#/texts/0"], "quote": "Glimmerwalk"}]}

FAILURES = {
    "errored_nested": (
        NS(type="errored", error=NS(type="error", error=NS(type="invalid_request_error", message="tool_choice: not supported"))),
        "errored: invalid_request_error: tool_choice: not supported",
    ),
    "errored_flat": (NS(type="errored", error=NS(type="api_error", message="overloaded")), "errored: api_error: overloaded"),
    "errored_bare": (NS(type="errored", error=None), "errored: unknown"),
    "expired": (NS(type="expired"), "expired"),
    "canceled": (NS(type="canceled"), "canceled"),
    "unknown_type": (NS(type="mislaid"), "unknown result type: mislaid"),
    "cut_off_mid_input": (succeeded(FULL, stop_reason="max_tokens"), "stop_reason: max_tokens"),
    "refused": (
        NS(type="succeeded", message=message([], stop_reason="refusal", stop_details=NS(type="refusal", category="general_harms"))),
        "stop_reason: refusal (general_harms)",
    ),
    "refused_mid_call": (succeeded(FULL, stop_reason="refusal", stop_details=None), "stop_reason: refusal"),
    "answered_in_prose": (
        NS(type="succeeded", message=message([NS(type="text", text="Nothing here.")], stop_reason="end_turn")),
        "stop_reason: end_turn",
    ),
    "no_tool_block": (NS(type="succeeded", message=message([NS(type="text", text="...")])), "no tool call"),
    "two_calls": (NS(type="succeeded", message=message([tool_use(FULL), tool_use({})])), "multiple tool calls: 2"),
    "wrong_tool": (NS(type="succeeded", message=message([tool_use(FULL, name="grade_page")])), "unexpected tool: grade_page"),
    "input_is_a_string": (succeeded(json.dumps(FULL)), "malformed tool input: str"),
    "input_is_a_list": (succeeded([FULL]), "malformed tool input: list"),
    "input_is_missing": (succeeded(None), "malformed tool input: NoneType"),
    "input_not_json": (succeeded({"definitions": {1, 2}}), "malformed tool input: not JSON"),
}


@pytest.mark.parametrize("case", sorted(FAILURES))
def test_a_result_that_did_not_arrive_whole_is_an_error_never_a_guess(case):
    result, expected = FAILURES[case]
    (request,) = requests_for(1)
    w, _ = worker(respond=lambda rid, params: result)
    (raw,) = w.collect(w.submit([request]))
    assert raw.request_id == request.request_id
    assert raw.payload is None
    assert raw.error == expected
    assert raw.prompt_version == prompt.PROMPT_VERSION


def test_error_detail_is_bounded():
    (request,) = requests_for(1)
    noisy = NS(type="errored", error=NS(type="error", error=NS(type="api_error", message="x" * 5000)))
    w, _ = worker(respond=lambda rid, params: noisy)
    (raw,) = w.collect(w.submit([request]))
    assert len(raw.error) <= 200


def test_one_bad_result_does_not_disturb_its_neighbours():
    requests = requests_for(3)
    ids = [r.request_id for r in requests]

    def respond(rid, params):
        return NS(type="expired") if rid == ids[1] else succeeded({"instances": [{"term": rid}]})

    w, _ = worker(respond=respond)
    out = w.collect(w.submit(requests))
    assert [r.request_id for r in out] == ids
    assert [r.error for r in out] == [None, "expired", None]
    assert out[0].payload == {"instances": [{"term": ids[0]}]} and out[1].payload is None


def test_a_request_the_batch_never_answered_becomes_an_error_row():
    requests = requests_for(3)
    ids = [r.request_id for r in requests]
    w, _ = worker(respond=lambda rid, params: None if rid == ids[2] else succeeded({}))
    out = w.collect(w.submit(requests))
    assert [r.request_id for r in out] == ids
    assert (out[2].payload, out[2].error, out[2].model) == (None, "missing from batch results", HAIKU)
    assert out[0].payload == {} and out[0].error is None


def test_collect_is_resumable_from_another_process():
    """A tagger that did not submit the batch still collects it: in the order
    of the requests it is handed, else by ascending request id."""
    requests = requests_for(3)
    ids = [r.request_id for r in requests]
    submitter, batches = worker()
    batch_id = submitter.submit(requests)

    fresh = AnthropicBatchTagger(HAIKU, client=NS(messages=NS(batches=batches)))
    assert [r.request_id for r in fresh.collect(batch_id)] == sorted(ids)
    shuffled = (requests[2], requests[0])
    assert [r.request_id for r in fresh.collect(batch_id, shuffled)] == [ids[2], ids[0]]
    assert fresh.collect(batch_id) == fresh.collect(batch_id)  # repeatable


def test_collect_refuses_a_batch_that_is_still_processing():
    requests = requests_for(2)
    w, batches = worker(statuses=("in_progress",))
    batch_id = w.submit(requests)
    with pytest.raises(BatchNotEnded):
        w.collect(batch_id)
    assert "results" not in batches.calls


# -- AnthropicBatchTagger: tag ---------------------------------------------


def test_tag_submits_waits_and_collects_in_request_order():
    requests = requests_for(3)
    ids = [r.request_id for r in requests]
    naps: list[float] = []
    w, batches = worker(
        respond=lambda rid, params: succeeded({"instances": [{"term": rid}]}),
        statuses=("in_progress", "in_progress", "ended"),
        poll_seconds=7.5,
        sleep=naps.append,
    )
    out = w.tag(requests)
    assert naps == [7.5, 7.5]
    assert batches.calls == ["create", "retrieve", "retrieve", "retrieve", "retrieve", "results"]
    assert [r.request_id for r in out] == ids
    assert [r.payload for r in out] == [{"instances": [{"term": rid}]} for rid in ids]


def test_tag_of_nothing_makes_no_call():
    w, batches = worker()
    assert w.tag(()) == ()
    assert batches.calls == []


def test_tagged_payloads_parse_as_page_tags_and_replay_identically():
    """The offline loop the other stages rely on: tag once, store, replay."""
    requests = requests_for(2)

    def respond(rid, params):
        cited = next(r for r in requests if r.request_id == rid).blocks
        return succeeded(
            {
                "definitions": [{"term": "Glimmerwalk", "block_ids": [b.id for b in cited], "quote": "may cross one span"}],
                "block_roles": [{"block_id": cited[1].id, "role": "definition"}],
            }
        )

    w, _ = worker(respond=respond, sleep=lambda s: None)
    raws = w.tag(requests)
    for request, raw in zip(requests, raws):
        tags = PageTags.model_validate(raw.payload)
        assert tags.definitions[0].block_ids == [b.id for b in request.blocks]
    rehydrated = [RawTagResult.model_validate_json(r.model_dump_json()) for r in raws]
    assert ReplayTagger(rehydrated).tag(requests) == raws


# -- lazy SDK import -------------------------------------------------------


def test_package_imports_and_replays_with_the_sdk_absent():
    code = """
import sys
sys.modules["anthropic"] = None  # any import of the SDK now raises ImportError
from ttrpg_extract import prompt, tagger
assert "anthropic" not in {name.split(".")[0] for name, mod in sys.modules.items() if mod is not None}
assert tagger.ReplayTagger(()).tag(()) == ()
assert tagger.estimate(())["requests"] == 0
worker = tagger.AnthropicBatchTagger("some-model")  # constructing needs no SDK
try:
    worker.status("msgbatch_x")
except ImportError as exc:
    assert "ttrpg-extract[tag]" in str(exc)
    print("LAZY-OK")
"""
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "LAZY-OK"


def test_the_sdk_is_not_imported_at_module_level():
    source = Path(tagger.__file__).read_text(encoding="utf-8")
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert top_level and not any("anthropic" in line for line in top_level)


def test_default_client_is_the_zero_argument_sdk_client(monkeypatch):
    """With no client injected, the SDK's own client is built on first use,
    with no arguments: credentials are the SDK's business, not this module's."""
    built = []
    _, batches = fake_client()

    class Anthropic:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))
            self.messages = NS(batches=batches)

    module = types.ModuleType("anthropic")
    module.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)

    w = AnthropicBatchTagger(HAIKU)
    assert built == []
    batch_id = w.submit(requests_for(1))
    w.status(batch_id)
    assert built == [((), {})]
    assert batches.calls == ["create", "retrieve"]



def _sdk_stub(monkeypatch):
    built = []
    _, batches = fake_client()

    class Anthropic:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))
            self.messages = NS(batches=batches)

    module = types.ModuleType("anthropic")
    module.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return built


def test_the_key_file_supplies_the_key_when_the_environment_names_none(monkeypatch, tmp_path):
    held = tmp_path / "key.txt"
    held.write_text("not-a-real-key\n", encoding="utf-8")
    monkeypatch.setenv("TTRPG_EXTRACT_KEY_FILE", str(held))
    built = _sdk_stub(monkeypatch)
    AnthropicBatchTagger(HAIKU).submit(requests_for(1))
    assert built == [((), {"api_key": "not-a-real-key"})]


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"])
def test_a_credential_in_the_environment_outranks_the_key_file(monkeypatch, tmp_path, name):
    held = tmp_path / "key.txt"
    held.write_text("not-a-real-key\n", encoding="utf-8")
    monkeypatch.setenv("TTRPG_EXTRACT_KEY_FILE", str(held))
    monkeypatch.setenv(name, "from-the-environment")
    built = _sdk_stub(monkeypatch)
    AnthropicBatchTagger(HAIKU).submit(requests_for(1))
    assert built == [((), {})]


# -- another kind of request -----------------------------------------------


def test_a_tagger_given_another_spec_sends_and_reads_that_request_only():
    from ttrpg_extract import modelparts

    b = BookBuilder()
    b.heading("Glimmerwalk")
    block = b.text("A warden who knows glimmerwalk may cross one span of mist each round.")
    built = b.build()
    requests = modelparts.build_requests(Calibration(built, profile_for(built)))
    spec = modelparts.spec()
    part = {"block_id": block.id, "role": "term", "quote": "glimmerwalk"}

    def respond(custom_id, params):
        return succeeded({"parts": [part]}) if params["tools"][0]["name"] == modelparts.TOOL_NAME else None

    client, batches = fake_client(respond=respond)
    tagger_ = AnthropicBatchTagger(HAIKU, client=client, spec=spec)
    params = tagger_.params(requests[0])
    assert params["system"][0]["text"] == modelparts.SYSTEM_PROMPT != prompt.SYSTEM_PROMPT
    assert [t["name"] for t in params["tools"]] == [modelparts.TOOL_NAME]
    assert params["tool_choice"]["name"] == modelparts.TOOL_NAME
    assert params["messages"][0]["content"] == modelparts.render(requests[0])
    # A call of the tag tool is not an answer to this request.
    (raw,) = tagger_.tag(requests)
    assert raw.error == f"unexpected tool: {prompt.TOOL_NAME}" and raw.prompt_version == modelparts.PROMPT_VERSION

    def right_tool(custom_id, params):
        return NS(type="succeeded", message=message([tool_use({"parts": [part]}, name=modelparts.TOOL_NAME)]))

    client, _ = fake_client(respond=right_tool)
    (raw,) = AnthropicBatchTagger(HAIKU, client=client, spec=spec).tag(requests)
    assert raw.error is None and raw.payload == {"parts": [part]} and raw.prompt_version == modelparts.PROMPT_VERSION
    assert estimate(requests, spec)["fixed_chars_per_request"] == len(modelparts.SYSTEM_PROMPT) + len(
        json.dumps(modelparts.tool_definition(), sort_keys=True)
    )
    # The default is the tag request, unchanged.
    assert AnthropicBatchTagger(HAIKU, client=client).params(requests[0])["tools"][0]["name"] == prompt.TOOL_NAME


def test_collect_sums_the_token_counts_the_api_reported():
    requests = requests_for(3)

    def respond(rid, params):
        if rid == requests[2].request_id:
            return NS(type="errored", error=NS(type="invalid_request_error", message="bad"))
        return succeeded({"instances": []}, usage=NS(input_tokens=100, output_tokens=7, cache_read_input_tokens=None))

    w, _ = worker(respond=respond)
    assert w.last_usage == {}
    w.collect(w.submit(requests))
    assert w.last_usage == {
        "input_tokens": 200,
        "output_tokens": 14,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


class _Refusal(Exception):
    status_code = 401

    def __str__(self):
        return "the body of the response, which may echo what was sent"


@pytest.mark.parametrize("method, did_not", [("create", "nothing was submitted"), ("retrieve", "the batch was not read"), ("results", "nothing was collected")])
def test_a_key_the_api_does_not_accept_is_said_plainly_and_holds_no_response_text(method, did_not):
    from ttrpg_extract.tagger import KeyRefusedError

    tagger, batches = worker(statuses=["ended"])
    requests = requests_for(1)
    batch_id = tagger.submit(requests)

    def refuse(*args, **kwargs):
        raise _Refusal()

    setattr(batches, method, refuse)
    call = {"create": lambda: tagger.submit(requests), "retrieve": lambda: tagger.status(batch_id), "results": lambda: tagger.collect(batch_id, requests)}[method]
    with pytest.raises(KeyRefusedError) as caught:
        call()
    said = str(caught.value)
    assert "HTTP 401" in said and did_not in said and "body of the response" not in said


def test_an_error_that_is_no_refused_key_is_raised_as_it_came():
    tagger, batches = worker()

    class Busy(Exception):
        status_code = 529

    def busy(*args, **kwargs):
        raise Busy()

    batches.create = busy
    with pytest.raises(Busy):
        tagger.submit(requests_for(1))


# -- local endpoints: OpenAI-compatible chat completions --------------------


class FakeServers:
    """Stand-in for the HTTP transport: each endpoint answers from `script`,
    a function (endpoint, body) -> response dict, or raises."""

    def __init__(self, script, models=None, down=()):
        self.script = script
        self.models = models or {}
        self.down = set(down)
        self.posts: list[tuple[str, dict]] = []

    def __call__(self, method, url, body, timeout):
        endpoint = url.rsplit("/", 2)[0] if url.endswith("/chat/completions") else url.rsplit("/", 1)[0]
        if endpoint in self.down:
            raise tagger.EndpointDown(f"{endpoint}: refused")
        if method == "GET":
            return {"data": [{"id": m} for m in self.models.get(endpoint, ("local-model",))]}
        self.posts.append((endpoint, body))
        return self.script(endpoint, body)


def completion(payload, *, finish="stop", prompt_tokens=10_000, completion_tokens=50, model="local-model"):
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "model": model,
        "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def local(http, endpoints=("http://a/v1",), **kw):
    return tagger.OpenAICompatTagger("local-model", endpoints, http=http, **kw)


def test_local_tagger_satisfies_the_protocol_and_needs_a_model_and_an_endpoint():
    assert isinstance(local(FakeServers(lambda e, b: completion({}))), Tagger)
    with pytest.raises(ValueError, match="model"):
        tagger.OpenAICompatTagger("", ["http://a/v1"])
    with pytest.raises(ValueError, match="endpoint"):
        tagger.OpenAICompatTagger("m", [" "])
    with pytest.raises(ValueError, match="twice"):
        tagger.OpenAICompatTagger("m", ["http://a/v1", "http://a/v1/"])


def test_local_params_send_the_tool_schema_as_a_json_schema_and_no_anthropic_fields():
    reqs = requests_for(1)
    body = local(FakeServers(lambda e, b: completion({}))).params(reqs[0])
    assert body["response_format"]["json_schema"]["schema"] == prompt.tool_definition()["input_schema"]
    assert body["messages"][0]["content"].startswith(prompt.SYSTEM_PROMPT)
    assert body["messages"][1]["content"] == prompt.render(reqs[0])
    assert not {"tools", "tool_choice", "system", "output_config"} & set(body)


def test_local_tag_returns_request_order_and_stamps_its_own_version():
    reqs = requests_for(3)
    servers = FakeServers(lambda e, b: completion({"definitions": []}))
    raws = local(servers).tag(reqs)
    assert [r.request_id for r in raws] == [r.request_id for r in reqs]
    assert all(r.error is None and r.payload == {"definitions": []} for r in raws)
    assert all(r.prompt_version == prompt.PROMPT_VERSION + tagger.JSON_SUFFIX for r in raws)


def test_local_tag_spreads_pages_over_endpoints_and_sums_tokens():
    reqs = requests_for(6)
    servers = FakeServers(lambda e, b: completion({}, prompt_tokens=1000, completion_tokens=7))
    worker = local(servers, endpoints=("http://a/v1", "http://b/v1"), workers_per_endpoint=2)
    raws = worker.tag(reqs)
    assert len(raws) == 6 and sum(worker.answered_by.values()) == 6
    assert worker.last_usage == {"input_tokens": 6000, "output_tokens": 42}


def test_an_endpoint_that_goes_down_hands_its_page_back_to_the_others():
    reqs = requests_for(4)
    import time

    def slow(endpoint, body):  # a page is still queued when b first asks
        time.sleep(0.2)
        return completion({})

    servers = FakeServers(slow, down={"http://b/v1"})
    worker = local(servers, endpoints=("http://a/v1", "http://b/v1"))
    raws = worker.tag(reqs)
    assert all(r.error is None for r in raws)
    assert worker.answered_by == {"http://a/v1": 4} and "http://b/v1" in worker.down


def test_when_every_endpoint_is_down_the_pages_become_error_rows():
    reqs = requests_for(2)
    raws = local(FakeServers(lambda e, b: completion({}), down={"http://a/v1"})).tag(reqs)
    assert [r.error for r in raws] == ["no endpoint reachable"] * 2


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (completion({}, finish="length"), "finish_reason: length"),
        (completion("not json"), "content is not JSON"),
        (completion("[1, 2]"), "content is JSON but not an object"),
        (completion({}, prompt_tokens=0), "no prompt token count"),
        (completion({}, prompt_tokens=3), "prompt truncated"),
        ({"model": "m", "choices": []}, "expected one choice"),
    ],
)
def test_a_local_response_that_did_not_arrive_whole_is_an_error_never_a_guess(response, error):
    raws = local(FakeServers(lambda e, b: response)).tag(requests_for(1))
    assert raws[0].payload is None and raws[0].error.startswith(error)


def test_an_http_error_status_is_an_error_row_and_the_endpoint_stays_in_use():
    calls = []

    def script(endpoint, body):
        calls.append(1)
        if len(calls) == 1:
            raise tagger.LocalHTTPError(400, "the request exceeds the available context size")
        return completion({})

    worker = local(FakeServers(script))
    raws = worker.tag(requests_for(2))
    assert raws[0].error.startswith("http 400") and raws[1].error is None
    assert not worker.down


def test_probe_names_endpoints_that_do_not_serve_the_model():
    servers = FakeServers(lambda e, b: completion({}), models={"http://b/v1": ("other",)}, down={"http://c/v1"})
    found = local(servers, endpoints=("http://a/v1", "http://b/v1", "http://c/v1")).probe()
    assert found["http://a/v1"] is None
    assert "not local-model" in found["http://b/v1"] and "refused" in found["http://c/v1"]


def test_on_result_sees_every_result_as_it_arrives():
    seen = []
    local(FakeServers(lambda e, b: completion({}))).tag(requests_for(3), on_result=seen.append)
    assert len(seen) == 3


def test_a_page_that_times_out_is_an_error_row_and_the_endpoint_stays_in_use():
    calls = []

    def script(endpoint, body):
        calls.append(1)
        if len(calls) == 1:
            raise tagger.RequestTimedOut("no answer in 900s")
        return completion({})

    worker = local(FakeServers(script))
    raws = worker.tag(requests_for(3))
    assert raws[0].error == "no answer in 900s" and all(r.error is None for r in raws[1:])
    assert not worker.down


def test_the_relative_gate_catches_a_cut_the_absolute_gate_lets_through():
    reqs = requests_for(7)
    worker = local(FakeServers(lambda e, b: completion({})))
    sent = [sum(len(m["content"]) for m in worker.params(r)["messages"]) for r in reqs]
    # Six pages at four characters a token; the seventh lost a third of its prompt.
    tokens = [s // 4 for s in sent[:6]] + [int(sent[6] / 4 * 2 / 3)]
    assert tokens[6] * tagger.MAX_CHARS_PER_TOKEN >= sent[6]  # the absolute gate passes it
    answers = iter(tokens)
    raws = local(FakeServers(lambda e, b: completion({}, prompt_tokens=next(answers)))).tag(reqs)
    assert all(r.error is None for r in raws[:6])
    assert raws[6].payload is None and raws[6].error.startswith("prompt likely truncated")


def test_the_default_transport_speaks_http(tmp_path):
    import http.server
    import socket
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self._send(200, {"data": [{"id": "local-model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("slow"):
                import time

                time.sleep(1.0)
            if body.get("bad"):
                self._send(400, {"error": "the request exceeds the available context size"})
            else:
                self._send(200, {"echo": body, "auth": self.headers.get("Authorization")})

        def _send(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        call = tagger.urllib_http("k")
        assert call("GET", f"{base}/models", None, 5)["data"][0]["id"] == "local-model"
        answer = call("POST", f"{base}/chat/completions", {"x": 1}, 5)
        assert answer["echo"] == {"x": 1} and answer["auth"] == "Bearer k"
        with pytest.raises(tagger.LocalHTTPError, match="http 400"):
            call("POST", f"{base}/chat/completions", {"bad": True}, 5)
        with pytest.raises(tagger.RequestTimedOut):
            call("POST", f"{base}/chat/completions", {"slow": True}, 0.2)
    finally:
        server.shutdown()
        server.server_close()
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    with pytest.raises(tagger.EndpointDown):
        tagger.urllib_http()("GET", f"http://127.0.0.1:{free}/v1/models", None, 5)
