"""The command line, driven end to end on a synthetic book with stored responses."""

import os

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import cli, paths, prompt, store
from ttrpg_extract.models import PageRequest, RawTagResult


@pytest.fixture
def data(tmp_path):
    """A data directory holding one extracted, profiled synthetic book."""
    b = BookBuilder()
    h = b.heading("Tumbling")
    body = b.text("Tumbling lets a walker roll past one foe each round without drawing a blow.")
    b.table([["Roll", "Result"], ["1", "Slip"]])
    stray = b.text("The old road runs north from here to the salt marsh.")
    b.page_turn()
    b.text("A second page of invented prose that nothing claims at all.")
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book))
    return tmp_path, h, body, stray


def run(root, *argv) -> int:
    return cli.main(["--data-dir", str(root), *argv])


def store_responses(root, h, body) -> None:
    version = prompt.PROMPT_VERSION
    requests = store.read_jsonl(paths.tags_dir(root, "synth", version) / "requests.jsonl", PageRequest)
    payloads = {
        requests[0].request_id: {
            "definitions": [{"term": "Tumbling", "block_ids": [h.id, body.id], "quote": "roll past one foe each round"}]
        }
    }
    raws = [
        RawTagResult(request_id=r.request_id, prompt_version=version, model="synthetic", payload=payloads.get(r.request_id, {}))
        for r in requests
    ]
    store.write_jsonl(paths.tags_dir(root, "synth", version) / "raw.jsonl", raws)


def test_a_data_directory_inside_the_repository_is_refused(capsys):
    assert cli.main(["--data-dir", str(paths.REPO_ROOT / "data"), "tables", "--book", "synth"]) == cli.EXIT_REFUSED
    assert "outside the repository" in capsys.readouterr().out


def test_extract_saves_the_extraction_and_how_it_was_run(tmp_path, monkeypatch, capsys):
    """The command run whole on a stubbed conversion. A name the module never
    imported shows only after the conversion, whose result is then lost."""
    import json

    from ttrpg_extract import extract

    b = BookBuilder()
    b.heading("Tumbling")
    b.text("Tumbling lets a walker roll past one foe each round without drawing a blow.")
    book = b.build()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: book.fingerprint)
    monkeypatch.setattr(extract, "convert_isolated", lambda pdf, scratch, pages=None, device="auto": {})
    monkeypatch.setattr(extract, "blocks_from_docling", lambda doc, alias, fingerprint, version: book)
    monkeypatch.setattr(extract, "extraction_report", lambda blocks, doc=None: {"blocks": len(blocks.blocks)})
    assert run(tmp_path, "extract", str(tmp_path / "absent.pdf"), "--book", "synth") == cli.EXIT_OK
    ran = json.loads((paths.book_dir(tmp_path, "synth") / "extraction-run.json").read_text(encoding="utf-8"))
    assert ran["host"] and ran["extraction"] == book.extraction_id
    assert "extracted synth" in capsys.readouterr().out


def test_requests_refuses_to_pick_pages_for_you(data, capsys):
    root, *_ = data
    assert run(root, "requests", "--book", "synth") == cli.EXIT_REFUSED
    assert "--all" in capsys.readouterr().out


def test_requests_then_build_then_search(data, capsys):
    root, h, body, stray = data
    assert run(root, "requests", "--book", "synth", "--all") == cli.EXIT_OK
    assert "2 request(s)" in capsys.readouterr().out
    store_responses(root, h, body)

    # First build: no ledger yet, so the findings become the known set.
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "kept 1 of 1" in out and "index written: 2 entries" in out and "ledger recorded" in out
    assert "salt marsh" not in out  # structural output only

    ledger = store.load_ledger(root, "synth")
    assert stray.id in ledger.known["residue"]

    # Second build: same findings, all known, nothing new.
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK

    assert run(root, "search", "--book", "synth", "tumbling foe") == cli.EXIT_OK
    assert "Tumbling" in capsys.readouterr().out

    assert run(root, "tables", "--book", "synth") == cli.EXIT_OK
    assert "2 x 2" in capsys.readouterr().out


def test_a_new_defect_fails_the_build_and_names_it(data, capsys):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    run(root, "build", "--book", "synth")

    # Forget one known finding: the same defect is now new.
    ledger = store.load_ledger(root, "synth")
    forgotten = ledger.known["residue"][0]
    store.save_ledger(root, ledger.model_copy(update={"known": {**ledger.known, "residue": ledger.known["residue"][1:]}}))
    capsys.readouterr()

    assert run(root, "build", "--book", "synth") == cli.EXIT_GATE
    out = capsys.readouterr().out
    assert "nothing was written" in out and forgotten in out

    assert run(root, "build", "--book", "synth", "--accept-ledger") == cli.EXIT_OK


def test_tag_does_not_spend_without_being_told_to(data, capsys):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--pages", "1")
    capsys.readouterr()
    assert run(root, "tag", "--book", "synth", "--model", "some-model") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "--yes-spend" in out and "1 page(s)" in out
    assert not (paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "batch.json").exists()


def test_profile_relearn_keeps_what_a_person_authored(data, capsys):
    from ttrpg_extract.models import BlockOverride

    root, h, _, stray = data
    authored = store.load_profile(root, "synth").model_copy(
        update={"folio_offset": 2, "overrides": (BlockOverride(block_id=stray.id, action="skip", reason="flavour text"),)}
    )
    store.save_profile(root, authored)

    assert run(root, "profile", "--book", "synth") == cli.EXIT_REFUSED
    assert run(root, "profile", "--book", "synth", "--relearn") == cli.EXIT_OK
    kept = store.load_profile(root, "synth")
    assert kept.folio_offset == 2 and kept.overrides == authored.overrides


def test_profile_relearn_keeps_every_ruling_and_learns_the_printed_offset(tmp_path, capsys):
    b = BookBuilder()
    texts = []
    for page in range(1, 5):
        if page > 1:
            b.page_turn()
        texts.append(b.text("A roller who vaults a gribble wall lands on the far side and may tumble on at once."))
        b.footer(str(page + 6))
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    assert run(tmp_path, "profile", "--book", "synth") == cli.EXIT_OK
    learned = store.load_profile(tmp_path, "synth")
    assert learned.folio_offset == -6, "page 1 prints 7"
    ruled = learned.model_copy(update={"folio_offset": 0, "glyph_letters": {"U+01A9": "tt"}, "leader_run": 4, "unread_pages": {2: "contents"}, "apart_ids": (texts[1].id,)})
    store.save_profile(tmp_path, ruled)
    assert run(tmp_path, "profile", "--book", "synth", "--relearn") == cli.EXIT_OK
    assert store.load_profile(tmp_path, "synth") == ruled.model_copy(update={"folio_offset": -6})
    assert run(tmp_path, "profile", "--book", "synth", "--folio-offset", "3") == cli.EXIT_OK
    assert store.load_profile(tmp_path, "synth") == ruled.model_copy(update={"folio_offset": 3}) and "0 -> 3" not in capsys.readouterr().out


def test_profile_rules_the_field_lines_of_named_pages_to_be_body_and_learns_nothing(tmp_path, capsys):
    from ttrpg_extract import gates

    b = BookBuilder()
    prose = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others."
    fields = []
    for page in range(2):
        if page:
            b.page_turn()
        b.text(prose)
        block = b.add("Hop Rate: 3 gribbles", "text", height=11.0)
        box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
        b.blocks[-1] = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})
        fields.append(b.blocks[-1])
        b.text(prose)
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book, folio_offset=3))
    before = store.load_profile(tmp_path, "synth")
    assert len(gates.gate_labels(cli._calibration(tmp_path, "synth")).findings) == 2

    assert run(tmp_path, "profile", "--book", "synth", "--fields-as-body", "9") == cli.EXIT_REFUSED
    assert run(tmp_path, "profile", "--book", "synth", "--fields-as-body", "1", "--relearn") == cli.EXIT_REFUSED
    assert store.load_profile(tmp_path, "synth") == before

    capsys.readouterr()
    assert run(tmp_path, "profile", "--book", "synth", "--fields-as-body", "1") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "1 line(s) on 1 page(s) ruled to be body text: p1 x1" in out and "still lists 1 line(s) on 1 other page(s)" in out
    assert "Hop Rate" not in out  # structural: no words of the book
    after = store.load_profile(tmp_path, "synth")
    assert [(o.block_id, o.action) for o in after.overrides] == [(fields[0].id, "body")]
    assert after.model_copy(update={"overrides": ()}) == before  # nothing else was learned again or changed
    cal = cli._calibration(tmp_path, "synth")
    assert [f.key for f in gates.gate_labels(cal).findings] == [fields[1].id]
    assert cal.kind(fields[0]) == "body" and cal.kind(fields[1]) == "section_heading"


def test_parse_pages():
    assert cli._parse_pages("3,7-9") == (3, 7, 8, 9)
    assert cli._parse_pages(None) is None


def test_a_re_extraction_strands_what_was_stored_for_the_old_one(data, capsys):
    from ttrpg_extract.models import BlockOverride

    root, h, body, stray = data
    assert run(root, "profile", "--book", "synth", "--relearn") == cli.EXIT_OK
    ruling = BlockOverride(block_id=stray.id, action="skip", reason="an aside")
    store.save_profile(root, store.load_profile(root, "synth").model_copy(update={"overrides": (ruling,)}))
    assert run(root, "requests", "--book", "synth", "--all") == cli.EXIT_OK
    store_responses(root, h, body)
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK

    # The same book read again: same ids, other text behind them.
    b = BookBuilder()
    b.heading("Vaulting")
    b.text("Vaulting lets a walker clear a low wall in one bound.")
    b.text("A walker who vaults ends the round on the far side.")
    b.text("The salt marsh floods each spring and the road is lost.")
    b.page_turn()
    b.text("A second page of other invented prose that nothing claims.")
    store.save_extraction(root, "synth", {}, b.build(), replace=True)
    capsys.readouterr()

    assert run(root, "build", "--book", "synth") == cli.EXIT_REFUSED
    assert "learn the profile again" in capsys.readouterr().out
    assert run(root, "profile", "--book", "synth", "--relearn") == cli.EXIT_OK
    assert "left behind" in (said := capsys.readouterr().out) and "1 overrides" in said and "0 of its" in said
    assert store.load_profile(root, "synth").overrides == ()
    assert run(root, "build", "--book", "synth") == cli.EXIT_REFUSED
    assert "another extraction" in capsys.readouterr().out


def test_a_build_of_some_pages_never_removes_what_the_ledger_knows(data, capsys):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK
    whole = store.load_ledger(root, "synth")
    assert whole.extraction and len(whole.known["residue"]) >= 2

    # Tag page 1 alone: page 2's known residue did not occur, and cannot have.
    assert run(root, "requests", "--book", "synth", "--pages", "1") == cli.EXIT_OK
    store_responses(root, h, body)
    capsys.readouterr()
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK
    assert "left as it is" in capsys.readouterr().out
    assert store.load_ledger(root, "synth") == whole
    assert run(root, "build", "--book", "synth", "--accept-ledger") == cli.EXIT_OK
    assert store.load_ledger(root, "synth") == whole

    # The whole book again: nothing is new.
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK


class _FakeTagger:
    made: list = []

    def __init__(self, model, *, effort=None, spec=None, max_tokens=None):
        self.model, self.effort = model, effort
        _FakeTagger.made.append(self)

    def submit(self, requests):
        return "batch-synthetic"

    def status(self, batch_id):
        from ttrpg_extract.tagger import BatchStatus

        return BatchStatus(batch_id=batch_id, processing_status="ended")

    def collect(self, batch_id, requests):
        return [
            RawTagResult(request_id=r.request_id, prompt_version=prompt.PROMPT_VERSION, model=self.model, payload={})
            for r in requests
        ]


def test_tag_says_and_stores_what_a_collected_batch_spent(data, capsys, monkeypatch):
    from ttrpg_extract import tagger

    class Counting(_FakeTagger):
        last_usage = {"input_tokens": 120, "output_tokens": 30}

    root, *_ = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", Counting)
    tag = ("tag", "--book", "synth", "--model", "some-model")
    run(root, "requests", "--book", "synth", "--all")
    assert run(root, *tag, "--yes-spend") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, *tag, "--collect") == cli.EXIT_OK
    assert "120 input_tokens, 30 output_tokens" in capsys.readouterr().out
    batch = store.read_json(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "batch.json")
    assert batch["usage"] == {"input_tokens": 120, "output_tokens": 30} and batch["collected_sha"] == batch["requests_sha"]


@pytest.mark.parametrize("flags, effort", [((), None), (("--effort", "high"), "high")])
def test_tag_passes_effort_to_the_tagger_and_records_it(data, capsys, monkeypatch, flags, effort):
    from ttrpg_extract import tagger

    root, *_ = data
    run(root, "requests", "--book", "synth", "--pages", "1")
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeTagger)
    _FakeTagger.made.clear()
    assert run(root, "tag", "--book", "synth", "--model", "some-model", "--yes-spend", *flags) == cli.EXIT_OK
    assert [t.effort for t in _FakeTagger.made] == [effort]
    batch = store.read_json(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "batch.json")
    sha = batch.pop("requests_sha")
    assert len(sha) == 64 and sha == store.jsonl_digest(
        store.read_jsonl(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest)
    )
    assert batch == {"batch_id": "batch-synthetic", "model": "some-model", "effort": effort, "max_tokens": 16000, "requests": 1, "extraction": store.load_blocks(root, "synth").extraction_id}


def test_tag_refuses_an_effort_the_api_does_not_name(data, capsys):
    root, *_ = data
    with pytest.raises(SystemExit):
        run(root, "tag", "--book", "synth", "--model", "some-model", "--effort", "extreme")


@pytest.mark.parametrize("flags", [(), ("--cues", "--window", "passage")])
def test_requests_carry_cues_and_a_passage_window_unless_told_otherwise(data, capsys, flags):
    root, h, body, stray = data
    assert run(root, "requests", "--book", "synth", "--all", *flags) == cli.EXIT_OK
    requests = store.read_jsonl(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest)
    assert requests[0].cues == {h.id: "heading"}
    assert requests[0].window == "passage" and requests[0].context_after
    assert requests[1].context_before[0].id == h.id  # the passage in progress, from its heading


def test_audit_writes_a_package_beside_the_books_data_and_reports_structure_only(data, capsys):
    root, h, body, stray = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    capsys.readouterr()
    assert run(root, "audit", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    package = paths.audit_dir(root, "synth")
    assert (package / "index.html").exists() and (package / "page-0001.html").exists()
    assert not list(package.glob("*.png"))  # no PDF was given, so no page image
    assert "NOT checked" in out or "not checked" in out  # and the report says gaps were not looked for
    assert "salt marsh" not in out and "Tumbling lets" not in out
    assert not (paths.index_dir(root, "synth") / "entries.jsonl").exists()  # an audit writes no index


def test_audit_refuses_a_page_the_extraction_does_not_hold(data, capsys):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    assert run(root, "audit", "--book", "synth", "--pages", "9") == cli.EXIT_REFUSED


def test_requests_can_go_without_cues_and_with_a_fixed_window(data, capsys):
    root, *_ = data
    assert run(root, "requests", "--book", "synth", "--all", "--no-cues", "--window", "fixed") == cli.EXIT_OK
    requests = store.read_jsonl(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest)
    assert all(not r.cues and r.window == "fixed" and not r.context_after for r in requests)


def test_responses_are_never_paired_with_requests_they_do_not_answer(data, capsys, monkeypatch):
    from ttrpg_extract import tagger

    root, *_ = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeTagger)
    tag = ("tag", "--book", "synth", "--model", "some-model")
    run(root, "requests", "--book", "synth", "--all")
    assert run(root, *tag, "--yes-spend") == cli.EXIT_OK

    # Submitted, not collected: there are no answers of this batch to build from.
    raw = paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "raw.jsonl"
    store.write_jsonl(raw, [])
    capsys.readouterr()
    assert run(root, "build", "--book", "synth") == cli.EXIT_REFUSED
    assert "has not been collected" in capsys.readouterr().out
    assert run(root, *tag, "--collect") == cli.EXIT_OK
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK

    # The same pages asked another way are other requests under the same ids.
    run(root, "requests", "--book", "synth", "--all", "--no-cues", "--window", "fixed")
    capsys.readouterr()
    assert run(root, "build", "--book", "synth") == cli.EXIT_REFUSED
    assert "requests file changed after the batch was submitted" in capsys.readouterr().out
    assert run(root, *tag, "--collect") == cli.EXIT_REFUSED
    assert run(root, "audit", "--book", "synth") == cli.EXIT_REFUSED

    # Submitting them again makes the batch theirs; its answers must be collected first.
    assert run(root, *tag, "--yes-spend", "--force") == cli.EXIT_OK
    assert run(root, "build", "--book", "synth") == cli.EXIT_REFUSED
    assert run(root, *tag, "--collect") == cli.EXIT_OK
    assert run(root, "build", "--book", "synth") == cli.EXIT_OK


# -- rule parts from a model ------------------------------------------------


class _FakePartsTagger:
    quotes: list = []

    made: list = []

    def __init__(self, model, *, effort=None, spec=None, max_tokens=None):
        self.model, self.spec, self.max_tokens = model, spec, max_tokens
        _FakePartsTagger.made.append(self)

    def submit(self, requests):
        return "batch-parts"

    def status(self, batch_id):
        from ttrpg_extract.tagger import BatchStatus

        return BatchStatus(batch_id=batch_id, processing_status="ended")

    def collect(self, batch_id, requests):
        parts = [{"block_id": r.blocks[0].id, "role": "term", "quote": q} for r in requests for q in self.quotes]
        return [
            RawTagResult(request_id=r.request_id, prompt_version=self.spec.version, model=self.model, payload={"parts": parts})
            for r in requests[:1]
        ]


def test_parts_asks_a_model_only_when_told_to_and_keeps_its_run_apart(data, capsys, monkeypatch):
    from ttrpg_extract import modelparts, tagger

    root, h, body, stray = data
    home = paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "some-model")
    assert run(root, "parts", "--book", "synth", "--model", "some-model") == cli.EXIT_REFUSED
    assert "--pages" in capsys.readouterr().out
    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--pages", "1") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 rule-parts request(s)" in out and "--yes-spend" in out and not home.exists()

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.quotes = ["walker", "roll past", "no such words"]
    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_REFUSED
    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--pages", "1", "--yes-spend") == cli.EXIT_OK
    batch = store.read_json(home / "batch.json")
    assert batch["batch_id"] == "batch-parts" and batch["extraction"] and "collected_sha" not in batch
    requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
    assert [r.request_id for r in requests] == ["synth-r0001"] and [b.id for b in requests[0].blocks] == [body.id, stray.id]
    # The tag requests have their own directory; nothing of this run is in it.
    assert not paths.tags_dir(root, "synth", prompt.PROMPT_VERSION).exists()
    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--pages", "1", "--yes-spend") == cli.EXIT_REFUSED
    capsys.readouterr()

    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "3 claimed, 2 marks kept" in out and "1 quote_not_found" in out and "walker" not in out
    assert store.read_json(home / "batch.json")["collected_sha"] == batch["requests_sha"]

    # A second run of the same model under its own name, on chosen blocks, with its own output cap.
    _FakePartsTagger.made.clear()
    chosen = ("parts", "--book", "synth", "--model", "some-model", "--run", "chosen", "--blocks", stray.id)
    assert run(root, *chosen, "--max-tokens", "9000", "--yes-spend") == cli.EXIT_OK
    named = paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "chosen")
    (only,) = store.read_jsonl(named / "requests.jsonl", PageRequest)
    assert [b.id for b in only.blocks] == [stray.id] and named != home
    assert store.read_json(named / "batch.json")["max_tokens"] == 9000 and _FakePartsTagger.made[-1].max_tokens == 9000
    assert batch["max_tokens"] == modelparts.DEFAULT_MAX_TOKENS > 16_000


class _FakeOutlineTagger(_FakePartsTagger):
    kind = "body"

    def submit(self, requests):
        return "batch-outline"

    def collect(self, batch_id, requests):
        (request,) = requests
        head = request.blocks[0]
        sections = [
            {"block_id": head.id, "kind": self.kind, "quote": head.text},
            {"block_id": "#/texts/999", "kind": "names", "quote": "Nobody"},
        ]
        return [RawTagResult(request_id=request.request_id, prompt_version=self.spec.version, model=self.model, payload={"sections": sections})]


def test_outline_sizes_the_request_and_asks_a_model_only_when_told_to(data, capsys, monkeypatch):
    from ttrpg_extract import outline, tagger

    root, h, body, stray = data
    home = paths.outline_dir(root, "synth", outline.PROMPT_VERSION, "some-model")
    # With no model named, the request is sized and nothing is written or sent.
    assert run(root, "outline", "--book", "synth") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 outline request" in out and "headings  1 in the flow" in out and '"user_chars"' in out
    assert "labels an index: none" in out and "--yes-spend" in out and "Tumbling" not in out
    assert not (paths.book_dir(root, "synth") / "outline").exists()
    assert run(root, "outline", "--book", "synth", "--model", "some-model") == cli.EXIT_REFUSED
    assert "--yes-spend" in capsys.readouterr().out and not home.exists()

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeOutlineTagger)
    assert run(root, "outline", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_REFUSED
    assert run(root, "outline", "--book", "synth", "--model", "some-model", "--contents-pages", "1", "--yes-spend") == cli.EXIT_OK
    batch = store.read_json(home / "batch.json")
    assert batch["batch_id"] == "batch-outline" and batch["extraction"] and batch["contents_pages"] == [1]
    (request,) = store.read_jsonl(home / "requests.jsonl", PageRequest)
    assert request.request_id == "synth-outline" and [b.id for b in request.blocks] == [h.id]
    assert body.id in {b.id for b in request.context_before}  # the named contents page, as context
    assert run(root, "outline", "--book", "synth", "--model", "some-model", "--yes-spend") == cli.EXIT_REFUSED
    capsys.readouterr()

    assert run(root, "outline", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "starts    2 claimed, 1 kept" in out and "1 unknown_block_id" in out and "body      1 part(s)" in out
    assert "Tumbling" not in out
    assert store.read_json(home / "batch.json")["collected_sha"] == batch["requests_sha"]


def test_parts_leaves_unread_what_the_collected_outline_says_and_counts_it(data, capsys, monkeypatch):
    from ttrpg_extract import modelparts, outline, tagger

    root, h, body, stray = data
    sized = ("parts", "--book", "synth", "--model", "some-model", "--all")
    # No outline yet: a whole-book pass is refused before anything is sized or sent, even with the spend confirmed.
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    assert run(root, *sized, "--yes-spend") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "no outline is collected" in out and "REFUSED: a whole-book pass goes by the book's outline" in out
    assert "rule-parts request(s)" not in out
    assert not paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "some-model").exists()
    # A pilot on named pages is not a whole-book pass: it reads its pages and says no outline was used.
    assert run(root, "parts", "--book", "synth", "--model", "some-model", "--pages", "1") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "no outline is collected" in out and "1 rule-parts request(s)" in out

    # An outline that calls everything from the first heading on a list of names.
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeOutlineTagger)
    monkeypatch.setattr(_FakeOutlineTagger, "kind", "names")
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--yes-spend") == cli.EXIT_OK
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--collect") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, *sized) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "unread    by outline run outliner: names 3 block(s) on pages 1-2" in out and "0 rule-parts request(s)" in out
    assert "walker" not in out

    # Told to read all, it does, and says so.
    assert run(root, *sized, "--read-all") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "--read-all" in out and "2 rule-parts request(s)" in out

    # A page the operator kept from the outline is unread in the next request too, under its own reason.
    monkeypatch.setattr(_FakeOutlineTagger, "kind", "body")
    kept = ("outline", "--book", "synth", "--model", "outliner", "--run", "second", "--skip-pages", "2")
    assert run(root, *kept, "--yes-spend") == cli.EXIT_OK and run(root, *kept, "--collect") == cli.EXIT_OK
    capsys.readouterr()
    # Two collected outlines: the newest is gone by and named (D171).
    first, second = (paths.outline_dir(root, "synth", outline.spec().version, n) / "raw.jsonl" for n in ("outliner", "second"))
    for older, newer, named in ((first, second, "second: page left out"), (second, first, "outliner: ")):
        os.utime(older, (1, 1))
        os.utime(newer, (2, 2))
        assert run(root, *sized) == cli.EXIT_REFUSED
        assert f"unread    by outline run {named}" in capsys.readouterr().out
    assert run(root, *sized, "--outline-run", "missing") == cli.EXIT_REFUSED
    assert "no collected outline run named missing" in capsys.readouterr().out
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    assert run(root, *sized, "--outline-run", "second", "--yes-spend") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "unread    by outline run second: page left out of the outline 1 block(s) on pages 2" in out
    home = paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "some-model")
    batch = store.read_json(home / "batch.json")
    assert batch["outline"] == "second" and batch["left_unread"] == {"page left out of the outline": 1}
    assert [r.page for r in store.read_jsonl(home / "requests.jsonl", PageRequest)] == [1]


def test_the_audit_draws_a_collected_run_and_leaves_out_one_it_cannot_trust(data, capsys, monkeypatch):
    from ttrpg_extract import modelparts, tagger

    root, h, body, stray = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.quotes = ["walker"]
    run(root, "parts", "--book", "synth", "--model", "model-a", "--pages", "1", "--yes-spend")
    run(root, "parts", "--book", "synth", "--model", "model-a", "--collect")
    run(root, "parts", "--book", "synth", "--model", "model-b", "--pages", "1", "--yes-spend")  # submitted, not collected
    run(root, "parts", "--book", "synth", "--model", "model-c", "--pages", "1", "--yes-spend")
    run(root, "parts", "--book", "synth", "--model", "model-c", "--collect")
    other = paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "model-c") / "batch.json"
    store.write_json(other, {**store.read_json(other), "extraction": "another"})
    capsys.readouterr()

    assert run(root, "audit", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "rule-parts run model-b: not collected, left out" in out
    assert "rule-parts run model-c: made from another extraction, left out" in out
    assert "model parts: model-a on 1 page(s) located 1, 1 mark(s) kept" in out and "1 model term(s) joined the vocabulary" in out
    assert run(root, "audit", "--book", "synth", "--no-model-parts") == cli.EXIT_OK
    assert "no model was asked for rule parts" in capsys.readouterr().out

    # Requests changed after the batch was sent: its responses answer other questions.
    home = paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "model-a")
    store.write_jsonl(home / "requests.jsonl", ())
    assert run(root, "parts", "--book", "synth", "--model", "model-a", "--collect") == cli.EXIT_REFUSED
    assert "requests file changed" in capsys.readouterr().out
    assert run(root, "audit", "--book", "synth") == cli.EXIT_OK
    assert "rule-parts run model-a: the responses were not collected for the requests on disk, left out" in capsys.readouterr().out


def test_nothing_is_written_or_sent_while_a_block_holds_text_that_repeats_on_half_the_pages(tmp_path, capsys, monkeypatch):
    from ttrpg_extract import modelparts, tagger
    from ttrpg_extract.models import BlockOverride

    b = BookBuilder()
    lines = []
    for n in range(4):
        if n:
            b.page_turn()
        b.text(("Tumbling lets a walker roll past one foe.", "The old road runs north.", "A salt marsh lies beyond.", "No lamp is lit here.")[n])
        lines.append(b.text(f"Sold to a synthetic reader, order {n}"))
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book))
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.made.clear()
    parts = ("parts", "--book", "synth", "--model", "some-model", "--pages", "1", "--yes-spend")

    assert run(tmp_path, *parts) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "REFUSED: 1 block(s) to be sent" in out and lines[0].id in out and "synthetic reader" not in out
    assert not paths.parts_dir(tmp_path, "synth", modelparts.PROMPT_VERSION, "some-model").exists()

    assert run(tmp_path, "requests", "--book", "synth", "--pages", "1") == cli.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().out
    assert not paths.tags_dir(tmp_path, "synth", prompt.PROMPT_VERSION).exists()

    # The ruling is a profile override; with the lines set aside the request goes, and holds none of them.
    ruled = tuple(BlockOverride(block_id=x.id, action="furniture", reason="a running line") for x in lines)
    store.save_profile(tmp_path, profile_for(book, overrides=ruled))
    assert run(tmp_path, *parts) == cli.EXIT_OK
    (request,) = store.read_jsonl(
        paths.parts_dir(tmp_path, "synth", modelparts.PROMPT_VERSION, "some-model") / "requests.jsonl", PageRequest
    )
    assert not {x.id for x in lines} & {x.id for x in request.blocks}


def test_a_book_that_was_never_tagged_can_still_be_audited(data, capsys):
    root, h, body, stray = data
    assert run(root, "audit", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "no tag responses are stored for synth" in out and "audit written" in out
    assert (paths.audit_dir(root, "synth") / "index.html").exists()


# -- a marking page ---------------------------------------------------------


def test_marks_draws_a_check_of_one_readers_answers_and_reads_a_second_readers_against_it(data, capsys, monkeypatch, tmp_path_factory):
    from ttrpg_extract import marking, tagger
    from ttrpg_extract.models import MarkCheck, MarkSample

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.quotes = ["walker"]
    run(root, "parts", "--book", "synth", "--model", "model-a", "--pages", "1", "--yes-spend")
    run(root, "parts", "--book", "synth", "--model", "model-a", "--collect")
    home = paths.marking_dir(root, "synth")
    files = tmp_path_factory.mktemp("answers")
    first, second = files / "first.json", files / "second.json"

    assert run(root, "marks", "--book", "synth", "--check-of", str(first)) == cli.EXIT_REFUSED
    assert not home.exists()  # with no sample there is nothing to check, and a check draws none
    run(root, "marks", "--book", "synth")
    sample = store.read_model(home / marking.SAMPLE_FILE, MarkSample)
    kept = {name: (home / name).read_bytes() for name in (marking.SAMPLE_FILE, marking.PAGE_FILE)}
    given = {"book": "synth", "extraction": sample.extraction, "sample": sample.digest, "verdicts": {"m001": "term"}}
    store.write_json(first, given)
    capsys.readouterr()

    assert run(root, "marks", "--book", "synth", "--agree", str(first)) == cli.EXIT_REFUSED
    assert "no check is drawn" in capsys.readouterr().out
    assert run(root, "marks", "--book", "synth", "--check-of", str(first)) == cli.EXIT_OK
    out = capsys.readouterr().out
    check = store.read_model(home / "check" / marking.CHECK_FILE, MarkCheck)
    assert check.digest in out and "shown     1 marks, one card each: term 1" in out and "check page written" in out
    assert "walker" not in out and "walker" in (home / "check" / marking.PAGE_FILE).read_text(encoding="utf-8")
    assert check.ids == ("m001",) and len(check.first_sha) == 64

    # A second call keeps the check, and no call of a check touches the sample, forced or not.
    assert run(root, "marks", "--book", "synth", "--check-of", str(first), "--seed", "3") == cli.EXIT_OK
    assert "already drawn" in capsys.readouterr().out
    assert store.read_model(home / "check" / marking.CHECK_FILE, MarkCheck) == check
    assert run(root, "marks", "--book", "synth", "--check-of", str(first), "--seed", "3", "--force") == cli.EXIT_OK
    forced = store.read_model(home / "check" / marking.CHECK_FILE, MarkCheck)
    assert forced.seed == 3 and forced.digest != check.digest
    assert {name: (home / name).read_bytes() for name in kept} == kept
    capsys.readouterr()

    store.write_json(second, {**given, "check": forced.digest})
    assert run(root, "marks", "--book", "synth", "--agree", str(second)) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "same answer on 1 of 1 marks both readers decided: 100%" in out and "walker" not in out
    assert run(root, "marks", "--book", "synth", "--agree-digits", "3") == cli.EXIT_OK
    assert "same answer on 0 of 1 marks both readers decided: 0%" in capsys.readouterr().out
    assert run(root, "marks", "--book", "synth", "--agree-digits", "31") == cli.EXIT_REFUSED
    assert "2 answer(s) were given for the 1 cards" in capsys.readouterr().out
    # Answers to a check are not a sample of the draw; answers to the marking page are not answers to a check.
    assert run(root, "marks", "--book", "synth", "--score", str(second)) == cli.EXIT_REFUSED
    assert "no frame share can be read" in capsys.readouterr().out
    assert run(root, "marks", "--book", "synth", "--agree", str(first)) == cli.EXIT_REFUSED
    assert "they name no check" in capsys.readouterr().out
    store.write_json(second, {**given, "check": check.digest})
    assert run(root, "marks", "--book", "synth", "--agree", str(second)) == cli.EXIT_REFUSED
    assert "not given on this check's page" in capsys.readouterr().out
    assert run(root, "marks", "--book", "synth", "--check-of", str(first), "--agree", str(second)) == cli.EXIT_REFUSED
    first.write_text("not json", encoding="utf-8")
    assert run(root, "marks", "--book", "synth", "--check-of", str(first), "--force") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "could not be read" in out and "not json" not in out
    assert store.read_model(home / "check" / marking.CHECK_FILE, MarkCheck) == forced


def test_marks_draws_a_sample_once_and_reads_answers_only_of_that_sample(data, capsys, monkeypatch, tmp_path_factory):
    from ttrpg_extract import marking, tagger
    from ttrpg_extract.models import MarkSample

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.quotes = ["walker"]
    run(root, "parts", "--book", "synth", "--model", "model-a", "--pages", "1", "--yes-spend")
    run(root, "parts", "--book", "synth", "--model", "model-a", "--collect")
    capsys.readouterr()
    home = paths.marking_dir(root, "synth")

    answers = tmp_path_factory.mktemp("downloads") / "marks.json"
    assert run(root, "marks", "--book", "synth", "--score", str(answers)) == cli.EXIT_REFUSED
    assert "no marking sample is drawn" in capsys.readouterr().out and not home.exists()

    assert run(root, "marks", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    sample = store.read_model(home / marking.SAMPLE_FILE, MarkSample)
    assert "added        1 drawn of 1 marks" in out and sample.digest in out and "repeats:" in out
    assert "marking page written" in out and (home / marking.PAGE_FILE).exists()
    assert "walker" not in out and "Tumbling" not in out  # counts and ids; the words are on the page only
    assert "walker" in (home / marking.PAGE_FILE).read_text(encoding="utf-8")
    assert sample.runs == ("model-a",) and [i.frame for i in sample.items] == ["added"]

    # A second call keeps the draw: answers name it by digest.
    assert run(root, "marks", "--book", "synth", "--seed", "5") == cli.EXIT_OK
    assert "already drawn" in capsys.readouterr().out
    assert store.read_model(home / marking.SAMPLE_FILE, MarkSample) == sample

    given = {"book": "synth", "extraction": sample.extraction, "sample": sample.digest, "verdicts": {"m001": "term"}}
    store.write_json(answers, given)
    assert run(root, "marks", "--book", "synth", "--score", str(answers)) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "added: drawn 1 of 1 in the frame; term 1" in out and "at its extent 100%" in out

    assert run(root, "marks", "--book", "synth", "--seed", "5", "--force") == cli.EXIT_OK
    capsys.readouterr()
    assert store.read_model(home / marking.SAMPLE_FILE, MarkSample).digest != sample.digest
    assert run(root, "marks", "--book", "synth", "--score", str(answers)) == cli.EXIT_REFUSED
    assert "another draw" in capsys.readouterr().out

    answers.write_text("not json", encoding="utf-8")
    assert run(root, "marks", "--book", "synth", "--score", str(answers)) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "could not be read" in out and "not json" not in out
    store.write_json(answers, {**given, "verdicts": {"m001": "certainly"}})
    assert run(root, "marks", "--book", "synth", "--score", str(answers)) == cli.EXIT_REFUSED
    assert "does not match its schema" in capsys.readouterr().out


# -- ties from a model -------------------------------------------------------


class _FakeTiesTagger(_FakePartsTagger):
    last_usage = {"input_tokens": 120, "output_tokens": 30}

    def submit(self, requests):
        return "batch-ties"

    def collect(self, batch_id, requests):
        ties = [
            {"block_id": requests[0].blocks[0].id, "value": "one foe", "of": "walker", "under": ["each round"]},
            {"block_id": requests[0].blocks[0].id, "value": "two foes", "of": ""},
        ]
        return [
            RawTagResult(request_id=r.request_id, prompt_version=self.spec.version, model=self.model, payload={"ties": ties})
            for r in requests[:1]
        ]


def test_ties_is_its_own_request_kept_in_its_own_directory(data, capsys, monkeypatch, tmp_path):
    from ttrpg_extract import modelparts, modelties, tagger

    root, h, body, stray = data
    home = paths.ties_dir(root, "synth", modelties.PROMPT_VERSION, "some-model")
    assert run(root, "ties", "--book", "synth", "--model", "some-model") == cli.EXIT_REFUSED
    assert "name what to read for ties" in capsys.readouterr().out
    chosen = tmp_path / "chosen.txt"
    chosen.write_text(f"{body.id}\n\n", encoding="utf-8")
    sample = ("ties", "--book", "synth", "--model", "some-model", "--blocks-file", str(chosen))
    assert run(root, *sample) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 tie request(s)" in out and "--yes-spend" in out and not home.exists()

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeTiesTagger)
    assert run(root, *sample, "--yes-spend") == cli.EXIT_OK
    assert "run ties --collect" in capsys.readouterr().out
    (request,) = store.read_jsonl(home / "requests.jsonl", PageRequest)
    assert request.request_id == "synth-t0001" and [b.id for b in request.blocks] == [body.id]
    assert _FakeTiesTagger.made[-1].spec.version == modelties.PROMPT_VERSION
    assert _FakeTiesTagger.made[-1].max_tokens == modelties.DEFAULT_MAX_TOKENS
    assert not paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "some-model").exists()

    assert run(root, "ties", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "2 claimed, 1 kept" in out and "1 value_not_found" in out and "walker" not in out
    assert "tokens    120 input_tokens, 30 output_tokens" in out
    batch = store.read_json(home / "batch.json")
    assert batch["collected_sha"] == batch["requests_sha"] and batch["usage"] == {"input_tokens": 120, "output_tokens": 30}


class _RefusedKeyTagger(_FakeTiesTagger):
    def submit(self, requests):
        from ttrpg_extract.tagger import KeyRefusedError

        raise KeyRefusedError("the API did not accept the key (HTTP 401); nothing was submitted. Put a key the API accepts in the key file")


def test_a_refused_key_is_one_refused_line_and_no_batch_is_recorded(data, capsys, monkeypatch, tmp_path):
    from ttrpg_extract import modelties, tagger

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _RefusedKeyTagger)
    chosen = tmp_path / "chosen.txt"
    chosen.write_text(body.id, encoding="utf-8")
    got = run(root, "ties", "--book", "synth", "--model", "some-model", "--blocks-file", str(chosen), "--yes-spend")
    out = capsys.readouterr().out
    assert got == cli.EXIT_REFUSED and "REFUSED: the API did not accept the key (HTTP 401)" in out
    assert not (paths.ties_dir(root, "synth", modelties.PROMPT_VERSION, "some-model") / "batch.json").exists()


# -- audiences from a model ---------------------------------------------------


class _FakeAudienceTagger(_FakePartsTagger):
    last_usage = {"input_tokens": 200, "output_tokens": 40}

    def submit(self, requests):
        return "batch-audience"

    def collect(self, batch_id, requests):
        head, body = requests[0].blocks[0], requests[0].blocks[1]
        said = [
            {"block_id": head.id, "quote": "Tumbling", "audience": "some", "named": [{"block_id": body.id, "quote": "walker"}]},
            {"block_id": body.id, "quote": "Tumbling", "audience": "all"},
        ]
        return [
            RawTagResult(request_id=r.request_id, prompt_version=self.spec.version, model=self.model, payload={"audiences": said})
            for r in requests[:1]
        ]


def test_audience_is_its_own_request_of_whole_sections_kept_in_its_own_directory(data, capsys, monkeypatch):
    from ttrpg_extract import audience, modelparts, tagger

    root, h, body, stray = data
    home = paths.audience_dir(root, "synth", audience.PROMPT_VERSION, "some-model")
    assert run(root, "audience", "--book", "synth", "--model", "some-model") == cli.EXIT_REFUSED
    assert "name what to read for audiences" in capsys.readouterr().out
    sized = ("audience", "--book", "synth", "--model", "some-model", "--pages", "1")
    assert run(root, *sized) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 audience request(s)" in out and "1 of the book's 1 headed section(s)" in out
    assert "1 run(s) of sections of book text" in out and "--yes-spend" in out and not home.exists()

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeAudienceTagger)
    assert run(root, *sized, "--yes-spend") == cli.EXIT_OK
    assert "run audience --collect" in capsys.readouterr().out
    (request,) = store.read_jsonl(home / "requests.jsonl", PageRequest)
    # The section runs past the page its heading is on: a request is sections, not a page.
    assert request.request_id == "synth-a00001" and request.cues == {h.id: "heading"} and {b.page for b in request.blocks} == {1, 2}
    assert _FakeAudienceTagger.made[-1].spec.version == audience.PROMPT_VERSION
    assert _FakeAudienceTagger.made[-1].max_tokens == audience.DEFAULT_MAX_TOKENS
    assert not paths.parts_dir(root, "synth", modelparts.PROMPT_VERSION, "some-model").exists()

    assert run(root, "audience", "--book", "synth", "--model", "some-model", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "2 claimed, 1 tagged, 0 untagged" in out and "1 not_a_heading" in out and "1 some" in out
    assert "1 kept on 1 of 1 tag(s) of some" in out and "walker" not in out and "Tumbling" not in out
    assert "packing   of 0 neighbouring tagged section(s) in one request" in out and "at the 0 request end(s)" in out
    assert "whether any one change where a request ends" in out
    batch = store.read_json(home / "batch.json")
    assert batch["collected_sha"] == batch["requests_sha"] and batch["extraction"] and batch["usage"]["output_tokens"] == 40


def test_two_audience_runs_are_compared_from_what_is_stored(data, capsys, monkeypatch):
    from ttrpg_extract import audience, tagger

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeAudienceTagger)
    compare = ("audience-compare", "--book", "synth", "--run", "one", "--against", "two")
    for name in ("one", "two"):
        assert run(root, "audience", "--book", "synth", "--model", "some-model", "--run", name, "--pages", "1", "--yes-spend") == cli.EXIT_OK
        if name == "one":
            assert run(root, *compare) == cli.EXIT_REFUSED  # neither run is collected yet
            assert "no collected audience run named 'one'" in capsys.readouterr().out
        assert run(root, "audience", "--book", "synth", "--model", "some-model", "--run", name, "--collect") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, *compare) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "1 shown to both runs; 1 tagged by both, 1 of them with the same audience" in out
    assert "1 share a name" in out and "walker" not in out and "Tumbling" not in out
    assert "packing   one: of 0 neighbouring" in out and "packing   two: of 0 neighbouring" in out
    # A run made with another list of audiences is kept apart, and compares with the first when its list is named.
    other = ("audience", "--book", "synth", "--model", "some-model", "--run", "two", "--pages", "1", "--list", "holder")
    assert run(root, *other, "--yes-spend") == cli.EXIT_OK and run(root, *other, "--collect") == cli.EXIT_OK
    assert paths.audience_dir(root, "synth", audience.version(audience.LISTS["holder"]), "two").is_dir()
    assert _FakeAudienceTagger.made[-1].spec.version == audience.version(audience.LISTS["holder"])
    capsys.readouterr()
    assert run(root, *compare, "--against-list", "holder") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "lists     one: trialled; two: holder" in out and "1 shown to both runs; 1 tagged by both" in out
    assert run(root, *compare, "--against-list", "none-such") == cli.EXIT_REFUSED
    assert "no list of audiences named 'none-such'" in capsys.readouterr().out
    assert run(root, "audience", "--book", "synth", "--model", "m", "--pages", "1", "--list", "none-such") == cli.EXIT_REFUSED
    assert out.count("whether any one change where a request ends is the book's or the packing's") == 1


# -- tag-local ---------------------------------------------------------------


def _local_servers(monkeypatch, script):
    from ttrpg_extract import tagger

    def http(method, url, body, timeout):
        if method == "GET":
            return {"data": [{"id": "local-model"}]}
        return script(body)

    monkeypatch.setattr(tagger, "urllib_http", lambda api_key=None: http)


def _answer(payload, finish="stop"):
    import json as _json

    return {
        "model": "local-model",
        "choices": [{"finish_reason": finish, "message": {"content": _json.dumps(payload)}}],
        "usage": {"prompt_tokens": 100_000, "completion_tokens": 5},
    }


LOCAL = ("--model", "local-model", "--endpoint", "http://nas:8080/v1")


def test_tag_local_does_not_send_without_being_told_to(data, capsys, monkeypatch):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    _local_servers(monkeypatch, lambda body: pytest.fail("sent without --yes-send"))
    assert run(root, "tag-local", "--book", "synth", *LOCAL) == cli.EXIT_REFUSED
    assert "--yes-send" in capsys.readouterr().out


def test_tag_local_stores_apart_from_the_batch_and_builds_from_its_run(data, capsys, monkeypatch):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)  # a "paid" batch's answers, which must survive
    batch_raw = paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "raw.jsonl"
    before = batch_raw.read_bytes()
    payload = {"definitions": [{"term": "Tumbling", "block_ids": [h.id, body.id], "quote": "roll past one foe each round"}]}
    _local_servers(monkeypatch, lambda b: _answer(payload))
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--yes-send") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "answered" in out and "local " in out
    assert batch_raw.read_bytes() == before
    home = paths.local_tags_dir(root, "synth", prompt.PROMPT_VERSION, "local-model")
    assert (home / "raw.jsonl").exists()
    assert run(root, "build", "--book", "synth", "--local-run", "local-model", "--no-index") == cli.EXIT_OK
    assert "built from local run" in capsys.readouterr().out


def test_tag_local_reruns_only_the_pages_that_failed(data, capsys, monkeypatch):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    calls = []

    def flaky(body):
        calls.append(1)
        return _answer({}, finish="length" if len(calls) == 1 else "stop")

    _local_servers(monkeypatch, flaky)
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--yes-send") == cli.EXIT_OK
    first = len(calls)
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--yes-send") == cli.EXIT_OK
    assert len(calls) == first + 1
    assert run(root, "tag-local", "--book", "synth", *LOCAL) == cli.EXIT_OK  # nothing left to ask
    assert "0 to ask" in capsys.readouterr().out


def test_build_refuses_a_local_run_that_does_not_exist(data, capsys):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    assert run(root, "build", "--book", "synth", "--local-run", "nothing") == cli.EXIT_REFUSED
    assert "no complete local run" in capsys.readouterr().out


def test_tag_local_refuses_to_resume_a_run_with_another_model(data, capsys, monkeypatch):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    _local_servers(monkeypatch, lambda b: _answer({}, finish="length"))
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--run", "x", "--yes-send") == cli.EXIT_OK
    other = ("--model", "other-model", "--endpoint", "http://nas:8080/v1")
    assert run(root, "tag-local", "--book", "synth", *other, "--run", "x", "--yes-send") == cli.EXIT_REFUSED
    assert "one run is one model" in capsys.readouterr().out


def test_tag_local_refuses_before_sending_when_the_largest_page_may_not_fit(data, capsys, monkeypatch):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    _local_servers(monkeypatch, lambda body: pytest.fail("sent although it may not fit"))
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--context", "4096", "--yes-send") == cli.EXIT_REFUSED
    assert "--context 4096" in capsys.readouterr().out


def test_a_build_from_a_local_run_writes_no_index_and_no_ledger(data, capsys, monkeypatch):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    _local_servers(monkeypatch, lambda b: _answer({}))
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--yes-send") == cli.EXIT_OK
    assert run(root, "build", "--book", "synth", "--local-run", "local-model", "--accept-ledger") == cli.EXIT_OK
    assert "reported only" in capsys.readouterr().out
    assert not paths.index_dir(root, "synth").exists()
    assert store.load_ledger(root, "synth") is None


def test_train_export_writes_examples_and_a_manifest_under_the_data_directory(data, capsys):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    batch = paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "batch.json"
    requests = store.read_jsonl(paths.tags_dir(root, "synth", prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest)
    sha = store.jsonl_digest(requests)
    store.write_json(batch, {"batch_id": "b", "requests_sha": sha, "collected_sha": sha})
    assert run(root, "train-export", "--book", "synth", "--exclude-pages", "2") == cli.EXIT_OK
    home = paths.train_dir(root, "synth", prompt.PROMPT_VERSION)
    lines = (home / "batch.jsonl").read_text(encoding="utf-8").splitlines()
    manifest = store.read_json(home / "batch.manifest.json")
    assert len(lines) == manifest["examples"] >= 1 and manifest["held_out_pages"] == [2]
    assert "examples" in capsys.readouterr().out


def test_train_export_refuses_without_collected_responses(data, capsys):
    root, *_ = data
    run(root, "requests", "--book", "synth", "--all")
    assert run(root, "train-export", "--book", "synth") == cli.EXIT_REFUSED
    assert "nothing was written" in capsys.readouterr().out


def test_a_canon_subset_on_local_endpoints_leaves_the_whole_book_batch_usable_and_compares_with_it(data, capsys, monkeypatch):
    root, h, body, _ = data
    run(root, "requests", "--book", "synth", "--all")
    store_responses(root, h, body)
    tags = paths.tags_dir(root, "synth", prompt.PROMPT_VERSION)
    requests = store.read_jsonl(tags / "requests.jsonl", PageRequest)
    assert len(requests) >= 2
    sha = store.jsonl_digest(requests)
    store.write_json(tags / "batch.json", {"batch_id": "b", "requests_sha": sha, "collected_sha": sha})
    before = (tags / "requests.jsonl").read_bytes()
    _local_servers(monkeypatch, lambda b: _answer({}))
    assert run(root, "tag-local", "--book", "synth", *LOCAL, "--pages", str(requests[0].page), "--yes-send") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "batch     pages 1," in out  # the batch's rows for the same page, not "nothing to compare"
    assert (tags / "requests.jsonl").read_bytes() == before
    assert run(root, "build", "--book", "synth", "--no-index") == cli.EXIT_OK  # the batch still builds


def test_profile_rules_the_name_tables_of_named_pages_and_leaves_them_tables(tmp_path, capsys):
    from ttrpg_extract import containers, gates

    b = BookBuilder()
    prose = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others."
    named = []
    for page in range(2):
        if page:
            b.page_turn()
        b.text(prose)
        named.append(b.table([[("Glimmer Hop", "Moat Vault")[page], "Quorl 3"], ["Reach: 20 paces", "Lasts: 2 gribbles"]]))
        b.text(prose)
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book, folio_offset=3))
    before = store.load_profile(tmp_path, "synth")
    assert len(gates.gate_names(cli._calibration(tmp_path, "synth")).findings) == 2

    assert run(tmp_path, "profile", "--book", "synth", "--names-open", "9") == cli.EXIT_REFUSED
    assert run(tmp_path, "profile", "--book", "synth", "--names-open", "1", "--relearn") == cli.EXIT_REFUSED
    assert store.load_profile(tmp_path, "synth") == before

    capsys.readouterr()
    assert run(tmp_path, "profile", "--book", "synth", "--names-open", "1") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "1 table(s) on 1 page(s) ruled to open with a name: p1 x1" in out and "still lists 1 table(s) on 1 other page(s)" in out
    assert "Glimmer" not in out  # structural: no words of the book
    after = store.load_profile(tmp_path, "synth")
    assert [(o.block_id, o.action) for o in after.overrides] == [(named[0].id, "name_table")]
    assert "Glimmer" not in after.overrides[0].reason
    assert after.model_copy(update={"overrides": ()}) == before  # nothing else was learned again or changed
    cal = cli._calibration(tmp_path, "synth")
    assert [f.key for f in gates.gate_names(cal).findings] == [named[1].id]
    assert cal.kind(named[0]) == "table"
    assert [c.heading_kind for c in containers.contain(cal)] == [None, "name_table"]
    # Ruling the same page again finds nothing left to rule there.
    assert run(tmp_path, "profile", "--book", "synth", "--names-open", "1") == cli.EXIT_REFUSED


def test_profile_cuts_a_name_from_the_first_cell_of_a_table_named_by_id(tmp_path, capsys):
    from ttrpg_extract import containers, gates, tables

    b = BookBuilder()
    prose = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others."
    b.text(prose)
    merged = b.table([["Mud Hop Quorl 3 Reach: 9 paces", "Lasts: 2 gribbles"]])
    line = b.text(prose)
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book, folio_offset=3))
    before = store.load_profile(tmp_path, "synth")
    assert gates.gate_names(cli._calibration(tmp_path, "synth")).findings == ()  # the gate cannot list it
    ref = merged.id.removeprefix("#/")

    for bad in (f"{ref}=9", f"{ref}", f"{line.id.removeprefix('#/')}=2", "tables/999=2"):
        assert run(tmp_path, "profile", "--book", "synth", "--names-cut", bad) == cli.EXIT_REFUSED
    assert run(tmp_path, "profile", "--book", "synth", "--names-cut", f"{ref}=2", "--relearn") == cli.EXIT_REFUSED
    assert store.load_profile(tmp_path, "synth") == before

    capsys.readouterr()
    assert run(tmp_path, "profile", "--book", "synth", "--names-cut", f"{ref}=2") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert f"{merged.id} p1 x2" in out and "Mud" not in out  # structural: no words of the book
    after = store.load_profile(tmp_path, "synth")
    assert [(o.block_id, o.action, o.name_words) for o in after.overrides] == [(merged.id, "name_table", 2)]
    assert "Mud" not in after.overrides[0].reason
    cal = cli._calibration(tmp_path, "synth")
    assert tables.ruled_name(cal, merged) == "Mud Hop" and cal.kind(merged) == "table"
    assert [c.heading_kind for c in containers.contain(cal)] == [None, "name_table"]
    assert run(tmp_path, "profile", "--book", "synth", "--names-cut", f"{ref}=2") == cli.EXIT_REFUSED  # already ruled


def test_a_rule_parts_run_says_which_blocks_became_running_text_after_it_was_built(data, capsys, monkeypatch):
    from ttrpg_extract import tagger
    from ttrpg_extract.models import BlockOverride

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakePartsTagger)
    _FakePartsTagger.quotes = ["walker"]
    run(root, "parts", "--book", "synth", "--model", "model-a", "--pages", "1", "--yes-spend")
    run(root, "parts", "--book", "synth", "--model", "model-a", "--collect")
    cal = cli._calibration(root, "synth")
    runs, notes = cli._parts_runs(root, "synth", cal)
    assert len(runs) == 1 and notes == []  # every running-text block of the page it read was in its requests

    # The heading is ruled to be body text after the run: the run never read it, and says so.
    profile = store.load_profile(root, "synth")
    ruling = BlockOverride(block_id=h.id, action="body", reason="a field of a list, read on the page")
    store.save_profile(root, profile.model_copy(update={"overrides": profile.overrides + (ruling,)}))
    runs, notes = cli._parts_runs(root, "synth", cli._calibration(root, "synth"))
    assert len(runs) == 1  # the run is still read
    assert notes == [
        "rule-parts run model-a: 1 block(s) on 1 of the page(s) it read are running text now and were not in its requests "
        "(ruled since, not asked for, or held back)"
    ]


def test_srd_writes_the_book_under_its_data_directory_and_prints_no_word_of_it(data, capsys):
    import json

    pytest.importorskip("pymupdf")
    root, h, body, stray = data
    capsys.readouterr()
    assert run(root, "srd", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    pdf = paths.srd_dir(root, "synth") / "synth-srd-all.pdf"
    report_file = pdf.with_suffix(".report.json")
    assert pdf.is_file() and report_file.is_file() and root in pdf.parents
    assert "flow        5 block(s): 5 printed, 0 left out" in out
    assert "placed      5 of 5 node(s) once; 0 not placed; 0 more than once" in out
    assert "read back   4 of 4 text node(s) found again" in out and "4 of 4 table cell(s)" in out
    assert "no rule is told from an example" in out  # what this step does not do is said every time
    report = store.read_json(report_file)
    assert (report["flow"], report["printed"], report["left_out"], report["failures"]) == (5, 5, {}, [])
    for word in ("Tumbling", "walker", "Slip", "marsh", "invented"):
        assert word not in out and word not in json.dumps(report)

    # Leaving out what an outline calls unread needs a collected outline.
    assert run(root, "srd", "--book", "synth", "--leave-unread") == cli.EXIT_REFUSED
    assert "goes by the book's outline" in capsys.readouterr().out
    assert not (paths.srd_dir(root, "synth") / "synth-srd-less-unread.pdf").exists()


def test_srd_in_two_columns_is_a_file_of_its_own_and_says_what_it_read_of_the_columns(data, capsys):
    pytest.importorskip("pymupdf")
    root, h, body, stray = data
    assert run(root, "srd", "--book", "synth") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, "srd", "--book", "synth", "--columns", "2") == cli.EXIT_OK
    out = capsys.readouterr().out
    two = paths.srd_dir(root, "synth") / "synth-srd-all-2col.pdf"
    assert two.is_file() and (paths.srd_dir(root, "synth") / "synth-srd-all.pdf").is_file()
    assert "columns     2 to an upright page; 0 table(s) laid across the frame" in out
    assert "column      outside the rectangle asked for: none; 0 pair(s) of elements over each other; 0 of " in out
    assert "placed      5 of 5 node(s) once" in out
    report = store.read_json(two.with_suffix(".report.json"))
    assert (report["columns"], report["tables_across_the_frame"], report["read_back"]["words_astray"]) == (2, 0, 0)
    assert report["placement"]["off_column"] == {} and report["placement"]["overlaps"] == 0
    with pytest.raises(SystemExit):
        run(root, "srd", "--book", "synth", "--columns", "0")


def test_srd_leaves_out_what_a_collected_outline_calls_unread_in_a_file_of_its_own(data, capsys, monkeypatch):
    from ttrpg_extract import tagger

    pytest.importorskip("pymupdf")
    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeOutlineTagger)
    monkeypatch.setattr(_FakeOutlineTagger, "kind", "names")  # everything from the first heading on is a list of names
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--yes-spend") == cli.EXIT_OK
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--collect") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, "srd", "--book", "synth", "--leave-unread") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "unread      by outline run outliner" in out
    assert "flow        5 block(s): 0 printed, 5 left out" in out and "left out    5 names" in out
    assert (paths.srd_dir(root, "synth") / "synth-srd-less-unread.pdf").is_file()
    # The whole one is another file, and holds every block.
    assert run(root, "srd", "--book", "synth") == cli.EXIT_OK
    assert "5 printed, 0 left out" in capsys.readouterr().out
    assert (paths.srd_dir(root, "synth") / "synth-srd-all.pdf").is_file()


def test_srd_asks_a_reader_takes_the_answers_and_leaves_out_what_stands(data, capsys):
    import json

    pytest.importorskip("pymupdf")
    root, h, body, stray = data
    assert run(root, "srd-ask", "--book", "synth", "--name", "first") == cli.EXIT_REFUSED  # what to show is not named
    assert run(root, "srd-ask", "--book", "synth", "--name", "first", "--pages", "1") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "ask         4 block(s) on 1 page(s), 4 sentence(s)" in out and "marsh" not in out and "Tumbling" not in out
    shown = (paths.srd_asks_dir(root, "synth") / "first.txt").read_text(encoding="utf-8")
    assert f"## {stray.id} | p1 | body" in shown and "[1] The old road" in shown

    answers = root / "answers.jsonl"
    answers.write_text("\n".join(json.dumps(a) for a in ({"id": stray.id, "class": "lore"}, {"id": "#/texts/99", "class": "lore"})), encoding="utf-8")
    assert run(root, "srd-take", "--book", "synth", "--name", "no-such-ask", "--answers", str(answers), "--source", "a test reader") == cli.EXIT_REFUSED
    capsys.readouterr()
    assert run(root, "srd-take", "--book", "synth", "--name", "first", "--answers", str(answers), "--source", "a test reader") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "whole       1 lore" in out and "dropped     1 a block the ask did not show" in out and "marsh" not in out

    # A second reader's answers are stored apart, compared, and never used for the cut.
    answers.write_text(json.dumps({"id": body.id, "class": "note"}), encoding="utf-8")
    assert run(root, "srd-take", "--book", "synth", "--name", "first", "--answers", str(answers), "--source", "a second test reader", "--second") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "two readers 4 block(s) and 4 sentence(s) shown to both: 0 sentence(s) taken out by both (0 called the same), 1 by the first only, 1 by the second only" in out

    assert run(root, "srd", "--book", "synth", "--mechanics") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "readings    1 stored reading(s), asked about 4 block(s)" in out
    assert "flow        5 block(s): 4 printed, 1 left out" in out and "left out    1 read as lore" in out
    assert "read        4 of 5 block(s) of the flow were shown to a reader" in out
    assert "0 example label(s) in the file's text" in out and "no rule is told from an example" not in out
    pdf = paths.srd_dir(root, "synth") / "synth-srd-mechanics.pdf"
    report = store.read_json(pdf.with_suffix(".report.json"))
    assert pdf.is_file() and report["left_out"] == {stray.id: "read as lore"} and report["read"] == 4 and report["example_labels_in_file"] == 0
    for word in ("Tumbling", "walker", "Slip", "marsh", "invented"):
        assert word not in out and word not in json.dumps(report)
    # No heading of this book is left with nothing under it, and the ask for such headings says so.
    assert "bare        0 heading(s) printed with nothing printed before the next heading" in out and report["bare_headings"] == []
    assert run(root, "srd-ask", "--book", "synth", "--name", "bare", "--bare-headings", "2") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "bare        0 heading(s)" in out and "ask         0 block(s)" in out

    # Only some pages of the book, in a file of another name.
    assert run(root, "srd", "--book", "synth", "--mechanics", "--pages", "2") == cli.EXIT_OK
    assert "flow        5 block(s): 1 printed, 4 left out" in capsys.readouterr().out
    assert (paths.srd_dir(root, "synth") / "synth-srd-mechanics-p2-2.pdf").is_file()

    # A reading made from another extraction is of another text: the build refuses to mix.
    stored = paths.srd_readings_dir(root, "synth") / "first.json"
    changed = store.read_json(stored)
    changed["extraction"] = "another"
    store.write_json(stored, changed)
    assert run(root, "srd", "--book", "synth", "--mechanics") == cli.EXIT_REFUSED
    assert "another extraction" in capsys.readouterr().out


def test_srd_writes_markdown_with_no_pdf_library_and_reads_the_file_back(data, capsys):
    import json

    root, h, body, stray = data
    capsys.readouterr()
    assert run(root, "srd", "--book", "synth", "--markdown") == cli.EXIT_OK
    out = capsys.readouterr().out
    md = paths.srd_dir(root, "synth") / "synth-srd-all.md"
    report = store.read_json(md.with_suffix(".report.json"))
    assert md.is_file() and root in md.parents and not md.with_suffix(".pdf").exists()
    assert "flow        5 block(s): 5 printed, 0 left out" in out
    assert "mended      0 paragraph(s) the extraction broke in two are printed as one" in out
    assert "read back   5 of 5 node(s) are the block at their place in the written file" in out and "5 block(s) in the file" in out
    assert "a table's first row is drawn as its header row" in out  # what the file cannot say is said every time
    assert (report["flow"], report["printed"], report["joined"], report["half_cut"]) == (5, 5, [], [])
    assert report["read_back"] == {"nodes": 5, "blocks": 5, "same": 5, "first_wrong": None}
    for word in ("Tumbling", "walker", "Slip", "marsh", "invented"):
        assert word not in out and word not in json.dumps(report)
    assert "walker" in md.read_text(encoding="utf-8")  # the words are in the file under the data directory, and nowhere else


def test_srd_prints_a_named_symbol_with_its_stored_ink_and_refuses_inks_read_for_another_extraction(tmp_path, capsys):
    from ttrpg_extract.models import SymbolInks

    b = BookBuilder()
    b.heading("Tumbling")
    hit = b.text("A tumble past a foe deals 2  harm to the walker.")
    book = b.build()
    store.save_extraction(tmp_path, "synth", {}, book)
    store.save_profile(tmp_path, profile_for(book, glyph_names={"U+E001": "zorb"}, ink_names={"#AA0000": "glim"}))
    md = paths.srd_dir(tmp_path, "synth") / "synth-srd-all.md"

    # With no inks stored the symbol is printed by its name alone, and the report says an ink is missing.
    assert run(tmp_path, "srd", "--book", "synth", "--markdown") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "inks        none stored" in out and "1 run(s) printed by the name the profile gives the symbol, 1 of them with no word for the ink" in out
    assert "deals 2 \\[zorb\\] harm" in md.read_text(encoding="utf-8") and "zorb" not in out

    inks = SymbolInks(book="synth", extraction=book.extraction_id, pages=1, blocks={hit.id: ("#AA0000",)})
    store.write_model(paths.srd_inks_path(tmp_path, "synth"), inks)
    assert run(tmp_path, "srd", "--book", "synth", "--markdown") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "inks        1 symbol(s) with an ink in 1 block(s), 0 with none" in out and "0 of them with no word for the ink" in out
    assert "deals 2 \\[glim zorb\\] harm" in md.read_text(encoding="utf-8")
    report = store.read_json(md.with_suffix(".report.json"))
    assert (report["symbols"], report["symbols_with_no_ink"], report["marks"], report["miscounted"]) == (1, 0, 0, [])

    store.write_model(paths.srd_inks_path(tmp_path, "synth"), inks.model_copy(update={"extraction": "0" * 16}))
    assert run(tmp_path, "srd", "--book", "synth", "--markdown") == cli.EXIT_REFUSED
    assert "read for another book or another extraction" in capsys.readouterr().out


def test_srd_inks_needs_a_profile_that_names_a_symbol(data, capsys):
    root, h, body, stray = data
    capsys.readouterr()
    assert run(root, "srd-inks", "--book", "synth", "--pdf", str(root / "no-such.pdf")) == cli.EXIT_REFUSED
    assert "names no symbol" in capsys.readouterr().out and not paths.srd_inks_path(root, "synth").exists()


def test_a_page_the_profile_rules_unread_is_left_out_with_what_the_outline_leaves_unread(data, capsys, monkeypatch):
    from ttrpg_extract import tagger

    root, h, body, stray = data
    profile = store.load_profile(root, "synth")
    store.save_profile(root, profile.model_copy(update={"unread_pages": {2: "contents"}}))
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeOutlineTagger)  # the outline calls everything body
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--yes-spend") == cli.EXIT_OK
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--collect") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, "srd", "--book", "synth", "--leave-unread", "--markdown") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "flow        5 block(s): 4 printed, 1 left out" in out and "left out    1 contents" in out


def test_source_writes_the_flow_with_its_metadata_and_a_manifest_and_prints_no_word_of_it(data, capsys):
    import json

    root, h, body, stray = data
    profile = store.load_profile(root, "synth")
    store.save_profile(root, profile.model_copy(update={"unread_pages": {2: "contents"}}))
    capsys.readouterr()
    assert run(root, "source", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    md = paths.source_dir(root, "synth") / "synth.md"
    manifest = store.read_json(md.with_suffix(".manifest.json"))
    assert md.is_file() and root in md.parents
    # No outline is collected: nothing is left unread by kind, and the page the profile rules unread is still beside the file.
    assert "no outline is collected for this extraction" in out and "1 block(s) on pages the profile rules unread" in out
    assert "beside it   1 contents" in out and "read back   4 of 4 entr(y/ies)" in out and "accounted   5 of 5 block(s) once" in out
    # Every run draws the pages beside the document, and with no PDF it says they are blank.
    assert "0 in no entry and not listed" in out and "drawn on blank pages: no PDF was given" in out
    assert (paths.source_audit_dir(root, "synth") / "index.html").is_file()
    assert manifest["made_from"]["outline"] == "none" and manifest["made_from"]["inks"] == "none" and manifest["check"]["clean"] is True
    for word in ("Tumbling", "walker", "Slip", "marsh", "invented"):
        assert word not in out and word not in json.dumps(manifest)
    text = md.read_text(encoding="utf-8")
    assert "walker" in text and "invented" not in text and f'<!-- {{"id":"{body.id}","kind":"text",' in text


def test_source_leaves_out_what_a_collected_outline_calls_unread_and_refuses_a_run_it_does_not_hold(data, capsys, monkeypatch):
    from ttrpg_extract import tagger

    root, h, body, stray = data
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeOutlineTagger)
    monkeypatch.setattr(_FakeOutlineTagger, "kind", "names")
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--yes-spend") == cli.EXIT_OK
    assert run(root, "outline", "--book", "synth", "--model", "outliner", "--collect") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, "source", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "unread      by outline run outliner: 5 block(s)" in out and "beside it   5 names" in out
    assert run(root, "source", "--book", "synth", "--outline-run", "nobody") == cli.EXIT_REFUSED
    assert "REFUSED: no collected outline run named nobody" in capsys.readouterr().out



def test_tags_writes_the_store_beside_the_book_and_source_carries_it(data, capsys):
    import json

    root, h, body, stray = data
    assert run(root, "requests", "--book", "synth", "--all") == cli.EXIT_OK
    capsys.readouterr()
    assert run(root, "tags", "--book", "synth") == cli.EXIT_OK
    assert "refused: 1 tag: not collected" in capsys.readouterr().out
    store_responses(root, h, body)
    home = paths.tags_dir(root, "synth", prompt.PROMPT_VERSION)
    requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
    store.write_json(home / "batch.json", {"model": "synthetic", "collected_sha": store.jsonl_digest(requests)})
    assert run(root, "tags", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    home = paths.tagstore_dir(root, "synth")
    assert "tag runs    1 code, 1 tag read; refused: none" in out and "tags        " in out and (home / "tags.jsonl").is_file()
    assert (home / "registry.json").is_file() and "registers   " in out
    manifest = store.read_json(home / "manifest.json")
    assert manifest["refused"] == {} and manifest["tags"] >= 1
    assert run(root, "source", "--book", "synth") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "0 block(s) whose items an entry holds and does not carry" in out
    md = paths.source_dir(root, "synth") / "synth.md"
    assert f'<!-- {{"id":"{h.id}","kind":"heading",' in md.read_text(encoding="utf-8") and '"tags":["entry:mechanic~run"]' in md.read_text(encoding="utf-8")
    for word in ("Tumbling", "walker", "Slip", "marsh", "invented"):
        assert word not in out and word not in json.dumps(manifest)


# -- terse lines and their second reading (D148) -----------------------------


class _FakeCompactTagger(_FakePartsTagger):
    last_usage = {"input_tokens": 300, "output_tokens": 60}

    def submit(self, requests):
        return "batch-compact"

    def collect(self, batch_id, requests):
        from ttrpg_extract import compact

        out = []
        for r in requests:
            sections = [
                {"block_id": h, "lines": [{"sentences": [1], "text": "Tumble past 1 foe/round, no blow."}], "cuts": [{"sentence": 2, "why": "explanation"}, {"sentence": 3, "why": "broken"}]}
                for h in compact.by_heading(r)
            ]
            out.append(RawTagResult(request_id=r.request_id, prompt_version=self.spec.version, model=self.model, payload={"sections": sections}))
        return out


class _FakeRereadTagger(_FakePartsTagger):
    last_usage = {"input_tokens": 200, "output_tokens": 20}

    def submit(self, requests):
        return "batch-reread"

    def collect(self, batch_id, requests):
        from ttrpg_extract import compact

        return [
            RawTagResult(request_id=r.request_id, prompt_version=self.spec.version, model=self.model, payload={"sections": [{"block_id": h, "losses": []} for h in compact.by_heading(r)]})
            for r in requests
        ]


def test_terse_lines_are_asked_collected_read_again_and_then_print(data, capsys, monkeypatch):
    from ttrpg_extract import compact, reread, tagger

    root, h, body, stray = data
    assert run(root, "reread", "--book", "synth", "--model", "m", "--pages", "1") == cli.EXIT_REFUSED
    assert "no compaction of its sections is stored" in capsys.readouterr().out
    sized = ("compact", "--book", "synth", "--model", "m", "--pages", "1")
    assert run(root, *sized) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 compaction request(s)" in out and "1 of the book's 1 section(s) with sentences" in out and "sentences 3," in out
    assert "--yes-spend" in out and "walker" not in out and not paths.book_dir(root, "synth").joinpath("compact").exists()
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeCompactTagger)
    assert run(root, *sized, "--yes-spend") == cli.EXIT_OK
    assert run(root, "compact", "--book", "synth", "--model", "m", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "1 section(s) meet every check, 0 held" in out and "1 explanation, 1 broken" in out and "Tumble" not in out

    cal = cli._calibration(root, "synth")
    made, _ = compact.stored(root, cal)
    assert made.prints(h.id) == "not read again"
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", _FakeRereadTagger)
    assert run(root, "reread", "--book", "synth", "--model", "m", "--pages", "1", "--yes-spend") == cli.EXIT_OK
    assert run(root, "reread", "--book", "synth", "--model", "m", "--collect") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert f"reading   compaction run {made.run}" in out and "1 of 1 section(s) listed, 0 not read" in out
    batch = store.read_json(paths.reread_dir(root, "synth", reread.PROMPT_VERSION, "m") / "batch.json")
    assert batch["compaction"] == made.run and batch["extraction"] == cal.book.extraction_id
    again, _ = compact.stored(root, cal)
    assert again.prints(h.id) == "" and again.reread_run == f"{reread.PROMPT_VERSION}/m"
