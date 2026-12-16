"""The LLM corrections step: requests only where code found something, the
page image carried by reference, and every proposal re-checked."""

from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace as NS

import pytest
from synth import PAGE_H, PAGE_W, BookBuilder, profile_for

from ttrpg_extract import cli, connections, modelfixes, paths, prompt, readings, store, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, Block, PageRequest, RawTagResult, Span
from ttrpg_extract.ocr import META, Line, Reading

CLEAN = "A warden may cross one span of mist each round, and no more."
MISREAD = "The vorl of Hesk is reckoned by the ninth wend of the year."
OCR_SAYS = ("The vorl of Hesk is reckoned", "by the tenth wend of the year", "Zorp quell brindle mistfall")


def jpeg(width: int = 32, height: int = 16, fill: bytes = b"") -> bytes:
    """A JPEG header with a frame of the given size: enough for its size to be read."""
    return b"\xff\xd8\xff\xe0\x00\x04\x00\x00\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x03" + b"\x00" * 9 + fill + b"\xff\xd9"


def line_in(block: Block, text: str, row: int = 0, score: float = 0.99) -> Line:
    box = block.bbox
    top = box.top + 1.0 + row * 10.0
    return Line((box.x0 + 1.0, top, box.x1 - 1.0, top + 9.0), text, score)


def book_of():
    """Two pages: the first clean, the second with a block OCR reads otherwise."""
    b = BookBuilder()
    b.heading("Mistwalk")
    clean = b.text(CLEAN)
    b.page_turn()
    b.heading("Reckoning")
    misread = b.add(MISREAD, height=40.0)
    after = b.text("Each tarrow pays twelve ilmar at the turn of the season.")
    book = b.build()
    return Calibration(book, profile_for(book)), clean, misread, after


def reading_of(cal, clean, misread, extra=()):
    lines = {1: (line_in(clean, CLEAN),), 2: (*(line_in(misread, t, n) for n, t in enumerate(OCR_SAYS)), *extra)}
    return Reading({"engine": "synthetic"}, {p: (PAGE_W, PAGE_H) for p in (1, 2)}, lines)


def store_reading(root, reading: Reading) -> None:
    home = paths.ocr_dir(root, "synth")
    home.mkdir(parents=True, exist_ok=True)
    (home / META).write_text(json.dumps({"made_from": dict(reading.made_from), "unusable": {}}), encoding="utf-8")
    for page, lines in reading.lines.items():
        rows = [[*line.box, line.text, line.score] for line in lines]
        (home / f"page-{page:04d}.json").write_text(json.dumps({"page": page, "size": list(reading.sizes[page]), "lines": rows}), encoding="utf-8")


def store_image(root, page: int, data: bytes) -> None:
    path = paths.source_audit_dir(root, "synth") / f"page-{page:04d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def store_record(root, cal, **changes) -> None:
    """What `source` records beside its pictures: the extraction and the profile they were drawn from."""
    from ttrpg_extract import sourcedoc

    made = {"extraction": cal.book.extraction_id, "profile": sourcedoc.profile_digest(cal), "pdf": True, **changes}
    store.write_json(paths.source_audit_record(root, "synth"), made)


@pytest.fixture
def made(tmp_path):
    cal, clean, misread, after = book_of()
    store_reading(tmp_path, reading_of(cal, clean, misread))
    store_image(tmp_path, 2, jpeg())
    store_record(tmp_path, cal)
    requests = modelfixes.build_requests(cal, root=tmp_path)
    return NS(root=tmp_path, cal=cal, clean=clean, misread=misread, after=after, requests=requests)


def raw(request: PageRequest, proposals, error=None) -> RawTagResult:
    payload = None if error else {"proposals": proposals}
    return RawTagResult(request_id=request.request_id, prompt_version=modelfixes.PROMPT_VERSION, model="m", payload=payload, error=error)


def proposal(action, block_id, other="", words="", was="", now="", role=""):
    return {"action": action, "block_id": block_id, "other_block_id": other, "opening_words": words, "as_extracted": was, "as_printed": now, "role": role}


# -- requests ---------------------------------------------------------------


def test_a_request_is_made_only_for_a_page_with_a_finding(made):
    assert [r.request_id for r in made.requests] == ["synth-f0002"]
    (request,) = made.requests
    assert [f.kind for f in request.repair.findings] == [readings.DIFFERS]
    assert request.repair.findings[0].block_id == made.misread.id
    assert made.misread.id in {b.id for b in request.blocks} and made.clean.id not in {b.id for b in request.blocks}
    shown = [x.text for x in request.repair.ocr if not x.agrees]
    assert "by the tenth wend of the year" in shown and "The vorl of Hesk is reckoned" not in shown
    assert "by the tenth wend of the year" in modelfixes.render(request)


def test_with_no_ocr_and_no_other_finding_nothing_is_asked():
    cal, *_ = book_of()
    assert modelfixes.build_requests(cal) == ()


def test_the_page_image_is_carried_by_reference_with_its_digest(made):
    (request,) = made.requests
    data = jpeg()
    assert request.image.path == "source/audit/page-0002.jpg"
    assert request.image.sha256 == hashlib.sha256(data).hexdigest() and request.image.size == len(data)
    assert (request.image.width, request.image.height) == (32, 16) and request.image.media_type == "image/jpeg"
    assert "base64" not in request.model_dump_json() and len(request.model_dump_json()) < 5000
    assert tagger.page_image(request, modelfixes.spec(made.root)) == ("image/jpeg", data)


def test_a_page_image_that_changed_or_cannot_be_read_is_refused(made):
    (request,) = made.requests
    with pytest.raises(tagger.ImageError, match="no data directory"):
        tagger.page_image(request, modelfixes.spec())
    store_image(made.root, 2, jpeg(fill=b"\x01"))
    with pytest.raises(tagger.ImageError, match="changed"):
        tagger.page_image(request, modelfixes.spec(made.root))
    (paths.source_audit_dir(made.root, "synth") / "page-0002.jpg").unlink()
    with pytest.raises(tagger.ImageError, match="not there"):
        tagger.page_image(request, modelfixes.spec(made.root))
    away = request.model_copy(update={"image": request.image.model_copy(update={"path": "../other/page.jpg"})})
    with pytest.raises(tagger.ImageError, match="outside"):
        tagger.page_image(away, modelfixes.spec(made.root))


def test_a_request_made_before_the_image_field_dumps_and_digests_as_it_did():
    block = Block(id="#/texts/0", order=0, label="text", spans=(Span(page=1, bbox=BBox(x0=1.0, top=2.0, x1=3.0, bottom=4.0)),), text="Zorp.")
    request = PageRequest(request_id="synth-p0001", book="synth", page=1, blocks=(block,))
    before = {
        "request_id": "synth-p0001", "book": "synth", "page": 1,
        "blocks": [block.model_dump(mode="json")],
        "context_before": [], "context_elided": 0, "context_after": [], "window": "fixed", "cues": {},
    }  # fmt: skip
    assert request.model_dump(mode="json") == before
    assert store.jsonl_digest([request]) == hashlib.sha256((store.dumps(before) + "\n").encode("utf-8")).hexdigest()
    assert PageRequest.model_validate_json(store.dumps(before)) == request


def test_a_page_where_ocr_reads_a_purchasers_line_outside_furniture_is_not_asked(tmp_path):
    cal, clean, misread, after = book_of()
    stamp = Line((40.0, PAGE_H - 30.0, 400.0, PAGE_H - 20.0), "Licensed to buyer@example.com order 1234567", 0.99)
    store_reading(tmp_path, reading_of(cal, clean, misread, extra=(stamp,)))
    built = modelfixes.build(cal, modelfixes.inputs(cal, tmp_path))
    assert built.requests == () and built.skipped == {modelfixes.STAMP_IN_OCR: 1}
    assert "1 page(s): " + modelfixes.STAMP_IN_OCR in modelfixes.render_local(built)


def test_the_books_own_words_for_the_page_are_shown_when_made_from_this_extraction(tmp_path):
    cal, clean, misread, after = book_of()
    store_reading(tmp_path, reading_of(cal, clean, misread))
    at = cal.book.extraction_id
    store.write_json(paths.abbreviations_path(tmp_path, "synth"), {"extraction": at, "abbreviations": {"WP": {"senses": [{"words": "warden points"}]}}})
    store.write_json(paths.navigation_path(tmp_path, "synth"), {"extraction": at, "index": [{"term": "wend", "page": 2, "blocks": [misread.id]}, {"term": "mist", "page": 1}]})
    store.write_json(paths.tagstore_dir(tmp_path, "synth") / "registry.json", {"extraction": at, "keywords": {"tarrow": {}, "glimmer": {}}})
    (request,) = modelfixes.build_requests(cal, root=tmp_path)
    assert request.repair.terms == ("wend",) and request.repair.keywords == ("tarrow",)
    assert request.repair.abbreviations == (), "WP is not printed on the page"
    assert request.image is None, "no source audit was written"
    store.write_json(paths.navigation_path(tmp_path, "synth"), {"extraction": "another", "index": [{"term": "wend", "page": 2}]})
    built = modelfixes.build(cal, modelfixes.inputs(cal, tmp_path))
    assert built.requests[0].repair.terms == () and any("navigation.json" in n for n in built.notes)


# -- the tool ---------------------------------------------------------------


def test_the_tool_has_no_verdict_and_every_field_is_required():
    schema = modelfixes.tool_definition()["input_schema"]
    assert prompt.verdict_fields(schema) == ()
    item = schema["properties"]["proposals"]["items"]
    assert set(item["required"]) == set(item["properties"]) and item["additionalProperties"] is False
    assert item["properties"]["action"]["enum"] == ["join", "fuse", "reading", "heading_or_body"]
    assert modelfixes.PROMPT_VERSION.startswith(modelfixes.VERSION_PREFIX + "-")


# -- verification -----------------------------------------------------------


def test_an_id_the_request_did_not_show_is_dropped_and_counted(made):
    (request,) = made.requests
    page = modelfixes.verify(request, raw(request, [
        proposal("heading_or_body", made.clean.id, role="heading"),
        proposal("join", made.misread.id, "#/texts/99", "Each tarrow"),
        proposal("join", made.misread.id, made.misread.id, "The vorl"),
    ]))  # fmt: skip
    assert page.proposals == () and page.claimed == 3
    assert page.dropped == {"unknown_block_id": 2, "same_block": 1}


def test_a_join_holds_only_when_its_opening_words_open_the_block(made):
    (request,) = made.requests
    page = modelfixes.verify(request, raw(request, [
        proposal("join", made.misread.id, made.after.id, "Each  TARROW pays"),
        proposal("join", made.misread.id, made.after.id, "twelve ilmar"),
    ]))  # fmt: skip
    assert [(p.action, p.other_block_id) for p in page.proposals] == [("join", made.after.id)]
    assert page.dropped == {"words_not_at_start": 1}


def test_a_readings_replacement_must_be_printed_in_the_pages_ocr(made):
    (request,) = made.requests
    page = modelfixes.verify(request, raw(request, [
        proposal("reading", made.misread.id, was="ninth wend", now="tenth wend"),
        proposal("reading", made.misread.id, was="ninth wend", now="fourth wend"),
        proposal("reading", made.misread.id, was="seventh wend", now="tenth wend"),
        proposal("reading", made.misread.id, was="of the year", now="of the year"),
        proposal("reading", made.misread.id, was="ninth wend", now="tenth wend"),
    ]))  # fmt: skip
    assert [(p.as_extracted, p.as_printed) for p in page.proposals] == [("ninth wend", "tenth wend")]
    assert page.dropped == {"no_change": 1, "not_in_block": 1, "not_in_ocr": 1, "repeated": 1}


def test_a_fuse_needs_two_parts_of_one_kind_and_a_kind_change_must_change_something(made):
    (request,) = made.requests
    heading = next(b for b in request.blocks if b.label == "section_header")
    page = modelfixes.verify(request, raw(request, [
        proposal("fuse", made.misread.id, made.after.id),
        proposal("heading_or_body", heading.id, role="heading"),
        proposal("heading_or_body", heading.id, role="body"),
        proposal("heading_or_body", heading.id, role="maybe"),
        {"action": "rewrite", "block_id": heading.id},
    ]))  # fmt: skip
    assert [(p.action, p.role) for p in page.proposals] == [("heading_or_body", "body")]
    assert page.dropped == {"malformed": 2, "no_change": 1, "not_two_parts": 1}


def test_verify_all_counts_errors_and_the_summary_is_structural(made):
    (request,) = made.requests
    pages = modelfixes.verify_all(made.requests, [raw(request, [], error="stop_reason: max_tokens")])
    assert pages[0].error == "stop_reason: max_tokens"
    assert modelfixes.verify_all(made.requests, [])[0].error == "no stored response"
    text = modelfixes.render_summary(modelfixes.verify_all(made.requests, [raw(request, [proposal("reading", made.misread.id, was="ninth wend", now="tenth wend")])]))
    assert "1 kept: 1 reading" in text and "R1" in text and MISREAD not in text


# -- the workers carry the image --------------------------------------------


def test_the_batch_request_carries_the_image_before_the_text_and_a_changed_image_sends_nothing(made):
    from test_tagger import worker

    (request,) = made.requests
    spec = modelfixes.spec(made.root)
    w, batches = worker(spec=spec)
    content = w.params(request)["messages"][0]["content"]
    assert content[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg()).decode("ascii")}}
    assert content[1] == {"type": "text", "text": modelfixes.render(request)}
    plain = request.model_copy(update={"image": None})
    assert w.params(plain)["messages"][0]["content"] == modelfixes.render(plain), "without an image the content is the text as before"
    store_image(made.root, 2, jpeg(fill=b"\x02"))
    with pytest.raises(tagger.ImageError):
        w.submit([request])
    assert "create" not in batches.calls


def test_a_local_server_gets_the_image_as_a_data_uri_and_a_changed_one_sends_nothing(made):
    from test_tagger import FakeServers, completion, local

    (request,) = made.requests
    servers = FakeServers(lambda e, b: completion({"proposals": []}))
    w = local(servers, spec=modelfixes.spec(made.root))
    content = w.params(request)["messages"][1]["content"]
    assert content[0]["type"] == "image_url" and content[0]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(jpeg()).decode("ascii")
    assert content[1] == {"type": "text", "text": modelfixes.render(request)}
    (answer,) = w.tag([request])
    assert answer.error is None and answer.payload == {"proposals": []}
    store_image(made.root, 2, jpeg(fill=b"\x03"))
    servers.posts.clear()
    with pytest.raises(tagger.ImageError):
        w.tag([request])
    assert servers.posts == []


def test_claude_code_is_not_asked_a_request_with_an_image(made):
    asked = []
    w = connections.ClaudeCodeTagger("claude-haiku-5-5", spec=modelfixes.spec(made.root), run=lambda *a, **k: asked.append(a))
    assert w.tag(made.requests) == () and asked == []
    assert w.down == {"claude": connections.NO_IMAGES}


def test_the_estimate_counts_images_without_reading_them(made):
    size = tagger.estimate(made.requests, modelfixes.spec())
    assert size["images"] == 1 and size["image_bytes"] == len(jpeg()) and size["image_tokens"] == 1
    assert "images" not in tagger.estimate([r.model_copy(update={"image": None}) for r in made.requests], modelfixes.spec())
    assert tagger.image_tokens(918, 1188) == 1455 and tagger.image_tokens(3000, 1500) == tagger.image_tokens(1568, 784)


# -- the command ------------------------------------------------------------


def test_the_fixes_command_sizes_without_sending_and_a_run_is_stored_and_read_back(made, capsys, monkeypatch):
    root = made.root
    store.save_extraction(root, "synth", {}, made.cal.book)
    store.save_profile(root, made.cal.profile)
    run = lambda *argv: cli.main(["--data-dir", str(root), "fixes", "--book", "synth", "--model", "some-model", *argv])  # noqa: E731
    assert run() == cli.EXIT_REFUSED and "--all" in capsys.readouterr().out
    assert run("--all") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "1 corrections request(s)" in out and "1 differs" in out and '"images": 1' in out and "--yes-spend" in out
    home = paths.fixes_dir(root, "synth", modelfixes.PROMPT_VERSION, "some-model")
    assert not home.exists()

    sent = {}

    class Fake:
        def __init__(self, model, *, effort=None, spec=None, max_tokens=None):
            self.model, self.spec = model, spec

        def submit(self, requests):
            sent["content"] = [AnthropicParams(self.spec).content(r) for r in requests]
            return "batch-fixes"

        def status(self, batch_id):
            return tagger.BatchStatus(batch_id=batch_id, processing_status="ended")

        def collect(self, batch_id, requests):
            return [raw(r, [proposal("reading", made.misread.id, was="ninth wend", now="tenth wend")]) for r in requests]

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", Fake)
    assert run("--all", "--yes-spend") == cli.EXIT_OK
    assert sent["content"][0][0]["type"] == "image", "the spec the command gives the worker reads the page image"
    assert modelfixes.stored(root, made.cal) == (None, "no corrections run (`fixes`) is collected for this extraction")
    assert run("--collect") == cli.EXIT_OK
    assert "1 kept: 1 reading" in capsys.readouterr().out
    pages, name = modelfixes.stored(root, made.cal)
    assert name == f"{modelfixes.PROMPT_VERSION}/some-model" and pages[0].proposals[0].as_printed == "tenth wend"
    assert not paths.profile_path(root, "synth").read_text(encoding="utf-8").count("tenth"), "nothing is written to the profile"


_REAL_BATCH_TAGGER = tagger.AnthropicBatchTagger


class AnthropicParams:
    """The content the real batch worker would send for a request, with no client."""

    def __init__(self, spec):
        self.worker = _REAL_BATCH_TAGGER("claude-haiku-5-5", client=object(), spec=spec)

    def content(self, request):
        return self.worker.params(request)["messages"][0]["content"]


# -- the other findings, and what keeps a page or its picture back -----------


def test_an_unfinished_paragraph_shows_the_next_pages_first_blocks_and_a_join_there_holds():
    b = BookBuilder()
    b.heading("Vaulting")
    broken = b.text("A warden who vaults a low wall of the old keep at a run, and who keeps a hand on the stones, and so it goes")
    b.page_turn()
    head = b.heading("Tolls")
    goes_on = b.text("Mistfall. Each tarrow pays twelve ilmar.")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    (request,) = modelfixes.build_requests(cal)
    assert request.request_id == "synth-f0001" and request.image is None
    assert [(f.kind, f.block_id) for f in request.repair.findings] == [(modelfixes.UNFINISHED, broken.id)]
    assert {head.id, goes_on.id} <= {b.id for b in request.blocks}, "the next page's first blocks are citable"
    page = modelfixes.verify(request, raw(request, [proposal("join", broken.id, goes_on.id, "Mistfall. Each tarrow")]))
    assert [(p.action, p.block_id, p.other_block_id) for p in page.proposals] == [("join", broken.id, goes_on.id)] and not page.dropped


def test_a_table_a_page_turn_may_split_is_asked_until_ruled_and_a_fuse_of_its_parts_holds():
    b = BookBuilder()
    b.text("The tolls of the old road, by the roll of a die.")
    a = b.table([["Roll", "Result"], ["1", "Zorp"], ["2", "Quell"]])
    b.page_turn()
    second = b.table([["3", "Brindle"], ["4", "Varn"]])
    b.text("Each tarrow pays twelve ilmar at the turn of the season.")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    (request,) = modelfixes.build_requests(cal)
    assert [(f.kind, f.block_id, f.other_id) for f in request.repair.findings] == [(modelfixes.SPLIT_TABLE, a.id, second.id)]
    page = modelfixes.verify(request, raw(request, [proposal("fuse", a.id, second.id)]))
    assert [(p.action, p.other_block_id) for p in page.proposals] == [("fuse", second.id)]
    ruled = Calibration(book, profile_for(book, fuse_ids=((a.id, second.id),)))
    assert modelfixes.build_requests(ruled) == ()


def test_a_page_holding_a_block_held_back_is_not_asked(made, monkeypatch):
    from ttrpg_extract import gates

    monkeypatch.setattr(gates, "not_to_print", lambda cal: {made.after.id: gates.STAMP_LINE})
    built = modelfixes.build(made.cal, modelfixes.inputs(made.cal, made.root))
    assert built.requests == () and built.skipped == {modelfixes.HELD_BACK: 1}


def test_a_faint_purchasers_line_still_keeps_the_page_back(tmp_path):
    cal, clean, misread, after = book_of()
    faint = Line((40.0, PAGE_H - 30.0, 400.0, PAGE_H - 20.0), "buyer@example.com", 0.2)
    store_reading(tmp_path, reading_of(cal, clean, misread, extra=(faint,)))
    built = modelfixes.build(cal, modelfixes.inputs(cal, tmp_path))
    assert built.requests == () and built.skipped == {modelfixes.STAMP_IN_OCR: 1}


def test_a_picture_no_ocr_of_its_page_has_checked_is_not_sent(tmp_path):
    b = BookBuilder()
    b.text("The tolls of the old road, by the roll of a die.")
    b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    b.table([["2", "Quell"]])
    book = b.build()
    cal = Calibration(book, profile_for(book))
    store_image(tmp_path, 1, jpeg())
    built = modelfixes.build(cal, modelfixes.inputs(cal, tmp_path))
    assert [r.image for r in built.requests] == [None] and built.unchecked == 1
    assert modelfixes.NO_OCR_FOR_IMAGE in modelfixes.render_local(built)


def test_a_connection_not_given_pictures_is_refused_before_anything_is_written(made, capsys, monkeypatch):
    root = made.root
    store.save_extraction(root, "synth", {}, made.cal.book)
    store.save_profile(root, made.cal.profile)
    monkeypatch.setattr(connections, "worker", lambda connection, model, *, home, spec, max_tokens, effort=None: connections.Turns(connections.ClaudeCodeTagger(model, spec=spec), home))
    argv = ["--data-dir", str(root), "fixes", "--book", "synth", "--model", "claude-haiku-5-5", "--connection", "plan", "--all", "--yes-spend"]
    assert cli.main(argv) == cli.EXIT_REFUSED
    assert "not given pictures" in capsys.readouterr().out
    assert not paths.fixes_dir(root, "synth", modelfixes.PROMPT_VERSION, "claude-haiku-5-5").exists()


# -- review fixes ------------------------------------------------------------


def test_furniture_docling_missed_on_a_page_reaches_the_model_neither_as_text_nor_as_a_reading(tmp_path):
    b = BookBuilder()
    b.text(CLEAN)
    footer = b.footer("Prepared for Vorlan Hesk")
    b.page_turn()
    misread = b.add(MISREAD, height=40.0)
    book = b.build()
    cal = Calibration(book, profile_for(book))
    assert cal.kind(footer) == "furniture"
    where = Line((footer.bbox.x0 + 1, footer.bbox.top + 1, footer.bbox.x1 - 1, footer.bbox.bottom - 1), "Prepared for Vorlan Hesk", 0.99)
    elsewhere = Line((300.0, 30.0, 560.0, 40.0), "Prepared for Vorlan Hesk", 0.99)  # in no block and in no other page's furniture box
    lines = {1: (line_in(*(b for b in book.blocks if b.text == CLEAN), CLEAN),), 2: (*(line_in(misread, t, n) for n, t in enumerate(OCR_SAYS)), where, elsewhere)}
    store_reading(tmp_path, Reading({"engine": "synthetic"}, {p: (PAGE_W, PAGE_H) for p in (1, 2)}, lines))
    (request,) = modelfixes.build_requests(cal, root=tmp_path)
    assert not [x for x in request.repair.ocr if "Vorlan" in x.text]
    page = modelfixes.verify(request, raw(request, [proposal("reading", misread.id, was="ninth wend", now="Vorlan Hesk")]))
    assert page.proposals == () and page.dropped == {"not_in_ocr": 1}


def test_a_picture_drawn_from_another_profile_or_with_no_record_is_not_sent(made):
    cal, root = made.cal, made.root
    built = modelfixes.build(cal, modelfixes.inputs(cal, root))
    assert built.requests[0].image is not None and modelfixes.SENT_WITH_PICTURES in modelfixes.render_local(built)
    store_record(root, cal, profile="another")
    built = modelfixes.build(cal, modelfixes.inputs(cal, root))
    assert built.requests[0].image is None and built.stale == 1 and "another profile" in modelfixes.render_local(built)
    assert modelfixes.SENT_WITH_PICTURES not in modelfixes.render_local(built)
    paths.source_audit_record(root, "synth").unlink()
    built = modelfixes.build(cal, modelfixes.inputs(cal, root))
    assert built.requests[0].image is None and "no record" in built.stale_why


def test_the_source_command_records_what_its_pictures_were_drawn_from(made):
    from ttrpg_extract import sourcedoc

    store.save_extraction(made.root, "synth", {}, made.cal.book)
    store.save_profile(made.root, made.cal.profile)
    assert cli.main(["--data-dir", str(made.root), "source", "--book", "synth"]) == cli.EXIT_OK
    record = store.read_json(paths.source_audit_record(made.root, "synth"))
    assert record["extraction"] == made.cal.book.extraction_id and record["profile"] == sourcedoc.profile_digest(made.cal)
    assert record["pdf"] is False, "no PDF was given: the blocks were drawn on blank pages"


def unfinished_book():
    b = BookBuilder()
    head_1 = b.heading("Vaulting")
    broken = b.text("A warden who vaults a low wall of the old keep at a run, and who keeps a hand on the stones, and so it goes")
    b.page_turn()
    head_2 = b.heading("Tolls")
    goes_on = b.text("Mistfall. Each tarrow pays twelve ilmar.")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    (request,) = modelfixes.build_requests(cal)
    return request, head_1, broken, head_2, goes_on


def test_a_reading_or_a_kind_on_a_block_of_another_page_is_dropped():
    request, head_1, broken, head_2, goes_on = unfinished_book()
    assert request.page == 1
    page = modelfixes.verify(request, raw(request, [
        proposal("reading", goes_on.id, was="Mistfall", now="Mistfell"),
        proposal("heading_or_body", head_2.id, role="body"),
        proposal("join", goes_on.id, head_2.id, "Tolls"),
    ]))  # fmt: skip
    assert page.proposals == () and page.dropped == {"not_on_page": 3}


def test_a_reading_must_be_whole_words_within_one_line_shown(made):
    (request,) = made.requests
    page = modelfixes.verify(request, raw(request, [
        proposal("reading", made.misread.id, was="ninth", now="tent"),
        proposal("reading", made.misread.id, was="ninth", now="t"),
        proposal("reading", made.misread.id, was="year.", now="year Zorp quell"),
        proposal("reading", made.misread.id, was="nint", now="tenth"),
        proposal("reading", made.misread.id, was="ninth wend", now="vorl of Hesk"),
        proposal("reading", made.misread.id, was="ninth", now="tenth"),
    ]))  # fmt: skip
    assert [(p.as_extracted, p.as_printed) for p in page.proposals] == [("ninth", "tenth")]
    assert page.dropped == {"not_in_block": 1, "not_in_ocr": 3, "too_short": 1}


def test_a_join_is_long_enough_and_forward_a_fuse_is_one_pair_and_a_table_has_no_kind():
    request, head_1, broken, head_2, goes_on = unfinished_book()
    page = modelfixes.verify(request, raw(request, [
        proposal("join", broken.id, goes_on.id, "M"),
        proposal("join", broken.id, head_1.id, "Vaulting"),
        proposal("join", broken.id, head_2.id, "Tolls"),
    ]))  # fmt: skip
    assert page.dropped == {"backwards": 1, "too_short": 1}
    assert [p.other_block_id for p in page.proposals] == [head_2.id], "a block shorter than the minimum is named whole"

    b = BookBuilder()
    b.text("The tolls of the old road, by the roll of a die.")
    a = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    second = b.table([["2", "Quell"]])
    book = b.build()
    (split,) = modelfixes.build_requests(Calibration(book, profile_for(book)))
    page = modelfixes.verify(split, raw(split, [
        proposal("fuse", second.id, a.id), proposal("fuse", a.id, second.id), proposal("heading_or_body", a.id, role="heading"),
    ]))  # fmt: skip
    assert [(p.block_id, p.other_block_id) for p in page.proposals] == [(a.id, second.id)]
    assert page.dropped == {"not_a_line": 1, "repeated": 1}


def test_a_split_part_held_back_is_not_named_in_the_finding(monkeypatch):
    from ttrpg_extract import gates

    b = BookBuilder()
    b.text("The tolls of the old road, by the roll of a die.")
    a = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    second = b.table([["2", "Quell"]])
    book = b.build()
    monkeypatch.setattr(gates, "not_to_print", lambda cal: {second.id: gates.STAMP_LINE})
    (request,) = modelfixes.build_requests(Calibration(book, profile_for(book)))
    assert [(f.block_id, f.other_id) for f in request.repair.findings] == [(a.id, None)]
    assert second.id not in {x.id for x in request.blocks} and second.id not in modelfixes.render(request)


def test_the_prompt_version_covers_every_finding_sentence_and_both_probes(monkeypatch):
    rendered = [modelfixes.render(r) for r in modelfixes._probes()]
    assert "No picture of this page is attached." in rendered[1] and "split_table" in rendered[1] and "text: none." in rendered[1]
    assert modelfixes.compute_version(rendered) == modelfixes.PROMPT_VERSION
    monkeypatch.setitem(modelfixes._SAYS, readings.LOOSE, "reworded")
    assert modelfixes.compute_version(rendered) != modelfixes.PROMPT_VERSION


def test_a_picture_request_does_not_make_a_page_without_one_look_cut(made):
    from test_tagger import FakeServers, completion, local

    (asked,) = made.requests
    with_image = [asked.model_copy(update={"request_id": f"synth-f{90 + n:04d}"}) for n in range(6)]
    without = [asked.model_copy(update={"request_id": f"synth-f{80 + n:04d}", "image": None}) for n in range(3)]

    def script(endpoint, body):
        content = body["messages"][1]["content"]
        chars = sum(len(tagger._text_of(m["content"])) for m in body["messages"])
        return completion({"proposals": []}, prompt_tokens=chars if isinstance(content, list) else chars // 4)  # a picture's tokens are in the count

    raws = local(FakeServers(script), spec=modelfixes.spec(made.root)).tag([*with_image, *without])
    assert [r.error for r in raws] == [None] * 9


def test_a_picture_is_read_once_per_request_and_one_that_changes_mid_run_fails_only_its_request(made, monkeypatch):
    from test_tagger import FakeServers, completion, local

    (asked,) = made.requests
    two = [asked.model_copy(update={"request_id": f"synth-f{90 + n:04d}"}) for n in range(2)]
    reads = []
    real = tagger.page_image
    monkeypatch.setattr(tagger, "page_image", lambda request, spec: reads.append(request.request_id) or real(request, spec))
    tries = []

    def script(endpoint, body):
        tries.append(1)
        if len(tries) == 1:
            raise tagger.LocalHTTPError(503, "busy")
        store_image(made.root, 2, jpeg(fill=b"\x04"))  # the picture is drawn again while the run goes on
        return completion({"proposals": []})

    w = local(FakeServers(script), spec=modelfixes.spec(made.root), patient=True, sleep=lambda s: None)
    first, second = w.tag(two)
    assert first.error is None and "changed" in second.error
    assert reads.count(two[0].request_id) == 2, "once when the run is checked, once when it is sent, and not again on the retry"
