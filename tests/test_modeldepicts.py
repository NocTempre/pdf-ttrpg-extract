"""What each picture depicts: one request per picture of the flow, its crop
carried by reference, sent only when nothing keeps it back, and every answer
checked for its form."""

from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace as NS

import pytest
from synth import PAGE_H, PAGE_W, BookBuilder, profile_for, store_crops

from ttrpg_extract import cli, connections, gates, modeldepicts, paths, prompt, sourcedoc, store, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, PageRequest, RawTagResult
from ttrpg_extract.ocr import META, Line, Reading

CAPTION = "The grey vorl of Hesk at rest."
NAMED = "Ser Hollin rides a vorl across one span of mist each round, and no more."


def book_of():
    """Two pages: on the first a picture with a caption under it, on the
    second a picture with none, and a word printed inside it."""
    b = BookBuilder()
    b.heading("Vorls")
    b.text(NAMED)
    first = b.add("", "picture", height=120.0)
    caption = b.caption(CAPTION, parent=first)
    b.page_turn()
    b.heading("Mistfall")
    second = b.add("", "picture", height=200.0)
    lettering = b.add("Hesk", bbox=BBox(x0=second.bbox.x0 + 10, top=second.bbox.top + 10, x1=second.bbox.x0 + 60, bottom=second.bbox.top + 22), parent_id=second.id)
    b.text("Each tarrow pays twelve ilmar at the turn of the season.")
    book = b.build()
    return Calibration(book, profile_for(book)), first, caption, second, lettering


def store_reading(root, lines: dict) -> None:
    home = paths.ocr_dir(root, "synth")
    home.mkdir(parents=True, exist_ok=True)
    (home / META).write_text(json.dumps({"made_from": {"engine": "synthetic"}, "unusable": {}}), encoding="utf-8")
    for page, held in lines.items():
        rows = [[*line.box, line.text, line.score] for line in held]
        (home / f"page-{page:04d}.json").write_text(json.dumps({"page": page, "size": [PAGE_W, PAGE_H], "lines": rows}), encoding="utf-8")


def line_in(block, text: str) -> Line:
    box = block.bbox
    return Line((box.x0 + 1.0, box.top + 1.0, box.x1 - 1.0, box.top + 10.0), text, 0.99)


def crops(root, cal, ids, **kw):
    store_crops(root, cal.book, ids, profile=kw.pop("profile", sourcedoc.profile_digest(cal)), **kw)


@pytest.fixture
def made(tmp_path):
    cal, first, caption, second, lettering = book_of()
    crops(tmp_path, cal, [first.id, second.id])
    store_reading(tmp_path, {1: (line_in(caption, CAPTION),), 2: (line_in(lettering, "Hesk"),)})
    built = modeldepicts.build(cal, tmp_path)
    return NS(root=tmp_path, cal=cal, first=first, caption=caption, second=second, lettering=lettering, built=built, requests=built.requests)


def raw(request: PageRequest, kinds, subjects, error=None) -> RawTagResult:
    payload = None if error else {"kinds": kinds, "subjects": subjects}
    return RawTagResult(request_id=request.request_id, prompt_version=modeldepicts.PROMPT_VERSION, model="m", payload=payload, error=error)


# -- requests ---------------------------------------------------------------


def test_each_picture_of_the_flow_is_one_request_with_its_crop_and_caption(made):
    first, second = made.requests
    assert [b.id for b in first.blocks] == [made.first.id, made.caption.id] and first.page == 1
    assert [b.id for b in second.blocks] == [made.second.id], "lettering inside a picture is not shown as text: the crop shows it"
    assert first.request_id == f"synth-g{made.first.order:05d}"
    said = modeldepicts.render(first)
    assert CAPTION in said and "It is attached." in said and "no caption" in modeldepicts.render(second)
    assert made.built.pictures == 2 and not made.built.skipped


def test_the_crop_is_carried_by_reference_with_its_whole_digest(made):
    first = made.requests[0]
    data = (paths.source_dir(made.root, "synth") / "assets" / "pictures" / f"{made.first.id.rsplit('/', 1)[-1]}.png").read_bytes()
    assert first.image.path == f"source/assets/pictures/{made.first.id.rsplit('/', 1)[-1]}.png"
    assert first.image.sha256 == hashlib.sha256(data).hexdigest() and first.image.size == len(data)
    assert (first.image.width, first.image.height, first.image.media_type) == (300, 120, "image/png")
    assert "base64" not in first.model_dump_json()
    assert tagger.page_image(first, modeldepicts.spec(made.root)) == ("image/png", data)


def test_a_picture_taken_whole_from_the_pdf_is_sent_as_its_crop_of_the_page(tmp_path):
    cal, first, caption, second, lettering = book_of()
    crops(tmp_path, cal, [first.id, second.id], whole=True)
    store_reading(tmp_path, {1: (), 2: ()})
    (request, _) = modeldepicts.build_requests(cal, root=tmp_path)
    assert request.image.path.endswith(f"/{first.id.rsplit('/', 1)[-1]}.png") and "layer" not in request.image.path


def test_with_no_data_directory_nothing_is_asked():
    cal, *_ = book_of()
    built = modeldepicts.build(cal, None)
    assert built.requests == () and built.pictures == 2 and "nothing is asked" in modeldepicts.render_local(built)


def test_a_crop_record_of_another_profile_or_naming_none_is_not_sent(tmp_path):
    cal, first, caption, second, lettering = book_of()
    store_reading(tmp_path, {1: (), 2: ()})
    for profile, why in (("0" * 16, "another"), ("", "no profile")):
        crops(tmp_path, cal, [first.id, second.id], profile=profile)
        built = modeldepicts.build(cal, tmp_path)
        assert built.requests == () and sum(built.skipped.values()) == 2, why
        assert "make the source again" in next(iter(built.skipped))
    crops(tmp_path, cal, [first.id, second.id])
    assert len(modeldepicts.build_requests(cal, root=tmp_path)) == 2


def test_the_crops_record_names_a_profile_only_when_given_one(tmp_path):
    from ttrpg_extract import pictures

    cal, *_ = book_of()
    pictures.store(tmp_path, cal.book.extraction_id, (), sourcedoc.profile_digest(cal))
    record = json.loads((tmp_path / "assets" / pictures.RECORD).read_text(encoding="utf-8"))
    assert record["profile"] == sourcedoc.profile_digest(cal)
    pictures.store(tmp_path, cal.book.extraction_id, ())
    assert "profile" not in json.loads((tmp_path / "assets" / pictures.RECORD).read_text(encoding="utf-8")), "a record without one dumps as before"


def test_a_picture_whose_page_no_ocr_has_read_is_not_asked(tmp_path):
    cal, first, caption, second, lettering = book_of()
    crops(tmp_path, cal, [first.id, second.id])
    built = modeldepicts.build(cal, tmp_path)
    assert built.requests == () and built.skipped == {modeldepicts.NO_OCR: 2}
    store_reading(tmp_path, {1: ()})
    built = modeldepicts.build(cal, tmp_path)
    assert [r.page for r in built.requests] == [1] and built.skipped == {modeldepicts.NO_OCR: 1}


def test_ocr_reading_a_purchasers_line_in_the_box_keeps_the_picture_back(tmp_path):
    cal, first, caption, second, lettering = book_of()
    crops(tmp_path, cal, [first.id, second.id])
    mark = "Prepared for jo@example.com, order 123456"
    elsewhere = Line((PAGE_W - 200.0, PAGE_H - 30.0, PAGE_W - 20.0, PAGE_H - 20.0), mark, 0.99)
    store_reading(tmp_path, {1: (line_in(first, mark),), 2: (elsewhere,)})
    built = modeldepicts.build(cal, tmp_path)
    assert [r.page for r in built.requests] == [2], "a purchaser's line outside the box is not in the crop"
    assert built.skipped == {modeldepicts.STAMP_IN_OCR: 1}


def test_a_purchasers_line_the_crop_paints_out_does_not_keep_the_picture_back(tmp_path, monkeypatch):
    cal, first, caption, second, lettering = book_of()
    mark = "Prepared for jo@example.com, order 123456"
    b = BookBuilder()
    b.blocks.extend(cal.book.blocks)
    b._n = len(cal.book.blocks)
    foot = b.add(mark, "page_footer", furniture=True, bbox=BBox(x0=first.bbox.x0, top=first.bbox.bottom - 12, x1=first.bbox.x1, bottom=first.bbox.bottom - 2))
    foot = foot.model_copy(update={"spans": (foot.spans[0].model_copy(update={"page": 1}),)})
    b.blocks[-1] = foot
    book = b.build()
    cal = Calibration(book, profile_for(book))
    monkeypatch.setattr(gates, "stamp_lines", lambda c: frozenset({gates._repeat_key(mark)}))
    crops(tmp_path, cal, [first.id, second.id])
    over = Line((foot.bbox.x0 + 1, foot.bbox.top + 1, foot.bbox.x1 - 1, foot.bbox.bottom - 1), mark, 0.99)
    store_reading(tmp_path, {1: (over,), 2: ()})
    built = modeldepicts.build(cal, tmp_path)
    assert [r.page for r in built.requests] == [1, 2] and not built.skipped, "the footer holding it is painted out of the crop"
    loose = Line((first.bbox.x0 + 1, first.bbox.top + 1, first.bbox.x1 - 1, first.bbox.top + 10), mark, 0.99)
    store_reading(tmp_path, {1: (over, loose), 2: ()})
    assert modeldepicts.build(cal, tmp_path).skipped == {modeldepicts.STAMP_IN_OCR: 1}, "one outside any painted box still keeps it back"


def test_a_block_held_back_inside_the_box_keeps_the_picture_back_and_a_held_caption_is_left_out(made, monkeypatch):
    monkeypatch.setattr(gates, "not_to_print", lambda cal: {made.lettering.id: gates.STAMP_LINE, made.caption.id: gates.STAMP_LINE})
    built = modeldepicts.build(made.cal, made.root)
    (request,) = built.requests
    assert [b.id for b in request.blocks] == [made.first.id], "the caption is left out, the picture still asked"
    assert built.skipped == {modeldepicts.HELD_BACK: 1} and built.captions_held == 1
    out = modeldepicts.render_local(built)
    assert "1 caption(s)" in out and CAPTION not in out


def test_a_purchasers_line_filed_inside_the_box_and_not_painted_keeps_the_picture_back(tmp_path):
    cal, first, caption, second, lettering = book_of()
    b = BookBuilder()
    for block in cal.book.blocks:
        b.blocks.append(block.model_copy(update={"text": "Prepared for jo@example.com, order 123456"}) if block.id == lettering.id else block)
    book = b.build()
    cal = Calibration(book, profile_for(book))
    crops(tmp_path, cal, [first.id, second.id])
    store_reading(tmp_path, {1: (), 2: ()})
    assert gates.holds_stamp_mark(cal.by_id[lettering.id].text) and not gates.stamp_lines(cal), "a line printed once is no repeating stamp, and the crop does not paint it"
    built = modeldepicts.build(cal, tmp_path)
    assert [r.page for r in built.requests] == [1] and built.skipped == {modeldepicts.STAMP_IN_BOX: 1}


def test_the_text_around_a_picture_is_shown_as_context_with_the_heading_it_stands_under(made):
    first, second = made.requests
    heading, named = made.cal.book.blocks[0], made.cal.book.blocks[1]
    assert [b.id for b in first.context_before] == [heading.id, named.id]
    assert [b.label for b in first.context_after][0] == "section_header", "the text after it runs on into the next section"
    assert not {b.id for b in (*first.context_before, *first.context_after)} & {made.caption.id, made.second.id, made.lettering.id}
    said = modeldepicts.render(first)
    assert "Text printed before it:\nHeading: Vorls\n" + NAMED in said and "Text printed after it:" in said
    mist = next(b for b in made.cal.book.blocks if b.text == "Mistfall")
    assert second.context_before[-1].id == mist.id and len(second.context_before) == modeldepicts.CONTEXT_BLOCKS
    assert gates.held_back(made.cal, made.requests)[1] == (), "nothing held back is sent as context"


def test_a_subject_the_text_around_names_is_marked_and_a_long_block_is_cut_at_a_word(made):
    first = made.requests[0]
    got = modeldepicts.verify(first, raw(first, ["character"], ["Ser Hollin", "knight", "grey vorl"]))
    assert [(x.words, x.in_caption, x.in_text) for x in got.subjects] == [("Ser Hollin", False, True), ("knight", False, False), ("grey vorl", True, False)]
    long = made.cal.book.blocks[1].model_copy(update={"text": "Hollin rides on " * 80})
    shown = modeldepicts.shown_text(long)
    assert shown.endswith(" ...") and len(shown) <= modeldepicts.CONTEXT_CHARS + 4 and "Hollin rides on" in shown


def test_text_around_a_picture_held_back_or_holding_a_purchasers_line_is_left_out_and_counted(made, monkeypatch):
    named = made.cal.book.blocks[1]
    monkeypatch.setattr(gates, "not_to_print", lambda cal: {named.id: gates.STAMP_LINE})
    built = modeldepicts.build(made.cal, made.root)
    assert all(named.id not in {b.id for b in r.context_before} for r in built.requests)
    assert built.context_held == 2 and "2 block(s) of text around a picture" in modeldepicts.render_local(built)
    assert NAMED not in modeldepicts.render_local(built)


def test_pages_and_ids_keep_the_pictures_named(made):
    assert [r.page for r in modeldepicts.build_requests(made.cal, pages=[2], root=made.root)] == [2]
    assert [r.blocks[0].id for r in modeldepicts.build_requests(made.cal, only=[made.first.id], root=made.root)] == [made.first.id]


def test_a_picture_fused_across_a_page_turn_is_one_request(tmp_path):
    from ttrpg_extract import pictures

    b = BookBuilder()
    b.heading("Map")
    left = b.add("", "picture", height=300.0)
    b.page_turn()
    right = b.add("", "picture", height=300.0)
    book = b.build()
    cal = Calibration(book, profile_for(book))
    crops(tmp_path, cal, [left.id])
    home = paths.source_dir(tmp_path, "synth")
    record = json.loads((home / "assets" / pictures.RECORD).read_text(encoding="utf-8"))
    record["pictures"][left.id]["parts"] = [{"id": left.id, "px": [300, 120], "at": [0, 0]}, {"id": right.id, "px": [300, 120], "at": [300, 0]}]
    (home / "assets" / pictures.RECORD).write_text(json.dumps(record), encoding="utf-8")
    store_reading(tmp_path, {1: (), 2: ()})
    built = modeldepicts.build(cal, tmp_path)
    (request,) = built.requests
    assert [x.id for x in request.blocks] == [left.id, right.id] and built.skipped == {modeldepicts.PART: 1}
    assert "2 parts set side by side" in modeldepicts.render(request)


def test_a_crop_that_changed_after_the_request_was_made_is_refused(made):
    first = made.requests[0]
    path = paths.book_dir(made.root, "synth") / first.image.path
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(tagger.ImageError):
        tagger.check_images([first], modeldepicts.spec(made.root))


# -- the tool and its checks --------------------------------------------------


def test_the_tool_has_no_verdict_and_every_field_is_required():
    tool = modeldepicts.tool_definition()
    schema = tool["input_schema"]
    assert tool["name"] == modeldepicts.TOOL_NAME and not prompt.verdict_fields(schema)
    assert set(schema["required"]) == set(schema["properties"]) == {"kinds", "subjects"}
    assert schema["properties"]["kinds"]["items"]["enum"] == list(modeldepicts.KINDS)
    for kind in ("creature", "map", "character", "diagram", "ornament", "other"):
        assert kind in modeldepicts.KINDS and f'"{kind}"' in modeldepicts.SYSTEM_PROMPT


def test_a_humanoid_monster_is_a_creature_and_a_character_too_only_when_named(made):
    said = modeldepicts.SYSTEM_PROMPT
    assert 'is a "creature"; it is also a "character" only when the caption or the text names it' in said
    assert 'An unnamed goblin is a "creature" only' in said
    first = made.requests[0]
    unnamed = modeldepicts.verify(first, raw(first, ["creature", "object"], ["goblin gunner", "cannon"]))
    assert unnamed.kinds == ("creature", "object") and not any(s.in_text or s.in_caption for s in unnamed.subjects)
    named = modeldepicts.verify(first, raw(first, ["creature", "character"], ["Ser Hollin", "goblin"]))
    assert named.kinds == ("creature", "character") and named.subjects[0].in_text, "the name the text prints is marked as printed"
    assert not named.dropped, "code keeps both kinds: whether the figure is humanoid, and named, it cannot see"


def test_kinds_are_from_the_list_at_most_three_and_none_twice(made):
    first = made.requests[0]
    got = modeldepicts.verify(first, raw(first, ["creature", "dragon", "creature", "map", "scene", "object"], []))
    assert got.kinds == ("creature", "map", "scene")
    assert got.dropped == {"repeated": 1, "too_many": 1, "unknown_kind": 1} and got.claimed == 6
    none = modeldepicts.verify(first, raw(first, ["beast"], []))
    assert none.kinds == () and none.dropped == {"no_kind": 1, "unknown_kind": 1}


def test_subjects_are_short_words_none_twice_and_marked_when_the_caption_prints_them(made):
    first = made.requests[0]
    said = ["grey vorl", "Grey  Vorl", "a very long winding mountain path", "", "1234", 7, "mist", *(f"thing {n}" for n in range(9))]
    got = modeldepicts.verify(first, raw(first, ["creature"], said))
    assert [s.words for s in got.subjects][:2] == ["grey vorl", "mist"] and len(got.subjects) == modeldepicts.SUBJECTS_MAX
    assert got.subjects[0].in_caption and not got.subjects[1].in_caption
    assert got.dropped == {"malformed": 1, "no_letters": 2, "repeated": 1, "too_long": 1, "too_many": 3}
    second = made.requests[1]
    assert not modeldepicts.verify(second, raw(second, ["map"], ["Hesk"])).subjects[0].in_caption, "lettering is no caption"


def test_errors_and_answers_of_the_wrong_shape_are_counted_and_the_summary_is_structural(made):
    first, second = made.requests
    pictures = modeldepicts.verify_all(made.requests, [raw(first, ["creature"], ["grey vorl", "mist"]), raw(second, None, None, error="max_tokens")])
    assert pictures[1].error == "max_tokens" and pictures[0].picture_id == made.first.id
    assert modeldepicts.verify(first, RawTagResult(request_id=first.request_id, prompt_version="x", model="m", payload={"kinds": "map"})).error == "schema_invalid"
    assert modeldepicts.verify_all(made.requests, [])[0].error == "no stored response"
    out = modeldepicts.render_summary(pictures)
    assert "2 picture(s) asked, 1 with errors" in out and "1 creature" in out and "2 kept, 1 of them in a caption, 1 in the text around" in out
    assert "grey vorl" not in out and "mist" not in out, "no subject is printed"
    assert "not checked" in out


def test_the_prompt_version_covers_the_prompt_the_rendering_and_the_limits(monkeypatch):
    before = modeldepicts.compute_version([modeldepicts.render(r) for r in modeldepicts._probes()])
    assert before == modeldepicts.PROMPT_VERSION
    monkeypatch.setattr(modeldepicts, "SUBJECTS_MAX", 9)
    assert modeldepicts.compute_version([modeldepicts.render(r) for r in modeldepicts._probes()]) != before


# -- sending ----------------------------------------------------------------


def test_the_batch_request_carries_the_crop_before_the_text(made):
    from test_tagger import worker

    first = made.requests[0]
    w, batches = worker(spec=modeldepicts.spec(made.root))
    content = w.params(first)["messages"][0]["content"]
    data = (paths.book_dir(made.root, "synth") / first.image.path).read_bytes()
    assert content[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(data).decode("ascii")}}
    assert content[1] == {"type": "text", "text": modeldepicts.render(first)}


def test_claude_code_is_not_asked_a_picture(made):
    asked = []
    w = connections.ClaudeCodeTagger("claude-haiku-5-5", spec=modeldepicts.spec(made.root), run=lambda *a, **k: asked.append(a))
    assert w.tag(made.requests) == () and asked == []


def test_the_depicts_command_sizes_without_sending_and_a_run_is_stored_and_read_back(made, capsys, monkeypatch):
    from test_modelfixes import AnthropicParams

    root = made.root
    store.save_extraction(root, "synth", {}, made.cal.book)
    store.save_profile(root, made.cal.profile)
    crops(root, made.cal, [made.first.id, made.second.id])  # the profile saved is the one the crops name
    run = lambda *argv: cli.main(["--data-dir", str(root), "depicts", "--book", "synth", "--model", "some-model", *argv])  # noqa: E731
    assert run() == cli.EXIT_REFUSED and "--all" in capsys.readouterr().out
    assert run("--all") == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "2 picture request(s)" in out and '"images": 2' in out and "2 picture(s) of book text" in out and CAPTION not in out
    home = paths.depicts_dir(root, "synth", modeldepicts.PROMPT_VERSION, "some-model")
    assert not home.exists()

    sent = {}

    class Fake:
        def __init__(self, model, *, effort=None, spec=None, max_tokens=None):
            self.model, self.spec = model, spec

        def submit(self, requests):
            sent["content"] = [AnthropicParams(self.spec).content(r) for r in requests]
            return "batch-depicts"

        def status(self, batch_id):
            return tagger.BatchStatus(batch_id=batch_id, processing_status="ended")

        def collect(self, batch_id, requests):
            return [raw(r, ["creature"], ["grey vorl"]) for r in requests]

    monkeypatch.setattr(tagger, "AnthropicBatchTagger", Fake)
    assert run("--all", "--yes-spend") == cli.EXIT_OK
    assert sent["content"][0][0]["type"] == "image", "the spec the command gives the worker reads the crop"
    assert modeldepicts.stored(root, made.cal) == (None, "no picture run (`depicts`) is collected for this extraction")
    assert run("--collect") == cli.EXIT_OK
    assert "2 creature" in capsys.readouterr().out
    pictures, name = modeldepicts.stored(root, made.cal)
    assert name == f"{modeldepicts.PROMPT_VERSION}/some-model"
    assert [(p.picture_id, p.kinds, p.subjects[0].in_caption) for p in pictures] == [(made.first.id, ("creature",), True), (made.second.id, ("creature",), False)]
