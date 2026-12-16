"""The tag store: every stored classification as one record per tag, with its
run and its check (D102); what each run was shown; the checks derived from
several runs; the projection of section tags; and the refusals."""

from __future__ import annotations

import json
from typing import get_args

from synth import BookBuilder, profile_for

from ttrpg_extract import audience, modelparts, modelties, outline, paths, prompt, sourcedoc, store, tagstore, textnorm
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BlockRole, EntryKind, LocatedRole, RawTagResult, RulePartRole, SectionKind, SrdClass, SrdReading

WORDS = ("Vaulting", "gribble", "Tumbling", "snibbet", "Quorling", "marsh")


def book():
    b = BookBuilder()
    h1 = b.heading("Vaulting")
    p1 = b.text("Vaulting lets a roller hop over a low gribble wall in one move.")
    ex = b.text("Example: a roller vaults the wall and lands beside the snibbet.")
    h2 = b.heading("Tumbling")
    p2 = b.text("A walker may tumble past one snibbet in each round without a blow.")
    h3 = b.heading("Quorling")
    p3 = b.text("Quorling is the trade of the folk of the salt marsh, and no rule.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    return cal, dict(h1=h1, p1=p1, ex=ex, h2=h2, p2=p2, h3=h3, p3=p3)


def write_run(home, requests, payloads, **batch):
    store.write_jsonl(home / "requests.jsonl", requests)
    raws = [RawTagResult(request_id=r.request_id, prompt_version="v", model="synthetic", payload=payloads.get(r.request_id, {})) for r in requests]
    store.write_jsonl(home / "raw.jsonl", raws)
    store.write_json(home / "batch.json", {"model": "synthetic", "collected_sha": store.jsonl_digest(requests), **batch})


def tag_run(root, cal, x, version="tag-v"):
    requests = prompt.build_requests(cal)
    payload = {
        "definitions": [{"term": "Vaulting", "kind": "mechanic", "block_ids": [x["h1"].id, x["p1"].id], "quote": "hop over a low"}],
        "block_roles": [{"block_id": x["ex"].id, "role": "example"}],
    }
    write_run(paths.tags_dir(root, "synth", version), requests, {requests[0].request_id: payload})


def audience_run(root, cal, x, name, budget, answers):
    chosen = audience.TRIALLED
    requests = audience.build_requests(cal, budget=budget)
    payloads: dict[str, dict] = {}
    for r in requests:
        held = audience.by_heading(r)
        said = [{"block_id": h, "quote": audience.heading_words(cal.by_id[h]), "audience": a} for h, a in answers.items() if h in held]
        payloads[r.request_id] = {"audiences": said}
    write_run(paths.audience_dir(root, "synth", audience.version(chosen), name), requests, payloads, extraction=cal.book.extraction_id)
    return requests


def reading(cal, source, asked, blocks=None, sentences=None, extraction=None):
    return SrdReading(
        book="synth", extraction=extraction or cal.book.extraction_id, source=source, pages=(1,), asked=asked, blocks=blocks or {}, sentences=sentences or {}
    )


def test_the_repository_vocabulary_holds_every_generic_value_the_code_offers_and_a_books_own_file_adds_to_it(tmp_path):
    words = tagstore.vocabulary()
    assert words["entry"] == frozenset(get_args(EntryKind)) and words["role"] == frozenset(get_args(BlockRole))
    assert words["part"] == frozenset(get_args(SectionKind)) and words["srd"] == frozenset(get_args(SrdClass))
    assert words["rule"] == frozenset(get_args(RulePartRole)) and words["rule-model"] == frozenset(get_args(LocatedRole))
    assert words["tie-model"] == {"amount", "of", "under"}
    assert set(tagstore.checks()) == {"run", "runs2", "reader", "readers2", "code", "count", "located"}
    own = tmp_path / "vocabulary.json"
    own.write_text(json.dumps({"families": {"setting": {"values": {"glimmerland": "a place of this book"}}}}), encoding="utf-8")
    assert tagstore.vocabulary(own)["setting"] == {"glimmerland"}
    tag = tagstore.Tag(book="synth", extraction="x", run="r", family="srd", value="lore", anchor="#/texts/1", blocks=("#/texts/1",), check="reader")
    odd = tag.model_copy(update={"value": "monster"})
    kept, dropped = tagstore.admit([tag, odd], words, {})
    assert kept == (tag,) and dropped == {"srd": 1}


def test_a_class_two_readers_name_meets_readers2_and_one_a_second_reader_kept_is_one_of_two(tmp_path):
    cal, x = book()
    found = tagstore.Gathered()
    for name, r in (
        ("a", reading(cal, "reader one", {x["p3"].id: 1, x["ex"].id: 2}, blocks={x["p3"].id: "lore"}, sentences={x["ex"].id: {1: "example"}})),
        # The second reader names an example elsewhere, so it was looking for them, and kept this block.
        ("b", reading(cal, "reader two", {x["p3"].id: 1, x["ex"].id: 2, x["p1"].id: 1}, blocks={x["p3"].id: "lore", x["p1"].id: "example"})),
    ):
        run, tags = tagstore.from_reading(f"reading/readings/{name}", r)
        found.runs.append(run)
        found.tags.extend(tags)
    items = {(i.block, i.value): i for i in tagstore.items(found)}
    lore = items[(x["p3"].id, "lore")]
    assert (lore.check, lore.k, lore.n, lore.sentences) == ("readers2", 2, 2, ()) and lore.text() == "srd:lore~readers2~2of2"
    example = items[(x["ex"].id, "example")]
    assert (example.check, example.k, example.n, example.sentences) == ("reader", 1, 2, (1,))
    assert example.text(qualify=True) == f"srd:example@1^{x['ex'].id}~reader~1of2"
    assert tagstore.agreements_by_models(items.values()) == {"reader one + reader two": 1}


def test_gather_reads_each_store_with_its_check_and_refuses_what_another_extraction_made(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    tag_run(root, cal, x)
    # An entry tagger's run that names no extraction, whose request holds a block the extraction does not: refused.
    stale = prompt.build_requests(cal)
    changed = stale[0].model_copy(update={"blocks": (stale[0].blocks[0].model_copy(update={"text": "Vaulting, as printed before"}), *stale[0].blocks[1:])})
    write_run(paths.tags_dir(root, "synth", "tag-old"), (changed,), {})
    # The outline: one part starting at the first heading.
    request = outline.build_request(cal)
    payload = {"sections": [{"block_id": x["h1"].id, "kind": "body", "quote": "Vaulting"}]}
    write_run(paths.outline_dir(root, "synth", outline.PROMPT_VERSION, "outliner"), (request,), {request.request_id: payload}, extraction=cal.book.extraction_id)
    # Readings: one of this extraction, one of another, one withdrawn.
    rdir = paths.srd_readings_dir(root, "synth")
    store.write_model(rdir / "a.json", reading(cal, "reader one", {x["p3"].id: 1}, blocks={x["p3"].id: "lore"}))
    store.write_model(rdir / "b.json", reading(cal, "reader two", {x["p3"].id: 1}, blocks={x["p3"].id: "lore"}, extraction="0" * 16))
    store.write_model(rdir / "c.json", reading(cal, "withdrawn: a reading replaced by another", {x["p3"].id: 1}))
    # An audience run made with a list no longer in the code, and one not collected.
    (root / "synth" / "audience" / "audience1-0000000000" / "old").mkdir(parents=True)
    (paths.audience_dir(root, "synth", audience.version(audience.TRIALLED), "pending")).mkdir(parents=True)
    found = tagstore.gather(root, cal)
    assert sorted(r.run for r in found.runs) == ["code/ruleparts", "outline/" + outline.PROMPT_VERSION + "/outliner", "reading/readings/a", "tag/tag-v"]
    assert found.refused == {
        "tag: made from another extraction": 1,
        "reading: made from another book or another extraction": 1,
        "reading: withdrawn by its source": 1,
        "audience: made with a list of audiences no longer in the code": 1,
        "audience: not collected": 1,
    }
    by = {(t.family, t.value): t for t in found.tags}
    assert by[("entry", "mechanic")].blocks == (x["h1"].id, x["p1"].id) and by[("entry", "mechanic")].check == "run"
    assert by[("role", "example")].anchor == x["ex"].id and by[("srd", "lore")].check == "reader"
    part = by[("part", "body")]
    assert part.section and part.anchor == x["h1"].id and x["p3"].id in part.blocks
    assert all(t.extraction == cal.book.extraction_id for t in found.tags)
    report = tagstore.render(found, tagstore.items(found), tagstore.project(cal, found))
    manifest = json.dumps(tagstore.manifest(found, tagstore.items(found), {}, "d"))
    for word in WORDS:
        assert word not in report and word not in manifest


def test_two_runs_packed_differently_that_agree_meet_runs2_and_a_run_shown_the_section_that_left_it_untagged_counts_against(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    one = audience_run(root, cal, x, "whole", 100000, {x["h1"].id: "all", x["h2"].id: "all"})
    apart = audience_run(root, cal, x, "apart", 1, {x["h1"].id: "all", x["h2"].id: "judge"})
    assert len(one) == 1 and len(apart) == 3  # one request of three sections, and three of one
    same = audience_run(root, cal, x, "whole-again", 100000, {x["h1"].id: "all"})
    found = tagstore.gather(root, cal)
    family = "audience.trialled"
    items = {(i.block, i.value): i for i in tagstore.items(found) if i.family == family}
    # Shown the first section, all three runs said all, two of them packed differently: runs2.
    assert (items[(x["h1"].id, "all")].check, items[(x["h1"].id, "all")].k, items[(x["h1"].id, "all")].n) == ("runs2", 3, 3)
    # The second: all by one run, judge by another, the third left it untagged: no agreement, one of three each.
    assert {(v, i.check, i.k, i.n) for (b, v), i in items.items() if b == x["h2"].id} == {("all", "run", 1, 3), ("judge", "run", 1, 3)}
    assert all(i.family == family for i in items.values())
    assert same and tagstore.agreements_by_models(items.values()) == {"synthetic": 1}


def test_a_section_tag_is_projected_onto_todays_section_and_a_change_is_counted(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    audience_run(root, cal, x, "whole", 100000, {x["h1"].id: "all", x["h2"].id: "judge", x["h3"].id: "some"})
    found = tagstore.gather(root, cal)
    assert tagstore.project(cal, found) == {"section tags": 3, "same section": 3}
    # Today the example block is unread, and the third heading too: one section changed, one left unread.
    projected = tagstore.project(cal, found, {x["ex"].id: "names", x["h3"].id: "names", x["p3"].id: "names"})
    assert projected == {"section tags": 3, "same section": 1, "section changed since the run": 1, "heading left unread today": 1}
    stale = tagstore.Gathered(found.runs, [t.model_copy(update={"anchor": x["p1"].id}) for t in found.tags[:1]])
    assert tagstore.project(cal, stale) == {"section tags": 1, "heading no longer opens a section": 1}


def test_the_source_document_carries_every_item_on_the_entry_that_holds_its_block_and_the_check_finds_one_dropped(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    tag_run(root, cal, x)
    audience_run(root, cal, x, "whole", 100000, {x["h1"].id: "all"})
    store.write_model(paths.srd_readings_dir(root, "synth") / "a.json", reading(cal, "reader one", {x["p3"].id: 1}, blocks={x["p3"].id: "lore"}))
    found = tagstore.gather(root, cal)
    items = [i for i in tagstore.items(found) if i.family not in tagstore.SPAN_FAMILIES]
    # The third section is left unread: its reading's item stands beside the file.
    unread = {x["h3"].id: "names", x["p3"].id: "names"}
    source = sourcedoc.make(cal, unread, items=items)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    text = out.read_text(encoding="utf-8")
    assert f'"id":"{x["h1"].id}","kind":"heading"' in text and '"tags":["audience.trialled:all~run","entry:mechanic~run"]' in text
    assert '"tags":["entry:mechanic~run"]' in text and '"tags":["role:example~run"]' in text
    found_check = sourcedoc.check(cal, source, out)
    assert found_check.clean and (found_check.items, found_check.carried, found_check.beside) == (len(items), len(items) - 1, {"names": 1})
    # A writer that dropped one item: the read-back of that line fails, and the item is named as not carried.
    out.write_text(text.replace(',"entry:mechanic~run"]', "]", 1), encoding="utf-8")
    dropped = sourcedoc.check(cal, source, out)
    assert not dropped.clean and dropped.not_carried == (x["h1"].id,)


def test_an_item_of_one_block_in_an_entry_of_several_names_its_block():
    at = {
        "#/texts/1": [tagstore.Item("role", "note", "#/texts/1", (), "run", 1, 1, ("r",))],
        "#/texts/2": [tagstore.Item("srd", "lore", "#/texts/2", (2,), "reader", 1, 1, ("s",))],
    }
    both = tagstore.Item("entry", "mechanic", "#/texts/1", (), "run", 1, 1, ("r",))
    at["#/texts/1"].append(both)
    at["#/texts/2"].append(dataclass_copy(both, "#/texts/2"))
    assert sourcedoc.entry_tags(("#/texts/1", "#/texts/2"), at) == (
        "entry:mechanic~run",
        "role:note^#/texts/1~run",
        "srd:lore@2^#/texts/2~reader",
    )
    assert sourcedoc.entry_tags(("#/texts/2",), at) == ("entry:mechanic~run", "srd:lore@2~reader")


def dataclass_copy(item, block):
    import dataclasses

    return dataclasses.replace(item, block=block)


def test_a_reading_that_never_names_a_class_does_not_count_against_it():
    cal, x = book()
    found = tagstore.Gathered()
    for name, r in (
        ("page", reading(cal, "page reader", {x["p3"].id: 1, x["ex"].id: 2}, blocks={x["p3"].id: "lore", x["ex"].id: "example"})),
        ("novel", reading(cal, "text reader for novel entries", {x["p3"].id: 1, x["p1"].id: 1}, blocks={x["p1"].id: "novel"})),
        ("lore", reading(cal, "setting reader", {x["p3"].id: 1, x["ex"].id: 2}, blocks={x["h3"].id: "lore"})),
    ):
        run, tags = tagstore.from_reading(f"reading/readings/{name}", r)
        found.runs.append(run)
        found.tags.extend(tags)
    items = {(i.block, i.value): i for i in tagstore.items(found)}
    # The text reader names only novel: it is not counted on lore. The setting reader names lore and kept the block: it is.
    assert (items[(x["p3"].id, "lore")].k, items[(x["p3"].id, "lore")].n) == (1, 2)
    assert (items[(x["ex"].id, "example")].k, items[(x["ex"].id, "example")].n) == (1, 1)


def test_a_reading_that_names_two_other_classes_counts_against_a_class_it_never_names():
    cal, x = book()
    found = tagstore.Gathered()
    for name, r in (
        ("page", reading(cal, "page reader", {x["p3"].id: 1}, blocks={x["p3"].id: "lore"})),
        ("full", reading(cal, "another page reader", {x["p3"].id: 1, x["ex"].id: 2, x["p1"].id: 1}, blocks={x["ex"].id: "example", x["p1"].id: "note"})),
    ):
        run, tags = tagstore.from_reading(f"reading/readings/{name}", r)
        found.runs.append(run)
        found.tags.extend(tags)
    lore = next(i for i in tagstore.items(found) if i.value == "lore")
    assert (lore.check, lore.k, lore.n) == ("reader", 1, 2)
    assert tagstore.counts_for({"novel"}, "lore") is False and tagstore.counts_for({"example", "note"}, "lore") and tagstore.counts_for(set(), "lore")


def test_a_tag_no_item_stands_for_is_counted_and_a_value_that_is_no_plain_token_is_dropped():
    cal, x = book()
    found = tagstore.Gathered()
    # A reading's class on a block its ask did not show yields no item.
    run, tags = tagstore.from_reading("reading/readings/a", reading(cal, "page reader", {x["p3"].id: 1}, blocks={x["p3"].id: "lore", x["p1"].id: "lore"}))
    found.runs.append(run)
    found.tags.extend(tags)
    assert tagstore.unplaced(found, tagstore.items(found)) == {"srd": 1}
    words = {"setting": frozenset({"Free March", "free-march"})}
    tag = tagstore.Tag(book="synth", extraction="x", run="r", family="setting", value="Free March", anchor="#/texts/1", blocks=("#/texts/1",), check="reader")
    kept, dropped = tagstore.admit([tag, tag.model_copy(update={"value": "free-march"})], words, {})
    assert [t.value for t in kept] == ["free-march"] and dropped == {"setting": 1}


def test_an_outline_or_an_audience_run_of_another_extraction_is_refused_and_an_errored_request_shows_nothing(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    request = outline.build_request(cal)
    payload = {"sections": [{"block_id": x["h1"].id, "kind": "body", "quote": "Vaulting"}]}
    write_run(paths.outline_dir(root, "synth", outline.PROMPT_VERSION, "old"), (request,), {request.request_id: payload}, extraction="0" * 16)
    requests = audience.build_requests(cal, budget=1)
    write_run(paths.audience_dir(root, "synth", audience.version(audience.TRIALLED), "old"), requests, {}, extraction="0" * 16)
    found = tagstore.gather(root, cal)
    assert [r.source for r in found.runs] == ["code"] and found.refused == {"outline: made from another extraction": 1, "audience: made from another extraction": 1}
    # A request whose answer is an error: its sections were shown to no one.
    home = paths.audience_dir(root, "synth", audience.version(audience.TRIALLED), "now")
    audience_run(root, cal, x, "now", 1, {x["h1"].id: "all"})
    raws = store.read_jsonl(home / "raw.jsonl", RawTagResult)
    store.write_jsonl(home / "raw.jsonl", [raws[0], raws[1].model_copy(update={"payload": {}, "error": "overloaded"}), raws[2]])
    found = tagstore.gather(root, cal)
    shown = next(r for r in found.runs if r.run.endswith("/now")).shown
    assert x["h1"].id in shown and x["h2"].id not in shown and x["h3"].id in shown


def test_an_item_the_store_does_not_hold_on_an_entry_is_found(tmp_path):
    cal, x = book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    tag_run(root, cal, x)
    items = [i for i in tagstore.items(tagstore.gather(root, cal)) if i.family not in tagstore.SPAN_FAMILIES]
    source = sourcedoc.make(cal, items=items)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    assert sourcedoc.check(cal, source, out).clean
    text = out.read_text(encoding="utf-8")
    out.write_text(text.replace('"tags":["role:example~run"]', '"tags":["role:example~run","srd:lore~reader"]', 1), encoding="utf-8")
    found = sourcedoc.check(cal, source, out)
    assert found.unbacked == (x["ex"].id,) and not found.clean


def test_a_class_asked_only_of_whole_entries_counts_only_the_readings_that_name_it():
    assert tagstore.counts_for({"novel"}, "novel") and not tagstore.counts_for({"example", "lore", "note"}, "novel")
    assert not tagstore.counts_for({"novel"}, "lore") and tagstore.counts_for({"example", "note"}, "lore")
    cal, x = book()
    found = tagstore.Gathered()
    for name, r in (
        ("entries", reading(cal, "entry reader", {x["p3"].id: 1}, blocks={x["p3"].id: "novel"})),
        ("pages", reading(cal, "page reader", {x["p3"].id: 1, x["ex"].id: 2, x["p1"].id: 1}, blocks={x["ex"].id: "example", x["p1"].id: "note"})),
    ):
        run, tags = tagstore.from_reading(f"reading/readings/{name}", r)
        found.runs.append(run)
        found.tags.extend(tags)
    novel = next(i for i in tagstore.items(found) if i.value == "novel")
    assert (novel.k, novel.n) == (1, 1)


def test_a_tag_of_several_blocks_or_sentences_is_unplaced_unless_items_stand_for_each():
    cal, x = book()
    found = tagstore.Gathered()
    run, tags = tagstore.from_reading("reading/readings/a", reading(cal, "page reader", {x["ex"].id: 3}, sentences={x["ex"].id: {1: "example", 5: "example"}}))
    found.runs.append(run)
    found.tags.extend(tags)
    # Sentence 5 is past the three the ask showed: no item stands for it.
    assert tagstore.unplaced(found, tagstore.items(found)) == {"srd": 1}


def test_a_class_on_a_whole_block_stands_in_items_split_by_sentence():
    cal, x = book()
    found = tagstore.Gathered()
    for name, r in (
        ("a", reading(cal, "reader one", {x["ex"].id: 2, x["p1"].id: 1}, blocks={x["ex"].id: "example", x["p1"].id: "note"})),
        ("b", reading(cal, "reader two", {x["ex"].id: 2, x["p1"].id: 1}, sentences={x["ex"].id: {1: "example"}}, blocks={x["p1"].id: "note"})),
    ):
        run, tags = tagstore.from_reading(f"reading/readings/{name}", r)
        found.runs.append(run)
        found.tags.extend(tags)
    items = tagstore.items(found)
    assert sorted((i.sentences, i.k) for i in items if i.value == "example") == [((1,), 2), ((2,), 1)]
    assert tagstore.unplaced(found, items) == {}


def rule_book():
    b = BookBuilder()
    h = b.heading("Hopping")
    a = b.text("A hopper gains a +2 bonus to gribble throws when it stands near the Murth Gate.")
    c = b.text("A walker gains a +1 bonus to gribble throws and fears the snibbet.")
    d = b.text("Each round the snibbet makes gribble throws again.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    return cal, dict(h=h, a=a, c=c, d=d)


def parts_run(root, cal, located, name="haiku", **batch):
    requests = modelparts.build_requests(cal)
    payloads = {r.request_id: {"parts": [{"block_id": b, "role": role, "quote": q} for b, role, q in located if any(x.id == b for x in r.blocks)]} for r in requests}
    write_run(paths.parts_dir(root, "synth", batch.pop("version", modelparts.PROMPT_VERSION), name), requests, payloads, extraction=batch.pop("extraction", cal.book.extraction_id), **batch)
    return requests


def ties_run(root, cal, ties, name):
    requests = modelties.build_requests(cal)
    payloads = {r.request_id: {"ties": [t for t in ties if any(x.id == t["block_id"] for x in r.blocks)]} for r in requests}
    write_run(paths.ties_dir(root, "synth", modelties.PROMPT_VERSION, name), requests, payloads, extraction=cal.book.extraction_id)
    return requests


def test_the_local_reader_gives_each_part_the_least_it_needs_and_the_registry_says_what_registered_each_keyword(tmp_path):
    cal, x = rule_book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    parts_run(root, cal, [(x["c"].id, "term", "snibbet")])
    found = tagstore.gather(root, cal)
    text = {k: textnorm.clean(cal.by_id[x[k].id].text) for k in "acd"}

    def check_at(key, words, role="term"):
        start = text[key].index(words)
        hits = [t.check for t in found.tags if t.family == "rule" and t.anchor == x[key].id and t.value == role and t.span == (start, start + len(words))]
        return hits[0] if hits else None

    assert check_at("a", "+2", "value") == "code" and check_at("a", "Murth Gate") == "code"
    # Counted twice after a value, `gribble throws` is a case the book registers; alone in the third block it is a term by count.
    assert check_at("d", "gribble throws") == "count"
    # Located by the run in one block, `snibbet` is a term in another only by what the run located.
    assert check_at("d", "snibbet") == "located" and check_at("c", "snibbet") == "located"
    run = next(r for r in found.runs if r.source == "code")
    assert run.shown == (x["a"].id, x["c"].id, x["d"].id) and "parts/" in run.model
    home = tmp_path / "store"
    tagstore.write(found, home, cal)
    record = json.loads((home / "registry.json").read_text(encoding="utf-8"))
    assert record["extraction"] == cal.book.extraction_id and record["located_from"] == [f"parts/{modelparts.PROMPT_VERSION}/haiku"]
    assert record["keywords"]["gribble throw"] == {"by": "case", "count": 2} and record["keywords"]["snibbet"] == {"by": "located", "count": 1}
    assert tagstore.registry_counts(found)["located"] == 1
    report = tagstore.render(found, tagstore.items(found), {})
    assert "gribble" not in report and "snibbet" not in report and "registers   " in report


def test_rule_part_and_tie_runs_are_stored_on_their_spans_and_refused_when_stale(tmp_path):
    cal, x = rule_book()
    root = tmp_path
    store.save_extraction(root, "synth", {}, cal.book)
    parts_run(root, cal, [(x["a"].id, "effect", "+2 bonus to gribble throws"), (x["a"].id, "term", "Lurch")])
    parts_run(root, cal, [], name="old", version="parts1-0000000000")
    parts_run(root, cal, [], name="other", extraction="0" * 16)
    tie = {"block_id": x["a"].id, "value": "+2", "of": "bonus to gribble throws", "under": ["when it stands near the Murth Gate"]}
    ties_run(root, cal, [tie], "one")
    ties_run(root, cal, [tie], "two")
    found = tagstore.gather(root, cal)
    assert found.refused == {"parts: made with a prompt no longer in the code": 1, "parts: made from another extraction": 1}
    a = textnorm.clean(cal.by_id[x["a"].id].text)
    effect = next(t for t in found.tags if t.family == "rule-model")
    assert (effect.value, effect.span, effect.check) == ("effect", (a.index("+2"), a.index("+2") + len("+2 bonus to gribble throws")), "run")
    items = [i for i in tagstore.items(found) if i.family == "tie-model"]
    amount = (a.index("+2"), a.index("+2") + 2)
    of = a.index("bonus to gribble throws")
    assert {i.text() for i in items} == {
        f"tie-model:amount[{amount[0]}:{amount[1]}]~run~2of2",
        f"tie-model:of[{of}:{of + len('bonus to gribble throws')}>{amount[0]}:{amount[1]}]~run~2of2",
        f"tie-model:under[{a.index('when')}:{a.index('when') + len('when it stands near the Murth Gate')}>{amount[0]}:{amount[1]}]~run~2of2",
    }
    assert all(i.check == "run" for i in items)  # two runs agreeing on one packing is not runs2
    assert tagstore.unplaced(found, tagstore.items(found)) == {}


def test_a_span_item_stands_only_for_its_own_span(tmp_path):
    cal, x = rule_book()
    found = tagstore.Gathered()
    base = dict(book="synth", extraction="x", run="r", family="rule-model", value="effect", anchor=x["a"].id, blocks=(x["a"].id,), check="run")
    found.runs.append(tagstore.Run(run="r", source="parts", model="m", extraction="x", family="rule-model", shown=(x["a"].id,)))
    found.tags.extend([tagstore.Tag(**base, span=(0, 5)), tagstore.Tag(**base, span=(7, 9))])
    items = tagstore.items(found)
    assert tagstore.unplaced(found, items[:1]) == {"rule-model": 1} and tagstore.unplaced(found, items) == {}


def test_a_rule_part_or_tie_request_whose_answer_is_an_error_shows_its_blocks_to_no_one():
    cal, x = rule_book()
    for build, adapt, key in ((modelparts.build_requests, tagstore.from_parts_run, "parts"), (modelties.build_requests, tagstore.from_ties_run, "ties")):
        requests = build(cal)
        answered = [RawTagResult(request_id=r.request_id, prompt_version="v", model="m", payload={key: []}) for r in requests]
        run, tags = adapt(cal, "r", "m", requests, answered)
        assert run.shown == (x["a"].id, x["c"].id, x["d"].id) and tags == ()
        failed = [a.model_copy(update={"error": "overloaded"}) for a in answered]
        run, tags = adapt(cal, "r", "m", requests, failed)
        assert run.shown == () and tags == ()
