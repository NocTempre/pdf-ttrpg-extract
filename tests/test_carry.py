"""What goes from one extraction of a book to another, and what must not."""

from __future__ import annotations

import pytest
from synth import BookBuilder, profile_for
from test_service import MODEL, PRICED, make, put

from ttrpg_extract import carry, cli, paths, prompt, runs, sorting, store, tagger
from ttrpg_extract import profile as profiles
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, BlockOverride, BookProfile, Ledger, PageRequest, RawTagResult, SrdReading, SrdRedaction, SrdRewording, Waiver

PAGES = (
    ("Vaulting", "To vault a gribble wall, a walker rolls 2d6 and lands on a 7.", "The folk of Quorl vault walls each spring."),
    ("Tumbling", "A vorl may tumble past a tarrow once in each round of play.", "Tumblers wear blue sashes in the marsh towns."),
    ("Snaring", "A snare holds a snibbet for 1d6 turns unless it is cut.", "Snares are sold by the dozen at the salt fair."),
)


def book(pages=PAGES, *, extra_first=False, version="1.0", swap=None):
    """One page a heading and its paragraphs. `extra_first` puts a block before all others, so every id moves by one."""
    b = BookBuilder()
    if extra_first:
        b.footer("Page 1")
    for n, (heading, *texts) in enumerate(pages):
        if n:
            b.page_turn()
        b.heading(heading)
        for text in reversed(texts) if swap == n else texts:
            b.text(text)
    return b.build().model_copy(update={"docling_version": version})


LONG = (*PAGES, *((f"{h} Again", *(t.replace(" a ", " another ", 1) + " So it is." for t in texts)) for h, *texts in PAGES))


def ids(blocks):
    return {b.text: b.id for b in blocks.blocks}


class Asked:
    """Stands in for the batch API and notes what it is sent. It names the first paragraph of each page as a definition."""

    sent: list[tuple[str, ...]] = []
    last_usage = {"input_tokens": 100, "output_tokens": 10}

    def __init__(self, model, *, effort=None, spec=None, max_tokens=None):
        self.model, self.spec = model, spec

    def submit(self, requests):
        Asked.sent.append(tuple(r.request_id for r in requests))
        return "b1"

    def status(self, batch_id):
        return tagger.BatchStatus(batch_id, "ended")

    def collect(self, batch_id, requests):
        return tuple(answer(r, self.model, self.spec) for r in requests)


def answer(request, model=MODEL, spec=tagger.TAG_SPEC):
    if spec.version == sorting.version():
        payload = {"groups": [{"passages": sorted(sorting.numbered(request)), "sentences": [], "kind": "rule", "reader": "anyone"}]}
    else:
        heading, first = request.blocks[0], request.blocks[1]
        payload = {
            "definitions": [{"term": heading.text, "block_ids": [heading.id, first.id], "quote": first.text}],
            "block_roles": [{"block_id": "#/texts/3", "role": "note", "quote": "words no request shows"}],
        }
    return RawTagResult(request_id=request.request_id, prompt_version=spec.version, model=model, payload=payload)


@pytest.fixture
def asked(monkeypatch):
    monkeypatch.setattr(tagger, "AnthropicBatchTagger", Asked)
    Asked.sent = []
    return Asked


def run(root, *argv):
    return cli.main(["--data-dir", str(root), *argv])


def tag(root, *more):
    assert run(root, "requests", "--book", "synth", "--all") == cli.EXIT_OK
    assert run(root, "tag", "--book", "synth", "--model", MODEL, "--yes-spend", *more) == cli.EXIT_OK
    assert run(root, "tag", "--book", "synth", "--model", MODEL, "--collect") == cli.EXIT_OK


def tagged(root, blocks, asked):
    store.save_extraction(root, "synth", {}, blocks)
    store.save_profile(root, profile_for(blocks, extraction=blocks.extraction_id))
    tag(root)
    assert len(asked.sent) == 1


def again(root, blocks):
    store.save_extraction(root, "synth", {}, blocks, replace=True)
    assert run(root, "profile", "--book", "synth", "--relearn") == cli.EXIT_OK


# -- answers -------------------------------------------------------------


def test_a_newer_docling_with_the_same_output_costs_nothing(tmp_path, asked, capsys):
    tagged(tmp_path, book(), asked)
    newer = book(version="2.0")
    assert newer.extraction_id != book().extraction_id
    again(tmp_path, newer)
    tag(tmp_path)
    assert len(asked.sent) == 1, "nothing was sent for the new extraction"
    assert "3 of 3 request(s) read as ones already answered" in capsys.readouterr().out
    assert run(tmp_path, "build", "--book", "synth") == cli.EXIT_OK
    batch = store.read_json(paths.tags_dir(tmp_path, "synth", prompt.PROMPT_VERSION) / "batch.json")
    assert batch["carried"] == 3 and batch["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_answers_follow_their_blocks_to_new_ids_and_only_the_changed_pages_are_asked(tmp_path, asked, capsys):
    tagged(tmp_path, book(), asked)
    changed = (PAGES[0], PAGES[1], (*PAGES[2][:2], "Snares are given away at the salt fair."))
    new = book(changed, extra_first=True)
    assert ids(new)[PAGES[0][1]] != ids(book())[PAGES[0][1]]
    again(tmp_path, new)
    tag(tmp_path)
    assert asked.sent[1:] == [("synth-p0003",)]
    raws = {r.request_id: r for r in store.read_jsonl(paths.tags_dir(tmp_path, "synth", prompt.PROMPT_VERSION) / "raw.jsonl", RawTagResult)}
    assert list(raws) == ["synth-p0001", "synth-p0002", "synth-p0003"]
    assert raws["synth-p0002"].payload["definitions"][0]["block_ids"] == [ids(new)["Tumbling"], ids(new)[PAGES[1][1]]]
    capsys.readouterr()
    assert run(tmp_path, "build", "--book", "synth") == cli.EXIT_OK
    assert "claims    kept 4 of 6" in capsys.readouterr().out, "three definitions and the one note whose block its page showed"


def test_an_id_the_old_request_never_showed_names_nothing_in_the_new_one():
    """The answer cites #/texts/3 on page 1, which was page 2's heading; the new page 1 has a block of that number."""
    old, new = book(), book(extra_first=True)
    one = {k: tuple(r for r in prompt.build_requests(Calibration(b, profile_for(b))) if r.page == 1)[0] for k, b in (("old", old), ("new", new))}
    assert "#/texts/3" not in {b.id for b in one["old"].blocks} and "#/texts/3" in {b.id for b in one["new"].blocks}
    (a, was), (b, now) = (carry.question(one[k], tagger.TAG_SPEC) for k in ("old", "new"))
    assert a == b
    moved = carry._with_ids(answer(one["old"]).payload, dict(zip(was, now)), carry.STRAY)
    assert moved["block_roles"][0]["block_id"] == carry.STRAY


def test_another_reading_order_is_another_question(tmp_path, asked):
    """D19's case: every block and every id is there, in another order. Nothing of that page is carried."""
    tagged(tmp_path, book(), asked)
    again(tmp_path, book(swap=1))
    tag(tmp_path)
    assert "synth-p0002" in asked.sent[1] and "synth-p0001" not in asked.sent[1]


def test_a_task_asked_again_on_the_same_extraction_is_asked(tmp_path, asked):
    tagged(tmp_path, book(), asked)
    tag(tmp_path, "--force")
    assert len(asked.sent) == 2 and asked.sent[0] == asked.sent[1]
    again(tmp_path, book(version="2.0"))
    tag(tmp_path)
    assert len(asked.sent) == 2
    tag(tmp_path, "--force")  # and on the new one, which has carried answers of its own now
    assert len(asked.sent) == 3 and len(asked.sent[2]) == 3


def test_another_model_or_prompt_takes_no_answer(tmp_path, asked):
    tagged(tmp_path, book(), asked)
    new = book(version="2.0")
    again(tmp_path, new)
    cal = Calibration(new, store.load_profile(tmp_path, "synth"))
    requests = store.read_jsonl(paths.tags_dir(tmp_path, "synth", prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest)
    told = dict(root=tmp_path, cal=cal, feature="tag", folder="tags", requests=requests)
    assert len(carry.answers(**told, spec=tagger.TAG_SPEC, model=MODEL)) == 3
    assert carry.answers(**told, spec=tagger.TAG_SPEC, model="another") == ()
    assert carry.answers(**told, spec=tagger.TAG_SPEC, model=MODEL, effort="high") == ()
    assert carry.answers(**told, spec=tagger.TAG_SPEC, model=MODEL, connection="plan") == ()
    other = tagger.PromptSpec(tagger.TAG_SPEC.system, tagger.TAG_SPEC.tool_name, tagger.TAG_SPEC.tool_definition, tagger.TAG_SPEC.render, "p9-other")
    assert carry.answers(**told, spec=other, model=MODEL) == ()


def test_an_answer_that_failed_is_asked_again(tmp_path, asked):
    tagged(tmp_path, book(), asked)
    raw = paths.tags_dir(tmp_path, "synth", prompt.PROMPT_VERSION) / "raw.jsonl"
    rows = store.read_jsonl(raw, RawTagResult)
    store.write_jsonl(raw, (rows[0].model_copy(update={"payload": None, "error": "cut"}), *rows[1:]))
    again(tmp_path, book(version="2.0"))
    tag(tmp_path)
    assert asked.sent[1] == ("synth-p0001",)


def test_a_sorting_run_numbers_its_passages_and_is_carried_too(tmp_path, asked):
    one = book()
    store.save_extraction(tmp_path, "synth", {}, one)
    store.save_profile(tmp_path, profile_for(one, extraction=one.extraction_id))
    words = ("sort", "--book", "synth", "--model", MODEL)
    assert run(tmp_path, *words, "--all", "--read-all", "--yes-spend") == cli.EXIT_OK and run(tmp_path, *words, "--collect") == cli.EXIT_OK
    new = book(extra_first=True)
    again(tmp_path, new)
    assert run(tmp_path, *words, "--all", "--read-all", "--yes-spend") == cli.EXIT_OK and run(tmp_path, *words, "--collect") == cli.EXIT_OK
    assert len(asked.sent) == 1
    found, _ = sorting.stored(tmp_path, Calibration(new, store.load_profile(tmp_path, "synth")))
    assert set(found.whole) == {ids(new)[t] for _, *texts in PAGES for t in texts}
    assert len(list(runs.shelf(tmp_path, "synth", "sort").iterdir())) == 1, "the answers of the first extraction are kept"


# -- blocks --------------------------------------------------------------


def test_an_unchanged_block_is_found_by_what_it_says_and_where():
    old, new = book(), book(extra_first=True)
    found = carry.matched(old, new)
    assert {t: found[i] for t, i in ids(old).items()} == {t: i for t, i in ids(new).items() if t != "Page 1"}

    def nudged(points):
        moved = [b.model_copy(update={"spans": tuple(s.model_copy(update={"bbox": s.bbox.model_copy(update={"x0": s.bbox.x0 + points})}) for s in b.spans)}) for b in old.blocks]
        return old.model_copy(update={"blocks": tuple(moved)})

    assert len(carry.matched(old, nudged(1.0))) == len(old.blocks) and len(carry.matched(old, nudged(5.0))) == len(old.blocks)
    assert carry.matched(old, nudged(40.0)) == {}, "the same words elsewhere on the page are another block"


def test_a_tall_table_whose_edge_moved_a_little_is_the_same_table():
    def made(top):
        b = BookBuilder()
        b.add("Rank | Brindle\n1 | 2", "table", table_shape=(2, 2), bbox=BBox(x0=318.0, top=top, x1=541.0, bottom=619.0))
        return b.build()

    assert len(carry.matched(made(452.0), made(448.0))) == 1 and carry.matched(made(452.0), made(420.0)) == {}


def test_text_printed_twice_at_one_place_matches_nothing_and_a_caption_goes_with_its_table():
    def made(twice, cells="2"):
        b = BookBuilder()
        box = BBox(x0=50.0, top=400.0, x1=250.0, bottom=412.0)
        b.add("Zorp", bbox=box)
        if twice:
            b.add("Zorp", bbox=box)
        table = b.table([["Rank", "Brindle"], ["1", cells]])
        b.caption("Table 1", table)
        return b.build()

    one = made(False)
    assert set(carry.matched(one, made(True))) == {b.id for b in one.blocks if b.text != "Zorp"}
    assert set(carry.matched(one, made(False, "3"))) == {b.id for b in one.blocks if b.text == "Zorp"}, "the table changed, so its caption is not the same caption"


# -- rulings -------------------------------------------------------------


def test_every_field_of_a_profile_is_learned_or_known_to_be_authored():
    """A new field of rulings that is in neither list would be lost without a word."""
    learned = {"schema_version", "book", "extraction", "fingerprint", "body_line_height", "heading_floor", "aside_line_height", "pitch_break", "furniture_ids", "folio_offset"}
    assert learned | set(profiles.AUTHORED) | set(profiles.AUTHORED_BY_BLOCK) == set(BookProfile.model_fields)


def laid(*, first="Vaulting is done in the round", changed="", between=False, extra=False):
    b = BookBuilder()
    if extra:
        b.footer("Page 1")
    b.heading("Vaulting")
    b.text(first)
    if between:
        b.text("A line the older reading left out.")
    b.text("A walker lands on the far side.")
    b.table([["Roll", "Result"], ["1 2", "Zorp Quell"], ["3", "Snib" + changed]])
    b.page_turn()
    b.table([["Roll", "Result"], ["4", "Vorl"]])
    b.text("and stays there until the next turn.")
    return b.build()


def ruled(blocks):
    i, tables = ids(blocks), [b.id for b in blocks.blocks if b.label == "table"]
    return BookProfile.model_validate({
        **profile_for(blocks, extraction=blocks.extraction_id).model_dump(),
        "overrides": [BlockOverride(block_id=i["Vaulting"], action="body", reason=f"read on the page, not {tables[0]}")],
        "apart_ids": [i["A walker lands on the far side."]],
        "join_ids": [(i["A walker lands on the far side."], i["and stays there until the next turn."])],
        "fuse_ids": [tuple(tables)],
        "fuse_header_rows": [(tables[1], 1)],
        "split_rows": [{"block_id": tables[0], "cells": [(1, 0, (1, 1)), (1, 1, (1, 1))]}],
        "turned_ids": {tables[1]: 90},
        "codes": {"\\AT": "ATK"},
        "folio_offset": 4,
    })


def test_rulings_go_with_their_blocks():
    old, new = laid(), laid(extra=True)
    made, said = carry.profile(old, ruled(old), new, profile_for(new, extraction=new.extraction_id))
    want = ruled(new)
    for name in (*profiles.AUTHORED, *profiles.AUTHORED_BY_BLOCK, "extraction", "folio_offset"):
        if name != "overrides":
            assert getattr(made, name) == getattr(want, name), name
    assert [(o.block_id, o.action) for o in made.overrides] == [(ids(new)["Vaulting"], "body")]
    assert said.left == [] and sum(said.kept.values()) == 7
    Calibration(new, made)


def test_a_ruling_on_a_changed_block_is_left_behind_and_counted():
    old, new = laid(), laid(changed="bet")
    made, said = carry.profile(old, ruled(old), new, profile_for(new, extraction=new.extraction_id))
    assert made.split_rows == made.fuse_ids == () and made.overrides and made.join_ids and made.turned_ids
    assert sorted(x["what"] for x in said.left if x["what"] != "fuse_header_rows") == ["fuse_ids", "split_rows"]


def test_a_ruling_about_the_block_before_needs_that_block_before_it_still():
    old = laid()
    for new in (laid(first="Vaulting is done in a round"), laid(between=True)):
        made, said = carry.profile(old, ruled(old), new, profile_for(new, extraction=new.extraction_id))
        assert made.apart_ids == () and "apart_ids" in {x["what"] for x in said.left}


def test_the_ledger_readings_and_redactions_go_too(tmp_path):
    old, new = book(), book((PAGES[0], (PAGES[1][0], "A vorl may not tumble.", PAGES[1][2]), PAGES[2]), extra_first=True)
    i, n = ids(old), ids(new)
    kept, lost = PAGES[0][1], PAGES[1][1]
    store.save_extraction(tmp_path, "synth", {}, old)
    store.save_profile(tmp_path, profile_for(old, extraction=old.extraction_id))
    store.save_ledger(tmp_path, Ledger(
        book="synth", extraction=old.extraction_id, known={"residue": (i[kept], i[lost]), "tables": (f"no_text|{i[kept]}",)},
        waivers=(Waiver(gate="glyphs", key=f"synth:{i[kept]}", reason="as printed"), Waiver(gate="folios", key="folio_offset", reason="none"))))
    store.write_model(paths.srd_readings_dir(tmp_path, "synth") / "one.json", SrdReading(
        book="synth", extraction=old.extraction_id, source="a person", pages=(1, 2), asked={i[kept]: 1, i[lost]: 1}, blocks={i[lost]: "lore"}, sentences={i[kept]: {1: "note"}}))
    store.write_model(paths.srd_redactions_dir(tmp_path, "synth") / "one.json", SrdRedaction(
        book="synth", extraction=old.extraction_id, source="a person", names=("Quorl",),
        rewordings=tuple(SrdRewording(id=i[t], original=t, reworded="x") for t in (kept, lost))))
    again(tmp_path, new)
    ledger = store.load_ledger(tmp_path, "synth")
    assert ledger.extraction == new.extraction_id and ledger.known == {"residue": (n[kept],), "tables": (f"no_text|{n[kept]}",)}
    assert [w.key for w in ledger.waivers] == [f"synth:{n[kept]}"]
    cal = Calibration(new, store.load_profile(tmp_path, "synth"))
    (reading,), _ = cli._srd_readings(tmp_path, "synth", cal)
    assert reading.asked == {n[kept]: 1} and reading.blocks == {} and reading.sentences == {n[kept]: {1: "note"}}
    (redaction,), _ = cli._srd_redactions(tmp_path, "synth", cal)
    assert [r.id for r in redaction.rewordings] == [n[kept]] and redaction.names == ("Quorl",)
    record = store.read_json(paths.carried_path(tmp_path, "synth"))
    assert {x["what"] for x in record["left"]} == {"known findings", "waivers", "blocks read for an SRD", "redactions"}
    kept_copy = paths.earlier_dir(tmp_path, "synth", old.extraction_id)
    assert store.read_model(kept_copy / "ledger.json", Ledger).known["residue"] == (i[kept], i[lost])


def test_two_extractions_are_compared_without_a_word_of_the_book(tmp_path, capsys):
    old, new = book(), book((PAGES[0], PAGES[1], (*PAGES[2][:2], "Snares are given away.")), version="2.0").model_copy(update={"book": "newer"})
    store.save_extraction(tmp_path, "synth", {}, old)
    store.save_extraction(tmp_path, "newer", {}, new)
    assert run(tmp_path, "compare", "--book", "synth", "--with", "newer") == cli.EXIT_OK
    said = capsys.readouterr().out
    assert "8 unchanged" in said and "1 of 3 differ, first p3" in said and "the same order" in said and "Snare" not in said


# -- the service ---------------------------------------------------------


def test_nothing_is_extracted_again_unless_a_person_asks(tmp_path, monkeypatch):
    """Neither a new Docling nor a PDF whose file was touched makes a book again."""
    from ttrpg_extract import extract

    (tmp_path / "in").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: None)
    pdf = put(tmp_path)
    s, commands = make(tmp_path)
    s.once()
    assert [stage for _, stage in commands.calls].count("extract") == 1
    (alias,) = [b.alias for b in s.books]
    before = paths.blocks_path(tmp_path / "data", alias).read_bytes()
    monkeypatch.setattr(extract, "docling_version", lambda: "99.0")
    __import__("os").utime(pdf, (2e9, 2e9))
    s, commands = make(tmp_path)
    s.once()
    assert "extract" not in [stage for _, stage in commands.calls]
    assert paths.blocks_path(tmp_path / "data", alias).read_bytes() == before


def test_a_book_started_over_takes_its_rulings_and_answers_from_the_one_set_aside(tmp_path, asked, monkeypatch):
    from ttrpg_extract import extract

    (tmp_path / "in").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: None)
    put(tmp_path, "synth.pdf")
    root, version = tmp_path / "data", ["1.0"]
    s, commands = make(tmp_path, tag_model=MODEL, prices=PRICED["prices"])

    def command(name, stage, arguments):
        commands.calls.append((name, stage))
        if stage == "extract":
            store.save_extraction(root, name, {}, book(LONG, version=version[0]).model_copy(update={"book": name}))
            return cli.EXIT_OK
        if stage in ("profile", "requests", "tag", "tag-collect"):
            return run(root, *arguments)
        commands.calls.pop()
        return commands(name, stage, arguments)

    s.run = command
    s.poll_every = 0.0
    for _ in range(3):
        s.once()
    (alias,) = [b.alias for b in s.books]
    assert len(asked.sent) == 1
    was = store.load_blocks(root, alias)
    store.save_profile(root, store.load_profile(root, alias).model_copy(update={"overrides": (BlockOverride(block_id=ids(was)["Tumbling"], action="body", reason="read"),)}))
    spent = s.purse.held()
    assert spent > 0
    version[0] = "2.0"
    s.again("all", [alias])
    for _ in range(3):
        s.once()
    assert store.load_blocks(root, alias).docling_version == "2.0"
    assert [o.block_id for o in store.load_profile(root, alias).overrides] == [ids(was)["Tumbling"]]
    assert len(asked.sent) == 2 and f"{alias}-p0002" in asked.sent[1] and not {f"{alias}-p0005", f"{alias}-p0006"} & set(asked.sent[1]), "the page whose heading was ruled to be text is asked, and its neighbours that show it"
    assert (paths.tags_dir(root, alias, prompt.PROMPT_VERSION) / "raw.jsonl").exists()
    # Money is put aside for what is sent alone, and for all of it when a person asks the task again.
    aside = [r["at_most_usd"] for r in s.purse.rows().values()]
    assert len(aside) == 2 and 0 < aside[1] < aside[0]
    s.tasks([alias], ["tag"], MODEL)
    for _ in range(3):
        s.once()
    assert len(asked.sent) == 3 and len(asked.sent[2]) == 6
    assert [r["at_most_usd"] for r in s.purse.rows().values()][2] > 0.9 * aside[0]
