"""Every answer of a model is kept, can be put in use again, and goes only when a person deletes it (D129)."""

from __future__ import annotations

import os

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import compact, modeldepicts, modelfixes, outline, panel, paths, prompt, reread, runs, service, sorting, store
from ttrpg_extract.calibration import Calibration

from test_service import MODEL, asking, place, put, stages  # noqa: F401

OTHER = "claude-haiku-5-5"


@pytest.fixture
def tagged(place, monkeypatch):  # noqa: F811
    """(the service, its commands, the book) with its mechanics answered, and no batch cancelled at a real API."""
    put(place)
    s, c = asking(place, tag_model=MODEL, limit_usd=0.0, panel_password="a word")
    s.stopped_batches = []
    monkeypatch.setattr(s, "stop_batch", lambda *a: s.stopped_batches.append(a))
    s.once()
    s.once()
    c.calls.clear()
    s.poll_every = 999  # what is sent from here on stays out until a test lets it come back
    return s, c, s.books[0].alias


def states(s, alias):
    return [(r["feature"], r["state"]) for r in s.runs_of(alias)["runs"]]


def test_asked_again_the_old_answer_is_stored_and_can_be_used_or_deleted(tagged):
    s, c, alias = tagged
    assert states(s, alias) == [("tag", "in use")]
    (s.live(alias, "tag")[0] / "raw.jsonl").write_text("the first")
    s.task([alias], "tag", OTHER)
    s.once()
    assert "tag" in stages(c) and states(s, alias) == [("tag", "at the API"), ("tag", "stored")]
    with pytest.raises(ValueError, match="still out"):
        s.use_run(alias, "tag", s.runs_of(alias)["runs"][1]["id"])
    s.poll_every = 0
    s.once()
    now, old = s.runs_of(alias)["runs"]
    assert (now["state"], old["state"]) == ("in use", "stored") and old["usd"] == pytest.approx(0.002) and s.purse.held() > 0.002
    c.calls.clear()
    s.use_run(alias, "tag", old["id"])
    s.once()
    (run,) = s.live(alias, "tag")
    assert (run / "raw.jsonl").read_text() == "the first" and not (run / runs.NOTE).exists()
    assert "source" in stages(c) and "tag" not in stages(c), "the document is made again and nothing is asked"
    (_, other) = s.runs_of(alias)["runs"]
    with pytest.raises(ValueError, match="no such stored run"):
        s.drop_run(alias, "tag", "../" + other["id"])
    s.drop_run(alias, "tag", other["id"])
    assert states(s, alias) == [("tag", "in use")]


def test_a_book_started_over_keeps_its_answers(tagged):
    s, _, alias = tagged
    s.control.ask("redo", [alias], {alias}, "all")
    s._set_aside()
    s._set_aside()
    assert states(s, alias) == [("tag", "stored")] and not paths.blocks_path(s.root, alias).exists()


def test_a_cancelled_batch_is_collected_stored_and_not_asked_again(tagged):
    s, c, alias = tagged
    s.task([alias], "tag", MODEL)
    s.once()
    s.cancel([alias])
    assert s.stopped_batches == [("b2", MODEL, "")] and s.runs_of(alias)["runs"][0]["cancelling"] and panel.batches(s)["out"][0]["cancelling"]
    with pytest.raises(ValueError, match="nothing is out"):
        s.cancel([alias], "tag")
    c.calls.clear()
    s.once()
    s.once()
    assert states(s, alias) == [("tag", "stored"), ("tag", "stored")] and stages(c).count("tag-collect") == 1 and "tag" not in stages(c)
    assert not s.control.cancelled and not panel.batches(s)["out"]


def test_a_batch_cancelled_before_any_answer_costs_nothing(tagged):
    s, c, alias = tagged
    before = s.purse.held()
    s.task([alias], "tag", MODEL)
    s.once()
    c.usage = None
    s.cancel([alias], "tag")
    s.once()
    assert states(s, alias) == [("tag", "stored")] and s.purse.held() == pytest.approx(before)


def test_a_turn_that_is_cancelled_keeps_what_was_answered(tagged):
    s, _, alias = tagged
    (run,) = s.live(alias, "tag")
    (run / "raw.jsonl").unlink()
    (run / "answers.jsonl").write_text("")
    store.write_json(run / "batch.json", {"batch_id": "turns-1", "model": MODEL})
    s.cancel([alias], "tag")
    s._set_aside()
    assert states(s, alias) == [("tag", "stored, not complete")] and not s.stopped_batches and s.model(alias, "tag") == ""


def test_a_batch_that_went_out_meanwhile_is_not_set_aside(tagged):
    s, _, alias = tagged
    (run,) = s.live(alias, "tag")
    (run / "raw.jsonl").unlink()
    s.control.ask("redo", [alias], {alias}, "tag")
    s._set_aside()
    assert (run / "batch.json").exists()


def test_one_book_can_have_its_own_model_or_none(place):  # noqa: F811
    put(place)
    s, c = asking(place, tag_model=MODEL)
    s.once()
    alias = s.books[0].alias
    for books, task, model in ((["no"], "tag", ""), ([alias], "ocr", ""), ([alias], "sort", "no-such-model")):
        with pytest.raises(ValueError):
            s.task(books, task, model)
    s.task([alias], "ties", "")
    s.task([alias], "sort", OTHER)
    again = service.Service(s.root, s.inbox, s.settings, run=c)
    assert (again.model(alias, "sort"), again.model(alias, "ties"), again.model(alias, "tag")) == (OTHER, "", MODEL)


def test_what_was_set_aside_before_there_was_a_shelf_is_taken_in(place):  # noqa: F811
    old = place / "data" / service.HOME / "cleared" / "aaa"
    for home in (old / "parts", old / "all" / "book"):
        (home / "parts" / "v1" / "m").mkdir(parents=True)
        (home / "parts" / "v1" / "m" / "raw.jsonl").write_text("{}")
    assert runs.adopt(place / "data", service.KEPT) == 2 and runs.adopt(place / "data", service.KEPT) == 0


def test_a_book_is_called_by_its_title_until_it_is_renamed(tagged):
    s, _, alias = tagged
    book, document = s.books[0], paths.stream_dir(s.root, alias) / "document.json"
    assert s.title(book) == book.pdf.stem.replace("_", " ")
    for n, (said, shown) in enumerate((("Microsoft Word - Vorls.docx", "Vorls"), ("untitled-1", book.pdf.stem.replace("_", " ")), ("The Tarrow", "The Tarrow"))):
        store.write_json(document, {"metadata": {"Title": said}})
        s.titles.clear()
        assert s.title(book) == shown, n
    s.rename(alias, " My \n book ")
    assert s.title(book) == "My book" and panel.state(s)["books"][0]["title"] == "My book" and s.books[0].alias == alias
    s.rename(alias, "")
    assert s.title(book) == "The Tarrow"


def test_a_book_is_given_a_code_and_listed_by_it_and_its_name(tagged):
    s, _, alias = tagged
    book = s.books[0]
    assert s.code(book) == "" and s.label(alias) == s.title(book)
    s.recode(alias, " QX\n4 ")
    assert s.code(book) == "QX 4" and s.label(alias) == "QX 4 " + s.title(book) and s.suggested_code(book) == ""
    row = panel.state(s)["books"][0]
    assert row["code"] == "QX 4" and row["title"] == s.title(book)
    s.recode(alias, "")
    assert s.code(book) == "" and alias not in s.control.codes
    s.rename(alias, "QY12 The Vorl Hold")
    assert s.suggested_code(book) == "" and s.label(alias) == "QY12 The Vorl Hold"
    store.write_json(paths.stream_dir(s.root, alias) / "document.json", {"metadata": {"Title": "QZ7 Vorls"}})
    s.titles.clear()
    assert s.suggested_code(book) == "QZ7", "the PDF's own title is searched, the name given is not"


def test_a_batch_left_out_beside_an_answer_in_use_is_collected_and_stored(place):  # noqa: F811
    from test_service import PRICED, Commands, make

    put(place)
    s, c = make(place, **PRICED, panel_password="a word")
    s.once()
    alias = s.books[0].alias
    used = paths.outline_dir(s.root, alias, outline.spec().version, "other-model")
    used.mkdir(parents=True)
    (used / "raw.jsonl").write_text("{}")
    store.write_json(used / "batch.json", {"batch_id": "b0", "model": "other-model"})
    assert len(panel.batches(s)["out"]) == 1
    c.ended = True
    s.once()
    assert sorted(states(s, alias)) == [("outline", "in use"), ("outline", "stored")] and s.live(alias, "outline") == [used.parent / "other-model"]
    assert not panel.batches(s)["out"] and not s.control.cancelled and s.purse.held() == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6)
    assert isinstance(c, Commands)


def test_a_cancelled_batch_that_cannot_be_collected_is_counted_at_its_most_and_stored(place, monkeypatch):  # noqa: F811
    from test_service import PRICED, make

    put(place)
    s, c = make(place, **PRICED, panel_password="a word")
    monkeypatch.setattr(s, "stop_batch", lambda *a: None)
    s.once()
    alias, most = s.books[0].alias, s.purse.held()
    c.fail["outline-collect"] = (2, "REFUSED: the outline batch was made from another extraction of this book")
    s.cancel([alias], "outline")
    s.once()
    assert states(s, alias) == [("outline", "stored, not complete")] and s.purse.held() == most > 0
    assert not panel.batches(s)["out"] and not s.control.cancelled and not s.books[0].needs_you


def test_money_held_for_a_batch_whose_record_is_gone_is_closed_at_its_most(tagged):
    s, _, alias = tagged
    before = s.purse.held()
    s.purse.reserve("parts/x/1", alias, "parts", MODEL, 0.5)
    s.cancel([alias], "parts")
    assert s.purse.held() == pytest.approx(before + 0.5) and not panel.batches(s)["out"]
    with pytest.raises(ValueError, match="nothing is out"):
        s.cancel([alias], "parts")


def test_a_batch_that_has_ended_is_collected_and_not_cancelled(monkeypatch):
    from types import SimpleNamespace

    stopped = []

    class Batches:
        def __init__(self, model, client=None):
            pass

        def status(self, ident):
            return SimpleNamespace(ended=ident == "over")

        def cancel(self, ident):
            stopped.append(ident)

    monkeypatch.setattr(service.tagger, "AnthropicBatchTagger", Batches)
    service.Service.stop_batch("over", MODEL, "")
    service.Service.stop_batch("going", MODEL, "")
    assert stopped == ["going"]


def held(root):
    """A book of one rule, and the request that asks of it."""
    b = BookBuilder("vorls")
    b.heading("VAULTING")
    b.text("A vorl vaults a wall no taller than itself, and lands prone.")
    built = b.build()
    store.save_extraction(root, "vorls", {"origin": {}}, built)
    store.save_profile(root, profile_for(built))
    cal = Calibration(store.load_blocks(root, "vorls"), store.load_profile(root, "vorls"))
    return cal, prompt.build_requests(cal)


def stored(root, cal, requests, name="one", folder="sort", at=1, **batch):
    """A run of the book that can be used, but for what `batch` says otherwise (None leaves a word out)."""
    home = paths.book_dir(root, "vorls") / folder / "v" / name
    store.write_jsonl(home / "requests.jsonl", requests)
    store.write_jsonl(home / "raw.jsonl", [])
    said = {"model": "m", "extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests), **batch}
    store.write_json(home / "batch.json", {k: v for k, v in said.items() if v is not None})
    os.utime(home / "raw.jsonl", (at, at))
    return home


@pytest.mark.parametrize(
    ("batch", "gone", "why"),
    [
        ({}, (), ""),
        ({}, ("raw.jsonl",), runs.NOT_COLLECTED),
        ({}, ("batch.json",), runs.NO_RECORD),
        ({}, ("requests.jsonl",), runs.NO_RECORD),
        ({"collected_sha": None}, (), runs.NO_RECORD),
        ({"collected_sha": "0" * 64}, (), runs.OTHER_REQUESTS),
        ({"extraction": "another"}, (), runs.OTHER_EXTRACTION),
        ({"extraction": None}, (), ""),  # it names none, and its blocks are the extraction's
    ],
)
def test_a_run_says_why_its_answers_cannot_be_used(tmp_path, batch, gone, why):
    cal, requests = held(tmp_path)
    home = stored(tmp_path, cal, requests, **batch)
    for name in gone:
        (home / name).unlink()
    (run,) = runs.every(tmp_path, cal, "sort")
    assert (run.name, run.why) == ("v/one", why)
    assert runs.in_use(tmp_path, cal, "sort") == ((run, "") if not why else (None, "" if why == runs.NOT_COLLECTED else why))


def test_a_run_that_names_no_extraction_is_told_by_its_blocks(tmp_path):
    cal, (first, *rest) = held(tmp_path)
    changed = first.model_copy(update={"blocks": (first.blocks[0].model_copy(update={"text": "VAULTING, as it was"}), *first.blocks[1:])})
    home = stored(tmp_path, cal, [changed, *rest], extraction=None)
    assert runs.held_to(cal, home).why == runs.OTHER_EXTRACTION
    assert runs.look(home).why == "", "held to no extraction"


def test_the_newest_run_that_can_be_used_is_and_one_set_aside_is_not(tmp_path):
    cal, requests = held(tmp_path)
    assert runs.in_use(tmp_path, cal, "sort") == (None, "")
    stored(tmp_path, cal, requests, "a", at=3)
    b = stored(tmp_path, cal, requests, "b", at=5)
    stored(tmp_path, cal, requests, "c", at=9, extraction="another")
    assert runs.in_use(tmp_path, cal, "sort")[0].name == "v/b"
    runs.shelve(tmp_path, "vorls", "sort", b, paths.book_dir(tmp_path, "vorls"))
    assert runs.in_use(tmp_path, cal, "sort")[0].name == "v/a"


@pytest.mark.parametrize(("folder", "read"), [("sort", sorting.stored), ("compact", compact.stored), ("fixes", modelfixes.stored), ("depicts", modeldepicts.stored), ("reread", lambda root, cal: reread.stored_for(root, cal, "c"))])
def test_no_reader_takes_answers_to_other_requests(tmp_path, folder, read):
    cal, requests = held(tmp_path)
    stored(tmp_path, cal, requests, folder=folder, compaction="c")
    assert read(tmp_path, cal)[0] is not None
    stored(tmp_path, cal, requests, folder=folder, compaction="c", collected_sha="0" * 64)
    assert read(tmp_path, cal)[0] is None
