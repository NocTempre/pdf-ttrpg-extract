"""Every answer of a model is kept, can be put in use again, and goes only when a person deletes it (D129)."""

from __future__ import annotations

import pytest

from ttrpg_extract import panel, paths, runs, service, store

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
