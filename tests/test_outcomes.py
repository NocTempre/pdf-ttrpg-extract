"""A command says how it ended in a record; its printed lines are for people (D174)."""

from __future__ import annotations

import os

import pytest

from ttrpg_extract import cli, outcomes

from test_service import make, place  # noqa: F401


@pytest.fixture
def log(tmp_path, monkeypatch):
    log = tmp_path / "logs" / "stage.txt"
    log.parent.mkdir()
    monkeypatch.setenv(outcomes.PLACE, str(outcomes.clear(log)))
    yield log
    outcomes.begin()  # with no place named: nothing more is written there


def test_a_refused_command_leaves_why_and_its_place_is_not_handed_on(log, tmp_path):
    assert cli.main(["--data-dir", str(tmp_path / "data"), "profile", "--book", "absent"]) == cli.EXIT_REFUSED
    end = outcomes.read(log)
    assert end.ended == outcomes.REFUSED and end.why.startswith("REFUSED: ") and outcomes.PLACE not in os.environ


def test_a_command_run_by_hand_leaves_no_record(tmp_path):
    cli.main(["--data-dir", str(tmp_path / "data"), "profile", "--book", "absent"])
    assert not list(tmp_path.rglob("*.json"))


def test_a_batch_that_is_out_says_how_far_it_is_and_what_it_waits_for(log):
    outcomes.begin()
    outcomes.say("batch b1: in_progress")
    outcomes.still_out("in_progress (processing 9)", "the server is off")
    outcomes.end(2)
    assert outcomes.read(log) == outcomes.Outcome(outcomes.OUT, "batch b1: in_progress", "in_progress (processing 9)", "the server is off")


@pytest.mark.parametrize("code, ended", [(0, outcomes.OK), (3, outcomes.GATE), (2, outcomes.REFUSED), (1, outcomes.BROKE)])
def test_a_command_ends_as_its_code_says(log, code, ended):
    outcomes.begin()
    for line in ("REFUSED: no reader", "a last line", ""):
        outcomes.say(line)
    outcomes.end(code)
    assert outcomes.read(log).ended == ended and outcomes.read(log).why == "REFUSED: no reader"


def test_books_begun_are_on_record_while_the_build_runs(log):
    outcomes.begin()
    outcomes.book_begun()
    outcomes.book_begun()
    assert outcomes.read(log).begun == 2 and outcomes.read(log).ended == outcomes.BROKE, "nothing says yet how it ended"


def test_a_command_that_broke_down_shows_its_last_line_and_nothing_is_read_out_of_it(log):
    outcomes.begin()
    log.write_text("REFUSED: said on the way; it waits: long\nTraceback\nFail: no room\n", encoding="utf-8")
    end = outcomes.read(log, 1)
    assert (end.ended, end.why, end.waits) == (outcomes.BROKE, "Fail: no room", "")
    outcomes.clear(log)
    log.write_text("", encoding="utf-8")
    assert outcomes.read(log, -9).why == "exit -9"


def test_the_service_and_a_real_command_agree_on_the_record(place):  # noqa: F811
    s, _ = make(place)
    assert s._command("absent", "profile", ["profile", "--book", "absent"]) == 2
    assert outcomes.read(s._log("absent", "profile")).ended == outcomes.REFUSED
