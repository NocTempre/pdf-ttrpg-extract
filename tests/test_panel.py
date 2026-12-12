from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from test_service import Commands, make, place, put, stages  # noqa: F401
from ttrpg_extract import panel, service


def two(place, **settings):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF a")
    put(place, "Bbb.pdf", b"%PDF b")
    return make(place, **settings)


def states(s):
    return {b["book"]: b["state"] for b in panel.state(s)["books"]}


def test_a_pause_starts_nothing_and_outlives_a_restart(place):  # noqa: F811
    s, c = two(place)
    s.control.ask("pause", "", set())
    s.once()
    assert not c.calls and panel.state(s)["paused"] and states(s) == {"aaa": "waiting its turn", "bbb": "waiting its turn"}
    s, c = make(place)
    s.once()
    assert not c.calls
    s.control.ask("resume", "", set())
    s.once()
    assert states(s) == {"aaa": "done", "bbb": "done"}


def test_a_pause_during_a_book_stops_after_the_stage_that_runs(place):  # noqa: F811
    s, c = two(place)
    real = s.run
    s.run = lambda book, stage, arguments: (s.control.ask("pause", "", set()), real(book, stage, arguments))[1]
    s.once()
    assert c.calls == [("aaa", "extract")] and states(s)["aaa"] == "paused"


def test_a_book_left_out_is_not_touched_and_one_asked_for_goes_first(place):  # noqa: F811
    s, c = two(place)
    s.control.ask("pause", "", set())
    s.once()
    s.control.ask("skip", "aaa", {"aaa", "bbb"})
    s.control.ask("resume", "", set())
    s.once()
    assert not stages(c, "aaa") and states(s) == {"aaa": "left out", "bbb": "done"}
    put(place, "Ccc.pdf", b"%PDF c")
    s.control.ask("include", "aaa", {"aaa"})
    s.control.ask("first", "ccc", {"ccc"})
    c.calls.clear()
    s.once()
    assert [b for b, _ in c.calls][0] == "ccc" and set(states(s).values()) == {"done"} and not s.control.first


def test_one_book_is_tried_again_and_the_other_is_not(place):  # noqa: F811
    s, c = two(place)
    c.fail["profile"] = (2, "REFUSED: no body text")
    s.once()
    assert all(b["needs_you"] for b in panel.state(s)["books"])
    c.fail.clear()
    c.calls.clear()
    s.once()
    assert not c.calls
    s.control.ask("retry", "bbb", {"aaa", "bbb"})
    s.once()
    assert states(s) == {"aaa": "profile stopped", "bbb": "done"}


def test_nothing_is_started_when_the_disk_is_almost_full(place, monkeypatch):  # noqa: F811
    s, c = two(place)
    monkeypatch.setattr(service.shutil, "disk_usage", lambda path: type("D", (), {"total": 41e9, "used": 40e9, "free": 1e9}))
    s.once()
    assert not c.calls and "1.0 GB left" in panel.state(s)["halt"]


def test_no_money_is_put_aside_while_paused(place):  # noqa: F811
    s, c = two(place, outline_model="m", limit_usd=5.0, prices={"m": (0.05, 0.25)})
    real = s.run
    s.run = lambda book, stage, arguments: (stage == "ocr" and s.control.ask("pause", "", set()), real(book, stage, arguments))[1]
    s.once()
    assert "outline" not in stages(c) and s.purse.held() == 0


def test_the_page_answers_and_refuses_what_another_site_could_send(place):  # noqa: F811
    s, _ = two(place, api_key="not-a-key")
    s.once()
    server = panel.start(s, 0, "127.0.0.1")
    at = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(at + path, body, headers), timeout=10) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    try:
        assert ask("/")[0] == 200 and ask("/aaa/source/aaa.md")[0] == 404
        code, text = ask("/state")
        assert code == 200 and "not-a-key" not in text and len(json.loads(text)["books"]) == 2
        pause = json.dumps({"action": "pause"}).encode()
        assert ask("/ask", pause)[0] == 403 and not s.control.paused
        assert ask("/ask", pause, **{"X-Panel": "1", "Host": "evil.example.com"})[0] == 403 and ask("/state", Host="evil.example.com")[0] == 403
        assert ask("/ask", pause, **{"X-Panel": "1"})[0] == 200 and s.control.paused
        for bad in (b"[]", b"no", b'{"action":"skip","book":"../x"}', b'{"action":"spend","book":"aaa"}'):
            assert ask("/ask", bad, **{"X-Panel": "1"})[0] == 400
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("host,near", [("192.0.2.7:8080", True), ("[::1]:8080", True), ("localhost:8080", True), ("books.lan", True), ("evil.example.com:8080", False), ("", False)])
def test_only_an_address_or_a_home_name_opens_the_page(host, near):
    assert panel._near(host) is near


def test_money_and_models_are_changed_only_with_the_password(place):  # noqa: F811
    import base64

    body = json.dumps({"action": "set", "changes": {"limit_usd": 12, "tag_model": "claude-opus-5-5"}}).encode()
    for password in ("", "a word"):
        s, _ = two(place, panel_password=password)
        s.control.ask("pause", "", set())
        s.once()
        server = panel.start(s, 0, "127.0.0.1")

        def ask(path, body=None, word=None, **headers):
            if word is not None:
                headers["Authorization"] = "Basic " + base64.b64encode(f"me:{word}".encode()).decode()
            try:
                with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", body, headers), timeout=10) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as error:
                return error.code, error.read().decode()

        try:
            if not password:
                assert ask("/state")[0] == 200 and ask("/ask", body, **{"X-Panel": "1"})[0] == 403 and s.settings.limit_usd == 0
                continue
            assert [ask(p)[0] for p in ("/", "/state")] == [401, 401] and ask("/state", word="wrong")[0] == 401
            assert ask("/ask", body, **{"X-Panel": "1"})[0] == 401 and ask("/ask", body, word=password)[0] == 403 and s.settings.limit_usd == 0
            code, text = ask("/ask", body, word=password, **{"X-Panel": "1"})
            assert code == 200 and s.settings.limit_usd == 12 and s.settings.tag_model == "claude-opus-5-5" and password not in text
            assert ask("/ask", b'{"action":"set","changes":{"api_key":"x"}}', word=password, **{"X-Panel": "1"})[0] == 400
        finally:
            server.shutdown()
            server.server_close()


def test_the_graphics_card_is_shown_when_there_is_one(monkeypatch):
    monkeypatch.setattr(panel, "_card", [0.0, None])
    monkeypatch.setattr(panel.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "87, 1500, 4096, 64\n"}))
    assert panel.card() == {"busy": 87, "used_mb": 1500, "total_mb": 4096, "celsius": 64}
    monkeypatch.setattr(panel, "_card", [0.0, None])
    monkeypatch.setattr(panel.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert panel.card() is None
