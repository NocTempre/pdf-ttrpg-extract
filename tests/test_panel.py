from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from test_service import Commands, make, place, put, stages  # noqa: F401
from ttrpg_extract import panel, paths, service, store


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
        assert all(ask(p)[0] == 200 and "Delapouite" in ask(p)[1] for p in ("/icon.svg", "/favicon.ico")), "the tab's icon, with its author's name"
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


def test_each_book_has_its_steps_and_links_to_its_files(place):  # noqa: F811
    s, c = two(place, panel_password="a word")
    s.control.ask("skip", "bbb", {"bbb"})
    s.once()
    s.once()
    s.choose({"tag_model": "claude-opus-5-5"})
    rows = {b["book"]: b for b in panel.state(s)["books"]}
    a, b = rows["aaa"]["steps"], rows["bbb"]["steps"]
    assert [a[k][0] for k in ("extracted", "images", "ocr")] == ["done", "done", "done"]
    assert {f: a[f][0] for f in ("outline", "fixes", "depicts", "tag", "parts", "ties", "sort", "compact", "reread")} == {"outline": "off", "fixes": "off", "depicts": "off", "tag": "waiting", "parts": "off", "ties": "off", "sort": "off", "compact": "off", "reread": "off"}
    assert set(a["models"]) == {"outline", "fixes", "depicts", "tag", "parts", "ties", "sort", "compact", "reread"}
    assert all(k in a for k in (c["key"] for c in panel.COLUMNS)), "every column has its step"
    assert b["extracted"][0] == "waiting" and rows["bbb"]["links"] == []
    assert ["Markdown", "/files/aaa/source/aaa.md"] in rows["aaa"]["links"] and ["Page images", "/files/aaa/source/audit/index.html"] in rows["aaa"]["links"]
    assert a["queues"] == {"extract": "done", "model": "open"}, "a book is extracted whatever a model still owes it (D168)"
    s.choose({"tag_model": ""})
    panel._steps[0] = 0.0
    assert {b["book"]: b for b in panel.state(s)["books"]}["aaa"]["steps"]["queues"] == {"extract": "done", "model": "none"}


def test_each_queue_is_done_by_itself():
    every = {c["key"]: ["done", ""] if not c["llm"] else ["off", ""] for c in panel.COLUMNS}
    stands = lambda document=True, **changed: tuple(panel._stands({**every, **{k: [v, ""] for k, v in changed.items()}}, document).values())  # noqa: E731
    assert stands() == ("done", "none")
    assert stands(ocr="off", readings="off", tag="done") == ("done", "done")
    assert stands(ocr="waiting", tag="done") == ("open", "done"), "answers do not finish an extraction"
    assert [stands(tag=x) for x in ("waiting", "running", "sent", "stopped")] == [("done", "open")] * 4
    assert stands(tag="done", sort="waiting") == ("done", "open")
    assert stands(images="running", tag="done") == ("done", "done"), "pages drawn again for an answer leave the extraction done"
    assert stands(False, images="running") == ("open", "none") and stands(images="stopped") == ("open", "none")
    assert {panel.queue_of(x) for x in ("extract", "profile", "stream", "ocr", "source", "readings")} == {"extract"}
    assert {panel.queue_of(x) for x in (*service.FEATURES, "tag-collect", "requests")} == {"model"}


def test_what_stopped_is_said_in_the_queue_it_stopped_in(place):  # noqa: F811
    s, c = two(place)
    c.fail["ocr"] = (2, "REFUSED: no reader")
    s.once()
    book = panel.state(s)["books"][0]
    assert book["steps"]["stuck"] == {"extract": ["ocr: REFUSED: no reader"], "model": []}
    assert book["said"]["extract"] == [] and book["steps"]["queues"]["extract"] == "open"


def test_a_step_that_failed_says_why(place):  # noqa: F811
    s, c = two(place)
    c.fail["ocr"] = (2, "REFUSED: no reader")
    s.once()
    assert panel.state(s)["books"][0]["steps"]["ocr"] == ["stopped", "REFUSED: no reader"]


def test_a_long_reason_keeps_its_end(place):  # noqa: F811
    s, _ = two(place)
    log = s._log("aaa", "ocr")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("Traceback\nFail: the Zorp node " + "of " * 200 + "had no room", encoding="utf-8")
    why = s.why("aaa", "ocr", 1)
    assert len(why) == 300 and why.startswith("Fail: the Zorp") and why.endswith("had no room")
    store.write_json(s._failures("aaa"), {"ocr": {"reads": 0, "refused": False, "tries": 1, "why": why}})
    assert panel.steps(s, "aaa", {})[0]["ocr"] == ["stopped", why]


def test_only_the_files_meant_to_be_read_are_opened_and_only_with_a_password(place):  # noqa: F811
    import base64

    s, _ = two(place, panel_password="a word")
    s.once()
    good = ("/files/aaa/source/aaa.md", "/files/aaa/source/", "/files/aaa/source/audit/index.html", "/files/aaa/readings.json")
    bad = ("/files/aaa/", "/files/aaa/blocks.json", "/files/aaa/source/../blocks.json", "/files/aaa/source/%2e%2e/blocks.json", "/files/aaa/source/..%5cblocks.json", "/files/_service/spend.jsonl",
           "/files/../in/Aaa.pdf", "/files/aaa/source/C:/Windows/win.ini", "/files/aaa/source//etc/passwd", "/files/zzz/source/", "/files/", "/files/aaa/source/none")
    assert all(panel.opened(s, p) for p in good) and not any(panel.opened(s, p) for p in bad)
    server = panel.start(s, 0, "127.0.0.1")

    def ask(path, word="a word"):
        headers = {"Authorization": "Basic " + base64.b64encode(f"me:{word}".encode()).decode()} if word else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", None, headers), timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, b""

    try:
        code, headers, body = ask(good[0])
        assert code == 200 and body == b"{}" and headers["Content-Type"].startswith("text/plain") and "sandbox" in headers["Content-Security-Policy"]
        assert b'href="aaa.md"' in ask("/files/aaa/source/")[2] and ask("/files/aaa/source")[0] == 200
        assert ask(good[0], word="")[0] == 401 and {ask(p)[0] for p in bad} <= {404}
        s.settings = s.purse.settings = service.Settings()
        assert ask(good[0], word="")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_queue_is_ordered_crossed_out_and_held(place):  # noqa: F811
    s, c = two(place)
    put(place, "Ccc.pdf", b"%PDF c")
    known = {"aaa", "bbb", "ccc"}
    s.control.ask("pause", [], known)
    s.once()
    s.control.ask("order", ["ccc", "aaa", "bbb"], known)
    assert s.queue() == ["ccc", "aaa", "bbb"]
    s.control.ask("skip", ["aaa"], known)
    s.control.ask("hold", [], known)
    put(place, "Ddd.pdf", b"%PDF d")
    s.control.ask("resume", [], known)
    s.once()
    assert s.queue() == ["bbb", "ccc"] or s.queue() == ["ccc", "bbb"]
    assert [b for b, stage in c.calls if stage == "extract"] == ["ccc", "bbb"] and s.control.skip == {"aaa", "ddd"}
    s.control.ask("include", ["ddd", "aaa"], known | {"ddd"})
    s.once()
    assert {b for b, stage in c.calls if stage == "extract"} == {"aaa", "bbb", "ccc", "ddd"}
    for bad in (("order", []), ("skip", ["zzz"]), ("skip", [None]), ("burn", ["aaa"])):
        with pytest.raises(ValueError):
            s.control.ask(*bad, known)


def test_a_new_pdf_does_not_wait_for_all_the_others(place):  # noqa: F811
    s, c = two(place)
    real = s.run
    s.run = lambda book, stage, arguments: ((book, stage) == ("aaa", "extract") and put(place, "Aab.pdf", b"%PDF n"), real(book, stage, arguments))[1]
    s.once()
    assert {b for b, _ in c.calls} == {"aaa"} and s.control.wake.is_set()
    s.once()
    assert {b for b, _ in c.calls} == {"aaa", "aab", "bbb"}


def test_a_step_cut_short_is_no_failure_and_runs_again(place):  # noqa: F811
    s, c = two(place)
    real = s.run

    def cut(book, stage, arguments):
        if stage == "ocr" and book == "aaa":
            s.cutting = True
            return 1
        return real(book, stage, arguments)

    s.run = cut
    s.once()
    assert ("aaa", "source") not in c.calls and ("bbb", "source") in c.calls and not s.failed("aaa") and not s.cutting
    s.run = real
    s.once()
    assert ("aaa", "source") in c.calls


def test_a_pdf_is_added_from_the_page_once(place):  # noqa: F811
    import io

    s, _ = two(place)
    s.once()
    send = lambda name, data, size=None: panel.take_in(s, name, len(data) if size is None else size, io.BytesIO(data).read)  # noqa: E731
    assert send("New one.pdf", b"%PDF-1.7 new") == "" and (place / "in" / "New one.pdf").read_bytes() == b"%PDF-1.7 new"
    put(place, "Eee.pdf", b"%PDF-1.7 e")
    s.once()
    assert "the same file as Eee.pdf" in send("Other name.pdf", b"%PDF-1.7 e")
    assert "there already" in send("New one.pdf", b"%PDF-1.7 x") and "not a PDF" in send("y.pdf", b"MZ") and "whole" in send("z.pdf", b"%PDF-1.7", 99)
    for name in ("../up.pdf", "a/b.pdf", "x.exe", ".pdf", "c:x.pdf", "n\n.pdf", ""):
        assert "cannot be used" in send(name, b"%PDF-1.7")
    assert sorted(p.name for p in (place / "in").iterdir()) == ["Aaa.pdf", "Bbb.pdf", "Eee.pdf", "New one.pdf"]


def test_a_page_is_inspected_with_what_each_version_made_of_it(place):  # noqa: F811
    s, _ = two(place, panel_password="a word")
    s.once()
    source = paths.source_dir(s.root, "aaa") / "aaa.md"
    entry = lambda n, page: "<!-- " + json.dumps({"id": f"#/t/{n}", "kind": "text", "tags": ["role:rule"], "blocks": [{"id": f"#/t/{n}", "page": page}]}) + f" -->\nPassage {n}.\n\n"  # noqa: E731
    source.write_text("# aaa\n\n" + entry(1, 3) + entry(2, 3) + entry(3, 4), encoding="utf-8")
    paths.srd_dir(s.root, "aaa").mkdir(parents=True, exist_ok=True)
    store.write_json(paths.srd_dir(s.root, "aaa") / "aaa-player.report.json", {"left_out": {"#/t/2": "for the judge only"}, "cut": {}})
    seen = panel.page_of(s, "aaa", 3)
    assert [e["text"] for e in seen["entries"]] == ["Passage 1.", "Passage 2."]
    assert [e["versions"]["player"] for e in seen["entries"]] == [["kept", ""], ["out", "for the judge only"]]
    assert panel.page_of(s, "zzz", 3) is None and panel.page_of(s, "aaa", 9)["entries"] == []
    assert panel.opened(s, "/files/aaa/pdf") == place / "in" / "Aaa.pdf"
    made = paths.exports_dir(s.root)
    made.mkdir()
    (made / "x-player.md").write_text("x")
    (made / "other.md").write_text("x")
    s.builds.entries = [{"id": "x-player", "kind": "player", "books": ["aaa"], "state": "done", "why": "", "files": ["x-player.md"]}]
    assert panel.opened(s, "/files/_exports/x-player.md") and not panel.opened(s, "/files/_exports/other.md") and not panel.opened(s, "/files/_exports/../_service/spend.jsonl")


def test_a_step_is_done_again_from_nothing_and_the_rest_is_left_alone(place):  # noqa: F811
    s, c = two(place)
    c.fail["ocr"] = (2, "REFUSED: no card")
    s.once()
    assert {b["steps"]["ocr"][0] for b in panel.state(s)["books"]} == {"stopped"}
    c.fail.clear()
    c.calls.clear()
    s.again("ocr", ["aaa"])
    panel._steps[1] = None
    assert [b["steps"]["ocr"] for b in panel.state(s)["books"] if b["book"] == "aaa"] == [["waiting", "to be done again"]]
    s.once()
    assert ("aaa", "ocr") in c.calls and not {("bbb", "ocr"), ("aaa", "extract"), ("aaa", "profile")} & set(c.calls)
    c.calls.clear()
    (paths.ocr_dir(s.root, "aaa") / "mine.txt").write_text("read before")
    s.again("ocr", ["aaa"])
    s.once()
    assert ("aaa", "ocr") in c.calls and not (paths.ocr_dir(s.root, "aaa") / "mine.txt").exists()
    assert (s.root / service.HOME / "cleared" / "aaa" / "ocr" / "ocr" / "mine.txt").exists()
    c.calls.clear()
    s.again("all", ["bbb"])
    s.once()
    assert [stage for book, stage in c.calls if book == "bbb"][:4] == ["extract", "profile", "stream", "ocr"] and not s.control.redo
    assert not [stage for book, stage in c.calls if book == "aaa"]
    for step, books in (("nothing", ["aaa"]), ("ocr", ["../aaa"]), ("ocr", []), ("sort", ["aaa"])):
        with pytest.raises(ValueError):
            s.again(step, books)


def test_a_step_whose_answer_is_out_is_not_asked_again(place):  # noqa: F811
    s, c = two(place, parts_model="m", prices={"m": (0.05, 0.25)})
    s.once()
    sent = paths.parts_dir(s.root, "aaa", "v", "m")
    sent.mkdir(parents=True)
    (sent / "batch.json").write_text("{}")
    with pytest.raises(ValueError, match="still out"):
        s.again("parts", ["aaa"])
    (sent / "raw.jsonl").write_text("")
    s.again("parts", ["aaa"])
    s._set_aside()
    assert not sent.exists() and (s.root / service.HOME / "cleared" / "aaa" / "parts").is_dir()


def test_the_installer_keeps_the_processors_onnx_runtime_away_from_the_cards():
    script = (Path(__file__).resolve().parents[1] / "deploy" / "install.sh").read_text(encoding="utf-8")
    lines = [x for x in script.splitlines() if "pip\" install" in x and not x.lstrip().startswith("#")]
    assert any("--no-deps" in x and "pymupdf" in x for x in lines) and not any("export" in x for x in lines)


def test_a_built_wiki_runs_its_scripts_in_a_sandbox_of_its_own_and_other_files_run_none(place):  # noqa: F811
    import base64

    s, _ = two(place, panel_password="a word")
    s.once()
    made = paths.exports_dir(s.root)
    made.mkdir()
    (made / "lore-wiki.html").write_text("<html></html>")
    (made / "lore-wiki.tiddlers.json").write_text("[]")
    s.builds.entries = [{"id": "lore-wiki", "kind": "wiki", "books": ["aaa"], "state": "done", "why": "", "files": ["lore-wiki.html", "lore-wiki.tiddlers.json"]}]
    server = panel.start(s, 0, "127.0.0.1")
    try:
        def policy(path):
            ask = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", None, {"Authorization": "Basic " + base64.b64encode(b"me:a word").decode()})
            with urllib.request.urlopen(ask, timeout=10) as r:
                return r.headers["Content-Security-Policy"]

        wiki, plain = policy("/files/_exports/lore-wiki.html"), policy("/files/_exports/lore-wiki.tiddlers.json")
        assert "allow-scripts" in wiki and "allow-same-origin" not in wiki and "connect-src" not in wiki and "default-src 'none'" in wiki
        assert "allow-scripts" not in plain and "script-src" not in plain
    finally:
        server.shutdown()


def test_a_preview_shows_the_books_pages_so_it_is_drawn_only_with_the_password(place):  # noqa: F811
    import base64

    for password in ("", "a word"):
        s, _ = two(place, panel_password=password)
        s.control.ask("pause", "", set())
        s.once()
        shown = []
        s.show = lambda book, arguments: shown.append(arguments)
        server = panel.start(s, 0, "127.0.0.1")
        headers = {"X-Panel": "1", **({"Authorization": "Basic " + base64.b64encode(f"me:{password}".encode()).decode()} if password else {})}
        body = json.dumps({"action": "preview", "kind": "player", "books": ["aaa"], "layout": {"design": "book"}}).encode()
        try:
            try:
                with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/ask", body, headers), timeout=10) as r:
                    code, text = r.status, r.read().decode()
            except urllib.error.HTTPError as error:
                code, text = error.code, error.read().decode()
            assert code == 400 and not shown
            assert ("password" in json.loads(text)["error"]) is (not password), "without one it is refused for that; with one, for the book not being sorted"
        finally:
            server.shutdown()
            server.server_close()


def test_the_most_a_level_could_cost_is_summed_and_what_cannot_be_sized_says_why(place):  # noqa: F811
    s, _ = two(place, prices={"some-model": (1.0, 5.0)})
    s.control.ask("skip", "bbb", {"bbb"})
    s.once()
    said = s.estimate(["aaa", "bbb"], ["outline", "fixes", "parts"], "some-model")
    why = {(b, f): w for b, f, w in said["unknown"]}
    assert why[("aaa", "outline")] == "the outline is sized when it is sent"
    assert why[("bbb", "parts")] == "the book is not extracted yet"
    assert ("aaa", "fixes") not in why or why[("aaa", "fixes")].startswith("it waits for")
    assert said["usd"] >= 0 and not said["free"]
    with pytest.raises(ValueError, match="no such model"):
        s.estimate(["aaa"], ["parts"], "unpriced")
    with pytest.raises(ValueError, match="no such task"):
        s.estimate(["aaa"], ["poems"], "some-model")


def test_every_task_asked_of_a_model_has_a_column_and_every_need_names_a_column():
    keys = [c["key"] for c in panel.COLUMNS]
    assert {f for f, _ in service.KEPT} <= {c["key"] for c in panel.COLUMNS if c["llm"]}
    assert all(set(c["needs"]) | set(c["uses"]) <= set(keys) for c in panel.COLUMNS)
    assert all(keys.index(n) < keys.index(c["key"]) for c in panel.COLUMNS for n in c["needs"]), "a column stands after what it needs"


def test_a_build_is_deleted_with_its_own_files_and_clearing_leaves_the_waiting_and_the_running(place):  # noqa: F811
    s, _ = two(place)
    made = paths.exports_dir(s.root)
    made.mkdir()
    for name in ("a.pdf", "a.json", "shared.csv", "b.md", "b.json", "c.md", "c.json"):
        (made / name).write_text("x")
    (s.root / "outside.txt").write_text("x")
    s.builds.entries = [
        {"id": "a", "kind": "srd", "books": ["aaa"], "state": "done", "why": "", "files": ["a.pdf", "shared.csv", "../outside.txt"]},
        {"id": "b", "kind": "srd", "books": ["aaa"], "state": "stopped", "why": "", "files": ["shared.csv", "b.md"]},
        {"id": "c", "kind": "srd", "books": ["aaa"], "state": "done", "why": "", "files": ["c.md"]},
        {"id": "w", "kind": "srd", "books": ["bbb"], "state": "waiting", "why": "", "files": []},
    ]
    assert s.builds.drop("a") == 2 and not (made / "a.pdf").exists() and not (made / "a.json").exists()
    assert (made / "shared.csv").exists(), "a file another build lists stays"
    assert (s.root / "outside.txt").exists(), "only a bare name in the folder of builds is deleted"
    with pytest.raises(ValueError, match="no such build"):
        s.builds.drop("a")
    s.now = {"build": "b"}
    with pytest.raises(ValueError, match="being built"):
        s.builds.drop("b")
    assert s.builds.clear() == 1 and [b["id"] for b in s.builds.entries] == ["b", "w"], "the one being built and the one waiting stay"
    s.now = {}
    assert s.builds.clear() == 1 and [b["id"] for b in s.builds.entries] == ["w"]
    assert not (made / "shared.csv").exists() and store.read_json(s.builds.path) == s.builds.entries


@pytest.mark.parametrize(("address", "local"), [("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True), ("10.0.0.5", False), ("::ffff:10.0.0.2", False), ("nonsense", False)])
def test_only_a_page_open_on_this_very_machine_opens_its_file_explorer(address, local):
    assert panel._loopback(address) is local


def test_a_linked_file_is_shown_where_it_is_and_no_path_of_the_callers_own_is_taken(place):  # noqa: F811
    s, _ = two(place, panel_password="a word", folder_out=place / "books-out", out_seen_as="\\\\nas\\books\\out")
    (place / "books-out").mkdir()
    s.once()
    shown = []
    there = panel.reveal(s, "/files/aaa/source/aaa.md", local=True, opener=lambda p: shown.append(p) or True)
    assert there == {"path": "\\\\nas\\books\\out\\aaa\\source\\aaa.md", "where": "out", "opened": True}, "sent, under the name the owner's machine gives the out folder"
    (s.root / "aaa" / "source" / "aaa.md").write_text("changed since")
    here = panel.reveal(s, "/files/aaa/source/aaa.md", local=False, opener=lambda p: shown.append(p) or True)
    assert here["where"] == "service" and here["path"].endswith("aaa.md") and not here["opened"], "changed since it was sent, and the page is open elsewhere"
    assert shown == [(s.root / "aaa" / "source" / "aaa.md").resolve()]
    for bad in ("/files/aaa/blocks.json", "/files/aaa/source/../blocks.json", "C:/Windows", str(s.root / "aaa" / "blocks.json"), ""):
        with pytest.raises(ValueError, match="no such file"):
            panel.reveal(s, bad, local=True, opener=lambda p: shown.append(p) or True)
    assert len(shown) == 1


def test_files_are_shown_and_builds_deleted_from_the_page_only_with_the_password(place):  # noqa: F811
    s, _ = two(place)
    s.once()
    s.builds.entries = [{"id": "a", "kind": "srd", "books": ["aaa"], "state": "done", "why": "", "files": []}]
    server = panel.start(s, 0, "127.0.0.1")

    def ask(body):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/ask", json.dumps(body).encode(), {"X-Panel": "1"}), timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        for body in ({"action": "reveal", "file": "/files/aaa/source/aaa.md"}, {"action": "drop_build", "id": "a"}, {"action": "clear_builds"}):
            code, said = ask(body)
            assert code == 400 and "password" in said["error"]
        assert [b["id"] for b in s.builds.entries] == ["a"]
    finally:
        server.shutdown()
        server.server_close()
