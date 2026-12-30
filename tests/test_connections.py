"""Connections (D127): where models are asked, what is kept of them, and the work done in turns."""

from __future__ import annotations

import json
import os
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from test_service import Commands, leave, make, place, put  # noqa: F401
from test_tagger import completion, requests_for
from ttrpg_extract import cli, connections, panel, paths, service, store, tagger
from ttrpg_extract.connections import Connection, ConnectionsError, Turns, made_from

KEY = "sk-vorl-0123456789abcdef"
HOSTED = {"name": "Tarrow API", "kind": "openai", "url": "https://api.tarrow.example/v1", "key": KEY, "models": {"big": [3, 15]}}
OWN = {"name": "My Ollama", "kind": "openai", "url": "http://192.0.2.20:11434/v1", "models": {"vorl:8b": [0, 0]}}


# -- what is kept -----------------------------------------------------------


def test_a_model_is_named_by_its_connection_and_a_bare_name_is_anthropics():
    assert connections.split("claude-opus-5-5") == ("anthropic", "claude-opus-5-5")
    assert connections.split("my-ollama::qwen3:8b") == ("my-ollama", "qwen3:8b")
    assert [connections.join(*connections.split(r)) for r in ("a", "b::c/d:e")] == ["a", "b::c/d:e"]


def test_a_connection_is_stored_for_its_user_alone_and_never_shown_with_its_key():
    c = made_from(HOSTED, {})
    connections.save({c.id: c})
    assert connections.load() == {"tarrow-api": c} and c.key == KEY
    if os.name != "nt":
        assert paths.connections_file().stat().st_mode & 0o077 == 0
    assert KEY not in repr(c) and KEY not in json.dumps(connections.shown(c)) and connections.shown(c)["has_key"]
    assert not list(paths.connections_file().parent.glob("*.part"))


def test_a_key_stays_with_its_address():
    held = {"tarrow-api": made_from(HOSTED, {})}
    same = {**HOSTED, "id": "tarrow-api", "key": ""}
    assert made_from({**same, "url": "https://api.tarrow.example/v2"}, held).key == KEY
    for url in ("https://elsewhere.example/v1", "http://api.tarrow.example/v1", "https://api.tarrow.example:8443/v1"):
        assert made_from({**same, "url": url}, held).key == "", "another place never gets the key that was kept"


@pytest.mark.parametrize("change, why", [
    ({"url": "file:///etc/passwd"}, "whole address"), ({"url": "http://ADDRESS:11434/v1"}, "whole address"), ({"url": "https://me:word@host.example/v1"}, "whole address"),
    ({"url": "http://api.tarrow.example/v1"}, "not sent over http"), ({"name": ""}, "name"), ({"models": {"big": [None, 1]}}, "price"), ({"models": {"big": [-1, 1]}}, "price"),
    ({"models": {"a::b": [0, 0]}}, "'::'"), ({"at_once": 99}, "1 to 32"), ({"kind": "other"}, "no such kind"), ({"id": "gone"}, "no such connection"), ({"key": "two words"}, "key"),
    ({"kind": "claude-code"}, "own sign-in"),
])
def test_what_cannot_be_used_is_refused(change, why):
    with pytest.raises(ConnectionsError, match=why) as refused:
        made_from({**HOSTED, **change}, {})
    assert KEY not in str(refused.value)


def test_two_connections_of_one_name_get_two_ids():
    first = made_from(OWN, {})
    assert made_from(OWN, {first.id: first}).id == "my-ollama-2"
    assert made_from({**OWN, "name": "Anthropic"}, {}).id == "anthropic-2", "the built-in one is not written over by name"


# -- asking -----------------------------------------------------------------


def hosted(answer, **kw):
    calls, waited = [], []

    def http(method, url, body, timeout):
        calls.append(body)
        said = answer(len(calls), body)
        if isinstance(said, Exception):
            raise said
        return said

    return tagger.OpenAICompatTagger("m", ["https://api.tarrow.example/v1"], http=http, patient=True, sleep=waited.append, **kw), calls, waited


def test_a_setting_the_server_will_not_take_is_left_out_from_then_on():
    def answer(n, body):
        if "max_tokens" in body:
            return tagger.LocalHTTPError(400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
        if "temperature" in body:
            return tagger.LocalHTTPError(400, "Unsupported value: 'temperature'")
        if body.get("response_format", {}).get("type") == "json_schema":
            return tagger.LocalHTTPError(400, "Invalid schema for response_format")
        return completion('```json\n{"a": 1}\n```')

    worker, calls, _ = hosted(answer)
    raws = worker.tag(requests_for(3))
    assert [r.payload for r in raws] == [{"a": 1}] * 3 and len(calls) == 4 + 1 + 2, "four refusals, found out once"
    assert "max_completion_tokens" in calls[-1] and calls[-1]["response_format"] == {"type": "json_object"} and "schema" in calls[-1]["messages"][0]["content"]


def test_a_busy_server_is_waited_for_and_a_refused_key_ends_the_run():
    worker, calls, waited = hosted(lambda n, b: tagger.LocalHTTPError(429, "slow down", 7.0) if n == 1 else completion({}))
    assert worker.tag(requests_for(1))[0].error is None and waited == [7.0]
    for status, said in ((401, "key was refused"), (404, "not known there"), (429, "no more for now")):
        worker, calls, _ = hosted(lambda n, b: tagger.LocalHTTPError(status, "no"))
        worker.tag(requests_for(3))
        assert said in next(iter(worker.down.values())) and len(calls) <= 4


def test_the_transport_takes_a_key_to_no_other_address_and_repeats_it_nowhere():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            if self.path == "/moved":
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.end_headers()
                return
            body = f"wrong key {self.headers['Authorization']}".encode()
            self.send_response(401)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        call, at = tagger.urllib_http(KEY), f"http://127.0.0.1:{server.server_address[1]}"
        with pytest.raises(tagger.LocalHTTPError, match="302"):
            call("GET", f"{at}/moved", None, 5)
        assert seen == ["/moved"]
        with pytest.raises(tagger.LocalHTTPError) as refused:
            call("GET", f"{at}/x", None, 5)
        assert KEY not in str(refused.value) and "(key)" in str(refused.value)
        with pytest.raises(ConnectionsError, match="the key was refused"):
            connections.serves(Connection("t", "openai", "T", at, KEY))
    finally:
        server.shutdown()
        server.server_close()


def test_turns_go_on_where_they_ended_and_ask_nothing_twice(tmp_path):
    reqs, asked = requests_for(4), []
    worker, _, _ = hosted(lambda n, b: asked.append(1) or completion({}))
    turns = Turns(worker, tmp_path / "run")
    turns.submit(reqs)
    assert not asked
    turns.work(reqs, -1)
    assert not asked and not turns.progress(reqs).ended, "no time, no request"
    turns.work(reqs[:2], 60)
    with open(turns.file, "a", encoding="utf-8") as fh:
        fh.write('{"request_id": "cut sho\n')  # a service stopped while it wrote
    status = turns.progress(reqs)
    assert (status.processing, status.succeeded, status.ended) == (2, 2, False)
    turns.work(reqs, 60)
    assert turns.progress(reqs).ended and len(asked) == 4
    assert [r.request_id for r in turns.collect("", reqs)] == [r.request_id for r in reqs] and turns.last_usage["input_tokens"] > 0


def test_a_server_that_is_away_costs_no_answer_and_one_that_gives_nothing_of_use_is_left(tmp_path):
    reqs = requests_for(9)
    away, _, _ = hosted(lambda n, b: tagger.EndpointDown("refused"))
    turns = Turns(away, tmp_path / "a")
    turns.submit(reqs)
    assert "refused" in turns.work(reqs, 60) and turns.progress(reqs).processing == 9
    useless, calls, _ = hosted(lambda n, b: completion("no json"))
    turns = Turns(useless, tmp_path / "b")
    turns.submit(reqs)
    turns.work(reqs, 60)
    with pytest.raises(ConnectionsError, match="no answer that can be used"):
        turns.progress(reqs)
    turns.work(reqs, 60)
    assert len(calls) == connections.ENOUGH_FAILED, "the rest is not asked, then or later"


def test_claude_code_is_run_with_no_tools_and_without_the_machines_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(connections, "claude_program", lambda: "claude")
    ran, said = [], [{"structured_output": {"a": 1}, "usage": {"input_tokens": 9, "output_tokens": 3}}, {"result": "You've hit your session limit", "is_error": True, "usage": {}}]

    def run(command, **kw):
        ran.append((command, kw))
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(said[len(ran) - 1]), stderr="")

    worker = connections.ClaudeCodeTagger("claude-haiku-5-5", spec=tagger.TAG_SPEC, run=run)
    raws = worker.tag(requests_for(3))
    assert [r.payload for r in raws] == [{"a": 1}] and "session limit" in worker.down["claude"] and len(ran) == 2
    command, how = ran[0]
    assert command[command.index("--tools") + 1] == "" and "ANTHROPIC_API_KEY" not in how["env"] and how["cwd"] != os.getcwd()
    assert how["input"] not in command, "the page's text is not on the command line"


# -- the service and the page -----------------------------------------------


class Asking(Commands):
    """The command line's part for a model that answers at once: two calls to collect."""

    said = "batch turns-x: in_progress (processing 1)"

    def __call__(self, book, stage, arguments):
        self.words = {**getattr(self, "words", {}), stage: list(arguments)}
        return super().__call__(book, stage, arguments)

    def _outline(self, book):
        store.write_json(self._home(book, "outline") / "batch.json", {"batch_id": "turns-x", "model": "vorl:8b", "connection": "my-ollama"})

    def _home(self, book, stage):
        words = self.words[stage]
        return paths.outline_dir(self.root, book, service.outline.spec().version, words[words.index("--run") + 1])

    def _outline_collect(self, book):
        home = self._home(book, "outline-collect")
        (home / "raw.jsonl").write_text("")
        store.write_json(home / "batch.json", {**store.read_json(home / "batch.json"), "usage": self.usage})
        self.ended = True


def connected(place, **settings):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place, Asking(place / "data"), panel_password="a word", **settings)
    s.connect(OWN)
    return s, c


def test_a_model_of_ones_own_is_asked_with_no_limit_set_and_its_answer_taken_at_once(place):  # noqa: F811
    s, c = connected(place)
    s.choose({"outline_model": "my-ollama::vorl:8b"})
    (book,) = s.once()
    assert book.state == "done" and not any("no outline" in n for n in book.notes)
    assert c.words["outline"][:7] == ["outline", "--book", "aaa", "--model", "vorl:8b", "--connection", "my-ollama"]
    assert s.purse.held() == 0 and all("usd" in r for r in s.purse.rows().values())
    again, _ = make(place, Asking(place / "data"))
    assert again.settings.outline_model == "my-ollama::vorl:8b", "connections and choices outlive a restart"


def test_a_model_with_a_price_is_held_to_the_limit(place):  # noqa: F811
    s, c = connected(place)
    s.connect(HOSTED)
    s.choose({"outline_model": "tarrow-api::big", "limit_usd": 0.0001})
    (book,) = s.once()
    assert "outline" not in [x for _, x in c.calls] and any("limit is left" in n for n in book.notes)
    with pytest.raises(service.ServiceError, match="no price"):
        s.choose({"outline_model": "tarrow-api::small"})


def test_a_connection_in_use_is_not_removed_and_neither_is_its_model(place):  # noqa: F811
    s, _ = connected(place)
    s.choose({"sort_model": "my-ollama::vorl:8b"})
    with pytest.raises(service.ServiceError, match="pick another model"):
        s.disconnect("my-ollama")
    with pytest.raises(service.ServiceError, match="pick another model"):
        s.connect({**OWN, "id": "my-ollama", "models": {}})
    s.choose({"sort_model": ""})
    s.disconnect("my-ollama")
    assert connections.load() == {}


def test_the_key_entered_for_anthropic_goes_before_the_settings_key(place, monkeypatch):  # noqa: F811
    s, _ = make(place, api_key="from-the-file")
    s.connect({"id": "anthropic", "name": "Anthropic", "key": KEY})
    given = []

    class Process:
        def __init__(self, command, **kw):
            given.append((command, kw["env"].get("ANTHROPIC_API_KEY")))

        def wait(self):
            return 0

    monkeypatch.setattr(service.subprocess, "Popen", Process)
    s._command("aaa", "outline", ["outline"])
    s._command("aaa", "ocr", ["ocr"])
    assert [k for _, k in given] == [KEY, None] and all(KEY not in " ".join(c) for c, _ in given)


def test_the_file_of_connections_may_not_lie_where_the_books_are(place, monkeypatch):  # noqa: F811
    monkeypatch.setenv("TTRPG_EXTRACT_CONNECTIONS", str(place / "data" / "connections.json"))
    with pytest.raises(service.ServiceError, match="holds keys"):
        make(place)


def test_a_run_in_turns_can_be_done_again_and_counts_only_what_it_used(place):  # noqa: F811
    s, _ = connected(place, limit_usd=10.0)
    s.connect(HOSTED)
    s.once()
    s.choose({"sort_model": "tarrow-api::big"})
    home = paths.sort_dir(s.root, "aaa", "sort3", "tarrow-api::big")
    store.write_json(home / "batch.json", {"batch_id": "turns-y", "spend_id": "x"})
    (home / "answers.jsonl").write_text('{"usage": {"input_tokens": 1000000, "output_tokens": 0}}\n', encoding="utf-8")
    s.purse.reserve("x", "aaa", "sort", "tarrow-api::big", 9.0)
    s.again("sort", ["aaa"])
    s._set_aside()
    assert s.purse.held() == 3.0 and not home.exists()


def test_no_key_reaches_the_page_or_the_books_folder(place):  # noqa: F811
    s, _ = connected(place)
    s.connect(HOSTED)
    s.once()
    said = json.dumps(panel.state(s))
    assert KEY not in said and '"has_key": true' in said and "tarrow-api::big" in said
    assert not any(KEY.encode() in p.read_bytes() for p in Path(s.root).rglob("*") if p.is_file())
    assert not json.loads(json.dumps(panel.state(make(place)[0])))["connections"], "without a password the page says nothing of them"


def test_the_real_commands_ask_a_server_in_turns(tmp_path, monkeypatch):
    """`outline` and its collection through the command line, against a server on this machine."""
    from synth import BookBuilder, profile_for

    b = BookBuilder("synth")
    b.heading("Tumbling")
    b.text("A vorl may tumble past a tarrow.")
    store.save_extraction(tmp_path, "synth", {"origin": {"filename": "x.pdf"}}, b.build())
    store.save_profile(tmp_path, profile_for(store.load_blocks(tmp_path, "synth")))
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            got.append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"model": "vorl:8b", "choices": [{"finish_reason": "stop", "message": {"content": '{"parts": []}'}}], "usage": {"prompt_tokens": 900, "completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = made_from({**OWN, "url": f"http://127.0.0.1:{server.server_address[1]}/v1", "key": KEY}, {})
        connections.save({c.id: c})
        words = ["--data-dir", str(tmp_path), "outline", "--book", "synth", "--model", "vorl:8b", "--connection", c.id, "--run", f"{c.id}::vorl:8b"]
        assert cli.main([*words, "--yes-spend"]) == 0 and not got
        cli.main([*words, "--collect"])
        assert len(got) == 1 and got[0][0] == f"Bearer {KEY}" and got[0][1]["model"] == "vorl:8b"
        home = paths.outline_dir(tmp_path, "synth", service.outline.spec().version, f"{c.id}::vorl:8b")
        assert store.read_json(home / "batch.json")["usage"] == {"input_tokens": 900, "output_tokens": 5}
        cli.main([*words, "--collect"])
        assert len(got) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_the_unit_keeps_the_keys_in_a_folder_of_the_service_alone():
    unit = (Path(__file__).resolve().parents[1] / "deploy" / "ttrpg-extract.service").read_text(encoding="utf-8")
    assert "StateDirectory=ttrpg-extract" in unit and "StateDirectoryMode=0700" in unit and "TTRPG_EXTRACT_CONNECTIONS=/var/lib/ttrpg-extract/connections.json" in unit


def turning(place, ends, **settings):  # noqa: F811
    """A service with a sort run that is asked in turns; each turn ends as `ends` says."""
    s, c = connected(place, **settings)
    s.once()
    home = paths.sort_dir(s.root, "aaa", "sort3", "my-ollama::vorl:8b")
    home.mkdir(parents=True)
    store.write_json(home / "batch.json", {"batch_id": "turns-y", "model": "vorl:8b", "connection": "my-ollama"})
    ran, real = [], s.run

    def run(book, stage, arguments):
        if stage != "sort-collect":
            return real(book, stage, arguments)
        ran.append(dict(s.now))
        code, line = ends.pop(0) if ends else (service.EXIT_REFUSED, "batch turns-y: in_progress (processing 4)")
        if line == "cut":
            s.cutting = True
        if code == service.EXIT_OK:
            (home / "raw.jsonl").write_text("")
        s.turn_until = min(s.turn_until, 1.0) if line.startswith("batch") else s.turn_until  # the slice is used up
        batch, _, waits = line.partition("; it waits: ")
        leave(s._log(book, stage), code, line, progress=batch.partition(": ")[2] if line.startswith("batch") else "", waits=waits)
        return code

    s.run = run
    s.control.wake.clear()
    return s, ran


def test_a_long_run_takes_one_turn_a_round_and_the_next_round_begins_at_once(place):  # noqa: F811
    s, ran = turning(place, [(2, "batch turns-y: in_progress (processing 9)"), (2, "batch turns-y: in_progress (processing 4)"), (0, "done")])
    for rounds in (1, 2):
        s.once()
        assert len(ran) == rounds and s.control.wake.is_set() and s.now == {}, "one turn, then the books' own steps, then the next round"
        s.control.wake.clear()
    s.once()
    assert len(ran) == 3 and not s.control.wake.is_set() and all(r["stage"] == "sort-collect" and r["turns"] for r in ran)
    s.once()
    assert len(ran) == 3, "it is answered"


@pytest.mark.parametrize("code, line, said", [(1, "Traceback: broken", "broke down"), (2, "batch turns-y: in_progress (processing 9); it waits: the server is off", "the server is off"), (-15, "cut", "")])
def test_a_turn_that_broke_down_waits_or_was_stopped_is_not_begun_again_at_once(place, code, line, said):  # noqa: F811
    s, ran = turning(place, [(code, line)])
    (book,) = s.once()
    assert len(ran) == 1 and not s.control.wake.is_set() and said in " ".join(book.notes)
    assert s.now == {} and not s.cutting


def test_a_pause_lets_no_further_turn_begin(place):  # noqa: F811
    s, ran = turning(place, [])
    s.control.ask("pause", None, set())
    s.control.wake.clear()
    s.once()
    assert not ran and not s.control.wake.is_set()


def test_a_turn_cut_short_has_the_cost_of_its_answers_on_record(tmp_path):
    reqs = requests_for(5)

    def answer(n, body):
        if n == 4:
            raise KeyboardInterrupt
        return completion({})

    worker, _, _ = hosted(answer)
    turns = Turns(worker, tmp_path / "run")
    turns.submit(reqs)
    seen = []
    worker.tag = lambda left, keep, stop, ask=worker.tag: ask(left[:3], lambda raw: (keep(raw), seen.append(connections.used(turns.file.parent))), stop)
    turns.work(reqs, 60)
    each = seen[0]["input_tokens"]
    assert [x["input_tokens"] for x in seen] == [each, 2 * each, 3 * each], "written with every answer and not at the end"
    assert connections.used(turns.file.parent)["input_tokens"] == 3 * each


def test_the_batch_api_is_asked_as_before_and_a_second_account_with_its_own_key(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    (req,) = requests_for(1)
    how = {"home": tmp_path, "spec": tagger.TAG_SPEC, "max_tokens": tagger.DEFAULT_MAX_TOKENS}
    for connection in ("", "anthropic"):
        assert connections.worker(connection, "claude-opus-5-5", **how).params(req) == tagger.AnthropicBatchTagger("claude-opus-5-5").params(req)
    c = made_from({"name": "Second", "kind": "anthropic", "key": KEY}, {})
    connections.save({c.id: c})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-first-accounts")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "a-sign-in-of-the-machine")
    sent = str(dict(connections.worker("second", "claude-opus-5-5", **how)._client.auth_headers))
    assert KEY in sent and "first" not in sent and "sign-in" not in sent, "under whichever header the SDK uses"


def test_a_key_names_the_connection_it_most_likely_belongs_to_by_how_it_begins():
    from ttrpg_extract import connections as c

    assert c.preset_of_key("sk-ant-api03-x")["kind"] == "anthropic"
    assert c.preset_of_key(" sk-or-v1-x")["name"] == "OpenRouter"
    assert c.preset_of_key("AIzaSyx")["name"] == "Google Gemini"
    assert c.preset_of_key("sk-proj-x")["name"] == "OpenAI" and c.preset_of_key("gsk_x")["name"] == "Groq"
    assert c.preset_of_key("ollama") is None
    assert all(any(p["name"] == n for p in c.PRESETS) for _, n in c.KEY_SHAPES), "every shape names a preset"
    assert set(c.OPTIONS) == set(c.KINDS) and all({"way", "efforts", "plan", "says"} <= set(o) for o in c.OPTIONS.values())
