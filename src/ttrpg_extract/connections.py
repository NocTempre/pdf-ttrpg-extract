"""Where models are asked: the owner's API accounts, servers, and plan (D127).

A connection is one place that answers: Anthropic's batch API, any server that
speaks the OpenAI chat format (a hosted API, or Ollama, llama.cpp, LM Studio
or vLLM on a machine of one's own), or the Claude Code program on this
machine, which answers on the plan its owner signed it in with. A feature is
given a model by a reference, `connection::model`; a model's name alone means
the Anthropic batch API, as before there were connections.

Keys are held in one file that only the service's user can read, outside the
data directory, because that is often shared on a network. A key is never
shown again, and it goes only to the address it was entered for: changing the
address to another machine drops it. The sign-in of a Claude plan is not among
them: it stays with Claude Code, and nothing here asks for it or reads it.

Anthropic answers a batch later. The others answer one request at a time, so
their work is done in turns (`Turns`): each turn asks for as long as it may,
stores every answer as it comes, and the next goes on where it ended.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from . import paths, store, tagger
from .models import PageRequest, RawTagResult

ANTHROPIC = "anthropic"
"""The connection a model's bare name means. It is always there."""

KINDS = {
    "anthropic": "Anthropic API (batch)",
    "openai": "OpenAI-compatible server",
    "claude-code": "Claude Code on this machine",
}

PRESETS = (
    {"name": "Anthropic, another account", "kind": "anthropic", "url": "", "own": False},
    {"name": "OpenAI", "kind": "openai", "url": "https://api.openai.com/v1", "own": False},
    {"name": "OpenRouter", "kind": "openai", "url": "https://openrouter.ai/api/v1", "own": False},
    {"name": "Google Gemini", "kind": "openai", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "own": False},
    {"name": "Groq", "kind": "openai", "url": "https://api.groq.com/openai/v1", "own": False},
    {"name": "xAI", "kind": "openai", "url": "https://api.x.ai/v1", "own": False},
    {"name": "Ollama", "kind": "openai", "url": "http://ADDRESS:11434/v1", "own": True},
    {"name": "llama.cpp", "kind": "openai", "url": "http://ADDRESS:8080/v1", "own": True},
    {"name": "LM Studio", "kind": "openai", "url": "http://ADDRESS:1234/v1", "own": True},
    {"name": "vLLM", "kind": "openai", "url": "http://ADDRESS:8000/v1", "own": True},
    {"name": "Claude plan", "kind": "claude-code", "url": "", "own": True},
    {"name": "Another OpenAI-compatible API", "kind": "openai", "url": "https://", "own": False},
)
"""What the page offers to start from. `own`: an answer costs nothing beyond the machine or the plan."""

KEY_SHAPES = (("sk-ant-", "Anthropic, another account"), ("sk-or-", "OpenRouter"), ("AIza", "Google Gemini"), ("gsk_", "Groq"), ("xai-", "xAI"), ("sk-", "OpenAI"))
"""How a key begins -> the preset it is most likely for, the first that fits.
Only the page reads it, to offer that preset when a key is pasted; the key
itself is never sent anywhere to be recognised. "sk-" alone is taken last,
since several providers use it."""

OPTIONS = {
    "anthropic": {"way": "batch", "efforts": ("low", "medium", "high", "xhigh", "max"), "plan": False,
                  "says": "Sent as batches, at half price, and answered within a day, mostly within the hour."},
    "openai": {"way": "turns", "efforts": (), "plan": False,
               "says": "Asked one request at a time and stored as each answer comes."},
    "claude-code": {"way": "turns", "efforts": (), "plan": True,
                    "says": "Runs the claude program with the plan it is signed in to, and uses up that plan's limits."},
}
"""What a kind of connection offers a task, read by the page in place of
assuming Anthropic: how requests go (`batch` or `turns`), the efforts a
model there can be asked at (none: the model's own), and whether answers use
up a plan rather than cost by the token. The service does not yet send an
effort: every run is at the model's own default."""


def preset_of_key(key: str) -> dict | None:
    """The preset a key most likely belongs to, by how it begins, or None."""
    name = next((n for start, n in KEY_SHAPES if key.strip().startswith(start)), None)
    return next((p for p in PRESETS if p["name"] == name), None)

PLAN_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")

_ID = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?")
_HOME = (".local", ".lan", ".home", ".home.arpa", ".internal")


class ConnectionsError(ValueError):
    """What was asked cannot be stored or used. Holds no key."""


@dataclass(frozen=True)
class Connection:
    id: str
    kind: str
    name: str
    url: str = ""
    key: str = field(default="", repr=False)
    models: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # model -> dollars a million tokens, in and out; 0 and 0: nothing
    at_once: int = 1  # requests under way at one time


def split(reference: str) -> tuple[str, str]:
    """`connection::model` -> (connection, model). A bare name is Anthropic's."""
    here, mark, model = reference.partition("::")
    return (here, model) if mark else (ANTHROPIC, reference)


def join(connection: str, model: str) -> str:
    return model if connection == ANTHROPIC else f"{connection}::{model}"


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------


def load(path: Path | None = None) -> dict[str, Connection]:
    path = path or paths.connections_file()
    if not path.exists():
        return {}
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        return {
            i: Connection(i, c["kind"], c["name"], c.get("url", ""), c.get("key", ""), {m: (float(p[0]), float(p[1])) for m, p in c.get("models", {}).items()}, int(c.get("at_once", 1)))
            for i, c in kept.items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        raise ConnectionsError(f"the file of connections cannot be read: {type(error).__name__}") from None


def save(found: Mapping[str, Connection], path: Path | None = None) -> None:
    """Written beside and moved into place, so that no one else can read it at any moment."""
    path = path or paths.connections_file()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    body = {c.id: {"kind": c.kind, "name": c.name, "url": c.url, "key": c.key, "models": {m: list(p) for m, p in c.models.items()}, "at_once": c.at_once} for c in found.values()}
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(body, fh, indent=1)
    os.replace(part, path)


def _own_network(host: str) -> bool:
    try:
        at = ipaddress.ip_address(host)
        return at.is_private or at.is_loopback
    except ValueError:
        return "." not in host or host.lower().endswith(_HOME)


def _place(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    return parts.scheme, (parts.hostname or "").lower(), parts.port


def made_from(asked: Mapping[str, object], before: Mapping[str, Connection]) -> Connection:
    """A connection as the page describes it. A key that is not given stays
    what it was, unless the address is now another machine's."""
    text = lambda name: str(asked.get(name) or "").strip()  # noqa: E731
    ident, kind, name, url = text("id"), text("kind"), text("name"), text("url").rstrip("/")
    if ident:
        old = before.get(ident)
        if old is None and ident != ANTHROPIC:
            raise ConnectionsError("there is no such connection")
        kind = old.kind if old else "anthropic"
    else:
        old, plain = None, re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:28].strip("-") or "connection"
        taken, n = {*before, ANTHROPIC}, 2
        ident = plain
        while ident in taken:
            ident, n = f"{plain}-{n}", n + 1
    if kind not in KINDS or not _ID.fullmatch(ident):
        raise ConnectionsError("no such kind of connection")
    if not name or len(name) > 60:
        raise ConnectionsError("give the connection a name of at most 60 characters")
    key = text("key")
    if any(ord(c) < 33 or ord(c) > 126 for c in key) or len(key) > 500:
        raise ConnectionsError("the key holds a space or a sign no key has")
    if kind == "openai":
        try:
            scheme, host, _ = _place(url)
        except ValueError:
            raise ConnectionsError("the address cannot be read") from None
        if scheme not in ("http", "https") or not host or host == "address" or "@" in url:
            raise ConnectionsError("write the whole address, such as http://192.0.2.20:11434/v1")
        if old and not key and _place(old.url) == _place(url):
            key = old.key
        if key and scheme == "http" and not _own_network(host):
            raise ConnectionsError("a key is not sent over http to a machine outside the home network; use https")
    else:
        url = ""
        key = key or (old.key if old else "")
    if kind == "claude-code" and key:
        raise ConnectionsError("Claude Code holds its own sign-in; no key or token is kept here")
    given = asked.get("models") or {}
    if not isinstance(given, Mapping) or len(given) > 60:
        raise ConnectionsError("the list of models cannot be read")
    models = {}
    for model, price in given.items():
        if not str(model).strip() or len(str(model)) > 200 or "::" in str(model):
            raise ConnectionsError("a model's name is empty, too long, or holds '::'")
        if not isinstance(price, Sequence) or len(price) != 2 or any(isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 10_000 for p in price):
            raise ConnectionsError(f"give {model} a price in and out, in dollars a million tokens; 0 and 0 where an answer costs nothing")
        models[str(model).strip()] = (float(price[0]), float(price[1]))
    at_once = asked.get("at_once") or 1
    if isinstance(at_once, bool) or not isinstance(at_once, int) or not 1 <= at_once <= 32:
        raise ConnectionsError("requests at one time: a number from 1 to 32")
    return Connection(ident, kind, name, url, key, models, at_once)


# --------------------------------------------------------------------------
# Asking
# --------------------------------------------------------------------------


def claude_program() -> str | None:
    """The Claude Code program, where its installer puts it for this user."""
    at_home = Path.home() / ".local" / "bin" / "claude"
    return shutil.which("claude") or (str(at_home) if at_home.exists() else None)


def serves(c: Connection, http: tagger.HttpCall | None = None) -> list[str]:
    """The models a connection says it has. It sends no book text and costs nothing."""
    if c.kind == "claude-code":
        program = claude_program()
        if program is None:
            raise ConnectionsError("Claude Code is not installed for the user the service runs as")
        try:
            subprocess.run([program, "--version"], capture_output=True, timeout=30, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise ConnectionsError(f"Claude Code does not start: {type(error).__name__}") from None
        return list(PLAN_MODELS)
    if c.kind == "anthropic":
        key = c.key or os.environ.get("ANTHROPIC_API_KEY") or paths.read_api_key()
        if not key:
            raise ConnectionsError("no key is given")
        call = http or tagger.urllib_http(headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        url = "https://api.anthropic.com/v1/models?limit=100"
    else:
        key, url = c.key, f"{c.url}/models"
        call = http or tagger.urllib_http(c.key or None)
    try:
        listing = call("GET", url, None, 20.0)
    except (tagger.LocalHTTPError, tagger.EndpointDown, tagger.RequestTimedOut, ValueError) as error:
        said = str(error)
        if getattr(error, "status", None) in (401, 403):
            said = "the key was refused" if key else "it wants a key"
        raise ConnectionsError(said.replace(key, "…") if key else said) from None
    rows = listing.get("data") if isinstance(listing, dict) else None
    return sorted({str(m["id"]) for m in rows if isinstance(m, dict) and m.get("id")}) if isinstance(rows, list) else []


NO_IMAGES = (
    "Claude Code is given each request as text, and this step's requests carry the page's picture; "
    "nothing was asked. Pick a model on the Anthropic API or on a server that reads pictures"
)


class ClaudeCodeTagger:
    """Asks the Claude Code program, one run a request, with no tools, no
    files and none of its owner's settings. It answers on whatever sign-in it
    holds; an API key in the environment is taken out, since it would go first.
    A request that carries a page image is not asked (`NO_IMAGES`)."""

    takes_images = False
    """Read by a command before it writes a run: a run of requests with pictures is refused there."""

    def __init__(self, model: str, *, spec: tagger.PromptSpec, at_once: int = 1, timeout: float = 900.0, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> None:
        self.model, self.spec, self.at_once, self.timeout, self._run = model, spec, at_once, timeout, run
        self.version = spec.version + tagger.JSON_SUFFIX
        self.down: dict[str, str] = {}
        self.last_usage: dict[str, int] = {}

    def _ask(self, request: PageRequest) -> tuple[RawTagResult | None, dict[str, int]]:
        """The answer to one request; None when the program cannot go on now."""
        program = claude_program()
        if program is None:
            self.down["claude"] = "Claude Code is not installed for the user the service runs as"
            return None, {}
        tool = self.spec.tool_definition()
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        fail = lambda why: RawTagResult(request_id=request.request_id, prompt_version=self.version, model=self.model, payload=None, error=tagger._short(why))  # noqa: E731
        with tempfile.TemporaryDirectory() as empty:
            system = Path(empty) / "system.txt"
            system.write_text(self.spec.system + tagger._json_instruction(self.spec), encoding="utf-8")
            command = [program, "-p", "--model", self.model, "--system-prompt-file", str(system), "--tools", "", "--setting-sources", "", "--strict-mcp-config",
                       "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(tool["input_schema"])]
            try:
                done = self._run(command, input=self.spec.render(request), capture_output=True, text=True, encoding="utf-8", timeout=self.timeout, env=env, cwd=empty)
            except subprocess.TimeoutExpired:
                return fail(f"no answer in {self.timeout:g}s"), {}
            except OSError as error:
                self.down["claude"] = f"Claude Code does not start: {type(error).__name__}"
                return None, {}
        try:
            said = json.loads(done.stdout)
        except ValueError:
            said = None
        if not isinstance(said, dict):
            self.down["claude"] = tagger._short((done.stdout or done.stderr or f"exit {done.returncode}").strip())
            return None, {}
        used = said.get("usage") or {}
        usage = {n: int(used.get(n) or 0) for n in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        answer = said.get("structured_output")
        if done.returncode == 0 and not said.get("is_error") and isinstance(answer, dict):
            return RawTagResult(request_id=request.request_id, prompt_version=self.version, model=self.model, payload=answer, error=None), usage
        if not usage["output_tokens"]:  # no model answered: not signed in, or the plan's limit is reached
            self.down["claude"] = tagger._short(str(said.get("result") or said.get("subtype") or f"exit {done.returncode}"))
            return None, {}
        return fail(f"no answer in the form asked for: {said.get('subtype')}"), usage

    def tag(self, requests: Iterable[PageRequest], on_result: Callable[[RawTagResult], None] | None = None, stop: Callable[[], bool] | None = None) -> tuple[RawTagResult, ...]:
        from concurrent.futures import ThreadPoolExecutor

        left, out, total = list(requests), [], {}
        self.down, self.last_usage = {}, total
        if any(r.image is not None for r in left):
            # The program is given the request as text on its input; how it would take a picture there is not tried, so none is dropped silently.
            self.down["claude"] = NO_IMAGES
            return ()
        with ThreadPoolExecutor(self.at_once) as pool:
            while left and not self.down and not (stop and stop()):
                now, left = left[: self.at_once], left[self.at_once :]
                for raw, usage in pool.map(self._ask, now):
                    for name, n in usage.items():
                        total[name] = total.get(name, 0) + n
                    if raw is not None:
                        out.append(raw)
                        if on_result:
                            on_result(raw)
        return tuple(out)


ENOUGH_FAILED = 5
"""When this many answers came and none can be used, the rest is not asked."""


class Turns:
    """Gives a model that answers at once the steps of a batch (`submit`,
    `status`, `collect`), so that a command treats both alike. `submit` asks
    nothing. Each `work` asks for as long as it may and stores the answers in
    `answers.jsonl` beside the batch's record. A request that got any answer
    is not asked again; one that got none, because the server was away or the
    plan's limit was reached, is."""

    def __init__(self, worker, home: Path) -> None:
        self.worker, self.file = worker, home / "answers.jsonl"
        self.spec, self.model = worker.spec, worker.model
        self.last_usage: dict[str, int] = {}

    def _held(self) -> dict[str, RawTagResult]:
        found = {}
        for line in self.file.read_text(encoding="utf-8").splitlines() if self.file.exists() else ():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the line a stopped service was writing
            if "usage" not in row:
                raw = RawTagResult.model_validate(row)
                found[raw.request_id] = raw
        return found

    def submit(self, requests: Iterable[PageRequest]) -> str:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.unlink(missing_ok=True)
        return f"turns-{store.jsonl_digest(tuple(requests))[:12]}"

    def _useless(self, found: Mapping[str, RawTagResult], asked: int) -> bool:
        return bool(found) and len(found) >= min(ENOUGH_FAILED, asked) and all(r.error for r in found.values())

    def work(self, requests: Iterable[PageRequest], seconds: float) -> str:
        """Ask what is left for about `seconds`. Returns why no more can be asked now, or ''."""
        requests, found = tuple(requests), self._held()
        left, until, failed = [r for r in requests if r.request_id not in found], time.monotonic() + seconds, dict(found)
        if not left or self._useless(found, len(requests)):
            return ""
        with open(self.file, "a", encoding="utf-8", newline="\n") as fh:
            counted: dict[str, int] = {}

            def count() -> None:
                """What was used since the last line, so that a turn cut short has its cost on record."""
                new = {n: v - counted.get(n, 0) for n, v in self.worker.last_usage.items() if v > counted.get(n, 0)}
                if new:
                    counted.update(self.worker.last_usage)
                    fh.write(json.dumps({"usage": new}) + "\n")

            def keep(raw: RawTagResult) -> None:
                if raw.error and raw.error.startswith("no endpoint reachable"):
                    return
                failed[raw.request_id] = raw
                count()
                fh.write(raw.model_dump_json() + "\n")
                fh.flush()

            self.worker.tag(left, keep, lambda: time.monotonic() > until or self._useless(failed, len(requests)))
            count()
        return "; ".join(dict.fromkeys(self.worker.down.values()))

    def progress(self, requests: Iterable[PageRequest]) -> tagger.BatchStatus:
        requests, found = tuple(requests), self._held()
        mine = [found[r.request_id] for r in requests if r.request_id in found]
        if self._useless(found, len(requests)):
            why = next(r.error for r in mine if r.error)
            raise ConnectionsError(f"{self.model} gave no answer that can be used ({why}); nothing was stored. Do the step again when this is mended, or pick another model")
        bad = sum(1 for r in mine if r.error)
        return tagger.BatchStatus("turns", "ended" if len(mine) == len(requests) else "in_progress", len(requests) - len(mine), len(mine) - bad, bad)

    def collect(self, batch_id: str, requests: Iterable[PageRequest]) -> tuple[RawTagResult, ...]:
        found, self.last_usage = self._held(), used(self.file.parent)
        return tuple(found[r.request_id] for r in requests)


def used(home: Path) -> dict[str, int]:
    """The tokens a run in turns has used so far."""
    out: dict[str, int] = {}
    for line in (home / "answers.jsonl").read_text(encoding="utf-8").splitlines() if (home / "answers.jsonl").exists() else ():
        if line.startswith('{"usage"'):
            for name, n in json.loads(line)["usage"].items():
                out[name] = out.get(name, 0) + n
    return out


def worker(connection: str, model: str, *, home: Path, spec: tagger.PromptSpec, max_tokens: int, effort: str | None = None):
    """What asks `model`: a batch for Anthropic, turns for the others."""
    if connection in ("", ANTHROPIC):
        return tagger.AnthropicBatchTagger(model, effort=effort, spec=spec, max_tokens=max_tokens)
    c = load().get(connection)
    if c is None:
        raise ConnectionsError(f"there is no connection {connection!r} any more; add it, or pick another model and do the step again")
    if c.kind == "anthropic":
        try:
            import anthropic
        except ImportError:
            raise ConnectionsError("the anthropic package is not installed: pip install 'ttrpg-extract[tag]'") from None
        if not c.key:
            raise ConnectionsError(f"the connection {c.name!r} has no key")
        return tagger.AnthropicBatchTagger(model, effort=effort, spec=spec, max_tokens=max_tokens, client=anthropic.Anthropic(api_key=c.key))
    if c.kind == "claude-code":
        return Turns(ClaudeCodeTagger(model, spec=spec, at_once=c.at_once), home)
    return Turns(tagger.OpenAICompatTagger(model, [c.url], spec=spec, max_tokens=max_tokens, workers_per_endpoint=c.at_once, api_key=c.key or None, patient=True), home)


def shown(c: Connection) -> dict:
    """A connection as the page may see it: whether it has a key, and not the key."""
    return {"id": c.id, "kind": c.kind, "kind_name": KINDS[c.kind], "name": c.name, "url": c.url, "has_key": bool(c.key), "at_once": c.at_once,
            "models": [{"model": m, "in": i, "out": o} for m, (i, o) in c.models.items()]}
