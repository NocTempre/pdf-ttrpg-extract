"""The tag stage: page requests in, raw model responses out.

These taggers share one protocol:

- `ReplayTagger` returns stored responses. It is what lets every later stage
  run offline and be re-run without a second model call.
- `AnthropicBatchTagger` sends requests through the Message Batches API. Its
  steps (`submit`, `status`, `collect`) are separately callable, so a batch
  submitted by one process can be collected by another.
- `OpenAICompatTagger` sends requests to OpenAI-compatible servers you run
  (llama.cpp, Ollama, vLLM) over plain HTTP, spread across several machines.

Nothing here decides whether a claim is right. A response is stored exactly as
it arrived; a response that did not arrive whole becomes an `error`, never a
guess. `verify.py` does the rest.

This is the only module that imports a model SDK, and it does so lazily, so
the package imports and tests run without it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from . import paths
from .models import PageRequest, RawTagResult
from .prompt import PROMPT_VERSION, SYSTEM_PROMPT, TOOL_NAME, render, tool_definition

REPLAY_MODEL = "replay"
"""`RawTagResult.model` for a request the replay store has no response for."""

MAX_BATCH_REQUESTS = 100_000
DEFAULT_MAX_TOKENS = 16_000
_CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_ERROR_DETAIL_MAX = 200

ToolChoiceMode = Literal["forced", "auto"]

# Models that answer a forced tool_choice ({"type": "tool"} or "any") with a
# 400, in batches too. For these the call is requested by the system prompt
# and tool_choice is "auto". This list goes stale as models are released; an
# explicit `tool_choice=` argument always wins over it.
REJECTS_FORCED_TOOL = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-mythos-5-2",
    "claude-mythos-5-1",
)


@runtime_checkable
class Tagger(Protocol):
    """Anything that turns page requests into raw tag results, one result per
    request and in request order."""

    def tag(self, requests: Iterable[PageRequest]) -> tuple[RawTagResult, ...]: ...


# --------------------------------------------------------------------------
# Cost exposure, before anything is sent
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptSpec:
    """One kind of request: what the model is told, the one tool it must
    call, how a page is rendered, and the version stored responses carry."""

    system: str
    tool_name: str
    tool_definition: Callable[[], dict]
    render: Callable[[PageRequest], str]
    version: str
    image_root: Path | None = None
    """The data directory a request's page image (`PageRequest.image`) is read
    under, at send time. None: a request that carries an image is refused."""


TAG_SPEC = PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)
"""The tag request of `prompt.py`: the default everywhere a spec is taken."""


IMAGE_LONG_EDGE = 1568
"""Pixels: the API scales an image whose long edge is longer down to this
before counting it (Anthropic's vision guide, as recalled; not measured here)."""

IMAGE_PIXELS_PER_TOKEN = 750
"""The API's stated approximation of an image's input tokens: width times
height in pixels, over this (Anthropic's vision guide, as recalled; not
measured here)."""


def image_tokens(width: int, height: int) -> int:
    """About how many input tokens one image costs at the API, by
    `IMAGE_PIXELS_PER_TOKEN` after scaling to `IMAGE_LONG_EDGE`. A local
    server's vision encoder counts its own way."""
    scale = min(1.0, IMAGE_LONG_EDGE / max(width, height, 1))
    return math.ceil(round(width * scale) * round(height * scale) / IMAGE_PIXELS_PER_TOKEN)


def estimate(requests: Iterable[PageRequest], spec: PromptSpec = TAG_SPEC) -> dict[str, int]:
    """Size of what `requests` would send, in characters. No network.

    `fixed_chars_per_request` is the system prompt plus the tool definition,
    which every request repeats. Output size is not estimated: it is bounded
    per request by the tagger's `max_tokens`. Characters are not tokens; for a
    token count, ask the API's token counter with the chosen model.

    A request that carries a page image adds to it `images`, `image_bytes`
    (as stored; base64 sends a third more), and `image_tokens`, the API's
    approximation (`image_tokens`). Nothing is read from disk: the sizes are
    the ones the request names. The keys are there only when an image is.
    """
    requests = tuple(requests)
    user = [len(_text_of(spec.render(r))) for r in requests]
    fixed = len(spec.system) + len(json.dumps(spec.tool_definition(), sort_keys=True))
    out = {
        "requests": len(user),
        "user_chars": sum(user),
        "largest_user_chars": max(user, default=0),
        "fixed_chars_per_request": fixed,
        "total_chars": sum(user) + fixed * len(user),
    }
    images = [r.image for r in requests if r.image is not None]
    if images:
        out["images"] = len(images)
        out["image_bytes"] = sum(i.size for i in images)
        out["image_tokens"] = sum(image_tokens(i.width, i.height) for i in images)
    return out


def _text_of(rendered: str | list) -> str:
    """The text of a rendered user message: the string, or the text blocks of a list of content blocks."""
    if isinstance(rendered, str):
        return rendered
    return "".join(b.get("text", "") for b in rendered if isinstance(b, dict) and b.get("type") == "text")


# --------------------------------------------------------------------------
# Page images: carried by reference, read when sent
# --------------------------------------------------------------------------


class ImageError(ValueError):
    """A request's page image cannot be sent: no folder to read it from, or
    the file is not there or is not the bytes the request names."""


def page_image(request: PageRequest, spec: PromptSpec) -> tuple[str, bytes] | None:
    """(media type, bytes) of the request's page image, or None when it has none.

    The image is read under the book's folder in `spec.image_root` and must be
    the bytes the request names, by size and sha256: a page image written
    again after the request was made (another scale, the masks drawn again)
    is not what was asked about, and is refused. So is a path that leaves the
    book's folder."""
    ref = request.image
    if ref is None:
        return None
    if spec.image_root is None:
        raise ImageError(f"request {request.request_id} carries a page image and no data directory was given to read it from; nothing was sent")
    home = paths.book_dir(Path(spec.image_root), request.book).resolve()
    path = (home / ref.path).resolve()
    if not path.is_relative_to(home):
        raise ImageError(f"request {request.request_id} names a page image outside its book's folder; nothing was sent")
    try:
        data = path.read_bytes()
    except OSError:
        raise ImageError(f"the page image of request {request.request_id} ({ref.path}) is not there; make the source again and the requests again") from None
    if len(data) != ref.size or hashlib.sha256(data).hexdigest() != ref.sha256:
        raise ImageError(
            f"the page image of request {request.request_id} ({ref.path}) changed after the request was made; make the requests again"
        )
    return ref.media_type, data


def check_images(requests: Iterable[PageRequest], spec: PromptSpec) -> None:
    """Raise `ImageError` for the first request whose image cannot be sent."""
    for request in requests:
        page_image(request, spec)


def with_image(request: PageRequest, spec: PromptSpec, rendered: str | list) -> str | list:
    """The user content in Anthropic's form: unchanged with no image, else the
    image first and the text after it."""
    found = page_image(request, spec)
    if found is None:
        return rendered
    media, data = found
    image = {"type": "image", "source": {"type": "base64", "media_type": media, "data": base64.b64encode(data).decode("ascii")}}
    rest = [{"type": "text", "text": rendered}] if isinstance(rendered, str) else list(rendered)
    return [image, *rest]


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


def _missing(request_id: str, model: str, error: str, version: str = PROMPT_VERSION) -> RawTagResult:
    return RawTagResult(request_id=request_id, prompt_version=version, model=model, payload=None, error=error)


class ReplayTagger:
    """Returns stored responses instead of calling a model.

    `raw_results` is an iterable of `RawTagResult` or the path of a JSONL
    file of them. Stored results are returned unchanged, whatever prompt
    version they carry. When a request id is stored more than once the later
    record wins, except that an error never replaces a stored response, so a
    file that had its failed pages re-run and appended replays correctly.
    """

    def __init__(self, raw_results: Iterable[RawTagResult] | str | os.PathLike[str]) -> None:
        if isinstance(raw_results, (str, os.PathLike)):
            raw_results = _read_jsonl(Path(raw_results))
        self._by_id: dict[str, RawTagResult] = {}
        for raw in raw_results:
            held = self._by_id.get(raw.request_id)
            if held is None or held.error is not None or raw.error is None:
                self._by_id[raw.request_id] = raw

    def tag(self, requests: Iterable[PageRequest]) -> tuple[RawTagResult, ...]:
        return tuple(
            self._by_id.get(r.request_id) or _missing(r.request_id, REPLAY_MODEL, "no stored result") for r in requests
        )


def _read_jsonl(path: Path) -> list[RawTagResult]:
    with path.open(encoding="utf-8") as handle:
        return [RawTagResult.model_validate_json(line) for line in handle if line.strip()]


# --------------------------------------------------------------------------
# Message Batches
# --------------------------------------------------------------------------


class BatchNotEnded(RuntimeError):
    """`collect` was called on a batch that is still processing."""


class KeyRefusedError(RuntimeError):
    """The API did not accept the credential (HTTP 401 or 403). The message
    holds the status and nothing of the key or of the response body."""


def _call(what: str, call: Callable[[], Any]) -> Any:
    """Run one API call. A refused credential becomes a `KeyRefusedError` that
    says what was not done; every other error is raised as it came."""
    try:
        return call()
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            raise KeyRefusedError(
                f"the API did not accept the key (HTTP {status}); {what}. Put a key the API accepts in the key file"
            ) from None
        raise


@dataclass(frozen=True)
class BatchStatus:
    """A batch's progress. `str()` of it begins with the processing status
    and holds the word "ended" only once the batch has ended."""

    batch_id: str
    processing_status: str
    processing: int = 0
    succeeded: int = 0
    errored: int = 0
    canceled: int = 0
    expired: int = 0

    @property
    def ended(self) -> bool:
        return self.processing_status == "ended"

    def __str__(self) -> str:
        return (
            f"{self.processing_status} (processing {self.processing}, succeeded {self.succeeded}, "
            f"errored {self.errored}, canceled {self.canceled}, expired {self.expired})"
        )


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK object or a plain mapping."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _short(text: Any) -> str:
    return " ".join(str(text).split())[:_ERROR_DETAIL_MAX]


_USAGE = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
"""Token counts the API reports per message; `collect` sums them over a batch (`last_usage`)."""

_CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")


def client_credentials() -> dict[str, str]:
    """Keyword arguments for the SDK client. Empty when the environment
    names a credential, or when there is no key file: the SDK then resolves
    credentials itself. Otherwise the key from the key file (`paths.key_file`).
    The key goes to the client and nowhere else."""
    if any(os.environ.get(name) for name in _CREDENTIAL_ENV):
        return {}
    key = paths.read_api_key()
    return {"api_key": key} if key else {}


class AnthropicBatchTagger:
    """Tags pages through the Message Batches API, one request per page.

    `model` is required and has no default: the choice of model is a spend
    decision that belongs to the caller. A batch costs money, so show the
    caller `estimate(requests)` and get a go-ahead before `submit`.

    The tool call is forced with `tool_choice` where the model allows it. On
    the models in `REJECTS_FORCED_TOOL` forcing is a 400, so there the request
    uses `tool_choice` "auto" and relies on the system prompt, which asks for
    exactly one call either way. Pass `tool_choice="forced"` or `"auto"` to
    override the lookup. `strict` asks the API to hold the tool input to the
    schema. `effort` is sent only when given; some models reject it.

    Each step is separately callable and can be repeated:

        batch_id = tagger.submit(requests)      # one network call
        tagger.status(batch_id)                 # poll at leisure
        raws = tagger.collect(batch_id, requests)

    `tag` composes the three and blocks until the batch ends.
    """

    def __init__(
        self,
        model: str,
        *,
        client: Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        tool_choice: ToolChoiceMode | None = None,
        strict: bool = True,
        effort: str | None = None,
        poll_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        spec: PromptSpec = TAG_SPEC,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model is required: name the model id to tag with")
        if tool_choice not in (None, "forced", "auto"):
            raise ValueError(f"tool_choice must be 'forced', 'auto', or None, not {tool_choice!r}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.model = model
        self.spec = spec
        self.max_tokens = max_tokens
        self.tool_choice: ToolChoiceMode = tool_choice or (
            "auto" if any(name in model for name in REJECTS_FORCED_TOOL) else "forced"
        )
        self.strict = strict
        self.effort = effort
        self.poll_seconds = poll_seconds
        self.last_batch_id: str | None = None
        self.last_usage: dict[str, int] = {}
        self._client = client
        self._sleep = sleep
        self._order: dict[str, tuple[str, ...]] = {}

    # -- client ---------------------------------------------------------

    def _batches(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    "AnthropicBatchTagger needs the anthropic package: pip install 'ttrpg-extract[tag]'"
                ) from exc
            self._client = anthropic.Anthropic(**client_credentials())
        return self._client.messages.batches

    # -- request shape --------------------------------------------------

    def params(self, request: PageRequest) -> dict:
        """The Messages API parameters for one page.

        Tools and system render before messages and are the same bytes for
        every request, so the one cache breakpoint on the system block covers
        both. Only the user message differs per page.
        """
        tool = self.spec.tool_definition()
        if self.strict:
            tool["strict"] = True
        choice: dict[str, Any] = (
            {"type": "tool", "name": self.spec.tool_name} if self.tool_choice == "forced" else {"type": "auto"}
        )
        choice["disable_parallel_tool_use"] = True
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": self.spec.system, "cache_control": {"type": "ephemeral"}}],
            "tools": [tool],
            "tool_choice": choice,
            "messages": [{"role": "user", "content": with_image(request, self.spec, self.spec.render(request))}],
        }
        if self.effort is not None:
            params["output_config"] = {"effort": self.effort}
        return params

    # -- steps ----------------------------------------------------------

    def submit(self, requests: Iterable[PageRequest]) -> str:
        """Create one batch and return its id.

        Request ids become batch `custom_id`s. The API validates request
        parameters only after the whole batch has ended, so what can be
        checked here is checked here, before any call: an id the API would
        refuse, a duplicate id, or an empty or oversized batch raises
        `ValueError`, and a page image that cannot be read as named raises
        `ImageError`. Ids are never repaired.
        """
        requests = tuple(requests)
        if not requests:
            raise ValueError("no requests to submit")
        if len(requests) > MAX_BATCH_REQUESTS:
            raise ValueError(f"{len(requests)} requests exceed the batch limit of {MAX_BATCH_REQUESTS}")
        ids = tuple(r.request_id for r in requests)
        bad = [i for i in ids if not _CUSTOM_ID.fullmatch(i)]
        if bad:
            raise ValueError(f"request id {bad[0]!r} is not a valid batch custom_id (letters, digits, '_', '-'; 1-64)")
        if len(set(ids)) != len(ids):
            raise ValueError("request ids are not unique")
        # Plain dicts in the shape of the SDK's Request and
        # MessageCreateParamsNonStreaming TypedDicts.
        body = [{"custom_id": r.request_id, "params": self.params(r)} for r in requests]
        batch = _call("nothing was submitted", lambda: self._batches().create(requests=body))
        batch_id = _get(batch, "id")
        self._order[batch_id] = ids
        self.last_batch_id = batch_id
        return batch_id

    def status(self, batch_id: str) -> BatchStatus:
        batch = _call("the batch was not read", lambda: self._batches().retrieve(batch_id))
        counts = _get(batch, "request_counts")
        return BatchStatus(
            batch_id=_get(batch, "id", batch_id),
            processing_status=str(_get(batch, "processing_status")),
            **{name: int(_get(counts, name, 0) or 0) for name in ("processing", "succeeded", "errored", "canceled", "expired")},
        )

    def cancel(self, batch_id: str) -> None:
        """Ask the API to stop a batch. What it answered before that is billed and can still be collected."""
        _call("the batch was not cancelled", lambda: self._batches().cancel(batch_id))

    def collect(self, batch_id: str, requests: Iterable[PageRequest] | None = None) -> tuple[RawTagResult, ...]:
        """The ended batch's results as `RawTagResult`s. Repeatable.

        Order never follows the order the API yields results in. It is the
        order of `requests` when given, else the order this instance
        submitted the batch in, else ascending request id (page order within
        one book). When the order is known, a request the batch returned
        nothing for gets an `error` row, and results for ids outside it are
        left out.

        `last_usage` is set to the token counts the API reported, summed
        over the batch's messages.

        Rows are stamped with the version of this tagger's spec. The batch does
        not record the version it was submitted under, so the caller must
        collect with the code that submitted (the store keys the batch id by
        prompt version for this reason).
        """
        state = self.status(batch_id)
        if not state.ended:
            raise BatchNotEnded(f"batch {batch_id} is {state.processing_status}; collect it once it has ended")
        found: dict[str, RawTagResult] = {}
        used: dict[str, int] = {}
        for entry in _call("nothing was collected", lambda: list(self._batches().results(batch_id))):
            request_id = str(_get(entry, "custom_id"))
            found.setdefault(request_id, self._raw(request_id, _get(entry, "result")))
            usage = _get(_get(_get(entry, "result"), "message"), "usage")
            for name in _USAGE if usage is not None else ():
                used[name] = used.get(name, 0) + int(_get(usage, name, 0) or 0)
        self.last_usage = used
        if requests is not None:
            order: tuple[str, ...] | None = tuple(r.request_id for r in requests)
        else:
            order = self._order.get(batch_id)
        if order is None:
            return tuple(found[i] for i in sorted(found))
        return tuple(
            found.get(i) or _missing(i, self.model, "missing from batch results", self.spec.version) for i in order
        )

    def tag(self, requests: Iterable[PageRequest]) -> tuple[RawTagResult, ...]:
        requests = tuple(requests)
        if not requests:
            return ()
        batch_id = self.submit(requests)
        while not self.status(batch_id).ended:
            self._sleep(self.poll_seconds)
        return self.collect(batch_id, requests)

    # -- one result -----------------------------------------------------

    def _raw(self, request_id: str, result: Any) -> RawTagResult:
        kind = _get(result, "type")
        if kind == "succeeded":
            message = _get(result, "message")
            model = _get(message, "model") or self.model
            payload, error = self._tool_input(message)
            return RawTagResult(
                request_id=request_id, prompt_version=self.spec.version, model=model, payload=payload, error=error
            )
        if kind == "errored":
            # The SDK nests the error object inside an error response; read
            # either depth.
            outer = _get(result, "error")
            inner = _get(outer, "error") or outer
            detail = _get(inner, "message")
            error = _short(f"errored: {_get(inner, 'type') or 'unknown'}" + (f": {detail}" if detail else ""))
        elif kind in ("canceled", "expired"):
            error = kind
        else:
            error = _short(f"unknown result type: {kind}")
        return _missing(request_id, self.model, error, self.spec.version)

    def _tool_input(self, message: Any) -> tuple[dict | None, str | None]:
        """The tool input of a finished message, or why there is none.

        A message that stopped for any reason other than the tool call
        (output limit, refusal, plain text) has no trustworthy input, even
        when a tool_use block is present: a cut-off input can parse as a
        smaller valid one.
        """
        stop = _get(message, "stop_reason")
        if stop != "tool_use":
            detail = _get(_get(message, "stop_details"), "category") if stop == "refusal" else None
            return None, _short(f"stop_reason: {stop}" + (f" ({detail})" if detail else ""))
        calls = [b for b in (_get(message, "content") or ()) if _get(b, "type") == "tool_use"]
        if not calls:
            return None, "no tool call"
        if len(calls) > 1:
            return None, f"multiple tool calls: {len(calls)}"
        name = _get(calls[0], "name")
        if name != self.spec.tool_name:
            return None, _short(f"unexpected tool: {name}")
        value = _get(calls[0], "input")
        if not isinstance(value, dict):
            return None, f"malformed tool input: {type(value).__name__}"
        try:
            # A JSON round trip detaches the payload from the SDK object and
            # proves it can be stored; it does not reshape it.
            return json.loads(json.dumps(value)), None
        except (TypeError, ValueError):
            return None, "malformed tool input: not JSON"


# --------------------------------------------------------------------------
# Local endpoints: OpenAI-compatible chat completions on machines you run
# --------------------------------------------------------------------------

LOCAL_MAX_TOKENS = 8_000
"""Output cap of one local request. Smaller than the batch default: a small
model that has lost the thread tends to run to its cap, and local tokens are
paid for in time."""

MAX_CHARS_PER_TOKEN = 8.0
"""The first truncation gate, absolute. English runs near four characters a
token under common tokenizers; a server that reports fewer prompt tokens
than the characters sent divided by this has cut the prompt, which would
show up as a quiet gap rather than a dropped id. It catches only a large cut:
a prompt cut by a third still passes. `RATIO_SLACK` catches less."""

RATIO_SLACK = 1.3
"""The second truncation gate, relative to the run. Every request repeats the
same system text and schema, so characters per prompt token varies little
from page to page under one tokenizer. Once `RATIO_WARMUP` pages have
answered, a page whose ratio exceeds the run's median by this factor is an
error row. A cut of under about a quarter of the prompt still passes."""

RATIO_WARMUP = 5

FORMS = ("strict", "loose", "object", "none")
"""Ways to ask for an answer in the tool's form, the surest first: held to the schema, shown it, held to JSON, asked in words."""

WAITS = (2.0, 8.0, 30.0)
"""Seconds before each further try when a server is busy and names no time itself."""

JSON_SUFFIX = "+json"
"""Appended to the spec's version on locally tagged rows: the request and the
schema are the spec's, the system text is the spec's plus `_json_instruction`."""


class LocalHTTPError(RuntimeError):
    """The server answered with an HTTP error status."""

    def __init__(self, status: int, detail: str, wait: float | None = None) -> None:
        super().__init__(f"http {status}: {detail}")
        self.status = status
        self.detail = detail
        self.wait = wait  # seconds the server asked for before the next try


class EndpointDown(RuntimeError):
    """The server could not be reached at all (refused, reset, unreachable)."""


class RequestTimedOut(RuntimeError):
    """The server took the request and did not answer in time. The page is an
    error row and the endpoint stays in use: a slow page is not a dead server."""


HttpCall = Callable[[str, str, "dict | None", float], dict]
"""(method, url, json body or None, timeout seconds) -> parsed JSON response.
Raises `LocalHTTPError` on an error status, `RequestTimedOut` when the
server does not answer in time, and `EndpointDown` when it cannot be reached."""


def urllib_http(api_key: str | None = None, headers: dict[str, str] | None = None) -> HttpCall:
    """The default transport: stdlib only, so no SDK is needed to tag locally.
    A redirect is not followed, since it would take the key and the page's
    text to another address; and no error repeats the key."""
    import urllib.error
    import urllib.request

    extra, keys = dict(headers or {}), [k for k in (api_key, *(headers or {}).values()) if k and len(k) > 11]

    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: Any, **kwargs: Any) -> None:
            return None

    opener = urllib.request.build_opener(Stay)

    def call(method: str, url: str, body: dict | None, timeout: float) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", **extra}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:
                detail = ""
            for key in keys:
                detail = detail.replace(key, "(key)")
            after = exc.headers.get("Retry-After", "") if exc.headers else ""
            raise LocalHTTPError(exc.code, _short(detail), float(after) if after.isdigit() else None) from None
        except TimeoutError:
            raise RequestTimedOut(f"no answer in {timeout:g}s") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise RequestTimedOut(f"no answer in {timeout:g}s") from None
            raise EndpointDown(_short(f"{url}: {exc.reason}")) from None
        except (ConnectionError, OSError) as exc:
            raise EndpointDown(_short(f"{url}: {exc}")) from None

    return call


def _json_instruction(spec: PromptSpec) -> str:
    tool = spec.tool_definition()
    return (
        "\n\nThis server has no tool calls. Answer with only the JSON object that would be the input of the "
        f"`{spec.tool_name}` tool, and nothing else. The tool: {tool.get('description', '')}"
    )


class OpenAICompatTagger:
    """Tags pages on one or more OpenAI-compatible servers you run (llama.cpp's
    `llama-server`, Ollama, vLLM), one request a page, in parallel.

    Every endpoint must serve the same `model` name: one run is one model, so
    its answers can be measured as one. Endpoints share one work queue, so a
    fast machine takes more pages than a slow one. An endpoint that cannot be
    reached is dropped for the rest of the run and its page goes back on the
    queue; when none is left, the pages not yet answered become error rows.

    The tool's input schema is sent as `response_format` json_schema, which
    these servers enforce by constrained decoding. Nothing is repaired: a
    response cut at the cap, unparseable, not an object, without token counts,
    or with fewer prompt tokens than the truncation gate allows is an error
    row, and a rerun asks for it again.

    `patient` is for a connection of the service (D127), which may be a hosted
    API. Then a refused key or an unknown model stops the endpoint, a full
    quota is waited for and then stops it, and a server that will not take
    one of the request's settings is asked again without it.
    """

    def __init__(
        self,
        model: str,
        endpoints: Iterable[str],
        *,
        spec: PromptSpec = TAG_SPEC,
        max_tokens: int = LOCAL_MAX_TOKENS,
        workers_per_endpoint: int = 1,
        timeout: float = 900.0,
        http: HttpCall | None = None,
        api_key: str | None = None,
        patient: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model is required: name the model the servers serve")
        self.endpoints = tuple(e.strip().rstrip("/") for e in endpoints if e.strip())
        if not self.endpoints:
            raise ValueError("name at least one endpoint, e.g. http://nas:8080/v1")
        if len(set(self.endpoints)) != len(self.endpoints):
            raise ValueError("an endpoint is named twice")
        if max_tokens < 1 or workers_per_endpoint < 1:
            raise ValueError("max_tokens and workers_per_endpoint must be at least 1")
        self.model = model
        self.spec = spec
        self.version = spec.version + JSON_SUFFIX
        self.max_tokens = max_tokens
        self.workers_per_endpoint = workers_per_endpoint
        self.timeout = timeout
        self._http = http or urllib_http(api_key)
        self.patient, self._sleep = patient, sleep
        self._form, self._unfit = FORMS[0], frozenset()  # how the answer's form is asked for, and the settings the server will not take
        self.last_usage: dict[str, int] = {}
        self.answered_by: dict[str, int] = {}
        self.down: dict[str, str] = {}

    # -- request shape --------------------------------------------------

    def system_text(self) -> str:
        text = self.spec.system + _json_instruction(self.spec)
        if self._form in ("object", "none"):
            text += "\nThe object's schema: " + json.dumps(self.spec.tool_definition()["input_schema"])
        return text

    def user_content(self, request: PageRequest) -> str | list:
        """The user message: the rendered text, or, for a request with a page
        image, the image as a data URI and then the text."""
        rendered = self.spec.render(request)
        found = page_image(request, self.spec)
        if found is None:
            return rendered
        media, data = found
        url = f"data:{media};base64," + base64.b64encode(data).decode("ascii")
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": _text_of(rendered)}]

    def params(self, request: PageRequest, content: str | list | None = None) -> dict:
        """The request body. `content`, the user message made once
        (`user_content`), is reused on every try so a page image is read once."""
        schema = self.spec.tool_definition()["input_schema"]
        form: dict = {"type": "json_object"}
        if self._form in ("strict", "loose"):
            form = {"type": "json_schema", "json_schema": {"name": self.spec.tool_name, "strict": self._form == "strict", "schema": schema}}
        return {
            "model": self.model,
            "max_completion_tokens" if "max_tokens" in self._unfit else "max_tokens": self.max_tokens,
            **({} if "temperature" in self._unfit else {"temperature": 0}),
            "messages": [
                {"role": "system", "content": self.system_text()},
                {"role": "user", "content": self.user_content(request) if content is None else content},
            ],
            **({} if self._form == "none" else {"response_format": form}),
        }

    def _without(self, detail: str, sent: tuple[str, frozenset[str]]) -> bool:
        """Leave out what the server says it will not take. False when its answer names nothing that can be."""
        if (self._form, self._unfit) != sent:
            return True  # another request found it out meanwhile
        said = detail.lower()
        name = next((n for n in ("max_tokens", "temperature") if n in said and n not in self._unfit), None)
        if name:
            self._unfit = self._unfit | {name}
        elif any(w in said for w in ("response_format", "schema", "strict", "grammar", "json_object")) and self._form != FORMS[-1]:
            self._form = FORMS[FORMS.index(self._form) + 1]
        else:
            return False
        return True

    def _post(self, endpoint: str, request: PageRequest) -> tuple[dict, dict]:
        """(the request sent, the server's answer)."""
        waits = list(WAITS)
        content = self.user_content(request)
        while True:
            sent = self._form, self._unfit
            body = self.params(request, content)
            try:
                return body, self._http("POST", f"{endpoint}/chat/completions", body, self.timeout)
            except LocalHTTPError as exc:
                if not self.patient:
                    raise
                if exc.status in (401, 402, 403, 404):
                    raise EndpointDown({401: "the key was refused", 403: "the key was refused", 402: "the account has no credit left"}.get(exc.status, "the address or the model is not known there") + f" ({exc})") from None
                if exc.status == 429 or exc.status >= 500:
                    if waits:
                        wait = waits.pop(0)
                        self._sleep(min(exc.wait if exc.wait is not None else wait, 60.0))
                        continue
                    if exc.status in (429, 503, 529):
                        raise EndpointDown(f"the server takes no more for now ({exc})") from None
                elif exc.status in (400, 422) and self._without(exc.detail, sent):
                    continue
                raise

    # -- before sending -------------------------------------------------

    def probe(self) -> dict[str, str | None]:
        """Ask each endpoint which models it serves. Endpoint -> None when it
        serves `model`, else why it is unusable. No book text is sent."""
        out: dict[str, str | None] = {}
        for endpoint in self.endpoints:
            try:
                listing = self._http("GET", f"{endpoint}/models", None, min(self.timeout, 30.0))
            except (LocalHTTPError, EndpointDown) as exc:
                out[endpoint] = _short(str(exc))
                continue
            ids = [str(_get(m, "id")) for m in (_get(listing, "data") or ())]
            out[endpoint] = None if self.model in ids else _short(f"serves {ids or 'nothing'}, not {self.model}")
        return out

    # -- sending --------------------------------------------------------

    def tag(
        self,
        requests: Iterable[PageRequest],
        on_result: Callable[[RawTagResult], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> tuple[RawTagResult, ...]:
        """One result per request, in request order. `on_result` is called
        once per result as it arrives (from worker threads, one at a time), so
        a long run can be stored as it goes. Once `stop` says so no further
        request is sent, and those not sent have no result."""
        import threading
        from collections import deque

        requests = tuple(requests)
        if not requests:
            return ()
        ids = [r.request_id for r in requests]
        if len(set(ids)) != len(ids):
            raise ValueError("request ids are not unique")
        check_images(requests, self.spec)  # before any page is sent: a worker thread would lose the error
        queue = deque(requests)
        found: dict[str, RawTagResult] = {}
        lock = threading.Lock()
        used: dict[str, int] = {}
        ratios: list[float] = []
        self.answered_by, self.down, self.last_usage = {}, {}, used  # filled as the answers come, before `on_result` is called

        def keep(raw: RawTagResult, endpoint: str | None, usage: dict[str, int], ratio: float | None = None) -> None:
            with lock:
                if raw.error is None and ratio is not None:
                    if len(ratios) >= RATIO_WARMUP:
                        median = sorted(ratios)[len(ratios) // 2]
                        if ratio > median * RATIO_SLACK:
                            raw = raw.model_copy(update={
                                "payload": None,
                                "error": f"prompt likely truncated: {ratio:.2f} characters a prompt token "
                                f"against the run's {median:.2f}; raise the server's context size",
                            })
                    if raw.error is None:
                        ratios.append(ratio)
                found[raw.request_id] = raw
                for name, n in usage.items():
                    used[name] = used.get(name, 0) + n
                if endpoint is not None:
                    self.answered_by[endpoint] = self.answered_by.get(endpoint, 0) + 1
                if on_result is not None:
                    on_result(raw)

        def work(endpoint: str) -> None:
            while True:
                with lock:
                    if endpoint in self.down or not queue or (stop is not None and stop()):
                        return
                    request = queue.popleft()
                try:
                    raw, usage, ratio = self._one(endpoint, request)
                except EndpointDown as exc:
                    with lock:
                        queue.appendleft(request)
                        self.down.setdefault(endpoint, _short(str(exc)))
                    return
                keep(raw, endpoint, usage, ratio)

        threads = [
            threading.Thread(target=work, args=(e,), daemon=True)
            for e in self.endpoints
            for _ in range(self.workers_per_endpoint)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for request in list(queue) if len(self.down) == len(self.endpoints) else ():  # every endpoint went down
            keep(_missing(request.request_id, self.model, "no endpoint reachable", self.version), None, {})
        return tuple(found[i] for i in ids if i in found)

    def _one(self, endpoint: str, request: PageRequest) -> tuple[RawTagResult, dict[str, int], float | None]:
        """One page on one endpoint: the row, its token counts, and its
        characters per prompt token (None when the row is an error, or when
        the request carried a page image).

        The truncation gates count characters of text only. A server counts
        a picture's tokens in its prompt tokens by its own encoder, so for a
        request with a picture the absolute gate is weaker (it is passed by
        any count above the text's share) and the relative one is not
        applied: its ratio would lower the run's median and make pages
        without a picture look cut. A page image that changed after the run
        was checked is an error row, and the queue goes on."""
        try:
            body, response = self._post(endpoint, request)
        except (LocalHTTPError, RequestTimedOut, ImageError) as exc:
            return _missing(request.request_id, self.model, _short(str(exc)), self.version), {}, None
        # Text only: an image is not text, and the truncation gates cannot see a cut image.
        sent_chars = sum(len(_text_of(m["content"])) for m in body["messages"])
        raw, counts = self._raw(request.request_id, response, sent_chars)
        ratio = sent_chars / counts["input_tokens"] if raw.error is None and request.image is None else None
        return raw, counts, ratio

    def _raw(self, request_id: str, response: Any, sent_chars: int) -> tuple[RawTagResult, dict[str, int]]:
        model = str(_get(response, "model") or self.model)
        usage = _get(response, "usage")
        counts: dict[str, int] = {}
        if usage is not None:
            counts = {
                "input_tokens": int(_get(usage, "prompt_tokens", 0) or 0),
                "output_tokens": int(_get(usage, "completion_tokens", 0) or 0),
            }

        def fail(error: str) -> tuple[RawTagResult, dict[str, int]]:
            raw = RawTagResult(
                request_id=request_id, prompt_version=self.version, model=model, payload=None, error=_short(error)
            )
            return raw, counts

        choices = _get(response, "choices") or ()
        if len(choices) != 1:
            return fail(f"expected one choice, got {len(choices)}")
        finish = _get(choices[0], "finish_reason")
        if finish != "stop":
            return fail(f"finish_reason: {finish}")
        if not counts.get("input_tokens"):
            return fail("no prompt token count reported; truncation cannot be ruled out")
        if counts["input_tokens"] * MAX_CHARS_PER_TOKEN < sent_chars:
            return fail(
                f"prompt truncated: {counts['input_tokens']} prompt tokens for {sent_chars} characters sent; "
                "raise the server's context size"
            )
        content = _get(_get(choices[0], "message"), "content")
        if not isinstance(content, str):
            return fail("no message content")
        if self._form in ("object", "none"):  # nothing held the server to bare JSON, and many set it in a code fence
            content = re.sub(r"\A\s*```(?:json)?\s*\n(.*)\n\s*```\s*\Z", r"\1", content, flags=re.S)
        try:
            payload = json.loads(content)
        except ValueError:
            return fail("content is not JSON")
        if not isinstance(payload, dict):
            return fail(f"content is JSON but not an object: {type(payload).__name__}")
        raw = RawTagResult(request_id=request_id, prompt_version=self.version, model=model, payload=payload, error=None)
        return raw, counts
