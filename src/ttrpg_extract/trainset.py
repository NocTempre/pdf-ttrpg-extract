"""Training examples for fine-tuning a tagger, made from stored responses.

One example per page whose stored response verified with no claim dropped:
the system text and page exactly as `tag-local` sends them, and the stored
tool input as the answer. A page whose response failed, or lost any claim to
verification, is left out and counted by reason, never repaired into an
example. Pages named in `exclude` (a canon, kept for evaluation) are left out
and counted.

The examples hold book text: the caller writes them under the data directory.
A model trained on them holds book text too.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from . import verify
from .models import PageRequest, RawTagResult
from .tagger import TAG_SPEC, PromptSpec, _json_instruction


@dataclass(frozen=True)
class TrainSet:
    examples: tuple[dict, ...]
    left_out: dict[str, int] = field(default_factory=dict)
    empty: int = 0  # examples whose answer claims nothing: the page holds no mechanic

    def summary(self) -> str:
        out = ", ".join(f"{n} {why}" for why, n in sorted(self.left_out.items())) or "none"
        return (
            f"examples  {len(self.examples)}, of them {self.empty} claiming nothing\n"
            f"left out  {out}"
        )


def schema_order(value: object, schema: dict) -> object:
    """`value` with every object's keys in the order its schema lists them,
    keys the schema does not name after them. Stored payloads are written with
    sorted keys (`store.dumps`); a server that decodes under the schema emits
    properties in schema order, so the answer a model is trained on must be in
    that order too. Nothing is added, removed, or changed."""
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        named = [k for k in props if k in value]
        rest = [k for k in value if k not in props]
        return {k: schema_order(value[k], props.get(k) or {}) for k in (*named, *rest)}
    if isinstance(value, list):
        items = schema.get("items") or {}
        return [schema_order(v, items) for v in value]
    return value


def system_text(spec: PromptSpec = TAG_SPEC) -> str:
    """The system text a trained model will be sent by `tag-local`."""
    return spec.system + _json_instruction(spec)


def build(
    requests: Sequence[PageRequest],
    raws: Iterable[RawTagResult],
    *,
    exclude: Iterable[int] = (),
    spec: PromptSpec = TAG_SPEC,
) -> TrainSet:
    """Examples in request order, in the chat shape fine-tuning tools read:
    {"messages": [system, user, assistant], "request_id": ..., "page": ...}."""
    by_id = {raw.request_id: raw for raw in raws}  # a later record wins, as in verify_all
    skip = set(exclude)
    system = system_text(spec)
    schema = spec.tool_definition()["input_schema"]
    examples: list[dict] = []
    left_out: Counter[str] = Counter()
    empty = 0
    for request in requests:
        if request.page in skip:
            left_out["held out for evaluation"] += 1
            continue
        raw = by_id.get(request.request_id)
        if raw is None:
            left_out["no stored response"] += 1
            continue
        if raw.error is not None or raw.payload is None:
            left_out["error response"] += 1
            continue
        page, drops, seen = verify.verify_page(request, raw)
        if page is None:
            left_out["unparseable response"] += 1
            continue
        if drops:
            left_out["a claim was dropped by verification"] += 1
            continue
        if seen == 0:
            empty += 1
        examples.append(
            {
                "request_id": request.request_id,
                "page": request.page,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": spec.render(request)},
                    {"role": "assistant", "content": json.dumps(schema_order(raw.payload, schema), ensure_ascii=False)},
                ],
            }
        )
    return TrainSet(tuple(examples), dict(left_out), empty)
