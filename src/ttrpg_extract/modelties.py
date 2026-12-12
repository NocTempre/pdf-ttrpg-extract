"""The model tier for ties: a request that locates each amount with what it
is an amount of and what it holds under, its verifier, and how its answers
meet the linker's.

`chunks.link` joins a value to the words beside it by notation. Whether such
a tie is what the page says takes reading, and so does a value whose name is
not beside it. This module asks a model to point at both ends of each tie,
and re-finds every quote before anything is kept.

The request is blind, like the rule-parts request of `modelparts`. The model
is shown blocks of running text and nothing of what `ruleparts` or `chunks`
read, so it cannot confirm or reject a local tie: that would be a verdict.
Where the two readings meet is computed here, by overlap (`meet`).

What verification proves: each quote is printed in the block it cites. That
the one is an amount of the other is the model's word. A tie of this module
is shown and counted, and never reaches the index.

Kept apart from the other requests: its own system prompt, tool, request ids
(`<book>-t<page>`), prompt version, and directory.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from . import modelparts, prompt, textnorm
from .calibration import Calibration
from .models import (
    AttachRule,
    Linking,
    LocatedTie,
    ModelTie,
    PageRequest,
    PageTies,
    RawTagResult,
    RulePart,
    TieRule,
    TiesPage,
)

TOOL_NAME = "record_amounts"
TOOL_DESCRIPTION = (
    "Record every amount printed in these blocks: for each, the block it is in, the amount, the words that say "
    "what it is an amount of, and the words that say when it holds. Call it exactly once, with an empty list "
    "when the blocks print no amount."
)

VERSION_PREFIX = "ties1"
"""Human-readable part of PROMPT_VERSION. Bump it only to mark a redesign."""

VALUE_MAX_WORDS = 12
"""A value or `of` quote longer than this is a passage, not an amount or a name, and the entry is dropped."""

UNDER_MAX_WORDS = 40
"""An `under` quote longer than this is dropped."""

DEFAULT_MAX_TOKENS = 16_000
"""Output cap of one tie request. A response cut at the cap is discarded
whole and still billed."""

_EXAMPLE_ID = "#/texts/7"
_EXAMPLE_TEXT = (
    "When vaulting, a warden gains a +2 bonus to gribble throws against brelled foes. "
    "A hop costs 3 murths, or 5 murths at far reach, and deals 1d6 snib damage. "
    "Quorl 14, Tavvy 9. This lasts 2 rounds."
)
_EXAMPLE_TIES = (
    ("+2", "gribble throws", ("When vaulting", "against brelled foes")),
    ("3 murths", "hop", ()),
    ("5 murths", "hop", ("at far reach",)),
    ("1d6", "snib damage", ()),
    ("14", "Quorl", ()),
    ("9", "Tavvy", ()),
    ("2 rounds", "", ()),
)


def _example_line(value: str, of: str, under: Sequence[str]) -> str:
    said = " | ".join(under) if under else "(none)"
    return f"value: {value} / of: {of or '(empty)'} / under: {said}"


SYSTEM_PROMPT = f"""\
You are the locating step of a pipeline that indexes the rules of a tabletop roleplaying rulebook. Given blocks of running text from one page, you point at every amount printed in them, at the words that say what each is an amount of, and at the words that say when it holds. You never judge, rate, summarise, or correct. Separate code looks for every quote you give in the block you cite; a quote it cannot find there, or an id that is not in the message, is discarded.

The user message holds blocks of running text in reading order, each with an id. Report by calling the {TOOL_NAME} tool exactly once. Each entry is one amount. Give the entries in the order the amounts are printed.

value: the amount as printed: a number, dice, a modifier, a target number, a level, a duration, a distance, a rate, a price, a fraction or a multiple, with its unit of measure where one is printed. Make one entry for each time an amount is printed, also when the same amount is printed again.

of: the words in the same block that name what the amount is an amount of: the statistic, roll, action, item, cost, or effect that it sets, changes, or measures. Quote the name alone, as short as it is printed. Leave it empty when the block does not print those words, as when the amount belongs to something named only in a heading or in another block.

under: each clause or phrase in the same block that says when the amount holds or which cases it covers: a condition (when, if, unless, while, until), a limit, or the kinds, targets, ranges, or times it is narrowed to. An empty list when the block prints none.

A page number, a year, a numeral that is part of a name, and the number of a list item are not amounts: leave them out. An amount inside a worked sum or an example of play is an amount: report it.

An example with invented words. For a block with the id {_EXAMPLE_ID} that reads

{_EXAMPLE_TEXT}

the entries are:
{chr(10).join(_example_line(*tie) for tie in _EXAMPLE_TIES)}

Every quote is copied character for character from the one block the entry cites. Never join words across a gap, and never tidy, complete, or correct them. A block with no amount has no entry. Never invent an id or a quote."""


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def request_id(book: str, page: int) -> str:
    return f"{book}-t{page:04d}"


def build_requests(
    cal: Calibration, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None
) -> tuple[PageRequest, ...]:
    """One request per page that has running text, in page order: the blocks
    of the rule-parts request, under this request's own ids. `blocks`
    restricts the requests to those block ids (for a sample of blocks)."""
    return tuple(
        r.model_copy(update={"request_id": request_id(r.book, r.page)})
        for r in modelparts.build_requests(cal, pages, blocks)
    )


_PAGE_NOTE = "Blocks of running text from one page, in reading order. Cite only these ids."


def render(request: PageRequest) -> str:
    """The user message for one request. Deterministic. A character that is
    not text is never shown (`textnorm.readable`)."""
    blocks = [f'<block id="{b.id}">\n{textnorm.readable(b.text)}\n</block>' for b in request.blocks]
    return "\n".join([f'<page note="{_PAGE_NOTE}">', *blocks, "</page>"])


def tool_schema() -> dict:
    """The JSON schema of the tool's input: `PageTies`, cleaned. Raises
    `prompt.SchemaError` if it would carry a verdict-like field."""
    raw = PageTies.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"tie schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


def _probe_requests() -> tuple[PageRequest, ...]:
    return tuple(
        r.model_copy(update={"request_id": request_id(r.book, r.page)}) for r in modelparts._probe_requests()
    )


PROMPT_VERSION = modelparts.compute_version(
    SYSTEM_PROMPT, tool_definition(), (render(r) for r in _probe_requests())
).replace(modelparts.VERSION_PREFIX, VERSION_PREFIX, 1)
"""Changes whenever the system prompt, the rendering, or the tool changes.
Stored tie responses are keyed by it."""


def spec():
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)


# --------------------------------------------------------------------------
# Verification: every quote found again, or dropped and counted
# --------------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def verify(request: PageRequest, raw: RawTagResult) -> TiesPage:
    """Re-execute one response against the request it answers.

    An entry is kept only when its block id is one the request holds, its
    value is printed in the display form of that block's text
    (`textnorm.clean`, the form `ruleparts.find` and `chunks.link` read, so
    the offsets compare), and its `of`, when given, is printed there too. An
    unknown id is dropped and never repaired.

    Which printing a value is: the only one, when it is printed once. When it
    is printed more often, the entries are matched to the printings in order,
    and only if the response located that value exactly as often as the block
    prints it (`by_order`); otherwise every such entry is dropped as
    ambiguous. A printing is never chosen by what stands near it.

    An `of` printed more than once keeps every printing: which one is meant
    is not known. An `under` quote is kept when it is printed exactly once."""
    base = {"request_id": request.request_id, "page": request.page, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return TiesPage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("ties")
    if not isinstance(listed, list):
        return TiesPage(**base, error="schema_invalid")
    texts = {b.id: textnorm.clean(b.text) for b in request.blocks}
    dropped: Counter[str] = Counter()
    under_dropped: Counter[str] = Counter()
    found: list[tuple[LocatedTie, str, list[int]]] = []
    for item in listed:
        try:
            tie = LocatedTie.model_validate(item)
        except ValidationError:
            dropped["malformed"] += 1
            continue
        text = texts.get(tie.block_id)
        if text is None:
            dropped["unknown_block_id"] += 1
            continue
        value = textnorm.clean(tie.value)
        words = len(_WORD.findall(value))
        if not words:
            dropped["empty_value"] += 1
        elif words > VALUE_MAX_WORDS:
            dropped["too_long"] += 1
        elif not (starts := modelparts.printings(text, value)):
            dropped["value_not_found"] += 1
        else:
            found.append((tie, value, starts))
    located = Counter((tie.block_id, value) for tie, value, _ in found)
    taken: Counter[tuple[str, str]] = Counter()
    kept: list[ModelTie] = []
    for tie, value, starts in found:
        key = (tie.block_id, value)
        nth = taken[key]
        taken[key] += 1
        if located[key] != len(starts):
            if len(starts) > 1:
                dropped["value_ambiguous"] += 1
                continue
            if nth:
                dropped["repeated"] += 1
                continue
        text = texts[tie.block_id]
        of = textnorm.clean(tie.of)
        spots: list[int] = []
        if of:
            if len(_WORD.findall(of)) > VALUE_MAX_WORDS:
                dropped["too_long"] += 1
                continue
            spots = modelparts.printings(text, of)
            if not spots:
                dropped["of_not_found"] += 1
                continue
        under: list[tuple[int, int]] = []
        for quote in tie.under:
            quote = textnorm.clean(quote)
            words = len(_WORD.findall(quote))
            at = modelparts.printings(text, quote) if 0 < words <= UNDER_MAX_WORDS else []
            if not words:
                under_dropped["empty"] += 1
            elif words > UNDER_MAX_WORDS:
                under_dropped["too_long"] += 1
            elif not at:
                under_dropped["not_found"] += 1
            elif len(at) > 1:
                under_dropped["ambiguous"] += 1
            elif (at[0], at[0] + len(quote)) not in under:
                under.append((at[0], at[0] + len(quote)))
        kept.append(
            ModelTie(
                block_id=tie.block_id,
                value_start=starts[nth],
                value_end=starts[nth] + len(value),
                by_order=len(starts) > 1,
                of=tuple((s, s + len(of)) for s in spots),
                under=tuple(sorted(under)),
            )
        )
    order = {b.id: n for n, b in enumerate(request.blocks)}
    kept.sort(key=lambda t: (order[t.block_id], t.value_start, t.value_end))
    return TiesPage(
        **base,
        ties=tuple(kept),
        claimed=len(listed),
        dropped=dict(sorted(dropped.items())),
        under_dropped=dict(sorted(under_dropped.items())),
    )


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[TiesPage, ...]:
    """One verified page per request. A response for an id no request has is
    left out; a request with no response is an error page."""
    by_id = {raw.request_id: raw for raw in raws}
    out = []
    for request in requests:
        raw = by_id.get(request.request_id)
        if raw is None:
            out.append(TiesPage(request_id=request.request_id, page=request.page, model="", error="no stored response"))
        else:
            out.append(verify(request, raw))
    return tuple(out)


def render_summary(pages: Sequence[TiesPage]) -> str:
    """Counts only: what was claimed, kept, and dropped, and why."""
    dropped: Counter[str] = Counter()
    under_dropped: Counter[str] = Counter()
    for page in pages:
        dropped.update(page.dropped)
        under_dropped.update(page.under_dropped)
    ties = [t for page in pages for t in page.ties]
    lines = [
        f"pages     {len(pages)}, {sum(1 for p in pages if p.error)} with errors",
        f"amounts   {sum(p.claimed for p in pages)} claimed, {len(ties)} kept, "
        f"{sum(1 for t in ties if t.by_order)} of them placed by order among several printings",
        f"of        {sum(1 for t in ties if t.of)} with words, {sum(1 for t in ties if not t.of)} left empty",
        f"under     {sum(len(t.under) for t in ties)} kept; dropped "
        + (", ".join(f"{n} {why}" for why, n in sorted(under_dropped.items())) or "none"),
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "none"),
    ]
    lines.extend(f"  {p.request_id} error: {p.error}" for p in pages if p.error)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Where the model's ties meet the linker's, by overlap
# --------------------------------------------------------------------------

OUTCOMES = (
    "same target",
    "target is the model's unit",
    "other target",
    "model names none",
    "model alone names one",
    "neither names one",
    "not located",
    "located more than once",
    "model's name is inside the local value",
)
"""How one local value meets the model's reading of the same block.

For a value the linker tied: the model's `of` overlaps the linker's target;
the linker's target lies in the words the model quoted as the value itself
(the model read it as the unit); the model's `of` is printed elsewhere; or
the model left `of` empty. For a value the linker left loose: the model named
something, or neither did. Either way: no model entry overlaps the value, or
more than one does; or the words the model names lie inside the local value's
own span, which then holds more than the amount (the reader took the noun for
a unit): that is a fault of the value's span and says nothing of the tie.
None of these says which reading is right."""


def _over(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


@dataclass(frozen=True)
class ValueMet:
    """One local value against the model's entries for its block."""

    start: int
    end: int
    rule: TieRule | None  # None: the linker left the value loose
    outcome: str
    exact: bool = False  # for "same target": a printing of the model's `of` is the linker's target, end to end
    tie: ModelTie | None = None


@dataclass(frozen=True)
class Met:
    """A block's local reading against the model's (`meet`)."""

    values: tuple[ValueMet, ...]
    model_only: int  # model entries that overlap no local value
    attached: tuple[tuple[AttachRule, bool], ...]  # each condition or limit the linker put with a chunk the model read, and whether a model `under` overlaps it
    under: tuple[str, ...]  # each model `under` of a tied value: one of UNDER_OUTCOMES
    under_on_loose: int


UNDER_OUTCOMES = ("linker put it there too", "reader found it, linker put it elsewhere or nowhere", "reader did not find it")


def meet(parts: Sequence[RulePart], linking: Linking, ties: Sequence[ModelTie]) -> Met:
    """How the model's verified ties of one block meet `parts` and `linking`
    of the same block's text. Overlap of spans and nothing more."""
    local = {(t.value_start, t.value_end): (t, chunk) for chunk in linking.chunks for t in chunk.ties}
    values = [p for p in parts if p.role == "value"]
    met: list[ValueMet] = []
    read_chunks: dict[int, list[ModelTie]] = {}
    under_on_loose = 0
    for value in values:
        span = (value.start, value.end)
        tied = local.get(span)
        rule = tied[0].rule if tied else None
        over = [t for t in ties if _over(span, (t.value_start, t.value_end))]
        if len(over) != 1:
            met.append(ValueMet(*span, rule, OUTCOMES[6] if not over else OUTCOMES[7]))
            continue
        model = over[0]
        inside = any(_over(span, of) for of in model.of)
        if tied is None:
            under_on_loose += len(model.under)
            met.append(ValueMet(*span, None, OUTCOMES[8] if inside else OUTCOMES[4] if model.of else OUTCOMES[5], tie=model))
            continue
        tie, chunk = tied
        read_chunks.setdefault(id(chunk), []).append(model)
        target = (tie.target_start, tie.target_end)
        if any(_over(target, of) for of in model.of):
            met.append(ValueMet(*span, rule, OUTCOMES[0], exact=target in model.of, tie=model))
        elif _over(target, (model.value_start, model.value_end)) and not _over(target, span):
            met.append(ValueMet(*span, rule, OUTCOMES[1], tie=model))
        elif inside:
            met.append(ValueMet(*span, rule, OUTCOMES[8], tie=model))
        else:
            met.append(ValueMet(*span, rule, OUTCOMES[2] if model.of else OUTCOMES[3], tie=model))
    attached: list[tuple[AttachRule, bool]] = []
    under: list[str] = []
    found = [(p.start, p.end) for p in parts if p.role in ("condition", "limit")]
    for chunk in linking.chunks:
        models = read_chunks.get(id(chunk))
        if not models:
            continue
        theirs = sorted({u for m in models for u in m.under})
        ours = [(a.start, a.end) for a in chunk.attached]
        attached.extend((a.rule, any(_over((a.start, a.end), u) for u in theirs)) for a in chunk.attached)
        for u in theirs:
            if any(_over(u, a) for a in ours):
                under.append(UNDER_OUTCOMES[0])
            else:
                under.append(UNDER_OUTCOMES[1] if any(_over(u, f) for f in found) else UNDER_OUTCOMES[2])
    spans = [(v.start, v.end) for v in values]
    model_only = sum(1 for t in ties if not any(_over((t.value_start, t.value_end), s) for s in spans))
    return Met(tuple(met), model_only, tuple(attached), tuple(under), under_on_loose)
