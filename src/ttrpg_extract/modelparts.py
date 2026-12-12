"""The model tier for rule parts: a request that locates, and its verifier.

`ruleparts` reads what notation and the book's own counts can show. What is
left needs reading: a name the book never capitalises, the words that narrow
a rule to some cases, an effect written with a verb. This module asks a model
to point at those, and re-finds every quote before anything is kept.

The request is blind. The model is shown the page's running text and nothing
of what `ruleparts` marked, so it cannot confirm or reject a local mark: that
would be a verdict. Agreement between the two tiers is computed here, by
overlap. The role a part carries is the model's word; it is shown in the
audit and never acted on.

Kept apart from the tag request of `prompt.py`: its own system prompt, tool,
request ids (`<book>-r<page>`), prompt version, and directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from . import prompt, textnorm
from .calibration import Calibration
from .models import (
    BBox,
    Block,
    LocatedPart,
    ModelPart,
    PageParts,
    PageRequest,
    PartsPage,
    RawTagResult,
    RulePart,
    Span,
)

TOOL_NAME = "record_rule_parts"
TOOL_DESCRIPTION = (
    "Record the parts of the rules on this page: for each, the block it is in, the role it plays, "
    "and its words. Call it exactly once per page, with an empty list when the page states no rule."
)

VERSION_PREFIX = "parts1"
"""Human-readable part of PROMPT_VERSION. Bump it only to mark a redesign."""

TERM_MAX_WORDS = 8
"""A term quote longer than this is a passage, not a name, and is dropped."""

PART_MAX_WORDS = 40
"""A quote of any other role longer than this is dropped."""

DEFAULT_MAX_TOKENS = 32_000
"""Output cap of one rule-parts request. A page of running text yields far
more located parts than tags, and a response cut at the cap is discarded
whole and still billed, so the cap is higher than the tag request's.
"""

_EXAMPLE_ID = "#/texts/7"
_EXAMPLE_TEXT = (
    "When vaulting, a warden gains a +2 bonus to gribble throws against mired foes. "
    "The bonus applies with thrown weapons at near reach, but not at far reach. "
    "A warden cannot vault more than once per round."
)
_EXAMPLE_PARTS = (
    ("condition", "When vaulting"),
    ("effect", "a +2 bonus to gribble throws"),
    ("value", "+2"),
    ("qualification", "against mired foes"),
    ("qualification", "with thrown weapons"),
    ("qualification", "at near reach"),
    ("qualification", "not at far reach"),
    ("limit", "cannot vault more than once per round"),
    ("value", "once per round"),
    ("term", "vaulting"),
    ("term", "gribble throws"),
    ("term", "mired"),
    ("term", "thrown weapons"),
    ("term", "near reach"),
    ("term", "far reach"),
    ("term", "vault"),
    ("term", "round"),
)

SYSTEM_PROMPT = f"""\
You are the locating step of a pipeline that indexes the rules of a tabletop roleplaying rulebook. Given the running text of one page, you point at the small parts each rule is made of. You never judge, rate, summarise, or correct. Separate code looks for every quote you give in the block you cite; a quote it cannot find there, or an id that is not on the page, is discarded.

The user message holds this page's blocks of running text in reading order, each with an id. Report by calling the {TOOL_NAME} tool exactly once. Each part is the id of one block, a role, and a quote from that block.

The roles:

effect: what a rule changes, grants, imposes, or costs, together with its amount where one is printed. Quote the amount with what it is an amount of.

value: an amount on its own: a number, dice, a modifier, a target number, a level, a duration, a distance, a rate, a fraction or a multiple, with its unit.

condition: the circumstance in which a rule applies: the clause that says when, if, unless, while, or until.

limit: what a rule forbids, caps, or restricts.

qualification: words that narrow a rule to particular cases: which kinds, targets, weapons, ranges, sizes, or times it covers, and which it leaves out.

term: a word or phrase the game uses with a meaning of its own: a named action, state, statistic, kind of attack or throw, resource, or class of thing. Quote the term alone, as short as it is printed, once for each block it is printed in. A common word used in its everyday sense is not a term.

Parts overlap freely. A value sits inside its effect; a term sits inside a condition, an effect, or a qualification. Report each of them.

An example with invented words. For a block with the id {_EXAMPLE_ID} that reads

{_EXAMPLE_TEXT}

the parts are:
{chr(10).join(f"{role}: {quote}" for role, quote in _EXAMPLE_PARTS)}

Every quote is copied character for character from the one block it cites. Never join words across a gap, and never tidy, complete, or correct them. Keep a quote to the part itself, not the sentence around it. When the same words play the same role twice in one block, report them twice; a term is the exception and is reported once per block.

Text that states no rule, such as narration, an example of play, advice, or credits, has few parts or none, and leaving it out is correct. Never invent an id or a quote."""


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def request_id(book: str, page: int) -> str:
    return f"{book}-r{page:04d}"


def readable(block: Block, kind: str) -> bool:
    """Whether a block is running text, where rule parts are read: not a
    table, where a number is a cell, and not a heading."""
    return block.label != "table" and kind not in ("heading", "section_heading")


def build_requests(
    cal: Calibration, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None
) -> tuple[PageRequest, ...]:
    """One request per page that has running text, in page order. A request
    holds only the blocks the model may cite: no context, no cues, and
    nothing of what `ruleparts` read. `blocks` restricts the requests to
    those block ids (for a pilot on chosen blocks)."""
    only = None if blocks is None else set(blocks)
    out = []
    for request in prompt.build_requests(cal, pages=pages, cues=False, window="fixed"):
        blocks = tuple(
            b for b in request.blocks if readable(b, cal.kind(b)) and (only is None or b.id in only)
        )
        if blocks:
            out.append(
                PageRequest(request_id=request_id(request.book, request.page), book=request.book, page=request.page, blocks=blocks)
            )
    return tuple(out)


def leave_out(requests: Sequence[PageRequest], block_ids: Iterable[str]) -> tuple[PageRequest, ...]:
    """`requests` without the blocks named, and without a request that is
    left holding none."""
    gone = set(block_ids)
    out = []
    for request in requests:
        blocks = tuple(b for b in request.blocks if b.id not in gone)
        if blocks:
            out.append(request if len(blocks) == len(request.blocks) else request.model_copy(update={"blocks": blocks}))
    return tuple(out)


_PAGE_NOTE = "The running text of this page, in reading order. Cite only these ids."


def render(request: PageRequest) -> str:
    """The user message for one page. Deterministic. A character that is not
    text is never shown (`textnorm.readable`)."""
    blocks = [f'<block id="{b.id}">\n{textnorm.readable(b.text)}\n</block>' for b in request.blocks]
    return "\n".join([f'<page note="{_PAGE_NOTE}">', *blocks, "</page>"])


# --------------------------------------------------------------------------
# Tool schema: derived from PageParts, never hand-copied
# --------------------------------------------------------------------------


def tool_schema() -> dict:
    """The JSON schema of the tool's input: `PageParts`, cleaned. Raises
    `prompt.SchemaError` if it would carry a verdict-like field."""
    raw = PageParts.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"rule-parts schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


def _probe_requests() -> tuple[PageRequest, ...]:
    def block(n: int, text: str) -> Block:
        box = BBox(x0=54.0, top=54.0 + 20.0 * n, x1=294.0, bottom=65.0 + 20.0 * n)
        return Block(id=f"#/texts/{n}", order=n, label="text", spans=(Span(page=2, bbox=box),), text=text)

    here = (block(2, _EXAMPLE_TEXT), block(3, chr(0x8D) + " Mistfall: a warden adrift" + chr(0xFFFD) * 4 + "sinks"))
    return (PageRequest(request_id=request_id("probe", 2), book="probe", page=2, blocks=here),)


def compute_version(system_prompt: str, tool: dict, rendered: Iterable[str]) -> str:
    material = json.dumps(
        {"system": system_prompt, "tool": tool, "rendered": list(rendered)},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


PROMPT_VERSION = compute_version(SYSTEM_PROMPT, tool_definition(), (render(r) for r in _probe_requests()))
"""Changes whenever the system prompt, the rendering, or the tool changes.
Stored rule-parts responses are keyed by it."""


def spec():
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)


# --------------------------------------------------------------------------
# Verification: every quote found again, or dropped and counted
# --------------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def printings(text: str, quote: str) -> list[int]:
    """Where `quote` is printed in `text`, exactly and as whole words: a
    quote that ends in a letter does not match inside a longer word."""
    out, at = [], text.find(quote)
    while at != -1:
        end = at + len(quote)
        inside_before = quote[:1].isalnum() and text[at - 1 : at].isalnum()
        inside_after = quote[-1:].isalnum() and text[end : end + 1].isalnum()
        if not (inside_before or inside_after):
            out.append(at)
        at = text.find(quote, at + 1)
    return out


def verify(request: PageRequest, raw: RawTagResult) -> PartsPage:
    """Re-execute one response against the request it answers.

    A part is kept only when its block id is one the request holds and its
    quote is printed in the display form of that block's text
    (`textnorm.clean`, the form `ruleparts.find` reads, so the offsets of the
    two tiers compare). An unknown id is dropped and never repaired. A term
    marks every printing in its block. A quote of another role marks one
    printing per time it was located, in order; printings left over are
    counted as ambiguous and stay unmarked."""
    base = {"request_id": request.request_id, "page": request.page, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return PartsPage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("parts")
    if not isinstance(listed, list):
        return PartsPage(**base, error="schema_invalid")
    texts = {b.id: textnorm.clean(b.text) for b in request.blocks}
    dropped: Counter[str] = Counter()
    kept: list[ModelPart] = []
    seen: set[tuple[str, str, int]] = set()
    taken: Counter[tuple[str, str, str]] = Counter()
    ambiguous: dict[tuple[str, str, str], int] = {}
    for item in listed:
        try:
            part = LocatedPart.model_validate(item)
        except ValidationError:
            dropped["malformed"] += 1
            continue
        text = texts.get(part.block_id)
        if text is None:
            dropped["unknown_block_id"] += 1
            continue
        quote = textnorm.clean(part.quote)
        words = len(_WORD.findall(quote))
        if not words:
            dropped["empty_quote"] += 1
            continue
        if words > (TERM_MAX_WORDS if part.role == "term" else PART_MAX_WORDS):
            dropped["too_long"] += 1
            continue
        found = printings(text, quote)
        if not found:
            dropped["quote_not_found"] += 1
            continue
        key = (part.block_id, part.role, quote)
        if part.role == "term":
            starts = found
        else:
            nth = taken[key]
            taken[key] += 1
            starts = found[nth : nth + 1]
            ambiguous[key] = max(0, len(found) - taken[key])
        fresh = [s for s in starts if (part.block_id, part.role, s) not in seen]
        if not fresh:
            dropped["repeated"] += 1
            continue
        for start in fresh:
            seen.add((part.block_id, part.role, start))
            kept.append(ModelPart(block_id=part.block_id, role=part.role, start=start, end=start + len(quote)))
    order = {b.id: n for n, b in enumerate(request.blocks)}
    kept.sort(key=lambda p: (order[p.block_id], p.start, -p.end, p.role))
    return PartsPage(
        **base,
        parts=tuple(kept),
        claimed=len(listed),
        dropped=dict(sorted(dropped.items())),
        ambiguous=sum(ambiguous.values()),
    )


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[PartsPage, ...]:
    """One verified page per request. A response for an id no request has is
    left out; a request with no response is an error page."""
    by_id = {raw.request_id: raw for raw in raws}
    out = []
    for request in requests:
        raw = by_id.get(request.request_id)
        if raw is None:
            out.append(PartsPage(request_id=request.request_id, page=request.page, model="", error="no stored response"))
        else:
            out.append(verify(request, raw))
    return tuple(out)


@dataclass(frozen=True)
class Run:
    """One model's collected rule-parts batch for a book: the requests it
    answered and its responses after verification."""

    model: str
    requests: tuple[PageRequest, ...]
    pages: tuple[PartsPage, ...]

    @property
    def read(self) -> frozenset[str]:
        """Ids of the blocks this run read: those of its pages that came back without an error."""
        answered = {page.request_id for page in self.pages if page.error is None}
        return frozenset(b.id for r in self.requests if r.request_id in answered for b in r.blocks)


def render_summary(pages: Sequence[PartsPage]) -> str:
    """Counts only: what was claimed, kept, and dropped, and why."""
    dropped: Counter[str] = Counter()
    for page in pages:
        dropped.update(page.dropped)
    roles = Counter(part.role for page in pages for part in page.parts)
    lines = [
        f"pages     {len(pages)}, {sum(1 for p in pages if p.error)} with errors",
        f"parts     {sum(p.claimed for p in pages)} claimed, {sum(len(p.parts) for p in pages)} marks kept, "
        f"{sum(p.ambiguous for p in pages)} printing(s) left unmarked as ambiguous",
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "none"),
        "roles     " + (", ".join(f"{n} {role}" for role, n in sorted(roles.items())) or "none"),
    ]
    lines.extend(f"  {p.request_id} error: {p.error}" for p in pages if p.error)
    return "\n".join(lines)


def located_terms(requests: Sequence[PageRequest], pages: Sequence[PartsPage]) -> tuple[str, ...]:
    """The words of every verified term, one per printing, for
    `ruleparts.learn(located=...)`: what the model pointed at and the code
    found again becomes vocabulary the local reader matches everywhere."""
    texts = {b.id: textnorm.clean(b.text) for r in requests for b in r.blocks}
    return tuple(texts[p.block_id][p.start : p.end] for page in pages for p in page.parts if p.role == "term")


# --------------------------------------------------------------------------
# Agreement of the two tiers, by overlap
# --------------------------------------------------------------------------

AGREEMENT = ("same role", "other role", "model only")


def agreement(local: Sequence[RulePart], part: ModelPart) -> str:
    """How one model part meets the local reading of the same text: a local
    part of the same role overlaps it, only local parts of other roles do, or
    none does. An aside is a pair of brackets, not a reading, and is not
    counted as overlap."""
    over = [p for p in local if p.role != "aside" and p.start < part.end and part.start < p.end]
    if any(p.role == part.role for p in over):
        return AGREEMENT[0]
    return AGREEMENT[1] if over else AGREEMENT[2]


def uncovered(local: Sequence[RulePart], parts: Sequence[ModelPart]) -> int:
    """Local parts (asides and references apart, which the model is not
    asked for) that no model part overlaps."""
    return sum(
        1
        for p in local
        if p.role not in ("aside", "reference") and not any(m.start < p.end and p.start < m.end for m in parts)
    )
