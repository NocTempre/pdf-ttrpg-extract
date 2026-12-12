"""A trial of model repair: where a paragraph that ends mid-sentence goes on.

`srd.mend` joins a paragraph the extraction broke where the next block of
running text, on the same page or the next, reads as its continuation. Where
it finds none, the paragraph is printed as broken and marked `unfinished`
(D101). This request shows a model one such paragraph and the flow blocks
near it, and asks which of them the paragraph's last sentence goes on in, if
any. Nothing it answers is written to a profile: ruling R1 of the scope
proposal, what a model repair may do, is not made, so this measures and
stores nothing in the book's rulings.

One paragraph a request: D95 showed a request is settled as a whole, so two
paragraphs in one request would not be two answers.

What code checks, and what it cannot: an id the request did not show is
dropped and counted, never repaired; the words the model says the block
opens with must stand, folded, at the start of that block's text. That shows
the id was copied right. Whether the join is right is a reader's to say.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from . import textnorm
from .calibration import Calibration
from .models import BBox, Block, PageRequest, RawTagResult, Span

VERSION_PREFIX = "joins1"
TOOL_NAME = "report_continuation"
DEFAULT_MAX_TOKENS = 16000
PAGES_AFTER = 2  # candidates run to the end of the page after next
BEFORE = 2  # flow blocks shown before the paragraph's first block
MAX_AFTER = 14  # flow blocks shown after its last block, at most
SHOWN_CHARS = 400  # of each candidate's text, from its start
OPENING_WORDS = 8

OUTCOMES = ("continues", "ends_here", "not_shown")

SYSTEM_PROMPT = """You read text extracted from a printed tabletop roleplaying rulebook.

The extraction cut the book into blocks: paragraphs, headings, list items, table cells run together, captions. It sometimes ends a block in the middle of a sentence, where a column or a page ends or where a table, a picture, or a box is set into the text; the sentence then goes on in another block, often not the next one in the extraction's order.

You are shown one paragraph whose last sentence seems to stop before its end, and the blocks printed near it, each with its id, page, kind, and the side of the page it stands on. Say which one of the shown blocks the paragraph's last sentence goes on in.

Call the tool report_continuation exactly once:
- outcome "continues": the last sentence goes on at the start of one shown block. Give that block's id exactly as shown, and the first words of that block (up to eight) exactly as they are printed there.
- outcome "ends_here": the paragraph is complete as printed: for example it introduces a list or table that follows, it is a label or lead-in, or the sentence is whole.
- outcome "not_shown": the sentence goes on, but in none of the blocks shown.
Give block_id and opening_words as empty strings unless the outcome is "continues". Do not guess an id that is not shown."""


def tool_definition() -> dict:
    return {
        "name": TOOL_NAME,
        "description": "Report where the paragraph's last sentence goes on.",
        "input_schema": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "enum": list(OUTCOMES)},
                "block_id": {"type": "string", "description": "the id of the block it goes on in, exactly as shown; empty unless the outcome is continues"},
                "opening_words": {"type": "string", "description": "up to eight words that block opens with, as printed; empty unless the outcome is continues"},
            },
            "required": ["outcome", "block_id", "opening_words"],
            "additionalProperties": False,
        },
    }


def _side(cal: Calibration, block: Block) -> str:
    width = cal.book.page_sizes.get(block.page, (612.0, 792.0))[0]
    middle = (block.bbox.x0 + block.bbox.x1) / 2
    if block.bbox.width > width * 0.6:
        return "across"
    return "left" if middle < width / 2 else "right"


def _line(cal: Calibration, block: Block, kind: str, limit: int | None) -> str:
    text = textnorm.clean(block.text)
    if limit is not None and len(text) > limit:
        text = text[:limit] + " [...]"
    return f"[{block.id}] page {block.page}, {kind}, {_side(cal, block)}: {text}"


def render_with(cal: Calibration):
    """`render` for requests made from `cal`: the side of the page and the kind
    need the book's calibration, which a `PageRequest` does not carry."""

    def render(request: PageRequest) -> str:
        lines = ["The paragraph (its last sentence seems to stop before its end):"]
        lines.extend(_line(cal, b, cal.kind(b), None) for b in request.context_before)
        lines.append("")
        lines.append("Blocks printed near it, in the extraction's order (a [...] marks text left out after the start):")
        lines.extend(_line(cal, b, cal.kind(b), SHOWN_CHARS) for b in request.blocks)
        return "\n".join(lines)

    return render


def compute_version(rendered: Iterable[str]) -> str:
    material = json.dumps({"system": SYSTEM_PROMPT, "tool": tool_definition(), "rendered": list(rendered)}, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def _probe() -> tuple[Calibration, PageRequest]:
    """A fixed synthetic request through `render`, so a change to how a
    request is shown changes the version."""
    from .models import BookBlocks, BookProfile, Fingerprint

    def block(n: int, text: str, x0: float, label="text") -> Block:
        return Block(id=f"#/texts/{n}", order=n, label=label, spans=(Span(page=1, bbox=BBox(x0=x0, top=50.0 + 20 * n, x1=x0 + 240, bottom=60.0 + 20 * n)),), text=text)

    blocks = (block(0, "A roller who vaults a wall lands on the", 54.0), block(1, "Tables", 318.0, "section_header"), block(2, "far side.", 318.0))
    fp = Fingerprint(page_count=1, title="probe")
    book = BookBlocks(book="probe", fingerprint=fp, docling_version="0", page_sizes={1: (612.0, 792.0)}, blocks=blocks)
    cal = Calibration(book, BookProfile(book="probe", fingerprint=fp, body_line_height=11.0, heading_floor=15.0, pitch_break=24.0))
    return cal, PageRequest(request_id="probe-j00000", book="probe", page=1, blocks=blocks[1:], context_before=blocks[:1])


def version() -> str:
    cal, request = _probe()
    return compute_version([render_with(cal)(request)])


def spec(cal: Calibration):
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render_with(cal), version())


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One paragraph to ask about: its blocks in order, and, for a control,
    what the answer is known to be."""

    blocks: tuple[str, ...]
    kind: str  # "unfinished", or a control: "rule_joined", "join_ids", "apart_ids"
    expected: str | None = None  # the block it goes on in, for "rule_joined" and "join_ids"
    not_expected: str | None = None  # the block it does not go on in, for "apart_ids"


def candidates(cal: Calibration, paragraph: Sequence[str], left_out: Iterable[str] = ()) -> tuple[Block, ...]:
    """The flow blocks shown beside `paragraph`: `BEFORE` before its first
    block, and after its last up to the end of the page after next, at most
    `MAX_AFTER`. Blocks named in `left_out` (what the outline leaves unread,
    what a gate holds back) and blocks with no text are never shown."""
    skip = set(left_out) | set(paragraph)
    flow = [b for b in cal.flow if b.id not in skip and b.text.strip()]
    first, last = cal.by_id[paragraph[0]], cal.by_id[paragraph[-1]]
    before = [b for b in flow if b.order < first.order][-BEFORE:]
    after = [b for b in flow if b.order > last.order and b.page <= last.page + PAGES_AFTER][:MAX_AFTER]
    return (*before, *after)


def build_requests(cal: Calibration, items: Sequence[Item], left_out: Iterable[str] = ()) -> tuple[PageRequest, ...]:
    gone = set(left_out)
    out = []
    for n, item in enumerate(items):
        shown = candidates(cal, item.blocks, gone)
        last = cal.by_id[item.blocks[-1]]
        out.append(
            PageRequest(
                request_id=f"{cal.book.book}-j{n:05d}",
                book=cal.book.book,
                page=last.page,
                blocks=shown,
                context_before=tuple(cal.by_id[i] for i in item.blocks),
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    request_id: str
    model: str
    outcome: str | None  # one of OUTCOMES, or None when the answer failed or was dropped
    block_id: str | None = None
    failed: str | None = None  # the request came back with no usable call
    dropped: str | None = None  # "unknown_block_id", "words_not_at_start", "malformed"


def verify(request: PageRequest, raw: RawTagResult) -> Answer:
    """Re-execute one answer against the request it answers. An id the
    request did not show is dropped and counted, never repaired; so is an
    answer whose opening words do not stand at the start of the block."""
    base = {"request_id": request.request_id, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return Answer(**base, outcome=None, failed=raw.error or "no payload")
    payload = raw.payload
    outcome = payload.get("outcome") if isinstance(payload, dict) else None
    if outcome not in OUTCOMES:
        return Answer(**base, outcome=None, dropped="malformed")
    if outcome != "continues":
        return Answer(**base, outcome=outcome)
    shown = {b.id: b for b in request.blocks}
    block_id = str(payload.get("block_id", "")).strip()
    if block_id not in shown:
        return Answer(**base, outcome=None, dropped="unknown_block_id")
    words = textnorm.fold(str(payload.get("opening_words", "")))
    if not words or not textnorm.fold(shown[block_id].text).startswith(words):
        return Answer(**base, outcome=None, block_id=block_id, dropped="words_not_at_start")
    return Answer(**base, outcome=outcome, block_id=block_id)


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[Answer, ...]:
    by_id = {r.request_id: r for r in raws}
    return tuple(verify(q, by_id[q.request_id]) if q.request_id in by_id else Answer(q.request_id, "", None, failed="no response") for q in requests)


def score(items: Sequence[Item], answers: Sequence[Answer]) -> Mapping[str, Counter]:
    """Per kind of item: right, wrong, other outcome, failed, dropped. An
    unfinished paragraph has no known answer, so it is counted by outcome."""
    out: dict[str, Counter] = {}
    for item, answer in zip(items, answers):
        c = out.setdefault(item.kind, Counter())
        if answer.failed:
            c["failed"] += 1
        elif answer.dropped:
            c["dropped " + answer.dropped] += 1
        elif item.expected is not None:
            c["right" if answer.outcome == "continues" and answer.block_id == item.expected else ("wrong block" if answer.outcome == "continues" else answer.outcome)] += 1
        elif item.not_expected is not None:
            c["wrong" if answer.block_id == item.not_expected else ("not that block: " + answer.outcome if answer.outcome != "continues" else "not that block: another")] += 1
        else:
            c[answer.outcome] += 1
    return out
