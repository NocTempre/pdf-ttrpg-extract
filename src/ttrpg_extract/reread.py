"""The second reading of a compaction (DECISIONS D148): a reader shown each
section's sentences beside the terse lines written for them, who names what
the lines lose, change or add, and a sentence left out that states a rule.

It locates and does not judge: its answer is a list of losses, each at the
numbers of the sentences it is about, and no field says whether a section
passes. The code decides: a section's lines print in a build only when a
reading listed the section and found nothing (`compact.Compaction.prints`).
A section the reader did not list was not read, so a reader that stops
early leaves its sections in the book's words, and the summary counts them.

A request holds sections of one compaction run that meet every check of
`compact.verify`, each with its sentences as that run's request showed
them, numbered the same way, its lines and its cuts. A reading holds for
the lines it was shown and no others: each section's lines and cuts are
kept in the request, and their digest (`compact.digest`) is what a build
compares with the compaction it prints."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from . import audience, compact, paths, prompt, srd, store
from .calibration import Calibration
from .models import Block, Loss, LossClaim, PageRequest, RawTagResult, ReadSection, RereadKind, RereadPage, RunReread

TOOL_NAME = "record_losses"
TOOL_DESCRIPTION = "Record, for every section of the message, what its terse lines lose, change or add, and any sentence left out that states a rule. Call exactly once."
VERSION_PREFIX = "reread1"
DEFAULT_MAX_TOKENS = 8_000
RUN_CHARS = 14_000
NOTE_MAX = 200
UNPLACED = "unplaced"
"""The kind a loss is kept under when it names a sentence the section lacks or a kind not offered: the section counts as one with a loss."""


def request_id(book: str, ordinal: int) -> str:
    return f"{book}-v{ordinal:05d}"


def _line_id(heading_id: str, k: int, numbers: Sequence[int]) -> str:
    """The id of a block that holds a line: the numbers it cites are in it, read back from the request alone."""
    return f"{heading_id}~line~{k}~{','.join(str(n) for n in numbers)}"


def _cut_id(heading_id: str, k: int, number: int, why: str, twin: str) -> str:
    return f"{heading_id}~cut~{k}~{number}~{why}~{twin}"


def build_requests(
    cal: Calibration, made: compact.Compaction, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None, budget: int = RUN_CHARS
) -> tuple[PageRequest, ...]:
    """The second-reading requests of a compaction run: each section that
    meets every check and still reads as its request showed it, in the
    book's order, whole, packed up to `budget` letters."""
    on = None if pages is None else set(pages)
    only = None if blocks is None else set(blocks)
    place = {b.id: i for i, b in enumerate(cal.flow)}
    chosen = []
    for heading_id, section in sorted(made.sections.items(), key=lambda kv: place.get(kv[0], -1)):
        heading = cal.by_id.get(heading_id)
        if section.held or heading is None or heading_id not in place:
            continue
        if any(b not in cal.by_id or srd.line_of(cal, cal.by_id[b])[0] != line for b, line in section.sources):
            continue
        if (on is not None and heading.page not in on) or (only is not None and heading_id not in only):
            continue
        number = {(b, n): k for k, (b, n) in enumerate(compact._said_in(section.sources), 1)}
        shown: list[Block] = [heading, *(cal.by_id[b].model_copy(update={"text": line}) for b, line in section.sources)]
        cues = {heading_id: "heading"}
        for k, line in enumerate(section.lines, 1):
            block = heading.model_copy(update={"id": _line_id(heading_id, k, [number[s] for s in line.says]), "label": "text", "text": line.text})
            shown.append(block)
            cues[block.id] = "label"
        for k, c in enumerate(section.cuts, 1):
            twin = cal.by_id.get(c.twin)
            block = heading.model_copy(update={"id": _cut_id(heading_id, k, number[(c.block_id, c.sentence)], c.why, c.twin), "label": "text", "text": audience.heading_words(twin) if twin is not None else ""})
            shown.append(block)
            cues[block.id] = "label"
        chosen.append((place[heading_id], tuple(shown), cues))
    out: list[PageRequest] = []
    held: list[tuple[int, tuple[Block, ...], dict[str, str]]] = []
    size = 0

    def flush() -> None:
        if held:
            out.append(PageRequest(
                request_id=request_id(cal.book.book, held[0][0]), book=cal.book.book, page=held[0][1][0].page,
                blocks=tuple(b for _, shown, _ in held for b in shown), cues={k: v for _, _, cues in held for k, v in cues.items()},
            ))

    for item in chosen:
        letters = sum(len(b.text) for b in item[1])
        if held and size + letters > budget:
            flush()
            held, size = [], 0
        held.append(item)
        size += letters
    flush()
    return tuple(out)


def leave_out(requests: Sequence[PageRequest], block_ids: Iterable[str]) -> tuple[PageRequest, ...]:
    """`requests` without each section any of whose blocks is named: a section
    read without some of its sentences would number them otherwise."""
    gone = set(block_ids)
    out = []
    for request in requests:
        kept = [b for members in compact.by_heading(request).values() if not any(b.id in gone for b in members) for b in members]
        if not kept:
            continue
        ids = {b.id for b in kept}
        out.append(request if len(kept) == len(request.blocks) else request.model_copy(update={"blocks": tuple(kept), "cues": {i: c for i, c in request.cues.items() if i in ids}}))
    return tuple(out)


def _parts(members: Sequence[Block], cues: Mapping[str, str]) -> tuple[list[tuple[tuple[int, ...], str]], list[tuple[int, str, str, str]]]:
    """A section's lines (numbers, words) and cuts (number, why, twin id, twin's heading words), from the request."""
    lines, cuts = [], []
    heading = members[0].id
    for block in members[1:]:
        if cues.get(block.id) != "label" or not block.id.startswith(heading + "~"):
            continue
        parts = block.id[len(heading) + 1 :].split("~", 4)
        if parts[0] == "line" and len(parts) == 3:
            lines.append((tuple(int(n) for n in parts[2].split(",") if n), block.text))
        elif parts[0] == "cut" and len(parts) == 5:
            cuts.append((int(parts[2]), parts[3], parts[4], block.text))
    return lines, cuts


def render(request: PageRequest) -> str:
    """The user message for one request. Deterministic."""
    out = ['<run note="Sections of the book, each with its sentences, the terse lines written for them, and the sentences left out. List every section by the id of its heading.">']
    for heading, members in compact.by_heading(request).items():
        said = compact.numbered(members, request.cues)
        lines, cuts = _parts(members, request.cues)
        out.append(f'<section id="{heading}" page="{members[0].page}">')
        out.append(f"<heading>{audience.heading_words(members[0])}</heading>")
        out.append("<sentences>\n" + "\n".join(f"[{k}] {text}" for k, (_, _, text) in enumerate(said, 1)) + "\n</sentences>")
        out.append("<lines>\n" + "\n".join(f"({', '.join(str(n) for n in numbers)}) {text}" for numbers, text in lines) + "\n</lines>")
        left = [f"[{n}] {why}" + (f' of the section headed "{words}"' if why == "repeat" else "") for n, why, _, words in cuts]
        out.append("<left_out>\n" + ("\n".join(left) or "none") + "\n</left_out>")
        out.append("</section>")
    out.append("</run>")
    return "\n".join(out)


def _example_request() -> PageRequest:
    make = audience._example_block
    heading = make(1, 5, "#/texts/40", "section_header", "Vaulting")
    first = make(2, 5, "#/texts/41", "text", "A warden may vault a ditch up to 2 spans wide. To vault, roll 1d20 and add the warden's rank. "
                 "On 11 or more the vault succeeds; otherwise the warden falls in and cannot vault again that turn.")
    second = make(3, 5, "#/texts/42", "text", "For example, Wren, a warden of the second rank, rolls 9 and adds 2: an 11, so she clears the ditch.")
    one = make(4, 5, _line_id("#/texts/40", 1, [1, 2]), "text", "Vault a ditch ≤2 spans: 1d20 + rank.")
    two = make(5, 5, _line_id("#/texts/40", 2, [3]), "text", "11+: cleared. Else: fall in.")
    cut = make(6, 5, _cut_id("#/texts/40", 1, 4, "example", ""), "text", "")
    cues = {heading.id: "heading", one.id: "label", two.id: "label", cut.id: "label"}
    return PageRequest(request_id=request_id("example", 1), book="example", page=5, blocks=(heading, first, second, one, two, cut), cues=cues)


_EXAMPLE_ANSWER = '#/texts/40: losses: lost at [3]: "may not vault again that turn"'

SYSTEM_PROMPT = f"""\
You are the second reader of a step that writes a tabletop roleplaying rulebook's rules as terse lines for a player's reference. For each section of the message you are given its sentences, numbered, the terse lines written for them, each with the numbers of the sentences it says, and the sentences left out, each with why.

Read the lines against the sentences, and name every loss:
- lost: a rule, figure, condition, exception or "not" of a sentence that no line says.
- changed: a line says it otherwise: another number, condition, limit, time, or who it is for.
- added: a line says what none of the sentences it cites says.
- cut_wrongly: a sentence left out that states a rule. A sentence left out as a repeat names the section said to hold it, which you are not shown: name it only when it states a rule that is this section's own.
Name each loss at the numbers of the sentences it is about (for added, those the line cites), with a few words on what it is. A shorter wording, a symbol for a word, or a figure written another way is no loss.

List every section of the message, with no losses where you find none: a section you leave out counts as unread. Report by calling the {TOOL_NAME} tool exactly once.

An example with invented words. For the message

{render(_example_request())}

the answer is:
{_EXAMPLE_ANSWER}

Copy each heading id from the message. Never invent an id or a number."""


def tool_schema() -> dict:
    raw = RunReread.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"second-reading schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


def version() -> str:
    material = json.dumps({"system": SYSTEM_PROMPT, "tool": tool_definition(), "rendered": [render(_example_request())]}, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


PROMPT_VERSION = version()


def spec():
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)


def verify(request: PageRequest, raw: RawTagResult) -> RereadPage:
    """Re-execute one response against its request. An unknown id, an id
    that is no section heading, and a second listing of a section are
    dropped and counted. A loss at a number the section lacks, or of a kind
    not offered, is kept as `UNPLACED`: the section still has a loss."""
    held_by = compact.by_heading(request)
    base = {"request_id": request.request_id, "page": request.page, "model": raw.model, "shown": len(held_by)}
    if raw.error is not None or raw.payload is None:
        return RereadPage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("sections")
    if not isinstance(listed, list):
        return RereadPage(**base, error="schema_invalid")
    known = {b.id for b in request.blocks}
    dropped: Counter[str] = Counter()
    kept: dict[str, ReadSection] = {}
    for item in listed:
        if not isinstance(item, dict) or not isinstance(item.get("block_id"), str):
            dropped["malformed"] += 1
            continue
        heading = item["block_id"]
        if heading not in known:
            dropped["unknown_block_id"] += 1
            continue
        members = held_by.get(heading)
        if members is None:
            dropped["not_a_heading"] += 1
            continue
        if heading in kept:
            dropped["repeated"] += 1
            continue
        count = len(compact.numbered(members, request.cues))
        losses = []
        for loss in item.get("losses", []) if isinstance(item.get("losses", []), list) else [None]:
            try:
                claim = LossClaim.model_validate(loss)
            except ValidationError:
                dropped["malformed"] += 1
                losses.append(Loss(kind=UNPLACED, sentences=(), note=""))
                continue
            if claim.kind not in get_args(RereadKind):
                dropped["unknown_kind"] += 1
                losses.append(Loss(kind=UNPLACED, sentences=(), note=""))
            elif not claim.sentences or any(not 1 <= n <= count for n in claim.sentences):
                dropped["loss_out_of_section"] += 1
                losses.append(Loss(kind=UNPLACED, sentences=(), note=""))
            else:
                losses.append(Loss(kind=claim.kind, sentences=tuple(sorted(set(claim.sentences))), note=" ".join(claim.note.split())[:NOTE_MAX]))
        lines, cuts = _parts(members, request.cues)
        kept[heading] = ReadSection(heading_id=heading, shown=compact.digest(lines, [(n, why, twin) for n, why, twin, _ in cuts]), losses=tuple(losses))
    return RereadPage(**base, sections=tuple(kept[h] for h in held_by if h in kept), claimed=len(listed), dropped=dict(sorted(dropped.items())))  # type: ignore[arg-type]


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[RereadPage, ...]:
    by_id = {raw.request_id: raw for raw in raws}
    return tuple(
        verify(r, by_id[r.request_id]) if r.request_id in by_id else RereadPage(request_id=r.request_id, page=r.page, model="", shown=len(compact.by_heading(r)), error="no stored response")
        for r in requests
    )


def render_summary(pages: Sequence[RereadPage]) -> str:
    """Counts only: no word of the book, of a line, or of a note."""
    sections = [s for p in pages for s in p.sections]
    shown = sum(p.shown for p in pages)
    kinds = Counter(loss.kind for s in sections for loss in s.losses)
    dropped: Counter[str] = Counter()
    for p in pages:
        dropped.update(p.dropped)
    lines = [
        f"reread    {len(pages)} request(s), {sum(1 for p in pages if p.error)} with no usable answer; {len(sections)} of {shown} section(s) listed, {shown - len(sections)} not read",
        f"losses    {sum(1 for s in sections if s.losses)} section(s) with a loss: {', '.join(f'{n} {k}' for k, n in kinds.most_common()) or 'none'}; {sum(1 for s in sections if not s.losses)} with none",
    ]
    if dropped:
        lines.append(f"dropped   {', '.join(f'{n} {why}' for why, n in sorted(dropped.items()))}")
    return "\n".join(lines)


def stored_for(root: Path, cal: Calibration, compaction_run: str) -> tuple[dict[str, tuple[str, bool]] | None, str]:
    """(heading -> (the digest of the lines read, whether a loss was found),
    the run's name) of the newest collected second reading of
    `compaction_run` made from this extraction, or (None, '')."""
    home = paths.book_dir(root, cal.book.book) / "reread"
    for raw in sorted(home.glob("*/*/raw.jsonl"), key=lambda p: -p.stat().st_mtime):
        batch = store.read_json(raw.with_name("batch.json"))
        if not isinstance(batch, dict) or batch.get("extraction") != cal.book.extraction_id or batch.get("compaction") != compaction_run:
            continue
        pages = verify_all(store.read_jsonl(raw.with_name("requests.jsonl"), PageRequest), store.read_jsonl(raw, RawTagResult))
        return {s.heading_id: (s.shown, bool(s.losses)) for p in pages for s in p.sections}, f"{raw.parent.parent.name}/{raw.parent.name}"
    return None, ""


def render_local(cal: Calibration, requests: Sequence[PageRequest]) -> str:
    """What the requests hold, with no word of them."""
    held = [(m, r.cues) for r in requests for m in compact.by_heading(r).values()]
    sizes = sorted(len(render(r)) for r in requests)
    return "\n".join([
        f"sections  {len(held)} section(s) whose terse lines meet every check, in {len(requests)} request(s)",
        f"lines     {sum(len(_parts(m, c)[0]) for m, c in held)} line(s), {sum(len(_parts(m, c)[1]) for m, c in held)} sentence(s) left out; "
        f"requests largest {sizes[-1] if sizes else 0} characters, median {sizes[len(sizes) // 2] if sizes else 0}",
    ])


def bound(made: compact.Compaction):
    """This module as `cli._locate` takes a kind of request, for a second reading of `made`."""
    from types import SimpleNamespace

    return SimpleNamespace(
        DEFAULT_MAX_TOKENS=DEFAULT_MAX_TOKENS,
        spec=spec,
        build_requests=lambda cal, pages, only: build_requests(cal, made, pages, only),
        leave_out=leave_out,
        render_local=render_local,
        verify_all=verify_all,
        render_summary=render_summary,
        batch_extra={"compaction": made.run},
    )
