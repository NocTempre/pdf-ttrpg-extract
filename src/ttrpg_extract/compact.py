"""Compaction: each headed section's sentences said again in fewer words, for
a terse build such as the ultra-lite (DECISIONS D84, D85, D93, D148).

The unit is the headed section of the audience step (`audience.sections`):
a heading and the blocks down to the next. The model is shown each
section's sentences numbered from 1 within the section, as a build numbers
them (`srd.sentences` of `srd.line_of`), and its tables as the book prints
them, which it does not restate. For each section it returns lines, each
citing the sentences it says, and cuts, each a sentence it leaves out with
why: an example, explanation, a repeat of an earlier section (named), or
words the extraction broke.

The citation is what lets one paid run serve every build: a build prints a
line only where every sentence it cites is printed by that build's settings
(a sentence for the judge withheld from a player's build takes its lines
with it), and prints the book's own words of the sentences a dropped line
cited (`apply`).

What is re-executed, from the stored request alone (`verify`): the heading
is a section of the request; every number is a sentence of that section;
every sentence is in a line or cut, and none is both; a repeat names an
earlier section of the request that holds every figure of the sentence and
six in ten of its words, and is not the section's first sentence; each
line holds every figure of the sentences it cites and none they lack; a
line whose sentences say 'not', 'no', 'never', 'unless', 'except' and the
like says one too; and the lines are not longer than the sentences they
say. A section that fails any check prints the book's words. What is not:
that a line says what its sentences say. A condition with no figure in it
('if', 'only', 'until') is guarded by the second reader alone (`reread`),
and the lines that drop such a word are counted for every run.

A section's lines print in a build only when a second reading of exactly
those lines found nothing lost (`reread`). A section a second reader did
not list was not read, and prints the book's words."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from . import audience, gates, paths, prompt, srd, store, textnorm
from .calibration import Calibration
from .models import Block, CompactWhy, PageRequest, RawTagResult, RunTerse, TerseCut, TerseCutClaim, TerseLine, TerseLineClaim, TersePage, TerseSection

TOOL_NAME = "record_terse_lines"
TOOL_DESCRIPTION = (
    "Record the terse form of each section of the message: lines, each with the numbers of the sentences it says, and the sentences left out, "
    "each with why. Call exactly once with every section."
)
VERSION_PREFIX = "compact1"

DEFAULT_MAX_TOKENS = 16_000
"""Output cap of one request: the lines are about half the letters shown, and thinking comes out of the same cap."""

RUN_CHARS = 10_000
"""Letters of the sections one request holds, about; a section is never cut."""

CONTEXT_HEADINGS = 8
TABLE_ROWS = 6

TWIN_SHARE = 0.6
"""Of a repeat's words of three letters or more, the share its twin section must hold (D93)."""

NEGATIONS = frozenset({"not", "no", "never", "cannot", "can't", "cant", "won't", "nor", "none", "neither", "without", "unless", "except", "non"})
CONDITIONS = frozenset({"if", "only", "until", "when", "while", "once", "after", "before", "provided", "whenever"})

_TOKEN = re.compile(r"\d*d\d+|(?<![\d.,])[+\-−–]?\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?|[A-Za-z][A-Za-z']*")
_NUMBERS = {w: str(n) for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()) if n != 1}
_NUMBERS.update({w: str(10 * n) for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)} | {"hundred": "100", "thousand": "1000"})
_ORDINALS = {w: str(n) for n, w in enumerate("zeroth first second third fourth fifth sixth seventh eighth ninth tenth".split()) if n != 1}
"""'one' and 'first' are as often no figure ('one of them', 'must first roll'), and are not read as one."""
_TIMES = {"twice": "2", "double": "2", "doubled": "2", "triple": "3", "tripled": "3", "thrice": "3", "half": "half", "halved": "half", "halve": "half"}
"""A multiplier is its figure: 'twice a day' may be written 2/day or x2/day."""


def request_id(book: str, ordinal: int) -> str:
    return f"{book}-c{ordinal:05d}"


# --------------------------------------------------------------------------
# Figures and words: what the checks compare
# --------------------------------------------------------------------------


def words(text: str) -> list[str]:
    return [w.lower() for w in _TOKEN.findall(text.replace("−", "-").replace("–", "-"))]


def figures(text: str) -> frozenset[str]:
    """The figures of a text: numbers, dice, ordinals, multipliers and halves,
    with number words read as figures ('one' and 'first' are not). A sign is
    not part of a figure: a line may write a penalty of 2 as -2, so a sign
    turned over is not seen. A multiplier is its number. Thousands lose their
    comma, an ordinal its ending, a die its count of one; a figure after
    letters (HD4, L1) is a figure."""
    text = re.sub(r"½|\b1/2\b", " half ", text)
    text = re.sub(r"(?<![A-Za-z])[x×]\s?(\d+)\b", r" \1 ", text)
    text = re.sub(r"\b(\d+)\s?(?:×|x\b)", r" \1 ", text)
    out: set[str] = set()
    for w in words(text):
        dice = re.fullmatch(r"(\d*)d(\d+)", w)
        if dice:
            out.add(f"{'' if dice.group(1) in ('', '1') else dice.group(1)}d{dice.group(2)}")
        elif any(c.isdigit() for c in w):
            out.add(re.sub(r"(?:st|nd|rd|th)$", "", w.lstrip("+-").rstrip("%").replace(",", "")))
        elif w in _NUMBERS:
            out.add(_NUMBERS[w])
        elif w in _ORDINALS:
            out.add(_ORDINALS[w])
        elif w in _TIMES:
            out.add(_TIMES[w])
    return frozenset(out)


def _holds(text: str, which: frozenset[str]) -> bool:
    return any(w in which or w.endswith("n't") and "not" in which for w in words(text))


# --------------------------------------------------------------------------
# Sections and requests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """A section as a compaction request shows it: its heading, its text
    blocks each with its printed line as the block's text, and its tables."""

    section: audience.Section
    blocks: tuple[Block, ...]  # the heading first, then text blocks and tables in reading order
    tables: frozenset[str]


def sources(cal: Calibration) -> tuple[tuple[Source, ...], Counter[str]]:
    """Every section a compaction request may hold, and the sections left out
    by why: one with no sentence under its heading, and one holding a run of
    characters the build prints by the profile's word for it (a mark), whose
    sentences a terse line could not be checked against. A block the build
    never prints (`gates.not_to_print`: a purchaser's line, a repeating line)
    is never shown."""
    held = gates.not_to_print(cal)
    out: list[Source] = []
    skipped: Counter[str] = Counter()
    for section in audience.sections(cal):
        if section.heading.id in held:
            skipped["heading not printed"] += 1
            continue
        shown: list[Block] = [section.heading]
        tabled: set[str] = set()
        said = 0
        marked = False
        for block in section.blocks:
            if block.id in held:
                continue
            if block.label == "table":
                shown.append(block)
                tabled.add(block.id)
                continue
            line = srd.line_of(cal, block)[0]
            if not line:
                continue
            marked = marked or srd.MARK in line
            said += len(srd.sentences(line))
            shown.append(block.model_copy(update={"text": line}))
        if not said:
            skipped["no sentence"] += 1
        elif marked:
            skipped["a mark the build names"] += 1
        else:
            out.append(Source(section, tuple(shown), frozenset(tabled)))
    return tuple(out), skipped


def _size(source: Source) -> int:
    return sum(len(b.text) for b in source.blocks)


def build_requests(cal: Calibration, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None, budget: int = RUN_CHARS) -> tuple[PageRequest, ...]:
    """The compaction requests of a book: whole sections in reading order,
    packed until a request would pass `budget` letters, named by the place
    of the first section among the book's. `pages` keeps the sections whose
    heading is on them, `blocks` those whose heading is one of those ids."""
    every, _ = sources(cal)
    on = None if pages is None else set(pages)
    only = None if blocks is None else set(blocks)
    chosen = [s for s in every if (on is None or s.section.heading.page in on) and (only is None or s.section.heading.id in only)]
    runs: list[list[Source]] = []
    held = 0
    for source in chosen:
        size = _size(source)
        adjacent = bool(runs) and runs[-1][-1].section.ordinal + 1 == source.section.ordinal
        if not runs or not adjacent or held + size > budget:
            runs.append([])
            held = 0
        runs[-1].append(source)
        held += size
    titles = audience.sections(cal)
    out = []
    for run in runs:
        first = run[0].section
        before = tuple(s.heading for s in titles[max(0, first.ordinal - 1 - CONTEXT_HEADINGS) : first.ordinal - 1])
        shown = [b for source in run for b in source.blocks]
        cues = {source.section.heading.id: "heading" for source in run}
        out.append(PageRequest(request_id=request_id(cal.book.book, first.ordinal), book=cal.book.book, page=first.heading.page, blocks=tuple(shown), context_before=before, cues=cues))
    return tuple(out)


def by_heading(request: PageRequest) -> dict[str, tuple[Block, ...]]:
    """Heading id -> the heading and the blocks under it, as the request holds them."""
    out: dict[str, list[Block]] = {}
    current: list[Block] | None = None
    for block in request.blocks:
        if request.cues.get(block.id) == "heading":
            current = out.setdefault(block.id, [])
        if current is not None:
            current.append(block)
    return {heading: tuple(blocks) for heading, blocks in out.items()}


def numbered(members: Sequence[Block], cues: Mapping[str, str]) -> tuple[tuple[str, int, str], ...]:
    """A section's sentences as the model is shown them, numbered from 1:
    (block id, the sentence's number in its block's line, its words)."""
    out = []
    for block in members[1:]:
        if cues.get(block.id) or block.label == "table":
            continue
        out.extend((block.id, n, block.text[a:b].strip()) for n, (a, b) in enumerate(srd.sentences(block.text), 1))
    return tuple(out)


def render_local(cal: Calibration, requests: Sequence[PageRequest]) -> str:
    """What the requests hold, with no word of them."""
    every, skipped = sources(cal)
    held = [members for r in requests for members in by_heading(r).values()]
    said = [numbered(m, r.cues) for r in requests for m in by_heading(r).values()]
    sizes = sorted(len(render(r)) for r in requests)
    return "\n".join([
        f"sections  {len(held)} of the book's {len(every)} section(s) with sentences in {len(requests)} request(s); not asked: "
        + (", ".join(f"{n} {why}" for why, n in skipped.most_common()) or "none"),
        f"sentences {sum(len(x) for x in said)}, {sum(len(t) for x in said for _, _, t in x)} letters; "
        f"{sum(1 for m in held for b in m if b.label == 'table')} table(s) shown beside them",
        f"requests  largest {sizes[-1] if sizes else 0} characters, median {sizes[len(sizes) // 2] if sizes else 0}; a section is never cut",
    ])


def leave_out(requests: Sequence[PageRequest], block_ids: Iterable[str]) -> tuple[PageRequest, ...]:
    """`requests` without the blocks named; a section whose heading is named goes whole."""
    return audience.leave_out(requests, block_ids)


# --------------------------------------------------------------------------
# Rendering and the prompt
# --------------------------------------------------------------------------

_RUN_NOTE = "Sections of the book in reading order. Answer for every section, by the id of its heading."
_BEFORE_NOTE = "The headings that stand before these sections, to show where in the book they are. Nothing here is answered for."
_TABLE_NOTE = "printed as the book prints it, beside your lines: do not restate it"


def _table_shown(block: Block) -> str:
    rows = textnorm.readable(block.text).split("\n")
    return "\n".join(rows if len(rows) <= TABLE_ROWS else [*rows[:TABLE_ROWS], f"({len(rows) - TABLE_ROWS} more rows)"])


def render(request: PageRequest) -> str:
    """The user message for one request. Deterministic."""
    lines = [f'<run note="{_RUN_NOTE}">']
    if request.context_before:
        lines.append(f'<before note="{_BEFORE_NOTE}">')
        lines.extend(audience.heading_words(b) for b in request.context_before)
        lines.append("</before>")
    for heading, members in by_heading(request).items():
        lines.append(f'<section id="{heading}" page="{members[0].page}">')
        lines.append(f"<heading>{audience.heading_words(members[0])}</heading>")
        n = 0
        for block in members[1:]:
            if block.label == "table":
                lines.append(f'<table note="{_TABLE_NOTE}">\n{_table_shown(block)}\n</table>')
                continue
            said = []
            for a, b in srd.sentences(block.text):
                n += 1
                said.append(f"[{n}] {textnorm.readable(block.text[a:b]).strip()}")
            lines.append(" ".join(said))
        lines.append("</section>")
    lines.append("</run>")
    return "\n".join(lines)


def _example_request() -> PageRequest:
    make = audience._example_block
    heading = make(1, 5, "#/texts/40", "section_header", "Vaulting")
    first = make(2, 5, "#/texts/41", "text", "A warden may vault a ditch up to 2 spans wide. To vault, roll 1d20 and add the warden's rank. "
                 "On 11 or more the vault succeeds; otherwise the warden falls in and cannot vault again that turn.")
    second = make(3, 5, "#/texts/42", "text", "For example, Wren, a warden of the second rank, rolls 9 and adds 2: an 11, so she clears the ditch. "
                  "Vaulting is a warden's pride, and many wardens vault for the joy of it.")
    other = make(4, 5, "#/texts/43", "section_header", "Ditches")
    third = make(5, 5, "#/texts/44", "text", "A ditch is up to 2 spans wide. Anyone may climb through a ditch instead, which takes a whole turn.")
    return PageRequest(request_id=request_id("example", 4), book="example", page=5, blocks=(heading, first, second, other, third), cues={heading.id: "heading", other.id: "heading"})


_EXAMPLE_ANSWER = """\
#/texts/40: lines: [1, 2] "Vault a ditch ≤2 spans: 1d20 + rank."; [3] "11+: cleared. Else: fall in, no vault again this turn." cuts: [4] example; [5] explanation
#/texts/43: lines: [1] "Ditch ≤2 spans."; [2] "Anyone: climb through instead, 1 whole turn." cuts: none"""


SYSTEM_PROMPT = f"""\
You are the compaction step of a pipeline that makes a terse player's reference from a tabletop roleplaying rulebook. You are given sections of the book in reading order. Each section is a heading with an id, its sentences numbered from 1 within the section, and its tables, which are printed beside your lines as the book prints them.

Write each section's sentences again as terse lines, the shorthand of a referee's screen: labels and values, cases folded together, symbols such as ≤, +, x2 and /day, few or no full sentences. Keep every figure, every condition, every exception, and every "not", "no", "never", "unless" and "except": the rule must not change. Keep the game's terms as the book prints them. Add nothing the sentences do not say.

Each line cites the numbers of the sentences it says, and says only those. A sentence may be left out instead, with why:
- example: a worked example of play or of a rule, or a piece of one.
- explanation: the author's advice or reasons, how to use the book, or a sentence that says again what a rule of this section means and adds no rule.
- repeat: an earlier section of this message already says it; give that section's heading id as the twin. Never the first sentence of a section.
- broken: words the extraction broke apart, which state nothing.
Every sentence of a section is in a line or left out, and none is both. Do not restate a table's rows; a sentence that only points at a table may be left out as explanation. Never join sentences of two sections in one line.

Report by calling the {TOOL_NAME} tool exactly once, with every section of the message, each by its heading's id.

An example with invented words. For the message

{render(_example_request())}

the answer is:
{_EXAMPLE_ANSWER}

Copy each heading id from the message. Never invent an id or a number."""


def tool_schema() -> dict:
    """The JSON schema of the tool's input: `RunTerse`, cleaned. Raises
    `prompt.SchemaError` if it would carry a verdict-like field."""
    raw = RunTerse.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"compaction schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


def version() -> str:
    """The prompt version: changes whenever the prompt, the rendering, or the tool changes."""
    material = json.dumps({"system": SYSTEM_PROMPT, "tool": tool_definition(), "rendered": [render(_example_request())]}, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


PROMPT_VERSION = version()


def spec():
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)


# --------------------------------------------------------------------------
# Verification: every claim re-executed against the request
# --------------------------------------------------------------------------


def digest(said: Sequence[tuple[Sequence[int], str]], cut: Sequence[tuple[int, str, str]]) -> str:
    """A section's lines (the section numbers they cite, their words) and cuts
    (number, why, twin), as one digest: what a second reading holds for."""
    material = json.dumps([[list(n), t] for n, t in said] + [list(c) for c in sorted(cut)], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("ascii")).hexdigest()[:16]


def section_digest(section: TerseSection) -> str:
    """`digest` of a verified section, its sentences numbered as its request numbered them."""
    number = {(b, n): k for k, (b, n) in enumerate(_said_in(section.sources), 1)}
    return digest([(tuple(number.get(s, 0) for s in line.says), line.text) for line in section.lines], [(number.get((c.block_id, c.sentence), 0), c.why, c.twin) for c in section.cuts])


def _said_in(sources: Sequence[tuple[str, str]]) -> list[tuple[str, int]]:
    return [(block_id, n) for block_id, line in sources for n in range(1, len(srd.sentences(line)) + 1)]


def _check(
    members: Sequence[Block], cues: Mapping[str, str], claim, earlier: Mapping[str, tuple[Block, ...]]
) -> tuple[str, list[TerseLine], list[TerseCut], int, int, int]:
    """(why the section is held or '', its lines, its cuts, letters of its sentences, letters of its lines, lines that drop a condition word)."""
    said = numbered(members, cues)
    count = len(said)
    letters = sum(len(t) for _, _, t in said)
    lines_claimed: list[TerseLineClaim] = list(claim.lines)
    cuts_claimed: list[TerseCutClaim] = [c for c in claim.cuts if c.why in get_args(CompactWhy)]  # a cut for no known reason is no cut
    lines = [TerseLine(says=tuple((said[n - 1][0], said[n - 1][1]) for n in sorted(set(c.sentences)) if 1 <= n <= count), text=" ".join(c.text.split())) for c in lines_claimed]
    cuts = [TerseCut(block_id=said[c.sentence - 1][0], sentence=said[c.sentence - 1][1], why=c.why, twin=c.twin if c.why == "repeat" else "") for c in cuts_claimed if 1 <= c.sentence <= count]
    terse = sum(len(line.text) for line in lines)
    conditions = sum(1 for c in lines_claimed if _holds(" ".join(said[n - 1][2] for n in c.sentences if 1 <= n <= count), CONDITIONS) and not _holds(c.text, CONDITIONS))
    held = ""
    cited = [n for c in lines_claimed for n in c.sentences]
    dropped = [c.sentence for c in cuts_claimed]
    if any(not 1 <= n <= count for n in (*cited, *dropped)):
        held = "sentence_not_in_section"
    elif any(not c.sentences or not c.text.strip() for c in lines_claimed):
        held = "line_says_nothing"
    elif set(cited) & set(dropped):
        held = "cut_and_said"
    elif set(range(1, count + 1)) - set(cited) - set(dropped):
        held = "sentence_unaccounted"
    if not held:
        for c in cuts_claimed:
            if c.why != "repeat":
                continue
            if c.twin not in earlier:
                held = "repeat_without_twin"
            elif c.sentence == 1:
                held = "repeat_opens_section"
            else:
                twin = " ".join(b.text for b in earlier[c.twin])
                own = said[c.sentence - 1][2]
                long_words = [w for w in words(own) if len(w) >= 3 and not any(ch.isdigit() for ch in w)]
                there = set(words(twin))
                if not figures(own) <= figures(twin) or (long_words and sum(w in there for w in long_words) < TWIN_SHARE * len(long_words)):
                    held = "repeat_not_said_there"
            if held:
                break
    if not held:
        heading = audience.heading_words(members[0])
        for c in lines_claimed:
            source = " ".join(said[n - 1][2] for n in sorted(set(c.sentences)))
            if figures(source) - figures(c.text):
                held = "figure_lost"
            elif figures(c.text) - figures(source) - figures(heading) - {"1"}:
                held = "figure_added"
            elif _holds(source, NEGATIONS) and not _holds(c.text, NEGATIONS):
                held = "negation_lost"
            if held:
                break
    if not held and terse > sum(len(said[n - 1][2]) for n in set(cited)):
        held = "longer"
    return held, lines, cuts, letters, terse, conditions


def verify(request: PageRequest, raw: RawTagResult) -> TersePage:
    """Re-execute one response against the request it answers. An unknown
    id, an id that is no section heading, and a second answer for a section
    are dropped and counted, never repaired. A section kept is held, with the
    first check it does not meet, or not."""
    held_by = by_heading(request)
    base = {"request_id": request.request_id, "page": request.page, "model": raw.model, "shown": len(held_by)}
    if raw.error is not None or raw.payload is None:
        return TersePage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("sections")
    if not isinstance(listed, list):
        return TersePage(**base, error="schema_invalid")
    known = {b.id for b in request.blocks}
    order = list(held_by)
    dropped: Counter[str] = Counter()
    kept: dict[str, TerseSection] = {}
    for item in listed:
        try:
            claim = RunTerse.model_validate({"sections": [item]}).sections[0]
        except ValidationError:
            dropped["malformed"] += 1
            continue
        if claim.block_id not in known:
            dropped["unknown_block_id"] += 1
            continue
        members = held_by.get(claim.block_id)
        if members is None:
            dropped["not_a_heading"] += 1
            continue
        if claim.block_id in kept:
            dropped["repeated"] += 1
            continue
        earlier = {h: held_by[h] for h in order[: order.index(claim.block_id)]}
        held, lines, cuts, letters, terse, conditions = _check(members, request.cues, claim, earlier)
        sources_ = tuple((b.id, b.text) for b in members[1:] if not request.cues.get(b.id) and b.label != "table")
        kept[claim.block_id] = TerseSection(
            heading_id=claim.block_id, lines=tuple(lines), cuts=tuple(cuts), sources=sources_, held=held, letters=letters, terse=terse, conditions=conditions  # type: ignore[arg-type]
        )
    return TersePage(**base, sections=tuple(kept[h] for h in order if h in kept), claimed=len(listed), dropped=dict(sorted(dropped.items())))  # type: ignore[arg-type]


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[TersePage, ...]:
    """One verified page per request; a request with no response is an error page."""
    by_id = {raw.request_id: raw for raw in raws}
    out = []
    for request in requests:
        raw = by_id.get(request.request_id)
        out.append(verify(request, raw) if raw is not None else TersePage(request_id=request.request_id, page=request.page, model="", shown=len(by_heading(request)), error="no stored response"))
    return tuple(out)


def render_summary(pages: Sequence[TersePage]) -> str:
    """Counts only: no word of the book or of a line."""
    sections = [s for p in pages for s in p.sections]
    shown = sum(p.shown for p in pages)
    held = Counter(s.held for s in sections if s.held)
    passed = [s for s in sections if not s.held]
    dropped: Counter[str] = Counter()
    for p in pages:
        dropped.update(p.dropped)
    letters, terse = sum(s.letters for s in passed), sum(s.terse for s in passed)
    cuts = Counter(c.why for s in passed for c in s.cuts)
    lines = [
        f"compact   {len(pages)} request(s), {sum(1 for p in pages if p.error)} with no usable answer; {len(sections)} of {shown} section(s) answered",
        f"checks    {len(passed)} section(s) meet every check, {len(sections) - len(passed)} held: {', '.join(f'{n} {why}' for why, n in held.most_common()) or 'none'}",
        f"letters   {terse} in the lines of the sections that meet the checks, from {letters} ({round(100 * terse / letters) if letters else 0}%)",
        f"cut       {', '.join(f'{n} {why}' for why, n in cuts.most_common()) or 'no sentence'} in those sections",
        f"unchecked {sum(s.conditions for s in passed)} line(s) whose sentences hold a condition word the line does not; no check reads conditions, units, "
        "a sign turned over or a second 'not': the second reader alone",
    ]
    if dropped:
        lines.append(f"dropped   {', '.join(f'{n} {why}' for why, n in sorted(dropped.items()))}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# A stored run, and its second reading
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Compaction:
    """A book's stored compaction and the second reading of it a build uses.
    `read` maps a heading to the digest of the lines a second reader read for
    it and whether it found anything lost; None when no second reading is
    stored for this run."""

    run: str
    sections: Mapping[str, TerseSection]
    read: Mapping[str, tuple[str, bool]] | None = None
    reread_run: str = ""

    def prints(self, heading_id: str) -> str:
        """Why the section prints the book's words in a build, or '' when its lines print."""
        section = self.sections.get(heading_id)
        if section is None:
            return "not answered"
        if section.held:
            return section.held
        seen = (self.read or {}).get(heading_id)
        if seen is None:
            return "not read again"
        if seen[0] != section_digest(section):
            return "read again for other lines"
        return "" if not seen[1] else "a loss found on reading again"


def _runs(root: Path, book: str, folder: str) -> list[Path]:
    home = paths.book_dir(root, book) / folder
    return sorted(home.glob("*/*/raw.jsonl"), key=lambda p: -p.stat().st_mtime)


def stored(root: Path, cal: Calibration) -> tuple[Compaction | None, str]:
    """(the book's newest collected compaction made from this extraction, with
    the newest second reading of it), or (None, why)."""
    from . import reread

    for raw in _runs(root, cal.book.book, "compact"):
        batch = store.read_json(raw.with_name("batch.json"))
        if not isinstance(batch, dict) or batch.get("extraction") != cal.book.extraction_id:
            continue
        pages = verify_all(store.read_jsonl(raw.with_name("requests.jsonl"), PageRequest), store.read_jsonl(raw, RawTagResult))
        run = f"{raw.parent.parent.name}/{raw.parent.name}"
        sections = {s.heading_id: s for p in pages for s in p.sections}
        read, reread_run = reread.stored_for(root, cal, run)
        return Compaction(run, sections, read, reread_run), ""
    return None, "no compaction of its sections is stored for this extraction (`compact`)"


# --------------------------------------------------------------------------
# A build: the composition with each section's lines in place of its sentences
# --------------------------------------------------------------------------

SAID_IN_A_LINE = "said in a terse line of its section"
"""Why a block a build would print is left out: every sentence of it that is printed is said by a line placed before it."""


@dataclass(frozen=True)
class Applied:
    """A composition with the lines in place, and what was done."""

    comp: srd.Composition
    terse: int = 0  # sections printed as lines
    book_words: Mapping[str, int] = field(default_factory=dict)  # why -> sections answered and printed as the book's words
    lines: int = 0  # lines printed
    lines_withheld: int = 0  # lines not printed because a sentence they say is not printed in this build; their sentences that are, are
    cuts: Mapping[str, int] = field(default_factory=dict)  # why -> sentences left out by a printed section
    repeats_kept: int = 0  # repeats printed because the section that says them is not printed here
    letters: tuple[int, int] = (0, 0)  # letters of the terse sections' printed nodes before and after


def _as_cut(line: str, gone: Mapping[int, str]) -> str:
    """A block's printed line with the sentences `gone` names taken out, as `srd.compose` prints it."""
    if not gone:
        return line.strip()
    return "".join(line[a:b] for n, (a, b) in enumerate(srd.sentences(line), 1) if n not in gone).strip()


def apply(cal: Calibration, comp: srd.Composition, cut: srd.Cut, made: Compaction) -> Applied:
    """The composition with each section's lines in place of the sentences
    they say, where the section passes (`Compaction.prints`) and its blocks
    still read as its request showed them. A line is printed where the first
    sentence it says stands, and only when every sentence it says is printed
    by this build (`cut`, and the composition); otherwise the book's words of
    those of its sentences that are printed stand in their places. A sentence
    left out as a repeat is printed when its twin section prints nothing. Run
    before `srd.mend`, which joins nothing a line has changed."""
    node_of = {n.block_id: n for n in comp.nodes}

    def printed(block_id: str, n: int) -> bool:
        return block_id in node_of and n not in cut.sentences.get(block_id, {})

    texts: dict[str, str] = {}
    left_out = dict(comp.left_out)
    book_words: Counter[str] = Counter()
    cuts: Counter[str] = Counter()
    terse = lines_printed = withheld = repeats_kept = before = after = 0
    sections_of = {h: {b for b, _ in s.sources} for h, s in made.sections.items()}
    for heading, section in made.sections.items():
        if not any(b in node_of for b, _ in section.sources):
            continue
        why = made.prints(heading)
        if not why and any(srd.line_of(cal, cal.by_id[b])[0] != line for b, line in section.sources if b in cal.by_id):
            why = "the book reads otherwise now"
        if not why and any(b not in cal.by_id for b, _ in section.sources):
            why = "the book reads otherwise now"
        if not why and any(b in node_of and node_of[b].text != _as_cut(line, cut.sentences.get(b, {})) for b, line in section.sources):
            why = "the build printed a block otherwise than its cut"  # then which sentences it printed is not known here, and no line goes in
        if why:
            book_words[why] += 1
            continue
        terse += 1
        whole = [line for line in section.lines if all(printed(*s) for s in line.says)]
        withheld += len(section.lines) - len(whole)
        first_of = {}
        for line in whole:
            first_of.setdefault(line.says[0], []).append(line.text)
        said = {s for line in whole for s in line.says}
        cut_of = {(c.block_id, c.sentence): c for c in section.cuts}
        for block_id, line in section.sources:
            if block_id not in node_of:
                continue
            pieces: list[str] = []
            for n, (a, b) in enumerate(srd.sentences(line), 1):
                if not printed(block_id, n):
                    continue
                key = (block_id, n)
                if key in first_of:
                    pieces.extend(first_of[key])
                    lines_printed += len(first_of[key])
                elif key in said:
                    continue
                elif key in cut_of:
                    c = cut_of[key]
                    if c.why == "repeat" and not any(b2 in node_of for b2 in sections_of.get(c.twin, ())) and c.twin not in node_of:
                        pieces.append(line[a:b].strip())
                        repeats_kept += 1
                    else:
                        cuts[c.why] += 1
                else:
                    pieces.append(line[a:b].strip())
            before += len(node_of[block_id].text)
            texts[block_id] = " ".join(p for p in pieces if p)
            after += len(texts[block_id])
    nodes = []
    for node in comp.nodes:
        if node.block_id not in texts:
            nodes.append(node)
        elif texts[node.block_id]:
            nodes.append(replace(node, text=texts[node.block_id]))
        else:
            left_out[node.block_id] = SAID_IN_A_LINE
    return Applied(
        replace(comp, nodes=tuple(nodes), left_out=left_out), terse, dict(book_words.most_common()), lines_printed, withheld, dict(cuts.most_common()), repeats_kept, (before, after)
    )


def render_applied(made: Compaction, applied: Applied) -> str:
    """Counts only."""
    before, after = applied.letters
    words_ = ", ".join(f"{n} {why}" for why, n in applied.book_words.items()) or "none"
    return "\n".join([
        f"compact   run {made.run}, read again by {made.reread_run or 'no run'}: {applied.terse} section(s) printed as terse lines; in the book's words: {words_}",
        f"lines     {applied.lines} printed; {applied.lines_withheld} withheld because a sentence they say is not printed here, their printed sentences in the book's words",
        f"cut       {', '.join(f'{n} {why}' for why, n in applied.cuts.items()) or 'no sentence'}; {applied.repeats_kept} repeat(s) printed, their twin section printing nothing here",
        f"letters   {after} of {before} in the nodes of the terse sections ({round(100 * after / before) if before else 0}%)",
    ])
