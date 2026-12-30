"""The audience request: whom the rules under each heading are for.

A book's rules are not all for the same reader. Some are for everyone at the
table, some for whoever plays or holds a certain thing, some for the one who
runs the game. A document for one audience (a short book for one class)
starts from such a tag (DECISIONS D60). This module asks a model for it and
re-executes what can be re-executed.

A trial, and said so wherever it shows. The list of audiences (`Audience`) is
proposed and not ruled, and so are the unit and the check (D91).

The unit is the headed section: a display heading, or a table ruled to open
with a name, with every block of the flow down to the next such heading
(`containers.spans`). A body-size line under it is shown as a line of the
section and is not tagged apart, since the shape test cannot tell a heading
from a label. A heading right over another heading holds nothing; it is
shown, because it says where in the book the sections stand, and nothing
below it inherits what it is tagged. The blocks before a book's first heading
stand in no section and are in no request.

A request holds whole sections, in reading order, up to a size. Before them
it shows the headings that stand before the run, which cannot be cited.

What is re-executed: the id is a section heading of the request and the quote
is that heading's words; each name is printed, as whole words, in a block of
the section it was given for. What is not: that the audience is right, and
that a name names whom the section is for. Those are the model's word. An
audience is a class and no location, so nothing here can find it again on
the page; the tags are counted and shown, and no index reads them. A heading
the model does not cite is untagged, and the count of headings shown against
headings tagged is reported for every run, so a reader that stops early
shows.

Verification reads the stored request and nothing else: which blocks are
section headings is in the request (`PageRequest.cues`), so a ruling made in
the profile after a run does not change what the run's answers are checked
against.

Kept apart from the other requests: its own system prompt, tool, request ids
(`<book>-a<n>`), prompt version, and directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from . import containers, modelparts, prompt, tables, textnorm
from .calibration import Calibration
from .models import (
    AudienceName,
    AudiencePage,
    AudienceTag,
    BBox,
    Block,
    LocatedAudience,
    LocatedName,
    PageRequest,
    RawTagResult,
    RunAudiences,
    Span,
)

TOOL_NAME = "record_audiences"
TOOL_DESCRIPTION = (
    "Record whom the rules of each section are for: for each, the id of its heading, the heading's words, "
    "the audience, and the names the section prints for them. Call it exactly once."
)

VERSION_PREFIX = "audience1"
"""Human-readable part of PROMPT_VERSION. Bump it only to mark a redesign."""

DEFAULT_MAX_TOKENS = 8_000
"""Output cap of one audience request. A request holds tens of sections and
an answer is a line for each."""

RUN_CHARS = 12_000
"""What one request holds, in characters as shown, before the next section
opens a new request. A section larger than this is a request by itself: a
section is never cut."""

CONTEXT_HEADINGS = 12
"""How many of the headings before a run are shown with it, not citable."""

TABLE_ROWS = 6
"""Rows of a table that are shown; the rest are counted in a line after them."""

NAME_MAX_WORDS = 6
"""A name longer than this is a passage and is dropped."""

REACH_MIN_SHOWN = 8
REACH_SHARE = 0.75
"""A request of at least `REACH_MIN_SHOWN` headings that hold something, whose
last tagged heading stands before this share of the way through, is counted
as one whose answers stop early. Pages with nothing to tag give the same count."""

_WORD = re.compile(r"\w+")


def request_id(book: str, ordinal: int) -> str:
    return f"{book}-a{ordinal:05d}"


# --------------------------------------------------------------------------
# Sections, from the containers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    """A heading and what stands under it down to the next heading of its
    kind. `ordinal` is its place, from 1, among the book's headed sections."""

    ordinal: int
    heading: Block
    blocks: tuple[Block, ...]
    lines: frozenset[str]  # body-size lines among `blocks` that the layout reads as headings


def sections(cal: Calibration) -> tuple[Section, ...]:
    """Every headed section of the flow, in reading order. A block that holds
    no readable word (a picture) is not in one."""
    found = containers.contain(cal)
    spans = containers.spans(found)
    lines = frozenset(c.heading_id for c in found if c.parent_id is not None and c.heading_id is not None)
    out: list[Section] = []
    for c in found:
        if c.parent_id is not None or c.heading_id is None:
            continue
        head = cal.by_id[c.heading_id]
        under = tuple(
            cal.by_id[i] for i in spans.get(c.container_id, ()) if i != head.id and textnorm.readable(cal.by_id[i].text).strip()
        )
        out.append(Section(len(out) + 1, head, under, frozenset(b.id for b in under if b.id in lines)))
    return tuple(out)


def unheaded(cal: Calibration) -> int:
    """Blocks of the flow that stand before the first heading: in no section, and so in no request."""
    return sum(len(c.block_ids) for c in containers.contain(cal) if c.heading_id is None)


def heading_words(block: Block) -> str:
    """What a section heading is called, as it is shown and as a quote of it
    is compared: a heading's own words, or the first cell of a table."""
    if block.label == "table":
        return tables.opening_cell(block)
    return textnorm.clean(textnorm.readable(block.text))


def _shown(block: Block) -> str:
    """A block's text as a request shows it: a table's first rows and a count of the rest."""
    text = textnorm.readable(block.text)
    if block.label != "table":
        return text
    rows = text.split("\n")
    if len(rows) <= TABLE_ROWS:
        return text
    return "\n".join([*rows[:TABLE_ROWS], f"({len(rows) - TABLE_ROWS} more rows)"])


def _size(section: Section) -> int:
    return len(heading_words(section.heading)) + sum(len(_shown(b)) for b in section.blocks)


def build_requests(
    cal: Calibration, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None, budget: int = RUN_CHARS
) -> tuple[PageRequest, ...]:
    """The audience requests of a book: its headed sections in reading order,
    whole, packed until a request would pass `budget` characters. `pages`
    keeps the sections whose heading is on one of those pages, and `blocks`
    those whose heading is one of those ids (for a pilot). A request is named
    by the place of its first section in the whole book, so a pilot's
    requests are named as the whole book's would be at that section."""
    every = sections(cal)
    on = None if pages is None else set(pages)
    only = None if blocks is None else set(blocks)
    chosen = [s for s in every if (on is None or s.heading.page in on) and (only is None or s.heading.id in only)]
    runs: list[list[Section]] = []
    held = 0
    for section in chosen:
        size = _size(section)
        adjacent = bool(runs) and runs[-1][-1].ordinal + 1 == section.ordinal
        if not runs or not adjacent or held + size > budget:
            runs.append([])
            held = 0
        runs[-1].append(section)
        held += size
    out = []
    for run in runs:
        first = run[0]
        before = tuple(s.heading for s in every[max(0, first.ordinal - 1 - CONTEXT_HEADINGS) : first.ordinal - 1])
        shown: list[Block] = []
        cues: dict[str, str] = {}
        for section in run:
            shown.append(section.heading)
            cues[section.heading.id] = "heading"
            for block in section.blocks:
                shown.append(block)
                if block.id in section.lines:
                    cues[block.id] = "label"
        out.append(
            PageRequest(
                request_id=request_id(cal.book.book, first.ordinal),
                book=cal.book.book,
                page=first.heading.page,
                blocks=tuple(shown),
                context_before=before,
                cues=cues,
            )
        )
    return tuple(out)


def by_heading(request: PageRequest) -> dict[str, tuple[Block, ...]]:
    """Heading id -> the heading and the blocks under it, as the request
    holds them: from one section heading to the next. Read from the request
    alone."""
    out: dict[str, list[Block]] = {}
    current: list[Block] | None = None
    for block in request.blocks:
        if request.cues.get(block.id) == "heading":
            current = out.setdefault(block.id, [])
        if current is not None:
            current.append(block)
    return {heading: tuple(blocks) for heading, blocks in out.items()}


def _holds_nothing(members: Sequence[Block]) -> bool:
    """A heading with nothing under it. A table that opens a section holds its own fields."""
    return len(members) == 1 and members[0].label != "table"


def leave_out(requests: Sequence[PageRequest], block_ids: Iterable[str]) -> tuple[PageRequest, ...]:
    """`requests` without the blocks named. A section whose heading is named
    goes whole, with the blocks under it: shown without their heading they
    would read as the section before. A request left holding no section is
    not returned."""
    gone = set(block_ids)
    out = []
    for request in requests:
        kept: list[Block] = []
        for heading, members in by_heading(request).items():
            if heading not in gone:
                kept.extend(b for b in members if b.id not in gone)
        if not kept:
            continue
        if len(kept) == len(request.blocks):
            out.append(request)
            continue
        ids = {b.id for b in kept}
        out.append(request.model_copy(update={"blocks": tuple(kept), "cues": {i: c for i, c in request.cues.items() if i in ids}}))
    return tuple(out)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_RUN_NOTE = "Sections of the book in reading order. Report only the ids of headings."
_BEFORE_NOTE = "The headings that stand before these sections, to show where in the book they are. Nothing here can be reported."


def render(request: PageRequest) -> str:
    """The user message for one request. Deterministic. A character that is
    not text is never shown (`textnorm.readable`)."""
    lines = [f'<run note="{_RUN_NOTE}">']
    if request.context_before:
        lines.append(f'<before note="{_BEFORE_NOTE}">')
        lines.extend(heading_words(b) for b in request.context_before)
        lines.append("</before>")
    opened = False
    for block in request.blocks:
        cue = request.cues.get(block.id)
        if cue == "heading":
            if opened:
                lines.append("</section>")
            opened = True
            lines.append("<section>")
            lines.append(f'<heading id="{block.id}" page="{block.page}">{heading_words(block)}</heading>')
            if block.label == "table":
                lines.append(f"<fields>\n{_shown(block)}\n</fields>")
        elif cue == "label":
            lines.append(f'<line id="{block.id}">{_shown(block)}</line>')
        else:
            lines.append(f'<block id="{block.id}">\n{_shown(block)}\n</block>')
    if opened:
        lines.append("</section>")
    lines.append("</run>")
    return "\n".join(lines)


def _example_block(n: int, page: int, block_id: str, label: str, text: str) -> Block:
    box = BBox(x0=54.0, top=54.0 + 20.0 * n, x1=294.0, bottom=65.0 + 20.0 * n)
    return Block(id=block_id, order=n, label=label, spans=(Span(page=page, bbox=box),), text=text)


_EXAMPLE = (
    # (page, id, label, cue, text)
    (5, "#/texts/30", "section_header", "heading", "Throws"),
    (5, "#/texts/31", "text", None, "To attempt a deed, roll 1d20 and add the deed's bonus. A total of 12 or more succeeds."),
    (6, "#/texts/40", "section_header", "heading", "Callings"),
    (6, "#/texts/41", "section_header", "heading", "The Warden"),
    (6, "#/texts/42", "text", None, "Wardens guard the salt roads. When vaulting, a warden gains a +2 bonus to gribble throws."),
    (6, "#/texts/43", "text", "label", "Warden Progress"),
    (6, "#/tables/2", "table", None, "Rank | Brindle\n1 | 2\n2 | 3"),
    (7, "#/texts/50", "section_header", "heading", "Calling the Mist"),
    (7, "#/texts/51", "text", None, "A mistcaller, or a warden of the third rank, may call the mist once a day."),
    (9, "#/texts/70", "section_header", "heading", "Stocking the Marsh"),
    (9, "#/texts/71", "text", None, "Before play, place 1d6 sinkholes in each league of marsh. The players are not shown this map."),
)
_EXAMPLE_BEFORE = ((2, "#/texts/9", "section_header", "The Gribble Road"), (4, "#/texts/22", "section_header", "How to Play"))
_EXAMPLE_ANSWER = (
    ("#/texts/30", "Throws", "all", ()),
    ("#/texts/41", "The Warden", "some", (("#/texts/41", "Warden"),)),
    ("#/texts/50", "Calling the Mist", "some", (("#/texts/51", "mistcaller"), ("#/texts/51", "warden"))),
    ("#/texts/70", "Stocking the Marsh", "judge", ()),
)


# --------------------------------------------------------------------------
# The lists of audiences: the one first trialled, and wordings on trial
# --------------------------------------------------------------------------

_ALL = (
    "rules anyone at the table uses whatever they play: the procedures of the game, such as how a roll is made and how fighting, "
    "moving, time, harm, healing, and advancement run, and what every character has or may buy."
)
_SOME = (
    "rules that matter only to those who play, are, or hold a certain thing: one class or calling, one people, "
    "the casters of one kind of magic, those who know one skill, spell, or power."
)
_JUDGE = (
    "what only the person who runs the game uses (the game master, referee, or judge): preparing and running play, building places, "
    "adventures and opponents, the creatures and treasures that person places, awards, and anything the book says the players are not to read."
)
_NAMES_OF = "the name of the class, the people, the kind of caster"
_HELD = "land, a stronghold, a following, a business, an office, or an army"
"""What a character of any class may come to hold, as the lists on trial say it."""

# The example of the lists on trial: the first example with a class's own holding and a holding anyone may come to.
_EXAMPLE_HELD = (
    *_EXAMPLE[:7],
    (6, "#/texts/45", "section_header", "heading", "The Watch-House"),
    (6, "#/texts/46", "text", None, "At the ninth rank a warden may raise a watch-house, and 1d6 road-wards come to serve there."),
    *_EXAMPLE[7:9],
    (8, "#/texts/60", "section_header", "heading", "Keeping a Toll-House"),
    (
        8,
        "#/texts/61",
        "text",
        None,
        "A character of any calling who holds a toll-house is its toll-keeper. Each month the toll-keeper collects 2d6 brindle and pays each road-ward 1 brindle.",
    ),
    *_EXAMPLE[9:],
)


def _answer_held(audience: str, names: tuple[tuple[str, str], ...]) -> tuple:
    """The example's answer when a holding anyone may come to is tagged `audience`; the class's own stays with its class."""
    return (
        *_EXAMPLE_ANSWER[:2],
        ("#/texts/45", "The Watch-House", "some", (("#/texts/46", "warden"),)),
        _EXAMPLE_ANSWER[2],
        ("#/texts/60", "Keeping a Toll-House", audience, names),
        _EXAMPLE_ANSWER[3],
    )


@dataclass(frozen=True)
class AudienceList:
    """A list of audiences a run is made with: each word and what the prompt
    says of it, the words a name may stand on, a sentence for a case the
    list would leave two places, and what the prompt's example shows. Every
    list here is proposed and none is ruled (D91, D95). A list has its own
    prompt version, so its runs are kept apart from another list's."""

    name: str
    audiences: tuple[tuple[str, str], ...]
    takes_names: tuple[str, ...] = ("some",)
    names_of: str = _NAMES_OF
    rule: str = ""
    example: tuple = _EXAMPLE
    answer: tuple = _EXAMPLE_ANSWER

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(word for word, _ in self.audiences)


TRIALLED = AudienceList("trialled", (("all", _ALL), ("some", _SOME), ("judge", _JUDGE)))
"""The list of D91, which the first runs were made with."""

_HOLDER_NAME = (("#/texts/61", "toll-keeper"),)
_OWN_STAYS = "What a class alone gains stays with that class under some, also when it is such a thing."

LISTS: dict[str, AudienceList] = {
    chosen.name: chosen
    for chosen in (
        TRIALLED,
        # The three ways D94 names to give a rule for whoever holds a thing one place. Written knowing the pages they are tried on.
        AudienceList(
            "holder",
            (
                ("all", _ALL),
                (
                    "some",
                    "rules that matter only to those who play or are a certain thing: one class or calling, one people, "
                    "the casters of one kind of magic, those who know one skill, spell, or power.",
                ),
                (
                    "holder",
                    f"rules that come into use only once a character holds a thing that a character of any class may come to hold, such as {_HELD}: "
                    "what it takes to gain, keep, and run it, and what it brings.",
                ),
                ("judge", _JUDGE),
            ),
            takes_names=("some", "holder"),
            names_of=_NAMES_OF + ", the word for whoever holds the thing",
            rule="A rule for whoever holds such a thing is holder: not all, though anyone may come to hold it, and not some, since no class is needed. "
            + _OWN_STAYS,
            example=_EXAMPLE_HELD,
            answer=_answer_held("holder", _HOLDER_NAME),
        ),
        AudienceList(
            "holder-some",
            TRIALLED.audiences,
            names_of=_NAMES_OF + ", the word for whoever holds the thing",
            rule=f"A rule that comes into use only once a character holds a thing that a character of any class may come to hold, such as {_HELD}, "
            "is some: not all, though anyone may come to hold it. It is for whoever holds the thing, and is named by the word the section prints for that holder.",
            example=_EXAMPLE_HELD,
            answer=_answer_held("some", _HOLDER_NAME),
        ),
        AudienceList(
            "holder-all",
            TRIALLED.audiences,
            rule=f"A rule for a thing that a character of any class may come to hold, such as {_HELD}, is all: not some, since no class is needed to hold it. "
            + _OWN_STAYS,
            example=_EXAMPLE_HELD,
            answer=_answer_held("all", ()),
        ),
    )
}


def _example_request(chosen: AudienceList = TRIALLED) -> PageRequest:
    blocks = tuple(_example_block(n, page, i, label, text) for n, (page, i, label, _, text) in enumerate(chosen.example))
    before = tuple(_example_block(n, page, i, label, text) for n, (page, i, label, text) in enumerate(_EXAMPLE_BEFORE))
    cues = {i: cue for _, i, _, cue, _ in chosen.example if cue}
    return PageRequest(request_id=request_id("example", 3), book="example", page=5, blocks=blocks, context_before=before, cues=cues)


def _example_lines(chosen: AudienceList = TRIALLED) -> str:
    out = []
    for heading, words, audience, names in chosen.answer:
        named = "; named: " + ", ".join(f"{quote} (in {block})" for block, quote in names) if names else ""
        out.append(f"{heading}: {words}: {audience}{named}")
    return "\n".join(out)


def _listed(words: Sequence[str], joiner: str) -> str:
    return f" {joiner} ".join(words)


def system_prompt(chosen: AudienceList = TRIALLED) -> str:
    """The system prompt for a run made with `chosen`."""
    audiences = "\n\n".join(f"{word}: {said}" for word, said in chosen.audiences)
    rule = f"\n\n{chosen.rule}" if chosen.rule else ""
    unnamed = [word for word in chosen.words if word not in chosen.takes_names]
    return f"""\
You are the audience step of a pipeline that indexes a tabletop roleplaying rulebook. You are given sections of the book in reading order, each a heading with an id and the text that stands under it. For each section you say whom at the table its rules are for, and you point at the words in it that name them. You never judge, rate, summarise, or correct. Separate code looks up every heading you cite and looks for every name in the block you cite; an id that is not in the message, or words that are not printed there, are discarded.

The user message may open with the headings that stand before these sections, to show where in the book they are; nothing in that part can be reported. Then come the sections. In a section a heading carries an id and its page, a block is text or a table under it, and a line is a smaller heading or a label inside the section. A long table is shown by its first rows.

Report by calling the {TOOL_NAME} tool exactly once. Each entry is the id of one section's heading, that heading's words, an audience, and the names.

The audiences:

{audiences}

Choose by whom the rules are for, not by who is mentioned. A section of several kinds takes the audience most of its rules are for.{rule}

named: for a section tagged {_listed(chosen.takes_names, "or")}, the words printed in it that name those it is for: {chosen.names_of}. Quote each name alone, as short as it is printed, once, with the id of the block it is copied from: the section's heading or a block or line of that same section. A section may print several such names. When the section prints no name for those it is for, give none; never take a name from another section or from the headings before. For {_listed(unnamed, "and")} give no names.

A heading with nothing under it before the next heading is a title over what follows: do not report it. A section that states no rule for anyone, such as a story, a picture's credit, or a list of names, is not reported either. Leaving a section out is correct whenever you cannot say whom it is for.

An example with invented words. For the message

{render(_example_request(chosen))}

the entries are:
{_example_lines(chosen)}

Copy each heading's words and each name character for character from the block whose id you cite. Never invent an id."""


SYSTEM_PROMPT = system_prompt()
"""The prompt of the list first trialled."""


# --------------------------------------------------------------------------
# Tool schema: derived from RunAudiences, never hand-copied
# --------------------------------------------------------------------------


def tool_schema(chosen: AudienceList = TRIALLED) -> dict:
    """The JSON schema of the tool's input: `RunAudiences`, cleaned, offering
    the words of `chosen`. Raises `prompt.SchemaError` if it would carry a
    verdict-like field."""
    raw = RunAudiences.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    if chosen is not TRIALLED:
        entry = schema["properties"]["audiences"]["items"]["properties"]
        entry["audience"]["enum"] = list(chosen.words)
        ticked = [f"`{word}`" for word in chosen.words]
        named = [t for t, word in zip(ticked, chosen.words) if word in chosen.takes_names]
        unnamed = [t for t, word in zip(ticked, chosen.words) if word not in chosen.takes_names]
        entry["named"]["description"] = (
            f"For {_listed(named, 'and')}: each name the section prints for those it is for. "
            f"Empty for {_listed(unnamed, 'and')}, and when the section prints no such name."
        )
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"audience schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition(chosen: AudienceList = TRIALLED) -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema(chosen)}


def compute_version(system_prompt: str, tool: dict, rendered: Iterable[str]) -> str:
    material = json.dumps(
        {"system": system_prompt, "tool": tool, "rendered": list(rendered)},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def _probe_requests(chosen: AudienceList = TRIALLED) -> tuple[PageRequest, ...]:
    """Fixed synthetic requests through every branch of `render`: headings
    before the run and none, a line, a table cut at its rows, a table that
    opens a section, a character that is not text."""
    example = _example_request(chosen)
    named = _example_block(20, 11, "#/tables/9", "table", "Mistfall | Reach: 3 spans\n" + "\n".join(f"{n} | {n + 1}" for n in range(TABLE_ROWS + 2)))
    garbled = _example_block(21, 11, "#/texts/90", "text", chr(0x8D) + " A warden adrift" + chr(0xFFFD) * 4 + "sinks")
    second = PageRequest(
        request_id=request_id("probe", 9), book="probe", page=11, blocks=(named, garbled), cues={named.id: "heading"}
    )
    return (example, second)


def version(chosen: AudienceList = TRIALLED) -> str:
    """The prompt version of a run made with `chosen`. Changes whenever the
    system prompt, the rendering, or the tool changes, so every list has its
    own. Stored audience responses are keyed by it."""
    return compute_version(system_prompt(chosen), tool_definition(chosen), (render(r) for r in _probe_requests(chosen)))


PROMPT_VERSION = version()
"""The version of the list first trialled."""


def spec(chosen: AudienceList = TRIALLED):
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(system_prompt(chosen), TOOL_NAME, lambda: tool_definition(chosen), render, version(chosen))


def bound(chosen: AudienceList):
    """This module as `modeltasks.plan` takes a kind of request, for a run made with `chosen`."""
    from types import SimpleNamespace

    return SimpleNamespace(
        DEFAULT_MAX_TOKENS=DEFAULT_MAX_TOKENS,
        spec=lambda: spec(chosen),
        build_requests=build_requests,
        leave_out=leave_out,
        render_local=render_local,
        verify_all=lambda requests, raws: verify_all(requests, raws, chosen),
        render_summary=lambda pages: render_summary(pages, chosen),
        packing=packing,
        render_packing=render_packing,
        PACKING_NOT_CHECKED=PACKING_NOT_CHECKED,
    )


# --------------------------------------------------------------------------
# Verification: every heading looked up again, every name found again
# --------------------------------------------------------------------------


def _is_heading_quote(block: Block, quote: str) -> bool:
    """Whether `quote` is the heading's words. For a table that opens a
    section it may be the first words of the opening cell, whole words in
    order: the layout sometimes draws a level or a field into the cell of
    the name."""
    words = heading_words(block)
    if quote == words:
        return True
    return block.label == "table" and bool(quote) and words.startswith(quote + " ")


def verify(request: PageRequest, raw: RawTagResult, chosen: AudienceList = TRIALLED) -> AudiencePage:
    """Re-execute one response against the request it answers, for a run
    made with the list `chosen`.

    A tag is kept only when its audience is a word of that list, its id is a
    section heading of the request, and its quote is that heading's words.
    An audience outside the list is dropped and counted, never read as one
    of the list's; an unknown id is dropped and never
    repaired; so is the id of a block that is no section heading, and a
    second tag on a heading already tagged: the first stands. A name is kept
    only on a tag the list takes names on (`some`, in the list first
    trialled), when its block stands in the tagged section and
    its words are printed there as whole words, at most `NAME_MAX_WORDS` of
    them; the first printing is the one marked. A name that fails leaves its
    tag standing."""
    held = by_heading(request)
    base = {
        "request_id": request.request_id,
        "page": request.page,
        "model": raw.model,
        "shown": len(held),
        "empty": sum(1 for members in held.values() if _holds_nothing(members)),
    }
    if raw.error is not None or raw.payload is None:
        return AudiencePage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("audiences")
    if not isinstance(listed, list):
        return AudiencePage(**base, error="schema_invalid")
    known = {b.id for b in request.blocks}
    dropped: Counter[str] = Counter()
    names_dropped: Counter[str] = Counter()
    kept: dict[str, AudienceTag] = {}
    for item in listed:
        # The names are read one by one below: a name of the wrong shape must not cost the tag it stands on.
        named = item.get("named", []) if isinstance(item, dict) else []
        try:
            claim = LocatedAudience.model_validate({k: v for k, v in item.items() if k != "named"} if isinstance(item, dict) else item)
        except ValidationError:
            dropped["malformed"] += 1
            continue
        if claim.audience not in chosen.words:
            dropped["not_in_list"] += 1
            continue
        if claim.block_id not in known:
            dropped["unknown_block_id"] += 1
            continue
        members = held.get(claim.block_id)
        if members is None:
            dropped["not_a_heading"] += 1
            continue
        quote = textnorm.clean(claim.quote)
        if not any(ch.isalnum() for ch in quote):
            dropped["empty_quote"] += 1
            continue
        if not _is_heading_quote(members[0], quote):
            dropped["quote_not_found"] += 1
            continue
        if claim.block_id in kept:
            dropped["repeated"] += 1
            continue
        kept[claim.block_id] = AudienceTag(
            heading_id=claim.block_id,
            audience=claim.audience,
            names=_names(claim.audience in chosen.takes_names, named, members, known, names_dropped),
        )
    order = {heading: n for n, heading in enumerate(held, start=1)}
    tags = tuple(sorted(kept.values(), key=lambda t: order[t.heading_id]))
    return AudiencePage(
        **base,
        tags=tags,
        last_at=max((order[t.heading_id] for t in tags), default=0),
        claimed=len(listed),
        dropped=dict(sorted(dropped.items())),
        names_dropped=dict(sorted(names_dropped.items())),
    )


def _names(takes: bool, named: object, members: Sequence[Block], known: set[str], dropped: Counter[str]) -> tuple[AudienceName, ...]:
    """The names of one kept tag, each as the response gave it and not yet
    validated: read one by one, so one of the wrong shape is dropped alone.
    `takes` is whether the tag's audience is one a name may stand on; where
    it is not, a name is dropped under the reason first given to it, `not_for_some`."""
    if not isinstance(named, list):
        dropped["malformed"] += 1
        return ()
    texts = {b.id: textnorm.clean(b.text) for b in members}
    out: list[AudienceName] = []
    seen: set[str] = set()
    for item in named:
        try:
            name = LocatedName.model_validate(item)
        except ValidationError:
            dropped["malformed"] += 1
            continue
        if not takes:
            dropped["not_for_some"] += 1
            continue
        if name.block_id not in known:
            dropped["unknown_block_id"] += 1
            continue
        text = texts.get(name.block_id)
        if text is None:
            dropped["outside_section"] += 1
            continue
        quote = textnorm.clean(name.quote)
        words = len(_WORD.findall(quote))
        if not words:
            dropped["empty"] += 1
            continue
        if words > NAME_MAX_WORDS:
            dropped["too_long"] += 1
            continue
        found = modelparts.printings(text, quote)
        if not found:
            dropped["not_found"] += 1
            continue
        key = textnorm.fold(quote)
        if key in seen:
            dropped["repeated"] += 1
            continue
        seen.add(key)
        out.append(AudienceName(block_id=name.block_id, start=found[0], end=found[0] + len(quote)))
    return tuple(out)


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult], chosen: AudienceList = TRIALLED) -> tuple[AudiencePage, ...]:
    """One verified page per request. A response for an id no request has is
    left out; a request with no response is an error page."""
    by_id = {raw.request_id: raw for raw in raws}
    out = []
    for request in requests:
        raw = by_id.get(request.request_id)
        if raw is None:
            held = by_heading(request)
            out.append(
                AudiencePage(
                    request_id=request.request_id,
                    page=request.page,
                    model="",
                    shown=len(held),
                    empty=sum(1 for members in held.values() if _holds_nothing(members)),
                    error="no stored response",
                )
            )
        else:
            out.append(verify(request, raw, chosen))
    return tuple(out)


def name_words(requests: Sequence[PageRequest], pages: Sequence[AudiencePage]) -> dict[str, tuple[str, ...]]:
    """Heading id -> the words of each verified name of its tag, as printed.
    Read back from the stored requests, so nothing is restated."""
    texts = {b.id: textnorm.clean(b.text) for r in requests for b in r.blocks}
    return {
        tag.heading_id: tuple(texts[n.block_id][n.start : n.end] for n in tag.names)
        for page in pages
        for tag in page.tags
        if tag.names
    }


def stops_early(page: AudiencePage) -> bool:
    """Whether a request's answers end well before its sections do
    (`REACH_SHARE`). Not an error: sections with nothing to tag give the same."""
    full = page.shown - page.empty
    return page.error is None and full >= REACH_MIN_SHOWN and page.last_at < page.shown * REACH_SHARE


# --------------------------------------------------------------------------
# Does an audience follow the request a section was packed into?
# --------------------------------------------------------------------------

PACKED_MIN_TAGS = 3
"""A request of fewer tags than this says nothing by giving one audience throughout."""


@dataclass(frozen=True)
class Packing:
    """Changes of audience between neighbouring tagged sections, counted
    where the two stand in one request and where a request ends between
    them. The two totals are of unlike pairs, many inside a request of short
    sections against one at each end, so they are not compared with each
    other. The comparison is `matched`: at a request's end, the pair just
    before it, the pair across it, and the pair just after it stand at one
    place in the book, and more change across the end than beside it is the
    packing's. A count to look at: nothing here says which of two neighbours
    is right, and a run whose every request gives one audience may be a book
    whose stretches are each for one audience."""

    inside: int
    inside_changes: int
    across: int
    across_changes: int
    filled: int  # requests of `PACKED_MIN_TAGS` tags or more
    uniform: int  # of `filled`: every tag gives the same audience
    matched: int = 0  # request ends with a tagged pair just before, across, and just after
    matched_before: int = 0  # of `matched`: the last two sections of the request that ends differ
    matched_across: int = 0
    matched_after: int = 0  # of `matched`: the first two sections of the request that begins differ


def _ordinal(request_id: str) -> int | None:
    """The place in the book of a request's first section, read from its id."""
    tail = request_id.rpartition("-a")[2]
    return int(tail) if tail.isdigit() else None


def packing(requests: Sequence[PageRequest], pages: Sequence[AudiencePage]) -> Packing:
    """Count the changes of audience in a run, from its stored requests and
    its verified pages. Two sections are neighbours when both are tagged and
    no section stands between them: next to each other in one request, or
    the last of one request and the first of the request that begins at the
    book's next section. A section left untagged, a title with nothing under
    it among them, parts the two beside it, and so does a request that came
    back as an error. Where sections were left out of a request the place
    after its last one is not known, and the pair at its end is not counted."""
    answered = {p.request_id for p in pages if p.error is None}
    tags = {t.heading_id: t.audience for p in pages if p.error is None for t in p.tags}
    inside = inside_changes = across = across_changes = filled = uniform = 0
    matched = matched_before = matched_across = matched_after = 0
    before: tuple[int, list[str | None]] | None = None  # the place after the request before, and that request's audiences
    for request in requests:
        given = [tags.get(h) for h in by_heading(request)]
        first = _ordinal(request.request_id)
        if request.request_id not in answered or not given or first is None:
            before = None
            continue
        for a, b in zip(given, given[1:]):
            if a and b:
                inside += 1
                inside_changes += a != b
        if before and before[0] == first and before[1][-1] and given[0]:
            ended = before[1]
            across += 1
            across_changes += ended[-1] != given[0]
            if len(ended) > 1 and ended[-2] and len(given) > 1 and given[1]:
                matched += 1
                matched_before += ended[-2] != ended[-1]
                matched_across += ended[-1] != given[0]
                matched_after += given[0] != given[1]
        kept = [a for a in given if a]
        if len(kept) >= PACKED_MIN_TAGS:
            filled += 1
            uniform += len(set(kept)) == 1
        before = (first + len(given), given)
    return Packing(
        inside, inside_changes, across, across_changes, filled, uniform, matched, matched_before, matched_across, matched_after
    )


PACKING_NOT_CHECKED = (
    "not checked: whether any one change where a request ends is the book's or the packing's; "
    "the same sections packed otherwise and compared would tell"
)


def render_packing(found: Packing, name: str = "") -> str:
    """Two lines of counts, for the run `name` when two are printed together."""
    who = name + ": " if name else ""
    return (
        f"packing   {who}of {found.inside} neighbouring tagged section(s) in one request, "
        f"{found.inside_changes} change audience; of {found.across} a request ends between, {found.across_changes} do; "
        f"{found.uniform} of {found.filled} request(s) of {PACKED_MIN_TAGS} or more tags give one audience throughout\n"
        f"packing   {who}at the {found.matched} request end(s) with a tagged pair on each side: "
        f"{found.matched_before} change just before the end, {found.matched_across} across it, {found.matched_after} just after"
    )


# --------------------------------------------------------------------------
# Two runs side by side
# --------------------------------------------------------------------------

UNTAGGED = "-"
"""How a heading a run was shown and did not tag is written in a comparison."""


@dataclass(frozen=True)
class Agreement:
    """What two runs say of the headings both were shown. A count to look at:
    two readers that agree may both be wrong, and nothing here says which of
    two that differ is right."""

    shown: int
    pairs: dict[tuple[str, str], int]  # (first run's audience, second run's) -> headings; UNTAGGED for none
    both_some: int  # both give the same audience, one a name may stand on: `some`, in the list first trialled
    share_name: int  # of `both_some`: a name of one is a name of the other, or begins with it
    neither_names: int  # of `both_some`: neither run kept a name
    named: tuple[str, ...] = ("some",)  # the audiences a name may stand on in either run's list

    @property
    def tagged_by_both(self) -> int:
        return sum(n for (a, b), n in self.pairs.items() if UNTAGGED not in (a, b))

    @property
    def same(self) -> int:
        return sum(n for (a, b), n in self.pairs.items() if a == b != UNTAGGED)


def _alike(first: Iterable[str], second: Iterable[str]) -> bool:
    """Whether a name of one run is a name of the other. Folded, and one may
    begin with the other, so a name and its plural are one name."""
    a, b = [textnorm.fold(n) for n in first], [textnorm.fold(n) for n in second]
    return any(x and y and (x.startswith(y) or y.startswith(x)) for x in a for y in b)


def agree(
    first: tuple[Sequence[PageRequest], Sequence[AudiencePage]],
    second: tuple[Sequence[PageRequest], Sequence[AudiencePage]],
    named: Sequence[str] = ("some",),
) -> Agreement:
    """Compare two runs, each its stored requests and its verified pages, on
    the headings both were shown in a request that came back without an
    error. The runs may be of two lists of audiences: an audience one list
    has and the other lacks then shows as a pair that differs. `named` is the
    audiences a name may stand on in either list."""

    def read(run):
        requests, pages = run
        answered = {p.request_id for p in pages if p.error is None}
        shown = [h for r in requests if r.request_id in answered for h in by_heading(r)]
        return shown, {t.heading_id: t.audience for p in pages for t in p.tags}, name_words(requests, pages)

    shown_a, tags_a, names_a = read(first)
    shown_b, tags_b, names_b = read(second)
    both = [h for h in shown_a if h in set(shown_b)]
    pairs = Counter((tags_a.get(h, UNTAGGED), tags_b.get(h, UNTAGGED)) for h in both)
    some = [h for h in both if tags_a.get(h) == tags_b.get(h) and tags_a.get(h) in named]
    return Agreement(
        shown=len(both),
        pairs=dict(sorted(pairs.items())),
        both_some=len(some),
        share_name=sum(1 for h in some if _alike(names_a.get(h, ()), names_b.get(h, ()))),
        neither_names=sum(1 for h in some if not names_a.get(h) and not names_b.get(h)),
        named=tuple(named),
    )


def render_agreement(found: Agreement, first: str, second: str) -> str:
    """Counts only."""
    of = found.named[0] if len(found.named) == 1 else "the same of " + _listed(found.named, "or")
    wide = max([5, *(len(word) for pair in found.pairs for word in pair)])
    lines = [
        f"headings  {found.shown} shown to both runs; {found.tagged_by_both} tagged by both, {found.same} of them with the same audience",
        *(f"  {first} {a:<{wide}} {second} {b:<{wide}} {n}" for (a, b), n in found.pairs.items()),
        f"names     of {found.both_some} heading(s) both tag {of}: {found.share_name} share a name, "
        f"{found.neither_names} have no name from either, {found.both_some - found.share_name - found.neither_names} share none",
        "not checked: which of two runs that differ is right, and whether two that agree are",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Reports: counts and ids only
# --------------------------------------------------------------------------


def render_local(cal: Calibration, requests: Sequence[PageRequest]) -> str:
    """What the requests hold, with no word of them."""
    held = [members for r in requests for members in by_heading(r).values()]
    every = sections(cal)
    sizes = sorted(len(render(r)) for r in requests)
    return "\n".join(
        [
            f"sections  {len(held)} of the book's {len(every)} headed section(s) in {len(requests)} request(s); "
            f"{sum(1 for m in held if m[0].label == 'table')} opened by a table ruled to open with a name, "
            f"{sum(1 for m in held if _holds_nothing(m))} a heading with nothing under it",
            f"blocks    {sum(len(m) - 1 for m in held)} under those headings, "
            f"{sum(1 for r in requests for c in r.cues.values() if c == 'label')} of them body-size lines shown as lines; "
            f"{unheaded(cal)} block(s) before the book's first heading are in no section and in no request",
            f"requests  largest {sizes[-1] if sizes else 0} characters, median {sizes[len(sizes) // 2] if sizes else 0}; "
            f"a section is never cut, so one larger than {RUN_CHARS} is a request by itself",
        ]
    )


def render_summary(pages: Sequence[AudiencePage], chosen: AudienceList = TRIALLED) -> str:
    """Counts only: what was shown, claimed, kept, and dropped, and why."""
    of = _listed(chosen.takes_names, "or")
    dropped: Counter[str] = Counter()
    names_dropped: Counter[str] = Counter()
    for page in pages:
        dropped.update(page.dropped)
        names_dropped.update(page.names_dropped)
    answered = [p for p in pages if p.error is None]
    tags = [t for p in answered for t in p.tags]
    audiences = Counter(t.audience for t in tags)
    some = [t for t in tags if t.audience in chosen.takes_names]
    shown = sum(p.shown for p in answered)
    empty = sum(p.empty for p in answered)
    lines = [
        f"requests  {len(pages)}, {len(pages) - len(answered)} with errors, {sum(1 for p in answered if stops_early(p))} whose answers stop early",
        f"headings  {shown} shown in the answered requests, {empty} of them with nothing under them; "
        f"{sum(p.claimed for p in answered)} claimed, {len(tags)} tagged, {shown - len(tags)} untagged",
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "none"),
        "audiences " + (", ".join(f"{n} {a}" for a, n in sorted(audiences.items())) or "none"),
        f"names     {sum(len(t.names) for t in some)} kept on {sum(1 for t in some if t.names)} of {len(some)} tag(s) of {of}; "
        f"{sum(1 for t in some if not t.names)} tag(s) of {of} name no one; dropped: "
        + (", ".join(f"{n} {why}" for why, n in sorted(names_dropped.items())) or "none"),
        "not checked: whether an audience is right, and whether a name names whom the section is for",
    ]
    lines.extend(f"  {p.request_id} error: {p.error}" for p in pages if p.error)
    return "\n".join(lines)
