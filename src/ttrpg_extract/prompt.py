"""The request stage: what one page looks like to the tagger.

Everything the model is shown or allowed to say is defined here: the system
prompt, the rendering of a page, and the schema of the one tool it must call.
`PROMPT_VERSION` is a hash of those three, so stored tags can never be read
back under a prompt that has since changed.

The model is a prep tier. It locates definitions and uses of mechanics and
cites block ids and exact quotes; `verify.py` re-executes every claim. Nothing
here asks the model for a verdict, and `tool_schema` refuses to build a schema
that could carry one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from . import openings, textnorm
from .calibration import Calibration
from .models import BBox, Block, PageRequest, PageTags, Span, Window

CONTEXT_BLOCKS = 2
"""How many flow blocks of the previous page a request carries as context
when the window is fixed, and the least it carries when it is not."""

WINDOW_BACK_MAX = 8
"""Most blocks a passage window shows before the page: the opening of the
passage in progress, then the blocks nearest the page."""

WINDOW_SEARCH = 40
"""How far back, in flow blocks, a passage window looks for that opening."""

WINDOW_AHEAD_MAX = 3
"""Most blocks a passage window shows after the page."""

TOOL_NAME = "record_page_tags"
TOOL_DESCRIPTION = (
    "Record where this page defines game mechanics and where it uses them. "
    "Call it exactly once per page, with empty lists when the page has nothing to report."
)

VERSION_PREFIX = "tag1"
"""Human-readable part of PROMPT_VERSION. Bump it only to mark a redesign;
the hash that follows already changes with every edit."""


# --------------------------------------------------------------------------
# System prompt: identical for every request, so it can be cached
# --------------------------------------------------------------------------

SYSTEM_PROMPT = f"""\
You are the locating step of a pipeline that indexes the game mechanics in a tabletop roleplaying rulebook. Given one page, you point at where mechanics are defined and where they are used. You never judge, rate, summarise, or correct. Separate code re-checks every block id and every quote you give against the page and drops whatever does not match exactly, so a precise citation is the only useful output and leaving something out costs nothing.

The user message has three sections. <citable> holds this page's blocks in reading order, each with an id and a layout label. <context> holds what comes just before this page and <next> holds what comes just after it; they are there only so you can recognise text that carries over the page edge, their blocks have no ids, and you must never cite or quote them. Either may be empty or not shown.

Some citable blocks carry a `cue`. A cue is found by rule from the layout, not by reading: cue="heading" is a heading with text under it, and cue="label" is a paragraph or list item that opens with a short label and a colon. A cue marks a place where something begins. It is a place to look, not a finding: consider each cued block in turn, report the passage it opens as a definition when that passage states what a mechanic is or how it works, and otherwise give the block its role if one applies or leave it out. Definitions that begin at a block without a cue are reported in the same way.

Report by calling the {TOOL_NAME} tool exactly once.

definitions: each passage where the book states what a mechanic is or how it works, such as a rule, a procedure, an ability, a condition, or an item's game effect. `term` is the mechanic's name as printed. `block_ids` are the citable blocks that make up the passage, in reading order, starting with its heading when it has one. `kind` is "mechanic" unless the passage is a lookup table ("table"), a block of game statistics for a creature or character ("stat_block"), or a boxed aside ("sidebar").

instances: each place a mechanic is used or referred to by name outside its own definition.

block_roles: what a block is, wherever one of these applies: definition, example, note, sidebar, caption, table, stat_block. Give worked examples and notes their own role even when they sit inside a definition, so that they attach to their mechanic and do not end it. Leave out blocks that are none of these.

Every id you give must be copied from <citable>. Every `quote` is a short run of consecutive words, about five to fifteen, copied character for character from the block it cites; for a definition that is the first block in `block_ids`. Never paraphrase, tidy, or join text from two blocks.

A definition can cross the edge of the page. When one is still unfinished where the page ends, set `continues`; when <next> is shown, it tells you whether the text runs on. When the page opens with the rest of a definition that began earlier, report that remainder as a definition with `continued_from_previous` set; use the term shown in <context>, or the remainder's own opening words when the term is not visible.

A lookup table is ONE definition of kind "table" that cites the table block, plus its title or caption block when there is one. Never report its rows or cells as separate definitions or instances.

A gap is a correct outcome. When a page defines nothing, or you are unsure that a passage is a mechanic, leave it out and send empty lists. Never invent a term, an id, or a quote."""


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def _passage_before(flow: tuple[Block, ...], first: int, marks: dict[str, str]) -> tuple[tuple[Block, ...], int]:
    """(context, elided) for a passage window: from the opening of what was
    in progress when the page began up to the page.

    The opening is the nearest heading cue before the page, or the nearest
    label cue when no heading is within `WINDOW_SEARCH` blocks. A run-in item
    under a heading is therefore shown with the heading it sits under. When
    the run is longer than `WINDOW_BACK_MAX`, the opening and the blocks
    nearest the page are kept and the count left out is returned. With no
    opening in reach, the window is the fixed one."""
    start = label = None
    for j in range(first - 1, max(first - 1 - WINDOW_SEARCH, -1), -1):
        mark = marks.get(flow[j].id)
        if mark == "heading":
            start = j
            break
        if mark == "label" and label is None:
            label = j
    if start is None:
        start = label
    if start is None:
        return tuple(flow[max(0, first - CONTEXT_BLOCKS) : first]), 0
    run = flow[start:first]
    if len(run) <= WINDOW_BACK_MAX:
        return tuple(run), 0
    return (run[0], *run[-(WINDOW_BACK_MAX - 1) :]), len(run) - WINDOW_BACK_MAX


def _passage_after(flow: tuple[Block, ...], end: int, marks: dict[str, str]) -> tuple[Block, ...]:
    """What follows the page, up to and including the first opening, and at
    most `WINDOW_AHEAD_MAX` blocks: enough to see whether the text runs on."""
    shown: list[Block] = []
    for block in flow[end : end + WINDOW_AHEAD_MAX]:
        shown.append(block)
        if block.id in marks:
            break
    return tuple(shown)


def build_requests(
    cal: Calibration,
    pages: Iterable[int] | None = None,
    *,
    cues: bool = False,
    window: Window = "fixed",
) -> tuple[PageRequest, ...]:
    """One request per page that has citable blocks, in page order.

    Citable blocks are the page's flow blocks. Context comes from the flow
    around the page whether or not those pages are themselves requested, so a
    restricted build yields the same requests as the full build for the pages
    it names.

    `window="fixed"` shows the last `CONTEXT_BLOCKS` flow blocks of the page
    before and nothing after. `window="passage"` sizes the context by the
    layout: before the page, the passage that was in progress (see
    `_passage_before`); after it, the start of what follows (see
    `_passage_after`).

    `cues=True` marks each citable block the layout shows as an opening
    (`openings.cues`).
    """
    flow = cal.flow
    by_page: dict[int, list[Block]] = {}
    for block in flow:
        by_page.setdefault(block.page, []).append(block)
    wanted = None if pages is None else frozenset(pages)
    book = cal.book.book
    marks = openings.cues(cal) if cues or window == "passage" else {}
    requests = []
    for page in sorted(by_page):
        if wanted is not None and page not in wanted:
            continue
        blocks = by_page[page]
        before, elided, after = tuple(by_page.get(page - 1, ())[-CONTEXT_BLOCKS:]), 0, ()
        if window == "passage":
            before, elided = _passage_before(flow, cal.flow_index[blocks[0].id], marks)
            after = _passage_after(flow, cal.flow_index[blocks[-1].id] + 1, marks)
        requests.append(
            PageRequest(
                request_id=f"{book}-p{page:04d}",
                book=book,
                page=page,
                blocks=tuple(blocks),
                context_before=before,
                context_elided=elided,
                context_after=after,
                window=window,
                cues={b.id: marks[b.id] for b in blocks if b.id in marks} if cues else {},
            )
        )
    return tuple(requests)


# --------------------------------------------------------------------------
# Rendering: the user message
# --------------------------------------------------------------------------

_CONTEXT_NOTE = "What comes just before this page. NOT citable: these blocks have no ids. Never cite or quote them."
_CITABLE_NOTE = "This page, in reading order. Cite only these ids."
_NEXT_NOTE = "What comes just after this page. NOT citable: these blocks have no ids. Never cite or quote them."
_NO_CONTEXT = "(no text before this page)"
_NO_NEXT = "(no text after this page)"
_NEXT_NOT_SHOWN = "(not shown)"


def _render_block(block: Block, *, citable: bool, cue: str | None = None) -> str:
    # Text is passed through as extracted, so a quote is copyable character
    # for character: nothing is escaped, trimmed, or re-wrapped. The one
    # exception is a character that is not text (textnorm.readable), which
    # the model is never shown.
    if citable:
        mark = f' cue="{cue}"' if cue else ""
        head = f'<block id="{block.id}" label="{block.label}"{mark}>'
    else:
        head = f'<block label="{block.label}">'
    return f"{head}\n{textnorm.readable(block.text)}\n</block>"


def render(request: PageRequest) -> str:
    """The user message for one page. Deterministic.

    Context blocks, before and after, are rendered without their ids. The
    model is told they are not citable, and it also has nothing to cite them
    with. A fixed window shows nothing after the page and says so.
    """
    context = [_render_block(b, citable=False) for b in request.context_before] or [_NO_CONTEXT]
    if request.context_elided:
        context.insert(1, f"({request.context_elided} block(s) between these are not shown)")
    citable = [_render_block(b, citable=True, cue=request.cues.get(b.id)) for b in request.blocks]
    if request.window == "fixed":
        after = [_NEXT_NOT_SHOWN]
    else:
        after = [_render_block(b, citable=False) for b in request.context_after] or [_NO_NEXT]
    return "\n".join(
        [
            f'<context note="{_CONTEXT_NOTE}">',
            *context,
            "</context>",
            "",
            f'<citable note="{_CITABLE_NOTE}">',
            *citable,
            "</citable>",
            "",
            f'<next note="{_NEXT_NOTE}">',
            *after,
            "</next>",
        ]
    )


# --------------------------------------------------------------------------
# Tool schema: derived from PageTags, never hand-copied
# --------------------------------------------------------------------------

# Keywords the cleaned schema may contain. All are in the subset the API
# documents for tool input schemas, including strict ones. A keyword outside
# this set means models.py grew a shape this module has not been taught, and
# that is an error here rather than a rejected batch a day later.
SCHEMA_KEYWORDS = frozenset(
    {"type", "properties", "required", "items", "enum", "const", "anyOf", "description", "default", "additionalProperties"}
)

# Property-name tokens that would let the model judge instead of locate.
VERDICT_TOKENS = frozenset(
    {
        "verdict", "valid", "invalid", "validity", "pass", "passed", "passes", "fail", "failed", "fails",
        "correct", "incorrect", "correctness", "confidence", "confident", "score", "certainty", "certain",
        "judgment", "judgement", "approved", "rejected", "accept", "accepted", "ok",
    }
)  # fmt: skip


class SchemaError(ValueError):
    """PageTags produced a schema the tagger tool must not or cannot carry."""


def _clean(node: dict, defs: dict, resolving: tuple[str, ...] = ()) -> dict:
    """One schema node with references inlined, titles dropped, and every
    object closed to unknown properties."""
    if "$ref" in node:
        name = node["$ref"].removeprefix("#/$defs/")
        if name not in defs:
            raise SchemaError(f"unresolvable schema reference {node['$ref']!r}")
        if name in resolving:
            raise SchemaError(f"recursive schema reference {name!r}")
        merged = {**defs[name], **{k: v for k, v in node.items() if k != "$ref"}}
        return _clean(merged, defs, (*resolving, name))

    out: dict = {}
    for key, value in node.items():
        if key in ("title", "$defs"):
            continue
        if key not in SCHEMA_KEYWORDS:
            raise SchemaError(f"schema keyword {key!r} is not one this module knows the API accepts")
        if key == "properties":
            out[key] = {name: _clean(sub, defs, resolving) for name, sub in value.items()}
        elif key == "items":
            out[key] = _clean(value, defs, resolving)
        elif key == "anyOf":
            out[key] = [_clean(sub, defs, resolving) for sub in value]
        else:
            out[key] = value
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def property_names(schema: dict) -> tuple[str, ...]:
    """Every property name anywhere in a cleaned schema, in document order."""
    names: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for name, sub in node.get("properties", {}).items():
                names.append(name)
                walk(sub)
            walk(node.get("items"))
            for sub in node.get("anyOf", ()):
                walk(sub)

    walk(schema)
    return tuple(names)


def verdict_fields(schema: dict) -> tuple[str, ...]:
    """Property names that read as a verdict. Matching is on whole
    underscore-separated tokens, so `passage` is not `pass`."""
    return tuple(n for n in property_names(schema) if VERDICT_TOKENS.intersection(n.lower().split("_")))


def tool_schema() -> dict:
    """The JSON schema of the tagger tool's input: `PageTags`, cleaned.

    Raises `SchemaError` if the result would carry a verdict-like field
    (CLAUDE.md hard rule; DECISIONS D2).
    """
    raw = PageTags.model_json_schema()
    schema = _clean(raw, raw.get("$defs", {}))
    judged = verdict_fields(schema)
    if judged:
        raise SchemaError(f"tagger schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    """The single tool the model must call, as the API takes it."""
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


# --------------------------------------------------------------------------
# Prompt version
# --------------------------------------------------------------------------


def _probe_requests() -> tuple[PageRequest, ...]:
    """Fixed synthetic pages that pass through every branch of `render`:
    context present, absent, and elided, text after the page shown and not,
    cues, several labels, multi-line table text, characters that are not
    text. Their rendering stands in for the rendering code in the version
    hash."""

    def block(n: int, label: str, text: str, page: int) -> Block:
        box = BBox(x0=54.0, top=54.0 + 20.0 * n, x1=294.0, bottom=65.0 + 20.0 * n)
        prefix = "tables" if label == "table" else "texts"
        return Block(id=f"#/{prefix}/{n}", order=n, label=label, spans=(Span(page=page, bbox=box),), text=text)

    tail = (
        block(0, "section_header", "Glimmerwalk", 1),
        block(1, "text", "A warden who knows the glimmerwalk may cross", 1),
    )
    here = (
        block(2, "text", "one span of mist each round without sinking.", 2),
        block(3, "list_item", "Each further span costs a point of brindle.", 2),
        block(4, "caption", "Brindle Costs", 2),
        block(5, "table", "Spans | Brindle\n1 | 0\n2 | 1", 2),
        block(6, "list_item", chr(0x8D) + " Mistfall: a warden adrift" + chr(0xFFFD) * 4 + "sinks", 2),
    )
    after = (block(7, "text", "at once unless a rope is thrown.", 3),)
    return (
        PageRequest(request_id="probe-p0002", book="probe", page=2, blocks=here, context_before=tail),
        PageRequest(request_id="probe-p0001", book="probe", page=1, blocks=tail),
        PageRequest(
            request_id="probe-p0002",
            book="probe",
            page=2,
            blocks=here,
            context_before=tail,
            context_elided=3,
            context_after=after,
            window="passage",
            cues={here[2].id: "heading", here[4].id: "label"},
        ),
        PageRequest(request_id="probe-p0003", book="probe", page=3, blocks=after, window="passage"),
    )


def compute_version(system_prompt: str, tool: dict, rendered: Iterable[str], context_blocks: int = CONTEXT_BLOCKS) -> str:
    """A version string for one combination of system prompt, tool
    definition, rendered samples, and context size. Pure, so tests can vary
    each part."""
    material = json.dumps(
        {"system": system_prompt, "tool": tool, "rendered": list(rendered), "context_blocks": context_blocks},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def current_version() -> str:
    """The version of the prompt as this module defines it right now."""
    return compute_version(SYSTEM_PROMPT, tool_definition(), (render(r) for r in _probe_requests()), CONTEXT_BLOCKS)


PROMPT_VERSION = current_version()
"""Changes whenever the system prompt, the rendering, the tool definition, or
the amount of context changes. Stored tags are keyed by it."""
