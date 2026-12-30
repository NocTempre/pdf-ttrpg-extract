"""The outline of a book: where its parts begin, and what kind each is.

A book holds more than its game. A title page, the makers' credits, a table
of contents, a list of backers, a licence, an index: all of it is running
text in the extraction, and the layout does not mark any of it. Nothing can
tell a page of names from a page of rules before it is read, and reading
every page with a model to find that out costs the whole book.

This module asks first with what is already known. The headings of the book,
in reading order with their pages, are its outline; the saved extraction has
them and they are small. One request holds them, and beside them the book's
own contents page when the operator names it. The model points at the
headings where a part of another kind begins. It is shown no text under any
heading.

Every claim is re-executed. A start is kept only when its id is a heading
the request held and its quote is that heading's words as they were shown,
which is what catches an id copied from the line above among two thousand. The model gives
no page and no range: the parts are derived here, from the order of the
flow, so every block falls in exactly one. A heading the model does not cite
stays in the part before it. What lies before the first cited heading is
unassigned, and unassigned is read like `body`.

A dropped claim still cuts. The model said a part begins at that heading,
and only its kind or its words failed; were the claim forgotten, the part
before would run on over whatever follows, and a rules chapter could come
out as a contents page. So the flow is cut there as well, and what follows
is unassigned until the next start.

Which kinds are left unread is the owner's ruling (`UNREAD_KINDS`): names,
licence, index, and contents. Front stays read, because an introduction can
fall on either side of that line. `unread` says which blocks the ruling
covers and why; the request that leaves them out counts them, by reason.

Kept apart from the other requests: its own system prompt, tool, request id
(`<book>-outline`), prompt version, and directory.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from . import prompt, runs, textnorm
from .calibration import Calibration
from .models import (
    BBox,
    Block,
    BookOutline,
    BookSections,
    LocatedSection,
    PageRequest,
    RawTagResult,
    SectionStart,
    Span,
)

TOOL_NAME = "record_book_outline"
TOOL_DESCRIPTION = (
    "Record where the parts of this book begin: for each, the heading it begins at, the kind of part, "
    "and the heading's words. Call it exactly once."
)

VERSION_PREFIX = "outline1"
"""Human-readable part of PROMPT_VERSION. Bump it only to mark a redesign."""

DEFAULT_MAX_TOKENS = 8_000
"""Output cap of the outline request. A book has tens of parts, not thousands."""

HEADING_KINDS = ("heading", "section_heading")
UNASSIGNED = "unassigned"

UNREAD_KINDS = ("names", "licence", "index", "contents")
"""The kinds no later request reads (owner's ruling, DECISIONS D49). `front`
is read: two books disagreed on where an introduction belongs. `advert` is
read until it is ruled on. Unassigned is always read."""

LEFT_OUT_PAGE = "page left out of the outline"
"""Why a block is unread when the operator kept its page from the outline
request: a page not shown to the model once is not shown to it later."""
INDEX_LABEL = "document_index"

_EXAMPLE = (
    (1, "#/texts/1", "The Gribble Road", "front"),
    (2, "#/texts/4", "Makers of This Book", None),
    (3, "#/texts/9", "What Is Inside", "contents"),
    (5, "#/texts/30", "Vaulting", "body"),
    (5, "#/texts/34", "Mired Foes", None),
    (61, "#/texts/700", "Appendix: Tables of the Long Thaw", None),
    (88, "#/texts/902", "Friends of the Road", "names"),
    (88, "#/texts/903", "Anselm Quorl", None),
    (88, "#/texts/904", "Brindle Voss", None),
    (90, "#/texts/950", "Open Play Licence", "licence"),
)


def request_id(book: str) -> str:
    return f"{book}-outline"


# --------------------------------------------------------------------------
# The local outline
# --------------------------------------------------------------------------


def headings(cal: Calibration, skip_pages: Iterable[int] = ()) -> tuple[Block, ...]:
    """Every heading of the flow that holds words, in reading order."""
    skip = set(skip_pages)
    return tuple(
        b for b in cal.flow if cal.kind(b) in HEADING_KINDS and b.page not in skip and textnorm.readable(b.text).strip()
    )


def build_request(cal: Calibration, contents_pages: Iterable[int] = (), skip_pages: Iterable[int] = ()) -> PageRequest:
    """The one outline request of a book. Its citable blocks are the headings.
    The flow blocks of `contents_pages` that are not headings go beside them
    as context, which cannot be cited. Nothing of `skip_pages` goes in."""
    skip = set(skip_pages)
    listed = set(contents_pages) - skip
    heads = headings(cal, skip)
    cited = {b.id for b in heads}
    context = tuple(b for b in cal.flow if b.page in listed and b.id not in cited and textnorm.readable(b.text).strip())
    return PageRequest(request_id=request_id(cal.book.book), book=cal.book.book, page=0, blocks=heads, context_before=context)


def labelled_index_pages(doc: Mapping | None) -> tuple[int, ...] | None:
    """Pages on which the saved Docling document labels a table as an index
    of the document. Candidates for a contents page and no more: the label
    is also given to the alphabetical index and to tables that are neither,
    and a contents page set as loose lines has no such table. None when the
    document is not at hand: not checkable."""
    if doc is None:
        return None
    pages = {p["page_no"] for t in doc.get("tables", ()) if t.get("label") == INDEX_LABEL for p in t.get("prov", ())}
    return tuple(sorted(pages))


_CONTENTS_NOTE = "The book's own contents page as it was extracted. It may be garbled. Nothing in it can be cited."
_BOOK_NOTE = "Every heading of the book in reading order, by page. Cite only these ids."


def render(request: PageRequest) -> str:
    """The user message. Deterministic. A character that is not text is
    never shown (`textnorm.readable`)."""
    lines = [f'<book note="{_BOOK_NOTE}">']
    if request.context_before:
        lines.append(f'<contents note="{_CONTENTS_NOTE}">')
        lines.extend(textnorm.readable(b.text) for b in request.context_before)
        lines.append("</contents>")
    page = None
    for block in request.blocks:
        if block.page != page:
            if page is not None:
                lines.append("</page>")
            page = block.page
            lines.append(f'<page n="{page}">')
        level = f' level="{block.heading_level}"' if block.heading_level is not None else ""
        lines.append(f'<heading id="{block.id}"{level}>{textnorm.readable(block.text)}</heading>')
    if page is not None:
        lines.append("</page>")
    lines.append("</book>")
    return "\n".join(lines)


def _example_request() -> PageRequest:
    def block(n: int, page: int, block_id: str, text: str) -> Block:
        box = BBox(x0=54.0, top=54.0 + 20.0 * n, x1=294.0, bottom=65.0 + 20.0 * n)
        return Block(id=block_id, order=n, label="section_header", spans=(Span(page=page, bbox=box),), text=text)

    blocks = tuple(block(n, page, block_id, text) for n, (page, block_id, text, _) in enumerate(_EXAMPLE))
    return PageRequest(request_id=request_id("example"), book="example", page=0, blocks=blocks)


SYSTEM_PROMPT = f"""\
You are the outlining step of a pipeline that indexes a tabletop roleplaying book. You are given the book's headings in reading order, page by page, each with an id, and none of the text under them. You point at the headings where a part of the book begins. You never judge, rate, summarise, or correct. Separate code looks up every heading you cite; an id that is not in the outline, or words that are not that heading's words, is discarded.

The user message may open with the book's own contents page as it was extracted. It shows how the book is laid out, it can be garbled, and nothing in it can be cited. Then come the pages that hold a heading, each with its headings in reading order. A level is given where the layout shows one.

Report by calling the {TOOL_NAME} tool exactly once. Each entry is the id of one heading, the kind of the part that begins there, and that heading's words. A part runs from its heading to the next heading you report, so report the first heading of the book and after it only the headings where the kind changes. A heading you do not report stays inside the part it falls in.

The kinds:

body: what the book is for. Rules and procedures, lists and descriptions of the things of the game, setting, adventures, examples of play, and appendices or glossaries of game material. Everything is body unless it is plainly one of the kinds below.

front: title pages, publication and copyright notices, the credits of the people who made the book, dedications, and a foreword that is about the book and not the game.

contents: a table of contents, or a list of tables or illustrations.

names: a list of people who did not make the book: backers, patrons, supporters, playtesters.

licence: the text of a licence or legal notice printed in full.

index: an alphabetical index of the book.

advert: advertisements for other products.

A run of headings that are personal names is the entries of a list of people, not a row of parts: report the heading the list begins under, once, as names.

An example with invented words. For the outline

{render(_example_request())}

the parts are:
{chr(10).join(f"{block_id}: {kind}: {text}" for _, block_id, text, kind in _EXAMPLE if kind)}

Copy each heading's words character for character from the heading whose id you cite. Never invent an id."""


# --------------------------------------------------------------------------
# Tool schema: derived from BookSections, never hand-copied
# --------------------------------------------------------------------------


def tool_schema() -> dict:
    """The JSON schema of the tool's input: `BookSections`, cleaned. Raises
    `prompt.SchemaError` if it would carry a verdict-like field."""
    raw = BookSections.model_json_schema()
    schema = prompt._clean(raw, raw.get("$defs", {}))
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"outline schema carries verdict-like field(s): {', '.join(judged)}")
    return schema


def tool_definition() -> dict:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": tool_schema()}


def compute_version(system_prompt: str, tool: dict, rendered: Iterable[str]) -> str:
    material = json.dumps(
        {"system": system_prompt, "tool": tool, "rendered": list(rendered)},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def _probe_request() -> PageRequest:
    example = _example_request()
    box = BBox(x0=54.0, top=54.0, x1=294.0, bottom=65.0)
    garbled = Block(
        id="#/tables/0", order=99, label="table", spans=(Span(page=3, bbox=box),), text="Vaulting" + chr(0xFFFD) * 4 + "5\nMired Foes | 5"
    )
    levelled = example.blocks[0].model_copy(update={"heading_level": 1})
    return example.model_copy(update={"blocks": (levelled, *example.blocks[1:]), "context_before": (garbled,)})


PROMPT_VERSION = compute_version(SYSTEM_PROMPT, tool_definition(), (render(_probe_request()),))
"""Changes whenever the system prompt, the rendering, or the tool changes.
Stored outline responses are keyed by it."""


def spec():
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION)


# --------------------------------------------------------------------------
# Verification: every start looked up again, or dropped and counted
# --------------------------------------------------------------------------


def verify(request: PageRequest, raw: RawTagResult) -> BookOutline:
    """Re-execute a response against the request it answers.

    A start is kept only when its id is a citable heading of the request and
    its quote is that heading's words as the request showed them, all of
    them: a word the heading shares with its neighbour is not enough. An unknown
    id is dropped and never repaired, and so is a second claim on a heading
    already claimed: the first stands. Starts are kept in the order of the
    request, whatever order the model gave them in.

    A dropped claim whose id is a heading of the request is remembered in
    `unplaced`, unless a kept claim holds that heading: the flow is cut
    there as unassigned (`parts`). An unknown id names no place and is only
    counted."""
    base = {"request_id": request.request_id, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return BookOutline(**base, error=raw.error or "no payload")
    listed = raw.payload.get("sections")
    if not isinstance(listed, list):
        return BookOutline(**base, error="schema_invalid")
    texts = {b.id: textnorm.clean(textnorm.readable(b.text)) for b in request.blocks}
    dropped: Counter[str] = Counter()
    kept: dict[str, SectionStart] = {}
    named: list[str] = []
    for item in listed:
        try:
            claim = LocatedSection.model_validate(item)
        except ValidationError:
            dropped["malformed"] += 1
            where = item.get("block_id") if isinstance(item, dict) else None
            if isinstance(where, str) and where in texts:
                named.append(where)
            continue
        text = texts.get(claim.block_id)
        if text is None:
            dropped["unknown_block_id"] += 1
            continue
        quote = textnorm.clean(claim.quote)
        if not any(ch.isalnum() for ch in quote):
            dropped["empty_quote"] += 1
            named.append(claim.block_id)
            continue
        if quote != text:
            dropped["quote_not_found"] += 1
            named.append(claim.block_id)
            continue
        if claim.block_id in kept:
            dropped["repeated"] += 1
            continue
        kept[claim.block_id] = SectionStart(block_id=claim.block_id, kind=claim.kind)
    order = {b.id: n for n, b in enumerate(request.blocks)}
    starts = tuple(sorted(kept.values(), key=lambda s: order[s.block_id]))
    unplaced = tuple(sorted({i for i in named if i not in kept}, key=order.__getitem__))
    return BookOutline(**base, starts=starts, unplaced=unplaced, claimed=len(listed), dropped=dict(sorted(dropped.items())))


# --------------------------------------------------------------------------
# The parts, derived from the order of the flow
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """A run of the flow under one kind: from a cited heading to the next
    one. Unassigned runs are the one before the first start, and one from
    each heading a dropped claim named."""

    kind: str  # a SectionKind, or UNASSIGNED
    start_id: str | None
    blocks: tuple[Block, ...]

    @property
    def pages(self) -> tuple[int, int]:
        return self.blocks[0].page, self.blocks[-1].page


def parts(cal: Calibration, outline: BookOutline) -> tuple[Part, ...]:
    """The flow cut at every verified start, and at every heading a dropped
    claim named, where it turns unassigned. Every flow block is in exactly
    one part, and a start the extraction does not hold in its flow cuts
    nothing."""
    at = {i: UNASSIGNED for i in outline.unplaced if i in cal.flow_index}
    at.update({s.block_id: s.kind for s in outline.starts if s.block_id in cal.flow_index})
    out: list[Part] = []
    kind, start, run = UNASSIGNED, None, []
    for block in cal.flow:
        if block.id in at:
            if run:
                out.append(Part(kind, start, tuple(run)))
            kind, start, run = at[block.id], block.id, []
        run.append(block)
    if run:
        out.append(Part(kind, start, tuple(run)))
    return tuple(out)


def kinds_by_block(found: Sequence[Part]) -> dict[str, str]:
    """Block id -> the kind of the part it is in."""
    return {b.id: part.kind for part in found for b in part.blocks}


def unread(found: Sequence[Part], left_out_pages: Iterable[int] = (), kinds: Iterable[str] = UNREAD_KINDS) -> dict[str, str]:
    """Block id -> why no later request reads it: the kind of its part when
    that kind is one of `kinds`, or `LEFT_OUT_PAGE` when the operator kept
    its page from the outline request. A block of any other part is not in
    the result, and is read."""
    listed, pages = set(kinds), set(left_out_pages)
    out: dict[str, str] = {}
    for part in found:
        for block in part.blocks:
            if part.kind in listed:
                out[block.id] = part.kind
            elif block.page in pages:
                out[block.id] = LEFT_OUT_PAGE
    return out


def whole_pages(found: Sequence[Part]) -> dict[str, tuple[int, ...]]:
    """Kind -> the pages whose every flow block is of that kind. A page two
    kinds share is in neither list."""
    on: dict[int, set[str]] = {}
    for part in found:
        for block in part.blocks:
            on.setdefault(block.page, set()).add(part.kind)
    out: dict[str, list[int]] = {}
    for page, kinds in sorted(on.items()):
        if len(kinds) == 1:
            out.setdefault(next(iter(kinds)), []).append(page)
    return {kind: tuple(pages) for kind, pages in out.items()}


# --------------------------------------------------------------------------
# Reports: counts, ids, and page numbers only
# --------------------------------------------------------------------------


def page_ranges(pages: Iterable[int]) -> str:
    """'1-6, 9, 539-544'."""
    out: list[list[int]] = []
    for page in sorted(set(pages)):
        if out and page == out[-1][1] + 1:
            out[-1][1] = page
        else:
            out.append([page, page])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out) or "none"


def render_local(cal: Calibration, request: PageRequest, labelled: Sequence[int] | None) -> str:
    """What the request holds, with no word of it."""
    heads = request.blocks
    by_kind = Counter(cal.kind(b) for b in heads)
    per_page = Counter(b.page for b in heads)
    pages = len(cal.book.page_sizes)
    busiest = per_page.most_common(1)[0] if per_page else (0, 0)
    candidates = "not checkable: the saved Docling document is not at hand" if labelled is None else page_ranges(labelled)
    context_pages = page_ranges(b.page for b in request.context_before)
    lines = [
        f"headings  {len(heads)} in the flow ({by_kind.get('heading', 0)} display, {by_kind.get('section_heading', 0)} section), "
        f"on {len(per_page)} of {pages} pages; the most on one page {busiest[1]} (page {busiest[0]})",
        f"levels    {sum(1 for b in heads if b.heading_level is not None)} heading(s) carry a level from the layout",
        f"contents  pages with a table the layout labels an index: {candidates}",
        f"context   {len(request.context_before)} block(s) of pages {context_pages} go beside the headings, not citable",
    ]
    return "\n".join(lines)


def render_summary(cal: Calibration, outline: BookOutline) -> str:
    """Counts and pages only: what was claimed, kept, and dropped, and what
    the flow is cut into."""
    if outline.error:
        return f"outline   error: {outline.error}"
    found = parts(cal, outline)
    whole = whole_pages(found)
    lines = [
        f"starts    {outline.claimed} claimed, {len(outline.starts)} kept, "
        f"{len(outline.unplaced)} dropped at a heading of the book (the flow is cut there as unassigned)",
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(outline.dropped.items())) or "none"),
    ]
    kinds = sorted({p.kind for p in found}, key=lambda k: (k == UNASSIGNED, k))
    for kind in kinds:
        mine = [p for p in found if p.kind == kind]
        blocks = sum(len(p.blocks) for p in mine)
        letters = sum(len(textnorm.clean(b.text)) for p in mine for b in p.blocks)
        lines.append(
            f"{kind:<10}{len(mine)} part(s), {blocks} block(s), {letters} letters; whole pages {page_ranges(whole.get(kind, ()))}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The stored run a book goes by
# --------------------------------------------------------------------------


def left_unread(root: Path, cal: Calibration, name: str | None = None) -> tuple[dict[str, str] | None, str]:
    """What the book's collected outline leaves unread (block id -> why), and
    the name of the run it was read from: the one named, or the newest that
    can be used (D171). None with the reason when there is none."""
    found = {r.name.split("/", 1)[1]: r for r in runs.every(root, cal, "outline") if r.name.split("/")[0] == PROMPT_VERSION}
    if name is not None:
        if name not in found or found[name].why:
            return None, f"no collected outline run named {name} for this extraction"
        found = {name: found[name]}
    usable = runs.newest(tuple(found.values()))
    if not usable:
        return None, "no outline is collected for this extraction: nothing is left unread by kind"
    failed = ""
    for run in usable:
        at = run.home.name
        raw = next((r for r in run.raws if run.requests and r.request_id == run.requests[0].request_id), None)
        result = verify(run.requests[0], raw) if raw is not None else None
        if result is None or result.error:
            why = "holds no response" if result is None else f"came back with an error ({result.error})"
            failed = failed or f"outline run {at} {why}: nothing is left unread by kind"
            continue
        left = unread(parts(cal, result), run.batch.get("skipped_pages", ()))
        # Pages the profile rules unread where the outline did not find the part: an outline's own kind stands.
        for block in cal.flow:
            if block.page in cal.unread_pages:
                left.setdefault(block.id, cal.unread_pages[block.page])
        return left, at
    return None, failed
