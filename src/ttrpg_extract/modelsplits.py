"""A model step for a table or picture that a page turn may have split (D109).

The `splits` gate (`gates.split_candidates`) lists two kinds of pair:
- a table that ends one page's flow, with a table that opens the next;
- two pictures shaped like the halves of a spread.

A request shows a model one pair. For tables it asks what the page prints:
- one table whose rows go on;
- one table too wide for the page, whose columns go on (the same rows under
  new columns);
- two tables.
For rows that go on, it also asks how many of the second part's first rows
print the header again, in the same or other words. A picture pair is shown
as its two crops, and the model says whether they are one picture.

These are the four rulings `fuse_ids`, `fuse_wide_ids`, `unfused_ids` and
`fuse_header_rows` that the profile holds (D107). `rulings` says what the
answers would rule, but nothing here writes a profile. A run's answers are
stored with the run and scored against the readers' rulings.

What code checks:
- the outcome is one the tool offers;
- both parts hold rows: an answer on a part with no text rests on nothing;
- header rows are a whole number below the second part's row count, and
  count only for rows that go on;
- a sideways answer on parts of different row counts cannot be fused
  (`sourcedoc` keeps such parts apart), so it is dropped and counted.
The answers name no block, so no id can be wrong. Whether an answer is right
is a reader's to say.

Requests are built from blocks only. A picture request needs its two crops
(`pictures.crop_all` into the run's own folder, a purchaser's line painted
out), given to `picture_spec` as bytes.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from . import gates, textnorm
from .calibration import Calibration
from .models import BBox, Block, PageRequest, RawTagResult, Span

VERSION_PREFIX = "splits1"
TABLE_TOOL = "report_table_split"
PICTURE_TOOL = "report_picture_split"
DEFAULT_MAX_TOKENS = 16000
FIRST_ROWS = 3  # of part A, its header
LAST_ROWS = 4  # of part A, where it stops
B_ROWS = 6  # of part B, where it starts
CELL_CHARS = 60
CONTEXT_CHARS = 200
CELL_JOIN = " | "  # how the extraction joins a table row's cells (gates._CELL_JOIN)

TABLE_OUTCOMES = ("rows_go_on", "columns_go_on", "two_tables")
PICTURE_OUTCOMES = ("one_picture", "two_pictures")

TABLE_SYSTEM = """You read tables extracted from a printed tabletop roleplaying rulebook.

The extraction reads each page on its own, so a table that runs past the foot of one page and goes on at the head of the next comes out as two tables. You are shown two tables: part A, the last thing in one page's flow, and part B, the first table in the next page's. For each you see its page, its size, some of its rows (cells separated by " | "), and the text printed just before it on its page, if any.

Say what the book prints:
- "rows_go_on": one table whose rows go on from A into B. B may open by printing the table's header again, in the same words or in other words, over one or more rows.
- "columns_go_on": one table too wide for one page, printed in pieces: B holds the same rows as A, in the same order, under new columns, and may repeat A's first column or two as row labels.
- "two_tables": two tables. A ends on its page, and B is a table of its own.

Call the tool report_table_split exactly once. header_rows: for "rows_go_on", how many of B's first rows print the table's header again rather than data, 0 when B opens with data; 0 for the other outcomes."""

PICTURE_SYSTEM = """You look at pictures from a printed tabletop roleplaying rulebook.

The extraction reads each page on its own, so one picture printed across two facing pages comes out as two pictures. You are shown two pictures with where each stands on its page: A on a left-hand page, reaching its inner edge, and B on the facing right-hand page, reaching its inner edge too.

Say whether A and B are the two halves of one picture printed across the spread ("one_picture") or two pictures ("two_pictures").

Call the tool report_picture_split exactly once."""


def table_tool() -> dict:
    return {
        "name": TABLE_TOOL,
        "description": "Report whether the two parts are one table, and how.",
        "input_schema": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "enum": list(TABLE_OUTCOMES)},
                "header_rows": {"type": "integer", "description": "for rows_go_on, how many of B's first rows print the header again; otherwise 0"},
            },
            "required": ["outcome", "header_rows"],
            "additionalProperties": False,
        },
    }


def picture_tool() -> dict:
    return {
        "name": PICTURE_TOOL,
        "description": "Report whether the two pictures are one picture across the spread.",
        "input_schema": {
            "type": "object",
            "properties": {"outcome": {"type": "string", "enum": list(PICTURE_OUTCOMES)}},
            "required": ["outcome"],
            "additionalProperties": False,
        },
    }


# --------------------------------------------------------------------------
# Pairs and requests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    kind: str  # "table" or "picture"
    a: str  # the part before the page turn
    b: str  # the part after it


def pairs(cal: Calibration) -> tuple[Pair, ...]:
    """Every pair the `splits` gate finds, ruled or not."""
    return tuple(Pair(kind, a, b) for kind, a, b in gates.split_candidates(cal))


def rows(block: Block) -> tuple[tuple[str, ...], ...]:
    """A table block's rows, cells cut where the extraction joined them."""
    return tuple(tuple(" ".join(c.split()) for c in row.split(CELL_JOIN)) for row in (block.text or "").split("\n") if row.strip())


def _before(cal: Calibration, block: Block) -> Block | None:
    """The flow block printed just before `block` on its page, if any."""
    here = [b for b in cal.flow if b.page == block.page and b.order < block.order and b.text.strip()]
    return here[-1] if here else None


def build_requests(cal: Calibration, chosen: Sequence[Pair]) -> tuple[PageRequest, ...]:
    """One request a pair: `blocks` holds the two parts, `context_before` the
    block printed before A on its page, `context_after` the one before B."""
    out = []
    for n, pair in enumerate(chosen):
        a, b = cal.by_id[pair.a], cal.by_id[pair.b]
        ca, cb = _before(cal, a), _before(cal, b)
        out.append(
            PageRequest(
                request_id=f"{cal.book.book}-s{n:05d}",
                book=cal.book.book,
                page=b.page,
                blocks=(a, b),
                context_before=(ca,) if ca else (),
                context_after=(cb,) if cb else (),
            )
        )
    return tuple(out)


def _cut(text: str, limit: int) -> str:
    text = textnorm.clean(text)
    return text if len(text) <= limit else text[:limit] + " [...]"


def _row_line(n: int, row: Sequence[str]) -> str:
    return f"  {n}: " + CELL_JOIN.join(_cut(c, CELL_CHARS) for c in row)


def _side(cal: Calibration, block: Block) -> str:
    width = cal.book.page_sizes.get(block.page, (612.0, 792.0))[0]
    return "reaching the left edge" if block.bbox.x0 <= gates.SPREAD_EDGE else "reaching the right edge" if block.bbox.x1 >= width - gates.SPREAD_EDGE else "inside the page"


def _place(cal: Calibration, block: Block) -> str:
    w, h = cal.book.page_sizes.get(block.page, (612.0, 792.0))
    b = block.bbox
    return f"page {block.page} (printed folio {cal.folio(block.page)}), from {b.x0 / w:.0%} to {b.x1 / w:.0%} across and {b.top / h:.0%} to {b.bottom / h:.0%} down, {_side(cal, block)}"


def render_table(request: PageRequest) -> str:
    a, b = request.blocks
    lines = []
    for name, part, context, shown in (("A", a, request.context_before, "a"), ("B", b, request.context_after, "b")):
        r = rows(part)
        width = max((len(x) for x in r), default=0)
        lines.append(f"Part {name}: page {part.page}, {len(r)} row(s), {width} column(s) at most.")
        lines.append("Printed just before it on its page: " + (_cut(context[0].text, CONTEXT_CHARS) if context else "nothing; it opens the page's flow."))
        if shown == "a":
            head = r[:FIRST_ROWS]
            tail_from = max(len(head), len(r) - LAST_ROWS)
            lines.append(f"Its first {len(head)} row(s):")
            lines.extend(_row_line(i + 1, row) for i, row in enumerate(head))
            if tail_from < len(r):
                lines.append(f"Its last {len(r) - tail_from} row(s):")
                lines.extend(_row_line(i + 1, r[i]) for i in range(tail_from, len(r)))
        else:
            head = r[:B_ROWS]
            lines.append(f"Its first {len(head)} row(s):")
            lines.extend(_row_line(i + 1, row) for i, row in enumerate(head))
            if len(r) > B_ROWS:
                lines.append("Its last row:")
                lines.append(_row_line(len(r), r[-1]))
        lines.append("")
    return "\n".join(lines).rstrip()


def render_picture_with(cal: Calibration, images: Mapping[str, tuple[str, bytes]]):
    """`render` for picture requests: a list of content blocks, the layout
    as text and each crop as an image. `images` maps a picture's block id to
    (media type, bytes); a picture with no image cannot be rendered."""

    def render(request: PageRequest) -> list[dict]:
        a, b = request.blocks
        content: list[dict] = [{"type": "text", "text": f"Picture A: {_place(cal, a)}.\nPicture B: {_place(cal, b)}."}]
        for name, part in (("A", a), ("B", b)):
            media, data = images[part.id]
            content.append({"type": "text", "text": f"Picture {name}:"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": base64.b64encode(data).decode("ascii")}})
        return content

    return render


# --------------------------------------------------------------------------
# Versions and specs
# --------------------------------------------------------------------------


def _probe() -> tuple[Calibration, PageRequest, PageRequest]:
    """Fixed synthetic requests through both renders, so a change to how a
    request is shown changes the version."""
    from .models import BookBlocks, BookProfile, Fingerprint

    def block(n: int, page: int, text: str, label: str, x0: float = 54.0, x1: float = 294.0, shape=None) -> Block:
        return Block(id=f"#/{'tables' if label == 'table' else 'pictures' if label == 'picture' else 'texts'}/{n}", order=n, label=label, spans=(Span(page=page, bbox=BBox(x0=x0, top=500.0, x1=x1, bottom=700.0)),), text=text, table_shape=shape)

    blocks = (
        block(0, 2, "Roll | Result\n1 | Zorp\n2 | Quell", "table", shape=(3, 2)),
        block(1, 3, "Roll | Result\n3 | Brindle", "table", shape=(2, 2)),
        block(2, 2, "", "picture", x0=300.0, x1=600.0),
        block(3, 3, "", "picture", x0=10.0, x1=300.0),
    )
    fp = Fingerprint(page_count=3, title="probe")
    book = BookBlocks(book="probe", fingerprint=fp, docling_version="0", page_sizes={p: (612.0, 792.0) for p in (1, 2, 3)}, blocks=blocks)
    cal = Calibration(book, BookProfile(book="probe", fingerprint=fp, body_line_height=11.0, heading_floor=15.0, pitch_break=24.0))
    return cal, PageRequest(request_id="probe-s00000", book="probe", page=3, blocks=blocks[:2]), PageRequest(request_id="probe-s00001", book="probe", page=3, blocks=blocks[2:])


def version() -> str:
    cal, table, picture = _probe()
    images = {b.id: ("image/png", b"probe") for b in picture.blocks}
    material = json.dumps(
        {
            "systems": [TABLE_SYSTEM, PICTURE_SYSTEM],
            "tools": [table_tool(), picture_tool()],
            "rendered": [render_table(table), render_picture_with(cal, images)(picture)],
            "limits": [FIRST_ROWS, LAST_ROWS, B_ROWS, CELL_CHARS, CONTEXT_CHARS],
        },
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def table_spec():
    from .tagger import PromptSpec

    return PromptSpec(TABLE_SYSTEM, TABLE_TOOL, table_tool, render_table, version())


def picture_spec(cal: Calibration, images: Mapping[str, tuple[str, bytes]]):
    """The render returns content blocks, not a string; the batch tagger
    sends it as the user message's content as it stands."""
    from .tagger import PromptSpec

    return PromptSpec(PICTURE_SYSTEM, PICTURE_TOOL, picture_tool, render_picture_with(cal, images), version())  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    request_id: str
    model: str
    outcome: str | None  # one of the tool's outcomes, or None when the answer failed or was dropped
    header_rows: int | None = None  # for rows that go on
    failed: str | None = None  # the request came back with no usable call
    dropped: str | None = None  # "malformed", "part_without_text", "header_rows_out_of_range", "rows_differ"


def verify(request: PageRequest, raw: RawTagResult) -> Answer:
    """Re-check one answer against the request it answers. An answer code
    can refute is dropped and counted, never repaired."""
    base = {"request_id": request.request_id, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return Answer(**base, outcome=None, failed=raw.error or "no payload")
    payload = raw.payload if isinstance(raw.payload, dict) else {}
    outcome = payload.get("outcome")
    a, b = request.blocks
    if a.label == "picture":
        return Answer(**base, outcome=outcome) if outcome in PICTURE_OUTCOMES else Answer(**base, outcome=None, dropped="malformed")
    if outcome not in TABLE_OUTCOMES:
        return Answer(**base, outcome=None, dropped="malformed")
    n = payload.get("header_rows")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        return Answer(**base, outcome=None, dropped="malformed")
    if not rows(a) or not rows(b):
        return Answer(**base, outcome=None, dropped="part_without_text")
    if outcome == "rows_go_on":
        if n and n >= len(rows(b)):
            return Answer(**base, outcome=None, header_rows=n, dropped="header_rows_out_of_range")
        return Answer(**base, outcome=outcome, header_rows=n)
    if outcome == "columns_go_on" and len(rows(a)) != len(rows(b)):
        return Answer(**base, outcome=None, dropped="rows_differ")
    return Answer(**base, outcome=outcome)


def verify_all(requests: Sequence[PageRequest], raws: Iterable[RawTagResult]) -> tuple[Answer, ...]:
    by_id = {r.request_id: r for r in raws}
    return tuple(verify(q, by_id[q.request_id]) if q.request_id in by_id else Answer(q.request_id, "", None, failed="no response") for q in requests)


def _columns(block: Block) -> int:
    return max((len(r) for r in rows(block)), default=0)


def rulings(cal: Calibration, chosen: Sequence[Pair], answers: Sequence[Answer]) -> dict[str, list]:
    """What the answers would rule, in the profile's terms; nothing is
    written. `fuse_header_rows` is proposed only where the count differs from
    what fusing does by itself: leave out B's first row when it is the first
    row of the chain's first part exactly (D107), otherwise none. A leading
    count cannot leave out a second row and keep the first.

    Rows that go on between parts the extraction gives different numbers of
    columns are held, not proposed (D109): the page may print one table,
    but fused as extracted its rows would not line up."""
    out: dict[str, list] = {"fuse_ids": [], "fuse_wide_ids": [], "unfused_ids": [], "fuse_header_rows": [], "held": []}
    def proposed(pair: Pair, answer: Answer) -> bool:
        return answer.outcome == "rows_go_on" and _columns(cal.by_id[pair.a]) == _columns(cal.by_id[pair.b])

    # The chain fusing would make: a held link starts a new one.
    before = {p.b: p.a for p, x in zip(chosen, answers) if proposed(p, x)}
    for pair, answer in zip(chosen, answers):
        if answer.outcome == "rows_go_on" and not proposed(pair, answer):
            out["held"].append((pair.b, "columns_differ"))
        elif answer.outcome in ("rows_go_on", "one_picture"):
            out["fuse_ids"].append((pair.a, pair.b))
            if pair.kind == "table":
                first = pair.a
                while first in before:
                    first = before[first]
                exact = 1 if rows(cal.by_id[pair.b])[:1] == rows(cal.by_id[first])[:1] else 0
                if answer.header_rows != exact:
                    out["fuse_header_rows"].append((pair.b, answer.header_rows))
        elif answer.outcome == "columns_go_on":
            out["fuse_wide_ids"].append((pair.a, pair.b))
        elif answer.outcome in ("two_tables", "two_pictures"):
            out["unfused_ids"].append(pair.b)
    return out
