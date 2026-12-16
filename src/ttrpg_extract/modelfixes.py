"""The LLM corrections step: a model shown the four readings of a page proposes repairs (D150).

The owner's design: "The data inputs are supposed to be pdf source extract,
pdf OCR, page as image, llm interpretation of the above to solve
discrepancies/errors." A request is one page, and only a page where code
found something:

- the OCR reading disagrees with the extraction (`readings.compare`): a block
  most of whose lines differ, characters nobody can read where OCR reads
  letters, a table with no text or with its cells loose, lines in no block;
- a paragraph ends with no sentence end and goes on in nothing `srd.mend`
  finds (what `modeljoins` asks about);
- a table or picture a page turn may split (`gates.split_candidates`, what
  `modelsplits` asks about), not yet ruled;
- a line of a list of fields read as a heading (`gates.field_lines`).

It shows the page's flow blocks with their ids (and, where the page's last
paragraph or table may go on, the first blocks of the next page), the OCR
lines that do not stand in their block, the findings, the page image, and the
book's own words for the page: its short forms (`abbreviations.json`), the
terms its index places there (`navigation.json`), and its keywords
(`tagstore/registry.json`), each read only when made from this extraction.

The model locates; it never judges. It may propose:
- `join`: the block a paragraph's last sentence goes on in, with that block's opening words;
- `fuse`: two parts of one table or one picture;
- `reading`: words of a block as the extraction holds them, and the words the
  page prints there instead, copied from the OCR text of the page;
- `heading_or_body`: that a block is a heading, or body text.
The tool has no field of confidence and none of pass or fail.

What code checks (`verify`, `_check`): an id the request did not show is
dropped and counted, never repaired; a join goes forward from a block of the
asked page and its opening words (two words or eight letters at least) stand,
folded, at the start of the block it names; a fuse names two tables or two
pictures, one on the asked page; a reading and a kind are about a block of
the asked page; a reading's words stand whole in its block and its
replacement whole within one OCR line the request showed, so no repair puts
in words the page does not print; a heading or body proposal changes the
block's kind, and is not about a table or a picture. Every drop is counted by
its reason. Whether a proposal is right is a reader's to say.

Nothing is written into a profile or the source: what a model repair may do
is ruling R1 of the scope proposal, which the owner has not made. The
proposals are stored with their run (`stored`), as every model step's are.

A request holds all it shows and all `verify` needs, so it renders and is
verified again from the stored requests alone. The page image is the one
exception: it is held by reference (`PageImage`), the source audit's JPEG of
the page with furniture painted out, and read and checked by its digest when
sent (`tagger.page_image`). A picture goes only when the audit's record says
it was drawn from this extraction and this profile (`images_current`), and
only for a page whose OCR was looked at for a purchaser's line. A page whose
OCR or flow holds a purchaser's line that is not painted out of its image is
not asked, and is counted.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import audit, gates, ocr, paths, prompt, readings, store, textnorm
from .calibration import Calibration
from .models import (
    BBox,
    Block,
    OcrLineShown,
    PageImage,
    PageRequest,
    RawTagResult,
    RepairFinding,
    RepairNotes,
    Span,
)

VERSION_PREFIX = "fixes1"
TOOL_NAME = "record_corrections"
DEFAULT_MAX_TOKENS = 16_000
NEXT_PAGE_BLOCKS = 4  # flow blocks of the next page shown where a paragraph or table may go on there
KEYWORDS_MAX = 40  # of the book's keywords printed on the page, at most
OPENING_WORDS = 8
OPENING_MIN_WORDS = 2
OPENING_MIN_LETTERS = 8
"""A join's opening words are at least this many words or letters, unless they are the whole block."""

ACTIONS = ("join", "fuse", "reading", "heading_or_body")
ROLES = ("heading", "body")
HEADING_KINDS = ("heading", "section_heading")

# Kinds of finding, as `RepairFinding.kind` holds them.
FROM_READINGS = (readings.DIFFERS, readings.UNDECODABLE, readings.NO_TEXT, readings.LOOSE, readings.OUTSIDE)
UNFINISHED = "unfinished"
SPLIT_TABLE = "split_table"
SPLIT_PICTURE = "split_picture"
LABEL = "label_as_heading"
FINDINGS = (*FROM_READINGS, UNFINISHED, SPLIT_TABLE, SPLIT_PICTURE, LABEL)

_SAYS = {
    readings.DIFFERS: "most OCR lines of this block do not stand in its text",
    readings.UNDECODABLE: "this block holds characters the extraction could not read ([?]); OCR reads letters there",
    readings.NO_TEXT: "this table holds no text in the extraction; OCR reads words in it",
    readings.LOOSE: "this table holds no text; its words stand in other blocks inside it",
    readings.OUTSIDE: "OCR reads lines that stand in no block",
    UNFINISHED: "this paragraph ends with no sentence end and goes on in nothing the code finds",
    SPLIT_TABLE: "this table ends the page's flow; the table named after it opens the next page's and may be its other part",
    SPLIT_PICTURE: "this picture reaches the inner edge of a spread; the picture named after it may be its other half",
    LABEL: "this line is read as a heading by its shape and stands in a list of labelled fields",
}

# Why a page with a finding is not asked, as `Built.skipped` counts them.
HELD_BACK = "holds a block the repeats gate holds back"
SENT_WITH_PICTURES = (
    "each picture is sent with its request; a server that reads no pictures may ignore it or refuse the request, "
    "and its answers then rest on the text alone"
)
NO_OCR_FOR_IMAGE = "its picture was not sent: no OCR reading of the page says it holds no purchaser's line"
STAMP_IN_OCR = "OCR reads a purchaser's line there that is not painted out of the page image"
OTHER_SIZE = "its OCR reading is of another page size"

SYSTEM_PROMPT = """You read one page of a printed tabletop roleplaying rulebook, as four readings of it, and propose repairs where they disagree. You never judge, rate, summarise, or rewrite. Separate code checks every proposal against the request; a proposal it cannot check, or that names an id the request does not show, is discarded.

The readings:
- the extraction: the page cut into blocks, each with an id, its page, its kind (heading, section_heading, body, table, caption, picture), and its text. A table's rows are lines, its cells separated by " | ". [?] marks characters the extraction could not read.
- the OCR: lines a text recogniser read off the page's picture. Only the lines that do not stand in their block's text are shown, each with the block it lies in.
- the page's picture, when one is attached. Parts of it painted over are furniture, left out on purpose. Only this page's picture is attached: a block shown from the next page is not in it.
- findings: what code found on this page. A finding is a reason to look, not a defect: the page may be right as extracted.

You are also shown the book's own words for this page: the short forms it explains, the terms its index places on this page, and the keywords it uses. They help you read a word, and are never a repair themselves.

Call the tool record_corrections exactly once, with a list of proposals, empty when nothing needs repair. Each proposal has an action, and fields left as empty strings when the action does not use them:
- "join": the paragraph in block_id breaks off, and its last sentence goes on at the start of other_block_id. opening_words: the first words of other_block_id (up to eight), copied as the extraction prints them.
- "fuse": block_id and other_block_id are two parts of one table, or two halves of one picture, that a page turn or a column cut apart.
- "reading": the extraction holds words in block_id that the page does not print. as_extracted: those whole words, copied from the block's text, without [?]; empty only when the block holds no text at all. as_printed: what the page prints in their place, whole words copied from one of the OCR lines shown. Never put in words the page does not print, and never repair a word that is only spelled differently in the OCR when the picture shows the extraction's spelling.
- "heading_or_body": block_id is read as the wrong kind. role: "heading" when the page prints it as a heading, "body" when it is part of the text, such as the label of a field.

A join starts from a block of this page; a reading and a kind are only for blocks of this page. Cite only the ids shown. Copy words character for character. When you cannot tell from the page, propose nothing."""


def tool_definition() -> dict:
    """The one tool. Flat proposals, every field required and empty when not
    used, so strict schemas hold on every connection. Refuses a field that
    reads as a verdict (`prompt.verdict_fields`)."""
    text = {"type": "string"}
    schema = {
        "type": "object",
        "properties": {
            "proposals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": list(ACTIONS)},
                        "block_id": {**text, "description": "an id shown, exactly"},
                        "other_block_id": {**text, "description": "join: the block the sentence goes on in; fuse: the other part; otherwise empty"},
                        "opening_words": {**text, "description": "join: up to eight words other_block_id opens with, as printed; otherwise empty"},
                        "as_extracted": {**text, "description": "reading: the block's words as the extraction holds them; otherwise empty"},
                        "as_printed": {**text, "description": "reading: what the page prints in their place, copied from the OCR lines; otherwise empty"},
                        "role": {"type": "string", "enum": [*ROLES, ""], "description": "heading_or_body: what the block is; otherwise empty"},
                    },
                    "required": ["action", "block_id", "other_block_id", "opening_words", "as_extracted", "as_printed", "role"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["proposals"],
        "additionalProperties": False,
    }
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"corrections schema carries verdict-like field(s): {', '.join(judged)}")
    return {"name": TOOL_NAME, "description": "Record the repairs this page needs, or none.", "input_schema": schema}


# --------------------------------------------------------------------------
# Rendering: from the request alone
# --------------------------------------------------------------------------


def marked(text: str) -> str:
    """A block's text as shown: each run of characters nobody can read is [?]."""
    out, at = [], 0
    for start, length in textnorm.unreadable_runs(text):
        out.extend((text[at:start], "[?]"))
        at = start + length
    out.append(text[at:])
    return "".join(out).strip()


def render(request: PageRequest) -> str:
    """The user message for one page. Deterministic; reads no file."""
    notes = request.repair or RepairNotes(kinds={}, findings=())
    lines = [
        f"Page {request.page}. " + ("Its picture is attached." if request.image is not None else "No picture of this page is attached."),
        "",
        "Findings:",
    ]
    for f in notes.findings:
        where = f.block_id or "no block"
        lines.append(f"- {f.kind}, {where}" + (f" and {f.other_id}" if f.other_id else "") + f": {_SAYS.get(f.kind, f.kind)}")
    lines.extend(["", "The extraction's blocks, in its order. Cite only these ids."])
    for b in request.blocks:
        lines.append(f'<block id="{b.id}" page="{b.page}" kind="{notes.kinds.get(b.id, b.label)}">\n{marked(b.text)}\n</block>')
    differ = [x for x in notes.ocr if not x.agrees]
    lines.extend(["", "OCR lines that do not stand in their block's text:" if differ else "OCR lines that do not stand in their block's text: none."])
    lines.extend(f"[{x.block_id or 'no block'}] {x.text}" for x in differ)
    for title, words in (
        ("Short forms the book explains", notes.abbreviations),
        ("Terms the book's index places on this page", notes.terms),
        ("Keywords the book uses, printed on this page", notes.keywords),
    ):
        if words:
            lines.extend(["", f"{title}:", *(f"- {w}" for w in words)])
    return "\n".join(lines)


def compute_version(rendered: Iterable[str]) -> str:
    material = json.dumps(
        {"system": SYSTEM_PROMPT, "tool": tool_definition(), "rendered": list(rendered), "says": _SAYS, "limits": [NEXT_PAGE_BLOCKS, KEYWORDS_MAX, OPENING_MIN_WORDS, OPENING_MIN_LETTERS, readings.LETTERS_MIN]},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def _probes() -> tuple[PageRequest, ...]:
    """Fixed synthetic requests through `render`, so a change to how a request
    is shown changes the version: one with a picture, OCR lines and the book's
    words; one with a split, no picture, and no OCR line that differs."""

    def block(n: int, text: str, label: str = "text", page: int = 2) -> Block:
        return Block(id=f"#/texts/{n}", order=n, label=label, spans=(Span(page=page, bbox=BBox(x0=54.0, top=50.0 + 20 * n, x1=294.0, bottom=60.0 + 20 * n)),), text=text)

    blocks = (block(0, "Morale:", "section_header"), block(1, "A warden who vaults a wall lands on the"), block(2, "Range \x8d\x8d 30 zeet"), block(3, "far side.", page=3))
    notes = RepairNotes(
        kinds={"#/texts/0": "section_heading", "#/texts/1": "body", "#/texts/2": "body", "#/texts/3": "body"},
        findings=(RepairFinding(kind=LABEL, block_id="#/texts/0"), RepairFinding(kind=UNFINISHED, block_id="#/texts/1"), RepairFinding(kind=readings.UNDECODABLE, block_id="#/texts/2")),
        ocr=(OcrLineShown(text="Range ..... 30 feet", block_id="#/texts/2", agrees=False), OcrLineShown(text="Morale:", block_id="#/texts/0", agrees=True)),
        abbreviations=("WP: warden points",),
        terms=("vaulting",),
        keywords=("warden",),
    )
    image = PageImage(path="source/audit/page-0002.jpg", sha256="0" * 64, media_type="image/jpeg", size=1, width=1, height=1)
    tables = (block(4, "Roll | Result\n1 | Zorp", "table", page=3), block(5, "2 | Quell", "table", page=4))
    split = RepairNotes(
        kinds={"#/texts/4": "table", "#/texts/5": "table"},
        findings=(RepairFinding(kind=SPLIT_TABLE, block_id="#/texts/4", other_id="#/texts/5"),),
        ocr=(OcrLineShown(text="Roll Result", block_id="#/texts/4", agrees=True),),
    )
    return (
        PageRequest(request_id="probe-f0002", book="probe", page=2, blocks=blocks, image=image, repair=notes),
        PageRequest(request_id="probe-f0003", book="probe", page=3, blocks=tables, repair=split),
    )


PROMPT_VERSION = compute_version([render(r) for r in _probes()])
"""Changes whenever the system prompt, the rendering, or the tool changes."""


def spec(root: Path | None = None):
    """This request as a worker takes it. `root`, the data directory, is
    where the page images are read when sent; with none, a request that
    carries an image is refused (`tagger.page_image`), and the spec serves
    only to size the requests."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION, image_root=root)


# --------------------------------------------------------------------------
# What a request is made from
# --------------------------------------------------------------------------


@dataclass
class Inputs:
    """What the files beside the extraction say, for building requests.
    Each is empty when its file is absent or was made from another
    extraction; `notes` says which."""

    reading: ocr.Reading | None = None
    abbreviations: Mapping[str, str] = field(default_factory=dict)  # short form -> what it stands for
    terms: Mapping[int, tuple[str, ...]] = field(default_factory=dict)  # page -> index terms
    keywords: tuple[str, ...] = ()
    root: Path | None = None  # the data directory, where the page images are looked for; None: no image
    notes: list[str] = field(default_factory=list)


def _same_extraction(data: object, cal: Calibration) -> bool:
    return isinstance(data, dict) and data.get("extraction") == cal.book.extraction_id


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) in pixels of a JPEG or PNG, read from its header, or None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 < len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        length = struct.unpack(">H", data[at + 2 : at + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[at + 5 : at + 9])
            return width, height
        at += 2 + length
    return None


def page_image_ref(root: Path, book: str, page: int) -> PageImage | None:
    """The source audit's picture of a page (`source`), by reference, or
    None when there is none. Furniture is painted out of it (`audit.render`)."""
    home = paths.book_dir(root, book)
    for ext, media in (("jpg", "image/jpeg"), ("png", "image/png")):
        path = paths.source_audit_dir(root, book) / f"page-{page:04d}.{ext}"
        if path.is_file():
            data = path.read_bytes()
            size = image_size(data)
            if size is None:
                return None
            return PageImage(
                path=path.relative_to(home).as_posix(), sha256=hashlib.sha256(data).hexdigest(), media_type=media, size=len(data), width=size[0], height=size[1]
            )
    return None


def images_current(root: Path, cal: Calibration) -> str:
    """'' when the source audit's page pictures were made from this extraction
    and this profile (`paths.source_audit_record`), else why not. A picture
    paints out the furniture its profile ruled when it was drawn; one drawn
    before a ruling, or with no record of what it was drawn from, may show a
    line a later ruling put in furniture, so it is not sent."""
    from . import sourcedoc

    record = paths.source_audit_record(root, cal.book.book)
    made = store.read_json(record) if record.exists() else None
    if not isinstance(made, dict):
        return "the page pictures leave no record of what they were drawn from; make the source again (`source`)"
    if made.get("extraction") != cal.book.extraction_id:
        return "the page pictures were drawn from another extraction; make the source again (`source`)"
    if made.get("profile") != sourcedoc.profile_digest(cal):
        return "the page pictures were drawn with another profile, whose furniture may differ; make the source again (`source`)"
    return ""


def inputs(cal: Calibration, root: Path) -> Inputs:
    """Read what the files beside the extraction say. Absent-safe. Page
    images are looked for only for the pages asked, when the requests are made."""
    book = cal.book.book
    found = Inputs(root=root)
    found.reading = ocr.load(paths.ocr_dir(root, book))
    if found.reading is None:
        found.notes.append("no OCR reading (`ocr`): no reading disagrees, and no OCR line is shown")
    shorts = store.read_json(paths.abbreviations_path(root, book)) if paths.abbreviations_path(root, book).exists() else None
    if _same_extraction(shorts, cal):
        found.abbreviations = {
            s: "; ".join(sense["words"] for sense in x.get("senses", ()) if sense.get("words"))
            for s, x in sorted(shorts.get("abbreviations", {}).items())  # type: ignore[union-attr]
        }
    else:
        found.notes.append("no short forms: abbreviations.json is absent or of another extraction")
    nav = store.read_json(paths.navigation_path(root, book)) if paths.navigation_path(root, book).exists() else None
    if _same_extraction(nav, cal):
        terms: dict[int, list[str]] = {}
        for row in nav.get("index", ()):  # type: ignore[union-attr]
            if isinstance(row.get("page"), int) and row.get("term") and not row.get("why"):
                terms.setdefault(row["page"], []).append(row["term"])
        found.terms = {p: tuple(dict.fromkeys(t)) for p, t in terms.items()}
    else:
        found.notes.append("no index terms: navigation.json is absent or of another extraction")
    registry = paths.tagstore_dir(root, book) / "registry.json"
    kept = store.read_json(registry) if registry.exists() else None
    if _same_extraction(kept, cal):
        found.keywords = tuple(sorted(kept.get("keywords", {})))  # type: ignore[union-attr]
    else:
        found.notes.append("no keywords: tagstore/registry.json is absent or of another extraction")
    return found


# --------------------------------------------------------------------------
# Candidates: deterministic findings only
# --------------------------------------------------------------------------


def _pages_of(block: Block) -> list[int]:
    return sorted({s.page for s in block.spans})


def candidates(cal: Calibration, comparison: readings.Comparison | None) -> tuple[dict[int, list[RepairFinding]], dict[int, set[str]]]:
    """(page -> its findings, page -> ids beyond the page's own flow that the
    request must show: the next page's first blocks, a split's other part)."""
    flow_ids = {b.id for b in cal.flow}
    on: dict[int, list[Block]] = {}
    for b in cal.flow:
        on.setdefault(b.page, []).append(b)
    found: dict[int, list[RepairFinding]] = {}
    extra: dict[int, set[str]] = {}

    def add(page: int, finding: RepairFinding, *more: str) -> None:
        found.setdefault(page, []).append(finding)
        extra.setdefault(page, set()).update(more)

    if comparison is not None:
        for f in comparison.findings:
            if f.kind not in FROM_READINGS or (f.block_id is not None and f.block_id not in flow_ids):
                continue
            if f.kind == readings.UNDECODABLE and f.agreed == f.lines:
                continue  # a symbol or a row of dots, and no letter, was lost: OCR has no word to give
            add(f.page, RepairFinding(kind=f.kind, block_id=f.block_id))
    mended = _mended(cal)
    for block_id in mended:
        block = cal.by_id[block_id]
        page = _pages_of(block)[-1]
        nxt = [b.id for b in on.get(page + 1, ())[:NEXT_PAGE_BLOCKS]]
        add(page, RepairFinding(kind=UNFINISHED, block_id=block_id), *nxt)
    fused = set(cal.fuse.items())
    for kind, a, b in gates.split_candidates(cal):
        if (a, b) in fused or b in cal.unfused:
            continue
        page = _pages_of(cal.by_id[a])[-1]
        add(page, RepairFinding(kind=SPLIT_TABLE if kind == "table" else SPLIT_PICTURE, block_id=a, other_id=b), a, b)
    for block_id, _ in gates.field_lines(cal).items():
        if cal.kind(cal.by_id[block_id]) == "section_heading":
            add(cal.by_id[block_id].page, RepairFinding(kind=LABEL, block_id=block_id))
    return found, extra


def _mended(cal: Calibration) -> tuple[str, ...]:
    """The paragraphs that end with no sentence end and go on in nothing `srd.mend` finds."""
    from . import srd

    return srd.mend(cal, srd.compose(cal)).unfinished


def _ocr_lines(
    cal: Calibration, comparison: readings.Comparison, reading: ocr.Reading, page: int, stamps: frozenset[str]
) -> tuple[tuple[OcrLineShown, ...], bool]:
    """(the OCR lines of a page a request carries, whether a purchaser's line
    stands there unpainted). Lines in furniture are left out, as the page's
    picture paints them out: inside the box of furniture on any page, or of a
    furniture class (`audit._matches_furniture`), as `readings.compare` counts them. Every other line is looked at for a stamp's
    marks, however faint; then lines too faint or too short to compare
    (`readings.SCORE_MIN`, `LETTERS_MIN`) and the page's own number are left out.
    A line read across blocks agrees when it stands in the page's blocks' letters
    run together, or is spelled by the blocks in its row in turn, as
    `readings.compare` counts it."""
    masked = [b for b in cal.book.blocks if cal.kind(b) in ("furniture", "skip")]
    out_ids = {b.id for b in masked}
    # As `readings.compare` and the audit's picture take it: furniture on any page marks where furniture stands,
    # and a line of a furniture class is furniture Docling missed on this page.
    zone = [(s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom) for b in masked for s in b.spans]
    classes = frozenset(audit.furniture_class(b.text) for b in masked if b.label != "picture")
    placed = {(p, line): block_id for block_id, held in comparison.blocks.items() for p, line in held.lines if p == page}
    own = {
        b.id: readings.letters(textnorm.readable(cal.spelled(b.text)))
        for b in cal.book.blocks
        if any(s.page == page for s in b.spans) and b.id not in out_ids
    }
    everything = "".join(own.values())
    out: list[OcrLineShown] = []
    parts = [
        (b.id, own[b.id], (s.bbox.x0, s.bbox.top, s.bbox.x1, s.bbox.bottom))
        for b in cal.book.blocks
        if b.id in own and own[b.id] and b.label != "picture"
        for s in b.spans
        if s.page == page
    ]
    for line in reading.lines.get(page, ()):
        if audit.is_covered(line.box, zone) or audit._matches_furniture(line.text, classes):
            continue
        if gates.holds_stamp_mark(line.text) or (stamps and gates.stamps_in(stamps, line.text)):
            return (), True
        letters = readings.letters(line.text)
        if line.score < readings.SCORE_MIN or len(letters) < readings.LETTERS_MIN or letters == str(cal.folio(page)):
            continue
        block_id = placed.get((page, line))
        if block_id in own:
            agrees = letters in own[block_id]
        else:
            agrees = letters in everything or bool(readings._spelled(line, parts))
        out.append(OcrLineShown(text=line.text, block_id=block_id, agrees=agrees))
    return tuple(out), False


def _words_on(text: str, words: Iterable[str]) -> tuple[str, ...]:
    held = textnorm.keyed(text)
    return tuple(w for w in words if textnorm.holds_words(held, w))


_SHORT = re.compile(r"[A-Za-z][A-Za-z0-9]*")


@dataclass
class Built:
    """Requests, and what was found and not asked."""

    requests: tuple[PageRequest, ...]
    findings: Counter = field(default_factory=Counter)  # kind -> findings on the pages asked
    skipped: Counter = field(default_factory=Counter)  # why -> pages with a finding that are not asked
    no_image: int = 0  # pages asked without a picture: none was written, or no OCR of the page could check it
    unchecked: int = 0  # of those, pages whose picture was there and not sent (`NO_OCR_FOR_IMAGE`)
    stale: int = 0  # of those, pages whose picture was there and not sent because of `stale_why`
    stale_why: str = ""
    notes: tuple[str, ...] = ()


def build(cal: Calibration, found: Inputs, pages: Iterable[int] | None = None, only: Iterable[str] | None = None) -> Built:
    """One request per page that has a finding, in page order. `pages` keeps
    those pages; `only` keeps the findings that name those block ids."""
    reading = found.reading
    comparison = readings.compare(cal, reading) if reading is not None else None
    findings, extra = candidates(cal, comparison)
    keep = None if pages is None else set(pages)
    named = None if only is None else set(only)
    held = {f.block_id for f in gates.gate_repeats(cal).findings} | set(gates.not_to_print(cal))
    stamps = gates.stamp_lines(cal)
    out: list[PageRequest] = []
    made = Built(requests=(), notes=tuple(found.notes))
    made.stale_why = images_current(found.root, cal) if found.root is not None else ""
    for page in sorted(findings):
        if keep is not None and page not in keep:
            continue
        listed = [f for f in findings[page] if named is None or f.block_id in named or f.other_id in named]
        # A held-back part is not shown, so it is not named either.
        listed = [f.model_copy(update={"other_id": None}) if f.other_id in held else f for f in listed]
        if not listed:
            continue
        own = {b.id for b in cal.flow if page in _pages_of(b)}
        if own & held:  # its picture shows that line: the page is not asked
            made.skipped[HELD_BACK] += 1
            continue
        shown_ids = own | (extra.get(page, set()) - held)
        blocks = tuple(b for b in cal.book.blocks if b.id in shown_ids and (b.text.strip() or b.label in ("table", "picture")))
        lines: tuple[OcrLineShown, ...] = ()
        checked = False  # the page's OCR was looked at for a purchaser's line: only then may its picture go
        if reading is not None and comparison is not None and page in reading.lines:
            if page not in comparison.pages:
                made.skipped[OTHER_SIZE] += 1
                continue
            lines, stamped = _ocr_lines(cal, comparison, reading, page, stamps)
            if stamped:
                made.skipped[STAMP_IN_OCR] += 1
                continue
            checked = True
        text = " ".join([*(b.text for b in blocks), *(x.text for x in lines)])
        printed = set(_SHORT.findall(text))
        shorts = tuple(f"{s}: {words}" for s, words in found.abbreviations.items() if s in printed and words)
        image = page_image_ref(found.root, cal.book.book, page) if found.root is not None else None
        if image is not None and not checked:
            image = None
            made.unchecked += 1
        elif image is not None and made.stale_why:
            image = None
            made.stale += 1
        made.no_image += image is None
        made.findings.update(f.kind for f in listed)
        out.append(
            PageRequest(
                request_id=request_id(cal.book.book, page),
                book=cal.book.book,
                page=page,
                blocks=blocks,
                image=image,
                repair=RepairNotes(
                    kinds={b.id: cal.kind(b) for b in blocks},
                    findings=tuple(listed),
                    ocr=lines,
                    abbreviations=shorts,
                    terms=found.terms.get(page, ()),
                    keywords=_words_on(text, found.keywords)[:KEYWORDS_MAX],
                ),
            )
        )
    made.requests = tuple(out)
    return made


def request_id(book: str, page: int) -> str:
    return f"{book}-f{page:04d}"


def build_requests(
    cal: Calibration, pages: Iterable[int] | None = None, only: Iterable[str] | None = None, root: Path | None = None
) -> tuple[PageRequest, ...]:
    """The requests for a book. With no `root` (the data directory) nothing
    beside the extraction is read: no OCR, no page image, no short forms,
    terms or keywords, so only the findings the extraction alone gives make a
    request, and fewer pages are asked than with it."""
    found = inputs(cal, root) if root is not None else Inputs(notes=["no data directory: no OCR, page image, short forms, terms or keywords"])
    return build(cal, found, pages, only).requests


def render_local(built: Built) -> str:
    """What is about to be sent, as counts: structural, no book text."""
    requests = built.requests
    lines = [
        f"fixes     {len(requests)} page(s) with a finding; "
        + (", ".join(f"{n} {k}" for k in FINDINGS if (n := built.findings.get(k))) or "no finding"),
        f"inputs    {sum(1 for r in requests if r.image is not None)} with the page's picture, {built.no_image} without; "
        f"{sum(len(r.repair.ocr) for r in requests if r.repair)} OCR line(s), "
        f"{sum(1 for r in requests if r.repair for x in r.repair.ocr if not x.agrees)} of them shown as differing",
        "not asked " + (", ".join(f"{n} page(s): {why}" for why, n in sorted(built.skipped.items())) or "none"),
    ]
    if built.unchecked:
        lines.append(f"no image  {built.unchecked} page(s): {NO_OCR_FOR_IMAGE}")
    if built.stale:
        lines.append(f"no image  {built.stale} page(s): {built.stale_why}")
    if any(r.image is not None for r in requests):
        lines.append(f"pictures  {SENT_WITH_PICTURES}")
    lines.extend(f"note      {n}" for n in built.notes)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Verification: every id, every word found again, or dropped and counted
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """A proposal code could check. Not a ruling: R1 is the owner's."""

    action: str
    block_id: str
    other_block_id: str = ""
    opening_words: str = ""
    as_extracted: str = ""
    as_printed: str = ""
    role: str = ""


@dataclass(frozen=True)
class FixesPage:
    request_id: str
    page: int
    model: str
    proposals: tuple[Proposal, ...] = ()
    claimed: int = 0
    dropped: Mapping[str, int] = field(default_factory=dict)
    error: str | None = None


def _on(block: Block, page: int) -> bool:
    return any(s.page == page for s in block.spans)


def _stands(text: str, words: str) -> bool:
    """`words` stand whole and in order in `text`: letters and digits alike,
    each word starting and ending where one of the text does, and nothing
    added to the last (`textnorm.holds_words`, no plural)."""
    return textnorm.holds_words(text, words, plural=False)


def _check(request: PageRequest, item: object) -> Proposal | str:
    """The proposal, or why it is dropped.

    A join starts from a block on the asked page and goes on forward, in a
    block after it; its opening words open that block and are two words or
    eight letters at least, or the whole block. A fuse names two tables or
    two pictures, one of them on the asked page, and is held in their order,
    so the pair named both ways is one. A reading and a kind are about a block
    on the asked page. A reading's words stand whole in its block, and its
    replacement, of two letters or digits at least, stands whole within one
    OCR line the request showed as differing: a repair never puts in words
    the page does not print. A table or a picture is no heading and no body
    line."""
    if not isinstance(item, dict) or item.get("action") not in ACTIONS:
        return "malformed"
    get = lambda name: str(item.get(name) or "").strip()  # noqa: E731
    shown = {b.id: b for b in request.blocks}
    action, block_id = item["action"], get("block_id")
    if block_id not in shown:
        return "unknown_block_id"
    block = shown[block_id]
    if action in ("join", "fuse"):
        other_id = get("other_block_id")
        if other_id not in shown:
            return "unknown_block_id"
        if other_id == block_id:
            return "same_block"
        other = shown[other_id]
        if action == "join":
            if not _on(block, request.page):
                return "not_on_page"
            if (other.page, other.order) <= (block.page, block.order):
                return "backwards"
            opening = get("opening_words")
            words = textnorm.fold(opening)
            if not words or not textnorm.fold(other.text).startswith(words):
                return "words_not_at_start"
            if len(opening.split()) < OPENING_MIN_WORDS and len(textnorm.keyed(opening)[0]) < OPENING_MIN_LETTERS and words != textnorm.fold(other.text):
                return "too_short"
            return Proposal(action, block_id, other_id, opening_words=opening)
        if block.label != other.label or block.label not in ("table", "picture"):
            return "not_two_parts"
        if not (_on(block, request.page) or _on(other, request.page)):
            return "not_on_page"
        first, second = sorted((block, other), key=lambda b: (b.page, b.order))
        return Proposal(action, first.id, second.id)
    if not _on(block, request.page):
        return "not_on_page"
    if action == "reading":
        was, now = get("as_extracted"), get("as_printed")
        holds_letters = bool(textnorm.keyed(block.text)[0])
        if len(textnorm.keyed(now)[0]) < readings.LETTERS_MIN:
            return "too_short"
        if not textnorm.keyed(was)[0] and holds_letters:
            return "empty_words"
        if holds_letters and not _stands(block.text, was):
            return "not_in_block"
        shown_lines = [x.text for x in (request.repair.ocr if request.repair else ()) if not x.agrees]
        if not any(_stands(line, now) for line in shown_lines):
            return "not_in_ocr"
        if textnorm.keyed(was)[0] == textnorm.keyed(now)[0]:
            return "no_change"
        return Proposal(action, block_id, as_extracted=was, as_printed=now)
    role = get("role")
    if role not in ROLES:
        return "malformed"
    if block.label in ("table", "picture"):
        return "not_a_line"
    kinds = request.repair.kinds if request.repair else {}
    if (role == "heading") == (kinds.get(block_id) in HEADING_KINDS):
        return "no_change"
    return Proposal(action, block_id, role=role)


def verify(request: PageRequest, raw: RawTagResult) -> FixesPage:
    """Re-execute one response against the request it answers, and nothing else."""
    base = {"request_id": request.request_id, "page": request.page, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return FixesPage(**base, error=raw.error or "no payload")
    listed = raw.payload.get("proposals") if isinstance(raw.payload, dict) else None
    if not isinstance(listed, list):
        return FixesPage(**base, error="schema_invalid")
    kept: list[Proposal] = []
    dropped: Counter[str] = Counter()
    for item in listed:
        got = _check(request, item)
        if isinstance(got, str):
            dropped[got] += 1
        elif got in kept:
            dropped["repeated"] += 1
        else:
            kept.append(got)
    return FixesPage(**base, proposals=tuple(kept), claimed=len(listed), dropped=dict(sorted(dropped.items())))


def verify_all(requests: Sequence[PageRequest], raws: Iterable[RawTagResult]) -> tuple[FixesPage, ...]:
    """One verified page per request; a request with no response is an error page."""
    by_id = {r.request_id: r for r in raws}
    return tuple(
        verify(q, by_id[q.request_id]) if q.request_id in by_id else FixesPage(q.request_id, q.page, "", error="no stored response") for q in requests
    )


def render_summary(pages: Sequence[FixesPage]) -> str:
    """Counts only: what was sent, proposed, kept, and dropped, and why."""
    dropped: Counter[str] = Counter()
    for page in pages:
        dropped.update(page.dropped)
    actions = Counter(p.action for page in pages for p in page.proposals)
    lines = [
        f"fixes     {len(pages)} page(s) asked, {sum(1 for p in pages if p.error)} with errors, {sum(1 for p in pages if not p.error and not p.claimed)} with nothing proposed",
        f"proposals {sum(p.claimed for p in pages)} made, {sum(len(p.proposals) for p in pages)} kept: "
        + (", ".join(f"{actions[a]} {a}" for a in ACTIONS if actions.get(a)) or "none"),
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "none"),
        "not done  nothing is written to a profile or the source: applying a proposal is the owner's ruling R1",
    ]
    lines.extend(f"  {p.request_id} error: {textnorm.snippet(p.error)}" for p in pages if p.error)
    return "\n".join(lines)


def stored(root: Path, cal: Calibration) -> tuple[tuple[FixesPage, ...] | None, str]:
    """(the verified proposals of the book's newest collected corrections run
    made from this extraction, the run's name), or (None, why). Verified again
    from the stored requests and responses."""
    home = paths.book_dir(root, cal.book.book) / "fixes"
    for raw in sorted(home.glob("*/*/raw.jsonl"), key=lambda p: -p.stat().st_mtime):
        batch = store.read_json(raw.with_name("batch.json")) if raw.with_name("batch.json").exists() else None
        if not isinstance(batch, dict) or batch.get("extraction") != cal.book.extraction_id:
            continue
        requests = store.read_jsonl(raw.with_name("requests.jsonl"), PageRequest)
        if batch.get("collected_sha") != store.jsonl_digest(requests):
            continue
        return verify_all(requests, store.read_jsonl(raw, RawTagResult)), f"{raw.parent.parent.name}/{raw.parent.name}"
    return None, "no corrections run (`fixes`) is collected for this extraction"


def bound(root: Path):
    """This module as `cli._locate` takes a kind of request, reading what lies
    beside the extraction under `root` and the page images from there when sent."""
    from types import SimpleNamespace

    last: dict[str, Built] = {}

    def build_for(cal: Calibration, pages: Iterable[int] | None = None, only: Iterable[str] | None = None) -> tuple[PageRequest, ...]:
        last["built"] = build(cal, inputs(cal, root), pages, only)
        return last["built"].requests

    return SimpleNamespace(
        DEFAULT_MAX_TOKENS=DEFAULT_MAX_TOKENS,
        PROMPT_VERSION=PROMPT_VERSION,
        spec=lambda: spec(root),
        build_requests=build_for,
        render_local=lambda cal, requests: render_local(last["built"]) if "built" in last else f"fixes     {len(requests)} page(s)",
        verify_all=verify_all,
        render_summary=render_summary,
    )
