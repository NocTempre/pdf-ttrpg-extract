"""What each picture depicts, said by a model shown the picture (D153).

A request is one picture of the flow (`booklayout.reading_order`): its crop,
as `source` stored it under the source document (`assets/pictures`), and its
captions. A picture fused across a page turn is one request, its parts set
side by side in one crop, as `source` made it. The crop is the page cut to
the picture's box, with every purchaser's line `source` found painted out
(`pictures.crop_all`); where `source` took the picture whole from the PDF,
its crop of the page is sent, not the PDF's own picture, as the laid-out
book prints it (`booklayout.kept_art`).

The crop is held by reference (`PageImage`) and read and checked by its
digest when sent (`tagger.page_image`), as the corrections step's page image
is (`modelfixes`). It goes only when:
- the record of the crops names this extraction and this profile
  (`crops_current`): a crop drawn before a ruling may show a line a later
  ruling found to be a purchaser's;
- no block the repeats gate holds back stands in the picture's box, unpainted
  in the crop (`HELD_BACK`), and no block there, of any kind, holds a stamp's
  marks that is not a purchaser's line the crop paints out (`STAMP_IN_BOX`);
- the page's OCR was looked at, and no OCR line in the picture's box holds a
  purchaser's line (`NO_OCR`, `STAMP_IN_OCR`): a line drawn as pixels is not
  in the PDF's text, and only OCR sees it. A line within the box of a block
  holding one of the book's purchaser's lines is painted out of the crop
  (`pictures._stamped_boxes`), and does not keep the picture back.
A picture with no crop to send is not asked: without it there is nothing to
describe. A caption the repeats gate holds back is left out of its request.
Text printed inside a picture is not shown as text; the crop shows it.

Beside the picture the request shows the text around it, so a picture of a
character or creature the book names is tagged by that name (the owner,
2026-12-16): the heading it stands under, and up to `CONTEXT_BLOCKS` text
blocks of the flow before it and after it in reading order, each cut to
`CONTEXT_CHARS` when shown. They are context (`PageRequest.context_before`,
`context_after`): nothing names them. A block the repeats gate holds back, or
one holding a purchaser's line, is left out, and counted.

The model locates and describes; it never judges. It names the kinds of
thing the picture shows, from a fixed list, and up to eight short subject
words, names the book gives what is drawn among them. The tool has no
field of confidence and none of pass or fail.

What code checks (`verify`): each kind is one of the list, at most three,
none twice; each subject is one to four words of at most forty characters
holding a letter, at most eight, none twice. A subject is marked when its
words stand in a caption of the request (`Subject.in_caption`) or in the text
shown around it (`Subject.in_text`), so a search can tell a name the book
prints from a word only seen.
Everything else is dropped and counted by its reason. Whether the picture
shows what is said is a reader's to say: code cannot see it.

The answers are stored with their run (`stored`), as every model step's are.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import audit, gates, ocr, paths, readings, store, textnorm
from .calibration import Calibration
from .models import BBox, Block, PageImage, PageRequest, RawTagResult, Span

VERSION_PREFIX = "depicts1"
TOOL_NAME = "record_depiction"
DEFAULT_MAX_TOKENS = 1_000
KINDS = ("creature", "character", "map", "diagram", "ornament", "scene", "object", "text", "other")
KINDS_MAX = 3
SUBJECTS_MAX = 8
SUBJECT_WORDS_MAX = 4
SUBJECT_CHARS_MAX = 40
CONTEXT_BLOCKS = 3
"""Text blocks of the flow shown before the picture, and as many after it."""
CONTEXT_CHARS = 600
"""Characters of a context block shown, at most; a longer one is cut at a word."""
CONTEXT_KINDS = ("heading", "section_heading", "body", "table")

# Why a picture of the flow is not asked, as `Built.skipped` counts them.
PART = "a later part of a picture fused across a page turn: asked with its first part"
NO_CROP = "no crop of it is stored for this extraction (`source` with the PDF)"
HELD_BACK = "a block the repeats gate holds back stands in its box, and the crop may show it"
NO_OCR = "no OCR reading of its page says its box holds no purchaser's line"
STAMP_IN_BOX = "a block in its box holds a stamp's marks the crop does not paint out"
OTHER_SIZE = "its page's OCR reading is of another page size"
STAMP_IN_OCR = "OCR reads a purchaser's line in its box that the crop does not paint out"
CAPTION_HELD = "caption(s) the repeats gate holds back, left out of their request"
CONTEXT_HELD = "block(s) of text around a picture the repeats gate holds back, or holding a purchaser's line, left out"

SENT_WITH_PICTURES = (
    "each request is a picture; a server that reads no pictures may ignore it or refuse the request, "
    "and its answers then rest on the caption alone"
)

SYSTEM_PROMPT = """You are shown one picture from a printed tabletop roleplaying rulebook, cut from its page, the caption printed with it, if any, and the text printed around it: the heading it stands under and the passages just before and after it. Say what the picture shows, so the book's pictures can be searched and filtered. You never judge, rate, or summarise the book. Separate code checks the form of your answer and discards what does not fit it.

Call the tool record_depiction exactly once, with:
- kinds: what the picture shows, the most prominent first, one to three of:
  - "creature": a monster, beast or other being that is not a person;
  - "character": a person, or a being drawn as one (an adventurer, a villager, a god in human form);
  - a monster drawn as a person, a humanoid such as a goblin, an orc or a lizardman, is a "creature"; it is also a "character" only when the caption or the text names it as an individual (a goblin chief called by his name): then give "creature" and "character", and its name as a subject. An unnamed goblin is a "creature" only;
  - "map": a map, floor plan or chart of a place;
  - "diagram": a drawing that explains a rule or a layout: a grid, an area of effect, a sheet, a flow;
  - "ornament": decoration: a border, a flourish, a dingbat, a texture, a logo;
  - "scene": a place or an event shown as a whole, a landscape, a battle, a town;
  - "object": an item, a weapon, a piece of gear, a vehicle, a building shown alone;
  - "text": mostly words or a table set as a picture;
  - "other": none of these.
- subjects: up to eight short subjects the picture shows, each one to four words (for example "dragon", "spiral staircase", "dwarf warrior", "hex grid"). Where the caption or the text around the picture names who or what is drawn (a named character, creature, place or item), give that name as a subject, copied as printed, and also what is drawn (for example "Ser Hollin" and "knight"). Use the caption's own words where they fit. An empty list when the picture shows nothing nameable.

The text around the picture is there to name what is drawn. Name nothing the text speaks of that the picture does not show: a picture beside a passage need not show it. Say only what you can see in the picture or read in the caption and the text."""


def tool_definition() -> dict:
    """The one tool. Both fields required, so strict schemas hold on every
    connection. Refuses a field that reads as a verdict (`prompt.verdict_fields`)."""
    from . import prompt

    schema = {
        "type": "object",
        "properties": {
            "kinds": {"type": "array", "items": {"type": "string", "enum": list(KINDS)}, "description": "one to three, the most prominent first"},
            "subjects": {"type": "array", "items": {"type": "string"}, "description": "up to eight, each one to four words"},
        },
        "required": ["kinds", "subjects"],
        "additionalProperties": False,
    }
    judged = prompt.verdict_fields(schema)
    if judged:
        raise prompt.SchemaError(f"depiction schema carries verdict-like field(s): {', '.join(judged)}")
    return {"name": TOOL_NAME, "description": "Record what the picture shows.", "input_schema": schema}


# --------------------------------------------------------------------------
# Rendering: from the request alone
# --------------------------------------------------------------------------


def render(request: PageRequest) -> str:
    """The user message for one picture. Deterministic; reads no file."""
    shown = [b for b in request.blocks if b.label == "picture"]
    captions = [b for b in request.blocks if b.label == "caption"]
    lines = [
        f"A picture on page {request.page}" + (f", in {len(shown)} parts set side by side" if len(shown) > 1 else "") + ". "
        + ("It is attached." if request.image is not None else "No picture is attached."),
        "",
    ]
    if captions:
        lines.append("Its caption:" if len(captions) == 1 else "Its captions:")
        lines.extend(textnorm.clean(b.text) for b in captions)
    else:
        lines.append("It has no caption.")
    for title, blocks in (("Text printed before it:", request.context_before), ("Text printed after it:", request.context_after)):
        if blocks:
            lines.extend(["", title, *(_context_line(b) for b in blocks)])
    return "\n".join(lines)


def shown_text(block: Block) -> str:
    """A context block's text as a request shows it: cleaned, and cut at a word to `CONTEXT_CHARS`."""
    text = textnorm.clean(block.text)
    if len(text) <= CONTEXT_CHARS:
        return text
    cut = text[:CONTEXT_CHARS].rsplit(" ", 1)[0]
    return f"{cut} ..."


def _context_line(block: Block) -> str:
    return ("Heading: " if block.label in ("section_header", "title") else "") + shown_text(block)


def compute_version(rendered: Iterable[str]) -> str:
    material = json.dumps(
        {"system": SYSTEM_PROMPT, "tool": tool_definition(), "rendered": list(rendered), "limits": [KINDS_MAX, SUBJECTS_MAX, SUBJECT_WORDS_MAX, SUBJECT_CHARS_MAX, CONTEXT_BLOCKS, CONTEXT_CHARS], "context": CONTEXT_KINDS},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{VERSION_PREFIX}-{hashlib.sha256(material.encode('ascii')).hexdigest()[:10]}"


def _probes() -> tuple[PageRequest, ...]:
    """Fixed synthetic requests through `render`, so a change to how a request
    is shown changes the version: one picture with a caption, its crop, a
    heading and text around it, one cut; two parts with none, no crop and no
    text around them."""

    def block(n: int, label: str, text: str = "", page: int = 2) -> Block:
        prefix = "pictures" if label == "picture" else "texts"
        return Block(id=f"#/{prefix}/{n}", order=n, label=label, spans=(Span(page=page, bbox=BBox(x0=54.0, top=50.0 + 20 * n, x1=294.0, bottom=60.0 + 20 * n)),), text=text)

    image = PageImage(path="source/assets/pictures/0.png", sha256="0" * 64, media_type="image/png", size=1, width=1, height=1)
    return (
        PageRequest(
            request_id="probe-g00000", book="probe", page=2, blocks=(block(0, "picture"), block(1, "caption", "The vorl at rest.")), image=image,
            context_before=(block(4, "section_header", "Vorls"), block(5, "text", "Hollin the vorl " * 60)), context_after=(block(6, "text", "Each vorl wakes at dusk."),),
        ),
        PageRequest(request_id="probe-g00002", book="probe", page=3, blocks=(block(2, "picture", page=3), block(3, "picture", page=4))),
    )


PROMPT_VERSION = compute_version([render(r) for r in _probes()])
"""Changes whenever the system prompt, the rendering, the tool or a limit changes."""


def spec(root: Path | None = None):
    """This request as a worker takes it. `root`, the data directory, is
    where the crops are read when sent; with none, a request that carries
    one is refused (`tagger.page_image`), and the spec serves only to size."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, PROMPT_VERSION, image_root=root)


# --------------------------------------------------------------------------
# What a request is made from
# --------------------------------------------------------------------------


def crops_current(root: Path, cal: Calibration) -> str:
    """'' when the record of the source document's crops (`assets/pictures.json`)
    names this extraction and this profile, else why not. A crop paints out
    the purchaser's lines found when it was cut; one cut before a ruling, or
    linked again by a `source` run with no PDF, may show what a later ruling
    found, so it is not sent. A record written before crops named their
    profile names none, and is refused."""
    from . import pictures, sourcedoc

    record = paths.source_dir(root, cal.book.book) / "assets" / pictures.RECORD
    made = store.read_json(record) if record.is_file() else None
    if not isinstance(made, dict):
        return "no crop of a picture is stored; make the source with the PDF (`source`)"
    if made.get("extraction") != cal.book.extraction_id:
        return "the crops were cut from another extraction; make the source again with the PDF (`source`)"
    if made.get("profile") != sourcedoc.profile_digest(cal):
        return "the crops name no profile or another, whose purchaser's lines may differ; make the source again with the PDF (`source`)"
    return ""


def captions_of(flow: Sequence[Block], at: int) -> list[Block]:
    """The captions of the picture at `flow[at]`, as the laid-out book pairs
    them (`booklayout.kept_art`): those Docling filed under it, and a caption
    next to it in reading order that is filed under nothing or under it."""
    block = flow[at]
    found = [b for b in flow if b.label == "caption" and b.parent_id == block.id]
    for near in (at - 1, at + 1):
        if 0 <= near < len(flow) and flow[near].label == "caption" and flow[near].parent_id in (None, block.id) and flow[near] not in found:
            found.append(flow[near])
    return found


def _box(span: Span) -> audit.Box:
    return (span.bbox.x0, span.bbox.top, span.bbox.x1, span.bbox.bottom)


def _in_box(cal: Calibration, ids: set[str], page: int, box: audit.Box) -> bool:
    """Whether a block of `ids` has a span on `page` that meets `box`."""
    return any(s.page == page and audit.intersect(_box(s), box) is not None for i in ids for s in cal.by_id[i].spans)


def _stamped(line: ocr.Line, stamps: frozenset[str]) -> bool:
    return gates.holds_stamp_mark(line.text) or bool(stamps and gates.stamps_in(stamps, line.text))


@dataclass
class Built:
    """Requests, and what was not asked and why."""

    requests: tuple[PageRequest, ...]
    pictures: int = 0  # pictures of the flow
    skipped: Counter = field(default_factory=Counter)  # why -> pictures not asked
    captions_held: int = 0
    context_held: int = 0
    stale_why: str = ""  # why no crop is sent, when the crops are not current
    notes: tuple[str, ...] = ()


def build(cal: Calibration, root: Path | None, pages: Iterable[int] | None = None, only: Iterable[str] | None = None) -> Built:
    """One request per picture of the flow that can be sent, in reading
    order. `pages` keeps the pictures on those pages; `only` those whose id,
    or a part's id, is named. With no `root` (the data directory) no crop is
    found and nothing is asked."""
    from . import booklayout, pictures

    flow = booklayout.reading_order(cal)
    keep = None if pages is None else set(pages)
    named = None if only is None else set(only)
    made = Built(requests=())
    if root is None:
        made.notes = ("no data directory: no crop is found, and nothing is asked",)
    home = paths.source_dir(root, cal.book.book) if root is not None else None
    groups = booklayout._groups(home, cal) if home is not None else [(b.id,) for b in flow if b.label == "picture"]
    group_of = {g[0]: g for g in groups}
    later = {p for g in groups for p in g[1:]}
    crops = {p.block_id: p for p in pictures.stored(home, cal.book.extraction_id, groups, NO_CROP)} if home is not None else {}
    made.stale_why = crops_current(root, cal) if root is not None else ""
    reading = ocr.load(paths.ocr_dir(root, cal.book.book)) if root is not None else None
    comparable = set(readings.compare(cal, reading).pages) if reading is not None else set()
    if root is not None and reading is None:
        made.notes = (*made.notes, f"no OCR reading (`ocr`): {NO_OCR}, so no picture is asked")
    held = {f.block_id for f in gates.gate_repeats(cal).findings} | set(gates.not_to_print(cal))
    stamps = gates.stamp_lines(cal)
    painted = pictures._stamped_boxes(cal, stamps)  # what `crop_all` paints out of every crop: each block holding one
    out: list[PageRequest] = []
    for at, block in enumerate(flow):
        if block.label != "picture":
            continue
        group = group_of.get(block.id, (block.id,))
        if keep is not None and not any(cal.by_id[p].page in keep for p in group):
            continue
        if named is not None and not named.intersection(group):
            continue
        made.pictures += 1
        if block.id in later:
            made.skipped[PART] += 1
            continue
        crop = crops.get(block.id)
        if crop is None or crop.file is None:
            made.skipped[NO_CROP] += 1
            continue
        if made.stale_why:
            made.skipped[made.stale_why] += 1
            continue
        parts = [cal.by_id[p] for p in group]
        if any(_in_box(cal, held - set(group), s.page, _box(s)) for p in parts for s in p.spans):
            made.skipped[HELD_BACK] += 1
            continue
        # The crop paints out a block holding one of the book's purchaser's lines; a line with a stamp's
        # marks printed once (in lettering, a caption, a footnote) is no repeating line and is not painted.
        if any(
            _in_box(cal, {b.id}, s.page, _box(s)) and gates.holds_stamp_mark(b.text) and not (stamps and gates.stamps_in(stamps, b.text))
            for b in cal.book.blocks if b.id not in group and b.text
            for p in parts for s in p.spans
        ):
            made.skipped[STAMP_IN_BOX] += 1
            continue
        on = sorted({s.page for p in parts for s in p.spans})
        if reading is None or any(p not in reading.lines for p in on):
            made.skipped[NO_OCR] += 1
            continue
        if any(p not in comparable for p in on):
            made.skipped[OTHER_SIZE] += 1
            continue
        boxes = [(s.page, _box(s)) for p in parts for s in p.spans]
        if any(
            _stamped(line, stamps)
            for page, box in boxes
            for line in reading.lines[page]
            if audit.intersect(line.box, box) is not None and not audit.is_covered(line.box, painted.get(page, []))
        ):
            made.skipped[STAMP_IN_OCR] += 1
            continue
        image = crop_ref(root, cal.book.book, home, crop)
        if image is None:
            made.skipped[NO_CROP] += 1
            continue
        captions = captions_of(flow, at)
        shown = [c for c in captions if c.id not in held and not (stamps and gates.stamps_in(stamps, c.text))]
        made.captions_held += len(captions) - len(shown)
        before, after, left_out = context_of(cal, flow, at, group, held, stamps)
        made.context_held += left_out
        out.append(
            PageRequest(
                request_id=request_id(cal.book.book, block), book=cal.book.book, page=block.page, blocks=(*parts, *shown), image=image,
                context_before=before, context_after=after,
            )
        )
    made.requests = tuple(out)
    return made


def context_of(
    cal: Calibration, flow: Sequence[Block], at: int, group: Sequence[str], held: set[str], stamps: frozenset[str]
) -> tuple[tuple[Block, ...], tuple[Block, ...], int]:
    """(the text before the picture, the text after it, blocks left out):
    up to `CONTEXT_BLOCKS` text blocks of the flow on each side in reading
    order, pictures and captions passed over, and the heading the picture
    stands under first when it is not among those before. A block held back
    or holding a purchaser's line is left out and counted, and not replaced."""
    left_out = 0

    def text(b: Block) -> bool:
        return b.id not in group and b.label not in ("picture", "caption") and cal.kind(b) in CONTEXT_KINDS and bool(b.text.strip())

    def ok(b: Block) -> bool:
        nonlocal left_out
        if b.id in held or gates.holds_stamp_mark(b.text) or (stamps and gates.stamps_in(stamps, b.text)):
            left_out += 1
            return False
        return True

    earlier = [b for b in reversed(flow[:at]) if text(b)]
    before = earlier[:CONTEXT_BLOCKS]
    heading = next((b for b in earlier if cal.kind(b) in ("heading", "section_heading")), None)
    if heading is not None and heading not in before:
        before.append(heading)
    after = [b for b in flow[at + 1 :] if text(b)][:CONTEXT_BLOCKS]
    before = [b for b in reversed(before) if ok(b)]
    after = [b for b in after if ok(b)]
    return tuple(before), tuple(after), left_out


def crop_ref(root: Path, book: str, home: Path, crop) -> PageImage | None:
    """The crop a stored picture (`pictures.Picture`) is printed as, by
    reference from the book's folder: its crop of the page where `source`
    took the picture whole, else its one file. None when the file is not a
    PNG or JPEG whose size can be read."""
    from .modelfixes import image_size

    rel = str((crop.crop or {}).get("file") or crop.file)
    path = home / rel
    data = path.read_bytes()
    size = image_size(data)
    if size is None:
        return None
    media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    return PageImage(
        path=path.relative_to(paths.book_dir(root, book)).as_posix(), sha256=hashlib.sha256(data).hexdigest(), media_type=media, size=len(data), width=size[0], height=size[1]
    )


def request_id(book: str, block: Block) -> str:
    return f"{book}-g{block.order:05d}"


def build_requests(cal: Calibration, pages: Iterable[int] | None = None, only: Iterable[str] | None = None, root: Path | None = None) -> tuple[PageRequest, ...]:
    """The requests for a book. With no `root` (the data directory) no crop is found and nothing is asked."""
    return build(cal, root, pages, only).requests


def render_local(built: Built) -> str:
    """What is about to be sent, as counts: structural, no book text."""
    requests = built.requests
    lines = [
        f"depicts   {built.pictures} picture(s) of the flow, {len(requests)} to ask; "
        f"{sum(1 for r in requests if any(b.label == 'caption' for b in r.blocks))} with a caption, "
        f"{sum(len(r.context_before) + len(r.context_after) for r in requests)} block(s) of text around them",
        "not asked " + (", ".join(f"{n}: {why}" for why, n in sorted(built.skipped.items())) or "none"),
    ]
    if built.captions_held:
        lines.append(f"captions  {built.captions_held} {CAPTION_HELD}")
    if built.context_held:
        lines.append(f"context   {built.context_held} {CONTEXT_HELD}")
    if requests:
        lines.append(f"pictures  {SENT_WITH_PICTURES}")
    lines.extend(f"note      {n}" for n in built.notes)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Verification: the form of every answer, or dropped and counted
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Subject:
    words: str
    in_caption: bool = False  # its words stand whole in a caption of the request (`textnorm.holds_words`)
    in_text: bool = False  # its words stand whole in the text shown around the picture (`shown_text`)


@dataclass(frozen=True)
class Depicted:
    """What a model said a picture shows, in the form code checked. Not a
    finding: whether the picture shows it is a reader's to say."""

    request_id: str
    picture_id: str
    page: int
    model: str
    kinds: tuple[str, ...] = ()
    subjects: tuple[Subject, ...] = ()
    claimed: int = 0  # kinds and subjects given
    dropped: Mapping[str, int] = field(default_factory=dict)
    error: str | None = None


_SPACE = re.compile(r"\s+")


def _subject(text: object) -> str | tuple[str, str]:
    """The subject's words, spaces made single, or (why it is dropped, '')."""
    if not isinstance(text, str):
        return ("malformed", "")
    words = _SPACE.sub(" ", text).strip()
    if not any(c.isalpha() for c in words):
        return ("no_letters", "")
    if len(words.split(" ")) > SUBJECT_WORDS_MAX or len(words) > SUBJECT_CHARS_MAX:
        return ("too_long", "")
    return words


def verify(request: PageRequest, raw: RawTagResult) -> Depicted:
    """Re-execute one response against the request it answers, and nothing else."""
    pictures_ = [b for b in request.blocks if b.label == "picture"]
    base = {"request_id": request.request_id, "picture_id": pictures_[0].id if pictures_ else "", "page": request.page, "model": raw.model}
    if raw.error is not None or raw.payload is None:
        return Depicted(**base, error=raw.error or "no payload")
    kinds, subjects = (raw.payload.get("kinds"), raw.payload.get("subjects")) if isinstance(raw.payload, dict) else (None, None)
    if not isinstance(kinds, list) or not isinstance(subjects, list):
        return Depicted(**base, error="schema_invalid")
    dropped: Counter[str] = Counter()
    kept_kinds: list[str] = []
    for kind in kinds:
        if kind not in KINDS:
            dropped["unknown_kind"] += 1
        elif kind in kept_kinds:
            dropped["repeated"] += 1
        elif len(kept_kinds) >= KINDS_MAX:
            dropped["too_many"] += 1
        else:
            kept_kinds.append(kind)
    if not kept_kinds:
        dropped["no_kind"] += 1
    captions = " \n ".join(b.text for b in request.blocks if b.label == "caption")
    held = textnorm.keyed(captions)
    around = " \n ".join(shown_text(b) for b in (*request.context_before, *request.context_after))
    near = textnorm.keyed(around)
    kept: list[Subject] = []
    seen: set[str] = set()
    for item in subjects:
        got = _subject(item)
        if isinstance(got, tuple):
            dropped[got[0]] += 1
            continue
        key = textnorm.fold(got)
        if key in seen:
            dropped["repeated"] += 1
        elif len(kept) >= SUBJECTS_MAX:
            dropped["too_many"] += 1
        else:
            seen.add(key)
            kept.append(Subject(got, in_caption=bool(captions) and textnorm.holds_words(held, got), in_text=bool(around) and textnorm.holds_words(near, got)))
    return Depicted(**base, kinds=tuple(kept_kinds), subjects=tuple(kept), claimed=len(kinds) + len(subjects), dropped=dict(sorted(dropped.items())))


def verify_all(requests: Sequence[PageRequest], raws: Iterable[RawTagResult]) -> tuple[Depicted, ...]:
    """One verified picture per request; a request with no response is an error."""
    by_id = {r.request_id: r for r in raws}
    out = []
    for q in requests:
        if q.request_id in by_id:
            out.append(verify(q, by_id[q.request_id]))
        else:
            first = next((b.id for b in q.blocks if b.label == "picture"), "")
            out.append(Depicted(q.request_id, first, q.page, "", error="no stored response"))
    return tuple(out)


def render_summary(pictures_: Sequence[Depicted]) -> str:
    """Counts only: what was asked, said, kept and dropped, and why. No subject is printed."""
    dropped: Counter[str] = Counter()
    for p in pictures_:
        dropped.update(p.dropped)
    kinds = Counter(k for p in pictures_ for k in p.kinds)
    subjects = [s for p in pictures_ for s in p.subjects]
    lines = [
        f"depicts   {len(pictures_)} picture(s) asked, {sum(1 for p in pictures_ if p.error)} with errors, {sum(1 for p in pictures_ if not p.error and not p.kinds)} with no kind kept",
        "kinds     " + (", ".join(f"{kinds[k]} {k}" for k in KINDS if kinds.get(k)) or "none"),
        f"subjects  {len(subjects)} kept, {sum(s.in_caption for s in subjects)} of them in a caption, {sum(s.in_text for s in subjects)} in the text around",
        "dropped   " + (", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "none"),
        "not done  whether a picture shows what is said is not checked: code cannot see it, a reader must",
    ]
    lines.extend(f"  {p.request_id} error: {textnorm.snippet(p.error)}" for p in pictures_ if p.error)
    return "\n".join(lines)


def stored(root: Path, cal: Calibration) -> tuple[tuple[Depicted, ...] | None, str]:
    """(what the book's newest collected run made from this extraction says
    each picture shows, the run's name), or (None, why). Verified again from
    the stored requests and responses."""
    home = paths.book_dir(root, cal.book.book) / "depicts"
    for raw in sorted(home.glob("*/*/raw.jsonl"), key=lambda p: -p.stat().st_mtime):
        batch = store.read_json(raw.with_name("batch.json")) if raw.with_name("batch.json").exists() else None
        if not isinstance(batch, dict) or batch.get("extraction") != cal.book.extraction_id:
            continue
        requests = store.read_jsonl(raw.with_name("requests.jsonl"), PageRequest)
        if batch.get("collected_sha") != store.jsonl_digest(requests):
            continue
        return verify_all(requests, store.read_jsonl(raw, RawTagResult)), f"{raw.parent.parent.name}/{raw.parent.name}"
    return None, "no picture run (`depicts`) is collected for this extraction"


def bound(root: Path):
    """This module as `cli._locate` takes a kind of request, reading the
    crops and the OCR under `root`, and the crops from there when sent."""
    from types import SimpleNamespace

    last: dict[str, Built] = {}

    def build_for(cal: Calibration, pages: Iterable[int] | None = None, only: Iterable[str] | None = None) -> tuple[PageRequest, ...]:
        last["built"] = build(cal, root, pages, only)
        return last["built"].requests

    return SimpleNamespace(
        DEFAULT_MAX_TOKENS=DEFAULT_MAX_TOKENS,
        PROMPT_VERSION=PROMPT_VERSION,
        spec=lambda: spec(root),
        build_requests=build_for,
        render_local=lambda cal, requests: render_local(last["built"]) if "built" in last else f"depicts   {len(requests)} picture(s)",
        verify_all=verify_all,
        render_summary=render_summary,
    )
