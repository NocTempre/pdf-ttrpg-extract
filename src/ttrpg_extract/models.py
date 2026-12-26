"""Shared contracts for the mechanics-index pipeline.

Every stage exchanges these types. Modules import them and never redefine them;
a change here is a contract change and is recorded in docs/DECISIONS.md.

Pipeline:  PDF -> BookBlocks -> PageRequest -> RawTagResult -> VerifiedPage
           -> Entry / Instance -> gates -> index

Geometry is always top-origin points: (x0, top) is the upper-left corner,
(x1, bottom) the lower-right, and top < bottom. Page numbers are 1-based PDF
pages; the printed folio is derived once, through BookProfile.folio_offset.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

SCHEMA_VERSION = 1


class Model(BaseModel):
    """Base: immutable, and unknown fields are an error (no silent drift)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------
# Extraction: what Docling saw, normalized once
# --------------------------------------------------------------------------


class BBox(Model):
    """Top-origin points."""

    x0: float
    top: float
    x1: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def width(self) -> float:
        return self.x1 - self.x0


class Fingerprint(Model):
    """Identifies a book across customer copies.

    Page count plus the PDF metadata title. Never a file hash: storefront
    watermarks make every customer copy hash differently.
    """

    page_count: int
    title: str


class Span(Model):
    """One placement of a block on a page."""

    page: int
    bbox: BBox


BlockLabel = Literal[
    "text",
    "section_header",
    "title",
    "list_item",
    "table",
    "caption",
    "footnote",
    "picture",
    "formula",
    "code",
    "page_header",
    "page_footer",
    "other",
]


class Block(Model):
    """One layout block from the saved Docling extraction.

    `id` is Docling's own reference (e.g. "#/texts/12", "#/tables/3"). It is
    stable for one saved Docling JSON and meaningless across re-extractions.
    """

    id: str
    order: int = Field(description="Dense 0-based reading-order ordinal across the book.")
    label: BlockLabel
    spans: tuple[Span, ...] = Field(min_length=1, description="First span is the primary placement.")
    text: str = Field(description="Block text. Empty for pictures. Tables: rows joined by newline, cells by ' | '.")
    furniture: bool = Field(default=False, description="Docling marked it page furniture (header, footer).")
    heading_level: int | None = None
    table_shape: tuple[int, int] | None = Field(default=None, description="(rows, cols) for tables.")
    parent_id: str | None = Field(
        default=None,
        description="The item this block hangs from in Docling's tree: a caption or footnote under its table or picture, text inside a picture. None for ordinary flow.",
    )

    @property
    def page(self) -> int:
        return self.spans[0].page

    @property
    def bbox(self) -> BBox:
        return self.spans[0].bbox


class BookBlocks(Model):
    """One book's blocks in reading order: the single source of location truth."""

    schema_version: int = SCHEMA_VERSION
    book: str = Field(description="Short alias chosen by the operator, e.g. 'rules'.")
    fingerprint: Fingerprint
    docling_version: str
    page_sizes: dict[int, tuple[float, float]] = Field(description="page -> (width, height) in points.")
    blocks: tuple[Block, ...]

    @property
    def extraction_id(self) -> str:
        """Identity of this extraction: a digest of the Docling version and
        every block. A profile, a ledger, or a stored request made from one
        extraction names it, and is refused against any other."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Per-book calibration
# --------------------------------------------------------------------------

UnreadKind = Literal["names", "licence", "index", "contents"]
OverrideAction = Literal["heading", "body", "furniture", "skip", "name_table"]


class BlockOverride(Model):
    """An authored per-block ruling for a page where detection fails.

    `skip` records that no entry should claim the block; it then counts as
    captured rather than residue. `name_table` is for a table block only and
    leaves it a table for every stage: it says the table opens with the name
    of the thing whose fields it holds, so a heading container opens at it
    (`containers`), and a table no entry claims, itself or one under it on its
    page, is called by its first cell (`tables.with_tables`). Where the
    extraction drew the name into one cell with a level or a field,
    `name_words` says how many words of that cell are the name; the name is
    then those words as printed, and nothing is written by hand. `reason` is
    mandatory: an override without one cannot be audited later.
    """

    block_id: str
    action: OverrideAction
    reason: str = Field(min_length=1)
    name_words: int | None = Field(
        default=None,
        ge=1,
        description="For `name_table` only: the name is the first N words of the table's first cell. None: the whole cell.",
    )

    @model_validator(mode="after")
    def _name_words_only_on_a_name_table(self) -> "BlockOverride":
        if self.name_words is not None and self.action != "name_table":
            raise ValueError("name_words is for a name_table ruling only")
        return self


class RowSplit(Model):
    """A row of a table's grid that holds several printed rows (D163), or
    several rows of it next to one another that hold parts of one another's (D166).

    It says where each cell of the row is cut, as how many of the cell's words
    go to each printed row in turn, and holds none of them: the stored text
    stays as the extraction has it. A row of a table printed turned on its page
    is a column of the extraction's grid, so each cell is named by its own row
    and column there. The cells of several rows are cut into the printed rows of
    them all: a printed row is, column by column, what each gives to it, the
    upper cell's words first."""

    block_id: str
    cells: tuple[tuple[int, int, tuple[int, ...]], ...] = Field(
        min_length=1,
        description="(row, column, words that go to each printed row) of each cell of the row, or rows, that holds text, in the extraction's grid, from 0.",
    )

    @model_validator(mode="after")
    def _the_same_rows_in_every_cell(self) -> "RowSplit":
        if len({len(n) for _, _, n in self.cells}) != 1 or len(self.cells[0][2]) < 2 or any(k < 0 for _, _, n in self.cells for k in n):
            raise ValueError("every cell of a split row goes to the same number of printed rows, two or more")
        return self


class BookProfile(Model):
    """Calibration learned per document and overridable per page.

    Nothing here is a global constant. Values are learned from the book's own
    blocks (see profile.learn_profile) and then edited by hand where a page
    defeats the learner.
    """

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str = Field(default="", description="extraction_id of the blocks this was learned from; empty is unchecked.")
    fingerprint: Fingerprint
    body_line_height: float = Field(description="Typical height in points of one body text line.")
    heading_floor: float = Field(description="A single-line block at least this tall is a display heading.")
    aside_line_height: float | None = Field(default=None, description="Line height of sidebar/aside text, if distinct.")
    pitch_break: float = Field(description="Vertical gap in points between body blocks that ends a passage.")
    furniture_ids: tuple[str, ...] = Field(default=(), description="Blocks learned to be furniture that Docling did not mark.")
    folio_offset: int = Field(default=0, description="printed folio = pdf page - folio_offset. Learned from the numbers the margins print; 0 where they say nothing.")
    overrides: tuple[BlockOverride, ...] = ()
    apart_ids: tuple[str, ...] = Field(
        default=(),
        description="Prose blocks a fresh layout does not join to the block before them: the join rule is wrong on that page.",
    )
    glyph_names: dict[str, str] = Field(
        default_factory=dict,
        description="Code point of a character the extraction cannot read ('U+E902') -> the word the book's own legend gives the symbol printed there. A fresh layout prints the word; everything else still treats the character as unreadable.",
    )
    glyph_signs: dict[str, str] = Field(
        default_factory=dict,
        description="Code point of a character the extraction cannot read -> the one typographic sign printed there, such as a bullet. A fresh layout prints the sign; it says nothing a word would.",
    )
    glyph_letters: dict[str, str] = Field(
        default_factory=dict,
        description="Code point of a letter the extraction holds where the page prints a ligature ('U+019F') -> the letters printed there ('ti'). A fresh layout prints the letters; the stored text, and every offset into it, stays as it is.",
    )
    codes: dict[str, str] = Field(
        default_factory=dict,
        description="A code the book's file prints unexpanded ('\\AT') -> the label it stands for ('ATK'). A layout prints the label in the font the book sets that label in elsewhere; the stored text stays as it is.",
    )
    leader_run: int = Field(
        default=0,
        ge=0,
        description="A run of at least this many U+FFFD, after at most one U+0008, is a row of leader dots in this book: a fresh layout leaves it out and counts it. 0: no run is taken for one.",
    )
    unread_pages: dict[int, UnreadKind] = Field(
        default_factory=dict,
        description="pdf page -> the kind of part its blocks are, where the book's outline did not find it: what an outline leaves unread, these pages' blocks are left unread too.",
    )
    ink_names: dict[str, str] = Field(
        default_factory=dict,
        description="Ink a named symbol is printed in ('#ED1C24') -> the word the book's legend heads that column of symbols with. A fresh layout prints it before the symbol's word where the ink was read from the PDF and placed on the block.",
    )
    join_ids: tuple[tuple[str, str], ...] = Field(
        default=(),
        description="Pairs of prose blocks (where a paragraph breaks off, where it goes on) a fresh layout joins though the join rule finds no such pair on that page.",
    )
    fuse_ids: tuple[tuple[str, str], ...] = Field(
        default=(),
        description="Pairs of tables, or of pictures (the part before a page turn, the part after it), that are one table or one picture the page split: the source document writes them as one entry and one file.",
    )
    fuse_wide_ids: tuple[tuple[str, str], ...] = Field(
        default=(),
        description="Pairs of tables (the part before a page turn, the part after it) that are one table too wide for the page: the part after holds the same rows under new columns, and the source document sets its columns beside the part before's, row by row.",
    )
    fuse_header_rows: tuple[tuple[str, int], ...] = Field(
        default=(),
        description="The part after a page turn of a table `fuse_ids` fuses (its block id) -> how many of its first rows print the table's header again in other words than the first part's: the source document leaves them out of the fused table and keeps their cells on the part's record. 0: read, the part opens with rows of the table.",
    )
    unfused_ids: tuple[str, ...] = Field(
        default=(),
        description="Tables or pictures the `splits` gate lists as maybe the part after a page turn of the one before, that are their own.",
    )
    split_rows: tuple[RowSplit, ...] = Field(
        default=(),
        description="Rows of a table's grid that hold several printed rows, each with where its cells are cut (`cells --splits` proposes them): a fresh layout and the source document read them as the printed rows; the stored text stays as it is.",
    )
    turned_ids: dict[str, Literal[0, 90, 180, 270]] = Field(
        default_factory=dict,
        description="Table or picture id -> the degrees it is printed turned on the page, read on the page where the stream's count of turned letters is wrong (D131): 0 says it stands upright.",
    )


# --------------------------------------------------------------------------
# Tagging: the request sent to the model, and what the model may say
# --------------------------------------------------------------------------


Cue = Literal["heading", "label"]
# What a build did at a cue: an entry opens there, an entry opened elsewhere
# holds it, an entry holds it as an attachment, or nothing holds it.
CueFate = Literal["opens", "inside", "attached", "none"]

RulePartRole = Literal["value", "effect", "condition", "limit", "aside", "term", "reference", "qualification"]
LocatedRole = Literal["effect", "value", "condition", "limit", "qualification", "term"]
"""The roles the model tier is offered (`modelparts`). `qualification` is read by the model alone."""


class RulePart(Model):
    """A span of a text that plays one role in a rule, found by notation
    (`ruleparts.find`). `detail` is the parse, made of the printed words:
    name -> words, in the order they are read."""

    role: RulePartRole
    start: int
    end: int
    detail: tuple[tuple[str, str], ...] = ()


TieRule = Literal[
    "effect",
    "own_label",
    "record_name",
    "linked_term_before",
    "term_after",
    "term_before",
    "preposition",
    "bracket_after_term",
    "item_label",
    "bracket_after_item",
]
"""How a value was joined to its target (`chunks.link`). Every rule reads notation and function words, and one
listed word, the verb of rolling."""
AttachRule = Literal["holds_value", "opens_sentence", "nearest_in_sentence"]
"""How a condition or limit was put with a chunk. Only `holds_value` is read from the words; the other two are position."""


class Tie(Model):
    """A value joined to the words that say what it is of or applies to, and
    the rule that joined them. Spans of the text read: nothing is restated.
    The target of an `own_label` tie lies inside the value's own span."""

    value_start: int
    value_end: int
    target_start: int
    target_end: int
    rule: TieRule
    term: bool = Field(description="The target is a term part, whole.")


class Attached(Model):
    """A condition or limit put with a chunk, and by what."""

    role: Literal["condition", "limit"]
    start: int
    end: int
    rule: AttachRule


class RuleChunk(Model):
    """Ties whose words overlap, or whose values stand in one run of a line of
    fields, with the conditions and limits put with them (`chunks.link`).
    `start` to `end` covers the ties and the untied values, not what is attached."""

    start: int
    end: int
    ties: tuple[Tie, ...]
    untied: tuple[tuple[int, int], ...] = Field(default=(), description="Values of the same run that no rule tied to words. Each is also in `Linking.loose`.")
    attached: tuple[Attached, ...] = ()


class Linking(Model):
    """A text's chunks in reading order, and the values no rule tied to words.
    A loose value may still stand in a chunk, as one of its `untied`."""

    chunks: tuple[RuleChunk, ...] = ()
    loose: tuple[tuple[int, int], ...] = ()
Window = Literal["fixed", "passage"]


class PageImage(Model):
    """The picture of a page a request carries by reference (the corrections
    step, D150). The bytes are not in the request: a worker reads them from the
    book's folder when it sends, and refuses when they are not the bytes this
    names. So a requests file stays small and its digest stays the digest of
    what was asked."""

    path: str = Field(description="POSIX path relative to the book's folder, e.g. 'source/audit/page-0012.jpg'.")
    sha256: str
    media_type: Literal["image/jpeg", "image/png"]
    size: int = Field(description="Bytes.")
    width: int = Field(description="Pixels.")
    height: int = Field(description="Pixels.")


class OcrLineShown(Model):
    """One OCR line of a page as a corrections request carries it."""

    text: str
    block_id: str | None = Field(default=None, description="The block the line was placed in; None for a line in no block.")
    agrees: bool = Field(description="Its letters stand in its block's letters (`readings`); a line that does not is shown to the model.")


class RepairFinding(Model):
    """What deterministic code found on a page, the reason a corrections request exists."""

    kind: str = Field(description="differs, undecodable, no_text, loose, outside, unfinished, split_table, split_picture, label_as_heading.")
    block_id: str | None = None
    other_id: str | None = Field(default=None, description="The part after a page turn, for a split.")


class RepairNotes(Model):
    """What a corrections request shows beside its blocks, so that the request
    alone renders and verifies: nothing is read from files at either time."""

    kinds: dict[str, str] = Field(description="Citable block id -> its kind (`Calibration.kind`) when the request was made.")
    findings: tuple[RepairFinding, ...]
    ocr: tuple[OcrLineShown, ...] = Field(default=(), description="Every OCR line of the page outside furniture, in the engine's order.")
    abbreviations: tuple[str, ...] = Field(default=(), description="'SHORT: what it stands for', for the short forms printed on the page.")
    terms: tuple[str, ...] = Field(default=(), description="Terms the book's own index places on this page.")
    keywords: tuple[str, ...] = Field(default=(), description="Keywords the book registers that are printed on this page.")


_UNSET_LEFT_OUT = ("image", "repair")
"""Fields of `PageRequest` written only when set, so every request made before
they existed dumps, and digests, exactly as it did."""


class PageRequest(Model):
    """One page handed to the tagger.

    `blocks` are citable. `context_before` is what precedes the page and
    `context_after` what follows it, shown so the model can recognize a
    passage that crosses the page edge; neither is citable, and an id cited
    from them is dropped like any unknown id. `cues` marks citable blocks the
    layout itself shows as openings (`openings.py`).
    """

    request_id: str = Field(
        description="'<book>-p<page:04d>' for a tag request, '<book>-r<page:04d>' for a rule-parts request, '<book>-t<page:04d>' for a tie request, '<book>-outline' for the outline request (page 0: the whole book), '<book>-a<n:05d>' for an audience request (n: the place of its first heading among the book's headed sections; page: the page that heading is on), '<book>-f<page:04d>' for a corrections request, '<book>-g<n:05d>' for a picture request (n: the picture's place in the book's blocks; page: its page). Also the batch custom_id."
    )
    book: str
    page: int
    blocks: tuple[Block, ...]
    context_before: tuple[Block, ...] = ()
    context_elided: int = Field(
        default=0, description="Flow blocks left out between the first block of `context_before` and the rest."
    )
    context_after: tuple[Block, ...] = ()
    window: Window = Field(default="fixed", description="How the context was chosen.")
    cues: dict[str, Cue] = Field(default_factory=dict, description="Citable block id -> the opening the layout shows there.")
    image: PageImage | None = Field(default=None, description="The page's picture, by reference, for a corrections request; the picture's crop, for a picture request.")
    repair: RepairNotes | None = Field(default=None, description="OCR lines, findings, and the book's own words for the page; for a corrections request.")

    @model_serializer(mode="wrap")
    def _leave_out_unset(self, handler):
        out = handler(self)
        for name in _UNSET_LEFT_OUT:
            if out.get(name, 0) is None:
                del out[name]
        return out


BlockRole = Literal["definition", "example", "note", "sidebar", "caption", "table", "stat_block"]
EntryKind = Literal["mechanic", "table", "stat_block", "sidebar"]


class _Claim(BaseModel):
    """Base for model-supplied claims. Mutable and lenient on purpose: this is
    untrusted input, validated here and then verified against the blocks.

    There is deliberately no verdict, validity, or confidence field anywhere
    below. The model locates; the code decides.
    """

    model_config = ConfigDict(extra="ignore")


class TaggedDefinition(_Claim):
    """A passage on this page that defines a game mechanic."""

    term: str = Field(description="The mechanic's name as printed.")
    kind: EntryKind = "mechanic"
    block_ids: list[str] = Field(description="Blocks on this page that make up the definition, in reading order.")
    quote: str = Field(description="Exact words copied from one of the cited blocks.")
    continues: bool = Field(default=False, description="The definition runs on past the end of this page.")
    continued_from_previous: bool = Field(default=False, description="This is the tail of a definition begun on the previous page.")


class TaggedInstance(_Claim):
    """A place where a mechanic is used or referenced, outside its definition."""

    term: str
    block_id: str
    quote: str = Field(description="Exact words copied from the cited block.")


class TaggedRole(_Claim):
    """What a block is, structurally."""

    block_id: str
    role: BlockRole


class PageTags(_Claim):
    """Everything the model may say about one page: the tagger tool's input."""

    definitions: list[TaggedDefinition] = Field(default_factory=list)
    instances: list[TaggedInstance] = Field(default_factory=list)
    block_roles: list[TaggedRole] = Field(default_factory=list)


class LocatedPart(_Claim):
    """A rule part the model points at: words of one block and the role they play."""

    block_id: str = Field(description="The block the words are in, copied from the page.")
    role: LocatedRole
    quote: str = Field(description="The words, copied character for character from that block.")


class PageParts(_Claim):
    """Everything the model may say about the rule parts of one page: the tool's input."""

    parts: list[LocatedPart] = Field(default_factory=list)


class ModelPart(Model):
    """A located part after verification: its quote was found again in the
    display form of the block's text, at `start` to `end`. The role is the
    model's word and is shown, never acted on."""

    block_id: str
    role: LocatedRole
    start: int
    end: int


PartDropReason = Literal[
    "malformed", "unknown_block_id", "empty_quote", "too_long", "quote_not_found", "repeated"
]


class PartsPage(Model):
    """A page's located parts after verification, with what was dropped and why."""

    request_id: str
    page: int
    model: str
    parts: tuple[ModelPart, ...] = ()
    claimed: int = Field(default=0, description="Parts in the response, before verification.")
    dropped: dict[PartDropReason, int] = Field(default_factory=dict)
    ambiguous: int = Field(
        default=0, description="Quotes of a role other than term that are printed more often in the block than they were located."
    )
    error: str | None = None


class LocatedTie(_Claim):
    """An amount the model points at, with the words that say what it is an
    amount of and the words that say when it holds."""

    block_id: str = Field(description="The block the amount is printed in, copied from the message.")
    value: str = Field(description="The amount with its unit of measure, copied character for character from that block.")
    of: str = Field(
        description="The words in the same block that name what the amount is an amount of, copied character for character. Empty when the block does not print them."
    )
    under: list[str] = Field(
        default_factory=list,
        description="Each clause or phrase in the same block that says when the amount holds or which cases it covers, copied character for character. Empty when the block prints none.",
    )


class PageTies(_Claim):
    """Everything the model may say about the amounts of one request: the tool's input."""

    ties: list[LocatedTie] = Field(default_factory=list)


class ModelTie(Model):
    """A located amount after verification: every quote was found again in the
    display form of the block's text. That the value is an amount of `of`, and
    holds under `under`, is the model's word: shown and counted, never acted on."""

    block_id: str
    value_start: int
    value_end: int
    by_order: bool = Field(
        description="The value is printed more than once in the block and was located exactly that often: this is the printing of the same rank."
    )
    of: tuple[tuple[int, int], ...] = Field(
        default=(), description="Every printing of the `of` quote in the block; empty when the model gave none."
    )
    under: tuple[tuple[int, int], ...] = ()


TieDropReason = Literal[
    "malformed", "unknown_block_id", "empty_value", "too_long", "value_not_found", "value_ambiguous", "of_not_found", "repeated"
]
UnderDropReason = Literal["empty", "too_long", "not_found", "ambiguous"]


class TiesPage(Model):
    """A request's located amounts after verification, with what was dropped and why."""

    request_id: str
    page: int
    model: str
    ties: tuple[ModelTie, ...] = ()
    claimed: int = Field(default=0, description="Entries in the response, before verification.")
    dropped: dict[TieDropReason, int] = Field(default_factory=dict)
    under_dropped: dict[UnderDropReason, int] = Field(
        default_factory=dict, description="`under` quotes left out of entries that were kept."
    )
    error: str | None = None


SectionKind = Literal["body", "front", "contents", "names", "licence", "index", "advert"]
"""What a part of a book is, as the outline request offers it (`outline`). `body` is
everything the book is for and is the kind of anything not plainly another.
There is no kind for doubt: a heading the model does not cite stays in the
part before it, and what lies before the first cited heading is unassigned."""


class LocatedSection(_Claim):
    """A heading the model points at as the place where a part of the book begins."""

    block_id: str = Field(description="The heading the part begins at, copied from the outline.")
    kind: SectionKind
    quote: str = Field(description="That heading's words, copied character for character.")


class BookSections(_Claim):
    """Everything the model may say about a book's outline: the tool's input."""

    sections: list[LocatedSection] = Field(default_factory=list)


class SectionStart(Model):
    """A located section start after verification: the heading is one the
    request held and the quote is printed in it. The kind is the model's word."""

    block_id: str
    kind: SectionKind


SectionDropReason = Literal["malformed", "unknown_block_id", "empty_quote", "quote_not_found", "repeated"]


class BookOutline(Model):
    """A book's section starts after verification, with what was dropped and why."""

    request_id: str
    model: str
    starts: tuple[SectionStart, ...] = ()
    unplaced: tuple[str, ...] = Field(
        default=(),
        description="Headings of the request that a dropped claim named and no kept claim holds. The flow is cut there too, as unassigned.",
    )
    claimed: int = Field(default=0, description="Section starts in the response, before verification.")
    dropped: dict[SectionDropReason, int] = Field(default_factory=dict)
    error: str | None = None


Audience = Literal["all", "some", "judge"]
"""Whom a section's rules are for, as the audience request offers it
(`audience`): everyone at the table, those who play or have a certain thing,
or the one who runs the game. Proposed for a trial and not ruled: the list of
audiences is the owner's and is open (DECISIONS D60, D91). There is no class
for doubt and none for "no one": a heading the model does not cite is untagged.
This is the list first trialled; a run may be made with another named list
(`audience.LISTS`), whose words the tool then offers in place of these."""


class LocatedName(_Claim):
    """Words the model points at as naming whom a section is for."""

    block_id: str = Field(description="The block the name is printed in, copied from the message: the section's heading or a block under it.")
    quote: str = Field(description="The name alone, copied character for character from that block.")


class LocatedAudience(_Claim):
    """A section the model points at, by its heading, with whom its rules are for."""

    block_id: str = Field(description="The heading of the section, copied from the message.")
    quote: str = Field(description="That heading's words, copied character for character.")
    # A word of the list the run was made with. The schema shows the list first trialled; `audience.tool_schema`
    # puts another list's words in its place, and verification drops a word the run's list does not hold.
    audience: str = Field(json_schema_extra={"enum": list(get_args(Audience))})
    named: list[LocatedName] = Field(
        default_factory=list,
        description="For `some`: each name the section prints for those it is for. Empty for `all` and `judge`, and when the section prints no such name.",
    )


class RunAudiences(_Claim):
    """Everything the model may say about the sections of one request: the tool's input."""

    audiences: list[LocatedAudience] = Field(default_factory=list)


class AudienceName(Model):
    """A located name after verification: its quote was found again in the
    display form of the block's text, at `start` to `end`, and the block
    stands in the section the name was given for."""

    block_id: str
    start: int
    end: int


class AudienceTag(Model):
    """A located audience after verification: the heading is one the request
    held as a section's heading and the quote is its words. The audience, and
    that a name names whom the section is for, are the model's word: shown
    and counted, and no index reads them."""

    heading_id: str
    audience: str = Field(description="A word of the list of audiences the run was made with.")
    names: tuple[AudienceName, ...] = ()


AudienceDropReason = Literal[
    "malformed", "not_in_list", "unknown_block_id", "not_a_heading", "empty_quote", "quote_not_found", "repeated"
]
AudienceNameDropReason = Literal[
    "malformed", "unknown_block_id", "outside_section", "empty", "too_long", "not_found", "repeated", "not_for_some"
]


class AudiencePage(Model):
    """One audience request's tags after verification, with what was dropped
    and why, and how much of what was shown got an answer."""

    request_id: str
    page: int
    model: str
    tags: tuple[AudienceTag, ...] = ()
    shown: int = Field(default=0, description="Section headings the request held.")
    empty: int = Field(default=0, description="Of those, headings with nothing under them before the next: a title over what follows.")
    last_at: int = Field(default=0, description="Place, from 1, of the last tagged heading among those shown; 0 when none is tagged.")
    claimed: int = Field(default=0, description="Entries in the response, before verification.")
    dropped: dict[AudienceDropReason, int] = Field(default_factory=dict)
    names_dropped: dict[AudienceNameDropReason, int] = Field(
        default_factory=dict, description="Names left out of tags that were kept."
    )
    error: str | None = None


# --------------------------------------------------------------------------
# Compaction: a section's sentences said in fewer words, each line citing the
# sentences it says, and a second reading of them (D148)
# --------------------------------------------------------------------------

CompactWhy = Literal["example", "explanation", "repeat", "broken"]


class TerseCutClaim(_Claim):
    """A sentence the model leaves out of a section's terse form."""

    sentence: int = Field(description="The sentence's number in its section, as the message shows it.")
    why: str = Field(
        json_schema_extra={"enum": list(get_args(CompactWhy))},
        description="example: a worked example, or a piece of one. explanation: the author's advice, reasons, or a restating that adds no rule. "
        "repeat: an earlier section of this message already says it. broken: words the extraction broke apart that state nothing.",
    )
    twin: str = Field(default="", description="For repeat: the id of the heading of the earlier section that says it. Empty otherwise.")


class TerseLineClaim(_Claim):
    """A line of a section's terse form and the sentences it says."""

    sentences: list[int] = Field(description="The numbers of the sentences of its section this line says, and no others.")
    text: str = Field(description="What those sentences say in fewer words: every figure, condition, exception and 'not' kept, and nothing added.")


class TerseSectionClaim(_Claim):
    """One section's terse form: every sentence of it in a line or cut."""

    block_id: str = Field(description="The id of the section's heading, copied from the message.")
    lines: list[TerseLineClaim] = Field(default_factory=list)
    cuts: list[TerseCutClaim] = Field(default_factory=list)


class RunTerse(_Claim):
    """Everything the model may say about the sections of one compaction request: the tool's input."""

    sections: list[TerseSectionClaim] = Field(default_factory=list)


class TerseLine(Model):
    """A line after verification: the sentences it says, each as (block id,
    the sentence's number in that block's printed line), and its words."""

    says: tuple[tuple[str, int], ...]
    text: str


class TerseCut(Model):
    """A sentence left out of a section's terse form, with why; `twin` is
    the heading of the section that already says a repeat."""

    block_id: str
    sentence: int
    why: str
    twin: str = ""


TerseHeld = Literal[
    "", "sentence_not_in_section", "line_says_nothing", "sentence_unaccounted", "cut_and_said", "repeat_without_twin",
    "repeat_opens_section", "repeat_not_said_there", "figure_lost", "figure_added", "negation_lost", "longer",
]
"""Why a section's book words print instead of its terse lines: the first check its answer did not meet, '' when it met every one."""


class TerseSection(Model):
    """One section's answer after verification. Its lines print in a build
    only when `held` is '' and a second reading found nothing lost."""

    heading_id: str
    lines: tuple[TerseLine, ...] = ()
    cuts: tuple[TerseCut, ...] = ()
    sources: tuple[tuple[str, str], ...] = Field(default=(), description="(block id, its printed line as the request held it), in order: what a build compares.")
    held: TerseHeld = ""
    letters: int = Field(default=0, description="Letters of the section's sentences.")
    terse: int = Field(default=0, description="Letters of its lines.")
    conditions: int = Field(default=0, description="Lines whose sentences hold a condition word ('if', 'only', 'until'...) that the line does not: no check reads these, the second reader alone.")


TerseDropReason = Literal["malformed", "unknown_block_id", "not_a_heading", "repeated"]


class TersePage(Model):
    """One compaction request's sections after verification."""

    request_id: str
    page: int
    model: str
    sections: tuple[TerseSection, ...] = ()
    shown: int = Field(default=0, description="Sections the request held.")
    claimed: int = Field(default=0, description="Sections in the response, before verification.")
    dropped: dict[TerseDropReason, int] = Field(default_factory=dict)
    error: str | None = None


RereadKind = Literal["lost", "changed", "added", "cut_wrongly"]


class LossClaim(_Claim):
    """Something a terse form does not say as its source does."""

    sentences: list[int] = Field(description="The numbers of the source sentences it is about; for added, those of the line it stands in.")
    kind: str = Field(
        json_schema_extra={"enum": list(get_args(RereadKind))},
        description="lost: a rule, figure, condition or exception the lines do not say. changed: the lines say it otherwise. "
        "added: a line says what no sentence it cites says. cut_wrongly: a sentence left out that states a rule.",
    )
    note: str = Field(description="A few words on what it is.")


class ReadSectionClaim(_Claim):
    """One section read: listed whether or not anything is found in it."""

    block_id: str = Field(description="The id of the section's heading, copied from the message.")
    losses: list[LossClaim] = Field(default_factory=list)


class RunReread(_Claim):
    """Everything the second reader may say of one request: the tool's input."""

    sections: list[ReadSectionClaim] = Field(default_factory=list)


class Loss(Model):
    kind: str
    sentences: tuple[int, ...]
    note: str


class ReadSection(Model):
    """A section the second reader listed, after verification. `shown` is a
    digest of the lines and cuts the request showed it with: it holds for
    those, and for no other answer of the section."""

    heading_id: str
    shown: str
    losses: tuple[Loss, ...] = ()


RereadDropReason = Literal["malformed", "unknown_block_id", "not_a_heading", "repeated", "loss_out_of_section", "unknown_kind"]


class RereadPage(Model):
    """One second-reading request after verification. A section it does not list was not read."""

    request_id: str
    page: int
    model: str
    sections: tuple[ReadSection, ...] = ()
    shown: int = 0
    claimed: int = 0
    dropped: dict[RereadDropReason, int] = Field(default_factory=dict)
    error: str | None = None


class RawTagResult(Model):
    """One tagger response exactly as received, stored so verification can be
    re-executed without calling the model again."""

    request_id: str
    prompt_version: str
    model: str
    payload: dict | None = Field(description="The tool input as the model produced it; None on error.")
    error: str | None = None


# --------------------------------------------------------------------------
# Verification: model claims re-executed against the blocks
# --------------------------------------------------------------------------

ClaimType = Literal["definition", "instance", "role", "definition_block"]
DropReason = Literal[
    "schema_invalid",
    "unknown_block_id",
    "quote_not_found",
    "empty_term",
    "empty_quote",
    "no_valid_blocks",
    "duplicate",
    "kind_without_table",
    "quote_too_short",
]


class Drop(Model):
    """A claim that did not survive verification. Structural only."""

    request_id: str
    claim_type: ClaimType
    reason: DropReason
    block_id: str | None = None
    detail: str = Field(default="", description="At most 40 characters; never a passage.")


class VerifiedPage(Model):
    """A page's claims after verification. Every id exists in the request and
    every quote occurs in the block it cites."""

    request_id: str
    book: str
    page: int
    definitions: tuple[TaggedDefinition, ...] = ()
    instances: tuple[TaggedInstance, ...] = ()
    block_roles: tuple[TaggedRole, ...] = ()


class VerifyReport(Model):
    pages_total: int
    pages_failed: int = Field(description="Pages whose response was an error or unparseable.")
    claims_total: int
    claims_kept: int
    drops: tuple[Drop, ...] = ()
    failed_request_ids: tuple[str, ...] = Field(default=(), description="Requests with no usable response, in request order.")


# --------------------------------------------------------------------------
# Stitching: entries that span columns and pages
# --------------------------------------------------------------------------

StopSignal = Literal[
    "heading",
    "section_heading",
    "next_entry",
    "table_top",
    "pitch_break",
    "end_of_claim",
    "end_of_book",
]


class Attachment(Model):
    """A callout (example, note) or caption that belongs to an entry without
    being part of its body. A callout never ends an entry."""

    block_id: str
    role: BlockRole


class Entry(Model):
    """One index node: a mechanic definition, a table, a stat block, or a sidebar."""

    entry_id: str = Field(description="'<book>:<first block id>'. Deterministic.")
    book: str
    term: str
    kind: EntryKind
    block_ids: tuple[str, ...] = Field(min_length=1, description="Body blocks in reading order, across pages.")
    attachments: tuple[Attachment, ...] = ()
    pages: tuple[int, ...] = Field(description="Every page a body block has a span on, sorted and unique.")
    quote: str
    stop: StopSignal = Field(description="The earliest signal that ended the entry.")
    seams: int = Field(default=0, description="Column or page turns crossed.")
    title_in_prose_first: bool = Field(default=False, description="Tables: the title occurs in prose before the table itself.")


class Container(Model):
    """The blocks of the flow that stand under one heading, up to the next
    heading of either kind. Made from the layout alone: no model names a
    container, and a container claims nothing for the index. The blocks before
    a book's first heading are held by one container that has no heading. A
    table ruled to open with a name (`name_table`) opens a container too, and
    stands in it as its first block."""

    container_id: str = Field(description="'<book>:under:<heading block id>', or '<book>:under:' with no heading. Deterministic.")
    book: str
    heading_id: str | None = Field(default=None, description="The heading that opens it, or the table ruled to open with a name. None: the blocks before the first heading.")
    heading_kind: Literal["heading", "section_heading", "name_table"] | None = None
    parent_id: str | None = Field(
        default=None,
        description="For a container a body-size heading opens: the container of the nearest display heading, or table ruled to open with a name, above it. None otherwise, and when neither stands above.",
    )
    block_ids: tuple[str, ...] = Field(default=(), description="The table, caption, and body blocks under the heading, in reading order. May be empty.")
    pages: tuple[int, ...] = Field(description="Every page the heading or a block has a span on, sorted and unique.")


class Instance(Model):
    instance_id: str = Field(description="'<book>:<block id>:<n>'. Deterministic.")
    book: str
    term: str
    block_id: str
    page: int
    quote: str


StitchOutcome = Literal[
    "joined",
    "flag_rejected",
    "carry_unflagged",
    "trimmed",
]


class StitchEvent(Model):
    """One stitching decision, for the report. Structural only."""

    outcome: StitchOutcome
    entry_id: str
    page: int
    signal: StopSignal | None = None
    block_id: str | None = None


class StitchResult(Model):
    entries: tuple[Entry, ...]
    events: tuple[StitchEvent, ...] = ()


class TableShape(Model):
    """One table as Docling read it, listed for a spot-check against the
    printed page. Docling's table structure is the least reliable input."""

    block_id: str
    page: int
    rows: int
    cols: int
    entry_id: str | None = None
    title: str = Field(default="", description="At most 40 characters.")


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------

GateStatus = Literal["pass", "fail"]


class Finding(Model):
    """One defect a gate found. `key` is stable across runs so a ratcheting
    ledger can name it; `snippet` is at most 40 characters."""

    gate: str
    key: str
    page: int | None = None
    block_id: str | None = None
    snippet: str = ""
    count: int = Field(default=1, description="Identical findings folded together.")
    members: tuple[str, ...] = Field(
        default=(), description="Block ids folded into this finding. The ledger knows a folded finding by these."
    )


class GateReport(Model):
    """A gate's outcome. `checked` of `total` says what the gate could answer;
    the difference is what the page could not tell it, and is not a pass."""

    gate: str
    status: GateStatus
    total: int
    checked: int
    findings: tuple[Finding, ...] = ()
    note: str = ""


class Waiver(Model):
    """An accepted defect. It names its gate: two gates can key different
    defects by the same entry or block id, and waiving one must not waive
    the other."""

    gate: str
    key: str
    reason: str = Field(min_length=1)


class Ledger(Model):
    """Known defects per gate. A finding is known by its ledger keys: the
    block ids in `members` when it folds several blocks, else its `key`. A
    finding with a ledger key that is not listed fails the build; removing a
    fixed key ratchets the ledger down."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str = Field(default="", description="extraction_id of the blocks these keys name; empty is unchecked.")
    known: dict[str, tuple[str, ...]] = Field(default_factory=dict, description="gate -> sorted ledger keys.")
    waivers: tuple[Waiver, ...] = ()


class LedgerCheck(Model):
    """Gate findings compared against the ledger."""

    ok: bool = Field(description="False when any finding is neither known nor waived.")
    new: tuple[Finding, ...] = ()
    fixed: dict[str, tuple[str, ...]] = Field(default_factory=dict, description="gate -> known keys no longer found.")


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------


class IndexManifest(Model):
    schema_version: int = SCHEMA_VERSION
    book: str
    fingerprint: Fingerprint
    docling_version: str
    prompt_version: str
    entry_count: int
    instance_count: int
    container_count: int = Field(default=0, description="0 in a manifest written before containers were.")
    files: dict[str, str] = Field(description="file name -> sha256 of its bytes.")


# --------------------------------------------------------------------------
# Marking: a drawn sample of term marks, and a person's judgement of it
# --------------------------------------------------------------------------

MarkFrame = Literal["added", "registered", "printed"]
MarkVerdict = Literal["term", "extent", "not", "unsure"]


class MarkItem(Model):
    """One drawn term mark. It names its block and the span of the block's
    display text, so the page that shows it is rebuilt from the blocks. What
    the reader knew about the mark (`source`, `support`, `printings`) stays in
    the sample: the page that is judged shows none of it."""

    id: str
    frame: MarkFrame
    block_id: str
    page: int
    start: int
    end: int
    keyword: str = Field(description="What the mark is grouped under: its registered keyword, or its own words folded.")
    source: str = Field(description="How the reader came to mark it (`RulePart.detail` kind).")
    printings: int = Field(description="Marks of this keyword in the item's frame, over the blocks drawn from.")
    support: int = Field(default=0, description="Blocks in which a model run located this keyword; 0 when none did.")


class MarkSample(Model):
    """What was drawn for one book, and from what: enough to draw it again
    and to refuse judgements that were made of another sample."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str = Field(description="extraction_id of the blocks the spans index.")
    runs: tuple[str, ...] = Field(default=(), description="The rule-parts runs whose located terms joined the vocabulary.")
    prompt_version: str = ""
    seed: int
    skipped_pages: tuple[int, ...] = ()
    frames: dict[MarkFrame, int] = Field(description="frame -> marks it holds after the exclusions; the draw is from these.")
    excluded: dict[str, int] = Field(default_factory=dict, description="'frame, why' -> term marks left out of that frame.")
    items: tuple[MarkItem, ...] = Field(description="The drawn marks, in the order they are shown.")

    @property
    def digest(self) -> str:
        """Identity of this draw. The page carries it and every export names it.
        Taken over sorted keys: a sample read back from its file holds its
        mappings in another order and is the same sample."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class Judgements(Model):
    """What a person answered on a marking page, as the page exports it:
    item id -> answer. It holds no book text."""

    book: str
    extraction: str
    sample: str = Field(description="digest of the MarkSample the answers are of.")
    verdicts: dict[str, MarkVerdict] = Field(default_factory=dict)
    check: str | None = Field(
        default=None,
        description="digest of the MarkCheck whose page the answers were given on; absent for answers given on the marking page.",
    )


class MarkCheck(Model):
    """A second reader's check of a first reader's answers: which drawn marks
    are shown again, and what the first reader answered on each. The marks are
    chosen by the first reader's answers and by frame, one per keyword, so
    they are no random sample of the draw and no frame share is read from
    them: only whether the two readers gave the same answer."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    sample: str = Field(description="digest of the MarkSample the checked marks are of.")
    first_sha: str = Field(description="sha256 of the first reader's answers file, as it was when the check was drawn.")
    seed: int
    sizes: dict[MarkVerdict, int] = Field(description="first reader's answer -> keywords drawn per cell of the draw.")
    told: tuple[str, ...] = Field(default=(), description="Items whose answer the second reader was told; their keywords are never drawn.")
    left_out: dict[str, int] = Field(default_factory=dict, description="why -> marks kept out of the draw.")
    ids: tuple[str, ...] = Field(description="The items shown, in the order they are shown.")
    first: dict[str, MarkVerdict] = Field(description="item id -> the first reader's answer, for the items shown.")

    @property
    def digest(self) -> str:
        """Identity of this check; the page carries it and so does every export."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# What a system reference document leaves out, by a reading
# --------------------------------------------------------------------------

SrdClass = Literal["example", "lore", "note", "content", "novel"]
"""What a reader may call a block or a sentence that an SRD leaves out: an
example of play; lore of a setting; a designer's note or an explanation of
why a rule is as it is; a content table (random rolls, templates, names) or
what belongs to one; an entry for a thing that is the game's own invention
and not of the common stock (the owner's ruling of 2026-11-18), taken out
whole with everything under it. There is no class for a rule: what a reader does not
name is kept. A class locates; it is no verdict on the book or the reader."""


class SrdAsk(Model):
    """What a reader was shown: the blocks of some pages as the SRD would
    print them, each with its sentences numbered. An answer is read against
    this and nothing else."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    pages: tuple[int, ...] = Field(description="Pages of the book whose blocks were shown, sorted and unique.")
    blocks: dict[str, int] = Field(description="block id -> sentences shown for it. A table is shown whole and counts 1.")
    held_back: int = Field(default=0, description="Blocks of those pages not shown because they hold a purchaser's line or a repeating line no one ruled on.")


class SymbolInks(Model):
    """The ink each named symbol of a book is printed in, read from the source
    PDF's text layer and placed on the extraction's blocks by position. The
    extraction holds no ink, and a book may print one symbol in two inks that
    mean different things. Nothing here is a model's: a symbol whose ink
    could not be placed holds None and is counted by why."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    pages: int = Field(description="Pages of the PDF that were read.")
    unusable: dict[int, str] = Field(default_factory=dict, description="page -> why its coordinates could not be compared with the extraction's.")
    blocks: dict[str, tuple[str | None, ...]] = Field(
        default_factory=dict,
        description="block id -> for each named symbol in the block's text, in order: its ink as '#RRGGBB', or None.",
    )
    unplaced: dict[str, int] = Field(default_factory=dict, description="why -> named symbols left with no ink.")


class SrdReading(Model):
    """A reader's answers after they were read against the ask: only block
    ids the ask showed, only sentence numbers the block has. What was dropped
    is counted by why and never repaired."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    source: str = Field(description="Who read: a person, a reader agent and its model, or a model run. Free text, no book text.")
    pages: tuple[int, ...]
    asked: dict[str, int] = Field(description="block id -> sentences shown, as in the ask.")
    blocks: dict[str, SrdClass] = Field(default_factory=dict, description="block id -> what the whole block was called.")
    sentences: dict[str, dict[int, SrdClass]] = Field(default_factory=dict, description="block id -> sentence number, from 1 -> what it was called.")
    dropped: dict[str, int] = Field(default_factory=dict, description="why -> answer lines dropped.")


class SrdRewording(Model):
    """One line printed in other words than the book's: a sentence or a
    heading of a block, or one cell of a table."""

    id: str = Field(description="The block id.")
    original: str = Field(description="The text the rewording stands for, exactly as the composition held it.")
    reworded: str = Field(description="What is printed instead. For a cell it may be empty.")
    redact: tuple[str, ...] = Field(default=(), description="Spans of the original a footnote covers, beside the listed names.")
    row: int | None = Field(default=None, description="For a cell: its row, from 0, in the table as composed.")
    column: int | None = Field(default=None, description="For a cell: its column, from 0.")


class SrdRedaction(Model):
    """What is taken out of a composition as naming a setting, beyond what a
    reading cuts: rows and columns of tables, and rewordings. Each holds the
    text it was made from and is applied only where that text still stands."""

    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    source: str = Field(description="Who ruled: a person, or a session and its model. Free text, no book text.")
    names: tuple[str, ...] = Field(default=(), description="The names looked for; a trailing * takes any ending, a leading = keeps the name's own case.")
    rewordings: tuple[SrdRewording, ...] = ()
    rows: dict[str, dict[int, tuple[str, ...]]] = Field(default_factory=dict, description="table id -> row left out, from 0 -> its cells.")
    columns: dict[str, dict[int, tuple[str, ...]]] = Field(default_factory=dict, description="table id -> column left out, from 0 -> its cells, top to bottom.")
    dropped: dict[str, int] = Field(default_factory=dict, description="why -> answer lines dropped.")


# -- a module converted to another game in place (D149) ----------------------

MechKind = Literal["stats", "treasure", "notation"]
ResolverName = Literal["name", "entry", "room", "cut", "ruled"]


class MechItem(Model):
    """One mechanical item a book prints, located by its game's notation
    (`mechanics.locate`): a stat line with the abilities after it, a room's
    treasure, or running text that writes a game's rules into prose."""

    item_id: str = Field(description="'m:' and the first block's id.")
    kind: MechKind
    game: str = Field(description="The game whose notation it is printed in (games.toml).")
    block_ids: tuple[str, ...] = Field(description="Its blocks in reading order; a creature's own heading is not among them.")
    page: int
    name: str = Field(default="", description="What its own heading names, a count such as (3) left off; '' when it has none.")
    heading_id: str | None = Field(default=None, description="Its own heading: the nearest heading before it.")
    room_id: str | None = Field(default=None, description="The heading of the entry it stands in: the nearest heading set in capitals before it.")
    marks: tuple[str, ...] = Field(default=(), description="For notation: the kinds of mark printed.")
    cuts: tuple[str, ...] = Field(default=(), description="For notation: brackets holding only marks, as printed, that may be cut whole.")


class Located(Model):
    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    items: tuple[MechItem, ...] = ()


class Replacement(Model):
    """What takes one item's place, and where it came from."""

    item_id: str
    resolver: ResolverName = Field(description="How it was found: a creature by name, an entry by name, the entry of its room, a bracket cut, or an owner's ruling.")
    source_book: str = Field(description="The book whose blocks are set; the same book for an appendix.")
    source_extraction: str
    put_ids: tuple[str, ...] = Field(default=(), description="The source book's blocks set in the item's place, in order.")
    clear_ids: tuple[str, ...] = Field(description="The item's book's blocks taken away.")
    left_ids: tuple[str, ...] = Field(default=(), description="The source's blocks of the entry that print no stat the cleared blocks print (saves, powers, equipment): left where the source prints them (D156, the owner's ruling).")
    cut: tuple[str, ...] = Field(default=(), description="For a cut: the brackets taken out of the block's text, as printed.")
    why: str = ""


class ConvertCase(Model):
    """An item no resolver settled, or a source entry nothing took: for the owner to rule on."""

    kind: str
    page: int
    block_id: str
    item_id: str = ""
    snippet: str = Field(description="At most 40 characters of the block's text.")
    why: str


class ConvertPlan(Model):
    schema_version: int = SCHEMA_VERSION
    book: str
    extraction: str
    source_game: str
    target_game: str
    drop_pages: tuple[int, ...] = Field(default=(), description="Pages left out of the written book: the catalog's pages with nothing left on them once its entries were set in the text.")
    inline: Literal["stats", "matching", "all"] = Field(default="stats", description="What of a catalog entry is set in the text: 'stats' its stat lines, cut to the fields a monster's block prints (the short build); 'matching' each block that adds a stat the cleared blocks print; 'all' the whole entry. The rest is left in the catalog (D156).")
    kept_pages: tuple[int, ...] = Field(default=(), description="The catalog's pages kept, for what was left on them; each is set again from its top, as it no longer holds what was set elsewhere.")
    taken_ids: tuple[str, ...] = Field(default=(), description="Blocks of the kept catalog pages not printed there: set in the text in their stead, or a heading with nothing left under it.")
    catalogs: tuple[str, ...] = Field(default=(), description="Where equivalents were looked up, in order: '<book>@<extraction>:<pages>'.")
    replacements: tuple[Replacement, ...] = ()
    cases: tuple[ConvertCase, ...] = ()
    counts: dict[str, int] = Field(default_factory=dict)
