"""The one place a block's structural kind is decided.

Every stage that asks "is this a heading?", "is this furniture?", or "did the
text turn a column here?" asks a `Calibration`. An override in the book
profile therefore reaches every consumer or none; a half-applied override
produces convincing wrong output.

Classification is by label, shape, and position. Docling's export carries no
font face or size, so no test here uses one.
"""

from __future__ import annotations

import re
from functools import cached_property
from statistics import median
from typing import Literal, Mapping

from . import textnorm
from .models import Block, BookBlocks, BookProfile, RowSplit, Span

BlockKind = Literal[
    "furniture",  # running headers, footers, margin tabs
    "skip",  # an authored ruling that nothing should claim it
    "heading",  # display heading: ends a passage
    "section_heading",  # body-size heading, by shape: ends a passage
    "table",
    "picture",  # artwork, and lettering printed inside it
    "caption",
    "body",  # prose, list items, footnotes, formulas
]

# Kinds that a complete index must account for (see gates: residue).
CAPTURABLE: frozenset[str] = frozenset({"body", "table", "caption"})

_OVERRIDE_KIND: dict[str, BlockKind] = {
    "furniture": "furniture",
    "skip": "skip",
    "heading": "heading",
    "body": "body",
    "name_table": "table",  # a ruling about what the table opens, not about its kind
}

# Shape limits for a body-size heading. These are shape tests, not distances
# on the page: a heading is a short whole line that does not fill the measure.
_HEADING_MAX_WORDS = 8
_HEADING_MAX_MEASURE = 0.75
_SINGLE_LINE = 1.6
_HEADING_BAD_END = (".", "!", "?", ",", ";")
_CODE_POINT = re.compile("U\\+[0-9A-F]{4,6}")
_INK = re.compile("#[0-9A-F]{6}")
_LIGATURE = re.compile("[a-z]{2,3}")
_GLYPH_WORD = re.compile("[A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,2}")

# A place where furniture repeats: one box, as fractions of the page, that furniture blocks hold on this many
# pages. A span is at that place when every edge is within the tolerance. These are the furniture learner's own
# numbers (`profile._T`), so both ask the same question of a position.
PLACE_MIN_PAGES = 3
PLACE_X_TOL = 0.02
PLACE_Y_TOL = 0.01


class CoherenceError(ValueError):
    """A profile was applied to a book it was not made for."""


class Calibration:
    """A book's blocks read through its profile."""

    def __init__(self, book: BookBlocks, profile: BookProfile, turned: Mapping[str, int] | None = None) -> None:
        if profile.book != book.book or profile.fingerprint != book.fingerprint:
            raise CoherenceError(
                f"profile is for {profile.book!r} {profile.fingerprint}, book is {book.book!r} {book.fingerprint}"
            )
        if profile.extraction and profile.extraction != book.extraction_id:
            raise CoherenceError(
                f"profile for {profile.book!r} was made from extraction {profile.extraction}, "
                f"the blocks are extraction {book.extraction_id}: learn the profile again"
            )
        self.book = book
        # Table and picture id -> degrees it is printed turned on the page (`stream.turned`, D131); the profile's reading wins.
        self.turned = {k: v for k, v in {**dict(turned or {}), **profile.turned_ids}.items() if v}
        self.profile = profile
        self.by_id: dict[str, Block] = {b.id: b for b in book.blocks}
        # An id that names no block is a ruling about some other extraction.
        named = [o.block_id for o in profile.overrides] + list(profile.furniture_ids)
        strangers = sorted({i for i in named if i not in self.by_id})
        if strangers:
            raise CoherenceError(
                f"profile for {profile.book!r} names {len(strangers)} block(s) this extraction does not hold, "
                f"first {strangers[0]!r}"
            )
        misruled = sorted(o.block_id for o in profile.overrides if o.action == "name_table" and self.by_id[o.block_id].label != "table")
        if misruled:
            raise CoherenceError(
                f"profile for {profile.book!r} rules {len(misruled)} block(s) to be a table that opens with a name "
                f"which the extraction did not read as a table, first {misruled[0]!r}"
            )
        self._override: dict[str, BlockKind] = {o.block_id: _OVERRIDE_KIND[o.action] for o in profile.overrides}
        # Tables ruled to open with the name of the thing whose fields they hold.
        self.name_tables: frozenset[str] = frozenset(o.block_id for o in profile.overrides if o.action == "name_table")
        # Of those, the ones whose name is only the first N words of the first cell.
        self.name_words: dict[str, int] = {
            o.block_id: o.name_words for o in profile.overrides if o.action == "name_table" and o.name_words is not None
        }
        unknown = sorted(i for i in profile.apart_ids if i not in self.by_id)
        if unknown:
            raise CoherenceError(
                f"profile for {profile.book!r} keeps {len(unknown)} block(s) apart from the block before which the extraction does not hold, "
                f"first {unknown[0]!r}"
            )
        # Prose blocks a fresh layout does not join to the block before them (`srd.mend`).
        self.apart: frozenset[str] = frozenset(profile.apart_ids)
        # A character the extraction cannot read -> the word the book's legend gives its symbol (`srd.compose`).
        self.glyphs: dict[str, str] = {}
        # A character the extraction cannot read -> the typographic sign printed there (`srd.compose`).
        self.signs: dict[str, str] = {}
        for code, sign in profile.glyph_signs.items():
            ok = _CODE_POINT.fullmatch(code) is not None and len(sign) == 1 and not sign.isalnum() and not sign.isspace() and not textnorm.is_unreadable(sign)
            if not ok or not textnorm.is_unreadable(chr(int(code[2:], 16))) or code in profile.glyph_names:
                raise CoherenceError(
                    f"profile {profile.book}: glyph_signs holds {code!r}; a sign is one readable character that is no letter or figure, "
                    "for a code point written 'U+XXXX' that the extraction cannot read and that has no name in glyph_names"
                )
            self.signs[chr(int(code[2:], 16))] = sign
        # A letter the extraction holds where the page prints a ligature -> the letters printed there (`spelled`).
        self.letters: dict[str, str] = {}
        for code, word in profile.glyph_letters.items():
            ch = chr(int(code[2:], 16)) if _CODE_POINT.fullmatch(code) is not None else ""
            if not ch or ch.isascii() or not ch.isalpha() or _LIGATURE.fullmatch(word) is None:
                raise CoherenceError(
                    f"profile {profile.book}: glyph_letters holds {code!r} -> {word!r}; it names two or three small letters a-z "
                    "for the code point of a letter outside a-z, written 'U+019F'"
                )
            self.letters[ch] = word
        self._spelling = str.maketrans(self.letters)
        # How long a run of U+FFFD is a row of leader dots; 0: none is (`srd.compose`).
        self.leader_run: int = profile.leader_run
        # Pages whose blocks an outline should have left unread, with the kind (`outline.unread`).
        strangers = sorted(p for p in profile.unread_pages if p not in book.page_sizes)
        if strangers:
            raise CoherenceError(f"profile {profile.book}: unread_pages names page(s) the extraction does not hold: {strangers[:5]}")
        self.unread_pages: dict[int, str] = dict(profile.unread_pages)
        # The ink a named symbol is printed in -> the word the legend heads that column with (`srd.compose`).
        self.inks: dict[str, str] = {}
        for ink, word in profile.ink_names.items():
            if _INK.fullmatch(ink) is None or _GLYPH_WORD.fullmatch(word) is None:
                raise CoherenceError(f"profile {profile.book}: ink_names holds {ink!r} -> {word!r}; an ink is written '#RRGGBB' and its word is one to three words of letters")
            self.inks[ink] = word
        for code, word in profile.glyph_names.items():
            ok = _CODE_POINT.fullmatch(code) is not None and _GLYPH_WORD.fullmatch(word) is not None
            if not ok or not textnorm.is_unreadable(chr(int(code[2:], 16))):
                raise CoherenceError(
                    f"profile for {profile.book!r} names a symbol {code!r}: a name is one to three plain words for a code point "
                    "written 'U+E902' that the extraction cannot read"
                )
            self.glyphs[chr(int(code[2:], 16))] = word
        firsts, seconds = [a for a, _ in profile.join_ids], [b for _, b in profile.join_ids]
        unknown = sorted(i for i in (*firsts, *seconds) if i not in self.by_id)
        if unknown or len(set(firsts)) != len(firsts) or len(set(seconds)) != len(seconds) or any(a == b for a, b in profile.join_ids):
            raise CoherenceError(
                f"profile for {profile.book!r} joins {len(profile.join_ids)} pair(s) of blocks: {len(unknown)} block(s) the extraction does not hold"
                + (f", first {unknown[0]!r}" if unknown else "")
                + "; a block may break off once and be gone on in once, and not in itself"
            )
        # Where a paragraph breaks off -> where it goes on, though the join rule finds no such pair (`srd.mend`).
        self.join: dict[str, str] = dict(profile.join_ids)
        pairs = (*profile.fuse_ids, *profile.fuse_wide_ids)
        firsts, seconds = [a for a, _ in pairs], [b for _, b in pairs]
        unknown = sorted(i for i in (*firsts, *seconds, *profile.unfused_ids) if i not in self.by_id)
        unlike = [(a, b) for a, b in profile.fuse_ids if a in self.by_id and b in self.by_id and not (self.by_id[a].label == self.by_id[b].label and self.by_id[a].label in ("table", "picture"))]
        unlike += [(a, b) for a, b in profile.fuse_wide_ids if a in self.by_id and b in self.by_id and not self.by_id[a].label == self.by_id[b].label == "table"]
        if unknown or unlike or len(set(firsts)) != len(firsts) or len(set(seconds)) != len(seconds) or any(a == b for a, b in pairs) or set(seconds) & set(profile.unfused_ids):
            raise CoherenceError(
                f"profile for {profile.book!r} fuses {len(pairs)} pair(s) and keeps {len(profile.unfused_ids)} apart: {len(unknown)} block(s) the extraction does not hold"
                + (f", first {unknown[0]!r}" if unknown else "")
                + f", {len(unlike)} pair(s) not two tables or two pictures; a part goes on once and is gone on from once, not from itself, and is not both fused and kept apart"
            )
        # The part of a table or picture before a page turn -> the part after it (`sourcedoc`), by rows or, for `wide`, by columns.
        self.fuse: dict[str, str] = dict(pairs)
        self.wide: frozenset[tuple[str, str]] = frozenset(profile.fuse_wide_ids)
        # Tables or pictures ruled their own, not the part after a page turn of the one before (`gates.gate_splits`).
        self.unfused: frozenset[str] = frozenset(profile.unfused_ids)
        # The part after a page turn -> how many of its first rows print the table's header again in other words (`sourcedoc.fuse`).
        by_rows = {b for _, b in profile.fuse_ids}
        bad = [
            i
            for i, n in profile.fuse_header_rows
            if i not in by_rows or self.by_id[i].label != "table" or n < 0 or (self.by_id[i].table_shape is not None and n >= self.by_id[i].table_shape[0])
        ]
        twice = len({i for i, _ in profile.fuse_header_rows}) != len(profile.fuse_header_rows)
        if bad or twice:
            raise CoherenceError(
                f"profile for {profile.book!r} names the header rows of {len(profile.fuse_header_rows)} part(s): {len(bad)} not the part after a page turn "
                "of a table `fuse_ids` fuses by rows, or with fewer rows than none or as many as the part holds"
                + (f", first {bad[0]!r}" if bad else "")
                + ("; a part is named twice" if twice else "")
            )
        # Table id -> the rulings that part its rows, no cell in two of them (`srd.table_rows`, D163, D166).
        self.splits: dict[str, tuple[RowSplit, ...]] = {}
        held_by: dict[str, set[tuple[int, int]]] = {}
        bad = []
        for split in profile.split_rows:
            block, held = self.by_id.get(split.block_id), held_by.setdefault(split.block_id, set())
            grid = [row.split(" | ") for row in block.text.split("\n")] if block is not None and block.label == "table" else []
            for row, col, counts in split.cells:
                ok = 0 <= row < len(grid) and 0 <= col < len(grid[row]) and len(grid[row]) == max(map(len, grid)) and (row, col) not in held
                if not ok or sum(counts) != len(grid[row][col].split()):
                    bad.append(split.block_id)
                    break
                held.add((row, col))
            self.splits[split.block_id] = (*self.splits.get(split.block_id, ()), split)
        if bad:
            raise CoherenceError(
                f"profile for {profile.book!r} splits {len(bad)} row(s) of tables at words this extraction does not hold there, first in {bad[0]!r}"
            )
        # The rows of a header printed again are counted in the extraction's grid; a row split among them is more.
        self.header_rows: dict[str, int] = {
            i: n + sum(len(s.cells[0][2]) - len({r for r, _, _ in s.cells}) for s in self.splits.get(i, ()) if all(r < n for r, _, _ in s.cells))
            for i, n in profile.fuse_header_rows
        }
        self._furniture_ids = frozenset(profile.furniture_ids)
        self._kind: dict[str, BlockKind] = {}

    # -- lines and measure ----------------------------------------------

    def lines(self, block: Block) -> int:
        """Estimated number of text lines in the block."""
        return max(1, round(block.bbox.height / self.profile.body_line_height))

    @cached_property
    def _page_measure(self) -> dict[int, float]:
        """Per page: the median width of multi-line text blocks, i.e. the
        column measure as the page itself shows it."""
        widths: dict[int, list[float]] = {}
        for b in self.book.blocks:
            if b.label == "text" and not self._set_aside(b) and b.bbox.height >= 2 * self.profile.body_line_height:
                widths.setdefault(b.page, []).append(b.bbox.width)
        return {page: median(w) for page, w in widths.items()}

    def _set_aside(self, block: Block) -> bool:
        """Furniture or a recorded skip, by every rule that does not need the
        page measure: Docling's mark, the learned ids, an authored override."""
        if block.id in self._override:
            return self._override[block.id] in ("furniture", "skip")
        return block.furniture or block.label in ("page_header", "page_footer") or block.id in self._furniture_ids

    # -- kind -------------------------------------------------------------

    def kind(self, block: Block) -> BlockKind:
        """The block's structural kind. First matching rule wins: an authored
        override, then furniture, then label, then shape."""
        cached = self._kind.get(block.id)
        if cached is None:
            cached = self._kind[block.id] = self._classify(block)
        return cached

    def _classify(self, block: Block) -> BlockKind:
        if block.id in self._override:
            return self._override[block.id]
        if self._set_aside(block) or self._at_furniture_place(block):
            return "furniture"
        if block.label == "picture" or self._inside_picture(block):
            return "picture"
        if block.label == "table":
            return "table"
        if block.label == "caption":
            return "caption"
        if block.label in ("section_header", "title"):
            return "heading"
        if block.label == "text":
            if self._is_display_heading(block):
                return "heading"
            if self._is_section_heading(block):
                return "section_heading"
        return "body"

    def _place(self, span: Span) -> tuple[float, float, float, float]:
        width, height = self.book.page_sizes[span.page]
        return (span.bbox.x0 / width, span.bbox.top / height, span.bbox.x1 / width, span.bbox.bottom / height)

    @cached_property
    def _furniture_places(self) -> tuple[tuple[float, float, float, float], ...]:
        """The places furniture holds on `PLACE_MIN_PAGES` pages or more, by
        every rule that does not need a kind. A place is one box to three
        decimals of the page: a running line that keeps its position, such as
        a purchaser's watermark, is one place however many pages print it."""
        pages: dict[tuple[float, float, float, float], set[int]] = {}
        for block in self.book.blocks:
            if self._set_aside(block) and block.label != "picture":
                for span in block.spans:
                    place = tuple(round(v, 3) for v in self._place(span))
                    pages.setdefault(place, set()).add(span.page)
        return tuple(sorted(place for place, on in pages.items() if len(on) >= PLACE_MIN_PAGES))

    def _at_furniture_place(self, block: Block) -> bool:
        """True when one of the block's spans sits where furniture repeats.

        Docling can join a running line to the text before it as a second
        span: a watermark on a page that is one picture, joined to the last
        line of the page before. The block then holds furniture text under a
        body label, and no text test tells which words are whose. The whole
        block is furniture; `carried` reports it, and an authored `body`
        override brings it back."""
        if block.label in ("picture", "table") or not self._furniture_places:
            return False
        for span in block.spans:
            x0, top, x1, bottom = self._place(span)
            for fx0, ftop, fx1, fbottom in self._furniture_places:
                if (
                    abs(x0 - fx0) <= PLACE_X_TOL
                    and abs(x1 - fx1) <= PLACE_X_TOL
                    and abs(top - ftop) <= PLACE_Y_TOL
                    and abs(bottom - fbottom) <= PLACE_Y_TOL
                ):
                    return True
        return False

    def carried(self) -> tuple[Block, ...]:
        """Blocks that are furniture only because a span of theirs sits where
        furniture repeats (`_at_furniture_place`). Reported, so the exclusion
        is never silent: such a block can hold a line of real text too."""
        return tuple(
            b for b in self.book.blocks if b.id not in self._override and not self._set_aside(b) and self._at_furniture_place(b)
        )

    def _inside_picture(self, block: Block) -> bool:
        """Text Docling filed under a picture without calling it the picture's
        caption or footnote: lettering inside artwork, such as a folio set in
        an ornament or a title on a banner. It is part of the picture, not of
        the prose. An authored `body` override brings one back."""
        if block.parent_id is None or block.label in ("caption", "footnote", "table", "picture"):
            return False
        parent = self.by_id.get(block.parent_id)
        return parent is not None and parent.label == "picture"

    def lettering(self) -> tuple[Block, ...]:
        """Text blocks that are outside the flow because they are printed
        inside a picture. Reported, so the exclusion is never silent."""
        return tuple(b for b in self.book.blocks if b.label != "picture" and self.kind(b) == "picture")

    def _is_display_heading(self, block: Block) -> bool:
        """A single line set at display size that Docling labelled as text."""
        return (
            block.bbox.height >= self.profile.heading_floor
            and "\n" not in block.text
            and len(textnorm.clean(block.text).split()) <= _HEADING_MAX_WORDS
            and textnorm.has_real_word(block.text)
            and not textnorm.ends_sentence(block.text)
        )

    def _is_section_heading(self, block: Block) -> bool:
        """A body-size heading, by shape: one short line that opens with a
        capital, does not end like a sentence or clause, does not begin inside
        a bracket opened earlier, and does not fill the page's measure. The
        last test is what tells it from a wrapped sentence's final line."""
        text = textnorm.clean(block.text)
        if not text or block.bbox.height >= _SINGLE_LINE * self.profile.body_line_height:
            return False
        if len(text.split()) > _HEADING_MAX_WORDS or not textnorm.has_real_word(text):
            return False
        if not textnorm.opens_capital(text) or text.endswith(_HEADING_BAD_END):
            return False
        if textnorm.has_unclosed_bracket(text):
            return False
        measure = self._page_measure.get(block.page)
        return measure is not None and block.bbox.width < _HEADING_MAX_MEASURE * measure

    def is_stop(self, block: Block) -> bool:
        """True for the kinds that end a passage by themselves."""
        return self.kind(block) in ("heading", "section_heading", "table")

    # -- sequences ------------------------------------------------------

    @cached_property
    def flow(self) -> tuple[Block, ...]:
        """Blocks in reading order with furniture, skips, and pictures removed:
        what a passage actually flows through."""
        return tuple(b for b in self.book.blocks if self.kind(b) not in ("furniture", "skip", "picture"))

    @cached_property
    def flow_index(self) -> dict[str, int]:
        return {b.id: i for i, b in enumerate(self.flow)}

    def capturable(self) -> tuple[Block, ...]:
        """Blocks a complete index must claim or explicitly skip."""
        return tuple(b for b in self.flow if self.kind(b) in CAPTURABLE)

    def page_flow(self, page: int) -> tuple[Block, ...]:
        return tuple(b for b in self.flow if b.page == page)

    # -- turns and gaps -------------------------------------------------

    def turn(self, a: Block, b: Block) -> Literal["none", "column", "page"]:
        """How the text gets from `a` to the next flow block `b`: from where
        `a` ends (its last box) to where `b` begins (its first).

        A column turn is a move to the right that does not go down the page:
        `b` starts above `a`'s start, or `b` lies wholly to the right of `a`
        and starts above `a`'s end. The second form is a block that fills its
        column, whose continuation opens level with it."""
        end, start = a.spans[-1], b.spans[0]
        if start.page != end.page:
            return "page"
        if start.bbox.top < end.bbox.top and start.bbox.x0 > end.bbox.x0:
            return "column"
        if start.bbox.x0 >= end.bbox.x1 and start.bbox.top < end.bbox.bottom:
            return "column"
        return "none"

    def gap(self, a: Block, b: Block) -> float | None:
        """Vertical gap in points from `a` down to `b`, or None across a turn."""
        if self.turn(a, b) != "none":
            return None
        return b.spans[0].bbox.top - a.spans[-1].bbox.bottom

    def is_pitch_break(self, a: Block, b: Block) -> bool:
        """True when the space between two blocks in one column is wide enough
        to end a passage. Never true across a turn: a turn is not a gap."""
        gap = self.gap(a, b)
        return gap is not None and gap >= self.profile.pitch_break

    # -- citations ------------------------------------------------------

    def spelled(self, text: str) -> str:
        """`text` with each letter that stands for a ligature written out, as
        the page prints it (`BookProfile.glyph_letters`). Its length changes:
        an offset into the stored text is not one into this."""
        return text.translate(self._spelling) if self.letters else text

    def folio(self, page: int) -> int:
        """The printed folio for a PDF page: the one place this is converted."""
        return page - self.profile.folio_offset
