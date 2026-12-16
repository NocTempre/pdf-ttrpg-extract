"""Text comparison shared by verification, stitching, and gates.

PDF text arrives with unreliable seams: runs join with or without spaces,
ligatures sit in odd code points, and quotes and dashes vary by typesetter.
Every comparison in the pipeline therefore goes through `fold`, which removes
exactly those differences and nothing else. Words are never corrected,
reordered, or fuzzily matched: a quote is in a block or it is not.

Some characters in extracted text are not text at all. A glyph the PDF gives
no meaning for arrives as U+FFFD, as a control character, or as a private-use
code point: a row of leader dots, a bullet from a symbol font, an icon. This
module is the one place that says which characters those are
(`is_unreadable`), where they sit (`unreadable_runs`), and what text looks
like without them (`readable`). They never compare, never display, and are
never guessed at; the glyphs gate counts them.
"""

from __future__ import annotations

import functools
import re
import unicodedata

SNIPPET_MAX = 40
ELLIPSIS = chr(0x2026)

# Code points are written as integers so the source stays pure ASCII.
_SINGLE_QUOTES = (0x2018, 0x2019, 0x201A, 0x201B)
_DOUBLE_QUOTES = (0x201C, 0x201D, 0x201E)
_DASHES = (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2212)
_INVISIBLE = (0x00AD, 0x200B, 0xFEFF)  # soft hyphen, zero-width space, byte-order mark

_TRANSLATE: dict[int, str] = {
    **{cp: "'" for cp in _SINGLE_QUOTES},
    **{cp: '"' for cp in _DOUBLE_QUOTES},
    **{cp: "-" for cp in _DASHES},
    **{cp: "" for cp in _INVISIBLE},
}

REPLACEMENT = chr(0xFFFD)
# Control, private-use, unassigned, surrogate. Format characters (soft hyphen,
# zero-width space) are not here: they print nothing, so nothing was lost.
_UNREADABLE_CATEGORIES = frozenset({"Cc", "Co", "Cn", "Cs"})
# Only a character outside printable ASCII and whitespace can be unreadable;
# text with no such character is returned without a scan.
_SUSPECT = re.compile(r"[^\x20-\x7e\s]")
_WS = re.compile(r"\s+")
_TERMINAL = re.compile(r"[.!?][\"')\]]*$")
_WORD = re.compile(r"[A-Za-z]{2,}")


@functools.lru_cache(maxsize=8192)
def is_unreadable(ch: str) -> bool:
    """True for a character that stands where a printed glyph was and says
    nothing about it: U+FFFD, and any control, private-use, unassigned, or
    surrogate code point. Whitespace is never unreadable, and neither is a
    format character."""
    if ch.isspace():
        return False
    return ch == REPLACEMENT or unicodedata.category(ch) in _UNREADABLE_CATEGORIES


def unreadable_runs(text: str) -> tuple[tuple[int, int], ...]:
    """(start, length) of each maximal run of unreadable characters, in order."""
    if not _SUSPECT.search(text):
        return ()
    runs: list[tuple[int, int]] = []
    start = None
    for i, ch in enumerate(text):
        if is_unreadable(ch):
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(text) - start))
    return tuple(runs)


def _blank(text: str) -> str:
    """Every unreadable character replaced by a space, length unchanged."""
    runs = unreadable_runs(text)
    if not runs:
        return text
    chars = list(text)
    for start, length in runs:
        chars[start : start + length] = " " * length
    return "".join(chars)


def readable(text: str) -> str:
    """`text` without its unreadable characters, changed as little as possible.

    Each run, with the spaces and tabs around it, becomes one space, and a
    line that held a run loses the space that leaves at its ends. Line breaks
    stay where they are, so a table keeps its rows; every other character is
    untouched, so a quote copied from the result is still in the block."""
    if not unreadable_runs(text):
        return text
    lines = []
    for line in text.split("\n"):
        runs = unreadable_runs(line)
        if not runs:
            lines.append(line)
            continue
        joined, at = "", 0
        for start, length in runs:
            joined += line[at:start].rstrip(" \t") + " "
            at = start + length
            while at < len(line) and line[at] in " \t":
                at += 1
        lines.append((joined + line[at:]).strip(" \t"))
    return "\n".join(lines)


def _unify(text: str) -> str:
    return _blank(unicodedata.normalize("NFKC", text).translate(_TRANSLATE))


def fold(text: str) -> str:
    """Canonical comparison form: NFKC (which expands ligatures), unified
    quotes and dashes, unreadable characters removed, all whitespace removed,
    case folded.

    Removing all whitespace is deliberate. A run seam may or may not carry a
    space, so "PROFICIENCIES" and "P ROFICIENCIES" must compare equal.
    """
    return _WS.sub("", _unify(text)).casefold()


def contains(haystack: str, needle: str) -> bool:
    """True when `needle` occurs in `haystack` after folding. An empty needle
    is never contained: an empty quote proves nothing."""
    folded = fold(needle)
    return bool(folded) and folded in fold(haystack)


Keyed = tuple[str, frozenset[int]]


def keyed(text: str) -> Keyed:
    """(its letters and digits, folded, "&" read as "and"; the places in them
    where a printed word starts or ends). A run seam inside a word adds a
    place and takes none away."""
    letters, edges, at = [], {0}, 0
    for word in re.findall(r"[^\W_]+", _unify(text.replace("&", " and ")).casefold()):
        letters.append(word)
        at += len(word)
        edges.add(at)
    return "".join(letters), frozenset(edges)


def holds_words(haystack: str | Keyed, needle: str | Keyed, plural: bool = True) -> bool:
    """True when `needle`'s words stand in `haystack` whole and in order:
    spaces and signs between them aside, but starting where a word of the
    haystack starts and ending where one ends, or, unless `plural` is False,
    where a plural's "s" or "es" ends it: an index's "Vorl, Grey" names "grey
    vorls". "gate" is not in "investigate". An empty needle is never held."""
    have, edges = keyed(haystack) if isinstance(haystack, str) else haystack
    want = (keyed(needle) if isinstance(needle, str) else needle)[0]
    if not want:
        return False
    start = have.find(want)
    while start >= 0:
        end = start + len(want)
        if start in edges and (end in edges or plural and ((have[end : end + 1] == "s" and end + 1 in edges) or (have[end : end + 2] == "es" and end + 2 in edges))):
            return True
        start = have.find(want, start + 1)
    return False


def clean(text: str) -> str:
    """Display form: quotes and dashes unified, unreadable runs made one space,
    whitespace collapsed."""
    return _WS.sub(" ", _unify(text)).strip()


def ends_sentence(text: str) -> bool:
    """True when the text closes on terminal punctuation, allowing a trailing
    quote or bracket."""
    return bool(_TERMINAL.search(clean(text)))


_SENTENCE_END = re.compile("[.!?][\"')\\]”’]*\\s+(?=[\"'(\\[“‘]?[A-Z0-9])")
_LAST_WORD = re.compile(r"[A-Za-z.]+$")
_NO_BREAK_AFTER = frozenset({"e.g", "i.e", "p", "pp", "vs", "cf", "no", "st", "mr", "mrs", "dr", "ca", "approx"})
"""A full stop after one of these does not end a sentence. A sentence that is
not split is the safe mistake: two are then named, kept, or cut together."""


def sentences(text: str, starts: re.Pattern[str] | None = None) -> tuple[tuple[int, int], ...]:
    """Spans (start, end) that cut `text` into its sentences. They touch and
    cover the whole text, each with the space after it, so the pieces put
    together are the text again. A sentence ends at terminal punctuation
    followed by space and a capital or a digit; not after a short form
    (`_NO_BREAK_AFTER`) or a single letter, which is an initial or a list
    letter. Text with no such end is one sentence. A sentence also begins
    wherever `starts` matches, for a caller that knows a mark a new one
    opens with."""
    if not text:
        return ()
    ends: list[int] = [m.start() for m in starts.finditer(text) if m.start() > 0] if starts is not None else []
    for m in _SENTENCE_END.finditer(text):
        if text[m.start()] == ".":
            word = _LAST_WORD.search(text[: m.start()])
            token = word.group(0).lower() if word else ""
            if token in _NO_BREAK_AFTER or (len(token) == 1 and token.isalpha()):
                continue
        ends.append(m.end())
    ends = sorted(set(ends))
    return tuple(zip([0, *ends], [*ends, len(text)], strict=True))


def opens_lowercase(text: str) -> bool:
    """True when the first letter is lower-case: the shape of a sentence that
    turned a column or page."""
    for ch in clean(text):
        if ch.isalpha():
            return ch.islower()
    return False


def opens_capital(text: str) -> bool:
    """True when the first letter is upper-case."""
    for ch in clean(text):
        if ch.isalpha():
            return ch.isupper()
    return False


def has_real_word(text: str) -> bool:
    """True when the text holds at least one word of two or more letters.
    Unreadable characters at a block's edge can look like content; this is the
    test that they are not."""
    return bool(_WORD.search(clean(text)))


def has_unclosed_bracket(text: str) -> bool:
    """True when the text closes a bracket it never opened, i.e. it begins
    inside a bracket opened on an earlier line."""
    for open_ch, close_ch in (("[", "]"), ("(", ")")):
        depth = 0
        for ch in text:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth < 0:
                    return True
    return False


def snippet(text: str, limit: int = SNIPPET_MAX) -> str:
    """A structural excerpt for reports: never more than `limit` characters,
    and never more than 40 regardless of the limit asked for."""
    limit = max(1, min(limit, SNIPPET_MAX))
    text = clean(text)
    return text if len(text) <= limit else text[: limit - 1] + ELLIPSIS
