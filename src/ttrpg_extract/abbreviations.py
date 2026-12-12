"""The abbreviations a book prints: what each stands for, where the book says so, and which it never explains (D116).

A rulebook says once that a short form stands for some words and then prints
the short form alone. Read by itself, a later line ("ML +1") says nothing to a
search for the words, nor to a reader of one entry. `read` finds, in one book,
every place that puts a short form beside its words, and how often each short
form is printed; `merge` sets the books of a library side by side.

Three ways of printing a definition are read:

- the words, then the short form in brackets: "Vorl Points (VP)";
- the short form, then the words in brackets: "VP (vorl points)";
- at the start of a line or a table's row, the short form, a mark or a cell's
  edge, and the words: "VP: Vorl Points".

Standing beside each other is not enough, since brackets hold anything. The
words must spell the short form, and the record says how (`by`):

- `initials`: the first letters of the words, in order, each small word ("of",
  "the") counted or not: "zone of wend" is ZW or ZOW;
- `letters`: the short form cut into one piece for each word, each piece the
  word's first letter and later letters of it in order: "morble" is ML, and
  "experience" may begin with its X. This is the weaker of the two, so it is
  asked only when no run of words gives the initials, and only of a short form
  in one case: "(Wend)" after a longer word is a word in brackets.

A plural is filed under its singular ("Vorl Points (VPs)" defines VP). Capitals
are kept apart from small letters, since books use VP and vp for two things;
`merge` names the other one beside each (`other_case`).

Nothing is guessed: a short form no page spells out has no sense in that book.
`merge` names the books that do spell it out, and that is a pointer for a
reader. It never becomes the book's own sense: two books use one short form
for different things.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from . import textnorm
from .calibration import Calibration

INITIALS = "initials"
LETTERS = "letters"

SMALL = frozenset("a an and at by for from in of on or per the to with".split())
"""Words a short form may leave out, and that no sense begins or ends with."""

_NOT_SHORT = SMALL | frozenset("as be do he if is it me no so up us we".split())
_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")
_SHORT = r"[A-Za-z](?:[A-Za-z]|[&/](?=[A-Za-z])){1,5}"
_AFTER = re.compile(rf"\(({_SHORT})\)")  # words (VP)
_BEFORE = re.compile(rf"(?<![\w&/])({_SHORT}) ?\(([^()|\n]{{3,60}})\)")  # VP (words)
_LINE = re.compile(rf"^\W*({_SHORT}) ?(?:[:=|\u2013\u2014]|- ) ?([^:;,.()|\d\n]{{3,60}})")  # VP: words
_STOP = re.compile(r"[.;:|()\n\u2022]")  # words before a bracket do not reach back over one of these
_ROMAN = re.compile(r"X{0,3}(?:IX|IV|V?I{0,3})")  # to 39, as chapters and levels are counted: ML, DC and MM are short forms
_CAPITALS = re.compile(r"(?<![\w&/])([A-Z]{2,5})(s?)(?![\w&/])")
_ORDINARY = re.compile(r"(?<![\w&/])(?=[A-Za-z]*[a-z])([A-Za-z]{2,5})(?![\w&/])")  # not all in capitals

VERSION = 1
"""Of a stored record: `merge` is given records of this version only."""

USED_MIN = 3
"""Printings in one book before a short form no page explains is listed."""


def _pieces(short: str, words: Sequence[str]) -> bool:
    """Whether `short` is cut into one piece for each word, each the word's
    first letter (or the x of "ex-") and later letters of it in order."""
    if not words:
        return not short
    word = words[0]
    starts = [0] if short[:1] == word[:1] else [1] if short[:1] == "x" and word.startswith("ex") else []
    for at in starts:
        taken, here = 1, at + 1
        while True:
            if _pieces(short[taken:], words[1:]):
                return True
            if taken == len(short):
                break
            here = word.find(short[taken], here) + 1
            if not here:
                break
            taken += 1
    return False


def _initials(letters: str, words: Sequence[str]) -> bool:
    """Whether `letters` are the first letters of `words`, each small word counted or not."""
    if not words:
        return not letters
    if letters[:1] == words[0][0] and _initials(letters[1:], words[1:]):
        return True
    return words[0] in SMALL and _initials(letters, words[1:])


def singular(short: str) -> str:
    """"VPs" is the plural of VP. A short form in small letters has none: "gs" may be two initials."""
    return short[:-1] if re.fullmatch(r"[A-Z][A-Z&/]+s", short) else short


def spells(short: str, words: Sequence[str]) -> str | None:
    """How `words` spell `short` (`INITIALS`, `LETTERS`), or None."""
    short = singular(short)
    letters = re.sub("[^a-z]", "", short.lower())
    said = [w.lower() for w in words]
    if not said or said[0] in SMALL or said[-1] in SMALL or letters in _NOT_SHORT or letters in said:
        return None
    big = [w for w in said if w not in SMALL]
    if len(big) > 1 and _initials(letters, said):
        return INITIALS
    if not (short.isupper() or short.islower()) or _ROMAN.fullmatch(short) or (short.islower() and set(letters) & set("aeiou")):
        return None  # "(Wend)" and "(men)" are words and "(VI)" counts: only a run of initials says otherwise
    return LETTERS if _pieces(letters, big) else None


def _tail(short: str, words: Sequence[str]) -> tuple[int, str] | None:
    """Where the fewest last words that spell `short` begin, and how: by their
    initials at any length before by their letters at any."""
    found = {k: spells(short, words[k:]) for k in range(len(words) - 1, -1, -1)}
    return next(((k, by) for by in (INITIALS, LETTERS) for k in found if found[k] == by), None)


@dataclass(frozen=True)
class Definition:
    """One place that puts a short form beside the words it stands for."""

    short: str
    words: str  # as printed
    by: str
    block: str
    page: int


@dataclass
class Read:
    """One book's short forms."""

    book: str
    extraction: str
    definitions: tuple[Definition, ...] = ()
    printed: Mapping[str, int] = field(default_factory=dict)  # runs of 2 to 5 capitals, and every short form defined here
    ordinary: Mapping[str, int] = field(default_factory=dict)  # 2 to 5 letters not all capitals, in small letters: "Wend" and "wend" say that WEND is a word


def _before(text: str, at: int) -> list[re.Match[str]]:
    """The words that run up to `at`, nothing but a space between the last and it."""
    start = max((m.end() for m in _STOP.finditer(text, 0, at)), default=0)
    found = list(_WORD.finditer(text, start, at))
    return found[-8:] if found and not text[found[-1].end() : at].strip() else []


def defined_in(text: str) -> list[tuple[str, str, str]]:
    """(short form, its words as printed, how they spell it) for each
    definition in a text, in order, a plural under its singular."""
    out = []
    for m in _AFTER.finditer(text):
        words = _before(text, m.start())
        tail = _tail(m[1], [w.group() for w in words])
        if tail:
            out.append((m.start(), m[1], text[words[tail[0]].start() : words[-1].end()], tail[1]))
    for m in _BEFORE.finditer(text):
        by = spells(m[1], _WORD.findall(m[2]))
        if by and not re.search(r"\d", m[2]):
            out.append((m.start(), m[1], m[2].strip(), by))
    at = 0
    for line in text.split("\n"):
        m = _LINE.match(line)
        if m:
            words = list(_WORD.finditer(m[2]))
            whole = spells(m[1], [w.group() for w in words])
            if whole:
                out.append((at, m[1], m[2].strip(), whole))
            else:  # "VP: Vorl Points of the walker": only initials say where the words end
                for k in range(2, len(words)):
                    if spells(m[1], [w.group() for w in words[:k]]) == INITIALS:
                        out.append((at, m[1], m[2][words[0].start() : words[k - 1].end()], INITIALS))
                        break
        at += len(line) + 1
    return [(singular(short), " ".join(words.split()), by) for _, short, words, by in sorted(out)]


def read(cal: Calibration) -> Read:
    """Every definition and every printing in one book's flow."""
    definitions: list[Definition] = []
    printed: Counter[str] = Counter()
    ordinary: Counter[str] = Counter()
    texts = [(b, cal.spelled(textnorm.readable(b.text))) for b in cal.flow]
    for block, text in texts:
        definitions += (Definition(short, words, by, block.id, block.page) for short, words, by in defined_in(text))
        printed.update(m[1] for m in _CAPITALS.finditer(text))
        ordinary.update(w.lower() for w in _ORDINARY.findall(text))
    for short in sorted({d.short for d in definitions} - set(printed)):
        own = re.compile(rf"(?<![^\W\d_]){re.escape(short)}(?![\w&/])")  # "5gp": a figure may stand right before it
        printed[short] = sum(len(own.findall(text)) for _, text in texts)
    return Read(cal.book.book, cal.book.extraction_id, tuple(definitions), printed, ordinary)


def _key(words: str) -> str:
    """One sense in its several printings: case, plurals, and where a word is joined or hyphened set aside."""
    return "".join(re.sub(r"(?<=[^s])s$", "", w.lower()) for w in _WORD.findall(words))


def _unsaid(printed: Mapping[str, int], ordinary: Mapping[str, int]) -> set[str]:
    """The runs of capitals that can be a short form no page explains: no
    Roman number, and not a word that is printed as often in other letters."""
    return {s for s, n in printed.items() if s.isupper() and not _ROMAN.fullmatch(s) and n > ordinary.get(s.lower(), 0)}


def senses(definitions: Iterable[Definition]) -> dict[str, list[dict]]:
    """Short form -> its senses, the most printed first, each with how it is
    spelled and where."""
    by: dict[str, dict[str, list[Definition]]] = defaultdict(lambda: defaultdict(list))
    for d in definitions:
        by[d.short][_key(d.words)].append(d)
    return {
        short: [
            {
                "words": Counter(d.words for d in found).most_common(1)[0][0],
                "by": INITIALS if any(d.by == INITIALS for d in found) else LETTERS,
                "at": [{"id": d.block, "page": d.page} for d in found],
            }
            for found in sorted(said.values(), key=lambda x: (-len(x), x[0].page))
        ]
        for short, said in sorted(by.items())
    }


def record(cal: Calibration, found: Read) -> dict:
    """What is stored for one book: its short forms with their senses and where
    each is said, those it prints `USED_MIN` times and never says, and, for
    `merge`, the counts that tell a short form from a word in capitals."""
    own = senses(found.definitions)
    for said in own.values():
        for sense in said:
            for place in sense["at"]:
                place["folio"] = cal.folio(place["page"])
    return {
        "version": VERSION,
        "book": found.book,
        "extraction": found.extraction,
        "abbreviations": {short: {"printed": found.printed.get(short, 0), "senses": said} for short, said in own.items()},
        "unexplained": {s: found.printed[s] for s in sorted(_unsaid(found.printed, found.ordinary) - set(own)) if found.printed[s] >= USED_MIN},
        "capitals": {s: n for s, n in sorted(found.printed.items()) if s.isupper()},
        "ordinary": dict(sorted(found.ordinary.items())),
    }


def merge(books: Sequence[Mapping]) -> dict:
    """The library, from the books' records: each short form with its senses and the books that say
    them, how often each book prints it, and the books that print it
    `USED_MIN` times and never say what it is. A word the library prints as
    often in other letters than capitals is no short form, unless a book
    defines it. `other_case` names the same letters in another case that some
    book explains."""
    said: dict[str, dict[str, dict]] = defaultdict(dict)
    for b in books:
        for short, found in b["abbreviations"].items():
            for sense in found["senses"]:
                at = said[short].setdefault(_key(sense["words"]), {"words": sense["words"], "by": sense["by"], "books": []})
                at["books"].append(b["book"])
                if sense["by"] == INITIALS:
                    at["by"] = INITIALS
    capitals: Counter[str] = Counter()
    small: Counter[str] = Counter()
    for b in books:
        capitals.update(b["capitals"])
        small.update(b["ordinary"])
    same: dict[str, list[str]] = defaultdict(list)
    for short in sorted(said):
        same[short.lower()].append(short)
    out = {}
    for short in sorted(set(said) | _unsaid(capitals, small)):
        own = {b["book"] for b in books if short in b["abbreviations"]}
        counts = {b["book"]: b["abbreviations"][short]["printed"] if b["book"] in own else b["capitals"].get(short, 0) for b in books}
        printed = {name: n for name, n in counts.items() if n}
        unsaid = sorted(b for b, n in printed.items() if n >= USED_MIN and b not in own)
        if short not in said and not unsaid:
            continue
        out[short] = {
            "senses": sorted(said[short].values(), key=lambda x: -len(x["books"])) if short in said else [],
            "printed": dict(sorted(printed.items(), key=lambda x: -x[1])),
            "unexplained_in": unsaid,
            "other_case": [s for s in same[short.lower()] if s != short],
        }
    return {"version": VERSION, "books": {b["book"]: b["extraction"] for b in books}, "abbreviations": out}


def rows(library: Mapping[str, dict]) -> list[list[str]]:
    """The library as a table to read: a row for each sense, and one for a short form no book explains."""
    out = [["short form", "stands for", "spelled by", "said in", "senses", "printed", "in books", "printed but not explained in", "also explained as"]]
    for short, x in sorted(library["abbreviations"].items(), key=lambda x: -sum(x[1]["printed"].values())):
        for sense in x["senses"] or [{"words": "", "by": "", "books": []}]:
            out.append([short, sense["words"], sense["by"], " ".join(sense["books"]), str(len(x["senses"])), str(sum(x["printed"].values())), str(len(x["printed"])), " ".join(x["unexplained_in"]), " ".join(x["other_case"])])
    return out


def render(library: Mapping[str, dict], limit: int = 20) -> str:
    """Console lines: counts, and short forms with the words they stand for."""
    all_ = library["abbreviations"]
    many = {s: x for s, x in all_.items() if len(x["senses"]) > 1}
    none = {s: x for s, x in all_.items() if not x["senses"]}
    total = lambda x: sum(x["printed"].values())  # noqa: E731
    out = [
        f"books       {len(library['books'])} read",
        f"explained   {len(all_) - len(none)} short form(s) that some book says in words; {len(many)} of them in more than one sense",
        f"unexplained {len(none)} short form(s) printed {USED_MIN} times or more in a book and explained in none",
        f"elsewhere   {sum(len(x['unexplained_in']) for x in all_.values() if x['senses'])} time(s) a book prints a short form that only another book explains",
    ]
    for s, x in sorted(many.items(), key=lambda x: -total(x[1]))[:limit]:
        out.append(textnorm.snippet(f"  {s}: " + " / ".join(y["words"] for y in x["senses"]), 40))
    return "\n".join(out)
