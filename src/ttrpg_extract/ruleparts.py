"""Parts of a rule the page prints in a recognisable form, found without a model.

A rule sentence is built from parts that play different roles. Seven of them
can be read from notation and a closed set of English function words:

    value      a quantity: a signed number ("+4"), dice ("2d6+1"), a target
               ("14+"), an ordinal with its noun ("5th level"), a number with
               the mark or word glued to it ("30'", "25gp", "10%"), a range,
               a fraction, a multiple ("x2", "half"), a frequency ("once per
               day"), with the rate ("per turn") or bound ("or more") that
               follows it
    effect     a value with what it is of or applies to ("+4 bonus on his
               attack throws", "1d6 points of damage", "proficiency throw of
               14+", "Cost: 25gp")
    condition  a clause opened by when, whenever, while, if, unless, until,
               provided, so long as, on a failure, on a success
    limit      a clause opened by cannot, may not, must not, never, only, do
               not, at most, at least, up to, minimum of, maximum of
    aside      words in parentheses
    term       a name: a run of capitalised words inside a sentence, an
               abbreviation in capitals, a label closed by a colon, and every
               other printing of a word the book has registered
    reference  a pointer to a page or chapter ("p. 284", "Chapter 6")

Every part is a span of the text given, so it points at the printed words and
restates nothing. The parse of a part (`RulePart.detail`) is made of those
same words.

Nothing here lists a game's vocabulary. A value is typed only where the
notation is the type (a sign, a d, a plus after the number, an ordinal
ending, a foot mark). Everything else is registered from the book, counted,
by `learn`: the word that recurs after numbers is a unit, the phrase effects
apply to is a case, a capitalised run seen inside a sentence is a name, the
word that follows many names is a kind of name. `find` then reads with that
vocabulary: a registered unit joins its number, a registered case after a
value makes an effect, and a registered name or case is marked wherever else
it is printed. This is the bottom-up reading: the library is built from the
values and their cases, not from a list of headings.

What this cannot do: say what a clause means, or whether a clause opened by
"while" or "only" is a rule or plain prose; find scope written as prose with
no notation ("in melee or at short range"); join a condition to the effect it
governs; or see a name the book never capitalises and never attaches a value
to. Those are for the model to locate. The word lists are English function
words and number words, constants of the language and not a fit to one book.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from .models import RulePart

TARGET_MAX_WORDS = 6  # the case an effect applies to is a name, not a sentence
CLAUSE_MAX_WORDS = 12
ASIDE_MIN_WORDS = 3  # "(1d4+1)" and "(5th level)" are not asides
KEYWORD_MAX_WORDS = 4
CASE_BACK_WORDS = 4  # words of a case read backwards from "of 14+"
QUANTITY_OF_WORDS = 3  # words of what a quantity is of ("points of fire damage")
LIST_MAX_ITEMS = 6  # further cases of one effect, written as a list with commas
UNIT_MIN_COUNT = 2  # a word is a unit once it follows a number this often
KEYWORD_MIN_COUNT = 2  # a case or name is matched elsewhere once it is seen this often
CLASS_MIN_NAMES = 3  # a word is a kind of name once it follows this many different names
STEM_MIN_LETTERS = 5  # a one-word name shorter than this is matched as printed only
MATCH_MIN_LETTERS = 4  # a keyword with no word this long is not matched elsewhere

_SIGNS = "+\\-−–"
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
_NUMBER_WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
_ORDINAL_WORDS = (
    "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|"
    "fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth"
)
_SIGNED = re.compile(rf"(?<![\w.,/{_SIGNS}])([{_SIGNS}])(\d+)(%?)(?![\d/])(?!\s?(?:st|nd|rd|th)\b)")
_DICE = re.compile(rf"(?<![A-Za-z0-9])(\d*)d(\d+|%)(?:\s?([{_SIGNS}x×])\s?(\d+))?(?![A-Za-z0-9])")
_WORD_DICE = re.compile(
    r"\b(?:(an?|one|two|three|four|\d+)\s+)?(extra|additional|bonus)\s+(?:(\w+)\s+)?(die|dice)\b(?:\s+of\s+(\w+))?",
    re.IGNORECASE,
)
_TARGET = re.compile(rf"(?<![\w.,/{_SIGNS}])(\d+)\+(?![\w(])")
_ORDINAL = re.compile(r"(?<![\w.,/])(\d+)\s?(st|nd|rd|th)\b")
_WORD_ORDINAL = re.compile(rf"\b({_ORDINAL_WORDS})\b", re.IGNORECASE)
_RANGE = re.compile(rf"(?<![\w.,/{_SIGNS}])({_NUM})(['\"]?)\s?(?:[-–]|to)\s?({_NUM})(['\"]?)(?![\w/])")
_FRACTION = re.compile(r"(?<![\w.,/])(?:(\d+)\s)?(\d+)\s?[/⁄]\s?(\d+)(?![\d/⁄])")
_TIMES = re.compile(r"(?<![\w.,/])[x×]\s?(\d+(?:[./]\d+)?)(?![\w/'\"])")
_MULTIPLE = re.compile(r"\b(half|double|twice|triple|quadruple|quintuple)\b", re.IGNORECASE)
_FREQUENCY = re.compile(r"\b(once|twice)\s(per|every|each|a)\s(?:other\s)?([A-Za-z]+)", re.IGNORECASE)
_NUMBER = re.compile(rf"(?<![\w.,/'\"⁄{_SIGNS}])({_NUM})(%|'(?:\d+\")?|\"|-?[A-Za-z]+)?")
_WORD_NUMBER = re.compile(rf"\b({_NUMBER_WORDS})\b", re.IGNORECASE)
_PAGE = re.compile(r"(?<!\w)(?:(?P<book>[A-Z][A-Za-z&]+)\s)?(?:pp?\.|pages?)\s?(?P<page>\d+(?:\s?[-–]\s?\d+)?)")
_CHAPTER = re.compile(r"\bChapter\s(\d+)\b")
_CONDITION = re.compile(
    r"\b(when|whenever|while|if|unless|until|provided|so long as|as long as|on a failure|on a success)\b", re.IGNORECASE
)
_LIMIT = re.compile(
    r"\b(cannot|can not|may not|must not|do not|does not|never|only|no more than|at most|at least|up to"
    r"|(?:minimum|maximum|min|max)(?=\s(?:of\b|\d)))\b",
    re.IGNORECASE,
)
_ASIDE = re.compile(r"\(([^()]{1,300})\)")
_CLAUSE_MARK = re.compile(r"[.,;:()\[\]]")
_WORD = re.compile(r"\S+")
_NEXT = re.compile(r"\s([A-Za-z][A-Za-z'’-]*)")
_TOKEN = re.compile(r"[A-Za-z][\w'’&-]*")
_PER = re.compile(r"\s(per|every|each)\s", re.IGNORECASE)
_PER_AMOUNT = re.compile(rf"(?:{_NUM}['\"]?|(?:{_NUMBER_WORDS})\b)", re.IGNORECASE)
_SLASH = re.compile(r"/([A-Za-z]+)")
_OF = re.compile(r"\sof\s")
_BOUND = re.compile(r"\sor\s(more|less|greater|fewer|higher|lower)\b", re.IGNORECASE)
_LABEL_BEFORE = re.compile(r"(?<![\w&])([A-Z]{2,6}|[A-Z][a-z]{1,11})\s(?:of\s)?$")
_COLON_BEFORE = re.compile(r"((?:[A-Z][\w'’]*\s?){1,4}):\s$")
_OF_BEFORE = re.compile(r"((?:[A-Za-z][\w'’-]*\s){1,%d})of\s$" % CASE_BACK_WORDS)
_ROMAN = re.compile(r"[IVXLC]+")
# The point of these does not end a sentence: versus, page, compare, for example, that is.
_ABBREVIATED = re.compile(r"(?:^|[\s(])(?:v|vs|p|pp|cf|e\.g|i\.e)$", re.IGNORECASE)
_ABBREVIATION = re.compile(r"[A-Z]{2,6}s?")
_LIST_ITEM = re.compile(r"[A-Za-z][A-Za-z'’ -]*")
_KEY_START = re.compile(r"(?<![\w-])\S")  # where a keyword can begin: `_key_pattern` opens with the same look behind

_NOUNS = frozenset({"bonus", "penalty", "modifier"})
_PREPOSITIONS = frozenset({"to", "on", "against", "versus", "vs", "for", "per"})
_STOPS = frozenset(
    {"and", "or", "but", "while", "when", "whenever", "if", "unless", "as", "so", "instead", "plus", "that", "which", "who"}
)
_DETERMINERS = frozenset(
    {"a", "an", "the", "his", "her", "its", "their", "your", "any", "all", "each", "every", "this", "that", "these", "those"}
)
# Words that carry grammar and not content. A unit, a case, or a name is never one of these.
_FUNCTION = (
    _STOPS
    | _DETERMINERS
    | _PREPOSITIONS
    | frozenset(
        """
        of in at by with from is are was were be been being am it he she they we you i him them us me my our whom whose
        himself herself itself themselves not no nor then than also only very more most less least many much few some
        such both either neither other another can may must will would should could might shall do does did done has
        have had having up out off over under into onto upon about after before during within without between among
        through throughout until since because although though whether where there here how what why yes once twice
        just even still too however thus hence otherwise rather like unlike except despite regardless additional
        further furthermore alternatively finally thereafter apart now see note normally subsequent above below
        """.split()
    )
)
_OPERATIONS = {"+": "plus", "-": "minus", "−": "minus", "–": "minus", "x": "times", "×": "times"}
_ORDINAL_ENDS = {1: "st", 2: "nd", 3: "rd"}


class _Value:
    __slots__ = ("start", "end", "kind", "detail")

    def __init__(self, start: int, end: int, kind: str, detail: list[tuple[str, str]]):
        self.start, self.end, self.kind, self.detail = start, end, kind, detail

    def part(self) -> RulePart:
        return RulePart(role="value", start=self.start, end=self.end, detail=tuple(self.detail))


def _singular(word: str) -> str:
    word = word.casefold()
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _key_pattern(key: str, *, stem: bool) -> str | None:
    """A pattern for every printing of a keyword: any spacing or hyphen
    between its words and a plural of its last word; a one-word name of
    `STEM_MIN_LETTERS` letters or more also in its -s, -ed, and -ing forms."""
    words = key.split()
    if not any(len(re.sub(r"\W", "", word)) >= MATCH_MIN_LETTERS for word in words) or (len(words) == 1 and key in _FUNCTION):
        return None
    last = words[-1]
    if stem and len(words) == 1:
        base = re.sub(r"(?:ing|es|s)$", "", last)
        if len(base) >= STEM_MIN_LETTERS:
            return rf"(?<![\w-]){re.escape(base)}(?:s|es|ed|ing)?(?![\w-])"
    body = [re.escape(word) for word in words[:-1]] + [re.escape(_singular(last)) + "(?:s|es)?"]
    return r"(?<![\w-])" + r"[\s-]+".join(body) + r"(?![\w-])"


class Vocabulary:
    """What a book's own pages register, counted (`learn`). Empty, it changes
    nothing: `find` then reads notation alone."""

    def __init__(
        self,
        units: Counter[str] | None = None,
        cases: Counter[str] | None = None,
        names: Counter[str] | None = None,
        seen_inside: Counter[str] | None = None,
        classes: Counter[str] | None = None,
        layout: Iterable[str] = (),
        located: Iterable[str] = (),
    ):
        self.unit_counts = units or Counter()  # singular word after a number -> times
        self.case_counts = cases or Counter()  # keyword an effect applies to -> effects
        self.name_counts = names or Counter()  # keyword of a capitalised run or a label -> times
        self.seen_inside = seen_inside or Counter()  # of those, times seen inside a sentence
        self.class_counts = classes or Counter()  # word after names -> different names it follows
        self.units = frozenset(u for u, n in self.unit_counts.items() if n >= UNIT_MIN_COUNT)
        self.classes = frozenset(w for w, n in self.class_counts.items() if n >= CLASS_MIN_NAMES)
        merged: Counter[str] = Counter()
        for key, n in self.case_counts.items():
            words = key.split()
            merged[" ".join(words[:-1] + [_singular(words[-1])])] += n
        self.cases = frozenset(k for k, n in merged.items() if n >= KEYWORD_MIN_COUNT)
        # A name is matched in lower case only when the book prints it as a name inside a sentence, or when the
        # layout gives it (a heading, an entry's term) and it is more than one word: one common word in a heading
        # ("Notes", "Large") is not a name wherever it is printed.
        self.layout = frozenset(k for k in layout if " " in k)
        self.names = frozenset(
            k
            for k, n in self.name_counts.items()
            if k not in self.cases and ((n >= KEYWORD_MIN_COUNT and self.seen_inside[k]) or k in self.layout)
        )
        # A term the model tier located and the code found again in its block (`modelparts.verify`). It was read,
        # not counted, so it needs no count and is matched in lower case and in its forms like a name.
        self.located = frozenset(k for k in located if k not in self.cases and k not in self.names)
        self._case_after = self._compile(self.cases, stem=False, anchor=r"\s")
        self._known = self._compile_known(self.cases | self.names | self.located)
        self._source = {
            **{k: "located" for k in self.located},
            **{k: "name" for k in self.names},
            **{k: "case" for k in self.cases},
        }

    def _compile(self, keys: Iterable[str], *, stem: bool, anchor: str = "") -> tuple[re.Pattern[str], list[str]] | None:
        found, ordered = [], []
        for key in sorted(keys, key=lambda k: (-len(k), k)):
            pattern = _key_pattern(key, stem=stem and (key in self.names or key in self.located))
            if pattern:
                found.append(f"(?P<k{len(found)}>{pattern})")
                ordered.append(key)
        return (re.compile(anchor + "(?:" + "|".join(found) + ")", re.IGNORECASE), ordered) if found else None

    def case_after(self, text: str, at: int) -> tuple[int, str] | None:
        """A registered case printed right after position `at`: where it ends
        and the keyword, or None."""
        if self._case_after is None:
            return None
        pattern, keys = self._case_after
        match = pattern.match(text, at)
        return (match.end(), keys[int(match.lastgroup[1:])]) if match else None

    def _compile_known(self, keys: Iterable[str]) -> tuple[dict[str, re.Pattern[str]], tuple[str, ...], list[str]] | None:
        """The keywords as one pattern per first letter, each alternative
        numbered by its place in one order over all of them: longest keyword
        first. A whole book registers some thousands of keywords, and one
        pattern holding them all tries every one at every letter of a text.
        Returns the patterns, the first letters that are not ASCII (a letter
        of the text can match one of those without being it), and the order."""
        found: dict[str, list[str]] = defaultdict(list)
        ordered: list[str] = []
        for key in sorted(keys, key=lambda k: (-len(k), k)):
            pattern = _key_pattern(key, stem=key in self.names or key in self.located)
            if pattern:
                found[key[0]].append(f"(?P<k{len(ordered)}>{pattern})")
                ordered.append(key)
        if not ordered:
            return None
        compiled = {first: re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE) for first, parts in found.items()}
        return compiled, tuple(first for first in compiled if not first.isascii()), ordered

    def known(self, text: str) -> list[tuple[int, int, str, str]]:
        """Every printing of a registered case or name in `text`: the
        leftmost first, of two that start together the longer keyword, and
        none that begins inside the one before it."""
        if self._known is None:
            return []
        patterns, odd, keys = self._known
        out = []
        resume = 0
        for start in _KEY_START.finditer(text):
            at = start.start()
            if at < resume:
                continue
            letter = text[at]
            # ASCII letters match each other only as the same letter in either case; anything else is tried
            # against every pattern, since case folding outside ASCII is not one letter to one letter.
            firsts = (letter.lower(), *odd) if letter.isascii() else patterns
            best = None
            for first in firsts:
                pattern = patterns.get(first)
                match = pattern.match(text, at) if pattern is not None else None
                if match is not None and (best is None or int(match.lastgroup[1:]) < int(best.lastgroup[1:])):
                    best = match
            if best is not None:
                key = keys[int(best.lastgroup[1:])]
                out.append((best.start(), best.end(), key, self._source[key]))
                resume = best.end()
        return out

    def keywords(self) -> Counter[str]:
        """The registered words that are matched wherever they are printed."""
        counts: Counter[str] = Counter({k: self.name_counts[k] for k in self.names})
        for key, n in self.case_counts.items():
            words = key.split()
            merged = " ".join(words[:-1] + [_singular(words[-1])])
            if merged in self.cases:
                counts[merged] += n
        return counts


EMPTY = Vocabulary()


class _Scan:
    def __init__(self) -> None:
        self.parts: list[RulePart] = []
        self.units: list[str] = []  # singular words seen after a number
        self.inside: list[str] = []  # keywords of capitalised runs seen inside a sentence
        self.labels: list[str] = []  # keywords of labels and of runs that open a sentence
        self.after: list[tuple[str, str]] = []  # (word after a run, keyword of the run)


def _clause(text: str, start: int, limit: int) -> int:
    """Where a clause that starts at `start` ends: before the first mark of
    punctuation that closes a clause, or after `limit` words, whichever is
    first. A comma or point inside a number, the point of an abbreviation
    (v., vs., p., e.g., i.e.), and the comma after a hyphen do not close it."""
    end = len(text)
    for mark in _CLAUSE_MARK.finditer(text, start):
        at, ch = mark.start(), mark.group()
        before, after = text[at - 1 : at], text[at + 1 : at + 2]
        if ch in ",." and before.isdigit() and after.isdigit():
            continue
        if ch == "," and before == "-":
            continue
        if ch == "." and _ABBREVIATED.search(text[start:at]):
            continue
        end = at
        break
    words = list(_WORD.finditer(text, start, end))
    if len(words) > limit:
        end = words[limit - 1].end()
    return start + len(text[start:end].rstrip())


def _opens_sentence(text: str, at: int) -> bool:
    """Whether the word at `at` opens a sentence, so that its capital says
    nothing: the text starts there, or a full stop, question mark, exclamation
    mark, or colon comes before it (through any opening quote or bracket)."""
    before = text[:at].rstrip()
    before = before.rstrip("\"“‘'([").rstrip()
    if not before:
        return True
    if before[-1] in "!?:":
        return True
    if before[-1] == ".":
        return not _ABBREVIATED.search(before[:-1])
    return False


def _function(word: str) -> bool:
    return word.casefold().strip("'’") in _FUNCTION


# The closed lists and tests `chunks` reads a tie with: the same ones the parts were read with.
PREPOSITIONS = _PREPOSITIONS
DETERMINERS = _DETERMINERS


def function_word(word: str) -> bool:
    """Whether `word` carries grammar and not content."""
    return _function(word)


def abbreviates(before: str) -> bool:
    """Whether a point printed after `before` closes an abbreviation (v., p., e.g.) and not a sentence."""
    return bool(_ABBREVIATED.search(before))


def _effect(text: str, value: _Value, vocabulary: Vocabulary) -> RulePart | None:
    """The effect a signed value opens, or None when nothing names what the
    value is or what it applies to."""
    end = _clause(text, value.end, TARGET_MAX_WORDS + 6)
    words = list(_WORD.finditer(text, value.end, end))
    at, last = 0, value.end
    detail: list[tuple[str, str]] = [("value", text[value.start : value.end])]

    def low(i: int) -> str:
        return words[i].group().casefold()

    if words and low(0) in _NOUNS:
        detail.append(("kind", words[0].group()))
        at, last = 1, words[0].end()
    elif len(words) > 1 and low(1) in _NOUNS and low(0) not in _STOPS | _PREPOSITIONS | _DETERMINERS:
        detail.append(("of", words[0].group()))
        detail.append(("kind", words[1].group()))
        at, last = 2, words[1].end()
    if at < len(words) and low(at).rstrip(".") in _PREPOSITIONS:
        target = []
        rest = words[at + 1 :]
        for n, word in enumerate(rest):
            if word.group().casefold() in _STOPS:
                break
            if n >= TARGET_MAX_WORDS:
                # The cap falls inside a name: finish the run of capitals, and the kind of name after it.
                inside_name = target[-1].group()[:1].isupper() and (
                    word.group()[:1].isupper() or _singular(word.group()) in vocabulary.classes
                )
                if not inside_name:
                    break
            target.append(word)
        while target and _function(target[-1].group()):
            target.pop()  # a case does not end in a function word
        if target:
            detail.append((words[at].group().casefold(), text[target[0].start() : target[-1].end()]))
            last = target[-1].end()
            for item_start, item_end in _list_after(text, last):
                detail.append(("also", text[item_start:item_end]))
                last = item_end
    if len(detail) == 1:
        return None
    return RulePart(role="effect", start=value.start, end=last, detail=tuple(detail))


def _list_after(text: str, at: int) -> list[tuple[int, int]]:
    """Further items of a list written with commas and closed by "and" or
    "or" before the sentence ends (", damage rolls, and morale rolls."): the
    span of each item, or nothing when the words after `at` are not such a
    list. A list of two joined by "and" alone is not read: the words after
    the "and" may as well open the next clause."""
    items: list[tuple[int, int]] = []
    pos = at
    while len(items) < LIST_MAX_ITEMS:
        comma = re.compile(r",\s(?:(and|or)\s)?").match(text, pos)
        if not comma:
            return []
        item = _LIST_ITEM.match(text, comma.end())
        if not item:
            return []
        words = item.group().split()
        if not words or len(words) > KEYWORD_MAX_WORDS or _CONDITION.match(words[0]) or _LIMIT.match(item.group()):
            return []
        end = comma.end() + len(item.group().rstrip())
        items.append((comma.end(), end))
        pos = end
        if comma.group(1):
            return items if len(items) >= 2 and text[pos : pos + 1] in (".", ";", ")", "") else []
    return []


def _clauses(text: str, pattern: re.Pattern[str], role: str) -> list[RulePart]:
    found: list[RulePart] = []
    for match in pattern.finditer(text):
        if found and match.start() < found[-1].end:
            continue  # an opener inside the clause before it
        if match.group().casefold() == "if" and text[: match.start()].rstrip().casefold().endswith(" as"):
            continue  # "as if" compares; it sets no condition
        end = _clause(text, match.start(), CLAUSE_MAX_WORDS)
        rest = text[match.end() : end].strip()
        if not rest and " " not in match.group():
            continue
        end = max(end, match.end())
        found.append(
            RulePart(role=role, start=match.start(), end=end, detail=(("opener", match.group()), ("clause", rest)))
        )
    return found


def _values(text: str, vocabulary: Vocabulary, scan: _Scan, claimed: list[tuple[int, int]]) -> list[_Value]:
    values: list[_Value] = []

    def free(span: tuple[int, int]) -> bool:
        return not any(a < span[1] and span[0] < b for a, b in claimed)

    def take(start: int, end: int, kind: str, detail: list[tuple[str, str]]) -> _Value | None:
        if not free((start, end)):
            return None
        value = _Value(start, end, kind, detail)
        values.append(value)
        claimed.append((start, end))
        return value

    for m in _DICE.finditer(text):
        count, sides, operation, amount = m.groups()
        detail = [("count", count or "1"), ("sides", sides)]
        if operation:
            detail.append((_OPERATIONS[operation], amount))
        take(m.start(), m.end(), "dice", detail)
    for m in _WORD_DICE.finditer(text):
        take(m.start(), m.end(4), "word dice", [("count", m.group(1) or "1"), ("unit", m.group(4))])
    for m in _TARGET.finditer(text):
        take(m.start(), m.end(), "target", [("target", m.group(1))])
    for m in _SIGNED.finditer(text):
        sign, amount, percent = m.groups()
        detail = [("sign", "+" if sign == "+" else "-"), ("amount", amount)]
        if percent:
            detail.append(("unit", "%"))
        take(m.start(), m.end(), "signed", detail)
    for m in _ORDINAL.finditer(text):
        number = int(m.group(1))
        ending = "th" if 10 < number % 100 < 14 else _ORDINAL_ENDS.get(number % 10, "th")
        if m.group(2) == ending:
            take(m.start(), m.end(), "ordinal", [("ordinal", m.group(1))])
    for m in _FREQUENCY.finditer(text):
        take(m.start(), m.end(), "frequency", [("times", m.group(1)), ("per", m.group(3))])
    for m in _RANGE.finditer(text):
        detail = [("from", m.group(1)), ("to", m.group(3))]
        if m.group(4):
            detail.append(("unit", m.group(4)))
        take(m.start(), m.end(), "number", detail)
    for m in _FRACTION.finditer(text):
        take(m.start(), m.end(), "number", [("amount", m.group())])
    for m in _TIMES.finditer(text):
        take(m.start(), m.end(), "times", [("times", m.group(1))])
    for m in _MULTIPLE.finditer(text):
        take(m.start(), m.end(), "times", [("times", m.group(1))])
    for m in _NUMBER.finditer(text):
        amount, glued = m.groups()
        detail = [("amount", amount)]
        end = m.end()
        if glued and glued.lstrip("-").casefold() == "s":
            pass  # a plural ("20s"), not a unit
        elif glued and glued[0] == "-" and not free((m.end(1), m.end())):
            end = m.end(1)
        elif glued:
            detail.append(("unit", glued.lstrip("-")))
        take(m.start(), end, "number", detail)
    for m in list(_WORD_NUMBER.finditer(text)) + list(_WORD_ORDINAL.finditer(text)):
        # A number written as a word is a value only beside a word the book has made a unit, or in a rate.
        following = _NEXT.match(text, m.end())
        if not following or _function(following.group(1)):
            continue
        registered = _singular(following.group(1)) in vocabulary.units
        if registered or (_PER.match(text, following.end()) and m.re is _WORD_NUMBER):
            name = "amount" if m.re is _WORD_NUMBER else "ordinal"
            value = take(m.start(), following.end(), "ordinal" if name == "ordinal" else "number", [(name, m.group()), ("unit", following.group(1))])
            if value is not None and name == "ordinal":
                value.kind = "ordinal noun"

    for value in sorted(values, key=lambda v: v.start):
        if value.kind != "absorbed":
            _extend(text, value, vocabulary, scan, claimed, values)
    return sorted((v for v in values if v.kind != "absorbed"), key=lambda v: v.start)


def _extend(
    text: str, value: _Value, vocabulary: Vocabulary, scan: _Scan, claimed: list[tuple[int, int]], values: list[_Value]
) -> None:
    """Join to a value the words that belong to it: the noun of an ordinal,
    a registered unit, a rate, a bound, and a label printed before it."""

    def grow(end: int) -> bool:
        if any(a < end and value.end < b for a, b in claimed if (a, b) != (value.start, value.end)):
            return False
        claimed[claimed.index((value.start, value.end))] = (value.start, end)
        value.end = end
        return True

    has_unit = any(name == "unit" for name, _ in value.detail)
    following = _NEXT.match(text, value.end)
    word = following.group(1) if following and not _function(following.group(1)) else None
    if value.kind == "ordinal" and word and grow(following.end()):
        scan.units.append(_singular(word))
        value.detail.append(("unit", word))
    elif value.kind in ("number", "dice") and word and not has_unit and not vocabulary.case_after(text, value.end):
        scan.units.append(_singular(word))
        if (_singular(word) in vocabulary.units or _PER.match(text, following.end())) and grow(following.end()):
            value.detail.append(("unit", word))
    if value.kind in ("number", "dice", "signed", "ordinal noun"):
        slash = _SLASH.match(text, value.end)
        per = _PER.match(text, value.end)
        if slash and grow(slash.end()):
            value.detail.append(("per", slash.group(1)))
        elif per:
            end, rate = per.end(), []
            amount = _PER_AMOUNT.match(text, end)
            if amount:
                rate.append(amount.group())
                for other in values:
                    if other is not value and other.kind == "number" and other.start == amount.start():
                        claimed.remove((other.start, other.end))
                        other.kind = "absorbed"
                end = amount.end()
            noun = _NEXT.match(text, end) if amount else re.compile(r"([A-Za-z][A-Za-z'’-]*)").match(text, end)
            if noun and not _function(noun.group(1)):
                rate.append(noun.group(1))
                end = noun.end()
            if rate and grow(end):
                value.detail.append((per.group(1).casefold(), " ".join(rate)))
    if value.kind in ("number", "dice"):
        bound = _BOUND.match(text, value.end)
        if bound and grow(bound.end()):
            value.detail.append(("bound", "or " + bound.group(1)))
    if value.kind == "number":
        label = _LABEL_BEFORE.search(text[: value.start])
        if label:
            word, at = label.group(1), label.start(1)
            named = word.isupper() or (not _opens_sentence(text, at) and not _function(word))
            if named and not any(a < value.start and at < b for a, b in claimed):
                claimed[claimed.index((value.start, value.end))] = (at, value.end)
                value.start = at
                value.detail.insert(0, ("label", word))


def _effects(text: str, values: list[_Value], vocabulary: Vocabulary) -> list[RulePart]:
    out: list[RulePart] = []
    starts = {v.start: v for v in values}
    for value in values:
        printed = text[value.start : value.end]
        if value.kind == "signed":
            effect = _effect(text, value, vocabulary)
            if effect is not None:
                out.append(effect)
                continue
        if value.kind == "target":
            before = _OF_BEFORE.search(text[: value.start])
            if before:
                words = list(_TOKEN.finditer(before.group(1)))
                while words and not _function(words[-1].group()):
                    words.pop()
                first = before.start(1) + (words[-1].end() if words else 0)
                first += len(text[first : before.end(1)]) - len(text[first : before.end(1)].lstrip())
                case = text[first : before.end(1)].strip()
                if case:
                    detail = [("case", case), ("target", printed)]
                    end = value.end
                    on = re.compile(r"\son\s").match(text, end)
                    if on and on.end() in starts and starts[on.end()].kind == "dice":
                        end = starts[on.end()].end
                        detail.append(("dice", text[on.end() : end]))
                    out.append(RulePart(role="effect", start=first, end=end, detail=tuple(detail)))
            continue
        if value.kind in ("number", "dice", "signed", "times"):
            label = _COLON_BEFORE.search(text[: value.start]) if value.kind != "signed" else None
            if label:
                out.append(
                    RulePart(
                        role="effect",
                        start=label.start(1),
                        end=value.end,
                        detail=(("label", label.group(1).strip()), ("value", printed)),
                    )
                )
                continue
            case = vocabulary.case_after(text, value.end)
            if case:
                out.append(
                    RulePart(role="effect", start=value.start, end=case[0], detail=(("value", printed), ("of", text[value.end : case[0]].strip())))
                )
                continue
        if value.kind in ("number", "dice"):
            of = _OF.match(text, value.end)
            if of is None and not any(name == "unit" for name, _ in value.detail):
                # "1d6 points of snib": one word between the number and "of" is its unit.
                unit = _NEXT.match(text, value.end)
                if unit and not _function(unit.group(1)):
                    of = _OF.match(text, unit.end())
            if of:
                words = []
                for word in _TOKEN.finditer(text, of.end()):
                    gap = text[(words[-1].end() if words else of.end()) : word.start()]
                    if gap.strip() or _function(word.group()) or len(words) >= QUANTITY_OF_WORDS:
                        break
                    words.append(word)
                if words:
                    out.append(
                        RulePart(
                            role="effect",
                            start=value.start,
                            end=words[-1].end(),
                            detail=(("value", printed), ("of", text[words[0].start() : words[-1].end()])),
                        )
                    )
    return out


def _terms(text: str, vocabulary: Vocabulary, scan: _Scan, references: list[tuple[int, int]]) -> list[RulePart]:
    found: list[RulePart] = []
    tokens = list(_TOKEN.finditer(text))

    def capital(token: re.Match[str]) -> bool:
        word = token.group()
        return len(word) > 1 and word[0].isupper()

    def abbreviation(token: re.Match[str]) -> bool:
        return bool(_ABBREVIATION.fullmatch(token.group())) and not _ROMAN.fullmatch(token.group())

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not capital(token) or (_function(token.group()) and not abbreviation(token)):
            i += 1
            continue
        run = [token]
        while i + len(run) < len(tokens):
            following = tokens[i + len(run)]
            gap = text[run[-1].end() : following.start()]
            if capital(following) and gap in (" ", " & ") and not (_function(following.group()) and not abbreviation(following)):
                run.append(following)
                continue
            after = tokens[i + len(run) + 1] if i + len(run) + 1 < len(tokens) else None
            if following.group() == "of" and gap == " " and after is not None and capital(after) and text[following.end() : after.start()] == " ":
                run.extend((following, after))
                continue
            break
        i += len(run)
        start, end = run[0].start(), run[-1].end()
        if any(a < end and start < b for a, b in references):
            continue
        opens = _opens_sentence(text, start)
        label = text[end : end + 1] == ":" and text[end + 1 : end + 2] in (" ", "")
        capitals = sum(1 for token in run if capital(token))
        if opens and capitals == 1 and not label and not abbreviation(run[0]):
            continue  # one capitalised word at the start of a sentence says nothing
        key = keyword(text[start:end])
        kind = "label" if label else "abbreviation" if capitals == 1 and abbreviation(run[0]) else "name"
        if key is not None:
            (scan.labels if opens or label else scan.inside).append(key)
        following = _NEXT.match(text, end)
        if following and not label and following.group(1)[0].islower() and not _function(following.group(1)):
            if key is not None and not opens:
                scan.after.append((_singular(following.group(1)), key))
            if _singular(following.group(1)) in vocabulary.classes:
                end = following.end()
        found.append(RulePart(role="term", start=start, end=end, detail=(("kind", kind),)))

    for start, end, key, source in vocabulary.known(text):
        if not any(a < end and start < b for a, b in references):
            found.append(RulePart(role="term", start=start, end=end, detail=(("kind", f"registered {source}"), ("keyword", key))))

    kept: list[RulePart] = []
    for part in sorted(found, key=lambda p: (p.start, -(p.end - p.start))):
        if not any(k.start <= part.start and part.end <= k.end for k in kept):
            kept.append(part)
    return kept


def _scan(text: str, vocabulary: Vocabulary) -> _Scan:
    scan = _Scan()
    parts = scan.parts
    claimed: list[tuple[int, int]] = []

    for match in _PAGE.finditer(text):
        detail = [("page", match.group("page"))]
        if match.group("book"):
            detail.insert(0, ("book", match.group("book")))
        parts.append(RulePart(role="reference", start=match.start(), end=match.end(), detail=tuple(detail)))
        claimed.append(match.span())
    for match in _CHAPTER.finditer(text):
        parts.append(RulePart(role="reference", start=match.start(), end=match.end(), detail=(("chapter", match.group(1)),)))
        claimed.append(match.span())
    references = list(claimed)

    values = _values(text, vocabulary, scan, claimed)
    parts.extend(value.part() for value in values)
    for match in _WORD_DICE.finditer(text):
        if match.group(5) and any(v.kind == "word dice" and v.start == match.start() for v in values):
            parts.append(
                RulePart(
                    role="effect",
                    start=match.start(),
                    end=match.end(),
                    detail=(("amount", text[match.start() : match.end(4)]), ("of", match.group(5))),
                )
            )
    parts.extend(_effects(text, values, vocabulary))
    parts.extend(_clauses(text, _CONDITION, "condition"))
    parts.extend(_clauses(text, _LIMIT, "limit"))
    for match in _ASIDE.finditer(text):
        if sum(1 for word in match.group(1).split() if any(ch.isalpha() for ch in word)) >= ASIDE_MIN_WORDS:
            parts.append(RulePart(role="aside", start=match.start(), end=match.end()))
    parts.extend(_terms(text, vocabulary, scan, references))
    scan.parts = sorted(parts, key=lambda p: (p.start, -p.end, p.role))
    return scan


def find(text: str, vocabulary: Vocabulary = EMPTY) -> tuple[RulePart, ...]:
    """Every part found in `text`, in reading order; of two that start
    together the longer comes first. Parts of different roles may overlap: a
    value sits inside its effect, a term inside either, and an effect may sit
    inside a condition. With no vocabulary only notation is read."""
    return tuple(_scan(text, vocabulary).parts)


def keyword(phrase: str) -> str | None:
    """The form a case or a name is registered under: case folded, without
    the determiners it opens with or the punctuation around it. None when
    nothing with a letter is left, or more than `KEYWORD_MAX_WORDS` words."""
    words = [w.strip(".,;:!?\"'()[]").casefold() for w in phrase.split()]
    words = [w for w in words if w]
    while words and words[0] in _DETERMINERS:
        words.pop(0)
    if not words or len(words) > KEYWORD_MAX_WORDS or not any(ch.isalpha() for w in words for ch in w):
        return None
    return " ".join(words)


def cases(part: RulePart) -> tuple[str, ...]:
    """The phrases an effect names as what its value is of or applies to.
    A case that goes on past a function word ("gribble throws against tall
    murths") also gives its head, the words before it ("gribble throws"):
    the head is the name, the rest narrows it."""
    if part.role != "effect":
        return ()
    out: list[str] = []
    for name, words in part.detail:
        if name in _PREPOSITIONS or name in ("of", "case", "also"):
            out.append(words)
            tokens = words.split()
            while tokens and tokens[0].casefold() in _DETERMINERS:
                tokens.pop(0)
            head = []
            for token in tokens:
                if _function(token.strip(".,;:")):
                    break
                head.append(token)
            if head and len(head) < len(tokens):
                out.append(" ".join(head))
    return tuple(out)


def learn(texts: Iterable[str], names: Iterable[str] = (), located: Iterable[str] = ()) -> Vocabulary:
    """The vocabulary `texts` register, read from the bottom up in two
    passes: units, names, and kinds of name from notation alone; then the
    cases of the effects that reading finds. `names` are names known from
    the layout (headings, entry terms); like a label they count as seen but
    not as seen inside a sentence. `located` are terms the model tier
    pointed at and the code found again; each is registered as printed,
    whatever its count."""
    texts = list(texts)
    units: Counter[str] = Counter()
    name_counts: Counter[str] = Counter()
    inside: Counter[str] = Counter()
    after: dict[str, set[str]] = defaultdict(set)
    for text in texts:
        scan = _scan(text, EMPTY)
        units.update(scan.units)
        inside.update(scan.inside)
        name_counts.update(scan.inside)
        name_counts.update(scan.labels)
        for word, key in scan.after:
            after[word].add(key)
    layout = []
    for name in names:
        key = keyword(name)
        if key is not None:
            name_counts[key] += 1
            layout.append(key)
    classes = Counter({word: len(keys) for word, keys in after.items()})
    first = Vocabulary(units=units, classes=classes)
    case_counts: Counter[str] = Counter()
    for text in texts:
        for part in _scan(text, first).parts:
            for phrase in cases(part):
                key = keyword(phrase)
                if key is not None:
                    case_counts[key] += 1
    read = [key for key in map(keyword, located) if key is not None]
    return Vocabulary(
        units=units, cases=case_counts, names=name_counts, seen_inside=inside, classes=classes, layout=layout, located=read
    )


def library(texts: Iterable[str]) -> Counter[str]:
    """Keyword -> the number of effects that name it as their case, over
    `texts`. This is the vocabulary a book attaches its values to, read from
    the page; nothing in it was listed by hand or named by a model."""
    return Counter(learn(texts).case_counts)
