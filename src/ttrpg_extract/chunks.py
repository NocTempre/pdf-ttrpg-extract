"""Rule chunks: a value joined to what it is of, with the conditions and limits that stand with it.

`ruleparts.find` gives the parts of a text one by one. A rule is several of
them read together, and the join that matters most is from a value to the
words that say what the value is. `link` makes that join from the parts
already found, and changes none of them.

A tie is made by the first of these rules that applies. Each reads notation
and the closed lists of function words `ruleparts` reads with; none lists a
game's words, and none ties by distance alone. One word of dice is read
beside those lists, by ruling: the verb "roll" in its forms (see `_ROLLS`).

    effect              the value stands inside an effect part: the reader
                        already joined it ("+4 bonus on his gribble throws")
    own_label           the value part opens with its label ("AC 3")
    record_name         the value is a field of a run in a line of fields,
                        and the run has one name: every field of the run
                        is tied to the name, not to the field beside it
                        (see "A line of fields" below)
    linked_term_before  a term, then "of", "is", "are", a colon, or an equals
                        sign, then the value ("Reach of 13 or more")
    term_after          the value, a space, a term ("4 murths")
    term_before         a term, a space, the value ("Reach 30'"). Dice
                        right after a term that closes on a form of "roll"
                        ("he rolls 2d6") are not tied to it: the dice are
                        what is rolled, and the verb names nothing they
                        are of
    preposition         the value, a preposition with or without a
                        determiner, a term ("10% of the hoard"). Not where
                        the term is the reach of the value and not what it
                        is of: after "against" or "versus"; after "for",
                        unless the value is dice ("2d6 for the hoard");
                        and after "of" when "within" stands right before
                        the value ("within 5' of the hearth")
    bracket_after_term  a term, then a bracket that opens with the value
                        ("skiffs (25gp each)")
    item_label          a list item (after a comma, semicolon, colon, or an
                        opening bracket) that is one to three content words
                        and then the value, and nothing more ("reach 240'").
                        Dice after a label that closes on a form of "roll"
                        are not tied to it, as under term_before
    bracket_after_item  a list item of a few words, then a bracket that opens
                        with the value ("no second try (x0.5)"): the value is
                        tied to the item

A line of fields is a table printed as a sentence. It is read where a
sentence opens with a labelled value and a colon ("Hoard Cost 900gp:": the
label is the value's own, or one to three capitalised words before it) and
goes on with two values or more. What follows the colon is cut into runs at
each semicolon, and a run into parts at a comma, an "or", an equals sign, or
a "with" that a small letter follows, outside brackets. The name of a part is
a run of capitalised words, with the small words between them, that stands
right before one of its values ("Slow Hop 4th tier"). A part with two values
or more and exactly one such name has its values tied to that name, before
it or after ("3 tolls Tall Kick 2nd tier"). One case is left out: when "of"
stands right before the name ("12 tolls pick of Leap Far ... or Slow Hop
..."), the name is one of several, and a value before it is of them all,
which no rule here can say, so it is not tied to the first of them. A value
that carries its own label is no field. A part with no name, or with two, is
left to the rules below, which read each value with the word beside it.

A run is one rule, whatever tied its values: every tie whose value stands in
the run is gathered into one chunk, and the values of the run that no rule
tied are listed with that chunk as `untied` (they are loose all the same). A
tie says what one value is of, which is what a lexicon of a game's terms and
its cross-references are built from; the chunk says which clauses are one
rule. A run in which no rule tied anything makes no chunk.

A bracket that opens a sum ("(4 + 2 + 1)"), or that an equals sign, an
operator, or a number follows ("(73 - 48) 25"), is a working, not a value of
the words before it, and neither bracket rule reads it.

Elsewhere, ties whose words overlap make one chunk. A condition or limit is put with a
chunk in one of three ways, and only the first is read from the words:

    holds_value          the value stands inside the condition or limit
                         ("up to 3 murths", "if his Reach is 13 or more")
    opens_sentence       the condition or limit opens the sentence: it is put
                         with every chunk of that sentence
    nearest_in_sentence  otherwise, with the chunk that ends nearest before
                         it in the sentence, or failing that the next one

What this cannot do: tell a name in a line of fields from a capitalised word
joined to it by a small word ("Pick of Tall Kick" is read as one name), or
find a name printed in small letters; say that a count before several names is of them all; tie a value to a term that is not beside it (the subject
of its sentence, when a reach follows the value, is left unfound, and the
value loose); say that a
condition governs an effect (the last two rules are position, not reading);
open a rule that prints no value; or tell a rule from a worked sum, a page
number in an index, or a measurement in a description. A value no rule
reaches is returned as loose, never tied to the nearest thing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from . import ruleparts
from .models import Attached, Linking, RuleChunk, RulePart, Tie, TieRule

LABEL_MAX_WORDS = 3  # an item's label is a name, not a clause
ITEM_MAX_WORDS = 8  # the words of a list item a bracketed value is tied to
RULES: tuple[TieRule, ...] = (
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
)

_MARK = re.compile(r"[.,;:()\[\]!?]")
_LINK = re.compile(r"(?:\s(?:of|is|are)\s|:\s|\s?=\s?)", re.IGNORECASE)
_PREPOSITION = re.compile(
    r"\s(?:vs\.|%s)\s(?:(?:%s)\s)?" % ("|".join(sorted(ruleparts.PREPOSITIONS | {"of"})), "|".join(sorted(ruleparts.DETERMINERS))),
    re.IGNORECASE,
)
_SUM = re.compile(r"\s?(?:[+\-−–×/=*]|x(?=[\s\d]))")
_RESULT = re.compile(r"\)\s?(?:[=+\-−–×*]|x(?=[\s\d])|\d)")
_LABEL_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_OPENS_ITEM = ",;:(["
# The verb of dice, in every game that has them. A term that closes on it and stands right before dice is the act of
# rolling them, not what they decide. Measured before it was written (DECISIONS D58); no other word is listed.
_ROLLS = re.compile(r"(?:re-?)?roll(?:s|ed|ing)?", re.IGNORECASE)
_AGAINST = frozenset({"against", "versus", "vs", "vs."})
_NAME_WORD = re.compile(r"[A-Z][\w'’-]*")
_PART_ENDS = re.compile(r"[,=]|\sor\s|\swith\s(?=[a-z])")
_WORDS = re.compile(r"\S+")
RECORD_MIN_FIELDS = 2  # a name and one value is a label, which the other rules read; a record has more
_WITHIN = re.compile(r"(?<![\w-])within\s$", re.IGNORECASE)
_OF_NAME = re.compile(r"\sof\s$")  # a name that "of" governs is one of several: what stands before the "of" is of them all


def _marks(text: str) -> list[int]:
    """Where a clause closes or a bracket opens. A comma, point, or colon
    inside a number, the comma after a hyphen, the point of an abbreviation,
    and a point with a letter or digit right after it close nothing."""
    out = []
    for mark in _MARK.finditer(text):
        at, ch = mark.start(), mark.group()
        before, after = text[at - 1 : at], text[at + 1 : at + 2]
        if ch in ",.:" and before.isdigit() and after.isdigit():
            continue
        if ch == "," and before == "-":
            continue
        if ch == "." and (after.isalnum() or ruleparts.abbreviates(text[:at])):
            continue
        out.append(at)
    return out


def _sentences(text: str, marks: Sequence[int]) -> list[tuple[int, int]]:
    """The sentences of `text`: each ends at a full stop, question mark, or
    exclamation mark that the next word does not carry on from in lower case."""
    out, start = [], 0
    for at in marks:
        if text[at] not in ".!?":
            continue
        rest = text[at + 1 :].lstrip("\"”’)]")
        if rest and (not rest[0].isspace() or rest.lstrip()[:1].islower()):
            continue
        end = len(text) - len(rest)
        if text[start:end].strip():
            out.append((start, end))
        start = end
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def _item_start(text: str, marks: Sequence[int], at: int) -> tuple[int, str]:
    """Where the item holding position `at` begins, and the mark that opens it ("" at the start of the text)."""
    opener = max((m for m in marks if m < at), default=None)
    if opener is None:
        return len(text) - len(text.lstrip()), ""
    start = opener + 1
    while start < at and text[start].isspace():
        start += 1
    return start, text[opener]


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and (text[start].isspace() or text[start] in ":,;"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ":,;"):
        end -= 1
    return start, end


def _content(text: str, start: int, end: int) -> tuple[int, int]:
    """`text[start:end]` without the function words and marks it opens or closes on ("of", "on his")."""
    start, end = _trim(text, start, end)
    words = list(re.finditer(r"\S+", text[start:end]))
    while words and ruleparts.function_word(words[0].group().strip(".,;:")):
        words.pop(0)
    while words and ruleparts.function_word(words[-1].group().strip(".,;:")):
        words.pop()
    return (start + words[0].start(), start + words[-1].end()) if words else (start, start)


def _label_words(text: str, start: int, end: int, most: int) -> bool:
    """Whether `text[start:end]` is one to `most` words of letters, single spaced, opening and closing on a content word."""
    words = text[start:end].split(" ")
    if not 1 <= len(words) <= most or any(not _LABEL_WORD.fullmatch(word) for word in words):
        return False
    return not ruleparts.function_word(words[0]) and not ruleparts.function_word(words[-1])


def _own_label(text: str, value: RulePart) -> str | None:
    """The label `value` opens with, when its span holds the label and an amount after it."""
    label = dict(value.detail).get("label")
    return label if label and text.startswith(label, value.start) and value.start + len(label) < value.end else None


def _name_before(text: str, start: int, at: int) -> tuple[int, int] | None:
    """The run of capitalised words, with the small words between them, that ends right before position `at` and
    begins no earlier than `start`; None when the word before `at` is not capitalised."""
    if at - 1 <= start or text[at - 1] != " ":
        return None
    words = [(start + m.start(), start + m.end()) for m in _WORDS.finditer(text[start : at - 1])]
    took: list[tuple[int, int]] = []
    for a, b in reversed(words):
        word = text[a:b]
        if _NAME_WORD.fullmatch(word) or (took and word.isalpha() and ruleparts.function_word(word)):
            took.append((a, b))
        else:
            break
    while took and not _NAME_WORD.fullmatch(text[took[-1][0] : took[-1][1]]):
        took.pop()  # a small word is inside a name, never the opening of one
    return (took[-1][0], took[0][1]) if took else None


def _parts_of_run(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """A run of a line of fields cut at each comma, "or", and equals sign that stands outside brackets. A comma inside
    a number cuts nothing, and a bracket that does not close inside the run is not a bracket here."""
    out, cut, depth, at = [], start, 0, start
    while at < end:
        ch = text[at]
        if ch in "([" and text.find(")" if ch == "(" else "]", at, end) != -1:
            depth += 1
        elif ch in ")]" and depth:
            depth -= 1
        elif depth == 0:
            mark = _PART_ENDS.match(text, at, end)
            if mark and not (ch == "," and text[at - 1 : at].isdigit() and text[at + 1 : at + 2].isdigit()):
                out.append((cut, at))
                cut = at = mark.end()
                continue
        at += 1
    out.append((cut, end))
    return out


def _records(text: str, values: Sequence[RulePart], marks: Sequence[int]) -> tuple[dict[tuple[int, int], tuple[int, int]], list[tuple[int, int]]]:
    """For each value that is a field of a named part in a line of fields, the span of the name; and the span of
    every run of every such line (see the module's "A line of fields"). The head of the line, the labelled value
    before the colon, is no field and stands in no run."""
    out: dict[tuple[int, int], tuple[int, int]] = {}
    every: list[tuple[int, int]] = []
    ordered = sorted(values, key=lambda v: v.start)
    for begin, close in _sentences(text, marks):
        inside = [v for v in ordered if begin <= v.start and v.end <= close]
        if len(inside) <= RECORD_MIN_FIELDS or text[inside[0].end : inside[0].end + 1] != ":":
            continue
        head = inside[0]
        lead = begin + len(text[begin : head.start]) - len(text[begin : head.start].lstrip())
        if lead < head.start:
            words = text[lead : head.start - 1].split(" ")
            if text[head.start - 1] != " " or len(words) > LABEL_MAX_WORDS or not all(_NAME_WORD.fullmatch(w) for w in words):
                continue  # the head's label is a name of a few capitalised words, not the opening of a clause
        elif not _own_label(text, head):
            continue
        runs, cut = [], head.end + 1
        for at in range(head.end + 1, close):
            if text[at] == ";":
                runs.append((cut, at))
                cut = at + 1
        runs.append((cut, close))
        every.extend(runs)
        for run in runs:
            for start, end in _parts_of_run(text, *run):
                fields = [v for v in inside[1:] if start <= v.start and v.end <= end and not _own_label(text, v)]
                if len(fields) < RECORD_MIN_FIELDS:
                    continue
                names = {name for name in (_name_before(text, start, v.start) for v in fields) if name is not None}
                names = {n for n in names if not any(v.start < n[1] and n[0] < v.end for v in fields)}
                if len(names) == 1:
                    (name,) = names
                    governed = _OF_NAME.search(text[: name[0]]) is not None
                    out.update({(v.start, v.end): name for v in fields if v.start >= name[1] or not governed})
    return out, every


def _tie(
    text: str,
    value: RulePart,
    effects: Sequence[RulePart],
    terms: Sequence[RulePart],
    marks: Sequence[int],
    names: dict[tuple[int, int], tuple[int, int]],
) -> Tie | None:
    def tie(start: int, end: int, rule: TieRule, term: bool = False) -> Tie:
        return Tie(value_start=value.start, value_end=value.end, target_start=start, target_end=end, rule=rule, term=term)

    holding = [e for e in effects if e.start <= value.start and value.end <= e.end and (e.start, e.end) != (value.start, value.end)]
    if holding:
        effect = min(holding, key=lambda e: e.end - e.start)
        before, after = _content(text, effect.start, value.start), _content(text, value.end, effect.end)
        start, end = max((before, after), key=lambda span: span[1] - span[0])
        if end > start:
            return tie(start, end, "effect", any((t.start, t.end) == (start, end) for t in terms))
    label = _own_label(text, value)
    if label:
        return tie(value.start, value.start + len(label), "own_label")
    name = names.get((value.start, value.end))
    if name is not None:
        return tie(name[0], name[1], "record_name", any((t.start, t.end) == name for t in terms))
    for term in terms:
        if term.end < value.start and _LINK.fullmatch(text, term.end, value.start):
            return tie(term.start, term.end, "linked_term_before", True)
    for term in terms:
        if term.start == value.end + 1 and text[value.end] == " ":
            return tie(term.start, term.end, "term_after", True)
    for term in terms:
        if term.end == value.start - 1 and text[term.end] == " ":
            if _rolled(text, term.start, term.end, value):
                break  # dice after the verb of rolling: a later rule may say what they are for, this one cannot
            return tie(term.start, term.end, "term_before", True)
    preposition = _PREPOSITION.match(text, value.end)
    if preposition and not _reach(text, value, preposition.group().split()[0].casefold()):
        for term in terms:
            if term.start == preposition.end():
                return tie(term.start, term.end, "preposition", True)
    # A bracket that opens with the value says something of the words before it, unless it opens a sum.
    bracketed = value.start >= 2 and text[value.start - 2 : value.start] == " (" and not _working(text, value.end)
    if bracketed:
        for term in terms:
            if term.end == value.start - 2:
                return tie(term.start, term.end, "bracket_after_term", True)
    start, opener = _item_start(text, marks, value.start)
    closes = min((m for m in marks if m >= value.end), default=len(text))
    if opener and opener in _OPENS_ITEM and start < value.start and text[value.start - 1] == " " and not text[value.end : closes].strip():
        if _label_words(text, start, value.start - 1, LABEL_MAX_WORDS) and not _rolled(text, start, value.start - 1, value):
            return tie(start, value.start - 1, "item_label")
    if bracketed:
        start, _ = _item_start(text, marks, value.start - 2)
        start, end = _trim(text, start, value.start - 2)
        words = text[start:end].split()
        if 1 <= len(words) <= ITEM_MAX_WORDS and any(word[:1].isalpha() and not ruleparts.function_word(word) for word in words):
            return tie(start, end, "bracket_after_item")
    return None


def _reach(text: str, value: RulePart, preposition: str) -> bool:
    """Whether the term after `preposition` says how far `value` reaches (whom it is against, what it is for, what it
    is within a distance of) and not what it is an amount of. Read from the preposition and one word before the value."""
    if preposition in _AGAINST:
        return True
    if preposition == "for":
        return "sides" not in dict(value.detail)
    return preposition == "of" and bool(_WITHIN.search(text, max(0, value.start - 8), value.start))


def _rolled(text: str, start: int, end: int, value: RulePart) -> bool:
    """Whether `value` is dice and `text[start:end]`, the words right before it, close on a form of "roll"."""
    return "sides" in dict(value.detail) and bool(_ROLLS.fullmatch(text[start:end].split()[-1]))


def _working(text: str, at: int) -> bool:
    """Whether the bracket whose first value ends at `at` is a working: a sum
    goes on inside it, or an equals sign, an operator, or a number follows it."""
    if _SUM.match(text, at):
        return True
    close = text.find(")", at)
    return close != -1 and bool(_RESULT.match(text, close))


def _run_of(runs: Sequence[tuple[int, int]], at: int) -> int | None:
    """Which run of a line of fields holds the offset `at`, if any."""
    return next((i for i, (start, end) in enumerate(runs) if start <= at < end), None)


def _core(tie: Tie) -> tuple[int, int]:
    return min(tie.value_start, tie.target_start), max(tie.value_end, tie.target_end)


def _attach(text: str, parts: Sequence[RulePart], groups: list[list[Tie]], spans: list[tuple[int, int]], marks: Sequence[int]) -> list[list[Attached]]:
    attached: list[list[Attached]] = [[] for _ in groups]
    sentences = _sentences(text, marks)
    for part in parts:
        if part.role not in ("condition", "limit"):
            continue
        holds = [i for i, ties in enumerate(groups) if any(part.start <= t.value_start and t.value_end <= part.end for t in ties)]
        for i in holds:
            attached[i].append(Attached(role=part.role, start=part.start, end=part.end, rule="holds_value"))
        if holds:
            continue
        sentence = next(((a, b) for a, b in sentences if a <= part.start < b), None)
        if sentence is None:
            continue
        inside = [i for i, (a, _) in enumerate(spans) if sentence[0] <= a < sentence[1]]
        if not inside:
            continue
        if not text[sentence[0] : part.start].strip():
            for i in inside:
                attached[i].append(Attached(role=part.role, start=part.start, end=part.end, rule="opens_sentence"))
            continue
        before = [i for i in inside if spans[i][1] <= part.start]
        after = [i for i in inside if spans[i][0] >= part.end]
        nearest = max(before, key=lambda i: spans[i][1]) if before else min(after, key=lambda i: spans[i][0]) if after else None
        if nearest is not None:
            attached[nearest].append(Attached(role=part.role, start=part.start, end=part.end, rule="nearest_in_sentence"))
    return attached


def link(text: str, parts: Sequence[RulePart]) -> Linking:
    """The chunks of `text`, made from `parts` as `ruleparts.find` gave them
    for the same text, and the values nothing was joined to. The parts are
    read and never changed."""
    values = [p for p in parts if p.role == "value"]
    effects = [p for p in parts if p.role == "effect"]
    terms = [p for p in parts if p.role == "term"]
    marks = _marks(text)
    names, runs = _records(text, values, marks)
    ties: list[Tie] = []
    loose: list[tuple[int, int]] = []
    for value in values:
        tie = _tie(text, value, effects, terms, marks, names)
        if tie is None:
            loose.append((value.start, value.end))
        else:
            ties.append(tie)
    groups: list[list[Tie]] = []
    spans: list[tuple[int, int]] = []
    of_run: dict[int, int] = {}  # a run of a line of fields -> the group its ties are gathered in
    for tie in sorted(ties, key=_core):
        start, end = _core(tie)
        run = _run_of(runs, tie.value_start)
        if run is not None and run in of_run:
            at = of_run[run]
        elif spans and start < spans[-1][1]:
            at = len(spans) - 1
        else:
            groups.append([])
            spans.append((start, end))
            at = len(spans) - 1
        groups[at].append(tie)
        spans[at] = (min(spans[at][0], start), max(spans[at][1], end))
        if run is not None:
            of_run.setdefault(run, at)
    untied: list[list[tuple[int, int]]] = [[] for _ in groups]
    for span in loose:
        run = _run_of(runs, span[0])
        if run in of_run:
            at = of_run[run]
            untied[at].append(span)
            spans[at] = (min(spans[at][0], span[0]), max(spans[at][1], span[1]))
    attached = _attach(text, parts, groups, spans, marks)
    chunks = sorted(
        (
            RuleChunk(start=span[0], end=span[1], ties=tuple(group), untied=tuple(left), attached=tuple(put))
            for span, group, left, put in zip(spans, groups, untied, attached)
        ),
        key=lambda c: (c.start, c.end),
    )
    return Linking(chunks=tuple(chunks), loose=tuple(loose))
