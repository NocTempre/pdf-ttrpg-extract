"""Rule parts read from notation, and the vocabulary a book registers from the bottom up. Invented words only."""

from collections import Counter

import pytest

from ttrpg_extract import ruleparts

RULE = (
    "Vaulting: A roller can vault any low wall. Vaults can be made on foot, but cannot be made at a run or faster. "
    "When vaulting, a roller gets a +4 bonus on his gribble throws and gives an extra die of damage on the hop. "
    "(This power is the same as Vaulting skill.)"
)
BOOK = [
    "A hop deals 1d6 points of snib. It lasts 3 murths.",
    "A kick deals 2d6 snib for 2 murths. See the Vaulting skill, the Rolling skill and the Hopping skill.",
    "Vaulting: at fifth rank he vaults two murths. A +1 bonus to gribble throws against tall murths.",
    "A roller who is vaulting gets +2 to gribble throws. A bite deals 1d4 points of snib at 3rd rank or 5th rank.",
    "Large: a large murth.",
    "Large: another.",
]


def found(text: str, role: str | None = None, vocabulary: ruleparts.Vocabulary = ruleparts.EMPTY):
    return [(p.role, text[p.start : p.end], p.detail) for p in ruleparts.find(text, vocabulary) if role in (None, p.role)]


def printed(text: str, role: str, vocabulary: ruleparts.Vocabulary = ruleparts.EMPTY) -> list[str]:
    return [words for _, words, _ in found(text, role, vocabulary)]


def test_a_rule_sentence_is_read_into_its_parts_in_reading_order():
    assert found(RULE) == [
        ("term", "Vaulting", (("kind", "label"),)),
        ("limit", "cannot be made at a run or faster", (("opener", "cannot"), ("clause", "be made at a run or faster"))),
        ("condition", "When vaulting", (("opener", "When"), ("clause", "vaulting"))),
        ("effect", "+4 bonus on his gribble throws", (("value", "+4"), ("kind", "bonus"), ("on", "his gribble throws"))),
        ("value", "+4", (("sign", "+"), ("amount", "4"))),
        ("effect", "an extra die of damage", (("amount", "an extra die"), ("of", "damage"))),
        ("value", "an extra die", (("count", "an"), ("unit", "die"))),
        ("aside", "(This power is the same as Vaulting skill.)", ()),
        ("term", "Vaulting", (("kind", "name"),)),
    ]


def test_a_signed_number_and_dice_are_values_and_are_parsed():
    text = "Bites deal 1d4+1 and d20 and 5d6 × 10; a −2 penalty, a +10% gain, and a bite (1d3-1)."
    assert found(text, "value") == [
        ("value", "1d4+1", (("count", "1"), ("sides", "4"), ("plus", "1"))),
        ("value", "d20", (("count", "1"), ("sides", "20"))),
        ("value", "5d6 × 10", (("count", "5"), ("sides", "6"), ("times", "10"))),
        ("value", "−2", (("sign", "-"), ("amount", "2"))),
        ("value", "+10%", (("sign", "+"), ("amount", "10"), ("unit", "%"))),
        ("value", "1d3-1", (("count", "1"), ("sides", "3"), ("minus", "1"))),
    ]


def test_a_value_is_typed_only_where_the_notation_is_the_type():
    text = (
        "Rollers of 1st - 3rd rank arrive on a 3-4 with a throw of 17+ and a 10-span rope costing 2,000-4,000 brindle. "
        "The 150 st load and the 21st roller wait 1 1/2 spans, x2 or half, once per murth, 30' per murth, 5 or more."
    )
    assert found(text, "value") == [
        ("value", "1st", (("ordinal", "1"),)),
        # A range of ordinals is two ordinals; the second is not a negative number.
        ("value", "3rd rank", (("ordinal", "3"), ("unit", "rank"))),
        ("value", "3-4", (("from", "3"), ("to", "4"))),
        ("value", "17+", (("target", "17"),)),
        ("value", "10-span", (("amount", "10"), ("unit", "span"))),
        ("value", "2,000-4,000", (("from", "2,000"), ("to", "4,000"))),
        # "150 st" is not an ordinal: the ending does not agree with the number. Its unit is not registered here.
        ("value", "150", (("amount", "150"),)),
        ("value", "21st roller", (("ordinal", "21"), ("unit", "roller"))),
        ("value", "1 1/2", (("amount", "1 1/2"),)),
        ("value", "x2", (("times", "2"),)),
        ("value", "half", (("times", "half"),)),
        ("value", "once per murth", (("times", "once"), ("per", "murth"))),
        ("value", "30' per murth", (("amount", "30"), ("unit", "'"), ("per", "murth"))),
        ("value", "5 or more", (("amount", "5"), ("bound", "or more"))),
    ]
    # A hyphen in a word is no sign, and a number inside a word is no value.
    assert found("A well-known murth of the AX1 kind.", "value") == []
    # A label in capitals, or a capitalised word inside a sentence, printed before a number, is its label.
    assert found("It has AC 3 and Mur 12. Then 4 came.", "value") == [
        ("value", "AC 3", (("label", "AC"), ("amount", "3"))),
        ("value", "Mur 12", (("label", "Mur"), ("amount", "12"))),
        ("value", "4", (("amount", "4"),)),
    ]
    # The word between a number and "per" is its unit by the shape alone.
    assert printed("He heals 2 snibs every 3 murths and 1 snib per rank.", "value") == ["2 snibs every 3 murths", "1 snib per rank"]


def test_an_effect_needs_a_word_that_names_it_or_a_case_it_applies_to():
    text = "Gains +1 at first rank, a +2 AC bonus against hops to the rear and far side, and −1 to snibbet rolls and morale."
    assert found(text, "effect") == [
        # The case stops at a conjunction.
        ("effect", "+2 AC bonus against hops to the rear", (("value", "+2"), ("of", "AC"), ("kind", "bonus"), ("against", "hops to the rear"))),
        ("effect", "−1 to snibbet rolls", (("value", "−1"), ("to", "snibbet rolls"))),
    ]
    # "+1 at first rank" is a value with no effect: "at" names a circumstance, not a case.
    assert printed(text, "value") == ["+1", "+2", "−1"]
    assert found("He takes a -2 penalty.", "effect") == [("effect", "-2 penalty", (("value", "-2"), ("kind", "penalty")))]


def test_an_effect_is_read_from_a_target_a_quantity_and_a_label():
    text = "He needs a gribble throw of 14+ on 1d20. A hop deals 1d6 points of snib damage and 3 spans of drift. Cost: 25bz."
    assert found(text, "effect") == [
        # The case is read backwards from "of" to the first function word; the dice are not a case.
        ("effect", "gribble throw of 14+ on 1d20", (("case", "gribble throw"), ("target", "14+"), ("dice", "1d20"))),
        ("effect", "1d6 points of snib damage", (("value", "1d6"), ("of", "snib damage"))),
        ("effect", "3 spans of drift", (("value", "3"), ("of", "drift"))),
        ("effect", "Cost: 25bz", (("label", "Cost"), ("value", "25bz"))),
    ]
    # What a quantity is of is not a pronoun, a determiner, or a number.
    assert found("Within 3 murths of him, 2 of the 5 fall, and 4 rollers of 1st rank.", "effect") == []


def test_the_case_of_an_effect_goes_on_through_a_list_and_through_a_name():
    text = "Gains a -1 penalty to gribble throws, snibbet rolls, and morale checks. Then more."
    assert found(text, "effect") == [
        (
            "effect",
            "-1 penalty to gribble throws, snibbet rolls, and morale checks",
            (("value", "-1"), ("kind", "penalty"), ("to", "gribble throws"), ("also", "snibbet rolls"), ("also", "morale checks")),
        )
    ]
    # Two cases joined by "and" alone are not a list: the words after may open the next clause.
    assert printed("A +1 bonus to gribble throws and deals 2d6.", "effect") == ["+1 bonus to gribble throws"]
    # A comma before a new clause is not a list either.
    assert printed("A +1 bonus to gribble throws, and gains a +2 bonus to snib.", "effect") == ["+1 bonus to gribble throws", "+2 bonus to snib"]
    # The word cap does not cut a name in two, and a case does not end in a function word.
    assert printed("A +2 bonus on rolls made on the Great Murth Wall table.", "effect") == ["+2 bonus on rolls made on the Great Murth Wall"]
    assert printed("A -4 penalty to gribble throws made with the, as noted.", "effect") == ["-4 penalty to gribble throws made"]


def test_a_clause_ends_at_punctuation_or_at_twelve_words():
    assert found("If the roller is afoot, he may hop.", "condition") == [
        ("condition", "If the roller is afoot", (("opener", "If"), ("clause", "the roller is afoot")))
    ]
    long = "Unless " + " ".join(f"w{i}" for i in range(20)) + "."
    (part,) = found(long, "condition")
    assert len(part[1].split()) == ruleparts.CLAUSE_MAX_WORDS
    # An opener inside the clause before it does not open another; a bare opener opens nothing.
    assert len(found("When afoot if rested, he hops. When.", "condition")) == 1
    assert printed("A roller may not hop twice, and only when rested.", "limit") == ["may not hop twice", "only when rested"]


def test_a_clause_is_not_cut_inside_a_number_or_an_abbreviation():
    # The comma of thousands, the point of a decimal, the point of "v.", and the comma after a hyphen.
    assert printed("A wall worth at least 15,000bz. The next.", "limit") == ["at least 15,000bz"]
    assert printed("If it rolls 0.5 v. Murth, he hops.", "condition") == ["If it rolls 0.5 v. Murth"]
    assert printed("If a 1-, 2-, or 3-murth wall falls, he hops.", "condition") == ["If a 1-, 2-, or 3-murth wall falls"]
    # "as if" compares and sets no condition; a failure is a condition with no clause of its own.
    text = "It acts as if rested until it rests. On a failure, he falls; he does not hop, up to 3 spans, to a maximum of 9."
    assert printed(text, "condition") == ["until it rests", "On a failure"]
    assert printed(text, "limit") == ["does not hop", "up to 3 spans", "maximum of 9"]
    # "maximum" before a noun describes the noun and limits nothing.
    assert printed("His maximum snib is high.", "limit") == []


def test_an_aside_is_at_least_three_words_in_parentheses():
    text = "A bite (1d4+1) at rank (5th rank) hurts (this stacks with Vaulting)."
    assert printed(text, "aside") == ["(this stacks with Vaulting)"]


def test_a_name_is_read_from_capitals_inside_a_sentence_and_from_a_label():
    text = "Hopping: A roller with HD 5 or the Great Murth of Vaul may hop. He saves v. Murth. See Hopping (p. 28), Tome page 9, or Chapter 6."
    assert found(text, "term") == [
        ("term", "Hopping", (("kind", "label"),)),
        ("term", "HD", (("kind", "abbreviation"),)),
        ("term", "Great Murth of Vaul", (("kind", "name"),)),
        # The point of "v." does not open a sentence, so the capital after it is a name's.
        ("term", "Murth", (("kind", "name"),)),
        ("term", "Hopping", (("kind", "name"),)),
    ]
    # One capitalised word that opens a sentence says nothing; nor does a function word, or a Roman numeral.
    assert found("Rollers hop. The roller hops in Part II. He hops.", "term") == [("term", "Part II", (("kind", "name"),))]
    assert found(text, "reference") == [
        ("reference", "p. 28", (("page", "28"),)),
        ("reference", "Tome page 9", (("book", "Tome"), ("page", "9"))),
        ("reference", "Chapter 6", (("chapter", "6"),)),
    ]
    # A number inside a reference is not a value.
    assert found(text, "value") == [("value", "HD 5", (("label", "HD"), ("amount", "5")))]


def test_the_vocabulary_is_registered_from_the_book_and_counted():
    vocabulary = ruleparts.learn(BOOK, names=["Tall Murths", "Notes"])
    # A word is a unit once it follows numbers twice; "rank" follows two ordinals.
    assert vocabulary.units == {"murth", "point", "rank"}
    # A case is registered by the effects that name it; its head registers when the case goes on.
    assert vocabulary.case_counts == Counter({"gribble throws": 2, "snib": 2})
    assert vocabulary.cases == {"gribble throw", "snib"}
    # A word is a kind of name once it follows three different names.
    assert vocabulary.classes == {"skill"}
    # A name is matched elsewhere when the book prints it as a name inside a sentence, or when the layout gives it
    # and it is more than one word. "Large" is only ever a label, and "Notes" one common word: neither is matched.
    assert vocabulary.names == {"vaulting", "tall murths"}
    assert vocabulary.keywords() == Counter({"vaulting": 2, "tall murths": 1, "gribble throw": 2, "snib": 2})


def test_reading_with_a_vocabulary_joins_units_makes_effects_and_marks_every_printing():
    vocabulary = ruleparts.learn(BOOK, names=["Tall Murths"])
    # A registered unit joins its number, also a number or an ordinal written as a word.
    assert printed(BOOK[2], "value", vocabulary) == ["fifth rank", "two murths", "+1"]
    assert printed(BOOK[2], "value") == ["+1"]
    # A registered case printed after a value makes an effect; it is not taken for the value's unit.
    assert found(BOOK[1], "effect", vocabulary) == [("effect", "2d6 snib", (("value", "2d6"), ("of", "snib")))]
    assert found(BOOK[1], "effect") == []
    # Every other printing of a registered word is a term, in its plural and, for a one-word name, its other forms.
    assert found(BOOK[2], "term", vocabulary) == [
        ("term", "Vaulting", (("kind", "label"),)),
        ("term", "vaults", (("kind", "registered name"), ("keyword", "vaulting"))),
        ("term", "gribble throws", (("kind", "registered case"), ("keyword", "gribble throw"))),
        ("term", "tall murths", (("kind", "registered name"), ("keyword", "tall murths"))),
    ]
    # A kind of name joins the name before it; a label that is never a name inside a sentence is not matched.
    assert printed(BOOK[1], "term", vocabulary) == ["snib", "Vaulting skill", "Rolling skill", "Hopping skill"]
    assert printed(BOOK[4], "term", vocabulary) == ["Large"]


def test_the_library_registers_the_cases_values_apply_to():
    assert ruleparts.keyword("his Gribble throws.") == "gribble throws"
    assert ruleparts.keyword("the") is None and ruleparts.keyword("one two three four five") is None
    texts = [RULE, "A +1 bonus to gribble throws and a -2 penalty to the snibbet roll.", "No values here."]
    assert ruleparts.library(texts) == Counter({"gribble throws": 2, "damage": 1, "snibbet roll": 1})
    # A value with no case registers nothing.
    assert ruleparts.library(["Gains +1 at first rank and deals 2d6."]) == Counter()
    # A keyword with no word of four letters is not matched elsewhere: it would mark everything.
    short = ruleparts.learn(["A +1 bonus to ab. A +2 bonus to ab. An ab here."])
    assert short.cases == {"ab"} and printed("An ab here.", "term", short) == []


def _one_pattern(vocabulary, text):
    """What `known` must return: the reading of one alternation of every keyword, the longest first."""
    import re

    found, ordered = [], []
    for key in sorted(vocabulary.cases | vocabulary.names | vocabulary.located, key=lambda k: (-len(k), k)):
        pattern = ruleparts._key_pattern(key, stem=key in vocabulary.names or key in vocabulary.located)
        if pattern:
            found.append(f"(?P<k{len(found)}>{pattern})")
            ordered.append(key)
    whole = re.compile("(?:" + "|".join(found) + ")", re.IGNORECASE)
    return [(m.start(), m.end(), ordered[int(m.lastgroup[1:])]) for m in whole.finditer(text)]


@pytest.mark.parametrize(
    "text",
    [
        "A gribble throw beats a gribble, and GRIBBLE  THROWS beat throwing murths.",
        "Kelp-ward, kelp wards and re-kelp ward; a murth's murths (murthing) murthed.",
        "Élan Vaults need élan vault training; an ſnarling quorl ſnarls.",
        "Kelp ward again, sub-gribble throw, gribble-throws, gribblethrow, _murth.",
        "",
    ],
)
def test_keywords_matched_by_first_letter_read_as_one_pattern_of_them_all_would(text):
    located = ["gribble throw", "gribble", "throwing murth", "murth", "kelp ward", "élan vault", "snarl", "quorl"]
    vocabulary = ruleparts.Vocabulary(located=located)
    assert [m[:3] for m in vocabulary.known(text)] == _one_pattern(vocabulary, text)


def test_of_two_keywords_that_start_together_the_longer_is_read_and_none_starts_inside_it():
    vocabulary = ruleparts.Vocabulary(located=["gribble throw", "gribble", "throw line"])
    text = "A gribble throw line and a gribble."
    assert [(text[a:e], key) for a, e, key, _ in vocabulary.known(text)] == [("gribble throw", "gribble throw"), ("gribble", "gribble")]
