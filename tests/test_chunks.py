"""A value joined to what it is of, and what stands with the join. Invented words only."""

import re

import pytest

from ttrpg_extract import chunks, ruleparts
from ttrpg_extract.models import RulePart

BOOK = [
    "A hop deals 1d6 points of snib. It lasts 3 murths.",
    "A kick deals 2d6 snib for 2 murths. A +1 bonus to gribble throws against tall murths.",
    "A roller who is vaulting gets +2 to gribble throws. A bite deals 1d4 points of snib.",
]
VOCABULARY = ruleparts.learn(BOOK)


def read(text: str, vocabulary: ruleparts.Vocabulary = ruleparts.EMPTY):
    """Each chunk as its ties (rule, value, target) and what is attached (rule, role, words); then the loose values."""
    linking = chunks.link(text, ruleparts.find(text, vocabulary))
    out = [
        (
            [(t.rule, text[t.value_start : t.value_end], text[t.target_start : t.target_end]) for t in chunk.ties],
            [(a.rule, a.role, text[a.start : a.end]) for a in chunk.attached],
        )
        for chunk in linking.chunks
    ]
    return out, [text[a:b] for a, b in linking.loose]


def ties(text: str, vocabulary: ruleparts.Vocabulary = ruleparts.EMPTY):
    found, loose = read(text, vocabulary)
    return [tie for chunk, _ in found for tie in chunk], loose


def test_a_rule_sentence_is_read_into_chunks_with_what_stands_beside_them():
    text = "When vaulting, a roller gets a +4 bonus on his gribble throws and gives an extra die of snib, but only at a run."
    assert read(text) == (
        [
            (
                [("effect", "+4", "bonus on his gribble throws")],
                [("opens_sentence", "condition", "When vaulting")],
            ),
            (
                [("effect", "an extra die", "snib")],
                [("opens_sentence", "condition", "When vaulting"), ("nearest_in_sentence", "limit", "only at a run")],
            ),
        ],
        [],
    )


def test_a_value_that_opens_with_its_label_is_tied_to_it():
    assert ties("The murth (QV 3) hops away.") == ([("own_label", "QV 3", "QV")], [])


def test_a_term_then_a_link_word_then_the_value():
    text = "The roller wins if his Quorl is 13 or more."
    assert read(text) == (
        [([("linked_term_before", "13 or more", "Quorl")], [("holds_value", "condition", "if his Quorl is 13 or more")])],
        [],
    )


def test_a_term_right_after_the_value_and_a_limit_that_holds_it():
    text = "A roller may keep up to 4 Murths at once."
    assert read(text) == ([([("term_after", "4", "Murths")], [("holds_value", "limit", "up to 4 Murths at once")])], [])


def test_a_registered_term_right_before_the_value():
    assert ties("He needs gribble throws 12 to pass.", VOCABULARY) == ([("term_before", "12", "gribble throws")], [])


def with_term(text: str, words: str):
    """The parts of `text`, with `words` added as a term the book's vocabulary would have given."""
    at = text.index(words)
    return (*ruleparts.find(text), RulePart(role="term", start=at, end=at + len(words)))


@pytest.mark.parametrize("verb", ["rolls", "Roll", "re-rolls", "Marro rolls"])
def test_dice_right_after_a_verb_of_rolling_are_not_tied_to_the_verb(verb):
    text = f"Then {verb} 2d6 and hopes."
    linking = chunks.link(text, with_term(text, verb))
    assert not linking.chunks and [text[a:b] for a, b in linking.loose] == ["2d6"]


@pytest.mark.parametrize("text", ["He learns one of these (roll 1d4): a hop, a kick.", "If he fails, Marro rolls 1d10."])
def test_dice_are_not_tied_to_a_list_label_that_is_the_verb_of_rolling(text):
    linking = chunks.link(text, ruleparts.find(text))
    assert not linking.chunks and len(linking.loose) == 1


def test_dice_after_a_verb_of_rolling_are_still_tied_by_a_later_rule():
    text = "Marro rolls 2d6 on the Tavvy and hopes."
    linking = chunks.link(text, with_term(text, "rolls"))
    assert [(t.rule, text[t.target_start : t.target_end]) for c in linking.chunks for t in c.ties] == [("preposition", "Tavvy")]


def test_a_number_that_is_not_dice_is_still_tied_to_a_term_that_closes_on_roll():
    text = "He needs a gribble roll 12 to pass."
    linking = chunks.link(text, with_term(text, "gribble roll"))
    assert [(t.rule, text[t.value_start : t.value_end], text[t.target_start : t.target_end]) for c in linking.chunks for t in c.ties] == [
        ("term_before", "12", "gribble roll")
    ]


def test_a_preposition_and_a_determiner_between_the_value_and_a_term():
    assert ties("He keeps 10% of the Tavvy for himself.") == ([("preposition", "10%", "Tavvy")], [])


@pytest.mark.parametrize(
    ("text", "loose"),
    [
        ("Anyone within 5' of the Tavvy is singed.", "5'"),
        ("His reach drops to 20' for the Tavvy hop.", "20'"),
        ("He deals 2d6 against Tavvy hoppers.", "2d6"),
        ("He deals 2d6 vs. Tavvy hoppers.", "2d6"),
    ],
)
def test_a_term_that_is_the_reach_of_a_value_is_not_what_the_value_is_of(text, loose):
    assert ties(text) == ([], [loose])


def test_dice_are_still_tied_across_for():
    assert ties("He adds 2d6 for the Tavvy.") == ([("preposition", "2d6", "Tavvy")], [])


def test_a_bracket_after_a_term_opens_with_the_value():
    assert ties("He buys the Skoffs (25gp each) at dawn.") == ([("bracket_after_term", "25gp", "Skoffs")], [])


def test_a_list_item_opens_with_its_label_and_a_bracketed_value_is_tied_to_its_item():
    text = "Slow Hop: reach 240' (x1.2), no second try (x0.5), total 7.5"
    assert read(text) == (
        [
            ([("item_label", "240'", "reach"), ("bracket_after_item", "x1.2", "reach 240'")], []),
            ([("bracket_after_item", "x0.5", "no second try")], []),
            ([("item_label", "7.5", "total")], []),
        ],
        [],
    )


LINE = "Hoard Cost 900gp: Lasting (1/murth) Slow Hop 4th tier knack 300gp; 3 tolls Tall Kick 2nd tier knack 600gp. Seeming Worth 20gp."


def test_every_field_of_a_named_run_in_a_line_of_fields_is_tied_to_the_name():
    found, loose = ties(LINE)
    assert [t for t in found if t[0] == "record_name"] == [
        ("record_name", "1/murth", "Slow Hop"),
        ("record_name", "4th tier", "Slow Hop"),
        ("record_name", "300gp", "Slow Hop"),
        ("record_name", "3", "Tall Kick"),  # before the name, with a word between: a field of the name all the same
        ("record_name", "2nd tier", "Tall Kick"),
        ("record_name", "600gp", "Tall Kick"),
    ]
    assert loose == []
    assert ("own_label", "Cost 900gp", "Cost") in found and ("own_label", "Worth 20gp", "Worth") in found  # the head and the next sentence are no fields


def test_the_fields_of_a_named_run_make_one_chunk():
    linking = chunks.link(LINE, ruleparts.find(LINE))
    runs = [[LINE[t.value_start : t.value_end] for t in c.ties] for c in linking.chunks if any(t.rule == "record_name" for t in c.ties)]
    assert runs == [["1/murth", "4th tier", "300gp"], ["3", "2nd tier", "600gp"]]


def run_chunks(text: str, parts=None):
    """Each chunk as (the values of its ties, its untied values), the head of the line left out."""
    linking = chunks.link(text, ruleparts.find(text) if parts is None else parts)
    return [
        ([text[t.value_start : t.value_end] for t in c.ties], [text[a:b] for a, b in c.untied])
        for c in linking.chunks
        if not any(t.rule == "own_label" for t in c.ties)
    ]


def test_a_run_cut_into_parts_is_still_one_chunk_and_holds_the_values_no_rule_tied():
    text = "Hoard Cost 500gp: Pick of sole toll Leap of the Tavvy 2nd tier knack 40gp, Slow Hop 4th tier knack 90gp, or Tall Kick 1st tier knack 30gp = full 5th tier knack 500gp."
    assert run_chunks(text) == [(["2nd tier", "40gp", "4th tier", "90gp", "1st tier", "30gp"], ["5th tier", "500gp"])]
    linking = chunks.link(text, ruleparts.find(text))
    assert [text[a:b] for a, b in linking.loose] == ["5th tier", "500gp"]  # untied in the chunk, and loose still: no rule tied them


def test_a_value_before_a_name_that_of_governs_is_of_the_run_and_not_of_that_name():
    text = "Hoard Cost 500gp: 12 tolls pick of Leap Far 2nd tier knack 40gp or Slow Hop 4th tier knack 90gp = full 5th tier knack 500gp."
    found, loose = ties(text)
    assert [t[1:] for t in found if t[0] == "record_name"] == [("2nd tier", "Leap Far"), ("40gp", "Leap Far"), ("4th tier", "Slow Hop"), ("90gp", "Slow Hop")]
    assert "12" in loose  # the count is of every pick, and no rule says so: it is not tied to the first of them
    assert run_chunks(text) == [(["2nd tier", "40gp", "4th tier", "90gp"], ["12", "5th tier", "500gp"])]


def test_a_run_with_no_name_is_one_chunk_of_what_the_other_rules_tied():
    text = "Hoard Cost 900gp: Lasting (1/murth) 1st tier knack 300gp; Sole toll 2nd tier knack 600gp."
    terms = [RulePart(role="term", start=m.start(), end=m.end()) for m in re.finditer("knack", text)]
    assert run_chunks(text, (*ruleparts.find(text), *terms)) == [(["1st tier", "300gp"], ["1/murth"]), (["2nd tier", "600gp"], [])]


def test_a_value_of_the_first_run_tied_to_the_head_draws_that_run_into_the_heads_chunk():
    # Not wanted: the tie to the head is a pairwise rule's, and the gathering of a run follows it.
    text = "Hoard Cost 900gp: 3 tolls 1st tier knack; Slow Hop 4th tier knack 300gp."
    head = RulePart(role="term", start=0, end=len("Hoard Cost 900gp"))
    linking = chunks.link(text, (*ruleparts.find(text), head))
    first = linking.chunks[0]
    assert sorted(t.rule for t in first.ties) == ["linked_term_before", "own_label"]
    assert [text[a:b] for a, b in first.untied] == ["1st tier"]
    assert all(a.end <= b.start for a, b in zip(linking.chunks, linking.chunks[1:]))  # and still no two chunks overlap


def test_a_run_no_rule_tied_anything_in_makes_no_chunk():
    text = "Hoard Cost 900gp: Lasting (1/murth) 1st tier knack 300gp; Sole toll 2nd tier knack 600gp."
    assert run_chunks(text) == []


def test_a_run_with_no_name_is_left_to_the_other_rules():
    found, _ = ties("Hoard Cost 900gp: Lasting (1/murth) 1st tier knack 300gp; Sole toll 2nd tier knack 600gp.")
    assert not [t for t in found if t[0] == "record_name"]


def test_a_run_is_cut_into_parts_and_each_part_has_its_own_name():
    text = "Hoard Cost 500gp: Pick of sole toll Leap of the Tavvy 2nd tier knack 40gp, Slow Hop 4th tier knack 90gp, or Tall Kick 1st tier knack 30gp = full 5th tier knack 500gp."
    found, _ = ties(text)
    assert [t[1:] for t in found if t[0] == "record_name"] == [
        ("2nd tier", "Leap of the Tavvy"),
        ("40gp", "Leap of the Tavvy"),
        ("4th tier", "Slow Hop"),
        ("90gp", "Slow Hop"),
        ("1st tier", "Tall Kick"),
        ("30gp", "Tall Kick"),
    ]


def test_a_capitalised_word_joined_to_the_name_by_a_small_word_is_read_as_part_of_it():
    # Not wanted, and not told apart by notation: "Pick" opens the run and is no part of the name.
    found, _ = ties("Hoard Cost 500gp: Pick of Tall Kick 1st tier knack 30gp; Lasting (1/murth) Slow Hop 4th tier knack 90gp.")
    assert ("record_name", "30gp", "Pick of Tall Kick") in found


@pytest.mark.parametrize(
    "text",
    [
        "Marro pays 900gp: Slow Hop 4th tier knack 300gp.",  # the words before the first value are a clause, not a label
        "The Hoard Cost is 900gp. Slow Hop 4th tier knack 300gp.",  # no colon after a labelled value
        "Hoard Cost 900gp: Slow Hop 4th tier knack.",  # a name and one value is a label, not a record
    ],
)
def test_a_sentence_that_is_no_line_of_fields_gets_no_record_tie(text):
    found, _ = ties(text)
    assert not [t for t in found if t[0] == "record_name"]


def test_a_preposition_does_not_reach_over_the_end_of_a_sentence():
    assert ties("He hops farther from 9th on. Murths still hop.") == ([], ["9th"])


def test_an_item_that_goes_on_after_the_value_has_no_label():
    assert ties("He left at dawn (Marro pays 12gp in tolls) and came back.") == ([], ["12gp"])


def test_a_bracket_that_opens_a_sum_is_a_working_and_not_a_value_of_the_words_before_it():
    assert ties("His Quorl tally is (4 + 2 + 1) 7 in all.") == ([], ["4", "2", "1", "7"])


def test_a_bracket_with_its_result_after_it_is_a_working_too():
    assert ties("His Quorl lead is (73 - 48) 25 Murths.") == ([("term_after", "25", "Murths")], ["73 - 48"])


def test_a_label_is_not_read_from_the_opening_of_a_sentence():
    assert ties("Marro rolls 18 and wins.") == ([], ["18"])


def test_a_value_beside_nothing_is_loose_and_never_tied_to_the_nearest_thing():
    assert ties('The Tavvy wall is thick, about 6" in all, and he rolls a 3.') == ([], ['6"', "3"])


def test_every_value_is_tied_once_or_loose_and_the_parts_are_not_changed():
    text = "When vaulting, a roller gets a +4 bonus on his gribble throws (QV 3), up to 4 Murths, reach 30' or so."
    parts = ruleparts.find(text, VOCABULARY)
    linking = chunks.link(text, parts)
    values = sorted((p.start, p.end) for p in parts if p.role == "value")
    tied = [(t.value_start, t.value_end) for chunk in linking.chunks for t in chunk.ties]
    assert sorted(tied + list(linking.loose)) == values
    assert parts == ruleparts.find(text, VOCABULARY)
    for chunk in linking.chunks:
        assert all(chunk.start <= min(t.value_start, t.target_start) and max(t.value_end, t.target_end) <= chunk.end for t in chunk.ties)


@pytest.mark.parametrize("text", ["", "No numbers here.", "(", "3", " (4)"])
def test_texts_with_nothing_to_tie_or_with_a_value_at_an_edge(text):
    linking = chunks.link(text, ruleparts.find(text))
    assert all(t.rule in chunks.RULES for chunk in linking.chunks for t in chunk.ties)
