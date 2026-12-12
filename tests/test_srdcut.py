"""What an SRD leaves out: by a label, by a table's header row, and by a reading taken against its ask."""

from __future__ import annotations

import json

from synth import BookBuilder, profile_for

from ttrpg_extract import srd, srdcut, textnorm
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import SrdAsk, SrdReading

RULE = "A roller who vaults a gribble wall lands on the far side."
RULE_TWO = "A walker may tumble past one snibbet in each round."
LORE = "In the salt marsh of Quorl the folk have vaulted walls since the reign of the first Zorbil, and they sing of it every spring."
EXAMPLE = "EXAMPLE: Zorbil vaults a gribble wall of two paces and lands, then tumbles on at once past the snibbet that waits there."
MORE = "Had Zorbil rolled a 3 on the die, he would have landed in the ditch and waited a round for the others to come up."


def cal_for(b: BookBuilder) -> Calibration:
    book = b.build()
    return Calibration(book, profile_for(book))


def answers(*objs: dict) -> list[str]:
    return [json.dumps(o) for o in objs]


def test_sentences_cover_the_text_and_do_not_break_after_a_short_form_or_an_initial():
    text = "Roll 2d6 (e.g. Zorp, Quorl) and see p. 12. A roller lands! Does Q. Zorbil wait? He does. Then 3 rounds pass."
    spans = textnorm.sentences(text)
    parts = [text[a:b] for a, b in spans]
    assert "".join(parts) == text
    assert [p.strip() for p in parts] == [
        "Roll 2d6 (e.g. Zorp, Quorl) and see p. 12.",
        "A roller lands!",
        "Does Q. Zorbil wait?",
        "He does.",
        "Then 3 rounds pass.",
    ]
    assert textnorm.sentences("") == () and textnorm.sentences("no end here") == ((0, 11),)


def test_an_example_label_is_the_word_before_a_colon_and_not_the_word_in_a_sentence():
    yes = ["EXAMPLE: Zorbil", "EXAMPLE #2: Zorbil", "EXAMPLE 3: x", "EXAMPLE: #2: x", "GAME EXAMPLE: x", "EXAMPLE (cont.): x", "EXAMPLES:", "Example: x", "Example #4: x", "  EXAMPLE: x"]
    no = ["For example, a roller may wait.", "Examples of walls include gribble walls.", "EXAMPE: misspelt, so a reader calls it", "An example: this one", "EXAMPLE of play follows"]
    assert all(srdcut.example_label(t) for t in yes)
    assert not any(srdcut.example_label(t) for t in no)


def test_a_table_of_templates_is_known_by_its_header_row():
    assert srdcut.template_table("3d6 Roll | Template | Proficiencies\n3 | Gribbler | Vaulting")
    assert srdcut.template_table("Template: | Marsh Vaulter\nProficiencies: | Vaulting")
    assert srdcut.template_table("Vaulter Templates | Vaulter Templates | Vaulter Templates\n3 | Gribbler | Vaulting")
    assert not srdcut.template_table("Level | Vault | Tumble\n1 | 13+ | 14+")
    assert not srdcut.template_table("Roll | Result\n1 | Use the template rules")  # the word in a later row is no header


def book():
    b = BookBuilder()
    head = b.heading("Wall Hop")
    rule = b.text(f"{RULE} {LORE} {RULE_TWO}")
    example = b.text(EXAMPLE)
    more = b.text(MORE)
    kept = b.table([["Level", "Vault"], ["1", "13+"]])
    templates_head = b.heading("Vaulter Templates")
    templates = b.table([["3d6 Roll", "Template", "Proficiencies"], ["3", "Gribbler", "Vaulting"]])
    tail = b.heading("Moat Vault")
    last = b.text(RULE_TWO)
    return b, {"head": head, "rule": rule, "example": example, "more": more, "kept": kept, "templates_head": templates_head, "templates": templates, "tail": tail, "last": last}


def test_labels_and_header_rows_leave_out_without_a_reading_and_the_heading_over_nothing_goes_too():
    b, at = book()
    cal = cal_for(b)
    assert srdcut.by_label(cal) == {at["example"].id: srdcut.EXAMPLE_LABEL, at["templates"].id: srdcut.TEMPLATE_TABLE}
    made = srdcut.cut(cal)
    comp = srd.compose(cal, cut=made.cut)
    assert comp.left_out == {
        at["example"].id: srdcut.EXAMPLE_LABEL,
        at["templates"].id: srdcut.TEMPLATE_TABLE,
        at["templates_head"].id: srd.HEADS_NOTHING,
    }
    assert len(comp.nodes) + len(comp.left_out) == comp.flow
    printed = {n.block_id for n in comp.nodes}
    assert {at[k].id for k in ("head", "rule", "more", "kept", "tail", "last")} == printed  # the continuation needs a reader
    assert comp.read == 0 and comp.cut == {}
    # With no cut the same book leaves none of them out.
    assert srd.compose(cal).left_out == {} and srd.compose(cal).read is None


def test_an_ask_numbers_sentences_and_a_reading_cuts_whole_sentences_and_whole_blocks():
    b, at = book()
    cal = cal_for(b)
    text, asked = srdcut.ask(cal, pages=[1])
    assert asked.blocks[at["rule"].id] == 3 and asked.blocks[at["kept"].id] == 1 and asked.held_back == 0
    assert f"## {at['rule'].id} | p1 | body" in text and "[2] In the salt marsh" in text
    assert f"## {at['example'].id} | p1 | body | already left out: {srdcut.EXAMPLE_LABEL}" in text
    reading = srdcut.take(
        asked,
        answers(
            {"id": at["rule"].id, "class": "lore", "sentences": [2]},
            {"id": at["more"].id, "class": "example"},
        ),
        "a test reader",
    )
    assert reading.sentences == {at["rule"].id: {2: "lore"}} and reading.blocks == {at["more"].id: "example"} and reading.dropped == {}
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    node = {n.block_id: n for n in comp.nodes}[at["rule"].id]
    assert node.text == f"{RULE} {RULE_TWO}"  # the two rule sentences, not a word changed
    assert comp.cut == {at["rule"].id: {srdcut.READ_AS["lore"]: len(LORE) + 1}}
    assert len(node.text) + len(LORE) + 1 == len(f"{RULE} {LORE} {RULE_TWO}")  # printed and cut are the block's line
    assert comp.left_out[at["more"].id] == srdcut.READ_AS["example"]
    assert comp.read == len(asked.blocks) and (made.by_label, made.by_reading, made.sentence_blocks, made.stale) == (2, 1, 1, 0)
    assert {block for block, _ in comp.gone} == {at["rule"].id, at["example"].id, at["more"].id}  # the template table is too short to look for


def test_a_block_with_every_sentence_cut_is_left_out_and_a_label_keeps_its_reason():
    b, at = book()
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, pages=[1])
    reading = srdcut.take(
        asked,
        answers({"id": at["rule"].id, "class": "lore", "sentences": [1, 2, 3]}, {"id": at["example"].id, "class": "lore"}),
        "a test reader",
    )
    assert reading.blocks == {at["rule"].id: "lore", at["example"].id: "lore"} and reading.sentences == {}  # all its sentences is the whole block
    comp = srd.compose(cal, cut=srdcut.cut(cal, [reading]).cut)
    assert comp.left_out[at["rule"].id] == srdcut.READ_AS["lore"]
    assert comp.left_out[at["example"].id] == srdcut.EXAMPLE_LABEL  # the first reason stands
    assert comp.left_out[at["head"].id] != srd.HEADS_NOTHING if at["head"].id in comp.left_out else True


def test_an_answer_the_ask_did_not_offer_is_dropped_and_counted_never_repaired():
    b, at = book()
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, blocks=[at["rule"].id, at["more"].id])
    assert set(asked.blocks) == {at["rule"].id, at["more"].id}
    lines = answers(
        {"id": at["last"].id, "class": "lore"},  # a real block, but not one the ask showed
        {"id": "#/texts/9999", "class": "lore"},
        {"id": at["rule"].id, "class": "rule"},
        {"id": at["rule"].id, "class": "pass"},
        {"id": at["rule"].id, "class": "lore", "sentences": [4]},
        {"id": at["rule"].id, "class": "lore", "sentences": [0, 1]},
        {"id": at["rule"].id, "class": "lore", "sentences": "2"},
        {"id": at["more"].id, "class": "example"},
        {"id": at["more"].id, "class": "lore"},
        {"id": at["more"].id, "class": "example", "sentences": [1]},
    ) + ["not json at all", "", "[1, 2]"]
    reading = srdcut.take(asked, lines, "a test reader")
    assert reading.blocks == {at["more"].id: "example"} and reading.sentences == {}
    assert reading.dropped == {
        "a block the ask did not show": 2,
        "a class the ask did not offer": 2,
        "a sentence number the block does not have": 3,
        "a block answered twice with different classes": 1,
        "not an answer": 2,
    }
    shown = srdcut.render_take(reading)
    assert "2 a block the ask did not show" in shown and "Zorbil" not in shown and "gribble" not in shown


def test_an_ask_never_shows_a_block_that_holds_a_purchasers_line():
    from synth import PAGE_H

    from ttrpg_extract.models import BBox

    line = "Sold to a synthetic reader, order no"
    b = BookBuilder()
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    pages = (RULE, RULE_TWO, "The brindle leap carries a roller across a narrow ditch.", "Quorling is the trade of the folk of the salt marsh.")
    for n, sentence in enumerate(pages):
        if n:
            b.page_turn()
        b.text(sentence)
        b.add(f"{line} {n}", "page_footer", furniture=True, bbox=place)
    merged = b.text(f"The last line of the page. {line} 77")
    cal = cal_for(b)
    text, asked = srdcut.ask(cal, pages=[1, 2, 3, 4])
    assert len(asked.blocks) == 4 and merged.id not in asked.blocks and asked.held_back == 1 and "synthetic reader" not in text


def test_sentence_answers_are_not_used_when_the_block_no_longer_has_the_sentences_shown():
    b, at = book()
    cal = cal_for(b)
    reading = SrdReading(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        source="a test reader",
        pages=(1,),
        asked={at["rule"].id: 5, at["kept"].id: 1},  # shown as five sentences; the block's line has three
        sentences={at["rule"].id: {2: "lore"}, at["kept"].id: {1: "content"}},
    )
    made = srdcut.cut(cal, [reading])
    assert made.stale == 2 and made.cut.sentences == {}  # the mismatch, and a table has no sentences
    assert at["rule"].id in {n.block_id for n in srd.compose(cal, cut=made.cut).nodes}


def test_after_labels_shows_each_labelled_example_and_what_follows_up_to_a_heading():
    b = BookBuilder()
    b.text(RULE)
    first = b.text(EXAMPLE)
    cont = b.text(MORE)
    rule = b.text(RULE_TWO)
    far = b.text(RULE)
    b.heading("Moat Vault")
    maybe = b.text("EXAMPE: Zorbil again, misspelt, so the rule does not know it for a label.")
    after = b.text(MORE)
    b.heading("Mud Hop")
    b.text(RULE)
    cal = cal_for(b)
    assert srdcut.after_labels(cal, 2) == (first.id, cont.id, rule.id, maybe.id, after.id)
    assert far.id in srdcut.after_labels(cal, 3)
    text, asked = srdcut.ask(cal, blocks=srdcut.after_labels(cal, 2))
    assert text.count("(blocks of the book between these are not shown)") == 1 and maybe.id in asked.blocks
    assert srdcut.by_label(cal) == {first.id: srdcut.EXAMPLE_LABEL}  # the misspelt one waits for a reader


def test_around_templates_shows_what_stands_beside_a_left_out_table_and_what_names_templates():
    b = BookBuilder()
    far = b.text(RULE)
    b.text(RULE_TWO)
    head = b.heading("Wall Hop")
    opening = b.text("The vaulter of the marsh is made ready with one of these.")
    table = b.table([["3d6 Roll", "Template", "Proficiencies"], ["3", "Gribbler", "Vaulting"]])
    rest = b.table([["4", "Snibbeter", "Tumbling"], ["5", "Zorper", "Vaulting"]])
    notes = b.text("Notes: a Gribbler begins with a pole of two paces.")
    b.heading("Moat Vault")
    b.text(RULE_TWO)
    names = b.text("A vaulter template may be bought again at the fourth level.")
    b.text(RULE)
    cal = cal_for(b)
    shown = srdcut.around_templates(cal, 2)
    assert shown == (head.id, opening.id, table.id, rest.id, notes.id, names.id)
    assert far.id not in shown and srdcut.around_templates(cal, 0) == (table.id, names.id)
    text, asked = srdcut.ask(cal, blocks=shown)
    assert f"## {table.id}" in text and "already left out" in text and set(asked.blocks) == set(shown)
    # the reader says what belongs to the table; the line that only names templates in a rule stays
    reading = srdcut.take(asked, answers({"id": opening.id, "class": "content"}, {"id": rest.id, "class": "content"}, {"id": notes.id, "class": "content"}), "reader")
    comp = srd.compose(cal, cut=srdcut.cut(cal, [reading]).cut)
    printed = {n.block_id for n in comp.nodes}
    assert names.id in printed and not {head.id, opening.id, table.id, rest.id, notes.id} & printed
    assert comp.left_out[head.id] == srd.HEADS_NOTHING


def test_around_templates_shows_the_lines_beside_a_template_given_in_lines():
    b = BookBuilder()
    far = b.text(RULE)
    before = b.text(RULE_TWO)
    label = b.text("Template: Marsh Vaulter")
    one = b.text("Proficiencies: Vaulting, Tumbling")
    two = b.text("Starting Equipment: a pole of two paces")
    after = b.text(RULE)
    cal = cal_for(b)
    assert srdcut.around_templates(cal, 2) == (far.id, before.id, label.id, one.id, two.id)
    assert srdcut.around_templates(cal, 1) == (before.id, label.id, one.id) and after.id not in srdcut.around_templates(cal, 2)
    assert srdcut.by_label(cal) == {}  # no rule leaves the lines out: a reader says


def test_the_written_file_is_searched_for_what_was_left_out_and_for_example_labels():
    b, at = book()
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, pages=[1])
    reading = srdcut.take(asked, answers({"id": at["rule"].id, "class": "lore", "sentences": [2]}), "a test reader")
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    clean = srdcut.check(comp, [f"Wall Hop\n{RULE} {RULE_TWO}", "Moat Vault"])
    assert (clean.looked_for, clean.found, clean.labels) == (2, (), 0)
    dirty = srdcut.check(comp, [f"Wall Hop\n{RULE} In the salt marsh of Quorl the folk have vaulted walls since the reign of the first\nZorbil, and they sing of it every spring.", "EXAMPLE #2: Zorbil vaults.\nFor example, a roller may wait."])
    assert dirty.found == (at["rule"].id,) and dirty.labels == 1
    shown = srdcut.render(made, comp, dirty)
    assert "1 of 2 left-out text(s) found" in shown and at["rule"].id in shown and "Zorbil" not in shown and "marsh" not in shown
    assert f"1 {srdcut.EXAMPLE_LABEL}" in shown and f"1 {srdcut.TEMPLATE_TABLE}" in shown
    report = srd.render_composition(comp)
    assert "cut         sentence(s) taken out of 1 block(s)" in report and "Zorbil" not in report and "DOES NOT ADD UP" not in report


def test_two_readings_of_the_same_blocks_are_compared_sentence_by_sentence():
    asked = SrdAsk(book="synth", extraction="x", pages=(1,), blocks={"#/texts/1": 3, "#/texts/2": 2, "#/texts/3": 1})
    first = srdcut.take(asked, answers({"id": "#/texts/1", "class": "lore", "sentences": [2, 3]}, {"id": "#/texts/2", "class": "note"}), "first")
    second = srdcut.take(asked, answers({"id": "#/texts/1", "class": "lore", "sentences": [3]}, {"id": "#/texts/2", "class": "lore"}, {"id": "#/texts/3", "class": "content"}), "second")
    a = srdcut.agreement(first, second)
    assert (a.blocks, a.sentences, a.both, a.same_class, a.only_first, a.only_second) == (3, 6, 3, 1, 1, 1)


def test_a_display_heading_stays_while_a_line_under_it_still_heads_printed_text():
    b = BookBuilder()
    top = b.heading("Wall Hop")
    gone = b.text(EXAMPLE)
    cal = cal_for(b)
    comp = srd.compose(cal, cut=srdcut.cut(cal).cut)
    assert comp.left_out == {gone.id: srdcut.EXAMPLE_LABEL, top.id: srd.HEADS_NOTHING} and comp.nodes == ()
    b2 = BookBuilder()
    top2 = b2.heading("Wall Hop")
    b2.text(EXAMPLE)
    kept = b2.text(RULE)
    cal2 = cal_for(b2)
    comp2 = srd.compose(cal2, cut=srdcut.cut(cal2).cut)
    assert {n.block_id for n in comp2.nodes} == {top2.id, kept.id}


def test_an_example_label_inside_a_block_begins_a_sentence_so_the_example_can_be_cut_and_the_rest_kept():
    caption = "Vault Throw by Wall Height Table"
    joined = f"{caption} EXAMPLE: Zorbil vaults a wall of two paces. He lands and tumbles on."
    assert [joined[a:b].strip() for a, b in srd.sentences(joined)] == [caption, "EXAMPLE: Zorbil vaults a wall of two paces.", "He lands and tumbles on."]
    assert srd.sentences(EXAMPLE) == textnorm.sentences(EXAMPLE)  # a label at the start changes nothing
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(RULE)
    merged = b.text(joined)
    b.text(EXAMPLE)
    cal = cal_for(b)
    assert srdcut.labels_inside(cal) == (merged.id,)  # the one that opens with the label is left out already
    # Unread, it is printed, and the check of the written file names the label.
    comp = srd.compose(cal, cut=srdcut.cut(cal).cut)
    assert merged.id in {n.block_id for n in comp.nodes}
    assert srdcut.check(comp, [f"Wall Hop\n{RULE}\n{joined}"]).labels == 1
    # A reader takes the example out by sentence, and the caption stays.
    text, asked = srdcut.ask(cal, blocks=srdcut.labels_inside(cal))
    assert asked.blocks == {merged.id: 3} and "[2] EXAMPLE: Zorbil" in text
    reading = srdcut.take(asked, answers({"id": merged.id, "class": "example", "sentences": [2, 3]}), "a test reader")
    comp = srd.compose(cal, cut=srdcut.cut(cal, [reading]).cut)
    assert {n.block_id: n.text for n in comp.nodes}[merged.id] == caption
    assert srdcut.check(comp, [f"Wall Hop\n{RULE}\n{caption}"]).labels == 0


def test_a_taken_reading_says_how_far_into_the_ask_its_answers_reach():
    def reading(shown: int, whole: tuple[int, ...] = (), by_sentence: tuple[int, ...] = ()) -> SrdReading:
        ids = [f"#/texts/{n}" for n in range(1, shown + 1)]
        return SrdReading(
            book="synthetic",
            extraction="x1",
            source="a test reader",
            pages=(1,),
            asked=dict.fromkeys(ids, 2),
            blocks={ids[n - 1]: "lore" for n in whole},
            sentences={ids[n - 1]: {1: "note"} for n in by_sentence},
        )

    early = reading(80, whole=(3,), by_sentence=(10,))
    assert srdcut.reach(early) == (10, 80)
    assert "block 10 of 80 shown; ANSWERS STOP EARLY" in srdcut.render_take(early)
    to_the_end = reading(80, whole=(3,), by_sentence=(70,))
    assert srdcut.reach(to_the_end) == (70, 80) and "STOP EARLY" not in srdcut.render_take(to_the_end)
    short = reading(10, whole=(1,))
    assert srdcut.reach(short) == (1, 10) and "STOP EARLY" not in srdcut.render_take(short)
    nothing = reading(80)
    assert srdcut.reach(nothing) == (0, 80) and "block 0 of 80 shown; ANSWERS STOP EARLY" in srdcut.render_take(nothing)


def test_a_heading_left_with_only_cut_blocks_before_the_next_heading_is_listed_and_shown_to_a_reader():
    b = BookBuilder()
    top = b.heading("Marsh Folk")  # the next block is a heading, so no block stands under this one
    sub = b.heading("Roll Fur Colour")
    gone = b.text(MORE)
    b.heading("Moat Vault")
    b.text(RULE)
    b.heading("Wall Hop")  # a heading over a heading that still heads printed text is not listed
    b.heading("Vaulting")
    b.text(RULE_TWO)
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, pages=[1])
    reading = srdcut.take(asked, answers({"id": gone.id, "class": "content"}), "a test reader")
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    assert comp.left_out == {gone.id: srdcut.READ_AS["content"], sub.id: srd.HEADS_NOTHING}
    bare = srdcut.bare_headings(cal, comp)
    assert bare == (top.id,)
    assert f"bare        1 heading(s) printed with nothing printed before the next heading and a left-out block between ({top.id})" in srdcut.render(made, comp, None, bare)
    assert srdcut.bare_headings(cal, srd.compose(cal, cut=srdcut.cut(cal).cut)) == ()  # nothing cut, nothing listed
    text, shown = srdcut.ask(cal, blocks=srdcut.beside(cal, bare, 2), left_out=comp.left_out)
    assert list(shown.blocks) == [top.id, sub.id, gone.id]
    assert f"## {sub.id} | p1 | heading | already left out: {srd.HEADS_NOTHING}" in text
    assert f"## {gone.id} | p1 | body | already left out: {srdcut.READ_AS['content']}" in text
    second = srdcut.take(shown, answers({"id": top.id, "class": "content"}), "a test reader")
    after = srd.compose(cal, cut=srdcut.cut(cal, [reading, second]).cut)
    assert after.left_out[top.id] == srdcut.READ_AS["content"] and srdcut.bare_headings(cal, after) == ()


def test_a_first_sentence_that_carries_the_entrys_name_is_printed_while_more_of_the_entry_is():
    named = "Glimmer Hop: The marsh folk have hopped so since the first Zorbil."
    b = BookBuilder()
    b.heading("Wall Hop")
    entry = b.text(f"{named} {RULE} {LORE}")
    all_lore = b.text(f"Moat Song: The folk sing it at dusk. {LORE}")
    plain = b.text(f"{LORE} {RULE}")
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, pages=[1])
    reading = srdcut.take(
        asked,
        answers(
            {"id": entry.id, "class": "lore", "sentences": [1, 3]},
            {"id": all_lore.id, "class": "lore", "sentences": [1, 2]},
            {"id": plain.id, "class": "lore", "sentences": [1]},
        ),
        "a test reader",
    )
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    node = {n.block_id: n for n in comp.nodes}
    assert made.names_kept == 1
    assert node[entry.id].text == f"{named} {RULE}"  # the name's sentence stays whole, the lore after the rule goes
    assert comp.left_out[all_lore.id] == srdcut.READ_AS["lore"]  # every sentence named: nothing is left to stand under the name
    assert node[plain.id].text == RULE  # a first sentence with no name is cut as before
    assert "1 first sentence(s) a reading named printed all the same" in srdcut.render(made, comp, None)
    assert srdcut.name_label("Glimmer Hop: The roller lands.") and srdcut.name_label("Hop, Lesser: The roller lands.")
    assert not srdcut.name_label("EXAMPLE: Zorbil vaults a wall.")
    assert not srdcut.name_label("The roller lands. Then: he waits.")
    assert not srdcut.name_label("A roller who has vaulted more than six gribble walls: he rests.")
    assert not srdcut.name_label("The roller lands on the far side.")


def test_a_name_sentence_read_as_content_is_cut_all_the_same():
    b = BookBuilder()
    b.heading("Wall Hop")
    sheet = b.text(f"Marsh Vaulter Template: This ready-made vaulter comes from the salt marsh. {RULE}")
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, pages=[1])
    reading = srdcut.take(asked, answers({"id": sheet.id, "class": "content", "sentences": [1]}), "a test reader")
    made = srdcut.cut(cal, [reading])
    node = {n.block_id: n for n in srd.compose(cal, cut=made.cut).nodes}
    assert made.names_kept == 0 and node[sheet.id].text == RULE


def test_a_header_row_says_which_column_names_each_level_and_a_table_keyed_by_a_title_is_not_one():
    assert srdcut.level_titles("Experience | Title | Level | Vault Dice\n0 | Gribbler | 1 | 1d8") == (1, 4)
    assert srdcut.level_titles("Vaulter Spells | Vaulter Spells | Vaulter Spells | Vaulter Spells\nExperience | Title | Level | Vault Dice\n0 | Gribbler | 1 | 1d8") == (1, 4)
    assert srdcut.level_titles("Title | Rank | Snibbets Earned\nGribbler | 1 | 25") is None  # the title is what each row is about
    assert srdcut.level_titles("Level | Vault | Tumble\n1 | 13+ | 14+") is None
    assert srdcut.level_titles("Experience | Level | Vault\n0 | 1 | 13+\nNo | Title | here") is None  # the word in a later row is no header


def test_a_table_of_levels_is_printed_without_the_column_of_level_names_and_the_rest_of_it_stays():
    b = BookBuilder()
    b.heading("Vaulter")
    levels = b.table([["Experience", "Title", "Level", "Vault Dice"], ["0", "Gribbler", "1", "1d8"], ["2,000", "Snibbeteer", "2", "2d8"]])
    ranks = b.table([["Title", "Rank", "Snibbets Earned"], ["Gribbler", "1", "25"]])
    b.text(RULE)
    cal = cal_for(b)
    made = srdcut.cut(cal)
    assert made.cut.columns == {levels.id: (1, 4)}
    comp = srd.compose(cal, cut=made.cut)
    rows = {n.block_id: n.rows for n in comp.nodes}
    assert rows[levels.id] == (("Experience", "Level", "Vault Dice"), ("0", "1", "1d8"), ("2,000", "2", "2d8"))
    assert rows[ranks.id] == (("Title", "Rank", "Snibbets Earned"), ("Gribbler", "1", "25"))
    assert comp.columns == (levels.id,) and comp.left_out == {}
    assert srd.mend(cal, comp).comp.columns == (levels.id,)
    assert "columns     1 table(s) of levels printed without the column that names each level" in srdcut.render(made, comp, None)
    # With no cut the table is printed whole.
    assert {n.block_id: n.rows for n in srd.compose(cal).nodes}[levels.id][0] == ("Experience", "Title", "Level", "Vault Dice")


def test_an_entry_read_as_the_games_own_invention_is_left_out_whole_with_its_heading_and_counted_by_that_reason():
    b = BookBuilder()
    b.heading("Hops")
    b.text(RULE)
    name = b.heading("Zorbil's Glimmer Hop")
    entry = b.text("The roller vaults any gribble wall of nine paces and lands unseen, once in each day, and no snibbet may tumble past him.")
    b.heading("Moat Vault")
    b.text(RULE_TWO)
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, blocks={name.id, entry.id})
    reading = srdcut.take(asked, answers({"id": name.id, "class": "novel"}, {"id": entry.id, "class": "novel"}, {"id": entry.id, "class": "invented"}), "a test reader")
    assert reading.blocks == {name.id: "novel", entry.id: "novel"} and sum(reading.dropped.values()) == 1
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    assert comp.left_out == {name.id: srdcut.READ_AS["novel"], entry.id: srdcut.READ_AS["novel"]}
    assert f"2 {srdcut.READ_AS['novel']}" in srdcut.render(made, comp, None)


def test_a_left_out_text_whose_twin_is_printed_is_in_the_file_by_right_and_one_written_once_more_is_found():
    shared = "Once in each day the roller may vault a gribble wall of any height and land upon the far side unseen by every snibbet."
    b = BookBuilder()
    b.heading("Marsh Hop")
    kept = b.text(shared)
    name = b.heading("Zorbil's Glimmer Hop")
    twin = b.text(shared)
    b.heading("Moat Vault")
    b.text(RULE_TWO)
    cal = cal_for(b)
    _, asked = srdcut.ask(cal, blocks={name.id, twin.id})
    reading = srdcut.take(asked, answers({"id": name.id, "class": "novel"}, {"id": twin.id, "class": "novel"}), "a test reader")
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    assert kept.id in {n.block_id for n in comp.nodes} and twin.id in comp.left_out
    once = srdcut.check(comp, [f"Marsh Hop\n{shared}\nMoat Vault\n{RULE_TWO}"])
    assert once.found == () and once.by_right == (twin.id,)
    assert "0 of 1 left-out text(s) found in the file's text; 1 more stand in the file only as often as a printed block holds the same words" in srdcut.render(made, comp, once)
    twice = srdcut.check(comp, [f"Marsh Hop\n{shared}\n{shared}\nMoat Vault\n{RULE_TWO}"])
    assert twice.found == (twin.id,) and twice.by_right == ()


def test_a_title_stays_while_a_section_under_a_heading_shorter_than_the_floor_is_printed():
    def small(text: str):
        # the extraction labels it a heading; it is set at body size, under the book's floor
        return b.add(text, "section_header", height=9.0, heading_level=1)

    b = BookBuilder()
    title = b.heading("MARSH ROLLER")
    opening = b.text(LORE)
    songs = small("Songs")
    song = b.text(MORE)
    vaulting = small("Vaulting")
    rule = b.text(RULE)
    other = b.heading("DITCH WALKER")  # an entry with nothing left: its title goes with it
    other_opening = b.text("The ditch walkers of Quorl keep to the low road and sing of nothing at all.")
    habits = small("Habits")
    habit = b.text("They are said to have walked the ditch since the reign of the second Zorbil.")
    last = b.heading("WALL HOP")
    b.text(RULE_TWO)
    cal = cal_for(b)
    assert 9.0 < cal.profile.heading_floor <= 18.0
    assert srd.tall_headings(cal) == {title.id, other.id, last.id}
    _, asked = srdcut.ask(cal, pages=[1])
    gone = (opening, song, other_opening, habit)
    reading = srdcut.take(asked, answers(*({"id": g.id, "class": "lore"} for g in gone)), "a test reader")
    made = srdcut.cut(cal, [reading])
    comp = srd.compose(cal, cut=made.cut)
    printed = {n.block_id for n in comp.nodes}
    # every block the title's own container holds is gone, and a section below it is printed: the title stays
    assert {title.id, vaulting.id, rule.id, last.id} <= printed
    assert {i for i, why in comp.left_out.items() if why == srd.HEADS_NOTHING} == {songs.id, other.id, habits.id}
    # what the layout cannot rank is counted: a tall heading before a tall one, a short one before a short one
    assert srdcut.bare_headings(cal, comp) == ()  # a title over a printed section is not a bare heading
    lost = srdcut.untitled(cal, comp)
    assert lost == ((other.id,), (songs.id,))
    line = srdcut.render(made, comp, None, None, lost)
    assert f"untitled    1 heading(s) as tall as the book's display size left out with nothing printed under them" in line and f"({other.id}); 1 shorter" in line
    assert srdcut.untitled(cal, srd.compose(cal, cut=srdcut.cut(cal).cut)) == ((), ())
