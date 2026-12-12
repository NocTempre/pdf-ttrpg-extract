"""Tables stage, on synthetic books only (invented words)."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Attachment, BlockOverride, Entry
from ttrpg_extract.tables import label_value, labelled_values, name_of_fields, table_shapes, with_tables

ROWS = [["Roll", "Result"], ["1", "Zorp"], ["2", "Blim"]]
PROSE = "Consult the Zorbil Fumes chart below whenever a character sniffs the vapour of a bubbling flask."


def cal_of(b: BookBuilder) -> Calibration:
    book = b.build()
    return Calibration(book, profile_for(book))


def entry(block_ids, kind="mechanic", term="Frobbing", **kw) -> Entry:
    return Entry(
        entry_id=f"synth:{block_ids[0]}",
        book="synth",
        term=term,
        kind=kind,
        block_ids=tuple(block_ids),
        pages=kw.pop("pages", (1,)),
        quote=kw.pop("quote", ""),
        stop=kw.pop("stop", "heading"),
        **kw,
    )


def test_unclaimed_table_gets_entry():
    b = BookBuilder()
    t = b.table(ROWS)
    out = with_tables(cal_of(b), ())
    assert len(out) == 1
    e = out[0]
    assert e.kind == "table"
    assert e.entry_id == f"synth:{t.id}"
    assert e.block_ids == (t.id,)
    assert e.pages == (1,)
    assert e.stop == "end_of_claim"
    assert e.seams == 0
    assert e.book == "synth"
    assert e.quote == ""


def test_claimed_table_gets_no_second_entry():
    b = BookBuilder()
    h = b.heading("Frobbing")
    t = b.table(ROWS)
    given = entry([h.id, t.id])
    out = with_tables(cal_of(b), [given])
    assert out == (given,)


def test_caption_above_names_and_attaches():
    b = BookBuilder()
    c = b.caption("Table of Zorbil Fumes")
    t = b.table(ROWS)
    e = with_tables(cal_of(b), ())[0]
    assert e.term == "Table of Zorbil Fumes"
    assert e.attachments == (Attachment(block_id=c.id, role="caption"),)
    assert e.quote == "Table of Zorbil Fumes"
    assert e.block_ids == (t.id,)


def test_caption_below_names_and_attaches():
    b = BookBuilder()
    b.table(ROWS)
    c = b.caption("Table of Plimp Odds")
    e = with_tables(cal_of(b), ())[0]
    assert e.term == "Table of Plimp Odds"
    assert e.attachments == (Attachment(block_id=c.id, role="caption"),)


def test_caption_beats_heading():
    b = BookBuilder()
    b.heading("Vapours")
    b.caption("Zorbil Fumes")
    b.table(ROWS)
    assert with_tables(cal_of(b), ())[0].term == "Zorbil Fumes"


def test_caption_between_two_tables_goes_to_the_next():
    b = BookBuilder()
    t1 = b.table(ROWS)
    c = b.caption("Second Chart")
    t2 = b.table(ROWS)
    out = {e.block_ids[0]: e for e in with_tables(cal_of(b), ())}
    assert out[t1.id].term == f"table@{t1.id}"
    assert out[t1.id].attachments == ()
    assert out[t2.id].term == "Second Chart"
    assert out[t2.id].attachments == (Attachment(block_id=c.id, role="caption"),)


def test_heading_fallback_uses_nearest_heading_on_same_page():
    b = BookBuilder()
    b.heading("Far Heading")
    b.text("A plain sentence about nothing in particular that ends here.")
    b.heading("Near Heading")
    b.table(ROWS)
    e = with_tables(cal_of(b), ())[0]
    assert e.term == "Near Heading"
    assert e.attachments == ()


def test_heading_on_earlier_page_is_not_used():
    b = BookBuilder()
    b.heading("Old Page Heading")
    b.page_turn()
    t = b.table(ROWS)
    e = with_tables(cal_of(b), ())[0]
    assert e.term == f"table@{t.id}"
    assert e.quote == ""


def test_structural_fallback_term():
    b = BookBuilder()
    b.text("A plain sentence about nothing in particular that ends here.")
    t = b.table(ROWS)
    e = with_tables(cal_of(b), ())[0]
    assert e.term == f"table@{t.id}"
    assert e.quote == ""
    assert e.title_in_prose_first is False


def test_caption_claimed_by_another_entry_is_not_attached():
    b = BookBuilder()
    c = b.caption("Zorbil Fumes")
    b.table(ROWS)
    other = entry([c.id], term="Other", stop="end_of_claim")
    out = with_tables(cal_of(b), [other])
    new = [e for e in out if e.kind == "table"][0]
    assert new.attachments == ()
    assert new.term.startswith("table@")  # the claimed caption is not a name either


def test_caption_claimed_as_attachment_is_not_stolen():
    b = BookBuilder()
    h = b.heading("Frobbing")
    c = b.caption("Zorbil Fumes")
    b.table(ROWS)
    other = entry([h.id], attachments=(Attachment(block_id=c.id, role="caption"),))
    new = [e for e in with_tables(cal_of(b), [other]) if e.kind == "table"][0]
    assert new.attachments == ()
    assert new.term == "Frobbing"  # heading fallback; the claimed caption is skipped


def test_title_in_prose_first_true():
    b = BookBuilder()
    b.text(PROSE)
    b.caption("Zorbil Fumes")
    b.table(ROWS)
    e = [e for e in with_tables(cal_of(b), ()) if e.kind == "table"][0]
    assert e.term == "Zorbil Fumes"
    assert e.title_in_prose_first is True


def test_title_in_prose_first_false_when_prose_is_after():
    b = BookBuilder()
    b.caption("Zorbil Fumes")
    b.table(ROWS)
    b.text(PROSE)
    e = with_tables(cal_of(b), ())[0]
    assert e.title_in_prose_first is False


def test_title_in_prose_first_false_when_prose_lacks_title():
    b = BookBuilder()
    b.text("A plain sentence about nothing in particular that ends here.")
    b.caption("Zorbil Fumes")
    b.table(ROWS)
    assert with_tables(cal_of(b), ())[0].title_in_prose_first is False


def test_existing_table_entry_annotated_only_in_that_field():
    b = BookBuilder()
    b.text(PROSE)
    h = b.heading("Zorbil Fumes")
    t = b.table(ROWS)
    given = entry(
        [h.id, t.id],
        kind="table",
        term="Zorbil Fumes",
        quote="Zorbil",
        stop="heading",
        seams=2,
    )
    (out,) = with_tables(cal_of(b), [given])
    assert out.title_in_prose_first is True
    assert out.model_copy(update={"title_in_prose_first": False}) == given


def test_existing_table_entry_false_stays_false():
    b = BookBuilder()
    h = b.heading("Zorbil Fumes")
    t = b.table(ROWS)
    b.text(PROSE)
    given = entry([h.id, t.id], kind="table", term="Zorbil Fumes")
    assert with_tables(cal_of(b), [given]) == (given,)


def test_existing_table_entry_with_fallback_term_never_flagged():
    b = BookBuilder()
    t = b.table(ROWS)
    given = entry([t.id], kind="table", term=f"table@{t.id}")
    (out,) = with_tables(cal_of(b), [given])
    assert out.title_in_prose_first is False


def test_non_table_entries_pass_through_unchanged():
    b = BookBuilder()
    h = b.heading("Frobbing")
    p = b.text(PROSE)
    given = entry([h.id, p.id], term="Zorbil Fumes")
    assert with_tables(cal_of(b), [given]) == (given,)


def test_result_is_in_flow_order():
    b = BookBuilder()
    h1 = b.heading("Alpha")
    p1 = b.text("Alpha text sentence that is long enough to wrap onto lines here.")
    t1 = b.table(ROWS)
    h2 = b.heading("Beta")
    p2 = b.text("Beta text sentence that is long enough to wrap onto lines here.")
    b.page_turn()
    t2 = b.table(ROWS)
    late = entry([h2.id, p2.id], term="Beta")
    early = entry([h1.id, p1.id], term="Alpha")
    out = with_tables(cal_of(b), [late, early])
    assert [e.block_ids[0] for e in out] == [h1.id, t1.id, h2.id, t2.id]


def test_table_shapes_rows_cols_entry_and_title():
    b = BookBuilder()
    b.caption("Zorbil Fumes")
    t1 = b.table(ROWS)
    b.text("A plain sentence about nothing in particular that ends here.")
    b.page_turn()
    t2 = b.table([["a", "b", "c", "d"], ["1", "2", "3", "4"]])
    cal = cal_of(b)
    unclaimed = table_shapes(cal)
    assert [(s.block_id, s.page, s.rows, s.cols, s.entry_id) for s in unclaimed] == [
        (t1.id, 1, 3, 2, None),
        (t2.id, 2, 2, 4, None),
    ]
    assert unclaimed[0].title == "Zorbil Fumes"
    assert unclaimed[1].title == ""

    entries = with_tables(cal, ())
    shaped = table_shapes(cal, entries)
    assert [s.entry_id for s in shaped] == [f"synth:{t1.id}", f"synth:{t2.id}"]
    assert shaped[0].title == "Zorbil Fumes"
    assert shaped[1].title == ""  # structural fallback is not a title


def test_table_shapes_title_is_at_most_40_chars():
    b = BookBuilder()
    b.caption("Zorbil " * 20)
    b.table(ROWS)
    (s,) = table_shapes(cal_of(b))
    assert 0 < len(s.title) <= 40
    (e,) = with_tables(cal_of(b), ())
    assert len(e.quote) <= 40


def test_table_shapes_counts_from_text_when_shape_missing():
    b = BookBuilder()
    b.add("a | b | c\n1 | 2 | 3\n4 | 5 | 6\n7 | 8 | 9", "table")
    (s,) = table_shapes(cal_of(b))
    assert (s.rows, s.cols) == (4, 3)


def test_table_shapes_claim_by_non_table_entry():
    b = BookBuilder()
    h = b.heading("Frobbing")
    t = b.table(ROWS)
    given = entry([h.id, t.id])
    (s,) = table_shapes(cal_of(b), [given])
    assert s.entry_id == given.entry_id


def test_furniture_table_is_ignored():
    b = BookBuilder()
    b.add("x | y", "table", furniture=True, table_shape=(1, 2))
    cal = cal_of(b)
    assert with_tables(cal, ()) == ()
    assert table_shapes(cal) == ()


def test_deterministic():
    b = BookBuilder()
    b.text(PROSE)
    b.caption("Zorbil Fumes")
    b.table(ROWS)
    b.page_turn()
    b.table(ROWS)
    r1 = with_tables(cal_of(b), ())
    r2 = with_tables(cal_of(b), ())
    assert r1 == r2
    assert with_tables(cal_of(b), r1) == r1  # idempotent: nothing left unclaimed
    assert table_shapes(cal_of(b), r1) == table_shapes(cal_of(b), r2)


def test_a_heading_borrowed_as_title_is_never_flagged_as_prose_first():
    """The section heading above a table names the section; its own prose
    repeats it, so only a caption-derived title can be 'in prose first'."""
    from synth import BookBuilder, profile_for

    from ttrpg_extract.calibration import Calibration
    from ttrpg_extract.tables import with_tables

    b = BookBuilder()
    b.heading("Vaulting")
    b.text("Vaulting lets a character clear a low wall in one bound, as the rows below show.")
    table = b.table([["Roll", "Result"], ["1", "Stumble"]])
    book = b.build()
    cal = Calibration(book, profile_for(book))

    (entry,) = with_tables(cal, ())
    assert entry.block_ids == (table.id,)
    assert entry.term == "Vaulting"
    assert entry.title_in_prose_first is False


def test_captions_follow_their_parent_link_not_their_position():
    """Docling orders a caption after its float even when it is printed above.
    Two captioned tables in a row then read: table, caption, table, caption.
    Position alone gives the second table the first one's caption."""
    from synth import BookBuilder, profile_for

    from ttrpg_extract.calibration import Calibration
    from ttrpg_extract.tables import with_tables

    b = BookBuilder()
    first = b.table([["Roll", "Result"], ["1", "Slip"]])
    cap_first = b.caption("Slipping Results", parent=first)
    second = b.table([["Span", "Harm"], ["1", "2"]])
    cap_second = b.caption("Falling Harm", parent=second)
    book = b.build()
    cal = Calibration(book, profile_for(book))

    one, two = with_tables(cal, ())
    assert (one.block_ids, one.term) == ((first.id,), "Slipping Results")
    assert (two.block_ids, two.term) == ((second.id,), "Falling Harm")
    assert [a.block_id for a in one.attachments] == [cap_first.id]
    assert [a.block_id for a in two.attachments] == [cap_second.id]


def test_a_caption_linked_to_a_picture_is_never_lent_to_the_table_beside_it():
    from synth import BookBuilder, profile_for

    from ttrpg_extract.calibration import Calibration
    from ttrpg_extract.tables import with_tables

    b = BookBuilder()
    picture = b.add("", "picture", height=60.0)
    b.caption("The Gate Warden", parent=picture)
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    book = b.build()
    cal = Calibration(book, profile_for(book))

    (entry,) = with_tables(cal, ())
    assert entry.term == f"table@{table.id}"
    assert entry.attachments == ()


def test_an_unlinked_caption_on_the_previous_page_does_not_title_a_table():
    b = BookBuilder()
    b.text("Frobbing lets a tinker mend a cracked zorbil lamp in one turn.")
    stray = b.caption("Zorbil Fumes by Season")
    b.page_turn()
    t = b.table(ROWS)
    e = [x for x in with_tables(cal_of(b), ()) if x.block_ids == (t.id,)][0]
    assert e.attachments == () and e.term == f"table@{t.id}"
    assert stray.id not in {a.block_id for a in e.attachments}


# -- a list of labelled values drawn as a grid -------------------------------------------------

LOST, MARK = chr(0xFFFD), chr(0x8D)


def test_label_value_drops_leaders_whether_dots_or_characters_that_are_not_text():
    assert label_value(f"Key Tossel: {LOST * 14}VARN and DUSK") == ("Key Tossel", "VARN and DUSK")
    assert label_value("Murth Pace:........4") == ("Murth Pace", "4")
    assert label_value("Hollin Wend: \u2026 9d6") == ("Hollin Wend", "9d6")
    assert label_value("Ombra Heft: .5 stone") == ("Ombra Heft", ".5 stone")  # one dot is the value's own
    # No colon, no value, no letter in the label, or a label too long to be one.
    assert label_value("Murth ladder climber") is None and label_value(f"Key Tossel:{LOST * 9}") is None
    assert label_value("12: 40") is None
    assert label_value("A roller who is vaulting may not also carry: a dunnel") is None


def test_labelled_values_reads_a_marker_column_and_one_label_and_value_per_row():
    b = BookBuilder()
    listed = b.table([[MARK, f"Key Tossel: {LOST * 12}VARN"], ["\u2666", "Murth Pace:.....4"], ["", ""], [MARK, "Hollin Wend: 9d6"]])
    grid = b.table([["Roll", "Result"], ["1", "Slip: a fall"]])
    single = b.table([[MARK, "Key Tossel: VARN"]])
    unlabelled = b.table([[MARK, "Key Tossel: VARN"], [MARK, "Murth ladder climber"]])
    prose = b.text("Key Tossel: VARN")
    assert labelled_values(listed) == (("Key Tossel", "VARN"), ("Murth Pace", "4"), ("Hollin Wend", "9d6"))
    assert labelled_values(grid) is None  # two filled cells in a row
    assert labelled_values(single) is None  # one row is a sentence, not a list
    assert labelled_values(unlabelled) is None and labelled_values(prose) is None



# -- a name set beside the labelled fields of the thing named -----------------


def test_name_of_fields_reads_a_name_over_cells_that_hold_a_label_and_its_value():
    b = BookBuilder()
    t = b.table([["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Sort: frobbing Lasts: 2 gribbles"]])
    assert name_of_fields(t) == "Glimmer Hop"


def test_name_of_fields_reads_a_label_that_stands_alone_in_its_cell():
    b = BookBuilder()
    t = b.table([["Glimmer Hop", "Reach:", "20 paces"], ["Quorl 3 (Blim)", "Lasts:", "2 gribbles"]])
    assert name_of_fields(t) == "Glimmer Hop"


def test_name_of_fields_leaves_a_short_table_with_no_labelled_cell():
    # Nothing says the first cell is a name and not the head of a column.
    b = BookBuilder()
    assert name_of_fields(b.table([["Zorp Sort", "Yield"], ["Blim", "Snibbet"]])) is None


def test_name_of_fields_reads_three_rows_and_leaves_a_table_of_more():
    b = BookBuilder()
    rows = [["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Lasts: 2 gribbles"], ["Sort: frobbing", "Cost: 4 zorps"]]
    assert name_of_fields(b.table(rows)) == "Glimmer Hop"  # the same line, drawn as three rows
    assert name_of_fields(b.table(rows + [["Mood: grumpy", "Hue: plum"]])) is None


def test_name_of_fields_wants_a_first_cell_of_a_few_words_with_no_digit_and_no_colon():
    b = BookBuilder()
    rest = ["Reach: 20 paces", "Lasts: 2 gribbles"]
    assert name_of_fields(b.table([["Hop 3", "Quorl"], rest])) is None
    assert name_of_fields(b.table([["Hop: far", "Quorl"], rest])) is None
    assert name_of_fields(b.table([["the long way round the snibbet patch at dusk", "Quorl"], rest])) is None
    assert name_of_fields(b.table([["", "Quorl Hop"], rest])) == "Quorl Hop"  # the first cell that holds anything


def test_name_of_fields_reads_tables_only_and_wants_a_second_cell():
    b = BookBuilder()
    assert name_of_fields(b.text("Glimmer Hop | Reach: 20 paces")) is None
    assert name_of_fields(b.table([["Glimmer Hop"]])) is None


def test_name_of_fields_cannot_tell_a_name_from_the_start_of_a_line_of_fields_cut_into_cells():
    # A limit, stated: the layout model cut "Base Worth 40 zorps: one dose" into cells.
    b = BookBuilder()
    assert name_of_fields(b.table([["Base Worth", "40 zorps: one", "dose"]])) == "Base Worth"


NAME_ROWS = [["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Sort: frobbing Lasts: 2 gribbles"]]
HOP_TEXT = "A glimmer hop carries the hero to any wall the hero can see, as the rows below show."


def ruled_cal(b: BookBuilder, *named) -> Calibration:
    book = b.build()
    rulings = tuple(
        BlockOverride(block_id=t.id, action="name_table", reason="read on the page: a name over its fields") for t in named
    )
    return Calibration(book, profile_for(book, overrides=rulings))


def test_a_ruled_name_table_that_no_entry_claims_is_called_by_its_first_cell():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(PROSE)
    named = b.table(NAME_ROWS)
    (plain,) = with_tables(cal_of(b), ())
    assert plain.term == "Wall Hop"  # not ruled: the heading above, which is another thing
    (made,) = with_tables(ruled_cal(b, named), ())
    assert made.block_ids == (named.id,) and made.kind == "table" and made.term == "Glimmer Hop"


def test_a_table_under_a_ruled_name_table_borrows_its_first_cell_and_not_the_heading_further_up():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(PROSE)
    named = b.table(NAME_ROWS)
    text = b.text(HOP_TEXT)
    under = b.table(ROWS)
    claimed = entry([named.id, text.id], term="Glimmer Hop")
    plain = [e for e in with_tables(cal_of(b), (claimed,)) if e.block_ids == (under.id,)]
    assert [e.term for e in plain] == ["Wall Hop"]
    made = [e for e in with_tables(ruled_cal(b, named), (claimed,)) if e.block_ids == (under.id,)]
    assert [e.term for e in made] == ["Glimmer Hop"]


def test_a_heading_between_a_ruled_name_table_and_a_table_is_the_nearer_name():
    b = BookBuilder()
    named = b.table(NAME_ROWS)
    text = b.text(HOP_TEXT)
    b.heading("Moat Vault")
    under = b.table(ROWS)
    claimed = entry([named.id, text.id], term="Glimmer Hop")
    made = [e for e in with_tables(ruled_cal(b, named), (claimed,)) if e.block_ids == (under.id,)]
    assert [e.term for e in made] == ["Moat Vault"]


def test_a_table_does_not_borrow_a_ruled_name_table_of_another_page():
    b = BookBuilder()
    named = b.table(NAME_ROWS)
    text = b.text(HOP_TEXT)
    b.page_turn()
    over = b.table(ROWS)
    claimed = entry([named.id, text.id], term="Glimmer Hop")
    made = [e for e in with_tables(ruled_cal(b, named), (claimed,)) if e.block_ids == (over.id,)]
    assert len(made) == 1 and made[0].term.startswith("table@")


def test_a_ruled_name_table_keeps_its_caption_attached_and_is_called_by_its_first_cell():
    b = BookBuilder()
    named = b.table(NAME_ROWS)
    caption = b.caption("Table 4: Hops of the Wall", named)
    (made,) = with_tables(ruled_cal(b, named), ())
    assert made.term == "Glimmer Hop"
    assert [a.block_id for a in made.attachments] == [caption.id]


MERGED_ROWS = [["Mud Hop Quorl 3 Reach: 9 paces", "Lasts: 2 gribbles"]]


def cut_cal(b: BookBuilder, table, words) -> Calibration:
    book = b.build()
    ruling = BlockOverride(block_id=table.id, action="name_table", name_words=words, reason="read on the page: two words of name, then the level")
    return Calibration(book, profile_for(book, overrides=(ruling,)))


def test_a_ruled_name_cut_from_a_cell_that_holds_more_is_the_first_words_as_printed():
    from ttrpg_extract.tables import ruled_name

    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(PROSE)
    merged = b.table(MERGED_ROWS)
    b.text(HOP_TEXT)
    under = b.table(ROWS)
    assert name_of_fields(merged) is None  # the gate cannot list it: the cell holds a digit and a colon
    assert ruled_name(ruled_cal(b, merged), merged) == "Mud Hop Quorl 3 Reach: 9 paces"  # ruled whole: the cell
    cal = cut_cal(b, merged, 2)
    assert ruled_name(cal, merged) == "Mud Hop"
    by_block = {e.block_ids: e.term for e in with_tables(cal, ())}
    assert by_block[(merged.id,)] == "Mud Hop" and by_block[(under.id,)] == "Mud Hop"


def test_name_words_is_refused_on_a_ruling_that_is_not_a_name_table():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        BlockOverride(block_id="#/texts/1", action="body", name_words=2, reason="a field of the list")
