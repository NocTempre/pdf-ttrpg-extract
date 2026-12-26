import pytest
from synth import PAGE_H, BookBuilder, profile_for

from ttrpg_extract.calibration import Calibration, CoherenceError
from ttrpg_extract.models import BBox, BlockOverride, Fingerprint, RowSplit, Span

LONG = "Invented prose that runs for several lines so that the page shows its own column measure to the calibration. " * 2


def cal_for(builder: BookBuilder, **profile_changes) -> Calibration:
    book = builder.build()
    return Calibration(book, profile_for(book, **profile_changes))


def test_kinds_by_label():
    b = BookBuilder()
    head = b.heading("Tumbling")
    body = b.text(LONG)
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    cap = b.caption("Tumbling Results")
    foot = b.footer("Synthetic Rulebook 1")
    cal = cal_for(b)
    assert [cal.kind(x) for x in (head, body, table, cap, foot)] == ["heading", "body", "table", "caption", "furniture"]


def test_display_height_text_is_a_heading_even_when_docling_calls_it_text():
    b = BookBuilder()
    b.text(LONG)
    tall = b.add("Feats of Agility", "text", height=18.0)
    assert cal_for(b).kind(tall) == "heading"


def test_body_size_heading_is_recognized_by_shape():
    b = BookBuilder()
    b.text(LONG)
    short = b.add("Falling Damage", "text", height=11.0)
    # A short line: narrow its box to show it does not fill the measure.
    narrow = short.model_copy(update={"spans": (short.spans[0].model_copy(update={"bbox": short.bbox.model_copy(update={"x1": short.bbox.x0 + 80})}),)})
    b.blocks[-1] = narrow
    assert cal_for(b).kind(narrow) == "section_heading"


@pytest.mark.parametrize(
    "text",
    [
        "The character then moves to the",  # fills the measure: a wrapped line
        "It ends here.",  # ends like a sentence
        "Stone Wizard, Wizard]",  # begins inside a bracket opened earlier
        "and lands on both feet",  # opens lower-case
        "12 / 4",  # holds no real word
    ],
)
def test_lines_that_look_like_headings_but_are_not(text):
    b = BookBuilder()
    b.text(LONG)
    block = b.add(text, "text", height=11.0)
    if text != "The character then moves to the":
        block = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})}),)})
        b.blocks[-1] = block
    assert cal_for(b).kind(block) == "body"


def test_override_wins_over_every_other_rule_and_reaches_flow():
    b = BookBuilder()
    head = b.heading("Not Really A Heading")
    body = b.text(LONG)
    junk = b.text("Margin tab glyphs")
    overrides = (
        BlockOverride(block_id=head.id, action="body", reason="Docling mislabelled a run-in line"),
        BlockOverride(block_id=junk.id, action="skip", reason="margin tab"),
    )
    cal = cal_for(b, overrides=overrides)
    assert cal.kind(head) == "body"
    assert cal.kind(junk) == "skip"
    assert [x.id for x in cal.flow] == [head.id, body.id]
    assert [x.id for x in cal.capturable()] == [head.id, body.id]


def test_learned_furniture_ids_are_furniture():
    b = BookBuilder()
    tab = b.text("Chapter Three")
    cal = cal_for(b, furniture_ids=(tab.id,))
    assert cal.kind(tab) == "furniture"
    assert cal.flow == ()


def test_turns_and_gaps():
    b = BookBuilder()
    a = b.text(LONG)
    c = b.text("Next paragraph in the same column.")
    b.gap(40)
    far = b.text("After a wide gap.")
    b.column_turn()
    col2 = b.text("Top of the second column.")
    b.page_turn()
    pg2 = b.text("Top of the next page.")
    cal = cal_for(b)

    assert cal.turn(a, c) == "none" and cal.gap(a, c) == pytest.approx(4.0)
    assert not cal.is_pitch_break(a, c)
    assert cal.is_pitch_break(c, far)
    assert cal.turn(far, col2) == "column" and cal.gap(far, col2) is None
    assert not cal.is_pitch_break(far, col2)
    assert cal.turn(col2, pg2) == "page"


def test_folio_uses_the_single_offset():
    b = BookBuilder()
    b.text("x")
    assert cal_for(b, folio_offset=2).folio(10) == 8


def test_profile_for_another_book_is_refused():
    book = BookBuilder().build()
    other = profile_for(book).model_copy(update={"fingerprint": Fingerprint(page_count=99, title="Another Book")})
    with pytest.raises(CoherenceError):
        Calibration(book, other)


def test_text_printed_inside_a_picture_is_part_of_the_picture():
    b = BookBuilder()
    body = b.text(LONG)
    art = b.add("", "picture", height=60.0)
    folio = b.add("41", parent_id=art.id)
    banner = b.add("Gribble Lore", "section_header", parent_id=art.id)
    cap = b.caption("A gribble at rest", parent=art)
    note = b.add("Drawn from the Quorl bestiary.", "footnote", parent_id=art.id)
    cal = cal_for(b)
    assert [cal.kind(x) for x in (folio, banner, cap, note)] == ["picture", "picture", "caption", "body"]
    assert [x.id for x in cal.lettering()] == [folio.id, banner.id]
    assert [x.id for x in cal.flow] == [body.id, cap.id, note.id]


def test_an_override_brings_lettering_back_into_the_flow():
    b = BookBuilder()
    art = b.add("", "picture", height=60.0)
    boxed = b.add(LONG, parent_id=art.id)
    cal = cal_for(b, overrides=(BlockOverride(block_id=boxed.id, action="body", reason="a boxed rule read as art"),))
    assert cal.kind(boxed) == "body"
    assert cal.lettering() == ()
    assert [x.id for x in cal.capturable()] == [boxed.id]


def test_text_under_a_table_is_not_lettering():
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    note = b.add("A slip costs one round.", "footnote", parent_id=table.id)
    assert cal_for(b).kind(note) == "body"


def test_a_block_that_fills_its_column_turns_to_the_next_one_level_with_it():
    b = BookBuilder()
    left = b.add(LONG, height=600.0)
    b.column_turn()
    right = b.text(LONG)
    cal = cal_for(b)
    assert left.bbox.top == right.bbox.top
    assert cal.turn(left, right) == "column" and cal.gap(left, right) is None


def test_turns_and_gaps_are_read_from_where_a_block_ends():
    from ttrpg_extract.models import BBox, Span

    b = BookBuilder()
    para = b.text(LONG)
    b.page_turn()
    tail = Span(page=2, bbox=BBox(x0=54.0, top=54.0, x1=294.0, bottom=76.0))
    b.blocks[-1] = para = para.model_copy(update={"spans": para.spans + (tail,)})
    b.y = 80.0
    after = b.text(LONG)
    cal = cal_for(b)
    assert cal.turn(para, after) == "none"
    assert cal.gap(para, after) == pytest.approx(4.0)


@pytest.mark.parametrize("mark", ["docling", "learned", "override"])
def test_a_running_line_never_widens_the_page_measure_however_it_was_marked(mark):
    from ttrpg_extract.models import BBox

    b = BookBuilder()
    b.text(LONG)
    wide = b.add(
        "Running line of invented words set across both columns of the page. " * 2,
        bbox=BBox(x0=54.0, top=750.0, x1=558.0, bottom=774.0),
        furniture=mark == "docling",
    )
    changes = {}
    if mark == "learned":
        changes["furniture_ids"] = (wide.id,)
    if mark == "override":
        changes["overrides"] = (BlockOverride(block_id=wide.id, action="furniture", reason="running line"),)
    assert cal_for(b, **changes)._page_measure == {1: 240.0}


def test_a_profile_naming_a_block_the_book_does_not_hold_is_refused():
    b = BookBuilder()
    b.text(LONG)
    with pytest.raises(CoherenceError):
        cal_for(b, furniture_ids=("#/texts/999",))
    with pytest.raises(CoherenceError):
        cal_for(b, overrides=(BlockOverride(block_id="#/texts/999", action="skip", reason="stale ruling"),))


def test_a_profile_made_from_another_extraction_is_refused():
    b = BookBuilder()
    b.text(LONG)
    book = b.build()
    Calibration(book, profile_for(book, extraction=book.extraction_id))
    with pytest.raises(CoherenceError):
        Calibration(book, profile_for(book, extraction="0" * 16))


def _stamped(b: BookBuilder, pages: int = 3):
    """`pages` pages, each with a body block and a running line at one place."""
    stamp = BBox(x0=5.0, top=PAGE_H - 10.0, x1=99.0, bottom=PAGE_H - 4.0)
    for n in range(pages):
        if n:
            b.page_turn()
        b.text(LONG)
        b.add(f"Synthetic copy {n}", "page_footer", furniture=True, bbox=stamp)
    return stamp


def test_a_block_with_a_span_where_furniture_repeats_is_furniture():
    b = BookBuilder()
    stamp = _stamped(b)
    last = b.text("The last line of the page.")
    # Docling joined the running line of the next page, a page that is one picture, to that last line.
    joined = last.model_copy(
        update={"text": last.text + " Synthetic copy 3", "spans": (last.spans[0], Span(page=last.page + 1, bbox=stamp))}
    )
    b.blocks[-1] = joined
    b.page_turn()
    b.add("", "picture", height=600.0)
    cal = cal_for(b)
    assert cal.kind(joined) == "furniture"
    assert [x.id for x in cal.carried()] == [joined.id]
    assert joined.id not in {x.id for x in cal.flow}


def test_a_body_override_brings_a_carried_block_back():
    b = BookBuilder()
    stamp = _stamped(b)
    last = b.text("The last line of the page.")
    joined = last.model_copy(update={"spans": (last.spans[0], Span(page=last.page + 1, bbox=stamp))})
    b.blocks[-1] = joined
    b.page_turn()
    b.add("", "picture", height=600.0)
    cal = cal_for(b, overrides=(BlockOverride(block_id=joined.id, action="body", reason="the running line was cut by hand"),))
    assert cal.kind(joined) == "body"
    assert cal.carried() == ()


def test_a_place_furniture_holds_on_two_pages_is_not_a_furniture_place():
    b = BookBuilder()
    stamp = _stamped(b, pages=2)
    b.page_turn()
    loose = b.add("A line that happens to sit there.", bbox=stamp)
    cal = cal_for(b)
    assert cal.kind(loose) == "body"
    assert cal.carried() == ()


def test_text_beside_a_furniture_place_is_not_carried():
    b = BookBuilder()
    stamp = _stamped(b)
    b.page_turn()
    wider = b.add("A longer line that starts where the running line does.", bbox=stamp.model_copy(update={"x1": stamp.x1 + 60.0}))
    assert cal_for(b).kind(wider) == "body"


def test_the_place_tolerances_are_the_furniture_learners():
    from ttrpg_extract import calibration, profile

    assert (calibration.PLACE_MIN_PAGES, calibration.PLACE_X_TOL, calibration.PLACE_Y_TOL) == (
        profile._T["furniture_min_pages"],
        profile._T["furniture_x_tol"],
        profile._T["furniture_y_tol"],
    )


def test_a_table_ruled_to_open_with_a_name_stays_a_table_and_no_other_block_takes_the_ruling():
    from ttrpg_extract.models import BlockOverride

    b = BookBuilder()
    t = b.table([["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Lasts: 2 gribbles"]])
    x = b.text("A glimmer hop carries the hero to any wall the hero can see from where the hero stands.")
    book = b.build()
    cal = Calibration(book, profile_for(book, overrides=(BlockOverride(block_id=t.id, action="name_table", reason="read"),)))
    assert cal.kind(t) == "table" and cal.name_tables == {t.id} and t.id in cal.flow_index
    assert Calibration(book, profile_for(book)).name_tables == frozenset()
    with pytest.raises(CoherenceError):
        Calibration(book, profile_for(book, overrides=(BlockOverride(block_id=x.id, action="name_table", reason="read"),)))


def test_what_a_profile_says_of_unreadable_characters_is_checked():
    b = BookBuilder()
    b.text(LONG)
    good = cal_for(
        b,
        glyph_names={"U+E001": "zorb", "U+E002": "glim by zorb"},
        ink_names={"#AA0000": "glim"},
        glyph_signs={"U+E003": "*"},
        glyph_letters={"U+01A9": "tt"},
        leader_run=5,
        unread_pages={1: "contents"},
    )
    assert good.glyphs == {"": "zorb", "": "glim by zorb"} and good.inks == {"#AA0000": "glim"} and good.signs == {"": "*"}
    assert good.spelled("a\u01a9ack") == "attack" and cal_for(b).spelled("a\u01a9ack") == "a\u01a9ack"
    assert good.leader_run == 5 and good.unread_pages == {1: "contents"}
    plain = cal_for(b)
    assert (plain.glyphs, plain.inks, plain.signs, plain.leader_run, plain.unread_pages) == ({}, {}, {}, 0, {})
    for wrong in (
        {"glyph_names": {"E001": "zorb"}},  # not written as a code point
        {"glyph_names": {"U+0041": "zorb"}},  # a character the extraction can read
        {"glyph_names": {"U+E001": "zorb 2"}},  # not a word
        {"ink_names": {"red": "glim"}},
        {"ink_names": {"#aa0000": "glim"}},
        {"glyph_signs": {"U+E003": "x"}},  # a letter is no sign
        {"glyph_signs": {"U+E003": "**"}},
        {"glyph_signs": {"U+E001": "*"}, "glyph_names": {"U+E001": "zorb"}},  # one character, two rulings
        {"glyph_letters": {"U+0061": "tt"}},  # a plain letter stands for itself
        {"glyph_letters": {"U+E001": "tt"}},  # no letter
        {"glyph_letters": {"U+01A9": "t"}},  # one letter is a misprint, not a ligature
        {"unread_pages": {99: "contents"}},  # a page the extraction does not hold
    ):
        with pytest.raises(CoherenceError):
            cal_for(b, **wrong)


def test_the_profile_says_how_a_table_or_picture_is_turned_where_the_stream_is_wrong():
    b = BookBuilder()
    t = b.table([["Roll", "Vorl"], ["1", "Grey"]])
    art = b.add("", "picture")
    built = b.build()
    found = {t.id: 90}
    assert Calibration(built, profile_for(built), found).turned == {t.id: 90}
    ruled = profile_for(built).model_copy(update={"turned_ids": {t.id: 0, art.id: 270}})
    assert Calibration(built, ruled, found).turned == {art.id: 270}, "0 says upright; a missed turn is given"


def test_a_split_row_must_name_the_words_the_extraction_holds_there():
    b = BookBuilder()
    t = b.table([["Roll", "Result"], ["1 2", "Zorp Snibbet"], ["3", "Quorl"]])
    built = b.build()

    def ruled(*cells):
        return profile_for(built).model_copy(update={"split_rows": tuple(RowSplit(block_id=t.id, cells=c) for c in cells)})

    row = ((1, 0, (1, 1)), (1, 1, (1, 1)))
    assert Calibration(built, ruled(row)).splits == {t.id: (RowSplit(block_id=t.id, cells=row),)}
    for wrong in (((1, 0, (1, 2)),), ((3, 0, (1, 1)),), ((1, 2, (1, 1)),)):
        with pytest.raises(CoherenceError, match="splits 1 row"):
            Calibration(built, ruled(wrong))
    with pytest.raises(CoherenceError):
        Calibration(built, ruled(row, row))
    with pytest.raises(ValueError):
        RowSplit(block_id=t.id, cells=((1, 0, (1, 1)), (1, 1, (2,))))
