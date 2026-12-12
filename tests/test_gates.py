from synth import PAGE_H, BookBuilder, profile_for

from ttrpg_extract import gates, stitch, tables, textnorm
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import (
    Attachment,
    BBox,
    BlockOverride,
    Entry,
    Finding,
    GateReport,
    Instance,
    Ledger,
    Span,
    TaggedDefinition,
    TaggedRole,
    VerifiedPage,
    Waiver,
)

# Invented words only. More than eight words and unterminated, so calibration
# reads it as body prose and never as a heading.
OPEN_ENDED = "Vaulting lets a roller hop over a low gribble wall and then"
CLOSED = "Vaulting lets a roller hop over a low gribble wall."


def cal_for(builder: BookBuilder, **profile_changes) -> Calibration:
    book = builder.build()
    return Calibration(book, profile_for(book, **profile_changes))


def entry(blocks, term, kind="mechanic", *, attachments=(), pages=None, book="synth") -> Entry:
    return Entry(
        entry_id=f"{book}:{blocks[0].id}",
        book=book,
        term=term,
        kind=kind,
        block_ids=tuple(b.id for b in blocks),
        attachments=tuple(Attachment(block_id=a.id, role="note") for a in attachments),
        pages=tuple(sorted({b.page for b in blocks})) if pages is None else pages,
        quote=term,
        stop="end_of_claim",
    )


def instance(block, term, n=0, *, page=None, book="synth") -> Instance:
    return Instance(
        instance_id=f"{book}:{block.id}:{n}",
        book=book,
        term=term,
        block_id=block.id,
        page=block.page if page is None else page,
        quote=term,
    )


def keys(report: GateReport) -> list[str]:
    return [f.key for f in report.findings]


def tagged(cal: Calibration, *numbers: int, roles=()) -> tuple[VerifiedPage, ...]:
    """Verified pages with no definitions: the pages named, or every page of
    the book. `roles` are (block, role) pairs, filed under the block's page."""
    return tuple(
        VerifiedPage(
            request_id=f"synth-p{n:04d}",
            book="synth",
            page=n,
            block_roles=tuple(TaggedRole(block_id=b.id, role=r) for b, r in roles if b.page == n),
        )
        for n in (numbers or sorted({b.page for b in cal.book.blocks}))
    )


# -- start -------------------------------------------------------------------


def test_start_passes_when_term_opens_the_first_block():
    b = BookBuilder()
    body = b.text(CLOSED)
    report = gates.gate_start(cal_for(b), [entry([body], "Vaulting")])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 1, 1, ())


def test_start_passes_when_term_is_in_the_heading_directly_above():
    b = BookBuilder()
    b.heading("Brindle Leap")
    body = b.text("A roller may hop a gribble wall once per turn.")
    report = gates.gate_start(cal_for(b), [entry([body], "Brindle Leap", "stat_block")])
    assert (report.status, report.checked) == ("pass", 1)


def test_start_folds_run_seams():
    b = BookBuilder()
    body = b.text("V AULTING lets a roller hop a gribble wall.")
    assert gates.gate_start(cal_for(b), [entry([body], "Vaulting")]).status == "pass"


def test_start_fails_when_term_is_nowhere_at_the_start():
    b = BookBuilder()
    b.heading("Brindle Leap")
    b.text("A roller may hop a gribble wall once per turn.")
    late = b.text("The roller lands in a crouch and may then act.")
    b.page_turn()
    alone = b.text("Any roller may also try a snibbet roll here.")
    e_late, e_alone = entry([late], "Brindle Leap"), entry([alone], "Quorling")
    report = gates.gate_start(cal_for(b), [e_alone, e_late])
    assert report.status == "fail"
    assert (report.total, report.checked) == (2, 2)
    # The heading is two blocks above `late`, not directly above: no credit.
    assert keys(report) == [e_late.entry_id, e_alone.entry_id]
    first = report.findings[0]
    assert (first.gate, first.page, first.block_id, first.snippet) == ("start", 1, late.id, "Brindle Leap")


def test_start_fails_a_table_or_sidebar_whose_name_is_not_printed_where_it_begins():
    b = BookBuilder()
    b.heading("Snibbet Yields")
    b.text(CLOSED)
    b.page_turn()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    aside = b.text("Old rollers tell of the gribble wall of Quorl.")
    ghost = entry([table], "Vaulting").model_copy(update={"entry_id": "synth:#/texts/99", "block_ids": ("#/texts/99",)})
    # The table's name is a heading on another page, not directly above it; the sidebar's is printed nowhere.
    named, lore = entry([table], "Snibbet Yields", "table"), entry([aside], "Quorl Lore", "sidebar")
    report = gates.gate_start(cal_for(b), [named, lore, ghost])
    assert (report.status, report.total, report.checked) == ("fail", 3, 2)
    assert keys(report) == [named.entry_id, lore.entry_id]
    assert [(f.page, f.block_id, f.snippet) for f in report.findings] == [
        (2, table.id, "Snibbet Yields"),
        (2, aside.id, "Quorl Lore"),
    ]
    assert report.note == "checked 2 of 3 entries; not checkable: 1 with an unknown first block"


def test_start_passes_a_table_named_in_its_cells_its_caption_or_the_heading_over_its_page():
    b = BookBuilder()
    b.heading("Snibbet Yields")
    b.text(CLOSED)
    under = b.table([["Roll", "Result"], ["1", "Slip"]])
    titled = b.table([["Vault Results", ""], ["1", "Slip"]])
    captioned = b.table([["Roll", "Result"], ["2", "Trip"]])
    caption = b.caption("Table 3: Gribble Yields", captioned)
    entries = [
        entry([under], "Snibbet Yields", "table"),  # the heading is two blocks above, on the same page
        entry([titled], "Vault Results", "table"),
        entry([captioned], "Gribble Yields", "table", attachments=[caption]),
    ]
    cal = cal_for(b)
    report = gates.gate_start(cal, entries)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 3, 3, ())
    # Only a table may borrow a heading that is not directly above it.
    assert gates.gate_start(cal, [entry([under], "Snibbet Yields", "sidebar")]).status == "fail"
    assert gates.gate_start(cal, [entry([under], "Snibbet Yields")]).status == "fail"


def test_start_fails_a_table_named_only_in_earlier_prose():
    b = BookBuilder()
    b.text("Roll on the Vault Results table when a roller hops the wall.")
    b.text(CLOSED)
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    cal = cal_for(b)
    (named,) = tables.with_tables(cal, [entry([table], "Vault Results", "table")])
    assert named.title_in_prose_first is True
    # The name is printed, but not where the entry begins: the flag records
    # the first, and this gate reports the second.
    report = gates.gate_start(cal, [named])
    assert (report.status, report.checked, keys(report)) == ("fail", 1, [named.entry_id])


def test_start_passes_a_sidebar_named_in_its_first_block_its_heading_or_an_attachment():
    b = BookBuilder()
    opens = b.text("Quorl Lore is what old rollers tell of the gribble wall.")
    b.heading("Snibbet Lore")
    under = b.text("Old rollers tell of the gribble wall of Quorl.")
    plain = b.text("A roller who hops the wall twice is owed a snibbet.")
    note = b.text("Note: this is the tale called Brindle Lore.")
    entries = [
        entry([opens], "Quorl Lore", "sidebar"),
        entry([under], "Snibbet Lore", "sidebar"),
        entry([plain], "Brindle Lore", "sidebar", attachments=[note]),
    ]
    report = gates.gate_start(cal_for(b), entries)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 3, 3, ())


def test_start_gives_no_verdict_for_a_term_nothing_on_the_page_prints():
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    aside = b.text("Old rollers tell of the gribble wall of Quorl and of the snibbet who fell from it.")
    short = b.text("Old rollers tell of Quorl.")
    cal = cal_for(b)
    assert len(textnorm.clean(aside.text)) > textnorm.SNIPPET_MAX and cal.kind(short) == "body"
    entries = [
        entry([table], f"table@{table.id}", "table"),
        entry([aside], textnorm.snippet(aside.text), "sidebar"),  # cut, so it is not even contained in the block
        entry([short], textnorm.snippet(short.text), "sidebar"),
    ]
    report = gates.gate_start(cal, entries)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 3, 0, ())
    assert report.note == (
        "checked 0 of 3 entries; not checkable: 1 of kind table named only by a block id, "
        "2 of kind sidebar named only by opening words"
    )
    # The stand-ins are exact: the same words on another kind are a claim like any other.
    assert gates.gate_start(cal, [entry([aside], f"table@{table.id}", "sidebar")]).status == "fail"
    assert gates.gate_start(cal, [entry([table], textnorm.snippet(aside.text), "table")]).status == "fail"


def test_start_reads_tables_and_sidebars_as_the_stages_before_it_make_them():
    """The terms tables.with_tables and stitch.stitch invent are the ones this
    gate must recognise; this pins the three modules together."""
    b = BookBuilder()
    b.heading("Snibbet Yields")
    b.text(CLOSED)
    b.table([["Roll", "Result"], ["1", "Slip"]])  # titled by the heading over its page
    b.page_turn()
    captioned = b.table([["Roll", "Result"], ["2", "Trip"]])
    b.caption("Table 2: Gribble Yields", captioned)
    b.page_turn()
    b.table([["Roll", "Result"], ["3", "Fall"]])  # nothing names it
    b.page_turn()
    b.heading("Quorl Lore")
    headed = b.text("Old rollers tell of the gribble wall of Quorl.")
    b.page_turn()
    b.text("A roller who hops the wall twice is owed a snibbet.")
    bare = b.text("Some say the snibbet who fell from the wall of Quorl was pushed by a roller.")
    cal = cal_for(b)
    pages = tagged(cal, roles=[(headed, "sidebar"), (bare, "sidebar")])
    entries = tables.with_tables(cal, stitch.stitch(cal, pages).entries)
    assert [e.kind for e in entries] == ["table", "table", "table", "sidebar", "sidebar"]
    report = gates.gate_start(cal, entries)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 5, 3, ())
    assert report.note == (
        "checked 3 of 5 entries; not checkable: 1 of kind table named only by a block id, "
        "1 of kind sidebar named only by opening words"
    )
    assert gates.gate_tables(cal, entries).status == "pass"


# -- stop --------------------------------------------------------------------


def test_stop_passes_on_terminal_punctuation():
    b = BookBuilder()
    body = b.text(CLOSED)
    report = gates.gate_stop(cal_for(b), [entry([body], "Vaulting")])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 1, 1, ())


def test_stop_fails_mid_sentence_and_shows_the_tail():
    b = BookBuilder()
    first = b.text(CLOSED)
    last = b.text(OPEN_ENDED)
    cal = cal_for(b)
    assert cal.kind(last) == "body"  # the fixture really is prose, so the gate may answer
    e = entry([first, last], "Vaulting")
    report = gates.gate_stop(cal, [e])
    assert (report.status, report.total, report.checked) == ("fail", 1, 1)
    (finding,) = report.findings
    assert (finding.key, finding.page, finding.block_id) == (e.entry_id, 1, last.id)
    assert finding.snippet == "hop over a low gribble wall and then"


def test_stop_gives_no_verdict_where_the_page_cannot_answer():
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    item = b.add("a gribble wall of any height", "list_item")
    caption = b.caption("Snibbet Yields")
    mark = b.text("- 7 -")
    prose = b.text(OPEN_ENDED)
    cal = cal_for(b)
    assert cal.kind(prose) == "body"
    ghost = entry([prose], "Ghost").model_copy(update={"entry_id": "synth:#/texts/99", "block_ids": ("#/texts/99",)})
    unanswerable = [
        entry([table], "Snibbet Yields", "table"),
        entry([item], "Walls"),
        entry([caption], "Yields"),
        entry([mark], "Mark"),
        ghost,
    ]
    report = gates.gate_stop(cal, unanswerable)
    # None of these ends on a full stop; none is failed and none is counted as checked.
    assert (report.total, report.checked, report.findings) == (5, 0, ())
    assert report.note == (
        "checked 0 of 5 entries; not checkable: 1 ending in a table, 1 ending in a list item, "
        "1 ending in a caption, 1 ending in a block with no real word, 1 with an unknown last block"
    )

    mixed = gates.gate_stop(cal, [*unanswerable, entry([prose], "Vaulting")])
    assert (mixed.status, mixed.total, mixed.checked) == ("fail", 6, 1)
    assert keys(mixed) == [f"synth:{prose.id}"]


# -- residue -----------------------------------------------------------------


def test_residue_passes_when_every_capturable_block_is_claimed():
    b = BookBuilder()
    b.heading("Vaulting")
    body = b.text(CLOSED)
    note = b.text("Note: a snibbet may not vault.")
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    used = b.text("A roller who is vaulting cannot also quorl.")
    cal = cal_for(b)
    entries = [entry([body], "Vaulting", attachments=[note]), entry([table], "Vault Results", "table")]
    report = gates.gate_residue(cal, tagged(cal), entries, [instance(used, "Vaulting")])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 4, 4, ())


def test_residue_reports_an_unclaimed_block():
    b = BookBuilder()
    body = b.text(CLOSED)
    stray = b.text("Quorling is a way to cross gribble water.")
    cal = cal_for(b)
    report = gates.gate_residue(cal, tagged(cal), [entry([body], "Vaulting")], [])
    assert (report.status, report.total, report.checked) == ("fail", 2, 2)
    (finding,) = report.findings
    assert (finding.key, finding.page, finding.block_id, finding.count) == (stray.id, 1, stray.id, 1)
    assert finding.snippet == textnorm.snippet(stray.text)


def test_residue_does_not_count_furniture_skips_pictures_or_headings():
    b = BookBuilder()
    b.heading("Vaulting")
    body = b.text(CLOSED)
    b.add("", "picture", height=60.0)
    skipped = b.text("Printed by the Gribble Press of Quorl.")
    b.footer("Synthetic Rulebook 1")
    cal = cal_for(b, overrides=(BlockOverride(block_id=skipped.id, action="skip", reason="imprint line"),))
    report = gates.gate_residue(cal, tagged(cal), [entry([body], "Vaulting")], [])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 1, 1, ())


def _strays(copies: int) -> tuple[BookBuilder, list, object, list]:
    """`copies` pages, each with a claimed paragraph and an unclaimed caption
    that differs only in its number; page 3 also holds one real unclaimed
    block. Returns the builder, the paragraphs, the real block, the captions."""
    b = BookBuilder()
    claimed, real, strays = [], None, []
    for n in range(1, copies + 1):
        claimed.append(b.text(f"Vaulting rule {n} lets a roller hop a wall."))
        strays.append(b.caption(f"Table {n}: Gribble Yields"))
        if n == 3:
            real = b.text("Quorling is a way to cross gribble water.")
        b.page_turn()
    return b, claimed, real, strays


def _stray_report(copies: int, fixed=()) -> tuple[GateReport, list, object]:
    """Residue for `_strays(copies)` with every page tagged. `fixed` are the
    indexes of the captions that are claimed after all."""
    b, claimed, real, strays = _strays(copies)
    cal = cal_for(b)
    e = entry(claimed, "Vaulting", attachments=[strays[n] for n in fixed])
    reports = gates.run_gates(cal, tagged(cal), [e], [])
    return reports[gates.GATE_ORDER.index("residue")], strays, real


def test_residue_folds_repeated_strays_so_a_real_one_stays_visible():
    report, strays, real = _stray_report(5)
    assert (report.status, report.total, report.checked) == ("fail", 11, 11)
    folded, single = report.findings
    assert folded.key.startswith("fold:") and (folded.count, folded.page) == (5, 1)
    assert folded.snippet == "Table 1: Gribble Yields"
    assert (single.key, single.count, single.page) == (real.id, 1, 3)
    assert "6 unclaimed, 5 of them folded as repeated text into 1 finding;" in report.note
    # The copies are named, in block order; a finding that folds nothing names none.
    assert folded.members == tuple(s.id for s in strays) and single.members == ()

    # The folded key names the text, not the copies: it survives a copy going away.
    again, _, _ = _stray_report(4)
    assert again.findings[0].key == folded.key and again.findings[0].count == 4


def test_residue_does_not_fold_letterless_blocks_or_same_page_twins():
    b = BookBuilder()
    n1 = b.text("12")
    t1 = b.table([["1", "2"], ["3", "4"]])
    twin_a = b.text("See the gribble table.")
    twin_b = b.text("See the gribble table.")
    b.page_turn()
    n2 = b.text("13")
    t2 = b.table([["5", "6"], ["7", "8"]])
    cal = cal_for(b)
    report = gates.gate_residue(cal, tagged(cal), [], [])
    assert sorted(keys(report)) == sorted(x.id for x in (n1, t1, twin_a, twin_b, n2, t2))
    assert all(f.count == 1 and f.members == () for f in report.findings)


def _three_pages() -> tuple[BookBuilder, list, list]:
    """Three pages, each with a paragraph that names Vaulting and one that does not."""
    b = BookBuilder()
    named, other = [], []
    for word in ("alder", "birch", "cedar"):
        named.append(b.text(f"Vaulting past the {word} lets a roller hop a wall."))
        other.append(b.text(f"Quorling by the {word} is a way to cross gribble water."))
        b.page_turn()
    return b, named, other


def test_residue_gives_no_verdict_for_a_page_that_was_never_tagged():
    b, named, other = _three_pages()
    cal = cal_for(b)
    entries = [entry([named[0]], "Vaulting")]
    pilot = gates.gate_residue(cal, tagged(cal, 1), entries, [])
    # Five blocks are unclaimed, but only the one on the tagged page is a miss.
    assert (pilot.status, pilot.total, pilot.checked) == ("fail", 6, 2)
    assert keys(pilot) == [other[0].id]
    assert pilot.note.startswith(
        "checked 2 of 6 capturable blocks; pages tagged: 1 of the 3 that hold one, "
        "so 4 block(s) on 2 untagged page(s) were not checked; 1 unclaimed;"
    )

    nothing = gates.gate_residue(cal, (), entries, [])
    assert (nothing.status, nothing.total, nothing.checked, nothing.findings) == ("pass", 6, 0, ())

    whole = gates.gate_residue(cal, tagged(cal), entries, [])
    assert (whole.total, whole.checked, len(whole.findings)) == (6, 6, 5)
    assert whole.note.startswith("checked 6 of 6 capturable blocks; pages tagged: 3 of the 3 that hold one; 5 unclaimed;")


def test_residue_does_not_count_a_claimed_block_on_an_untagged_page():
    b = BookBuilder()
    body = b.text(CLOSED)
    b.page_turn()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    b.text("Quorling is a way to cross gribble water.")
    cal = cal_for(b)
    # with_tables makes an entry for every table in the book, tagged or not.
    entries = tables.with_tables(cal, [entry([body], "Vaulting")])
    assert table.id in {e.block_ids[0] for e in entries}
    report = gates.gate_residue(cal, tagged(cal, 1), entries, [instance(table, "Vaulting")])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 3, 1, ())


def test_residue_keeps_a_failed_page_checked_when_it_is_passed_without_claims():
    b, named, other = _three_pages()
    cal = cal_for(b)
    # Page 2 was requested and its response failed: nothing on it is claimed.
    entries = [entry([named[0], other[0]], "Vaulting"), entry([named[2], other[2]], "Vaulting")]
    report = gates.gate_residue(cal, tagged(cal, 1, 2, 3), entries, [])
    assert (report.status, report.total, report.checked) == ("fail", 6, 6)
    assert keys(report) == [named[1].id, other[1].id]
    # Left out of `pages`, the failed page reads as never tagged.
    silent = gates.gate_residue(cal, tagged(cal, 1, 3), entries, [])
    assert (silent.status, silent.total, silent.checked) == ("pass", 6, 4)


def test_residue_folds_only_across_tagged_pages():
    b, claimed, _, strays = _strays(3)
    cal = cal_for(b)
    e = entry(claimed, "Vaulting")
    one = gates.gate_residue(cal, tagged(cal, 1), [e], [])
    assert [(f.key, f.count, f.members) for f in one.findings] == [(strays[0].id, 1, ())]
    two = gates.gate_residue(cal, tagged(cal, 1, 2), [e], [])
    (folded,) = two.findings
    assert folded.key.startswith("fold:") and (folded.count, folded.members) == (2, (strays[0].id, strays[1].id))


# -- overlap -----------------------------------------------------------------


def test_overlap_passes_when_bodies_are_disjoint():
    b = BookBuilder()
    one = b.text(CLOSED)
    note = b.text("Note: a snibbet may not vault.")
    two = b.text("Quorling is a way to cross gribble water.")
    # Sharing a block as an attachment or an instance is not an overlap of bodies.
    entries = [entry([one], "Vaulting", attachments=[note]), entry([two], "Quorling", attachments=[note])]
    report = gates.gate_overlap(cal_for(b), entries)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 2, 2, ())


def test_overlap_reports_a_block_in_two_bodies():
    b = BookBuilder()
    one = b.text(CLOSED)
    shared = b.text("It then lands in a crouch beside the wall.")
    two = b.text("Quorling is a way to cross gribble water.")
    report = gates.gate_overlap(cal_for(b), [entry([one, shared], "Vaulting"), entry([shared, two], "Quorling")])
    assert (report.status, report.total, report.checked) == ("fail", 3, 3)
    (finding,) = report.findings
    assert (finding.key, finding.block_id, finding.page, finding.count) == (shared.id, shared.id, 1, 2)


# -- coherence ---------------------------------------------------------------


def test_coherence_passes_for_records_of_this_book():
    b = BookBuilder()
    one = b.text(CLOSED)
    b.page_turn()
    two = b.text("It then lands in a crouch beside the wall.")
    note = b.text("Note: a snibbet may not vault.")
    report = gates.gate_coherence(
        cal_for(b), [entry([one, two], "Vaulting", attachments=[note])], [instance(note, "Vaulting")]
    )
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 2, 2, ())


def test_coherence_reports_block_ids_this_book_does_not_have():
    b = BookBuilder()
    one = b.text(CLOSED)
    e = entry([one], "Vaulting").model_copy(
        update={
            "block_ids": (one.id, "#/texts/70"),
            "attachments": (Attachment(block_id="#/texts/71", role="note"),),
        }
    )
    i = instance(one, "Vaulting").model_copy(update={"block_id": "#/texts/72"})
    report = gates.gate_coherence(cal_for(b), [e], [i])
    assert (report.status, report.total, report.checked) == ("fail", 2, 2)
    assert keys(report) == sorted(
        [
            f"unknown_block|{e.entry_id}|#/texts/70",
            f"unknown_block|{e.entry_id}|#/texts/71",
            f"unknown_block|{i.instance_id}|#/texts/72",
        ]
    )
    assert [f.block_id for f in report.findings] == ["#/texts/72", "#/texts/70", "#/texts/71"]
    assert all(f.page is None and f.snippet == "" for f in report.findings)
    assert "not for 2 with an unknown block id" in report.note


def test_coherence_catches_another_books_record_whose_id_exists_here():
    here = BookBuilder()
    here.text(CLOSED)
    here.text("It then lands in a crouch beside the wall.")

    there = BookBuilder()  # same alias, same positional ids, different pages
    there.text("Quorling is a way to cross gribble water.")
    there.page_turn()
    foreign = there.text("A quorler floats on a snibbet bladder.")

    cal = cal_for(here)
    assert foreign.id in cal.by_id and cal.by_id[foreign.id].page != foreign.page
    e, i = entry([foreign], "Quorling"), instance(foreign, "Quorling")
    report = gates.gate_coherence(cal, [e], [i])
    assert report.status == "fail"
    by_key = {f.key: f for f in report.findings}
    assert set(by_key) == {f"pages|{e.entry_id}", f"page|{i.instance_id}"}
    assert by_key[f"pages|{e.entry_id}"].snippet == "listed 2; blocks on 1"
    assert by_key[f"page|{i.instance_id}"].snippet == "listed 2; block on 1"
    assert all(f.page == 1 and f.block_id == foreign.id for f in report.findings)


def test_coherence_reports_a_wrong_book_alias_and_wrong_pages():
    b = BookBuilder()
    one = b.text(CLOSED)
    b.page_turn()
    two = b.text("It then lands in a crouch beside the wall.")
    alien = entry([one], "Vaulting", book="other")
    short = entry([two], "Landing", pages=())
    wide = entry([one, two], "Both", pages=(1, 2, 3))
    report = gates.gate_coherence(cal_for(b), [alien, short, wide], [instance(two, "Landing", book="other")])
    assert sorted(keys(report)) == sorted(
        [f"book|{alien.entry_id}", f"book|other:{two.id}:0", f"pages|{short.entry_id}", f"pages|{wide.entry_id}"]
    )


# -- tables ------------------------------------------------------------------


def test_tables_pass_with_cells_text_and_a_term():
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    report = gates.gate_tables(cal_for(b), [entry([table], "Vault Results", "table")])
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 2, 2, ())


def test_tables_report_missing_cells_missing_text_and_an_empty_term():
    b = BookBuilder()
    no_shape = b.add("Roll | Result", "table", height=11.0)
    zero_rows = b.add("Roll | Result", "table", height=11.0, table_shape=(0, 2))
    blank = b.add(" | \n | ", "table", height=22.0, table_shape=(2, 2))
    good = b.table([["Roll", "Result"], ["1", "Slip"]])
    hidden = b.add("", "table", height=11.0)
    cal = cal_for(b, overrides=(BlockOverride(block_id=hidden.id, action="skip", reason="decorative rule"),))
    unnamed = entry([good], "  ", "table")
    report = gates.gate_tables(cal, [unnamed, entry([blank], "Blank Yields", "table")])
    assert (report.status, report.total, report.checked) == ("fail", 6, 6)
    assert keys(report) == [
        f"empty_term|{unnamed.entry_id}",
        f"no_cells|{no_shape.id}",
        f"no_cells|{zero_rows.id}",
        f"no_text|{blank.id}",
    ]
    assert [f.snippet for f in report.findings] == ["", "shape missing", "shape 0x2", ""]


def test_tables_fail_a_table_entry_that_holds_no_table_block():
    b = BookBuilder()
    prose = b.text(CLOSED)
    caption = b.caption("Table 1: Gribble Yields")
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    cal = cal_for(b)
    fake = entry([prose, caption], "Vault Results", "table")
    mixed = entry([caption, table], "Gribble Yields", "table")  # a table block anywhere in the body answers
    report = gates.gate_tables(cal, [fake, mixed, entry([prose], "Vault Results")])
    assert (report.status, report.total, report.checked) == ("fail", 3, 3)
    (finding,) = report.findings
    assert (finding.key, finding.page, finding.block_id) == (f"no_table|{fake.entry_id}", 1, prose.id)
    assert finding.snippet == "block kinds: body, caption"
    assert "2 table entries for a term and 2 of them for a table block" in report.note


def test_tables_give_no_verdict_on_a_table_block_for_an_entry_with_an_unknown_block():
    b = BookBuilder()
    prose = b.text(CLOSED)
    table = b.table([["Roll", "Result"], ["1", "Slip"]])
    ghost = entry([prose], "Ghost Yields", "table").model_copy(update={"block_ids": (prose.id, "#/tables/99")})
    nameless = ghost.model_copy(update={"entry_id": "synth:#/tables/98", "term": " ", "block_ids": ("#/tables/98",)})
    found = entry([table], "Vault Results", "table").model_copy(update={"block_ids": ("#/tables/97", table.id)})
    report = gates.gate_tables(cal_for(b), [ghost, nameless, found])
    # 1 table block and 3 entries; two entries cannot be asked for a table block.
    assert (report.status, report.total, report.checked) == ("fail", 4, 2)
    assert keys(report) == [f"empty_term|{nameless.entry_id}"]  # a term needs no block to be read
    assert "3 table entries for a term and 1 of them for a table block; not checkable: 2 with an unknown body block;" in report.note


# -- run_gates ---------------------------------------------------------------


def _messy() -> tuple[Calibration, list[Entry], list[Instance]]:
    """A book with at least one finding in every gate."""
    b = BookBuilder()
    b.heading("Vaulting")
    one = b.text(CLOSED)
    shared = b.text(OPEN_ENDED)
    b.caption("Table 1: Gribble Yields")
    empty = b.add("", "table", height=11.0)
    b.page_turn()
    two = b.text("Any roller may also try a snibbet roll here.")
    b.caption("Table 2: Gribble Yields")
    b.text("Quorling is a way to cross gribble water and it is a long unclaimed line of te" + chr(0xFFFD) + "t.")
    entries = [
        entry([one, shared], "Vaulting"),
        entry([shared], "Quorling"),
        entry([two], "Brindle", pages=(1,)),
        entry([empty], "", "table"),
    ]
    instances = [instance(two, "Vaulting", page=1), instance(one, "Vaulting", book="other")]
    return cal_for(b), entries, instances


def test_run_gates_returns_every_gate_in_a_fixed_order():
    cal, entries, instances = _messy()
    reports = gates.run_gates(cal, tagged(cal), entries, instances)
    assert tuple(r.gate for r in reports) == gates.GATE_ORDER
    assert gates.GATE_ORDER == ("start", "stop", "residue", "overlap", "coherence", "tables", "glyphs", "repeats", "labels", "list_lines", "strays", "splits", "names", "folios", "openings")
    # The openings gate reports and has no findings; every other gate fails here.
    # The fixture has no running line, so the repeats gate has nothing to check; it has tests of its own.
    # It has no list of labelled fields, no list's line read as a heading, no table or picture at a page turn, and no name drawn into a table; those gates have tests of their own.
    assert all(r.status == "fail" and r.findings for r in reports if r.gate not in ("openings", "repeats", "labels", "list_lines", "strays", "splits", "names", "folios"))
    assert reports[-1].status == "pass" and not reports[-1].findings
    assert all(f.gate == r.gate for r in reports for f in r.findings)
    assert all(r.checked <= r.total for r in reports)


def test_reports_are_structural_sorted_and_independent_of_input_order():
    cal, entries, instances = _messy()
    reports = gates.run_gates(cal, tagged(cal), entries, instances)
    shuffled = gates.run_gates(cal, tagged(cal)[::-1], entries[::-1], instances[::-1])
    assert [r.model_dump_json() for r in reports] == [r.model_dump_json() for r in shuffled]
    for report in reports:
        order = [(f.page is not None, f.page or 0, f.key) for f in report.findings]
        assert order == sorted(order)
        assert all(len(f.snippet) <= 40 for f in report.findings)
        assert len(set(keys(report))) == len(report.findings)


def test_run_gates_checks_residue_only_on_the_pages_it_is_given():
    cal, entries, instances = _messy()
    residue = {r.gate: r for r in gates.run_gates(cal, tagged(cal, 2), entries, instances)}["residue"]
    assert 0 < residue.checked < residue.total
    assert residue.findings and all(f.page == 2 for f in residue.findings)
    none = {r.gate: r for r in gates.run_gates(cal, (), entries, instances)}["residue"]
    assert (none.status, none.checked, none.findings) == ("pass", 0, ())


def test_a_ledger_first_recorded_on_a_pilot_does_not_hide_a_miss_on_a_page_tagged_later():
    b, named, other = _three_pages()
    cal = cal_for(b)
    whole_page = [entry([n, o], "Vaulting") for n, o in zip(named, other)]
    pilot = gates.run_gates(cal, tagged(cal, 1), whole_page[:1], ())
    assert all(r.status == "pass" for r in pilot)
    ledger = gates.ratchet(pilot, Ledger(book="synth"))
    assert ledger.known["residue"] == ()  # the four blocks on pages 2 and 3 were never recorded as known

    # The whole book is tagged, and on page 3 the model leaves a paragraph out.
    lazy = [*whole_page[:2], entry([named[2]], "Vaulting")]
    check = gates.check_ledger(gates.run_gates(cal, tagged(cal), lazy, ()), ledger)
    assert check.ok is False
    assert [(f.gate, f.key, f.page) for f in check.new] == [("residue", other[2].id, 3)]


# -- ledger ------------------------------------------------------------------


def rep(gate: str, *finding_keys: str) -> GateReport:
    findings = tuple(Finding(gate=gate, key=k) for k in sorted(finding_keys))
    return GateReport(
        gate=gate,
        status="fail" if findings else "pass",
        total=len(findings),
        checked=len(findings),
        findings=findings,
    )


def test_ledger_ok_when_every_finding_is_known_or_waived():
    ledger = Ledger(book="synth", known={"stop": ("e1",)}, waivers=(Waiver(gate="residue", key="b9", reason="printed that way"),))
    check = gates.check_ledger([rep("stop", "e1"), rep("residue", "b9"), rep("start")], ledger)
    assert (check.ok, check.new, check.fixed) == (True, (), {})


def test_ledger_reports_new_findings_and_fails():
    ledger = Ledger(book="synth", known={"stop": ("e1",), "start": ("e2",)})
    # e2 is known to the start gate only: under stop it is a new defect.
    check = gates.check_ledger([rep("stop", "e1", "e2", "e3"), rep("start", "e2")], ledger)
    assert check.ok is False
    assert [(f.gate, f.key) for f in check.new] == [("stop", "e2"), ("stop", "e3")]


def test_ledger_reports_fixed_keys_only_for_gates_that_ran():
    ledger = Ledger(book="synth", known={"stop": ("e1", "e2"), "tables": ("no_text|t1",)})
    check = gates.check_ledger([rep("stop", "e2")], ledger)
    assert check.ok is True
    assert check.fixed == {"stop": ("e1",)}  # tables did not run: nothing is claimed fixed


def test_ratchet_shrinks_initializes_and_is_deterministic():
    ledger = Ledger(
        book="synth",
        known={"stop": ("e1", "e2"), "tables": ("no_text|t1",)},
        waivers=(Waiver(gate="residue", key="b9", reason="printed that way"),),
    )
    reports = [rep("stop", "e2"), rep("residue", "b9", "b3", "b1"), rep("start")]
    tightened = gates.ratchet(reports, ledger)
    assert tightened.known == {"residue": ("b1", "b3"), "start": (), "stop": ("e2",), "tables": ("no_text|t1",)}
    assert list(tightened.known) == sorted(tightened.known)
    assert (tightened.book, tightened.waivers) == ("synth", ledger.waivers)
    assert gates.ratchet(reports, tightened) == tightened
    assert gates.ratchet(reports[::-1], ledger).model_dump_json() == tightened.model_dump_json()

    fresh = gates.ratchet(reports, Ledger(book="synth"))
    assert fresh.known == {"residue": ("b1", "b3", "b9"), "start": (), "stop": ("e2",)}


def test_ratchet_names_growth_but_the_check_is_what_refuses_it():
    ledger = Ledger(book="synth", known={"stop": ("e1",)})
    reports = [rep("stop", "e1", "e5")]
    assert gates.check_ledger(reports, ledger).ok is False
    grown = gates.ratchet(reports, ledger)
    assert grown.known == {"stop": ("e1", "e5")}  # saving this is the caller's decision
    assert gates.check_ledger(reports, grown).ok is True


def test_ledger_round_trip_on_real_gate_reports():
    cal, entries, instances = _messy()
    reports = gates.run_gates(cal, tagged(cal), entries, instances)
    empty = Ledger(book="synth")
    first = gates.check_ledger(reports, empty)
    assert first.ok is False and len(first.new) == sum(len(r.findings) for r in reports)
    accepted = gates.ratchet(reports, empty)
    assert gates.check_ledger(reports, accepted) == gates.check_ledger(reports[::-1], accepted)
    assert gates.check_ledger(reports, accepted).ok is True

    # Drop the table entry with the empty term: its two defects are fixed (an
    # empty term is printed nowhere, so the start gate had it too), but its
    # block is now unclaimed, which is a new residue finding. All are reported.
    check = gates.check_ledger(gates.run_gates(cal, tagged(cal), entries[:3], instances), accepted)
    assert check.fixed == {"start": (entries[3].entry_id,), "tables": (f"empty_term|{entries[3].entry_id}",)}
    assert check.ok is False
    assert [(f.gate, f.key) for f in check.new] == [("residue", entries[3].block_ids[0])]


def test_a_waiver_covers_only_its_own_gate():
    """start and stop both key by entry id: waiving one must not waive the other."""
    ledger = Ledger(book="synth", waivers=(Waiver(gate="start", key="e1", reason="run-in name set as art"),))
    check = gates.check_ledger([rep("start", "e1"), rep("stop", "e1")], ledger)
    assert check.ok is False
    assert [(f.gate, f.key) for f in check.new] == [("stop", "e1")]
    assert gates.ratchet([rep("start", "e1"), rep("stop", "e1")], ledger).known == {"start": (), "stop": ("e1",)}


def test_the_ledger_stores_a_folded_finding_copy_by_copy():
    report, strays, real = _stray_report(3)
    ledger = gates.ratchet([report], Ledger(book="synth"))
    assert ledger.known == {"residue": tuple(sorted([*(s.id for s in strays), real.id]))}
    check = gates.check_ledger([report], ledger)
    assert (check.ok, check.new, check.fixed) == (True, (), {})


def test_fixing_one_copy_of_a_folded_class_passes_and_ratchets_down():
    three, strays, real = _stray_report(3)
    ledger = gates.ratchet([three], Ledger(book="synth"))

    two, _, _ = _stray_report(3, fixed=[1])
    check = gates.check_ledger([two], ledger)
    assert (check.ok, check.new, check.fixed) == (True, (), {"residue": (strays[1].id,)})

    # With one copy left nothing folds: the survivor is keyed by its block id,
    # which the ledger has named all along. It is the same old defect.
    one, _, _ = _stray_report(3, fixed=[1, 2])
    assert sorted(keys(one)) == sorted([strays[0].id, real.id])
    check = gates.check_ledger([one], ledger)
    assert (check.ok, check.fixed) == (True, {"residue": tuple(sorted([strays[1].id, strays[2].id]))})
    assert gates.ratchet([one], ledger).known == {"residue": tuple(sorted([strays[0].id, real.id]))}


def test_a_new_copy_of_a_folded_class_is_a_new_finding():
    four, strays4, _ = _stray_report(4)
    ledger = gates.ratchet([four], Ledger(book="synth"))
    five, strays, _ = _stray_report(5)
    assert [s.id for s in strays[:4]] == [s.id for s in strays4]
    check = gates.check_ledger([five], ledger)
    assert check.ok is False
    # The class is reported once, whole, and names only the copy the ledger lacks.
    (grown,) = check.new
    assert grown.key.startswith("fold:") and (grown.count, grown.page, grown.members) == (5, 1, (strays[4].id,))

    # A lone known stray that gains a twin on another page fails the same way.
    alone, _, _ = _stray_report(2, fixed=[1])
    pair, strays2, _ = _stray_report(2)
    check = gates.check_ledger([pair], gates.ratchet([alone], Ledger(book="synth")))
    assert check.ok is False and [f.members for f in check.new] == [(strays2[1].id,)]


def test_a_waiver_on_a_fold_key_covers_the_whole_class_and_a_waiver_on_a_block_one_copy():
    four, strays, real = _stray_report(4)
    five, strays5, _ = _stray_report(5)
    fold_key = four.findings[0].key
    whole = Ledger(book="synth", waivers=(Waiver(gate="residue", key=fold_key, reason="caption of a waived table"),))
    kept = gates.ratchet([four], whole)
    assert kept.known == {"residue": (real.id,)}  # no member leaks into the known set
    assert gates.check_ledger([five], kept).ok is True  # the class is waived, however large
    # Deleting the waiver exposes every copy again.
    check = gates.check_ledger([five], kept.model_copy(update={"waivers": ()}))
    assert check.ok is False and check.new[0].members == tuple(s.id for s in strays5)

    single = Ledger(book="synth", waivers=(Waiver(gate="residue", key=strays[0].id, reason="printed that way"),))
    kept = gates.ratchet([four], single)
    assert kept.known == {"residue": tuple(sorted([*(s.id for s in strays[1:]), real.id]))}
    assert gates.check_ledger([four], kept).ok is True
    check = gates.check_ledger([four], kept.model_copy(update={"waivers": ()}))
    assert check.ok is False and check.new[0].members == (strays[0].id,)
    # A waiver for one gate's fold key waives nothing under another gate.
    other = Ledger(book="synth", waivers=(Waiver(gate="stop", key=fold_key, reason="wrong gate"),))
    assert len(gates.check_ledger([four], other).new) == 2


def test_an_older_ledger_that_names_a_fold_key_reads_as_fixed_and_new_once():
    four, strays, real = _stray_report(4)
    fold_key = four.findings[0].key
    old = Ledger(book="synth", known={"residue": tuple(sorted([fold_key, real.id]))})
    check = gates.check_ledger([four], old)
    assert check.ok is False
    assert check.fixed == {"residue": (fold_key,)}
    assert [(f.key, f.members) for f in check.new] == [(fold_key, tuple(s.id for s in strays))]
    accepted = gates.ratchet([four], old)
    assert fold_key not in accepted.known["residue"]
    again = gates.check_ledger([four], accepted)
    assert (again.ok, again.fixed) == (True, {})


def test_ratchet_carries_the_extraction_identity_over():
    ledger = Ledger(book="synth", extraction="0123456789abcdef", known={"stop": ("e1", "e2")})
    tightened = gates.ratchet([rep("stop", "e2")], ledger)
    assert (tightened.extraction, tightened.known) == ("0123456789abcdef", {"stop": ("e2",)})
    assert tightened.schema_version == ledger.schema_version


def test_residue_says_how_much_text_inside_pictures_it_left_out():
    b = BookBuilder()
    body = b.text(CLOSED)
    art = b.add("", "picture", height=60.0)
    b.add("41", parent_id=art.id)
    cal = cal_for(b)
    report = gates.gate_residue(cal, tagged(cal), [entry([body], "Vaulting")], [])
    assert (report.status, report.total, report.checked) == ("pass", 1, 1)
    assert "1 text block(s) printed inside pictures" in report.note


def test_residue_says_how_many_blocks_a_furniture_place_took_out():
    b = BookBuilder()
    stamp = BBox(x0=5.0, top=PAGE_H - 10.0, x1=99.0, bottom=PAGE_H - 4.0)
    bodies = []
    for n in range(3):
        if n:
            b.page_turn()
        bodies.append(b.text(CLOSED))
        b.add(f"Synthetic copy {n}", "page_footer", furniture=True, bbox=stamp)
    last = b.text("The last line of the page.")
    b.blocks[-1] = last.model_copy(update={"spans": (last.spans[0], Span(page=last.page + 1, bbox=stamp))})
    b.page_turn()
    b.add("", "picture", height=600.0)
    cal = cal_for(b)
    report = gates.gate_residue(cal, tagged(cal), [entry(bodies, "Vaulting")], [])
    assert (report.total, report.checked) == (3, 3)
    assert "1 block(s) with a span where furniture repeats, whose other text is not captured" in report.note


# -- glyphs ------------------------------------------------------------------

LOST, BULLET, ICON = chr(0xFFFD), chr(0x8D), chr(0xE90B)


def test_glyphs_passes_a_book_whose_text_is_all_text():
    b = BookBuilder()
    b.heading("Vaulting")
    b.text(CLOSED)
    b.table([["Roll", "Result"], ["1", "Slip"]])
    report = gates.gate_glyphs(cal_for(b))
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 3, 3, ())
    assert "0 hold 0 unreadable character(s); 0 more at the start" in report.note


def test_glyphs_lists_every_block_holding_a_character_that_is_not_text():
    b = BookBuilder()
    b.heading("Vaulting")
    leaders = b.table([[BULLET, f"Key Attribute:{LOST * 12}CON"], [BULLET, f"Hit Dice:{LOST * 20}1d6"]])
    icon = b.add(f"{BULLET} Spikes deal 1d6 {ICON} damage to the faller.", "list_item")
    b.add(f"{BULLET} A bullet alone is only a list marker.", "list_item")
    opening = b.text(f"{LOST}nce a vaulter lands, the roll is over.")
    report = gates.gate_glyphs(cal_for(b))

    assert (report.status, report.total, report.checked) == ("fail", 5, 5)
    assert {f.key: f.snippet for f in report.findings} == {
        leaders.id: "32 in 2 run(s), longest 20: U+FFFD",
        icon.id: "1 in 1 run(s), longest 1: U+E90B",
        opening.id: "1 in 1 run(s), longest 1: U+FFFD",  # prose has no marker: a lost first letter is listed
    }
    assert all(f.block_id == f.key and f.page == 1 for f in report.findings)
    assert "3 hold 34 unreadable character(s) (U+FFFD x33, U+E90B x1)" in report.note
    assert "4 more at the start of a list item or table cell counted as list markers, not listed" in report.note
    assert "not checkable: any other glyph decoded to the wrong ordinary character, and text printed inside pictures" in report.note


def test_glyphs_counts_a_marker_only_when_it_is_one_character_at_the_start():
    b = BookBuilder()
    doubled = b.add(f"{BULLET}{BULLET} Two in a row are not a marker.", "list_item")
    inside = b.add(f"A list item with a lost sign {BULLET} in the middle.", "list_item")
    cell = b.table([["Roll", f"Slip {BULLET}"], [f"{BULLET} 2", "Fall"]])
    report = gates.gate_glyphs(cal_for(b))
    assert keys(report) == sorted([doubled.id, inside.id, cell.id])
    assert "1 more at the start" in report.note  # the second row's first cell


def test_glyphs_leaves_furniture_out_and_needs_no_tagging():
    b = BookBuilder()
    b.text("Plain prose that holds nothing odd at all.")
    b.footer(f"{LOST * 5} 12")
    report = gates.gate_glyphs(cal_for(b))
    assert (report.status, report.total) == ("pass", 1)
    untagged = {r.gate: r for r in gates.run_gates(cal_for(b), (), [], [])}["glyphs"]
    assert (untagged.status, untagged.checked) == ("pass", 1)


def test_tables_counts_a_grid_that_is_really_a_list_of_labelled_values():
    b = BookBuilder()
    b.heading("Vaulter")
    b.table([[BULLET, f"Key Attribute:{LOST * 12}CON"], [BULLET, "Hit Dice: 1d6"]])
    b.table([["Roll", "Result"], ["1", "Slip"]])
    b.table([["Only", ""], ["Rows", "Two"]])  # one row has two filled cells: a grid
    b.table([[BULLET, "Murth ladder climber"], [BULLET, "Kestle warding"]])  # one cell per row, no label and value
    report = gates.gate_tables(cal_for(b), [])
    assert report.status == "pass"
    assert "; 1 table block(s) read as labelled values (label | value per row, marker column dropped);" in report.note
    assert "; 1 table block(s) hold one filled cell per row and do not read as label and value;" in report.note


def test_the_openings_gate_counts_fates_names_pages_and_never_fails():
    b = BookBuilder()
    b.heading("Vaulting")
    lead = b.text(CLOSED)
    swallowed = b.text("Snibbet: a roller adrift in gribble mist sinks one span each round.")
    b.page_turn()
    b.text("Quorling: a roller may mark one gribble span each day at dawn.")
    b.page_turn()
    b.text("A third page of invented prose that the gribble rollers left to itself.")
    b.page_turn()
    b.text("Murth: a roller may climb one murth ladder each round at a run.")
    cal = cal_for(b)
    defined = VerifiedPage(
        request_id="synth-p0001",
        book="synth",
        page=1,
        definitions=(TaggedDefinition(term="Vaulting", block_ids=[lead.id], quote="Vaulting"),),
    )
    pages = (defined, *tagged(cal, 2, 3))  # page 4 is not tagged

    report = gates.gate_openings(cal, pages, [entry([lead, swallowed], "Vaulting")])
    assert (report.gate, report.status, report.findings) == ("openings", "pass", ())
    assert (report.checked, report.total) == (3, 4)
    assert "checked 3 of 4 openings the layout shows; 1 open an entry, 1 sit inside an entry opened elsewhere" in report.note
    assert "0 are attached, 1 are held by nothing" in report.note
    assert "; pages with a cue held by nothing: 2;" in report.note
    assert "; pages with a run-in label inside another entry (1 label(s)): 1;" in report.note
    # Page 3 has prose and no cue; pages 2 and 3 were answered with no definition.
    assert "; tagged pages with capturable blocks and no definition: 2,3;" in report.note
    assert report.note.endswith("this gate reports and never fails")


def test_the_openings_gate_says_so_when_no_page_was_tagged():
    b = BookBuilder()
    b.heading("Vaulting")
    b.text(CLOSED)
    report = gates.gate_openings(cal_for(b), (), [])
    assert (report.status, report.checked, report.total) == ("pass", 0, 1)
    assert report.note == "no page was tagged, so no opening was checked"


# -- repeats -----------------------------------------------------------------

RUNNING = "Sold to a synthetic reader, order"
# One sentence per page: the same sentence on every page would itself be a repeating line.
PROSE = (
    "Vaulting lets a roller hop over a low gribble wall.",
    "A walker may tumble past one snibbet in each round.",
    "The brindle leap carries a roller across a narrow ditch.",
    "Quorling is the trade of the folk of the salt marsh.",
    "A mired foe cannot answer a thrown gribble stone.",
    "The warden keeps the far reach of the old road.",
    "No roller may vault twice before the lamps are lit.",
)


def _running(b: BookBuilder, pages: int = 4, *, furniture: bool):
    """`pages` pages, each with a body block and the same running line with its own number."""
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    lines = []
    for n in range(pages):
        if n:
            b.page_turn()
        b.text(PROSE[n])
        lines.append(b.add(f"{RUNNING} {n}", "page_footer" if furniture else "text", furniture=furniture, bbox=place))
    return lines


def test_repeats_lists_a_running_line_the_profile_never_learned():
    b = BookBuilder()
    lines = _running(b, furniture=False)
    report = gates.gate_repeats(cal_for(b))
    assert report.status == "fail" and keys(report) == [x.id for x in lines]
    assert (report.total, report.checked) == (8, 8)
    assert {f.snippet for f in report.findings} == {"holds a line on 4 of 4 pages"}
    # The words of the line are a purchaser's data: no finding and no note shows them.
    assert "synthetic" not in report.model_dump_json().lower()


def test_repeats_lists_a_block_the_running_line_was_merged_into():
    b = BookBuilder()
    _running(b, furniture=True)
    merged = b.text(f"The last line of the page. {RUNNING} 77")
    clean = b.text(OPEN_ENDED)
    report = gates.gate_repeats(cal_for(b))
    assert keys(report) == [merged.id] and clean.id not in keys(report)
    assert "1 line(s) repeat on half the pages or more, the widest on 4 of 4" in report.note
    assert "not checkable" in report.note


def test_repeats_counts_and_does_not_list_a_block_a_person_ruled_on():
    b = BookBuilder()
    _running(b, furniture=True)
    merged = b.text(f"The last line of the page. {RUNNING} 77")
    ruled = (BlockOverride(block_id=merged.id, action="body", reason="read: the line is quoted by the rule itself"),)
    report = gates.gate_repeats(cal_for(b, overrides=ruled))
    assert report.status == "pass" and "1 more accepted by an authored override" in report.note


def test_repeats_says_it_checked_nothing_when_no_line_repeats():
    b = BookBuilder()
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PROSE[n])
        b.text("Chapter 3")  # repeats, and is too short to be looked for inside sentences
    b.text(f"{RUNNING} 5")  # printed once
    report = gates.gate_repeats(cal_for(b))
    assert (report.status, report.checked, report.findings) == ("pass", 0, ())
    assert "nothing was checked, which is not a pass" in report.note


def test_repeats_needs_half_the_pages():
    b = BookBuilder()
    _running(b, pages=3, furniture=False)
    for n in range(3, 7):
        b.page_turn()
        b.text(PROSE[n])
    assert gates.repeating_lines(cal_for(b)) == {}


def test_a_heading_printed_on_every_page_at_no_fixed_height_is_not_a_running_line():
    b = BookBuilder()
    for n in range(4):
        if n:
            b.page_turn()
        for _ in range(n + 1):  # the label falls lower on each page
            b.text(PROSE[n])
        b.text("Secondary Marks of the Warden")
    cal = cal_for(b)
    assert gates.repeating_lines(cal) == {} and gates.gate_repeats(cal).checked == 0


def test_repeats_counts_the_blocks_that_hold_a_stamps_marks():
    b = BookBuilder()
    plain = b.text(CLOSED)
    mail = b.text("Write to roller@gribble.example for a copy.")
    order = b.text("Order #4 of the wall rolls is the last.")
    digits = b.text("The vault holds 1250000 gribble coins.")
    assert gates.stamp_marks([plain, mail, order, digits]) == (mail.id, order.id, digits.id)
    note = gates.gate_repeats(cal_for(b)).note
    assert "3 block(s) in the flow hold an e-mail sign, an order mark, or six digits in a row" in note and mail.id in note


# -- labels ------------------------------------------------------------------

# Invented words only. Long enough to wrap, so the page has a measure to tell a short line by.
WRAPPED = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others."


def line(b: BookBuilder, text: str):
    """One short line that does not fill the measure: by shape, a body-size heading."""
    block = b.add(text, "text", height=11.0)
    box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
    b.blocks[-1] = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})
    return b.blocks[-1]


def test_labels_lists_a_label_whose_value_stands_in_a_block_of_its_own():
    b = BookBuilder()
    b.text(WRAPPED)
    label = line(b, "Burrow:")
    value = b.text("70% of the time, and then only by night.")
    cal = cal_for(b)
    assert cal.kind(label) == "section_heading" and cal.kind(value) == "body"
    report = gates.gate_labels(cal)
    assert report.status == "fail" and keys(report) == [label.id]
    assert report.findings[0].snippet == gates.FIELD_LABEL and len(gates.FIELD_LABEL) <= 40


def test_labels_lists_a_label_with_its_value_on_one_line():
    b = BookBuilder()
    b.text(WRAPPED)
    pair = line(b, "Hop Rate: 3 gribbles")
    b.text(WRAPPED)
    report = gates.gate_labels(cal_for(b))
    assert [(f.key, f.snippet) for f in report.findings] == [(pair.id, gates.FIELD_PAIR)]


def test_labels_takes_every_line_of_a_run_that_holds_a_label():
    # Under the display heading that names the thing, the line over the fields has no colon, and one
    # value is short enough to look like a heading: both stand in the run, so both are of the list.
    b = BookBuilder()
    b.text(WRAPPED)
    b.heading("Wall Hop")
    over = line(b, "Stone 4")
    reach = line(b, "Reach: 15 paces")
    mood = line(b, "Mood:")
    value = line(b, "Grumpy")
    b.text(WRAPPED)
    report = gates.gate_labels(cal_for(b))
    assert [(f.key, f.snippet) for f in report.findings] == [
        (over.id, gates.FIELD_BESIDE),
        (reach.id, gates.FIELD_PAIR),
        (mood.id, gates.FIELD_LABEL),
        (value.id, gates.FIELD_BESIDE),
    ]
    assert "4 stand in a list of labelled fields on 1 page(s): 1 a label alone, 1 a label with its value, 2 beside one" in report.note
    assert len(gates.FIELD_BESIDE) <= 40 and len(gates.FIELD_PAIR) <= 40


def test_labels_leaves_the_line_that_may_name_the_list_when_no_heading_stands_over_it():
    # After prose, the first line of the run has no colon: it may be the name the fields are of.
    b = BookBuilder()
    b.text(WRAPPED)
    name = line(b, "The Gribble Guard")
    chief = line(b, "Chief: Old Tumbler")
    pay = line(b, "Pay: 9 gribbles")
    b.text(WRAPPED)
    cal = cal_for(b)
    assert cal.kind(name) == "section_heading"
    assert keys(gates.gate_labels(cal)) == [chief.id, pay.id]


def test_labels_leaves_a_heading_a_numbered_key_a_table_title_and_a_ratio():
    b = BookBuilder()
    b.text(WRAPPED)
    head = line(b, "Falling Harm")
    b.text(WRAPPED)
    key = line(b, "3: Empty Larder")
    b.text(WRAPPED)
    title = line(b, "Chart II: Wall Heights")
    b.table([["Wall", "Height"], ["Low", "3"]])
    ratio = line(b, "Odds of 3:1 Against")
    b.text(WRAPPED)
    cal = cal_for(b)
    assert [cal.kind(x) for x in (head, key, title, ratio)] == ["section_heading"] * 4
    report = gates.gate_labels(cal)
    assert report.status == "pass" and (report.checked, report.total) == (4, 4)
    assert "not checkable: the other 4 such line(s), which have no label beside them" in report.note


def test_labels_run_is_broken_by_anything_that_is_not_such_a_line():
    b = BookBuilder()
    b.text(WRAPPED)
    head = line(b, "Falling Harm")
    b.text(WRAPPED)
    pair = line(b, "Hop Rate: 3 gribbles")
    b.text(WRAPPED)
    assert keys(gates.gate_labels(cal_for(b))) == [pair.id] and head.id != pair.id


def test_labels_finding_ends_with_an_authored_ruling_either_way():
    b = BookBuilder()
    b.text(WRAPPED)
    pair = line(b, "Hop Rate: 3 gribbles")
    other = line(b, "Leap Rate: 2 gribbles")
    b.text(WRAPPED)
    ruled = (
        BlockOverride(block_id=pair.id, action="body", reason="read: a field of the list"),
        BlockOverride(block_id=other.id, action="heading", reason="read: it heads the paragraph under it"),
    )
    cal = cal_for(b, overrides=ruled)
    assert gates.gate_labels(cal).status == "pass"
    # Ruled to be body, the line is a block the index must claim: the residue gate now counts it.
    assert pair.id in {x.id for x in cal.capturable()} and other.id not in {x.id for x in cal.capturable()}


def test_labels_says_so_when_no_line_is_read_as_a_heading_by_shape():
    b = BookBuilder()
    b.heading("Feats of Agility")
    b.text(WRAPPED)
    report = gates.gate_labels(cal_for(b))
    assert (report.status, report.total, report.checked) == ("pass", 0, 0) and "nothing to check" in report.note


# -- names: a name drawn into the table of its own fields ---------------------

NAME_ROWS = [["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Sort: frobbing Lasts: 2 gribbles"]]


def test_names_lists_a_table_that_opens_with_a_name_over_labelled_fields():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(WRAPPED)
    named = b.table(NAME_ROWS)
    b.text(WRAPPED)
    report = gates.gate_names(cal_for(b))
    assert report.status == "fail" and keys(report) == [named.id]
    assert (report.total, report.checked) == (1, 1)
    # The shape, never the words of the table.
    assert report.findings[0].snippet == "2 row(s), 2 col(s), 2 with a label" and len(report.findings[0].snippet) <= 40
    assert "Glimmer" not in report.note and "1 open with a few words" in report.note


def test_names_passes_short_tables_that_hold_no_labelled_cell_and_counts_them():
    b = BookBuilder()
    b.table([["Zorp Sort", "Yield"], ["Blim", "Snibbet"]])
    b.table([["Roll", "Result"], ["1", "Zorp"], ["2", "Blim"], ["3", "Quorl"]])  # four rows: not a short table
    report = gates.gate_names(cal_for(b))
    assert report.status == "pass" and (report.total, report.checked) == (1, 1)
    assert "not checkable" in report.note


def test_names_says_it_cannot_see_a_name_in_a_cell_with_a_digit_or_a_colon():
    b = BookBuilder()
    b.table([["Glimmer Hop Quorl 3", "Reach: 20 paces"]])  # name and level in one cell
    b.table([["Mud Hop Reach: 9 paces", "Lasts: 2 gribbles"]])  # name and a field in one cell
    report = gates.gate_names(cal_for(b))
    assert report.status == "pass" and (report.total, report.checked) == (2, 2)
    assert "or in a cell that also holds a digit or a colon" in report.note


def test_names_has_nothing_to_check_in_a_book_with_no_short_table():
    b = BookBuilder()
    b.text(WRAPPED)
    b.table([["Roll", "Result"], ["1", "Zorp"], ["2", "Blim"], ["3", "Quorl"]])
    report = gates.gate_names(cal_for(b))
    assert report.status == "pass" and report.total == 0 and "nothing to check" in report.note


def test_names_is_ended_by_an_authored_override_on_the_block():
    b = BookBuilder()
    b.text(WRAPPED)
    named = b.table(NAME_ROWS)
    b.text(WRAPPED)
    ruled = cal_for(b, overrides=(BlockOverride(block_id=named.id, action="heading", reason="the name of the thing below"),))
    assert ruled.kind(named) == "heading"
    assert gates.gate_names(ruled).findings == ()
    assert keys(gates.gate_names(cal_for(b))) == [named.id]


def test_names_lists_the_start_of_a_line_of_fields_cut_into_cells_and_says_it_cannot_tell():
    b = BookBuilder()
    b.heading("Zorbil Draught")
    cut = b.table([["Base Worth", "40 zorps: one", "dose"]])
    report = gates.gate_names(cal_for(b))
    assert keys(report) == [cut.id]
    assert "whether those few words are a name or the start of a line of fields" in report.note


def name_ruling(block):
    return (BlockOverride(block_id=block.id, action="name_table", reason="read on the page: a name over its fields"),)


def test_names_is_ended_by_the_ruling_that_keeps_the_table_a_table_and_counts_it():
    b = BookBuilder()
    b.text(WRAPPED)
    named = b.table(NAME_ROWS)
    b.text(WRAPPED)
    other = b.table([["Moat Vault", "Quorl 1"], ["Reach: 5 paces", "Lasts: 1 gribble"]])
    cal = cal_for(b, overrides=name_ruling(named))
    assert cal.kind(named) == "table"
    report = gates.gate_names(cal)
    assert keys(report) == [other.id] and (report.total, report.checked) == (2, 2)
    assert "1 more are ruled to open with a name" in report.note
    assert list(gates.name_tables(cal)) == [other.id]


def test_a_ruling_that_a_table_opens_with_a_name_does_not_excuse_a_running_line_in_it():
    # The repeats gate keeps a running line out of every request. Only a ruling about the line may accept it.
    b = BookBuilder()
    _running(b, furniture=True)
    merged = b.table([["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", f"Lasts: 2 gribbles {RUNNING} 77"]])
    assert keys(gates.gate_repeats(cal_for(b))) == [merged.id]
    report = gates.gate_repeats(cal_for(b, overrides=name_ruling(merged)))
    assert keys(report) == [merged.id] and "0 more accepted by an authored override" in report.note


def test_a_ruling_on_a_table_an_entry_claims_changes_no_gate_but_names():
    b = BookBuilder()
    head = b.heading("Wall Hop")
    body = b.text(WRAPPED)
    named = b.table(NAME_ROWS)
    after = b.text("A glimmer hop carries the hero to any wall the hero can see from where the hero stands.")
    entries = [entry([head, body], "Wall Hop"), entry([named, after], "Glimmer Hop")]
    plain, ruled = cal_for(b), cal_for(b, overrides=name_ruling(named))
    before = {r.gate: r for r in gates.run_gates(plain, tagged(plain), entries, [])}
    now = {r.gate: r for r in gates.run_gates(ruled, tagged(ruled), entries, [])}
    assert {g for g in before if before[g] != now[g]} == {"names"}
    assert keys(before["names"]) == [named.id] and now["names"].status == "pass"


def test_start_takes_a_ruled_name_table_as_the_place_a_table_under_it_is_named():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(CLOSED)
    named = b.table(NAME_ROWS)
    b.text(WRAPPED)
    under = b.table([["Roll", "Result"], ["1", "Slip"]])
    by_the_table = [entry([under], "Glimmer Hop", "table")]
    by_the_heading = [entry([under], "Wall Hop", "table")]
    plain = cal_for(b)
    assert gates.gate_start(plain, by_the_table).status == "fail"  # not ruled: the place is the heading further up
    assert gates.gate_start(plain, by_the_heading).status == "pass"
    ruled = cal_for(b, overrides=name_ruling(named))
    report = gates.gate_start(ruled, by_the_table)
    assert (report.status, report.total, report.checked, report.findings) == ("pass", 1, 1, ())
    assert gates.gate_start(ruled, by_the_heading).status == "fail"  # the ruled table is nearer, and it is the place


def test_start_passes_a_ruled_name_table_that_is_an_entry_by_itself_under_its_first_cell():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(CLOSED)
    named = b.table(NAME_ROWS)
    ruled = cal_for(b, overrides=name_ruling(named))
    entries = tables.with_tables(ruled, ())
    assert [e.term for e in entries] == ["Glimmer Hop"]
    report = gates.gate_start(ruled, entries)
    assert (report.status, report.checked, report.findings) == ("pass", 1, ())


def test_glyphs_lists_a_symbol_the_profile_names_even_where_a_bullet_would_stand():
    b = BookBuilder()
    table = b.table([["Hop", "Harm"], ["Mud hop", " 1d6"], ["Wall hop", " 1d4"]])
    book = b.build()
    plain = Calibration(book, profile_for(book))
    assert gates.unreadable_listed(plain, table) == ((), 2)  # with no name, each is one character opening a cell: a bullet
    named = Calibration(book, profile_for(book, glyph_names={"U+E001": "zorb"}))
    listed, markers = gates.unreadable_listed(named, table)
    assert [table.text[start : start + length] for start, length in listed] == [""] and markers == 1
    assert [f.key for f in gates.gate_glyphs(named).findings] == [table.id] and gates.gate_glyphs(plain).findings == ()


def test_glyphs_lists_a_ligature_decoded_to_one_wrong_letter_until_the_profile_spells_it():
    b = BookBuilder()
    wrong = b.text("The vorl\u01a9es a tarrow, and the wendi\u019fon of Hesk is di\u01afer.")
    b.text("\u0160oki\u0107 of Bia\u0142owie\u017ca met \u00c9lan and Caf\u00e9 \u00c7a\u011fda\u015f, \u0160\u0130R and M\u00c9RA.")  # names, with their own accents
    both = b.text("A zorp \ufffd\ufffd\ufffd vorl\u01a9e.")
    book = b.build()
    report = gates.gate_glyphs(Calibration(book, profile_for(book)))
    assert {f.key: f.snippet for f in report.findings}[wrong.id] == "3 wrong letter(s): U+019F U+01A9 U+01AF"
    assert [f.key for f in report.findings] == [wrong.id, both.id] and "1 hold 3 unreadable character(s)" in report.note
    assert "2 hold 4 letter(s) no word holds there" in report.note
    ruled = Calibration(book, profile_for(book, glyph_letters={"U+01A9": "tt", "U+019F": "ti", "U+01AF": "ff"}))
    assert [f.key for f in gates.gate_glyphs(ruled).findings] == [both.id], "the row of characters nobody can read is still there"


def test_list_lines_lists_a_lists_next_line_read_as_a_heading_until_it_is_ruled():
    b = BookBuilder()
    b.text(WRAPPED)
    b.text("Brindle names: Quorl, Brannoc, Tessaly, Vey,")
    tail = line(b, "Zorp, Snibbet")
    b.text("The folk of the salt marsh name a child for the tide it was born on.")
    cal = cal_for(b)
    assert cal.kind(tail) == "section_heading" and gates.gate_labels(cal).findings == ()
    report = gates.gate_list_lines(cal)
    assert report.status == "fail" and keys(report) == [tail.id] and report.findings[0].snippet == gates.LIST_LINE
    ruled = cal_for(b, overrides=(BlockOverride(block_id=tail.id, action="body", reason="page 1: a list's next line"),))
    assert gates.gate_list_lines(ruled).status == "pass" and ruled.kind(tail) == "body"
    plain = BookBuilder()
    plain.text(WRAPPED)
    plain.text("A roller who vaults a gribble wall lands on the far side.")
    line(plain, "Zorp, Snibbet")
    assert gates.gate_list_lines(cal_for(plain)).findings == ()  # a heading after a whole sentence is not a list's line


def test_splits_lists_a_table_at_a_page_turn_and_a_spread_until_each_is_ruled():
    from synth import PAGE_W

    b = BookBuilder()
    b.text(WRAPPED)
    before = b.table([["Roll", "Result"], ["1", "Zorp"], ["2", "Snibbet"]])
    b.page_turn()
    after = b.table([["Roll", "Result"], ["3", "Quorl"]])
    b.text("A roller who vaults a gribble wall lands on the far side.")
    b.page_turn()
    b.text("Quorling is the trade of the folk of the salt marsh.")
    b.page_turn()
    left = b.add("", "picture", bbox=BBox(x0=300.0, top=100.0, x1=PAGE_W, bottom=500.0))
    b.page_turn()
    right = b.add("", "picture", bbox=BBox(x0=0.0, top=110.0, x1=280.0, bottom=490.0))
    b.text("The brindle leap carries a roller across a narrow ditch.")
    cal = cal_for(b)
    assert cal.folio(left.page) % 2 == 0
    assert gates.split_candidates(cal) == (("table", before.id, after.id), ("picture", left.id, right.id))
    report = gates.gate_splits(cal)
    assert report.status == "fail" and keys(report) == [after.id, right.id]
    assert [f.snippet for f in report.findings] == [gates.SPLIT_TABLE, gates.SPLIT_PICTURE]
    ruled = cal_for(b, fuse_ids=((before.id, after.id),), unfused_ids=(right.id,))
    assert gates.gate_splits(ruled).status == "pass" and ruled.fuse == {before.id: after.id} and ruled.unfused == {right.id}
    # On a page whose folio is odd, a picture at the outer edge is not half of a spread.
    shifted = cal_for(b, folio_offset=1)
    assert [k for k, _, _ in gates.split_candidates(shifted)] == ["table"]


def test_a_heading_that_says_the_table_goes_on_is_passed_over():
    b = BookBuilder()
    before = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    b.heading("Zorp Table (continued)")
    after = b.table([["2", "Snibbet"]])
    cal = cal_for(b)
    assert gates.split_candidates(cal) == (("table", before.id, after.id),)
    plain = BookBuilder()
    plain.table([["Roll", "Result"], ["1", "Zorp"]])
    plain.page_turn()
    plain.heading("Snibbet Table")
    plain.table([["2", "Snibbet"]])
    assert gates.split_candidates(cal_for(plain)) == ()


def test_a_fuse_ruling_on_blocks_that_are_not_two_tables_or_two_pictures_is_refused():
    import pytest

    from ttrpg_extract.calibration import CoherenceError

    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    prose = b.text(WRAPPED)
    other = b.table([["2", "Snibbet"]])
    with pytest.raises(CoherenceError):
        cal_for(b, fuse_ids=((table.id, prose.id),))
    with pytest.raises(CoherenceError):
        cal_for(b, fuse_ids=((table.id, other.id),), unfused_ids=(other.id,))
    with pytest.raises(CoherenceError):
        cal_for(b, unfused_ids=("#/tables/999",))
    assert cal_for(b, fuse_ids=((table.id, other.id),)).fuse == {table.id: other.id}



def test_splits_lists_a_part_whose_second_row_prints_the_header_again_but_not_a_data_row_that_shares_some_cells():
    """D109: fusing leaves out only a first row that is the header exactly. A
    part can print a title line again and then the header, or open a new
    section with its label and then the header; the second row is the
    header printed again. A data row that shares a few cells with the first
    part's first data row is not."""
    head = ["Hex", "Terrain", "Folk", "Market"]
    b = BookBuilder()
    first = b.table([head, ["0101", "Marsh", "Gribble", "3"], ["0102", "Hill", "Snibbet", "4"]])
    b.page_turn()
    section = b.table([["Quorl Reach", "Quorl Reach", "Quorl Reach", "Quorl Reach"], head, ["0201", "Marsh", "Zorp", "2"]])
    b.page_turn()
    data = b.table([head, ["0301", "Marsh", "Gribble", "5"], ["0302", "Fen", "Plonk", "1"]])
    book = b.build()
    cal = Calibration(book, profile_for(book).model_copy(update={"fuse_ids": ((first.id, section.id), (section.id, data.id))}))
    # The new section's label is kept as its first row and the header after it is listed;
    # the part that opens with the header exactly, then a data row sharing two of four cells, is not.
    assert gates.header_again(cal) == (section.id,)
    assert [f.key for f in gates.gate_splits(cal).findings] == [section.id]


def numbered(first, pages=4, strays=()):
    """A book whose pages print `first`, `first` + 1, ... at their foot; `strays` {page: number} print another."""
    b = BookBuilder()
    for page in range(1, pages + 1):
        if page > 1:
            b.page_turn()
        b.text("The vorl tumbles over the wend.")
        b.footer(str(dict(strays).get(page, first + page - 1)))
    return b


def test_folios_fails_where_the_margins_print_another_offset_than_the_profiles():
    b = numbered(-1 + 3)  # page 1 prints 2
    assert gates.printed_offset(b.build()) == (-1, 4, 4)
    report = gates.gate_folios(cal_for(b))
    assert (report.status, [(f.key, f.snippet) for f in report.findings]) == ("fail", [("folio_offset", "profile 0, printed -1")])
    assert gates.gate_folios(cal_for(b, folio_offset=-1)).status == "pass"


def test_folios_says_nothing_where_few_pages_print_a_number_or_they_disagree():
    few = gates.gate_folios(cal_for(numbered(5, pages=2)))
    assert (few.status, few.checked, few.findings) == ("pass", 0, ()) and "not checkable" in few.note
    split = numbered(1, pages=6, strays={2: 77, 4: 91})
    assert gates.printed_offset(split.build()) == (None, 4, 6)
    one_wrong = numbered(1, pages=6, strays={2: 77})
    assert gates.printed_offset(one_wrong.build()) == (0, 5, 6)


def test_a_block_over_a_paragraph_that_breaks_off_is_listed():
    def page(end, left=72.0):
        b = BookBuilder()
        b.add("A roller who vaults a gribble wall lands on the far side unless the" + end, bbox=BBox(x0=72, top=100, x1=540, bottom=140))
        over = b.add("VAULTING wall is higher than the roller.", bbox=BBox(x0=left, top=84, x1=300, bottom=153))
        return over, gates.gate_strays(cal_for(b))

    over, report = page("")
    assert report.status == "fail" and keys(report) == [over.id] and report.findings[0].snippet == gates.STRAY
    assert page(" wall is wet.")[1].status == "pass"
    assert page("", left=200.0)[1].status == "pass"
