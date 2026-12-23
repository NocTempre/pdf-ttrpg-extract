"""The source document: the flow as one Markdown file, 1:1 under the owner's
ruling (D100), with a metadata line before each entry and a manifest of what
is not printed; and the checks that read it back."""

from __future__ import annotations

import dataclasses
import json
import pytest

from synth import PAGE_H, BookBuilder, profile_for

from ttrpg_extract import audit, gates, sourcedoc, srd
from ttrpg_extract.calibration import Calibration, CoherenceError
from ttrpg_extract.models import BBox, BlockOverride

BROKEN = "A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the"
GOES_ON = "others to come over, each in turn and none before the one who leads the file."
DOT = "�"
RUNNING = "Sold to a synthetic reader, order no"
PROSE_AFTER = "A roller who vaults a gribble wall lands on the far side."
PAGES = (
    "Vaulting lets a roller hop over a low gribble wall.",
    "A walker may tumble past one snibbet in each round.",
    "The brindle leap carries a roller across a narrow ditch.",
    "Quorling is the trade of the folk of the salt marsh.",
)
WORDS = ("roller", "gribble", "zorps", "Glimmer", "Snibbet", "Quorl", "Brindlewick", "Torch")


def page_of_everything():
    """A page that holds what each of the four rulings is about, a picture
    with lettering inside it, and a second page that an outline calls names."""
    b = BookBuilder()
    footer = b.footer("Glimmer Press 12")
    heading = b.heading("Torch Hop")
    first = b.text(BROKEN)
    b.column_turn()
    second = b.text(GOES_ON)
    leaders = b.text(f"Hop cost: {DOT * 6} 3 zorps")
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    picture = b.add("", "picture", height=60.0)
    letters = b.add("Brindlewick on a banner", "text", height=11.0, parent_id=picture.id)
    caption = b.caption("Snibbet at the wall", parent=picture)
    b.page_turn()
    credits_head = b.heading("Credits")
    names = b.text("Quorl Brannoc, Tessaly Vey, and the folk of the salt marsh.")
    late_picture = b.add("", "picture", height=60.0)
    book = b.build()
    cal = Calibration(book, profile_for(book, leader_run=5))
    unread = {credits_head.id: "names", names.id: "names"}
    blocks = dict(footer=footer, heading=heading, first=first, second=second, leaders=leaders, table=table, picture=picture, letters=letters, caption=caption, credits_head=credits_head, names=names, late_picture=late_picture)
    return cal, unread, blocks


def made(tmp_path):
    cal, unread, blocks = page_of_everything()
    source = sourcedoc.make(cal, unread, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out, title="synth: source document")
    return cal, source, out, blocks


def test_each_ruling_of_d100_on_one_page(tmp_path):
    cal, source, out, x = made(tmp_path)
    by_first = {e.ids[0]: e for e in source.entries}
    # (3) A paragraph broken at a column is one entry, under its first block, naming both.
    paragraph = by_first[x["first"].id]
    assert paragraph.ids == (x["first"].id, x["second"].id) and x["second"].id not in by_first
    assert paragraph.node.text == f"{BROKEN} {GOES_ON}" and paragraph.repairs == (("join", 1),)
    # (4) The text is printed as repaired, and the repair is named.
    row = by_first[x["leaders"].id]
    assert row.node.text == "Hop cost: 3 zorps" and row.repairs == (("leader_run", 1),) and row.marks == 0
    # (1) Furniture is beside the file with page and box and no words; (2) so is what the outline leaves unread.
    listed = {item.block_id: item for item in source.listed}
    assert listed[x["footer"].id].reason == sourcedoc.FURNITURE and listed[x["footer"].id].box[1] == PAGE_H - 36.0
    assert listed[x["credits_head"].id].reason == listed[x["names"].id].reason == "names"
    # A picture inside an unread part goes with it; a picture of the flow is an entry, its lettering named and not printed.
    assert listed[x["late_picture"].id].reason == "names"
    picture = by_first[x["picture"].id]
    assert picture.kind == "picture" and picture.lettering == (x["letters"].id,) and picture.node is None
    assert [e.ids[0] for e in source.entries] == [x[k].id for k in ("heading", "first", "leaders", "table", "picture", "caption")]
    text = out.read_text(encoding="utf-8")
    assert "Brindlewick on a banner" not in text and "Quorl" not in text and "Glimmer" not in text
    assert f"{sourcedoc.meta_line(paragraph)}\n{BROKEN} {GOES_ON}" in text and f"{sourcedoc.meta_line(picture)}\n{sourcedoc.PICTURE}" in text
    m = sourcedoc.meta(paragraph)
    assert (m["id"], m["kind"], m["holds"], m["repairs"]) == (x["first"].id, "text", [x["second"].id], {"join": 1})
    assert sourcedoc.meta(picture)["lettering"] == [x["letters"].id] and sourcedoc.meta(picture)["blocks"][1]["lettering"] is True
    assert text.startswith(f"# synth: source document\n\n<!-- source-document v={sourcedoc.VERSION} book=synth extraction={cal.book.extraction_id} outline=synthetic profile=")


def test_the_file_reads_back_and_every_block_is_held_once(tmp_path):
    cal, source, out, x = made(tmp_path)
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.same == found.entries == found.read == len(source.entries) == 6
    assert (found.total, found.accounted, found.missing, found.doubled) == (len(cal.book.blocks), len(cal.book.blocks), (), ())
    # Every block of text an entry names is found again in its words: the table's cells too, and the repaired row loosely or exactly.
    assert found.blocks_compared == 6 and found.not_found == () and found.found_exact + found.found_loose == 6
    assert found.purchaser is None  # this book has no purchaser's line to look for
    head, entries = sourcedoc.read(out)
    assert head["book"] == "synth" and head["extraction"] == cal.book.extraction_id
    assert entries[1][0]["holds"] == [x["second"].id] and entries[1][0]["folio"] == cal.folio(1)


def test_a_lost_entry_a_wrong_id_and_lost_words_are_each_found(tmp_path):
    cal, source, out, x = made(tmp_path)
    whole = out.read_text(encoding="utf-8")
    out.write_text(whole.replace(f"\n\n{sourcedoc.meta_line(source.entries[2])}\n{sourcedoc.body_of(source.entries[2])}", ""), encoding="utf-8")
    lost = sourcedoc.check(cal, source, out)
    assert not lost.clean and lost.read == 5 and lost.first_wrong == x["leaders"].id
    out.write_text(whole.replace(f'"id":"{x["table"].id}"', '"id":"#/tables/999"', 1), encoding="utf-8")
    wrong = sourcedoc.check(cal, source, out)
    assert not wrong.clean and wrong.first_wrong == x["table"].id
    # An entry that names a block whose words it does not hold: the count by id passes, the extraction's text does not.
    entries = list(source.entries)
    paragraph = entries[1]
    entries[1] = dataclasses.replace(paragraph, node=dataclasses.replace(paragraph.node, text=BROKEN))
    short = dataclasses.replace(source, entries=tuple(entries))
    sourcedoc.write(short, out)
    found = sourcedoc.check(cal, short, out)
    assert not found.clean and found.not_found == (x["second"].id,) and found.missing == ()


def test_a_block_that_holds_a_purchasers_line_is_beside_the_file_and_the_file_is_searched(tmp_path):
    b = BookBuilder()
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PAGES[n])
        b.add(f"{RUNNING} {n}", "page_footer", furniture=True, bbox=place)
    merged = b.text(f"The last line of the page. {RUNNING} 77")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    assert {i.block_id: i.reason for i in source.listed}[merged.id] == gates.STAMP_LINE
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.purchaser == 0
    out.write_text(out.read_text(encoding="utf-8") + f"\n{RUNNING} 3\n", encoding="utf-8")
    assert sourcedoc.check(cal, source, out).purchaser == 1 and not sourcedoc.check(cal, source, out).clean


def test_the_report_and_the_manifest_hold_no_word_of_the_book(tmp_path):
    cal, source, out, x = made(tmp_path)
    found = sourcedoc.check(cal, source, out)
    report = sourcedoc.render(source, found)
    manifest = json.dumps(sourcedoc.manifest(source, found))
    for word in WORDS:
        assert word not in report and word not in manifest
    assert "accounted   " in report and f"{len(cal.book.blocks)} of {len(cal.book.blocks)} block(s) once" in report
    assert "1 join, 1 leader_run" in report and "not done    tags only as the stores hold them" in report
    assert json.loads(manifest)["check"]["clean"] is True


def test_the_srd_composition_is_what_the_entries_print():
    cal, unread, x = page_of_everything()
    source = sourcedoc.make(cal, unread)
    mended = srd.mend(cal, srd.compose(cal, unread))
    assert [e.node.text or e.node.rows for e in source.entries if e.node] == [n.text or n.rows for n in mended.comp.nodes]


def test_a_symbol_printed_as_a_sign_inside_a_cell_is_still_found_against_the_extraction(tmp_path):
    b = BookBuilder()
    table = b.table([["Roll", "Result"], ["1", "Zorp \ue003 if hopping"]])
    book = b.build()
    cal = Calibration(book, profile_for(book, glyph_signs={"U+E003": "◆"}))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    entry = source.entries[0]
    assert entry.node.rows[1] == ("1", "Zorp ◆ if hopping") and entry.repairs == (("glyph_signs", 1),)
    found = sourcedoc.check(cal, source, out)
    assert found.clean and (found.found_exact, found.found_loose, found.not_found) == (0, 1, ())
    assert table.id == entry.ids[0]


def test_a_ligature_decoded_to_one_letter_is_written_out_in_text_tables_and_headings(tmp_path):
    b = BookBuilder()
    b.heading("Vorl A\u01a9acks")
    body = b.text("A vorl a\u01a9acks with its wend, and a tarrow is di\u01aferent.")
    table = b.table([["Roll", "E\u01afect"], ["1", "No a\u01a9ack"]])
    book = b.build()
    cal = Calibration(book, profile_for(book, glyph_letters={"U+01A9": "tt", "U+01AF": "ff"}))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    text = out.read_text(encoding="utf-8")
    assert "\u01a9" not in text and "\u01af" not in text and "Vorl Attacks" in text and "A vorl attacks" in text
    entries = {e.ids[0]: e for e in source.entries}
    assert entries[table.id].node.rows == (("Roll", "Effect"), ("1", "No attack")) and entries[body.id].repairs == (("glyph_letters", 2),)
    assert sourcedoc.block_record(cal, body.id, node=entries[body.id].node)["values"] == {"glyph_letters": 2, "code_points": {"U+01A9": 1, "U+01AF": 1}}
    found = sourcedoc.check(cal, source, out)
    assert found.clean and (found.found_exact, found.found_loose, found.not_found) == (0, 3, ())


def test_a_purchasers_line_the_markdown_escaping_changes_is_still_found_in_the_file(tmp_path):
    stamp = "Sold to a_reader@example.test, order no"
    b = BookBuilder()
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PAGES[n])
        b.add(f"{stamp} {n}", "page_footer", furniture=True, bbox=place)
    book = b.build()
    cal = Calibration(book, profile_for(book))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    assert gates.stamp_lines(cal) and sourcedoc.check(cal, source, out).purchaser == 0
    # A writer that let the line through: the file holds it escaped (a\_reader), and it is found all the same.
    entries = list(source.entries)
    entries[0] = dataclasses.replace(entries[0], node=dataclasses.replace(entries[0].node, text=f"{entries[0].node.text} {stamp} 9"))
    leaky = dataclasses.replace(source, entries=tuple(entries))
    sourcedoc.write(leaky, out)
    assert "a\\_reader" in out.read_text(encoding="utf-8")
    assert sourcedoc.check(cal, leaky, out).purchaser == 1


def test_lettering_goes_with_the_picture_it_is_filed_under_even_when_that_picture_comes_after_it(tmp_path):
    b = BookBuilder()
    b.heading("Torch Hop")
    first = b.add("", "picture", height=60.0)
    # Reading order puts this lettering before its own picture, and after another one.
    letters = b.add("Brindlewick on a banner", "text", height=11.0, parent_id="#/pictures/3")
    own = b.add("", "picture", height=60.0)
    assert own.id == "#/pictures/3"
    skipped = b.add("", "picture", height=60.0)
    stray = b.add("Glimmer on a shield", "text", height=11.0, parent_id=skipped.id)
    b.text(PROSE_AFTER)
    book = b.build()
    ruling = profile_for(book, overrides=(BlockOverride(block_id=skipped.id, action="skip", reason="a border, not art"),))
    cal = Calibration(book, ruling)
    source = sourcedoc.make(cal)
    by_first = {e.ids[0]: e for e in source.entries}
    assert by_first[own.id].lettering == (letters.id,) and by_first[first.id].lettering == ()
    # Lettering of a picture that is not an entry is listed beside the file, never moved to another picture.
    listed = {x.block_id: x.reason for x in source.listed}
    assert listed[skipped.id] == sourcedoc.SKIP and listed[stray.id] == sourcedoc.LETTERING
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    assert sourcedoc.check(cal, source, out).clean


def test_every_field_of_a_metadata_line_is_read_back(tmp_path):
    cal, source, out, x = made(tmp_path)
    text = out.read_text(encoding="utf-8")
    line = sourcedoc.meta_line(source.entries[3])
    assert '"folio":' in line
    out.write_text(text.replace(line, line.replace('"folio":', '"folio":9')), encoding="utf-8")
    found = sourcedoc.check(cal, source, out)
    assert not found.clean and found.first_wrong == source.entries[3].ids[0]


def test_a_paragraph_that_goes_on_in_nothing_is_marked_unfinished_and_counted(tmp_path):
    b = BookBuilder()
    b.heading("Torch Hop")
    hanging = b.text(BROKEN)
    after = b.text(GOES_ON)
    book = b.build()
    cal = Calibration(book, profile_for(book, apart_ids=(after.id,)))  # a person ruled that the two do not join
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    entry = {e.ids[0]: e for e in source.entries}[hanging.id]
    assert entry.unfinished and source.mended.unfinished == (hanging.id,)
    assert sourcedoc.meta(entry)["unfinished"] is True and '"unfinished":true' in sourcedoc.meta_line(entry)
    found = sourcedoc.check(cal, source, out)
    assert found.clean and "not mended  1 paragraph(s) end with no sentence end" in sourcedoc.render(source, found)


def test_entries_written_out_of_the_mended_order_are_found(tmp_path):
    cal, source, out, x = made(tmp_path)
    e = list(source.entries)
    e[2], e[3] = e[3], e[2]
    swapped = dataclasses.replace(source, entries=tuple(e))
    sourcedoc.write(swapped, out)
    found = sourcedoc.check(cal, swapped, out)
    assert found.same == found.entries and not found.in_order and not found.clean
    assert "order       the printed entries do not stand" in sourcedoc.render(swapped, found)


def test_the_profiles_rulings_travel_with_the_entries_and_the_manifest_holds_them_in_full(tmp_path):
    b = BookBuilder()
    head = b.heading("Torch Hop")
    first = b.text(BROKEN)
    table = b.table([["Roll", "Result"], ["1", "Zorp"]])
    goes_on = b.text(GOES_ON)
    label = b.text("Gribble wall:")
    stamp = b.text("Glimmer Press")
    book = b.build()
    profile = profile_for(
        book,
        join_ids=((first.id, goes_on.id),),
        apart_ids=(label.id,),
        furniture_ids=(stamp.id,),
        overrides=(BlockOverride(block_id=head.id, action="body", reason="a run-in label read as a heading"),),
    )
    cal = Calibration(book, profile)
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    by_first = {e.ids[0]: e for e in source.entries}
    assert by_first[head.id].fixes == ("override:body",)
    assert by_first[first.id].ids == (first.id, goes_on.id) and by_first[first.id].fixes == (f"join_ids@{goes_on.id}",)
    assert by_first[label.id].fixes == ("apart_ids",)
    assert {x.block_id: x.fixes for x in source.listed}[stamp.id] == ({"ruling": "furniture_ids"},)
    # Each ruling is on the record of the block it names, whole: the override with its reason, the ruled join with its first block.
    reason = {"ruling": "override", "action": "body", "reason": "a run-in label read as a heading"}
    assert sourcedoc.meta(by_first[head.id])["blocks"][0]["fixes"] == [reason]
    second = sourcedoc.meta(by_first[first.id])["blocks"][1]
    assert second["id"] == goes_on.id and second["fixes"] == [{"ruling": "join_ids", "first": first.id}]
    # The joined block says what it goes on from, by what, what they are apart by, and the printed block it passed over.
    assert second["joined"] == {"to": first.id, "by": "join_ids", "across": "line", "over": [table.id]}
    assert sourcedoc.meta(by_first[first.id])["repairs"] == {"join_ids": 1}
    text = out.read_text(encoding="utf-8")
    found = sourcedoc.check(cal, source, out)
    assert found.clean and (found.rulings, found.rulings_carried) == (4, 4) and (found.joins, found.joins_carried) == (1, 1)
    m = sourcedoc.manifest(source, found)
    assert m["rulings"]["overrides"] == [{"block": head.id, "action": "body", "reason": "a run-in label read as a heading", "at": f"entry {head.id}"}]
    assert m["rulings"]["join_ids"] == [{"first": first.id, "second": goes_on.id, "joined": True, "at": f"entry {first.id}"}]
    assert m["rulings"]["furniture_ids"] == [{"block": stamp.id, "at": "listed furniture"}]
    assert {"id": stamp.id, "fixes": [{"ruling": "furniture_ids"}]}.items() <= next(r for r in m["listed"] if r["id"] == stamp.id).items()
    # A ruling the file does not carry is found, and so is one whose reason the file changed.
    line = sourcedoc.meta_line(by_first[head.id])
    out.write_text(text.replace(line, line.replace(',"fixes":[{"ruling":"override","action":"body","reason":"a run-in label read as a heading"}]', "")), encoding="utf-8")
    lost = sourcedoc.check(cal, source, out)
    assert not lost.clean and lost.rulings_not_carried == (head.id,)
    out.write_text(text.replace(line, line.replace("a run-in label read as a heading", "a heading")), encoding="utf-8")
    changed = sourcedoc.check(cal, source, out)
    assert not changed.clean and changed.rulings_not_carried == (head.id,)
    # A join the record says the rule made, where the profile made it, is found.
    joined = sourcedoc.meta_line(by_first[first.id])
    out.write_text(text.replace(joined, joined.replace('"by":"join_ids"', '"by":"rule"')), encoding="utf-8")
    assert sourcedoc.check(cal, source, out).joins_wrong == (goes_on.id,)


def test_a_picture_on_a_page_the_profile_rules_unread_carries_the_ruling_on_its_row(tmp_path):
    b = BookBuilder()
    b.heading("Torch Hop")
    b.text(PAGES[0])
    b.page_turn()
    names = b.text("Quorl Brannoc, Tessaly Vey, and the folk of the salt marsh.")
    picture = b.add("", "picture", height=60.0)
    letters = b.add("Brindlewick on a banner", "text", height=11.0, parent_id=picture.id)
    book = b.build()
    cal = Calibration(book, profile_for(book, unread_pages={2: "names"}))
    unread = {x.id: "names" for x in cal.flow if x.page == 2}  # as the command builds it with no outline
    source = sourcedoc.make(cal, unread)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    rows = {x.block_id: x for x in source.listed}
    assert rows[names.id].fixes == rows[picture.id].fixes == rows[letters.id].fixes == ({"ruling": "unread_pages", "page": 2, "kind": "names"},)
    assert rows[picture.id].reason == "names"
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.rulings == found.rulings_carried == 3


def test_a_table_is_written_as_a_csv_file_the_entry_links_and_is_read_back_from_it(tmp_path):
    cal, source, out, x = made(tmp_path)
    table = {e.ids[0]: e for e in source.entries}[x["table"].id]
    name = x["table"].id.removeprefix("#/")
    assert table.asset == {"file": f"assets/{name}.csv", "rows": 2, "sha256": sourcedoc._digest("Roll,Result\n1,Zorp\n")}
    text = out.read_text(encoding="utf-8")
    assert f"\n[table](assets/{name}.csv)\n" in text and "| Roll |" not in text
    held = out.parent / "assets" / f"{name}.csv"
    assert held.read_text(encoding="utf-8") == "Roll,Result\n1,Zorp\n"
    found = sourcedoc.check(cal, source, out)
    assert found.clean and (found.tables, found.tables_back, found.stray_files) == (1, 1, ())
    # A cell changed in the file is found, and so is a file no entry links.
    held.write_text("Roll,Result\n1,Snibbet\n", encoding="utf-8")
    changed = sourcedoc.check(cal, source, out)
    assert not changed.clean and changed.tables_back == 0 and changed.first_wrong == x["table"].id
    sourcedoc.write(source, out)
    (out.parent / "assets" / "tables" / "999.csv").write_text("a,b\n", encoding="utf-8")
    stray = sourcedoc.check(cal, source, out)
    assert not stray.clean and stray.stray_files == ("assets/tables/999.csv",)
    # Writing again takes away a file of an earlier run that no entry links.
    sourcedoc.write(source, out)
    assert sourcedoc.check(cal, source, out).clean


def test_a_purchasers_line_in_a_table_file_is_found(tmp_path):
    b = BookBuilder()
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    for n in range(4):
        if n:
            b.page_turn()
        b.text(PAGES[n])
        b.add(f"{RUNNING} {n}", "page_footer", furniture=True, bbox=place)
    b.table([["Roll", "Result"], ["1", "Zorp"]])
    book = b.build()
    cal = Calibration(book, profile_for(book))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    assert sourcedoc.check(cal, source, out).purchaser == 0
    held = out.parent / str(source.entries[-1].asset["file"])
    held.write_text(held.read_text(encoding="utf-8") + f"2,{RUNNING} 3\n", encoding="utf-8")
    assert sourcedoc.check(cal, source, out).purchaser == 1


def test_each_block_of_a_joined_entry_carries_its_own_record(tmp_path):
    cal, source, out, x = made(tmp_path)
    paragraph = {e.ids[0]: e for e in source.entries}[x["first"].id]
    first, second = sourcedoc.meta(paragraph)["blocks"]
    assert first["id"] == x["first"].id and "joined" not in first and first["page"] == x["first"].page
    assert first["spans"] == [list(sourcedoc._box(s)) for s in x["first"].spans]
    # The rule joined the two across a column; nothing printed stands between them.
    assert second["joined"] == {"to": x["first"].id, "by": "rule", "across": "column", "over": []}
    # The leader row's record says what the profile's value did to its text.
    row = {e.ids[0]: e for e in source.entries}[x["leaders"].id]
    assert sourcedoc.meta(row)["blocks"][0]["values"] == {"leader_run": 1}


def test_a_blocks_record_names_the_code_points_the_profile_reads(tmp_path):
    b = BookBuilder()
    b.text("Zorp \ue003 if hopping, and \ue003 again.")
    book = b.build()
    cal = Calibration(book, profile_for(book, glyph_signs={"U+E003": "◆"}))
    source = sourcedoc.make(cal)
    record = sourcedoc.meta(source.entries[0])["blocks"][0]
    assert record["values"] == {"glyph_signs": 2, "code_points": {"U+E003": 2}}
    assert sourcedoc.meta(source.entries[0])["repairs"] == {"glyph_signs": 2}


def test_a_metadata_line_holds_no_close_of_the_comment(tmp_path):
    b = BookBuilder()
    head = b.heading("Torch Hop")
    b.text(PROSE_AFTER)
    book = b.build()
    cal = Calibration(book, profile_for(book, overrides=(BlockOverride(block_id=head.id, action="body", reason="a label --> read as a heading"),)))
    source = sourcedoc.make(cal)
    out = tmp_path / "synth.md"
    sourcedoc.write(source, out)
    line = sourcedoc.meta_line(source.entries[0])
    assert "-->" not in line[:-3] and sourcedoc.parse_meta(line)["blocks"][0]["fixes"][0]["reason"] == "a label --> read as a heading"
    assert sourcedoc.check(cal, source, out).clean


def test_a_picture_links_its_crop_and_one_without_says_why(tmp_path):
    from ttrpg_extract import pictures

    cal, source, out, x = made(tmp_path)
    folder = out.parent / "assets" / "pictures"
    folder.mkdir(parents=True)
    rel = pictures.file_of(x["picture"].id)
    (out.parent / rel).write_bytes(b"synthetic crop")
    shot = pictures.Picture(x["picture"].id, rel, sha256=pictures._digest(b"synthetic crop"), px=(10, 20), dpi=pictures.DPI)
    gone = pictures.Picture(x["late_picture"].id, None, "no crop: synthetic")
    pictures.store(out.parent, cal.book.extraction_id, [shot, gone])
    source = sourcedoc.with_pictures(source, {p.block_id: p.asset() for p in (shot,)})
    sourcedoc.write(source, out)
    text = out.read_text(encoding="utf-8")
    entry = {e.ids[0]: e for e in source.entries}[x["picture"].id]
    assert f"{sourcedoc.meta_line(entry)}\n![picture]({rel})\n" in text and sourcedoc.meta(entry)["asset"]["px"] == [10, 20]
    found = sourcedoc.check(cal, source, out)
    assert found.clean and (found.pictures, found.pictures_back) == (1, 1)
    # A changed crop is found; a crop the record holds that no entry links is not stray, one it does not hold is.
    (out.parent / rel).write_bytes(b"another crop")
    assert not sourcedoc.check(cal, source, out).clean
    (out.parent / rel).write_bytes(b"synthetic crop")
    unlinked = sourcedoc.with_pictures(source, {x["picture"].id: {"file": None, "why": "no image: synthetic"}})
    sourcedoc.write(unlinked, out)
    kept = sourcedoc.check(cal, unlinked, out)
    assert kept.clean and kept.no_image == {"no image: synthetic": 1} and kept.stray_files == ()
    assert f"\n{sourcedoc.PICTURE}\n" in out.read_text(encoding="utf-8")
    (folder / "999.png").write_bytes(b"x")
    assert sourcedoc.check(cal, unlinked, out).stray_files == ("assets/pictures/999.png",)


def test_a_table_the_profile_fuses_across_page_turns_is_one_entry_and_one_file(tmp_path):
    b = BookBuilder()
    b.text(PAGES[0])
    one = b.table([["Roll", "Result"], ["1", "Zorp"], ["2", "Snibbet"]])
    b.page_turn()
    b.heading("Zorp Table (continued)")
    two = b.table([["Roll", "Result"], ["3", "Quorl"]])
    b.page_turn()
    three = b.table([["4", "Brindlewick"]])
    b.text(PAGES[1])
    book = b.build()
    ruled = profile_for(book).model_copy(update={"fuse_ids": ((one.id, two.id), (two.id, three.id))})
    cal = Calibration(book, ruled)
    source = sourcedoc.make(cal, {}, made_from={"profile": sourcedoc.profile_digest(cal)})
    assert source.fused == ((one.id, two.id), (two.id, three.id))
    table = {e.ids[0]: e for e in source.entries}[one.id]
    assert table.ids == (one.id, two.id, three.id) and two.id not in {e.ids[0] for e in source.entries}
    assert table.node.rows == (("Roll", "Result"), ("1", "Zorp"), ("2", "Snibbet"), ("3", "Quorl"), ("4", "Brindlewick"))
    assert table.asset["parts"] == [
        {"id": one.id, "rows": [0, 3]},
        {"id": two.id, "header_repeated": True, "rows": [3, 4]},
        {"id": three.id, "rows": [4, 5]},
    ]
    records = {r["id"]: r for r in sourcedoc.meta(table)["blocks"]}
    heading = [e for e in source.entries if e.kind != "table" and e.ids[0] != one.id and "Zorp" in (e.node.text if e.node else "")][0]
    assert records[two.id]["joined"] == {"to": one.id, "by": "fuse_ids", "across": "page", "over": [heading.ids[0]]}
    assert records[three.id]["joined"] == {"to": two.id, "by": "fuse_ids", "across": "page", "over": []}
    assert records[two.id]["fixes"] == [{"ruling": "fuse_ids", "first": one.id}]
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out)
    assert (out.parent / table.asset["file"]).read_text(encoding="utf-8") == "Roll,Result\n1,Zorp\n2,Snibbet\n3,Quorl\n4,Brindlewick\n"
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.fused == {"table": 2} and found.fuses == 2 and found.not_found == ()
    assert found.joins == found.joins_carried and found.rulings == found.rulings_carried
    assert source.rulings["fuse_ids"][0] == {"first": one.id, "second": two.id, "fused": True, "at": f"entry {one.id}"}
    # A record that drops the fuse is found.
    text = out.read_text(encoding="utf-8")
    out.write_text(text.replace('"by":"fuse_ids"', '"by":"rule"', 1), encoding="utf-8")
    assert not sourcedoc.check(cal, source, out).clean


def test_a_part_ruled_its_own_carries_the_ruling_and_a_fuse_onto_a_listed_part_fuses_nothing(tmp_path):
    b = BookBuilder()
    one = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.page_turn()
    two = b.table([["Snibbet", "Cost"], ["Hop", "3"]])
    b.page_turn()
    names = b.table([["Quorl", "Vey"]])
    book = b.build()
    ruled = profile_for(book).model_copy(update={"unfused_ids": (two.id,), "fuse_ids": ((two.id, names.id),)})
    cal = Calibration(book, ruled)
    source = sourcedoc.make(cal, {names.id: "names"}, made_from={"profile": sourcedoc.profile_digest(cal)})
    assert source.fused == () and len([e for e in source.entries if e.kind == "table"]) == 2
    rec = {r["id"]: r for e in source.entries for r in sourcedoc.meta(e)["blocks"]}
    assert rec[two.id]["fixes"] == [{"ruling": "unfused_ids"}] and "joined" not in rec[two.id]
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out)
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.fuses == 1 and found.fused == {}
    assert source.rulings["fuse_ids"][0]["fused"] is False and source.rulings["unfused_ids"] == [{"block": two.id, "at": f"entry {two.id}"}]
    assert "fused       0 of 1 pair(s)" in sourcedoc.render(source, found)


def test_a_table_too_wide_for_the_page_is_fused_row_by_row_with_its_labels_once(tmp_path):
    b = BookBuilder()
    one = b.table([["Goods", "Apaj", "Brin"], ["Salt", "+1", "-1"], ["Silk", "+2"]])
    b.page_turn()
    two = b.table([["Goods", "Cajaz", "Dorn"], ["Salt", "+3", "+0"], ["Silk", "-2", "+4"]])
    b.page_turn()
    three = b.table([["Goods", "Eldo"], ["Salt", "-3"], ["Silk", "+1"]])
    b.text(PAGES[1])
    book = b.build()
    ruled = profile_for(book).model_copy(update={"fuse_wide_ids": ((one.id, two.id), (two.id, three.id))})
    cal = Calibration(book, ruled)
    source = sourcedoc.make(cal, {}, made_from={"profile": sourcedoc.profile_digest(cal)})
    table = {e.ids[0]: e for e in source.entries}[one.id]
    assert table.ids == (one.id, two.id, three.id)
    assert table.node.rows == (
        ("Goods", "Apaj", "Brin", "Cajaz", "Dorn", "Eldo"),
        ("Salt", "+1", "-1", "+3", "+0", "-3"),
        ("Silk", "+2", "", "-2", "+4", "+1"),
    )
    assert table.asset["parts"] == [
        {"id": one.id, "columns": [0, 3], "widths": [3, 3, 2]},
        {"id": two.id, "key_columns": 1, "columns": [3, 5]},
        {"id": three.id, "key_columns": 1, "columns": [5, 6]},
    ]
    assert {r["id"]: r for r in sourcedoc.meta(table)["blocks"]}[two.id]["joined"]["by"] == "fuse_wide_ids"
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out)
    found = sourcedoc.check(cal, source, out)
    assert found.clean and found.not_found == () and found.found_exact == 4 and found.fused == {"wide table": 2} and found.fuses == 2
    # A part with another number of rows is not fused by columns.
    c = BookBuilder()
    first = c.table([["Goods", "Apaj"], ["Salt", "+1"]])
    c.page_turn()
    longer = c.table([["Goods", "Cajaz"], ["Salt", "+3"], ["Silk", "-2"]])
    lbook = c.build()
    lcal = Calibration(lbook, profile_for(lbook).model_copy(update={"fuse_wide_ids": ((first.id, longer.id),)}))
    assert sourcedoc.make(lcal, {}).fused == ()


def test_a_part_that_prints_the_header_again_in_other_words_is_listed_until_its_rows_are_ruled(tmp_path):
    b = BookBuilder()
    b.text(PAGES[0])
    one = b.table([["", "Zorp Units", "Zorp Units"], ["Unit", "Move", "Cost"], ["Gribble", "6", "40"]])
    b.page_turn()
    two = b.table([["Zorp Units", "Zorp Units", ""], ["Unit", "Move", "Cost"], ["Snibbet", "3", "15"]])
    b.text(PAGES[1])
    book = b.build()
    fused = profile_for(book).model_copy(update={"fuse_ids": ((one.id, two.id),)})
    cal = Calibration(book, fused)
    assert gates.header_again(cal) == (two.id,)
    report = gates.gate_splits(cal)
    assert [(f.key, f.snippet) for f in report.findings] == [(two.id, gates.SPLIT_HEADER)]
    # Fused as it stands, the header printed again stands inside the table.
    table = {e.ids[0]: e for e in sourcedoc.make(cal, {}).entries}[one.id]
    assert len(table.node.rows) == 6 and table.asset["parts"][1] == {"id": two.id, "rows": [3, 6]}
    # Ruled, its two rows are left out and kept on the part, and the check finds each block whole.
    ruled = Calibration(book, fused.model_copy(update={"fuse_header_rows": ((two.id, 2),)}))
    assert gates.gate_splits(ruled).status == "pass"
    source = sourcedoc.make(ruled, {}, made_from={"profile": sourcedoc.profile_digest(ruled)})
    table = {e.ids[0]: e for e in source.entries}[one.id]
    assert table.node.rows == (("", "Zorp Units", "Zorp Units"), ("Unit", "Move", "Cost"), ("Gribble", "6", "40"), ("Snibbet", "3", "15"))
    assert table.asset["parts"][1] == {"id": two.id, "header_rows": [["Zorp Units", "Zorp Units", ""], ["Unit", "Move", "Cost"]], "rows": [3, 4]}
    records = {r["id"]: r for r in sourcedoc.meta(table)["blocks"]}
    assert {"ruling": "fuse_header_rows", "rows": 2} in records[two.id]["fixes"]
    assert source.rulings["fuse_header_rows"] == [{"block": two.id, "rows": 2, "at": f"entry {one.id}"}]
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out)
    found = sourcedoc.check(ruled, source, out)
    assert found.clean and found.found_exact == found.blocks_compared == 4 and found.not_found == () and found.rulings == found.rulings_carried
    # 0: read, and the part opens with rows of the table; nothing is left out.
    none = Calibration(book, fused.model_copy(update={"fuse_header_rows": ((two.id, 0),)}))
    assert gates.gate_splits(none).status == "pass"
    assert len({e.ids[0]: e for e in sourcedoc.make(none, {}).entries}[one.id].node.rows) == 6
    # A part that is not the part after a turn of a table fused by rows, or as many rows as it holds, is refused.
    with pytest.raises(CoherenceError):
        Calibration(book, fused.model_copy(update={"fuse_header_rows": ((one.id, 1),)}))
    with pytest.raises(CoherenceError):
        Calibration(book, fused.model_copy(update={"fuse_header_rows": ((two.id, 3),)}))
    # A part that opens with rows of the table, or with the header row as the first part prints it, is not listed.
    c = BookBuilder()
    head = c.table([["Roll", "Result"], ["1", "Zorp"]])
    c.page_turn()
    rows = c.table([["2", "Snibbet"], ["3", "Quorl"]])
    c.page_turn()
    again = c.table([["Roll", "Result"], ["4", "Gribble"]])
    plain = c.build()
    assert gates.header_again(Calibration(plain, profile_for(plain).model_copy(update={"fuse_ids": ((head.id, rows.id), (rows.id, again.id))}))) == ()


def test_every_block_of_the_extraction_has_a_place_for_the_run_s_audit():
    b = BookBuilder()
    b.text(PAGES[0])
    one = b.table([["Roll", "Result"], ["1", "Zorp"]])
    b.footer("Invented Press")
    b.page_turn()
    two = b.table([["2", "Snibbet"], ["3", "Quorl"]])
    book = b.build()
    cal = Calibration(book, profile_for(book).model_copy(update={"fuse_ids": ((one.id, two.id),)}))
    placed = sourcedoc.placed(sourcedoc.make(cal, {}))
    assert set(placed) == {x.id for x in book.blocks}
    assert placed[one.id].state == placed[two.id].state == "source:table"
    assert placed[two.id].owner == f"entry {one.id}, block 2 of 2"
    assert any(tag.startswith("ruling fuse_ids") for tag in (*placed[one.id].tags, *placed[two.id].tags))
    assert {p.state for p in placed.values()} <= set(audit.SOURCE_STATES)


def test_a_table_read_upright_is_counted_and_its_cells_said_to_be_unchecked(tmp_path):
    cal, unread, x = page_of_everything()
    turned = Calibration(cal.book, cal.profile, {x["table"].id: 270})
    source = sourcedoc.make(turned, unread, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(turned)})
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out, title="synth: source document")
    found = sourcedoc.check(turned, source, out)
    (table,) = [e for e in source.entries if e.kind == "table"]
    assert table.asset["turned"] == 270 and found.tables_back == 1, "the upright grid is what is written and read back"
    assert not found.not_found
    assert "turned      1 table(s) and picture(s) printed turned on the page, read upright" in sourcedoc.render(source, found)
    assert "the cells of 1 table(s) are the extraction's, read off a turned page, and are not checked against the page" in sourcedoc.render(source, found)


def test_a_split_row_is_written_as_its_printed_rows_and_its_ruling_is_carried(tmp_path):
    from ttrpg_extract.models import RowSplit

    b = BookBuilder()
    b.text(PAGES[0])
    t = b.table([["Roll", "Result"], ["1 2", "Zorp Snibbet"], ["3", "Quorl"]])
    book = b.build()
    plain = profile_for(book)
    cal = Calibration(book, plain.model_copy(update={"split_rows": (RowSplit(block_id=t.id, cells=((1, 0, (1, 1)), (1, 1, (1, 1)))),)}))
    source = sourcedoc.make(cal, {}, made_from={"outline": "synthetic", "profile": sourcedoc.profile_digest(cal)})
    out = tmp_path / "source" / "synth.md"
    sourcedoc.write(source, out, title="synth: source document")
    found = sourcedoc.check(cal, source, out)
    (table,) = [e for e in source.entries if e.kind == "table"]
    assert table.node.rows == (("Roll", "Result"), ("1", "Zorp"), ("2", "Snibbet"), ("3", "Quorl"))
    assert not found.not_found and found.tables_back == 1 and not found.rulings_not_carried
    assert "split rows  1 row(s) of the extraction's tables read as the 2 printed rows they hold" in sourcedoc.render(source, found)
    assert sourcedoc.profile_digest(cal) != sourcedoc.profile_digest(Calibration(book, plain))
