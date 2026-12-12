"""Tests for the index writer. Synthetic books only."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract.calibration import Calibration
from ttrpg_extract.index import (
    CONTAINERS_FILE,
    ENTRIES_FILE,
    INSTANCES_FILE,
    MANIFEST_FILE,
    SQLITE_FILE,
    IdentityError,
    IndexInputError,
    ShrinkError,
    read_manifest,
    search,
    write_index,
)
from ttrpg_extract.models import Attachment, BlockOverride, Entry, Fingerprint, Instance


def make_book(offset: int = 0, book: str = "synth"):
    """Page 1: Zorbing, then Plumbing turning a column mid-sentence, with a
    callout. Page 2: Quilting turning a column after a full stop. Page 3: Glazing
    turning a page mid-sentence. Page 4: the rest of Glazing, and a use of Zorbing."""
    b = BookBuilder(book)
    b.heading("Zorbing")
    a1 = b.text("Zorbing lets a hero roll inside a sphere.")
    a2 = b.text("The roll covers twice the usual pace.")
    b.heading("Plumbing")
    c1 = b.text("Plumbing lets a hero carry water across a long")
    b.column_turn()
    c2 = b.text("distance without spilling any of it.")
    d1 = b.text("Example: a hero plumbs a moat.")
    b.page_turn()
    b.heading("Quilting")
    e1 = b.text("Quilting is the craft of stitching.")
    b.column_turn()
    e2 = b.text("A Quilted cloak resists the cold.")
    b.page_turn()
    b.heading("Glazing")
    f1 = b.text("Glazing seals a pot against leaks and")
    b.page_turn()
    f2 = b.text("cracks for the season.")
    g1 = b.text("Zorbing is also used when crossing ice.")
    bb = b.build()
    cal = Calibration(bb, profile_for(bb, folio_offset=offset))
    return cal, dict(a1=a1, a2=a2, c1=c1, c2=c2, d1=d1, e1=e1, e2=e2, f1=f1, f2=f2, g1=g1)


def make_entries(cal, blk):
    book = cal.book.book
    return (
        Entry(entry_id=f"{book}:{blk['a1'].id}", book=book, term="Zorbing", kind="mechanic",
              block_ids=(blk["a1"].id, blk["a2"].id), pages=(1,), quote="Zorbing lets a hero", stop="heading"),
        Entry(entry_id=f"{book}:{blk['c1'].id}", book=book, term="Plumbing", kind="mechanic",
              block_ids=(blk["c1"].id, blk["c2"].id), attachments=(Attachment(block_id=blk["d1"].id, role="example"),),
              pages=(1,), quote="Plumbing lets a hero carry water across", stop="heading", seams=1),
        Entry(entry_id=f"{book}:{blk['e1'].id}", book=book, term="Quilting", kind="mechanic",
              block_ids=(blk["e1"].id, blk["e2"].id), pages=(2,), quote="Quilting is the craft", stop="heading", seams=1),
        Entry(entry_id=f"{book}:{blk['f1'].id}", book=book, term="Glazing", kind="mechanic",
              block_ids=(blk["f1"].id, blk["f2"].id), pages=(3, 4), quote="Glazing seals a pot", stop="end_of_claim", seams=1),
    )


def make_instances(cal, blk):
    book = cal.book.book
    return (
        Instance(instance_id=f"{book}:{blk['g1'].id}:0", book=book, term="Zorbing", block_id=blk["g1"].id,
                 page=4, quote="Zorbing is also used"),
    )


@pytest.fixture()
def built(tmp_path):
    cal, blk = make_book(offset=2)
    entries, instances = make_entries(cal, blk), make_instances(cal, blk)
    out = tmp_path / "index"
    manifest = write_index(out, cal, entries, instances, "pv1")
    return cal, blk, entries, instances, out, manifest


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# -- files ------------------------------------------------------------------


def test_files_exist_and_parse(built):
    _, _, entries, instances, out, manifest = built
    assert {p.name for p in out.iterdir()} == {ENTRIES_FILE, INSTANCES_FILE, CONTAINERS_FILE, MANIFEST_FILE, SQLITE_FILE}
    assert len(lines(out / ENTRIES_FILE)) == len(entries)
    assert len(lines(out / INSTANCES_FILE)) == len(instances)
    assert len(lines(out / CONTAINERS_FILE)) == 4
    assert read_manifest(out) == manifest
    assert manifest.entry_count == 4 and manifest.instance_count == 1 and manifest.container_count == 4
    assert manifest.prompt_version == "pv1"
    assert manifest.docling_version == "0.0.0-synthetic"
    assert set(manifest.files) == {ENTRIES_FILE, INSTANCES_FILE, CONTAINERS_FILE}


def test_no_temp_siblings_left(built, tmp_path):
    assert [p.name for p in tmp_path.iterdir()] == ["index"]


def test_read_manifest_absent(tmp_path):
    assert read_manifest(tmp_path / "nothing") is None


def test_jsonl_format(built):
    *_, out, _ = built
    raw = (out / ENTRIES_FILE).read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    for line in raw.decode("utf-8").splitlines():
        rec = json.loads(line)
        assert line == json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def test_byte_determinism(tmp_path):
    cal, blk = make_book(offset=2)
    e, i = make_entries(cal, blk), make_instances(cal, blk)
    m1 = write_index(tmp_path / "a", cal, e, i, "pv1")
    m2 = write_index(tmp_path / "b", cal, e, i, "pv1")
    for name in (ENTRIES_FILE, INSTANCES_FILE):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert m1.files == m2.files
    import hashlib

    for name, digest in m1.files.items():
        assert hashlib.sha256((tmp_path / "a" / name).read_bytes()).hexdigest() == digest


def test_records_in_given_order(tmp_path):
    cal, blk = make_book()
    e = make_entries(cal, blk)
    write_index(tmp_path / "x", cal, tuple(reversed(e)), (), "pv1")
    assert [r["term"] for r in lines(tmp_path / "x" / ENTRIES_FILE)] == ["Glazing", "Quilting", "Plumbing", "Zorbing"]


# -- record contents ----------------------------------------------------------


def test_entry_record_contents(built):
    cal, blk, entries, _, out, _ = built
    recs = {r["term"]: r for r in lines(out / ENTRIES_FILE)}
    z = recs["Zorbing"]
    assert z["entry_id"] == entries[0].entry_id and z["kind"] == "mechanic" and z["stop"] == "heading"
    assert z["pages"] == [1] and z["folios"] == [-1]  # folio = page - 2
    assert recs["Glazing"]["pages"] == [3, 4] and recs["Glazing"]["folios"] == [1, 2]
    assert [b["block_id"] for b in z["boxes"]] == [blk["a1"].id, blk["a2"].id]
    assert z["boxes"][0]["page"] == 1
    assert z["boxes"][0]["bbox"] == blk["a1"].bbox.model_dump()
    assert set(z["boxes"][0]["bbox"]) == {"x0", "top", "x1", "bottom"}
    assert z["attachments"] == []
    p = recs["Plumbing"]
    assert p["attachments"] == [{"block_id": blk["d1"].id, "role": "example", "text": "Example: a hero plumbs a moat."}]
    assert p["seams"] == 1


def test_instance_record_contents(built):
    cal, blk, _, instances, out, _ = built
    (rec,) = lines(out / INSTANCES_FILE)
    assert rec["instance_id"] == instances[0].instance_id and rec["term"] == "Zorbing"
    assert rec["page"] == 4 and rec["folio"] == 2
    assert rec["box"] == {"block_id": blk["g1"].id, "page": 4, "bbox": blk["g1"].bbox.model_dump()}


def test_folio_offset_zero(tmp_path):
    cal, blk = make_book(offset=0)
    write_index(tmp_path / "o", cal, make_entries(cal, blk), (), "pv1")
    recs = {r["term"]: r for r in lines(tmp_path / "o" / ENTRIES_FILE)}
    assert recs["Glazing"]["folios"] == [3, 4]


# -- text joining ---------------------------------------------------------------


def test_text_same_column_blank_line(built):
    *_, out, _ = built
    z = {r["term"]: r for r in lines(out / ENTRIES_FILE)}["Zorbing"]
    assert z["text"] == "Zorbing lets a hero roll inside a sphere.\n\nThe roll covers twice the usual pace."


def test_text_column_turn_mid_sentence_joins_with_space(built):
    *_, out, _ = built
    p = {r["term"]: r for r in lines(out / ENTRIES_FILE)}["Plumbing"]
    assert p["text"] == "Plumbing lets a hero carry water across a long distance without spilling any of it."


def test_text_page_turn_mid_sentence_joins_with_space(built):
    *_, out, _ = built
    g = {r["term"]: r for r in lines(out / ENTRIES_FILE)}["Glazing"]
    assert g["text"] == "Glazing seals a pot against leaks and cracks for the season."


def test_text_turn_after_full_stop_keeps_blank_line(built):
    *_, out, _ = built
    q = {r["term"]: r for r in lines(out / ENTRIES_FILE)}["Quilting"]
    assert q["text"] == "Quilting is the craft of stitching.\n\nA Quilted cloak resists the cold."


def test_text_turn_unfinished_but_capital_keeps_blank_line(tmp_path):
    b = BookBuilder()
    b.heading("Top")
    x = b.text("Rowing needs a boat and")
    b.column_turn()
    y = b.text("Oars are required too.")
    bb = b.build()
    cal = Calibration(bb, profile_for(bb))
    e = Entry(entry_id=f"synth:{x.id}", book="synth", term="Rowing", kind="mechanic",
              block_ids=(x.id, y.id), pages=(1,), quote="Rowing needs", stop="end_of_claim")
    write_index(tmp_path / "i", cal, (e,), (), "pv1")
    (rec,) = lines(tmp_path / "i" / ENTRIES_FILE)
    assert rec["text"] == "Rowing needs a boat and\n\nOars are required too."


# -- refusals ---------------------------------------------------------------------


def snapshot(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_refuse_fewer_entries(built):
    cal, blk, entries, instances, out, _ = built
    before = snapshot(out)
    with pytest.raises(ShrinkError):
        write_index(out, cal, entries[:-1], instances, "pv1")
    assert snapshot(out) == before


def test_refuse_fewer_instances(built):
    cal, blk, entries, instances, out, _ = built
    before = snapshot(out)
    with pytest.raises(ShrinkError):
        write_index(out, cal, entries, (), "pv1")
    assert snapshot(out) == before
    assert [p.name for p in out.parent.iterdir()] == ["index"]


def test_allow_shrink_replaces(built):
    cal, blk, entries, instances, out, _ = built
    m = write_index(out, cal, entries[:2], (), "pv2", allow_shrink=True)
    assert m.entry_count == 2 and m.instance_count == 0 and read_manifest(out) == m
    assert len(lines(out / ENTRIES_FILE)) == 2


def test_growth_and_equal_allowed(built):
    cal, blk, entries, instances, out, _ = built
    write_index(out, cal, entries, instances, "pv2")
    assert read_manifest(out).prompt_version == "pv2"


def test_refuse_different_fingerprint_even_with_allow_shrink(built):
    cal, blk, entries, instances, out, _ = built
    before = snapshot(out)
    b = BookBuilder()
    b.heading("Other")
    x = b.text("Other words live here.")
    bb = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=1, title="Another Book")})
    cal2 = Calibration(bb, profile_for(bb))
    e = Entry(entry_id=f"synth:{x.id}", book="synth", term="Other", kind="mechanic",
              block_ids=(x.id,), pages=(1,), quote="Other words", stop="end_of_claim")
    for allow in (False, True):
        with pytest.raises(IdentityError):
            write_index(out, cal2, (e,) * 1, (), "pv1", allow_shrink=allow)
    assert snapshot(out) == before


def test_refuse_different_book_alias(built):
    cal, blk, entries, instances, out, _ = built
    other, oblk = make_book(book="other")
    with pytest.raises(IdentityError):
        write_index(out, other, make_entries(other, oblk) + (), make_instances(other, oblk), "pv1", allow_shrink=True)


def test_corrupt_manifest_refused_unless_allow_shrink(built):
    cal, blk, entries, instances, out, _ = built
    (out / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(IdentityError):
        write_index(out, cal, entries, instances, "pv1")
    write_index(out, cal, entries, instances, "pv1", allow_shrink=True)
    assert read_manifest(out).entry_count == 4


def test_unknown_block_raises_and_writes_nothing(tmp_path):
    cal, blk = make_book()
    bad = Entry(entry_id="synth:x", book="synth", term="Ghost", kind="mechanic",
                block_ids=("#/texts/999",), pages=(1,), quote="x", stop="end_of_claim")
    out = tmp_path / "index"
    with pytest.raises(IndexInputError):
        write_index(out, cal, (bad,), (), "pv1")
    assert not out.exists()


def test_wrong_book_entry_raises(tmp_path):
    cal, blk = make_book()
    e = make_entries(cal, blk)[0].model_copy(update={"book": "elsewhere"})
    with pytest.raises(IndexInputError):
        write_index(tmp_path / "i", cal, (e,), (), "pv1")


def test_duplicate_entry_id_raises(tmp_path):
    cal, blk = make_book()
    e = make_entries(cal, blk)[0]
    with pytest.raises(IndexInputError):
        write_index(tmp_path / "i", cal, (e, e), (), "pv1")


def test_empty_build_into_empty_dir(tmp_path):
    cal, _ = make_book()
    m = write_index(tmp_path / "e", cal, (), (), "pv1")
    assert m.entry_count == 0 and (tmp_path / "e" / ENTRIES_FILE).read_bytes() == b""
    assert search(tmp_path / "e" / SQLITE_FILE, "anything") == []


# -- sqlite and search ------------------------------------------------------------------


def test_sqlite_tables(built):
    *_, out, _ = built
    conn = sqlite3.connect(out / SQLITE_FILE)
    try:
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM instances").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM entries_fts").fetchone()[0] == 4
    finally:
        conn.close()


def test_search_hit_fields(built):
    cal, blk, entries, _, out, _ = built
    (hit,) = search(out / SQLITE_FILE, "Glazing")
    assert set(hit) == {"term", "kind", "pages", "folios", "entry_id", "snippet"}
    assert hit["term"] == "Glazing" and hit["kind"] == "mechanic"
    assert hit["pages"] == [3, 4] and hit["folios"] == [1, 2]
    assert hit["entry_id"] == entries[3].entry_id
    assert 0 < len(hit["snippet"]) <= 40


def test_search_matches_text_across_turn(built):
    *_, out, _ = built
    hits = search(out / SQLITE_FILE, "spilling")
    assert [h["term"] for h in hits] == ["Plumbing"]


def test_search_term_outranks_text(built):
    *_, out, _ = built
    hits = search(out / SQLITE_FILE, "hero")
    assert {h["term"] for h in hits} == {"Zorbing", "Plumbing"}
    assert [h["term"] for h in search(out / SQLITE_FILE, "zorbing")][0] == "Zorbing"


def test_search_miss(built):
    *_, out, _ = built
    assert search(out / SQLITE_FILE, "nonexistentword") == []
    assert search(out / SQLITE_FILE, "") == []
    assert search(out / SQLITE_FILE, "   ") == []


def test_search_limit(built):
    *_, out, _ = built
    assert len(search(out / SQLITE_FILE, "the")) >= 2
    assert len(search(out / SQLITE_FILE, "the", limit=1)) == 1
    assert search(out / SQLITE_FILE, "the", limit=0) == []


def test_search_snippet_never_exceeds_40(tmp_path):
    cal, blk = make_book()
    e = make_entries(cal, blk)[1].model_copy(update={"quote": "Plumbing lets a hero carry water across a long distance " * 3})
    write_index(tmp_path / "s", cal, (e,), (), "pv1")
    (hit,) = search(tmp_path / "s" / SQLITE_FILE, "plumbing")
    assert len(hit["snippet"]) <= 40


@pytest.mark.parametrize(
    "query",
    [
        'Zorbing "', "\"unbalanced quote", "zorbing AND", "NOT", "OR OR", "(", ")", "*", "zorb*", "term:zorbing",
        "-zorbing", "NEAR(a b)", "'; DROP TABLE entries; --", "a^b", "\\", '"" ""', "zorbing, plumbing!", "{[<>]}", "_", "\x00zorbing",
    ],
)
def test_search_punctuation_never_raises(built, query):
    *_, out, _ = built
    result = search(out / SQLITE_FILE, query)
    assert isinstance(result, list)


def test_search_punctuation_still_finds_words(built):
    *_, out, _ = built
    assert [h["term"] for h in search(out / SQLITE_FILE, '"Zorbing", (Plumbing)?')] == []  # AND of both words
    assert [h["term"] for h in search(out / SQLITE_FILE, '"Glazing"!')] == ["Glazing"]


def test_search_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        search(tmp_path / "nope.sqlite", "x")


def test_table_text_is_cleaned_cell_by_cell_and_keeps_its_rows(tmp_path):
    lost, bullet = chr(0xFFFD), chr(0x8D)
    b = BookBuilder()
    b.heading("Vaulter")
    table = b.table([[bullet, f"Key Attribute:{lost * 12}CON"], [bullet, f"Hit Dice:{lost * 20}1d6"]])
    bb = b.build()
    cal = Calibration(bb, profile_for(bb))
    entry = Entry(entry_id=f"synth:{table.id}", book="synth", term="Vaulter", kind="table",
                  block_ids=(table.id,), pages=(1,), quote="Key Attribute", stop="heading")
    out = tmp_path / "index"
    write_index(out, cal, (entry,), (), "pv1")
    (record,) = lines(out / "entries.jsonl")
    # A list of labelled values is label | value per row: the bullet column and the leaders are not carried.
    assert record["text"] == "Key Attribute | CON\nHit Dice | 1d6"
    assert record["labelled_values"] == [["Key Attribute", "CON"], ["Hit Dice", "1d6"]] and record["term"] == "Vaulter"
    assert lost not in json.dumps(record, ensure_ascii=False)


def test_a_grid_keeps_its_cells_and_has_no_labelled_values(tmp_path):
    lost = chr(0xFFFD)
    b = BookBuilder()
    b.heading("Feldane")
    table = b.table([["Roll", f"Result{lost}"], ["1", "Slip: a fall"], ["2", "Trip"]])
    bb = b.build()
    cal = Calibration(bb, profile_for(bb))
    entry = Entry(entry_id=f"synth:{table.id}", book="synth", term="Feldane", kind="table",
                  block_ids=(table.id,), pages=(1,), quote="Roll", stop="heading")
    out = tmp_path / "index"
    write_index(out, cal, (entry,), (), "pv1")
    (record,) = lines(out / "entries.jsonl")
    assert record["text"] == "Roll | Result\n1 | Slip: a fall\n2 | Trip" and "labelled_values" not in record


# -- heading containers --------------------------------------------------------


def test_container_records_hold_every_block_and_say_what_is_claimed(built):
    cal, blk, entries, _, out, _ = built
    records = lines(out / CONTAINERS_FILE)
    assert [r["title"] for r in records] == ["Zorbing", "Plumbing", "Quilting", "Glazing"]
    held = [i for r in records for i in r["block_ids"]]
    assert sorted(held) == sorted(b.id for b in cal.capturable())
    zorbing, plumbing, _, glazing = records
    assert zorbing["container_id"] == f"synth:under:{zorbing['heading_id']}" and zorbing["heading_kind"] == "heading"
    assert zorbing["block_ids"] == [blk["a1"].id, blk["a2"].id] and zorbing["claimed_block_ids"] == zorbing["block_ids"]
    assert zorbing["entry_ids"] == [entries[0].entry_id]
    assert zorbing["text"] == "Zorbing lets a hero roll inside a sphere.\n\nThe roll covers twice the usual pace."
    # An attachment and an instance claim their block: held and claimed are two lists.
    assert plumbing["block_ids"] == [blk["c1"].id, blk["c2"].id, blk["d1"].id] and plumbing["claimed_block_ids"] == plumbing["block_ids"]
    assert glazing["block_ids"] == [blk["f1"].id, blk["f2"].id, blk["g1"].id] and glazing["claimed_block_ids"] == glazing["block_ids"]
    assert glazing["pages"] == [3, 4] and glazing["folios"] == [1, 2]
    assert [box["block_id"] for box in zorbing["boxes"]] == [zorbing["heading_id"], blk["a1"].id, blk["a2"].id]


def test_a_block_no_entry_claims_is_held_and_not_listed_as_claimed(tmp_path):
    cal, blk = make_book()
    out = tmp_path / "index"
    write_index(out, cal, make_entries(cal, blk)[:1], (), "pv1")
    records = lines(out / CONTAINERS_FILE)
    assert records[1]["block_ids"] == [blk["c1"].id, blk["c2"].id, blk["d1"].id]
    assert records[1]["claimed_block_ids"] == [] and records[1]["entry_ids"] == []
    assert records[1]["text"].startswith("Plumbing lets a hero carry water across a long distance")


def test_an_index_with_no_entries_still_holds_its_containers(tmp_path):
    cal, _ = make_book()
    out = tmp_path / "index"
    m = write_index(out, cal, (), (), "pv1")
    assert m.entry_count == 0 and m.container_count == 4 and len(lines(out / CONTAINERS_FILE)) == 4


def test_fewer_containers_is_not_a_shrink(built):
    cal, blk, entries, instances, out, _ = built
    heading = cal.by_id[lines(out / CONTAINERS_FILE)[1]["heading_id"]]
    ruled = profile_for(cal.book, folio_offset=2, overrides=(BlockOverride(block_id=heading.id, action="body", reason="read on the page"),))
    m = write_index(out, Calibration(cal.book, ruled), entries, instances, "pv1")
    assert m.container_count == 3 and m.entry_count == 4
    assert heading.id in lines(out / CONTAINERS_FILE)[0]["block_ids"]


def test_a_manifest_written_before_containers_is_read_and_replaced(built):
    cal, blk, entries, instances, out, manifest = built
    old = manifest.model_dump(mode="json")
    del old["container_count"]
    del old["files"][CONTAINERS_FILE]
    (out / MANIFEST_FILE).write_text(json.dumps(old), encoding="utf-8")
    (out / CONTAINERS_FILE).unlink()
    assert read_manifest(out).container_count == 0
    assert write_index(out, cal, entries, instances, "pv1") == manifest and (out / CONTAINERS_FILE).is_file()


def test_containers_do_not_change_the_entry_and_instance_files(built):
    cal, blk, entries, instances, out, manifest = built
    ruled = profile_for(cal.book, folio_offset=2)
    again = write_index(out.parent / "again", Calibration(cal.book, ruled), entries, instances, "pv1")
    assert again.files[ENTRIES_FILE] == manifest.files[ENTRIES_FILE] and again.files[INSTANCES_FILE] == manifest.files[INSTANCES_FILE]


def test_sqlite_holds_containers_and_which_container_each_block_is_in(built):
    cal, blk, *_, out, _ = built
    conn = sqlite3.connect(out / SQLITE_FILE)
    try:
        assert conn.execute("SELECT COUNT(*) FROM containers").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM container_blocks").fetchone()[0] == len(cal.flow)
        (cid,) = conn.execute("SELECT container_id FROM container_blocks WHERE block_id = ?", (blk["e2"].id,)).fetchone()
        assert conn.execute("SELECT title FROM containers WHERE container_id = ?", (cid,)).fetchone()[0] == "Quilting"
    finally:
        conn.close()


def test_search_does_not_return_containers(tmp_path):
    cal, blk = make_book()
    out = tmp_path / "index"
    write_index(out, cal, make_entries(cal, blk)[:1], (), "pv1")
    assert search(out / SQLITE_FILE, "Plumbing") == [] and len(search(out / SQLITE_FILE, "Zorbing")) == 1


def test_container_records_name_parent_and_children(tmp_path):
    b = BookBuilder()
    h = b.heading("Zorbing")
    b.text("Zorbing lets a hero roll inside a sphere on any slope at all.")
    s = b.add("Rolling Uphill", "text", height=11.0)
    box = s.bbox.model_copy(update={"x1": s.bbox.x0 + 80})
    b.blocks[-1] = s.model_copy(update={"spans": (s.spans[0].model_copy(update={"bbox": box}),)})
    b.text("A roll uphill covers half the usual pace and tires the hero at once.")
    bb = b.build()
    out = tmp_path / "index"
    write_index(out, Calibration(bb, profile_for(bb)), (), (), "pv1")
    top, under = lines(out / CONTAINERS_FILE)
    assert (top["parent_id"], top["child_ids"]) == (None, [f"synth:under:{s.id}"])
    assert (under["parent_id"], under["child_ids"], under["heading_kind"]) == (f"synth:under:{h.id}", [], "section_heading")
    conn = sqlite3.connect(out / SQLITE_FILE)
    try:
        assert conn.execute("SELECT parent_id FROM containers ORDER BY id").fetchall() == [(None,), (f"synth:under:{h.id}",)]
    finally:
        conn.close()


def test_a_container_a_ruled_table_opens_is_called_by_its_first_cell_and_lists_the_table_once(tmp_path):
    from ttrpg_extract.models import BlockOverride

    b = BookBuilder()
    b.heading("Zorbing")
    b.text("Zorbing lets a hero roll inside a sphere on any slope at all.")
    t = b.table([["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Lasts: 2 gribbles"]])
    x = b.text("A glimmer hop carries the hero to any wall the hero can see.")
    bb = b.build()
    ruling = (BlockOverride(block_id=t.id, action="name_table", reason="read on the page"),)
    cal = Calibration(bb, profile_for(bb, overrides=ruling))
    out = tmp_path / "index"
    write_index(out, cal, (), (), "pv1")
    top, named = lines(out / CONTAINERS_FILE)
    assert (named["heading_id"], named["heading_kind"], named["parent_id"], named["block_ids"]) == (t.id, "name_table", None, [t.id, x.id])
    assert named["title"] == "Glimmer Hop"  # the name alone, not the table run together
    assert [box["block_id"] for box in named["boxes"]] == [t.id, x.id]
    assert "Reach: 20 paces" in named["text"] and top["block_ids"] != []
    conn = sqlite3.connect(out / SQLITE_FILE)
    try:
        # The table opens its container and stands in it: one row, not two.
        assert conn.execute("SELECT COUNT(*) FROM container_blocks").fetchone()[0] == len(cal.flow)
        assert conn.execute("SELECT container_id FROM container_blocks WHERE block_id = ?", (t.id,)).fetchone()[0] == named["container_id"]
        row = conn.execute("SELECT title, heading_kind FROM containers WHERE container_id = ?", (named["container_id"],)).fetchone()
        assert row == ("Glimmer Hop", "name_table")
    finally:
        conn.close()


def test_a_container_of_a_name_cut_from_its_cell_is_called_by_the_cut_words():
    from synth import BookBuilder, profile_for

    from ttrpg_extract import containers, index
    from ttrpg_extract.calibration import Calibration
    from ttrpg_extract.models import BlockOverride

    b = BookBuilder()
    b.text("A roller who vaults a gribble wall lands on the far side and may tumble on at once, or wait there for the others.")
    merged = b.table([["Mud Hop Quorl 3 Reach: 9 paces", "Lasts: 2 gribbles"]])
    b.text("A mud hop carries the hero over any ditch the hero can see across.")
    book = b.build()
    ruling = BlockOverride(block_id=merged.id, action="name_table", name_words=2, reason="read on the page: two words of name")
    cal = Calibration(book, profile_for(book, overrides=(ruling,)))
    named = [c for c in containers.contain(cal) if c.heading_kind == "name_table"]
    assert len(named) == 1
    assert index.container_record(cal, named[0], (), frozenset())["title"] == "Mud Hop"
