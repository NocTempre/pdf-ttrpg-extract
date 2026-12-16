from __future__ import annotations

import os
import shutil
import time

import pytest

from ttrpg_extract import folders, paths


@pytest.fixture
def place(tmp_path):
    for name in ("in", "out", "inbox", "data"):
        (tmp_path / name).mkdir()
    return tmp_path


def put(path, data=b"%PDF one", age=600.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    then = time.time() - age
    os.utime(path, (then, then))
    return path


def book(place, alias="vorls"):
    home = place / "data" / alias
    for name in (f"source/{alias}.md", "source/audit/index.html", "source/assets/pictures/1.png", f"srd/{alias}-srd-all.pdf", "readings.json",
                 "blocks.json", "docling.json", "ocr/page-0001.json", "srd/readings/a.json"):
        put(home / name, name.encode())
    put(place / "data" / "index.html", b"page")
    put(place / "data" / "_service" / "spend.jsonl", b"money")


def names(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_pdfs_are_copied_in_with_their_folders_and_their_time_and_only_once(place):
    pdf = put(place / "in" / "Old" / "Vorls.PDF")
    put(place / "in" / "notes.txt")
    inward = folders.Inward(place / "in", place / "inbox")
    assert inward.take() == (1, "")
    assert names(place / "inbox") == ["Old/Vorls.PDF"]
    assert abs((place / "inbox" / "Old" / "Vorls.PDF").stat().st_mtime - pdf.stat().st_mtime) < 0.01
    assert inward.take() == (0, "") and folders.Inward(place / "in", place / "inbox").take() == (0, "")
    put(pdf, b"%PDF another", age=500)
    assert inward.take() == (1, "")


def test_a_pdf_still_arriving_waits_until_it_has_stopped_changing(place):
    inward = folders.Inward(place / "in", place / "inbox")
    pdf = put(place / "in" / "Vorls.pdf", b"%PDF ha", age=1)
    assert inward.take() == (0, "")
    put(pdf, b"%PDF half", age=0)
    assert inward.take() == (0, "")  # changed since the pass before
    assert inward.take() == (1, "")
    put(place / "in" / "Empty.pdf", b"")
    assert inward.take() == (0, "")


def test_a_pdf_taken_away_stays_in_the_inbox(place):
    pdf = put(place / "in" / "Vorls.pdf")
    inward = folders.Inward(place / "in", place / "inbox")
    inward.take()
    pdf.unlink()
    assert inward.take() == (0, "") and names(place / "inbox") == ["Vorls.pdf"]


def test_a_drive_that_is_away_is_said_and_no_folder_is_made_for_it(place):
    book(place)
    for name in ("in", "out"):
        shutil.rmtree(place / name)
    copied, why = folders.Inward(place / "in", place / "inbox").take()
    assert copied == 0 and "is the drive attached?" in why
    outward = folders.Outward(place / "data", place / "out", place / "data" / "_service" / "sent.json")
    copied, why = outward.send("vorls")
    assert copied == 0 and "'out'" in why and not (place / "in").exists() and not (place / "out").exists()
    (place / "out").mkdir()
    assert outward.send("vorls") == (5, "")


def test_what_a_person_reads_goes_out_and_the_rest_stays(place):
    book(place)
    mine = put(place / "out" / "mine.txt", b"keep")
    record = place / "data" / "_service" / "sent.json"
    outward = folders.Outward(place / "data", place / "out", record)
    assert outward.send("vorls") == (5, "") and outward.send(None) == (1, "")
    assert names(place / "out") == ["index.html", "mine.txt", "vorls/readings.json", "vorls/source/assets/pictures/1.png", "vorls/source/audit/index.html",
                                    "vorls/source/vorls.md", "vorls/srd/vorls-srd-all.pdf"]
    assert mine.read_bytes() == b"keep"


def test_only_what_changed_is_sent_again_also_after_a_restart_and_all_of_it_to_a_new_folder(place):
    book(place)
    record = place / "data" / "_service" / "sent.json"
    folders.Outward(place / "data", place / "out", record).send("vorls")
    again = folders.Outward(place / "data", place / "out", record)
    assert again.send("vorls") == (0, "")
    put(paths.source_dir(place / "data", "vorls") / "vorls.md", b"a new reading", age=5)
    assert again.send("vorls") == (1, "") and (place / "out" / "vorls" / "source" / "vorls.md").read_bytes() == b"a new reading"
    (place / "other").mkdir()
    assert folders.Outward(place / "data", place / "other", record).send("vorls") == (5, "")


def test_a_copy_that_fails_half_way_leaves_no_file_and_is_made_the_next_time(place, monkeypatch):
    book(place)
    outward = folders.Outward(place / "data", place / "out", place / "data" / "_service" / "sent.json")
    real = shutil.copyfile

    def full(source, target):
        if source.name == "vorls.md":
            target.write_bytes(b"ha")
            raise OSError(28, "No space left on device")
        return real(source, target)

    monkeypatch.setattr(folders.shutil, "copyfile", full)
    copied, why = outward.send("vorls")
    assert "No space left" in why and not [n for n in names(place / "out") if n.endswith((".part", "vorls.md"))]
    monkeypatch.setattr(folders.shutil, "copyfile", real)
    assert outward.send("vorls") == (5 - copied, "")


def test_what_was_built_goes_out_and_each_build_record_stays(place):
    book(place)
    made = paths.exports_dir(place / "data")
    for name in ("vaults.csv", "vaults.jsonl", "vaults.json", "lore-wiki.html", "lore-wiki.tiddlers.json", "lore-wiki.json"):
        put(made / name, b"x")
    outward = folders.Outward(place / "data", place / "out", place / "data" / "_service" / "sent.json")
    assert outward.send(None) == (5, "")
    assert [n for n in names(place / "out") if n.startswith("_exports/")] == ["_exports/lore-wiki.html", "_exports/lore-wiki.tiddlers.json", "_exports/vaults.csv", "_exports/vaults.jsonl"]
