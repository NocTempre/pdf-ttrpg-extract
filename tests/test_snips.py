"""Rule snips: a table locating each rule passage, value and keyword, a line each."""

from __future__ import annotations

import csv
import json

from synth import BookBuilder, profile_for

from ttrpg_extract import cli, paths, snips, store, tagstore, textnorm
from ttrpg_extract.calibration import Calibration

RULE = "A roller who vaults a gribble wall rolls 2d6 and lands on a 7."
SECRET = "The third wall hides a gribble key, which no player is told of."
DEFINED = "Gribble Wall: a wall of stacked snibbets, 3 feet high, vaulted with a roll."
SILENT = "Nobody read this passage about snibbets."


def book():
    b = BookBuilder("vorls")
    b.heading("VAULTS")
    ids = {k: b.text(t).id for k, t in (("rule", RULE), ("secret", SECRET), ("defined", DEFINED), ("silent", SILENT))}
    return b.build(), ids


def at(text, words):
    whole = textnorm.clean(text)
    a = whole.index(words)
    return (a, a + len(words))


def stored(cal, ids, extraction=None):
    """A tag store of every family the table reads, as the source step writes one."""
    x = extraction or cal.book.extraction_id

    def tag(run, family, value, block, **more):
        return tagstore.Tag(book="vorls", extraction=x, run=run, family=family, value=value, anchor=block, blocks=(block,), check=more.pop("check", "run"), **more)

    runs = [
        tagstore.Run(run="sort/v/m", source="sort", model="m", extraction=x, shown=tuple(ids.values())),
        tagstore.Run(run=tagstore.LOCAL, source="code", model="code", extraction=x, family=tagstore.RULE),
        tagstore.Run(run="parts/v/r", source="parts", model="m", extraction=x, family=tagstore.RULE_MODEL, shown=(ids["rule"],)),
        tagstore.Run(run="ties/v/r", source="ties", model="m", extraction=x, family=tagstore.TIE_MODEL, shown=(ids["rule"],)),
        tagstore.Run(run="tags/v/r", source="tag", model="m", extraction=x, shown=(ids["defined"],)),
    ]
    dice = at(RULE, "2d6")
    tags = [
        tag("sort/v/m", "passage", "rule", ids["rule"]),
        tag("sort/v/m", "passage", "lore", ids["secret"]),
        tag("sort/v/m", "reader", "spoiler", ids["secret"]),
        tag("sort/v/m", "passage", "rule", ids["defined"]),
        tag(tagstore.LOCAL, "rule", "term", ids["rule"], span=at(RULE, "gribble wall"), check="count"),
        tag("parts/v/r", "rule-model", "term", ids["rule"], span=at(RULE, "gribble wall")),
        tag(tagstore.LOCAL, "rule", "value", ids["rule"], span=dice, check="code"),
        tag("ties/v/r", "tie-model", "amount", ids["rule"], span=dice),
        tag("ties/v/r", "tie-model", "of", ids["rule"], span=at(RULE, "rolls"), to=dice),
        tag(tagstore.LOCAL, "rule", "term", ids["secret"], span=at(SECRET, "gribble key"), check="count"),
        tag(tagstore.LOCAL, "rule", "term", ids["defined"], span=at(DEFINED, "Gribble Wall"), check="count"),
        tag(tagstore.LOCAL, "rule", "value", ids["defined"], span=(70, 400), check="code"),
        tag("tags/v/r", "entry", "mechanic", ids["defined"]),
    ]
    return runs, tags


def write_store(root, cal, ids, extraction=None):
    runs, tags = stored(cal, ids, extraction)
    home = paths.tagstore_dir(root, "vorls")
    store.write_jsonl(home / "runs.jsonl", runs)
    store.write_jsonl(home / "tags.jsonl", tags)


def test_each_rule_passage_value_and_keyword_is_a_row_that_says_where_it_is(tmp_path):
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    write_store(tmp_path, cal, ids)
    found, note = snips.load(tmp_path, "vorls", cal)
    assert found is not None and note == "13 tags of 5 runs"
    nav = {"index": [{"term": "Walls, Gribble", "page": 1, "blocks": [ids["rule"]]}]}
    made = snips.rows(snips.Book("vorls", "QX1 The Vorl Book", cal, found, nav))
    by = {(r["what"], r["text"]): r for r in made.rows}
    term = by[("keyword", "gribble wall")]
    assert term["check"] == "count; run" and term["source"] == "code/ruleparts; parts/v/r", "one span read twice is one row"
    assert term["basis"] == "index|first" and by[("keyword", "Gribble Wall")]["basis"] == "defined"
    assert term["section"] == "VAULTS" and term["page"] == 1 and term["folio"] == cal.folio(1) and term["name"] == "QX1 The Vorl Book"
    assert (term["start"], term["end"]) == at(RULE, "gribble wall") and term["x1"] > term["x0"] and term["bottom"] > term["top"]
    amount = by[("amount", "2d6")]
    assert amount["of"] == "rolls" and amount["terms"] == "gribble wall" and by[("value", "2d6")]["check"] == "code"
    assert by[("prose", RULE)]["passage"] == "rule" and by[("prose", RULE)]["reader"] == "anyone"
    assert by[("keyword", "gribble key")]["reader"] == "spoiler" and by[("keyword", "gribble key")]["passage"] == "lore"
    assert by[("definition", DEFINED)]["source"] == "tags/v/r" and ("prose", DEFINED) in by
    assert not any(r["text"] == SILENT or "snibbets" in r["text"] and r["what"] != "definition" and r["what"] != "prose" for r in made.rows)
    assert made.counts["vorls: dropped, a span outside its block"] == 1
    assert [r["block"] for r in made.rows] == sorted((r["block"] for r in made.rows), key=lambda b: cal.by_id[b].order), "in reading order"


def test_a_tag_store_of_another_extraction_or_none_is_refused(tmp_path):
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    assert snips.load(tmp_path, "vorls", cal)[0] is None
    write_store(tmp_path, cal, ids, extraction="other")
    found, why = snips.load(tmp_path, "vorls", cal)
    assert found is None and "another extraction" in why


def test_the_command_writes_one_line_a_row_as_csv_and_json_lines(tmp_path):
    built, ids = book()
    store.save_extraction(tmp_path, "vorls", {"origin": {}}, built)
    store.save_profile(tmp_path, profile_for(built))
    cal = Calibration(store.load_blocks(tmp_path, "vorls"), store.load_profile(tmp_path, "vorls"))
    assert cli.main(["--data-dir", str(tmp_path), "snips", "--book", "vorls", "--name", "vaults"]) == cli.EXIT_REFUSED, "no tag store yet"
    write_store(tmp_path, cal, ids)
    assert cli.main(["--data-dir", str(tmp_path), "snips", "--book", "vorls", "--name", "vaults"]) == cli.EXIT_OK
    out = paths.exports_dir(tmp_path)
    lines = (out / "vaults.csv").read_text(encoding="utf-8").splitlines()
    table = list(csv.DictReader(lines))
    jsonl = [json.loads(x) for x in (out / "vaults.jsonl").read_text(encoding="utf-8").splitlines()]
    record = store.read_json(out / "vaults.json")
    assert lines[0].split(",") == list(snips.COLUMNS) and len(lines) == len(table) + 1 == len(jsonl) + 1 == record["rows"] + 1
    assert [r["text"] for r in table] == [r["text"] for r in jsonl] and record["files"] == ["vaults.csv", "vaults.jsonl"]
    assert record["books"]["vorls"]["keyword"] == 3
