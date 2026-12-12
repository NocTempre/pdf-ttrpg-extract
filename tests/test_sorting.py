"""What each passage is, who may read it, and the versions made from that."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract import cli, paths, sorting, srd, store
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import RawTagResult

RULE = "A roller who vaults a gribble wall rolls 2d6 and lands on a 7."
LORE = "The folk of Quorl have vaulted walls since the first Zorbil and sing of it each spring."
SECRET = "The third wall hides the bones of the last Zorbil, which no player is told before they dig."
BOTH = "Vaulters wear blue sashes in the marsh towns. A vaulter adds 1 to every roll made on a wall."


def book(alias="vorls"):
    b = BookBuilder(alias)
    b.heading("VAULTING")
    ids = {"rule": b.text(RULE), "lore": b.text(LORE), "secret": b.text(SECRET), "both": b.text(BOTH), "silent": b.text("Nobody answered for this passage about snibbets.")}
    return b.build(), {k: getattr(v, "id", v) for k, v in ids.items()}


def answered(request, ids, extra=()):
    number = {i: n for n, i in sorting.numbered(request).items()}
    groups = [
        {"ids": [ids["rule"]], "sentences": [], "kind": "rule", "reader": "anyone"},
        {"ids": [ids["lore"]], "sentences": [], "kind": "lore", "reader": "anyone"},
        {"ids": [ids["secret"]], "sentences": [], "kind": "lore", "reader": "spoiler"},
        {"ids": [ids["both"]], "sentences": [1], "kind": "lore", "reader": "anyone"},
        {"ids": [ids["both"]], "sentences": [2], "kind": "rule", "reader": "anyone"},
        *extra,
    ]
    groups = [{("passages" if k == "ids" else k): ([number.get(i, 999) for i in v] if k == "ids" else v) for k, v in g.items()} if isinstance(g, dict) else g for g in groups]
    return RawTagResult(request_id=request.request_id, model="m", prompt_version=sorting.version(), payload={"groups": groups})


def printed(cal, found, which):
    return " ".join(n.text for n in srd.compose(cal, None, sorting.cut(cal, found, which).cut).nodes)


def test_each_version_keeps_its_own_and_a_secret_reaches_neither_player_version():
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    found = sorting.verify_all([request], [answered(request, ids)])
    rules, player, primer = (printed(cal, found, v) for v in sorting.VERSIONS)
    assert RULE in rules and LORE not in rules and "adds 1" in rules and "sashes" not in rules and "snibbets" in rules
    assert RULE in player and LORE in player and "sashes" in player and "adds 1" in player
    assert LORE in primer and "sashes" in primer and RULE not in primer and "adds 1" not in primer
    for text in (player, primer):
        assert "bones" not in text and "snibbets" not in text  # what no answer covers may be a secret
        assert "VAULTING" in text


def test_an_answer_for_what_was_not_shown_is_dropped_and_counted():
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    heading = next(iter(request.cues))
    assert heading not in sorting.numbered(request).values() and "# heading | p" in sorting.render(request)
    wrong = [
        {"ids": ["#/texts/999"], "sentences": [], "kind": "rule", "reader": "anyone"},
        {"ids": [ids["silent"]], "sentences": [], "kind": "poem", "reader": "anyone"},
        {"ids": [ids["silent"]], "sentences": [9], "kind": "rule", "reader": "anyone"},
        {"ids": [ids["silent"], ids["rule"]], "sentences": [1], "kind": "rule", "reader": "anyone"},
        {"ids": [ids["silent"]], "sentences": [], "kind": "rule"},
        {"ids": [heading], "sentences": [], "kind": "rule", "reader": "anyone"},
        {"ids": [ids["secret"]], "sentences": [], "kind": "lore", "reader": "anyone"},
        "no answer",
    ]
    found = sorting.verify_all([request], [answered(request, ids, wrong)])
    assert ids["silent"] not in found.whole and found.whole[ids["secret"]] == ("lore", "spoiler") and sum(found.dropped.values()) == len(wrong)
    assert sorting.verify_all([request], []).failed == 1


def test_a_passage_that_changed_since_it_was_read_is_not_trusted():
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    found = sorting.verify_all([request], [answered(request, ids)])
    found.shown[ids["lore"]] = "[1] Other words."
    made = sorting.cut(cal, found, "player")
    assert made.stale == 1 and made.cut.blocks[ids["lore"]] == sorting.NOT_READ


def test_two_books_are_built_into_one_file(tmp_path, capsys):
    long = "tarrows-of-the-long-salt-marsh"
    for alias in ("vorls", long):
        built, ids = book(alias)
        store.save_extraction(tmp_path, alias, {"origin": {}}, built)
        store.save_profile(tmp_path, profile_for(built))
        cal = Calibration(store.load_blocks(tmp_path, alias), store.load_profile(tmp_path, alias))
        requests = sorting.build_requests(cal)
        home = paths.sort_dir(tmp_path, alias, sorting.version(), "m")
        store.write_jsonl(home / "requests.jsonl", requests)
        store.write_jsonl(home / "raw.jsonl", [answered(requests[0], ids)])
        store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id})
    code = cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--with", long, "--kind", "primer", "--name", "both-primer"])
    made = store.read_json(paths.exports_dir(tmp_path) / "both-primer.json")
    text = (paths.exports_dir(tmp_path) / "both-primer.md").read_text(encoding="utf-8")
    assert code == 0 and made["checks_clean"] and set(made["books"]) == {"vorls", long} and 0 <= text.index("# vorls") < text.index("# tarrows") and text.count("sing of it each spring") == 2 and "bones" not in text
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "player", "--name", "../up"]) != 0
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", long, "--kind", "player"]) == 0


def test_a_sentence_labelled_an_example_goes_and_a_heading_over_nothing_is_no_part_of_a_primer():
    b = BookBuilder("vorls")
    b.heading("VAULTING")
    rule = b.text("A vaulter adds 1 to the roll. Examples: Zorbil at the gribble wall; Quorl at the ditch.")
    b.heading("THE BONES")
    one = b.text(SECRET)
    b.heading("UNDER THE THIRD WALL")
    b.heading("THE KEEPER OF IT")
    two = b.text("The keeper sleeps by day and no player is told of it before they dig.")
    b.heading("FOLK")
    lore = b.text(LORE)
    built = b.build()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    number = {i: n for n, i in sorting.numbered(request).items()}
    group = lambda x, kind, judge: {"passages": [number[getattr(x, "id", x)]], "sentences": [], "kind": kind, "reader": "judge" if judge else "anyone"}  # noqa: E731
    raw = RawTagResult(request_id=request.request_id, model="m", prompt_version="v", payload={"groups": [group(rule, "rule", False), group(one, "lore", True), group(two, "lore", True), group(lore, "lore", False)]})
    found = sorting.verify_all([request], [raw])
    rules, player, primer = (printed(cal, found, v) for v in sorting.VERSIONS)
    assert "adds 1" in rules and "Examples" not in rules and "Examples" in player
    assert "THIRD WALL" not in player and "KEEPER" not in player and "VAULTING" in player
    assert primer.split(" ", 1)[0] == "FOLK" and "VAULTING" not in primer and LORE in primer


def test_a_spoiler_is_told_from_the_judges_work_and_both_are_tags(tmp_path):
    from ttrpg_extract import tagstore

    built, ids = book()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    number = {i: n for n, i in sorting.numbered(request).items()}
    found = sorting.verify_all([request], [answered(request, ids, [{"ids": [ids["silent"]], "sentences": [], "kind": "note", "reader": "judge"}])])
    assert "1 for the judge only, 1 a spoiler" in sorting.render_summary(found)
    out = sorting.cut(cal, found, "player").cut.blocks
    assert out[ids["secret"]] == sorting.SPOILER and out[ids["silent"]] == sorting.JUDGE_ONLY
    run, tags = tagstore.from_sort_run(cal, "sort/v/m", "m", found)
    got = {(t.family, t.value, t.anchor, t.sentences) for t in tags}
    assert {("reader", "spoiler", ids["secret"], ()), ("reader", "judge", ids["silent"], ()), ("passage", "lore", ids["both"], (1,)), ("passage", "rule", ids["both"], (2,))} <= got
    assert not any(value == "anyone" for _, value, _, _ in got) and set(sorting.KINDS) == tagstore.vocabulary()["passage"]
    held = tagstore.Gathered(runs=[run], tags=list(tags))
    assert "reader:spoiler~run" in {i.text() for i in tagstore.items(held)} and not tagstore.unplaced(held, tagstore.items(held))
    # An answer to the request before, which asked for the judge alone, is still read.
    old = RawTagResult(request_id=request.request_id, model="m", prompt_version="v", payload={"groups": [{"passages": [number[ids["secret"]]], "sentences": [], "kind": "lore", "judge": True}]})
    assert sorting.verify_all([request], [old]).whole == {ids["secret"]: ("lore", "judge")}
