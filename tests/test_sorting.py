"""What each passage is, who may read it, and the versions made from that."""

from __future__ import annotations

import os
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
    rules, player, primer = (printed(cal, found, v) for v in ("srd", "player", "primer"))
    judge, secrets, lore = (printed(cal, found, v) for v in ("judge", "secrets", "lore"))
    assert all(words in judge for words in (RULE, LORE, "bones", "sashes", "snibbets"))
    assert "bones" in secrets and RULE not in secrets and LORE not in secrets and "snibbets" not in secrets
    assert LORE in lore and "bones" in lore and RULE not in lore and "adds 1" not in lore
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
        store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests)})
    code = cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--with", long, "--kind", "primer", "--name", "both-primer"])
    made = store.read_json(paths.exports_dir(tmp_path) / "both-primer.json")
    text = (paths.exports_dir(tmp_path) / "both-primer.md").read_text(encoding="utf-8")
    assert code == 0 and made["checks_clean"] and set(made["books"]) == {"vorls", long} and 0 <= text.index("# vorls") < text.index("# tarrows") and text.count("sing of it each spring") == 2 and "bones" not in text
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "player", "--name", "../up"]) != 0
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", long, "--kind", "player"]) == 0
    secrets = '{"kinds": ["lore"], "readers": ["judge", "spoiler"]}'
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--settings", secrets, "--name", "secrets"]) == 0
    made = store.read_json(paths.exports_dir(tmp_path) / "secrets.json")
    text = (paths.exports_dir(tmp_path) / "secrets.md").read_text(encoding="utf-8")
    assert made["kind"] == "custom" and made["settings"]["readers"] == ["judge", "spoiler"] and "bones" in text and "sing of it" not in text and "Own settings: lore, for judge and spoiler" in text
    assert store.read_json(paths.exports_dir(tmp_path) / "both-primer.json")["settings"] == sorting.PRESETS["primer"].recipe.settings()
    for wrong in (["--kind", "custom"], ["--settings", '{"kinds": ["rule"], "readers": ["anyone"], "unread": true}'], ["--settings", "{not json"]):
        assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", *wrong, "--name", "wrong"]) == cli.EXIT_REFUSED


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
    rules, player, primer = (printed(cal, found, v) for v in ("srd", "player", "primer"))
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


def test_each_version_is_a_preset_of_settings_and_other_settings_make_other_builds():
    built, ids = book()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    found = sorting.verify_all([request], [answered(request, ids)])
    for name, preset in sorting.PRESETS.items():
        assert sorting.cut(cal, found, name) == sorting.cut(cal, found, preset.recipe)
        assert sorting.Recipe.of(preset.recipe.settings()) == preset.recipe and sorting.VERSIONS[name] == preset.title
    every = frozenset(sorting.READERS)
    judge = sorting.Recipe(kinds=frozenset({"lore"}), readers=frozenset({"judge", "spoiler"}))
    secrets = printed(cal, found, judge)
    assert "bones" in secrets and LORE not in secrets and "snibbets" not in secrets and RULE not in secrets
    assert sorting.cut(cal, found, judge).cut.blocks[ids["lore"]] == "for any reader, and this build holds what is withheld from players"
    whole = printed(cal, found, sorting.Recipe(kinds=frozenset(sorting.KINDS) - {"front"}, readers=every, unread=True))
    assert all(words in whole for words in (RULE, LORE, "bones", "sashes", "snibbets"))
    assert "withholds a reader" in sorting.Recipe(kinds=frozenset({"rule"}), readers=frozenset({"anyone"}), unread=True).problem()
    for bad in ({"kinds": ["rule"]}, {"kinds": ["spell"], "readers": ["anyone"]}, {"kinds": ["rule"], "readers": ["anyone"], "colour": "red"},
                {"kinds": ["rule"], "readers": ["anyone"], "headings": "tall"}, {"kinds": ["rule"], "readers": ["anyone"], "unread": "yes"}):
        try:
            sorting.Recipe.of(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_an_entrys_name_stays_with_its_entry_only_when_a_reader_may_read_it():
    b = BookBuilder("vorls")
    b.heading("VAULTS")
    entry = b.text("Hidden Vault: The vault under the third wall holds a key. A roller who finds it adds 2 to the next roll.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    number = {i: n for n, i in sorting.numbered(request).items()}
    for reader, kept in (("anyone", True), ("judge", False), ("spoiler", False)):
        groups = [{"passages": [number[entry.id]], "sentences": [1], "kind": "lore", "reader": reader},
                  {"passages": [number[entry.id]], "sentences": [2], "kind": "rule", "reader": "anyone"}]
        found = sorting.verify_all([request], [RawTagResult(request_id=request.request_id, model="m", prompt_version=sorting.version(), payload={"groups": groups})])
        labelled = sorting.Recipe(kinds=frozenset({"rule"}), readers=frozenset({"anyone"}), labels=True)
        out = sorting.cut(cal, found, labelled).cut.sentences.get(entry.id, {})
        assert (1 not in out) == kept, reader
        assert 2 not in out
        elsewhere = sorting.cut(cal, found, sorting.Recipe.of({**labelled.settings(), "subjects": ["thief"]})).cut
        assert entry.id in elsewhere.blocks and entry.id not in elsewhere.sentences, "no name of an entry under no subject is put back"


def test_subjects_print_only_what_stands_under_a_heading_that_names_one():
    b = BookBuilder("vorls")
    b.heading("FIGHTERS")
    fight = b.text("A fighter who vaults a gribble wall adds 2 to the roll.")
    b.heading("FIREFIGHTING")
    fire = b.text("A firefighter rolls 1d6 to douse a snibbet blaze.")
    b.heading("THIEVES")
    thief = b.text("A thief who vaults a gribble wall adds 1 to the roll.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    (request,) = sorting.build_requests(cal)
    number = {i: n for n, i in sorting.numbered(request).items()}
    groups = [{"passages": [number[x.id]], "sentences": [], "kind": "rule", "reader": "anyone"} for x in (fight, fire, thief)]
    found = sorting.verify_all([request], [RawTagResult(request_id=request.request_id, model="m", prompt_version=sorting.version(), payload={"groups": groups})])
    fighter = sorting.Recipe.of({**sorting.PRESETS["srd"].recipe.settings(), "subjects": ["fighter"]})
    text = printed(cal, found, fighter)
    assert "A fighter who" in text and "FIGHTERS" in text and "firefighter" not in text and "thief" not in text and "THIEVES" not in text
    assert sorting.cut(cal, found, fighter).cut.blocks[thief.id] == sorting.OFF_SUBJECT
    assert sorting.preset_of(fighter) == sorting.CUSTOM and sorting.describe(fighter) == sorting.PRESETS["srd"].title + "; only under headings naming fighter"
    assert sorting.Recipe.of(fighter.settings()) == fighter and fighter.settings()["subjects"] == ["fighter"]
    both = sorting.Recipe.of({**fighter.settings(), "subjects": ["Fighter", "  thieves "]})
    assert "thief" in printed(cal, found, both) and "firefighter" not in printed(cal, found, both)
    for bad in (["--"], ["x" * 61], "fighter"):
        try:
            sorting.Recipe.of({**fighter.settings(), "subjects": bad})
        except ValueError:
            continue
        raise AssertionError(bad)


def test_a_subject_named_by_a_bookmark_holds_the_sections_nested_under_it():
    from ttrpg_extract import navigation

    b = BookBuilder("vorls")
    classes = b.heading("CLASSES")
    fighters = b.heading("FIGHTERS")
    powers = b.heading("POWERS")
    power = b.text("A fighter who vaults a gribble wall adds 2 to the roll.")
    thieves = b.heading("THIEVES")
    trick = b.text("A thief who vaults a gribble wall adds 1 to the roll.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    made = {"contents": [{"source": "bookmark", "title": t, "page": 1, "level": n, "heading": h.id} for t, n, h in
                         (("Classes", 1, classes), ("Fighters", 2, fighters), ("Powers", 3, powers), ("Thieves", 2, thieves))]
            + [{"source": "link", "title": "Powers", "page": 1, "heading": powers.id}]}
    marks = navigation.sections(cal, made)
    assert marks[power.id] == ("Classes", "Fighters", "Powers") and marks[trick.id] == ("Classes", "Thieves")
    lost = {"contents": [*made["contents"][:3], {"source": "bookmark", "title": "Thieves", "page": 1, "level": 2, "why": "no heading"}]}
    tree = [{"title": "Tables", "page": 1, "level": 0}, {"title": "Thieves", "page": 1, "level": 1}, {"title": "Classes", "page": 1, "level": 0},
            {"title": "Fighters", "page": 1, "level": 1}, {"title": "Powers", "page": 1, "level": 2}, {"title": "Thieves", "page": 1, "level": 1}]
    whole = navigation.sections(cal, made, tree)
    assert whole[power.id] == ("Classes", "Fighters", "Powers") and whole[trick.id] == ("Classes", "Thieves"), "a list kept beside the outline that points back is not read"
    found_lost = navigation.sections(cal, lost)
    assert found_lost[trick.id] == ("Classes", "Thieves") and found_lost[power.id] == ("Classes", "Fighters", "Powers"), "a bookmark with no heading found starts at the next heading after the one before it"
    assert navigation.sections(cal, {"contents": made["contents"][-1:]}) == {} and navigation.sections(cal, None) == {}
    (request,) = sorting.build_requests(cal)
    number = {i: n for n, i in sorting.numbered(request).items()}
    groups = [{"passages": [number[x.id]], "sentences": [], "kind": "rule", "reader": "anyone"} for x in (power, trick)]
    found = sorting.verify_all([request], [RawTagResult(request_id=request.request_id, model="m", prompt_version=sorting.version(), payload={"groups": groups})])
    fighter = sorting.Recipe.of({**sorting.PRESETS["srd"].recipe.settings(), "subjects": ["fighter"]})
    assert power.id in sorting.cut(cal, found, fighter).cut.blocks, "the layout alone does not nest POWERS under FIGHTERS"
    kept = sorting.cut(cal, found, fighter, sections=marks).cut.blocks
    assert power.id not in kept and kept[trick.id] == sorting.OFF_SUBJECT


def test_a_redacted_build_prints_each_book_s_rewordings_with_their_footnotes_numbered_on_and_no_pdf(tmp_path, capsys):
    import json

    from ttrpg_extract import srdmd, srdredact

    long = "tarrows-of-the-long-salt-marsh"
    for alias in ("vorls", long, "bare"):
        built, ids = book(alias)
        store.save_extraction(tmp_path, alias, {"origin": {}}, built)
        store.save_profile(tmp_path, profile_for(built))
        cal = Calibration(store.load_blocks(tmp_path, alias), store.load_profile(tmp_path, alias))
        requests = sorting.build_requests(cal)
        home = paths.sort_dir(tmp_path, alias, sorting.version(), "m")
        store.write_jsonl(home / "requests.jsonl", requests)
        store.write_jsonl(home / "raw.jsonl", [answered(requests[0], ids)])
        store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests)})
        if alias != "bare":
            found = sorting.verify_all(requests, [answered(requests[0], ids)])
            comp = srd.compose(cal, None, sorting.cut(cal, found, "srd").cut)
            answer = json.dumps({"id": ids["rule"], "original": "a gribble wall", "reworded": "a wall", "redact": ["gribble"]})
            store.write_model(paths.srd_redactions_dir(tmp_path, alias) / "names.json", srdredact.take(comp, cal.book.extraction_id, [answer], ["Gribble"], "a test"))
    settings = json.dumps({**sorting.PRESETS["srd"].recipe.settings(), "redact": True})
    code = cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--with", long, "--settings", settings, "--name", "named-out"])
    made = store.read_json(paths.exports_dir(tmp_path) / "named-out.json")
    joined = paths.exports_dir(tmp_path) / "named-out.md"
    text = joined.read_text(encoding="utf-8")
    assert code == 0 and made["checks_clean"] and made["files"] == ["named-out.md"] and not (paths.exports_dir(tmp_path) / "named-out.pdf").exists()
    assert srdmd.notes(joined) == {1: "a REDACTED wall", 2: "a REDACTED wall"} and text.count("vaults a wall[^") == 2 and "gribble" not in text.lower()
    assert "SRD: the rules only, with no examples and no lore; with the setting's names taken out, as Markdown" in text
    assert sorting.describe(sorting.Recipe.of(json.loads(settings))) in text and sorting.preset_of(sorting.Recipe.of(json.loads(settings))) == sorting.CUSTOM
    capsys.readouterr()
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--with", "bare", "--settings", settings, "--name", "bare-out"]) == cli.EXIT_REFUSED
    assert "bare: it has no stored redaction" in capsys.readouterr().out and not (paths.exports_dir(tmp_path) / "bare-out.md").exists()
    try:
        sorting.Recipe.of({**json.loads(settings), "redact": "yes"})
    except ValueError:
        pass
    else:
        raise AssertionError("a redact that is not true or false makes no build")


def test_an_ultra_lite_prints_the_read_again_terse_lines_of_what_a_player_build_prints_and_is_refused_without_them(tmp_path, capsys):
    from ttrpg_extract import compact, reread

    built, ids = book()
    store.save_extraction(tmp_path, "vorls", {"origin": {}}, built)
    store.save_profile(tmp_path, profile_for(built))
    cal = Calibration(store.load_blocks(tmp_path, "vorls"), store.load_profile(tmp_path, "vorls"))
    requests = sorting.build_requests(cal)
    home = paths.sort_dir(tmp_path, "vorls", sorting.version(), "m")
    store.write_jsonl(home / "requests.jsonl", requests)
    store.write_jsonl(home / "raw.jsonl", [answered(requests[0], ids)])
    store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests)})
    export = ["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "ultra", "--name", "ultra"]
    assert cli.main(export) == cli.EXIT_REFUSED
    assert "no compaction of its sections is stored" in capsys.readouterr().out and not paths.exports_dir(tmp_path).joinpath("ultra.md").exists()

    (asked,) = compact.build_requests(cal)
    heading = next(iter(compact.by_heading(asked)))
    lines = [
        {"sentences": [1], "text": "Vault a gribble wall: 2d6, land on 7."},
        {"sentences": [3], "text": "3rd wall: last Zorbil's bones; no player told before digging."},  # for no player: never printed here
        {"sentences": [4, 5], "text": "Blue sashes in marsh towns; vaulter +1 to every wall roll."},  # its first sentence is lore: withheld, the second printed as the book's
    ]
    terse = RawTagResult(request_id=asked.request_id, prompt_version=compact.PROMPT_VERSION, model="m", payload={"sections": [
        {"block_id": heading, "lines": lines, "cuts": [{"sentence": n, "why": "explanation"} for n in (2, 6)]}]})
    kept = paths.compact_dir(tmp_path, "vorls", compact.PROMPT_VERSION, "m")
    store.write_jsonl(kept / "requests.jsonl", [asked])
    store.write_jsonl(kept / "raw.jsonl", [terse])
    store.write_json(kept / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([asked])})
    made, _ = compact.stored(tmp_path, cal)
    assert cli.main(export) == cli.EXIT_REFUSED
    assert "are not read again yet" in capsys.readouterr().out
    (again,) = reread.build_requests(cal, made)
    read = paths.reread_dir(tmp_path, "vorls", reread.PROMPT_VERSION, "m")
    store.write_jsonl(read / "requests.jsonl", [again])
    store.write_jsonl(read / "raw.jsonl", [RawTagResult(request_id=again.request_id, prompt_version=reread.PROMPT_VERSION, model="m", payload={"sections": [{"block_id": heading, "losses": []}]})])
    store.write_json(read / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([again]), "compaction": made.run})

    code = cli.main(export)
    out = capsys.readouterr().out
    record = store.read_json(paths.exports_dir(tmp_path) / "ultra.json")
    text = (paths.exports_dir(tmp_path) / "ultra.md").read_text(encoding="utf-8")
    terse_record = record["books"]["vorls"]["terse"]
    assert code == cli.EXIT_OK and record["checks_clean"] and terse_record["sections"] == 1 and terse_record["lines"] == 1 and terse_record["lines_withheld"] == 2
    assert "Vault a gribble wall: 2d6, land on 7." in text and "A vaulter adds 1 to every roll made on a wall." in text
    assert "lands on a 7" not in text and "ashes" not in text and "bones" not in text and "Zorbil" not in text and "Quorl" not in text
    assert "1 section(s) printed as terse lines" in out and sorting.PRESETS["ultra"].title in text


def ruled_book(root):
    """A book of two pages, sorted as rules anyone may read, whose second page the profile rules to be names. (its calibration, that page, the sort run's folder)"""
    b = BookBuilder("vorls")
    b.heading("VAULTING")
    b.text(RULE)
    b.page_turn()
    b.heading("BACKERS")
    page = b.text("Zed Quibble, Mo Tarrow and Fen Osk gave coin for this book.").page
    built = b.build()
    store.save_extraction(root, "vorls", {"origin": {}}, built)
    store.save_profile(root, profile_for(built).model_copy(update={"unread_pages": {page: "names"}}))
    cal = Calibration(store.load_blocks(root, "vorls"), store.load_profile(root, "vorls"))
    requests = sorting.build_requests(cal)
    home = paths.sort_dir(root, "vorls", sorting.version(), "m")
    store.write_jsonl(home / "requests.jsonl", requests)
    rules = lambda r: {"groups": [{"passages": list(sorting.numbered(r)), "sentences": [], "kind": "rule", "reader": "anyone"}]}  # noqa: E731
    store.write_jsonl(home / "raw.jsonl", [RawTagResult(request_id=r.request_id, model="m", prompt_version=sorting.version(), payload=rules(r)) for r in requests])
    store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest(requests)})
    return cal, page, home


def test_a_build_with_no_outline_leaves_out_the_pages_the_profile_rules_unread_and_says_so(tmp_path, capsys):
    _cal, _page, _home = ruled_book(tmp_path)
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "srd", "--name", "ruled"]) == cli.EXIT_OK
    text = (paths.exports_dir(tmp_path) / "ruled.md").read_text(encoding="utf-8")
    assert RULE in text and "Quibble" not in text and "BACKERS" not in text
    assert "2 block(s) on pages the profile rules unread" in capsys.readouterr().out


def test_a_build_goes_by_the_newest_outline_that_can_be_used_and_names_it(tmp_path, capsys):
    from ttrpg_extract import outline

    cal, _page, _home = ruled_book(tmp_path)
    request = outline.build_request(cal)
    head = request.blocks[0]
    for at, name in enumerate(("one", "two", "failed"), 1):
        home = paths.outline_dir(tmp_path, "vorls", outline.spec().version, name)
        payload = {"sections": [{"block_id": head.id, "kind": "body", "quote": head.text}]}
        raws = [] if name == "failed" else [RawTagResult(request_id=request.request_id, model=name, prompt_version=outline.spec().version, payload=payload)]
        store.write_jsonl(home / "requests.jsonl", [request])
        store.write_jsonl(home / "raw.jsonl", raws)
        store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([request])})
        os.utime(home / "raw.jsonl", (at, at))
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "srd", "--name", "two"]) == cli.EXIT_OK
    assert "by outline run two: 2 block(s)" in capsys.readouterr().out
    assert "Quibble" not in (paths.exports_dir(tmp_path) / "two.md").read_text(encoding="utf-8")


def test_answers_collected_for_other_requests_make_no_build(tmp_path, capsys):
    cal, _page, home = ruled_book(tmp_path)
    assert sorting.stored(tmp_path, cal)[0] is not None
    store.write_jsonl(home / "requests.jsonl", sorting.build_requests(cal, pages=[1]))  # asked again of fewer pages, and not collected yet
    assert sorting.stored(tmp_path, cal)[0] is None
    assert cli.main(["--data-dir", str(tmp_path), "export", "--book", "vorls", "--kind", "srd", "--name", "other"]) == cli.EXIT_REFUSED
    assert "its sorted passages cannot be used: the responses were not collected for the requests on disk" in capsys.readouterr().out
