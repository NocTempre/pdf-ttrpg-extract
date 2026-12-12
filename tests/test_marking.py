"""The marking page: what is drawn, what the page shows, and how answers are
read back. Every word of text here is invented."""

import json
import re
from collections import Counter

import pytest
from synth import PAGE_H, BookBuilder, profile_for

from ttrpg_extract import gates, marking, modelparts
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox, Finding, GateReport, Judgements, MarkItem, MarkSample, RawTagResult

ONE = "When vaulting, a warden gains a +2 bonus to gribble throws against mired foes."
TWO = "A mired warden suffers a -2 penalty to gribble throws until the Long Thaw ends."
THREE = "No hop that is mired may vault, and gribble throws made in the Long Thaw are halved."
FOUR = "The old road runs north; a mired cart is left where it stands."


def book(extra=()):
    b = BookBuilder()
    b.heading("Vaulting")
    one, two = b.text(ONE), b.text(TWO)
    b.page_turn()
    three, four = b.text(THREE), b.text(FOUR)
    for text in extra:
        b.text(text)
    built = b.build()
    return Calibration(built, profile_for(built)), (one, two, three, four)


def run_that_located(cal, block, *quotes, pages=None):
    """A collected run in which the model located `quotes` as terms in
    `block`. Only the requests of `pages` came back."""
    requests = modelparts.build_requests(cal)
    parts = [{"block_id": block.id, "role": "term", "quote": q} for q in quotes]
    raws = [
        RawTagResult(
            request_id=r.request_id,
            prompt_version=modelparts.PROMPT_VERSION,
            model="served",
            payload={"parts": parts if block.id in {b.id for b in r.blocks} else []},
        )
        for r in requests
        if pages is None or r.page in pages
    ]
    return modelparts.Run("served", requests, modelparts.verify_all(requests, raws))


def marks(reading, frame):
    return [(c.block.id, c.keyword, c.source) for c in reading.frames[frame]]


# -- the frames ------------------------------------------------------------


def test_without_a_run_nothing_is_added_and_every_mark_is_in_a_frame():
    cal, (one, two, three, four) = book()
    reading = marking.read(cal)
    assert marks(reading, "added") == [] and reading.excluded == {} and reading.support == {}
    assert marks(reading, "registered") == [(b.id, "gribble throw", "registered case") for b in (one, two, three)]
    assert marks(reading, "printed") == [(b.id, "long thaw", "name") for b in (two, three)]
    assert reading.blocks == 4


def test_a_located_term_is_added_wherever_it_is_printed_and_the_rest_keep_their_frames():
    cal, (one, two, three, four) = book()
    reading = marking.read(cal, [run_that_located(cal, one, "mired")])
    # Located once, in one block: marked in every block that prints it, and counted as located in one.
    assert marks(reading, "added") == [(b.id, "mired", "registered located") for b in (one, two, three, four)]
    assert reading.support == {"mired": 1}
    assert len(reading.frames["registered"]) == 3 and len(reading.frames["printed"]) == 2
    assert reading.excluded == {}


def test_a_block_no_run_read_and_a_skipped_page_are_left_out_and_counted_by_frame():
    cal, (one, two, three, four) = book()
    half = run_that_located(cal, one, "mired", pages={1})
    reading = marking.read(cal, [half])
    assert {c.block.id for cs in reading.frames.values() for c in cs} == {one.id, two.id}
    assert reading.excluded == {
        "added, block no run read": 2,
        "registered, block no run read": 1,
        "printed, block no run read": 1,
    }
    skipped = marking.read(cal, [run_that_located(cal, one, "mired")], skip_pages=[1])
    assert {c.block.id for cs in skipped.frames.values() for c in cs} == {three.id, four.id}
    assert skipped.excluded == {"added, page skipped": 2, "registered, page skipped": 2, "printed, page skipped": 1}


RUNNING = "Sold to a synthetic reader, order"


def test_a_block_that_holds_the_line_this_book_repeats_is_never_drawn():
    b = BookBuilder()
    b.heading("Vaulting")
    place = BBox(x0=5.0, top=PAGE_H - 10.0, x1=199.0, bottom=PAGE_H - 4.0)
    body = []
    for n, text in enumerate((ONE, TWO, THREE, FOUR)):
        if n:
            b.page_turn()
        body.append(b.text(text))
        b.add(f"{RUNNING} {n}", "page_footer", furniture=True, bbox=place)
    merged = b.text(f"A mired cart blocks the road in the Long Thaw. {RUNNING} 77")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    reading = marking.read(cal, [run_that_located(cal, body[0], "mired")])
    assert {c.block.id for cs in reading.frames.values() for c in cs} == {x.id for x in body}
    assert reading.excluded and all(why.endswith(", block holds a line the book repeats") for why in reading.excluded)
    assert reading.excluded["added, block holds a line the book repeats"] == 1


def test_an_at_sign_or_a_long_number_in_a_rule_leaves_no_block_out():
    # What a stamp is made of is read from the book. This one repeats no line, and a rule may print either mark.
    extra = ["A mired clerk keeps the G@W rolls of the Long Thaw.", "A mired cart of lot 1234567 stands, order no 7."]
    cal, blocks = book(extra=extra)
    reading = marking.read(cal, [run_that_located(cal, blocks[0], "mired")])
    assert reading.excluded == {}
    assert len({c.block.id for c in reading.frames["added"]}) == len(blocks) + len(extra)
    assert "nothing was checked" in gates.gate_repeats(cal).note


# -- the draw --------------------------------------------------------------


def drawn(seed=0, **sizes):
    cal, blocks = book()
    reading = marking.read(cal, [run_that_located(cal, blocks[0], "mired")])
    return cal, marking.draw(cal, reading, seed=seed, sizes=sizes or marking.SIZES, runs=["served"], prompt_version="p")


def test_a_draw_is_the_same_for_one_seed_and_never_larger_than_its_frame():
    cal, sample = drawn()
    assert sample == drawn()[1] and sample.digest == drawn()[1].digest
    assert sample.frames == {"added": 4, "registered": 3, "printed": 2} and len(sample.items) == 9
    assert sample.extraction == cal.book.extraction_id and sample.runs == ("served",)
    small = drawn(added=2, registered=1, printed=0)[1]
    assert [sum(1 for i in small.items if i.frame == f) for f in marking.FRAMES] == [2, 1, 0]
    assert small.frames == sample.frames  # what the frames hold does not depend on how much is drawn
    assert small.digest != sample.digest


def test_another_seed_draws_other_marks():
    picks = {tuple(sorted((i.block_id, i.start) for i in drawn(seed, added=1, registered=1, printed=1)[1].items)) for seed in range(12)}
    assert len(picks) > 1


def test_every_item_points_at_its_words_and_knows_its_keyword():
    cal, sample = drawn()
    for item in sample.items:
        words = cal.by_id[item.block_id].text[item.start : item.end]
        assert words.casefold().startswith(item.keyword.split()[0])
        assert item.printings == sample.frames[item.frame]  # one keyword in each frame of this book
        assert item.support == (1 if item.frame == "added" else 0)
    assert [i.id for i in sample.items] == [f"m{n:03d}" for n in range(1, 10)]


def test_printings_of_one_keyword_are_shown_together():
    cal, sample = drawn()
    shown = marking.cards(sample)
    assert sorted(len(card) for card in shown) == [2, 3, 4]
    assert all(len({i.keyword for i in card}) == 1 for card in shown)
    assert [i.id for card in shown for i in card] == [i.id for i in sample.items]


def test_the_draw_report_is_counts_only():
    cal, sample = drawn()
    report = marking.render_draw(sample)
    assert "4 drawn of 4 marks" in report and "9 marks on 3 cards" in report and sample.digest in report
    for word in ("mired", "gribble", "thaw", "warden"):
        assert word not in report.casefold()


# -- the page --------------------------------------------------------------


def page_json(html):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))


def test_the_page_shows_the_words_in_their_text_and_nothing_the_reader_knew():
    cal, sample = drawn()
    html = marking.render_page(cal, sample)
    data = page_json(html)
    assert data["sample"] == sample.digest and data["extraction"] == sample.extraction and data["book"] == "synth"
    items = [item for card in data["cards"] for item in card]
    assert [i["id"] for i in items] == [i.id for i in sample.items]
    assert all(set(i) == {"id", "page", "folio", "block", "before", "words", "after"} for i in items)
    for shown, item in zip(items, sample.items):
        text = cal.by_id[item.block_id].text
        assert shown["before"] + shown["words"] + shown["after"] == text and shown["words"] == text[item.start : item.end]
    # Blind: no frame, no source, no count of printings or of blocks located in.
    raw = json.dumps(data)
    for hidden in ("added", "registered", "printed", "located", "support", "keyword", "source"):
        assert hidden not in raw
    assert "http" not in html  # one file, and no request to anywhere


def test_a_long_block_is_cut_at_a_space_on_both_sides():
    filler = " ".join(["murth"] * 80)
    cal, blocks = book(extra=[f"{filler} a mired gate {filler}"])
    reading = marking.read(cal, [run_that_located(cal, blocks[0], "mired")])
    sample = marking.draw(cal, reading, sizes={"added": 99})
    last = [i for card in page_json(marking.render_page(cal, sample))["cards"] for i in card if i["before"].endswith("murth a ")]
    (shown,) = last
    assert shown["before"].startswith("…murth") and shown["after"].endswith("murth…")
    assert len(shown["before"]) <= marking.CONTEXT_CHARS + 1 and len(shown["after"]) <= marking.CONTEXT_CHARS + 1


def test_text_cannot_close_the_script_it_is_carried_in():
    cal, blocks = book(extra=["A mired gate </script><b>opens</b> at dusk."])
    reading = marking.read(cal, [run_that_located(cal, blocks[0], "mired")])
    html = marking.render_page(cal, marking.draw(cal, reading, sizes={"added": 99}))
    assert html.count("</script>") == 2 and "<b>opens" not in html
    assert any("</script><b>opens</b>" in i["after"] for card in page_json(html)["cards"] for i in card)


def test_a_sample_of_another_extraction_is_not_drawn_on_this_one():
    cal, sample = drawn()
    other, _ = book(extra=["One more line of invented prose."])
    with pytest.raises(marking.MarkingError, match="another extraction"):
        marking.render_page(other, sample)


def test_a_drawn_block_the_repeats_gate_lists_stops_the_page(monkeypatch):
    cal, sample = drawn()
    listed = sample.items[0].block_id
    finding = Finding(gate="repeats", key=listed, block_id=listed, page=1, snippet="holds a line on 3 of 4 pages")
    report = GateReport(gate="repeats", status="fail", total=4, checked=4, findings=(finding,))
    monkeypatch.setattr(gates, "gate_repeats", lambda cal: report)
    with pytest.raises(marking.MarkingError, match="repeats on half the pages"):
        marking.render_page(cal, sample)


def test_write_puts_the_sample_and_the_page_side_by_side(tmp_path):
    from ttrpg_extract import store
    from ttrpg_extract.models import MarkSample

    cal, sample = drawn()
    page = marking.write(cal, sample, tmp_path / "marking")
    assert page.name == marking.PAGE_FILE and page.read_text(encoding="utf-8").startswith("<!doctype html>")
    stored = store.read_model(tmp_path / "marking" / marking.SAMPLE_FILE, MarkSample)
    # The file is written with sorted keys: the sample read back must still be the one the page names.
    assert stored == sample and stored.digest == sample.digest
    assert f'"sample":"{stored.digest}"' in page.read_text(encoding="utf-8")


# -- the answers -----------------------------------------------------------


def answers(drawn_sample, given, **changes):
    base = dict(book=drawn_sample.book, extraction=drawn_sample.extraction, sample=drawn_sample.digest, verdicts=given)
    base.update(changes)
    return Judgements(**base)


def test_answers_are_counted_by_frame_and_the_added_frame_again_by_support():
    cal, sample = drawn()
    added = [i.id for i in sample.items if i.frame == "added"]
    registered = [i.id for i in sample.items if i.frame == "registered"]
    given = {added[0]: "term", added[1]: "extent", added[2]: "not", added[3]: "unsure", registered[0]: "term"}
    tallies = {t.label: t for t in marking.score(sample, answers(sample, given))}
    assert list(tallies) == ["added", "registered", "printed", "added, located in 1 block"]
    a = tallies["added"]
    assert (a.drawn, a.term, a.extent, a.not_term, a.unsure, a.decided, a.unanswered) == (4, 1, 1, 1, 1, 3, 0)
    assert tallies["added, located in 1 block"] == marking.Tally("added, located in 1 block", 4, 1, 1, 1, 1)
    assert (tallies["registered"].decided, tallies["registered"].unanswered) == (1, 2)
    assert tallies["printed"].decided == 0 and tallies["printed"].unanswered == 2


def test_the_score_says_what_was_not_answered_and_prints_no_words():
    cal, sample = drawn()
    added = [i.id for i in sample.items if i.frame == "added"]
    report = marking.render_score(sample, marking.score(sample, answers(sample, {added[0]: "term", added[1]: "not"})))
    assert "added: drawn 4 of 4 in the frame; term 1, wrong extent 0, not a term 1, unsure 0, not answered 2" in report
    assert "at its extent 50% (9 to 91); touching a term 50% (9 to 91); 2 unanswered" in report
    assert "printed: drawn 2 of 2 in the frame" in report and "no answer to read" in report
    assert "Not measured" in report
    for word in ("mired", "gribble", "thaw"):
        assert word not in report.casefold()


def test_wilson():
    assert marking.wilson(0, 0) is None
    low, high = marking.wilson(5, 10)
    assert round(low, 3) == 0.237 and round(high, 3) == 0.763
    low, high = marking.wilson(10, 10)
    assert round(high, 9) == 1.0 and 0.72 < low < 0.73


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"book": "other"}, "book 'other'"),
        ({"extraction": "0" * 16}, "another extraction"),
        ({"sample": "f" * 16}, "another draw"),
        ({"verdicts": {"m999": "term"}}, "does not hold, first m999"),
    ],
)
def test_answers_that_are_not_of_this_sample_are_refused(changes, why):
    cal, sample = drawn()
    with pytest.raises(marking.MarkingError, match=why):
        marking.score(sample, answers(sample, {}, **changes))


# -- the check -------------------------------------------------------------

CELLS = (("added", 2), ("added", 1), ("registered", 0), ("printed", 0))


def hand_sample():
    """A sample written by hand: four keywords in each cell of the check's
    draw, two marks of each. No text is needed to draw a check or to read one."""
    items = []
    for frame, support in CELLS:
        for word in range(4):
            for _ in range(2):
                at = len(items) + 1
                items.append(
                    MarkItem(
                        id=f"m{at:03d}", frame=frame, block_id=f"b{at}", page=1, start=0, end=1,
                        keyword=f"{frame}{support}-{word}", source="made", printings=2, support=support,
                    )
                )  # fmt: skip
    return MarkSample(book="synth", extraction="e" * 16, seed=0, frames={"added": 16, "registered": 8, "printed": 8}, items=tuple(items))


def first_answers(of, **changes):
    """In every cell: two keywords answered term, one not, one wrong extent;
    the last keyword of the printed frame is left unsure."""
    given = {}
    for item in of.items:
        word = item.keyword.rsplit("-", 1)[1]
        given[item.id] = "unsure" if item.keyword == "printed0-3" else {"0": "term", "1": "term", "2": "not", "3": "extent"}[word]
    return answers(of, given, **changes)


def checked(seed=0, **kwargs):
    sample = hand_sample()
    return sample, marking.check_draw(sample, first_answers(sample), first_sha="a" * 64, seed=seed, **kwargs)


def test_a_check_shows_one_mark_of_each_drawn_keyword_and_every_unsure_mark():
    sample, check = checked()
    by_id = {i.id: i for i in sample.items}
    shown = [by_id[i] for i in check.ids]
    unsure = [i for i in shown if check.first[i.id] == "unsure"]
    assert sorted(i.id for i in unsure) == ["m031", "m032"]  # both marks of the keyword left unsure
    rest = [i for i in shown if i not in unsure]
    assert len({i.keyword for i in rest}) == len(rest) == 15  # per cell: two term, one not, one extent; none of extent in printed
    assert Counter(check.first[i.id] for i in rest) == {"term": 8, "not": 4, "extent": 3}
    assert set(check.first) == set(check.ids) and check.sample == sample.digest and check.first_sha == "a" * 64
    assert check.sizes == {"term": 3, "extent": 1, "not": 2} and check.left_out == {}


def test_a_check_is_the_same_for_one_seed_and_is_capped_by_its_sizes():
    sample, check = checked()
    assert check == checked()[1] and check.digest == checked()[1].digest
    assert checked(seed=1)[1].ids != check.ids
    small = checked(sizes={"term": 1})[1]
    assert Counter(small.first.values()) == {"term": 4, "unsure": 2} and small.sizes == {"term": 1, "extent": 0, "not": 0}


def test_a_keyword_the_second_reader_was_told_is_never_drawn_and_is_counted():
    sample, check = checked(told=["m002", "m001", "m013"])
    by_id = {i.id: i for i in sample.items}
    assert check.told == ("m001", "m002", "m013")
    assert not {by_id[i].keyword for i in check.ids} & {"added2-0", "added1-2"}
    assert check.left_out == {marking.TOLD: 4}
    with pytest.raises(marking.MarkingError, match="told item.s. are not in the sample, first m999"):
        checked(told=["m999"])


def test_a_mark_the_first_reader_did_not_answer_is_not_drawn():
    sample = hand_sample()
    first = first_answers(sample)
    silent = answers(sample, {k: v for k, v in first.verdicts.items() if k not in ("m001", "m002")})
    check = marking.check_draw(sample, silent, first_sha="a" * 64)
    assert "m001" not in check.ids and "m002" not in check.ids and check.left_out == {marking.FIRST_SILENT: 2}


@pytest.mark.parametrize(
    "changes, why",
    [({"sample": "f" * 16}, "another draw"), ({"check": "c" * 16}, "given on a check page"), ({"book": "other"}, "book 'other'")],
)
def test_a_check_is_drawn_only_from_answers_to_this_marking_page(changes, why):
    sample = hand_sample()
    with pytest.raises(marking.MarkingError, match=why):
        marking.check_draw(sample, first_answers(sample, **changes), first_sha="a" * 64)


def test_the_check_report_is_counts_only():
    sample, check = checked()
    report = marking.render_check_draw(sample, check)
    assert f"check     {check.digest} of sample {sample.digest}, seed 0; first reader's file sha256 aaaaaaaaaaaa" in report
    assert "shown     17 marks, one card each: term 8, extent 3, not 4, unsure 2" in report
    assert "    added, located in 2+ blocks: term 2, extent 1, not 1, unsure 0" in report
    assert "    printed: term 2, extent 0, not 1, unsure 2" in report and "left out  none" in report


def real_check():
    cal, sample = drawn()
    first = answers(sample, {item.id: "term" for item in sample.items})
    return cal, sample, marking.check_draw(sample, first, first_sha="b" * 64)


def test_the_check_page_shows_one_mark_a_card_and_neither_readers_answers():
    cal, sample, check = real_check()
    html = marking.render_check_page(cal, sample, check)
    data = page_json(html)
    assert data["check"] == check.digest and data["sample"] == sample.digest
    assert [[i["id"] for i in card] for card in data["cards"]] == [[i] for i in check.ids] and len(check.ids) == 3
    raw = json.dumps(data)
    for hidden in ("added", "registered", "printed", "located", "support", "keyword", "source", "term", "unsure", "first"):
        assert hidden not in raw
    assert "<title>Check: synth</title>" in html and '"ttrpg-check:" + data.check' in html and "Copy answers" in html
    assert ", check: data.check}" in html and '"check-" + data.book' in html
    assert "http" not in html and not re.search(r"__[A-Z]+__", html)


def test_the_marking_page_is_not_a_check_page():
    cal, sample = drawn()
    html = marking.render_page(cal, sample)
    assert "<title>Marking: synth</title>" in html and '"ttrpg-marks:" + data.sample' in html
    assert "Copy answers" not in html and "ttrpg-check" not in html and "check" not in page_json(html)
    assert "sample: data.sample, verdicts: verdicts};" in html and not re.search(r"__[A-Z]+__", html)


def test_writing_a_check_leaves_the_sample_and_its_page_alone(tmp_path):
    cal, sample, check = real_check()
    marking.write(cal, sample, tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in (marking.SAMPLE_FILE, marking.PAGE_FILE)}
    page = marking.write_check(cal, sample, check, tmp_path / "check")
    assert page == tmp_path / "check" / marking.PAGE_FILE and page.exists()
    assert json.loads((tmp_path / "check" / marking.CHECK_FILE).read_text(encoding="utf-8"))["ids"] == list(check.ids)
    assert {name: (tmp_path / name).read_bytes() for name in before} == before


def second_answers(of, shown, given, **changes):
    return answers(of, given, **{"check": shown.digest, **changes})


def test_agreement_is_the_first_answer_against_the_second_in_counts():
    sample, check = checked()
    given = dict(check.first)
    flipped = next(i for i in check.ids if check.first[i] == "term")
    extent = next(i for i in check.ids if check.first[i] == "extent")
    silent = next(i for i in check.ids if check.first[i] == "not")
    given[flipped], given[extent] = "not", "term"
    del given[silent]
    for i in check.ids:
        if check.first[i] == "unsure":
            given[i] = "term"
    table = marking.agree(sample, check, second_answers(sample, check, given))
    assert table[("term", "term")] == 7 and table[("term", "not")] == 1 and table[("extent", "term")] == 1
    assert table[("extent", "extent")] == 2 and table[("not", "not")] == 3 and table[("not", "")] == 1 and table[("unsure", "term")] == 2
    report = marking.render_agree(check, table)
    assert "    term           8 shown: 7, 0, 1, 0, 0" in report and "    unsure         2 shown: 2, 0, 0, 0, 0" in report
    assert "same answer on 12 of 14 marks both readers decided: 86% (60 to 96)" in report
    assert "same side (term or wrong extent against not a term) on 13 of 14: 93%" in report
    assert "1 shown mark(s) not answered: this is not the check that was drawn" in report
    assert "no share of any frame can be read from it" in report
    for hidden in ("added", "registered", "printed"):
        assert hidden not in report


def test_answers_not_given_on_this_checks_page_are_refused():
    sample, check = checked()
    for changes, why in (
        ({"check": None}, "they name no check"),
        ({"check": "0" * 16}, "not given on this check's page"),
        ({"sample": "f" * 16}, "another draw"),
    ):
        with pytest.raises(marking.MarkingError, match=why):
            marking.agree(sample, check, second_answers(sample, check, {}, **changes))
    hidden = next(i.id for i in sample.items if i.id not in check.ids)
    with pytest.raises(marking.MarkingError, match=f"the check does not show, first {hidden}"):
        marking.agree(sample, check, second_answers(sample, check, {hidden: "term"}))


def test_answers_given_on_a_check_page_are_not_scored_by_frame():
    sample, check = checked()
    with pytest.raises(marking.MarkingError, match="no frame share can be read"):
        marking.score(sample, second_answers(sample, check, dict(check.first)))


def test_a_check_of_another_sample_is_not_read():
    sample, check = checked()
    other = sample.model_copy(update={"seed": 9})
    with pytest.raises(marking.MarkingError, match="drawn from another sample"):
        marking.render_check_draw(other, check)


def test_the_check_page_holds_its_cards_in_the_file_for_a_viewer_that_runs_no_script():
    cal, sample, check = real_check()
    html = marking.render_check_page(cal, sample, check)
    shown = re.search(r'<main id="cards">(.*?)</main>', html, re.S).group(1)
    data = page_json(html)
    assert shown.count('<section class="card">') == len(check.ids) == 3
    for at, card in enumerate(data["cards"], 1):
        assert f"<mark>{card[0]['words']}</mark>" in shown and f"Card {at} of 3 \u00b7 page {card[0]['page']}" in shown
    for hidden in ("added", "registered", "printed", "m00", "unsure"):
        assert hidden not in shown
    assert 'id="static"' in html and 'host.textContent = "";' in html
    # Shown without its script, the page offers nothing that needs the script; the script takes that back.
    assert '<body class="still">' in html and ".still header button, .still .live { display: none; }" in html
    assert 'document.body.classList.remove("still");' in html and html.count('class="live"') == 1
    # The marking page is unchanged: its cards are drawn by its script and its file holds none.
    plain = marking.render_page(cal, sample)
    assert '<main id="cards"></main>' in plain and 'id="static"' not in plain and "host.textContent" not in plain
    assert "<body>" in plain and "still" not in plain


def test_text_in_a_card_cannot_end_the_markup_it_is_written_into(monkeypatch):
    cal, sample, check = real_check()
    page = marking.check_page_data(cal, sample, check)
    page["cards"][0][0]["before"] = '</main><script>alert(1)</script> __DATA__ & "x" '
    monkeypatch.setattr(marking, "check_page_data", lambda *a: page)
    html = marking.render_check_page(cal, sample, check)
    shown = re.search(r'<main id="cards">(.*?)</main>', html, re.S).group(1)
    assert "&lt;/main&gt;&lt;script&gt;alert(1)&lt;/script&gt; __DATA__ &amp;" in shown and shown.count("<section") == 3
    assert page_json(html)["cards"][0][0]["before"].startswith("</main>")


def test_answers_given_as_digits_are_read_in_the_order_the_cards_are_shown():
    sample, check = checked()
    digits = "1 2 3 4 0, " + "1" * (len(check.ids) - 5)
    second = marking.from_digits(check, digits)
    assert second.check == check.digest and second.sample == sample.digest and second.book == "synth"
    assert [second.verdicts.get(i) for i in check.ids[:5]] == ["term", "extent", "not", "unsure", None]
    assert sum(marking.agree(sample, check, second).values()) == len(check.ids)
    with pytest.raises(marking.MarkingError, match="3 answer.s. were given for the 17 cards"):
        marking.from_digits(check, "123")
    with pytest.raises(marking.MarkingError, match="2 character.s. are not an answer"):
        marking.from_digits(check, "x9" + "1" * 15)
