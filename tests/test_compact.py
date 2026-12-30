"""Compaction: what a request holds, what is kept of an answer, every check,
and what a build prints from it. Every word of text here is invented."""

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import compact, prompt, srd, store
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import PageRequest, RawTagResult


def book():
    """Two sections: a rule with its example, a table and a prohibition; and
    a second that says one sentence of the first again."""
    b = BookBuilder()
    throws = b.heading("Throws")
    roll = b.text("To attempt a deed, roll 1d20 and add the deed's bonus. A total of 12 or more succeeds. For example, Mott rolls 9 and adds 3: a 12, so he succeeds.")
    bonuses = b.table([["Deed", "Bonus"], ["Leap", "2"], ["Climb", "1"]])
    twice = b.text("A deed cannot be tried twice in one turn.")
    b.page_turn()
    vaulting = b.heading("Vaulting")
    vault = b.text("A warden may vault a ditch up to 2 spans wide. On 11 or more the vault succeeds.")
    again = b.text("To attempt a deed, roll 1d20 and add the deed's bonus.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    return cal, dict(throws=throws, roll=roll, bonuses=bonuses, twice=twice, vaulting=vaulting, vault=vault, again=again)


GOOD = {
    "throws": ([([1, 2], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "No deed tried twice in a turn.")], [(3, "example", None)]),
    "vaulting": ([([1], "Vault a ditch ≤2 spans."), ([2], "11+: vault succeeds.")], [(3, "repeat", "throws")]),
}


def answer(request, b, said=None, model="served"):
    """`said` maps a section's key to (lines as (numbers, words), cuts as (number, why, twin key or None))."""
    said = GOOD if said is None else said
    sections = [
        {
            "block_id": b[key].id,
            "lines": [{"sentences": numbers, "text": text} for numbers, text in lines],
            "cuts": [{"sentence": n, "why": why, "twin": b[twin].id if twin else ""} for n, why, twin in cuts],
        }
        for key, (lines, cuts) in said.items()
    ]
    return RawTagResult(request_id=request.request_id, prompt_version=compact.PROMPT_VERSION, model=model, payload={"sections": sections})


def one_request(cal):
    (request,) = compact.build_requests(cal)
    return request


# -- requests ----------------------------------------------------------------


def test_a_request_numbers_each_sections_sentences_from_one_and_shows_its_tables_unnumbered():
    cal, b = book()
    request = one_request(cal)
    assert request.request_id == "synth-c00001" and request.cues == {b["throws"].id: "heading", b["vaulting"].id: "heading"}
    said = compact.numbered(compact.by_heading(request)[b["throws"].id], request.cues)
    assert [(i, n) for i, n, _ in said] == [(b["roll"].id, 1), (b["roll"].id, 2), (b["roll"].id, 3), (b["twice"].id, 1)]
    shown = compact.render(request)
    assert "[1] To attempt a deed" in shown and "[4] A deed cannot" in shown and "[1] A warden may vault" in shown
    assert "<table" in shown and "Leap | 2" in shown and "[5]" not in shown


def test_a_small_budget_never_cuts_a_section():
    cal, b = book()
    requests = compact.build_requests(cal, budget=10)
    assert [r.request_id for r in requests] == ["synth-c00001", "synth-c00002"]
    assert [list(compact.by_heading(r)) for r in requests] == [[b["throws"].id], [b["vaulting"].id]]


def test_the_tool_offers_no_field_that_judges_and_the_example_answer_meets_every_check():
    schema = compact.tool_schema()
    assert not prompt.verdict_fields(schema)
    assert compact.render(compact._example_request()) in compact.SYSTEM_PROMPT
    request = compact._example_request()
    raw = RawTagResult(request_id=request.request_id, prompt_version=compact.PROMPT_VERSION, model="m", payload={"sections": [
        {"block_id": "#/texts/40", "lines": [{"sentences": [1, 2], "text": "Vault a ditch ≤2 spans: 1d20 + rank."}, {"sentences": [3], "text": "11+: cleared. Else: fall in, no vault again this turn."}],
         "cuts": [{"sentence": 4, "why": "example"}, {"sentence": 5, "why": "explanation"}]},
        {"block_id": "#/texts/43", "lines": [{"sentences": [1], "text": "Ditch ≤2 spans."}, {"sentences": [2], "text": "Anyone: climb through instead, 1 whole turn."}], "cuts": []},
    ]})
    page = compact.verify(request, raw)
    assert [(s.heading_id, s.held) for s in page.sections] == [("#/texts/40", ""), ("#/texts/43", "")]


# -- what is kept of an answer -----------------------------------------------


def test_an_answer_that_meets_every_check_is_kept_with_its_lines_cuts_and_sources():
    cal, b = book()
    request = one_request(cal)
    page = compact.verify(request, answer(request, b))
    throws, vaulting = page.sections
    assert (throws.held, vaulting.held) == ("", "")
    assert throws.lines[0].says == ((b["roll"].id, 1), (b["roll"].id, 2)) and throws.lines[1].says == ((b["twice"].id, 1),)
    assert [(c.block_id, c.sentence, c.why) for c in throws.cuts] == [(b["roll"].id, 3, "example")]
    assert vaulting.cuts[0].twin == b["throws"].id and vaulting.cuts[0].block_id == b["again"].id
    assert [i for i, _ in throws.sources] == [b["roll"].id, b["twice"].id] and throws.terse < throws.letters


@pytest.mark.parametrize(
    ("key", "lines", "cuts", "held"),
    [
        ("throws", [([1, 2], "Deed: d20 + bonus."), ([4], "No deed tried twice in a turn.")], [(3, "example", None)], "figure_lost"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds, 15+ crits."), ([4], "No deed tried twice in a turn.")], [(3, "example", None)], "figure_added"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "A deed tried twice in a turn.")], [(3, "example", None)], "negation_lost"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds.")], [(3, "example", None)], "sentence_unaccounted"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "No deed twice.")], [(3, "example", None), (4, "explanation", None)], "cut_and_said"),
        ("throws", [([1, 2, 9], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "No deed twice.")], [(3, "example", None)], "sentence_not_in_section"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "  ")], [(3, "example", None)], "line_says_nothing"),
        ("throws", [([1, 2, 4], "Deed: 1d20 + bonus; 12+ succeeds. No deed may be tried twice in one turn, ever, by anyone at all, whoever they are, wherever they are, as stated in full.")], [(3, "example", None)], "longer"),
        ("throws", [([1, 2], "Deed: 1d20 + bonus; 12+ succeeds."), ([4], "No deed twice.")], [(3, "repeat", "vaulting")], "repeat_without_twin"),
        ("vaulting", [([2], "11+: vault succeeds."), ([3], "Deed: 1d20 + bonus.")], [(1, "repeat", "throws")], "repeat_opens_section"),
        ("vaulting", [([1], "Vault a ditch ≤2 spans."), ([3], "Deed: 1d20 + bonus.")], [(2, "repeat", "throws")], "repeat_not_said_there"),
    ],
)
def test_a_section_that_fails_a_check_is_held_with_the_first_it_fails(key, lines, cuts, held):
    cal, b = book()
    request = one_request(cal)
    page = compact.verify(request, answer(request, b, {**GOOD, key: (lines, cuts)}))
    got = {s.heading_id: s.held for s in page.sections}
    assert got[b[key].id] == held
    other = "vaulting" if key == "throws" else "throws"
    assert got[b[other].id] == "" or (key == "throws" and other == "vaulting")  # a repeat's twin is read from the request, not from what was kept


def test_a_figure_written_another_way_is_the_same_figure():
    assert compact.figures("roll 1d20 and add three; the second rank; twice a day; 1,000 coins; a penalty of 2") == compact.figures("d20+3, 2nd rank, x2/day, 1000 coins, -2")
    assert compact.figures("one of them") == compact.figures("you must first roll") == frozenset()
    assert compact.figures("twice a day") == compact.figures("2/day") and compact.figures("4 HD at level 1") == compact.figures("HD4, L1")
    assert compact.figures("seventeen or sixty") == {"17", "60"}
    assert compact._holds("it can't be", compact.NEGATIONS) and not compact._holds("it can be", compact.NEGATIONS)


def test_an_unknown_id_a_block_that_is_no_heading_and_a_second_answer_are_dropped_and_counted():
    cal, b = book()
    request = one_request(cal)
    raw = answer(request, b)
    sections = raw.payload["sections"]
    extra = [{**sections[0], "block_id": "#/texts/999"}, {**sections[0], "block_id": b["roll"].id}, sections[0], "nonsense"]
    page = compact.verify(request, raw.model_copy(update={"payload": {"sections": [*sections, *extra]}}))
    assert len(page.sections) == 2 and page.dropped == {"malformed": 1, "not_a_heading": 1, "repeated": 1, "unknown_block_id": 1}


def test_a_cut_for_no_known_reason_is_no_cut():
    cal, b = book()
    request = one_request(cal)
    page = compact.verify(request, answer(request, b, {**GOOD, "throws": (GOOD["throws"][0], [(3, "dull", None)])}))
    assert page.sections[0].held == "sentence_unaccounted"


def test_an_error_or_no_list_keeps_nothing_and_the_summary_holds_no_word():
    cal, b = book()
    request = one_request(cal)
    failed = compact.verify(request, RawTagResult(request_id=request.request_id, prompt_version="v", model="m", payload=None, error="refused"))
    assert failed.error == "refused" and failed.shown == 2 and not failed.sections
    page = compact.verify(request, answer(request, b))
    said = compact.render_summary([page, failed])
    assert "2 of 4 section(s) answered" in said and "2 section(s) meet every check" in said and "1 example" in said
    assert "deed" not in said.lower() and "vault" not in said.lower()


# -- a build -----------------------------------------------------------------


def made(cal, b, said=None, read=True, loss=False):
    request = one_request(cal)
    page = compact.verify(request, answer(request, b, said))
    sections = {s.heading_id: s for s in page.sections}
    seen = {h: (compact.section_digest(s), loss) for h, s in sections.items()} if read else None
    return compact.Compaction("v/run", sections, seen, "v/read" if read else "")


def texts(comp):
    return {n.block_id: n.text for n in comp.nodes}


def test_a_section_read_again_with_nothing_lost_prints_its_lines_where_its_first_sentence_stood():
    cal, b = book()
    comp = srd.compose(cal, {}, srd.Cut())
    applied = compact.apply(cal, comp, srd.Cut(), made(cal, b))
    got = texts(applied.comp)
    assert got[b["roll"].id] == "Deed: 1d20 + bonus; 12+ succeeds."
    assert got[b["twice"].id] == "No deed tried twice in a turn." and got[b["vault"].id] == "Vault a ditch ≤2 spans. 11+: vault succeeds."
    assert b["again"].id not in got and applied.comp.left_out[b["again"].id] == compact.SAID_IN_A_LINE
    assert got[b["bonuses"].id] == "" and applied.terse == 2 and applied.lines == 4
    assert applied.cuts == {"example": 1, "repeat": 1} and applied.letters[1] < applied.letters[0]


def test_a_line_that_says_a_sentence_this_build_withholds_is_not_printed_and_its_other_sentences_are_the_books():
    cal, b = book()
    withheld = srd.Cut(sentences={b["roll"].id: {2: "for the judge"}})
    comp = srd.compose(cal, {}, withheld)
    applied = compact.apply(cal, comp, withheld, made(cal, b))
    got = texts(applied.comp)
    assert got[b["roll"].id] == "To attempt a deed, roll 1d20 and add the deed's bonus."
    assert "12" not in got[b["roll"].id] and applied.lines_withheld == 1


def test_a_section_not_read_again_or_read_with_a_loss_or_for_other_lines_prints_the_books_words():
    cal, b = book()
    comp = srd.compose(cal, {}, srd.Cut())
    for compaction, why in (
        (made(cal, b, read=False), "not read again"),
        (made(cal, b, loss=True), "a loss found on reading again"),
    ):
        applied = compact.apply(cal, comp, srd.Cut(), compaction)
        assert texts(applied.comp) == texts(comp) and applied.book_words == {why: 2}
    other = made(cal, b)
    other = compact.Compaction(other.run, other.sections, {h: ("0" * 16, False) for h in other.sections}, other.reread_run)
    assert compact.apply(cal, comp, srd.Cut(), other).book_words == {"read again for other lines": 2}


def test_a_section_held_by_a_check_prints_the_books_words():
    cal, b = book()
    comp = srd.compose(cal, {}, srd.Cut())
    held = made(cal, b, {**GOOD, "throws": ([([1, 2], "Deed: d20 + bonus."), ([4], "No deed twice.")], [(3, "example", None)])})
    applied = compact.apply(cal, comp, srd.Cut(), held)
    assert texts(applied.comp)[b["roll"].id] == texts(comp)[b["roll"].id] and applied.book_words == {"figure_lost": 1}


def test_a_repeat_is_printed_when_its_twin_section_prints_nothing_here():
    cal, b = book()
    gone = srd.Cut(blocks={b["roll"].id: "for the judge", b["twice"].id: "for the judge", b["bonuses"].id: "for the judge"})
    comp = srd.compose(cal, {}, gone)
    applied = compact.apply(cal, comp, gone, made(cal, b))
    assert texts(applied.comp)[b["again"].id] == "To attempt a deed, roll 1d20 and add the deed's bonus." and applied.repeats_kept == 1


def test_a_block_the_build_printed_otherwise_than_its_cut_keeps_the_books_words():
    from dataclasses import replace

    cal, b = book()
    comp = srd.compose(cal, {}, srd.Cut())
    odd = replace(comp, nodes=tuple(replace(n, text=n.text + " More.") if n.block_id == b["twice"].id else n for n in comp.nodes))
    applied = compact.apply(cal, odd, srd.Cut(), made(cal, b))
    assert applied.book_words == {"the build printed a block otherwise than its cut": 1} and applied.terse == 1


def test_a_block_that_reads_otherwise_now_keeps_the_books_words():
    cal, b = book()
    compaction = made(cal, b)
    section = compaction.sections[b["throws"].id]
    other_words = section.sources[0][1].replace("deed", "feat")
    stale = section.model_copy(update={"sources": ((b["roll"].id, other_words), *section.sources[1:])})
    compaction = compact.Compaction(compaction.run, {**compaction.sections, b["throws"].id: stale}, {**compaction.read, b["throws"].id: (compact.section_digest(stale), False)}, "r")
    comp = srd.compose(cal, {}, srd.Cut())
    applied = compact.apply(cal, comp, srd.Cut(), compaction)
    assert applied.book_words == {"the book reads otherwise now": 1} and applied.terse == 1


def test_the_newest_run_of_this_extraction_is_read_with_the_newest_second_reading_of_it(tmp_path):
    from ttrpg_extract import paths, reread

    cal, b = book()
    root = tmp_path / "data"
    request = one_request(cal)
    home = paths.compact_dir(root, "synth", compact.PROMPT_VERSION, "m")
    store.write_jsonl(home / "requests.jsonl", [request])
    store.write_jsonl(home / "raw.jsonl", [answer(request, b)])
    store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([request])})
    got, why = compact.stored(root, cal)
    assert why == "" and got.run == f"{compact.PROMPT_VERSION}/m" and got.read is None
    assert {h: got.prints(h) for h in got.sections} == dict.fromkeys(got.sections, "not read again")
    (asked,) = reread.build_requests(cal, got)
    read = paths.reread_dir(root, "synth", reread.PROMPT_VERSION, "m")
    store.write_jsonl(read / "requests.jsonl", [asked])
    listed = [{"block_id": h, "losses": []} for h in got.sections]
    store.write_jsonl(read / "raw.jsonl", [RawTagResult(request_id=asked.request_id, prompt_version=reread.PROMPT_VERSION, model="m", payload={"sections": listed})])
    store.write_json(read / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([asked]), "compaction": got.run})
    again, _ = compact.stored(root, cal)
    assert again.reread_run == f"{reread.PROMPT_VERSION}/m" and {h: again.prints(h) for h in again.sections} == dict.fromkeys(again.sections, "")
    batch = store.read_json(read / "batch.json")
    store.write_json(read / "batch.json", {**batch, "collected_sha": "of other requests"})
    assert compact.stored(root, cal)[0].read is None
    batch = store.read_json(home / "batch.json")
    store.write_json(home / "batch.json", {**batch, "collected_sha": "of other requests"})
    assert compact.stored(root, cal)[0] is None
    store.write_json(home / "batch.json", {**batch, "extraction": "another"})
    assert compact.stored(root, cal)[0] is None
    assert isinstance(PageRequest, type)
