"""The outline request: what it holds, what is kept of a response, and how the
flow is cut. Every word of text here is invented."""

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import outline, prompt, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import RawTagResult


def book():
    """Six pages: a title, a contents page, two chapters, a list of people, a licence."""
    b = BookBuilder()
    title = b.heading("The Gribble Road")
    b.text("Printed for the wardens of the salt marsh.")
    b.page_turn()
    contents = b.heading("What Is Inside")
    listing = b.table([["Vaulting", "3"], ["Mired Foes", "4"]])
    b.page_turn()
    vaulting = b.heading("Vaulting")
    rule = b.text("When vaulting, a warden gains a +2 bonus to gribble throws.")
    b.page_turn()
    mired = b.heading("Mired Foes")
    b.text("A mired foe cannot answer a thrown gribble stone.")
    b.page_turn()
    friends = b.heading("Friends of the Road")
    quorl = b.heading("Anselm Quorl", level=2)
    b.text("Brindle Voss, Ossa Marrin, Tam Fennick")
    b.page_turn()
    licence = b.heading("Open Play Licence")
    b.text("This text may be copied by any warden of the road.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    return cal, dict(
        title=title, contents=contents, listing=listing, vaulting=vaulting, rule=rule, mired=mired, friends=friends, quorl=quorl, licence=licence
    )


def answer(request, *claims, model="served"):
    payload = {"sections": [{"block_id": block.id, "kind": kind, "quote": quote} for block, kind, quote in claims]}
    return RawTagResult(request_id=request.request_id, prompt_version=outline.PROMPT_VERSION, model=model, payload=payload)


# -- the request -----------------------------------------------------------


def test_the_request_holds_every_heading_and_no_text_under_one():
    cal, b = book()
    request = outline.build_request(cal)
    assert request.request_id == "synth-outline" and request.page == 0 and request.context_before == ()
    assert [x.id for x in request.blocks] == [
        b[k].id for k in ("title", "contents", "vaulting", "mired", "friends", "quorl", "licence")
    ]
    shown = outline.render(request)
    assert "Vaulting</heading>" in shown and f'<heading id="{b["quorl"].id}" level="2">Anselm Quorl</heading>' in shown
    assert '<page n="5">' in shown and "gribble throws" not in shown and "Brindle Voss" not in shown and "<contents" not in shown


def test_a_named_contents_page_goes_beside_the_headings_and_cannot_be_cited():
    cal, b = book()
    request = outline.build_request(cal, contents_pages=[2])
    assert [x.id for x in request.context_before] == [b["listing"].id]
    shown = outline.render(request)
    assert shown.index("<contents") < shown.index("Mired Foes | 4") < shown.index("</contents>") < shown.index('<page n="1">')
    # The table is context: a start cited from it is an unknown id.
    result = outline.verify(request, answer(request, (b["listing"], "contents", "Vaulting | 3")))
    assert result.starts == () and result.dropped == {"unknown_block_id": 1}


def test_a_skipped_page_sends_neither_its_headings_nor_its_contents_text():
    cal, b = book()
    request = outline.build_request(cal, contents_pages=[2], skip_pages=[2, 5])
    assert {x.page for x in request.blocks} == {1, 3, 4, 6} and request.context_before == ()


def test_an_unreadable_character_is_never_shown_and_the_heading_can_still_be_cited():
    b = BookBuilder()
    head = b.heading("Mistfall" + chr(0xFFFD) * 3 + " Reach")
    b.text("A warden adrift in the Mistfall Reach sinks.")
    built = b.build()
    cal = Calibration(built, profile_for(built))
    request = outline.build_request(cal)
    assert chr(0xFFFD) not in outline.render(request)
    assert [s.block_id for s in outline.verify(request, answer(request, (head, "body", "Mistfall Reach"))).starts] == [head.id]


def test_the_tool_offers_kinds_and_no_field_that_judges():
    schema = outline.tool_schema()
    assert prompt.verdict_fields(schema) == ()
    section = schema["properties"]["sections"]["items"]
    assert set(section["properties"]) == {"block_id", "kind", "quote"}
    # No kind stands for doubt: a heading the model cannot place is left uncited.
    assert not {"unsure", "unknown", "other"} & set(section["properties"]["kind"]["enum"])
    assert outline.spec().version == outline.PROMPT_VERSION and outline.PROMPT_VERSION.startswith("outline1-")


def test_the_estimate_is_one_request_and_grows_with_the_contents_page():
    cal, _ = book()
    plain = tagger.estimate([outline.build_request(cal)], outline.spec())
    with_contents = tagger.estimate([outline.build_request(cal, contents_pages=[2])], outline.spec())
    assert plain["requests"] == 1 and with_contents["user_chars"] > plain["user_chars"]


def test_the_layouts_index_label_gives_candidate_pages_or_says_it_cannot():
    doc = {
        "tables": [
            {"label": "document_index", "prov": [{"page_no": 2}]},
            {"label": "table", "prov": [{"page_no": 3}]},
            {"label": "document_index", "prov": [{"page_no": 9}, {"page_no": 10}]},
        ]
    }
    assert outline.labelled_index_pages(doc) == (2, 9, 10)
    assert outline.labelled_index_pages({}) == () and outline.labelled_index_pages(None) is None


# -- re-execution ----------------------------------------------------------


def test_a_start_is_kept_only_for_a_heading_of_the_request_with_its_own_words():
    cal, b = book()
    request = outline.build_request(cal)
    raw = answer(
        request,
        (b["vaulting"], "body", "Vaulting"),
        (b["rule"], "body", "When vaulting"),  # a block of running text: never in the request
        (b["mired"], "names", "Friends of the Road"),  # the id of one heading with the words of another
        (b["friends"], "names", "Friends"),  # a word of the heading is not the heading
        (b["licence"], "licence", "  "),
        (b["vaulting"], "front", "Vaulting"),  # a second claim on a heading: the first stands
        (b["title"], "front", "The Gribble Road"),
    )
    raw.payload["sections"].append({"block_id": b["contents"].id, "kind": "unsure", "quote": "What Is Inside"})
    result = outline.verify(request, raw)
    # Kept in the order of the book, whatever order they were given in.
    assert [(s.block_id, s.kind) for s in result.starts] == [(b["title"].id, "front"), (b["vaulting"].id, "body")]
    assert result.claimed == 8
    assert result.dropped == {"empty_quote": 1, "malformed": 1, "quote_not_found": 2, "repeated": 1, "unknown_block_id": 1}
    # Every dropped claim that names a heading of the book is remembered, in the book's order; a kept heading is not.
    assert result.unplaced == tuple(b[k].id for k in ("contents", "mired", "friends", "licence"))


def test_a_dropped_start_still_cuts_so_the_part_before_does_not_run_on():
    cal, b = book()
    request = outline.build_request(cal)
    raw = answer(
        request,
        (b["contents"], "contents", "What Is Inside"),
        (b["vaulting"], "body", "Vaulting and Leaping"),  # the right heading, the wrong words
        (b["friends"], "names", "Friends of the Road"),
    )
    result = outline.verify(request, raw)
    assert [s.kind for s in result.starts] == ["contents", "names"] and result.unplaced == (b["vaulting"].id,)
    found = outline.parts(cal, result)
    # The two chapters are not contents: they are unassigned, which is read.
    assert [(p.kind, p.pages) for p in found] == [
        ("unassigned", (1, 1)),
        ("contents", (2, 2)),
        ("unassigned", (3, 4)),
        ("names", (5, 6)),
    ]
    assert outline.kinds_by_block(found)[b["rule"].id] == "unassigned"
    assert "1 dropped at a heading of the book" in outline.render_summary(cal, result)
    # A kind the tool does not offer is dropped the same way and cuts the same way.
    raw.payload["sections"][1] = {"block_id": b["vaulting"].id, "kind": "unsure", "quote": "Vaulting"}
    again = outline.verify(request, raw)
    assert again.dropped == {"malformed": 1} and again.unplaced == (b["vaulting"].id,)


def test_a_failed_or_shapeless_response_is_an_error_and_cuts_nothing():
    cal, _ = book()
    request = outline.build_request(cal)
    failed = RawTagResult(request_id=request.request_id, prompt_version=outline.PROMPT_VERSION, model="served", payload=None, error="expired")
    assert outline.verify(request, failed).error == "expired"
    shapeless = failed.model_copy(update={"payload": {"sections": "none"}, "error": None})
    result = outline.verify(request, shapeless)
    assert result.error == "schema_invalid" and outline.render_summary(cal, result) == "outline   error: schema_invalid"


# -- the parts -------------------------------------------------------------


def cut(*claims_of):
    cal, b = book()
    request = outline.build_request(cal)
    result = outline.verify(request, answer(request, *[(b[name], kind, b[name].text) for name, kind in claims_of]))
    return cal, b, result


def test_the_flow_is_cut_at_every_start_and_every_block_is_in_one_part():
    cal, b, result = cut(("contents", "contents"), ("vaulting", "body"), ("friends", "names"), ("licence", "licence"))
    found = outline.parts(cal, result)
    assert [(p.kind, p.start_id, p.pages) for p in found] == [
        ("unassigned", None, (1, 1)),  # before the first cited heading: read like body
        ("contents", b["contents"].id, (2, 2)),
        ("body", b["vaulting"].id, (3, 4)),  # the chapter nobody cited stays in the part it falls in
        ("names", b["friends"].id, (5, 5)),
        ("licence", b["licence"].id, (6, 6)),
    ]
    assert [x.id for p in found for x in p.blocks] == [x.id for x in cal.flow]
    kinds = outline.kinds_by_block(found)
    assert kinds[b["rule"].id] == "body" and kinds[b["quorl"].id] == "names" and kinds[b["title"].id] == "unassigned"
    assert outline.whole_pages(found) == {"unassigned": (1,), "contents": (2,), "body": (3, 4), "names": (5,), "licence": (6,)}


def test_a_page_two_kinds_share_is_whole_in_neither():
    cal, b, result = cut(("title", "front"), ("quorl", "names"))
    whole = outline.whole_pages(outline.parts(cal, result))
    assert whole == {"front": (1, 2, 3, 4), "names": (6,)}  # page 5 opens as front and turns to names


def test_with_no_start_kept_the_whole_book_is_unassigned():
    cal, _, result = cut()
    (only,) = outline.parts(cal, result)
    assert only.kind == "unassigned" and len(only.blocks) == len(cal.flow)


# -- what is left unread ---------------------------------------------------


def test_names_licence_index_and_contents_are_unread_and_front_and_body_are_read():
    cal, b, result = cut(("title", "front"), ("contents", "contents"), ("vaulting", "body"), ("friends", "names"), ("licence", "licence"))
    why = outline.unread(outline.parts(cal, result))
    assert why[b["listing"].id] == "contents" and why[b["quorl"].id] == "names" and why[b["licence"].id] == "licence"
    # Front is read: an introduction can fall on either side. Body and unassigned are always read.
    assert b["title"].id not in why and b["rule"].id not in why and b["mired"].id not in why
    assert set(why.values()) == {"contents", "names", "licence"}
    assert "front" not in outline.UNREAD_KINDS and "advert" not in outline.UNREAD_KINDS and "body" not in outline.UNREAD_KINDS


def test_a_page_the_operator_kept_from_the_outline_is_unread_whatever_part_it_fell_in():
    cal, b, result = cut(("vaulting", "body"))
    why = outline.unread(outline.parts(cal, result), left_out_pages=[1, 4])
    # Page 1 is unassigned and page 4 fell inside body: both were kept from the model once, and stay so.
    assert why[b["title"].id] == why[b["mired"].id] == outline.LEFT_OUT_PAGE
    assert b["rule"].id not in why and len(why) == 4


def test_with_no_part_of_an_unread_kind_every_block_is_read():
    cal, _, result = cut(("vaulting", "body"))
    assert outline.unread(outline.parts(cal, result)) == {}


# -- reports ---------------------------------------------------------------


def test_the_reports_give_counts_and_pages_and_no_word_of_the_book():
    cal, b, result = cut(("vaulting", "body"), ("friends", "names"))
    summary = outline.render_summary(cal, result)
    assert "starts    2 claimed, 2 kept, 0 dropped at a heading" in summary and "dropped   none" in summary
    assert "names     1 part(s), 5 block(s)" in summary and "whole pages 5-6" in summary
    assert summary.splitlines()[-1].startswith("unassigned")  # last, so it is not missed
    local = outline.render_local(cal, outline.build_request(cal, contents_pages=[2]), (2,))
    assert "headings  7 in the flow" in local and "on 6 of 6 pages" in local and "the most on one page 2 (page 5)" in local
    assert "7 heading(s) carry a level" in local and "labels an index: 2" in local and "1 block(s) of pages 2" in local
    assert "not checkable" in outline.render_local(cal, outline.build_request(cal), None)
    for text in (summary, local):
        assert not any(word in text for word in ("Vaulting", "Gribble", "Quorl", "Licence"))


@pytest.mark.parametrize("pages, shown", [((), "none"), ((4,), "4"), ((3, 1, 2, 9, 7, 8, 8), "1-3, 7-9")])
def test_page_ranges(pages, shown):
    assert outline.page_ranges(pages) == shown
