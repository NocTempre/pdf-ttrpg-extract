"""The audience request: what a request holds, what is kept of a response, and
what is counted. Every word of text here is invented."""

from synth import BookBuilder, profile_for

from ttrpg_extract import audience, prompt, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import AudiencePage, AudienceTag, BlockOverride, RawTagResult


def line(b: BookBuilder, text: str):
    """One short narrow line of body size: read as a body-size heading by shape."""
    block = b.add(text, "text", height=11.0)
    box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
    b.blocks[-1] = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})
    return b.blocks[-1]


def book():
    """Five pages: a line before any heading, a general rule, a title over a
    calling, a thing named in the table of its own fields, and a judge's page."""
    b = BookBuilder()
    loose = b.text("Printed for the wardens of the salt marsh.")
    throws = b.heading("Throws")
    roll = b.text("To attempt a deed, roll 1d20 and add the deed's bonus. A total of 12 or more succeeds.")
    b.page_turn()
    callings = b.heading("Callings")
    warden = b.heading("The Warden")
    guard = b.text("Wardens guard the salt roads. When vaulting, a warden gains a +2 bonus to gribble throws.")
    progress = line(b, "Warden Progress")
    ranks = b.table([["Rank", "Brindle"], *([str(n), str(n + 1)] for n in range(1, 10))])
    b.page_turn()
    mistfall = b.table([["Mistfall 2", "Reach: 3 spans"]])
    call = b.text("A mistcaller, or a warden of the third rank, may call the mistfall once a day.")
    b.page_turn()
    stocking = b.heading("Stocking the Marsh")
    place = b.text("Before play, place 1d6 sinkholes in each league of marsh. The players are not shown this map.")
    b.page_turn()
    last = b.heading("Mired Foes")
    mired = b.text("A mired foe cannot answer a thrown gribble stone.")
    built = b.build()
    ruling = BlockOverride(block_id=mistfall.id, action="name_table", reason="read on the page: a name over its fields", name_words=1)
    cal = Calibration(built, profile_for(built, overrides=(ruling,)))
    return cal, dict(
        loose=loose, throws=throws, roll=roll, callings=callings, warden=warden, guard=guard, progress=progress, ranks=ranks,
        mistfall=mistfall, call=call, stocking=stocking, place=place, last=last, mired=mired,
    )  # fmt: skip


def answer(request, *claims, model="served"):
    """Claims are (heading block, quote, audience, [(name block, name quote), ...])."""
    payload = {
        "audiences": [
            {"block_id": h.id, "quote": q, "audience": a, "named": [{"block_id": nb.id, "quote": nq} for nb, nq in names]}
            for h, q, a, names in claims
        ]
    }
    return RawTagResult(request_id=request.request_id, prompt_version=audience.PROMPT_VERSION, model=model, payload=payload)


# -- sections and requests ---------------------------------------------------


def test_a_section_is_a_heading_with_everything_down_to_the_next_one():
    cal, b = book()
    assert cal.kind(b["progress"]) == "section_heading"
    found = audience.sections(cal)
    assert [(s.ordinal, s.heading.id, [x.id for x in s.blocks]) for s in found] == [
        (1, b["throws"].id, [b["roll"].id]),
        (2, b["callings"].id, []),
        (3, b["warden"].id, [b["guard"].id, b["progress"].id, b["ranks"].id]),
        (4, b["mistfall"].id, [b["call"].id]),
        (5, b["stocking"].id, [b["place"].id]),
        (6, b["last"].id, [b["mired"].id]),
    ]
    # The body-size line is a line of its section, and the block before the first heading is in none.
    assert found[2].lines == {b["progress"].id} and audience.unheaded(cal) == 1


def test_a_request_holds_whole_sections_and_marks_which_blocks_are_headings():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    assert request.request_id == "synth-a00001" and request.page == 1 and request.context_before == ()
    assert b["loose"].id not in {x.id for x in request.blocks}
    assert request.cues == {
        b["throws"].id: "heading", b["callings"].id: "heading", b["warden"].id: "heading", b["progress"].id: "label",
        b["mistfall"].id: "heading", b["stocking"].id: "heading", b["last"].id: "heading",
    }  # fmt: skip
    held = audience.by_heading(request)
    assert [x.id for x in held[b["warden"].id]] == [b["warden"].id, b["guard"].id, b["progress"].id, b["ranks"].id]
    assert [x.id for x in held[b["callings"].id]] == [b["callings"].id]


def test_a_small_budget_never_cuts_a_section_and_names_each_request_by_its_first_section():
    cal, b = book()
    requests = audience.build_requests(cal, budget=1)
    assert [r.request_id for r in requests] == [f"synth-a{n:05d}" for n in range(1, 7)]
    assert [x.id for x in requests[2].blocks] == [b["warden"].id, b["guard"].id, b["progress"].id, b["ranks"].id]
    # The headings before a run go beside it and cannot be cited.
    assert [x.id for x in requests[2].context_before] == [b["throws"].id, b["callings"].id]
    result = audience.verify(requests[2], answer(requests[2], (b["throws"], "Throws", "all", [])))
    assert result.tags == () and result.dropped == {"unknown_block_id": 1}


def test_a_pilot_on_pages_or_headings_keeps_the_names_the_whole_book_would_give():
    cal, b = book()
    by_page = audience.build_requests(cal, pages=[2, 4])
    # Sections 2 and 3 are neighbours and share a request; section 5 is not next to them and opens another.
    assert [r.request_id for r in by_page] == ["synth-a00002", "synth-a00005"]
    assert [r.page for r in by_page] == [2, 4]
    (by_heading,) = audience.build_requests(cal, blocks=[b["mistfall"].id])
    assert by_heading.request_id == "synth-a00004" and [x.id for x in by_heading.blocks] == [b["mistfall"].id, b["call"].id]


def test_the_message_shows_sections_and_cuts_a_long_table_to_its_first_rows():
    cal, b = book()
    shown = audience.render(audience.build_requests(cal, budget=1)[2])
    assert shown.index("<before") < shown.index("Callings") < shown.index("</before>") < shown.index("<section>")
    assert f'<heading id="{b["warden"].id}" page="2">The Warden</heading>' in shown
    assert f'<line id="{b["progress"].id}">Warden Progress</line>' in shown
    assert "5 | 6" in shown and "6 | 7" not in shown and "(4 more rows)" in shown


def test_a_table_that_opens_a_section_is_shown_by_its_first_cell_with_its_fields_under_it():
    cal, b = book()
    (request,) = audience.build_requests(cal, blocks=[b["mistfall"].id])
    shown = audience.render(request)
    assert f'<heading id="{b["mistfall"].id}" page="3">Mistfall 2</heading>' in shown
    assert "<fields>\nMistfall 2 | Reach: 3 spans\n</fields>" in shown and shown.count(f'id="{b["mistfall"].id}"') == 1


def test_an_unreadable_character_is_never_shown():
    b = BookBuilder()
    b.heading("Mistfall" + chr(0xFFFD) * 3 + " Reach")
    b.text("A warden adrift" + chr(0xFFFD) * 4 + "sinks.")
    built = b.build()
    (request,) = audience.build_requests(Calibration(built, profile_for(built)))
    assert chr(0xFFFD) not in audience.render(request)


def test_the_tool_offers_audiences_and_no_field_that_judges():
    schema = audience.tool_schema()
    assert prompt.verdict_fields(schema) == ()
    entry = schema["properties"]["audiences"]["items"]
    assert set(entry["properties"]) == {"block_id", "quote", "audience", "named"}
    assert set(entry["properties"]["named"]["items"]["properties"]) == {"block_id", "quote"}
    # No audience stands for doubt: a section the model cannot place is left uncited.
    assert entry["properties"]["audience"]["enum"] == ["all", "some", "judge"]
    assert audience.spec().version == audience.PROMPT_VERSION and audience.PROMPT_VERSION.startswith("audience1-")


def test_the_prompt_shows_its_own_example_and_the_estimate_counts_requests():
    cal, _ = book()
    assert audience.render(audience._example_request()) in audience.SYSTEM_PROMPT
    one = tagger.estimate(audience.build_requests(cal), audience.spec())
    many = tagger.estimate(audience.build_requests(cal, budget=1), audience.spec())
    assert one["requests"] == 1 and many["requests"] == 6 and many["total_chars"] > one["total_chars"]


# -- the lists of audiences ---------------------------------------------------


def test_the_list_first_trialled_keeps_the_version_its_stored_runs_are_keyed_by():
    # Collected runs are stored under this version. A change to the first list's prompt, tool, or
    # rendering moves it and leaves them unread: change this line only when that is meant.
    assert audience.version(audience.TRIALLED) == audience.PROMPT_VERSION == "audience1-4123d49c7c"
    assert audience.LISTS["trialled"] is audience.TRIALLED and audience.system_prompt() == audience.SYSTEM_PROMPT


def test_each_list_has_its_own_version_and_its_example_answer_verifies_whole():
    versions = {audience.version(chosen) for chosen in audience.LISTS.values()}
    assert len(versions) == len(audience.LISTS) == 4
    for chosen in audience.LISTS.values():
        schema = audience.tool_schema(chosen)
        assert prompt.verdict_fields(schema) == ()
        assert schema["properties"]["audiences"]["items"]["properties"]["audience"]["enum"] == list(chosen.words)
        assert audience.spec(chosen).version == audience.version(chosen)
        assert audience.spec(chosen).tool_definition()["input_schema"] == schema
        shown = audience._example_request(chosen)
        assert audience.render(shown) in audience.system_prompt(chosen)
        # What the prompt gives as the answer to its own example is kept whole when it comes back.
        said = {
            "audiences": [
                {"block_id": h, "quote": q, "audience": a, "named": [{"block_id": nb, "quote": nq} for nb, nq in names]}
                for h, q, a, names in chosen.answer
            ]
        }
        raw = RawTagResult(request_id=shown.request_id, prompt_version=audience.version(chosen), model="m", payload=said)
        page = audience.verify(shown, raw, chosen)
        assert (len(page.tags), page.dropped, page.names_dropped) == (len(chosen.answer), {}, {})
        assert sum(len(t.names) for t in page.tags) == sum(len(names) for *_, names in chosen.answer)
    holder = audience.LISTS["holder"]
    assert holder.words == ("all", "some", "holder", "judge") and holder.takes_names == ("some", "holder")
    assert "`some` and `holder`" in audience.tool_schema(holder)["properties"]["audiences"]["items"]["properties"]["named"]["description"]
    assert "tagged some or holder" in audience.system_prompt(holder) and "For all and judge give no names" in audience.system_prompt(holder)


def test_an_audience_the_runs_list_does_not_hold_is_dropped_and_counted():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    said = answer(
        request,
        (b["throws"], "Throws", "all", [(b["roll"], "deed")]),
        (b["warden"], "The Warden", "holder", [(b["guard"], "warden")]),
        (b["mistfall"], "Mistfall", "everyone", []),
    )
    first = audience.verify(request, said)
    assert [t.audience for t in first.tags] == ["all"] and first.dropped == {"not_in_list": 2}
    assert first.names_dropped == {"not_for_some": 1}
    wider = audience.verify(request, said, audience.LISTS["holder"])
    assert [(t.audience, len(t.names)) for t in wider.tags] == [("all", 0), ("holder", 1)] and wider.dropped == {"not_in_list": 1}
    assert "1 kept on 1 of 1 tag(s) of some or holder" in audience.render_summary([wider], audience.LISTS["holder"])
    # Two runs of two lists compare; the audience one list lacks shows as a pair that differs.
    found = audience.agree(([request], [first]), ([request], [wider]), ("some", "holder"))
    assert found.pairs == {("-", "-"): 4, ("-", "holder"): 1, ("all", "all"): 1}
    assert "both tag the same of some or holder" in audience.render_agreement(found, "one", "two")


# -- re-execution ----------------------------------------------------------


def test_a_tag_is_kept_only_for_a_section_heading_with_its_own_words():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    result = audience.verify(
        request,
        answer(
            request,
            (b["throws"], "Throws", "all", []),
            (b["warden"], "Warden", "some", []),  # a word of the heading is not the heading
            (b["guard"], "Wardens guard the salt roads.", "some", []),  # a block of the section, not its heading
            (b["progress"], "Warden Progress", "some", []),  # a line of the section, not its heading
            (b["loose"], "Printed for the wardens of the salt marsh.", "all", []),  # not in the request
            (b["stocking"], "  ", "judge", []),
            (b["stocking"], "Stocking the Marsh", "judge", []),
            (b["stocking"], "Stocking the Marsh", "all", []),  # the first tag stands
        ),
    )
    assert [(t.heading_id, t.audience) for t in result.tags] == [(b["throws"].id, "all"), (b["stocking"].id, "judge")]
    assert result.claimed == 8 and result.dropped == {
        "empty_quote": 1, "not_a_heading": 2, "quote_not_found": 1, "repeated": 1, "unknown_block_id": 1,
    }  # fmt: skip
    assert (result.shown, result.empty, result.last_at) == (6, 1, 5)


def test_a_name_is_kept_only_where_it_is_printed_in_the_section_it_was_given_for():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    result = audience.verify(
        request,
        answer(
            request,
            (
                b["warden"],
                "The Warden",
                "some",
                [
                    (b["warden"], "Warden"),
                    (b["guard"], "warden"),  # the same name again, in other letters
                    (b["guard"], "ward"),  # inside a longer word
                    (b["call"], "mistcaller"),  # printed, but in another section
                    (b["guard"], "a warden gains a +2 bonus to gribble throws"),
                    (b["guard"], "--"),
                    (b["loose"], "wardens"),  # not in the request
                    (b["progress"], "Progress"),
                ],
            ),
            (b["throws"], "Throws", "all", [(b["roll"], "deed")]),
        ),
    )
    all_tag, some_tag = result.tags
    assert all_tag.names == () and [(n.block_id, n.start, n.end) for n in some_tag.names] == [
        (b["warden"].id, 4, 10),
        (b["progress"].id, 7, 15),
    ]
    assert result.names_dropped == {
        "empty": 1, "not_for_some": 1, "not_found": 1, "outside_section": 1, "repeated": 1, "too_long": 1, "unknown_block_id": 1,
    }  # fmt: skip
    assert audience.name_words([request], [result]) == {b["warden"].id: ("Warden", "Progress")}


def test_a_table_that_opens_a_section_is_cited_by_the_first_words_of_its_first_cell():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    for quote, kept in (("Mistfall 2", True), ("Mistfall", True), ("Mist", False), ("Reach: 3 spans", False)):
        result = audience.verify(request, answer(request, (b["mistfall"], quote, "some", [(b["mistfall"], "Mistfall"), (b["call"], "mistcaller")])))
        assert bool(result.tags) is kept, quote
    assert [n.block_id for n in result.tags] == [] and result.dropped == {"quote_not_found": 1}
    kept = audience.verify(request, answer(request, (b["mistfall"], "Mistfall", "some", [(b["mistfall"], "Mistfall"), (b["call"], "mistcaller")])))
    assert audience.name_words([request], [kept]) == {b["mistfall"].id: ("Mistfall", "mistcaller")}
    # The table holds its own fields: it is not a heading with nothing under it.
    assert kept.empty == 1


def test_a_response_that_is_an_error_or_no_list_keeps_nothing_and_still_says_what_was_shown():
    cal, _ = book()
    (request,) = audience.build_requests(cal)
    failed = RawTagResult(request_id=request.request_id, prompt_version=audience.PROMPT_VERSION, model="m", payload=None, error="stop_reason: max_tokens")
    assert audience.verify(request, failed).error == "stop_reason: max_tokens"
    odd = failed.model_copy(update={"payload": {"audiences": "none"}, "error": None})
    assert audience.verify(request, odd).error == "schema_invalid"
    malformed = failed.model_copy(update={"payload": {"audiences": [{"block_id": 3}, "x"]}, "error": None})
    assert audience.verify(request, malformed).dropped == {"malformed": 2}
    (missing,) = audience.verify_all([request], [])
    # A name of the wrong shape is dropped alone: the tag it stands on is kept, and so is the name beside it.
    b = book()[1]
    names = [{"block_id": 7}, "x", {"block_id": b["warden"].id, "quote": "Warden"}]
    claims = [
        {"block_id": b["warden"].id, "quote": "The Warden", "audience": "some", "named": names},
        {"block_id": b["mistfall"].id, "quote": "Mistfall", "audience": "some", "named": "Mistfall"},
    ]
    kept = audience.verify(request, failed.model_copy(update={"payload": {"audiences": claims}, "error": None}))
    assert [len(t.names) for t in kept.tags] == [1, 0] and kept.dropped == {} and kept.names_dropped == {"malformed": 3}
    assert missing.error == "no stored response" and (missing.shown, missing.empty) == (6, 1)


def test_verification_reads_the_stored_request_and_not_todays_profile():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    stored = type(request).model_validate_json(request.model_dump_json())
    result = audience.verify(stored, answer(stored, (b["mistfall"], "Mistfall", "some", [])))
    assert [t.heading_id for t in result.tags] == [b["mistfall"].id]


# -- what an outline leaves unread ---------------------------------------------


def test_a_section_whose_heading_is_left_out_goes_whole():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    (left,) = audience.leave_out([request], [b["warden"].id, b["place"].id])
    ids = [x.id for x in left.blocks]
    # Its blocks are not shown under the heading before, and a block left out by itself leaves its heading shown.
    assert not {b["warden"].id, b["guard"].id, b["progress"].id, b["ranks"].id, b["place"].id} & set(ids)
    assert b["stocking"].id in ids and b["progress"].id not in left.cues and left.request_id == request.request_id
    assert audience.leave_out([request], []) == (request,)
    assert audience.leave_out([request], [x.id for x in request.blocks if request.cues.get(x.id) == "heading"]) == ()


# -- reports -----------------------------------------------------------------


def test_the_summary_counts_what_was_shown_against_what_was_tagged_and_holds_no_word():
    cal, b = book()
    (request,) = audience.build_requests(cal)
    page = audience.verify(
        request,
        answer(
            request,
            (b["throws"], "Throws", "all", []),
            (b["warden"], "The Warden", "some", [(b["warden"], "Warden")]),
            (b["mistfall"], "Mistfall", "some", []),
            (b["guard"], "x", "judge", []),
        ),
    )
    said = audience.render_summary([page, AudiencePage(request_id="synth-a00009", page=9, model="", shown=2, error="canceled")])
    assert "requests  2, 1 with errors, 0 whose answers stop early" in said
    assert "6 shown in the answered requests, 1 of them with nothing under them; 4 claimed, 3 tagged, 3 untagged" in said
    assert "1 not_a_heading" in said and "1 all, 2 some" in said
    assert "1 kept on 1 of 2 tag(s) of some; 1 tag(s) of some name no one" in said
    assert "synth-a00009 error: canceled" in said and "not checked" in said and "Warden" not in said
    local = audience.render_local(cal, [request])
    assert "6 of the book's 6 headed section(s) in 1 request(s)" in local and "1 opened by a table" in local
    assert "1 block(s) before the book's first heading" in local and "Warden" not in local


def test_answers_that_end_well_before_the_sections_do_are_counted():
    tags = (AudienceTag(heading_id="#/texts/1", audience="all"),)
    early = AudiencePage(request_id="x-a00001", page=1, model="m", tags=tags, shown=12, empty=1, last_at=3)
    assert audience.stops_early(early)
    assert not audience.stops_early(early.model_copy(update={"last_at": 9}))
    # A short request, and one that came back as an error, say nothing either way.
    assert not audience.stops_early(early.model_copy(update={"shown": 7}))
    assert not audience.stops_early(early.model_copy(update={"error": "canceled"}))


# -- an audience that follows the request ---------------------------------------


def _five(b, request):
    """Every section of the book that holds something, tagged; those `request` does not hold are dropped by `verify`."""
    return answer(
        request,
        (b["throws"], "Throws", "all", []),
        (b["warden"], "The Warden", "some", []),
        (b["mistfall"], "Mistfall", "some", []),
        (b["stocking"], "Stocking the Marsh", "judge", []),
        (b["last"], "Mired Foes", "judge", []),
    )


def test_changes_of_audience_are_counted_inside_a_request_and_where_one_ends():
    cal, b = book()
    (whole,) = audience.build_requests(cal)
    one = audience.packing([whole], audience.verify_all([whole], [_five(b, whole)]))
    # The title with nothing under it is untagged and parts the first section from the third.
    assert (one.inside, one.inside_changes, one.across, one.across_changes) == (3, 1, 0, 0)
    assert (one.filled, one.uniform) == (1, 0)
    each = audience.build_requests(cal, budget=1)
    apart = audience.packing(each, audience.verify_all(each, [_five(b, r) for r in each]))
    assert (apart.inside, apart.inside_changes, apart.across, apart.across_changes) == (0, 0, 3, 1)
    # A request of one tag says nothing by giving one audience.
    assert (apart.filled, apart.uniform) == (0, 0)
    said = audience.render_packing(one, "first")
    assert "first: of 3 neighbouring tagged section(s) in one request, 1 change audience; of 0 a request ends between, 0 do" in said
    assert "0 of 1 request(s) of 3 or more tags give one audience throughout" in said and "Warden" not in said
    assert "not checked" in audience.PACKING_NOT_CHECKED


def test_the_pairs_beside_a_request_end_are_counted_with_the_pair_across_it():
    cal, b = book()
    # Sections 3 and 4 in one request and 5 and 6 in the next: three pairs at one place in the book.
    two = audience.build_requests(cal, blocks=[b["warden"].id, b["mistfall"].id]) + audience.build_requests(
        cal, blocks=[b["stocking"].id, b["last"].id]
    )
    assert [r.request_id for r in two] == ["synth-a00003", "synth-a00005"]
    found = audience.packing(two, audience.verify_all(two, [_five(b, r) for r in two]))
    assert (found.inside, found.inside_changes, found.across, found.across_changes) == (2, 0, 1, 1)
    assert (found.matched, found.matched_before, found.matched_across, found.matched_after) == (1, 0, 1, 0)
    said = audience.render_packing(found)
    assert "at the 1 request end(s) with a tagged pair on each side: 0 change just before the end, 1 across it, 0 just after" in said
    # A request of one section has no pair beside its end.
    each = audience.build_requests(cal, budget=1)
    assert audience.packing(each, audience.verify_all(each, [_five(b, r) for r in each])).matched == 0


def test_sections_are_not_neighbours_across_a_gap_in_the_book_or_a_request_that_failed():
    cal, b = book()
    pilot = audience.build_requests(cal, pages=[2, 4])  # sections 2 and 3, then section 5
    gap = audience.packing(pilot, audience.verify_all(pilot, [_five(b, r) for r in pilot]))
    assert (gap.inside, gap.across) == (0, 0)
    each = audience.build_requests(cal, budget=1)
    failed = audience.packing(each, audience.verify_all(each, [_five(b, r) for r in each if r.request_id != "synth-a00004"]))
    # Sections 3 and 5 stand either side of the request that did not come back; 5 and 6 are still neighbours.
    assert (failed.across, failed.across_changes) == (1, 0)


# -- two runs side by side ------------------------------------------------------


def test_two_runs_are_compared_on_the_headings_both_were_shown():
    cal, b = book()
    (whole,) = audience.build_requests(cal)
    part = audience.build_requests(cal, pages=[1, 2])  # the first three sections, packed otherwise
    first = audience.verify_all(
        [whole],
        [
            answer(
                whole,
                (b["throws"], "Throws", "all", []),
                (b["warden"], "The Warden", "some", [(b["guard"], "Wardens")]),
                (b["stocking"], "Stocking the Marsh", "judge", []),
            )
        ],
    )
    second = audience.verify_all(
        part, [answer(part[0], (b["throws"], "Throws", "some", []), (b["warden"], "The Warden", "some", [(b["warden"], "Warden")]))]
    )
    found = audience.agree(([whole], first), (part, second))
    # The judge's section was shown to one run only and is not compared.
    assert found.shown == 3 and found.pairs == {("-", "-"): 1, ("all", "some"): 1, ("some", "some"): 1}
    assert (found.tagged_by_both, found.same) == (2, 1)
    # A name and its plural are one name.
    assert (found.both_some, found.share_name, found.neither_names) == (1, 1, 0)
    said = audience.render_agreement(found, "one", "two")
    assert "3 shown to both runs; 2 tagged by both, 1 of them with the same audience" in said
    assert "one all   two some  1" in said and "1 share a name" in said and "not checked" in said and "Warden" not in said


def test_a_run_that_came_back_as_an_error_shows_nothing_to_compare():
    cal, b = book()
    (whole,) = audience.build_requests(cal)
    good = audience.verify_all([whole], [answer(whole, (b["throws"], "Throws", "all", []))])
    assert audience.agree(([whole], good), ([whole], audience.verify_all([whole], []))).shown == 0
