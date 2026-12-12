"""Verification: every model claim re-executed against the page's blocks.

All text here is invented. Non-ASCII characters are written as escapes so the
file reads the same under any encoding.
"""

import pytest
from synth import BookBuilder, request_for

from ttrpg_extract.models import PageRequest, RawTagResult, VerifyReport
from ttrpg_extract.verify import verify_all, verify_page

# A block whose text differs from a typed quote only at seams: a soft hyphen,
# curly quotes, an "fi" ligature, an en dash, and a split run ("G UTTERS").
SEAM_TEXT = "The war\u00adden\u2019s \u201cpale \ufb01re\u201d burns for 2\u20134 turns, then G UTTERS out."
SEAM_QUOTE = "warden's \"pale fire\" burns for 2-4 turns, then gutters"


class Page:
    """A two-page synthetic book and the request for its second page.

    Page 1 supplies `context_before`; page 2 is the citable page.
    """

    def __init__(self) -> None:
        b = BookBuilder()
        b.heading("Marrowcraft")
        self.ctx_a = b.text("Marrowcraft lets a tinker mend a cracked wand between delves.")
        self.ctx_b = b.text("A tinker who fails the mending roll loses the last charge of the wand.")
        b.page_turn()
        self.head = b.heading("Glimwarding")
        self.d1 = b.text("Glimwarding lets a warden shroud one ally in pale light. The shroud lasts until the warden moves.")
        self.d2 = b.text("A shrouded ally adds two to rolls made to slip past a sentry.")
        self.use = b.text("The scout may call on Glimwarding once per delve when the lanterns gutter.")
        self.seam = b.text(SEAM_TEXT)
        self.table = b.table([["Roll", "Outcome"], ["1", "Gutter"], ["2", "Flare"]])
        self.cap = b.caption("Glimwarding Outcomes")
        self.foot = b.footer("Synthetic Rulebook 2")
        self.book = b.build()
        self.request: PageRequest = request_for(self.book, 2)

    def raw(self, payload: dict | None = None, error: str | None = None, request_id: str | None = None) -> RawTagResult:
        return RawTagResult(
            request_id=request_id or self.request.request_id,
            prompt_version="t1",
            model="synthetic",
            payload=payload,
            error=error,
        )

    def verify(self, **sections: list):
        return verify_page(self.request, self.raw(dict(sections)))

    # -- well-formed claims ------------------------------------------------

    def definition(self, **changes) -> dict:
        base = {"term": "Glimwarding", "block_ids": [self.d1.id, self.d2.id], "quote": "shroud one ally in pale light"}
        return {**base, **changes}

    def instance(self, **changes) -> dict:
        base = {"term": "Glimwarding", "block_id": self.use.id, "quote": "call on Glimwarding once per delve"}
        return {**base, **changes}

    def role(self, **changes) -> dict:
        base = {"block_id": self.table.id, "role": "table"}
        return {**base, **changes}


@pytest.fixture
def pg() -> Page:
    return Page()


def reasons(drops) -> list[tuple[str, str]]:
    return [(d.claim_type, d.reason) for d in drops]


def claim_drops(drops) -> list:
    """Drops that each stand for one whole claim (not one cited id)."""
    return [d for d in drops if d.claim_type != "definition_block"]


# --------------------------------------------------------------------------
# The fixture itself
# --------------------------------------------------------------------------


def test_fixture_has_context_and_excludes_furniture(pg):
    assert [b.id for b in pg.request.context_before] == [pg.ctx_a.id, pg.ctx_b.id]
    citable = {b.id for b in pg.request.blocks}
    assert pg.d1.id in citable and pg.foot.id not in citable and pg.ctx_b.id not in citable


# --------------------------------------------------------------------------
# Kept claims
# --------------------------------------------------------------------------


def test_claims_that_hold_are_kept(pg):
    page, drops, seen = pg.verify(definitions=[pg.definition()], instances=[pg.instance()], block_roles=[pg.role()])
    assert drops == () and seen == 3
    assert (page.request_id, page.book, page.page) == (pg.request.request_id, "synth", 2)
    assert [d.block_ids for d in page.definitions] == [[pg.d1.id, pg.d2.id]]
    assert [(i.term, i.block_id) for i in page.instances] == [("Glimwarding", pg.use.id)]
    assert [(r.block_id, r.role) for r in page.block_roles] == [(pg.table.id, "table")]


def test_kept_term_quote_and_flags_are_not_rewritten(pg):
    claim = pg.definition(term="  GLIMWARDING ", quote="Shroud  one ally", continues=True, kind="mechanic")
    page, drops, _ = pg.verify(definitions=[claim])
    kept = page.definitions[0]
    assert drops == ()
    assert (kept.term, kept.quote, kept.continues, kept.continued_from_previous) == ("  GLIMWARDING ", "Shroud  one ally", True, False)


def test_a_verdict_field_from_the_model_does_not_survive(pg):
    page, drops, seen = pg.verify(
        definitions=[pg.definition(confidence=0.99, valid=True)],
        instances=[pg.instance(verdict="pass")],
        block_roles=[pg.role(confidence=1)],
    )
    assert drops == () and seen == 3
    dumped = page.model_dump()
    for claim in dumped["definitions"] + dumped["instances"] + dumped["block_roles"]:
        assert not {"confidence", "valid", "verdict"} & set(claim)


def test_an_empty_payload_is_a_parsed_page_with_no_claims(pg):
    page, drops, seen = verify_page(pg.request, pg.raw({}))
    assert page is not None and drops == () and seen == 0
    assert page.definitions == () and page.instances == () and page.block_roles == ()


# --------------------------------------------------------------------------
# Failed pages: errors and unparseable payloads
# --------------------------------------------------------------------------


def test_an_error_result_fails_the_page(pg):
    assert verify_page(pg.request, pg.raw(None, error="overloaded")) == (None, (), 0)
    assert verify_page(pg.request, pg.raw(None)) == (None, (), 0)


def test_an_error_wins_over_a_payload_that_came_with_it(pg):
    raw = pg.raw({"definitions": [pg.definition()]}, error="truncated")
    assert verify_page(pg.request, raw) == (None, (), 0)


@pytest.mark.parametrize("section", ["definitions", "instances", "block_roles"])
@pytest.mark.parametrize("value", ["not a list", {"term": "Glimwarding"}, 7])
def test_a_section_that_is_not_a_list_fails_the_page(pg, section, value):
    payload = {"definitions": [pg.definition()], "instances": [pg.instance()], "block_roles": [pg.role()]}
    payload[section] = value
    assert verify_page(pg.request, pg.raw(payload)) == (None, (), 0)


def test_a_result_for_another_request_is_refused(pg):
    with pytest.raises(ValueError):
        verify_page(pg.request, pg.raw({}, request_id="synth-p0009"))


# --------------------------------------------------------------------------
# schema_invalid: one malformed claim costs only itself
# --------------------------------------------------------------------------

SECRET = "Zorvath whispered the forbidden cadence of the ninth bell"


@pytest.mark.parametrize(
    "bad",
    [
        SECRET,  # not an object
        42,
        None,
        [SECRET],
        {"block_ids": ["#/texts/4"], "quote": SECRET},  # no term
        {"term": "Glimwarding", "quote": SECRET},  # no block ids
        {"term": "Glimwarding", "block_ids": ["#/texts/4"]},  # no quote
        {"term": "Glimwarding", "block_ids": SECRET, "quote": "x"},  # ids not a list
        {"term": "Glimwarding", "block_ids": ["#/texts/4", 5], "quote": "x"},  # an id that is not a string
        {"term": 12, "block_ids": ["#/texts/4"], "quote": "x"},
        {"term": "Glimwarding", "block_ids": ["#/texts/4"], "quote": "x", "kind": SECRET},
        {"term": "Glimwarding", "block_ids": ["#/texts/4"], "quote": ["x"]},
    ],
)
def test_a_malformed_definition_is_dropped_alone(pg, bad):
    page, drops, seen = pg.verify(definitions=[bad, pg.definition()], instances=[pg.instance()])
    assert seen == 3
    assert reasons(drops) == [("definition", "schema_invalid")]
    assert len(page.definitions) == 1 and len(page.instances) == 1
    assert drops[0].block_id is None
    assert drops[0].detail.startswith("definitions[0]")
    assert len(drops[0].detail) <= 40 and "Zorvath" not in drops[0].detail


@pytest.mark.parametrize(
    "bad",
    [
        SECRET,
        {"term": "Glimwarding", "quote": "x"},
        {"term": "Glimwarding", "block_id": ["#/texts/6"], "quote": "x"},
        {"term": "Glimwarding", "block_id": "#/texts/6", "quote": None},
    ],
)
def test_a_malformed_instance_is_dropped_alone(pg, bad):
    page, drops, seen = pg.verify(instances=[pg.instance(), bad], block_roles=[pg.role()])
    assert seen == 3
    assert reasons(drops) == [("instance", "schema_invalid")]
    assert len(page.instances) == 1 and len(page.block_roles) == 1
    assert drops[0].detail.startswith("instances[1]") and len(drops[0].detail) <= 40


@pytest.mark.parametrize(
    "bad",
    [
        SECRET,
        {"role": "table"},
        {"block_id": "#/tables/8"},
        {"block_id": "#/tables/8", "role": SECRET},  # not a role the schema knows
        {"block_id": 8, "role": "table"},
    ],
)
def test_a_malformed_role_is_dropped_alone(pg, bad):
    page, drops, seen = pg.verify(definitions=[pg.definition()], block_roles=[bad, pg.role()])
    assert seen == 3
    assert reasons(drops) == [("role", "schema_invalid")]
    assert len(page.definitions) == 1 and len(page.block_roles) == 1
    assert drops[0].detail.startswith("block_roles[0]")
    assert len(drops[0].detail) <= 40 and "Zorvath" not in drops[0].detail


def test_a_page_of_only_malformed_claims_is_parsed_not_failed(pg):
    page, drops, seen = pg.verify(definitions=[1], instances=[2], block_roles=[3])
    assert page is not None and seen == 3
    assert reasons(drops) == [("definition", "schema_invalid"), ("instance", "schema_invalid"), ("role", "schema_invalid")]


# --------------------------------------------------------------------------
# Definitions
# --------------------------------------------------------------------------


@pytest.mark.parametrize("term", ["", "   ", "\t\n", "\u200b\u00ad"])
def test_a_definition_without_a_term_is_dropped(pg, term):
    page, drops, seen = pg.verify(definitions=[pg.definition(term=term)])
    assert page.definitions == () and seen == 1
    assert reasons(drops) == [("definition", "empty_term")]


def test_an_unknown_id_is_dropped_alone_and_the_definition_survives(pg):
    page, drops, seen = pg.verify(definitions=[pg.definition(block_ids=[pg.d1.id, "#/texts/999", pg.d2.id])])
    assert seen == 1
    assert reasons(drops) == [("definition_block", "unknown_block_id")]
    assert drops[0].block_id == "#/texts/999" and drops[0].detail == "Glimwarding"
    assert page.definitions[0].block_ids == [pg.d1.id, pg.d2.id]


def test_surviving_ids_are_deduplicated_and_put_in_reading_order(pg):
    cited = [pg.d2.id, pg.table.id, pg.d1.id, pg.d2.id, pg.d1.id]
    page, drops, _ = pg.verify(definitions=[pg.definition(block_ids=cited)])
    assert drops == ()
    assert page.definitions[0].block_ids == [pg.d1.id, pg.d2.id, pg.table.id]


def test_an_id_from_the_context_is_not_citable(pg):
    page, drops, seen = pg.verify(
        definitions=[pg.definition(block_ids=[pg.ctx_b.id, pg.d1.id])],
        instances=[pg.instance(term="Marrowcraft", block_id=pg.ctx_a.id, quote="mend a cracked wand")],
        block_roles=[pg.role(block_id=pg.ctx_b.id, role="definition")],
    )
    assert seen == 3
    assert [(d.claim_type, d.reason, d.block_id) for d in drops] == [
        ("definition_block", "unknown_block_id", pg.ctx_b.id),
        ("instance", "unknown_block_id", pg.ctx_a.id),
        ("role", "unknown_block_id", pg.ctx_b.id),
    ]
    assert page.definitions[0].block_ids == [pg.d1.id]
    assert page.instances == () and page.block_roles == ()


def test_a_definition_citing_only_the_context_has_no_valid_blocks(pg):
    claim = pg.definition(term="Marrowcraft", block_ids=[pg.ctx_a.id, pg.ctx_b.id], quote="mend a cracked wand")
    page, drops, seen = pg.verify(definitions=[claim])
    assert page.definitions == () and seen == 1
    assert reasons(drops) == [
        ("definition_block", "unknown_block_id"),
        ("definition_block", "unknown_block_id"),
        ("definition", "no_valid_blocks"),
    ]


def test_a_definition_citing_nothing_has_no_valid_blocks(pg):
    page, drops, _ = pg.verify(definitions=[pg.definition(block_ids=[])])
    assert page.definitions == ()
    assert reasons(drops) == [("definition", "no_valid_blocks")]


def test_a_repeated_unknown_id_is_reported_once_per_definition(pg):
    page, drops, _ = pg.verify(definitions=[pg.definition(block_ids=["#/texts/999", pg.d1.id, "#/texts/999"])])
    assert reasons(drops) == [("definition_block", "unknown_block_id")]
    assert page.definitions[0].block_ids == [pg.d1.id]


def test_ids_are_matched_exactly_and_never_repaired(pg):
    real = pg.d1.id  # "#/texts/4"
    near = [f" {real}", f"{real} ", real.upper(), real.lstrip("#"), real + "0", real.replace("texts", "text"), pg.foot.id]
    page, drops, seen = pg.verify(
        definitions=[pg.definition(block_ids=near)],
        instances=[pg.instance(block_id=f"{pg.use.id} ")],
        block_roles=[pg.role(block_id=pg.table.id.upper())],
    )
    assert seen == 3
    assert page.definitions == () and page.instances == () and page.block_roles == ()
    assert [d.block_id for d in drops if d.claim_type == "definition_block"] == near
    assert reasons(claim_drops(drops)) == [
        ("definition", "no_valid_blocks"),
        ("instance", "unknown_block_id"),
        ("role", "unknown_block_id"),
    ]


def test_unknown_ids_are_counted_even_when_the_term_is_empty(pg):
    page, drops, _ = pg.verify(
        definitions=[pg.definition(term=" ", block_ids=["#/texts/999", pg.d1.id])],
        instances=[pg.instance(term="", block_id="#/texts/998")],
    )
    assert [(d.claim_type, d.reason, d.block_id) for d in drops] == [
        ("definition_block", "unknown_block_id", "#/texts/999"),
        ("definition", "empty_term", None),
        ("instance", "unknown_block_id", "#/texts/998"),
    ]


def test_a_passage_sent_as_an_id_is_cut_in_the_report(pg):
    passage = SECRET + " and then the bell rang twice more across the marsh"
    _, drops, _ = pg.verify(
        definitions=[pg.definition(block_ids=[passage, pg.d1.id])],
        instances=[pg.instance(block_id=passage)],
        block_roles=[pg.role(block_id=passage)],
    )
    assert len(drops) == 3
    assert all(len(d.block_id) <= 40 for d in drops)


@pytest.mark.parametrize("quote", ["", "  \n ", "\u200b"])
def test_a_definition_with_an_empty_quote_is_dropped(pg, quote):
    page, drops, _ = pg.verify(definitions=[pg.definition(quote=quote)])
    assert page.definitions == ()
    assert reasons(drops) == [("definition", "empty_quote")]


@pytest.mark.parametrize(
    "quote",
    [
        "cloak one ally in pale light",  # one word changed
        "shroud an ally in pale light",  # a small word changed
        "shroud one ally in light",  # a word left out
        "in pale light shroud one ally",  # words reordered
        "shroud one ally in pale lights",  # one letter added
    ],
)
def test_a_paraphrased_quote_drops_the_definition(pg, quote):
    page, drops, seen = pg.verify(definitions=[pg.definition(quote=quote)])
    assert page.definitions == () and seen == 1
    assert reasons(drops) == [("definition", "quote_not_found")]
    assert drops[0].block_id == pg.d1.id and drops[0].detail == "Glimwarding"


def test_a_quote_may_sit_in_any_one_cited_block(pg):
    page, drops, _ = pg.verify(definitions=[pg.definition(quote="slip past a sentry")])
    assert drops == () and len(page.definitions) == 1


def test_a_quote_straddling_two_cited_blocks_is_not_found(pg):
    # The end of d1 run straight into the start of d2: in neither block alone.
    page, drops, _ = pg.verify(definitions=[pg.definition(quote="until the warden moves. A shrouded ally adds two")])
    assert page.definitions == ()
    assert reasons(drops) == [("definition", "quote_not_found")]


def test_a_quote_found_only_in_an_uncited_block_is_not_found(pg):
    page, drops, _ = pg.verify(definitions=[pg.definition(block_ids=[pg.d1.id], quote="slip past a sentry")])
    assert page.definitions == ()
    assert reasons(drops) == [("definition", "quote_not_found")]


def test_a_quote_found_only_in_a_context_block_is_not_found(pg):
    claim = pg.definition(block_ids=[pg.ctx_a.id, pg.d1.id], quote="mend a cracked wand")
    page, drops, seen = pg.verify(definitions=[claim])
    assert page.definitions == () and seen == 1
    assert [(d.claim_type, d.reason, d.block_id) for d in drops] == [
        ("definition_block", "unknown_block_id", pg.ctx_a.id),
        ("definition", "quote_not_found", pg.d1.id),
    ]


def test_a_quote_matches_across_run_seams_ligatures_quotes_and_dashes(pg):
    page, drops, seen = pg.verify(
        definitions=[pg.definition(term="Pale Fire", block_ids=[pg.seam.id], quote=SEAM_QUOTE)],
        instances=[
            pg.instance(term="Pale Fire", block_id=pg.seam.id, quote="PALE FIRE"),
            pg.instance(block_id=pg.d1.id, quote="Glim warding  lets a\nwarden"),
            pg.instance(block_id=pg.table.id, quote="1 | Gutter 2 | Flare"),
        ],
    )
    assert drops == () and seen == 4
    assert len(page.definitions) == 1 and len(page.instances) == 3
    assert page.definitions[0].quote == SEAM_QUOTE


def test_folding_does_not_forgive_a_changed_word_at_a_seam(pg):
    # Same seams as SEAM_QUOTE, with "flickers" where the block says "gutters".
    quote = SEAM_QUOTE.replace("gutters", "flickers")
    page, drops, _ = pg.verify(definitions=[pg.definition(term="Pale Fire", block_ids=[pg.seam.id], quote=quote)])
    assert page.definitions == ()
    assert reasons(drops) == [("definition", "quote_not_found")]


def test_a_repeated_definition_is_a_duplicate(pg):
    page, drops, seen = pg.verify(
        definitions=[
            pg.definition(),
            pg.definition(term="GLIM WARDING", block_ids=[pg.d1.id], quote="The shroud lasts"),
        ]
    )
    assert seen == 2
    assert reasons(drops) == [("definition", "duplicate")]
    assert drops[0].block_id == pg.d1.id
    assert [d.term for d in page.definitions] == ["Glimwarding"]


def test_first_block_is_judged_in_reading_order_for_duplicates(pg):
    page, drops, _ = pg.verify(definitions=[pg.definition(), pg.definition(block_ids=[pg.d2.id, pg.d1.id])])
    assert reasons(drops) == [("definition", "duplicate")]
    assert len(page.definitions) == 1


def test_same_term_at_another_block_and_another_term_at_the_same_block_are_kept(pg):
    page, drops, _ = pg.verify(
        definitions=[
            pg.definition(),
            pg.definition(block_ids=[pg.d2.id], quote="slip past a sentry"),
            pg.definition(term="Shroud"),
        ]
    )
    assert drops == () and len(page.definitions) == 3


def test_a_dropped_definition_does_not_make_a_later_one_a_duplicate(pg):
    page, drops, seen = pg.verify(definitions=[pg.definition(quote="cloak one ally"), pg.definition()])
    assert seen == 2
    assert reasons(drops) == [("definition", "quote_not_found")]
    assert len(page.definitions) == 1


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"term": " \t"}, "empty_term"),
        ({"block_id": "#/texts/999"}, "unknown_block_id"),
        ({"block_id": ""}, "unknown_block_id"),
        ({"quote": " "}, "empty_quote"),
        ({"quote": "invoke Glimwarding once per delve"}, "quote_not_found"),
        ({"block_id": "#/texts/999", "quote": ""}, "unknown_block_id"),
        ({"term": "", "quote": ""}, "empty_term"),
    ],
)
def test_instance_drops(pg, changes, reason):
    page, drops, seen = pg.verify(instances=[pg.instance(**changes), pg.instance()])
    assert seen == 2
    assert reasons(drops) == [("instance", reason)]
    assert len(page.instances) == 1


def test_an_instance_quote_must_be_in_the_block_it_cites(pg):
    # The words are on the page, in a different block from the one cited.
    page, drops, _ = pg.verify(instances=[pg.instance(block_id=pg.d1.id)])
    assert page.instances == ()
    assert [(d.reason, d.block_id) for d in drops] == [("quote_not_found", pg.d1.id)]


def test_several_instances_in_one_block_are_all_kept(pg):
    page, drops, _ = pg.verify(instances=[pg.instance(), pg.instance(quote="when the lanterns gutter"), pg.instance()])
    assert drops == () and len(page.instances) == 3


# --------------------------------------------------------------------------
# Roles
# --------------------------------------------------------------------------


def test_a_second_role_for_a_block_is_a_duplicate_and_the_first_stands(pg):
    page, drops, seen = pg.verify(
        block_roles=[
            pg.role(),
            pg.role(role="stat_block"),
            pg.role(),
            pg.role(block_id=pg.cap.id, role="caption"),
        ]
    )
    assert seen == 4
    assert [(d.claim_type, d.reason, d.block_id, d.detail) for d in drops] == [
        ("role", "duplicate", pg.table.id, "stat_block"),
        ("role", "duplicate", pg.table.id, "table"),
    ]
    assert [(r.block_id, r.role) for r in page.block_roles] == [(pg.table.id, "table"), (pg.cap.id, "caption")]


def test_a_role_for_an_unknown_block_is_dropped(pg):
    page, drops, _ = pg.verify(block_roles=[pg.role(block_id="#/tables/77"), pg.role(block_id=pg.foot.id, role="note")])
    assert page.block_roles == ()
    assert [(d.reason, d.block_id) for d in drops] == [("unknown_block_id", "#/tables/77"), ("unknown_block_id", pg.foot.id)]


def test_an_unknown_block_does_not_reserve_a_role(pg):
    page, drops, _ = pg.verify(block_roles=[pg.role(block_id="#/tables/77"), pg.role(block_id="#/tables/77")])
    assert reasons(drops) == [("role", "unknown_block_id"), ("role", "unknown_block_id")]


# --------------------------------------------------------------------------
# A whole page: counting, order, determinism
# --------------------------------------------------------------------------


def mixed_payload(pg: Page) -> dict:
    return {
        "definitions": [
            pg.definition(),  # kept
            "junk",  # schema_invalid
            pg.definition(term=""),  # empty_term
            pg.definition(block_ids=["#/texts/999", pg.ctx_b.id]),  # 2 block drops + no_valid_blocks
            pg.definition(term="Shroud", quote=""),  # empty_quote
            pg.definition(term="Shroud", quote="the shroud ends when the warden moves"),  # quote_not_found
            pg.definition(block_ids=[pg.d1.id, "#/texts/500"]),  # 1 block drop + duplicate
            pg.definition(term="Pale Fire", block_ids=[pg.seam.id], quote=SEAM_QUOTE),  # kept
        ],
        "instances": [
            pg.instance(block_id=pg.ctx_a.id),  # unknown_block_id
            pg.instance(),  # kept
            pg.instance(quote="a long invented sentence that is nowhere on this synthetic page at all"),  # quote_not_found
            {"term": "Glimwarding"},  # schema_invalid
        ],
        "block_roles": [
            pg.role(),  # kept
            pg.role(role="note"),  # duplicate
            pg.role(block_id=pg.d1.id, role="definition"),  # kept
            pg.role(block_id=pg.d1.id, role="verdict"),  # schema_invalid
        ],
    }


def test_mixed_page_keeps_the_good_and_reports_the_rest_in_order(pg):
    page, drops, seen = verify_page(pg.request, pg.raw(mixed_payload(pg)))
    assert seen == 16
    assert [d.term for d in page.definitions] == ["Glimwarding", "Pale Fire"]
    assert len(page.instances) == 1
    assert [(r.block_id, r.role) for r in page.block_roles] == [(pg.table.id, "table"), (pg.d1.id, "definition")]
    assert reasons(drops) == [
        ("definition", "schema_invalid"),
        ("definition", "empty_term"),
        ("definition_block", "unknown_block_id"),
        ("definition_block", "unknown_block_id"),
        ("definition", "no_valid_blocks"),
        ("definition", "empty_quote"),
        ("definition", "quote_not_found"),
        ("definition_block", "unknown_block_id"),
        ("definition", "duplicate"),
        ("instance", "unknown_block_id"),
        ("instance", "quote_not_found"),
        ("instance", "schema_invalid"),
        ("role", "duplicate"),
        ("role", "schema_invalid"),
    ]


def test_every_claim_is_either_kept_or_dropped_exactly_once(pg):
    page, drops, seen = verify_page(pg.request, pg.raw(mixed_payload(pg)))
    kept = len(page.definitions) + len(page.instances) + len(page.block_roles)
    assert seen == kept + len(claim_drops(drops))


def test_drops_are_structural(pg):
    _, drops, _ = verify_page(pg.request, pg.raw(mixed_payload(pg)))
    citable = {b.id for b in pg.request.blocks}
    for d in drops:
        assert d.request_id == pg.request.request_id
        assert len(d.detail) <= 40
        assert d.block_id is None or len(d.block_id) <= 40
        # A drop for an unknown id never names a citable block, and vice versa.
        if d.reason == "unknown_block_id":
            assert d.block_id not in citable
        elif d.block_id is not None:
            assert d.block_id in citable
    # The only quote long enough to be a passage is not in any drop.
    assert not any("nowhere" in d.detail for d in drops)


def test_every_kept_claim_holds_against_the_request(pg):
    from ttrpg_extract.textnorm import contains

    page, _, _ = verify_page(pg.request, pg.raw(mixed_payload(pg)))
    by_id = {b.id: b for b in pg.request.blocks}
    for definition in page.definitions:
        cited = [by_id[i] for i in definition.block_ids]
        assert [b.order for b in cited] == sorted({b.order for b in cited})
        assert any(contains(b.text, definition.quote) for b in cited)
    for instance in page.instances:
        assert contains(by_id[instance.block_id].text, instance.quote)
    assert len({r.block_id for r in page.block_roles}) == len(page.block_roles)
    assert all(r.block_id in by_id for r in page.block_roles)


def test_the_same_inputs_give_the_same_output(pg):
    first = verify_page(pg.request, pg.raw(mixed_payload(pg)))
    again = verify_page(Page().request, Page().raw(mixed_payload(Page())))
    assert first == again
    assert first[0].model_dump_json() == again[0].model_dump_json()
    assert [d.model_dump_json() for d in first[1]] == [d.model_dump_json() for d in again[1]]


def test_verification_does_not_alter_the_stored_payload(pg):
    payload = mixed_payload(pg)
    before = repr(payload)
    verify_page(pg.request, pg.raw(payload))
    assert repr(payload) == before


# --------------------------------------------------------------------------
# verify_all
# --------------------------------------------------------------------------


class Run:
    """A four-page synthetic book with one request per page."""

    def __init__(self) -> None:
        b = BookBuilder()
        self.blocks = []
        for word in ("Emberstep", "Frostgait", "Thornleap", "Mirewalk"):
            b.heading(word)
            self.blocks.append(b.text(f"{word} lets a strider cross one hazard without a roll."))
            b.page_turn()
        self.words = ("Emberstep", "Frostgait", "Thornleap", "Mirewalk")
        book = b.build()
        self.requests = tuple(request_for(book, page) for page in (1, 2, 3, 4))

    def raw(self, n: int, payload: dict | None, error: str | None = None) -> RawTagResult:
        return RawTagResult(request_id=self.requests[n].request_id, prompt_version="t1", model="synthetic", payload=payload, error=error)

    def good(self, n: int) -> dict:
        return {"term": self.words[n], "block_ids": [self.blocks[n].id], "quote": "cross one hazard without a roll"}

    def bad(self, n: int) -> dict:
        return {**self.good(n), "quote": "cross two hazards without a roll"}


@pytest.fixture
def run() -> Run:
    return Run()


def test_verify_all_pairs_by_request_id_and_counts(run):
    raws = (
        run.raw(2, {"definitions": [run.bad(2)], "block_roles": [{"block_id": run.blocks[2].id, "role": "definition"}]}),
        run.raw(0, {"definitions": [run.good(0), run.bad(0)]}),
        run.raw(1, None, error="overloaded"),
        # page 4 has no raw result at all
    )
    pages, report = verify_all(run.requests, raws)
    assert [p.page for p in pages] == [1, 3]
    assert [d.term for d in pages[0].definitions] == ["Emberstep"]
    assert pages[1].definitions == () and len(pages[1].block_roles) == 1
    assert report == VerifyReport(
        pages_total=4,
        pages_failed=2,
        claims_total=4,
        claims_kept=2,
        drops=report.drops,
        failed_request_ids=(run.requests[1].request_id, run.requests[3].request_id),
    )
    assert [(d.request_id, d.claim_type, d.reason) for d in report.drops] == [
        (run.requests[0].request_id, "definition", "quote_not_found"),
        (run.requests[2].request_id, "definition", "quote_not_found"),
    ]


def test_verify_all_ignores_a_result_for_an_unknown_request(run):
    orphan = RawTagResult(request_id="other-p0001", prompt_version="t1", model="synthetic", payload={"definitions": [run.good(0)]})
    broken_orphan = RawTagResult(request_id="other-p0002", prompt_version="t1", model="synthetic", payload={"definitions": "junk"})
    raws = (orphan, run.raw(0, {"definitions": [run.good(0)]}), broken_orphan)
    pages, report = verify_all(run.requests[:1], raws)
    assert [p.request_id for p in pages] == [run.requests[0].request_id]
    assert (report.pages_total, report.pages_failed, report.claims_total, report.claims_kept) == (1, 0, 1, 1)
    assert report.drops == ()


def test_verify_all_does_not_check_a_page_against_another_pages_blocks(run):
    # Page 1's response cites page 2's block: unknown, even though it exists in the book.
    claim = {"term": "Frostgait", "block_ids": [run.blocks[1].id], "quote": "cross one hazard without a roll"}
    pages, report = verify_all(run.requests[:2], (run.raw(0, {"definitions": [claim]}), run.raw(1, {"definitions": [claim]})))
    assert [len(p.definitions) for p in pages] == [0, 1]
    assert [(d.request_id, d.claim_type, d.reason) for d in report.drops] == [
        (run.requests[0].request_id, "definition_block", "unknown_block_id"),
        (run.requests[0].request_id, "definition", "no_valid_blocks"),
    ]
    assert (report.claims_total, report.claims_kept) == (2, 1)


def test_verify_all_counts_claims_not_cited_ids(run):
    claim = {**run.good(0), "block_ids": ["#/texts/900", run.blocks[0].id, "#/texts/901"]}
    pages, report = verify_all(run.requests[:1], (run.raw(0, {"definitions": [claim]}),))
    assert (report.claims_total, report.claims_kept) == (1, 1)
    assert [d.claim_type for d in report.drops] == ["definition_block", "definition_block"]
    assert report.claims_total == report.claims_kept + len(claim_drops(report.drops))


def test_verify_all_output_follows_request_order_not_result_order(run):
    raws = [run.raw(n, {"definitions": [run.good(n), run.bad(n)]}) for n in range(4)]
    forward = verify_all(run.requests, raws)
    shuffled = verify_all(run.requests, [raws[2], raws[0], raws[3], raws[1]])
    assert forward == shuffled
    assert [p.page for p in forward[0]] == [1, 2, 3, 4]
    assert [d.request_id for d in forward[1].drops] == [r.request_id for r in run.requests]
    assert (forward[1].claims_total, forward[1].claims_kept, forward[1].pages_failed) == (8, 4, 0)


def test_verify_all_uses_the_last_result_for_a_request(run):
    failed = run.raw(0, None, error="overloaded")
    retried = run.raw(0, {"definitions": [run.good(0)]})
    pages, report = verify_all(run.requests[:1], (failed, retried))
    assert len(pages) == 1 and report.pages_failed == 0 and report.claims_kept == 1
    pages, report = verify_all(run.requests[:1], (retried, failed))
    assert pages == () and report.pages_failed == 1 and report.claims_total == 0


def test_verify_all_refuses_duplicate_requests(run):
    with pytest.raises(ValueError):
        verify_all((run.requests[0], run.requests[0]), ())


def test_verify_all_with_nothing(run):
    assert verify_all((), ()) == ((), VerifyReport(pages_total=0, pages_failed=0, claims_total=0, claims_kept=0))
    pages, report = verify_all(run.requests, ())
    assert pages == ()
    assert (report.pages_total, report.pages_failed, report.claims_total, report.claims_kept) == (4, 4, 0, 0)


def test_verify_all_accepts_iterators(run):
    raws = (run.raw(n, {"definitions": [run.good(n)]}) for n in range(4))
    pages, report = verify_all(iter(run.requests), raws)
    assert len(pages) == 4 and report.claims_kept == 4


# --------------------------------------------------------------------------
# Report bounds: model text is cut before it reaches a drop
# --------------------------------------------------------------------------


def test_a_long_term_is_cut_in_every_drop_that_carries_it(pg):
    long_term = "Glimwarding of the " + "ever-gleaming " * 9 + "marsh"
    assert len(long_term) > 100
    page, drops, seen = pg.verify(
        definitions=[
            pg.definition(term=long_term, quote="cloak one ally"),
            pg.definition(term=long_term, block_ids=["#/texts/999"]),
            pg.definition(term=long_term, quote=""),
            pg.definition(term=long_term),
            pg.definition(term=long_term),
        ],
        instances=[
            pg.instance(term=long_term, quote="invoke Glimwarding"),
            pg.instance(term=long_term, block_id="#/texts/999"),
            pg.instance(term=long_term, quote=""),
        ],
    )
    assert seen == 8 and len(page.definitions) == 1
    assert reasons(drops) == [
        ("definition", "quote_not_found"),
        ("definition_block", "unknown_block_id"),
        ("definition", "no_valid_blocks"),
        ("definition", "empty_quote"),
        ("definition", "duplicate"),
        ("instance", "quote_not_found"),
        ("instance", "unknown_block_id"),
        ("instance", "empty_quote"),
    ]
    assert all(len(d.detail) == 40 and d.detail.startswith("Glimwarding of the") for d in drops)
    # The kept claim still carries the term exactly as the model gave it.
    assert page.definitions[0].term == long_term


def test_a_long_schema_path_is_cut(pg):
    filler = [pg.definition(term=f"Shroud {n}") for n in range(12)]
    bad = pg.definition(continued_from_previous="maybe")
    page, drops, seen = pg.verify(definitions=[*filler, bad])
    assert seen == 13 and len(page.definitions) == 12
    assert reasons(drops) == [("definition", "schema_invalid")]
    assert len(drops[0].detail) == 40
    assert drops[0].detail.startswith("definitions[12] continued_from_previous")


def test_verify_all_names_the_failed_requests_in_request_order():
    from synth import BookBuilder, request_for

    from ttrpg_extract.models import RawTagResult
    from ttrpg_extract.verify import verify_all

    b = BookBuilder()
    b.text("First page of invented prose.")
    b.page_turn()
    b.text("Second page of invented prose.")
    b.page_turn()
    b.text("Third page of invented prose.")
    book = b.build()
    requests = [request_for(book, p) for p in (1, 2, 3)]
    raws = [
        RawTagResult(request_id=requests[0].request_id, prompt_version="v", model="m", payload=None, error="expired"),
        RawTagResult(request_id=requests[1].request_id, prompt_version="v", model="m", payload={}),
    ]
    pages, report = verify_all(requests, raws)
    assert [p.request_id for p in pages] == [requests[1].request_id]
    assert report.pages_failed == 2
    assert report.failed_request_ids == (requests[0].request_id, requests[2].request_id)


def test_a_null_section_is_empty_not_a_failed_page():
    """A model that writes null for 'nothing here' has reported a gap, which
    is a correct outcome; the page's other claims must still be verified."""
    from synth import BookBuilder, request_for

    from ttrpg_extract.models import RawTagResult
    from ttrpg_extract.verify import verify_page

    b = BookBuilder()
    block = b.text("Emberstep lets a walker cross one hazard without a roll.")
    request = request_for(b.build(), 1)
    payload = {
        "definitions": [{"term": "Emberstep", "block_ids": [block.id], "quote": "cross one hazard"}],
        "instances": None,
        "block_roles": None,
    }
    raw = RawTagResult(request_id=request.request_id, prompt_version="v", model="m", payload=payload)
    page, drops, seen = verify_page(request, raw)
    assert page is not None and len(page.definitions) == 1
    assert (drops, seen) == ((), 1)


def test_a_quote_too_short_to_locate_anything_is_dropped(pg):
    page, drops, seen = pg.verify(
        definitions=[pg.definition(quote="e")],
        instances=[pg.instance(quote=".")],
    )
    assert (page.definitions, page.instances) == ((), ())
    assert [(d.claim_type, d.reason) for d in drops] == [("definition", "quote_too_short"), ("instance", "quote_too_short")]


def test_a_short_block_quoted_whole_is_kept(pg):
    page, drops, _ = pg.verify(
        definitions=[pg.definition(term="Roll", kind="table", block_ids=[pg.table.id, pg.cap.id], quote="Glimwarding Outcomes")],
        instances=[pg.instance(block_id=pg.cap.id, quote="Glimwarding  outcomes")],
    )
    assert drops == () and len(page.definitions) == 1 and len(page.instances) == 1


def test_a_table_definition_that_cites_no_table_is_dropped(pg):
    page, drops, _ = pg.verify(
        definitions=[pg.definition(term="Zorblat Table", kind="table")],
    )
    assert page.definitions == ()
    assert [(d.claim_type, d.reason, d.block_id) for d in drops] == [("definition", "kind_without_table", pg.d1.id)]
