"""End to end on a synthetic book: stored responses in, a gated index out."""

import json

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import gates, index, pipeline, prompt
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Ledger, RawTagResult, Waiver

VERSION = "test-v1"


class Book:
    """Two pages. One mechanic with a worked example, one that runs over the
    page turn mid-sentence, one after it, a table with a caption, and a line
    of prose nobody claims."""

    def __init__(self) -> None:
        b = BookBuilder()
        self.h_tumble = b.heading("Tumbling")
        self.tumble = b.text("Tumbling lets a walker roll past one foe each round without drawing a blow.")
        self.example = b.text("Example: Mira tumbles past the gate warden and reaches the stair.")
        self.h_vault = b.heading("Vaulting")
        self.vault = b.text("Vaulting lets a walker clear a low wall in one bound, and when the wall is taller than the walker the bound")
        b.footer("Synthetic Rulebook 1")
        b.page_turn()
        self.vault_tail = b.text("takes a full round and ends on the far side.")
        self.h_fall = b.heading("Falling")
        self.fall = b.text("Falling deals one harm for each span dropped, as the rows below show.")
        self.caption = b.caption("Falling Harm")
        self.table = b.table([["Span", "Harm"], ["1", "1"], ["2", "3"]])
        self.stray = b.text("The old road runs north from here to the salt marsh.")
        b.footer("Synthetic Rulebook 2")
        self.blocks = b.build()
        self.cal = Calibration(self.blocks, profile_for(self.blocks))
        self.requests = prompt.build_requests(self.cal)

    def raws(self) -> list[RawTagResult]:
        page1 = {
            "definitions": [
                {"term": "Tumbling", "block_ids": [self.h_tumble.id, self.tumble.id], "quote": "roll past one foe each round"},
                {
                    "term": "Vaulting",
                    "block_ids": [self.h_vault.id, self.vault.id],
                    "quote": "clear a low wall in one bound",
                    "continues": True,
                },
                # A paraphrase: the words are not in the block.
                {"term": "Leaping", "block_ids": [self.vault.id], "quote": "jump over a small wall"},
            ],
            "instances": [
                {"term": "Tumbling", "block_id": self.example.id, "quote": "Mira tumbles past the gate warden"},
                # An id the page does not hold.
                {"term": "Tumbling", "block_id": "#/texts/999", "quote": "tumbles"},
            ],
            "block_roles": [{"block_id": self.example.id, "role": "example"}],
        }
        page2 = {
            "definitions": [
                {
                    "term": "Vaulting",
                    "block_ids": [self.vault_tail.id],
                    "quote": "takes a full round",
                    "continued_from_previous": True,
                },
                {"term": "Falling", "block_ids": [self.h_fall.id, self.fall.id], "quote": "one harm for each span dropped"},
            ],
            "instances": None,
        }
        return [
            RawTagResult(request_id=r.request_id, prompt_version=VERSION, model="synthetic", payload=p)
            for r, p in zip(self.requests, (page1, page2))
        ]


@pytest.fixture
def book() -> Book:
    return Book()


def by_term(result: pipeline.BuildResult) -> dict:
    return {e.term: e for e in result.entries}


def test_build_verifies_stitches_and_adds_tables(book):
    result = pipeline.build(book.cal, book.requests, book.raws(), VERSION)
    entries = by_term(result)

    # Verification dropped the paraphrase and the unknown id, and counted both.
    assert (result.verify.claims_total, result.verify.claims_kept) == (8, 6)
    assert sorted(d.reason for d in result.verify.drops) == ["quote_not_found", "unknown_block_id"]
    assert "Leaping" not in entries

    # The mechanic that ran out of page is one entry across the turn.
    vault = entries["Vaulting"]
    assert vault.block_ids == (book.h_vault.id, book.vault.id, book.vault_tail.id)
    assert vault.pages == (1, 2) and vault.seams == 1
    assert [e.outcome for e in result.events] == ["joined"]

    # The example attaches to its mechanic and does not end or join it.
    tumble = entries["Tumbling"]
    assert tumble.block_ids == (book.h_tumble.id, book.tumble.id)
    assert [(a.block_id, a.role) for a in tumble.attachments] == [(book.example.id, "example")]

    # The table is one entry, named by its caption, which it claims.
    table = entries["Falling Harm"]
    assert table.kind == "table" and table.block_ids == (book.table.id,)
    assert [(a.block_id, a.role) for a in table.attachments] == [(book.caption.id, "caption")]
    assert [(s.rows, s.cols, s.entry_id) for s in result.table_shapes] == [(3, 2, table.entry_id)]

    assert [e.term for e in result.entries] == ["Tumbling", "Vaulting", "Falling", "Falling Harm"]
    assert len(result.instances) == 1


def test_gates_say_what_they_checked_and_find_the_unclaimed_block(book):
    result = pipeline.build(book.cal, book.requests, book.raws(), VERSION)
    reports = {g.gate: g for g in result.gates}

    assert set(reports) == set(gates.GATE_ORDER)
    residue = reports["residue"]
    assert residue.status == "fail"
    assert [f.block_id for f in residue.findings] == [book.stray.id]
    assert all(len(f.snippet) <= 40 for g in result.gates for f in g.findings)

    # The table entry cannot be asked whether it ends mid-sentence.
    stop = reports["stop"]
    assert stop.status == "pass" and stop.checked == 3 and stop.total == 4
    for name in ("start", "overlap", "coherence", "tables"):
        assert reports[name].status == "pass", name


def test_index_is_written_once_and_is_byte_identical_on_a_second_build(book, tmp_path):
    one = pipeline.build(book.cal, book.requests, book.raws(), VERSION, out_dir=tmp_path / "a")
    two = pipeline.build(book.cal, book.requests, book.raws(), VERSION, out_dir=tmp_path / "b")
    assert one.manifest == two.manifest and one.manifest.entry_count == 4
    for name in (index.ENTRIES_FILE, index.INSTANCES_FILE):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()

    records = [json.loads(line) for line in (tmp_path / "a" / index.ENTRIES_FILE).read_text(encoding="utf-8").splitlines()]
    vault = next(r for r in records if r["term"] == "Vaulting")
    # One sentence that turned the page is joined with a space, not a break.
    assert "taller than the walker the bound takes a full round" in vault["text"]
    assert {b["page"] for b in vault["boxes"]} == {1, 2}

    hits = index.search(tmp_path / "a" / index.SQLITE_FILE, "wall bound")
    assert [h["term"] for h in hits] == ["Vaulting"]


def test_a_finding_the_ledger_does_not_know_fails_the_build_before_writing(book, tmp_path):
    with pytest.raises(pipeline.LedgerFailure) as failure:
        pipeline.build(book.cal, book.requests, book.raws(), VERSION, out_dir=tmp_path / "idx", ledger=Ledger(book="synth"))
    assert [(f.gate, f.block_id) for f in failure.value.check.new] == [("residue", book.stray.id)]
    assert not (tmp_path / "idx").exists()


def test_a_known_or_waived_finding_lets_the_build_through(book, tmp_path):
    first = pipeline.build(book.cal, book.requests, book.raws(), VERSION)
    known = gates.ratchet(first.gates, Ledger(book="synth"))
    assert known.known["residue"] == (book.stray.id,)
    result = pipeline.build(book.cal, book.requests, book.raws(), VERSION, out_dir=tmp_path / "k", ledger=known)
    assert result.ledger_check.ok and result.manifest is not None

    waived = Ledger(book="synth", waivers=(Waiver(gate="residue", key=book.stray.id, reason="flavour text, not a mechanic"),))
    assert pipeline.build(book.cal, book.requests, book.raws(), VERSION, ledger=waived).ledger_check.ok


def test_a_smaller_rebuild_is_refused(book, tmp_path):
    pipeline.build(book.cal, book.requests, book.raws(), VERSION, out_dir=tmp_path / "idx")
    with pytest.raises(index.ShrinkError):
        pipeline.build(book.cal, book.requests[:1], book.raws()[:1], VERSION, out_dir=tmp_path / "idx")
    pipeline.build(book.cal, book.requests[:1], book.raws()[:1], VERSION, out_dir=tmp_path / "idx", allow_shrink=True)


def test_a_failed_page_is_counted_and_named_not_guessed(book):
    raws = book.raws()
    raws[1] = raws[1].model_copy(update={"payload": None, "error": "expired"})
    result = pipeline.build(book.cal, book.requests, raws, VERSION)
    assert result.verify.pages_failed == 1
    assert result.verify.failed_request_ids == (book.requests[1].request_id,)
    # The head flagged a continuation, but an untagged page offers no openings
    # to bound a carry, so nothing is joined on trust.
    assert by_term(result)["Vaulting"].pages == (1,)


def test_summary_is_structural(book):
    result = pipeline.build(book.cal, book.requests, book.raws(), VERSION)
    s = pipeline.summary(result)
    assert s["claims"] == {"total": 8, "kept": 6, "dropped": {"quote_not_found": 1, "unknown_block_id": 1}}
    assert s["entries"] == {"mechanic": 3, "table": 1}
    assert s["gates"]["stop"]["checked"] == 3 and s["gates"]["stop"]["total"] == 4
    text = pipeline.render_summary(result)
    assert "kept 6 of 8" in text and "checked 3 of 4" in text
    # No passage reaches the console: the summary holds numbers and gate notes only.
    assert "salt marsh" not in text and "Mira" not in text


def test_requests_built_from_another_extraction_are_refused():
    from ttrpg_extract.calibration import CoherenceError

    book = Book()
    first = book.requests[0]
    reread = first.blocks[0].model_copy(update={"text": "Rolling lets a walker pass a foe."})
    stale = [first.model_copy(update={"blocks": (reread,) + first.blocks[1:]}), *book.requests[1:]]
    with pytest.raises(CoherenceError, match="another extraction"):
        pipeline.build(book.cal, stale, book.raws(), VERSION)


def test_a_ledger_from_another_extraction_is_refused():
    from ttrpg_extract.calibration import CoherenceError

    book = Book()
    with pytest.raises(CoherenceError, match="ledger"):
        pipeline.build(book.cal, book.requests, book.raws(), VERSION, ledger=Ledger(book="synth", extraction="0" * 16))
    mine = Ledger(book="synth", extraction=book.blocks.extraction_id)
    with pytest.raises(pipeline.LedgerFailure):
        pipeline.build(book.cal, book.requests, book.raws(), VERSION, ledger=mine)


def test_a_failed_page_stays_checked_for_residue(book):
    raws = book.raws()
    raws[1] = raws[1].model_copy(update={"payload": None, "error": "expired"})
    result = pipeline.build(book.cal, book.requests, raws, VERSION)
    residue = next(g for g in result.gates if g.gate == "residue")
    assert residue.checked == residue.total
    unclaimed = {f.block_id for f in residue.findings}
    assert {book.vault_tail.id, book.fall.id, book.stray.id} <= unclaimed


def test_an_instance_on_a_skipped_block_is_left_out_and_counted(book):
    from ttrpg_extract.models import BlockOverride

    ruling = BlockOverride(block_id=book.example.id, action="skip", reason="an aside")
    cal = Calibration(book.blocks, profile_for(book.blocks, overrides=(ruling,)))
    result = pipeline.build(cal, book.requests, book.raws(), VERSION)
    assert result.instances_outside_flow == 1
    assert book.example.id not in {i.block_id for i in result.instances}
    assert "left out    1" in pipeline.render_summary(result)


def test_the_build_counts_held_beside_claimed_and_claimed_only_on_asked_pages(book):
    whole = pipeline.build(book.cal, book.requests, book.raws(), VERSION)
    c = whole.cover
    assert c.blocks == c.held + c.no_heading == len(book.cal.capturable())
    assert c.held_not_asked == 0 and c.held_claimed + c.held_unclaimed == c.held_asked == c.held
    assert pipeline.summary(whole)["containers"]["held"] == c.held
    text = pipeline.render_summary(whole)
    assert "held      " in text and "not checked: whether each heading is one" in text
    # A build of the first page only: the blocks of the other pages are held and counted neither way.
    part = pipeline.build(book.cal, book.requests[:1], book.raws()[:1], VERSION)
    p = part.cover
    assert p.held == c.held and 0 < p.held_asked < p.held and p.held_not_asked == p.held - p.held_asked
    assert "are on pages no request asked about and are counted neither way" in pipeline.render_summary(part)
