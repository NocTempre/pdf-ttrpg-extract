"""Openings the layout shows: headings with something under them, and run-in labels."""

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import openings
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Attachment, Entry

LONG = "Invented prose about the brindle tally that runs on for several lines so the page shows its own measure. " * 2


@pytest.mark.parametrize(
    "text, label",
    [
        ("Mistfall: a warden adrift sinks one span.", "Mistfall"),
        ("Brindle Tally, Lesser: each span costs a point.", "Brindle Tally, Lesser"),
        ("1.5-span walker: crosses a span and a half.", "1.5-span walker"),
        (chr(0xBB) + " Hardy Folk: all wardens resist cold.", "Hardy Folk"),  # a printed bullet
        (chr(0x8D) + " Ropework: a thrown rope ends a fall.", "Ropework"),  # a bullet that is not text
        ("EXAMPLE: a warden crosses two spans.", "EXAMPLE"),  # a label, though not a mechanic
    ],
)
def test_a_short_label_and_a_colon_open_a_block(text, label):
    assert openings.run_in_label(text) == label


@pytest.mark.parametrize(
    "text",
    [
        "A warden adrift in mist sinks one span each round.",  # no label
        "the following applies: wardens sink.",  # lower-case opening
        "She rolls a die. Result: the warden sinks.",  # a sentence ends inside
        "At 10:30 the mist lifts.",  # a colon with no space after it
        "One two three four five six seven: too many words.",
        "Mistfall:",  # nothing after the colon
        "12: a number is not a name.",
        "W" * 61 + ": too long to be a name.",
    ],
)
def test_other_openings_carry_no_label(text):
    assert openings.run_in_label(text) is None


def test_cues_follow_block_kinds():
    b = BookBuilder()
    chapter = b.heading("Wardens")
    head = b.heading("Glimmerwalk")
    lead = b.text(LONG)
    item = b.add("Mistfall: a warden adrift in mist sinks one span each round.", "list_item")
    caption = b.caption("Brindle: the cost of each span")
    b.table([["Spans", "Brindle"], ["1", "0"]])
    last = b.heading("Sigils")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    found = openings.cues(cal)
    assert found == {head.id: "heading", item.id: "label"}
    # A heading over a heading, a heading with nothing after it, plain prose,
    # and a caption (not body) carry no cue.
    assert not {chapter.id, last.id, lead.id, caption.id} & set(found)


def _entry(blocks, *, attachments=()) -> Entry:
    return Entry(
        entry_id=f"synth:{blocks[0].id}",
        book="synth",
        term="Glimmerwalk",
        kind="mechanic",
        block_ids=tuple(b.id for b in blocks),
        attachments=tuple(Attachment(block_id=a.id, role="note") for a in attachments),
        pages=tuple(sorted({b.page for b in blocks})),
        quote="Glimmerwalk",
        stop="end_of_claim",
    )


def test_fates_say_what_a_build_did_at_each_cue_on_a_tagged_page():
    b = BookBuilder()
    head = b.heading("Glimmerwalk")
    lead = b.text(LONG)
    inside = b.text("Mistfall: a warden adrift in thick mist sinks one span each round.")
    attached = b.text("Ropework: a thrown rope ends a fall at once for any warden near.")
    opens = b.text("Sigilcraft: a warden may mark one span of the walk each day.")
    nothing = b.text("Tallyman: a warden counts the brindle owed by the whole band.")
    b.page_turn()
    untagged = b.text("Farwalk: a warden crosses two spans at a dead run each round.")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    entries = [_entry([lead, inside], attachments=[attached]), _entry([opens])]

    # The heading is not held, and the entry opens right under it: it opens.
    assert openings.fates(cal, entries, [1]) == {
        head.id: "opens",
        inside.id: "inside",
        attached.id: "attached",
        opens.id: "opens",
        nothing.id: "none",
    }
    assert openings.fates(cal, entries, [1, 2])[untagged.id] == "none"
    # Opening beats being inside: a block one entry opens at and another holds.
    assert openings.fates(cal, [*entries, _entry([lead, opens])], [1])[opens.id] == "opens"
    # A heading held in the body of an entry that opened before it is inside.
    assert openings.fates(cal, [_entry([nothing, head])], [1])[head.id] == "inside"
    assert openings.fates(cal, [], [1])[head.id] == "none"
