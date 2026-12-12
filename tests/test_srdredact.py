"""Names of a setting taken out of a composition: rows, columns, rewordings, footnotes."""

from __future__ import annotations

import json

from ttrpg_extract import srd, srdmd, srdredact

NAMES = ("Zorland*", "Mount Gribble", "=Bel")


def comp_of(*nodes: srd.Node) -> srd.Composition:
    return srd.Composition("synth", len(nodes), tuple(nodes), {})


def nodes_for() -> tuple[srd.Node, ...]:
    return (
        srd.Node("n0", "#/texts/0", 3, "heading", text="Hopping in Zorland", opens=True),
        srd.Node("n1", "#/texts/1", 3, "text", text="A hop costs 2 marks. Zorlanders and elves hop twice. A wall [low] stops 1 hop."),
        srd.Node(
            "n2",
            "#/tables/2",
            3,
            "table",
            rows=(("Hopper", "Land", "Cost"), ("Elf", "any", "2"), ("Snibbet", "Zorland", "3"), ("Zorlander", "Mount Gribble", "4"), ("Short",)),
        ),
        srd.Node("n3", "#/texts/3", 4, "list_item", text="A belfry is no place to hop."),
        srd.Node("n4", "#/texts/4", 4, "text", text="Hops end at dusk", joined=("#/texts/5",)),
    )


def answers(*objects: dict) -> list[str]:
    return [json.dumps(o) for o in objects]


GOOD = (
    {"id": "#/texts/0", "original": "Hopping in Zorland", "reworded": "Hopping"},
    {"id": "#/texts/1", "original": "Zorlanders and elves hop twice.", "reworded": "Elves hop twice."},
    {"id": "#/tables/2", "row": 2, "column": 1, "reworded": ""},
    {"id": "#/tables/2", "row": 3},
    {"id": "#/texts/5", "original": "at dusk", "reworded": "at night", "redact": ["dusk"]},
)


def test_names_are_matched_as_whole_words_with_endings_and_case_where_asked():
    rx = srdredact.pattern(NAMES)
    assert rx.search("the ZORLANDERS came") and rx.search("on mount  gribble") and rx.search("priest of Bel.")
    assert not rx.search("a belfry") and not rx.search("Belt") and not rx.search("bel") and not rx.search("Azorland")
    assert srdredact.pattern(()) is None and srdredact.pattern(("", " ")) is None
    assert srdredact.footnote("Bel of Zorland, at dusk", rx, ("at dusk",)) == "REDACTED of REDACTED, REDACTED"
    # a name of two words is covered whole, though its first word is listed with any ending
    two = srdredact.pattern(("Zorland*", "Zorland Marches", "Old Zorlandic"))
    assert srdredact.footnote("in the Zorland Marches, in Old Zorlandic, by Zorlanders", two, ()) == "in the REDACTED, in REDACTED, by REDACTED"


def test_a_redaction_stores_what_stands_and_counts_what_does_not():
    comp = comp_of(*nodes_for())
    bad = (
        {"id": "#/texts/9", "original": "x", "reworded": "y"},  # no such printed block
        {"id": "#/texts/1", "original": "A hop costs 3 marks.", "reworded": "A hop costs."},  # not the block's text
        {"id": "#/texts/1", "original": "Zorlanders and elves hop twice.", "reworded": "Zorland elves hop twice."},  # still names
        {"id": "#/texts/1", "original": "Zorlanders and elves hop twice.", "reworded": "Elves hop 2 times."},  # a figure put in
        {"id": "#/texts/3", "original": "A belfry is no place to hop.", "reworded": "No place to hop."},  # names nothing
        {"id": "#/tables/2", "row": 9},
        {"id": "#/tables/2", "column": 7},
        {"id": "#/tables/2", "row": 4, "column": 2, "reworded": ""},  # the short row has no such cell
        "not json",
    )
    lines = answers(*GOOD) + [b if isinstance(b, str) else json.dumps(b) for b in bad]
    made = srdredact.take(comp, "x1", lines, NAMES, "a test")
    assert [(r.id, r.row, r.column, r.original, r.reworded) for r in made.rewordings] == [
        ("#/texts/0", None, None, "Hopping in Zorland", "Hopping"),
        ("#/texts/1", None, None, "Zorlanders and elves hop twice.", "Elves hop twice."),
        ("#/tables/2", 2, 1, "Zorland", ""),
        ("#/texts/5", None, None, "at dusk", "at night"),
    ]
    assert made.rows == {"#/tables/2": {3: ("Zorlander", "Mount Gribble", "4")}} and made.columns == {}
    assert made.dropped == {
        "a block that is not printed": 1,
        "text the block does not hold exactly once": 1,
        "a rewording that still holds a listed name": 1,
        "a rewording that adds a figure": 1,
        "a rewording of text that names nothing": 1,
        "a row the table does not have": 1,
        "a column the table does not have": 1,
        "a cell the table does not have": 1,
        "not an answer": 1,
    }
    assert (made.book, made.extraction, made.names) == ("synth", "x1", NAMES)
    assert "4 rewording(s), 1 row(s) and 0 column(s) stand" in srdredact.render_take(made)


def test_applied_redactions_print_other_words_with_a_footnote_of_the_original(tmp_path):
    comp = comp_of(*nodes_for())
    made = srdredact.take(comp, "x1", answers(*GOOD), NAMES, "a test")
    applied = srdredact.apply(comp, [made])
    o, c = srdredact.NOTE_OPEN, srdredact.NOTE_CLOSE
    assert [n.text for n in applied.comp.nodes if n.kind != "table"] == [
        f"Hopping{o}1{c}",
        f"A hop costs 2 marks. Elves hop twice.{o}2{c} A wall [low] stops 1 hop.",
        "A belfry is no place to hop.",
        f"Hops end at night{o}4{c}",
    ]
    assert applied.comp.nodes[2].rows == (("Hopper", "Land", "Cost"), ("Elf", "any", "2"), ("Snibbet", f"{o}3{c}", "3"), ("Short",))
    assert applied.notes == ((1, "Hopping in REDACTED"), (2, "REDACTED and elves hop twice."), (3, "REDACTED"), (4, "at REDACTED"))
    assert (applied.reworded, applied.rows, applied.columns, applied.stale, applied.names_left) == (4, 1, 0, (), ())
    assert (applied.put_in, applied.most_put_in, applied.figures_gone, applied.names) == (1, 1, (), 3)  # 'night'

    out = tmp_path / "synth.md"
    srdmd.write(applied.comp, out, title="synth", notes=applied.notes)
    written = out.read_text(encoding="utf-8")
    assert "## Hopping[^1]\n\n" in written and "Elves hop twice.[^2] A wall \\[low\\] stops 1 hop." in written and "| Snibbet | [^3] | 3 |" in written
    assert written.endswith("[^1]: Hopping in REDACTED\n\n[^2]: REDACTED and elves hop twice.\n\n[^3]: REDACTED\n\n[^4]: at REDACTED\n")
    blocks = srdmd.read(out)
    back = srdmd.read_back(applied.comp, blocks)
    assert (back.nodes, back.blocks, back.same, back.first_wrong) == (5, 5, 5, None)
    assert srdmd.notes(out) == dict(applied.notes)
    assert o not in srdmd.plain(blocks) and "Elves hop twice. A wall [low]" in srdmd.plain(blocks)
    assert srdredact.names_in(srdmd.notes(out).values(), [made]) == 0
    said = srdredact.render(applied, 4, 0)
    assert "4 sentence(s), heading(s) and cell(s)" in said and "1 table row(s) and 0 column(s)" in said and "4 of 4 read back" in said and "not done" in said


def test_a_column_is_left_out_of_the_rows_that_have_it_and_an_emptied_table_is_left_out():
    comp = comp_of(*nodes_for())
    made = srdredact.take(comp, "x1", answers({"id": "#/tables/2", "column": 1}), NAMES, "a test")
    assert made.columns == {"#/tables/2": {1: ("Land", "any", "Zorland", "Mount Gribble")}}
    applied = srdredact.apply(comp, [made])
    assert applied.comp.nodes[2].rows == (("Hopper", "Cost"), ("Elf", "2"), ("Snibbet", "3"), ("Zorlander", "4"), ("Short",))
    assert applied.columns == 1 and applied.names_left == ("#/texts/0", "#/texts/1", "#/tables/2")

    every = srdredact.take(comp, "x1", answers(*({"id": "#/tables/2", "row": r} for r in range(5))), NAMES, "a test")
    emptied = srdredact.apply(comp, [every])
    assert [n.block_id for n in emptied.comp.nodes] == ["#/texts/0", "#/texts/1", "#/texts/3", "#/texts/4"]
    assert emptied.tables_emptied == ("#/tables/2",) and emptied.comp.left_out["#/tables/2"] == srdredact.EVERY_ROW


def test_a_redaction_made_from_other_text_is_not_applied_and_its_block_is_listed():
    made = srdredact.take(comp_of(*nodes_for()), "x1", answers(*GOOD), NAMES, "a test")
    changed = list(nodes_for())
    changed[1] = srd.Node("n1", "#/texts/1", 3, "text", text="A hop costs 2 marks. Zorlanders hop twice.")
    changed[2] = srd.Node("n2", "#/tables/2", 3, "table", rows=(("Hopper", "Land", "Cost"), ("Elf", "any", "2"), ("Snibbet", "Zorland", "3"), ("Zorlander", "the hills", "4")))
    applied = srdredact.apply(comp_of(*changed), [made])
    assert applied.stale == ("#/texts/1", "#/tables/2")
    assert applied.comp.nodes[1].text == "A hop costs 2 marks. Zorlanders hop twice."
    assert len(applied.comp.nodes[2].rows) == 4 and applied.rows == 0  # the row is not the row that was ruled on
    assert applied.names_left == ("#/texts/1", "#/tables/2")
    assert "2 block(s) no longer hold the text" in srdredact.render(applied)


def test_a_rewording_that_loses_a_figure_is_listed_and_words_put_in_are_counted():
    comp = comp_of(srd.Node("n0", "#/texts/0", 3, "text", text="In Zorland a hop costs 2 marks or 3 pips."))
    made = srdredact.take(
        comp, "x1", answers({"id": "#/texts/0", "original": "In Zorland a hop costs 2 marks or 3 pips.", "reworded": "By default a hop costs 2 marks."}), NAMES, "a test"
    )
    applied = srdredact.apply(comp, [made])
    assert applied.figures_gone == ("#/texts/0",) and (applied.put_in, applied.most_put_in) == (2, 2)
    assert srdredact.words_put_in("the Hop of the hop", "the hop, the hop, the hop") == 2
