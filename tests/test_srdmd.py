"""The Markdown file of a composition: written, read back, and compared node by node."""

from __future__ import annotations

from ttrpg_extract import srd, srdmd

AWKWARD = (
    "* Only 2d6 | [see] <b> #1 _x_ `y` \\ & ~ and a star at the end*",
    "- a dash that is not a list",
    "+ a plus that is not a list",
    "12. a number that is not a list",
    "# a hash that is not a heading",
    "| a bar that is not a table |",
    "*stars that are not a caption*",
)


def comp_of(*nodes: srd.Node) -> srd.Composition:
    return srd.Composition("synth", len(nodes), tuple(nodes), {})


def nodes_for() -> tuple[srd.Node, ...]:
    out = [
        srd.Node("n0", "#/texts/0", 3, "heading", text="Wall Hop", opens=True),
        srd.Node("n1", "#/texts/1", 3, "section_heading", text="Mud Hop: the low wall", opens=True),
        srd.Node("n2", "#/texts/2", 3, "caption", text="Zorp by roll*"),
        srd.Node("n3", "#/tables/3", 3, "table", rows=(("Roll", "Result | or"), ("1",), ("2-3", "Zorp", "* gribble"))),
        srd.Node("n4", "#/texts/4", 4, "list_item", text="Snibbet: one in each round."),
    ]
    out.extend(srd.Node(f"n{5 + i}", f"#/texts/{5 + i}", 4, "text", text=text) for i, text in enumerate(AWKWARD))
    return tuple(out)


def test_what_is_written_is_read_back_as_the_same_nodes(tmp_path):
    comp = comp_of(*nodes_for())
    out = tmp_path / "srd" / "synth.md"
    srdmd.write(comp, out, {3: 12, 4: 13}, title="synth: a title with a * in it")
    written = out.read_text(encoding="utf-8")
    assert written.startswith("# synth: a title with a \\* in it\n\n## Wall Hop <sub>p. 12</sub>\n\n### Mud Hop: the low wall <sub>p. 12</sub>\n\n")
    assert "\n\n| Roll | Result \\| or |  |\n| --- | --- | --- |\n| 1 |  |  |\n| 2-3 | Zorp | \\* gribble |\n\n" in written
    assert "\n\n- Snibbet: one in each round.\n\n" in written and "\n\n\\- a dash that is not a list\n\n" in written and "\n\n12\\. a number" in written
    blocks = srdmd.read(out)
    back = srdmd.read_back(comp, blocks)
    assert (back.nodes, back.blocks, back.same, back.first_wrong) == (12, 12, 12, None)
    assert [b[0] for b in blocks[:5]] == ["heading", "section_heading", "caption", "table", "list_item"]
    assert all(kind == "text" and text == want for (kind, text, _), want in zip(blocks[5:], AWKWARD))
    # What the searches of the written file run on: the words, a table's cells one after another.
    plain = srdmd.plain(blocks)
    assert "Roll Result | or  1   2-3 Zorp * gribble" in plain and "<sub>" not in plain and "p. 12" not in plain
    assert "12 of 12 node(s)" in srdmd.render(back) and "first that is not" not in srdmd.render(back)


def test_a_block_missing_or_changed_in_the_file_is_found(tmp_path):
    comp = comp_of(*nodes_for())
    out = tmp_path / "synth.md"
    srdmd.write(comp, out)
    assert "<sub>" not in out.read_text(encoding="utf-8")  # no folio known: no pointer
    whole = out.read_text(encoding="utf-8")
    out.write_text(whole.replace("- Snibbet: one in each round.\n\n", ""), encoding="utf-8")
    back = srdmd.read_back(comp, srdmd.read(out))
    assert (back.blocks, back.first_wrong) == (11, "#/texts/4") and back.same == 4
    out.write_text(whole.replace("| 2-3 | Zorp |", "| 2-3 | Zurp |"), encoding="utf-8")
    back = srdmd.read_back(comp, srdmd.read(out))
    assert (back.blocks, back.same, back.first_wrong) == (12, 11, "#/tables/3")
    assert "first that is not: #/tables/3" in srdmd.render(back)
    out.write_text(whole + "\nA line no node holds.\n", encoding="utf-8")
    back = srdmd.read_back(comp, srdmd.read(out))
    assert (back.blocks, back.same, back.first_wrong) == (13, 12, "after the last node")
