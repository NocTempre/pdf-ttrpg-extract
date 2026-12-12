"""Heading containers: every block under the nearest heading above it."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract import containers
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Attachment, BlockOverride, Entry, Instance

WRAPPED = "A hero who wall hops gains ground on every wall the hero touches along the way."


def cal_of(b: BookBuilder, **changes) -> Calibration:
    bb = b.build()
    return Calibration(bb, profile_for(bb, **changes))


def line(b: BookBuilder, text: str):
    """One short narrow line of body size: read as a body-size heading by shape."""
    block = b.add(text, "text", height=11.0)
    box = block.bbox.model_copy(update={"x1": block.bbox.x0 + 80})
    b.blocks[-1] = block.model_copy(update={"spans": (block.spans[0].model_copy(update={"bbox": box}),)})
    return b.blocks[-1]


def entry(cal, term, blocks, attachments=()):
    book = cal.book.book
    return Entry(
        entry_id=f"{book}:{blocks[0].id}", book=book, term=term, kind="mechanic",
        block_ids=tuple(x.id for x in blocks), attachments=tuple(Attachment(block_id=x.id, role="example") for x in attachments),
        pages=tuple(sorted({x.page for x in blocks})), quote=term, stop="heading",
    )


def test_each_heading_holds_the_blocks_down_to_the_next_heading():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    a1, a2 = b.text(WRAPPED), b.text("The hop ends when the hero lands on level ground again.")
    h2 = b.heading("Moat Vault")
    t = b.table([["Moat", "Vault"], ["narrow", "easy"]])
    c = b.caption("Moats and their vaults.")
    cal = cal_of(b)
    found = containers.contain(cal)
    assert [(x.heading_id, x.block_ids) for x in found] == [(h1.id, (a1.id, a2.id)), (h2.id, (t.id, c.id))]
    assert [x.container_id for x in found] == [f"synth:under:{h1.id}", f"synth:under:{h2.id}"]
    assert [x.heading_kind for x in found] == ["heading", "heading"]


def test_every_capturable_block_is_in_exactly_one_container():
    b = BookBuilder()
    b.text("A line that stands before any heading of the book at all.")
    b.heading("Wall Hop")
    b.text(WRAPPED)
    b.column_turn()
    b.text("The hop ends when the hero lands on level ground again.")
    b.page_turn()
    b.heading("Moat Vault")
    b.heading("Narrow Moats")
    b.table([["Moat", "Vault"], ["narrow", "easy"]])
    b.footer("Page 2")
    cal = cal_of(b)
    held = [i for x in containers.contain(cal) for i in x.block_ids]
    assert sorted(held) == sorted(x.id for x in cal.capturable())
    assert len(set(held)) == len(held)


def test_blocks_before_the_first_heading_are_held_by_a_container_with_no_heading():
    b = BookBuilder()
    a = b.text("A line that stands before any heading of the book at all.")
    h = b.heading("Wall Hop")
    cal = cal_of(b)
    first, second = containers.contain(cal)
    assert (first.heading_id, first.heading_kind, first.block_ids, first.container_id) == (None, None, (a.id,), "synth:under:")
    assert (second.heading_id, second.block_ids) == (h.id, ())


def test_a_book_that_opens_with_a_heading_has_no_container_without_one():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(WRAPPED)
    assert all(x.heading_id is not None for x in containers.contain(cal_of(b)))


def test_a_body_size_heading_opens_a_container_of_its_own():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    a = b.text(WRAPPED)
    s = line(b, "Hopping Twice")
    c = b.text("A second hop from the same wall costs the hero a full pace of ground.")
    cal = cal_of(b)
    assert cal.kind(s) == "section_heading"
    found = containers.contain(cal)
    assert [(x.heading_id, x.heading_kind, x.block_ids) for x in found] == [
        (h.id, "heading", (a.id,)),
        (s.id, "section_heading", (c.id,)),
    ]


def test_a_line_ruled_to_be_body_is_held_and_opens_nothing():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    s = line(b, "Hopping Twice")
    c = b.text(WRAPPED)
    cal = cal_of(b, overrides=(BlockOverride(block_id=s.id, action="body", reason="read on the page"),))
    (only,) = containers.contain(cal)
    assert (only.heading_id, only.block_ids) == (h.id, (s.id, c.id))


def test_furniture_and_skipped_blocks_are_in_no_container():
    b = BookBuilder()
    b.heading("Wall Hop")
    a = b.text(WRAPPED)
    f = b.footer("Page 1")
    k = b.text("A line the owner ruled out of the book by hand.")
    cal = cal_of(b, overrides=(BlockOverride(block_id=k.id, action="skip", reason="read on the page"),))
    (only,) = containers.contain(cal)
    assert only.block_ids == (a.id,) and f.id not in containers.by_block([only])


def test_pages_cover_the_heading_and_every_block():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(WRAPPED)
    b.page_turn()
    b.text("The hop ends when the hero lands on level ground again.")
    b.page_turn()
    b.heading("Moat Vault")
    first, second = containers.contain(cal_of(b))
    assert first.pages == (1, 2) and second.pages == (3,)


def test_by_block_puts_a_heading_in_the_container_it_opens():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    a = b.text(WRAPPED)
    found = containers.contain(cal_of(b))
    assert containers.by_block(found) == {h.id: found[0].container_id, a.id: found[0].container_id}


def test_entries_in_lists_an_entry_under_each_container_it_has_a_block_or_attachment_in():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    b.heading("Moat Vault")
    a2 = b.text("A vault carries the hero over a moat of any width.")
    a3 = b.text("Example: a hero vaults a narrow moat.")
    cal = cal_of(b)
    found = containers.contain(cal)
    hop = entry(cal, "Wall Hop", [h1, a1], attachments=[a3])
    vault = entry(cal, "Moat Vault", [a2])
    assert containers.entries_in(found, [hop, vault]) == {
        found[0].container_id: (hop.entry_id,),
        found[1].container_id: (hop.entry_id, vault.entry_id),
    }


def test_spread_names_an_entry_whose_body_stands_under_two_headings_and_not_one_with_a_far_attachment():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    b.heading("Moat Vault")
    a2 = b.text("A vault carries the hero over a moat of any width.")
    cal = cal_of(b)
    found = containers.contain(cal)
    across = entry(cal, "Wall Hop", [h1, a1, a2])
    within = entry(cal, "Wall Hop", [h1, a1], attachments=[a2])
    assert containers.spread(found, [across]) == (across.entry_id,)
    assert containers.spread(found, [within]) == ()


def test_cover_counts_held_and_claimed_apart():
    b = BookBuilder()
    loose = b.text("A line that stands before any heading of the book at all.")
    h1 = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    a2 = b.text("The hop ends when the hero lands on level ground again.")
    b.heading("Moat Vault")
    b.heading("Narrow Moats")
    a3 = b.text("A vault carries the hero over a moat of any width.")
    cal = cal_of(b)
    found = containers.contain(cal)
    entries = [entry(cal, "Wall Hop", [h1, a1])]
    instances = [Instance(instance_id=f"synth:{loose.id}:0", book="synth", term="Wall Hop", block_id=loose.id, page=1, quote="A line")]
    c = containers.cover(cal, found, entries, instances)
    assert (c.containers, c.display, c.body_size, c.empty) == (4, 3, 0, 1)
    assert (c.blocks, c.held, c.held_asked, c.held_claimed, c.held_unclaimed, c.held_not_asked) == (4, 3, 3, 1, 2, 0)
    assert c.no_heading == 1
    assert (c.largest, c.entries, c.entries_spread) == (2, 1, 0)
    assert a2.id not in containers.claimed_blocks(entries, instances) and a3.id in containers.by_block(found)


def test_cover_counts_the_containers_a_listed_label_line_opens():
    b = BookBuilder()
    b.heading("Wall Hop")
    b.text(WRAPPED)
    line(b, "Reach: two walls")
    b.text("The reach is counted from the wall the hero left and not from the ground.")
    b.text("A hero in heavy boots counts one wall fewer than that.")
    cal = cal_of(b)
    c = containers.cover(cal, containers.contain(cal), [], [])
    assert (c.by_listed_line, c.by_listed_line_blocks) == (1, 2)
    assert "opened by a line the labels gate lists" in containers.render_cover(c)


def test_render_cover_is_counts_only_and_says_what_is_not_checked():
    b = BookBuilder()
    b.text("A line that stands before any heading of the book at all.")
    b.heading("Wall Hop")
    b.text(WRAPPED)
    cal = cal_of(b)
    text = containers.render_cover(containers.cover(cal, containers.contain(cal), [], []))
    assert "1 of 2 block(s) stand under a heading" in text
    assert "under no heading: 1 block(s)" in text
    assert "not checked: whether each heading is one" in text
    assert "Wall" not in text and "hero" not in text


def test_an_empty_book_has_no_container():
    b = BookBuilder()
    b.footer("Page 1")
    cal = cal_of(b)
    assert containers.contain(cal) == ()
    c = containers.cover(cal, (), [], [])
    assert (c.containers, c.blocks, c.largest) == (0, 0, 0)


# -- a body-size heading's container under a display heading's -----------------


def test_a_body_size_container_names_the_nearest_display_heading_above_as_its_parent():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    b.text(WRAPPED)
    s1 = line(b, "Hopping Twice")
    b.text("A second hop from the same wall costs the hero a full pace of ground.")
    s2 = line(b, "Hopping Thrice")
    b.text("A third hop is beyond any hero who wears boots of any kind.")
    h2 = b.heading("Moat Vault")
    b.text("A vault carries the hero over a moat of any width.")
    found = containers.contain(cal_of(b))
    assert [(x.heading_id, x.parent_id) for x in found] == [
        (h1.id, None),
        (s1.id, f"synth:under:{h1.id}"),
        (s2.id, f"synth:under:{h1.id}"),
        (h2.id, None),
    ]


def test_a_body_size_heading_with_no_display_heading_above_has_no_parent():
    b = BookBuilder()
    b.text(WRAPPED)
    s = line(b, "Hopping Twice")
    b.text("A second hop from the same wall costs the hero a full pace of ground.")
    found = containers.contain(cal_of(b))
    assert [(x.heading_id, x.parent_id) for x in found] == [(None, None), (s.id, None)]


def test_a_display_headings_span_is_its_blocks_and_those_under_it_in_reading_order():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    s1 = line(b, "Hopping Twice")
    a2 = b.text("A second hop from the same wall costs the hero a full pace of ground.")
    t = b.table([["Wall", "Hop"], ["low", "easy"]])
    h2 = b.heading("Moat Vault")
    a3 = b.text("A vault carries the hero over a moat of any width.")
    found = containers.contain(cal_of(b))
    assert containers.spans(found) == {f"synth:under:{h1.id}": (a1.id, s1.id, a2.id, t.id), f"synth:under:{h2.id}": (a3.id,)}
    assert containers.children(found) == {f"synth:under:{h1.id}": (f"synth:under:{s1.id}",)}


def test_a_span_holds_the_same_blocks_whether_a_line_under_it_is_read_as_a_heading_or_ruled_body():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    s = line(b, "Reach: two walls")
    a2 = b.text("The reach is counted from the wall the hero left and not from the ground.")
    bb = b.build()
    read = containers.contain(Calibration(bb, profile_for(bb)))
    ruled = containers.contain(Calibration(bb, profile_for(bb, overrides=(BlockOverride(block_id=s.id, action="body", reason="read on the page"),))))
    key = f"synth:under:{h.id}"
    assert containers.spans(read)[key] == containers.spans(ruled)[key] == (a1.id, s.id, a2.id)


def test_cover_counts_the_containers_under_a_display_heading_and_the_spans():
    b = BookBuilder()
    b.heading("Wall Hop")
    line(b, "Hopping Twice")
    b.text("A second hop from the same wall costs the hero a full pace of ground.")
    b.text("A third hop is beyond any hero who wears boots of any kind.")
    b.heading("Moat Vault")
    cal = cal_of(b)
    c = containers.cover(cal, containers.contain(cal), [], [])
    assert (c.display, c.body_size, c.under_display, c.empty, c.spans_empty, c.largest, c.largest_span) == (2, 1, 1, 2, 1, 2, 2)
    assert "1 of the 1 body-size container(s) are under a display heading's" in containers.render_cover(c)


def test_cover_counts_claimed_only_on_pages_a_request_asked_about():
    b = BookBuilder()
    h1 = b.heading("Wall Hop")
    a1 = b.text(WRAPPED)
    b.text("The hop ends when the hero lands on level ground again.")
    b.page_turn()
    b.heading("Moat Vault")
    b.text("A vault carries the hero over a moat of any width.")
    b.text("A hero in heavy boots cannot vault a moat at all.")
    cal = cal_of(b)
    found = containers.contain(cal)
    entries = [entry(cal, "Wall Hop", [h1, a1])]
    c = containers.cover(cal, found, entries, [], tagged={1})
    assert (c.held, c.held_asked, c.held_claimed, c.held_unclaimed, c.held_not_asked) == (4, 2, 1, 1, 2)
    text = containers.render_cover(c)
    assert "2 are on a page a request asked about: 1 of those are claimed" in text
    assert "the other 2 are on pages no request asked about and are counted neither way" in text
    whole = containers.cover(cal, found, entries, [])
    assert (whole.held_asked, whole.held_unclaimed, whole.held_not_asked) == (4, 3, 0)
    assert "no request asked about" not in containers.render_cover(whole)


def test_a_body_size_line_ruled_to_be_a_heading_opens_a_container_with_no_parent():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    b.text(WRAPPED)
    s = line(b, "Moat Vault")
    a = b.text("A vault carries the hero over a moat of any width.")
    cal = cal_of(b, overrides=(BlockOverride(block_id=s.id, action="heading", reason="read on the page"),))
    first, second = containers.contain(cal)
    assert (second.heading_id, second.heading_kind, second.parent_id, second.block_ids) == (s.id, "heading", None, (a.id,))
    assert containers.spans([first, second])[f"synth:under:{h.id}"] == first.block_ids


# -- a table ruled to open with a name ----------------------------------------

NAME_ROWS = [["Glimmer Hop", "Quorl 3"], ["Reach: 20 paces", "Sort: frobbing Lasts: 2 gribbles"]]


def named_book():
    b = BookBuilder()
    h = b.heading("Wall Hop")
    a = b.text(WRAPPED)
    t = b.table(NAME_ROWS)
    x = b.text("A glimmer hop carries the hero to any wall the hero can see.")
    s = line(b, "Hopping Twice")
    y = b.text("A second hop from the same wall costs the hero a full pace of ground.")
    return b, h, a, t, x, s, y


def ruled(t):
    return (BlockOverride(block_id=t.id, action="name_table", reason="read on the page: a name over its fields"),)


def test_a_table_that_opens_with_a_name_opens_nothing_until_it_is_ruled():
    b, h, a, t, x, s, y = named_book()
    first, second = containers.contain(cal_of(b))
    assert first.block_ids == (a.id, t.id, x.id) and second.parent_id == f"synth:under:{h.id}"


def test_a_table_ruled_to_open_with_a_name_opens_a_container_and_is_its_first_block():
    b, h, a, t, x, s, y = named_book()
    cal = cal_of(b, overrides=ruled(t))
    assert cal.kind(t) == "table"  # for the index it is the table it was
    first, second, third = containers.contain(cal)
    assert (first.heading_id, first.block_ids) == (h.id, (a.id,))
    assert (second.container_id, second.heading_id, second.heading_kind, second.parent_id) == (f"synth:under:{t.id}", t.id, "name_table", None)
    assert second.block_ids == (t.id, x.id) and second.pages == (1,)
    # The body-size line under it is its child, as under a display heading.
    assert (third.heading_id, third.parent_id, third.block_ids) == (s.id, f"synth:under:{t.id}", (y.id,))
    assert containers.spans([first, second, third])[f"synth:under:{t.id}"] == (t.id, x.id, s.id, y.id)
    assert containers.by_block([first, second, third])[t.id] == f"synth:under:{t.id}"


def test_a_ruling_moves_blocks_between_containers_and_holds_the_same_blocks():
    b, h, a, t, x, s, y = named_book()
    for cal in (cal_of(b), cal_of(b, overrides=ruled(t))):
        held = [i for c in containers.contain(cal) for i in c.block_ids]
        assert sorted(held) == sorted(blk.id for blk in cal.flow if cal.kind(blk) in ("body", "table", "caption"))
        assert len(held) == len(set(held)) == 4


def test_cover_counts_the_containers_a_ruled_table_opens_and_its_parts_add_up():
    b, h, a, t, x, s, y = named_book()
    cal = cal_of(b, overrides=ruled(t))
    c = containers.cover(cal, containers.contain(cal), [], [])
    assert (c.containers, c.display, c.body_size, c.named, c.under_display) == (3, 1, 1, 1, 1)
    assert c.display + c.body_size + c.named == c.containers  # no container is left out of the line
    assert (c.held, c.blocks, c.largest_span, c.spans_empty) == (4, 4, 3, 0)
    text = containers.render_cover(c)
    assert "1 by a table ruled to open with a name" in text and "or such a table" in text
    assert "Glimmer" not in text
    plain = containers.render_cover(containers.cover(cal_of(b), containers.contain(cal_of(b)), [], []))
    assert "ruled to open with a name" not in plain and "such a table" not in plain
