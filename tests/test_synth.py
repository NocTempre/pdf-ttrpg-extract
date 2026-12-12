from synth import BookBuilder, profile_for, request_for


def test_builder_lays_out_columns_and_pages():
    b = BookBuilder()
    h = b.heading("Tumbling")
    p1 = b.text("Tumbling lets a character roll past a foe.")
    b.column_turn()
    p2 = b.text("A second column of invented words.")
    b.page_turn()
    p3 = b.text("A second page.")
    b.footer("Synthetic Rulebook 2")
    book = b.build()

    assert [x.order for x in book.blocks] == [0, 1, 2, 3, 4]
    assert h.bbox.bottom <= p1.bbox.top
    assert p2.bbox.x0 > p1.bbox.x1 and p2.bbox.top < p1.bbox.bottom
    assert (p1.page, p3.page) == (1, 2)
    assert book.fingerprint.page_count == 2
    assert set(book.page_sizes) == {1, 2}


def test_request_excludes_furniture_and_carries_context():
    b = BookBuilder()
    b.text("First page body one.")
    tail = b.text("First page body two runs on to the")
    b.footer("Synthetic Rulebook 1")
    b.page_turn()
    head = b.text("next page and finishes.")
    book = b.build()

    req = request_for(book, 2)
    assert req.request_id == "synth-p0002"
    assert [x.id for x in req.blocks] == [head.id]
    assert req.context_before[-1].id == tail.id
    assert all(not x.furniture for x in req.blocks + req.context_before)


def test_profile_matches_builder_design():
    book = BookBuilder().build()
    prof = profile_for(book, folio_offset=2)
    assert prof.body_line_height < prof.heading_floor
    assert prof.folio_offset == 2
