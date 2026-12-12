"""The profile learner recovers each synthetic book's own design.

One design passing proves nothing (the point of per-book learning), so each
behaviour is checked against several books with different sizes and gaps.
All text is invented.
"""

from __future__ import annotations

import json

import pytest

from synth import COLUMNS, PAGE_H, PAGE_W, BookBuilder
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox
from ttrpg_extract.profile import learn_profile, learn_report

SYLL = ("ba", "ko", "mi", "ru", "ten", "sol", "dra", "vek")


def word(n: int) -> str:
    return SYLL[n % 8] + SYLL[(n // 8) % 8] + SYLL[(n // 64) % 8]


class Words:
    """Unique invented sentences so no body text repeats by accident."""

    def __init__(self) -> None:
        self.n = 0

    def sentence(self, words: int = 8) -> str:
        out = [word(self.n + i) for i in range(words)]
        self.n += words
        return (" ".join(out)).capitalize() + "."

    def title(self, words: int = 2) -> str:
        out = [word(self.n + i).capitalize() for i in range(words)]
        self.n += words
        return " ".join(out)


def para(b: BookBuilder, w: Words, lines: int, body: float, gap: float):
    """A body paragraph of `lines` lines, `gap` points below the previous block."""
    b.gap(gap - 4.0)  # the builder already leaves 4 points
    return b.add(w.sentence(6 * lines + 2), height=lines * body)


def fixed(b: BookBuilder, text: str, x0: float, top: float, width: float = 80.0, height: float = 10.0, label="text"):
    return b.add(text, label, bbox=BBox(x0=x0, top=top, x1=x0 + width, bottom=top + height))


def footer_line(b: BookBuilder, text: str, *, x0: float = 270.0, label="text", furniture=False):
    """A running foot in the bottom margin, placed without moving the cursor."""
    return b.add(
        text, label, furniture=furniture, bbox=BBox(x0=x0, top=PAGE_H - 36.0, x1=x0 + 90.0, bottom=PAGE_H - 26.0)
    )


def header_line(b: BookBuilder, text: str, *, x0: float = 54.0):
    return b.add(text, "text", bbox=BBox(x0=x0, top=22.0, x1=x0 + 120.0, bottom=32.0))


def prose_book(body: float, gap: float, lines_cycle: tuple[int, ...], pages: int = 10, per_page: int = 7):
    b = BookBuilder()
    w = Words()
    i = 0
    for p in range(pages):
        for _ in range(per_page):
            para(b, w, lines_cycle[i % len(lines_cycle)], body, gap)
            i += 1
        if p < pages - 1:
            b.page_turn()
    return b.build()


# ---------------------------------------------------------------------------
# body line height
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("body", [9.5, 11.0, 13.0, 14.5])
def test_body_line_height_on_mostly_multiline_book(body):
    # 1 single-line paragraph in 10; the rest are 3 to 6 lines.
    book = prose_book(body, 5.0, (1, 3, 4, 5, 6, 3, 4, 5, 6, 4), pages=10, per_page=7)
    assert learn_profile(book).body_line_height == pytest.approx(body, abs=0.01)


def test_body_line_height_when_two_lines_is_the_mode():
    # Single lines exist but are rare; two-line blocks dominate.
    book = prose_book(12.0, 5.0, (2, 2, 2, 2, 2, 2, 2, 2, 4, 1), pages=10, per_page=7)
    assert learn_profile(book).body_line_height == pytest.approx(12.0, abs=0.01)


def tight_book(leading: float, cut: float, lines_cycle: tuple[int, ...], *, bump: float = 0.0, pages: int = 8):
    """A book boxed the way a layout model boxes it: a block of k lines runs
    from the top of its first line to the bottom of its last, so it is
    k * leading - cut tall, and its text fills the column at a density that
    goes with the leading. Every other block is `bump` taller (a list item)."""
    b = BookBuilder()
    w = Words()
    per_line = (COLUMNS[0][1] - COLUMNS[0][0]) / (0.42 * leading)
    i = 0
    for p in range(pages):
        for _ in range(6):
            k = lines_cycle[i % len(lines_cycle)]
            words = max(1, round(k * per_line / 7.5))
            b.gap(leading + cut - 4.0)
            b.add(w.sentence(words), height=k * leading - cut + (bump if i % 2 else 0.0))
            i += 1
        if p < pages - 1:
            b.page_turn()
    return b.build()


@pytest.mark.parametrize("leading,cut", [(10.0, 2.0), (12.0, 2.5), (14.0, 3.0)])
def test_body_line_is_the_step_between_tightly_boxed_blocks(leading, cut):
    # No block is one line, and no height is a multiple of the leading.
    book = tight_book(leading, cut, (2, 3, 5, 6, 7, 9, 10, 3, 4))
    assert learn_profile(book).body_line_height == pytest.approx(leading, abs=0.11)
    assert learn_report(book)["body_line_height"]["fallback"] is None


def test_blocks_boxed_a_little_taller_stay_on_the_same_leading():
    book = tight_book(10.0, 2.0, (2, 3, 5, 6, 7, 9, 10, 3, 4), bump=0.9)
    prof = learn_profile(book)
    assert prof.body_line_height == pytest.approx(10.0, abs=0.11)
    assert prof.aside_line_height is None


def test_double_the_leading_is_not_learned_when_only_even_line_counts_occur():
    # Heights step by twice the leading. Text density says that step is too
    # large, so the learner keeps its density estimate and says it fell back.
    book = tight_book(10.0, 2.0, (2, 4, 6, 8))
    report = learn_report(book)["body_line_height"]
    assert learn_profile(book).body_line_height == pytest.approx(10.0, rel=0.25)
    assert report["fallback"] is not None and report["steps_tried"] == 0


def test_body_line_ignores_headings_tables_and_docling_furniture():
    b = BookBuilder()
    w = Words()
    for p in range(8):
        b.heading(w.title())
        for lines in (1, 3, 4, 2, 1):
            para(b, w, lines, 10.0, 6.0)
        b.table([["a", "b"], ["c", "d"], ["e", "f"]])
        b.footer("Foot")
        b.page_turn()
    prof = learn_profile(b.build())
    assert prof.body_line_height == pytest.approx(10.0, abs=0.01)


# ---------------------------------------------------------------------------
# heading floor
# ---------------------------------------------------------------------------


def heading_book(body: float, heading_heights: tuple[float, ...]):
    b = BookBuilder()
    w = Words()
    for p in range(8):
        for hh in heading_heights:
            b.add(w.title(), "section_header", height=hh, heading_level=1)
            for lines in (1, 3, 4):
                para(b, w, lines, body, 5.0)
        b.page_turn()
    return b.build()


@pytest.mark.parametrize(
    "body,heights",
    [(11.0, (18.0,)), (9.0, (14.0, 24.0)), (13.0, (20.0, 30.0)), (10.0, (13.5,))],
)
def test_heading_floor_sits_between_body_and_smallest_labelled_heading(body, heights):
    prof = learn_profile(heading_book(body, heights))
    assert prof.body_line_height == pytest.approx(body, abs=0.01)
    assert body < prof.heading_floor <= min(heights)


def test_heading_floor_falls_back_to_ratio_and_says_so():
    book = prose_book(11.0, 5.0, (1, 3, 4, 5), pages=6)
    prof = learn_profile(book)
    report = learn_report(book)
    assert prof.heading_floor == pytest.approx(1.35 * 11.0, abs=0.01)
    assert report["heading_floor"]["fallback"]
    assert any(n.startswith("heading_floor") for n in report["notes"])


def test_body_size_labelled_headings_do_not_set_the_floor():
    # Headings barely taller than a body line are body-size headings (shape
    # test in Calibration); they are not evidence of a display size.
    prof = learn_profile(heading_book(11.0, (11.5,)))
    assert prof.heading_floor == pytest.approx(1.35 * 11.0, abs=0.01)


def test_learned_headings_do_not_lower_floor_to_body():
    prof = learn_profile(heading_book(11.0, (18.0,)))
    assert prof.heading_floor > 11.0 * 1.09


# ---------------------------------------------------------------------------
# pitch break
# ---------------------------------------------------------------------------


def sectioned_book(body: float, para_gap: float, passage_gap: float, head_gap: float, table_gap: float):
    """Paragraph pairs inside passages, with headings and tables whose big gaps
    would dominate the median if they leaked into the measurement."""
    b = BookBuilder()
    w = Words()
    for p in range(10):
        # heading, P, P, table, P, heading, P, P(passage break)
        b.gap(head_gap - 4.0)
        b.heading(w.title())
        para(b, w, 3, body, head_gap)  # after a heading
        para(b, w, 3, body, para_gap)  # body-to-body: measured
        b.gap(table_gap - 4.0)
        b.table([["x", "y"], ["z", "q"]])
        para(b, w, 3, body, table_gap)  # after a table
        para(b, w, 1, body, para_gap)  # body-to-body: measured
        para(b, w, 3, body, passage_gap)  # body-to-body: a passage break
        b.page_turn()
    return b.build()


@pytest.mark.parametrize(
    "body,para_gap,passage_gap",
    [(11.0, 4.0, 20.0), (10.0, 8.0, 32.0), (13.0, 3.0, 16.0)],
)
def test_pitch_break_clears_paragraph_gap_and_ignores_heading_and_table_gaps(body, para_gap, passage_gap):
    book = sectioned_book(body, para_gap, passage_gap, head_gap=30.0, table_gap=44.0)
    prof = learn_profile(book)
    assert para_gap < prof.pitch_break <= passage_gap
    # If heading and table gaps had leaked, the typical gap would be ~30+.
    assert learn_report(book)["pitch_break"]["typical_gap"] == pytest.approx(para_gap, abs=0.01)


def test_pitch_break_ignores_column_and_page_turns():
    b = BookBuilder()
    w = Words()
    for p in range(8):
        for _ in range(4):
            para(b, w, 3, 11.0, 4.0)
        b.column_turn()  # second column starts back at the top
        for _ in range(4):
            para(b, w, 3, 11.0, 4.0)
        b.page_turn()
    book = b.build()
    report = learn_report(book)
    # Only within-column gaps are sampled: 3 per column, 2 columns, 8 pages.
    assert report["pitch_break"]["samples"] == 3 * 2 * 8
    assert report["pitch_break"]["typical_gap"] == pytest.approx(4.0, abs=0.01)


def test_pitch_break_falls_back_when_no_gaps_to_measure():
    b = BookBuilder()
    b.add("Lone invented line.", height=11.0)
    book = b.build()
    prof = learn_profile(book)
    assert prof.pitch_break == pytest.approx(2.0 * prof.body_line_height, abs=0.02)
    assert any(n.startswith("pitch_break") for n in learn_report(book)["notes"])


# ---------------------------------------------------------------------------
# furniture
# ---------------------------------------------------------------------------


def furniture_book(pages: int = 20, marked: bool = False):
    """Recto/verso feet that differ and carry changing page numbers, a verso
    running head, a one-off margin line, repeated mid-page text, and body."""
    b = BookBuilder()
    w = Words()
    ids: dict[str, list[str]] = {"foot": [], "head": [], "oneoff": [], "mid": [], "body": [], "marked": []}
    for p in range(1, pages + 1):
        if p > 1:
            b.page_turn()
        ids["head"] += [header_line(b, "Zorbic Annals").id] if p % 2 == 0 else []
        for lines in (3, 4, 2):
            ids["body"].append(para(b, w, lines, 11.0, 5.0).id)
        # repeated mid-page stat label, same place on every page
        ids["mid"].append(fixed(b, "Vitality Pool", COLUMNS[0][0], 400.0).id)
        if p % 2:
            ids["foot"].append(footer_line(b, f"Odd Foot {p}").id)
        else:
            ids["foot"].append(footer_line(b, f"{p} Even Foot Text", x0=60.0).id)
        if p == 5:
            ids["oneoff"].append(fixed(b, "Stray margin remark", 200.0, 745.0).id)
        if marked and p % 3 == 0:
            ids["marked"].append(footer_line(b, "Docling Flagged Foot", x0=400.0, label="page_footer", furniture=True).id)
    return b.build(), ids


def test_furniture_learned_across_changing_page_numbers_and_recto_verso():
    book, ids = furniture_book()
    prof = learn_profile(book)
    got = set(prof.furniture_ids)
    assert set(ids["foot"]) <= got
    assert set(ids["head"]) <= got


def test_furniture_not_caught_for_one_offs_mid_page_repeats_or_body():
    book, ids = furniture_book()
    got = set(learn_profile(book).furniture_ids)
    assert not got & set(ids["oneoff"])
    assert not got & set(ids["mid"])
    assert not got & set(ids["body"])


def test_furniture_learned_from_sample_marks_every_page():
    # 60 pages: the sample covers 24 per parity, but every foot is marked.
    book, ids = furniture_book(pages=60)
    got = set(learn_profile(book).furniture_ids)
    assert set(ids["foot"]) <= got
    report = learn_report(book)
    assert report["furniture_ids"]["parity"]["odd"]["sampled"] == 24
    assert report["furniture_ids"]["parity"]["even"]["sampled"] == 24


def test_furniture_ids_exclude_docling_marked_blocks():
    book, ids = furniture_book(marked=True)
    prof = learn_profile(book)
    assert ids["marked"]
    assert not set(prof.furniture_ids) & set(ids["marked"])
    assert len(prof.furniture_ids) == len(set(prof.furniture_ids))


def test_docling_marked_feet_vouch_for_unmarked_siblings_on_other_pages():
    # Docling marked the foot on most pages and missed it on two.
    b = BookBuilder()
    w = Words()
    missed = []
    for p in range(1, 13):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        if p in (5, 9):
            missed.append(footer_line(b, f"Annals of Vek {p}", x0=100.0).id)
        else:
            footer_line(b, f"Annals of Vek {p}", x0=100.0, label="page_footer", furniture=True)
    prof = learn_profile(b.build())
    assert set(prof.furniture_ids) == set(missed)


def test_furniture_sorted_in_reading_order():
    book, _ = furniture_book()
    order = {blk.id: blk.order for blk in book.blocks}
    ids = learn_profile(book).furniture_ids
    assert list(ids) == sorted(ids, key=lambda i: order[i])


def test_nothing_repeats_marks_nothing_and_says_so():
    b = BookBuilder()
    w = Words()
    for p in range(1, 13):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        footer_line(b, f"{w.title(3)}")  # a different foot every page
    book = b.build()
    prof = learn_profile(book)
    assert prof.furniture_ids == ()
    assert any(n.startswith("furniture_ids") for n in learn_report(book)["notes"])


def test_line_on_only_two_pages_is_not_furniture():
    b = BookBuilder()
    w = Words()
    for p in range(1, 11):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        if p in (3, 7):
            footer_line(b, "Twice Only Line")
    assert learn_profile(b.build()).furniture_ids == ()


def test_a_line_at_one_position_on_every_page_is_learned_across_parities():
    # Two odd pages and two even ones: neither parity alone reaches three
    # pages, but the line sits at the same place on all four.
    b = BookBuilder()
    w = Words()
    marks = []
    for p in range(4):
        para(b, w, 3, 11.0, 5.0)
        marks.append(fixed(b, f"Copy of Zorvek Plim, receipt {p + 41}", 5.0, PAGE_H - 9.0, width=93.0, height=5.5).id)
        if p < 3:
            b.page_turn()
    book = b.build()
    assert set(marks) <= set(learn_profile(book).furniture_ids)
    assert learn_report(book)["furniture_ids"]["parity"]["both"]["blocks_marked"] == 4


def test_mirrored_positions_per_parity():
    # Verso sets the foot at the left, recto at the right: same text, two places.
    b = BookBuilder()
    w = Words()
    feet = []
    for p in range(1, 15):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        feet.append(footer_line(b, f"Codex {p}", x0=60.0 if p % 2 == 0 else 460.0).id)
    got = set(learn_profile(b.build()).furniture_ids)
    assert set(feet) <= got


def test_margin_tab_repeating_in_side_band_is_learned():
    b = BookBuilder()
    w = Words()
    tabs = []
    for p in range(1, 11):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        tabs.append(b.add("Chapter Tab", "text", bbox=BBox(x0=PAGE_W - 30.0, top=300.0, x1=PAGE_W - 10.0, bottom=360.0)).id)
    assert set(tabs) <= set(learn_profile(b.build()).furniture_ids)


def ornament(b: BookBuilder, x0: float, top: float = PAGE_H - 48.0, size: float = 32.0):
    return b.add("", "picture", bbox=BBox(x0=x0, top=top, x1=x0 + size, bottom=top + size))


def test_an_ornament_repeating_in_the_margin_is_furniture_with_the_folio_inside_it():
    # A folio device at the outer foot of every page, the number set inside
    # it on some pages: three pages are enough once even pages are reflected.
    b = BookBuilder()
    w = Words()
    devices, numbers, art = [], [], []
    for p in range(1, 4):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        x0 = 18.0 if p % 2 == 0 else PAGE_W - 50.0
        device = ornament(b, x0)
        devices.append(device.id)
        if p % 2 == 0:
            numbers.append(b.add(str(27 + p), "text", parent_id=device.id,
                                 bbox=BBox(x0=x0 + 11.0, top=PAGE_H - 36.0, x1=x0 + 21.0, bottom=PAGE_H - 29.0)).id)
        art.append(b.add("", "picture", bbox=BBox(x0=300.0, top=300.0, x1=540.0, bottom=560.0)).id)
    book = b.build()
    got = set(learn_profile(book).furniture_ids)
    assert set(devices) <= got and set(numbers) <= got
    assert not got & set(art)  # the same picture box on every page, but not in a margin
    report = learn_report(book)["furniture_ids"]
    assert (report["pictures_marked"], report["lettering_marked"]) == (3, 1)
    cal = Calibration(book, learn_profile(book))
    assert all(cal.kind(cal.by_id[i]) == "furniture" for i in (*devices, *numbers))
    assert all(cal.kind(cal.by_id[i]) == "picture" for i in art)


def test_a_margin_picture_must_repeat_at_one_size_and_lie_wholly_in_the_margin():
    b = BookBuilder()
    w = Words()
    stray = []
    for p in range(1, 7):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        if p in (2, 5):
            stray.append(ornament(b, 18.0).id)  # two pages only
        stray.append(ornament(b, 300.0, size=20.0 + 9.0 * p).id)  # in the margin, a different size each time
        stray.append(b.add("", "picture", bbox=BBox(x0=60.0, top=PAGE_H - 140.0, x1=260.0, bottom=PAGE_H - 20.0)).id)  # reaches out of the band
    book = b.build()
    assert not set(learn_profile(book).furniture_ids) & set(stray)
    # The two that lie in the margin and did not repeat are reported, not dropped in silence.
    left = learn_report(book)["furniture_ids"]["margin_pictures_left"]
    assert left["count"] == 8 and left["pages"] == [1, 2, 3, 4, 5, 6]


def test_a_mirrored_foot_is_learned_on_a_pilot_of_three_pages():
    b = BookBuilder()
    w = Words()
    feet = []
    for p in range(1, 4):
        if p > 1:
            b.page_turn()
        para(b, w, 3, 11.0, 5.0)
        feet.append(footer_line(b, f"Codex {p}", x0=60.0 if p % 2 == 0 else PAGE_W - 150.0).id)
    book = b.build()
    assert set(feet) <= set(learn_profile(book).furniture_ids)
    assert learn_report(book)["furniture_ids"]["parity"]["mirrored"]["blocks_marked"] == 3


# ---------------------------------------------------------------------------
# aside
# ---------------------------------------------------------------------------


def test_aside_is_none_for_a_single_body_size():
    assert learn_profile(prose_book(11.0, 5.0, (1, 3, 4, 2))).aside_line_height is None


def test_aside_found_when_a_second_line_height_is_common():
    b = BookBuilder()
    w = Words()
    for p in range(10):
        for lines in (3, 4, 1, 2):
            para(b, w, lines, 11.0, 5.0)
        for lines in (1, 2):
            para(b, w, lines, 8.0, 5.0)  # sidebar set smaller
        b.page_turn()
    prof = learn_profile(b.build())
    assert prof.body_line_height == pytest.approx(11.0, abs=0.01)
    assert prof.aside_line_height == pytest.approx(8.0, abs=0.01)


# ---------------------------------------------------------------------------
# the learned profile, read by Calibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("body,gap,heading_h", [(11.0, 4.0, 18.0), (13.0, 6.0, 22.0), (9.0, 3.0, 14.0)])
def test_calibration_classifies_each_design(body, gap, heading_h):
    b = BookBuilder()
    w = Words()
    heads, display, bodies, feet = [], [], [], []
    for p in range(1, 13):
        if p > 1:
            b.page_turn()
        heads.append(b.add(w.title(), "section_header", height=heading_h, heading_level=1).id)
        display.append(b.add(w.title(), "text", height=heading_h).id)  # Docling called it text
        for lines in (1, 3, 4, 2):
            bodies.append(para(b, w, lines, body, gap).id)
        feet.append(footer_line(b, f"Wyrm Codex {p}").id)
    book = b.build()
    prof = learn_profile(book)
    cal = Calibration(book, prof)
    by_id = cal.by_id
    assert all(cal.kind(by_id[i]) == "heading" for i in heads)
    assert all(cal.kind(by_id[i]) == "heading" for i in display)
    assert all(cal.kind(by_id[i]) == "body" for i in bodies)
    assert all(cal.kind(by_id[i]) == "furniture" for i in feet)
    # a paragraph gap is not a break; a wider one is
    first, second = (by_id[i] for i in bodies[1:3])
    assert not cal.is_pitch_break(first, second)
    assert prof.pitch_break > gap


def test_calibration_flags_wide_gap_as_break_with_learned_pitch():
    book = sectioned_book(11.0, 4.0, 20.0, head_gap=30.0, table_gap=44.0)
    prof = learn_profile(book)
    cal = Calibration(book, prof)
    paras = [b for b in book.blocks if b.label == "text"]
    breaks = sum(cal.is_pitch_break(a, c) for a, c in zip(paras, paras[1:]) if a.page == c.page)
    assert breaks > 0
    assert prof.overrides == ()
    assert prof.folio_offset == 0


# ---------------------------------------------------------------------------
# determinism and report hygiene
# ---------------------------------------------------------------------------


def test_deterministic_profile_and_report():
    book, _ = furniture_book(marked=True)
    p1, p2 = learn_profile(book), learn_profile(book)
    assert p1 == p2
    assert p1.model_dump_json() == p2.model_dump_json()
    assert learn_report(book) == learn_report(book)


def test_report_is_json_and_carries_no_long_block_text():
    book, _ = furniture_book()
    report = learn_report(book)
    dumped = json.dumps(report, sort_keys=True)
    for blk in book.blocks:
        if len(blk.text) > 40:
            assert blk.text[:41] not in dumped
    for ex in report["furniture_ids"]["parity"]["odd"]["examples"]:
        assert len(ex["snippet"]) <= 40


def test_profile_matches_book_and_leaves_human_fields_empty():
    book = prose_book(11.0, 5.0, (1, 3, 4))
    prof = learn_profile(book)
    assert prof.book == book.book
    assert prof.fingerprint == book.fingerprint
    assert prof.overrides == ()
    assert prof.folio_offset == 0
    Calibration(book, prof)  # coherent: no CoherenceError


def test_the_report_never_shows_a_purchasers_line_it_learned_as_furniture():
    from ttrpg_extract import gates

    b = BookBuilder()
    w = Words()
    stamps = []
    for p in range(1, 21):
        if p > 1:
            b.page_turn()
        for lines in (3, 4, 2):
            para(b, w, lines, 11.0, 5.0)
        stamps.append(footer_line(b, "Sold to Marro Quorl (Order #17)").id)
    book = b.build()
    assert set(stamps) <= set(learn_profile(book).furniture_ids)
    dumped = json.dumps(learn_report(book), sort_keys=True)
    assert gates.NOT_SHOWN in dumped and len(gates.NOT_SHOWN) <= 40
    assert "Marro" not in dumped and "Order #" not in dumped
