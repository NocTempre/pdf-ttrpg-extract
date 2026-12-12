import html
import io
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
from synth import PAGE_H, PAGE_W, BookBuilder, profile_for

from ttrpg_extract import audit, paths, textnorm
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import Attachment, BBox, BlockOverride, Entry, Fingerprint, Instance

# Invented words only. The watermark is longer than a snippet on purpose, so a
# test can tell "listed once, cut to 40" from "printed whole".
WATERMARK = "Licensed to Quillon Marrowby, order 48213"
RUNNING_HEAD = "Grimoire of Velmire"
SKIPPED = "Errata slip bound in by the Velmire printers."
PROSE = "Vaulting lets a roller hop over a low gribble wall and then"
LONG = "Brannock tossel quandry murth feldane obrik sallow perrin dusk ombra kestle varn hollin tarrow wend."
DOT_LEADERS = "Key Tossel���\x8dVARN"


def entry(blocks, term, kind="mechanic", *, attachments=(), book="synth") -> Entry:
    return Entry(
        entry_id=f"{book}:{blocks[0].id}",
        book=book,
        term=term,
        kind=kind,
        block_ids=tuple(b.id for b in blocks),
        attachments=tuple(Attachment(block_id=a.id, role="note") for a in attachments),
        pages=tuple(sorted({b.page for b in blocks})),
        quote=term,
        stop="end_of_claim",
    )


def instance(block, term="vaulting", n=0, book="synth") -> Instance:
    return Instance(instance_id=f"{book}:{block.id}:{n}", book=book, term=term, block_id=block.id, page=block.page, quote=term)


def sample():
    """Two pages. Page 1 is tagged and holds one block of every state; page 2
    is not tagged."""
    b = BookBuilder()
    s = SimpleNamespace()
    s.heading = b.heading("Tumbling")
    s.body = b.text(PROSE)
    s.note = b.text("Note that a gribble wall taller than a roller cannot be hopped at all and")
    s.table = b.table([["Feldane", "Obrik"], ["sallow", "3"], ["perrin", "5"]])
    s.stat = b.text("Murth ladder climber, pace 4, heft 2, and a tarrow hook carried on the belt and")
    s.sidebar = b.text("Kestle warding is an older word for the same hop and is still heard and")
    s.cited = b.text("A roller who is vaulting may not also carry a full dunnel of yarrow and")
    s.loose = b.text(LONG)
    s.flagged = b.text(DOT_LEADERS + " and the ombra reckoning of a frosk pell corvane is then")
    s.skipped = b.text(SKIPPED)
    b.column_turn()
    s.picture = b.add("", "picture", height=120.0)
    s.lettering = b.add(
        "Velmire Gate",
        bbox=BBox(x0=330.0, top=60.0, x1=400.0, bottom=71.0),
        parent_id=s.picture.id,
    )
    s.footer1 = b.footer(WATERMARK)
    s.head1 = b.add(RUNNING_HEAD, "page_header", furniture=True, bbox=BBox(x0=54.0, top=20.0, x1=160.0, bottom=30.0))
    b.page_turn()
    s.later = b.text("Hollin tarrow is reckoned by the wend and never by the ilmar and")
    s.later_table = b.table([["Varn", "Dusk"], ["ombra", "8"]])
    s.footer2 = b.footer(WATERMARK)
    book = b.build()
    profile = profile_for(book, overrides=(BlockOverride(block_id=s.skipped.id, action="skip", reason="errata slip"),))
    cal = Calibration(book, profile)
    entries = (
        entry([s.body], "Tumbling", attachments=[s.note]),
        entry([s.table], "Feldane table", "table"),
        entry([s.stat], "Murth climber", "stat_block"),
        entry([s.sidebar], "Kestle warding", "sidebar"),
        entry([s.later_table], "Varn table", "table"),
    )
    instances = (instance(s.cited), instance(s.body, n=1))
    return cal, SimpleNamespace(entries=entries, instances=instances), s


# -- geometry ---------------------------------------------------------------------------------


def test_top_origin_mirrors_a_bottom_origin_box_through_the_page_height():
    # pypdfium2 order is left, bottom, right, top, measured up from the foot.
    assert audit.top_origin((54.0, 700.0, 294.0, 712.0), 792.0) == (54.0, 80.0, 294.0, 92.0)
    # A box given upside down still comes out with top above bottom.
    assert audit.top_origin((54.0, 712.0, 294.0, 700.0), 792.0) == (54.0, 80.0, 294.0, 92.0)


def test_covered_fraction_is_of_the_exact_union():
    box = (0.0, 0.0, 10.0, 10.0)
    assert audit.covered_fraction(box, []) == 0.0
    assert audit.covered_fraction(box, [(0.0, 0.0, 5.0, 10.0)]) == pytest.approx(0.5)
    # Two covers that overlap each other are not counted twice.
    assert audit.covered_fraction(box, [(0.0, 0.0, 6.0, 10.0), (4.0, 0.0, 8.0, 10.0)]) == pytest.approx(0.8)
    # Two covers that each hold under half, and together hold more.
    halves = [(0.0, 0.0, 4.0, 10.0), (6.0, 0.0, 10.0, 10.0)]
    assert audit.covered_fraction(box, halves) == pytest.approx(0.8)
    assert audit.is_covered(box, halves) and not audit.is_covered(box, halves[:1])
    assert audit.covered_fraction(box, [(20.0, 20.0, 30.0, 30.0)]) == 0.0
    assert audit.covered_fraction(box, [(-5.0, -5.0, 50.0, 50.0)]) == pytest.approx(1.0)


def test_a_box_without_area_is_covered_by_its_centre():
    dot = (5.0, 5.0, 5.0, 5.0)
    assert audit.covered_fraction(dot, [(0.0, 0.0, 10.0, 10.0)]) == 1.0
    assert audit.covered_fraction(dot, [(6.0, 6.0, 10.0, 10.0)]) == 0.0


def _line(x0, top, words, width=30.0, space=3.0, height=8.0):
    return [((x0 + i * (width + space), top, x0 + i * (width + space) + width, top + height), w) for i, w in enumerate(words)]


def test_uncovered_words_merge_into_one_box_per_paragraph():
    left = _line(54.0, 100.0, ["brannock", "tossel", "murth"]) + _line(54.0, 111.0, ["feldane", "obrik"])
    right = _line(318.0, 100.0, ["sallow", "perrin"])  # same height on the page, across the gutter
    far = _line(54.0, 400.0, ["ombra"])
    runs = audit.merge_words(left + right + far)
    assert [(r.words, r.lines) for r in runs] == [(5, 2), (2, 1), (1, 1)]
    assert runs[0].box == (54.0, 100.0, 54.0 + 3 * 30.0 + 2 * 3.0, 119.0)
    assert runs[0].text == "brannock tossel murth feldane obrik"
    assert runs[1].text == "sallow perrin" and runs[2].text == "ombra"


def test_uncovered_words_ignores_whitespace_and_keeps_half_covered_words():
    cover = [(0.0, 0.0, 100.0, 20.0)]
    words = [
        ((10.0, 5.0, 40.0, 13.0), "inside"),
        ((90.0, 5.0, 110.0, 13.0), "halfway"),  # exactly half inside: covered
        ((95.0, 5.0, 125.0, 13.0), "mostlyout"),
        ((200.0, 5.0, 230.0, 13.0), "   "),
    ]
    assert [w[1] for w in audit.uncovered_words(words, cover)] == ["mostlyout"]


def test_image_tiles_in_a_row_are_one_box_and_a_box_inside_another_is_not_merged():
    band = [(0.0, 20.0, 54.0, 46.0), (52.0, 20.0, 106.0, 46.0), (104.0, 20.0, 158.0, 46.0)]
    background = (0.0, 0.0, 612.0, 792.0)
    inside = (0.0, 300.0, 612.0, 330.0)  # same width as the background, wholly within it
    merged = audit.merge_tiles([band[2], background, band[0], inside, band[1]])
    assert sorted(merged) == sorted([(background, 1), ((0.0, 20.0, 158.0, 46.0), 3), (inside, 1)])


def test_an_image_is_placed_through_every_enclosing_form():
    own = (80.0, 0.0, 0.0, 40.0, 20.0, 50.0)  # 80 x 40 pt at (20, 50) in the form's space
    form = (2.0, 0.0, 0.0, 2.0, 100.0, 292.0)  # the form is drawn at twice the size, moved
    bounds, width, height = audit.place_image([own, form])
    assert bounds == pytest.approx((140.0, 392.0, 300.0, 472.0))
    assert (width, height) == pytest.approx((160.0, 80.0))
    assert audit.top_origin(bounds, 792.0) == pytest.approx((140.0, 320.0, 300.0, 400.0))
    # Alone, the image's own matrix says where it is inside the form: the wrong place.
    assert audit.place_image([own])[0] == pytest.approx((20.0, 50.0, 100.0, 90.0))


def test_a_rotated_image_keeps_its_axis_lengths_for_resolution():
    # A quarter turn: the 74 px side runs 26.46 pt up the page, the 150 px side 53.9 pt across.
    bounds, width, height = audit.place_image([(0.0, -26.46, 53.9, 0.0, 412.29, 769.84)])
    assert (width, height) == pytest.approx((26.46, 53.9))
    assert (bounds[2] - bounds[0], bounds[3] - bounds[1]) == pytest.approx((53.9, 26.46))
    assert audit.dpi(74, width) == pytest.approx(201.4, abs=0.1)
    assert audit.dpi(150, height) == pytest.approx(200.4, abs=0.1)
    assert audit.dpi(150, 0.0) is None


# -- block metadata and states ---------------------------------------------------------------


def test_undecodable_counts_replacement_control_and_private_use_only():
    assert audit.undecodable("plain words\twith a tab\nand a newline") == 0
    assert audit.undecodable("��") == 2
    assert audit.undecodable("a\x00b\x02c\x7fd\x8de\x9f") == 5
    assert audit.undecodable("a\rb\x1fc") == 0  # whitespace controls are whitespace, as in textnorm
    assert audit.undecodable("  \U000f0000 \U0010fffd") == 4
    assert audit.undecodable(DOT_LEADERS) == 4
    assert audit.undecodable("café — •  ") == 0


def test_every_block_gets_the_first_state_that_fits():
    cal, result, s = sample()
    states = audit.block_states(cal, result.entries, result.instances, {1})
    assert set(states) == {b.id for b in cal.book.blocks}
    assert states[s.footer1.id] == states[s.head1.id] == states[s.skipped.id] == audit.MASKED
    assert states[s.picture.id] == states[s.lettering.id] == audit.PICTURE
    assert states[s.body.id] == "entry:mechanic"
    assert states[s.table.id] == "entry:table"
    assert states[s.stat.id] == "entry:stat_block"
    assert states[s.sidebar.id] == "entry:sidebar"
    assert states[s.note.id] == audit.ATTACHMENT
    assert states[s.cited.id] == audit.INSTANCE_ONLY
    assert states[s.heading.id] == audit.HEADING
    assert states[s.loose.id] == states[s.flagged.id] == audit.UNCLAIMED
    # Page 2 was never sent to a model: not tagged, whether or not an entry holds the block.
    assert states[s.later.id] == states[s.later_table.id] == audit.UNTAGGED
    assert states[s.footer2.id] == audit.MASKED
    assert set(states.values()) == set(audit.STATES)


def test_unclaimed_is_exactly_what_the_residue_gate_finds():
    from ttrpg_extract import gates
    from ttrpg_extract.models import VerifiedPage

    cal, result, s = sample()
    states = audit.block_states(cal, result.entries, result.instances, {1})
    residue = gates.gate_residue(
        cal, [VerifiedPage(request_id="synth-p0001", book="synth", page=1)], result.entries, result.instances
    )
    found = {m for f in residue.findings for m in (f.members or (f.block_id,))}
    assert found == {i for i, state in states.items() if state == audit.UNCLAIMED}


def test_a_picture_is_matched_by_images_inside_it_never_by_one_that_contains_it():
    page_box = (0.0, 0.0, PAGE_W, PAGE_H)
    art = audit._Image(box=(100.0, 100.0, 300.0, 400.0), px=(500, 750), size_pt=(200.0, 300.0), digest="a")
    background = audit._Image(box=(-9.0, -9.0, 620.0, 800.0), px=(1692, 1297), size_pt=(629.0, 809.0), digest="b")
    assert audit._picture_note([(99.0, 99.0, 301.0, 401.0)], [background, art], page_box, "") == "500x750 px, 180x180 dpi"
    ornament = [(20.0, 740.0, 50.0, 770.0)]  # drawn in vectors: no image object of its own
    assert audit._picture_note(ornament, [background, art], page_box, "").startswith("unknown")
    assert audit._picture_note(ornament, None, page_box, "no PDF") == "not checked (no PDF)"


# -- the package, without a PDF ----------------------------------------------------------------


def test_an_audit_directory_inside_the_repository_is_refused_before_anything_is_made(tmp_path):
    cal, result, _ = sample()
    repo = tmp_path / "repo"
    repo.mkdir()
    inside = repo / "audit" / "synth"
    with pytest.raises(paths.DataDirError):
        audit.write_audit(cal, result, {1}, inside, repo_root=repo)
    assert not (repo / "audit").exists()
    with pytest.raises(paths.DataDirError):
        audit.write_audit(cal, result, {1}, paths.REPO_ROOT / "audit-out")
    assert not (paths.REPO_ROOT / "audit-out").exists()


def test_without_a_pdf_the_package_says_gaps_were_not_checked(tmp_path):
    cal, result, s = sample()
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit", prompt_version="tag-test")

    assert sorted(p.name for p in (tmp_path / "audit").iterdir()) == ["index.html", "page-0001.html", "page-0002.html"]
    assert not report.pdf_given and not report.gaps_checked and report.pages_gap_checked == 0
    assert report.pages_rendered == 2 and report.tagged_pages == (1,)
    assert all(not p.gaps_checked and p.unchecked_reason == "no PDF was given" for p in report.pages)
    assert report.text_gaps == () and report.image_gaps == ()
    assert "NOT checked" in report.gap_status

    index = (tmp_path / "audit" / "index.html").read_text(encoding="utf-8")
    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    page2 = (tmp_path / "audit" / "page-0002.html").read_text(encoding="utf-8")
    for text in (index, page1, page2):
        assert "NOT checked" in text
        assert "http://" not in text.replace("http://www.w3.org/2000/svg", "") and "https://" not in text
        assert "<script" not in text and "<link" not in text
    assert "<image " not in page1 and 'class="blank"' in page1
    assert "tag-test" in index and cal.book.extraction_id in index
    assert "NOT sent to a model" in page2 and "NOT sent to a model" not in page1


def test_counts_by_state_per_page_and_in_total(tmp_path):
    cal, result, s = sample()
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit")
    first, second = report.pages
    assert first.states == {
        audit.MASKED: 3,
        audit.PICTURE: 2,
        "entry:mechanic": 1,
        "entry:table": 1,
        "entry:stat_block": 1,
        "entry:sidebar": 1,
        audit.ATTACHMENT: 1,
        audit.INSTANCE_ONLY: 1,
        audit.HEADING: 1,
        audit.UNCLAIMED: 2,
    }
    assert second.states == {audit.UNTAGGED: 2, audit.MASKED: 1}
    assert first.blocks == 14 and second.blocks == 3 and report.blocks == 17
    assert report.states[audit.MASKED] == 4 and report.states[audit.UNTAGGED] == 2
    assert first.flagged == (s.flagged.id,) and report.flagged == (s.flagged.id,)
    assert first.needs_look == ("2 unclaimed",) and second.needs_look == ()
    assert audit.summary(report)["needs_look"] == [1]


def test_masked_text_is_in_no_page_file_and_once_in_the_index(tmp_path):
    cal, result, s = sample()
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit")
    index = (tmp_path / "audit" / "index.html").read_text(encoding="utf-8")
    pages = [(tmp_path / "audit" / f"page-000{n}.html").read_text(encoding="utf-8") for n in (1, 2)]

    for hidden in (WATERMARK, "Quillon", "48213", RUNNING_HEAD, SKIPPED, "Errata"):
        assert all(hidden not in page for page in pages), hidden
    assert all("(masked)" in page for page in pages)
    # The watermark is on two pages and is one class, listed once and cut to a snippet.
    assert WATERMARK not in index
    assert index.count(textnorm.snippet(WATERMARK)) == 1
    assert index.count(RUNNING_HEAD) == 1 and index.count(textnorm.snippet(SKIPPED)) == 1
    assert report.furniture_classes == 3
    # Nothing of it reaches the console.
    printed = audit.render_report(report) + repr(audit.summary(report)) + repr(report)
    for hidden in ("Quillon", "48213", "Licensed", RUNNING_HEAD, "Errata"):
        assert hidden not in printed, hidden


def test_block_rows_carry_metadata_and_snippets_of_at_most_forty_characters(tmp_path):
    cal, result, s = sample()
    audit.write_audit(cal, result, {1}, tmp_path / "audit")
    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")

    assert LONG not in page1 and textnorm.snippet(LONG) in page1
    cells = {}
    for row in re.findall(r'<tr id="r\d+".*?</tr>', page1, flags=re.S):
        values = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
        cells[values[1]] = values
        assert len(values) == 15 and len(values[14]) <= 40
    # id, label, kind, state, entry, box, chars, words, lines, shape, image, undecodable, tags, snippet
    body = cells[s.body.id]
    assert body[2:5] == ["text", "body", "entry: mechanic"] and body[5] == f"synth:{s.body.id}"
    assert body[6] == "54.0, 76.0, 240.0, 22.0"
    assert body[7:10] == [str(len(PROSE)), str(len(PROSE.split())), "2"]
    assert cells[s.heading.id][9] == "", "a display heading has no body-line estimate"
    assert cells[s.table.id][10] == "3x2 = 6 cells" and cells[s.table.id][7] == ""
    assert cells[s.picture.id][10] == "240x120 pt" and cells[s.picture.id][11] == "not checked (no PDF)"
    assert cells[s.cited.id][4] == "INSTANCE ONLY" and cells[s.cited.id][5] == "1 instance(s)"
    assert cells[s.loose.id][4] == "UNCLAIMED"
    assert cells[s.flagged.id][12] == "! 4" and cells[s.body.id][12] == "0"
    assert cells[s.footer1.id][4] == "MASKED" and cells[s.footer1.id][14] == "(masked)"
    # Tags: what the build decided, per block. A masked block has none.
    tags = {block_id: html.unescape(values[13]) for block_id, values in cells.items()}
    assert 'mechanic "Tumbling": opens here; ends by end_of_claim' in tags[s.body.id] and "uses: vaulting" in tags[s.body.id]
    # The note says "cannot": a limit, read from its text with no PDF.
    assert tags[s.note.id].startswith('note of "Tumbling"') and tags[s.note.id].endswith("rule parts: 1 limit")
    assert tags[s.table.id] == 'table "Feldane table": opens here; ends by end_of_claim'
    assert cells[s.heading.id][13] == "layout cue: heading" and cells[s.cited.id][13].startswith("uses: vaulting")
    assert cells[s.footer1.id][13] == "" and cells[s.loose.id][13] == ""
    # The same tags are the hover text of the block's rectangle, and its label on the page.
    assert 'TAG mechanic "Tumbling": opens here' in html.unescape(page1) and ">mechanic: Tumbling</text>" in page1
    assert ">UNCLAIMED</text>" in page1 and ">1 use(s), no entry</text>" in page1
    assert cells[s.note.id][4] == "attachment" and cells[s.note.id][5] == f"synth:{s.body.id}"
    # Every state has a text label in the legend, so colour is never the only signal.
    for state in audit.STATES:
        assert audit.STATE_LABEL[state] in page1


def test_pages_limits_the_audit_and_a_page_outside_the_extraction_is_refused(tmp_path):
    cal, result, _ = sample()
    report = audit.write_audit(cal, result, {1}, tmp_path / "one", pages=[2])
    assert [p.page for p in report.pages] == [2] and report.blocks == 3
    assert sorted(p.name for p in (tmp_path / "one").iterdir()) == ["index.html", "page-0002.html"]
    with pytest.raises(audit.AuditError):
        audit.write_audit(cal, result, {1}, tmp_path / "none", pages=[7])
    assert not (tmp_path / "none").exists()


def test_the_index_puts_pages_that_need_a_look_first(tmp_path):
    cal, result, _ = sample()
    audit.write_audit(cal, result, {2}, tmp_path / "audit")  # now page 2 is the tagged one
    index = (tmp_path / "audit" / "index.html").read_text(encoding="utf-8")
    assert index.index('href="page-0002.html"') < index.index('href="page-0001.html"')
    assert "1 unclaimed" in index


def test_the_same_inputs_write_the_same_bytes(tmp_path):
    cal, result, _ = sample()
    audit.write_audit(cal, result, {1}, tmp_path / "a")
    audit.write_audit(cal, result, {1}, tmp_path / "b")
    for name in ("index.html", "page-0001.html", "page-0002.html"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
        assert b"\r" not in (tmp_path / "a" / name).read_bytes()


def test_the_module_imports_without_the_pdf_libraries():
    code = "import sys, ttrpg_extract.audit; sys.exit(any(m in sys.modules for m in ('pypdfium2', 'PIL', 'pymupdf')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_the_console_report_is_structural(tmp_path):
    cal, result, s = sample()
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit")
    text = audit.render_report(report)
    assert "gaps NOT checked" in text and f"flagged {s.flagged.id}" in text
    assert PROSE not in text and LONG not in text
    assert all(len(line) < 200 for line in text.splitlines())


# -- the package, against a real (synthetic) PDF ------------------------------------------------

TITLE = "Grimoire of Velmire"
COVERED = "Brannock velmire tossel quandry murth feldane obrik sallow perrin dusk ombra kestle varn hollin."
MISSED = "Wendle ilmarin froskel dunnelby yarrowick pellan corvanet tarrowin kestlow ombrane duskel perrith."
FOOTER_BOX = (20.0, 770.0, 300.0, 782.0)
ART = (330.0, 100.0, 490.0, 180.0)  # an 80 x 40 px image over 160 x 80 pt: 36 dpi
STRAY = (330.0, 300.0, 430.0, 350.0)  # an image no block covers
# -- titles, table grids, tags ---------------------------------------------------------------


def test_reading_lines_keeps_a_superscript_and_a_bullet_on_their_line():
    first = _line(54.0, 100.0, ["Tossel", "Quandry:", "murth"])
    raised = ((160.0, 98.0, 166.0, 102.5), "st")  # sits high, as a superscript does
    second = _line(54.0, 111.0, ["feldane", "obrik"])
    bullet = ((46.0, 113.0, 49.0, 116.0), "\u00bb")
    lines = audit.reading_lines([*second, raised, bullet, *first])
    assert [[w[1] for w in line] for line in lines] == [
        ["Tossel", "Quandry:", "murth", "st"],
        ["\u00bb", "feldane", "obrik"],
    ]


def test_locate_boxes_the_words_that_print_a_term_and_never_guesses():
    lines = audit.reading_lines(
        [((46.0, 102.0, 49.0, 105.0), "\u00bb"), *_line(54.0, 100.0, ["Tossel", "Quan-"]), *_line(54.0, 111.0, ["dry:", "murth", "feldane"])]
    )
    # A bullet has no letters, so the term still opens the block; a hyphen at a line end is not a letter either.
    assert audit.locate(lines, "TOSSEL QUANDRY", opening=True) == ((54.0, 100.0, 117.0, 108.0), (54.0, 111.0, 84.0, 119.0))
    assert audit.locate(lines, "murth", opening=True) == ()
    assert audit.locate(lines, "murth feldane", opening=False) == ((87.0, 111.0, 150.0, 119.0),)
    assert audit.locate(lines, "obrik", opening=False) == () and audit.locate(lines, "...", opening=False) == ()


def test_locate_spans_places_a_span_by_counting_letters_and_never_guesses():
    text = "Tossel quandry: a roller gets a +4 bonus on murth throws and a +4 bonus on murth hops."
    first = _line(54.0, 100.0, ["Tossel", "quan-", "dry:", "a", "roller", "gets", "a", "+4"])
    second = _line(54.0, 111.0, ["bonus", "on", "murth", "throws", "and", "a", "+4", "bonus"])
    third = _line(54.0, 122.0, ["on", "murth", "hops."])
    lines = [first, second, third]
    at = text.index("+4")
    again = text.index("+4", at + 1)
    spans = [(at, at + 2), (at, text.index(" and")), (again, again + 2), (0, 6)]
    value, effect, second_value, term = audit.locate_spans(lines, text, spans)
    # Each "+4" is its own word: the first on line one, the second on line two.
    assert value == (first[7][0],) and second_value == (second[6][0],)
    # The effect runs over the line break: one box per line.
    assert effect == (first[7][0], (54.0, 111.0, second[3][0][2], 119.0))
    assert term == (first[0][0],)

    # The tail of a block on its second page: the words are a stretch of the text, counted from where it begins.
    # The effect began on the page before: it is placed as far as it is printed here.
    tail = audit.locate_spans([second, third], text, spans)
    assert tail[0] == () and tail[2] == (second[6][0],) and tail[3] == ()
    assert tail[1] == ((54.0, 111.0, second[3][0][2], 119.0),)
    # Lined up, a long span that is not on this page is not placed at another printing of the same words.
    twice = "Murth throws are hard. " + text
    assert audit.locate_spans([second, third], twice, [(0, 12)]) == [()]
    # The same letters with a superscript read out of its line: the nearest printing within the drift is taken.
    ranked = "At 1st rank a +4 bonus on murth hops, at 6th rank a +4 bonus on murth throws."
    out_of_line = [_line(54.0, 96.0, ["st", "th"], width=8.0)] + [
        _line(54.0, 100.0, ["At", "1", "rank", "a", "+4", "bonus", "on", "murth", "hops,"]),
        _line(54.0, 111.0, ["at", "6", "rank", "a", "+4", "bonus", "on", "murth", "throws."]),
    ]
    one, two = ranked.index("+4"), ranked.rindex("+4")
    assert audit.locate_spans(out_of_line, ranked, [(one, one + 2), (two, two + 2)]) == [
        (out_of_line[1][4][0],),
        (out_of_line[2][4][0],),
    ]
    # Words that are not a stretch of the text line up with nothing. A long span printed once is still placed;
    # a short one, or one printed twice, is not.
    shuffled = [third, second]
    long = (text.index("murth throws"), text.index(" and"))
    assert audit.locate_spans(shuffled, text, [long, (again, again + 2), (text.index("bonus"), text.index("bonus") + 5)]) == [
        ((second[2][0][0], 111.0, second[3][0][2], 119.0),),
        (),
        (),
    ]
    assert audit.locate_spans([], text, spans) == [(), (), (), ()]


def test_a_block_in_two_columns_is_read_box_by_box_in_its_own_order():
    foot = _line(54.0, 700.0, ["Tossel", "quandry"])  # the foot of the left column: where the block begins
    head = _line(318.0, 100.0, ["murth", "feldane"])  # the head of the right column: where it goes on
    boxes = [(50.0, 696.0, 300.0, 712.0), (314.0, 96.0, 560.0, 112.0)]
    lines = audit._block_lines(head + foot, boxes)
    assert [[w[1] for w in line] for line in lines] == [["Tossel", "quandry"], ["murth", "feldane"]]
    # Read by height alone, the second half would come first and nothing would line up with the text.
    assert [w[1] for w in audit.reading_lines(head + foot)[0]] == ["murth", "feldane"]
    assert audit.locate_spans(lines, "Tossel quandry murth feldane", [(15, 20)]) == [(head[0][0],)]


def test_emphasis_runs_are_bold_neighbours_inside_text_that_is_not_bold():
    first = _line(54.0, 100.0, ["Murth", "Hook:", "a", "tarrow", "hook", "is", "carried"])
    second = _line(54.0, 111.0, ["by", "any", "vulnerable", "roller", "(see", "Dunnel", "Yoke)."])
    lines = [first, second]
    bold = [first[0][0], first[1][0], second[2][0], second[5][0], second[6][0]]
    label = (54.0, 100.0, 117.0, 108.0)  # the run-in label, already marked as the title
    assert audit.emphasis_runs(lines, bold, [label]) == (second[2][0], (219.0, 111.0, 282.0, 119.0))
    # Unmarked, the label is a bold run like any other.
    assert audit.emphasis_runs(lines, bold)[0] == label
    # A block set in bold throughout stresses nothing; neither does a bold dash.
    assert audit.emphasis_runs(lines, [w[0] for w in (*first, *second)]) == ()
    dash = ((300.0, 111.0, 305.0, 119.0), "\u2014")
    assert audit.emphasis_runs([first, [*second, dash]], [dash[0]]) == ()


def test_value_split_sits_left_of_the_leftmost_value_or_nowhere():
    rows = [
        [((46.0, 100.0, 49.0, 108.0), "\u00bb"), *_line(54.0, 100.0, ["Key", "Tossel:"]), ((150.0, 100.0, 170.0, 108.0), "VARN")],
        [((46.0, 111.0, 49.0, 119.0), "\u00bb"), *_line(54.0, 111.0, ["Pace:"]), ((140.0, 111.0, 170.0, 119.0), "4"), ((172.0, 111.0, 190.0, 119.0), "wend")],
    ]
    assert audit.value_split(rows, 2) == pytest.approx(140.0 - audit.SPLIT_PAD)
    assert audit.value_split(rows, 3) is None  # a row the text layer does not show
    assert audit.value_split([rows[0], _line(54.0, 111.0, ["Pace:"])], 2) is None  # a label with no value printed
    assert audit.value_split([], 0) is None


def test_a_list_of_labelled_values_is_tagged_and_drawn_without_its_marker_column(tmp_path):
    b = BookBuilder()
    b.heading("Vaulter")
    listed = b.table([[chr(0x8D), "Key Tossel: " + chr(0xFFFD) * 12 + "VARN"], [chr(0x8D), "Murth Pace: " + chr(0xFFFD) * 9 + "4"]])
    book = b.build()
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([listed], "Vaulter", "table"),), instances=())
    here = _box(listed)
    doc = {"tables": [_saved_table(listed.id, 1, here, _cells(here, rows=2), 2, 2)]}
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit", docling=doc)
    (page,) = report.pages
    # No PDF: the rows are drawn, the label | value line is not placed, and the page says so.
    assert (page.tables_drawn, page.value_lists, page.value_splits) == (1, 1, 0)
    text = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    drawn = text.split('<g class="l-grid">')[1].split("</g>")[0]
    assert drawn.count('<line class="gr gr-row" ') == 1 and '<line class="gr" ' not in drawn and "gr-head" not in drawn
    assert "labelled values: 2 row(s) of label | value, keyed by the entry&#x27;s term; markers dropped" in text
    assert "Lists of labelled values: 1; label | value line placed from the PDF text layer: 0." in text
    assert "lists of labelled values with the label | value line placed 0 of 1" in audit.render_report(report)


def _saved_table(ref, page, box, cells, rows, cols):
    """A table as a saved Docling document holds it: its own box measured up
    from the page foot, its cells down from the page top."""
    return {
        "self_ref": ref,
        "prov": [{"page_no": page, "bbox": {"l": box[0], "t": PAGE_H - box[1], "r": box[2], "b": PAGE_H - box[3], "coord_origin": "BOTTOMLEFT"}}],
        "data": {
            "num_rows": rows,
            "num_cols": cols,
            "table_cells": [
                {
                    "bbox": None if cell_box is None else {"l": cell_box[0], "t": cell_box[1], "r": cell_box[2], "b": cell_box[3], "coord_origin": "TOPLEFT"},
                    "start_row_offset_idx": r,
                    "end_row_offset_idx": r + 1,
                    "start_col_offset_idx": c,
                    "end_col_offset_idx": c + 1,
                    "column_header": r == 0,
                }
                for (r, c), cell_box in cells.items()
            ],
        },
    }


def _cells(box, rows=3, cols=2):
    """Cell boxes that leave a 10 pt gutter between columns and 3 pt between rows."""
    width, height = (box[2] - box[0] - 10.0 * (cols - 1)) / cols, (box[3] - box[1] - 3.0 * (rows - 1)) / rows
    return {
        (r, c): (box[0] + c * (width + 10.0), box[1] + r * (height + 3.0), box[0] + c * (width + 10.0) + width, box[1] + r * (height + 3.0) + height)
        for r in range(rows)
        for c in range(cols)
    }


def test_table_grids_puts_a_line_midway_between_cells_and_skips_what_it_cannot_read():
    box = (54.0, 200.0, 294.0, 239.0)
    cells = _cells(box)
    cells[(2, 1)] = None  # a cell the layout model gave no box
    doc = {"tables": [_saved_table("#/tables/0", 1, box, cells, 3, 2), {"self_ref": "#/tables/1", "prov": "broken"}]}
    grids = audit.table_grids(doc, {1: (PAGE_W, PAGE_H)})
    assert list(grids) == ["#/tables/0"]
    grid = grids["#/tables/0"][1]
    assert grid.box == pytest.approx(box) and grid.cells == 5
    assert grid.columns == pytest.approx((174.0,))  # the middle of the gutter
    assert grid.rows == pytest.approx((212.5, 226.5)) and grid.header_bottom == pytest.approx(212.5)
    assert len(grid.header_cells) == 2 and grid.header_cells[0] == pytest.approx(cells[(0, 0)])


def _box(block):
    b = block.bbox
    return (b.x0, b.top, b.x1, b.bottom)


def test_a_table_is_drawn_as_a_grid_only_from_saved_cells_that_lie_where_the_block_does(tmp_path):
    cal, result, s = sample()
    here, off = _box(s.table), tuple(v + 30.0 for v in _box(s.later_table))
    doc = {
        "tables": [
            _saved_table(s.table.id, 1, here, _cells(here), 3, 2),
            _saved_table(s.later_table.id, 2, off, _cells(off, rows=2), 2, 2),  # another extraction's table
        ]
    }
    report = audit.write_audit(cal, result, {1}, tmp_path / "with", docling=doc)
    first, second = report.pages
    assert (first.tables, first.tables_drawn, second.tables, second.tables_drawn) == (1, 1, 1, 0)
    page1 = (tmp_path / "with" / "page-0001.html").read_text(encoding="utf-8")
    page2 = (tmp_path / "with" / "page-0002.html").read_text(encoding="utf-8")
    assert "Table grids drawn: 1 of 1." in page1 and "Table grids drawn: 0 of 1." in page2
    drawn = page1.split('<g class="l-grid">')[1].split("</g>")[0]
    assert drawn.count('<line class="gr" ') == 1 and drawn.count('<line class="gr gr-row" ') == 2
    assert drawn.count('<line class="gr gr-head" ') == 1 and page2.split('<g class="l-grid">')[1].split("</g>")[0] == ""
    # The header cells are the table's title: two of them, with the heading's own box.
    assert page1.split('<g class="l-title">')[1].split("</g>")[0].count('class="t-title"') == 3
    assert "table grids drawn 1 of 2" in audit.render_report(report)
    assert all(WATERMARK not in page and "Quillon" not in page for page in (page1, page2))

    bare = audit.write_audit(cal, result, {1}, tmp_path / "without")
    page1 = (tmp_path / "without" / "page-0001.html").read_text(encoding="utf-8")
    assert not bare.docling_given and bare.pages[0].tables_drawn == 0
    assert "Table grids NOT drawn (1 table(s))" in page1 and "table grids NOT drawn (2 table(s))" in audit.render_report(bare)
    # Terms and uses are read from the PDF text layer: with no PDF they are counted, not drawn, and the page says so.
    assert bare.pages[0].titles_wanted == 3 and bare.pages[0].titles_found == 0 and bare.pages[0].uses_wanted == 2
    assert "NOT located: no PDF was given" in page1 and 'class="u-use"' not in page1.split("</svg>")[0]


def test_an_opening_the_layout_shows_that_no_entry_holds_is_drawn_apart_and_counted(tmp_path):
    b = BookBuilder()
    held_head = b.heading("Tumbling")
    held = b.text(PROSE)
    loose_head = b.heading("Kestle Warding")
    loose = b.text("An older word for the same hop that is still heard in the hollin and")
    labelled = b.text("Murth Hook: a tarrow hook carried on the belt of a ladder climber and")
    answered = b.text("Dunnel Yoke: a full dunnel of yarrow may be carried by one roller and")
    b.page_turn()
    unasked = b.heading("Ombra Reckoning")
    b.text("Frosk pell corvane is reckoned by the wend and never by the ilmar and")
    book = b.build()
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([held], "Tumbling"), entry([answered], "Dunnel Yoke")), instances=(instance(labelled),))
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit")
    first, second = report.pages
    # The heading over an entry is answered by it; a cited block is still an opening nobody holds;
    # a page no model was asked about has no missed openings.
    assert first.missed_openings == (loose_head.id, labelled.id) and second.missed_openings == ()
    assert "2 opening(s) with no entry" in first.needs_look and second.needs_look == ()
    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    titles = page1.split('<g class="l-title">')[1].split("</g>")[0]
    assert titles.count('class="t-missed"') == 1 and titles.count('class="t-title"') == 1  # the two headings
    assert "layout cue: heading, NO ENTRY HOLDS IT" in page1 and "layout cue: label, NO ENTRY HOLDS IT" in page1
    assert audit.MISSED_LABEL in page1 and "Openings the layout shows that no entry holds: 2." in page1
    printed = audit.render_report(report)
    assert f"p1 opening with no entry {loose_head.id}" in printed and unasked.id not in printed
    assert audit.summary(report)["missed_openings"] == 2 and "Kestle" not in printed


def test_every_layer_can_be_switched_off_and_none_swallows_the_hover(tmp_path):
    cal, result, s = sample()
    audit.write_audit(cal, result, {1}, tmp_path / "audit")
    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    for ident in ("hide", "l-fill", "l-title", "l-grid", "l-bold", "l-parts", "l-uses", "l-tags"):
        assert f'<input type="checkbox" id="{ident}"' in page1 and f"#{ident}:" in page1
    # The checkboxes are siblings of the page, which is what the CSS switches on.
    assert page1.index('id="l-tags"') < page1.index('<div class="wrap">')
    assert ".l-title,.l-grid,.l-tags,.l-bold{pointer-events:none}" in page1 and "pointer-events:all" in page1
    assert "<script" not in page1


BAND = (0.0, 30.0, 612.0, 50.0)  # the same decoration on both pages


def _png(pymupdf, size, shade):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (shade, 40, 90)).save(buf, "PNG")
    return buf.getvalue()


def _words_box(page, text):
    """The box round the words of `text` as pymupdf sees them: top-origin
    points, measured by a second reader, not by the code under test."""
    wanted = set(text.split())
    boxes = [w[:4] for w in page.get_text("words") if w[4] in wanted]
    assert len(boxes) == len(text.split())
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def synthetic_pdf(pymupdf, path, *, rotate_second=False):
    """Two letter pages. Page 1: a paragraph near the top that the blocks
    cover, one lower down that they miss, a watermark, a picture, a stray
    image, a hairline image, a decoration band. Page 2: a paragraph, the same
    watermark, the same band. Returns the boxes a second reader measured."""
    doc = pymupdf.open()
    found = {}
    band, art, stray = _png(pymupdf, (612, 20), 10), _png(pymupdf, (80, 40), 120), _png(pymupdf, (50, 25), 200)
    hairline = _png(pymupdf, (100, 2), 0)
    for n in (1, 2):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_image(pymupdf.Rect(*BAND), stream=band, keep_proportion=False)
        page.insert_textbox(pymupdf.Rect(54, 80, 294, 160), COVERED if n == 1 else COVERED.upper(), fontsize=10)
        page.insert_text((FOOTER_BOX[0] + 2, FOOTER_BOX[3] - 3), WATERMARK, fontsize=8)
        if n == 1:
            page.insert_textbox(pymupdf.Rect(54, 400, 294, 480), MISSED, fontsize=10)
            page.insert_image(pymupdf.Rect(*ART), stream=art, keep_proportion=False)
            page.insert_image(pymupdf.Rect(*STRAY), stream=stray, keep_proportion=False)
            page.insert_image(pymupdf.Rect(54, 600, 294, 602), stream=hairline, keep_proportion=False)
            found["covered"], found["missed"] = _words_box(page, COVERED), _words_box(page, MISSED)
        else:
            found["covered2"] = _words_box(page, COVERED.upper())
            if rotate_second:
                page.set_rotation(90)
    doc.set_metadata({"title": TITLE})
    doc.save(str(path))
    doc.close()
    return found


def pdf_book(found, *, watermark_on_second=False):
    """Blocks for the synthetic PDF, as an extraction that missed the second
    paragraph and the stray image, and (unless asked) page 2's watermark."""
    b = BookBuilder()
    s = SimpleNamespace()
    s.covered = b.add(COVERED, bbox=BBox(x0=found["covered"][0], top=found["covered"][1], x1=found["covered"][2], bottom=found["covered"][3]))
    s.picture = b.add("", "picture", bbox=BBox(x0=ART[0], top=ART[1], x1=ART[2], bottom=ART[3]))
    s.vector = b.add("", "picture", bbox=BBox(x0=500.0, top=700.0, x1=540.0, bottom=740.0))
    s.footer = b.add(WATERMARK, "page_footer", furniture=True, bbox=BBox(x0=FOOTER_BOX[0], top=FOOTER_BOX[1], x1=FOOTER_BOX[2], bottom=FOOTER_BOX[3]))
    b.page_turn()
    c2 = found["covered2"]
    s.covered2 = b.add(COVERED.upper(), bbox=BBox(x0=c2[0], top=c2[1], x1=c2[2], bottom=c2[3]))
    if watermark_on_second:
        s.footer2 = b.add(WATERMARK, "page_footer", furniture=True, bbox=BBox(x0=FOOTER_BOX[0], top=FOOTER_BOX[1], x1=FOOTER_BOX[2], bottom=FOOTER_BOX[3]))
    book = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=2, title=TITLE)})
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([s.covered], "Brannock"), entry([s.covered2], "Brannock again")), instances=())
    return cal, result, s


@pytest.fixture
def pdf_libs():
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pypdfium2")
    pytest.importorskip("PIL")
    return pymupdf


def _near(box, expected, tolerance=2.0):
    return all(abs(a - b) <= tolerance for a, b in zip(box, expected))


def test_text_the_blocks_miss_is_one_gap_where_a_second_reader_puts_it(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    report = audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf)

    assert report.pdf_given and report.gaps_checked and report.pages_gap_checked == 2
    first, second = report.pages
    assert first.text_words == len(COVERED.split()) + len(MISSED.split()) + len(WATERMARK.split())
    (gap,) = first.text_gaps
    # The second reader boxes a word by its font's height and pdfium by its
    # ink, so the two agree to within a few points, not exactly. The missed
    # paragraph is in the lower half of the page: a box mirrored the wrong way
    # would land in the upper half, hundreds of points off.
    assert _near(gap.box, found["missed"], 4.0) and gap.box[1] > PAGE_H / 2
    assert gap.count == len(MISSED.split()) and gap.lines >= 2
    assert gap.snippet == textnorm.snippet(MISSED) and len(gap.snippet) <= 40 and not gap.withheld
    assert second.text_gaps == () and second.text_words == len(COVERED.split()) + len(WATERMARK.split())
    assert first.needs_look == ("1 text gap(s)", "1 image gap(s)") and second.needs_look == ()

    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    assert '<image href="page-0001.png"' in page1 and "Gaps checked" in page1
    assert 'class="g-text"' in page1 and textnorm.snippet(MISSED) in page1 and MISSED not in page1
    printed = audit.render_report(report)
    assert "p1 text gap" in printed and repr(gap.snippet) in printed and "gaps checked on all 2" in printed


def test_images_no_picture_covers_are_gaps_and_repeated_decoration_is_not(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    report = audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf)
    first, second = report.pages

    assert first.image_objects == 4 and second.image_objects == 1
    (gap,) = first.image_gaps
    assert gap.kind == "image" and _near(gap.box, STRAY, 0.5) and gap.count == 1
    assert gap.note == "50x25 px, 36x36 dpi" and gap.snippet == ""
    assert first.small_images == 1, "the two-point hairline is counted, not reported"
    assert first.repeated_images == second.repeated_images == 1, "the band is on both pages: decoration"
    assert second.image_gaps == () and report.repeated_image_classes == 1

    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    index = (tmp_path / "audit" / "index.html").read_text(encoding="utf-8")
    assert "80x40 px, 36x36 dpi" in page1, "the picture block reports the image under it"
    assert "unknown (no image object under the box)" in page1, "a picture with no image object says so"
    assert 'class="g-image"' in page1 and 'class="g-repeated"' in page1
    assert "612x20 px" in index and "Repeated images" in index


def test_masks_are_painted_into_the_page_image(tmp_path, pdf_libs):
    from PIL import Image

    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf, scale=1.5)

    for name in ("page-0001.png", "page-0002.png"):
        image = Image.open(tmp_path / "audit" / name).convert("RGB")
        assert image.size == (round(PAGE_W * 1.5), round(PAGE_H * 1.5))
        footer = image.crop([round(v * 1.5) for v in FOOTER_BOX])
        assert footer.getcolors() == [(footer.width * footer.height, audit._MASK_RGB)], "not one watermark pixel is left"
    # The control: the text that is not masked did print, so the mask hid something real.
    box = [round(v * 1.5) for v in found["covered"]]
    assert len(Image.open(tmp_path / "audit" / "page-0001.png").convert("RGB").crop(box).getcolors()) > 1


def test_furniture_the_extraction_missed_on_a_page_is_a_withheld_gap(tmp_path, pdf_libs):
    from PIL import Image

    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found)  # page 2 has the watermark in the PDF and no block for it
    report = audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf)

    (gap,) = report.pages[1].text_gaps
    assert gap.withheld and gap.snippet == "" and gap.count == len(WATERMARK.split())
    assert gap.box[1] >= FOOTER_BOX[1] and gap.box[3] <= FOOTER_BOX[3]
    assert report.pages[1].needs_look == ("1 text gap(s)",), "it is still a gap, and still counted"
    page2 = (tmp_path / "audit" / "page-0002.html").read_text(encoding="utf-8")
    printed = audit.render_report(report) + repr(report)
    for hidden in ("Quillon", "Marrowby", "48213", "Licensed"):
        assert hidden not in page2 and hidden not in printed, hidden
    assert "withheld" in page2 and "withheld (furniture)" in printed
    image = Image.open(tmp_path / "audit" / "page-0002.png").convert("RGB")
    inner = image.crop([round(v * 2.0) for v in gap.box])
    assert inner.getcolors() == [(inner.width * inner.height, audit._MASK_RGB)]


def test_a_mask_grows_to_cover_every_word_it_claims(tmp_path, pdf_libs):
    from PIL import Image

    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    # The footer block is drawn too short: it holds over half of every word
    # and stops above the descenders, as a tight layout box can.
    words = (FOOTER_BOX[0], 773.0, FOOTER_BOX[2], 778.0)
    blocks = tuple(
        b.model_copy(update={"spans": (b.spans[0].model_copy(update={"bbox": BBox(x0=words[0], top=words[1], x1=words[2], bottom=words[3])}),)})
        if b.label == "page_footer"
        else b
        for b in cal.book.blocks
    )
    book = cal.book.model_copy(update={"blocks": blocks})
    report = audit.write_audit(Calibration(book, profile_for(book)), result, {1, 2}, tmp_path / "audit", pdf_path=pdf)
    assert [g.box[1] < 700 for g in report.text_gaps] == [True], "the watermark is covered, not a gap"
    image = Image.open(tmp_path / "audit" / "page-0001.png").convert("RGB")
    below = image.crop([round(v * 2.0) for v in (FOOTER_BOX[0], 765.0, FOOTER_BOX[2], 785.0)])
    assert set(c for _, c in below.getcolors()) <= {audit._MASK_RGB, (255, 255, 255)}, "no glyph ink is left showing"


def test_a_missed_line_that_is_furniture_by_its_text_alone_is_withheld():
    classes = [audit.furniture_class(WATERMARK), audit.furniture_class("12")]
    assert audit._matches_furniture("LICENSED to Quillon Marrowby, order 99", classes)
    assert audit._matches_furniture("Quillon Marrowby,", classes), "a piece of the line"
    assert not audit._matches_furniture("order", classes), "too short to be told from prose"
    assert not audit._matches_furniture("48213", classes), "digits alone match nothing"
    assert not audit._matches_furniture(MISSED, classes)


def test_an_image_inside_a_form_is_found_where_it_is_drawn(tmp_path, pdf_libs):
    pymupdf = pdf_libs
    source = pymupdf.open()
    page = source.new_page(width=200, height=100)
    page.insert_image(pymupdf.Rect(20, 10, 100, 50), stream=_png(pymupdf, (80, 40), 60), keep_proportion=False)
    doc = pymupdf.open()
    target = doc.new_page(width=PAGE_W, height=PAGE_H)
    target.show_pdf_page(pymupdf.Rect(100, 300, 500, 500), source, 0)  # twice the size: the image lands at 140..300, 320..400
    doc.set_metadata({"title": TITLE})
    doc.save(str(tmp_path / "form.pdf"))
    expected = (140.0, 320.0, 300.0, 400.0)

    def run(with_picture, out):
        b = BookBuilder()
        b.add("Brannock", bbox=BBox(x0=54.0, top=60.0, x1=120.0, bottom=71.0))
        if with_picture:
            b.add("", "picture", bbox=BBox(x0=expected[0], top=expected[1], x1=expected[2], bottom=expected[3]))
        book = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=1, title=TITLE)})
        result = SimpleNamespace(entries=(), instances=())
        return audit.write_audit(Calibration(book, profile_for(book)), result, {1}, out, pdf_path=tmp_path / "form.pdf")

    bare = run(False, tmp_path / "bare")
    (gap,) = bare.pages[0].image_gaps
    assert _near(gap.box, expected, 0.5) and gap.note == "80x40 px, 36x36 dpi"
    assert bare.notes and "one extracted page" in bare.notes[0]
    covered = run(True, tmp_path / "covered")
    assert covered.pages[0].image_gaps == ()
    assert "80x40 px, 36x36 dpi" in (tmp_path / "covered" / "page-0001.html").read_text(encoding="utf-8")


def test_a_page_the_pdf_shows_differently_is_reported_as_not_checked(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf, rotate_second=True)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "page-0002.png").write_bytes(b"left by an earlier run")
    report = audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf)

    first, second = report.pages
    assert first.gaps_checked and not second.gaps_checked and "rotated 90" in second.unchecked_reason
    assert second.text_gaps == () and second.text_words == 0
    assert report.pdf_given and not report.gaps_checked and report.pages_gap_checked == 1
    assert "1 of 2" in report.gap_status and "NOT checked" in report.gap_status
    page2 = (tmp_path / "audit" / "page-0002.html").read_text(encoding="utf-8")
    assert "NOT checked on this page" in page2
    assert "p2 NOT checked" in audit.render_report(report)
    # Masks are placed by the extraction's coordinates, which do not fit this
    # page, so its image is not written at all, and one left by an earlier run
    # is removed: an unmasked watermark is worse than a blank page.
    assert (tmp_path / "audit" / "page-0001.png").exists() and not (tmp_path / "audit" / "page-0002.png").exists()
    assert "<image " not in page2 and 'class="blank"' in page2


def test_a_pdf_that_is_not_the_extracted_book_is_refused(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found)
    other = cal.book.model_copy(update={"fingerprint": Fingerprint(page_count=2, title="Another Grimoire")})
    with pytest.raises(audit.AuditError):
        audit.write_audit(Calibration(other, profile_for(other)), result, {1}, tmp_path / "audit", pdf_path=pdf)
    assert not (tmp_path / "audit").exists()


def test_a_term_and_a_use_are_marked_where_a_second_reader_finds_the_words(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    found = synthetic_pdf(pdf_libs, pdf)
    cal, result, s = pdf_book(found, watermark_on_second=True)
    cited = Instance(instance_id=f"synth:{s.covered.id}:0", book="synth", term="feldane", block_id=s.covered.id, page=1, quote="murth feldane obrik")
    unprinted = Instance(instance_id=f"synth:{s.covered.id}:1", book="synth", term="yarrow", block_id=s.covered.id, page=1, quote="a full dunnel of yarrow")
    result.instances = (cited, unprinted)
    report = audit.write_audit(cal, result, {1, 2}, tmp_path / "audit", pdf_path=pdf)
    first, second = report.pages
    # Page 1's entry is named by the first word printed in its block. Page 2's term is printed nowhere
    # in its block, so nothing is drawn for it and the page counts it.
    assert (first.titles_found, first.titles_wanted) == (1, 1) and (second.titles_found, second.titles_wanted) == (0, 1)
    assert (first.uses_found, first.uses_wanted) == (1, 2)

    doc = pdf_libs.open(str(pdf))
    words = {w[4]: w[:4] for w in doc[0].get_text("words")}
    doc.close()
    page1 = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    title = re.search(r'<g class="l-title"><rect class="t-title" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)">', page1)
    x, y, w, h = (float(v) for v in title.groups())
    assert _near((x, y, x + w, y + h), words["Brannock"], 4.0)
    use = re.search(r'<line class="u-use" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)"[^>]*><title>use of &quot;feldane&quot;</title>', page1)
    x1, y1, x2 = (float(v) for v in use.groups())
    assert abs(x1 - words["murth"][0]) <= 2.0 and abs(x2 - words["obrik"][2]) <= 2.0 and abs(y1 - words["murth"][3]) <= 4.0
    assert "Terms and run-in labels located in the PDF text layer: 1 of 1. Uses located: 1 of 2." in page1
    page2 = (tmp_path / "audit" / "page-0002.html").read_text(encoding="utf-8")
    assert "located in the PDF text layer: 0 of 1" in page2 and 'class="t-title"' not in page2.split("</svg>")[0]
    assert "terms and labels located 1 of 2" in audit.render_report(report)


def test_a_bold_keyword_inside_plain_text_is_marked_where_a_second_reader_finds_it(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    doc = pdf_libs.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((54, 100), "Brannock tossel quandry any", fontsize=10, fontname="helv")
    page.insert_text((190, 100), "vulnerable", fontsize=10, fontname="hebo")
    page.insert_text((245, 100), "feldane obrik.", fontsize=10, fontname="helv")
    page.insert_text((54, 200), "MURTH LADDER", fontsize=10, fontname="hebo")  # a line set in bold throughout
    seen = {w[4]: w[:4] for w in page.get_text("words")}
    doc.set_metadata({"title": TITLE})
    doc.save(str(pdf))
    doc.close()

    b = BookBuilder()
    body = b.add("Brannock tossel quandry any vulnerable feldane obrik.", bbox=BBox(x0=50.0, top=88.0, x1=330.0, bottom=104.0))
    loud = b.add("MURTH LADDER", bbox=BBox(x0=50.0, top=188.0, x1=330.0, bottom=204.0))
    book = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=1, title=TITLE)})
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([body], "Brannock"), entry([loud], "Murth ladder")), instances=())
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit", pdf_path=pdf)
    (first,) = report.pages
    assert first.bold_runs == 1 and audit.summary(report)["bold_runs"] == 1
    text = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    mark = re.search(r'<g class="l-bold"><rect class="t-bold" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)">', text)
    x, y, w, h = (float(v) for v in mark.groups())
    assert _near((x, y, x + w, y + h), seen["vulnerable"], 4.0)
    assert text.split('<g class="l-bold">')[1].split("</g>")[0].count("<rect") == 1
    assert "Bold keyword runs marked: 1." in text and 'id="l-bold"' in text and audit.BOLD_LABEL in text
    assert "bold keyword runs marked 1" in audit.render_report(report)


def test_rule_parts_are_marked_where_a_second_reader_finds_them_and_carry_their_parse(tmp_path, pdf_libs):
    pdf = tmp_path / "book.pdf"
    doc = pdf_libs.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((54, 100), "When vaulting, a roller gets a +4 bonus on his", fontsize=10, fontname="helv")
    page.insert_text((54, 112), "gribble throws (this stacks with Tumbling).", fontsize=10, fontname="helv")
    seen = {w[4]: w[:4] for w in page.get_text("words")}
    doc.set_metadata({"title": TITLE})
    doc.save(str(pdf))
    doc.close()

    b = BookBuilder()
    body = b.add(
        "When vaulting, a roller gets a +4 bonus on his gribble throws (this stacks with Tumbling).",
        bbox=BBox(x0=50.0, top=88.0, x1=330.0, bottom=116.0),
    )
    book = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=1, title=TITLE)})
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([body], "Vaulting"),), instances=())
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit", pdf_path=pdf)
    (first,) = report.pages
    # condition, effect, value, aside, and the name in the aside
    assert (first.parts_found, first.parts_wanted) == (5, 5) and audit.summary(report)["rule_parts"] == [5, 5]
    # One printing registers nothing: a keyword is a case or a name the extraction shows twice.
    assert report.keywords == () and audit.summary(report)["keywords"] == 0

    text = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    layer = text.split('<g class="l-parts">')[1].split("</g>")[0]

    def boxes(role):
        found = re.findall(rf'<rect class="p-{role}" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"><title>([^<]*)</title>', layer)
        return [((float(x), float(y), float(x) + float(w), float(y) + float(h)), html.unescape(title)) for x, y, w, h, title in found]

    ((value_box, value_title),) = boxes("value")
    assert _near(value_box, seen["+4"], 4.0)
    assert value_title == "VALUE +4\nsign: +\namount: 4"
    effect = boxes("effect")  # over the line break: one box per line, one parse
    assert len(effect) == 2 and effect[0][0][0] <= value_box[0] + 1 and _near(effect[1][0][:2], seen["gribble"][:2], 4.0)
    assert effect[0][1] == "EFFECT +4 bonus on his gribble throws\nvalue: +4\nkind: bonus\non: his gribble throws"
    assert [t for _, t in boxes("condition")] == ["CONDITION When vaulting\nopener: When\nclause: vaulting"]
    assert len(boxes("aside")) == 1
    assert [t for _, t in boxes("term")] == ["TERM Tumbling" + chr(10) + "kind: name"]
    # The value is drawn after its effect, so it lies on top and takes the hover. Clauses and asides take none,
    # so the block's own tags stay under the pointer there.
    assert ".l-parts rect{pointer-events:none" in text
    assert ".l-parts .p-effect,.l-parts .p-value,.l-parts .p-term,.l-parts .p-reference{pointer-events:all}" in text
    assert layer.index('class="p-effect"') < layer.index('class="p-value"')
    assert "Rule parts located: 5 of 5" in text and 'id="l-parts"' in text and audit.PART_LABELS["effect"] in text
    out = audit.render_report(report)
    assert "rule parts located 5 of 5" in out and "no case or name is seen twice in this extraction" in out
    assert max(len(line) for line in out.splitlines()) <= 200

    # With no PDF the parts are still read and counted, and said to be not located.
    blind = audit.write_audit(cal, result, {1}, tmp_path / "blind")
    assert (blind.pages[0].parts_found, blind.pages[0].parts_wanted) == (0, 5)
    assert "rule parts (5) and bold keywords NOT located" in audit.render_report(blind)


def test_rule_parts_are_read_with_the_vocabulary_of_the_whole_extraction(tmp_path):
    b = BookBuilder()
    one = b.add("When vaulting, a roller gets a +4 bonus on his gribble throws.", bbox=BBox(x0=50.0, top=88.0, x1=330.0, bottom=100.0))
    two = b.add("A hop gets a +1 bonus on gribble throws for 3 murths or 2 murths.", bbox=BBox(x0=50.0, top=120.0, x1=330.0, bottom=132.0))
    three = b.add("He hates gribble throws.", bbox=BBox(x0=50.0, top=150.0, x1=330.0, bottom=162.0))
    book = b.build()
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([one, two, three], "Vaulting"),), instances=())
    who = audit.claims(cal, result.entries, (), {1})
    # Two effects name the case, so it is a keyword; two numbers are followed by the word, so it is a unit.
    assert who.vocabulary.cases == {"gribble throw"} and who.vocabulary.units == {"murth"}
    # The block with no value of its own still has the keyword marked: the matcher runs on every block.
    assert audit.block_tags(three, who)[-1] == "rule parts: 1 term"
    assert audit.block_tags(two, who)[-1] == "rule parts: 1 effect, 3 value, 1 term"
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit")
    assert report.keywords == (("gribble throw", 2),) and report.units == 1
    assert "1 keyword(s) registered from this extraction's own text (cases of values, names) and 1 unit(s): gribble throw 2" in audit.render_report(report)


def test_parts_a_model_located_are_drawn_on_their_own_layer_with_how_they_meet_the_local_reading(tmp_path, pdf_libs):
    from ttrpg_extract import modelparts
    from ttrpg_extract.models import RawTagResult

    pdf = tmp_path / "book.pdf"
    doc = pdf_libs.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((54, 100), "When vaulting, a roller gets a +4 bonus on his", fontsize=10, fontname="helv")
    page.insert_text((54, 112), "gribble throws against mired foes.", fontsize=10, fontname="helv")
    page.insert_text((54, 160), "A mired hop is slow.", fontsize=10, fontname="helv")
    seen = {w[4]: w[:4] for w in page.get_text("words")}
    doc.set_metadata({"title": TITLE})
    doc.save(str(pdf))
    doc.close()

    b = BookBuilder()
    text = "When vaulting, a roller gets a +4 bonus on his gribble throws against mired foes."
    body = b.add(text, bbox=BBox(x0=50.0, top=88.0, x1=330.0, bottom=116.0))
    other = b.add("A mired hop is slow.", bbox=BBox(x0=50.0, top=148.0, x1=330.0, bottom=164.0))
    book = b.build().model_copy(update={"fingerprint": Fingerprint(page_count=1, title=TITLE)})
    cal = Calibration(book, profile_for(book))
    result = SimpleNamespace(entries=(entry([body], "Vaulting"),), instances=())

    (request,) = modelparts.build_requests(cal)
    quotes = [
        (body, "condition", "When vaulting"),
        (body, "qualification", "against mired foes"),
        (body, "term", "mired"),
        (other, "qualification", "is slow"),
    ]
    raw = RawTagResult(
        request_id=request.request_id,
        prompt_version=modelparts.PROMPT_VERSION,
        model="model-a",
        payload={"parts": [{"block_id": block.id, "role": role, "quote": quote} for block, role, quote in quotes]},
    )
    runs = [modelparts.Run("model-a", (request,), modelparts.verify_all([request], [raw]))]
    report = audit.write_audit(cal, result, {1}, tmp_path / "audit", pdf_path=pdf, model_runs=runs)
    (first,) = report.pages
    assert (first.model_found, first.model_parts) == (4, 4) and audit.summary(report)["model_parts"] == [4, 4]
    # Against the local reading without the model's terms: the condition is read by both; the local effect runs on
    # over the qualification and the name inside it, in another role; nothing local lies on the words of the second block.
    assert first.model_agreement == {"same role": 1, "other role": 2, "model only": 1}
    assert report.model_runs == (("model-a", 1, 4, 4),) and report.model_dropped == {} and report.model_terms == 1

    html_text = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    layer = html_text.split('<g class="l-model">')[1].split("</g>")[0]
    titles = [html.unescape(t) for t in re.findall(r"<title>([^<]*)</title>", layer)]
    assert "MODEL QUALIFICATION against mired foes" + chr(10) + "located by: model-a" + chr(10) + "local reading: other role" in titles
    assert "MODEL QUALIFICATION is slow" + chr(10) + "located by: model-a" + chr(10) + "local reading: model only" in titles
    assert "MODEL CONDITION When vaulting" + chr(10) + "located by: model-a" + chr(10) + "local reading: same role" in titles
    assert 'class="m-qualification"' in layer and 'id="l-model"' in html_text and audit.MODEL_LABELS["qualification"] in html_text
    # The model's term is vocabulary now: the local reader marks it in the block the model said nothing about.
    local = html_text.split('<g class="l-parts">')[1].split("</g>")[0]
    located_terms = re.findall(r'<rect class="p-term" x="([\d.]+)" y="([\d.]+)"[^>]*><title>TERM mired', local)
    assert len(located_terms) == 2 and any(abs(float(y) - seen["hop"][1]) < 4 for _, y in located_terms)
    assert "kind: registered located" in html.unescape(local)

    out = audit.render_report(report)
    assert "model parts: model-a on 1 page(s) located 4, 4 mark(s) kept (dropped: none)" in out
    assert "1 same role, 2 other role, 1 model only against the local reading without the model's terms" in out
    assert "1 model term(s) joined the vocabulary" in out and "mired" not in out
    assert max(len(line) for line in out.splitlines()) <= 200

    plain = audit.write_audit(cal, result, {1}, tmp_path / "plain", pdf_path=pdf)
    assert plain.model_runs == () and "no model was asked for rule parts" in audit.render_report(plain)
    assert '<g class="l-model"></g>' in (tmp_path / "plain" / "page-0001.html").read_text(encoding="utf-8")


def test_a_heading_registers_as_a_name_though_no_entry_holds_it():
    b = BookBuilder()
    head = b.heading("Murth Vaulting")
    body = b.add("A roller who tries murth vaulting must hop over the low wall first.", bbox=BBox(x0=50.0, top=120.0, x1=330.0, bottom=132.0))
    book = b.build()
    cal = Calibration(book, profile_for(book))
    # Headings are outside capture, so they are read from the flow; no entry was built, so only the layout names it.
    assert head.id not in {x.id for x in cal.capturable()}
    who = audit.claims(cal, (), (), {1})
    assert "murth vaulting" in who.vocabulary.names
    assert audit.block_tags(body, who)[-1] == "rule parts: 1 term"


def test_the_ink_of_a_character_is_read_from_the_pdf_with_its_place(tmp_path, pdf_libs):
    pymupdf = pdf_libs
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((60, 100), "Q", fontsize=10, color=(1, 0, 0))
    page.insert_text((200, 300), "Q", fontsize=10, color=(0, 0, 0))
    page.insert_text((60, 500), "Z", fontsize=10, color=(0, 0, 1))  # not asked for
    doc.new_page(width=PAGE_W / 2, height=PAGE_H)  # not the size the extraction recorded: not read
    doc.save(str(tmp_path / "inked.pdf"))
    sizes = {1: (PAGE_W, PAGE_H), 2: (PAGE_W, PAGE_H), 3: (PAGE_W, PAGE_H)}
    inked, unusable = audit.read_inks(tmp_path / "inked.pdf", sizes, {"Q"})
    assert sorted(unusable) == [2, 3] and "no such page" in unusable[3]
    assert [(ch, ink) for _, ch, ink in inked[1]] == [("Q", "#FF0000"), ("Q", "#000000")] and list(inked) == [1]
    (red, _, _), (black, _, _) = inked[1]
    assert 58 <= red[0] <= 62 and 88 <= red[1] <= 100 and 198 <= black[0] <= 202 and 288 <= black[1] <= 300  # top-origin, at the baseline given


def test_a_source_run_colours_each_block_by_where_the_document_put_it_and_shouts_at_a_lost_one(tmp_path):
    """D111: the audit every `source` run writes. The colours are the source
    document's, whether or not an index was built; furniture stays masked."""
    cal, _, s = sample()
    nothing = SimpleNamespace(entries=(), instances=())
    placed = {
        s.body.id: audit.Placed("source:text", f"entry {s.body.id}", ("audience=judge", "ruling join_ids"), "text"),
        s.table.id: audit.Placed("source:table", f"entry {s.table.id}", (), "table"),
        s.footer1.id: audit.Placed("source:listed", "listed: furniture"),
    }
    report = audit.write_audit(cal, nothing, (), tmp_path / "audit", placed=placed)
    page = (tmp_path / "audit" / "page-0001.html").read_text(encoding="utf-8")
    assert report.states["source:text"] == 1 and report.states["source:table"] == 1
    assert report.states[audit.MISSING] == report.blocks - 2 - report.states[audit.MASKED]
    assert audit.UNTAGGED not in report.states and "missing from the source document" in report.pages[0].needs_look[0]
    assert "audience=judge" in page and "ruling join_ids" in page and "NOT sent to a model" not in page
    # The build's states are not in this legend, nor the source's in the build's.
    assert audit.STATE_LABEL["entry:stat_block"] not in page and audit.STATE_LABEL["source:table"] in page
    audit.write_audit(cal, nothing, {1}, tmp_path / "build")
    assert audit.STATE_LABEL["source:table"] not in (tmp_path / "build" / "page-0001.html").read_text(encoding="utf-8")
