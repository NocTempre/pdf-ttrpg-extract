"""The service's web page in a real browser, over made-up books. Skipped where Playwright or a browser is missing."""

from __future__ import annotations

import contextlib
import re
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_service import MODEL, make, place, put  # noqa: F401
from test_views import book
from ttrpg_extract import builds, panel, paths, service, store

sync_api = pytest.importorskip("playwright.sync_api")
WORD = "sk-vorl-0123456789abcdef"


def picture() -> bytes:
    """A PNG of 4 by 4 grey points."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\x00\x80\x80\x80\x80" * 4)) + chunk(b"IEND", b"")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as play:
        for how in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
            try:
                found = play.chromium.launch(**how)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("no browser Playwright can start")
        yield found
        found.close()


@pytest.fixture
def opened(browser, place):  # noqa: F811
    """(the service, its commands, the page), with two books done."""
    put(place, "Aaa.pdf", b"%PDF one")
    put(place, "Bbb.pdf", b"%PDF two")
    s, c = make(place, panel_password="a word", parts_model=MODEL, prices={MODEL: (0.05, 0.25)})
    s.once()
    audit = paths.source_audit_dir(s.root, "aaa")
    (audit / "page-0001.jpg").write_bytes(picture())
    (audit / "page-0001.html").write_text('<!doctype html><p id="said">A vorl, marked.</p><img id="pic" src="page-0001.jpg">', encoding="utf-8")
    (paths.source_dir(s.root, "aaa") / "aaa.md").write_text('<!-- {"kind": "text", "blocks": [{"id": "#/t/1", "page": 1}], "tags": ["reader:spoiler~run"]} -->\nThe third wall hides a vorl.\n', encoding="utf-8")
    with shown(browser, s) as page:
        yield s, c, page


def tab(page, name):
    """One of the four tabs at the top."""
    page.locator(f'header [data-t="{name}"]').click()
    sync_api.expect(page.locator(f"#t-{name}")).to_be_visible()


@contextlib.contextmanager
def shown(browser, s):
    """The service's page, open. Fails when the page's own script failed."""
    server = panel.start(s, 0, "127.0.0.1")
    context = browser.new_context(http_credentials={"username": "me", "password": "a word"})
    page, wrong = context.new_page(), []
    page.on("pageerror", lambda error: wrong.append(str(error)))
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    page.wait_for_selector("#rows-extract-queue tr", state="attached")
    yield page
    context.close()
    server.shutdown()
    assert not wrong


def test_the_highlighted_page_and_its_picture_show_beside_the_printed_one(opened):
    _, _, page = opened
    page.evaluate("location.hash = 'inspect/aaa/1'")
    frame = page.frame_locator("#pright iframe")
    sync_api.expect(frame.locator("#said")).to_have_text("A vorl, marked.")
    for picture_in in (frame.locator("#pic"), page.locator("#pleft img")):
        sync_api.expect(picture_in).to_have_js_property("naturalWidth", 4)
    page.select_option("#iright", "sorted")
    sync_api.expect(page.locator("#pright .chip.part").first).to_have_text("reader:spoiler~run")


def test_a_step_is_done_again_only_after_a_yes(opened):
    s, _, page = opened
    button = page.get_by_role("button", name="Read the pages again: Aaa")
    page.once("dialog", lambda d: d.dismiss())
    button.click()
    assert not s.control.redo
    page.once("dialog", lambda d: d.accept())
    button.click()
    sync_api.expect(page.locator("#rows-extract-queue")).to_contain_text("to be done again")
    assert s.control.redo == {"aaa": ["ocr"]}


def test_several_books_are_done_again_and_a_paid_step_asks_which_model(opened):
    s, _, page = opened
    asked = []
    page.on("dialog", lambda d: (asked.append(d.message), d.accept()))
    tab(page, "llm")
    page.check("#all-model-queue")
    page.click("#ptasks")
    sync_api.expect(page.locator("#tname")).to_have_text("2 books")
    assert not asked and not s.control.redo
    page.click("#tasks form button")
    tab(page, "extract")
    page.check("#all-extract-done")
    page.select_option("#redo", "all")
    sync_api.expect(page.locator("#rows-extract-queue")).to_contain_text("to be done again")
    assert "2 books" in asked[0] and s.control.redo == {"aaa": ["all"], "bbb": ["all"]}


def test_a_step_that_stopped_says_why_and_can_be_done_again(opened):
    s, c, page = opened
    c.fail["ocr"] = (service.EXIT_REFUSED, "REFUSED: no card")
    s.again("ocr", ["bbb"])
    s.once()
    sync_api.expect(page.locator("#rows-extract-queue")).to_contain_text("REFUSED: no card", timeout=10_000)
    sync_api.expect(page.get_by_role("button", name="Read the pages again: Bbb")).to_be_visible()


def test_the_readable_views_show_text_tables_pictures_abbreviations_and_ocr(browser, place):  # noqa: F811
    s = book(place)
    (paths.source_audit_dir(s.root, "aaa") / "page-0001.jpg").write_bytes(picture())
    pictures = paths.source_dir(s.root, "aaa") / "assets" / "pictures"
    pictures.mkdir(parents=True)
    (pictures / "0.png").write_bytes(picture())
    with shown(browser, s) as page:
        page.evaluate("location.hash = 'inspect/aaa/1'")
        page.select_option("#ileft", "text")
        page.select_option("#iright", "ocr")
        sync_api.expect(page.locator("#pleft h3")).to_have_text("Tumbling")
        sync_api.expect(page.locator("#pleft li")).to_have_text("One vorl.")
        sync_api.expect(page.locator("#pleft .cells td").nth(3)).to_have_text("2, or 3")
        sync_api.expect(page.locator("#pleft figure img")).to_have_js_property("naturalWidth", 4)
        sync_api.expect(page.locator("#pright .diff")).to_have_text("Marginal")
        page.select_option("#iright", "lines")
        sync_api.expect(page.locator("#pright .sheet span")).to_have_count(3)
        page.get_by_role("tab", name="Tables").click()
        sync_api.expect(page.locator("#ilist .crop img")).to_have_js_property("naturalWidth", 4)
        sync_api.expect(page.locator("#ilist")).to_contain_text("2 rows, 2 columns")
        page.get_by_role("tab", name="Pictures").click()
        sync_api.expect(page.locator("#ilist figure")).to_have_count(2)
        sync_api.expect(page.locator("#ilist figure img")).to_have_js_property("naturalWidth", 4)
        page.get_by_role("tab", name="Abbreviations").click()
        sync_api.expect(page.locator("#ilist")).to_contain_text("Vorl Tumble")
        page.fill("#ifind", "qx")
        sync_api.expect(page.locator("#icount")).to_have_text("0 of 1")
        sync_api.expect(page.locator("#ilist")).not_to_contain_text("TRW")
        page.get_by_role("tab", name="OCR differences").click()
        sync_api.expect(page.locator("#iraw")).to_have_attribute("href", "/files/aaa/readings.json")
        page.locator("#ilist a").first.click()
        sync_api.expect(page.locator("#pright .doc")).to_contain_text("Marginal")


def test_a_connection_is_added_tried_picked_and_removed(browser, place):  # noqa: F811
    """The whole way through the page, against a made-up server on this machine."""
    class Models(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"data": [{"id": "vorl:8b"}, {"id": "tarrow:4b"}]}).encode() if self.headers["Authorization"] == f"Bearer {WORD}" else b"{}"
            self.send_response(200 if len(body) > 2 else 401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    put(place, "Aaa.pdf", b"%PDF one")
    s, _ = make(place, panel_password="a word")
    s.once()
    try:
        with shown(browser, s) as page:
            asked = []
            page.on("dialog", lambda d: (asked.append(d.message), d.accept()))
            tab(page, "llm")
            page.locator("summary", has_text="Models and spending").click()
            page.select_option("#preset", label="Ollama")
            page.fill("#cname", "My Ollama")
            page.fill("#curl", f"http://127.0.0.1:{server.server_address[1]}/v1")
            page.click("#ctry")
            sync_api.expect(page.locator("#cstate")).to_contain_text("it wants a key")
            page.fill("#ckey", WORD)
            page.click("#ctry")
            sync_api.expect(page.locator("#cstate")).to_contain_text("It answers, with 2 models")
            page.locator("#cmodels .cm").nth(0).get_by_role("button", name="Remove").click()
            page.click("#csave")
            sync_api.expect(page.locator("#conns")).to_contain_text("My Ollama")
            sync_api.expect(page.locator("#cform")).to_be_hidden()
            assert s.settings.connections["my-ollama"].key == WORD and s.settings.connections["my-ollama"].models == {"vorl:8b": (0.0, 0.0)}
            page.select_option("#feat select[data-f=outline]", "my-ollama::vorl:8b")
            sync_api.expect(page.locator("#feat select[data-f=outline] option:checked")).to_have_text("vorl:8b at My Ollama (no cost)")
            page.click("#save")
            sync_api.expect(page.locator("#said")).to_have_text("Saved")
            assert "outline to My Ollama (vorl:8b)" in asked[0] and "costs no money" in asked[0] and s.settings.outline_model == "my-ollama::vorl:8b"
            page.get_by_role("button", name="Remove My Ollama").click()
            sync_api.expect(page.locator("#csaid")).to_contain_text("pick another model")
            page.get_by_role("button", name="Edit My Ollama").click()
            sync_api.expect(page.locator("#ckey")).to_have_value("")
            assert WORD not in page.content()
            page.fill("#cname", "Workshop")
            page.click("#csave")
            sync_api.expect(page.locator("#conns")).to_contain_text("Workshop")
            assert s.settings.connections["my-ollama"].key == WORD, "left empty, the key is kept"
            page.select_option("#feat select[data-f=outline]", "")
            page.click("#save")
            sync_api.expect(page.locator("#said")).to_have_text("Saved")
            page.get_by_role("button", name="Remove Workshop").click()
            sync_api.expect(page.locator("#conns")).not_to_contain_text("Workshop")
            assert not s.settings.connections
    finally:
        server.shutdown()
        server.server_close()


def test_one_book_is_asked_of_a_model_of_its_own_and_renamed(opened):
    s, _, page = opened
    said = []
    answers = iter(["The Vorl Book", "QX4"])
    page.on("dialog", lambda d: (said.append(d.message), d.accept(next(answers)) if d.type == "prompt" else d.accept()))
    page.click('[aria-label="Rename Aaa"]')
    sync_api.expect(page.locator("#rows-extract-done")).to_contain_text("QX4 The Vorl Book")
    assert s.control.names == {"aaa": "The Vorl Book"} and s.control.codes == {"aaa": "QX4"}
    tab(page, "llm")
    page.click('[aria-label="Models, stored runs and cancelling: QX4 The Vorl Book"]')
    sync_api.expect(page.locator("#tname")).to_have_text("QX4 The Vorl Book")
    page.select_option('[data-task="sort"]', MODEL)
    page.click('[data-task="sort"] + button')
    sync_api.expect(page.locator("#task")).to_contain_text("picked for this book")
    assert s.control.picks == {"aaa": {"sort": MODEL}} and "no limit is set" in said[-1]
    page.click('[data-task="sort"] ~ button:last-child')
    sync_api.expect(page.locator("#task")).to_contain_text("not asked for this book")
    assert s.control.picks == {"aaa": {"sort": ""}}


def test_a_turned_table_a_pictures_layers_and_missed_art_are_shown(browser, place):  # noqa: F811
    s = book(place)
    source = paths.source_dir(s.root, "aaa")
    from PIL import Image

    Image.new("RGB", (612, 792), (240, 230, 210)).save(paths.source_audit_dir(s.root, "aaa") / "page-0001.jpg")  # a point to a pixel
    shots = source / "assets" / "pictures"
    shots.mkdir(parents=True)
    for name in ("0.png", "0-1.png"):
        (shots / name).write_bytes(picture())
    document = (source / "aaa.md").read_text(encoding="utf-8")
    document = document.replace('"asset": {"file": "assets/tables/0.csv", "rows": 2}', '"asset": {"file": "assets/tables/0.csv", "rows": 2, "turned": 270}')
    document = document.replace('"asset": {"file": "assets/pictures/0.png", "px": [40, 30]}', '"asset": {"file": "assets/pictures/0.png", "px": [40, 30], "layers": [{"id": "ab", "file": "assets/pictures/0-1.png", "px": [4, 4]}]}')
    (source / "aaa.md").write_text(document, encoding="utf-8")
    home = paths.stream_dir(s.root, "aaa")
    (home / "small").mkdir(parents=True, exist_ok=True)
    (home / "small" / "cd.jpg").write_bytes(picture())
    (home / "style.json").write_text(json.dumps({"version": 2, "missed": [{"page": 1, "box": [10, 20, 200, 300], "id": "cd", "file": "images/cd.jpg", "px": [400, 600], "small": "small/cd.jpg"}]}), encoding="utf-8")
    with shown(browser, s) as page:
        page.evaluate("location.hash = 'inspect/aaa/tables'")
        sync_api.expect(page.locator("#ilist")).to_contain_text("printed turned 270\u00b0 and read upright")
        # The table's box and its margin, 208 by 88 points, drawn turned back: 88 wide and 208 high.
        sync_api.expect(page.locator("#ilist canvas")).to_have_js_property("width", 88)
        sync_api.expect(page.locator("#ilist canvas")).to_have_js_property("height", 208)
        page.get_by_role("tab", name="Pictures").click()
        sync_api.expect(page.locator("#ilist .layers img")).to_have_js_property("naturalWidth", 4)
        sync_api.expect(page.locator("#ilist h2")).to_have_text("In the PDF, in no picture block: 1")
        sync_api.expect(page.locator("#ilist figure").last.locator("img")).to_have_js_property("naturalWidth", 4)
        page.screenshot(path=str(place / "pictures.png"), full_page=True)


def test_the_contents_and_index_view_shows_what_was_matched(browser, place):  # noqa: F811
    s = book(place)
    blocks = json.loads(paths.blocks_path(s.root, "aaa").read_text(encoding="utf-8"))["blocks"]
    first = blocks[0]["id"]
    made = {
        "version": 1, "book": "aaa", "contents_pages": [1], "index_pages": [], "stream": True, "outline": "run", "headings": 2, "headings_named": 1,
        "contents": [{"source": "link", "title": "Tumbling", "page": 1, "heading": first, "how": "same"}, {"source": "bookmark", "title": "Grey Gate", "page": 1, "level": 1, "why": "no heading there reads like it"}],
        "index": [{"source": "line", "term": "Vorl, Grey", "page": 1, "folio": 1, "blocks": [first], "how": "turned about"}],
    }
    paths.navigation_path(s.root, "aaa").write_text(json.dumps(made), encoding="utf-8")
    with shown(browser, s) as page:
        page.evaluate("location.hash = 'inspect/aaa/contents'")
        sync_api.expect(page.locator("#ilist")).to_contain_text("1 of 2 contents entries and bookmarks name a heading; 1 of 2 headings are named by one")
        sync_api.expect(page.locator("#ilist")).to_contain_text("no heading there reads like it")
        sync_api.expect(page.locator("#ilist")).to_contain_text("1 block(s), turned about")
        page.fill("#ifind", "grey gate")
        sync_api.expect(page.locator("#ilist table").first.locator("tr")).to_have_count(2)  # its header and the one entry


def test_the_books_picked_for_a_build_are_listed_by_name_and_put_in_order_by_arrows_or_dragging(opened):
    s, _, page = opened
    page.on("dialog", lambda d: d.accept())
    tab(page, "build")
    page.get_by_role("checkbox", name="Bbb").check()
    page.get_by_role("checkbox", name="Aaa").check()
    order = page.locator("#border li span")
    sync_api.expect(order).to_have_text(["Bbb", "Aaa"])
    page.click('[aria-label="Earlier: Aaa"]')
    sync_api.expect(order).to_have_text(["Aaa", "Bbb"])
    page.locator("#border li").nth(1).drag_to(page.locator("#border li").nth(0))
    sync_api.expect(order).to_have_text(["Bbb", "Aaa"])
    page.click('[aria-label="Take out: Aaa"]')
    sync_api.expect(order).to_have_text(["Bbb"])
    sync_api.expect(page.get_by_role("checkbox", name="Aaa")).not_to_be_checked()
    page.get_by_role("checkbox", name="Aaa").check()
    page.click("#bgo")
    sync_api.expect(page.locator("#bsaid")).to_contain_text("Asked for")
    assert s.builds.entries[-1]["books"] == ["bbb", "aaa"] and s.builds.entries[-1]["id"] == "bbb-aaa-" + s.builds.entries[-1]["kind"]


def test_a_second_copy_is_deleted_or_kept_from_the_page(opened):
    s, _, page = opened
    put(s.inbox.parent, "copies/Aaa.pdf", b"%PDF one")
    put(s.inbox.parent, "copies/Bbb.pdf", b"%PDF two")
    s.once()
    page.reload()
    page.on("dialog", lambda d: d.accept())
    sync_api.expect(page.locator("#warn")).to_contain_text("Refused: copies/Aaa.pdf is the same file as Aaa.pdf (Aaa)")
    page.click('[aria-label="Delete copies/Aaa.pdf"]')
    sync_api.expect(page.locator("#warn")).not_to_contain_text("copies/Aaa.pdf")
    assert not (s.inbox / "copies" / "Aaa.pdf").exists() and (s.inbox / "Aaa.pdf").exists()
    page.click('[aria-label="Keep copies/Bbb.pdf"]')
    sync_api.expect(page.locator("#warn")).to_contain_text("1 second copies are kept as you asked")
    assert s.control.kept_copies == {"copies/Bbb.pdf"} and (s.inbox / "copies" / "Bbb.pdf").exists()


def test_a_build_is_made_by_settings_a_preset_fills_and_build_again_sends_them_back(opened):
    s, _, page = opened
    tab(page, "build")
    box = lambda name: page.locator(f'#bset input[data-key][value="{name}"]')  # noqa: E731
    sync_api.expect(page.locator('#kinds input[value="player"]')).to_be_checked()
    sync_api.expect(box("lore")).to_be_checked()
    sync_api.expect(box("front")).not_to_be_checked()
    sync_api.expect(box("judge")).not_to_be_checked()
    sync_api.expect(page.locator("#bf-unread")).to_be_disabled()
    box("judge").check()
    box("spoiler").check()
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    sync_api.expect(page.locator("#bf-unread")).to_be_enabled()
    page.locator('#kinds input[value="srd"]').check()
    sync_api.expect(box("lore")).not_to_be_checked()
    sync_api.expect(page.locator("#bf-unread")).to_be_checked()
    page.check("#bf-redact")
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    page.uncheck("#bf-redact")
    sync_api.expect(page.locator('#kinds input[value="srd"]')).to_be_checked()
    page.fill("#bsubj", " fighter ,  grey   vorls,fighter")
    page.locator("#bsubj").dispatch_event("change")
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    page.fill("#bsubj", "")
    page.locator("#bsubj").dispatch_event("change")
    sync_api.expect(page.locator('#kinds input[value="srd"]')).to_be_checked()
    page.fill("#bsubj", " fighter ,  grey   vorls,fighter")
    page.locator("#bsubj").dispatch_event("change")
    box("lore").check()
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    page.get_by_role("checkbox", name="Aaa").check()
    page.fill("#bname", "Lore rules")
    page.click("#bgo")
    sync_api.expect(page.locator("#bsaid")).to_contain_text("Asked for")
    made = s.builds.entries[-1]
    assert made["id"] == "lore-rules-custom" and made["settings"]["kinds"] == ["lore", "rule"] and made["settings"]["unread"] is True
    assert made["settings"]["subjects"] == ["fighter", "grey vorls"]
    sync_api.expect(page.locator("#builds")).to_contain_text("Own settings: rule, lore, for every reader, with what no answer covers; only under headings naming fighter, grey vorls")
    s.builds.entries = [{**made, "state": "done"}]
    page.reload()  # the form is the player version's again: Build again sends the row's settings, not the form's
    tab(page, "build")
    page.get_by_role("button", name="Build again").click()
    sync_api.expect(page.locator("#bsaid")).to_contain_text("Asked for")
    assert [b["id"] for b in s.builds.entries] == ["lore-rules-custom"] and s.builds.entries[0]["settings"] == made["settings"]


def test_settings_are_saved_under_a_name_picked_again_and_forgotten(opened):
    s, _, page = opened
    tab(page, "build")
    page.locator('#kinds input[value="srd"]').check()
    page.fill("#bsubj", "fighter")
    page.locator("#bsubj").dispatch_event("change")
    page.locator('#bdesigns input[value="book"]').check()  # a name holds how it is laid out too (D147)
    page.locator("#bl-art").check()
    page.fill("#bsavename", "  Fighter   SRD ")
    page.click("#bsave")
    sync_api.expect(page.locator('#bsaved option[value="Fighter SRD"]')).to_have_count(1)
    held = s.builds.saved["Fighter SRD"]
    assert held["settings"]["subjects"] == ["fighter"] and held["settings"]["kinds"] == ["rule"]
    assert held["layout"] == {"design": "book", "art": "kept", "furniture": True, "columns": None}
    page.locator('#kinds input[value="player"]').check()
    page.locator('#bdesigns input[value="plain"]').check()
    page.locator("#bl-art").uncheck()
    sync_api.expect(page.locator("#bsubj")).to_have_value("")
    page.select_option("#bsaved", "Fighter SRD")
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    sync_api.expect(page.locator("#bsubj")).to_have_value("fighter")
    sync_api.expect(page.locator('#bdesigns input[value="book"]')).to_be_checked()
    sync_api.expect(page.locator("#bl-art")).to_be_checked()
    page.fill("#bsavename", "")
    page.click("#bsave")
    sync_api.expect(page.locator("#bsaid")).to_contain_text("1 to 60 characters")
    page.select_option("#bsaved", "Fighter SRD")
    page.click("#bforget")
    sync_api.expect(page.locator('#bsaved option[value="Fighter SRD"]')).to_have_count(0)
    assert "Fighter SRD" not in s.builds.saved and store.read_json(s.builds.saved_path) == {}


def test_a_built_wiki_in_its_sandbox_shows_a_picture_that_stands_beside_the_books(opened):
    s, _, page = opened
    made = paths.exports_dir(s.root)
    made.mkdir(parents=True, exist_ok=True)
    (made / "pic-wiki.html").write_text('<!doctype html><img id="pic" src="../aaa/source/assets/pictures/2.png">', encoding="utf-8")
    there = paths.source_dir(s.root, "aaa") / "assets" / "pictures" / "2.png"
    there.parent.mkdir(parents=True, exist_ok=True)
    there.write_bytes(picture())
    s.builds.entries = [*s.builds.entries, {"id": "pic-wiki", "kind": "wiki", "books": ["aaa"], "state": "done", "why": "", "files": ["pic-wiki.html"]}]
    page.goto(page.url.split("#")[0].rstrip("/") + "/files/_exports/pic-wiki.html")
    page.wait_for_function("document.getElementById('pic').complete")
    assert page.evaluate("document.getElementById('pic').naturalWidth") > 0, "a sandbox has no origin of its own: its pictures are named by the page's address (D138)"


def test_a_build_is_laid_out_by_settings_of_its_own_and_a_preview_shows_its_first_pages_beside_the_books(opened):
    from ttrpg_extract import store

    s, _, page = opened
    tab(page, "build")
    sync_api.expect(page.locator('#bdesigns input[value="plain"]')).to_be_checked()
    sync_api.expect(page.locator("#bl-furniture")).to_be_disabled()
    sync_api.expect(page.locator("#bpre")).to_be_disabled()
    page.locator('#bdesigns input[value="book"]').check()
    sync_api.expect(page.locator("#bl-furniture")).to_be_enabled()
    page.locator("#bl-art").check()
    page.locator("#bl-furniture").uncheck()
    page.select_option("#bl-columns", "2")
    page.get_by_role("checkbox", name="Aaa").check()
    run = paths.book_dir(s.root, "aaa") / "sort" / "v" / "r"
    run.mkdir(parents=True)
    (run / "raw.jsonl").write_text("", encoding="utf-8")
    (paths.source_dir(s.root, "aaa") / "assets").mkdir(parents=True, exist_ok=True)
    (paths.source_dir(s.root, "aaa") / "assets" / "pictures.json").write_text("{}", encoding="utf-8")
    shown = []

    def show(book, arguments):
        shown.append(arguments)
        home = paths.srd_dir(s.root, book) / "preview" / builds.PREVIEW_NAME
        home.mkdir(parents=True, exist_ok=True)
        for name in ("page-1.png", "page-1-book-p1.png"):
            (home / name).write_bytes(picture())
        store.write_json(home / "preview.json", {"pages": ["page-1.png"], "sources": ["page-1-book-p1.png"], "why_no_source": "", "nodes": 3, "of": 5, "clean": True, "seconds": 0.4})
        return service.EXIT_OK

    s.show = show
    page.click("#bpre")
    sync_api.expect(page.locator("#bpsaid")).to_contain_text("1 page(s) of 3 of its 5 passages")
    sync_api.expect(page.locator("#bpages img")).to_have_count(2)
    page.wait_for_function("[...document.querySelectorAll('#bpages img')].every(i => i.complete)")  # a picture shown is not yet loaded
    assert page.locator("#bpages img").evaluate_all("all => all.map(i => i.complete && i.naturalWidth)") == [4, 4], "both pictures are served and drawn"
    asked = json.loads(shown[-1][shown[-1].index("--layout") + 1])
    assert asked == {"design": "book", "art": "kept", "furniture": False, "columns": 2}
    page.fill("#bname", "Laid")
    page.click("#bgo")
    sync_api.expect(page.locator("#bsaid")).to_contain_text("Asked for")
    made = s.builds.entries[-1]
    assert made["id"] == "laid-player" and made["layout"] == asked
    sync_api.expect(page.locator("#builds")).to_contain_text("in the book's design, with its pictures, without its page furniture, in 2 columns")
    s.builds.entries = [{**made, "state": "done"}]
    page.reload()  # the form is plain again: Build again sends the row's layout, not the form's
    tab(page, "build")
    sync_api.expect(page.locator('#bdesigns input[value="plain"]')).to_be_checked()
    page.get_by_role("button", name="Build again").click()
    sync_api.expect(page.locator("#bsaid")).to_contain_text("Asked for")
    assert [b["id"] for b in s.builds.entries] == ["laid-player"] and s.builds.entries[0]["layout"] == asked


def test_the_layout_is_offered_only_for_a_version_drawn_as_pages(opened):
    s, _, page = opened
    tab(page, "build")
    page.get_by_role("checkbox", name="Aaa").check()
    sync_api.expect(page.locator("#blay")).to_be_visible()
    sync_api.expect(page.locator("#bpre")).to_be_enabled()
    page.locator("#bf-redact").check()  # the stored redactions are applied to Markdown only, which has no pages
    sync_api.expect(page.locator("#blay")).to_be_hidden()
    sync_api.expect(page.locator("#bpre")).to_be_disabled()
    page.locator("#bf-redact").uncheck()
    sync_api.expect(page.locator("#blay")).to_be_visible()
    sync_api.expect(page.locator("#bpre")).to_be_enabled()
    for apart in ("snips", "wiki"):
        page.locator(f'#kinds input[value="{apart}"]').check()
        sync_api.expect(page.locator("#blay")).to_be_hidden()
        sync_api.expect(page.locator("#bpre")).to_be_disabled()


def test_the_terse_lines_setting_makes_the_ultra_lite_and_leaving_it_makes_own_settings(opened):
    s, _, page = opened
    tab(page, "build")
    page.locator('#kinds input[value="ultra"]').check()
    sync_api.expect(page.locator("#bf-compact")).to_be_checked()
    page.uncheck("#bf-compact")
    sync_api.expect(page.locator('#kinds input[value="custom"]')).to_be_checked()
    page.check("#bf-compact")
    sync_api.expect(page.locator('#kinds input[value="ultra"]')).to_be_checked()


def test_each_step_is_a_column_the_model_steps_are_tinted_and_the_mouse_shows_what_a_column_needs(opened):
    _, _, page = opened
    own = lambda llm: [c["label"] for c in panel.COLUMNS if c["llm"] == llm]  # noqa: E731
    head = lambda q, col: page.locator(f'#t-{q}-queue th[data-col="{col}"]')  # noqa: E731
    sync_api.expect(page.locator("#t-extract-queue th[data-col]")).to_have_text(own(False))
    sync_api.expect(page.locator("#t-model-queue th[data-col]")).to_have_text(["Extraction", *own(True)])
    sync_api.expect(page.locator("#t-model-queue th.llm")).to_have_text(own(True))
    tab(page, "llm")
    head("model", "parts").hover()
    sync_api.expect(head("model", "outline")).to_have_class(re.compile(r"\bneed\b"))
    sync_api.expect(page.locator('#rows-model-queue td[data-col="outline"]').first).to_have_class(re.compile(r"\bneed\b"))
    sync_api.expect(head("model", "tag")).not_to_have_class(re.compile(r"\bneed\b"))
    page.hover('#rows-model-queue td[data-col="fixes"] >> nth=0')
    sync_api.expect(head("model", "extract")).to_have_class(re.compile(r"\bneed\b"))  # what it needs of the other queue is one column here
    sync_api.expect(head("model", "fixes")).to_have_class(re.compile(r"\bhere\b"))
    tab(page, "extract")
    page.hover('#rows-extract-done td[data-col="images"] >> nth=0')
    sync_api.expect(head("extract", "extracted")).to_have_class(re.compile(r"\bneed\b"))
    sync_api.expect(head("extract", "stream")).to_have_class(re.compile(r"\buse\b"))
    page.hover("h1")
    sync_api.expect(page.locator(".need")).to_have_count(0)


def test_a_book_is_done_in_each_queue_by_itself_and_picked_there_only(browser, place):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF one")
    put(place, "Bbb.pdf", b"%PDF two")
    put(place, "Ccc.pdf", b"%PDF three")
    s, _ = make(place, panel_password="a word", parts_model=MODEL, prices={MODEL: (0.05, 0.25)})
    s.control.ask("skip", ["ccc"], {"ccc"})
    s.once()
    s.choose({"parts_model": ""})
    s.task(["bbb"], "parts", MODEL)
    panel._steps[1] = None
    with shown(browser, s) as page:
        for where, names in (("extract-queue", []), ("extract-done", ["Aaa", "Bbb"]), ("extract-out", ["Ccc"]), ("model-queue", ["Bbb"]), ("model-done", []), ("model-none", ["Aaa", "Ccc"])):
            sync_api.expect(page.locator(f"#rows-{where} td.name b")).to_have_text(names)
            sync_api.expect(page.locator(f"#n-{where}")).to_have_text(str(len(names)))
        sync_api.expect(page.locator("#n-extract")).to_have_text("0 to do, 2 done")
        sync_api.expect(page.locator("#n-model")).to_have_text("1 to do, 0 done")
        page.check("#all-extract-done")
        sync_api.expect(page.locator("#picked-extract")).to_have_text("2 picked")
        tab(page, "llm")
        sync_api.expect(page.locator("#bulk-model")).to_be_hidden()


def test_the_picked_books_are_asked_every_task_at_one_model_after_a_yes_that_names_the_most_it_costs(opened):
    s, _, page = opened
    said = []
    page.on("dialog", lambda d: (said.append(d.message), d.accept()))
    tab(page, "llm")
    page.check("#all-model-queue")
    page.select_option("#level", MODEL)
    page.select_option("#ltasks", "*")
    page.click("#lgo")
    sync_api.expect(page.locator("#rows-model-queue")).to_contain_text("to be done again")
    assert s.control.picks == {b: {f: MODEL for f in service.FEATURES} for b in ("aaa", "bbb")}
    assert "for the outline, corrections, pictures, mechanics, rule parts, amounts, passages, terse lines, read again of 2 books" in said[0] and "At most $" in said[0] and "as batches" in said[0]
    page.select_option("#level", "-")
    page.select_option("#ltasks", "fixes")
    page.click("#lgo")
    for _ in range(50):
        if s.control.picks["aaa"]["fixes"] == "":
            break
        page.wait_for_timeout(100)
    assert "Ask nothing more for the corrections of 2 books" in said[-1]
    assert {b: p["fixes"] for b, p in s.control.picks.items()} == {"aaa": "", "bbb": ""} and s.control.picks["aaa"]["tag"] == MODEL


def test_a_pasted_key_offers_the_connection_it_looks_like_and_the_kind_says_what_it_offers(browser, place):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF one")
    s, _ = make(place, panel_password="a word")
    s.once()
    with shown(browser, s) as page:
        tab(page, "llm")
        page.locator("summary", has_text="Models and spending").click()
        page.select_option("#preset", label="Another OpenAI-compatible API")
        sync_api.expect(page.locator("#ckind")).to_contain_text("one request at a time")
        page.fill("#ckey", "sk-or-v1-0123456789")
        sync_api.expect(page.locator("#cguess")).to_contain_text("looks like one of OpenRouter's")
        page.get_by_role("button", name="Use OpenRouter").click()
        sync_api.expect(page.locator("#cname")).to_have_value("OpenRouter")
        sync_api.expect(page.locator("#curl")).to_have_value("https://openrouter.ai/api/v1")
        sync_api.expect(page.locator("#ckey")).to_have_value("sk-or-v1-0123456789")
        sync_api.expect(page.locator("#cguess")).to_be_empty()
        page.select_option("#preset", label="Anthropic, another account")
        sync_api.expect(page.locator("#ckind")).to_contain_text("as batches; its models take an effort (low, medium, high, xhigh, max), which the service does not send yet")


def test_a_build_is_deleted_and_the_finished_ones_cleared_after_a_yes_and_a_linked_file_says_where_it_is(opened):
    s, _, page = opened
    made = paths.exports_dir(s.root)
    made.mkdir(parents=True, exist_ok=True)
    for name in ("one-srd.md", "one-srd.json", "two-srd.md", "two-srd.json"):
        (made / name).write_text("x")
    s.builds.entries = [
        {"id": "one-srd", "kind": "srd", "books": ["aaa"], "state": "done", "why": "", "files": ["one-srd.md"]},
        {"id": "two-srd", "kind": "srd", "books": ["aaa"], "state": "stopped", "why": "", "files": ["two-srd.md"]},
        {"id": "wait-srd", "kind": "srd", "books": ["bbb"], "state": "waiting", "why": "", "files": []},
    ]
    shown = []
    panel.OPENER[0] = lambda p: shown.append(p) or True
    try:
        tab(page, "build")
        said = []
        page.on("dialog", lambda d: (said.append(d.message), d.dismiss() if len(said) == 1 else d.accept()))
        page.click('[aria-label="Delete build one-srd"]')
        page.wait_for_timeout(300)
        assert "and its 1 file(s)" in said[0] and "out folder stays" in said[0] and (made / "one-srd.md").exists(), "no is no"
        page.click('[aria-label="Delete build one-srd"]')
        sync_api.expect(page.locator("#builds")).not_to_contain_text("one-srd")
        assert not (made / "one-srd.md").exists() and not (made / "one-srd.json").exists()
        page.click('#builds [aria-label="Where is it: Markdown"]')
        sync_api.expect(page.locator("#toast")).to_contain_text("Opened in the file explorer")
        assert shown == [(made / "two-srd.md").resolve()], "a page open on the service's own machine opens it there"
        sync_api.expect(page.locator("#bclear")).to_have_text("Delete the finished and stopped builds (1)")
        page.click("#bclear")
        sync_api.expect(page.locator("#builds")).not_to_contain_text("two-srd")
        assert [b["id"] for b in s.builds.entries] == ["wait-srd"] and not (made / "two-srd.md").exists()
    finally:
        panel.OPENER[0] = None


def test_a_heading_sorts_its_own_table_and_is_remembered(browser, place):  # noqa: F811
    for name in ("Ccc", "Aaa", "Bbb"):
        put(place, f"{name}.pdf", f"%PDF {name}".encode())
    s, _ = make(place, panel_password="a word", parts_model=MODEL, prices={MODEL: (0.05, 0.25)})
    s.once()
    s.control.ask("order", ["bbb", "ccc", "aaa"], {"aaa", "bbb", "ccc"})
    s.task(["ccc"], "tag", MODEL)
    with shown(browser, s) as page:
        tab(page, "llm")
        books, head = page.locator("#rows-model-queue td.name b"), lambda by: page.locator(f'#t-model-queue th[data-by="{by}"]')
        sync_api.expect(books).to_have_text(["Bbb", "Ccc", "Aaa"])  # the order they are worked in
        sync_api.expect(head("#")).to_have_attribute("aria-sort", "ascending")
        sync_api.expect(page.locator('[aria-label="Up: Ccc"]')).to_have_count(1)
        head("book").get_by_role("button").click()
        sync_api.expect(books).to_have_text(["Aaa", "Bbb", "Ccc"])
        sync_api.expect(page.locator("#rows-model-queue td.place")).to_have_text(["3", "1", "2"])
        sync_api.expect(page.locator('[aria-label="Up: Ccc"]')).to_have_count(0)  # rows are moved only where they stand in the order worked in
        head("book").get_by_role("button").click()
        sync_api.expect(books).to_have_text(["Ccc", "Bbb", "Aaa"])
        sync_api.expect(head("book")).to_have_attribute("aria-sort", "descending")
        sync_api.expect(page.locator("#rows-extract-done td.name b")).to_have_text(["Aaa", "Bbb", "Ccc"])
        page.reload()
        sync_api.expect(books).to_have_text(["Ccc", "Bbb", "Aaa"])
        head("tag").get_by_role("button").click()
        sync_api.expect(books.first).to_have_text("Ccc")  # it waits; the others are off
        head("#").get_by_role("button").click()
        page.click('[aria-label="Up: Ccc"]')
        sync_api.expect(books).to_have_text(["Ccc", "Bbb", "Aaa"])
        assert s.control.first == ["ccc", "bbb", "aaa"]


def test_the_build_queue_has_its_own_done_and_sorts(opened):
    s, _, page = opened
    one = lambda name, state: {"id": f"{name}-srd", "kind": "srd", "books": ["aaa"], "state": state, "why": "", "files": []}  # noqa: E731
    s.builds.entries = [one("b", "done"), one("a", "done"), one("c", "done"), one("d", "waiting"), one("e", "stopped")]
    tab(page, "build")
    sync_api.expect(page.locator("#n-build")).to_have_text("1 to do, 3 done, 1 stopped")
    done = page.locator("#l-build-done td b")
    sync_api.expect(done).to_have_text(["c-srd", "a-srd", "b-srd"])  # the newest first
    sort = page.locator("#l-build-done").get_by_role("button", name="Build", exact=True)
    for wanted in (["a-srd", "b-srd", "c-srd"], ["c-srd", "b-srd", "a-srd"], ["c-srd", "a-srd", "b-srd"]):
        sort.click()
        sync_api.expect(done).to_have_text(wanted)
    sync_api.expect(page.locator("#l-build-queue td b")).to_have_text(["d-srd"])
    sync_api.expect(page.locator("#l-build-stopped td b")).to_have_text(["e-srd"])


def test_a_book_and_its_chapters_are_opened_from_the_lists_beside_the_page(opened):
    s, _, page = opened
    (paths.source_audit_dir(s.root, "bbb") / "page-0001.jpg").write_bytes(picture())
    said = [{"source": "bookmark", "title": t, "page": p, "level": level} for t, p, level in (("Opening", 1, 0), ("Tumbling", 3, 0), ("Vorls", 5, 1))]
    paths.navigation_path(s.root, "aaa").write_text(json.dumps({"version": 1, "contents": said, "index": []}), encoding="utf-8")
    tab(page, "inspect")
    here = page.locator("#ibooks [aria-current]")
    sync_api.expect(here).to_have_text("Aaa")
    chapters = page.locator("#itoc a")
    sync_api.expect(chapters).to_have_text(["Opening1", "Tumbling3", "Vorls5"])
    chapters.nth(1).click()
    sync_api.expect(page.locator("#ipage")).to_have_value("3")
    sync_api.expect(page.locator("#itoc [aria-current]")).to_have_text("Tumbling3")
    page.locator("#ibooks a", has_text="Bbb").click()
    sync_api.expect(here).to_have_text("Bbb")
    sync_api.expect(page.locator("#itoc")).to_contain_text("have not been read yet")
    page.locator("#ibooks a", has_text="Aaa").click()
    sync_api.expect(page.locator("#ipage")).to_have_value("3")  # back where it was left
    page.get_by_role("tab", name="Abbreviations").click()
    page.locator("#ibooks a", has_text="Bbb").click()
    sync_api.expect(page.locator('#iviews [aria-selected="true"]')).to_have_text("Abbreviations")
    page.fill("#ibfind", "aa")
    sync_api.expect(page.locator("#ibooks a")).to_have_text(["Aaa"])
    page.click("#ihide")
    sync_api.expect(page.locator("#iside")).to_be_hidden()
    page.reload()
    sync_api.expect(page.locator("#ihide")).to_have_attribute("aria-expanded", "false")


def test_the_arrow_keys_turn_the_page_but_not_while_typing(browser, place):  # noqa: F811
    s = book(place)
    for n in (1, 2, 3):
        (paths.source_audit_dir(s.root, "aaa") / f"page-{n:04}.jpg").write_bytes(picture())
        (paths.source_audit_dir(s.root, "aaa") / f"page-{n:04}.html").write_text("<!doctype html>", encoding="utf-8")
    with shown(browser, s) as page:
        page.evaluate("location.hash = 'inspect/aaa/1'")
        last = page.evaluate("fetch('/page/aaa/1').then(r => r.json()).then(d => d.pages)")
        assert last == 3
        sync_api.expect(page.locator("#iprev")).to_be_disabled()
        sync_api.expect(page.locator("#iof")).to_have_text(f"of {last}")
        page.keyboard.press("ArrowRight")
        sync_api.expect(page.locator("#ipage")).to_have_value("2")
        page.focus("#ibfind")
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(200)
        sync_api.expect(page.locator("#ipage")).to_have_value("2")
        page.fill("#ipage", str(last + 50))
        page.locator("#ipage").dispatch_event("change")
        sync_api.expect(page.locator("#inext")).to_be_disabled()
        assert page.evaluate("location.hash") == f"#inspect/aaa/{last}"


def test_a_colour_or_letter_size_is_written_only_in_the_list_of_values():
    """docs/STYLE-GUIDE.md: every value has one home."""
    style = panel.PAGE.split("<style>")[1].split("</style>")[0]
    values, rest = re.match(r"(?s)(.*?:root\{.*?\n\})(.*)", style).groups()
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|hsl)a?\(|font-size:\s*[\d.]", rest)
    named = set(re.findall(r"(--[\w-]+):", values))
    used = set(re.findall(r"var\((--[\w-]+)", panel.PAGE))
    assert used == named, f"named and not used, or used and not named: {sorted(used ^ named)}"


MEASURE = """() => {
  const canvas = new OffscreenCanvas(1, 1).getContext('2d', {willReadFrequently: true});
  const bright = layers => { canvas.clearRect(0, 0, 1, 1); for (const c of layers) { canvas.fillStyle = c; canvas.fillRect(0, 0, 1, 1); }
    const [r, g, b] = [...canvas.getImageData(0, 0, 1, 1).data].map(v => v / 255 <= .04045 ? v / 255 / 12.92 : ((v / 255 + .055) / 1.055) ** 2.4); return .2126 * r + .7152 * g + .0722 * b; };
  const shown = at => at.checkVisibility({opacityProperty: true, visibilityProperty: true}) && !at.closest(':disabled, iframe, .pane');
  const all = [...document.body.querySelectorAll('*')].filter(shown), name = at => `${at.tagName} ${at.id || at.getAttribute('aria-label') || at.textContent.trim().slice(0, 30)}`;
  const faint = all.filter(at => { if (![...at.childNodes].some(n => n.nodeType == 3 && n.textContent.trim())) return false;
    const behind = []; for (let up = at; up; up = up.parentElement) behind.unshift(getComputedStyle(up).backgroundColor);
    const [x, y] = [bright([...behind, getComputedStyle(at).color]), bright(behind)].sort((p, q) => q - p); return (x + .05) / (y + .05) < 4.5; });
  const small = all.filter(at => at.matches('button, select, summary, input:not([type=checkbox], [type=radio], [type=range])')).filter(at => { const b = at.getBoundingClientRect(); return Math.min(b.width, b.height) < 23.5; });
  const wide = all.filter(at => at.matches('.wide') && at.scrollWidth > at.clientWidth + 1);
  return {sideways: document.documentElement.scrollWidth > innerWidth, faint: faint.map(name), small: small.map(name), wide: wide.map(name), main: [...document.querySelectorAll('button.main')].filter(at => at.checkVisibility()).length};
}"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_tab_fits_the_smallest_screen_and_can_be_read_and_pressed(opened, scheme):
    s, c, page = opened
    c.fail["ocr"] = (service.EXIT_REFUSED, "REFUSED: the reader found nothing it could read on most of the pages")
    s.again("ocr", ["bbb"])
    s.once()
    s.control.names["bbb"] = "The Exceedingly Long and Thoroughly Annotated Compendium of Tumbling Vorls"
    s.builds.entries = [{"id": f"{x}-srd", "kind": "srd", "books": ["aaa", "bbb"], "state": x, "why": "a reason", "files": ["x.pdf"]} for x in ("waiting", "stopped", "done")]
    panel._steps[1] = None
    page.set_viewport_size({"width": 1366, "height": 768})
    page.emulate_media(color_scheme=scheme)
    page.reload()
    sync_api.expect(page.locator("#rows-extract-queue")).to_contain_text("found nothing it could read")
    for name in ("extract", "llm", "build", "inspect"):
        tab(page, name)
        page.wait_for_timeout(200)
        assert page.evaluate(MEASURE) == {"sideways": False, "faint": [], "small": [], "wide": [], "main": 1 if name in ("extract", "build") else 0}, name
