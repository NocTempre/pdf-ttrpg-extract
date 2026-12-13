"""The service's web page in a real browser, over made-up books. Skipped where Playwright or a browser is missing."""

from __future__ import annotations

import contextlib
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_service import MODEL, make, place, put  # noqa: F401
from test_views import book
from ttrpg_extract import panel, paths, service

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


@contextlib.contextmanager
def shown(browser, s):
    """The service's page, open. Fails when the page's own script failed."""
    server = panel.start(s, 0, "127.0.0.1")
    context = browser.new_context(http_credentials={"username": "me", "password": "a word"})
    page, wrong = context.new_page(), []
    page.on("pageerror", lambda error: wrong.append(str(error)))
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    page.wait_for_selector("#rows tr")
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
    button = page.get_by_role("button", name="Read the pages again: aaa")
    page.once("dialog", lambda d: d.dismiss())
    button.click()
    assert not s.control.redo
    page.once("dialog", lambda d: d.accept())
    button.click()
    sync_api.expect(page.locator("#rows")).to_contain_text("to be done again")
    assert s.control.redo == {"aaa": ["ocr"]}


def test_several_books_are_done_again_and_a_paid_step_asks_which_model(opened):
    s, _, page = opened
    asked = []
    page.on("dialog", lambda d: (asked.append(d.message), d.accept()))
    page.check("#every")
    page.select_option("#redo", "sort")
    sync_api.expect(page.locator("#tname")).to_have_text("2 books")
    assert not asked and not s.control.redo
    page.click("#tasks form button")
    page.select_option("#redo", "all")
    sync_api.expect(page.locator("#rows")).to_contain_text("to be done again")
    assert "2 books" in asked[0] and s.control.redo == {"aaa": ["all"], "bbb": ["all"]}


def test_a_step_that_stopped_says_why_and_can_be_done_again(opened):
    s, c, page = opened
    c.fail["ocr"] = (service.EXIT_REFUSED, "REFUSED: no card")
    s.again("ocr", ["bbb"])
    s.once()
    sync_api.expect(page.locator("#rows")).to_contain_text("REFUSED: no card", timeout=10_000)
    sync_api.expect(page.get_by_role("button", name="Read the pages again: bbb")).to_be_visible()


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
    page.on("dialog", lambda d: (said.append(d.message), d.accept("The Vorl Book") if d.type == "prompt" else d.accept()))
    page.click('[aria-label="Rename aaa"]')
    sync_api.expect(page.locator("#rows")).to_contain_text("The Vorl Book")
    page.click('[aria-label="Models, stored runs and cancelling: aaa"]')
    sync_api.expect(page.locator("#tname")).to_have_text("The Vorl Book")
    page.select_option('[data-task="sort"]', MODEL)
    page.click('[data-task="sort"] + button')
    sync_api.expect(page.locator("#task")).to_contain_text("picked for this book")
    assert s.control.picks == {"aaa": {"sort": MODEL}} and "no limit is set" in said[-1]
    page.click('[data-task="sort"] ~ button:last-child')
    sync_api.expect(page.locator("#task")).to_contain_text("not asked for this book")
    assert s.control.picks == {"aaa": {"sort": ""}}
