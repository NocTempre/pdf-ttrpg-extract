"""The service's web page in a real browser, over made-up books. Skipped where Playwright or a browser is missing."""

from __future__ import annotations

import struct
import zlib

import pytest

from test_service import MODEL, make, place, put  # noqa: F401
from ttrpg_extract import panel, paths, service

sync_api = pytest.importorskip("playwright.sync_api")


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
    """(the service, its commands, the page), with two books done. Fails when the page's own script failed."""
    put(place, "Aaa.pdf", b"%PDF one")
    put(place, "Bbb.pdf", b"%PDF two")
    s, c = make(place, panel_password="a word", parts_model=MODEL, prices={MODEL: (0.05, 0.25)})
    s.once()
    audit = paths.source_audit_dir(s.root, "aaa")
    (audit / "page-0001.jpg").write_bytes(picture())
    (audit / "page-0001.html").write_text('<!doctype html><p id="said">A vorl, marked.</p><img id="pic" src="page-0001.jpg">', encoding="utf-8")
    (paths.source_dir(s.root, "aaa") / "aaa.md").write_text('<!-- {"kind": "text", "blocks": [{"id": "#/t/1", "page": 1}], "tags": ["reader:spoiler~run"]} -->\nThe third wall hides a vorl.\n', encoding="utf-8")
    server = panel.start(s, 0, "127.0.0.1")
    context = browser.new_context(http_credentials={"username": "me", "password": "a word"})
    page, wrong = context.new_page(), []
    page.on("pageerror", lambda error: wrong.append(str(error)))
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
    page.wait_for_selector("#rows tr")
    yield s, c, page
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
    page.select_option("#iright", "text")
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


def test_several_books_are_done_again_and_a_step_with_no_model_is_not(opened):
    s, _, page = opened
    asked = []
    page.on("dialog", lambda d: (asked.append(d.message), d.accept()))
    page.check("#every")
    page.select_option("#redo", "sort")
    sync_api.expect(page.locator("#sent")).to_contain_text("Pick a model")
    assert not asked and not s.control.redo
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
