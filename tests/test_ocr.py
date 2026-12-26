from __future__ import annotations

import sys
import subprocess

import pytest
from synth import PAGE_H, PAGE_W

from ttrpg_extract import ocr


class FakeEngine:
    """Says what it was shown: one line the size of the image's top-left quarter."""

    name = "fake 1"

    def __init__(self, models=None):
        self.models = models or {"m.onnx": "aa"}
        self.seen = []

    def __call__(self, image):
        self.seen.append(image.size)
        w, h = image.size
        return [ocr.Line((0.0, 0.0, w / 2, h / 2), "Zorp", 0.91234567)]


@pytest.fixture
def pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pypdfium2")
    pytest.importorskip("PIL")
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=PAGE_W, height=PAGE_H).insert_text((72, 100), "Invented words")
    path = tmp_path / "book.pdf"
    doc.save(path)
    doc.close()
    return path


SIZES = {1: (PAGE_W, PAGE_H), 2: (PAGE_W, PAGE_H), 3: (PAGE_W + 40, PAGE_H)}


def test_a_page_is_read_once_in_page_points_and_a_page_that_does_not_fit_is_named(tmp_path, pdf):
    engine, out = FakeEngine(), tmp_path / "ocr"
    run = ocr.read_book(pdf, SIZES, engine, out, pages=[1], dpi=144)
    assert run.read == [1] and run.lines == 1 and engine.seen == [(round(PAGE_W * 2), round(PAGE_H * 2))]
    again = ocr.read_book(pdf, SIZES, engine, out, dpi=144)
    assert again.kept == [1] and again.read == [2] and list(again.unusable) == [3] and len(engine.seen) == 2
    stored = ocr.load(out)
    (line,) = stored.lines[1]
    assert line.box == pytest.approx((0, 0, PAGE_W / 2, PAGE_H / 2), abs=0.5) and line.text == "Zorp" and line.score == 0.9123
    assert sorted(stored.lines) == [1, 2] and stored.sizes[1] == (PAGE_W, PAGE_H)
    assert stored.made_from["engine"] == "fake 1" and stored.made_from["dpi"] == 144 and len(stored.made_from["pdf_sha256"]) == 64


def test_two_readings_are_never_mixed(tmp_path, pdf):
    out = tmp_path / "ocr"
    ocr.read_book(pdf, SIZES, FakeEngine(), out, pages=[1, 2])
    with pytest.raises(ocr.OcrError, match="another models"):
        ocr.read_book(pdf, SIZES, FakeEngine({"m.onnx": "bb"}), out, pages=[1])
    with pytest.raises(ocr.OcrError, match="another dpi"):
        ocr.read_book(pdf, SIZES, FakeEngine(), out, pages=[1], dpi=100)
    assert sorted(ocr.load(out).lines) == [1, 2], "a refused call changes nothing"
    ocr.read_book(pdf, SIZES, FakeEngine({"m.onnx": "bb"}), out, pages=[1], replace=True)
    assert sorted(ocr.load(out).lines) == [1], "the old pages went with the old reading"


def test_a_page_outside_the_extraction_is_refused_and_no_reading_is_none(tmp_path, pdf):
    with pytest.raises(ocr.OcrError, match="not in the extraction"):
        ocr.read_book(pdf, SIZES, FakeEngine(), tmp_path / "ocr", pages=[9])
    assert ocr.load(tmp_path / "nowhere") is None


def test_the_module_imports_without_the_engine():
    code = "import sys, ttrpg_extract.ocr, ttrpg_extract.readings; print(sorted({'rapidocr','onnxruntime','pypdfium2','numpy'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"


def test_the_card_is_used_or_refused_never_quietly_replaced():
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("rapidocr")
    if ocr.CUDA in ort.get_available_providers():
        pytest.skip("this machine has the CUDA build")
    with pytest.raises(ocr.OcrError, match="the card was asked for"):
        ocr.Rapid(cuda=True)


@pytest.mark.parametrize("own, counted, asked", [(3, 3, 3), (3, 8, 3), (4, 2, 2)])
def test_a_container_asks_for_its_own_cores_whatever_it_counts(monkeypatch, own, counted, asked):
    """In a container the count of cores is already the container's, so a comparison with it says nothing (D126)."""
    pytest.importorskip("rapidocr")
    monkeypatch.setattr(ocr.os, "sched_getaffinity", lambda _: set(range(own)), raising=False)
    monkeypatch.setattr(ocr.os, "cpu_count", lambda: counted)
    engine = ocr.Rapid()._engine
    options = engine._load_det_model().session.session.get_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (asked, 1)


def test_the_card_is_opened_quietly_and_its_failure_is_not(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    rapidocr = pytest.importorskip("rapidocr")
    level, opened = [2], []
    monkeypatch.setattr(ort, "set_default_logger_severity", lambda n: level.append(n))
    monkeypatch.setattr(ort, "preload_dlls", lambda: None)
    runs_on = [ocr.CUDA]
    monkeypatch.setattr(ocr, "_on_card", lambda *_: (opened.append(level[-1]), (None, set(runs_on)))[1])
    ocr.Rapid(cuda=True)
    assert opened == [3] and level[-1] == 2
    opened.clear()
    runs_on[:] = ["CPUExecutionProvider"]
    with pytest.raises(ocr.OcrError, match="the card was asked for"):
        ocr.Rapid(cuda=True)
    assert opened == [3, 2], "what is missing is said in a warning, so it is opened again with them"


def test_two_models_are_counted_side_by_side_by_the_words_the_library_knows():
    known = ocr.vocabulary(["Vorl and Quell", "the Brindle"])
    reading = ocr.Reading({}, {}, {1: (ocr.Line((0, 0, 1, 1), "Vorl qvell 12", 0.9), ocr.Line((0, 0, 1, 1), "the ab", 0.7)), 2: (ocr.Line((0, 0, 1, 1), "Quell", 1.0),)})
    assert ocr.tally(reading, [1, 3], known) == ocr.Tally(pages=1, lines=2, words=5, known=2, long=3, score=pytest.approx(0.8))


class _Card:
    """Stands for RapidOCR on the card: each engine opened answers with the next of `turns`, an error or a reading."""

    def __init__(self, monkeypatch, turns):
        rapidocr = pytest.importorskip("rapidocr")
        ort = pytest.importorskip("onnxruntime")
        from rapidocr.inference_engine.onnxruntime.main import ONNXRuntimeError

        self.opened, self.processor, turns = 0, 0, iter(turns)
        nothing = type("Found", (), {"boxes": None, "txts": None})()

        def read(_):
            if (turn := next(turns)) != "reads":
                raise ONNXRuntimeError(f"Traceback\n Fail: running Zorp node. Name:'Zorp' Status Message: {turn}")
            return nothing

        def on_card(*_):
            self.opened += 1
            return read, {ocr.CUDA}

        def on_processor(params):
            assert not any("cuda" in k for k in params)
            self.processor += 1
            return lambda _: nothing

        monkeypatch.setattr(ort, "preload_dlls", lambda: None)
        monkeypatch.setattr(ocr, "_on_card", on_card)
        monkeypatch.setattr(rapidocr, "RapidOCR", on_processor)
        self.engine = ocr.Rapid(cuda=True)

    def page(self):
        from PIL import Image

        return self.engine(Image.new("RGB", (8, 8)))


def test_a_page_the_card_fails_on_is_read_with_the_models_opened_again(monkeypatch):
    card = _Card(monkeypatch, ["no room", "reads", "reads"])
    card.page(), card.page()
    assert (card.opened, card.processor, card.engine.on_processor) == (2, 0, 0)


def test_a_page_the_card_cannot_read_goes_to_the_processor_and_the_next_to_the_card(monkeypatch):
    card = _Card(monkeypatch, ["no room", "no room", "reads", "no room", "no room", "no room", "no room", "reads"])
    for _ in range(5):
        card.page()
    assert card.engine.on_processor == 3 and card.processor == 1, "pages that were read between start the count again"


def test_a_card_that_fails_page_after_page_is_refused_with_its_reason(monkeypatch):
    card = _Card(monkeypatch, ["no room"] * 6)
    card.page(), card.page()
    with pytest.raises(ocr.OcrError, match="3 pages in a row: no room"):
        card.page()


def test_the_end_of_a_long_reason_is_kept():
    assert ocr._reason(ValueError("Name:'Zorp' Status Message: " + "where " * 90 + "no room for 9 bytes")).endswith("no room for 9 bytes")


def test_a_refusal_names_the_page(tmp_path, pdf):
    class Broken(FakeEngine):
        def __call__(self, image):
            raise ocr.OcrError("no room")

    with pytest.raises(ocr.OcrError, match="page 2: no room"):
        ocr.read_book(pdf, SIZES, Broken(), tmp_path / "ocr", pages=[2])
