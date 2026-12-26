"""A second reading of a book's pages: what OCR reads off the page image (D113).

Docling reads a born-digital PDF from its text layer, so its words and the
text layer's are one witness and not two: a font that maps its letters to the
wrong code points, or a table drawn as a picture, is wrong or empty in both.
OCR reads the ink instead. It runs on the rendered page, outside Docling, so
the extraction, its block ids and everything stored against them stand
(D1's extraction is still the only source of ids and boxes).

What is stored is the reading and nothing made from it: one file a page, each
holding the lines the engine found with their boxes in page points (top
origin, as the extraction's) and the engine's score. `reading.json` beside
them says what was read and with what: the PDF's digest, the engine and its
version, its model files' digests, and the resolution. It names no
extraction. A reading belongs to the PDF, so extracting a book again costs no
second OCR run; `readings` compares a reading with the extraction of the day.

The text is the book's, purchaser's lines included, so it is written under the
data directory and nothing here prints it. The engine is imported when a page
is read, never when this module is.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from . import audit

if TYPE_CHECKING:
    from PIL.Image import Image

DPI = 200
"""Pixels per inch of the page image the engine reads."""

META = "reading.json"


class OcrError(ValueError):
    """The reading asked for cannot be made, or would mix two readings."""


@dataclass(frozen=True)
class Line:
    """One line of print as the engine read it."""

    box: audit.Box  # x0, top, x1, bottom in page points, top origin
    text: str
    score: float  # the engine's own, 0 to 1


class Engine(Protocol):
    """Anything that reads lines off a page image. Boxes are in pixels."""

    name: str
    models: Mapping[str, str]  # file name -> digest of its bytes

    def __call__(self, image: "Image") -> list[Line]: ...


CUDA = "CUDAExecutionProvider"

SMALL, MEDIUM = "small", "medium"
"""The sizes of model a page can be read with. RapidOCR carries the small one; the medium is fetched when it is first asked for."""

MEDIUM_FILES = {
    "det": ("PaddlePaddle/PP-OCRv6_medium_det_onnx", "61323801669c338b7891481ec7bac61ce31b576a", "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1"),
    "rec": ("PaddlePaddle/PP-OCRv6_medium_rec_onnx", "50c7eacafc52fa7bcf4194e8cd08e46f8558504b", "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba"),
}
"""Part -> (where it is published, the revision, the digest of its weights). Apache 2.0."""


def _medium() -> dict[str, Path]:
    """The medium models' files, fetched the first time, and the letters the second one writes, one a line."""
    import yaml
    from huggingface_hub import hf_hub_download

    out = {}
    for part, (repo, revision, digest) in MEDIUM_FILES.items():
        out[part] = Path(hf_hub_download(repo, "inference.onnx", revision=revision))
        if hashlib.sha256(out[part].read_bytes()).hexdigest() != digest:
            raise OcrError(f"{repo}: its weights are not the file this tool was tried with")
    repo, revision, _ = MEDIUM_FILES["rec"]
    told = Path(hf_hub_download(repo, "inference.yml", revision=revision))
    out["letters"] = told.with_name("letters.txt")
    letters = yaml.safe_load(told.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
    out["letters"].write_text("\n".join(letters), encoding="utf-8")
    return out


def _own_cores() -> int | None:
    """How many threads to ask for where the system says which cores are ours.

    Left to itself, ONNX Runtime asks for every core of the machine, and in a
    container that was given some of them it prints an error for each of the
    others. The count of cores cannot tell such a container from a machine:
    it is already the container's own. RapidOCR drops a number above it."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return min(len(os.sched_getaffinity(0)), os.cpu_count() or 1)


def _on_card(rapidocr, params: Mapping[str, object]) -> tuple:
    """The engine with its three models open, and what they run on."""
    engine = rapidocr.RapidOCR(params=params)
    parts = (engine._load_det_model, engine._load_cls_model, engine._load_rec_model)
    return engine, {part().session.session.get_providers()[0] for part in parts}


GIVE_UP = 3
"""Pages in a row the card may fail on before the run is refused: then it is the card and not the page."""


def _reason(error: BaseException) -> str:
    """Why ONNX Runtime stopped, out of an error that is a whole traceback. The end is kept, where it says so."""
    text = " ".join(str(error).split("Status Message:")[-1].split())
    return text if len(text) <= 200 else "\u2026" + text[-199:]


class Rapid:
    """RapidOCR with the models its package carries. The device is no part of
    the engine's name: the models are the same files on either.

    Asked for the card, it runs on the card or not at all. RapidOCR and ONNX
    Runtime both go on with the processor when a library is missing, and say
    so only in a log.

    A page the card fails on is read again with the models opened afresh,
    which gives back the memory they had taken, and then on the processor. It
    is counted in `on_processor`, and `GIVE_UP` of them in a row are refused
    (D169)."""

    def __init__(self, threads: int | None = None, cuda: bool = False, size: str = SMALL) -> None:
        import logging
        from importlib.metadata import version

        import rapidocr

        params = {"Global.log_level": "error"}
        threads = threads or _own_cores()
        if threads:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        fetched = _medium() if size == MEDIUM else {}
        if fetched:
            params |= {"Det.model_path": str(fetched["det"]), "Rec.model_path": str(fetched["rec"]), "Rec.rec_keys_path": str(fetched["letters"])}
        if cuda:
            import onnxruntime

            # NVIDIA's libraries come as Python packages, where the system's loader does not look.
            onnxruntime.preload_dlls()
            params["EngineConfig.onnxruntime.use_cuda"] = True
            # Lines differ in width, so nearly every batch has a new shape: the default tries every
            # convolution method on each, and grows its memory by doubling, which a small card has no room for.
            params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "HEURISTIC"
            params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kSameAsRequested"
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        self.on_processor = 0  # pages the card was asked for and did not read
        self._in_a_row = 0
        self._cuda, self._params, self._processor = cuda, params, None
        self._engine = self._open()
        self.name = f"rapidocr {version('rapidocr')}"
        folder = Path(rapidocr.__file__).parent / "models"
        self.models = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(folder.glob("*.onnx"))}
        if fetched:
            self.models = {n: d for n, d in self.models.items() if "_cls_" in n} | {f"medium_{part}": digest[:16] for part, (_, _, digest) in MEDIUM_FILES.items()}

    def _open(self):
        import rapidocr

        if not self._cuda:
            return rapidocr.RapidOCR(params=self._params)
        import onnxruntime

        # ONNX Runtime looks for CUDA as a plug-in before it takes the one it was built with, and warns that there is none.
        onnxruntime.set_default_logger_severity(3)
        try:
            engine, used = _on_card(rapidocr, self._params)
        finally:
            onnxruntime.set_default_logger_severity(2)
        if used != {CUDA}:
            _on_card(rapidocr, self._params)  # once more with its warnings, since what is missing is said in one
            raise OcrError(f"the card was asked for and ONNX Runtime would run on {', '.join(sorted(used - {CUDA}))}; deploy/check_card.py says what is missing")
        return engine

    def _read(self, pixels):
        """What the engine finds, by the way the class describes when it fails."""
        import gc

        import rapidocr
        from rapidocr.inference_engine.onnxruntime.main import ONNXRuntimeError

        why = ""
        for _ in range(2 if self._cuda else 1):
            try:
                if self._engine is None:
                    self._engine = self._open()
                found = self._engine(pixels)
                self._in_a_row = 0
                return found
            except ONNXRuntimeError as error:
                why = _reason(error)
            except Exception as error:
                if self._engine is not None:
                    raise
                why = _reason(error)  # the models could not be opened again
            if self._cuda:
                self._engine = None
                gc.collect()  # out of the handler, whose error holds the old models and their memory
        if not self._cuda:
            raise OcrError(f"OCR failed: {why}")
        self._in_a_row += 1
        if self._in_a_row >= GIVE_UP:
            raise OcrError(f"the card failed on {self._in_a_row} pages in a row: {why}")
        if self._processor is None:
            self._processor = rapidocr.RapidOCR(params={k: v for k, v in self._params.items() if "cuda" not in k})
        try:
            found = self._processor(pixels)
        except ONNXRuntimeError as error:
            raise OcrError(f"OCR failed on the card ({why}) and on the processor: {_reason(error)}") from None
        self.on_processor += 1
        return found

    def __call__(self, image: "Image") -> list[Line]:
        import numpy

        found = self._read(numpy.asarray(image)[:, :, ::-1])  # the engine takes blue first
        if found.boxes is None or found.txts is None:
            return []
        out = []
        for quad, text, score in zip(found.boxes, found.txts, found.scores):
            xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
            out.append(Line((min(xs), min(ys), max(xs), max(ys)), text, float(score)))
        return out


@dataclass(frozen=True)
class Reading:
    """A book's stored OCR: what made it, and the lines of each page read."""

    made_from: Mapping[str, object]
    sizes: Mapping[int, tuple[float, float]]
    lines: Mapping[int, tuple[Line, ...]]


@dataclass
class Run:
    """What one call read, for the report. Counts only."""

    read: list[int] = field(default_factory=list)
    kept: list[int] = field(default_factory=list)  # read by an earlier call and not again
    unusable: dict[int, str] = field(default_factory=dict)  # page -> why its coordinates cannot be compared
    lines: int = 0


def describe(pdf_path: Path, engine: Engine, dpi: int) -> dict[str, object]:
    """What a reading is made from. Two readings with the same description
    are one reading; any other pair is never mixed."""
    digest = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()
    return {"pdf_sha256": digest, "engine": engine.name, "models": dict(engine.models), "dpi": dpi}


def _page_file(out_dir: Path, page: int) -> Path:
    return out_dir / f"page-{page:04d}.json"


def _write(path: Path, data: object) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_book(
    pdf_path: Path,
    sizes: Mapping[int, tuple[float, float]],
    engine: Engine,
    out_dir: Path,
    *,
    pages: Iterable[int] | None = None,
    dpi: int = DPI,
    replace: bool = False,
    say: Callable[[int, int], None] | None = None,
) -> Run:
    """Read `pages` (every page of `sizes` when None) into `out_dir`.

    A page already stored is kept, so a stopped run goes on where it
    stopped. A folder that holds another reading (another PDF, engine, model
    file or resolution) is refused unless `replace`, which empties it first.
    A page whose own coordinates do not fit `sizes` is not read and is named:
    its lines could be compared with no block."""
    made_from = describe(pdf_path, engine, dpi)
    meta = out_dir / META
    if meta.exists():
        before = json.loads(meta.read_text(encoding="utf-8"))["made_from"]
        if before != made_from:
            if not replace:
                differs = ", ".join(sorted(k for k in {*before, *made_from} if before.get(k) != made_from.get(k)))
                raise OcrError(f"the stored reading was made from another {differs}; --replace reads the book again")
            for old in out_dir.glob("page-*.json"):
                old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(meta, {"made_from": made_from, "unusable": {}})

    run, scale = Run(), dpi / 72.0
    wanted = sorted(sizes) if pages is None else sorted(set(pages))
    strangers = [p for p in wanted if p not in sizes]
    if strangers:
        raise OcrError(f"{len(strangers)} page(s) asked for are not in the extraction, the first {strangers[0]}")
    pdf = audit._Pdf(pdf_path)
    try:
        for n, page in enumerate(wanted, 1):
            path = _page_file(out_dir, page)
            if path.exists():
                run.kept.append(page)
                continue
            why = "the PDF has no such page" if page > pdf.page_count else pdf.unusable(page, sizes[page])
            if why:
                run.unusable[page] = why
                continue
            try:
                found = engine(pdf.image(page, scale))
            except OcrError as error:
                raise OcrError(f"page {page}: {error}") from error
            rows = [[*(round(v / scale, 2) for v in line.box), line.text, round(line.score, 4)] for line in found]
            _write(path, {"page": page, "size": list(sizes[page]), "lines": rows})
            run.read.append(page)
            run.lines += len(rows)
            if say is not None:
                say(n, len(wanted))
    finally:
        pdf.close()
    _write(meta, {"made_from": made_from, "unusable": {str(p): why for p, why in run.unusable.items()}})
    return run


def finished(out_dir: Path, pages: Iterable[int]) -> bool:
    """Whether every one of `pages` was read, or was found unusable."""
    meta = out_dir / META
    if not meta.exists():
        return False
    unusable = json.loads(meta.read_text(encoding="utf-8")).get("unusable", {})
    return all(str(p) in unusable or _page_file(out_dir, p).exists() for p in pages)


def load(out_dir: Path) -> Reading | None:
    """The stored reading, or None when the book has none."""
    meta = out_dir / META
    if not meta.exists():
        return None
    sizes: dict[int, tuple[float, float]] = {}
    lines: dict[int, tuple[Line, ...]] = {}
    for path in sorted(out_dir.glob("page-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        page = int(data["page"])
        sizes[page] = (float(data["size"][0]), float(data["size"][1]))
        lines[page] = tuple(Line((r[0], r[1], r[2], r[3]), r[4], r[5]) for r in data["lines"])
    return Reading(json.loads(meta.read_text(encoding="utf-8"))["made_from"], sizes, lines)


@dataclass(frozen=True)
class Tally:
    """What can be counted of a reading with nothing to hold it against."""

    pages: int
    lines: int
    words: int
    known: int  # words of three letters or more that another book of the library prints too
    long: int  # words of three letters or more
    score: float


_WORD = re.compile(r"[^\W\d_]{3,}")


def vocabulary(texts: Iterable[str]) -> frozenset[str]:
    return frozenset(w for text in texts for w in _WORD.findall(text.lower()))


def tally(reading: Reading, pages: Iterable[int], known: frozenset[str]) -> Tally:
    lines = [line for p in sorted(set(pages)) for line in reading.lines.get(p, ())]
    long = [w for line in lines for w in _WORD.findall(line.text.lower())]
    return Tally(
        len({p for p in pages if p in reading.lines}), len(lines), sum(len(line.text.split()) for line in lines), sum(w in known for w in long), len(long),
        sum(line.score for line in lines) / len(lines) if lines else 0.0,
    )
