"""The steps of a book, in one table (D176): what each is called, what it
needs and uses, which commands make it, when it is out of date, and what is
set aside when it is done again. The service takes a book through the table
(`Service.advance`, `_asks`) and the web page shows it.

A step made here is one or two commands (`Stage`), each with the test that
says whether what it left is there and newer than all it reads. A step a
model answers has no such test: an answer costs money, so it is asked for
again only by a person, and whether it can be used is `runs.look`'s to say.
Its other needs (page images, crops, the OCR) are checked more closely than
by a file's time, in `Service._fixes_lack` and `_depicts_lack`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from . import ocr, outline, paths, store, stream
from .outcomes import EXIT_GATE, EXIT_OK

_records: dict[Path, tuple[int, bool]] = {}


def newest(*files: Path) -> int:
    """When the newest of these was written; 0 when none is there."""
    return max((p.stat().st_mtime_ns for p in files if p.exists()), default=0)


@dataclass(frozen=True)
class At:
    """One book's place in the data directory."""

    root: Path
    book: str
    pdf: Path

    @cached_property
    def blocks(self) -> Path:
        return paths.blocks_path(self.root, self.book)

    @cached_property
    def profile(self) -> Path:
        return paths.profile_path(self.root, self.book)

    @cached_property
    def stream(self) -> Path:
        return paths.stream_dir(self.root, self.book)

    @cached_property
    def ocr(self) -> Path:
        return paths.ocr_dir(self.root, self.book)

    def outlines(self) -> list[Path]:
        home = paths.book_dir(self.root, self.book) / "outline" / outline.spec().version
        return sorted(home.glob("*/raw.jsonl")) if home.is_dir() else []

    def answers(self) -> list[Path]:
        """Collected answers of runs made by hand or by a later stage: `source` reads them all."""
        home = paths.book_dir(self.root, self.book)
        return [p for folder in ("tags", "audience", "parts", "ties", "sort", "srd") for p in (home / folder).rglob("*.json*") if p.name not in ("requests.jsonl", "batch.json", "answers.jsonl")] if home.is_dir() else []

    def crops_named(self) -> bool:
        """Whether the record of the drawn pages names their crops. A source
        drawn before it did is drawn again, once: a free step (D150, D153)."""
        drawn = paths.source_audit_record(self.root, self.book)
        when = newest(drawn)
        if _records.get(drawn, (0, False))[0] != when:
            held = store.read_json(drawn) if when else None
            _records[drawn] = when, isinstance(held, dict) and bool(held.get("crops"))
        return when > 0 and _records[drawn][1]


@dataclass(frozen=True)
class Stage:
    """One command of a step made here."""

    name: str
    reads: Callable[[At], int]  # the time of the newest thing it reads
    current: Callable[[At], bool]  # what it left is there and up to date
    words: Callable[[At, object], list[str]]  # the command's own arguments, by the settings
    fine: tuple[int, ...] = (EXIT_OK,)
    vital: bool = False  # the book goes no further without it
    ready: Callable[[At], bool] = lambda at: True  # what it cannot begin without is there


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    says: str
    needs: tuple[str, ...] = ()
    """It does not start without these."""
    uses: tuple[str, ...] = ()
    """Read when there; it runs without."""
    clears: tuple[str, ...] = ()
    """What of the book's folder is set aside when it is done again; nothing: a person cannot ask for that."""
    stages: tuple[Stage, ...] = ()
    made: Callable[[At], bool] | None = None  # whether it was ever made, for the page
    on: Callable[[object], bool] = lambda settings: True  # whether the settings ask for it
    early: bool = False  # made before a model is asked for anything
    # of a step a model answers:
    folder: str = ""  # of the book's folder, where its runs are kept
    name: str = ""  # in a sentence
    asks: str = ""  # said for a person who picks its model
    without: tuple[str, str, str] = ("", "", "")  # why a step that needs it waits: how it goes by it, its answers in a sentence, and what is said with none

    @property
    def llm(self) -> bool:
        return bool(self.folder)

    @property
    def commands(self) -> tuple[str, ...]:
        """The stages whose failures are its own."""
        return (self.key, f"{self.key}-collect", *(("requests",) if self.key == "tag" else ())) if self.llm else tuple(s.name for s in self.stages)

    @property
    def redo(self) -> str:
        return "all" if self.key == "extracted" else self.key if self.clears else ""


def _pdf(at: At, settings: object) -> list[str]:
    return ["--pdf", str(at.pdf)]


def _read_all(at: At) -> bool:
    return ocr.finished(at.ocr, store.load_blocks(at.root, at.book).page_sizes)


_text = lambda at: newest(at.blocks, at.profile)  # noqa: E731
_source = lambda at: newest(at.blocks, at.profile, *at.outlines(), *at.answers(), at.stream / "style.json")  # noqa: E731  # the stream says which tables and pictures the page prints turned (D131)
_navigation = lambda at: newest(at.blocks, at.profile, *at.outlines(), at.stream / "document.json")  # noqa: E731
_readings = lambda at: newest(at.blocks, at.profile, at.ocr / ocr.META)  # noqa: E731

TABLE: tuple[Step, ...] = (
    Step("extracted", "PDF extracted", "Docling's blocks and the book's profile: every later step reads them", clears=("",), early=True, made=lambda at: at.blocks.exists(), stages=(
        Stage("extract", lambda at: newest(at.pdf), lambda at: at.blocks.exists(), lambda at, s: [str(at.pdf), "--device", s.device], vital=True),
        Stage("profile", lambda at: newest(at.blocks), lambda at: at.profile.exists(), lambda at, s: [], vital=True))),
    # Without it a book's tables and pictures are read as the page stands, so the rest goes on without it.
    Step("stream", "PDF stream", "What the PDF itself holds: fonts, pictures, links, bookmarks", ("extracted",), clears=("stream",), early=True, made=lambda at: stream.finished(at.stream, at.blocks), stages=(
        Stage("stream", lambda at: newest(at.pdf, at.blocks), lambda at: stream.finished(at.stream, at.blocks), _pdf),)),
    Step("images", "Page images", "The source document and each page drawn with its tags; made again when an answer comes", ("extracted",), ("stream", "outline", "tag", "parts", "ties", "sort"), ("source/{book}.manifest.json",),
         made=lambda at: (paths.source_audit_dir(at.root, at.book) / "index.html").exists(), stages=(
        Stage("source", _source, lambda at: newest(paths.source_dir(at.root, at.book) / f"{at.book}.manifest.json") >= _source(at) and at.crops_named(), _pdf, fine=(EXIT_OK, EXIT_GATE), vital=True),)),
    # Without its OCR a book still has a source document, so the rest goes on.
    Step("ocr", "OCR", "A second reading of every page, from its picture", ("extracted",), clears=("ocr", "readings.json"), early=True, on=lambda s: s.ocr, made=lambda at: ocr.finished(at.ocr, ()), stages=(
        Stage("ocr", lambda at: newest(at.pdf, at.blocks), _read_all, lambda at, s: [*_pdf(at, s), "--device", s.ocr_device, *(["--threads", str(s.ocr_threads)] if s.ocr_threads else [])]),)),
    Step("readings", "OCR compared", "Where the OCR and the extraction disagree", ("extracted", "ocr"), on=lambda s: s.ocr, made=lambda at: paths.readings_path(at.root, at.book).exists(), stages=(
        Stage("readings", _readings, lambda at: newest(paths.readings_path(at.root, at.book)) >= _readings(at), lambda at, s: [], ready=lambda at: ocr.finished(at.ocr, ())),)),
    Step("abbreviations", "Abbreviations", "Each short form, and the page that says what it stands for", ("extracted",), made=lambda at: paths.abbreviations_path(at.root, at.book).exists(), stages=(
        Stage("abbreviations", _text, lambda at: newest(paths.abbreviations_path(at.root, at.book)) >= _text(at), lambda at, s: []),)),
    Step("navigation", "Contents and index", "The book's contents, bookmarks and index matched to its headings and blocks, with no model (D132)", ("extracted",), ("stream", "outline"), made=lambda at: paths.navigation_path(at.root, at.book).exists(), stages=(
        Stage("navigation", _navigation, lambda at: newest(paths.navigation_path(at.root, at.book)) >= _navigation(at), lambda at, s: []),)),
    Step("outline", "Outline", "Where each of the book's parts begins", ("extracted",), clears=("outline",), folder="outline", name="outline",
         asks="Where each book's parts begin", without=("it goes by the book's outline", "the one stored", "there is none")),
    Step("fixes", "Corrections", "Where the extraction, the OCR and the page image disagree, what the page prints; stored beside the extraction, not applied (R1)", ("extracted", "images", "ocr"), ("stream", "abbreviations", "navigation"), ("fixes",), folder="fixes", name="corrections",
         asks="Corrections: where the extraction, the OCR and the page image disagree, what the page prints (stored beside the extraction, not applied)"),
    Step("depicts", "Pictures", "What each picture shows, a creature, a map, a character, a diagram or an ornament, and short subject words; sent as its crop, only where OCR found no purchaser's line in it", ("extracted", "images", "ocr"), clears=("depicts",), folder="depicts", name="pictures",
         asks="Pictures: what each shows (a creature, a map, a character, a diagram, an ornament...) and short subject words, to search and filter them by"),
    Step("tag", "Mechanics", "Where each game mechanic is defined and used", ("extracted",), clears=("tags",), folder="tags", name="mechanics",
         asks="Game mechanics: where each is defined and used"),
    Step("parts", "Rule parts", "The parts of each rule", ("outline",), clears=("parts",), folder="parts", name="rule parts",
         asks="The parts of each rule"),
    Step("ties", "Amounts", "What each amount is of, and when it holds", ("outline",), clears=("ties",), folder="ties", name="amounts",
         asks="Amounts: what each is of, and when it holds"),
    Step("sort", "Passages", "What each passage is, and who may read it; the Builds tab needs it", ("outline",), clears=("sort",), folder="sort", name="passages",
         asks="What each passage is, and who may read it: anyone, the judge, or nobody before play, a spoiler (the Builds tab needs this)"),
    Step("compact", "Terse lines", "Each section's sentences said again in fewer words, each line citing them; the ultra-lite needs it (D148)", ("outline",), clears=("compact", "reread"), folder="compact", name="terse lines",
         asks="Terse lines: each section's sentences said again in fewer words, each line citing them (the ultra-lite needs this, D148)", without=("it reads the terse lines again", "those stored", "none are collected")),
    Step("reread", "Read again", "A second reading of the terse lines; a section prints in them only when it finds nothing lost (D148)", ("compact",), clears=("reread",), folder="reread", name="read again",
         asks="A second reading of the terse lines, naming what they lose; a section is printed in them only when read again with nothing lost"),
)
"""Every step, in the order of the page's columns. A step stands after what it
needs, but for the early ones, which the service makes before it asks a model."""

BY_KEY = {step.key: step for step in TABLE}
HERE = tuple(step for step in TABLE if not step.llm)
ASKED = tuple(step for step in TABLE if step.llm)


def forgets(step: Step) -> tuple[str, ...]:
    """The stages whose failures are forgotten when a step is done again: its
    own, and those of a step whose work is set aside with it, as the second
    reading of terse lines is and what was compared with an OCR."""
    also = [s for s in TABLE if s is not step and step.key in s.needs and (s.folder in step.clears if s.llm else step.key == "ocr")]
    return (*step.commands, *(name for s in also for name in s.commands))


def answers_needed(key: str) -> Iterable[Step]:
    """The steps of a model whose answers a step goes by, the first asked first."""
    for need in BY_KEY[key].needs:
        if BY_KEY[need].llm:
            yield from answers_needed(need)
            yield BY_KEY[need]


def later(step: Step, at: At) -> bool:
    """Whether a step that was made is made again on the book's next turn.
    Whether every page of an OCR was read is left out: that reads the whole
    extraction, and the page asks this of every book."""
    return step.key != "ocr" and any(stage.ready(at) and not stage.current(at) for stage in step.stages)
