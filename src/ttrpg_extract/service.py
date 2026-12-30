"""The pipeline run over a folder: PDFs in, each book moved along as far as it
can go without a person (D112).

The service adds no stage. It looks at what a book has on disk, names the
first stage whose output is missing or older than what it is made from, and
runs that command in a process of its own, as a person would. So it can be
stopped anywhere and started again, and a book half done by hand is gone on
with. What it keeps of its own is which PDF a book came from, what failed, and
what was spent.

A book waits, and the others go on, when:

- a stage refuses (exit 2) or fails: the reason is on the status page, and the
  stage is tried again when something it reads has changed, or with `--retry`;
- a model batch is out: it is asked about on each pass and collected when it
  has ended;
- a model stage has no room in the budget: the book goes on without it, and the
  stage runs, and everything after it again, once there is room.

Spending. Book text is sent to a model only when the settings name a model for
the stage and a limit in dollars, and the limit holds the most the batch could
cost beside everything already spent or out. With no limit nothing that has a
price is ever sent. The limit is the owner's go-ahead on spend: it is given in
the settings file or on the web page behind its password, and has no default.
A model the owner priced at nothing, on a connection they added (their own
machine, or a plan), needs no limit: picking it is the go-ahead (D127).
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import connections, copies, folders, naming, ocr, outline, paths, runs, store, stream, tagger
from .calibration import Calibration

HOME = "_service"
"""The service's own folder in the data directory. No book alias starts with '_'."""

TRIES = 3
"""Times a stage that crashed is run before the book waits for a person. A refusal is never retried as it is."""

CHARS_PER_TOKEN = 2.0
"""Characters a token is taken to hold when a batch is sized. Low on purpose: the size is a limit and not a guess."""

EXIT_OK, EXIT_REFUSED, EXIT_GATE = 0, 2, 3

ROOM = 2e9
"""Bytes kept free on the disk. No stage is started with less: a full disk stops more than this service."""


FEATURES = {
    "outline": "Where each book's parts begin",
    "fixes": "Corrections: where the extraction, the OCR and the page image disagree, what the page prints (stored beside the extraction, not applied)",
    "depicts": "Pictures: what each shows (a creature, a map, a character, a diagram, an ornament...) and short subject words, to search and filter them by",
    "tag": "Game mechanics: where each is defined and used",
    "parts": "The parts of each rule",
    "ties": "Amounts: what each is of, and when it holds",
    "sort": "What each passage is, and who may read it: anyone, the judge, or nobody before play, a spoiler (the Builds tab needs this)",
    "compact": "Terse lines: each section's sentences said again in fewer words, each line citing them (the ultra-lite needs this, D148)",
    "reread": "A second reading of the terse lines, naming what they lose; a section is printed in them only when read again with nothing lost",
}
"""What a model is asked, each by the command of that name, and said for a person."""

KEPT = (("outline", "outline"), ("fixes", "fixes"), ("depicts", "depicts"), ("tag", "tags"), ("parts", "parts"), ("ties", "ties"), ("sort", "sort"), ("compact", "compact"), ("reread", "reread"))
"""Each feature and the folder of a book its runs are kept in."""

PRICES = {"claude-haiku-5-5": (0.05, 0.25), "claude-sonnet-5-5": (1.0, 5.0), "claude-opus-5-5": (2.0, 10.0)}
"""Dollars a million tokens in and out at batch prices, as published on 2026-11-03. The settings' prices go before these."""

TAG_TOKENS = 10_000
"""Output cap of one tag request. The money put aside is sized on it; a page took about 650 in the runs so far."""

TURN = 600.0
"""Seconds a sweep gives to models that answer at once. The machine's own steps of the other books wait that long."""

SWEEP, POLL = 600.0, 300.0
"""Seconds between looks at what to send and collect while books are worked on, and between two questions about one batch."""


LACKS = {"fixes": "_fixes_lack", "depicts": "_depicts_lack"}
"""The model steps that read the book's folder beside the extraction (its OCR,
its pictures), each with what says what they still wait for. Each reads every
block, whatever the outline says, and is sent without one."""


REDO: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "all": (("",), ()),
    "images": (("source/{book}.manifest.json",), ("source",)),
    "stream": (("stream",), ("stream",)),
    "ocr": (("ocr", "readings.json"), ("ocr", "readings")),
    **{feature: ((folder,), (feature, f"{feature}-collect", *(("requests",) if feature == "tag" else ()))) for feature, folder in KEPT},
    "compact": (("compact", "reread"), ("compact", "compact-collect", "reread", "reread-collect")),  # a second reading is of the lines set aside
}
"""A step a person can have done again -> (what of the book's folder is set aside, the stages whose failures are forgotten). "all" is the whole folder and every failure."""


class ServiceError(ValueError):
    """The settings cannot be used, or another service holds the data directory."""


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """What the owner decides. Everything has a value that spends nothing."""

    device: str = "auto"  # where Docling runs
    ocr: bool = True
    ocr_threads: int = 0  # 0: the engine's own choice
    ocr_device: str = "cpu"
    outline_model: str = ""  # no model: the stage is left out
    fixes_model: str = ""
    depicts_model: str = ""
    tag_model: str = ""
    parts_model: str = ""
    ties_model: str = ""
    sort_model: str = ""
    compact_model: str = ""
    reread_model: str = ""
    limit_usd: float = 0.0  # all spending, ever, of this data directory; 0: no check (D129)
    book_limit_usd: float = 0.0  # of one book; 0: only the limit above
    prices: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # model -> dollars a million tokens, in and out
    aliases: Mapping[str, str] = field(default_factory=dict)  # file name -> the book's short name
    folder_in: Path | None = None  # where PDFs are put, when it is not the inbox itself
    folder_out: Path | None = None  # where finished books are copied to
    out_seen_as: str = ""  # the 'out' folder as the owner's own machine names it (a share), for the page's "where is it" (D154)
    panel_port: int = 0  # the web page; 0: none
    panel_password: str = field(default="", repr=False)  # without one the page cannot change models or money
    api_key: str = field(default="", repr=False)  # given to the stages that ask a model, and never printed
    connections: Mapping[str, connections.Connection] = field(default_factory=dict, repr=False)  # the accounts and servers entered on the web page

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ServiceError(f"device is {self.device!r}; it is one of auto, cpu, cuda, mps")
        if self.ocr_device not in ("cpu", "cuda"):
            raise ServiceError(f"ocr_device is {self.ocr_device!r}; it is cpu or cuda")
        if self.limit_usd < 0 or self.book_limit_usd < 0:
            raise ServiceError("a limit in dollars is below zero")
        for model in (self.model(feature) for feature in FEATURES):
            if model and self.limit_usd and self.price(model) is None:
                raise ServiceError(f"no price is given for {model}: a batch of it cannot be held to the limit")
        for name, folder in (("in", self.folder_in), ("out", self.folder_out)):
            if folder is not None and not folder.is_absolute():
                raise ServiceError(f"the {name!r} folder is given as {str(folder)!r}: write the whole path, as the machine the service runs on sees it")
        if self.folder_in and self.folder_out and (self.folder_in.is_relative_to(self.folder_out) or self.folder_out.is_relative_to(self.folder_in)):
            raise ServiceError("the 'in' and 'out' folders may not hold one another: a PDF made by the service would come back in as a book")
        for name, alias in self.aliases.items():
            try:
                paths.check_alias(alias)
            except ValueError as error:
                raise ServiceError(f"the short name given for {name!r} cannot be used: {error}") from error


    def model(self, feature: str) -> str:
        """The model asked for a feature; '': the feature is off."""
        return getattr(self, f"{feature}_model")

    def price(self, model: str) -> tuple[float, float] | None:
        """Dollars a million tokens in and out, of a model or of a `connection::model`."""
        at, name = connections.split(model)
        c = self.connections.get(at)
        if c is not None and name in c.models:
            return c.models[name]
        if at != connections.ANTHROPIC and (c is None or c.kind != connections.ANTHROPIC):
            return None
        return self.prices.get(name) or PRICES.get(name)

    def free(self, model: str) -> bool:
        """Whether the owner says an answer of it costs nothing: their own machine, or a plan."""
        return bool(model) and self.price(model) == (0.0, 0.0)


CHOICES = ("limit_usd", "book_limit_usd", *(f"{feature}_model" for feature in FEATURES))
"""The settings the web page can change."""

_KEYS = {
    "": {"device", "ocr", "ocr_threads", "ocr_device"},
    "models": set(FEATURES),
    "budget": {"limit_usd", "book_limit_usd"},
    "folders": {"in", "out"},
    "api": {"key"},
    "panel": {"port", "password"},
    "prices": None,
    "aliases": None,
}


def read_settings(path: Path | None) -> Settings:
    """The settings file (TOML), or the settings that spend nothing when None.
    A key it does not know is refused: a misspelt limit must not read as none."""
    if path is None:
        return Settings()
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ServiceError(f"the settings file cannot be read: {error}") from error
    top = {k: v for k, v in data.items() if not isinstance(v, dict)}
    for section, given in {"": top, **{k: v for k, v in data.items() if isinstance(v, dict)}}.items():
        if section not in _KEYS:
            raise ServiceError(f"the settings hold a section [{section}] that means nothing here")
        known = _KEYS[section]
        strange = sorted(set(given) - known) if known is not None else []
        if strange:
            raise ServiceError(f"the settings hold {strange[0]!r}" + (f" in [{section}]" if section else "") + ", which means nothing here")
    prices = {}
    for model, price in data.get("prices", {}).items():
        if not isinstance(price, dict) or set(price) != {"input", "output"} or min(price.values()) < 0:
            raise ServiceError(f"the price of {model!r} is written {{ input = dollars, output = dollars }}, a million tokens")
        prices[model] = (float(price["input"]), float(price["output"]))
    budget, places = data.get("budget", {}), data.get("folders", {})
    return Settings(
        device=str(top.get("device", "auto")),
        ocr=bool(top.get("ocr", True)),
        ocr_threads=int(top.get("ocr_threads", 0)),
        ocr_device=str(top.get("ocr_device", "cpu")),
        **{f"{feature}_model": str(data.get("models", {}).get(feature, "")) for feature in FEATURES},
        limit_usd=float(budget.get("limit_usd", 0.0)),
        book_limit_usd=float(budget.get("book_limit_usd", 0.0)),
        prices=prices,
        aliases={str(k): str(v) for k, v in data.get("aliases", {}).items()},
        folder_in=Path(places["in"]) if places.get("in") else None,
        folder_out=Path(places["out"]) if places.get("out") else None,
        out_seen_as=str(places.get("out_seen_as", "")),
        panel_port=int(data.get("panel", {}).get("port", 0)),
        panel_password=str(data.get("panel", {}).get("password", "")),
        api_key=str(data.get("api", {}).get("key", "")).strip(),
    )


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------


class Purse:
    """Every batch the service sent, at the most it could cost until it is
    collected and at what it did cost after. One line is appended per event,
    and the line of a batch is written before the batch is sent: a service
    stopped between the two counts money it did not spend, never the reverse."""

    def __init__(self, path: Path, settings: Settings) -> None:
        self.path, self.settings = path, settings

    def rows(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                out.setdefault(row["id"], {}).update(row)
        return out

    def _add(self, row: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")

    @staticmethod
    def _cost(row: Mapping[str, object]) -> float:
        return float(row["usd"] if "usd" in row else row["at_most_usd"])  # type: ignore[arg-type]

    def held(self, book: str | None = None) -> float:
        """Dollars spent and out, of one book or of all."""
        return sum(self._cost(r) for r in self.rows().values() if book in (None, r["book"]))

    def at_most(self, model: str, size: Mapping[str, int], max_tokens: int) -> float:
        into, out = self.settings.price(model) or (0.0, 0.0)
        return ((size["total_chars"] / CHARS_PER_TOKEN + size.get("image_tokens", 0)) * into + size["requests"] * max_tokens * out) / 1e6

    def why_not(self, book: str, model: str, usd: float) -> str:
        """Why a batch of at most `usd` may not be sent, or ''. A limit of 0
        is no limit (D129): naming the model for the step is the go-ahead."""
        if self.settings.free(model):
            return ""
        left = self.settings.limit_usd - self.held()
        if self.settings.limit_usd and usd > left:
            return f"the batch could cost ${usd:.2f} and ${max(left, 0):.2f} of the ${self.settings.limit_usd:.2f} limit is left"
        if self.settings.book_limit_usd and usd > self.settings.book_limit_usd - self.held(book):
            return f"the batch could cost ${usd:.2f} and the limit for one book is ${self.settings.book_limit_usd:.2f}"
        return ""

    def reserve(self, ident: str, book: str, stage: str, model: str, usd: float) -> None:
        self._add({"id": ident, "book": book, "stage": stage, "model": model, "at_most_usd": round(usd, 6)})

    def cost(self, model: str, usage: Mapping[str, int]) -> float:
        into, out = self.settings.price(model) or (0.0, 0.0)
        # Writing a cache costs at most twice the plain price; reading one is counted at the plain price.
        read = usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0) + 2 * usage.get("cache_creation_input_tokens", 0)
        return round((read * into + usage.get("output_tokens", 0) * out) / 1e6, 6)

    def settle(self, ident: str, usage: Mapping[str, int] | None, again: bool = False) -> None:
        """Put what a collected batch cost in place of the most it could.
        Without its token counts the most it could cost stands. `again`: a run
        taken up after it was counted, whose token counts are of all of it."""
        row = self.rows().get(ident)
        if row is None or "usd" in row and not again or not usage:
            return
        known = self.settings.price(str(row["model"])) is not None
        self._add({"id": ident, "usd": self.cost(str(row["model"]), usage) if known else row["at_most_usd"]})

    def close(self, ident: str) -> None:
        """Count a batch at the most it could cost: it may have been billed, and its answers cannot be had."""
        row = self.rows().get(ident)
        if row is not None and "usd" not in row:
            self._add({"id": ident, "usd": row["at_most_usd"]})

    def release(self, ident: str) -> None:
        """The batch was not sent."""
        self._add({"id": ident, "usd": 0.0})


# --------------------------------------------------------------------------
# Books
# --------------------------------------------------------------------------


@dataclass
class Book:
    alias: str
    pdf: Path
    state: str = ""  # what it is doing or waiting for, for the status page
    waits: bool = False  # nothing can be done for it on this pass
    needs_you: str = ""  # why a person has to look
    notes: list[str] = field(default_factory=list)


def short_name(file_name: str) -> str:
    """A book alias made from a file's name."""
    plain = re.sub(r"[^a-z0-9]+", "-", Path(file_name).stem.lower()).strip("-")
    return plain[:32].strip("-") or "book"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Register:
    """Which PDF each book came from: file digest -> book. A book is its PDF's
    bytes, so a file renamed is the same book, and a second copy is refused as one."""

    def __init__(self, root: Path) -> None:
        self.root, self.path = root, root / HOME / "books.json"
        self.origins: dict[str, tuple] = {}
        self.books: dict[str, dict] = store.read_json(self.path) if self.path.exists() else {}  # type: ignore[assignment]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        store.write_json(self.path, self.books)

    def _origin(self, folder: Path) -> tuple[str, int | None]:
        """(file name, the low 64 bits of the file's SHA-256) as Docling stored them with a book's extraction."""
        path = paths.docling_json_path(self.root, folder.name)
        mark = path.stat().st_mtime_ns
        if self.origins.get(folder.name, (0,))[0] != mark:
            origin = store.read_json(path).get("origin") or {}  # type: ignore[union-attr]
            self.origins[folder.name] = (mark, str(origin.get("filename") or ""), origin.get("binary_hash"))
        return self.origins[folder.name][1:]

    def _adopted(self, pdf: Path, digest: str, taken: set[str]) -> str | None:
        """A book extracted before the service came: from a file of these very
        bytes, whatever its name is now. Only an extraction that holds no hash
        is known by its file's name with this many pages and this title."""
        from . import extract

        found, low = [], int(digest, 16) & 0xFFFFFFFFFFFFFFFF
        for folder in sorted(p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("_")) if self.root.is_dir() else ():
            if folder.name in taken or not paths.docling_json_path(self.root, folder.name).exists():
                continue
            name, held = self._origin(folder)
            if held == low:
                return folder.name
            if held is None and name == pdf.name:
                found.append(folder.name)
        if not found:
            return None
        mark = extract.fingerprint(pdf)
        same = [a for a in found if store.load_blocks(self.root, a).fingerprint == mark]
        return same[0] if len(same) == 1 else None

    def known(self) -> dict[tuple[str, int, int], str]:
        """(path, size, time) of every file hashed so far -> its digest."""
        return {tuple(m): d for d, b in self.books.items() for m in ([b["path"], b["size"], b["mtime"]], *b.get("also", ()), *b.get("variants", ()))}

    def entry(self, alias: str) -> dict:
        """What the register holds of a book; {} when it holds nothing."""
        return next((b for b in self.books.values() if b.get("alias") == alias), {})

    def titled(self, alias: str) -> None:
        """Keep the title a book's PDF gives, read once (`stream.file_title`),
        for a book registered before titles were kept."""
        entry = self.entry(alias)
        if entry and "title" not in entry and Path(entry["path"]).is_file():
            entry["title"] = stream.file_title(Path(entry["path"]))
            self._save()

    def title(self, alias: str) -> str:
        """The title the book's PDF gave when it was registered; ''. Only read here, so the page may ask it."""
        return next((str(b.get("title") or "") for b in list(self.books.values()) if b.get("alias") == alias), "")

    def how(self, pdf: Path) -> str:
        """`watermark` when the file is another copy of a book's document whose bytes differ; `copy` otherwise."""
        stat = pdf.stat()
        mark = [str(pdf), stat.st_size, stat.st_mtime_ns]
        return "watermark" if any(mark in b.get("variants", ()) for b in self.books.values()) else "copy"

    def _words(self, entry: dict) -> list[str] | None:
        """The page digests of a registered file (`copies.fingerprint`), worked out once and kept."""
        if "words" not in entry:
            if not Path(entry["path"]).is_file():
                return None
            entry["words"] = copies.fingerprint(copies.page_lines(Path(entry["path"])))
            self._save()
        return entry["words"]

    def _same_document(self, pdf: Path, mark: tuple, digest: str) -> tuple[str | None, list | None, list[str] | None]:
        """(the book this file is another copy of, or None; [book, pages that
        differ, pages] when it is another version of one; its page digests)."""
        words = copies.fingerprint(copies.page_lines(pdf))
        if words is None:
            return None, None, None
        version = None
        for entry in list(self.books.values()):
            if "pages" not in entry and Path(entry["path"]).is_file():
                theirs = self._words(entry)
                entry["pages"] = len(theirs) if theirs else 0
            if not entry.get("pages") or abs(entry["pages"] - len(words)) * 2 > max(entry["pages"], len(words)):
                continue
            theirs = self._words(entry)
            if not theirs:
                continue
            how, differ = copies.compare(words, theirs)
            if how == copies.SAME:
                if not Path(entry["path"]).is_file():
                    raise ServiceError(f"the same document as {entry['alias']}, with another watermark, whose own file is gone; put that file back, or take this one away")
                entry["variants"] = [m for m in entry.get("variants", ()) if m[0] != mark[0]] + [list(mark)]
                self._save()
                return entry["alias"], None, words
            if how == copies.VERSION and (version is None or differ < version[1]):
                version = [entry["alias"], differ, max(len(words), len(theirs))]
        return None, version, words

    def alias(self, pdf: Path, aliases: Mapping[str, str]) -> str:
        stat = pdf.stat()
        mark = (str(pdf), stat.st_size, stat.st_mtime_ns)
        seen = self.known().get(mark)
        if seen is not None:
            return self.books[seen]["alias"]  # not hashed again on every pass
        digest = _sha(pdf)
        before = self.books.get(digest)
        if before is not None:
            if Path(before["path"]).exists():
                before["also"] = [m for m in before.get("also", ()) if m[0] != mark[0]] + [list(mark)]
            else:
                self.books[digest] = {"alias": before["alias"], "path": mark[0], "size": mark[1], "mtime": mark[2]}
            self._save()
            return before["alias"]
        same, version, words = self._same_document(pdf, mark, digest)
        if same is not None:
            return same
        taken = {b["alias"] for b in self.books.values()}
        named = aliases.get(pdf.name)
        known = None if named else self._adopted(pdf, digest, taken)
        alias = named or known or short_name(pdf.name)
        # A folder of this name that was not recognised as this file's book is another book, whatever the file is called.
        if named is None and alias != known and (alias in taken or paths.blocks_path(self.root, alias).exists()):
            alias = f"{alias[:25].strip('-')}-{digest[:6]}"
        if alias in taken:
            raise ServiceError(f"the short name {alias!r} is given to two different files")
        self.books[digest] = {"alias": alias, "path": mark[0], "size": mark[1], "mtime": mark[2], "words": words, "pages": len(words or ()), "title": stream.file_title(pdf)}
        if version is not None:
            self.books[digest]["version_of"] = version
        self._save()
        return alias


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


def _mtime(*files: Path) -> int:
    return max((p.stat().st_mtime_ns for p in files if p.exists()), default=0)


_turns = runs.turns


class CutShort(Exception):
    """A person stopped the stage that ran. It is not a failure, and what it had stored is kept."""


class Control:
    """What a person asked for on the web page. Kept in a file, so a restart keeps it."""

    def __init__(self, path: Path) -> None:
        self.path, self.lock, self.wake = path, threading.Lock(), threading.Event()
        kept: dict = store.read_json(path) if path.exists() else {}  # type: ignore[assignment]
        self.paused = bool(kept.get("paused"))
        self.skip: set[str] = set(kept.get("skip", ()))
        self.first: list[str] = list(kept.get("first", ()))
        self.hold = bool(kept.get("hold"))  # a book not seen before waits until it is added to the queue
        self.seen: set[str] = set(kept.get("seen", ()))
        self.again: set[str] = set()
        self.redo: dict[str, list[str]] = dict(kept.get("redo", {}))  # book -> the steps to be done again from nothing
        self.picks: dict[str, dict[str, str]] = dict(kept.get("picks", {}))  # book -> task -> the model for it there; "": not asked there
        self.use: dict[str, dict[str, str]] = dict(kept.get("use", {}))  # book -> task -> the stored run to be put in use
        self.cancelled: list[list[str]] = list(kept.get("cancelled", ()))  # [book, task] whose batch was cancelled and is not back yet
        self.names: dict[str, str] = dict(kept.get("names", {}))  # book -> the name a person gave it
        self.codes: dict[str, str] = dict(kept.get("codes", {}))  # book -> the code a person gave it, such as a product code (D135)
        self.kept_copies: set[str] = set(kept.get("kept_copies", ()))  # second copies a person keeps in the inbox, not shown as refused (D136)

    def ask(self, action: str, books: str | Sequence[str], known: set[str], step: str = "") -> None:
        """Take one request, for one book or several. `known`: the books there are."""
        wanted = list(dict.fromkeys([books] if isinstance(books, str) and books else books or ()))
        if not all(isinstance(b, str) and b and b in known for b in wanted):
            raise ValueError("no such book")
        if not wanted and action in ("first", "skip", "include", "order", "redo"):
            raise ValueError("no book is named")
        with self.lock:
            if action in ("pause", "resume"):
                self.paused = action == "pause"
            elif action in ("hold", "flow"):
                self.hold = action == "hold"
            elif action == "retry":
                self.again |= set(wanted) or known
            elif action == "redo":
                if step not in REDO:
                    raise ValueError("no such step")
                for book in wanted:
                    self.redo[book] = sorted({*self.redo.get(book, ()), step})
                self.again |= set(wanted)
            elif action == "first":
                self.first = [*wanted, *(b for b in self.first if b not in wanted)]
            elif action == "order":
                self.first = wanted
            elif action == "skip":
                self.skip |= set(wanted)
            elif action == "include":
                self.skip -= set(wanted)
            else:
                raise ValueError("no such action")
            self._save()
        self.wake.set()

    def change(self, what: Callable[[], object]) -> None:
        """Change what is kept, and store it."""
        with self.lock:
            what()
            self._save()
        self.wake.set()

    def meet(self, books: Sequence[str]) -> None:
        """Books found in the inbox. While new books are held, one not seen before is left out until it is added."""
        with self.lock:
            new = set(books) - self.seen
            if new:
                self.seen |= new
                if self.hold:
                    self.skip |= new
                self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        store.write_json(self.path, {"paused": self.paused, "hold": self.hold, "skip": sorted(self.skip), "first": self.first, "seen": sorted(self.seen), "redo": self.redo, "picks": self.picks, "use": self.use, "cancelled": self.cancelled, "names": self.names, "codes": self.codes, "kept_copies": sorted(self.kept_copies)})

    def take(self, left: list[Book]) -> Book:
        """The book to do next, out of those left."""
        with self.lock:
            at = {b.alias: i for i, b in enumerate(left)}
            return left.pop(next((at[a] for a in self.first if a in at), 0))

    def cleared(self, book: str) -> None:
        with self.lock:
            self.redo.pop(book, None)
            self._save()

    def finished(self, book: str, done: bool) -> None:
        """The book had its turn. Only a book that is done gives up its place."""
        with self.lock:
            self.again.discard(book)
            if done and book in self.first:
                self.first.remove(book)
                self._save()


Runner = Callable[[str, str, Sequence[str]], int]
"""(book, stage, the command's arguments) -> its exit code."""


PREVIEW_NAME = "build-tab"
"""The folder under a book's srd/preview the Builds tab's preview is drawn in."""
PREVIEW_SECONDS = 300
"""A preview is stopped when it takes longer."""


class Service:
    """One pass over the inbox, and what is needed to make the next."""

    def __init__(
        self,
        root: Path,
        inbox: Path,
        settings: Settings,
        *,
        run: Runner | None = None,
        sleep: Callable[[float], None] = time.sleep,
        settle_seconds: float = 5.0,
        say: Callable[[str], None] = lambda line: print(line, flush=True),
    ) -> None:
        self.root, self.inbox, self.settings = root, inbox, settings
        self.run = run or self._command
        self.sleep, self.settle_seconds, self.say = sleep, settle_seconds, lambda line: (self.lines.append((time.time(), line)), say(line))[1]
        self.lines: deque[tuple[float, str]] = deque(maxlen=200)
        self.control = Control(root / HOME / "control.json")
        self.now: dict = {}  # the stage that runs: book, stage, since
        self.builds_path = self.root / "_service" / "builds.json"
        self.builds: list[dict] = store.read_json(self.builds_path) if self.builds_path.exists() else []  # type: ignore[assignment]
        self.saved_path = self.root / "_service" / "saved-settings.json"
        self.saved: dict[str, dict] = {n: self._kept(v) for n, v in (store.read_json(self.saved_path) if self.saved_path.exists() else {}).items()}  # type: ignore[union-attr]
        self.process: subprocess.Popen | None = None
        self.show = self._show  # draws a preview, apart from the step that runs (D147)
        self._previewing = threading.Lock()
        self.cutting = False
        self.twins: list[tuple[str, str, str, str]] = []  # files refused: name, the book they are, the book's own file, `copy` or `watermark` (D136)
        self.books: list[Book] = []
        self.before: dict[str, str] = {}  # how far each book was on the pass before
        self.needs: dict[str, str] = {}
        self.sizes: dict[tuple[str, str, int], tuple[dict[str, int], int]] = {}
        self.polled: dict[Path, float] = {}
        self.looked: dict[tuple, str] = {}  # a run and the times of its files -> why it cannot be used
        self.extractions: dict[str, tuple[int, str]] = {}  # book -> the time of its blocks, and the extraction they are
        self.poll_every, self.swept = POLL, 0.0
        self.answers = {feature: [0, 0] for feature in FEATURES}  # books answered, books whose batch is out
        self.from_file = {key: getattr(settings, key) for key in CHOICES}
        self.choices: dict[str, object] = {}
        self.register = Register(root)
        self.purse = Purse(root / HOME / "spend.jsonl", settings)
        self.connections_path = paths.connections_file()
        if self.connections_path.resolve().is_relative_to(root.resolve()):
            raise ServiceError("the file of connections holds keys and may not lie in the data directory, which others may read")
        try:
            self.settings = self.purse.settings = replace(settings, connections=connections.load(self.connections_path))
        except connections.ConnectionsError as error:
            self.say(str(error))
        self.turn_until, self.more = 0.0, False  # models that answer at once are asked until then on this sweep; whether one has more to answer
        self._kept_choices()
        self.retry = False
        for name, folder in (("in", settings.folder_in), ("out", settings.folder_out)):
            if folder is None:
                continue
            for own in (root, inbox):
                if folder.resolve().is_relative_to(own.resolve()) or own.resolve().is_relative_to(folder.resolve()):
                    raise ServiceError(f"the {name!r} folder {folder} and the service's own folder {own} may not hold one another")
        if settings.folder_out is not None:
            paths.data_dir(settings.folder_out)  # book text never goes into the repository
        self.inward = folders.Inward(settings.folder_in, inbox) if settings.folder_in else None
        self.outward = folders.Outward(root, settings.folder_out, root / HOME / "sent.json") if settings.folder_out else None
        self.away: dict[str, str] = {}  # what is wrong with the two folders, for the status page
        self.titles: dict[str, tuple[float, str]] = {}
        if n := runs.adopt(root, KEPT):
            self.say(f"{n} answer(s) set aside before are kept as stored runs")

    # -- what the web page chose -----------------------------------------

    def _kept_choices(self) -> None:
        """Take up the choices made on the page before a restart. A choice
        stands while the settings file says what it said when it was made: a
        value changed in the file since goes before it."""
        path = self.root / HOME / "choices.json"
        kept: dict = store.read_json(path) if path.exists() else {}  # type: ignore[assignment]
        stands = {k: v["value"] for k, v in kept.items() if k in CHOICES and v["file"] == self.from_file[k]}
        for k in [k for k, v in stands.items() if k.endswith("_model") and (at := connections.split(str(v))[0]) != connections.ANTHROPIC and at not in self.settings.connections]:
            self.say(f"the model picked for {k.removesuffix('_model')} is left aside: its connection is gone")
            del stands[k]
        try:
            self.settings = self.purse.settings = replace(self.settings, **stands)
            self.choices = stands
        except ServiceError as error:
            self.say(f"the choices made on the web page are left aside: {error}")

    def choose(self, changes: Mapping[str, object]) -> None:
        """Change models and limits, as asked on the page. Refused whole or taken whole."""
        clean: dict[str, object] = {}
        for key, value in changes.items():
            if key not in CHOICES:
                raise ServiceError("no such setting")
            if key.endswith("_usd"):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 10_000:
                    raise ServiceError("a limit is a number of dollars from 0 to 10000")
                clean[key] = float(value)
            else:
                if not isinstance(value, str) or (value and self.settings.price(value) is None):
                    raise ServiceError("no price is known for that model")
                if value and (at := connections.split(value)[0]) != connections.ANTHROPIC and at not in self.settings.connections:
                    raise ServiceError("there is no such connection")
                clean[key] = value
        merged = {**self.choices, **clean}
        self.settings = self.purse.settings = replace(self.settings, **merged)  # type: ignore[arg-type]
        self.choices = merged
        path = self.root / HOME / "choices.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        store.write_json(path, {k: {"value": v, "file": self.from_file[k]} for k, v in merged.items()})
        self.say("set on the web page: " + ", ".join(f"{k} {v if v != '' else 'off'}" for k, v in clean.items()))
        self.swept = 0.0
        self.control.wake.set()

    # -- connections -----------------------------------------------------

    def _connect(self, found: Mapping[str, connections.Connection]) -> None:
        kept = replace(self.settings, connections=dict(found))  # refuses a model in use that has no price any more
        connections.save(found, self.connections_path)
        self.settings = self.purse.settings = kept
        self.swept = 0.0
        self.control.wake.set()

    def connect(self, asked: Mapping[str, object]) -> str:
        """Store a connection as the page gives it. Returns its id."""
        held = self.settings.connections
        c = connections.made_from(asked, held)
        for feature, label in FEATURES.items():
            at, model = connections.split(self.settings.model(feature))
            if self.settings.model(feature) and at == c.id and c.kind != connections.ANTHROPIC and model not in c.models:
                raise ServiceError(f"{model} is picked for {label.split(':')[0]!r}: pick another model there first")
        self._connect({**held, c.id: c})
        self.say(f"connection {c.id} was {'changed' if c.id in held else 'added'} on the web page")
        return c.id

    def disconnect(self, ident: str) -> None:
        held = self.settings.connections
        if ident not in held:
            raise ServiceError("there is no such connection")
        used = [label for feature, label in FEATURES.items() if self.settings.model(feature) and connections.split(self.settings.model(feature))[0] == ident]
        if used and ident != connections.ANTHROPIC:
            raise ServiceError(f"it is picked for {used[0].split(':')[0]!r}: pick another model there first")
        self._connect({i: c for i, c in held.items() if i != ident})
        self.say(f"connection {ident} was removed on the web page")

    def try_connection(self, asked: Mapping[str, object]) -> list[str]:
        """The models a connection says it has, before or after it is stored."""
        c = connections.made_from({**asked, "name": asked.get("name") or "new", "models": {}}, self.settings.connections)
        if c.id == connections.ANTHROPIC and not c.key:
            c = replace(c, key=self.settings.api_key)
        return connections.serves(c)

    def _to(self, model: str, named: bool = True) -> list[str]:
        """The command's words for a model: where it is asked, and under which name the run is kept."""
        at, name = connections.split(model)
        return ["--model", name] + ([] if at == connections.ANTHROPIC else ["--connection", at, *(["--run", model] if named else [])])

    # -- the inbox -------------------------------------------------------

    def _inbox(self) -> set[str]:
        return {str(p) for p in self.inbox.rglob("*") if p.suffix.lower() == ".pdf"}

    def pdfs(self) -> list[Path]:
        """Every PDF under the inbox that is not still being copied there: its
        size and time are the same after a pause. Files already known by size
        and time are not waited for."""
        if not self.inbox.is_dir():
            raise ServiceError(f"the inbox is not a folder: {self.inbox}")
        found = sorted(p for p in self.inbox.rglob("*") if p.suffix.lower() == ".pdf" and p.is_file())
        known = self.register.known()
        mark = lambda p: (str(p), p.stat().st_size, p.stat().st_mtime_ns)  # noqa: E731
        before = {p: mark(p) for p in found}
        if any(m not in known for m in before.values()):
            self.sleep(self.settle_seconds)
        return [p for p in found if p.exists() and mark(p) == before[p] and before[p][1] > 0]

    # -- one stage -------------------------------------------------------

    def _log(self, book: str, stage: str) -> Path:
        return self.root / HOME / "logs" / book / f"{stage}.txt"

    def _command(self, book: str, stage: str, arguments: Sequence[str]) -> int:
        log = self._log(book, stage)
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # what a command prints reaches its log as it goes, so the page can show how far it is
        own = self.settings.connections.get(connections.ANTHROPIC)
        if stage in ASKS_A_MODEL and (key := own.key if own and own.key else self.settings.api_key):
            env["ANTHROPIC_API_KEY"] = key
        with open(log, "w", encoding="utf-8") as fh:
            self.process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-m", "ttrpg_extract.cli", "--data-dir", str(self.root), *arguments],
                stdout=fh, stderr=subprocess.STDOUT, env=env,
            )
            try:
                return self.process.wait()
            except BaseException:
                self.process.kill()
                raise
            finally:
                self.process = None

    def cut(self) -> bool:
        """End the stage that runs. One that sends or collects a batch is let finish: its money is counted by its end."""
        process, now = self.process, self.now
        if process is None or not now or now["stage"] in ASKS_A_MODEL and not now.get("turns"):
            return False
        self.cutting = True
        process.terminate()
        return True

    def again(self, step: str, books: Sequence[str]) -> None:
        """Ask for one step of one or several books to be done again from nothing."""
        if step not in REDO:
            raise ValueError("no such step")
        books = list(books) if isinstance(books, (list, tuple)) else []
        if step in FEATURES and not all(self.model(b, step) for b in books if isinstance(b, str)):
            raise ValueError("no model is picked for this step (Models and spending), so nothing would be asked again")
        for book in books if all(isinstance(b, str) and b for b in books) else ():
            for feature, folder in KEPT:
                home, deep = paths.book_dir(self.root, book) / folder, "*/" if feature == "tag" else "*/*/"
                if step in ("all", feature) and any(not _turns(b) for b in home.glob(f"{deep}batch.json")) and not any(home.glob(f"{deep}raw.jsonl")):
                    raise ValueError(f"{book}: an answer is still out at the API; try again when it is back")
        self.control.ask("redo", books, {b.alias for b in self.books if b.alias}, step)
        now = self.now
        if now and now["book"] in books and (step == "all" or now["stage"] in REDO[step][1]):
            self.cut()

    # -- what a book is called ---------------------------------------------

    def title(self, book: Book) -> str:
        """The name given here, or the PDF's own title, or its file's name (`naming.name`)."""
        if own := self.control.names.get(book.alias):
            return own
        return naming.name("", self._own_title(book), book.pdf.stem.replace("_", " "), book.alias)

    def _own_title(self, book: Book) -> str:
        """The PDF's own title: as the stream read it, read again only when the
        stream is; before the stream is read, as the register kept it."""
        if not book.alias:
            return ""
        path = paths.stream_dir(self.root, book.alias) / "document.json"
        at = path.stat().st_mtime if path.exists() else 0.0
        held = self.titles.get(book.alias)
        if held is None or held[0] != at:
            held = self.titles[book.alias] = (at, stream.title(store.read_json(path)) if at else "")  # type: ignore[arg-type]
        return held[1] or self.register.title(book.alias)

    def code(self, book: Book) -> str:
        """The code given the book here; '' for none."""
        return self.control.codes.get(book.alias, "")

    def suggested_code(self, book: Book) -> str:
        """A product code the file's name or the PDF's title holds, to offer when none is given; ''."""
        return "" if self.code(book) else naming.suggest(book.pdf.stem, self._own_title(book))

    def label(self, alias: str) -> str:
        """How a book is listed: its code and its name."""
        book = next((b for b in self.books if b.alias == alias), None)
        return naming.label(self.title(book), self.code(book)) if book is not None else alias

    def recode(self, book: str, code: str) -> None:
        """Give a book a code, such as its product code; '' takes it away."""
        self._there([book])
        code = naming.clean(code, 16)
        self.control.change(lambda: self.control.codes.__setitem__(book, code) if code else self.control.codes.pop(book, None))

    def rename(self, book: str, name: str) -> None:
        """Call a book something else on the page; '' gives it its own title back. Its short name and its files stay."""
        self._there([book])
        name = naming.clean(name, 120)
        self.control.change(lambda: self.control.names.__setitem__(book, name) if name else self.control.names.pop(book, None))

    # -- one task of one book (D129) ---------------------------------------

    def model(self, book: str, feature: str) -> str:
        """The model asked for a task of a book: the one picked for that book, or the one for all; '': none."""
        return self.control.picks.get(book, {}).get(feature, self.settings.model(feature))

    def _there(self, books: Sequence[str], feature: str | None = None) -> None:
        known = {b.alias for b in self.books if b.alias}
        if not isinstance(books, (list, tuple)) or not books or not all(isinstance(b, str) and b in known for b in books):
            raise ValueError("no such book")
        if feature is not None and feature not in FEATURES:
            raise ValueError("no such task")

    def live(self, book: str, feature: str) -> list[Path]:
        return runs.live(paths.book_dir(self.root, book), feature, dict(KEPT)[feature])

    def _out(self, book: str, feature: str) -> bool:
        return any(runs.out(r) for r in self.live(book, feature))

    def _none_out(self, books: Sequence[str], feature: str) -> None:
        for book in books:
            if self._out(book, feature):
                raise ValueError(f"{book}: an answer is still out at the API; cancel it first, or wait until it is back")

    def task(self, books: Sequence[str], feature: str, model: str, again: bool = True) -> None:
        """Ask `model` for one task of some books, whatever is picked for all.
        A run in use is stored, not lost. '' asks nothing more for it there.
        With `again` False a book answered for it keeps its answer, and the
        model is picked only for when it is asked next."""
        self.tasks(books, [feature], model, again)

    def tasks(self, books: Sequence[str], features: Sequence[str], model: str, again: bool = True) -> None:
        """`task` for several tasks at one model: every one is checked
        before any is changed, so a refusal changes nothing."""
        self._there(books)
        if not features or any(f not in FEATURES for f in features):
            raise ValueError("no such task")
        if model:
            if self.settings.price(model) is None:
                raise ValueError("there is no such model, or no price is given for it")
            for feature in features:
                self._none_out(books, feature)
        self.control.change(lambda: [self.control.picks.setdefault(b, {}).__setitem__(f, model) for b in books for f in features])
        if model:
            self.control.ask("include", books, set(books))
            for feature in features:
                asked = [b for b in books if again or not self.has_answer(b, feature)]
                if asked:
                    self._again_task(asked, feature)

    def has_answer(self, book: str, feature: str) -> bool:
        """Whether a collected answer of the task that can be used is in use for the book."""
        return any((r / "raw.jsonl").exists() for r in self.live(book, feature)) and not self.unusable(book, feature)

    def unusable(self, book: str, feature: str) -> str:
        """Why the answers collected for a task cannot be used, none of them
        (`runs.look`), or ''. Such a task is not asked again by itself: that
        costs, and a person may put another run in use (D171)."""
        found = [r for r in self.live(book, feature) if (r / "raw.jsonl").exists()]
        if not found or not (blocks := paths.blocks_path(self.root, book)).exists():
            return ""
        whys = []
        for run in found:
            key = (run, *(_mtime(run / name) for name in ("batch.json", "requests.jsonl", "raw.jsonl")), _mtime(blocks))
            if key not in self.looked:
                if _mtime(blocks) != self.extractions.get(book, (0, ""))[0]:
                    self.extractions[book] = _mtime(blocks), store.load_blocks(self.root, book).extraction_id
                by_id = lambda: {b.id: b for b in store.load_blocks(self.root, book).blocks}  # noqa: E731
                self.looked = {k: v for k, v in self.looked.items() if k[0] != run} | {key: runs.look(run, extraction=self.extractions[book][1], blocks=by_id).why}
            whys.append(self.looked[key])
        if feature == "tag":  # the index is still built from answers of before the record was kept (`cli._answers_other_requests`)
            whys = ["" if why == runs.NO_RECORD else why for why in whys]
        return "" if "" in whys else whys[0]

    def estimate(self, books: Sequence[str], features: Sequence[str], model: str, again: bool = True) -> dict:
        """The most asking `model` for these tasks of these books could cost,
        as the purse would put aside for each batch, and the ones that cannot
        be sized yet with why. Nothing is sent or held."""
        self._there(books)
        if any(f not in FEATURES for f in features):
            raise ValueError("there is no such task")
        if model and self.settings.price(model) is None:
            raise ValueError("there is no such model, or no price is given for it")
        usd, unknown, sized, kept = 0.0, [], 0, 0
        for book in books:
            blocks, profile = paths.blocks_path(self.root, book), paths.profile_path(self.root, book)
            for feature in features:
                if not again and self.has_answer(book, feature):
                    kept += 1  # answered, and not asked again
                    continue
                if feature == "outline":
                    unknown.append([book, feature, "the outline is sized when it is sent"])
                    continue
                if not (blocks.exists() and profile.exists()):
                    unknown.append([book, feature, "the book is not extracted yet"])
                    continue
                if feature in LACKS and (lacks := getattr(self, LACKS[feature])(book)):
                    unknown.append([book, feature, f"it waits for {lacks}"])
                    continue
                try:
                    size, cap = self._size(book, feature, _mtime(blocks, profile), model)
                except (OSError, ValueError, KeyError, ImportError) as error:
                    unknown.append([book, feature, f"cannot be sized yet: {type(error).__name__}"])
                    continue
                usd += self.purse.at_most(model, size, cap) if model else 0.0
                sized += 1
        return {"usd": round(usd, 4), "sized": sized, "unknown": unknown, "kept": kept, "free": self.settings.free(model)}

    def _again_task(self, books: Sequence[str], feature: str) -> None:
        self.control.ask("redo", books, set(books), feature)
        self.swept = 0.0
        now = self.now
        if now and now["book"] in books and now["stage"] in REDO[feature][1]:
            self.cut()

    def cancel(self, books: Sequence[str], feature: str = "") -> None:
        """Stop what is asked for one task, or for all, of some books. What was
        answered by then is paid for and is stored; no more is asked there
        until a model is picked for the book again."""
        self._there(books, feature or None)
        found, wrong = 0, []
        for book in books:
            for task in [feature] if feature else FEATURES:
                for run in self.live(book, task):
                    if (run / "raw.jsonl").exists() or [book, task] in self.control.cancelled:
                        continue
                    found += 1
                    batch: dict = store.read_json(run / "batch.json")  # type: ignore[assignment]
                    no_more = lambda b=book, t=task: self.control.picks.setdefault(b, {}).__setitem__(t, "")  # noqa: E731
                    if _turns(run / "batch.json"):
                        self.control.change(no_more)
                        self._again_task([book], task)
                    else:
                        at = str(batch.get("connection") or connections.ANTHROPIC)
                        own = self.settings.connections.get(at)
                        key = own.key if own and own.key else self.settings.api_key if at == connections.ANTHROPIC else ""
                        try:
                            self.stop_batch(str(batch["batch_id"]), str(batch.get("model", "")), key)
                        except Exception as error:  # the others are still to be cancelled
                            wrong.append(f"{book}: {str(error)[:120]}")
                            continue
                        self.polled.pop(run / "batch.json", None)
                        self.control.change(lambda b=book, t=task, n=no_more: (self.control.cancelled.append([b, t]), n()))
                        self.swept = 0.0
                    self.say(f"{book}: {task} cancelled by you")
            found += self._close_lost(book, feature)
        if wrong or not found:
            raise ValueError("; ".join(wrong)[:190] or "nothing is out for it")

    def _close_lost(self, book: str, feature: str) -> int:
        """Money held for a batch of a book whose record is gone: counted at its most, and no longer shown as out."""
        tasks = [feature] if feature else list(FEATURES)
        held = {str(store.read_json(r / "batch.json").get("spend_id", "")) for t in tasks for r in self.live(book, t) if (r / "batch.json").exists()}  # type: ignore[union-attr]
        now, count = self.now, 0
        for ident, row in self.purse.rows().items():
            if "usd" in row or row.get("book") != book or row.get("stage") not in tasks or ident in held:
                continue
            if now and now.get("book") == book and now.get("stage") == row.get("stage"):
                continue  # being sent now: its record is written when it has gone
            self.purse.close(ident)
            self.say(f"{book}: {row.get('stage')} held ${row['at_most_usd']:.2f} for a batch whose record is gone; counted at that and closed")
            count += 1
        return count

    @staticmethod
    def stop_batch(ident: str, model: str, key: str) -> None:
        client = None
        if key:
            import anthropic

            client = anthropic.Anthropic(api_key=key)
        worker = tagger.AnthropicBatchTagger(model or "any", client=client)
        if not worker.status(ident).ended:  # one that has ended cannot be cancelled; it is collected all the same
            worker.cancel(ident)

    def use_run(self, book: str, feature: str, ident: str) -> None:
        """Put a stored run in use; the one in use is stored in its place. Done between two stages."""
        self._there([book], feature)
        runs.stored(self.root, book, feature, ident)
        self._none_out([book], feature)
        self.control.change(lambda: self.control.use.setdefault(book, {}).__setitem__(feature, ident))
        self.swept = 0.0
        self.control.ask("retry", [book], {book})

    def drop_copy(self, name: str) -> None:
        """Delete a refused second copy of a book's document, from the inbox and
        from the 'in' folder, so the two hold one copy (D136). Only a file the
        last pass refused, and only while the book's own file is there and the
        two are still the same document."""
        twin = next((t for t in self.twins if t[0] == name), None)
        if twin is None:
            raise ValueError("no such second copy")
        _, alias, first, how = twin
        copy, own = self.inbox / name, self.inbox / first
        if not own.is_file() or not copy.is_file():
            raise ValueError(f"{first if not own.is_file() else name} is gone; nothing was deleted")
        if how == "copy":
            same = _sha(copy) == _sha(own)
        else:
            mine = copies.fingerprint(copies.page_lines(copy))
            same = mine is not None and mine == copies.fingerprint(copies.page_lines(own))
        if not same:
            raise ValueError(f"{name} is no longer the same as {first}; nothing was deleted")
        outside = self.settings.folder_in / name if self.settings.folder_in else None
        if outside is not None and outside.is_file() and outside.stat().st_size == copy.stat().st_size:
            outside.unlink()
        copy.unlink()
        self.twins = [t for t in self.twins if t[0] != name]
        self.control.change(lambda: self.control.kept_copies.discard(name))
        self.say(f"{name} deleted by you: a second copy of {self.label(alias)}, kept as {first}")

    def keep_copy(self, name: str, keep: bool = True) -> None:
        """Leave a refused second copy where it is and stop showing it; it is still not read."""
        if keep and not any(t[0] == name for t in self.twins):
            raise ValueError("no such second copy")
        self.control.change(lambda: self.control.kept_copies.add(name) if keep else self.control.kept_copies.discard(name))

    def drop_run(self, book: str, feature: str, ident: str) -> None:
        self._there([book], feature)
        if self.control.use.get(book, {}).get(feature) == ident:
            raise ValueError("it is about to be put in use")
        runs.drop(self.root, book, feature, ident)
        self.say(f"{book}: a stored run of {feature} deleted by you")

    def runs_of(self, book: str) -> dict:
        """Every run of a book with what it cost, and the model each task would be asked of."""
        self._there([book])
        rows, found = self.purse.rows(), runs.listed(self.root, book, paths.book_dir(self.root, book), KEPT)
        for one in found:
            row, usage = rows.get(one.pop("spend_id"), {}), one.pop("usage")
            ref = connections.join(one["connection"], one["model"]) if one["connection"] else one["model"]
            one["usd"] = row["usd"] if "usd" in row else self.purse.cost(ref, usage) if usage and self.settings.price(ref) else None
            one["cancelling"] = one["state"] == "at the API" and [book, one["feature"]] in self.control.cancelled
            one["coming"] = bool(one["id"]) and self.control.use.get(book, {}).get(one["feature"]) == one["id"]
        return {"book": book, "runs": found, "picks": self.control.picks.get(book, {}), "models": {f: self.model(book, f) for f in FEATURES}}

    def _put_away(self, book: str, feature: str, whole: bool = False) -> None:
        """Store a book's runs of one task, or (`whole`) of a book started over, the money of one that is not through counted as far as it went."""
        for run in self.live(book, feature):
            batch = run / "batch.json"
            if batch.exists() and not (run / "raw.jsonl").exists() and _turns(batch):
                ident = str(store.read_json(batch).get("spend_id", ""))  # type: ignore[union-attr]
                if used := connections.used(run):
                    self.purse.settle(ident, used, again=True)
                elif ident:
                    self.purse.release(ident)
            runs.shelve(self.root, book, feature, run, paths.book_dir(self.root, book), whole=whole)

    def _answered(self, book: str, feature: str, sent: Path) -> None:
        """Count what a batch cost whose answers are stored. One that was
        cancelled goes to the stored runs, or goes when nothing was answered."""
        batch: dict = store.read_json(sent)  # type: ignore[assignment]
        ident, used = str(batch.get("spend_id", "")), batch.get("usage")
        self.purse.settle(ident, used, again=_turns(sent))
        if [book, feature] not in self.control.cancelled:
            return
        if used:
            runs.shelve(self.root, book, feature, sent.parent, paths.book_dir(self.root, book))
        else:
            if ident:
                self.purse.release(ident)
            shutil.rmtree(sent.parent)
        self.control.change(lambda: self.control.cancelled.remove([book, feature]))

    def _strays(self) -> None:
        """A batch still out for a task beside an answer already in use, sent
        before its model was changed, was never collected (D130). It is
        collected as a cancelled one is: counted, and stored without taking
        the place of the answer in use."""
        for book in [b.alias for b in self.books if b.alias]:
            for feature in FEATURES:
                found = self.live(book, feature)
                if [book, feature] not in self.control.cancelled and any(runs.out(r) for r in found) and any((r / "raw.jsonl").exists() for r in found):
                    self.control.change(lambda b=book, f=feature: self.control.cancelled.append([b, f]))
                    self.say(f"{book}: a {feature} batch left out beside the answer in use is collected and stored")

    def _give_up(self, book: str, feature: str, sent: Path, why: str) -> None:
        """A cancelled batch whose answers cannot be collected: counted at its most, and stored as it is."""
        self.purse.close(str(store.read_json(sent).get("spend_id", "")))  # type: ignore[union-attr]
        runs.shelve(self.root, book, feature, sent.parent, paths.book_dir(self.root, book), empty=True)
        self.control.change(lambda: self.control.cancelled.remove([book, feature]))
        self.say(f"{book}: the cancelled {feature} batch could not be collected ({why[:120]}); it is counted at its most and stored")

    def _collect_cancelled(self) -> None:
        for book, feature in list(self.control.cancelled):
            sent = next((r / "batch.json" for r in self.live(book, feature) if runs.out(r)), None)
            if sent is None:
                self.control.change(lambda b=book, f=feature: self.control.cancelled.remove([b, f]))
            else:
                self._collect(next((b for b in self.books if b.alias == book), Book(book, Path())), feature, sent)

    def _set_aside(self) -> None:
        """Clear what a person asked to have done again. Called between
        stages only. Every answer of a model goes to the stored runs; of the
        rest of a step the last one is kept. Then the stored runs asked for
        are put in use."""
        for book, asked in list(self.control.redo.items()):
            home, failed = paths.book_dir(self.root, book), self._failed(book)
            for step in ["all"] if "all" in asked else asked:
                names, forgotten = REDO[step]
                asks = list(FEATURES) if step == "all" else [step] if step in FEATURES else []
                if any(self._out(book, feature) for feature in asks):
                    self.say(f"{book}: {step} is left as it is: a batch went out for it in the meantime")
                    continue
                for feature in asks:
                    self._put_away(book, feature, whole=step == "all")
                aside = self.root / HOME / "cleared" / book / step
                shutil.rmtree(aside, ignore_errors=True)
                for name in names:
                    old = home / name.format(book=book) if name else home
                    if old.exists():
                        aside.mkdir(parents=True, exist_ok=True)
                        os.replace(old, aside / (old.name if name else "book"))
                failed = {} if step == "all" else {k: v for k, v in failed.items() if k not in forgotten}
                self.say(f"{book}: {'the whole book' if step == 'all' else step} set aside, to be done again")
            if self._failures(book).exists():
                store.write_json(self._failures(book), failed)
            self.before.pop(book, None)
            self.needs.pop(book, None)
            self.control.cleared(book)
        for book, wanted in list(self.control.use.items()):
            for feature, ident in wanted.items():
                try:
                    self._none_out([book], feature)
                    runs.stored(self.root, book, feature, ident)
                except ValueError as error:
                    self.say(f"{book}: the stored run of {feature} was not put in use: {error}")
                    continue
                self._put_away(book, feature)
                runs.restore(self.root, book, feature, ident, paths.book_dir(self.root, book))
                self.say(f"{book}: a stored run of {feature} is in use again")
            self.before.pop(book, None)
            self.control.change(lambda b=book: self.control.use.pop(b, None))

    @staticmethod
    def _kept(held: object) -> dict:
        """What a name holds: {"settings", "layout"}. A name saved before it
        held a layout (D145) is laid out plain."""
        from .booklayout import PLAIN

        if isinstance(held, Mapping) and isinstance(held.get("settings"), Mapping):
            return {"settings": dict(held["settings"]), "layout": dict(held.get("layout") or PLAIN.settings())}
        return {"settings": dict(held) if isinstance(held, Mapping) else {}, "layout": PLAIN.settings()}

    def save_settings(self, name: str, settings: object, layout: object = None) -> None:
        """Keep a build's settings under a name the Builds tab offers again: a
        reader of the owner's own, such as a class's SRD or what a domain's
        holder reads, made of kinds, readers and subjects (D145), with how it
        is laid out (D147; plain with the stored redactions, Markdown only)."""
        from .booklayout import PLAIN, Settings
        from .sorting import Recipe

        name = " ".join(str(name).split())
        if not 1 <= len(name) <= 60:
            raise ValueError("a name for settings is 1 to 60 characters")
        if not isinstance(settings, Mapping):
            raise ValueError("no settings were given")
        recipe = Recipe.of(settings)
        laid = PLAIN if recipe.redact else Settings.of(layout)
        self.saved = {**self.saved, name: {"settings": recipe.settings(), "layout": laid.settings()}}
        store.write_json(self.saved_path, self.saved)

    def forget_settings(self, name: str) -> None:
        """Forget settings kept under a name; the builds made by them keep theirs."""
        self.saved = {k: v for k, v in self.saved.items() if k != name}
        store.write_json(self.saved_path, self.saved)

    def build(self, kind: str, books: Sequence[str], name: str = "", settings: Mapping | None = None, layout: Mapping | str | None = None) -> None:
        """Ask for one version of one or several books, by a preset's name or
        by its settings (D140), laid out by `layout` (D147; plain when none,
        and always plain with the stored redactions, which are Markdown only).
        A book whose passages are not sorted, or that lacks what the layout
        reads, goes to the top of the queue, and the build waits."""
        from .booklayout import PLAIN, Settings
        from .sorting import APART, BUILDS, Recipe, preset_of, recipe_of

        known = {b.alias for b in self.books if b.alias}
        books = list(dict.fromkeys(books)) if isinstance(books, list) else []
        if kind not in BUILDS:
            raise ValueError("no such version")
        if not books or not all(isinstance(b, str) and b in known for b in books):
            raise ValueError("no book is picked, or one is not known")
        held, laid = None, None
        if kind not in APART:
            recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)
            kind, held, laid = preset_of(recipe), recipe.settings(), (PLAIN if recipe.redact else Settings.of(layout)).settings()
        base = re.sub(r"[^a-z0-9]+", "-", (str(name) or "-".join(self.label(b) for b in books)).lower()).strip("-")[:60].strip("-") or "build"
        ident = f"{base}-{kind}"
        if any(b["id"] == ident and (b["books"] != books or self.settings_of(b) != held or self._laid(b) != laid) for b in self.builds):  # two books of one title, or one name given twice: a build replaces only its own
            told = " ".join(books) + (json.dumps(held, sort_keys=True) if kind == "custom" else "") + (json.dumps(laid, sort_keys=True) if laid and laid != PLAIN.settings() else "")
            ident = f"{base[:52].strip('-')}-{hashlib.sha256(told.encode()).hexdigest()[:6]}-{kind}"
        self.builds = [*(b for b in self.builds if b["id"] != ident), {"id": ident, "kind": kind, "books": books, "settings": held, "layout": laid, "state": "waiting", "why": "", "files": []}]
        store.write_json(self.builds_path, self.builds)
        late = [b for b in books if self.unsorted(b, kind, held) or self.unlaid(b, laid)]
        if late:
            self.control.ask("include", late, known)
            self.control.ask("first", late, known)
        self.control.wake.set()

    @staticmethod
    def layout_of(build: Mapping) -> dict | None:
        """How a build is laid out (D147); one asked for before a build held
        it is plain, and a TiddlyWiki has none. A layout this program no
        longer takes raises ValueError."""
        from .booklayout import Settings
        from .sorting import APART

        return None if build["kind"] in APART else Settings.of(build.get("layout")).settings()

    @staticmethod
    def _laid(build: Mapping) -> dict | None:
        """`layout_of`, or what is held when this program no longer takes it."""
        try:
            return Service.layout_of(build)
        except ValueError:
            return build.get("layout")

    def unlaid(self, book: str, layout: Mapping | None) -> str:
        """Why a book cannot be laid out so yet, or '': its design is read by
        the stream step, and its pictures cropped by the source step."""
        if not layout:
            return ""
        if layout.get("design") == "book" and not stream.finished(paths.stream_dir(self.root, book), paths.blocks_path(self.root, book)):
            failed = self._failed(book).get("stream")
            return f"its design is not read: the stream step stopped: {failed['why']}" if failed else "its design is not read yet: the stream step reads it"
        if layout.get("art") == "kept" and not (paths.source_dir(self.root, book) / "assets" / "pictures.json").exists():
            failed = self._failed(book).get("source")
            return f"its pictures are not cropped: the source step stopped: {failed['why']}" if failed else "its pictures are not cropped yet: the source step crops them"
        return ""

    def preview(self, book: str, kind: str, settings: Mapping | None = None, layout: Mapping | str | None = None) -> dict:
        """The first pages of one book's build by these settings, drawn as
        pictures beside the book's own pages, by a command of its own, one at
        a time and apart from the step that runs (D147). A book that is not
        ready is said so; nothing is queued for a preview."""
        from urllib.parse import quote

        from .booklayout import Settings
        from .sorting import APART, PRESETS, Recipe, preset_of, recipe_of

        known = {b.alias: b for b in self.books if b.alias}
        if book not in known:
            raise ValueError("no book is picked, or one is not known")
        if kind not in (*PRESETS, "custom"):
            raise ValueError("a TiddlyWiki or the rule snips have no pages to preview" if kind in APART else "no such version")
        recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)
        if recipe.redact:
            raise ValueError("a build with the stored redactions is Markdown only: it has no pages to preview")
        kind, held, laid = preset_of(recipe), recipe.settings(), Settings.of(layout).settings()
        if why := self.unsorted(book, kind, held) or self.unlaid(book, laid):
            raise ValueError(f"{self.label(book)}: {why}")
        if not self._previewing.acquire(blocking=False):
            raise ValueError("a preview is being drawn; ask again when it is shown")
        home = paths.srd_dir(self.root, book) / "preview" / PREVIEW_NAME
        try:
            (home / "preview.json").unlink(missing_ok=True)
            code = self.show(book, [
                "preview", "--book", book, "--kind", kind, *(["--settings", json.dumps(held)] if kind == "custom" else []),
                "--layout", json.dumps(laid), "--pdfs", json.dumps({book: str(known[book].pdf)}), "--name", PREVIEW_NAME,
            ])
        finally:
            self._previewing.release()
        said = home / "preview.json"
        if code != EXIT_OK or not said.is_file():
            raise ValueError(self._why(book, "preview", EXIT_REFUSED if code is None else code))
        found: dict = store.read_json(said)  # type: ignore[assignment]
        at, stamp = f"/files/{quote(book)}/srd/preview/{PREVIEW_NAME}/", said.stat().st_mtime_ns  # a new preview is a new address, never one the browser holds
        return {
            "book": book, "pages": [f"{at}{n}?v={stamp}" for n in found["pages"]], "sources": [f"{at}{n}?v={stamp}" if n else None for n in found["sources"]],
            "why_no_source": found["why_no_source"], "nodes": found["nodes"], "of": found["of"], "clean": found["clean"], "seconds": found["seconds"],
        }

    def _show(self, book: str, arguments: Sequence[str]) -> int | None:
        """A preview's command, with its own log and a time it must end by; None when it was stopped for taking longer."""
        log = self._log(book, "preview")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as fh:
            try:
                return subprocess.run(
                    [sys.executable, "-X", "utf8", "-m", "ttrpg_extract.cli", "--data-dir", str(self.root), *arguments],
                    stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}, timeout=PREVIEW_SECONDS, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                fh.write(f"REFUSED: the preview took longer than {PREVIEW_SECONDS} s and was stopped\n")
                return None

    @staticmethod
    def settings_of(build: Mapping) -> dict | None:
        """The settings a build is made by; a build asked for before they were held has its preset's."""
        from .sorting import PRESETS

        held = build.get("settings")
        return held if held is not None or build["kind"] not in PRESETS else PRESETS[build["kind"]].recipe.settings()

    def unsorted(self, book: str, kind: str, settings: Mapping | None = None) -> str:
        """Why a version of the book cannot be built yet, or ''."""
        if kind == "wiki":
            return "" if (paths.source_dir(self.root, book) / f"{book}.md").exists() else "its source document is not made yet"
        if kind == "snips":
            return "" if (paths.tagstore_dir(self.root, book) / "tags.jsonl").exists() else "its tag store is not made yet: it is made with the source document"
        home = paths.book_dir(self.root, book)
        from .sorting import READERS, Recipe, recipe_of

        recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)  # stored readings alone make a build that withholds no reader's passages
        if recipe.redact and not any(paths.srd_redactions_dir(self.root, book).glob("*.json")):
            return "it has no stored redaction: the build takes the setting's names out with the redactions stored by the srd-redact command"
        for feature, what in (("compact", "its terse lines"), ("reread", "the second reading of its terse lines")):
            if recipe.compact and (why := self.unusable(book, feature)):
                return f"{what} cannot be used: {why}"
        if recipe.compact and not any((home / "compact").glob("*/*/raw.jsonl")):
            if any((home / "compact").glob("*/*/batch.json")):
                return "its terse lines are being written at the API"
            return "it has no stored terse lines: they are asked with the compact command and read again with the reread command"
        if recipe.compact and not any((home / "reread").glob("*/*/raw.jsonl")):
            if any((home / "reread").glob("*/*/batch.json")):
                return "its terse lines are being read again at the API"
            return "its terse lines are not read again yet: a section is printed in them only once a second reading finds nothing lost"
        if self.has_answer(book, "sort") or (recipe.labels and recipe.readers == set(READERS) and any(paths.srd_readings_dir(self.root, book).glob("*.json"))):
            return ""
        if why := self.unusable(book, "sort"):
            return f"its sorted passages cannot be used: {why}"
        if any((home / "sort").glob("*/*/batch.json")):
            return "its passages are being sorted at the API"
        if not self.settings.sort_model:
            return "no model is picked to sort its passages (Models and spending)"
        said = next((n for b in self.books if b.alias == book for n in b.notes if n.startswith("no sort: ")), "")
        return said.removeprefix("no sort: ") or "it is in the queue"

    def _build(self) -> None:
        """Make each version asked for whose books are ready."""
        from .booklayout import PLAIN

        for one in [b for b in self.builds if b["state"] == "waiting"]:
            if self.control.paused:
                return
            try:
                laid = self.layout_of(one)
                one["why"] = self.halt() or "; ".join(f"{b}: {why}" for b in one["books"] if (why := self.unsorted(b, one["kind"], self.settings_of(one)) or self.unlaid(b, laid)))
            except ValueError as error:  # settings this program no longer takes
                one.update(state="stopped", why=f"its settings: {error}")
                store.write_json(self.builds_path, self.builds)
                continue
            if one["why"]:
                continue
            first, *more = one["books"]
            stage = one["kind"] if one["kind"] in ("wiki", "snips") else "export"
            self.now = {"book": "_exports", "stage": stage, "build": one["id"], "books": list(one["books"]), "since": time.time()}
            try:
                with_more = ["--with", *more] if more else []
                if stage != "export":
                    code = self.run("_exports", stage, [stage, "--book", first, *with_more, "--name", one["id"]])
                else:
                    held = ["--settings", json.dumps(self.settings_of(one))] if one["kind"] == "custom" else []
                    held += ["--layout", json.dumps(laid)] if laid and laid != PLAIN.settings() else []
                    held += ["--pdfs", json.dumps({b.alias: str(b.pdf) for b in self.books if b.alias in one["books"]})] if laid and laid["design"] == "book" else []
                    code = self.run("_exports", "export", ["export", "--book", first, *with_more, "--kind", one["kind"], *held, "--name", one["id"]])
            except CutShort:
                one["why"] = "stopped by you; build it again when you want it"
                code = None
            finally:
                self.now = {}
            made = paths.exports_dir(self.root) / f"{one['id']}.json"
            if code in (EXIT_OK, EXIT_GATE) and made.exists():
                found: dict = store.read_json(made)  # type: ignore[assignment]
                one.update(state="done", files=found["files"], books_made=found["books"], why="" if found["checks_clean"] else "a check found something to look at; the log says what")
                self.say(f"built {one['id']}")
            else:
                one.update(state="stopped", why=one["why"] or self._why("_exports", stage, EXIT_REFUSED if code is None else code))
            store.write_json(self.builds_path, self.builds)

    def drop_build(self, ident: str) -> int:
        """Delete one build: its entry and its own files in the data directory
        (a file another build also lists stays). Not while it is being made.
        A copy already sent to the 'out' folder stays: the service deletes
        nothing there. Returns the files deleted (D154)."""
        one = next((b for b in self.builds if b["id"] == ident), None)
        if one is None:
            raise ValueError("no such build")
        if self.now.get("build") == ident:
            raise ValueError("it is being built; stop it first")
        keep = {f for b in self.builds if b is not one for f in b.get("files", ())}
        home = paths.exports_dir(self.root)
        gone = 0
        for name in {*one.get("files", ()), f"{ident}.json"} - keep:
            if not name or "/" in name or "\\" in name or name in (".", "..") or Path(name).name != name:
                continue  # only a bare name directly in the folder of builds
            made = home / name
            if made.is_file():
                made.unlink()
                gone += 1
        self.builds = [b for b in self.builds if b is not one]
        store.write_json(self.builds_path, self.builds)
        self.say(f"build {ident} deleted, {gone} file(s)")
        return gone

    def clear_builds(self) -> int:
        """Delete every build that is done or stopped, and its files; one
        waiting or being made stays. Returns the builds deleted."""
        cleared = [b["id"] for b in self.builds if b["state"] in ("done", "stopped") and self.now.get("build") != b["id"]]
        for ident in cleared:
            self.drop_build(ident)
        return len(cleared)

    def where(self, found: Path) -> dict:
        """Where a file of the data directory is, for a person to find it: in
        the 'out' folder, under the name the owner's machine gives it, when
        the file was sent there as it is now; else on the service's disk."""
        try:
            name = found.relative_to(self.root).as_posix()
        except ValueError:
            return {"path": str(found), "where": "service"}
        stat = found.stat() if found.is_file() else None
        sent = self.outward is not None and stat is not None and self.outward.sent.get(name) == [stat.st_size, stat.st_mtime_ns]
        if self.outward is not None and (sent or (found.is_dir() and (self.settings.folder_out / name).is_dir())):
            top = self.settings.out_seen_as or str(self.settings.folder_out)
            sep = "\\" if "\\" in top else "/"
            return {"path": top.rstrip("/\\") + sep + name.replace("/", sep), "where": "out"}
        return {"path": str(found), "where": "service"}

    def queue(self) -> list[str]:
        """The books in the order they are worked on, those left out apart."""
        first, skip = self.control.first, self.control.skip
        there = [b.alias for b in self.books if b.alias and b.alias not in skip]
        return [*(a for a in first if a in there), *(a for a in there if a not in first)]

    def _why(self, book: str, stage: str, code: int) -> str:
        """The line a stage ended on: its refusal, or the last it printed."""
        log = self._log(book, stage)
        lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if log.exists() else []
        refused = [x for x in lines if x.startswith("REFUSED")]
        why = (refused or lines or [f"exit {code}"])[-1]
        return why if len(why) <= 300 else f"{why[:119]}\u2026{why[-180:]}"  # a program's error says what failed first and why last

    def _failures(self, book: str) -> Path:
        return self.root / HOME / "failed" / f"{book}.json"

    def _failed(self, book: str) -> dict:
        path = self._failures(book)
        return store.read_json(path) if path.exists() else {}  # type: ignore[return-value]

    def halt(self) -> str:
        """Why no stage is to be started now, or ''."""
        if self.control.paused:
            return "paused"
        free = shutil.disk_usage(self.root).free
        return f"stopped: the disk has {free / 1e9:.1f} GB left and {ROOM / 1e9:.0f} GB are kept free" if free < ROOM else ""

    def shown(self, book: Book) -> str:
        """A book's state, or the one it had while its turn on this pass has not come."""
        return book.state or self.before.get(book.alias) or "waiting its turn"

    def _again(self, alias: str) -> bool:
        return self.retry or alias in self.control.again

    def stopped(self, book: Book, stage: str, reads: int) -> bool:
        """Whether the stage failed before on the same inputs and is not to be tried again."""
        before = self._failed(book.alias).get(stage)
        if not before or self._again(book.alias) or before["reads"] != reads or not (before["refused"] or before["tries"] >= TRIES):
            return False
        book.waits, book.state, book.needs_you = True, f"{stage} stopped", before["why"]
        return True

    def do(self, book: Book, stage: str, arguments: Sequence[str], reads: int, fine: tuple[int, ...] = (EXIT_OK,), halts: bool = True) -> bool:
        """Run one stage, unless it failed before on the same inputs. `reads`
        is the time of the newest thing the stage reads."""
        if self.stopped(book, stage, reads):
            return False
        if halts and (why := self.halt()):
            book.waits, book.state = True, why
            return False
        path = self._failures(book.alias)
        failed = self._failed(book.alias)
        before = failed.get(stage)
        self.say(f"{book.alias}: {stage}")
        self.now = {"book": book.alias, "stage": stage, "since": time.time()}
        try:
            code = self.run(book.alias, stage, arguments)
        finally:
            self.now = {}
            cut, self.cutting = self.cutting, False
        if cut and code not in fine:
            self.say(f"{book.alias}: {stage} stopped by you")
            raise CutShort
        if code in fine:
            if failed.pop(stage, None) is not None:
                store.write_json(path, failed)
            return True
        why, refused = self._why(book.alias, stage, code), code == EXIT_REFUSED
        tries = 1 + (before["tries"] if before and before["reads"] == reads and not self._again(book.alias) else 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        store.write_json(path, {**failed, stage: {"reads": reads, "refused": refused, "tries": tries, "why": why}})
        book.waits, book.state, book.needs_you = True, f"{stage} stopped", why if refused or tries >= TRIES else ""
        self.say(f"{book.alias}: {stage} stopped: {why}")
        return False

    # -- the way through -------------------------------------------------

    def advance(self, book: Book) -> None:
        """Take one book as far as it goes on this pass."""
        root, alias, s = self.root, book.alias, self.settings
        blocks, profile = paths.blocks_path(root, alias), paths.profile_path(root, alias)
        pdf = ["--pdf", str(book.pdf)]
        if not blocks.exists():
            if not self.do(book, "extract", ["extract", "--book", alias, str(book.pdf), "--device", s.device], _mtime(book.pdf)):
                return
        if not profile.exists():
            if not self.do(book, "profile", ["profile", "--book", alias], _mtime(blocks)):
                return
        if not stream.finished(paths.stream_dir(root, alias), blocks):
            # Without it a book's tables and pictures are read as the page stands, so the rest goes on without it.
            if not self.do(book, "stream", ["stream", "--book", alias, *pdf], _mtime(book.pdf, blocks)):
                book.waits = False
        read = paths.ocr_dir(root, alias)
        if s.ocr and not ocr.finished(read, store.load_blocks(root, alias).page_sizes):
            threads = ["--threads", str(s.ocr_threads)] if s.ocr_threads else []
            # Without its OCR a book still has a source document, so the rest goes on.
            if not self.do(book, "ocr", ["ocr", "--book", alias, *pdf, "--device", s.ocr_device, *threads], _mtime(book.pdf, blocks)):
                book.waits = False
        answered = self._outline(book, _mtime(blocks, profile))
        if book.waits:
            return
        self._asks(book)
        manifest = paths.source_dir(root, alias) / f"{alias}.manifest.json"
        # The stream says which tables and pictures the page prints turned (D131).
        made_from = _mtime(blocks, profile, *answered, *self._stored_tags(alias), paths.stream_dir(root, alias) / "style.json")
        # A source drawn before its pictures kept a record of what they were drawn from is drawn again, once: a free step (D150).
        # So is one drawn before its crops' record named a profile, which the picture step waits for (D153).
        drawn = paths.source_audit_record(root, alias)
        record = store.read_json(drawn) if drawn.exists() else None
        if _mtime(manifest) < made_from or not (isinstance(record, dict) and record.get("crops")):
            if not self.do(book, "source", ["source", "--book", alias, *pdf], made_from, fine=(EXIT_OK, EXIT_GATE)):
                return
        if _mtime(paths.abbreviations_path(root, alias)) < (newest := _mtime(blocks, profile)):
            self.do(book, "abbreviations", ["abbreviations", "--book", alias], newest)
        if _mtime(paths.navigation_path(root, alias)) < (newest := _mtime(blocks, profile, *answered, paths.stream_dir(root, alias) / "document.json")):
            self.do(book, "navigation", ["navigation", "--book", alias], newest)
        compared = paths.readings_path(root, alias)
        if ocr.finished(read, {}) and _mtime(compared) < (newest := _mtime(blocks, profile, read / ocr.META)):
            self.do(book, "readings", ["readings", "--book", alias], newest)
        if not book.state:
            book.state = "done"

    def _stored_tags(self, alias: str) -> list[Path]:
        """Collected answers of runs made by hand or by a later stage: `source` reads them all."""
        home = paths.book_dir(self.root, alias)
        return [p for folder in ("tags", "audience", "parts", "ties", "sort", "srd") for p in (home / folder).rglob("*.json*") if p.name not in ("requests.jsonl", "batch.json", "answers.jsonl")] if home.is_dir() else []

    # -- what a model is asked beyond the outline ------------------------

    def _note(self, book: Book, about: str, text: str) -> None:
        book.notes[:] = [n for n in book.notes if not n.startswith(about)] + ([f"{about}: {text}"] if text else [])

    def _size(self, alias: str, feature: str, reads: int, model: str = "") -> tuple[dict[str, int], int]:
        """(what the batch would send, its output cap). The outline may leave
        blocks out of it, so this is the most. Requests that take a stored
        answer of an earlier extraction (D165) are not sent and not counted;
        they are looked up each time, as a run set aside changes them."""
        import importlib

        from . import carry, modelparts, prompt
        from .models import PageRequest

        at, name = connections.split(model) if model else ("", "")
        earlier = bool(name) and carry.any_answered(self.root, alias, feature, dict(KEPT)[feature])
        key = (alias, feature, reads)
        if earlier or key not in self.sizes:
            cal = Calibration(store.load_blocks(self.root, alias), store.load_profile(self.root, alias))

            def sized(asked, spec, leave_out=None) -> dict[str, int]:
                """The requests as the command will send them, so that one it asks is never taken for one it need not."""
                if not earlier:
                    return tagger.estimate(asked, spec)
                if leave_out is not None:
                    from .cli import _outline_unread

                    asked = leave_out(asked, _outline_unread(self.root, alias, cal, None)[0] or {})
                held = carry.answers(self.root, cal, feature, dict(KEPT)[feature], spec, asked, model=name, connection="" if at == connections.ANTHROPIC else at)
                return tagger.estimate(carry.left(asked, held), spec)

            if feature == "tag":
                size = sized(store.read_jsonl(paths.tags_dir(self.root, alias, prompt.PROMPT_VERSION) / "requests.jsonl", PageRequest), tagger.TAG_SPEC), TAG_TOKENS
            else:
                if feature == "reread":  # what the stored terse lines would be read again by
                    from . import compact, reread

                    made, _ = compact.stored(self.root, cal)
                    asked = reread.build_requests(cal, made) if made is not None else ()
                    size = sized(asked, reread.spec(), reread.leave_out), reread.DEFAULT_MAX_TOKENS
                else:
                    kind = importlib.import_module({"fixes": ".modelfixes", "depicts": ".modeldepicts", "parts": ".modelparts", "ties": ".modelties", "sort": ".sorting", "compact": ".compact"}[feature], __package__)
                    asked = kind.build_requests(cal, root=self.root) if feature in LACKS else kind.build_requests(cal)  # its OCR and pictures are read from the book's folder
                    size = sized(asked, kind.spec(), None if feature in LACKS else getattr(kind, "leave_out", modelparts.leave_out)), kind.DEFAULT_MAX_TOKENS
            if earlier:
                return size
            self.sizes[key] = size
        return self.sizes[key]

    def _asks(self, book: Book) -> None:
        """Send what the settings name a model for, and collect what has been
        answered. A book answered before, by any run, is not asked again.
        Nothing waits for it: `source` is made again when an answer comes."""
        from . import prompt

        root, alias = self.root, book.alias
        blocks, profile = paths.blocks_path(root, alias), paths.profile_path(root, alias)
        if not (blocks.exists() and profile.exists()):
            return
        reads, home, out = _mtime(blocks, profile), paths.book_dir(root, alias), []
        for feature, folder in KEPT[1:]:
            deep = "*/" if feature == "tag" else "*/*/"
            if [alias, feature] in self.control.cancelled or any((home / folder).glob(f"{deep}raw.jsonl")):
                continue
            sent = next(iter(sorted((home / folder).glob(f"{deep}batch.json"))), None)
            if sent is not None:
                if not self._collect(book, feature, sent):
                    out.append(feature)
                continue
            model = self.model(alias, feature)
            if not model or self.halt():
                continue
            if feature not in ("tag", *LACKS) and not self.has_answer(alias, "outline"):
                why = self.unusable(alias, "outline")
                self._note(book, f"no {feature}", "it goes by the book's outline, and " + (f"the one stored cannot be used: {why}" if why else "there is none"))
                continue
            if feature == "depicts" and self.no_pictures(alias):
                self._note(book, "no depicts", "")  # nothing to ask: the step stands done
                continue
            if feature in LACKS and (lacks := getattr(self, LACKS[feature])(alias)):
                self._note(book, f"no {feature}", f"it waits for {lacks}")
                continue
            if feature == "reread" and not self.has_answer(alias, "compact"):
                why = self.unusable(alias, "compact")
                self._note(book, "no reread", "it reads the terse lines again, and " + (f"those stored cannot be used: {why}" if why else "none are collected"))
                continue
            if self.stopped(book, feature, reads):
                book.waits = False
                continue
            asked = paths.tags_dir(root, alias, prompt.PROMPT_VERSION) / "requests.jsonl"
            if feature == "tag" and _mtime(asked) < reads and not self.do(book, "requests", ["requests", "--book", alias, "--all"], reads):
                book.waits = False
                continue
            size, cap = self._size(alias, feature, reads, model)
            usd = self.purse.at_most(model, size, cap)
            why = self.purse.why_not(alias, model, usd)
            self._note(book, f"no {feature}", why)
            if why:
                continue
            ident = f"{feature}/{alias}/{model}"
            ident = f"{ident}/{1 + sum(i.startswith(ident + '/') for i in self.purse.rows())}"
            self.purse.reserve(ident, alias, feature, model, usd)
            command = [feature, "--book", alias, *self._to(model, feature != "tag"), "--max-tokens", str(cap), "--yes-spend", *([] if feature == "tag" else ["--all"]), *(["--read-all"] if feature in LACKS else [])]
            went = self.do(book, feature, command, reads, halts=False)
            sent = next(iter(sorted((home / folder).glob(f"{deep}batch.json"))), None)
            if went and sent is not None:
                store.write_json(sent, {**store.read_json(sent), "spend_id": ident})  # type: ignore[dict-item]
                self.polled[sent] = time.time()
                if not (_turns(sent) and self._collect(book, feature, sent)):
                    out.append(feature)
                continue
            # As for the outline: a refusal sends nothing, and after a crash the money stays counted.
            if sent is None and self._failed(alias).get(feature, {}).get("refused"):
                self.purse.release(ident)
            book.waits = False
        self._note(book, "sent to a model, no answer yet", ", ".join(out))

    def _fixes_lack(self, alias: str) -> str:
        """What the corrections step reads and is not there yet: the pages
        drawn again from this extraction and profile, so a picture is painted
        with today's furniture (`_asks` runs before `source` in `advance`),
        and the book's OCR when the settings read it. A book whose PDF gave
        no pictures is asked without them (`modelfixes`), and does not wait
        for them for good. '' when all is there."""
        drawn = paths.source_audit_record(self.root, alias)  # what the pictures were drawn from (`modelfixes.images_current` checks it in full)
        lacks = [what for what, there in (
            ("the page images", drawn.exists() and _mtime(drawn) >= _mtime(paths.blocks_path(self.root, alias), paths.profile_path(self.root, alias))),
            ("the OCR", not self.settings.ocr or ocr.finished(paths.ocr_dir(self.root, alias), {})),
        ) if not there]
        return " and ".join(lacks)

    def _crops(self, alias: str) -> dict | None:
        """The record of the book's crops (`pictures.RECORD`) when `source`
        wrote it after the extraction and profile last changed, else None."""
        from . import pictures

        record = paths.source_dir(self.root, alias) / "assets" / pictures.RECORD
        made = store.read_json(record) if record.is_file() else None
        fresh = _mtime(record) >= _mtime(paths.blocks_path(self.root, alias), paths.profile_path(self.root, alias)) if record.is_file() else False
        return made if isinstance(made, dict) and fresh else None

    def no_pictures(self, alias: str) -> bool:
        """The book's current crops record holds no crop: it prints no
        picture, or none could be cut. The picture step has nothing to ask."""
        made = self._crops(alias)
        return made is not None and "profile" in made and not any(p.get("file") for p in made.get("pictures", {}).values())

    def _depicts_lack(self, alias: str) -> str:
        """What the picture step reads and is not there yet: crops of the
        book's pictures cut from this extraction with this profile
        (`modeldepicts.crops_current` checks it in full; `_asks` runs before
        `source` in `advance`), and the book's OCR, without which no crop is
        sent (`modeldepicts.NO_OCR`). '' when all is there; a book with no
        crop is not asked at all (`no_pictures`)."""
        made = self._crops(alias)
        lacks = [what for what, there in (
            ("the crops of its pictures, cut with the PDF", made is not None and "profile" in made),
            ("the OCR, which the settings turn off" if not self.settings.ocr else "the OCR", self.settings.ocr and ocr.finished(paths.ocr_dir(self.root, alias), {})),
        ) if not there]
        return " and ".join(lacks)

    def _collect(self, book: Book, feature: str, sent: Path) -> bool:
        """Ask about one batch, at most every few minutes; True when its answers are stored."""
        batch, turns = store.read_json(sent), _turns(sent)
        if time.time() - self.polled.get(sent, 0.0) < (0.0 if turns else self.poll_every) or self.halt() and turns:
            return False
        minutes = (self.turn_until - time.time()) / 60
        if turns and minutes <= 0:
            self.more = self.turn_until > 0
            return False  # the other books have had this sweep's time; this one goes on with the next
        self.polled[sent] = time.time()
        run = [] if feature == "tag" else ["--run", sent.parent.name]
        if batch.get("connection"):
            run += ["--connection", str(batch["connection"])]
        stage = f"{feature}-collect"
        command = [feature, "--book", book.alias, "--model", str(batch.get("model", "")), *run, "--collect", *(["--minutes", f"{minutes:.2f}"] if turns else [])]
        cut = False
        if turns:
            self.now = {"book": book.alias, "stage": stage, "since": time.time(), "turns": True}
        try:
            code = self.run(book.alias, stage, command)
        finally:
            if turns:
                cut, self.now, self.cutting = self.cutting, {}, False
        if code == EXIT_OK:
            self._answered(book.alias, feature, sent)
            self.say(f"{book.alias}: {feature} answered")
            return True
        why = self._why(book.alias, stage, EXIT_REFUSED)
        if why.startswith("REFUSED") and [book.alias, feature] in self.control.cancelled:
            self._give_up(book.alias, feature, sent, why)
        elif why.startswith("REFUSED"):
            book.needs_you = why
        elif turns and "; it waits: " in why:
            self._note(book, "waiting for the model", why.split("; it waits: ", 1)[1])
            self.turn_until = 0.0  # the place that answers is away or has had enough: the other books would hear the same
        elif cut:
            self.say(f"{book.alias}: {stage} stopped by you; it goes on with the next round")
            self.turn_until = 0.0
        elif turns and ": in_progress" in why:
            self.more = True
        elif turns:  # it broke down: not again before the next round
            self._note(book, f"{feature} broke down", why)
            self.turn_until = 0.0
        return False

    def sweep(self) -> None:
        """Send and collect for every book, so that no batch waits for a long
        stage of another book. Models that answer at once get `TURN` seconds
        in all, in the order of the queue, and go on at the next sweep."""
        self.swept, self.turn_until, self.more = time.time(), time.time() + TURN, False
        self._set_aside()
        self._strays()
        self._collect_cancelled()
        first = self.control.first
        for book in sorted(self.books, key=lambda b: first.index(b.alias) if b.alias in first else len(first)):
            if not book.alias or book.alias in self.control.skip or self.control.paused:
                continue
            try:
                self._asks(book)
            except CutShort:
                continue
            except Exception as error:  # one book's trouble is not the others'
                book.needs_you = f"{type(error).__name__}: {str(error)[:200]}"
        self._count()
        if self.more:
            self.swept = time.time()  # the machine's own steps get their time too

    def _count(self) -> None:
        for feature, folder in KEPT:
            deep, got, out = "*/" if feature == "tag" else "*/*/", 0, 0
            for book in self.books:
                if book.alias:
                    home = paths.book_dir(self.root, book.alias) / folder
                    answered = any(home.glob(f"{deep}raw.jsonl"))
                    got, out = got + answered, out + (not answered and any(home.glob(f"{deep}batch.json")))
            self.answers[feature] = [got, out]

    def _outline(self, book: Book, reads: int) -> list[Path]:
        """Ask a model where the book's parts begin, or collect its answer.
        Returns the answers stored, of any run. Sets `waits` while a batch is
        out."""
        model, spec = self.model(book.alias, "outline"), outline.spec()
        home = paths.book_dir(self.root, book.alias) / "outline" / spec.version
        answers = sorted(home.glob("*/raw.jsonl")) if home.is_dir() else []
        if not answers and [book.alias, "outline"] in self.control.cancelled:
            return []
        # A batch that is out is waited for, whatever model is picked now.
        asked = None if answers else next(iter(sorted(home.glob("*/batch.json"))), None)
        if answers or not model and asked is None:
            if not model and not answers:
                book.notes.append("no outline: the settings name no model for it")
            return answers
        folder = paths.outline_dir(self.root, book.alias, spec.version, model)  # a reference to a connection names the run, as `_to` does
        batch, ident = folder / "batch.json", f"outline/{book.alias}/{spec.version}/{model}"
        command = ["outline", "--book", book.alias, *self._to(model)]
        if asked is not None:
            kept: dict = store.read_json(asked)  # type: ignore[assignment]
            batch, at = asked, str(kept.get("connection") or "")
            command = ["outline", "--book", book.alias, "--model", str(kept.get("model", model)), "--run", asked.parent.name, *(["--connection", at] if at else [])]
        else:
            if self.halt():  # asked before any money is put aside
                return []
            if self.stopped(book, "outline", reads):  # asked before any money is put aside
                book.waits = False
                return []
            cal = Calibration(store.load_blocks(self.root, book.alias), store.load_profile(self.root, book.alias))
            usd = self.purse.at_most(model, tagger.estimate([outline.build_request(cal, (), ())], spec), OUTLINE_TOKENS)
            why = self.purse.why_not(book.alias, model, usd)
            if why:
                book.notes.append(f"no outline: {why}")
                return []
            ident = f"{ident}/{1 + sum(i.startswith(ident + '/') for i in self.purse.rows())}"
            self.purse.reserve(ident, book.alias, "outline", model, usd)
            if not self.do(book, "outline", [*command, "--max-tokens", str(OUTLINE_TOKENS), "--yes-spend"], reads, halts=False):
                # A refusal sends nothing. A crash may have come after the batch went out, so its money stays counted.
                if not batch.exists() and self._failed(book.alias).get("outline", {}).get("refused"):
                    self.purse.release(ident)
                book.waits = False  # the source document does not need it
                return []
            store.write_json(batch, {**store.read_json(batch), "spend_id": ident})  # type: ignore[dict-item]
            if not _turns(batch):
                book.waits, book.state = True, "a batch is out: outline"
                return []
        code = self.run(book.alias, "outline-collect", [*command, "--collect"])
        if code == EXIT_OK:
            self._answered(book.alias, "outline", batch)
            return sorted(home.glob("*/raw.jsonl"))
        why = self._why(book.alias, "outline-collect", code)
        if _turns(batch):  # its server is away or gives nothing of use: the source document does not wait for it
            book.notes.append(f"no outline: {why.split('; it waits: ', 1)[-1]}")
            return []
        book.waits, book.state = True, "a batch is out: outline"
        if why.startswith("REFUSED"):
            book.needs_you = why
        return []

    # -- passes ----------------------------------------------------------

    def once(self) -> list[Book]:
        """One pass: every PDF in the inbox, as far as each goes."""
        books: dict[str, Book] = {}
        twins: list[tuple[str, str, str, str]] = []
        if self.inward is not None:
            self._moved("in", *self.inward.take())
        for pdf in self.pdfs():
            try:
                alias = self.register.alias(pdf, self.settings.aliases)
            except (ServiceError, OSError) as error:
                books[str(pdf)] = Book("", pdf, "not taken in", True, str(error)[:300])
                continue
            if alias not in books:
                books[alias] = Book(alias, pdf)
                self.register.titled(alias)
                continue
            if self.register.entry(alias).get("path") == str(pdf):  # the book is its registered file, whichever comes first in the folder
                books[alias], pdf = Book(alias, pdf), books[alias].pdf
            try:
                how = self.register.how(pdf)
            except OSError:
                continue
            twins.append((pdf.relative_to(self.inbox).as_posix(), alias, books[alias].pdf.relative_to(self.inbox).as_posix(), how))
        for twin in twins:
            if twin not in self.twins and twin[0] not in self.control.kept_copies:
                self.say(f"refused {twin[0]}: {'the same document, another watermark,' if twin[3] == 'watermark' else 'the same file'} as {twin[2]} ({twin[1]})")
        self.twins = twins
        self.books = list(books.values())
        for book in self.books:
            if version := self.register.entry(book.alias).get("version_of") if book.alias else None:
                book.notes.append(f"another version of {self.label(version[0])}: {version[1]} of {version[2]} pages differ")
        self.control.meet([b.alias for b in self.books if b.alias])
        there = self._inbox()
        self.write_status(self.books)
        self.sweep()
        left = list(self.books)
        while left:
            self._set_aside()
            book = self.control.take(left)
            if book.alias in self.control.skip:
                book.waits, book.state = True, "left out"
            elif not book.waits and self.halt():
                book.waits = True
            if not book.waits:
                try:
                    self.advance(book)
                except CutShort:
                    book.waits, book.state = True, "waiting its turn"
                except Exception as error:  # one book's trouble is not the others'
                    book.waits, book.state, book.needs_you = True, "stopped", f"{type(error).__name__}: {str(error)[:200]}"
                self.before[book.alias], self.needs[book.alias] = book.state, book.needs_you
                self.control.finished(book.alias, book.state == "done" and not any(n.startswith("no ") and "name no model" not in n for n in book.notes))
                self._build()
                self.write_status(list(books.values()))
            self._send(book.alias)
            if time.time() - self.swept > SWEEP:
                self.sweep()
            if left and (self.control.again & {b.alias for b in books.values() if b.waits or b.state} or self._inbox() - there):
                self.control.wake.set()  # a new PDF, or a book asked for again: do not make it wait for all the others
                break
        self.retry = False
        self._build()
        self._count()
        self.write_status(list(books.values()))
        self._send(None)
        if self.more:  # a model that answers at once has more to answer: the next pass begins now
            self.control.wake.set()
        return list(books.values())

    def _moved(self, name: str, copied: int, why: str) -> None:
        """Say what was copied, and a trouble once, when it starts or changes."""
        if copied:
            self.say(f"{copied} file(s) copied {'from' if name == 'in' else 'to'} the {name!r} folder")
        if why and self.away.get(name) != why:
            self.say(why)
        self.away[name] = why

    def _send(self, alias: str | None) -> None:
        """Copy what is new of a book to the 'out' folder, and the status page with it."""
        if self.outward is None or alias == "":
            return
        copied, why = self.outward.send(alias)
        if alias is not None and copied and not why:
            why = self.outward.send(None)[1]
        self._moved("out", copied if alias is not None else 0, why)

    def write_status(self, books: Sequence[Book]) -> None:
        """`index.html` in the data directory: every book, where it stands,
        and links to what it has. Structure only, no word of a book."""
        rows, data = [], []
        for b in sorted(books, key=lambda b: (not b.needs_you, b.alias)):
            links = []
            if b.alias:
                home = paths.source_dir(self.root, b.alias)
                for name, path in (
                    ("document", home / f"{b.alias}.md"),
                    ("highlighted pages", paths.source_audit_dir(self.root, b.alias) / "index.html"),
                    ("OCR comparison", paths.readings_path(self.root, b.alias)),
                    ("abbreviations", paths.abbreviations_path(self.root, b.alias)),
                    ("contents and index", paths.navigation_path(self.root, b.alias)),
                ):
                    if path.exists():
                        links.append(f'<a href="{html.escape(path.relative_to(self.root).as_posix())}">{name}</a>')
            said = b.needs_you or "; ".join(b.notes)
            rows.append(
                f'<tr class="{"look" if b.needs_you else ""}"><td>{html.escape(b.alias or "-")}</td><td>{html.escape(b.pdf.name)}</td>'
                f"<td>{html.escape(self.shown(b))}</td><td>{html.escape(said)}</td><td>{' | '.join(links)}</td></tr>"
            )
            data.append({"book": b.alias, "pdf": b.pdf.name, "state": b.state, "needs_you": b.needs_you, "notes": b.notes})
        spent, limit = self.purse.held(), self.settings.limit_usd
        page = (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Books</title><style>'
            "body{font:15px/1.5 system-ui,sans-serif;margin:24px}table{border-collapse:collapse}"
            "td,th{border:1px solid #ccc;padding:4px 10px;text-align:left;vertical-align:top}.look{background:#fff1e6}"
            f"</style></head><body><h1>Books</h1><p>{len(books)} in the inbox, {sum(self.shown(b) == 'done' for b in books)} done, "
            f"{sum(bool(b.needs_you) for b in books)} waiting for you. Spent or out: ${spent:.2f}"
            f"{f' of ${limit:.2f}' if limit else ', no limit set'}. "
            f"Written {time.strftime('%Y-%m-%d %H:%M')}.</p>"
            + "".join(f'<p class="look">{html.escape(why)}</p>' for why in self.away.values() if why)
            + "".join(f'<p class="look">Refused: {html.escape(name)} is {"the same document, with another watermark," if how == "watermark" else "the same file"} as {html.escape(first)} ({html.escape(self.label(alias))}).</p>' for name, alias, first, how in self.twins if name not in self.control.kept_copies)
            + ('<p><a href="abbreviations.csv">Every book\'s abbreviations</a></p>' if (self.root / "abbreviations.csv").exists() else "")
            + "<table><tr><th>book</th><th>file</th><th>state</th><th>why</th><th>output</th></tr>" + "".join(rows) + "</table></body></html>\n"
        )
        (self.root / HOME).mkdir(parents=True, exist_ok=True)
        store.write_json(self.root / HOME / "status.json", {"books": data, "held_usd": round(spent, 4), "limit_usd": limit})
        tmp = self.root / "index.html.tmp"
        tmp.write_text(page, encoding="utf-8", newline="\n")
        os.replace(tmp, self.root / "index.html")


ASKS_A_MODEL = tuple(f"{feature}{end}" for feature in FEATURES for end in ("", "-collect"))
"""The stages that are given the settings' API key."""

OUTLINE_TOKENS = 8000
"""Output cap of the outline request, as the command's own."""


@contextmanager
def only_one(root: Path) -> Iterator[None]:
    """Hold the data directory: two services would run one stage twice and
    each think the other's money unspent. The hold ends with the process."""
    path = root / HOME / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ServiceError("another service is running on this data directory") from error
        yield
