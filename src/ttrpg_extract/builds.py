"""The builds a person asks for on the web page: what was asked, whether its
books are ready, the making, the preview and the deleting, and the settings
kept under names (D140, D145, D147, D154; a module of its own since D175).

What was asked is kept in `_service/builds.json` and outlives the service.
The files are made by the commands `export`, `wiki` and `snips`; nothing
here reads or writes a book.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from . import composed, paths, store, stream
from .outcomes import EXIT_GATE, EXIT_OK, EXIT_REFUSED, CutShort

PREVIEW_NAME = "build-tab"
"""The folder under a book's srd/preview the Builds tab's preview is drawn in."""


class Host(Protocol):
    """What the builds need of the service that holds them."""

    books: Sequence  # each with its `alias`, its `pdf` and its `notes`
    settings: object  # `sort_model`
    control: object  # `paused`, `ask`, `wake`
    now: dict  # the step that runs; `build` while a build does

    def label(self, book: str) -> str: ...
    def say(self, line: str) -> None: ...
    def halt(self) -> str: ...  # why nothing is to be started now, or ''
    def perform(self, book: str, stage: str, arguments: Sequence[str], fine: tuple[int, ...], **shown: object) -> int: ...
    def show(self, book: str, arguments: Sequence[str]) -> int | None: ...  # draws a preview, apart from the step that runs
    def why(self, book: str, stage: str, code: int) -> str: ...  # what a stage ended on
    def failed(self, book: str) -> dict: ...  # stage -> how it stopped
    def live(self, book: str, feature: str) -> list[Path]: ...  # the runs in use
    def has_answer(self, book: str, feature: str) -> bool: ...
    def unusable(self, book: str, feature: str) -> str: ...
    def unfit(self, book: str, run: Path) -> str: ...  # why one run cannot be used, or ''


class Builds:
    """Every build asked for, newest last, and the settings kept under names."""

    def __init__(self, root: Path, host: Host) -> None:
        self.root, self.host = root, host
        self.path, self.saved_path = root / "_service" / "builds.json", root / "_service" / "saved-settings.json"
        self.entries: list[dict] = store.read_json(self.path) if self.path.exists() else []  # type: ignore[assignment]
        self.saved: dict[str, dict] = {n: self._kept(v) for n, v in (store.read_json(self.saved_path) if self.saved_path.exists() else {}).items()}  # type: ignore[union-attr]
        self._previewing = threading.Lock()

    @staticmethod
    def _kept(held: object) -> dict:
        """What a name holds: {"settings", "layout"}. A name saved before it
        held a layout (D145) is laid out plain."""
        from .booklayout import PLAIN

        if isinstance(held, Mapping) and isinstance(held.get("settings"), Mapping):
            return {"settings": dict(held["settings"]), "layout": dict(held.get("layout") or PLAIN.settings())}
        return {"settings": dict(held) if isinstance(held, Mapping) else {}, "layout": PLAIN.settings()}

    def save(self, name: str, settings: object, layout: object = None) -> None:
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

    def forget(self, name: str) -> None:
        """Forget settings kept under a name; the builds made by them keep theirs."""
        self.saved = {k: v for k, v in self.saved.items() if k != name}
        store.write_json(self.saved_path, self.saved)

    def ask(self, kind: str, books: Sequence[str], name: str = "", settings: Mapping | None = None, layout: Mapping | str | None = None) -> None:
        """Ask for one version of one or several books, by a preset's name or
        by its settings (D140), laid out by `layout` (D147; plain when none,
        and always plain with the stored redactions, which are Markdown only).
        A book whose passages are not sorted, or that lacks what the layout
        reads, goes to the top of the queue, and the build waits."""
        from .booklayout import PLAIN, Settings
        from .sorting import APART, BUILDS, Recipe, preset_of, recipe_of

        known = {b.alias for b in self.host.books if b.alias}
        books = list(dict.fromkeys(books)) if isinstance(books, list) else []
        if kind not in BUILDS:
            raise ValueError("no such version")
        if not books or not all(isinstance(b, str) and b in known for b in books):
            raise ValueError("no book is picked, or one is not known")
        held, laid = None, None
        if kind not in APART:
            recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)
            kind, held, laid = preset_of(recipe), recipe.settings(), (PLAIN if recipe.redact else Settings.of(layout)).settings()
        base = re.sub(r"[^a-z0-9]+", "-", (str(name) or "-".join(self.host.label(b) for b in books)).lower()).strip("-")[:60].strip("-") or "build"
        ident = f"{base}-{kind}"
        if any(b["id"] == ident and (b["books"] != books or self.settings_of(b) != held or self.laid_out(b) != laid) for b in self.entries):  # two books of one title, or one name given twice: a build replaces only its own
            told = " ".join(books) + (json.dumps(held, sort_keys=True) if kind == "custom" else "") + (json.dumps(laid, sort_keys=True) if laid and laid != PLAIN.settings() else "")
            ident = f"{base[:52].strip('-')}-{hashlib.sha256(told.encode()).hexdigest()[:6]}-{kind}"
        self.entries = [*(b for b in self.entries if b["id"] != ident), {"id": ident, "kind": kind, "books": books, "settings": held, "layout": laid, "state": "waiting", "why": "", "files": []}]
        store.write_json(self.path, self.entries)
        late = [b for b in books if self.unsorted(b, kind, held) or self.unlaid(b, laid)]
        if late:
            self.host.control.ask("include", late, known)
            self.host.control.ask("first", late, known)
        self.host.control.wake.set()

    @staticmethod
    def layout_of(build: Mapping) -> dict | None:
        """How a build is laid out (D147); one asked for before a build held
        it is plain, and a TiddlyWiki has none. A layout this program no
        longer takes raises ValueError."""
        from .booklayout import Settings
        from .sorting import APART

        return None if build["kind"] in APART else Settings.of(build.get("layout")).settings()

    @staticmethod
    def laid_out(build: Mapping) -> dict | None:
        """`layout_of`, or what is held when this program no longer takes it."""
        try:
            return Builds.layout_of(build)
        except ValueError:
            return build.get("layout")

    def unlaid(self, book: str, layout: Mapping | None) -> str:
        """Why a book cannot be laid out so yet, or '': its design is read by
        the stream step, and its pictures cropped by the source step."""
        if not layout:
            return ""
        if layout.get("design") == "book" and not stream.finished(paths.stream_dir(self.root, book), paths.blocks_path(self.root, book)):
            failed = self.host.failed(book).get("stream")
            return f"its design is not read: the stream step stopped: {failed['why']}" if failed else "its design is not read yet: the stream step reads it"
        if layout.get("art") == "kept" and not (paths.source_dir(self.root, book) / "assets" / "pictures.json").exists():
            failed = self.host.failed(book).get("source")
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

        known = {b.alias: b for b in self.host.books if b.alias}
        if book not in known:
            raise ValueError("no book is picked, or one is not known")
        if kind not in (*PRESETS, "custom"):
            raise ValueError("a TiddlyWiki or the rule snips have no pages to preview" if kind in APART else "no such version")
        recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)
        if recipe.redact:
            raise ValueError("a build with the stored redactions is Markdown only: it has no pages to preview")
        kind, held, laid = preset_of(recipe), recipe.settings(), Settings.of(layout).settings()
        if why := self.unsorted(book, kind, held) or self.unlaid(book, laid):
            raise ValueError(f"{self.host.label(book)}: {why}")
        if not self._previewing.acquire(blocking=False):
            raise ValueError("a preview is being drawn; ask again when it is shown")
        home = paths.srd_dir(self.root, book) / "preview" / PREVIEW_NAME
        try:
            (home / "preview.json").unlink(missing_ok=True)
            code = self.host.show(book, [
                "preview", "--book", book, "--kind", kind, *(["--settings", json.dumps(held)] if kind == "custom" else []),
                "--layout", json.dumps(laid), "--pdfs", json.dumps({book: str(known[book].pdf)}), "--name", PREVIEW_NAME,
            ])
        finally:
            self._previewing.release()
        said = home / "preview.json"
        if code != EXIT_OK or not said.is_file():
            raise ValueError(self.host.why(book, "preview", EXIT_REFUSED if code is None else code))
        found: dict = store.read_json(said)  # type: ignore[assignment]
        at, stamp = f"/files/{quote(book)}/srd/preview/{PREVIEW_NAME}/", said.stat().st_mtime_ns  # a new preview is a new address, never one the browser holds
        return {
            "book": book, "pages": [f"{at}{n}?v={stamp}" for n in found["pages"]], "sources": [f"{at}{n}?v={stamp}" if n else None for n in found["sources"]],
            "why_no_source": found["why_no_source"], "nodes": found["nodes"], "of": found["of"], "clean": found["clean"], "seconds": found["seconds"],
        }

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
        from .sorting import Recipe, recipe_of

        recipe = Recipe.of(settings) if settings is not None else recipe_of(kind)
        for want in composed.wants(recipe):
            if want == composed.REDACTIONS:
                if not any(paths.srd_redactions_dir(self.root, book).glob("*.json")):
                    return "it has no stored redaction: the build takes the setting's names out with the redactions stored by the srd-redact command"
            elif why := self._unanswered(book, want, recipe):
                return why
        return ""

    def _unanswered(self, book: str, feature: str, recipe) -> str:
        """Why a build must wait for the answers of a task, or ''. The build
        looks again at what is in them (`composed.ready`)."""
        what, doing, none = {
            "compact": ("its terse lines", "its terse lines are being written at the API", "it has no stored terse lines: they are asked with the compact command and read again with the reread command"),
            "reread": ("the second reading of its terse lines", "its terse lines are being read again at the API", "its terse lines are not read again yet: a section is printed in them only once a second reading finds nothing lost"),
            "sort": ("its sorted passages", "its passages are being sorted at the API", ""),
        }[feature]
        if self.host.has_answer(book, feature):
            if feature == "reread" and (of := self._read_again(book)):
                return of
            return ""
        if feature == "sort" and composed.readings_do(recipe) and any(paths.srd_readings_dir(self.root, book).glob("*.json")):
            return ""
        if why := self.host.unusable(book, feature):
            return f"{what} cannot be used: {why}"
        if any((r / "batch.json").exists() for r in self.host.live(book, feature)):
            return doing
        if none:
            return none
        if not self.host.settings.sort_model:
            return "no model is picked to sort its passages (Models and spending)"
        said = next((n for b in self.host.books if b.alias == book for n in b.notes if n.startswith("no sort: ")), "")
        return said.removeprefix("no sort: ") or "it is in the queue"

    def _read_again(self, book: str) -> str:
        """Why no second reading is of the terse lines in use, or ''. Lines
        asked for again are not those that were read."""
        used = max((r for r in self.host.live(book, "compact") if not self.host.unfit(book, r)), key=lambda r: (r / "raw.jsonl").stat().st_mtime_ns)
        name = used.relative_to(paths.book_dir(self.root, book) / "compact").as_posix()
        if any(store.read_json(r / "batch.json").get("compaction") == name for r in self.host.live(book, "reread") if not self.host.unfit(book, r)):  # type: ignore[union-attr]
            return ""
        return f"its second reading is of other terse lines than those in use ({name}): do the second reading again"

    def make(self) -> None:
        """Make each version asked for whose books are ready."""
        from .booklayout import PLAIN

        for one in [b for b in self.entries if b["state"] == "waiting"]:
            if self.host.control.paused:
                return
            try:
                laid = self.layout_of(one)
                one["why"] = self.host.halt() or "; ".join(f"{b}: {why}" for b in one["books"] if (why := self.unsorted(b, one["kind"], self.settings_of(one)) or self.unlaid(b, laid)))
            except ValueError as error:  # settings this program no longer takes
                one.update(state="stopped", why=f"its settings: {error}")
                store.write_json(self.path, self.entries)
                continue
            if one["why"]:
                continue
            first, *more = one["books"]
            stage = one["kind"] if one["kind"] in ("wiki", "snips") else "export"
            words = [stage, "--book", first, *(["--with", *more] if more else [])]
            if stage == "export":
                words += ["--kind", one["kind"], *(["--settings", json.dumps(self.settings_of(one))] if one["kind"] == "custom" else [])]
                words += ["--layout", json.dumps(laid)] if laid and laid != PLAIN.settings() else []
                words += ["--pdfs", json.dumps({b.alias: str(b.pdf) for b in self.host.books if b.alias in one["books"]})] if laid and laid["design"] == "book" else []
            try:
                code = self.host.perform("_exports", stage, [*words, "--name", one["id"]], (EXIT_OK, EXIT_GATE), build=one["id"], books=list(one["books"]))
            except CutShort:
                one["why"], code = "stopped by you; build it again when you want it", EXIT_REFUSED
            made = paths.exports_dir(self.root) / f"{one['id']}.json"
            if code in (EXIT_OK, EXIT_GATE) and made.exists():
                found: dict = store.read_json(made)  # type: ignore[assignment]
                one.update(state="done", files=found["files"], books_made=found["books"], why="" if found["checks_clean"] else "a check found something to look at; the log says what")
                self.host.say(f"built {one['id']}")
            else:
                one.update(state="stopped", why=one["why"] or self.host.why("_exports", stage, code))
            store.write_json(self.path, self.entries)

    def drop(self, ident: str) -> int:
        """Delete one build: its entry and its own files in the data directory
        (a file another build also lists stays). Not while it is being made.
        A copy already sent to the 'out' folder stays: the service deletes
        nothing there. Returns the files deleted (D154)."""
        one = next((b for b in self.entries if b["id"] == ident), None)
        if one is None:
            raise ValueError("no such build")
        if self.host.now.get("build") == ident:
            raise ValueError("it is being built; stop it first")
        keep = {f for b in self.entries if b is not one for f in b.get("files", ())}
        home = paths.exports_dir(self.root)
        gone = 0
        for name in {*one.get("files", ()), f"{ident}.json"} - keep:
            if not name or "/" in name or "\\" in name or name in (".", "..") or Path(name).name != name:
                continue  # only a bare name directly in the folder of builds
            made = home / name
            if made.is_file():
                made.unlink()
                gone += 1
        self.entries = [b for b in self.entries if b is not one]
        store.write_json(self.path, self.entries)
        self.host.say(f"build {ident} deleted, {gone} file(s)")
        return gone

    def clear(self) -> int:
        """Delete every build that is done or stopped, and its files; one
        waiting or being made stays. Returns the builds deleted."""
        cleared = [b["id"] for b in self.entries if b["state"] in ("done", "stopped") and self.host.now.get("build") != b["id"]]
        for ident in cleared:
            self.drop(ident)
        return len(cleared)
