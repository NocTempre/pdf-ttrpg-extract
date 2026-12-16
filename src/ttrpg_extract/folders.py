"""The two folders a person sees, when they are not the service's own (D120).

`in` is where a person puts PDFs and `out` is where finished books appear;
both may be on a network drive. The service works on its own disk and copies:
PDFs from `in` to its inbox, and what is made to be read from its data
directory to `out`. So it goes on when the drive is away, and no stage reads
or writes over the network.

- Neither folder is ever made. A drive that is not attached leaves an empty
  folder behind, and a folder made there would fill the machine's own disk.
- Nothing is ever deleted, in either, but a second copy of a book's document a
  person deletes on the page (D136). A PDF taken away from `in` stays known.
- A PDF still on its way to `in` is left until it has stopped changing.
- A file gets its name in the other place only when it is there whole.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

from . import paths, store

RESTED = 120.0
"""Seconds since a PDF's own time after which it is not taken to be still arriving."""

SLACK = 2.0
"""Seconds two times of one file may differ: some network and FAT drives keep only even seconds."""

TOP = ("index.html", "abbreviations.csv")
OF_A_BOOK = ("readings.json", "abbreviations.json")
PARTIAL = ".part"


def trouble(name: str, folder: Path) -> str:
    """Why the folder cannot be used now, or ''."""
    try:
        next(iter(os.scandir(folder)), None)
    except OSError as error:
        return f"the '{name}' folder {folder} cannot be read ({error.strerror or type(error).__name__}): is the drive attached?"
    return ""


def _copy(source: Path, target: Path) -> None:
    """Copy whole or not at all, with the file's own time."""
    stat = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + PARTIAL)
    try:
        shutil.copyfile(source, part)
        if part.stat().st_size != stat.st_size:
            raise OSError(f"{source.name} changed while it was copied")
        os.utime(part, ns=(stat.st_mtime_ns, stat.st_mtime_ns))
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


class Inward:
    """PDFs from `in` to the inbox."""

    def __init__(self, folder: Path, inbox: Path) -> None:
        self.folder, self.inbox = folder, inbox
        self.seen: dict[Path, tuple[int, int]] = {}  # size and time on the pass before

    def _here(self, pdf: Path, size: int, mtime_ns: int) -> bool:
        try:
            own = (self.inbox / pdf.relative_to(self.folder)).stat()
        except OSError:
            return False
        return own.st_size == size and abs(own.st_mtime_ns - mtime_ns) <= SLACK * 1e9

    def take(self) -> tuple[int, str]:
        """(PDFs copied, what is wrong or ''). One that is new to this pass
        and was changed just now waits for the next."""
        if why := trouble("in", self.folder):
            return 0, why
        copied, why, marks = 0, "", {}
        try:
            found = sorted(p for p in self.folder.rglob("*") if p.suffix.lower() == ".pdf")
        except OSError as error:
            return 0, f"the 'in' folder {self.folder} could not be read to its end ({error.strerror or type(error).__name__})"
        for pdf in found:
            try:
                stat = pdf.stat()
                mark = marks[pdf] = (stat.st_size, stat.st_mtime_ns)
                if not stat.st_size or self._here(pdf, *mark):
                    continue
                if time.time() - stat.st_mtime < RESTED and self.seen.get(pdf) != mark:
                    continue
                _copy(pdf, self.inbox / pdf.relative_to(self.folder))
                copied += 1
            except OSError as error:
                why = f"{pdf.name} was not copied from the 'in' folder: {error.strerror or error}"
        self.seen = marks
        return copied, why


class Outward:
    """What is made to be read, from the data directory to `out`. What was
    sent is kept in a file of the service's own, so an unchanged book costs
    no look at the drive."""

    def __init__(self, root: Path, folder: Path, record: Path) -> None:
        self.root, self.folder, self.record = root, folder, record
        kept = store.read_json(record) if record.exists() else {}
        self.sent: dict[str, list[int]] = kept["files"] if isinstance(kept, dict) and kept.get("folder") == str(folder) else {}  # type: ignore[assignment]

    def files(self, book: str | None) -> Iterator[Path]:
        """What a person reads of one book, or of the whole library when None."""
        if book is None:
            yield from (self.root / name for name in TOP)
            # What was built of one book or several, without the record of each build (D141).
            yield from sorted(p for p in paths.exports_dir(self.root).glob("*") if p.is_file() and p.suffixes != [".json"])
            return
        home = paths.book_dir(self.root, book)
        yield from (home / name for name in OF_A_BOOK)
        yield from sorted(paths.source_dir(self.root, book).rglob("*"))
        yield from sorted(p for p in (home / "srd").glob("*") if p.suffix in (".pdf", ".md"))

    def send(self, book: str | None) -> tuple[int, str]:
        """(files copied, what is wrong or '')."""
        new = []
        for path in self.files(book):
            if path.is_file():
                stat, name = path.stat(), path.relative_to(self.root).as_posix()
                if self.sent.get(name) != [stat.st_size, stat.st_mtime_ns]:
                    new.append((path, name, [stat.st_size, stat.st_mtime_ns]))
        if not new:
            return 0, ""
        if why := trouble("out", self.folder):
            return 0, why
        copied = 0
        try:
            for path, name, mark in new:
                _copy(path, self.folder / name)
                self.sent[name] = mark
                copied += 1
        except OSError as error:
            return copied, f"{name} was not copied to the 'out' folder: {error.strerror or error}"
        finally:
            if copied:
                self.record.parent.mkdir(parents=True, exist_ok=True)
                store.write_json(self.record, {"folder": str(self.folder), "files": self.sent})
        return copied, ""
