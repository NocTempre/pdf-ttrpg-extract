"""What a book is called where a person reads it (D135).

A book's name is the one a person gave it on the page, else the PDF's own
title, else its file's name. A book may also carry a code, such as the
product code a publisher prints on a series: a person gives it, and one
found in the file's name or the PDF's title is only offered. The short name
a book's folder carries is an id for files and is not shown.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import paths, store, stream

HOME = "_service"  # the service's own folder under the data directory (`service.HOME`)
CODE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,4})[ -]?(\d{1,3})(?![A-Za-z0-9%])")
"""A product code in a file's name or a PDF's title: two to four capitals and
a number of one to three figures. A cover is not searched: its stat lines read
like codes."""


def clean(text: object, most: int) -> str:
    """Printable characters only, one space between words, at most `most` of them."""
    return " ".join("".join(c if c.isprintable() else " " for c in str(text)).split())[:most]


def _held(root: Path, file: str) -> dict:
    path = root / HOME / file
    found = store.read_json(path) if path.exists() else {}
    return found if isinstance(found, dict) else {}


def own_title(root: Path, book: str) -> str:
    """The PDF's own title, as the stream stored its metadata, or before the
    stream is read as the service's register kept it; '' when there is none."""
    held = paths.stream_dir(root, book) / "document.json"
    said = stream.title(store.read_json(held)) if held.exists() else ""  # type: ignore[arg-type]
    return said or next((str(e.get("title") or "") for e in _held(root, "books.json").values() if isinstance(e, dict) and e.get("alias") == book), "")


def file_name(root: Path, book: str) -> str:
    """The name of the file the book was read from, without its ending; '' when the service does not know it."""
    for entry in _held(root, "books.json").values():
        if isinstance(entry, dict) and entry.get("alias") == book and entry.get("path"):
            return Path(str(entry["path"])).stem.replace("_", " ")
    return ""


def name(given: str, own: str, file: str, book: str) -> str:
    """The first of: the name given on the page, the PDF's title, the file's name, the folder's short name."""
    return given or own or file or book


def named(root: Path, book: str) -> str:
    """What the book is called, read from the data directory."""
    return name(_held(root, "control.json").get("names", {}).get(book, ""), own_title(root, book), file_name(root, book), book)


def code(root: Path, book: str) -> str:
    """The code a person gave the book; '' for none."""
    return str(_held(root, "control.json").get("codes", {}).get(book, ""))


def suggest(*texts: str) -> str:
    """The first product code in `texts`, written without a space; '' for none."""
    for text in texts:
        found = CODE.search(text or "")
        if found:
            return found[1] + found[2]
    return ""


def label(name: str, code: str) -> str:
    """How a book is listed: its code before its name, unless the name opens with it."""
    return f"{code} {name}" if code and not name.upper().startswith(code.upper()) else name


def labelled(root: Path, book: str) -> str:
    """The book's code and name, read from the data directory."""
    return label(named(root, book), code(root, book))
