"""Reading and writing the data directory.

Every file the pipeline keeps is written here, deterministically: sorted
keys, LF newlines, UTF-8. The same inputs produce the same bytes, so a diff
between two runs means something changed and never that the writer was noisy.

The store also guards identity. A book directory belongs to one fingerprint
and one Docling version; mixing either would silently attach stored tags to
blocks they were never made for.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, TypeVar

from pydantic import BaseModel

from . import paths
from .models import BookBlocks, BookProfile, Ledger

M = TypeVar("M", bound=BaseModel)


class StoreError(RuntimeError):
    """The data directory holds something that contradicts what is being stored."""


# -- bytes ---------------------------------------------------------------


def dumps(obj: object) -> str:
    """Canonical JSON text for one value."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def write_json(path: Path, obj: object) -> None:
    _atomic_write(path, json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1) + "\n")


def read_json(path: Path) -> object:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_model(path: Path, model: BaseModel) -> None:
    write_json(path, model.model_dump(mode="json"))


def read_model(path: Path, model_type: type[M]) -> M:
    return model_type.model_validate(read_json(path))


def write_jsonl(path: Path, models: Iterable[BaseModel]) -> int:
    """One record per line, in the order given. Returns the record count."""
    lines = [dumps(m.model_dump(mode="json")) for m in models]
    _atomic_write(path, "".join(line + "\n" for line in lines))
    return len(lines)


def jsonl_digest(models: Iterable[BaseModel]) -> str:
    """A digest of the records as `write_jsonl` would write them, so a stored
    file can be compared with records in hand without writing them."""
    text = "".join(dumps(m.model_dump(mode="json")) + "\n" for m in models)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path, model_type: type[M]) -> tuple[M, ...]:
    with open(path, encoding="utf-8") as fh:
        return tuple(model_type.model_validate_json(line) for line in fh if line.strip())


# -- extraction ----------------------------------------------------------


def load_blocks(root: Path, book: str) -> BookBlocks:
    path = paths.blocks_path(root, book)
    if not path.exists():
        raise StoreError(f"no extraction for {book!r}: run extract first")
    return read_model(path, BookBlocks)


def save_extraction(
    root: Path, book: str, doc: dict, blocks: BookBlocks, *, replace: bool = False, run: dict | None = None
) -> None:
    """Save a Docling document and the blocks derived from it.

    Refuses to overwrite a book directory holding a different fingerprint.
    An existing extraction of the same book is only replaced when asked,
    because stored work names the blocks of its extraction and is refused on
    another; `replace=True` is the operator saying they know that. A copy of
    what is written over is kept (`carry.keep_copy`).
    """
    if blocks.book != paths.check_alias(book):
        raise StoreError(f"blocks are for {blocks.book!r}, not {book!r}")
    existing_path = paths.blocks_path(root, book)
    if existing_path.exists():
        existing = read_model(existing_path, BookBlocks)
        if existing.fingerprint != blocks.fingerprint:
            raise StoreError(
                f"{book!r} already holds a different book "
                f"({existing.fingerprint.page_count} pages); choose another alias"
            )
        if not replace:
            raise StoreError(f"{book!r} is already extracted; re-extracting invalidates stored tags (pass replace)")
        from . import carry

        carry.keep_copy(root, book)  # what was ruled on it goes on to the unchanged blocks (D165)
    write_json(paths.docling_json_path(root, book), doc)
    write_model(existing_path, blocks)
    # How the extraction was run (device, host), beside it and outside
    # `BookBlocks`, so recording it never changes an extraction id.
    run_path = paths.book_dir(root, book) / "extraction-run.json"
    if run is not None:
        write_json(run_path, {**run, "extraction": blocks.extraction_id})
    else:
        run_path.unlink(missing_ok=True)


# -- calibration and ledger ---------------------------------------------


def save_profile(root: Path, profile: BookProfile) -> None:
    write_model(paths.profile_path(root, profile.book), profile)


def load_profile(root: Path, book: str) -> BookProfile:
    path = paths.profile_path(root, book)
    if not path.exists():
        raise StoreError(f"no profile for {book!r}: run profile first")
    return read_model(path, BookProfile)


def save_ledger(root: Path, ledger: Ledger) -> None:
    write_model(paths.ledger_path(root, ledger.book), ledger)


def load_ledger(root: Path, book: str) -> Ledger | None:
    path = paths.ledger_path(root, book)
    return read_model(path, Ledger) if path.exists() else None
