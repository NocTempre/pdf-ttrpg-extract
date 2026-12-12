"""The index writer: entries, instances, and heading containers to JSONL,
SQLite, and a manifest.

`entries.jsonl`, `instances.jsonl`, and `containers.jsonl` are the deterministic
artifacts: the same inputs give the same bytes. The containers are made here
from the calibration alone (`containers.contain`), so every index holds them
and they need no tagging; they are outside the shrink check and outside search. `manifest.json` records their sha256 and counts.
`index.sqlite` is derived from the same records and is not hashed.

A build that would hold fewer entries or instances than the index already in
`out_dir` is refused before anything is written, and a build for a different
book is always refused. Files are built in a temporary sibling directory and
moved into place only after every one of them was produced.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from . import containers, tables, textnorm
from .calibration import Calibration
from .models import Block, Container, Entry, IndexManifest, Instance

ENTRIES_FILE = "entries.jsonl"
INSTANCES_FILE = "instances.jsonl"
CONTAINERS_FILE = "containers.jsonl"
MANIFEST_FILE = "manifest.json"
SQLITE_FILE = "index.sqlite"


class IndexRefusedError(Exception):
    """The build was refused before anything was written."""


class ShrinkError(IndexRefusedError):
    """The new build holds fewer entries or instances than the existing index."""


class IdentityError(IndexRefusedError):
    """The existing index is for a different book alias or fingerprint, or its
    manifest cannot be read."""


class IndexInputError(ValueError):
    """The entries or instances do not fit the book they were built for."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


def _box(block: Block) -> list[dict[str, Any]]:
    return [
        {"block_id": block.id, "page": s.page, "bbox": s.bbox.model_dump(mode="json")} for s in block.spans
    ]


def _block(cal: Calibration, block_id: str, owner: str) -> Block:
    block = cal.by_id.get(block_id)
    if block is None:
        raise IndexInputError(f"{owner}: block {block_id!r} is not in book {cal.book.book!r}")
    return block


def _block_text(block: Block) -> str:
    # A table's rows and cells are the structure: each cell is cleaned by
    # itself, so collapsing whitespace cannot fuse rows or drop a cell.
    if block.label == "table":
        # A list of labelled values is printed as label and value: the bullet
        # column and the leader dots are decoration and are not carried.
        pairs = tables.labelled_values(block)
        if pairs is not None:
            return "\n".join(f"{label} | {value}" for label, value in pairs)
        rows = (
            " | ".join(textnorm.clean(cell) for cell in row.split(" | ")) for row in block.text.strip().split("\n")
        )
        return "\n".join(rows)
    return textnorm.clean(block.text)


def _join(cal: Calibration, blocks: list[Block]) -> str:
    """Blocks separated by a blank line, except where one sentence turned a
    column or page: the earlier block does not end a sentence and the later one
    opens lower-case. That joins with a single space."""
    parts: list[str] = []
    prev: Block | None = None
    for block in blocks:
        text = _block_text(block)
        if prev is not None:
            turned = cal.turn(prev, block) != "none"
            if turned and not textnorm.ends_sentence(prev.text) and textnorm.opens_lowercase(block.text):
                parts.append(" ")
            else:
                parts.append("\n\n")
        parts.append(text)
        prev = block
    return "".join(parts)


def entry_record(cal: Calibration, entry: Entry) -> dict[str, Any]:
    if entry.book != cal.book.book:
        raise IndexInputError(f"{entry.entry_id}: entry is for book {entry.book!r}, not {cal.book.book!r}")
    body = [_block(cal, bid, entry.entry_id) for bid in entry.block_ids]
    record = entry.model_dump(mode="json")
    record["attachments"] = [
        {"block_id": a.block_id, "role": a.role, "text": _block_text(_block(cal, a.block_id, entry.entry_id))}
        for a in entry.attachments
    ]
    record["folios"] = [cal.folio(p) for p in entry.pages]
    record["boxes"] = [box for b in body for box in _box(b)]
    record["text"] = _join(cal, body)
    # Present only when a body block is a list of labelled values. The entry's
    # term is the key the rows share: (term, label, value).
    pairs = [list(pair) for b in body for pair in tables.labelled_values(b) or ()]
    if pairs:
        record["labelled_values"] = pairs
    return record


def instance_record(cal: Calibration, instance: Instance) -> dict[str, Any]:
    if instance.book != cal.book.book:
        raise IndexInputError(f"{instance.instance_id}: instance is for book {instance.book!r}, not {cal.book.book!r}")
    block = _block(cal, instance.block_id, instance.instance_id)
    record = instance.model_dump(mode="json")
    record["folio"] = cal.folio(instance.page)
    record["box"] = _box(block)[0]
    return record


def container_record(
    cal: Calibration,
    container: Container,
    entry_ids: tuple[str, ...],
    claimed: set[str] | frozenset[str],
    child_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """A container as the index holds it. `entry_ids` are the entries with a
    body block or an attachment in it; `claimed_block_ids` are its blocks
    that an entry, an attachment, or an instance claims. Held and claimed stay
    two lists: the container holds all of `block_ids` either way. A block that
    is not claimed was left out only if a request asked about its page, which
    the index does not record. `child_ids`
    are the containers under it, each opened by a body-size heading."""
    if container.book != cal.book.book:
        raise IndexInputError(f"{container.container_id}: container is for book {container.book!r}, not {cal.book.book!r}")
    heading = _block(cal, container.heading_id, container.container_id) if container.heading_id is not None else None
    body = [_block(cal, bid, container.container_id) for bid in container.block_ids]
    record = container.model_dump(mode="json")
    # A table ruled to open with a name is called by its first cell, and is
    # one of its own blocks: its box is listed once.
    named = container.heading_kind == "name_table"
    record["title"] = "" if heading is None else tables.ruled_name(cal, heading) if named else textnorm.clean(heading.text)
    record["folios"] = [cal.folio(p) for p in container.pages]
    record["boxes"] = [box for b in ([heading] if heading is not None and not named else []) + body for box in _box(b)]
    record["text"] = _join(cal, body)
    record["child_ids"] = list(child_ids)
    record["entry_ids"] = list(entry_ids)
    record["claimed_block_ids"] = [b.id for b in body if b.id in claimed]
    return record


def _jsonl(records: list[dict[str, Any]]) -> bytes:
    lines = (json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) for r in records)
    return "".join(line + "\n" for line in lines).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def read_manifest(out_dir: Path | str) -> IndexManifest | None:
    """The manifest in `out_dir`, or None when there is none. A manifest that
    exists but cannot be parsed raises."""
    path = Path(out_dir) / MANIFEST_FILE
    if not path.is_file():
        return None
    return IndexManifest.model_validate_json(path.read_bytes())


def _check_existing(
    out_dir: Path, manifest: IndexManifest, entries: int, instances: int, allow_shrink: bool
) -> None:
    try:
        old = read_manifest(out_dir)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        if allow_shrink:
            return
        raise IdentityError(f"existing manifest in {out_dir} is unreadable ({type(exc).__name__}); pass allow_shrink to replace it") from exc
    if old is None:
        return
    if old.book != manifest.book or old.fingerprint != manifest.fingerprint:
        raise IdentityError(
            f"existing index is for {old.book!r} {old.fingerprint}, build is for {manifest.book!r} {manifest.fingerprint}"
        )
    if allow_shrink:
        return
    if entries < old.entry_count or instances < old.instance_count:
        raise ShrinkError(
            f"build has {entries} entries and {instances} instances; existing index has "
            f"{old.entry_count} and {old.instance_count}. Pass allow_shrink=True to replace it."
        )


# --------------------------------------------------------------------------
# SQLite
# --------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE entries (
    id INTEGER PRIMARY KEY,
    entry_id TEXT NOT NULL UNIQUE,
    book TEXT NOT NULL,
    term TEXT NOT NULL,
    kind TEXT NOT NULL,
    pages TEXT NOT NULL,
    folios TEXT NOT NULL,
    block_ids TEXT NOT NULL,
    boxes TEXT NOT NULL,
    stop TEXT NOT NULL,
    seams INTEGER NOT NULL,
    quote TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE instances (
    id INTEGER PRIMARY KEY,
    instance_id TEXT NOT NULL UNIQUE,
    book TEXT NOT NULL,
    term TEXT NOT NULL,
    block_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    folio INTEGER NOT NULL,
    box TEXT NOT NULL,
    quote TEXT NOT NULL
);
CREATE INDEX instances_term ON instances (term);
CREATE TABLE containers (
    id INTEGER PRIMARY KEY,
    container_id TEXT NOT NULL UNIQUE,
    book TEXT NOT NULL,
    heading_id TEXT,
    heading_kind TEXT,
    parent_id TEXT,
    title TEXT NOT NULL,
    pages TEXT NOT NULL,
    folios TEXT NOT NULL,
    block_ids TEXT NOT NULL,
    boxes TEXT NOT NULL,
    entry_ids TEXT NOT NULL,
    claimed_block_ids TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE container_blocks (
    block_id TEXT PRIMARY KEY,
    container_id TEXT NOT NULL
);
CREATE VIRTUAL TABLE entries_fts USING fts5(term, text);
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _build_sqlite(
    path: Path, entries: list[dict[str, Any]], instances: list[dict[str, Any]], held: list[dict[str, Any]]
) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_SCHEMA)
        for i, e in enumerate(entries, start=1):
            conn.execute(
                "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    i, e["entry_id"], e["book"], e["term"], e["kind"], _dumps(e["pages"]), _dumps(e["folios"]),
                    _dumps(e["block_ids"]), _dumps(e["boxes"]), e["stop"], e["seams"], e["quote"], e["text"],
                ),
            )
            conn.execute("INSERT INTO entries_fts (rowid, term, text) VALUES (?,?,?)", (i, e["term"], e["text"]))
        for i, r in enumerate(instances, start=1):
            conn.execute(
                "INSERT INTO instances VALUES (?,?,?,?,?,?,?,?,?)",
                (i, r["instance_id"], r["book"], r["term"], r["block_id"], r["page"], r["folio"], _dumps(r["box"]), r["quote"]),
            )
        for i, c in enumerate(held, start=1):
            conn.execute(
                "INSERT INTO containers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    i, c["container_id"], c["book"], c["heading_id"], c["heading_kind"], c["parent_id"], c["title"], _dumps(c["pages"]),
                    _dumps(c["folios"]), _dumps(c["block_ids"]), _dumps(c["boxes"]), _dumps(c["entry_ids"]),
                    _dumps(c["claimed_block_ids"]), c["text"],
                ),
            )
            # A table that opens its container is also its first block: one row.
            members = list(dict.fromkeys(([c["heading_id"]] if c["heading_id"] is not None else []) + c["block_ids"]))
            conn.executemany("INSERT INTO container_blocks VALUES (?,?)", [(b, c["container_id"]) for b in members])
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Write
# --------------------------------------------------------------------------


def write_index(
    out_dir: Path | str,
    cal: Calibration,
    entries: tuple[Entry, ...] | list[Entry],
    instances: tuple[Instance, ...] | list[Instance],
    prompt_version: str,
    *,
    allow_shrink: bool = False,
) -> IndexManifest:
    """Write the index for one book into `out_dir` and return its manifest.

    Raises `IdentityError` or `ShrinkError` (both `IndexRefusedError`) before
    writing anything, and `IndexInputError` when a record names a block that
    the book does not hold."""
    out = Path(out_dir)
    entry_records = [entry_record(cal, e) for e in entries]
    instance_records = [instance_record(cal, i) for i in instances]
    ids = [r["entry_id"] for r in entry_records]
    if len(set(ids)) != len(ids):
        raise IndexInputError("duplicate entry_id in entries")
    iids = [r["instance_id"] for r in instance_records]
    if len(set(iids)) != len(iids):
        raise IndexInputError("duplicate instance_id in instances")

    # Made from the calibration alone; the entries only say what is claimed.
    found = containers.contain(cal)
    inside = containers.entries_in(found, entries)
    claimed = containers.claimed_blocks(entries, instances)
    under = containers.children(found)
    container_records = [
        container_record(cal, c, inside.get(c.container_id, ()), claimed, under.get(c.container_id, ())) for c in found
    ]

    entries_bytes = _jsonl(entry_records)
    instances_bytes = _jsonl(instance_records)
    containers_bytes = _jsonl(container_records)
    manifest = IndexManifest(
        book=cal.book.book,
        fingerprint=cal.book.fingerprint,
        docling_version=cal.book.docling_version,
        prompt_version=prompt_version,
        entry_count=len(entry_records),
        instance_count=len(instance_records),
        container_count=len(container_records),
        files={
            ENTRIES_FILE: _sha256(entries_bytes),
            INSTANCES_FILE: _sha256(instances_bytes),
            CONTAINERS_FILE: _sha256(containers_bytes),
        },
    )
    manifest_bytes = (json.dumps(manifest.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    _check_existing(out, manifest, len(entry_records), len(instance_records), allow_shrink)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}.tmp-"))
    try:
        (tmp / ENTRIES_FILE).write_bytes(entries_bytes)
        (tmp / INSTANCES_FILE).write_bytes(instances_bytes)
        (tmp / CONTAINERS_FILE).write_bytes(containers_bytes)
        (tmp / MANIFEST_FILE).write_bytes(manifest_bytes)
        _build_sqlite(tmp / SQLITE_FILE, entry_records, instance_records, container_records)
        out.mkdir(exist_ok=True)
        # The manifest goes last: a crash before it leaves the old manifest, whose
        # hashes no longer match, rather than a new manifest over old data.
        for name in (ENTRIES_FILE, INSTANCES_FILE, CONTAINERS_FILE, SQLITE_FILE, MANIFEST_FILE):
            os.replace(tmp / name, out / name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return manifest


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"\w+")


def _match_expr(query: str) -> str | None:
    """Plain words only: every word is quoted, so FTS operators, quotes, and
    punctuation in the query are inert. Words are ANDed."""
    words = [w for w in _TOKEN.findall(query) if w.replace("_", "")]
    return " ".join(f'"{w}"' for w in words) or None


def search(db_path: Path | str, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Entries matching the query's words in term or text, best rank first.
    `snippet` is at most 40 characters of the entry's opening quote."""
    expr = _match_expr(query)
    if expr is None or limit <= 0:
        return []
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT e.term, e.kind, e.pages, e.folios, e.entry_id, e.quote "
            "FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid "
            "WHERE entries_fts MATCH ? ORDER BY bm25(entries_fts, 4.0, 1.0), e.id LIMIT ?",
            (expr, limit),
        ).fetchall()
    finally:
        conn.close()
    return [
        {
            "term": term,
            "kind": kind,
            "pages": json.loads(pages),
            "folios": json.loads(folios),
            "entry_id": entry_id,
            "snippet": textnorm.snippet(quote),
        }
        for term, kind, pages, folios, entry_id, quote in rows
    ]
