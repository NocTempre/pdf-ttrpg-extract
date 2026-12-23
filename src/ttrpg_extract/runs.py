"""Every answer a model was paid for, kept until a person deletes it (D129).

A run is one folder: what was asked (`batch.json`) and what came back
(`raw.jsonl`, or `answers.jsonl` while a model that answers at once is not
through). The runs in a book's own folder are in use: the document and the
tags are made from them. A run that gives way to another is moved to

    _service/runs/<book>/<task>/<stamp>/

and can be put back in use from there. Nothing here deletes a run but `drop`.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

from . import store

NOTE = "place.json"
"""Beside a stored run: where it lay in its book's folder, and when it was answered."""

Kept = Sequence[tuple[str, str]]
"""(task, the folder of a book its runs lie in)."""


def turns(batch: Path) -> bool:
    """Whether a batch is asked in turns, of a model that answers at once."""
    return str(store.read_json(batch).get("batch_id", "")).startswith("turns-")  # type: ignore[union-attr]


def live(home: Path, feature: str, folder: str) -> list[Path]:
    """The folders of a book's runs in use or on their way, for one task."""
    deep = "*/" if feature == "tag" else "*/*/"
    return sorted({p.parent for name in ("batch.json", "raw.jsonl") for p in (home / folder).glob(deep + name)})


def out(run: Path) -> bool:
    """Whether a batch of it is at the API: sent, not answered, and not asked in turns."""
    return (run / "batch.json").exists() and not (run / "raw.jsonl").exists() and not turns(run / "batch.json")


def shelf(root: Path, book: str, feature: str) -> Path:
    return root / "_service" / "runs" / book / feature


def _when(run: Path) -> float:
    held = run / "batch.json"
    noted = store.read_json(held).get("answered_at") if held.exists() else None  # type: ignore[union-attr]
    return float(noted) if noted else next((p.stat().st_mtime for p in (run / "raw.jsonl", run / "answers.jsonl", held) if p.exists()), time.time())


def shelve(root: Path, book: str, feature: str, run: Path, home: Path, empty: bool = False, whole: bool = False) -> str:
    """Move a run out of `home`, the book's folder it lies in. Its name on
    the shelf, or '' for one with no answer in it, unless `empty`: a batch
    that may have been billed though its answers cannot be had. `whole`: it
    goes with its whole book, which is started over, and not to be asked again (D165)."""
    if not empty and not any((run / name).exists() for name in ("raw.jsonl", "answers.jsonl")):
        return ""
    when, to = _when(run), shelf(root, book, feature)
    to.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(when))
    ident = next(i for n in range(1, 10_000) if not (to / (i := f"{stamp}-{n}")).exists())
    store.write_json(run / NOTE, {"at": run.relative_to(home).as_posix(), "when": when, "shelved": time.time(), "whole": whole})
    os.replace(run, to / ident)
    return ident


def put_by(root: Path, book: str, feature: str, run: Path, home: Path) -> str:
    """Move a run's own files to the shelf and leave its folder, which may
    hold other runs, before a run of another extraction is written there."""
    part = run / "put-by"
    part.mkdir(exist_ok=True)
    for name in ("batch.json", "requests.jsonl", "raw.jsonl", "answers.jsonl", "carried.jsonl"):
        if (run / name).exists():
            os.replace(run / name, part / name)
    ident = shelve(root, book, feature, part, home, whole=True)
    note = shelf(root, book, feature) / ident / NOTE
    store.write_json(note, {**store.read_json(note), "at": run.relative_to(home).as_posix()})  # type: ignore[dict-item]
    return ident


def stored(root: Path, book: str, feature: str, ident: str) -> Path:
    """The folder of one stored run; ValueError when there is none of that name."""
    top = shelf(root, book, feature)
    if not top.is_dir() or ident not in {p.name for p in top.iterdir()}:
        raise ValueError("no such stored run")
    return top / ident


def restore(root: Path, book: str, feature: str, ident: str, home: Path) -> Path:
    """Put a stored run back where it lay. Its file's time is now, so that what is made from it is made again."""
    run = stored(root, book, feature, ident)
    note: dict = store.read_json(run / NOTE)  # type: ignore[assignment]
    back = home / str(note["at"])
    shutil.rmtree(back, ignore_errors=True)  # the runs in use were put away before; what is left holds no answer
    back.parent.mkdir(parents=True, exist_ok=True)
    os.replace(run, back)
    (back / NOTE).unlink()
    if (back / "batch.json").exists():
        store.write_json(back / "batch.json", {**store.read_json(back / "batch.json"), "answered_at": note["when"]})  # type: ignore[dict-item]
    if (back / "raw.jsonl").exists():
        os.utime(back / "raw.jsonl")
    return back


def drop(root: Path, book: str, feature: str, ident: str) -> None:
    shutil.rmtree(stored(root, book, feature, ident))


def told(run: Path, feature: str, state: str, ident: str = "") -> dict:
    """What a person needs to tell one run from another. No word of the book."""
    held = run / "batch.json"
    batch: dict = store.read_json(held) if held.exists() else {}  # type: ignore[assignment]
    answers = next((run / n for n in ("raw.jsonl", "answers.jsonl") if (run / n).exists()), None)
    got = sum(1 for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()) if answers else 0
    return {
        "id": ident, "feature": feature, "state": state, "model": str(batch.get("model", "")) or run.name, "connection": str(batch.get("connection", "")),
        "effort": batch.get("effort") or "", "answers": got, "requests": batch.get("requests"), "when": _when(run),
        "spend_id": str(batch.get("spend_id", "")), "usage": batch.get("usage"),
    }


def listed(root: Path, book: str, home: Path, kept: Kept) -> list[dict]:
    """Every run of a book, by task: those in use or on their way first, then the stored ones, newest first."""
    found = []
    for feature, folder in kept:
        for run in live(home, feature, folder):
            found.append(told(run, feature, "in use" if (run / "raw.jsonl").exists() else "at the API" if out(run) else "being answered"))
        top = shelf(root, book, feature)
        for run in sorted(top.iterdir(), reverse=True) if top.is_dir() else ():
            found.append(told(run, feature, "stored" if (run / "raw.jsonl").exists() else "stored, not complete", run.name))
    return found


def adopt(root: Path, kept: Kept) -> int:
    """Take in what was set aside before there was a shelf, where the next one set aside would have written over it."""
    count = 0
    for cleared in sorted((root / "_service" / "cleared").glob("*")):
        for feature, folder in kept:
            for home in (cleared / feature, cleared / "all" / "book"):
                count += sum(bool(shelve(root, cleared.name, feature, run, home)) for run in live(home, feature, folder))
    return count
