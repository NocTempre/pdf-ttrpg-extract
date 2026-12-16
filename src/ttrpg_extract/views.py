"""What the service's page shows of a book for a person to read (D127).

The stored files are made for the next step and not for the eye. This turns
them into what the Inspect tab draws: a page's text by its kind with its
tables and pictures in place, the OCR reading of the same page as paragraphs
and as lines where they stand, and for the whole book its tables, pictures,
abbreviations, and the places where the two readings disagree. Nothing is
made or decided here; each view names the file it was read from.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import paths, readings, srdmd, store
from .sorting import VERSIONS

if TYPE_CHECKING:
    from .service import Service

WHOLE = ("tables", "pictures", "style", "abbreviations", "readings", "contents")
"""The views of a whole book."""

SAYS = {
    readings.NO_TEXT: "table with no text in the extract",
    readings.LOOSE: "table whose rows and columns are lost",
    readings.UNDECODABLE: "characters the PDF's text cannot name",
    readings.DIFFERS: "the two readings differ",
    readings.OUTSIDE: "print the extract has in no block",
    readings.UNSEEN: "text where OCR reads nothing",
    readings.LETTERING: "print inside a picture",
}

GAP, ALIKE, INDENT = 0.7, 1.3, 0.7
"""Lines are one paragraph when they stand under each other by less than GAP
of a line's height, are alike in height by ALIKE, and the lower one is not
set in by INDENT of it."""

GUTTER = 6.0
"""Points of white from top to bottom that part two columns."""

_ENTRY = re.compile(r"<!-- (\{.*?\}) -->\n(.*?)(?=\n<!-- |\Z)", re.S)
_ITEM = re.compile(r"^(?:[•●▪·■◆*–-]\s*\S|\d{1,2}[.)]\s)")

_held: tuple[object, dict] = (None, {})  # the document last looked at; replaced whole, since several requests read it at once


def _json(path: Path) -> dict:
    return store.read_json(path) if path.exists() else {}  # type: ignore[return-value]


def _book(worker: Service, book: str) -> dict | None:
    """A book's document by page and by kind, its findings, and what each version left out."""
    global _held
    root = worker.root
    source = paths.source_dir(root, book)
    document = source / f"{book}.md"
    if book not in {b.alias for b in list(worker.books)} or not document.exists():
        return None
    reports = {v: paths.srd_dir(root, book) / f"{book}-{v}.report.json" for v in VERSIONS}
    found = paths.readings_path(root, book)
    key = (str(document), *(p.stat().st_mtime_ns if p.exists() else 0 for p in (document, found, *reports.values())))
    if _held[0] == key:
        return _held[1]
    entries, pages, titles = [], {}, {}
    differ: dict[str, set[str]] = {}
    findings = _json(found).get("findings", [])
    for f in findings:
        if f.get("id"):
            differ.setdefault(f["id"], set()).add(f["kind"])
    for held, text in _ENTRY.findall(document.read_text(encoding="utf-8")):
        meta, text = json.loads(held), text.strip()
        blocks = [b for b in meta.get("blocks", ()) if isinstance(b, dict)]
        ids, kind = [b.get("id") for b in blocks], meta.get("kind", "")
        asset = meta.get("asset") or {}
        entry = {
            "text": text, "kind": kind, "tags": meta.get("tags", []), "ids": ids, "folio": meta.get("folio"),
            "plain": "" if kind in ("table", "picture") else srdmd.parse_block(text)[1],
            "found": sorted({SAYS.get(k, k) for i in ids for k in differ.get(i, ())}),
            "under": titles.get(meta.get("under"), ""),
            "spans": [s for b in blocks if not b.get("lettering") for s in b.get("spans", ())],
        }
        if kind in ("heading", "section_heading"):
            titles[meta.get("id")] = entry["plain"]
        if kind == "table":
            entry["rows"] = _rows(source, asset)
        if kind == "picture":
            entry.update(file=asset.get("file"), px=asset.get("px"), why=asset.get("why", ""), layers=asset.get("layers", []), crop=asset.get("crop"))
        if asset.get("turned"):
            entry["turned"] = asset["turned"]  # printed turned on the page, and shown upright (D131)
        entries.append(entry)
        for at in sorted({b.get("page") for b in blocks if b.get("page")}):
            pages.setdefault(at, []).append(entry)
    made = {
        "entries": entries, "pages": pages, "findings": findings,
        "reports": {v: store.read_json(p) for v, p in reports.items() if p.exists()},
        "count": sum(1 for _ in paths.source_audit_dir(root, book).glob("page-*.html")),
    }
    _held = (key, made)
    return made


def _rows(source: Path, asset: Mapping) -> list[list[str]]:
    """A table's cells from the file beside the document, which the document names and nothing else can."""
    path = (source / str(asset.get("file") or "")).resolve()
    if not asset.get("file") or not path.is_relative_to(source.resolve()) or not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def page_of(worker: Service, book: str, page: int) -> dict | None:
    """One page of a book: each entry of its document, with its tags and what
    each version made of it, and the OCR reading of the page."""
    held = _book(worker, book)
    if held is None:
        return None
    entries = []
    for entry in held["pages"].get(page, ()):
        fate = {}
        for v, report in held["reports"].items():
            out = [report["left_out"][i] for i in entry["ids"] if i in report["left_out"]]
            cut = [why for i in entry["ids"] for why in report["cut"].get(i, ())]
            fate[v] = ["out", out[0]] if out and len(out) == len(entry["ids"]) else ["part", (out + cut)[0]] if out or cut else ["kept", ""]
        entries.append({**entry, "versions": fate})
    return {"book": book, "page": page, "pages": held["count"], "entries": entries, "ocr": _read(worker.root, book, page, held["findings"])}


def _read(root: Path, book: str, page: int, findings: Sequence[Mapping]) -> dict | None:
    """The OCR of a page: its lines where they stand, and as paragraphs. None when it was not read."""
    path = paths.ocr_dir(root, book) / f"page-{page:04d}.json"
    if not path.exists():
        return None
    data = _json(path)
    here = [f for f in findings if f["page"] == page and f["kind"] != readings.UNSEEN]
    lines = []
    for x0, top, x1, bottom, text, score in data["lines"]:
        x, y = (x0 + x1) / 2, (top + bottom) / 2
        said = [SAYS.get(f["kind"], f["kind"]) for f in here if f["box"][0] <= x <= f["box"][2] and f["box"][1] <= y <= f["box"][3]]
        lines.append({"box": [x0, top, x1, bottom], "text": text, "sure": round(score, 2), "weak": score < readings.SCORE_MIN, "found": said[:1]})
    return {"size": data["size"], "lines": lines, "text": paragraphs(lines), "unseen": sum(1 for f in findings if f["page"] == page and f["kind"] == readings.UNSEEN)}


def paragraphs(lines: Sequence[Mapping]) -> list[dict]:
    """OCR lines as paragraphs in reading order. The engine gives lines alone;
    what stands together is told from where it stands, so a table comes out
    column by column, and the view of the lines in their places is the truer one."""
    groups: list[list[Mapping]] = []
    for line in sorted(lines, key=lambda x: (x["box"][1], x["box"][0])):
        x0, top, x1, bottom = line["box"]
        tall = bottom - top or 1.0
        best = None
        for group in groups:
            a0, a1, a2, a3 = group[-1]["box"]
            if not -0.6 * tall <= top - a3 <= GAP * tall or not 1 / ALIKE <= tall / ((a3 - a1) or 1.0) <= ALIKE or min(x1, a2) - max(x0, a0) < 0.5 * min(x1 - x0, a2 - a0):
                continue
            left = min(g["box"][0] for g in group)
            if _ITEM.match(line["text"]) or left + INDENT * tall < x0 < left + 5 * tall and not _ITEM.match(group[0]["text"]):
                continue
            if best is None or a3 > best[-1]["box"][3]:
                best = group
        if best is None:
            groups.append([line])
        else:
            best.append(line)
    usual = statistics.median([x["box"][3] - x["box"][1] for x in lines]) if lines else 1.0
    out = []
    for box, group in _in_order([(_around(g), g) for g in groups]):
        high = statistics.median(x["box"][3] - x["box"][1] for x in group) / (usual or 1.0)
        words = ""
        for x in group:
            words += ("" if not words or words.endswith("-") else " ") + x["text"]
        out.append({"text": words, "box": box, "level": 2 if high >= 1.9 else 3 if high >= 1.4 else 0, "weak": any(x["weak"] for x in group),
                    "found": sorted({k for x in group for k in x["found"]})})
    return out


def _around(group: Sequence[Mapping]) -> list[float]:
    boxes = [x["box"] for x in group]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _parts(found: list, low: int, high: int, gap: float) -> list[list]:
    """`found` cut wherever nothing stands for `gap` points along one side."""
    out: list[list] = []
    reach = float("-inf")
    for one in sorted(found, key=lambda x: x[0][low]):
        if not out or one[0][low] - reach >= gap:
            out.append([])
        out[-1].append(one)
        reach = max(reach, one[0][high])
    return out


def _in_order(found: list) -> list:
    """Column by column, and what stands across the columns in its place between them."""
    columns = _parts(found, 0, 2, GUTTER)
    if len(columns) > 1:
        return [x for c in columns for x in _in_order(c)]
    bands = _parts(found, 1, 3, 0.0)
    if len(bands) < 2:
        return sorted(found, key=lambda x: (x[0][1], x[0][0]))
    joined = [bands[0]]
    for band in bands[1:]:
        if len(_parts(joined[-1] + band, 0, 2, GUTTER)) > 1:  # the same white runs on through both
            joined[-1] = joined[-1] + band
        else:
            joined.append(band)
    return [x for b in joined for x in (_in_order(b) if len(b) < len(found) else sorted(b, key=lambda y: (y[0][1], y[0][0])))]


def whole(worker: Service, book: str, what: str) -> dict | None:
    """One of the views of a whole book, or None."""
    held = _book(worker, book) if what in WHOLE else None
    if held is None:
        return None
    root, out = worker.root, {"book": book, "what": what}
    if what == "style":
        home = paths.stream_dir(root, book)
        data, held_by = _json(home / "style.json"), _json(home / "document.json")
        return {**out, "file": "stream/" if data else "", "rows": data.get("styles", []), "style": data, "metadata": held_by.get("metadata", {}), "bookmarks": held_by.get("bookmarks", [])}
    if what == "readings":
        data = _json(paths.readings_path(root, book))
        rows = [{"page": f["page"], "kind": SAYS.get(f["kind"], f["kind"]), "lines": f["lines"], "letters": f["letters"], "snippet": f["snippet"]} for f in data.get("findings", ())]
        return {**out, "file": "readings.json" if data else "", "rows": rows, "pages": data.get("pages", 0), "unread": data.get("unread", []), "compared": data.get("lines", {})}
    if what == "contents":
        data = _json(paths.navigation_path(root, book))
        pages = {b["id"]: b["spans"][0]["page"] for b in _json(paths.blocks_path(root, book)).get("blocks", ()) if b.get("spans")} if data else {}
        rows = [{**r, "at": pages.get(r.get("heading"))} for r in data.get("contents", ())]
        return {**out, "file": "navigation.json" if data else "", "rows": rows, "index": data.get("index", []),
                "counts": {k: data.get(k) for k in ("contents_pages", "index_pages", "headings", "headings_named", "stream", "outline")}}
    if what == "abbreviations":
        data = _json(paths.abbreviations_path(root, book))
        rows = [{"short": short, "words": sense["words"], "printed": x["printed"], "at": [[p["page"], p.get("folio")] for p in sense["at"]]}
                for short, x in data.get("abbreviations", {}).items() for sense in x["senses"]]
        return {**out, "file": "abbreviations.json" if data else "", "rows": rows, "unexplained": sorted(data.get("unexplained", {}).items(), key=lambda x: (-x[1], x[0]))}
    kind = what.removesuffix("s")
    sizes = _json(paths.blocks_path(root, book)).get("page_sizes", {})  # the same measure the boxes are in
    rows = []
    for entry in held["entries"]:
        if entry["kind"] != kind:
            continue
        places = []
        for at, *box in entry["spans"]:
            places.append({"page": at, "box": box, "size": sizes.get(str(at))})
        rows.append({k: entry.get(k) for k in ("folio", "under", "found", "rows", "file", "px", "why", "turned", "layers", "crop") if k in entry} | {"places": places})
    if kind == "picture":
        # Art the PDF puts on a page that no picture block holds: the extraction missed it (D131).
        made = _json(paths.stream_dir(root, book) / "style.json")
        missed = [
            {"file": m["file"], "small": m.get("small"), "px": m["px"], "places": [{"page": m["page"], "box": m["box"], "size": sizes.get(str(m["page"]))}]}
            for m in made.get("missed", ())
        ]
        return {**out, "file": "source/assets/", "rows": rows, "missed": missed, "stream": bool(made)}
    return {**out, "file": "source/assets/", "rows": rows}
