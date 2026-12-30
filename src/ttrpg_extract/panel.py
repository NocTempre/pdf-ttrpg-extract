"""The service's web page: what runs, what waits, and a few buttons (D121).

Served by the service itself from the standard library. It shows structure
only: names, states, counts, and the line a stage ended on. A key can be
entered and replaced, and is never sent back.
With a password in the settings the page asks for it, and can then open a
book's files and change the models and the limit on spend; without one it can
do neither. It is plain HTTP, for a home network and not for the internet.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

from . import connections, folders, ocr, paths, runs, service, store, stream, views
from .views import page_of

if TYPE_CHECKING:
    from .service import Service

LOCAL = (".local", ".lan", ".home", ".home.arpa", ".internal")


OPEN = ("source", "srd", "ocr", "stream")
"""The folders of a book whose files the page opens, beside the files named in `folders.OF_A_BOOK`."""

NAMES = {"outline": "outline", "fixes": "corrections", "depicts": "pictures", "tag": "mechanics", "parts": "rule parts", "ties": "amounts", "sort": "passages", "compact": "terse lines", "reread": "read again"}


COLUMNS: tuple[dict, ...] = (
    {"key": "extracted", "label": "PDF extracted", "llm": False, "needs": (), "uses": (), "redo": "all", "says": "Docling's blocks and the book's profile: every later step reads them"},
    {"key": "stream", "label": "PDF stream", "llm": False, "needs": ("extracted",), "uses": (), "redo": "stream", "says": "What the PDF itself holds: fonts, pictures, links, bookmarks"},
    {"key": "images", "label": "Page images", "llm": False, "needs": ("extracted",), "uses": ("stream", "outline", "tag", "parts", "ties", "sort"), "redo": "images", "says": "The source document and each page drawn with its tags; made again when an answer comes"},
    {"key": "ocr", "label": "OCR", "llm": False, "needs": ("extracted",), "uses": (), "redo": "ocr", "says": "A second reading of every page, from its picture"},
    {"key": "readings", "label": "OCR compared", "llm": False, "needs": ("extracted", "ocr"), "uses": (), "redo": "", "says": "Where the OCR and the extraction disagree"},
    {"key": "abbreviations", "label": "Abbreviations", "llm": False, "needs": ("extracted",), "uses": (), "redo": "", "says": "Each short form, and the page that says what it stands for"},
    {"key": "navigation", "label": "Contents and index", "llm": False, "needs": ("extracted",), "uses": ("stream", "outline"), "redo": "", "says": "The book's contents, bookmarks and index matched to its headings and blocks, with no model (D132)"},
    {"key": "outline", "label": "Outline", "llm": True, "needs": ("extracted",), "uses": (), "redo": "outline", "says": "Where each of the book's parts begins"},
    {"key": "fixes", "label": "Corrections", "llm": True, "needs": ("extracted", "images", "ocr"), "uses": ("stream", "abbreviations", "navigation"), "redo": "fixes", "says": "Where the extraction, the OCR and the page image disagree, what the page prints; stored beside the extraction, not applied (R1)"},
    {"key": "depicts", "label": "Pictures", "llm": True, "needs": ("extracted", "images", "ocr"), "uses": (), "redo": "depicts", "says": "What each picture shows, a creature, a map, a character, a diagram or an ornament, and short subject words; sent as its crop, only where OCR found no purchaser's line in it"},
    {"key": "tag", "label": "Mechanics", "llm": True, "needs": ("extracted",), "uses": (), "redo": "tag", "says": "Where each game mechanic is defined and used"},
    {"key": "parts", "label": "Rule parts", "llm": True, "needs": ("outline",), "uses": (), "redo": "parts", "says": "The parts of each rule"},
    {"key": "ties", "label": "Amounts", "llm": True, "needs": ("outline",), "uses": (), "redo": "ties", "says": "What each amount is of, and when it holds"},
    {"key": "sort", "label": "Passages", "llm": True, "needs": ("outline",), "uses": (), "redo": "sort", "says": "What each passage is, and who may read it; the Builds tab needs it"},
    {"key": "compact", "label": "Terse lines", "llm": True, "needs": ("outline",), "uses": (), "redo": "compact", "says": "Each section's sentences said again in fewer words, each line citing them; the ultra-lite needs it (D148)"},
    {"key": "reread", "label": "Read again", "llm": True, "needs": ("compact",), "uses": (), "redo": "reread", "says": "A second reading of the terse lines; a section prints in them only when it finds nothing lost (D148)"},
)
"""The page's columns, in order. `needs`: a step that does not start without
these (as `Service.advance` and `_asks` hold it). `uses`: read when there,
and the step runs without. A model step (`llm`) is off until a model is
picked for it, and stands in the LLM queue; the others stand in the
extraction queue (D168)."""

EXTRACT, MODEL = "extract", "model"
"""The two queues a book stands in, each done by itself (D168). The builds are the third."""

PLAIN = (".md", ".csv", ".jsonl", ".txt", ".log")

_steps: list = [0.0, None, {}]  # when the books' files were last looked at, for which service, and what was there


def queue_of(stage: str) -> str:
    """The queue a stage of the service belongs to. `requests` writes what the mechanics step sends."""
    return MODEL if stage.removesuffix("-collect") in (*service.FEATURES, "requests") else EXTRACT


def _stands(table: dict, document: bool) -> dict[str, str]:
    """Where a book stands in each queue: open, done, or none where no model
    is asked for anything. Neither queue looks at the other. Pages drawn again
    because an answer came do not open the extraction again: they are there."""
    here = {c["key"]: table[c["key"]][0] for c in COLUMNS if not c["llm"]}
    asked = {table[c["key"]][0] for c in COLUMNS if c["llm"]}
    if document and here["images"] == "running":
        here["images"] = "done"
    return {
        EXTRACT: "done" if document and set(here.values()) <= {"done", "off"} else "open",
        MODEL: "open" if asked - {"done", "off"} else "done" if "done" in asked else "none",
    }


def steps(worker: Service, alias: str, now: dict) -> tuple[dict, list[list[str]]]:
    """(how far each step of a book is, the links to its files). A step is
    [state, detail]: done, running, sent, stopped, waiting, off, or later for
    the one that is not built."""
    root, at = worker.root, f"/files/{alias}/"
    home, source, read = paths.book_dir(root, alias), paths.source_dir(root, alias), paths.ocr_dir(root, alias)
    stage = now.get("stage", "") if now and now.get("book") == alias else ""
    failed, again = worker._failed(alias), worker.control.redo.get(alias, ())

    def step(done: bool, stages: tuple[str, ...], detail: str = "", on: bool = True) -> list[str]:
        if "all" in again or any(stages[0] in service.REDO[s][1] for s in again):
            return ["waiting", "to be done again"]
        if stage in stages:
            return ["running", detail]
        if any(s in failed for s in stages):
            return ["stopped", next(failed[s]["why"] for s in stages if s in failed)]
        return ["done", ""] if done else ["waiting", detail] if on else ["off", ""]

    pages = ocr.finished(read, ())
    got = 0 if pages or not read.is_dir() else sum(1 for _ in read.glob("page-*.json"))
    table: dict = {"models": {}}
    for feature, folder in service.KEPT:
        deep = "*/" if feature == "tag" else "*/*/"
        one = step(any((home / folder).glob(f"{deep}raw.jsonl")), (feature, f"{feature}-collect"), on=bool(worker.model(alias, feature)))
        if one[0] == "done" and (why := worker.unusable(alias, feature)):
            one = ["stopped", f"its answers cannot be used: {why}. Ask again, or put another run in use"]
        elif one[0] in ("waiting", "off") and any((home / folder).glob(f"{deep}batch.json")):
            one = ["sent", ""]
        elif one[0] == "waiting" and feature == "depicts" and worker.no_pictures(alias):
            one = ["done", "no picture to ask"]
        elif one[0] == "waiting" and (why := next((n.split(": ", 1)[1] for n in _notes(worker, alias) if n.startswith(f"no {feature}: ")), "")):
            one = ["waiting", why[:160]]
        shelf = runs.shelf(root, alias, feature)
        used = sorted({str(store.read_json(r / "batch.json").get("model", "")) for r in worker.live(alias, feature) if (r / "batch.json").exists()} - {""})
        table[feature] = one
        table["models"][feature] = {"models": used, "stored": sum(1 for _ in shelf.iterdir()) if shelf.is_dir() else 0}
    drawn = paths.source_audit_dir(root, alias) / "index.html"
    blocks = paths.blocks_path(root, alias).exists()
    table.update({
        "extracted": step(blocks, ("extract", "profile")),
        "stream": step(stream.finished(paths.stream_dir(root, alias), paths.blocks_path(root, alias)), ("stream",)),
        "images": step(drawn.exists(), ("source",)),
        "ocr": step(pages, ("ocr",), f"{got} pages" if got else "", on=worker.settings.ocr),
        "readings": step(paths.readings_path(root, alias).exists(), ("readings",), on=worker.settings.ocr),
        "abbreviations": step(paths.abbreviations_path(root, alias).exists(), ("abbreviations",)),
        "navigation": step(paths.navigation_path(root, alias).exists(), ("navigation",)),
    })
    table["queues"] = _stands(table, drawn.exists() and (source / f"{alias}.md").exists())
    spoilt = [f"{NAMES[f]}: {table[f][1]}" for f in service.FEATURES if table[f][0] == "stopped" and not {f, f"{f}-collect"} & set(failed)]
    table["stuck"] = {q: (spoilt if q == MODEL else []) + [f"{NAMES.get(stage, stage)}: {f['why']}" for stage, f in failed.items() if queue_of(stage) == q and (f["refused"] or f["tries"] >= service.TRIES)] for q in (EXTRACT, MODEL)}
    links = [[name, at + path] for name, path, there in (
        ("Markdown", f"source/{quote(alias)}.md", source / f"{alias}.md"),
        ("Page images", "source/audit/index.html", drawn),
        ("PDF stream", "stream/", paths.stream_dir(root, alias)),
        ("OCR comparison (JSON)", "readings.json", paths.readings_path(root, alias)),
        ("Abbreviations (JSON)", "abbreviations.json", paths.abbreviations_path(root, alias)),
        ("Contents and index (JSON)", "navigation.json", paths.navigation_path(root, alias)),
        ("SRDs", "srd/", home / "srd"),
        ("All files", "source/", source),
    ) if there.exists()] if worker.settings.panel_password else []
    return table, links


def _notes(worker: Service, alias: str) -> list[str]:
    """What the service noted about a book, such as why a model step waits."""
    return next((list(b.notes) for b in list(worker.books) if b.alias == alias), [])


def _all_steps(worker: Service) -> dict[str, tuple[dict, list[list[str]]]]:
    """Every book's steps, looked up at most every few seconds."""
    if _steps[1] is not worker or time.time() - _steps[0] > 4:
        now = worker.now
        _steps[:] = [time.time(), worker, {b.alias: steps(worker, b.alias, now) for b in list(worker.books) if b.alias}]
    return _steps[2]


def opened(worker: Service, path: str) -> Path | None:
    """The file or folder of a book that `/files/...` names, or None."""
    book, *rest = [x for x in unquote(path.split("?")[0]).split("/")[2:] if x] or [""]
    if book == "_exports" and len(rest) == 1:
        made = paths.exports_dir(worker.root) / rest[0]
        return made if rest[0] in {f for b in list(worker.builds) for f in b["files"]} and made.is_file() else None
    if rest == ["pdf"]:
        return next((b.pdf for b in list(worker.books) if b.alias == book and b.pdf.exists()), None)
    if not rest or book not in {b.alias for b in list(worker.books)}:
        return None
    if rest[0] not in OPEN and not (len(rest) == 1 and rest[0] in folders.OF_A_BOOK):
        return None
    top = (paths.book_dir(worker.root, book) / rest[0]).resolve()
    try:
        found = top.joinpath(*rest[1:]).resolve()
    except (OSError, ValueError):
        return None
    return found if found.is_relative_to(top) and found.exists() else None


def _loopback(address: str) -> bool:
    """Whether the page was asked for from this very machine."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    return ip.is_loopback or bool(getattr(ip, "ipv4_mapped", None) and ip.ipv4_mapped.is_loopback)


def show_in_folder(found: Path) -> bool:
    """Open this machine's file manager at a file (selected) or a folder.
    False where there is none to open: a service with no desktop. The path is
    one `opened` resolved inside the data directory, passed as an argument,
    never through a shell. Tests put their own in its place."""
    if os.name == "nt":
        # explorer returns 1 when it has opened the window, so its code says nothing
        subprocess.Popen(["explorer", f"/select,{found}"] if found.is_file() else ["explorer", str(found)])  # noqa: S603, S607
        return True
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(found)])  # noqa: S603, S607
        return True
    if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(found if found.is_dir() else found.parent)])  # noqa: S603, S607
        return True
    return False


def reveal(worker: Service, ref: str, local: bool, opener: Callable[[Path], bool] | None = None) -> dict:
    """Where a linked file or folder of the page is, and, for a page opened on
    this machine, its file manager opened there. `ref` is a `/files/...` link
    the page drew; a path of the caller's own is never taken (D154)."""
    found = opened(worker, ref) if ref.startswith("/files/") else None
    if found is None:
        raise ValueError("no such file")
    found = found.resolve()
    shown = bool(local and (opener or show_in_folder)(found))
    return {**worker.where(found), "opened": shown}


def listing(folder: Path, at: str) -> str:
    """A folder as a page of links."""
    rows = [(not p.is_dir(), p.name) for p in folder.iterdir()]
    links = "".join(f'<li><a href="{quote(name)}{"" if is_file else "/"}">{html.escape(name)}{"" if is_file else "/"}</a></li>' for is_file, name in sorted(rows))
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(at)}</title><style>:root{{color-scheme:light dark}}body{{font:15px/1.6 system-ui,sans-serif;margin:24px}}'
            f'ul{{list-style:none;padding:0;columns:260px}}</style><h1 style="font-size:18px">{html.escape(at)}</h1><ul>{links}</ul></html>')


_card: list = [0.0, None]  # when the graphics card was last asked, and what it said


def card() -> dict | None:
    """How busy the graphics card is, or None when there is none to ask. Asked at most every few seconds."""
    if time.time() - _card[0] > 4:
        _card[:] = [time.time(), None]
        try:
            said = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5, check=True).stdout.splitlines()[0]
            busy, used, total, warm = (int(x) for x in said.split(","))
            _card[1] = {"busy": busy, "used_mb": used, "total_mb": total, "celsius": warm}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    return _card[1]


def batches(worker: Service) -> dict:
    """What is out at the API, and the last answers that came back with what each cost."""
    out, back = [], []
    for ident, row in worker.purse.rows().items():
        feature, book = str(row.get("stage", "")), str(row.get("book", ""))
        one = {"book": book, "feature": feature, "model": row.get("model", ""), "cancelling": [book, feature] in worker.control.cancelled}
        if "usd" in row:
            if row["usd"]:
                back.append({**one, "usd": row["usd"]})
            continue
        home = paths.book_dir(worker.root, book) / {"tag": "tags"}.get(feature, feature)
        sent = next((p for p in home.glob("*/batch.json" if feature == "tag" else "*/*/batch.json") if store.read_json(p).get("spend_id") == ident), None)
        log, said = worker._log(book, f"{feature}-collect"), ""
        if log.exists():
            said = next((x.split(": ", 1)[1] for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.startswith("batch ") and ": " in x), "")[:120]
        out.append({**one, "at_most_usd": row["at_most_usd"], "requests": store.read_json(sent).get("requests") if sent else None,
                    "seconds": round(time.time() - sent.stat().st_mtime) if sent else None, "said": said})
    return {"out": out, "back": back[-8:][::-1]}


def take_in(worker: Service, name: str, size: int, read: Callable[[int], bytes]) -> str:
    """Store one PDF sent from the page in the inbox; '' or why it is refused.
    It gets its name only when it is whole, and no file is written over."""
    if Path(name).name != name or not name.lower().endswith(".pdf") or len(name) > 180 or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name) or name.startswith("."):
        return "the file's name cannot be used, or it is not a .pdf"
    if size <= 0 or shutil.disk_usage(worker.root).free - size < service.ROOM:
        return "there is not enough room on the disk for it"
    if (worker.inbox / name).exists():
        return f"a file named {name} is there already"
    part, digest, left = worker.inbox / f"{name}.{threading.get_ident()}.part", hashlib.sha256(), size
    try:
        with open(part, "wb") as fh:
            while left:
                piece = read(min(left, 1 << 20))
                if not piece:
                    return "it did not arrive whole"
                if left == size and not piece.startswith(b"%PDF-"):
                    return "it is not a PDF"
                digest.update(piece)
                fh.write(piece)
                left -= len(piece)
        twin = worker.register.books.get(digest.hexdigest())
        if twin is not None and Path(twin["path"]).exists():
            return f"it is the same file as {Path(twin['path']).name} ({twin['alias']})"
        os.replace(part, worker.inbox / name)
    finally:
        part.unlink(missing_ok=True)
    worker.say(f"{name} was added on the web page")
    worker.control.wake.set()
    return ""


def _built(worker: Service, now: dict) -> tuple[int, int] | None:
    """(books begun, books in the build) while a build runs: each book's first line in its log ("-- book: ...")."""
    if now.get("book") != "_exports" or not now.get("books"):
        return None
    log = worker._log("_exports", now["stage"])
    begun = sum(1 for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if line.startswith("-- ")) if log.exists() else 0
    return min(begun, len(now["books"])), len(now["books"])


def _titled(build: dict, worker: Service) -> str:
    """What a build is, in words, and how it is laid out (D147)."""
    from .booklayout import Settings
    from .sorting import BUILDS, Recipe, describe

    held = worker.settings_of(build)
    try:
        what = describe(Recipe.of(held)) if held is not None else BUILDS.get(build["kind"], build["kind"])
        laid = Settings.of(build.get("layout")).describe() if build["kind"] != "wiki" else ""
    except ValueError:
        return "settings this program no longer takes"
    return f"{what}, {laid}" if laid else what


def _pages(worker: Service, now: dict) -> tuple[int, int] | None:
    """(pages read, pages in the book) while OCR runs."""
    if now.get("stage") != "ocr":
        return None
    if "pages" not in now:
        now["pages"] = len(store.load_blocks(worker.root, now["book"]).page_sizes)
    return sum(1 for _ in paths.ocr_dir(worker.root, now["book"]).glob("page-*.json")), now["pages"]


def _kind_of(ref: str, held) -> str:
    """The kind of connection a model reference is asked at."""
    c = held.get(connections.split(ref)[0])
    return c.kind if c is not None else connections.ANTHROPIC


def _keyed() -> bool:
    """Whether the machine itself holds an Anthropic key."""
    try:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or paths.read_api_key())
    except (OSError, ValueError):
        return False


def state(worker: Service) -> dict:
    now, control, disk = worker.now, worker.control, shutil.disk_usage(worker.root)
    books, place = [], {a: i for i, a in enumerate(worker.queue())}
    digests = {b["alias"]: d for d, b in list(worker.register.books.items())}
    for b in list(worker.books):
        skipped = b.alias in control.skip
        shown = "running" if now and now["book"] == b.alias else "left out" if skipped else worker.shown(b)
        books.append({
            "book": b.alias, "title": worker.title(b), "code": worker.code(b), "suggest": worker.suggested_code(b), "pdf": b.pdf.name, "state": shown, "needs_you": b.needs_you or worker.needs.get(b.alias, ""), "notes": "; ".join(b.notes),
            "said": {EXTRACT: [n for n in b.notes if n.startswith("another version of ")], MODEL: [n for n in b.notes if not n.startswith("another version of ")]},
            "skipped": skipped, "place": place.get(b.alias), "sha256": digests.get(b.alias, ""),
        })
    try:
        pages = _pages(worker, now)
    except (OSError, ValueError, KeyError):
        pages = None
    try:
        built = _built(worker, now)
    except OSError:
        built = None
    from .booklayout import ART_WORDS, DESIGNS, MOST_COLUMNS
    from .sorting import BUILDS, HEADING_RULES, KINDS, PRESETS, READERS

    waiting = [b["id"] for b in worker.builds if b["state"] == "waiting" and b["id"] != now.get("build")]

    chosen, looked = worker.settings, _all_steps(worker)
    for b in books:
        b["steps"], b["links"] = looked.get(b["book"], (None, []))
        page = next((h for n, h in b["links"] if n == "Page images"), "")
        b["cover"] = page.replace("index.html", "page-0001.jpg")
    held, own = chosen.connections, chosen.connections.get(connections.ANTHROPIC) or connections.Connection(connections.ANTHROPIC, "anthropic", "Anthropic")
    models = [(m, m, own.name, p) for m, p in {**service.PRICES, **chosen.prices, **own.models}.items()]
    models += [(connections.join(c.id, m), m, c.name, p) for c in held.values() if c.id != own.id for m, p in ({**service.PRICES, **c.models} if c.kind == "anthropic" else c.models).items()]
    return {
        "connections": [{**connections.shown(own), "has_key": bool(own.key or chosen.api_key or _keyed()), "fixed": own.id not in held}, *(connections.shown(c) for c in held.values() if c.id != own.id)] if chosen.panel_password else [],
        "presets": connections.PRESETS,
        "card": card(), "can_set": bool(chosen.panel_password), "book_limit_usd": chosen.book_limit_usd,
        "models": [{"model": ref, "name": name, "at": at, "in": p[0], "out": p[1], "kind": (kind := _kind_of(ref, held)), **{k: v for k, v in connections.OPTIONS[kind].items() if k != "says"}} for ref, name, at, p in models],
        "kinds": connections.OPTIONS, "key_shapes": [[start, next(i for i, p in enumerate(connections.PRESETS) if p["name"] == n)] for start, n in connections.KEY_SHAPES],
        "columns": COLUMNS, "names": NAMES,
        "features": [{"name": f, "label": label, "model": chosen.model(f), "answered": worker.answers[f][0], "out": worker.answers[f][1]} for f, label in service.FEATURES.items()],
        "versions": BUILDS, "builds": [{**{k: b[k] for k in ("id", "kind", "books", "state", "why", "files")}, "settings": worker.settings_of(b), "layout": worker._laid(b), "title": _titled(b, worker), "place": waiting.index(b["id"]) + 1 if b["id"] in waiting else None} for b in reversed(worker.builds)],
        "recipes": {n: p.recipe.settings() for n, p in PRESETS.items()}, "saved": getattr(worker, "saved", {}), "choices": {"kinds": dict(KINDS), "readers": dict(READERS), "headings": dict(HEADING_RULES)},
        "layouts": {"design": dict(DESIGNS), "art": dict(ART_WORDS), "most_columns": MOST_COLUMNS},
        "api": batches(worker), "hold": control.hold, "twins": [{"pdf": n, "book": a, "first": f, "how": h, "kept": n in control.kept_copies} for n, a, f, h in worker.twins],
        "paused": control.paused, "halt": worker.halt(), "away": [w for w in worker.away.values() if w],
        "now": {"book": now["book"], "stage": now["stage"], "queue": "build" if now.get("build") else queue_of(now["stage"]), "seconds": round(time.time() - now["since"]), "pages": pages, "build": now.get("build"), "books": now.get("books"), "built": built} if now else None,
        "books": books, "held_usd": round(worker.purse.held(), 4), "limit_usd": worker.settings.limit_usd,
        "free_gb": round(disk.free / 1e9, 1), "disk_gb": round(disk.total / 1e9, 1),
        "lines": [[time.strftime("%H:%M:%S", time.localtime(t)), line] for t, line in list(worker.lines)[-60:]],
    }


def _near(host: str) -> bool:
    """Whether the page was asked for by an address or a home network's name.
    A page elsewhere that points its own name at this machine is refused."""
    name = host.rsplit(":", 1)[0] if host.count(":") == 1 else host.split("]")[0].lstrip("[")
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return bool(name) and ("." not in name or name.lower().endswith(LOCAL))


def start(worker: Service, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    """Serve the page from a thread that ends with the process."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _open(self) -> None:
            """One file of a book, or a folder as links. What a book's file holds can run nothing and reach nothing here."""
            found = opened(worker, self.path) if worker.settings.panel_password else None
            if found is None:
                self._json(404, {"error": "no such file"})
                return
            if found.is_dir() and not self.path.split("?")[0].endswith("/"):
                self.send_response(301)
                self.send_header("Location", quote(unquote(self.path.split("?")[0])) + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = listing(found, unquote(self.path)[7:]).encode() if found.is_dir() else None
            ending = found.suffix.lower()
            kind = "text/html; charset=utf-8" if body is not None or ending == ".html" else "text/plain; charset=utf-8" if ending in PLAIN else mimetypes.guess_type(found.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body) if body is not None else found.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            if ending == ".html" and found.parent == paths.exports_dir(worker.root):
                # A built TiddlyWiki runs its own scripts, in a sandbox of another origin than the page's, so it reaches neither the page's password nor its requests (D138).
                self.send_header("Content-Security-Policy", "sandbox allow-scripts allow-popups allow-modals allow-downloads; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src 'self' data: blob:; font-src data:; frame-ancestors 'self'")
            elif ending != ".pdf":  # a browser shows no PDF in a sandbox
                self.send_header("Content-Security-Policy", "sandbox allow-popups allow-same-origin; default-src 'none'; frame-ancestors 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'")
            self.end_headers()
            if body is not None:
                self.wfile.write(body)
            else:
                with open(found, "rb") as fh:
                    shutil.copyfileobj(fh, self.wfile)

        def _json(self, code: int, value: object) -> None:
            self._send(code, "application/json", json.dumps(value).encode())

        def _known(self) -> bool:
            """Whether the password, if there is one, was given. Any user name will do."""
            password = worker.settings.panel_password
            if not password:
                return True
            kind, _, given = self.headers.get("Authorization", "").partition(" ")
            try:
                word = base64.b64decode(given).partition(b":")[2] if kind == "Basic" else b""
            except ValueError:
                word = b""
            if hmac.compare_digest(word, password.encode()):
                return True
            if given:
                time.sleep(1)
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Books", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

        def do_GET(self) -> None:  # noqa: N802
            if not _near(self.headers.get("Host", "")):
                self._json(403, {"error": "open this page by its address"})
            elif not self._known():
                return
            elif self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path in ("/icon.svg", "/favicon.ico"):  # a browser asks for the second by itself, for the books' own pages
                self._send(200, "image/svg+xml", ICON)
            elif self.path == "/state":
                self._json(200, state(worker))
            elif self.path.startswith("/page/") and worker.settings.panel_password:
                _, _, book, page, *_rest = [*self.path.split("/"), "", ""]
                found = page_of(worker, unquote(book), int(page) if page.isdigit() else 0)
                self._json(200 if found else 404, found or {"error": "no such page, or the book has no document yet"})
            elif self.path.startswith("/view/") and worker.settings.panel_password:
                _, _, book, what, *_rest = [*self.path.split("/"), "", ""]
                found = views.whole(worker, unquote(book), what)
                self._json(200 if found else 404, found or {"error": "no such view, or the book has no document yet"})
            elif self.path.startswith("/runs/") and worker.settings.panel_password:
                try:
                    self._json(200, worker.runs_of(unquote(self.path[len("/runs/"):])))
                except ValueError as error:
                    self._json(404, {"error": str(error)})
            elif self.path.startswith("/files/"):
                self._open()
            else:
                self._json(404, {"error": "no such page"})

        def do_POST(self) -> None:  # noqa: N802
            # Another site's page cannot set this header without being allowed to, and nothing here allows it.
            if not _near(self.headers.get("Host", "")) or self.headers.get("X-Panel") != "1":
                self._json(403, {"error": "refused"})
                return
            if not self._known():
                return
            if self.path.startswith("/upload?name="):
                if not worker.settings.panel_password:
                    self._json(403, {"error": "PDFs can be added here only when the settings give the page a password"})
                    return
                why = take_in(worker, unquote(self.path[len("/upload?name="):]), int(self.headers.get("Content-Length", "0") or 0), self.rfile.read)
                self._json(409 if why else 200, {"error": why})
                return
            try:
                asked = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 200_000)))
                if asked["action"] == "set":
                    if not worker.settings.panel_password:
                        self._json(403, {"error": "the page can change this only when the settings give it a password"})
                        return
                    worker.choose(asked["changes"])
                    self._json(200, state(worker))
                    return
                if asked["action"] in ("connect", "disconnect", "try"):
                    if not worker.settings.panel_password:
                        self._json(403, {"error": "connections are changed here only when the settings give the page a password"})
                        return
                    if asked["action"] == "try":
                        self._json(200, {"models": worker.try_connection(asked["connection"])})
                        return
                    if asked["action"] == "connect":
                        worker.connect(asked["connection"])
                    else:
                        worker.disconnect(str(asked.get("id", "")))
                    self._json(200, state(worker))
                    return
                books = asked.get("books", [])
                if asked["action"] == "reveal":
                    if not worker.settings.panel_password:
                        raise ValueError("files are shown here only when the settings give the page a password")
                    self._json(200, reveal(worker, str(asked.get("file", "")), _loopback(self.client_address[0]), OPENER[0]))
                    return
                if asked["action"] == "estimate":
                    self._json(200, worker.estimate(books, [str(f) for f in asked.get("steps", [])], str(asked.get("model", "")), asked.get("again", True) is not False))
                    return
                if asked["action"] in ("task", "cancel", "use", "drop"):
                    if not worker.settings.panel_password:
                        raise ValueError("runs are asked for, cancelled and deleted here only when the settings give the page a password")
                    step, run = str(asked.get("step", "")), str(asked.get("run", ""))
                    if asked["action"] == "task":  # several tasks of the picked books at one model (a "level"), all checked before any changes
                        worker.tasks(books, [str(one) for one in asked.get("steps") or [step]], str(asked.get("model", "")), asked.get("again", True) is not False)
                    elif asked["action"] == "cancel":
                        worker.cancel(books, step)
                    elif asked["action"] == "use":
                        worker.use_run(books[0], step, run)
                    else:
                        worker.drop_run(books[0], step, run)
                    _steps[1] = None
                elif asked["action"] in ("drop_copy", "keep_copy", "show_copy"):
                    if not worker.settings.panel_password:
                        raise ValueError("files are deleted here only when the settings give the page a password")
                    name = str(asked.get("pdf", ""))
                    worker.drop_copy(name) if asked["action"] == "drop_copy" else worker.keep_copy(name, asked["action"] == "keep_copy")
                elif asked["action"] == "rename":
                    if "name" in asked:
                        worker.rename(books[0], str(asked["name"]))
                    if "code" in asked:
                        worker.recode(books[0], str(asked["code"]))
                elif asked["action"] == "cut":
                    worker.cut()
                elif asked["action"] == "redo":
                    if not worker.settings.panel_password:
                        raise ValueError("a step can be done again from here only when the settings give the page a password")
                    worker.again(str(asked.get("step", "")), books)
                    _steps[1] = None  # looked at again at once
                elif asked["action"] == "save_settings":
                    worker.save_settings(str(asked.get("name", "")), asked.get("settings"), asked.get("layout"))
                elif asked["action"] == "forget_settings":
                    worker.forget_settings(str(asked.get("name", "")))
                elif asked["action"] in ("drop_build", "clear_builds"):
                    if not worker.settings.panel_password:
                        raise ValueError("builds are deleted here only when the settings give the page a password")
                    worker.drop_build(str(asked.get("id", ""))) if asked["action"] == "drop_build" else worker.clear_builds()
                elif asked["action"] == "build":
                    held, laid = asked.get("settings"), asked.get("layout")
                    worker.build(str(asked.get("kind", "")), books, str(asked.get("name", "")), held if isinstance(held, dict) else None, laid if isinstance(laid, dict) else None)
                elif asked["action"] == "preview":  # the book's own pages are shown beside it, so only with the password, as its files are (D147)
                    if not worker.settings.panel_password:
                        raise ValueError("a preview is drawn here only when the settings give the page a password")
                    held, laid = asked.get("settings"), asked.get("layout")
                    picked = books[0] if isinstance(books, list) and books else ""
                    self._json(200, worker.preview(str(picked), str(asked.get("kind", "")), held if isinstance(held, dict) else None, laid if isinstance(laid, dict) else None))
                    return
                else:
                    worker.control.ask(str(asked["action"]), books if isinstance(books, list) else [None], {b.alias for b in list(worker.books) if b.alias})
                    if asked["action"] == "skip" and worker.now.get("book") in books:
                        worker.cut()
            except (ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
                self._json(400, {"error": str(error)[:200]})
                return
            self._json(200, state(worker))

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="panel", daemon=True).start()
    return server


OPENER: list[Callable[[Path], bool] | None] = [None]  # tests put a stand-in here, so no window opens
PAGE = (Path(__file__).parent / "panel.html").read_text(encoding="utf-8")
ICON = (Path(__file__).parent / "icon.svg").read_bytes()
