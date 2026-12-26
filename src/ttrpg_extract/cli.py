"""Command line for the mechanics-index pipeline.

Each command is one stage. Everything book-derived is read from and written
to the data directory (`--data-dir` or TTRPG_EXTRACT_DATA), never the
repository. Console output is structural: ids, counts, and short snippets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from . import canon as canon_mod
from pydantic import ValidationError

from . import paths, store, stream, textnorm
from .calibration import Calibration, CoherenceError
from .models import PageRequest, RawTagResult

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_GATE = 3
AUDIT_SCALE = 1.5
"""Pixels per point of the page images `source` writes: every page of every book is kept."""
AUDIT_JPEG = 80


def _say(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def _navigation(root: Path, book: str, cal: Calibration) -> dict | None:
    """The book's navigation record, or None when it has none or it was made from another extraction."""
    found = paths.navigation_path(root, book)
    nav = store.read_json(found) if found.exists() else None
    return nav if isinstance(nav, dict) and nav.get("extraction") == cal.book.extraction_id else None


def _notes_after(texts: list[Path]) -> list[str]:
    """Each file's text, its footnotes numbered on from the files before it,
    so the files joined hold each footnote once."""
    out, before = [], 0
    for path in texts:
        text, most = path.read_text(encoding="utf-8").strip(), 0

        def on(match: re.Match) -> str:
            nonlocal most
            most = max(most, int(match.group(1)))
            return f"[^{int(match.group(1)) + before}]"

        out.append(re.sub(r"(?<!\\)\[\^(\d+)\]", on, text))
        before += most
    return out


def _sections(root: Path, book: str, cal: Calibration) -> dict[str, tuple[str, ...]]:
    """Each block's bookmark titles, outermost first (`navigation.sections`), from the PDF's own bookmarks."""
    from . import navigation

    return navigation.sections(cal, _navigation(root, book, cal), navigation.bookmarks_of(paths.stream_dir(root, book)))


def _calibration(root: Path, book: str) -> Calibration:
    """A book's blocks through its profile, with the tables and pictures its PDF prints turned (D131)."""
    blocks = store.load_blocks(root, book)
    return Calibration(blocks, store.load_profile(root, book), stream.turned(paths.stream_dir(root, book), blocks))


def _parse_pages(spec: str | None) -> tuple[int, ...] | None:
    """'3,7-9' -> (3, 7, 8, 9)."""
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        first, _, last = part.strip().partition("-")
        pages.update(range(int(first), int(last or first) + 1))
    return tuple(sorted(pages))


def _requests_path(root: Path, book: str, version: str) -> Path:
    return paths.tags_dir(root, book, version) / "requests.jsonl"


def _raw_path(root: Path, book: str, version: str) -> Path:
    return paths.tags_dir(root, book, version) / "raw.jsonl"


def _batch_path(root: Path, book: str, version: str) -> Path:
    return paths.tags_dir(root, book, version) / "batch.json"


def _answers_other_requests(
    root: Path, book: str, version: str, requests: Sequence[PageRequest], *, collected: bool
) -> str | None:
    """Why the stored batch does not answer `requests`, or None.

    A response is matched to a request by page alone, so requests rebuilt with
    other pages or options would pair with answers to questions the model was
    never asked. The batch file records a digest of the requests it was
    submitted from and, once collected, of the requests its responses answer.
    With `collected`, the stored responses must be that batch's. A batch file
    from before the record, or responses stored with no batch file, say nothing."""
    batch_file = _batch_path(root, book, version)
    if not batch_file.exists():
        return None
    batch = store.read_json(batch_file)
    sent = batch.get("requests_sha")
    if sent is None:
        return None
    if sent != store.jsonl_digest(requests):
        return "the requests file changed after the batch was submitted"
    if collected and batch.get("collected_sha") != sent:
        return "the submitted batch has not been collected, so the stored responses are not its answers"
    return None


def _parts_runs(root: Path, book: str, cal: Calibration) -> tuple[list, list[str]]:
    """The collected rule-parts runs of a book at the current rule-parts
    prompt, verified, and notes: why any stored run was left out, and for a
    run that is read, how many blocks on the pages it read are running text
    now and were not in its requests. A run is read only when its batch was
    collected for the requests on disk and it was made from this extraction.

    The second note is for a profile that changed after the run: a line ruled
    to be body text since was a heading when the run was built, so the run
    never read it. Blocks the run's own outline leaves unread are not
    counted. The count cannot tell a block ruled since from one the operator
    did not ask for or one that was held back."""
    from . import modelparts

    home = paths.book_dir(root, book) / "parts" / modelparts.PROMPT_VERSION
    runs, notes = [], []
    for folder in sorted(p for p in home.iterdir() if p.is_dir()) if home.is_dir() else ():
        batch_file, requests_file, raw_file = folder / "batch.json", folder / "requests.jsonl", folder / "raw.jsonl"
        if not (batch_file.exists() and requests_file.exists() and raw_file.exists()):
            notes.append(f"rule-parts run {folder.name}: not collected, left out")
            continue
        batch = store.read_json(batch_file)
        requests = store.read_jsonl(requests_file, PageRequest)
        if batch.get("collected_sha") != store.jsonl_digest(requests):
            notes.append(f"rule-parts run {folder.name}: its responses do not answer the requests on disk, left out")
            continue
        if batch.get("extraction") != cal.book.extraction_id:
            notes.append(f"rule-parts run {folder.name}: made from another extraction, left out")
            continue
        raws = store.read_jsonl(raw_file, RawTagResult)
        model = str(batch.get("model", folder.name))
        name = model if folder.name == model else f"{folder.name} ({model})"
        runs.append(modelparts.Run(name, requests, modelparts.verify_all(requests, raws)))
        shown = {b.id for r in requests for b in r.blocks}
        read_pages = {r.page for r in requests}
        unread = (_outline_unread(root, book, cal, batch["outline"])[0] if batch.get("outline") else None) or {}
        missed = [
            b
            for b in cal.flow
            if b.page in read_pages and b.id not in shown and b.id not in unread and modelparts.readable(b, cal.kind(b))
        ]
        if missed:
            notes.append(
                f"rule-parts run {folder.name}: {len(missed)} block(s) on {len({b.page for b in missed})} of the page(s) it read "
                "are running text now and were not in its requests (ruled since, not asked for, or held back)"
            )
    return runs, notes


def _outline_unread(root: Path, book: str, cal: Calibration, name: str | None) -> tuple[dict[str, str] | None, str]:
    """What the book's collected outline leaves unread (block id -> why), and
    the name of the run it was read from. None with the reason when no run
    can be used: none is collected, or several are and none was named."""
    from . import outline

    home = paths.book_dir(root, book) / "outline" / outline.PROMPT_VERSION
    usable = {}
    for folder in sorted(p for p in home.iterdir() if p.is_dir()) if home.is_dir() else ():
        batch_file, requests_file, raw_file = folder / "batch.json", folder / "requests.jsonl", folder / "raw.jsonl"
        if not (batch_file.exists() and requests_file.exists() and raw_file.exists()):
            continue
        batch = store.read_json(batch_file)
        requests = store.read_jsonl(requests_file, PageRequest)
        if batch.get("collected_sha") != store.jsonl_digest(requests) or batch.get("extraction") != cal.book.extraction_id:
            continue
        usable[folder.name] = (batch, requests, raw_file)
    if name is not None and name not in usable:
        return None, f"no collected outline run named {name} for this extraction"
    if not usable:
        return None, "no outline is collected for this extraction: nothing is left unread by kind"
    if name is None and len(usable) > 1:
        return None, f"{len(usable)} outline runs are collected ({', '.join(usable)}); name one with --outline-run"
    name = name or next(iter(usable))
    batch, requests, raw_file = usable[name]
    raw = next((r for r in store.read_jsonl(raw_file, RawTagResult) if r.request_id == requests[0].request_id), None)
    if raw is None:
        return None, f"outline run {name} holds no response: nothing is left unread by kind"
    result = outline.verify(requests[0], raw)
    if result.error:
        return None, f"outline run {name} came back with an error ({result.error}): nothing is left unread by kind"
    found = outline.unread(outline.parts(cal, result), batch.get("skipped_pages", ()))
    # Pages the profile rules unread where the outline did not find the part: an outline's own kind stands.
    for block in cal.flow:
        if block.page in cal.unread_pages:
            found.setdefault(block.id, cal.unread_pages[block.page])
    return found, name


def _held_back(cal: Calibration, requests) -> bool:
    """Say what the repeats gate found, and whether any block of `requests`
    is one it lists. Such a request is never written or sent."""
    from . import gates

    report, held = gates.held_back(cal, requests)
    _say(f"repeats: {report.note}")
    if held:
        _say(
            f"REFUSED: {len(held)} block(s) to be sent hold text that repeats on half the pages, first {held[0]}; "
            "nothing was written or sent. Rule on each with a profile override (furniture, or body once it is read)."
        )
    return bool(held)


# -- commands ------------------------------------------------------------


def cmd_extract(args: argparse.Namespace, root: Path) -> int:
    from . import extract

    pdf = Path(args.pdf)
    fingerprint = extract.fingerprint(pdf)
    page_range = None
    if args.pages:
        pages = _parse_pages(args.pages)
        page_range = (pages[0], pages[-1])
    # In a child process, retried: Docling's native parser can crash outright.
    scratch = paths.book_dir(root, args.book) / "docling.partial.json"
    doc = extract.convert_isolated(pdf, scratch, pages=page_range, device=args.device)
    blocks = extract.blocks_from_docling(doc, args.book, fingerprint, extract.docling_version())
    run = {"device": args.device, "host": platform.node(), "docling_version": blocks.docling_version}
    store.save_extraction(root, args.book, doc, blocks, replace=args.replace, run=run)
    _say(f"device    {args.device} on {run['host']}")
    _say(f"extracted {args.book}: {fingerprint.page_count} pages in the file, {len(blocks.blocks)} blocks")
    if page_range:
        _say("this is a pilot of a page range: its block ids are not those of a full extraction, "
             "so keep it under its own alias")
    _say(json.dumps(extract.extraction_report(blocks, doc=doc), indent=1, sort_keys=True))
    return EXIT_OK


def _fields_as_body(root: Path, book: str, spec: str) -> int:
    """Rule, for the named pages, that each line the `labels` gate lists there
    is body text and not a heading.

    Each ruling is one authored `body` override, so it reaches every stage
    through the calibration and can be read, audited, or taken out one by one.
    Nothing is learned again. Only named pages are ruled on: whether a page
    holds a list of fields or a heading that has a colon is read off the page
    by a person, and a ruling for every page at once would be a global rule
    under another name."""
    from . import gates
    from .models import BlockOverride

    pages = set(_parse_pages(spec) or ())
    cal = _calibration(root, book)
    found = gates.field_lines(cal)
    listed = sorted({cal.by_id[i].page for i in found})
    chosen = [i for i in found if cal.by_id[i].page in pages]
    if not chosen:
        _say(f"REFUSED: the labels gate lists no line on the named page(s); it lists {len(found)} line(s) on {len(listed)} page(s); nothing was written")
        return EXIT_REFUSED
    rulings = tuple(
        BlockOverride(
            block_id=i,
            action="body",
            reason=f"labels gate, page {cal.by_id[i].page}: {found[i]}, read as a heading by shape",
        )
        for i in chosen
    )
    store.save_profile(root, cal.profile.model_copy(update={"overrides": cal.profile.overrides + rulings}))
    by_page: dict[int, int] = {}
    for i in chosen:
        by_page[cal.by_id[i].page] = by_page.get(cal.by_id[i].page, 0) + 1
    _say(f"{len(rulings)} line(s) on {len(by_page)} page(s) ruled to be body text: " + ", ".join(f"p{p} x{n}" for p, n in sorted(by_page.items())))
    left = len(found) - len(chosen)
    _say(f"the labels gate still lists {left} line(s) on {len(set(listed) - set(by_page))} other page(s)")
    _say("each ruled line is now a block the index must claim, and no longer ends a passage; the stored requests and answers were made while it was read as a heading, and `build` reads them as they are")
    return EXIT_OK


def _names_open(root: Path, book: str, spec: str) -> int:
    """Rule, for the named pages, that each table the `names` gate lists there
    opens with the name of the thing whose fields it holds.

    Each ruling is one authored `name_table` override. The table stays a
    table for every stage, so no block moves between entries and no stored
    request or answer is touched; a heading container opens at it, called by
    its first cell, and a table no entry claims, itself or one under it on its
    page, takes that cell for its name. Only named pages are ruled on: whether the first cell is a
    name or the start of a line of fields is read off the page by a person."""
    from . import gates
    from .models import BlockOverride

    pages = set(_parse_pages(spec) or ())
    cal = _calibration(root, book)
    found = gates.name_tables(cal)
    listed = sorted({cal.by_id[i].page for i in found})
    chosen = [i for i in found if cal.by_id[i].page in pages]
    if not chosen:
        _say(f"REFUSED: the names gate lists no table on the named page(s); it lists {len(found)} table(s) on {len(listed)} page(s); nothing was written")
        return EXIT_REFUSED
    rulings = tuple(
        BlockOverride(block_id=i, action="name_table", reason=f"names gate, page {cal.by_id[i].page}: {found[i]}, opens with a name")
        for i in chosen
    )
    store.save_profile(root, cal.profile.model_copy(update={"overrides": cal.profile.overrides + rulings}))
    by_page: dict[int, int] = {}
    for i in chosen:
        by_page[cal.by_id[i].page] = by_page.get(cal.by_id[i].page, 0) + 1
    _say(f"{len(rulings)} table(s) on {len(by_page)} page(s) ruled to open with a name: " + ", ".join(f"p{p} x{n}" for p, n in sorted(by_page.items())))
    left = len(found) - len(chosen)
    _say(f"the names gate still lists {left} table(s) on {len(set(listed) - set(by_page))} other page(s)")
    _say("each ruled table stays a table for the index and opens a heading container; `build` writes the containers again, moves no block between entries, and calls a table no entry claims by the ruled table's first cell")
    return EXIT_OK


def _names_cut(root: Path, book: str, spec: str) -> int:
    """Rule, for tables named one by one, that each opens with a name which
    is the first N words of its first cell; N may be all of them.

    This is for a table the `names` gate cannot list: the extraction drew the
    name into one cell with a level or a field, so the cell holds a digit or a
    colon, or it drew the table in more rows than the gate reads. The spec is `tables/178=2,tables/12=3`: a table's id, with or
    without its leading `#/`, and the number of words. Each ruling is one
    authored `name_table` override; how many words are the name is read off
    the page by a person."""
    from . import tables
    from .models import BlockOverride

    cal = _calibration(root, book)
    rulings = []
    for part in spec.split(","):
        ref, sep, count = part.strip().partition("=")
        block_id = ref if ref.startswith("#/") else f"#/{ref}"
        block = cal.by_id.get(block_id)
        if not sep or not count.isdigit() or int(count) < 1:
            _say(f"REFUSED: {part.strip()!r} is not <table id>=<number of words>; nothing was written")
            return EXIT_REFUSED
        if block is None or block.label != "table":
            _say(f"REFUSED: {block_id} is not a table of this book; nothing was written")
            return EXIT_REFUSED
        if any(o.block_id == block_id for o in cal.profile.overrides):
            _say(f"REFUSED: {block_id} already has an authored ruling; nothing was written")
            return EXIT_REFUSED
        have = len(tables.opening_cell(block).split())
        if int(count) > have:
            _say(f"REFUSED: the first cell of {block_id} has {have} word(s), fewer than {count}; nothing was written")
            return EXIT_REFUSED
        rulings.append(
            BlockOverride(
                block_id=block_id,
                action="name_table",
                name_words=int(count),
                reason=f"page {block.page}: read on the page, the first cell holds a name of {count} word(s) and then a level or a field",
            )
        )
    store.save_profile(root, cal.profile.model_copy(update={"overrides": cal.profile.overrides + tuple(rulings)}))
    _say(f"{len(rulings)} table(s) ruled to open with a name cut from the first cell: " + ", ".join(f"{r.block_id} p{cal.by_id[r.block_id].page} x{r.name_words}" for r in rulings))
    _say("each stays a table for the index and opens a heading container called by those words")
    return EXIT_OK


def cmd_profile(args: argparse.Namespace, root: Path) -> int:
    from . import carry, profile

    if args.fields_as_body:
        if args.relearn or args.folio_offset is not None:
            _say("REFUSED: --fields-as-body writes rulings into the stored profile and is run by itself; nothing was written")
            return EXIT_REFUSED
        return _fields_as_body(root, args.book, args.fields_as_body)
    if args.names_open:
        if args.relearn or args.folio_offset is not None:
            _say("REFUSED: --names-open writes rulings into the stored profile and is run by itself; nothing was written")
            return EXIT_REFUSED
        return _names_open(root, args.book, args.names_open)
    if args.names_cut:
        if args.relearn or args.folio_offset is not None:
            _say("REFUSED: --names-cut writes rulings into the stored profile and is run by itself; nothing was written")
            return EXIT_REFUSED
        return _names_cut(root, args.book, args.names_cut)

    blocks = store.load_blocks(root, args.book)
    existing_path = paths.profile_path(root, args.book)
    if existing_path.exists() and args.folio_offset is not None and not args.relearn:
        old = store.load_profile(root, args.book)
        store.save_profile(root, old.model_copy(update={"folio_offset": args.folio_offset}))
        _say(f"profile for {args.book}: folio offset {old.folio_offset} -> {args.folio_offset}; nothing was learned again")
        return EXIT_OK
    learned = profile.learn_profile(blocks)
    if existing_path.exists() and not args.relearn:
        _say(f"{args.book} already has a profile; pass --relearn to learn it again (authored fields are kept)")
        return EXIT_REFUSED
    home = carry.earlier(root, args.book, blocks)
    carried = carry.over(root, home, blocks, learned) if home is not None else None
    if carried is not None:
        learned, said = carried
        _say(said.render())
        if said.left:
            _say(f"          each thing left behind is listed in {paths.carried_path(root, args.book)}; rule on it again where the new extraction still needs it")
    elif existing_path.exists():
        # What was authored survives a relearn. An offset of 0 is the default and says nothing.
        old = store.load_profile(root, args.book)
        keep = {name: getattr(old, name) for name in profile.AUTHORED}
        if old.folio_offset:
            keep["folio_offset"] = old.folio_offset
        rulings = {name: getattr(old, name) for name in profile.AUTHORED_BY_BLOCK}
        if old.extraction in ("", learned.extraction):
            keep |= rulings
        elif any(rulings.values()):
            # Their block ids name other blocks now; carrying them would
            # apply each ruling to whatever took the id.
            _say(f"{sum(map(len, rulings.values()))} ruling(s) on blocks were written for another extraction and were not carried over")
        learned = learned.model_copy(update=keep)
    if args.folio_offset is not None:
        learned = learned.model_copy(update={"folio_offset": args.folio_offset})
    store.save_profile(root, learned)
    _say(f"profile for {args.book}: body line {learned.body_line_height:.2f}pt, heading floor {learned.heading_floor:.2f}pt, "
         f"pitch break {learned.pitch_break:.2f}pt, {len(learned.furniture_ids)} learned furniture blocks, "
         f"folio offset {learned.folio_offset}")
    _say(json.dumps(profile.learn_report(blocks), indent=1, sort_keys=True, default=str))
    return EXIT_OK


def cmd_compare(args: argparse.Namespace, root: Path) -> int:
    """Two extractions of one book, kept under two names, block against block. Writes nothing."""
    from . import carry

    first, second = store.load_blocks(root, args.book), store.load_blocks(root, args.other)
    if first.fingerprint != second.fingerprint:
        _say(f"REFUSED: {args.book} and {args.other} are not extractions of one PDF: their page counts or titles differ")
        return EXIT_REFUSED
    _say(carry.compared(first, second))
    return EXIT_OK


def cmd_requests(args: argparse.Namespace, root: Path) -> int:
    from . import prompt, tagger

    cal = _calibration(root, args.book)
    pages: set[int] = set(_parse_pages(args.pages) or ())
    if args.canon:
        pages.update(canon_mod.pdf_pages(canon_mod.load(Path(args.canon)), cal))
    if args.draw:
        pages.update(canon_mod.random_draw(cal, args.draw, args.seed, exclude=tuple(sorted(pages))))
    if not pages and not args.all:
        _say("name the pages to tag: --pages, --canon, --draw, or --all for the whole book")
        return EXIT_REFUSED
    requests = prompt.build_requests(
        cal, pages=tuple(sorted(pages)) if pages else None, cues=args.cues, window=args.window
    )
    if _held_back(cal, requests):
        return EXIT_REFUSED
    path = _requests_path(root, args.book, prompt.PROMPT_VERSION)
    _put_by_stale(root, cal, "tag", path.parent)
    store.write_jsonl(path, requests)
    _say(f"{len(requests)} request(s) for {args.book} at prompt {prompt.PROMPT_VERSION}")
    _say(json.dumps(tagger.estimate(requests), indent=1, sort_keys=True))
    return EXIT_OK


def _put_by_stale(root: Path, cal: Calibration, feature: str, home: Path) -> None:
    """Move a run answered on another extraction to the stored runs, before
    this extraction's is written in its place: its answers were paid for, and
    those to the same questions are used again (D165)."""
    from . import runs, tagstore

    files = [home / name for name in ("batch.json", "requests.jsonl", "raw.jsonl")]
    if not all(f.exists() for f in files):
        return
    named = store.read_json(files[0]).get("extraction")  # type: ignore[union-attr]
    if named == cal.book.extraction_id or not named and not tagstore.blocks_differ(cal, store.read_jsonl(files[1], PageRequest)):
        return
    runs.put_by(root, cal.book.book, feature, home, paths.book_dir(root, cal.book.book))
    _say("stored    the run that was here answered another extraction; it is with the stored runs now")


def _carried(args: argparse.Namespace, root: Path, cal: Calibration, feature: str, folder: str, spec, requests):
    """The answers of earlier runs that these requests can take, and the requests left to ask (`carry.answers`)."""
    from . import carry

    held = carry.answers(root, cal, feature, folder, spec, requests, model=args.model, connection=args.connection or "", effort=args.effort) if args.model else ()
    if held:
        _say(f"carried   {len(held)} of {len(requests)} request(s) read as ones already answered on another extraction: their answers are used and they are not sent")
    return held, carry.left(requests, held)


def _submit(worker, home: Path, held, asked) -> tuple[str, dict]:
    """(the batch's id, what its record says of answers carried), with the
    rest sent. A run with nothing to send is collected at once, like one that
    is asked in turns."""
    from . import carry

    (home / carry.CARRIED).unlink(missing_ok=True)
    if held:
        store.write_jsonl(home / carry.CARRIED, held)
    if asked or not held:
        return worker.submit(asked), {"carried": len(held)} if held else {}
    (home / "answers.jsonl").unlink(missing_ok=True)
    return f"turns-carried-{store.jsonl_digest(held)[:12]}", {"carried": len(held)}


def _collect(worker, home: Path, batch_id: str, requests, args: argparse.Namespace):
    """(every answer of a run in request order, the tokens it used), or None while the batch is out."""
    from . import carry

    held = carry.held(home)
    asked = carry.left(requests, held)
    if held and not asked:
        return held, {"input_tokens": 0, "output_tokens": 0}
    if not _how_far(worker, batch_id, asked, args).ended:
        return None
    # Passing the requests gives request order and an error row for any page the batch never answered.
    raws = worker.collect(batch_id, asked)
    return carry.merged(requests, held, raws), getattr(worker, "last_usage", None)


def _how_far(worker, batch_id: str, requests, args: argparse.Namespace):
    """How far a batch is. A model that answers at once is asked for a while first (D127)."""
    away = ""
    if hasattr(worker, "work"):
        away = worker.work(requests, args.minutes * 60)
        status = worker.progress(requests)
    else:
        status = worker.status(batch_id)
    _say(f"batch {batch_id}: {status}" + (f"; it waits: {away}" if away and not status.ended else ""))
    return status


def cmd_tag(args: argparse.Namespace, root: Path) -> int:
    from . import connections, prompt, tagger

    version = prompt.PROMPT_VERSION
    requests = store.read_jsonl(_requests_path(root, args.book, version), PageRequest)
    batch_file = _batch_path(root, args.book, version)
    worker = connections.worker(args.connection, args.model, home=batch_file.parent, spec=tagger.TAG_SPEC, max_tokens=args.max_tokens or tagger.DEFAULT_MAX_TOKENS, effort=args.effort)

    if args.collect:
        if not batch_file.exists():
            _say("no submitted batch to collect")
            return EXIT_REFUSED
        why = _answers_other_requests(root, args.book, version, requests, collected=False)
        if why:
            _say(f"REFUSED: {why}; nothing was stored. Submit these requests with tag --force.")
            return EXIT_REFUSED
        batch_id = store.read_json(batch_file)["batch_id"]
        got = _collect(worker, batch_file.parent, batch_id, requests, args)
        if got is None:
            return EXIT_REFUSED
        raws, used = got
        store.write_jsonl(_raw_path(root, args.book, version), raws)
        batch = store.read_json(batch_file)
        if batch.get("requests_sha"):
            batch = {**batch, "collected_sha": batch["requests_sha"]}
        if used:
            batch = {**batch, "usage": used}  # what the batch spent is kept with the batch, not only said
            _say("tokens    " + ", ".join(f"{n} {name}" for name, n in sorted(used.items())))
        store.write_json(batch_file, batch)
        _say(f"stored {len(raws)} response(s), {sum(1 for r in raws if r.error)} with errors")
        return EXIT_OK

    cal = _calibration(root, args.book)
    held, asked = _carried(args, root, cal, "tag", "tags", tagger.TAG_SPEC, requests)
    _say(json.dumps(tagger.estimate(asked), indent=1, sort_keys=True))
    if not args.yes_spend:
        _say(f"this would send {len(asked)} page(s) of book text to {args.model}; pass --yes-spend to submit")
        return EXIT_REFUSED
    if batch_file.exists() and not args.force:
        _say("a batch is already submitted for this prompt version; collect it, or pass --force to submit again")
        return EXIT_REFUSED
    if _held_back(cal, requests):
        return EXIT_REFUSED
    batch_id, note = _submit(worker, batch_file.parent, held, asked)
    store.write_json(
        batch_file,
        {
            "batch_id": batch_id,
            "model": args.model,
            **({"connection": args.connection} if args.connection else {}),
            "effort": args.effort,
            "requests": len(requests),
            "requests_sha": store.jsonl_digest(requests),
            "extraction": cal.book.extraction_id,
            **note,
        },
    )
    _say(f"submitted batch {batch_id}; run tag --collect when it has ended")
    return EXIT_OK


def _local_run_refusal(home: Path, extraction: str) -> str | None:
    """Why a local run's stored responses cannot be built from, or None."""
    batch_file, requests_file, raw_file = home / "batch.json", home / "requests.jsonl", home / "raw.jsonl"
    if not (batch_file.exists() and requests_file.exists() and raw_file.exists()):
        return f"no complete local run in {home.name}"
    batch = store.read_json(batch_file)
    if batch.get("extraction") != extraction:
        return "the local run was made from another extraction"
    if batch.get("collected_sha") != store.jsonl_digest(store.read_jsonl(requests_file, PageRequest)):
        return "the local run did not finish on the requests it holds; run tag-local again"
    return None


def cmd_tag_local(args: argparse.Namespace, root: Path) -> int:
    """The tag requests sent to OpenAI-compatible servers you run. Results are
    stored as they arrive; a rerun asks only for pages with no response."""
    import os

    from . import prompt, tagger, verify

    version = prompt.PROMPT_VERSION
    stored = store.read_jsonl(_requests_path(root, args.book, version), PageRequest)
    cal = _calibration(root, args.book)
    pages: set[int] = set(_parse_pages(args.pages) or ())
    if args.canon:
        pages.update(canon_mod.pdf_pages(canon_mod.load(Path(args.canon)), cal))
    if args.draw:
        drawn = canon_mod.random_draw(cal, args.draw, args.seed, exclude=tuple(sorted(pages)))
        pages.update(drawn)
    if pages:
        requests = tuple(r for r in stored if r.page in pages)
        missing = sorted(pages - {r.page for r in requests})
        if missing:
            _say(f"{len(missing)} named page(s) have no stored request and are not asked, first p{missing[0]}")
    else:
        requests = stored
    if not requests:
        _say("REFUSED: no stored request for these pages; run requests first")
        return EXIT_REFUSED
    worker = tagger.OpenAICompatTagger(
        args.model,
        args.endpoint,
        max_tokens=args.max_tokens,
        workers_per_endpoint=args.workers,
        timeout=args.timeout,
        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
    )
    home = paths.local_tags_dir(root, args.book, version, args.run or args.model)
    requests_file, batch_file, raw_file = home / "requests.jsonl", home / "batch.json", home / "raw.jsonl"
    sha = store.jsonl_digest(requests)
    batch = store.read_json(batch_file) if batch_file.exists() else None
    if batch is not None and batch.get("model", args.model) != args.model:
        _say(f"REFUSED: run {home.name} holds answers from {batch.get('model')}; one run is one model. Name another --run")
        return EXIT_REFUSED
    if batch is not None and (batch.get("requests_sha") != sha or batch.get("extraction") != cal.book.extraction_id):
        if not args.force:
            _say("REFUSED: this run holds answers to other requests; pass --force to start it again, or name another --run")
            return EXIT_REFUSED
        batch = None
    held = store.read_jsonl(raw_file, RawTagResult) if batch is not None and raw_file.exists() else ()
    answered = {r.request_id for r in held if r.error is None}
    todo = [r for r in requests if r.request_id not in answered]

    size = tagger.estimate(todo)
    _say(json.dumps(size, indent=1, sort_keys=True))
    _say(f"{len(answered)} of {len(requests)} page(s) already answered in run {home.name}; {len(todo)} to ask")
    if args.context and todo:
        # Three characters a token is a generous guess for English; the real
        # count is the server's. The largest page decides, not the mean.
        need = (size["largest_user_chars"] + size["fixed_chars_per_request"] + len(tagger._json_instruction(worker.spec))) // 3 + args.max_tokens
        if need > args.context:
            _say(
                f"REFUSED: the largest page may need about {need} tokens of context with the output cap, "
                f"more than --context {args.context}; raise the servers' context per slot, or lower --max-tokens"
            )
            return EXIT_REFUSED
    if not todo:
        _say(_local_summary(verify, requests, held, root, args.book, version))
        return EXIT_OK
    if not args.yes_send:
        _say(
            f"this would send {len(todo)} page(s) of book text to {len(worker.endpoints)} endpoint(s) "
            f"serving {args.model}; pass --yes-send to start"
        )
        return EXIT_REFUSED
    if _held_back(cal, todo):
        return EXIT_REFUSED

    probe = worker.probe()
    for endpoint, why in probe.items():
        _say(f"endpoint  {endpoint}: " + ("ready" if why is None else f"NOT USED, {why}"))
    ready = tuple(e for e, why in probe.items() if why is None)
    if not ready:
        _say("REFUSED: no endpoint serves this model; nothing was sent")
        return EXIT_REFUSED
    worker.endpoints = ready

    if batch is None:
        store.write_jsonl(requests_file, requests)
        raw_file.unlink(missing_ok=True)
        held = ()
    batch = {
        **(batch or {}),
        "transport": "openai chat completions, response_format json_schema",
        "model": args.model,
        "endpoints": list(ready),
        "max_tokens": args.max_tokens,
        "requests": len(requests),
        "requests_sha": sha,
        "extraction": cal.book.extraction_id,
        "prompt_version": worker.version,
    }
    batch.pop("collected_sha", None)
    store.write_json(batch_file, batch)

    with open(raw_file, "a", encoding="utf-8", newline="\n") as out:

        def append(raw: RawTagResult) -> None:
            out.write(store.dumps(raw.model_dump(mode="json")) + "\n")
            out.flush()

        raws = worker.tag(todo, on_result=append)

    usage = dict(batch.get("usage") or {})
    for name, n in worker.last_usage.items():
        usage[name] = usage.get(name, 0) + n
    store.write_json(batch_file, {**batch, "usage": usage, "collected_sha": sha})
    for endpoint, n in sorted(worker.answered_by.items()):
        _say(f"answered  {n} page(s) by {endpoint}")
    for endpoint, why in sorted(worker.down.items()):
        _say(f"down      {endpoint}: {why}")
    if usage:
        _say("tokens    " + ", ".join(f"{n} {name}" for name, n in sorted(usage.items())))
    _say(f"stored {len(raws)} response(s), {sum(1 for r in raws if r.error)} with errors; a rerun asks for those again")
    _say(_local_summary(verify, requests, (*held, *raws), root, args.book, version))
    return EXIT_OK


def _local_summary(verify, requests, raws, root: Path, book: str, version: str) -> str:
    """Counts only: the local run verified, beside the collected batch's
    answers to the same pages when the batch answers the stored requests and
    these are among them."""
    from collections import Counter

    def line(name: str, rows) -> str:
        _, report = verify.verify_all(requests, rows)
        why = Counter(d.reason for d in report.drops)
        last = {r.request_id: r for r in rows}
        errors = Counter((r.error or "").split(":")[0] for r in last.values() if r.error)
        text = (
            f"{name:<9} pages {report.pages_total}, failed {report.pages_failed}; "
            f"claims kept {report.claims_kept} of {report.claims_total}; dropped "
            + (", ".join(f"{n} {k}" for k, n in sorted(why.items())) or "none")
        )
        if errors:
            text += "; errors " + ", ".join(f"{n} {k}" for k, n in sorted(errors.items()))
        return text

    lines = [line("local", raws)]
    batch_raw, requests_file = _raw_path(root, book, version), _requests_path(root, book, version)
    stored = store.read_jsonl(requests_file, PageRequest) if requests_file.exists() else ()
    by_id = {r.request_id: r for r in stored}
    same = all(by_id.get(r.request_id) == r for r in requests)
    if batch_raw.exists() and same and _answers_other_requests(root, book, version, stored, collected=True) is None:
        lines.append(line("batch", store.read_jsonl(batch_raw, RawTagResult)))
    else:
        lines.append("batch     no collected batch answers these requests; nothing to compare")
    return "\n".join(lines)


def cmd_train_export(args: argparse.Namespace, root: Path) -> int:
    """Fine-tuning examples from the stored responses that verified whole."""
    import re

    from . import prompt, trainset

    version = prompt.PROMPT_VERSION
    cal = _calibration(root, args.book)
    if args.local_run:
        home = paths.local_tags_dir(root, args.book, version, args.local_run)
        why = _local_run_refusal(home, cal.book.extraction_id)
        source = f"local-{args.local_run}"
        if why is None:
            requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
            raws = store.read_jsonl(home / "raw.jsonl", RawTagResult)
    else:
        source = "batch"
        requests = store.read_jsonl(_requests_path(root, args.book, version), PageRequest)
        why = _answers_other_requests(root, args.book, version, requests, collected=True)
        if why is None and not _raw_path(root, args.book, version).exists():
            why = "no stored batch responses"
        if why is None:
            raws = store.read_jsonl(_raw_path(root, args.book, version), RawTagResult)
    if why:
        _say(f"REFUSED: {why}; nothing was written")
        return EXIT_REFUSED
    exclude = set(_parse_pages(args.exclude_pages) or ())
    if args.exclude_canon:
        exclude.update(canon_mod.pdf_pages(canon_mod.load(Path(args.exclude_canon)), cal))
    built = trainset.build(requests, raws, exclude=exclude)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", source)
    home = paths.train_dir(root, args.book, version)
    home.mkdir(parents=True, exist_ok=True)
    out = home / f"{name}.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for example in built.examples:
            fh.write(json.dumps(example, ensure_ascii=False) + "\n")
    store.write_json(
        home / f"{name}.manifest.json",
        {
            "book": args.book,
            "source": source,
            "extraction": cal.book.extraction_id,
            "prompt_version": version,
            "requests_sha": store.jsonl_digest(requests),
            "examples": len(built.examples),
            "empty": built.empty,
            "left_out": built.left_out,
            "held_out_pages": sorted(exclude),
        },
    )
    _say(built.summary())
    _say(f"written: {out}")
    return EXIT_OK


def cmd_parts(args: argparse.Namespace, root: Path) -> int:
    from . import modelparts

    return _locate(args, root, modelparts, paths.parts_dir, "parts", "rule-parts", "rule parts")


def cmd_ties(args: argparse.Namespace, root: Path) -> int:
    from . import modelties

    return _locate(args, root, modelties, paths.ties_dir, "ties", "tie", "ties")


def cmd_fixes(args: argparse.Namespace, root: Path) -> int:
    """The LLM corrections step (D150): each page with a finding, shown as its
    blocks, its OCR lines, its picture and the book's own words, and the
    repairs a model proposes there, checked. Corrections cover every block,
    so the outline's unread parts are read too. Nothing is written to a profile."""
    from . import modelfixes

    args.read_all = True
    return _locate(args, root, modelfixes.bound(root), paths.fixes_dir, "fixes", "corrections", "the LLM corrections")


def cmd_depicts(args: argparse.Namespace, root: Path) -> int:
    """What each picture shows (D153): each picture of the flow, shown as its
    crop and its captions, and the kinds and subject words a model gives,
    checked for their form. A picture is no passage the outline leaves
    unread, so every one is read."""
    from . import modeldepicts

    args.read_all = True
    return _locate(args, root, modeldepicts.bound(root), paths.depicts_dir, "depicts", "picture", "what the pictures show", unit="picture(s)")


def cmd_sort(args: argparse.Namespace, root: Path) -> int:
    from . import sorting

    return _locate(args, root, sorting, paths.sort_dir, "sort", "sorting", "kinds")


def _asked_recipe(args: argparse.Namespace):
    """The settings a build prints by, from a preset's name or given whole
    (D140), with `args.kind` set to the preset they are; None, said why, when
    they are not taken."""
    from . import sorting

    try:
        recipe = sorting.Recipe.of(json.loads(args.settings)) if args.settings else sorting.recipe_of(args.kind)
    except (ValueError, TypeError) as error:
        _say(f"REFUSED: {error}{'; --kind custom is given with --settings' if args.kind == sorting.CUSTOM and not args.settings else ''}; nothing was written")
        return None
    args.kind = sorting.preset_of(recipe)
    return recipe


def _ready_to_cut(root: Path, book: str, recipe, layout) -> tuple[tuple | None, str]:
    """((book, calibration, sort run found, its name, readings, inks,
    redactions), '') when the book can be cut by these settings and laid out
    by `layout`, or (None, why not). Writes nothing. A build with the stored
    redactions is Markdown only, so its layout is not looked at (D144)."""
    from . import booklayout, sorting

    if book not in paths.stored_books(root):
        return None, f"{book} has no extraction and profile"
    cal = _calibration(root, book)
    found, run = sorting.stored(root, cal)
    readings, why = _srd_readings(root, book, cal) if recipe.labels else ([], "")
    inks, no_inks = _symbol_inks(root, book, cal)
    if readings is None or inks is None:
        return None, f"{book}: {why if readings is None else no_inks}"
    if found is None and not readings:
        return None, f"{book}: {run}"
    redactions = None
    if recipe.redact:
        redactions, said = _srd_redactions(root, book, cal)
        if not redactions:
            return None, f"{book}: {said if redactions is None else 'it has no stored redaction (srd-redact stores one)'}"
    elif why := booklayout.unready(cal, root, layout):  # a setting with no data behind it refuses (D147)
        return None, f"{book}: {why}"
    compaction = None
    if recipe.compact:  # terse lines come from a stored, verified run, or the build is refused (D148)
        from . import compact

        compaction, said = compact.stored(root, cal)
        if compaction is None:
            return None, f"{book}: {said}"
        if compaction.read is None:  # every section would print the book's words under a title that says terse lines
            return None, f"{book}: its terse lines (run {compaction.run}) are not read again yet (`reread`)"
    return (book, cal, found, run, readings, inks, redactions, compaction), ""


def _cut_composed(root: Path, cal: Calibration, found, readings, inks, recipe, compaction=None):
    """(the cut, its composition, nodes printed, the composition mended, the
    terse lines put in or None): what an export and its preview both lay
    out, the same way. Terse lines go in before mending (D148)."""
    from . import sorting, srd

    unread, _note = _outline_unread(root, cal.book.book, cal, None)
    made = sorting.cut(cal, found, recipe, readings, _sections(root, cal.book.book, cal) if recipe.subjects else None)
    comp = srd.compose(cal, unread or {}, made.cut, inks)
    _say(srd.render_composition(comp))
    terse = None
    if compaction is not None:
        from . import compact

        terse = compact.apply(cal, comp, made.cut, compaction)
        _say(compact.render_applied(compaction, terse))
        comp = terse.comp
    return made, comp, len(comp.nodes), srd.mend(cal, comp), terse


def cmd_preview(args: argparse.Namespace, root: Path) -> int:
    """The first pages of one book's build, cut and laid out as the export
    command would by the same settings, drawn as pictures under the book's
    data directory, each beside the book's page it begins with (D147)."""
    import time

    from . import booklayout

    recipe = _asked_recipe(args)
    if recipe is None:
        return EXIT_REFUSED
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.name):
        _say("REFUSED: a name holds small letters, figures and hyphens only")
        return EXIT_REFUSED
    if recipe.redact:
        _say("REFUSED: a build with the stored redactions is Markdown only: it has no pages to preview; nothing was drawn")
        return EXIT_REFUSED
    ready, why = _ready_to_cut(root, args.book, recipe, args.layout)
    if ready is None:
        _say(f"REFUSED: {why}; nothing was drawn")
        return EXIT_REFUSED
    book, cal, found, run, readings, inks, _redactions, compaction = ready
    began = time.monotonic()
    _made, _comp, _printed, mended, _terse = _cut_composed(root, cal, found, readings, inks, recipe, compaction)
    if not mended.comp.nodes:
        _say(f"REFUSED: {book}: nothing is left to print in this version; nothing was drawn")
        return EXIT_REFUSED
    layout = args.layout
    pdf, why_no_pdf = _source_pdf(args, root, book)
    seen = booklayout.preview(
        cal, mended.comp, args.name, root=root, pages=args.pages, title=f"{book}: preview", foot=f"{book}: preview",
        folios={p: cal.folio(p) for p in {n.page for n in mended.comp.nodes}},
        design=booklayout.read_design(cal, root)[0] if layout.design == "book" else None, pdf=pdf,
        why_no_pdf=why_no_pdf or "no PDF was given", art=layout.art, furniture=layout.furniture, columns=layout.columns,
    )
    home = paths.srd_dir(root, book) / "preview" / args.name
    short = layout.design == "book" and not seen.built.report.get("kit", {}).get("pdf")  # as the build itself would report it (`layout_short`)
    store.write_json(home / "preview.json", {
        "book": book, "kind": args.kind, "settings": recipe.settings(), "layout": layout.settings(),
        "pages": [p.name for p in seen.pages], "sources": [x.name if x else None for x in seen.sources],
        "why_no_source": seen.why_no_source, "nodes": seen.nodes, "of": len(mended.comp.nodes), "clean": seen.built.clean and not short, "short": short,
        "seconds": round(time.monotonic() - began, 1),
    })
    if said := booklayout.render(seen.built):
        _say(said)
    _say(f"preview written: {len(seen.pages)} page(s) of {seen.nodes} of {len(mended.comp.nodes)} node(s), {sum(x is not None for x in seen.sources)} beside the book's, clean {seen.built.clean and not short}{', the design drawn without what the book PDF lends' if short else ''}, {home}")
    return EXIT_OK


def cmd_export(args: argparse.Namespace, root: Path) -> int:
    """One version of one or several books (`sorting.VERSIONS`), as Markdown
    and, with PyMuPDF, as a PDF. Each book's own file is checked as `srd`
    checks one; several are then put one after the other under one name."""
    import shutil

    from . import booklayout, naming, navigation, sorting, srd, srdmd

    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    recipe = _asked_recipe(args)
    if recipe is None:
        return EXIT_REFUSED
    layout = args.layout  # how it is laid out, apart from what it prints (D147)
    if recipe.redact and layout != booklayout.PLAIN:
        _say("REFUSED: a build with the stored redactions is Markdown only and is not laid out: give it the plain layout; nothing was written")
        return EXIT_REFUSED
    suffix = args.kind if args.kind != sorting.CUSTOM else f"custom-{hashlib.sha256(json.dumps(recipe.settings(), sort_keys=True).encode()).hexdigest()[:6]}"
    suffix += f"-{layout.tag()}" if layout.tag() else ""  # a build laid out otherwise does not overwrite this one's files
    books = list(dict.fromkeys([args.book, *(args.more or ())]))
    ready = []
    for book in books:  # all of them are looked at before anything is written
        one, why = _ready_to_cut(root, book, recipe, layout)
        if one is None:
            _say(f"REFUSED: {why}; nothing was written")
            return EXIT_REFUSED
        ready.append(one)
    out, name = paths.exports_dir(root), args.name or f"{'-'.join(books)[:60]}-{args.kind}"
    if name != Path(name).name or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        _say("REFUSED: a name holds small letters, figures and hyphens only")
        return EXIT_REFUSED
    out.mkdir(parents=True, exist_ok=True)
    counted, worst, texts, sheets, notes = {}, EXIT_OK, [], [], 0
    for book, cal, found, run, readings, inks, redactions, compaction in ready:
        _say(f"-- {book}: {args.kind}{', ' + layout.describe() if layout.describe() else ''}, by {run if found is not None else 'stored readings only'}")
        made, comp, printed, mended, terse = _cut_composed(root, cal, found, readings, inks, recipe, compaction)
        comp, one = mended.comp, argparse.Namespace(**{**vars(args), "book": book, "columns": None, "examples_stay": "example" in recipe.kinds})
        counted[book] = {"run": run if found is not None else None, "flow": comp.flow, "printed": printed, "left_out": dict(Counter(comp.left_out.values()).most_common()), "stale": made.stale}
        if terse is not None:
            counted[book]["terse"] = {"run": compaction.run, "read_again": compaction.reread_run or None, "sections": terse.terse, "in_the_books_words": dict(terse.book_words),
                                      "lines": terse.lines, "lines_withheld": terse.lines_withheld, "letters": list(terse.letters)}
        if not comp.nodes:
            _say(f"{book}: nothing is left to print in this version")
            continue
        folios, title, file = {p: cal.folio(p) for p in {n.page for n in comp.nodes}}, f"{naming.labelled(root, book)}: {sorting.describe(recipe)}", f"{book}-{suffix}"
        applied = None
        if redactions:  # a rewording is printed only with its footnote, which the Markdown file alone has (D144)
            from . import srdredact

            applied = srdredact.apply(comp, redactions)
            comp = applied.comp
            notes += len(applied.notes)
        codes = [_srd_markdown(one, root, cal, comp, mended, made, printed, file, title, folios, applied)]
        texts.append(paths.srd_dir(root, book) / f"{file}.md")
        if pymupdf is not None and not recipe.redact:
            codes.append(_srd_pdf(one, root, cal, comp, mended, made, printed, file, title, folios))
            sheets.append((book, paths.srd_dir(root, book) / f"{file}.pdf"))
        counted[book]["checks_clean"] = max(codes) == EXIT_OK
        worst = max(worst, *codes)
    if not texts:
        _say("REFUSED: no book has anything to print in this version")
        return EXIT_REFUSED
    (out / f"{name}.md").write_text("\n\n".join(_notes_after(texts)) + "\n", encoding="utf-8")
    files = [f"{name}.md"]
    if recipe.redact and len(srdmd.notes(out / f"{name}.md")) != notes:
        _say(f"GATE: the joined file holds {len(srdmd.notes(out / f'{name}.md'))} footnote(s) of {notes} made")
        worst = max(worst, EXIT_GATE)
    if len(sheets) == 1:
        shutil.copyfile(sheets[0][1], out / f"{name}.pdf")
    elif sheets:
        with pymupdf.open() as whole:
            marks = []
            for book, path in sheets:
                with pymupdf.open(path) as part:
                    marks.append([1, naming.labelled(root, book), whole.page_count + 1])
                    whole.insert_pdf(part)
            whole.set_toc(marks)
            whole.save(out / f"{name}.pdf", garbage=3, deflate=True)
    files += [f"{name}.pdf"] if sheets else []
    store.write_json(out / f"{name}.json", {"kind": args.kind, "settings": recipe.settings(), "layout": layout.settings(), "books": counted, "files": files, "checks_clean": worst == EXIT_OK})
    _say(f"export written: {', '.join(str(out / f) for f in files)}")
    return worst


def cmd_wiki(args: argparse.Namespace, root: Path) -> int:
    """A TiddlyWiki of one book or several, cross-linked within them, from
    their source documents and their matched contents and index."""
    from . import abbreviations, modeldepicts, naming, snips, sourcedoc, wiki

    books, ready = list(dict.fromkeys([args.book, *(args.more or ())])), []
    for book in books:  # all of them are looked at before anything is written
        written = paths.source_dir(root, book) / f"{book}.md"
        if book not in paths.stored_books(root) or not written.exists():
            _say(f"REFUSED: {book} has no source document yet; nothing was written")
            return EXIT_REFUSED
        cal = _calibration(root, book)
        head, entries = sourcedoc.read(written)
        if head is None or head.get("extraction") != cal.book.extraction_id:
            _say(f"REFUSED: {book}: its source document was made from another extraction; make it again first")
            return EXIT_REFUSED
        found = paths.navigation_path(root, book)
        nav = store.read_json(found) if found.exists() else None
        if nav is not None and nav.get("extraction") != cal.book.extraction_id:
            nav = None
        found = paths.abbreviations_path(root, book)
        short = store.read_json(found) if found.exists() else None
        if short is not None and (short.get("version") != abbreviations.VERSION or short.get("extraction") != cal.book.extraction_id):
            short = None
        items, _ = snips.load(root, book, cal)  # a book without a tag store is built without its keywords
        keywords = None if items is None else [
            {k: r[k] for k in ("text", "block", "basis", "folio")}
            for r in snips.rows(snips.Book(book, naming.labelled(root, book), cal, items, nav, _sections(root, book, cal))).rows if r["what"] == "keyword"]
        depicted, _ = modeldepicts.stored(root, cal)  # a book with no picture run of this extraction is built without what its pictures show
        _say(f"-- {book}: read")
        ready.append(wiki.Book(book, naming.labelled(root, book), cal, entries, written.parent, nav, short, keywords, depicted))
    out, name = paths.exports_dir(root), args.name or f"{'-'.join(books)[:60]}-wiki"
    if name != Path(name).name or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        _say("REFUSED: a name holds small letters, figures and hyphens only")
        return EXIT_REFUSED
    made = wiki.make(ready)
    wiki.write(made, out / f"{name}.tiddlers.json")
    _say(wiki.render(made, ready))
    files, empty = [f"{name}.tiddlers.json"], Path(args.empty) if args.empty else paths.REPO_ROOT / "vendor" / wiki.EMPTY
    if empty.is_file():
        try:
            page = wiki.as_html(made, empty.read_text(encoding="utf-8"), ", ".join(b.name for b in ready))
        except ValueError as error:
            _say(f"REFUSED: {empty}: {error}; nothing was written")
            return EXIT_REFUSED
        (out / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")
        files.insert(0, f"{name}.html")
        _say(f"wiki written: {out / f'{name}.html'}, to open in a browser, and its tiddlers alone in {name}.tiddlers.json")
    else:
        _say(f"wiki written: {out / f'{name}.tiddlers.json'}; import it into a TiddlyWiki. No HTML file: TiddlyWiki's empty file is not at {empty} (deploy/install.sh fetches it)")
    store.write_json(out / f"{name}.json", {"kind": "wiki", "version": wiki.VERSION, "books": {b.alias: {"index": bool((b.navigation or {}).get("index")), "abbreviations": bool((b.abbreviations or {}).get("abbreviations")), "keywords": b.keywords is not None, "pictures": b.depicted is not None} for b in ready}, "files": files, "checks_clean": True, **dict(made.counts)})
    return EXIT_OK


def cmd_snips(args: argparse.Namespace, root: Path) -> int:
    """A table locating each rule passage, value and keyword of one book or
    several, a line each, from their tag stores; no model (D141)."""
    from . import naming, snips

    books, ready = list(dict.fromkeys([args.book, *(args.more or ())])), []
    for book in books:  # all of them are looked at before anything is written
        if book not in paths.stored_books(root):
            _say(f"REFUSED: {book} has no extraction and profile; nothing was written")
            return EXIT_REFUSED
        cal = _calibration(root, book)
        found, why = snips.load(root, book, cal)
        if found is None:
            _say(f"REFUSED: {book}: {why}; nothing was written")
            return EXIT_REFUSED
        ready.append(snips.Book(book, naming.labelled(root, book), cal, found, _navigation(root, book, cal), _sections(root, book, cal)))
    out, name = paths.exports_dir(root), args.name or f"{'-'.join(books)[:60]}-snips"
    if name != Path(name).name or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        _say("REFUSED: a name holds small letters, figures and hyphens only")
        return EXIT_REFUSED
    made = snips.Made()
    for one in ready:
        _say(f"-- {one.alias}: read")
        part = snips.rows(one)
        made.rows.extend(part.rows)
        made.counts.update(part.counts)
    snips.write(made.rows, out / f"{name}.csv", out / f"{name}.jsonl")
    _say(snips.render(made))
    per = {b.alias: {k.split(": ", 1)[1]: n for k, n in made.counts.items() if k.startswith(b.alias + ": ")} for b in ready}
    store.write_json(out / f"{name}.json", {"kind": "snips", "books": per, "files": [f"{name}.csv", f"{name}.jsonl"], "rows": len(made.rows), "checks_clean": True})
    _say(f"snips written: {out / f'{name}.csv'} and {name}.jsonl, the same rows")
    return EXIT_OK


def cmd_audience(args: argparse.Namespace, root: Path) -> int:
    from . import audience

    chosen = _audience_list(args.list)
    if chosen is None:
        return EXIT_REFUSED
    return _locate(args, root, audience.bound(chosen), paths.audience_dir, "audience", "audience", "audiences", unit="run(s) of sections")


def cmd_compact(args: argparse.Namespace, root: Path) -> int:
    """Ask a model for each section's terse lines (D148), or collect them."""
    from . import compact

    return _locate(args, root, compact, paths.compact_dir, "compact", "compaction", "the terse lines of each section", unit="run(s) of sections")


def cmd_reread(args: argparse.Namespace, root: Path) -> int:
    """Ask a second reader what the stored terse lines lose (D148), or collect its answers."""
    from . import compact, reread

    if args.collect:
        return _locate(args, root, reread.bound(compact.Compaction("", {})), paths.reread_dir, "reread", "second reading", "what the terse lines lose", unit="run(s) of sections")
    made, why = compact.stored(root, _calibration(root, args.book))
    if made is None:
        _say(f"REFUSED: {args.book}: {why}; nothing was sent")
        return EXIT_REFUSED
    _say(f"reading   compaction run {made.run}")
    return _locate(args, root, reread.bound(made), paths.reread_dir, "reread", "second reading", "what the terse lines lose", unit="run(s) of sections")


def _audience_list(name: str):
    """The named list of audiences, or None with the refusal said."""
    from . import audience

    if name not in audience.LISTS:
        _say(f"REFUSED: no list of audiences named {name!r}; there are: {', '.join(audience.LISTS)}")
        return None
    return audience.LISTS[name]


def cmd_audience_compare(args: argparse.Namespace, root: Path) -> int:
    """Two collected audience runs of one book side by side, each made with its own list of audiences. Reads what is stored; sends nothing."""
    from . import audience

    runs, lists = [], []
    for name, listed in ((args.run, args.list), (args.against, args.against_list or args.list)):
        chosen = _audience_list(listed)
        if chosen is None:
            return EXIT_REFUSED
        at = audience.version(chosen)
        home = paths.audience_dir(root, args.book, at, name)
        if not (home / "raw.jsonl").exists():
            _say(f"REFUSED: no collected audience run named {name!r} at prompt {at} (list {chosen.name})")
            return EXIT_REFUSED
        batch = store.read_json(home / "batch.json")
        requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
        if batch.get("collected_sha") != store.jsonl_digest(requests):
            _say(f"REFUSED: the requests of run {name!r} are not the ones its responses were collected for")
            return EXIT_REFUSED
        lists.append(chosen)
        runs.append(
            (batch.get("extraction"), requests, audience.verify_all(requests, store.read_jsonl(home / "raw.jsonl", RawTagResult), chosen))
        )
    if runs[0][0] != runs[1][0]:
        _say("REFUSED: the two runs were made from different extractions of the book; their block ids do not compare")
        return EXIT_REFUSED
    named = tuple(dict.fromkeys(word for chosen in lists for word in chosen.takes_names))
    if lists[0] is not lists[1]:
        _say(f"lists     {args.run}: {lists[0].name}; {args.against}: {lists[1].name}")
    _say(audience.render_agreement(audience.agree(runs[0][1:], runs[1][1:], named), args.run, args.against))
    for name, (_, requests, verified) in zip((args.run, args.against), runs):
        _say(audience.render_packing(audience.packing(requests, verified), name))
    _say(audience.PACKING_NOT_CHECKED)
    return EXIT_OK


def _locate(args: argparse.Namespace, root: Path, kind, home_dir, command: str, noun: str, what: str, unit: str = "page(s)") -> int:
    """A blind locating request (`modelparts`, `modelties`, `audience`):
    sized, held back, submitted, or collected. `kind` is the module that
    owns the request; each kind keeps its runs in its own directory. A kind
    that has its own way of leaving blocks out (`leave_out`) or of saying
    what its requests hold (`render_local`) is asked for it."""
    from . import connections, modelparts, tagger

    if args.max_tokens is None:
        args.max_tokens = kind.DEFAULT_MAX_TOKENS
    spec = kind.spec()
    home = home_dir(root, args.book, spec.version, args.run or args.model)
    requests_file, batch_file, raw_file = home / "requests.jsonl", home / "batch.json", home / "raw.jsonl"
    worker = connections.worker(args.connection, args.model, home=home, spec=spec, max_tokens=args.max_tokens, effort=args.effort)

    if args.collect:
        if not batch_file.exists():
            _say(f"no submitted {noun} batch to collect for this model")
            return EXIT_REFUSED
        batch = store.read_json(batch_file)
        requests = store.read_jsonl(requests_file, PageRequest)
        if batch.get("requests_sha") != store.jsonl_digest(requests):
            _say("REFUSED: the requests file changed after the batch was submitted; nothing was stored")
            return EXIT_REFUSED
        got = _collect(worker, home, batch["batch_id"], requests, args)
        if got is None:
            return EXIT_REFUSED
        raws, used = got
        store.write_jsonl(raw_file, raws)
        store.write_json(batch_file, {**batch, "collected_sha": batch["requests_sha"], **({"usage": used} if used else {})})
        if used:
            _say("tokens    " + ", ".join(f"{n} {name}" for name, n in sorted(used.items())))
        verified = kind.verify_all(requests, raws)
        _say(kind.render_summary(verified))
        if hasattr(kind, "packing"):
            _say(kind.render_packing(kind.packing(requests, verified)))
            _say(kind.PACKING_NOT_CHECKED)
        return EXIT_OK

    cal = _calibration(root, args.book)
    pages = _parse_pages(args.pages)
    only = [b.strip() for b in args.blocks.split(",") if b.strip()] if args.blocks else None
    if args.blocks_file:
        only = [*(only or ()), *(line.strip() for line in Path(args.blocks_file).read_text(encoding="utf-8").splitlines() if line.strip())]
    if not pages and not only and not args.all:
        _say(f"name what to read for {what}: --pages, --blocks, or --all for the whole book")
        return EXIT_REFUSED
    requests = kind.build_requests(cal, pages, only)
    left_unread: dict[str, int] = {}
    outline_run = None
    if args.read_all:
        _say("unread    --read-all: every block is read, whatever the outline says")
    else:
        from . import outline

        why, note = _outline_unread(root, args.book, cal, args.outline_run)
        if why is None:
            _say(f"unread    {note}")
            if args.outline_run or "--outline-run" in note:
                return EXIT_REFUSED
            if args.all:
                # The ruling on what a book leaves unread must not lapse because its outline is missing or out of date.
                _say(
                    "REFUSED: a whole-book pass goes by the book's outline and none can be used; "
                    "run outline for this book and collect it, or pass --read-all to read every block"
                )
                return EXIT_REFUSED
        else:
            outline_run = note
            by_reason: dict[str, list] = {}
            for block in (b for r in requests for b in r.blocks if b.id in why):
                by_reason.setdefault(why[block.id], []).append(block)
            left_unread = {reason: len(blocks) for reason, blocks in sorted(by_reason.items())}
            said = "; ".join(
                f"{reason} {len(blocks)} block(s) on pages {outline.page_ranges(b.page for b in blocks)}"
                for reason, blocks in sorted(by_reason.items())
            )
            _say(f"unread    by outline run {note}: {said or 'no block of these requests'}")
            requests = getattr(kind, "leave_out", modelparts.leave_out)(requests, why)
    _say(f"{len(requests)} {noun} request(s) for {args.book} at prompt {spec.version}")
    if hasattr(kind, "render_local"):
        _say(kind.render_local(cal, requests))
    held, asked = _carried(args, root, cal, command, command, spec, requests)
    _say(json.dumps(tagger.estimate(asked, spec), indent=1, sort_keys=True))
    if not requests or _held_back(cal, requests):
        return EXIT_REFUSED
    tagger.check_images(requests, spec)  # a page image that cannot be sent refuses the run before anything is written
    if any(r.image is not None for r in requests) and not getattr(getattr(worker, "worker", worker), "takes_images", True):
        _say(f"REFUSED: {sum(r.image is not None for r in requests)} request(s) carry the page's picture and this connection is not given pictures; nothing was written or sent")
        return EXIT_REFUSED
    if not args.yes_spend:
        _say(f"this would send {len(asked)} {unit} of book text to {args.model}; pass --yes-spend to submit")
        return EXIT_REFUSED
    _put_by_stale(root, cal, command, home)
    if batch_file.exists() and not args.force:
        _say(f"a {noun} batch is already submitted for this model and prompt version; collect it, or pass --force")
        return EXIT_REFUSED
    store.write_jsonl(requests_file, requests)
    batch_id, note = _submit(worker, home, held, asked)
    store.write_json(
        batch_file,
        {
            "batch_id": batch_id,
            "model": args.model,
            **({"connection": args.connection} if args.connection else {}),
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "requests": len(requests),
            "requests_sha": store.jsonl_digest(requests),
            "extraction": cal.book.extraction_id,
            "outline": outline_run,
            "left_unread": left_unread,
            **note,
            **getattr(kind, "batch_extra", {}),
        },
    )
    _say(f"submitted batch {batch_id}; run {command} --collect with the same model and run name when it has ended")
    return EXIT_OK


def cmd_outline(args: argparse.Namespace, root: Path) -> int:
    from . import connections, outline, tagger

    spec = outline.spec()
    cal = _calibration(root, args.book)
    home = paths.outline_dir(root, args.book, spec.version, args.run or args.model or "unsent")
    requests_file, batch_file, raw_file = home / "requests.jsonl", home / "batch.json", home / "raw.jsonl"

    if args.collect:
        if not args.model or not batch_file.exists():
            _say("no submitted outline batch to collect for this model")
            return EXIT_REFUSED
        batch = store.read_json(batch_file)
        requests = store.read_jsonl(requests_file, PageRequest)
        if batch.get("requests_sha") != store.jsonl_digest(requests):
            _say("REFUSED: the request file changed after the batch was submitted; nothing was stored")
            return EXIT_REFUSED
        if batch.get("extraction") != cal.book.extraction_id:
            _say("REFUSED: the outline batch was made from another extraction of this book; nothing was stored")
            return EXIT_REFUSED
        worker = connections.worker(args.connection, args.model, home=home, spec=spec, max_tokens=batch.get("max_tokens", args.max_tokens), effort=args.effort)
        got = _collect(worker, home, batch["batch_id"], requests, args)
        if got is None:
            return EXIT_REFUSED
        raws, used = got
        store.write_jsonl(raw_file, raws)
        store.write_json(batch_file, {**batch, "collected_sha": batch["requests_sha"], **({"usage": used} if used else {})})
        raw = next((r for r in raws if r.request_id == requests[0].request_id), None)
        if raw is None:
            _say("outline   error: no stored response")
            return EXIT_REFUSED
        _say(outline.render_summary(cal, outline.verify(requests[0], raw)))
        return EXIT_OK

    saved = paths.docling_json_path(root, args.book)
    labelled = outline.labelled_index_pages(store.read_json(saved) if saved.exists() else None)
    contents = _parse_pages(args.contents_pages) or ()
    skipped = _parse_pages(args.skip_pages) or ()
    request = outline.build_request(cal, contents, skipped)
    _say(f"1 outline request for {args.book} at prompt {spec.version}")
    _say(outline.render_local(cal, request, labelled))
    _say(json.dumps(tagger.estimate([request], spec), indent=1, sort_keys=True))
    if not request.blocks:
        _say("REFUSED: the flow holds no heading; there is no outline to send")
        return EXIT_REFUSED
    if _held_back(cal, [request]):
        return EXIT_REFUSED
    held, asked = _carried(args, root, cal, "outline", "outline", spec, (request,))
    if not args.model or not args.yes_spend:
        _say(
            f"this would send {len(request.blocks)} heading(s) and {len(request.context_before)} block(s) of contents pages "
            "to a model; name it with --model and pass --yes-spend to submit"
        )
        return EXIT_REFUSED
    _put_by_stale(root, cal, "outline", home)
    if batch_file.exists() and not args.force:
        _say("an outline batch is already submitted for this model and prompt version; collect it, or pass --force")
        return EXIT_REFUSED
    worker = connections.worker(args.connection, args.model, home=home, spec=spec, max_tokens=args.max_tokens, effort=args.effort)
    store.write_jsonl(requests_file, [request])
    batch_id, note = _submit(worker, home, held, asked)
    store.write_json(
        batch_file,
        {
            "batch_id": batch_id,
            "model": args.model,
            **({"connection": args.connection} if args.connection else {}),
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "requests": 1,
            "requests_sha": store.jsonl_digest([request]),
            "extraction": cal.book.extraction_id,
            "contents_pages": list(contents),
            "skipped_pages": list(skipped),
            **note,
        },
    )
    _say(f"submitted batch {batch_id}; run outline --collect with the same model and run name when it has ended")
    return EXIT_OK


def cmd_build(args: argparse.Namespace, root: Path) -> int:
    from . import gates, pipeline, prompt

    version = args.prompt_version or prompt.PROMPT_VERSION
    cal = _calibration(root, args.book)
    if args.local_run:
        home = paths.local_tags_dir(root, args.book, version, args.local_run)
        why = _local_run_refusal(home, cal.book.extraction_id)
        if why is None:
            requests = store.read_jsonl(home / "requests.jsonl", PageRequest)
            raws = store.read_jsonl(home / "raw.jsonl", RawTagResult)
            # Report only: the index and the ledger stay the batch's.
            args.no_index, args.accept_ledger = True, False
            _say(f"built from local run {home.name}: reported only, no index or ledger is written")
    else:
        requests = store.read_jsonl(_requests_path(root, args.book, version), PageRequest)
        raws = store.read_jsonl(_raw_path(root, args.book, version), RawTagResult)
        why = _answers_other_requests(root, args.book, version, requests, collected=True)
    if why:
        _say(f"REFUSED: {why}; nothing was written")
        return EXIT_REFUSED
    ledger = None if args.accept_ledger else store.load_ledger(root, args.book)
    out_dir = None if args.no_index else paths.index_dir(root, args.book)

    try:
        result = pipeline.build(
            cal, requests, raws, version, out_dir=out_dir, ledger=ledger, allow_shrink=args.allow_shrink
        )
    except pipeline.LedgerFailure as failure:
        _say(f"REFUSED: {failure}; nothing was written")
        for f in failure.check.new:
            blocks = f"  blocks {', '.join(f.members)}" if f.members else ""
            _say(f"  new  {f.gate:<10} {f.key}  p{f.page}  {f.snippet}{blocks}")
        _say("fix the defect, add a waiver with a reason, or pass --accept-ledger to record these as known")
        return EXIT_GATE

    _say(pipeline.render_summary(result))
    if args.findings:
        for g in result.gates:
            for f in g.findings[: args.findings]:
                _say(f"  {g.gate:<10} {f.key}  p{f.page}  x{f.count}  {f.snippet}")
    if result.manifest is not None:
        _say(
            f"index written: {result.manifest.entry_count} entries, {result.manifest.instance_count} instances, "
            f"{result.manifest.container_count} heading containers"
        )

    if args.local_run:
        return EXIT_OK
    # A build of some pages cannot say a finding on the others is fixed.
    partial = any(g.gate == "residue" and g.checked < g.total for g in result.gates)
    old = store.load_ledger(root, args.book)
    if args.accept_ledger or old is None:
        from .models import Ledger

        fresh = Ledger(book=args.book, waivers=old.waivers if old else ())
        mine = old is not None and old.extraction in ("", cal.book.extraction_id)
        base = old if mine else fresh
        recorded = gates.ratchet(result.gates, base)
        if partial and base.known:
            recorded = _keeping(recorded, base)
            _say("ledger recorded: these findings were added to the known set; not every page was tagged, so nothing was removed")
        else:
            _say("ledger recorded: these findings are now the known set")
        store.save_ledger(root, _stamped(recorded, cal))
    elif result.ledger_check is not None and result.ledger_check.fixed:
        fixed = sum(len(v) for v in result.ledger_check.fixed.values())
        if partial:
            _say(f"{fixed} known finding(s) did not occur, but not every page was tagged: the ledger was left as it is")
        else:
            store.save_ledger(root, _stamped(gates.ratchet(result.gates, old), cal))
            _say(f"ledger ratcheted down: {fixed} known finding(s) no longer occur")
    return EXIT_OK


def _keeping(recorded, base):
    """`recorded` with every key `base` already knew kept: what a build of
    some pages may add to a ledger without removing anything from it."""
    gates_named = sorted(set(recorded.known) | set(base.known))
    known = {g: tuple(sorted(set(recorded.known.get(g, ())) | set(base.known.get(g, ())))) for g in gates_named}
    return recorded.model_copy(update={"known": known})


def _stamped(ledger, cal):
    """The ledger, naming the extraction its block-id keys belong to."""
    return ledger.model_copy(update={"extraction": cal.book.extraction_id})


def cmd_audit(args: argparse.Namespace, root: Path) -> int:
    from . import audit, pipeline, prompt

    version = args.prompt_version or prompt.PROMPT_VERSION
    cal = _calibration(root, args.book)
    if _raw_path(root, args.book, version).exists():
        requests = store.read_jsonl(_requests_path(root, args.book, version), PageRequest)
        raws = store.read_jsonl(_raw_path(root, args.book, version), RawTagResult)
        why = _answers_other_requests(root, args.book, version, requests, collected=True)
        if why:
            _say(f"REFUSED: {why}; nothing was written")
            return EXIT_REFUSED
    else:
        # A book that was never tagged still has blocks, kinds, gaps, and rule parts to look at.
        requests, raws = [], []
        _say(f"no tag responses are stored for {args.book} at prompt {version}: no page is drawn as tagged")
    # No ledger and no index: the audit shows what the build does with every
    # block, whether or not its findings are known.
    result = pipeline.build(cal, requests, raws, version)
    out = paths.audit_dir(root, args.book)
    # Table cells are drawn from the saved Docling document, when this data
    # directory still holds it.
    saved = paths.docling_json_path(root, args.book)
    runs, left_out = ([], []) if args.no_model_parts else _parts_runs(root, args.book, cal)
    for note in left_out:
        _say(note)
    report = audit.write_audit(
        cal,
        result,
        {r.page for r in requests},
        out,
        pdf_path=args.pdf,
        pages=_parse_pages(args.pages),
        scale=args.scale,
        prompt_version=version,
        docling=store.read_json(saved) if saved.exists() else None,
        model_runs=runs,
    )
    _say(audit.render_report(report))
    _say(f"audit written: {out / 'index.html'}")
    return EXIT_OK


def cmd_srd(args: argparse.Namespace, root: Path) -> int:
    """Lay a book's text out fresh as a PDF under its data directory, and say
    what was printed, what was left out and why, and what two checks of the
    written file found. Everything is kept in this step: no model is asked,
    and no rule is told from an example or from lore. With `--leave-unread`
    the parts a collected outline names as names, licence, index, or contents,
    and the pages the operator kept from that outline, are left out and
    counted, and the file takes another name, so both can be looked at side
    by side.

    With `--mechanics` the examples a label names, the tables of templates,
    and what the book's stored readings name are left out too, and the
    written file is searched for them. With `--pages` only those pages of the
    book are laid out. With `--redact` the book's stored redactions are
    applied to the Markdown file, which takes another name: rows and columns
    of tables left out, and rewordings, each with a footnote of its original
    with REDACTED over each listed name."""
    if not args.markdown:
        try:
            import pymupdf  # noqa: F401
        except ImportError:
            _say("REFUSED: laying out a PDF needs PyMuPDF, which is in the `integration` extra; nothing was written (--markdown needs none)")
            return EXIT_REFUSED

    if args.redact and not args.markdown:
        _say("REFUSED: --redact prints each rewording with a footnote of its original, which only the Markdown file has; nothing was written")
        return EXIT_REFUSED
    cal = _calibration(root, args.book)
    composed = _srd_composed(args, root, cal)
    if isinstance(composed, int):
        return composed
    comp, mended, made, printed, name, kept = composed
    folios = {page: cal.folio(page) for page in {n.page for n in comp.nodes}}
    title = f"{args.book}: text laid out fresh, {kept}"
    if args.markdown:
        applied = None
        if args.redact:
            from . import srdredact

            redactions, why = _srd_redactions(root, args.book, cal)
            if redactions is None:
                _say(f"REFUSED: {why}; nothing was written")
                return EXIT_REFUSED
            _say(f"redactions  {why}")
            applied = srdredact.apply(comp, redactions)
            comp, name, title = applied.comp, f"{name}-redacted", f"{title}, and the names of its setting"
        return _srd_markdown(args, root, cal, comp, mended, made, printed, name, title, folios, applied)
    return _srd_pdf(args, root, cal, comp, mended, made, printed, name, title, folios)


def _srd_composed(args: argparse.Namespace, root: Path, cal: Calibration):
    """What `srd` prints, composed and mended, by the options that choose
    it: (composition, what mending did, the cut made or None, blocks printed,
    the file's name, what was kept in words). An exit code when it is
    refused; what was refused is said."""
    from . import srd, srdcut

    unread: dict[str, str] | None = None
    name, kept = f"{args.book}-srd-all", "everything kept"
    if args.leave_unread:
        unread, note = _outline_unread(root, args.book, cal, args.outline_run)
        if unread is None:
            _say(f"REFUSED: --leave-unread goes by the book's outline; {note}; nothing was written")
            return EXIT_REFUSED
        _say(f"unread      by outline run {note}")
        name, kept = f"{args.book}-srd-less-unread", "less what its outline leaves unread"
    made = None
    if args.mechanics:
        readings, why = _srd_readings(root, args.book, cal)
        if readings is None:
            _say(f"REFUSED: {why}; nothing was written")
            return EXIT_REFUSED
        _say(f"readings    {why}")
        made = srdcut.cut(cal, readings)
        name = f"{args.book}-srd-mechanics" + ("-less-unread" if args.leave_unread else "")
        kept = "less examples, tables of templates, and what its readings name" + (", and what its outline leaves unread" if args.leave_unread else "")
    only = _parse_pages(args.pages)
    if only:
        unread = dict(unread or {})
        for block in cal.flow:
            if block.page not in only:
                unread.setdefault(block.id, "not on the pages asked for")
        name, kept = f"{name}-p{only[0]}-{only[-1]}", f"{kept}; pages {only[0]} to {only[-1]} only"
    inks, why = _symbol_inks(root, args.book, cal)
    if inks is None:
        _say(f"REFUSED: {why}; nothing was written")
        return EXIT_REFUSED
    if cal.glyphs:
        _say(f"inks        {why}")
    comp = srd.compose(cal, unread, made.cut if made is not None else None, inks)
    _say(srd.render_composition(comp))
    printed = len(comp.nodes)
    # The accounting above is of blocks; from here a paragraph the extraction broke in two is one node.
    mended = srd.mend(cal, comp)
    comp = mended.comp
    _say(srd.render_mended(mended))
    return comp, mended, made, printed, name, kept


def _srd_pdf(args, root: Path, cal: Calibration, comp, mended, made, printed: int, name: str, title: str, folios: dict[int, int]) -> int:
    """The composition laid out as a PDF (`booklayout.lay_out`), and the checks of the written file.
    `--layout book` lays it out in the book's design, read from what is stored, with the font programs and
    furniture of the book's PDF when one is found (`--pdf`, `--pdf-dir`, or TTRPG_EXTRACT_PDFS)."""
    import dataclasses

    from . import booklayout, design, srd, srdcut

    held = getattr(args, "layout", None)
    laid = held if isinstance(held, booklayout.Settings) else booklayout.Settings.of(held)
    read, why_not = booklayout.read_design(cal, root) if laid.design == "book" else (None, "")
    if why_not:
        _say(f"design      none: {why_not}; laid out plain")
    if read is not None:
        _say(design.render(read))
    asked = getattr(args, "columns", None)  # the srd command's --columns; a build's are in its layout, and its name says them
    columns = asked or laid.columns or (read.columns if read is not None else 1)
    if asked and asked > 1 and (read is None or asked != read.columns):
        name = f"{name}-{asked}col"  # beside the file of the book's own columns, and not over it
    out = paths.srd_dir(root, args.book) / f"{name}.pdf"
    pdf, why = _source_pdf(args, root, cal.book.book) if read is not None else (None, "")
    built = booklayout.lay_out(
        cal, comp, out, root=root, title=title, foot=name, folios=folios, design=read, pdf=pdf,
        why_no_pdf=why or "no PDF was given (--pdf, --pdf-dir or " + paths.PDF_DIR_ENV + ")", columns=columns,
        art=laid.art, furniture=laid.furniture,
    )
    short = laid.design == "book" and (read is None or not built.report.get("kit", {}).get("pdf"))
    if short:  # the design was asked for and is drawn without what the book's PDF lends, or not at all
        _say(f"layout      short: {why_not or built.report.get('kit', {}).get('why') or 'the book PDF lent nothing'}")
    layout, placed, back, texts, repeating = built.layout, built.placed, built.back, built.texts, built.purchaser_lines
    _say(srd.render_checks(comp, layout, placed, back, repeating))
    said = booklayout.render(built)
    if said:
        _say(said)
    checked = srdcut.check(comp, texts) if made is not None else None
    bare = srdcut.bare_headings(cal, comp) if made is not None else None
    lost = srdcut.untitled(cal, comp) if made is not None else None
    if made is not None:
        _say(srdcut.render(made, comp, checked, bare, lost))
    store.write_json(
        out.with_suffix(".report.json"),
        {
            "bare_headings": None if bare is None else list(bare),
            "untitled_headings": None if lost is None else {"as_tall": list(lost[0]), "shorter": list(lost[1])},
            "cut": {block_id: dict(reasons) for block_id, reasons in comp.cut.items()},
            "read": comp.read,
            "left_out_found_in_file": None if checked is None else list(checked.found),
            "left_out_in_file_by_right": None if checked is None else list(checked.by_right),
            "example_labels_in_file": None if checked is None else checked.labels,
            "book": args.book,
            "extraction": cal.book.extraction_id,
            "flow": comp.flow,
            "printed": printed,
            **_mended_report(mended),
            "left_out": dict(comp.left_out),
            "grid_mismatch": list(comp.grid_mismatch),
            "marks": comp.marks,
            "symbols": comp.symbols,
            "symbols_with_no_ink": comp.inkless,
            "signs": comp.signs,
            "leader_rows_left_out": comp.leaders,
            "miscounted": list(comp.miscounted),
            "tables_less_a_column": list(comp.columns),
            "pages": layout.pages,
            "columns": layout.columns,
            "tables_across_the_frame": layout.across,
            "column_left_empty_above_them": round(layout.blank, 1),
            "failures": [list(f) for f in layout.failures],
            "placement": dataclasses.asdict(placed),
            "read_back": dataclasses.asdict(back),
            "purchaser_lines_found": repeating,
            "nodes": {n.id: n.block_id for n in comp.nodes},
            **({"design_not_read": why_not} if why_not else {}),
        "layout_asked": laid.settings(),
        "layout_short": short,
            **built.report,
        },
    )
    _say(f"srd written: {out}")
    clean = (
        built.clean  # every gate of the written file (`booklayout.Built.clean`)
        and not short
        and (checked is None or (not checked.found and (not checked.labels or getattr(args, "examples_stay", False))))
    )
    return EXIT_OK if clean else EXIT_GATE


def _mended_report(mended) -> dict:
    return {
        "joined": [list(pair) for pair in mended.joined],
        "half_cut": [list(pair) for pair in mended.half_cut],
        "unfinished": list(mended.unfinished),
        "words_joined": mended.words_joined,
        "words_left": mended.words_left,
        "ordinals_joined": mended.ordinals_joined,
        "ordinals_left": mended.ordinals_left,
    }


def _srd_markdown(
    args, root: Path, cal: Calibration, comp, mended, made, printed: int, name: str, title: str, folios: dict[int, int], applied=None
) -> int:
    """The composition written as one Markdown file, and the file read back:
    every node is the block at its place, and the searches for a purchaser's
    line, for left-out text and for example labels run on what was read.
    With redactions applied, the footnotes are read back too, and a listed
    name still printed, in a node or in a footnote, fails the gate."""
    from . import gates, srdcut, srdmd, srdredact

    out = paths.srd_dir(root, args.book) / f"{name}.md"
    srdmd.write(comp, out, folios, title=title, notes=applied.notes if applied is not None else ())
    blocks = srdmd.read(out)
    back = srdmd.read_back(comp, blocks)
    text = srdmd.plain(blocks)
    repeating = gates.stamp_lines_in(cal, text)
    _say(srdmd.render(back))
    notes_same = notes_named = None
    if applied is not None:
        written = srdmd.notes(out)
        notes_same = sum(1 for number, words in applied.notes if written.get(number) == words) if len(written) == len(applied.notes) else 0
        notes_named = srdredact.names_in(written.values(), _srd_redactions(root, args.book, cal)[0] or ())
        _say(srdredact.render(applied, notes_same, notes_named))
    _say("purchaser   " + ("no purchaser's line is known for this book" if repeating is None else f"{repeating} purchaser's line(s) found in the written file"))
    checked = srdcut.check(comp, [text]) if made is not None else None
    bare = srdcut.bare_headings(cal, comp) if made is not None else None
    lost = srdcut.untitled(cal, comp) if made is not None else None
    if made is not None:
        _say(srdcut.render(made, comp, checked, bare, lost))
    store.write_json(
        out.with_suffix(".report.json"),
        {
            "bare_headings": None if bare is None else list(bare),
            "untitled_headings": None if lost is None else {"as_tall": list(lost[0]), "shorter": list(lost[1])},
            "cut": {block_id: dict(reasons) for block_id, reasons in comp.cut.items()},
            "read": comp.read,
            "left_out_found_in_file": None if checked is None else list(checked.found),
            "left_out_in_file_by_right": None if checked is None else list(checked.by_right),
            "example_labels_in_file": None if checked is None else checked.labels,
            "book": args.book,
            "extraction": cal.book.extraction_id,
            "flow": comp.flow,
            "printed": printed,
            **_mended_report(mended),
            "left_out": dict(comp.left_out),
            "grid_mismatch": list(comp.grid_mismatch),
            "marks": comp.marks,
            "symbols": comp.symbols,
            "symbols_with_no_ink": comp.inkless,
            "signs": comp.signs,
            "leader_rows_left_out": comp.leaders,
            "miscounted": list(comp.miscounted),
            "tables_less_a_column": list(comp.columns),
            "read_back": {"nodes": back.nodes, "blocks": back.blocks, "same": back.same, "first_wrong": back.first_wrong},
            "purchaser_lines_found": repeating,
            "nodes": {n.id: n.block_id for n in comp.nodes},
            "redaction": None
            if applied is None
            else {
                "names_listed": applied.names,
                "reworded": applied.reworded,
                "rows_left_out": applied.rows,
                "columns_left_out": applied.columns,
                "tables_left_with_no_row": list(applied.tables_emptied),
                "stale": list(applied.stale),
                "words_put_in": applied.put_in,
                "most_words_put_in": applied.most_put_in,
                "lost_a_figure": list(applied.figures_gone),
                "names_left": list(applied.names_left),
                "footnotes": len(applied.notes),
                "footnotes_read_back": notes_same,
                "footnotes_with_a_name": notes_named,
            },
        },
    )
    _say(f"srd written: {out}")
    clean = back.same == back.nodes == back.blocks and not repeating and (checked is None or (not checked.found and (not checked.labels or getattr(args, "examples_stay", False))))
    if applied is not None:
        clean = clean and not applied.stale and not applied.names_left and notes_same == len(applied.notes) and not notes_named
    return EXIT_OK if clean else EXIT_GATE


def cmd_source(args: argparse.Namespace, root: Path) -> int:
    """Write the book's source document (D100): its flow as one Markdown file,
    a metadata line before each entry, and a manifest of every block that is
    not printed. Read the file back against the source, the extraction, and
    the book's purchaser's lines; a finding exits 3. No model is asked.

    The parts a collected outline leaves unread are listed beside the file.
    With no outline collected, nothing is left unread by kind, and the pages
    the profile rules unread are still left out; the report says which.

    Every stored classification is read again into the tag store (D103),
    written beside the book, and carried on the metadata line of the entry
    that holds its block; a run of another extraction is refused and
    counted. The book's pages are drawn beside it with every block coloured
    by what the document did with it (`_source_audit`). The file names the store's digest. A stored tag no item stands
    for exits 3 too."""
    from . import sourcedoc, tagstore

    cal = _calibration(root, args.book)
    unread, note = _outline_unread(root, args.book, cal, args.outline_run)
    if unread is None:
        if args.outline_run is not None or note.endswith("name one with --outline-run"):
            _say(f"REFUSED: {note}; nothing was written")
            return EXIT_REFUSED
        unread, outline_run = {}, "none"
        for block in cal.flow:
            if block.page in cal.unread_pages:
                unread[block.id] = cal.unread_pages[block.page]
        _say(f"unread      {note}; {len(unread)} block(s) on pages the profile rules unread")
    else:
        outline_run = note
        _say(f"unread      by outline run {note}: {len(unread)} block(s)")
    inks, why = _symbol_inks(root, args.book, cal)
    if inks is None:
        _say(f"REFUSED: {why}; nothing was written")
        return EXIT_REFUSED
    found_tags, items, digest = _tag_store(root, cal, unread)
    made_from = {
        "profile": sourcedoc.profile_digest(cal),
        "outline": outline_run,
        "inks": str(sum(1 for row in inks.values() for ink in row if ink is not None)) if paths.srd_inks_path(root, args.book).exists() else "none",
        "tags": digest,
        "turned": str(len(cal.turned)),
    }
    # Rule parts and ties are kept in the store and not yet printed on the
    # metadata line: a span names offsets in the extraction's text, and the
    # line's form for them is not settled.
    printed = [i for i in items if i.family not in tagstore.SPAN_FAMILIES]
    if len(printed) < len(items):
        _say(f"spans       {len(items) - len(printed)} rule-part and tie item(s) kept in the tag store, not printed on the metadata line")
    source = sourcedoc.make(cal, unread, inks, made_from, printed)
    out = paths.source_dir(root, args.book) / f"{args.book}.md"
    shots, why = _pictures(args, root, cal, [e.ids for e in source.entries if e.kind == "picture"], out.parent)
    if shots is None:
        _say(f"REFUSED: {why}; nothing was written")
        return EXIT_REFUSED
    source = sourcedoc.with_pictures(source, {p.block_id: p.asset() for p in shots})
    sourcedoc.write(source, out, title=f"{args.book}: source document")
    found = sourcedoc.check(cal, source, out)
    store.write_json(out.with_suffix(".manifest.json"), sourcedoc.manifest(source, found))
    _say(sourcedoc.render(source, found))
    _say(f"source written: {out}")
    _source_audit(args, root, cal, source)
    return EXIT_OK if found.clean and not tagstore.unplaced(found_tags, items) else EXIT_GATE


def cmd_walls(args: argparse.Namespace, root: Path) -> int:
    """Make a map printed on a square grid into walls (D160), in two steps.
    First its grid is found and every mode of the wall tracer tried: a recipe
    with no walls and an overlay a mode are written, and it exits 3, for a
    person to look. Then --pick names the mode to go by, and the resolved
    walls, a Universal VTT file and their overlay are written. --retrace goes
    by the stored recipe as it stands, a person's corrections among it."""
    from . import mapwalls, pictures

    cal = _calibration(root, args.book)
    tracer = mapwalls.tracer_path(args.tracer)
    pdf, why = _source_pdf(args, root, args.book)
    if pdf is None:
        _say(f"REFUSED: {why or 'the map is drawn from the PDF: pass --pdf or --pdf-dir'}; nothing was written")
        return EXIT_REFUSED
    block = cal.by_id.get(f"#/pictures/{args.picture.rsplit('/', 1)[-1]}")
    if block is None or block.label != "picture":
        _say("REFUSED: the extraction holds no such picture; nothing was written")
        return EXIT_REFUSED
    page, box = block.page, (block.bbox.x0, block.bbox.top, block.bbox.x1, block.bbox.bottom)
    if args.box:
        box = args.box
    home, name = paths.walls_dir(root, args.book), block.id.rsplit("/", 1)[-1]
    recipe_path = home / f"{name}.recipe.json"
    held = None
    if args.retrace or args.pick:
        if not recipe_path.is_file():
            _say("REFUSED: no recipe is stored for this picture; run it without --retrace or --pick first")
            return EXIT_REFUSED
        held = store.read_json(recipe_path)
        if held.get("extraction") != cal.book.extraction_id:
            _say("REFUSED: the stored recipe was made from another extraction; nothing was written")
            return EXIT_REFUSED
        if args.box is None:
            box = mapwalls.crop_of(held["crop"])
        if args.pick:
            held = mapwalls.picked(held, args.pick)
    elif recipe_path.is_file() and not args.replace:
        _say("REFUSED: a recipe is stored for this picture; --pick or --retrace goes by it, --replace finds a new one and loses its corrections")
        return EXIT_REFUSED

    def draw(part, scale):
        image, at, _, not_drawn = pictures.part_painted(cal, pdf, page, part, scale)
        if image is None:
            raise mapwalls.MapWallsError(not_drawn)
        return image, at

    recipe, made, offers = mapwalls.read_map(draw, tracer, page, box, held)
    recipe |= {"extraction": cal.book.extraction_id, "picture": block.id}
    if args.feet:
        recipe["grid"] |= {"distance": args.feet, "units": "ft"}
    grid, crop = mapwalls.Grid.of(recipe["grid"]), mapwalls.crop_of(recipe["crop"])
    image, at = draw(crop, min(args.square / grid.px, (mapwalls.MAX_PIXELS / ((crop[2] - crop[0]) * (crop[3] - crop[1]))) ** 0.5))
    sheet = mapwalls.on_squares(image, at, grid, args.square)
    home.mkdir(parents=True, exist_ok=True)
    store.write_json(recipe_path, recipe)
    _, cols, rows = mapwalls.frame(grid, crop)
    _say(f"grid        {grid.px:.2f} x {grid.py:.2f} pt a square, {cols} x {rows} squares{'' if held and held.get('grid') else ': found, check it on an overlay'}")
    # What an earlier run drew from another recipe is not left beside this one.
    for stale in (f"{name}.uvtt", f"{name}.walls.json", f"{name}.png", *(() if made else (f"{name}.{m}.png" for m in mapwalls.MODES))):
        (home / stale).unlink(missing_ok=True)
    if made is None:
        for offer in offers:
            walls = offer.trace["walls"]
            mapwalls.overlay(walls, grid, crop, sheet, args.square).save(home / f"{name}.{offer.mode}.png")
            n = mapwalls.counts(walls)
            _say(f"{offer.mode:<11} at {offer.trace['threshold']}: {n['walls']} wall(s), {n['doors']} door(s), {n['secret_doors']} secret, the same at {offer.run} of {len(mapwalls.THRESHOLDS)} thresholds; {name}.{offer.mode}.png")
        _say("needs a person: look at the overlays, then run it with --pick MODE, or --pick MODE@THRESHOLD; when the grid is wrong, correct it in the recipe, take out its offers and run --retrace")
        _say(f"written: {recipe_path.name} and {len(offers)} overlay(s) in {home}")
        return EXIT_GATE
    walls = made["walls"]
    mapwalls.overlay(walls, grid, crop, sheet, args.square).save(home / f"{name}.png")
    store.write_json(home / f"{name}.walls.json", {"extraction": cal.book.extraction_id, "page": page, "tracer": made["version"], "walls": walls})
    store.write_json(home / f"{name}.uvtt", mapwalls.uvtt(walls, grid, crop, sheet, args.square))
    n = mapwalls.counts(walls)
    _say(f"settings    {made['mode']} at {made['threshold']}: by the recipe, {len(recipe['walls'].get('corrections', []))} correction(s)")
    _say(f"walls       {n['walls']} wall(s), {n['doors']} door(s), {n['secret_doors']} secret door(s) written as plain walls in the .uvtt, {n['seen_through']} seen through")
    _say("not checked: whether the walls are the map's; look at the overlay. No light is placed, and a .uvtt does not say what a square measures")
    _say(f"written: {recipe_path.name}, {name}.walls.json, {name}.uvtt and {name}.png in {home}")
    return EXIT_OK


def cmd_walls_check(args: argparse.Namespace, root: Path) -> int:
    """Score `walls` against the finished recipes of the module's register,
    each map given by its crop alone. Prints and stores figures, no picture
    and no wall."""
    import pypdfium2

    from . import mapwalls, pictures

    tracer = mapwalls.tracer_path(args.module)
    given = json.loads(args.pdfs)
    rows = [r for r in mapwalls.finished(Path(args.module), sorted(given)) if not args.only or r["id"] in args.only.split(",")]
    if not rows:
        _say("REFUSED: the module's register holds no walled square map of these books")
        return EXIT_REFUSED
    out = []
    for row in rows:
        pdf = pypdfium2.PdfDocument(given[row["id"].split(".")[0]])
        page = pdf[row["pages"][0] - 1]
        try:
            one = mapwalls.score(row, lambda box, scale, page=page: pictures.page_part(page, box, scale), tracer)
        except mapwalls.MapWallsError as error:
            one = {"id": row["id"], "refused": str(error)}
        finally:
            page.close()
            pdf.close()
        out.append(one)
        _say(json.dumps(one))
    root.mkdir(parents=True, exist_ok=True)
    store.write_json(root / "_walls-check.json", out)
    with_rooms = [r for r in out if r.get("bare", {}).get("rooms", [0, 0])[1]]
    _say(f"{len(out)} drawing(s), {len(with_rooms)} with a room to meet; every room met:")
    met = lambda one: bool(one) and one["rooms"][0] == one["rooms"][1]  # noqa: E731
    for way, what in (("own", "by an offer, from the crop alone"), ("given_grid", "by an offer, on the recipe's grid")):
        _say(f"  {sum(any(met(o) for o in r.get(way, {}).values()) for r in with_rooms):>3} {what}")
    for way, what in (("best", "by the nearest setting swept, on the recipe's grid"), ("bare", "by the recipe's setting without its corrections")):
        _say(f"  {sum(met(r.get(way)) for r in with_rooms):>3} {what}")
    return EXIT_OK


def _box_arg(text: str) -> tuple[float, float, float, float]:
    """`--box`: x0,top,x1,bottom in page points."""
    try:
        x0, top, x1, bottom = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("four numbers, x0,top,x1,bottom in page points") from None
    if not (0 <= x0 < x1 and 0 <= top < bottom):
        raise argparse.ArgumentTypeError("x0,top is the top left corner and x1,bottom the bottom right")
    return x0, top, x1, bottom


LAYOUT_HELP = (
    'how it is laid out: plain (default), a letter page in a serif; book, each book\'s own page, columns, type, colours and furniture, '
    'read from its stream, with its fonts and furniture taken from its PDF; or the settings as JSON: '
    '{"design": "plain"|"book", "art": "none"|"kept", "furniture": true, "columns": null|1-3} (booklayout.Settings)'
)
PDFS_HELP = f'each book\'s PDF, as JSON: {{"book": "path"}}; by default the one under the folder {paths.PDF_DIR_ENV} names'


def _layout_arg(text: str):
    """`--layout`: plain, book, or the settings as JSON (`booklayout.Settings`)."""
    from . import booklayout

    try:
        return booklayout.Settings.of(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _source_pdf(args: argparse.Namespace, root: Path, book: str) -> tuple[Path | None, str]:
    """(the book's PDF, ''), (None, why the folder gives none), or (None, '')
    when neither `--pdf`, `--pdf-dir` nor TTRPG_EXTRACT_PDFS names a place."""
    from . import pictures

    if getattr(args, "pdf", None):
        return Path(args.pdf), ""
    if getattr(args, "pdfs", None):  # each book's own file, as the service holds it
        given = json.loads(args.pdfs).get(book)
        return (Path(given), "") if given else (None, "no PDF is given for this book in --pdfs")
    folder = getattr(args, "pdf_dir", None) or os.environ.get(paths.PDF_DIR_ENV)
    if not folder:
        return None, ""
    return pictures.one_pdf(Path(folder), pictures.origin_name(paths.docling_json_path(root, book)))


def _source_audit(args: argparse.Namespace, root: Path, cal: Calibration, source) -> None:
    """Draw every block on its page, coloured by what the source document
    did with it: an output of every run (D111). With no PDF, or one that is
    not the book's, the blocks are drawn on blank pages and the line says
    so; page images of an earlier run are not kept beside newer colours."""
    import shutil
    from types import SimpleNamespace

    from . import audit, sourcedoc

    out = paths.source_audit_dir(root, cal.book.book)
    pdf, why = _source_pdf(args, root, cal.book.book)
    saved = paths.docling_json_path(root, cal.book.book)
    given = {
        "scale": AUDIT_SCALE,
        "jpeg": AUDIT_JPEG,
        "docling": store.read_json(saved) if saved.exists() else None,
        "placed": sourcedoc.placed(source),
    }
    nothing = SimpleNamespace(entries=(), instances=())
    shutil.rmtree(out, ignore_errors=True)
    try:
        report = audit.write_audit(cal, nothing, (), out, pdf_path=pdf, **given)
    except audit.AuditError as error:
        pdf, why = None, str(error)
        report = audit.write_audit(cal, nothing, (), out, **given)
    # The pictures paint out the furniture this profile rules; a step that sends a picture checks it was made from these (D150).
    store.write_json(
        paths.source_audit_record(root, cal.book.book),
        # "crops": this run's crops' record names the profile it was cut with when cut from a PDF (D153).
        {"extraction": cal.book.extraction_id, "profile": sourcedoc.profile_digest(cal), "pdf": pdf is not None, "scale": AUDIT_SCALE, "jpeg": AUDIT_JPEG, "crops": True},
    )
    lost = report.states.get(audit.MISSING, 0)
    _say(
        f"audit       {len(report.pages)} page(s), {report.blocks} block(s), {lost} in no entry and not listed; "
        + (
            f"{len(report.text_gaps)} run(s) of words and {len(report.image_gaps)} image(s) in the PDF that no block covers"
            if pdf is not None
            else f"drawn on blank pages: {why or 'no PDF was given (--pdf, --pdf-dir or ' + paths.PDF_DIR_ENV + ')'}"
        )
    )
    _say(f"audit written: {out / 'index.html'}")


def cmd_stream(args: argparse.Namespace, root: Path) -> int:
    """Store what the PDF itself holds, and the style of the book counted
    from it (D128). No model, no card."""
    import time

    from . import stream

    blocks = store.load_blocks(root, args.book)
    pdf, why = _source_pdf(args, root, args.book)
    if pdf is None:
        _say(f"REFUSED: {why or 'no PDF was given (--pdf, --pdf-dir or ' + paths.PDF_DIR_ENV + ')'}")
        return EXIT_REFUSED
    began, out = time.monotonic(), paths.stream_dir(root, args.book)
    try:
        # Before anything is read: what is stored gives way only to the same book's.
        if (n := stream.pages(pdf)) < max(blocks.page_sizes, default=0):
            _say(f"REFUSED: the PDF has {n} page(s) and the extraction goes to page {max(blocks.page_sizes)}; it is not the book's")
            return EXIT_REFUSED
        document = stream.read(pdf, out)
    except ImportError as error:
        _say(f"REFUSED: {error.name} is not installed (pip install 'ttrpg-extract[ocr]')")
        return EXIT_REFUSED
    except stream.StreamError as error:
        _say(f"REFUSED: {error}")
        return EXIT_REFUSED
    made = stream.style(out, blocks)
    _say(stream.render(document, made))
    _say(f"            {time.monotonic() - began:.0f} s; written: {out}")
    return EXIT_OK


def cmd_ocr(args: argparse.Namespace, root: Path) -> int:
    """Read the book's pages by OCR, a second witness of what is printed
    (D113). Pages already read are kept, so a stopped run goes on."""
    import time

    from . import ocr

    sizes = store.load_blocks(root, args.book).page_sizes
    pdf, why = _source_pdf(args, root, args.book)
    if pdf is None:
        _say(f"REFUSED: {why or 'no PDF was given (--pdf, --pdf-dir or ' + paths.PDF_DIR_ENV + ')'}")
        return EXIT_REFUSED
    out_dir = paths.ocr_medium_dir(root, args.book) if args.model == ocr.MEDIUM else paths.ocr_dir(root, args.book)
    began = time.monotonic()

    def say(done: int, wanted: int) -> None:
        if done % 25 == 0:
            _say(f"  {done} of {wanted} page(s), {(time.monotonic() - began) / 60:.1f} min")

    try:
        engine = ocr.Rapid(args.threads, cuda=args.device == "cuda", size=args.model)
        run = ocr.read_book(
            pdf, sizes, engine, out_dir,
            pages=_parse_pages(args.pages), dpi=args.dpi, replace=args.replace, say=say,
        )
    except ocr.OcrError as error:
        _say(f"REFUSED: {error}")
        return EXIT_REFUSED
    seconds = time.monotonic() - began
    _say(
        f"ocr         {len(run.read)} page(s) read in {seconds / 60:.1f} min"
        + (f" ({seconds / len(run.read):.1f} s a page)" if run.read else "")
        + f", {run.lines} line(s); {len(run.kept)} read before and kept; on {args.device}"
    )
    if engine.on_processor:
        _say(f"  {engine.on_processor} of these page(s) the card could not read, so the processor did")
    for page, reason in run.unusable.items():
        _say(f"  p{page} NOT read: {reason}")
    small, medium = ocr.load(paths.ocr_dir(root, args.book)), ocr.load(paths.ocr_medium_dir(root, args.book)) if args.model == ocr.MEDIUM else None
    if medium is not None and small is not None:
        both = sorted(set(small.lines) & set(medium.lines))
        others = [b for b in paths.stored_books(root) if b != args.book]
        known = ocr.vocabulary(block.text or "" for b in others for block in store.load_blocks(root, b).blocks)
        _say(f"the {len(both)} page(s) read with both models; known = words of three letters or more that another of the {len(others)} book(s) prints")
        for name, reading in ((ocr.SMALL, small), (ocr.MEDIUM, medium)):
            t = ocr.tally(reading, both, known)
            _say(f"  {name:<7} {t.lines} line(s), {t.words} word(s), {t.known} of {t.long} known ({t.known / max(1, t.long):.1%}), score {t.score:.3f}")
    return EXIT_OK


def cmd_readings(args: argparse.Namespace, root: Path) -> int:
    """Compare the extraction with the stored OCR reading and store where
    they disagree. Corrects nothing."""
    from . import ocr, readings

    cal = _calibration(root, args.book)
    reading = ocr.load(paths.ocr_dir(root, args.book))
    if reading is None:
        _say("REFUSED: the book has no OCR reading; run ocr first")
        return EXIT_REFUSED
    found = readings.compare(cal, reading)
    store.write_json(paths.readings_path(root, args.book), readings.record(cal, reading, found))
    _say(readings.render(found, args.limit))
    _say(f"readings written: {paths.readings_path(root, args.book)}")
    return EXIT_OK


def cmd_navigation(args: argparse.Namespace, root: Path) -> int:
    """Match the book's contents, bookmarks and index to its blocks."""
    from . import navigation

    if args.book not in paths.stored_books(root):
        _say(f"REFUSED: {args.book} has no extraction and profile")
        return EXIT_REFUSED
    cal = _calibration(root, args.book)
    unread, note = _outline_unread(root, args.book, cal, args.outline_run)
    held = paths.stream_dir(root, args.book)
    made = navigation.make(cal, held if (held / "document.json").is_file() else None, unread)
    made["outline"] = note if unread is not None else None
    store.write_json(paths.navigation_path(root, args.book), made)
    _say(navigation.render(made))
    if unread is None:
        _say(f"outline     {note}: contents and index pages are not known, so only bookmarks are matched")
    _say(f"written: {paths.navigation_path(root, args.book)}")
    return EXIT_OK


def cmd_cells(args: argparse.Namespace, root: Path) -> int:
    """Compare every table's cells with the text its page holds (D159).
    `--splits` writes, per book, the merged rows it can part, before and after,
    and with `--apply` rules them in the profile (D163); nothing else is
    corrected. Exits with the gate code when a table has a defect."""
    import csv

    from . import cellcheck

    if args.apply and not args.splits:
        _say("REFUSED: --apply goes with --splits; nothing was written")
        return EXIT_REFUSED

    stored = paths.stored_books(root)
    if args.book and args.book not in stored:
        _say(f"REFUSED: {args.book} has no extraction and profile")
        return EXIT_REFUSED
    made: dict[str, dict] = {}
    without: Counter[str] = Counter()
    left: list[str] = []
    for book in [args.book] if args.book else stored:
        held, saved = paths.stream_dir(root, book), paths.docling_json_path(root, book)
        why = "no stream" if not (held / "document.json").is_file() else "no saved Docling document" if not saved.is_file() else ""
        cal = document = None
        if not why:
            document = store.read_json(held / "document.json")
            try:
                cal = _calibration(root, book)
            except (CoherenceError, ValidationError):
                # One book whose files do not fit each other does not stop the library.
                if args.book:
                    raise
                why = "a profile that does not fit the extraction"
        if not why and document.get("version") != stream.VERSION:  # type: ignore[union-attr]
            why = "a stream of an older version"
        elif not why and document["pdf"]["pages"] < max(cal.book.page_sizes, default=0):  # type: ignore[index,union-attr]
            why = "a stream of another PDF"
        if why:
            without[why] += 1
            left.append(book)
            paths.cells_path(root, book).unlink(missing_ok=True)
            continue

        def page_of(n: int, held: Path = held) -> dict | None:
            path = held / f"page-{n:04d}.json"
            return store.read_json(path) if path.is_file() else None  # type: ignore[return-value]

        found = cellcheck.check_book(cal, store.read_json(saved), document, page_of)  # type: ignore[arg-type]
        if args.splits:
            rulings = cellcheck.splits(found)
            tables = len({s.block_id for s in rulings})
            whole = sum(bool(m.whole) for t in found for m in t.merged)
            can = sum(bool(m.cuts) for t in found for m in t.merged)
            if rulings or whole:
                paths.row_splits_path(root, book).write_text(cellcheck.render_splits(cal, found), encoding="utf-8", newline="\n")  # type: ignore[arg-type]
                _say(f"{book:<12} {can} merged row(s) of {tables} table(s) can be split, {whole} left whole"
                     + (": ruled in the profile; " if rulings and args.apply else ": nothing changed; ") + f"read {paths.row_splits_path(root, book)}")
            if rulings and args.apply:
                # Read with its rulings before it is saved: one that does not fit the blocks is refused here.
                cal = Calibration(cal.book, cal.profile.model_copy(update={"split_rows": cellcheck.ruled(cal.profile.split_rows, rulings)}), cal.turned)  # type: ignore[union-attr]
                store.save_profile(root, cal.profile)
                found = cellcheck.check_book(cal, store.read_json(saved), document, page_of)  # type: ignore[arg-type]
        made[book] = cellcheck.record(cal, document, found)  # type: ignore[arg-type]
        store.write_json(paths.cells_path(root, book), made[book])
        if args.book:
            report = cellcheck.gate(found)
            _say(f"gate {report.gate:<10} {report.status:<4} {len(report.findings)} finding(s); {report.note}")
    if without:
        _say("not checked " + "; ".join(f"{n} book(s) with {why}" for why, n in without.items()) + f": {' '.join(left)}")
    if not made:
        return EXIT_REFUSED
    _say(cellcheck.render(made, args.limit))
    if args.book:
        _say(f"written: {paths.cells_path(root, args.book)}")
    else:
        with open(root / "cells.csv", "w", encoding="utf-8-sig", newline="") as fh:
            out = csv.writer(fh, lineterminator="\n")
            out.writerow(cellcheck.COLUMNS)
            out.writerows(row for book, one in made.items() for row in cellcheck.rows(book, one))
        _say(f"written: {root / 'cells.csv'}, and cells.json in each book's folder")
    bad = any(t.get(kind) for one in made.values() for t in one["tables"] for kind in cellcheck.KINDS)
    return EXIT_GATE if bad else EXIT_OK


def cmd_witness(args: argparse.Namespace, root: Path) -> int:
    """Read the tables again with a cell detector, and with `--read` the
    doubtful ones with a small vision model, and store what they say beside
    the extraction (D167). Changes no block, no table and no ruling."""
    import csv

    from . import audit, ocr, witness

    stored = paths.stored_books(root)
    if strange := [b for b in args.book or () if b not in stored]:
        _say(f"REFUSED: {' '.join(strange)}: no extraction and profile")
        return EXIT_REFUSED
    try:
        detector = witness.CellBoxes(witness.fetch(witness.CELLS), args.threads)
        reader = witness.TableReader(witness.fetch(witness.READING), args.device == "cuda", args.threads) if args.read else None
    except witness.WitnessError as error:
        _say(f"REFUSED: {error}")
        return EXIT_REFUSED
    made: dict[str, dict] = {}
    without: dict[str, list[str]] = {}
    for book in args.book or stored:
        held, saved = paths.stream_dir(root, book), paths.docling_json_path(root, book)
        document = store.read_json(held / "document.json") if (held / "document.json").is_file() else None
        pdf, why = _source_pdf(args, root, book)
        cal = None
        if pdf is None:
            why = why or "no PDF was given (--pdf-dir or " + paths.PDF_DIR_ENV + ")"
        elif document is None or not saved.is_file():
            why = "no stream or no saved Docling document"
        elif document.get("version") != stream.VERSION or document["pdf"]["sha256"] != hashlib.sha256(pdf.read_bytes()).hexdigest():
            why = "a stream of an older version or of another PDF"
        else:
            try:
                cal = _calibration(root, book)
            except (CoherenceError, ValidationError):
                why = "a profile that does not fit the extraction"
        if cal is None:
            without.setdefault(why, []).append(book)
            continue

        def page_of(n: int, held: Path = held) -> dict | None:
            path = held / f"page-{n:04d}.json"
            return store.read_json(path) if path.is_file() else None  # type: ignore[return-value]

        source, out = audit._Pdf(pdf), paths.witness_path(root, book)

        def image_of(n: int, scale: float, source=source, sizes=cal.book.page_sizes):
            return None if n > source.page_count or source.unusable(n, sizes[n]) else source.image(n, scale)

        try:
            before = store.read_json(out) if out.is_file() else None
            now = witness.record(cal, document["pdf"]["sha256"], [])  # type: ignore[index]
            if witness.same_source(before, now):
                now = before  # type: ignore[assignment]
            else:
                read = ocr.load(paths.ocr_dir(root, book))
                now["tables"] = witness.read_book(cal, store.read_json(saved), document, page_of, image_of, detector, lines=read.lines if read else None)  # type: ignore[arg-type]
                store.write_json(out, now)
            if reader is not None:
                witness.ask_reader(
                    cal, now["tables"], image_of, reader, most=args.most, keep=lambda out=out, now=now: store.write_json(out, now),
                    say=lambda k, n, book=book: _say(f"  {book}: {k} of {n} read") if k % 10 == 0 else None,
                )
        finally:
            source.close()
        made[book] = now
        _say(f"{book:<12} {len(now['tables'])} table(s)")
    for why, books in without.items():
        _say(f"not looked at, {why}: {' '.join(books)}")
    if not made:
        return EXIT_REFUSED
    _say(witness.render(made))
    with open(root / "witness.csv", "w", encoding="utf-8-sig", newline="") as fh:
        sheet = csv.writer(fh, lineterminator="\n")
        sheet.writerow(witness.COLUMNS)
        sheet.writerows(row for book, one in made.items() for row in witness.rows(book, one))
    _say(f"written: {root / 'witness.csv'} (counts only), and witness.json in each book's folder")
    return EXIT_OK


def cmd_abbreviations(args: argparse.Namespace, root: Path) -> int:
    """Read what each book says its short forms stand for, and set every
    stored book's record side by side."""
    import csv

    from . import abbreviations

    stored = paths.stored_books(root)
    if args.book and args.book not in stored:
        _say(f"REFUSED: {args.book} has no extraction and profile")
        return EXIT_REFUSED
    for book in [args.book] if args.book else stored:
        cal = _calibration(root, book)
        store.write_json(paths.abbreviations_path(root, book), abbreviations.record(cal, abbreviations.read(cal)))
    records, stale = [], []
    for book in stored:
        path = paths.abbreviations_path(root, book)
        if path.exists():
            rec = store.read_json(path)
            fits = rec.get("version") == abbreviations.VERSION and rec["extraction"] == store.load_profile(root, book).extraction
            (records if fits else stale).append(rec if fits else book)
    library = abbreviations.merge(records)
    store.write_json(root / "abbreviations.json", library)
    with open(root / "abbreviations.csv", "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(abbreviations.rows(library))
    _say(abbreviations.render(library, args.limit))
    if stale:
        _say(f"left out    {len(stale)} record(s) left out, made from another extraction: {' '.join(stale)}")
    _say(f"written: {root / 'abbreviations.json'}, {root / 'abbreviations.csv'}")
    return EXIT_OK


def cmd_serve(args: argparse.Namespace, root: Path) -> int:
    """Watch a folder and move every PDF in it through the pipeline (D112)."""
    from . import panel, service

    try:
        settings = service.read_settings(Path(args.settings) if args.settings else None)
        with service.only_one(root):
            worker = service.Service(root, Path(args.inbox), settings)
            worker.retry = args.retry
            if settings.panel_port and not args.once:
                try:
                    panel.start(worker, settings.panel_port)
                    _say(f"web page: port {settings.panel_port}")
                except OSError as error:  # the books do not need it
                    _say(f"no web page: port {settings.panel_port}: {error.strerror}")
            while True:
                books = worker.once()
                if args.once:
                    _say(f"{len(books)} book(s): " + (", ".join(f"{b.alias or b.pdf.name} {b.state}" for b in books) or "none"))
                    _say(f"status: {root / 'index.html'}")
                    return EXIT_GATE if any(b.needs_you for b in books) else EXIT_OK
                worker.control.wake.wait(args.every)
                worker.control.wake.clear()
    except service.ServiceError as error:
        _say(f"REFUSED: {error}")
        return EXIT_REFUSED


def _pictures(args: argparse.Namespace, root: Path, cal: Calibration, ids: list[tuple[str, ...]], home: Path):
    """(each picture entry's image, '') or (None, why the PDF given cannot
    be used). With `--pdf`, or `--pdf-dir` holding one copy of the file of the
    name Docling recorded, the pictures are cropped from it; otherwise the
    crops an earlier run stored for this extraction are linked, each found
    by its digest, and any other picture has none and says why."""
    from . import pictures

    none = "no image: no PDF was given and no crop is stored for this extraction"
    pdf, why = _source_pdf(args, root, cal.book.book)
    if pdf is None and why:
        none = f"no image: {why}"
        _say(f"pictures    {why}; the crops stored for this extraction are linked")
    if pdf is None:
        return pictures.stored(home, cal.book.extraction_id, ids, none), ""
    held = paths.stream_dir(root, cal.book.book)
    shots, why = pictures.crop_all(cal, pdf, ids, home, layers=stream.layers(held, cal.book), whole=stream.whole(held, cal.book))
    if why and not args.pdf:
        # A file found by name that is not the book's: say so, and link what is stored.
        _say(f"pictures    {why}; the crops stored for this extraction are linked")
        return pictures.stored(home, cal.book.extraction_id, ids, f"no image: {why}"), ""
    if why:
        return None, why
    return shots, ""


def _tag_store(root: Path, cal: Calibration, unread: dict[str, str]):
    """Read every stored classification of the book into the tag store,
    write it beside the book, and say what it holds: (what was gathered, its
    items, the digest of its tags)."""
    from . import tagstore

    found = tagstore.gather(root, cal)
    items = tagstore.items(found)
    projected = tagstore.project(cal, found, unread)
    home = paths.tagstore_dir(root, cal.book.book)
    digest = tagstore.write(found, home, cal)
    store.write_json(home / "manifest.json", tagstore.manifest(found, items, projected, digest))
    _say(tagstore.render(found, items, projected))
    return found, items, digest


def cmd_tags(args: argparse.Namespace, root: Path) -> int:
    """Read every stored classification of the book into the tag store and
    write it beside the book: each tag with its run and the check it passed,
    what each run was shown, and the projection of section tags onto today's
    sections. Asks no model; the console gets counts."""
    cal = _calibration(root, args.book)
    unread, note = _outline_unread(root, args.book, cal, args.outline_run)
    if unread is None and (args.outline_run is not None or note.endswith("name one with --outline-run")):
        _say(f"REFUSED: {note}; nothing was written")
        return EXIT_REFUSED
    from . import tagstore

    found, items, _ = _tag_store(root, cal, unread or {})
    _say(f"tag store written: {paths.tagstore_dir(root, args.book)}")
    return EXIT_GATE if tagstore.unplaced(found, items) else EXIT_OK


def _symbol_inks(root: Path, book: str, cal: Calibration) -> tuple[dict | None, str]:
    """(block id -> the ink of each named symbol in it, a note), or (None, why)
    when the stored inks were read for another extraction: they are placed on
    its blocks, and the build does not mix. With none stored, symbols are
    printed by name alone and the note says so."""
    from .models import SymbolInks

    file = paths.srd_inks_path(root, book)
    if not file.exists():
        return {}, "none stored: a named symbol is printed with no word for its ink (srd-inks reads them from the PDF)"
    stored = store.read_model(file, SymbolInks)
    if stored.book != book or stored.extraction != cal.book.extraction_id:
        return None, "the stored symbol inks were read for another book or another extraction"
    placed = sum(1 for row in stored.blocks.values() for ink in row if ink is not None)
    return dict(stored.blocks), f"{placed} symbol(s) with an ink in {len(stored.blocks)} block(s), {sum(stored.unplaced.values())} with none"


def cmd_srd_inks(args: argparse.Namespace, root: Path) -> int:
    """Read the ink of each named symbol from the book's PDF, place it on
    the extraction's blocks by position, and store it with the book. The
    console gets counts. No model is asked."""
    from . import audit, symbols

    cal = _calibration(root, args.book)
    if not cal.glyphs:
        _say(f"REFUSED: the profile of {args.book} names no symbol (glyph_names); there is no ink to read")
        return EXIT_REFUSED
    inked, unusable = audit.read_inks(args.pdf, cal.book.page_sizes, cal.glyphs)
    found = symbols.place(cal, inked, unusable, len(cal.book.page_sizes))
    out = paths.srd_inks_path(root, args.book)
    out.parent.mkdir(parents=True, exist_ok=True)
    store.write_model(out, found)
    _say(symbols.render(cal, found))
    _say(f"inks written: {out}")
    return EXIT_OK


def _srd_readings(root: Path, book: str, cal: Calibration) -> tuple[list | None, str]:
    """(the book's stored readings, a note), or (None, why) when one of them
    was made from another extraction: its block ids and sentence numbers are
    then of another text, and the build does not mix."""
    from .models import SrdReading

    found = []
    home = paths.srd_readings_dir(root, book)
    for file in sorted(home.glob("*.json")) if home.is_dir() else ():
        reading = store.read_model(file, SrdReading)
        if reading.book != book or reading.extraction != cal.book.extraction_id:
            return None, f"the reading {file.stem} was made from another book or another extraction"
        found.append(reading)
    asked = {i for r in found for i in r.asked}
    return found, f"{len(found)} stored reading(s), asked about {len(asked)} block(s)"


def _srd_redactions(root: Path, book: str, cal: Calibration) -> tuple[list | None, str]:
    """(the book's stored redactions in the order of their names, a note),
    or (None, why) when one was made from another extraction."""
    from .models import SrdRedaction

    found = []
    home = paths.srd_redactions_dir(root, book)
    for file in sorted(home.glob("*.json")) if home.is_dir() else ():
        redaction = store.read_model(file, SrdRedaction)
        if redaction.book != book or redaction.extraction != cal.book.extraction_id:
            return None, f"the redaction {file.stem} was made from another book or another extraction"
        found.append(redaction)
    return found, f"{len(found)} stored redaction(s), {len({n for r in found for n in r.names})} name(s) listed"


def cmd_srd_redact(args: argparse.Namespace, root: Path) -> int:
    """Read an operator's redaction against the composition `srd` would
    print with the same options, and store what stands: rows and columns of
    tables to leave out, and rewordings. Each is stored with the text it was
    made from. The names and the answers are the book's words and stay under
    the data directory; the console gets counts."""
    from . import srdredact

    cal = _calibration(root, args.book)
    try:
        lines = Path(args.answers).read_text(encoding="utf-8").splitlines()
        names = [n for n in Path(args.names).read_text(encoding="utf-8").splitlines() if n.strip() and not n.lstrip().startswith("#")]
    except OSError as exc:
        _say(f"REFUSED: the answers or the names could not be read ({type(exc).__name__})")
        return EXIT_REFUSED
    composed = _srd_composed(args, root, cal)
    if isinstance(composed, int):
        return composed
    redaction = srdredact.take(composed[0], cal.book.extraction_id, lines, names, args.source)
    home = paths.srd_redactions_dir(root, args.book)
    home.mkdir(parents=True, exist_ok=True)
    store.write_model(home / f"{args.name}.json", redaction)
    _say(srdredact.render_take(redaction))
    _say(f"redaction stored: {home / (args.name + '.json')}")
    return EXIT_GATE if redaction.dropped else EXIT_OK


def cmd_srd_ask(args: argparse.Namespace, root: Path) -> int:
    """Write what a reader is shown: blocks as the SRD would print them, with
    their sentences numbered. The text is the book's and stays under the data
    directory; the console gets counts."""
    from . import srdcut

    cal = _calibration(root, args.book)
    pages = _parse_pages(args.pages)
    if sum((pages is not None, args.after_labels is not None, args.labels_inside, args.around_templates is not None, args.bare_headings is not None)) != 1:
        _say(
            "name one thing to show: --pages, --after-labels N for each labelled example and the N blocks after it, "
            "--labels-inside, --around-templates N for each left-out table of templates and the N blocks on each side of it, "
            "or --bare-headings N for each heading printed with nothing under it and the N blocks on each side of it"
        )
        return EXIT_REFUSED
    if args.bare_headings is not None:
        from . import srd

        readings, why = _srd_readings(root, args.book, cal)
        if readings is None:
            _say(f"REFUSED: {why}; nothing was written")
            return EXIT_REFUSED
        unread, note = _outline_unread(root, args.book, cal, None)
        _say("unread      " + (f"by outline run {note}" if unread is not None else f"nothing left unread: {note}"))
        comp = srd.compose(cal, unread, srdcut.cut(cal, readings).cut)
        bare = srdcut.bare_headings(cal, comp)
        _say(f"bare        {len(bare)} heading(s) printed with nothing printed before the next heading and a left-out block between")
        text, asked = srdcut.ask(cal, blocks=srdcut.beside(cal, bare, args.bare_headings), left_out=comp.left_out)
    elif pages is not None:
        text, asked = srdcut.ask(cal, pages=pages)
    elif args.around_templates is not None:
        text, asked = srdcut.ask(cal, blocks=srdcut.around_templates(cal, args.around_templates))
    elif args.labels_inside:
        text, asked = srdcut.ask(cal, blocks=srdcut.labels_inside(cal))
    else:
        text, asked = srdcut.ask(cal, blocks=srdcut.after_labels(cal, args.after_labels))
    home = paths.srd_asks_dir(root, args.book)
    home.mkdir(parents=True, exist_ok=True)
    (home / f"{args.name}.txt").write_text(text, encoding="utf-8", newline="\n")
    store.write_model(home / f"{args.name}.json", asked)
    _say(f"ask         {len(asked.blocks)} block(s) on {len(asked.pages)} page(s), {sum(asked.blocks.values())} sentence(s), {len(text)} character(s)")
    _say(f"held back   {asked.held_back} block(s) that hold a purchaser's line or a repeating line no one ruled on: never shown")
    _say(f"ask written: {home / (args.name + '.txt')}")
    return EXIT_OK


def cmd_srd_take(args: argparse.Namespace, root: Path) -> int:
    """Read a reader's answers against the ask they answer and store what
    stands. An answer that names a block the ask did not show, a class not
    offered, or a sentence the block does not have is dropped and counted."""
    from . import srdcut
    from .models import SrdAsk, SrdReading

    cal = _calibration(root, args.book)
    ask_file = paths.srd_asks_dir(root, args.book) / f"{args.name}.json"
    if not ask_file.exists():
        _say(f"REFUSED: no ask named {args.name} is stored for {args.book}; answers are read against an ask")
        return EXIT_REFUSED
    asked = store.read_model(ask_file, SrdAsk)
    if asked.book != args.book or asked.extraction != cal.book.extraction_id:
        _say("REFUSED: the ask was made from another book or another extraction")
        return EXIT_REFUSED
    try:
        lines = Path(args.answers).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        _say(f"REFUSED: the answers could not be read ({type(exc).__name__})")
        return EXIT_REFUSED
    reading = srdcut.take(asked, lines, args.source)
    home = paths.srd_readings_dir(root, args.book, second=args.second)
    home.mkdir(parents=True, exist_ok=True)
    store.write_model(home / f"{args.name}.json", reading)
    _say(srdcut.render_take(reading))
    other = paths.srd_readings_dir(root, args.book, second=not args.second) / f"{args.name}.json"
    if other.exists():
        first, second = (store.read_model(other, SrdReading), reading) if args.second else (reading, store.read_model(other, SrdReading))
        a = srdcut.agreement(first, second)
        _say(
            f"two readers {a.blocks} block(s) and {a.sentences} sentence(s) shown to both: {a.both} sentence(s) taken out by both "
            f"({a.same_class} called the same), {a.only_first} by the first only, {a.only_second} by the second only"
        )
    _say(f"reading written: {home / (args.name + '.json')}")
    return EXIT_OK


def cmd_marks(args: argparse.Namespace, root: Path) -> int:
    from . import gates, marking, modelparts
    from .models import Judgements, MarkSample

    out = paths.marking_dir(root, args.book)
    sample_file = out / marking.SAMPLE_FILE
    if args.score:
        if not sample_file.exists():
            _say(f"no marking sample is drawn for {args.book}; nothing to read answers against")
            return EXIT_REFUSED
        sample = store.read_model(sample_file, MarkSample)
        try:
            answers = store.read_model(Path(args.score), Judgements)
        except (OSError, json.JSONDecodeError) as exc:
            # The kind of failure only: a parser's message quotes the file.
            _say(f"REFUSED: the answers file could not be read ({type(exc).__name__})")
            return EXIT_REFUSED
        _say(marking.render_score(sample, marking.score(sample, answers)))
        return EXIT_OK

    if args.check_of or args.agree or args.agree_digits:
        # A check never draws or writes the sample: it returns here, before either.
        return _marks_check(args, root, out, sample_file)

    cal = _calibration(root, args.book)
    if sample_file.exists() and not args.force:
        # Answers name the sample by its digest: a second draw strands every answer given to the first.
        sample = store.read_model(sample_file, MarkSample)
        _say(f"a marking sample is already drawn for {args.book} ({sample.digest}); its page is written again, unchanged")
        _say("pass --force to draw another, which strands every answer given to this one")
    else:
        runs, left_out = ([], []) if args.no_model_parts else _parts_runs(root, args.book, cal)
        for note in left_out:
            _say(note)
        skip = _parse_pages(args.skip_pages) or ()
        sample = marking.draw(
            cal,
            marking.read(cal, runs, skip_pages=skip),
            seed=args.seed,
            sizes={"added": args.added, "registered": args.registered, "printed": args.printed},
            runs=[run.model for run in runs],
            prompt_version=modelparts.PROMPT_VERSION if runs else "",
            skipped_pages=skip,
        )
    page = marking.write(cal, sample, out)  # refuses a drawn block the repeats gate lists
    _say(marking.render_draw(sample))
    _say(f"repeats: {gates.gate_repeats(cal).note}")
    _say(f"marking page written: {page}")
    return EXIT_OK


def _read_answers(path: str):
    """The answers in a file, or None with the kind of failure said: a parser's message quotes the file."""
    from .models import Judgements

    try:
        return store.read_model(Path(path), Judgements)
    except (OSError, ValueError) as exc:
        _say(f"REFUSED: the answers file could not be read ({type(exc).__name__})")
        return None


def _marks_check(args: argparse.Namespace, root: Path, out: Path, sample_file: Path) -> int:
    """Draw a check from a first reader's answers and write its page, or read
    a second reader's answers against the check that was drawn."""
    import hashlib

    from . import marking
    from .models import MarkCheck, MarkSample

    if sum(bool(given) for given in (args.check_of, args.agree, args.agree_digits)) > 1:
        _say("REFUSED: --check-of draws a check; --agree and --agree-digits read answers against one; give one of them")
        return EXIT_REFUSED
    if not sample_file.exists():
        _say(f"no marking sample is drawn for {args.book}; there is nothing to check")
        return EXIT_REFUSED
    sample = store.read_model(sample_file, MarkSample)
    home = out / "check"
    check_file = home / marking.CHECK_FILE
    try:
        if args.agree or args.agree_digits:
            if not check_file.exists():
                _say(f"no check is drawn for {args.book}; draw one with --check-of")
                return EXIT_REFUSED
            check = store.read_model(check_file, MarkCheck)
            second = _read_answers(args.agree) if args.agree else marking.from_digits(check, args.agree_digits)
            if second is None:
                return EXIT_REFUSED
            _say(marking.render_agree(check, marking.agree(sample, check, second)))
            return EXIT_OK
        cal = _calibration(root, args.book)
        if check_file.exists() and not args.force:
            check = store.read_model(check_file, MarkCheck)
            _say(f"a check is already drawn for {args.book} ({check.digest}); its page is written again, unchanged")
            _say("pass --force to draw another, which strands every answer given to this one")
        else:
            first = _read_answers(args.check_of)
            if first is None:
                return EXIT_REFUSED
            told = [f"m{n:03d}" for n in (_parse_pages(args.check_told) or ())]
            sizes = {"term": args.check_term, "extent": args.check_extent, "not": args.check_not}
            sha = hashlib.sha256(Path(args.check_of).read_bytes()).hexdigest()
            check = marking.check_draw(sample, first, first_sha=sha, seed=args.seed, sizes=sizes, told=told)
        page = marking.write_check(cal, sample, check, home)
    except marking.MarkingError as exc:
        _say(f"REFUSED: {exc}")
        return EXIT_REFUSED
    _say(marking.render_check_draw(sample, check))
    _say(f"check page written: {page}")
    return EXIT_OK


def cmd_tables(args: argparse.Namespace, root: Path) -> int:
    from . import tables

    cal = _calibration(root, args.book)
    for shape in tables.table_shapes(cal):
        _say(f"p{shape.page:<4} folio {cal.folio(shape.page):<4} {shape.rows:>3} x {shape.cols:<3} {shape.block_id:<16} {shape.title}")
    return EXIT_OK


def cmd_search(args: argparse.Namespace, root: Path) -> int:
    from . import index

    db = paths.index_dir(root, args.book) / index.SQLITE_FILE
    for hit in index.search(db, args.query, limit=args.limit):
        _say(f"{hit['kind']:<10} folio {','.join(map(str, hit['folios'])):<10} {textnorm.snippet(hit['term'])}  [{hit['entry_id']}]  {hit['snippet']}")
    return EXIT_OK


def _stat_block_tags(root: Path, book: str, cal: Calibration) -> set[str]:
    """The blocks a stored run tagged as a stat block, on this extraction."""
    found: set[str] = set()
    path = paths.tagstore_dir(root, book) / "tags.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tag = json.loads(line)
            if tag.get("family") == "role" and tag.get("value") == "stat_block" and tag.get("extraction") == cal.book.extraction_id:
                found.update(tag.get("blocks", ()))
    return found


def cmd_convert(args: argparse.Namespace, root: Path) -> int:
    """Set another game's version of each mechanic in a book in place of its
    own, and lay the book out as printed, page for page (D156). The other
    game's versions are looked up in the book's own pages (`--catalog-pages`,
    an appendix); each item located in the text is given its equivalent
    (`convert.plan`), what no resolver settles is a case for the owner, and
    `rulings.json` in the book's convert folder holds the owner's answers
    (item id -> catalog block ids). With `--drop` the catalog's pages are
    left out of the written book and the folios run on. The layout is fitted
    to the book (`asprinted.fit`); `--ocr` reads the written pages back with
    OCR and checks what a reader sees: every piece set in is read, and none
    taken out."""
    import dataclasses

    from . import asprinted, booklayout, convert, mechanics, ocrcheck, srd

    catalog_pages = _parse_pages(args.catalog_pages)
    if not catalog_pages:
        _say("REFUSED: --catalog-pages names the pages that hold the other game's versions; nothing was written")
        return EXIT_REFUSED
    cal = _calibration(root, args.book)
    home = paths.convert_dir(root, args.book)
    home.mkdir(parents=True, exist_ok=True)
    rulings_file = home / "rulings.json"
    ruled = {k: tuple(v) for k, v in json.loads(rulings_file.read_text(encoding="utf-8")).items()} if rulings_file.exists() else {}
    found = mechanics.locate(cal, skip_pages=catalog_pages)
    catalog = convert.catalog(cal, args.to, catalog_pages)
    drop = catalog_pages if args.drop else ()
    plan = convert.plan(cal, found, [catalog], source=args.source, target=args.to, drop_pages=drop, ruled=ruled, tagged=_stat_block_tags(root, args.book, cal), inline=args.inline)
    store.write_json(home / "plan.json", plan.model_dump(mode="json"))
    _say(convert.render(plan, cal))
    drop = plan.drop_pages  # the catalog's pages nothing was left on
    swap = convert.swapped(srd.compose(cal), plan)
    _say(f"swapped     {swap.moved} set in ({swap.again} twice), {swap.cleared} taken out, {swap.cut} cut, {swap.dropped} left out with their pages; unplaced {len(swap.unplaced)}, uncut {len(swap.uncut)}")
    comp = swap.comp
    only = _parse_pages(args.pages)
    if only:
        comp = dataclasses.replace(comp, nodes=tuple(n for n in comp.nodes if n.page in only))
    if not comp.nodes:
        _say("REFUSED: no piece of the book is on the pages asked for; nothing was written")
        return EXIT_REFUSED
    design, why = booklayout.read_design(cal, root)
    pdf, why_pdf = _source_pdf(args, root, args.book)
    if design is None or pdf is None:
        _say(f"REFUSED: a layout as printed needs the book's design and its PDF ({why or why_pdf or 'give --pdf or --pdf-dir'}); nothing was written")
        return EXIT_REFUSED
    pages = sorted({n.page for n in comp.nodes})
    first = pages[0]
    name = f"{args.book}-{args.to}" + (f"-p{pages[0]}-{pages[-1]}" if only else "")
    out = home / f"{name}.pdf"
    changed = set(swap.touched) | set(plan.kept_pages)
    # A catalog page kept for what was left on it is set again from its top: it no longer holds what was set elsewhere.
    start = {}
    for page in plan.kept_pages:
        head = next((n for n in comp.nodes if n.page == page and n.kind != "table"), None)
        if head is not None and any(x.id in plan.taken_ids for x in cal.page_flow(page)):
            start[head.id] = booklayout.Correction(flow=True)
    built, history, fixes = asprinted.fit(
        cal, comp, out, design=design, pdf=pdf, rounds=args.rounds, changed=changed, start=start, flow_from={n.id for n in comp.nodes if n.stands_for}, root=root, title=f"{args.book}: {args.to} in place of {args.source}",
        art="kept", first_folio=cal.folio(first), art_pages=range(first, pages[-1] + 1), drop_pages=drop,
    )
    last = history[-1].summary()
    _say(f"fit         {len(history)} round(s), {len(fixes)} piece(s) corrected; pages exact {last['exact']} of {last['pages']}, lines the same {last['lines_same']} of {last['lines']}; not exact {last['why']}")
    _say(f"gates       clean {built.clean}: placed once {built.placed.placed_once} of {built.placed.nodes}, moved {len(built.moved or ())}, replacements out of place {len(built.unheld_faults)}, spill {dict(built.layout.spill)}, failures {len(built.layout.failures)}")
    report = {"book": args.book, "extraction": cal.book.extraction_id, "plan": plan.counts, "cases": len(plan.cases), "swapped": {"set_in": swap.moved, "taken_out": swap.cleared, "cut": swap.cut, "unplaced": list(swap.unplaced), "uncut": list(swap.uncut)}, "changed_pages": sorted(changed), "clean": built.clean, **built.report}
    if args.ocr:
        written = _written_pages(built, pages, drop)
        expected = _expected_pieces(cal, comp, plan, swap, pages)
        try:
            engine = ocrcheck.ocr.Rapid(cuda=args.device == "cuda")
        except ImportError:
            _say("REFUSED: --ocr needs RapidOCR, which is in the `ocr` extra; the book was written and not read back")
            return EXIT_REFUSED
        read = ocrcheck.check(out, expected, written, engine)
        said = read.summary()
        report["ocr_check"] = said
        _say(f"ocr         {said['engine']} at {said['dpi']} dpi, {said['pages']} page(s): kept read {said['kept_read']} of {said['kept']}, set in read {said['put_read']} of {said['put']}, taken out still seen {said['cleared_seen']} of {said['cleared']}")
        for page, ids in list(said["unread"].items())[:20]:
            _say(f"  unread  p{page}: {', '.join(ids[:8])}")
        for page, ids in list(said["seen"].items())[:20]:
            _say(f"  seen    p{page}: {', '.join(ids[:8])}")
    store.write_json(out.with_suffix(".report.json"), report)
    _say(f"written     {out}")
    ok = built.clean and (not args.ocr or report["ocr_check"]["put_read"] == report["ocr_check"]["put"] and not report["ocr_check"]["cleared_seen"])
    return EXIT_OK if ok else EXIT_GATE


def _written_pages(built, pages: Sequence[int], drop: Sequence[int]) -> dict[int, list[int]]:
    """Book page -> the pages of the written file laid out from it."""
    laid_from = getattr(built.sheet, "laid_from", {}) or {}
    first = pages[0]
    out: dict[int, list[int]] = {}
    for page in pages:
        if page in drop:
            continue
        index = page - first - sum(1 for d in drop if first < d < page) + 1
        out[page] = [w for w, k in sorted(laid_from.items()) if k == index]
    return out


def _expected_pieces(cal: Calibration, comp, plan, swap, pages: Sequence[int]):
    """Every text piece laid out, as the book's own or set in by the plan; and every block the plan took out."""
    from . import ocrcheck

    put = {b for r in plan.replacements for b in r.put_ids}
    cleared = {b for r in plan.replacements if r.resolver != "cut" for b in r.clear_ids} - put
    out = [
        ocrcheck.Expected(n.id, n.page, n.text if n.kind != "table" else " ".join(c for row in n.rows for c in row), "put" if n.block_id in put else "kept")
        for n in comp.nodes
        if n.kind != "picture"
    ]
    for bid in sorted(cleared):
        block = cal.by_id.get(bid)
        if block is not None and block.page in pages and block.text.strip():
            out.append(ocrcheck.Expected(bid, block.page, block.text, "cleared"))
    return out


# -- parser --------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    from .mapwalls import TRACER_ENV
    from .marking import CHECK_SIZES as marking_check_sizes
    from .marking import SIZES as marking_sizes

    p = argparse.ArgumentParser(prog="ttrpg-extract", description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", help=f"where book-derived data lives (or set {paths.ENV_VAR}); never inside the repository")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, func, help_text: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_text)
        sp.set_defaults(func=func)
        sp.add_argument("--book", required=True, help="the short name you choose for the book, in lower case, e.g. rules")
        return sp

    sp = add("extract", cmd_extract, "run Docling once and save the blocks")
    sp.add_argument("pdf")
    sp.add_argument("--pages", help="restrict to a page range, e.g. 90-99 (for piloting)")
    sp.add_argument("--replace", action="store_true", help="re-extract; invalidates stored tags for this book")
    sp.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="where Docling runs its models (default: Docling's choice); recorded beside the extraction",
    )

    sp = add("profile", cmd_profile, "learn the book's calibration from its own blocks")
    sp.add_argument("--relearn", action="store_true", help="learn again, keeping every ruling and an authored folio offset")
    sp.add_argument("--folio-offset", type=int, help="pdf page minus printed folio, where the learner cannot read it; on a stored profile, sets this and learns nothing")
    sp.add_argument(
        "--fields-as-body",
        metavar="PAGES",
        help="pdf pages, e.g. 3,7-9: rule each line the labels gate lists there to be body text, as authored overrides; learns nothing",
    )
    sp.add_argument(
        "--names-open",
        metavar="PAGES",
        help="pdf pages, e.g. 3,7-9: rule each table the names gate lists there to open with a name, as authored overrides; the table stays a table and opens a heading container; learns nothing",
    )
    sp.add_argument(
        "--names-cut",
        metavar="TABLE=WORDS",
        help="e.g. tables/178=2,tables/12=3: rule each named table to open with a name that is the first N words of its first cell, for a name drawn into one cell with a level or a field; learns nothing",
    )

    sp = add("compare", cmd_compare, "compare two extractions of one book kept under two names, such as an old and a new Docling's: how many blocks are unchanged, and which pages differ; changes nothing")
    sp.add_argument("--with", dest="other", required=True, help="the name of the other extraction")

    sp = add("requests", cmd_requests, "build the per-page requests and show the cost exposure")
    sp.add_argument("--pages", help="pdf pages, e.g. 3,7-9")
    sp.add_argument("--canon", help="a canon file of hard pages")
    sp.add_argument("--draw", type=int, default=0, help="add this many randomly drawn pages")
    sp.add_argument("--seed", type=int, default=0, help="seed for --draw")
    sp.add_argument("--all", action="store_true", help="every page of the book")
    sp.add_argument(
        "--cues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mark the openings the layout shows as candidates for the model (default: on)",
    )
    sp.add_argument(
        "--window",
        choices=("fixed", "passage"),
        default="passage",
        help="context around the page: the passage in progress and what follows (default), or a fixed tail of the previous page",
    )

    sp = add("tag", cmd_tag, "send the requests to the model as one batch, or collect a finished batch")
    sp.add_argument("--model", required=True)
    sp.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="how hard the model works; omitted, the model's own default applies",
    )
    sp.add_argument("--max-tokens", type=int, default=None, help="output cap of one request; a response cut at the cap is discarded and still billed")
    sp.add_argument("--yes-spend", action="store_true", help="confirm that book text is sent and tokens are spent")
    sp.add_argument("--collect", action="store_true", help="fetch the results of the submitted batch")
    sp.add_argument("--connection", default="", help="ask the model at this connection of the service's web page, instead of Anthropic's batch API")
    sp.add_argument("--minutes", type=float, default=10.0, help="with --collect, how long a model that answers at once is asked before the command ends; the next call goes on")
    sp.add_argument("--force", action="store_true")

    sp = add("tag-local", cmd_tag_local, "send the requests to OpenAI-compatible servers you run (llama.cpp, Ollama, vLLM)")
    sp.add_argument("--model", required=True, help="the model name every endpoint serves (its /v1/models id)")
    sp.add_argument(
        "--endpoint", action="append", required=True, help="a server's base URL, e.g. http://nas:8080/v1; repeat for more"
    )
    sp.add_argument("--run", help="a name for this run's directory; the default is the model's name")
    sp.add_argument("--pages", help="ask only these pdf pages of the stored requests, e.g. 3,7-9")
    sp.add_argument("--canon", help="ask only the stored requests of a canon file's pages")
    sp.add_argument("--draw", type=int, default=0, help="add this many randomly drawn pages")
    sp.add_argument("--seed", type=int, default=0, help="seed for --draw")
    sp.add_argument("--workers", type=int, default=1, help="requests in flight per endpoint (match the server's parallel slots)")
    sp.add_argument("--max-tokens", type=int, default=8000, help="output cap of one request; a response cut at the cap is an error row")
    sp.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for one response; a page that takes longer is an error row")
    sp.add_argument("--context", type=int, help="the servers' context per slot in tokens; refuses before sending when the largest page may not fit")
    sp.add_argument("--api-key-env", help="an environment variable holding a bearer key, if the servers ask for one")
    sp.add_argument("--yes-send", action="store_true", help="confirm that book text is sent to these endpoints")
    sp.add_argument("--force", action="store_true", help="start the run again when its requests changed")

    sp = add("train-export", cmd_train_export, "write fine-tuning examples from the stored responses that verified whole")
    sp.add_argument("--local-run", help="take the responses of this tag-local run instead of the batch's")
    sp.add_argument("--exclude-canon", help="a canon file whose pages are held out for evaluation")
    sp.add_argument("--exclude-pages", help="more pdf pages to hold out, e.g. 3,7-9")

    for name, func, text in (
        ("parts", cmd_parts, "ask a model to locate rule parts in running text, or collect a finished batch"),
        ("ties", cmd_ties, "ask a model to locate each amount with what it is of and what it holds under, or collect a finished batch"),
        ("sort", cmd_sort, "ask a model what each passage is and who may read it (anyone, the judge, or a spoiler), or collect a finished batch"),
        ("fixes", cmd_fixes, "the LLM corrections: ask a model shown each page with a finding (its blocks, OCR lines and picture) to propose repairs, or collect a finished batch; nothing is written to a profile"),
        ("depicts", cmd_depicts, "ask a model shown each picture's crop and caption what it depicts (a creature, a map, a character...) with short subject words, or collect a finished batch"),
        ("compact", cmd_compact, "ask a model to say each section's sentences again as terse lines, each citing the sentences it says (D148), or collect a finished batch"),
        ("reread", cmd_reread, "ask a second reader what the stored terse lines lose, change or add (D148), or collect a finished batch"),
        (
            "audience",
            cmd_audience,
            "a trial: ask a model whom the rules under each heading are for and which printed words name them, or collect a finished batch",
        ),
    ):
        sp = add(name, func, text)
        sp.add_argument("--model", required=True)
        sp.add_argument("--pages", help="pdf pages, e.g. 3,7-9; for audience, the sections whose heading is on them")
        sp.add_argument("--all", action="store_true", help="every page of the book")
        sp.add_argument("--blocks", help="only these block ids, comma-separated (for a pilot on chosen blocks); for audience, the ids of headings")
        sp.add_argument("--blocks-file", help="a file of block ids, one a line (for a sample of blocks)")
        sp.add_argument("--read-all", action="store_true", help="read every block, also those the book's outline leaves unread")
        sp.add_argument("--outline-run", help="the collected outline run to go by, when the book holds more than one")
        sp.add_argument("--run", help="a name for this run's directory; the default is the model's name")
        sp.add_argument(
            "--max-tokens",
            type=int,
            default=None,
            help="output cap of one request; a response cut at the cap is discarded and still billed",
        )
        sp.add_argument(
            "--effort",
            choices=("low", "medium", "high", "xhigh", "max"),
            help="how hard the model works; omitted, the model's own default applies",
        )
        sp.add_argument("--yes-spend", action="store_true", help="confirm that book text is sent and tokens are spent")
        sp.add_argument("--collect", action="store_true", help="fetch the results of the submitted batch")
        sp.add_argument("--connection", default="", help="ask the model at this connection of the service's web page, instead of Anthropic's batch API")
        sp.add_argument("--minutes", type=float, default=10.0, help="with --collect, how long a model that answers at once is asked before the command ends; the next call goes on")
        sp.add_argument("--force", action="store_true")
        if name == "audience":
            sp.add_argument(
                "--list",
                default="trialled",
                help="the list of audiences the run is made with (trialled, holder, holder-some, holder-all); each is proposed, "
                "none is ruled, and each keeps its runs apart; give the same one to --collect",
            )

    from .sorting import CUSTOM, VERSIONS

    sp = add("export", cmd_export, "build one version of one or several books: " + "; ".join(VERSIONS.values()))
    sp.add_argument("--with", dest="more", nargs="+", help="further books, put after the first in this order")
    sp.add_argument("--kind", default=CUSTOM, choices=(*VERSIONS, CUSTOM), help="a preset; with --settings, the settings decide")
    sp.add_argument("--settings", help='the settings, as JSON: {"kinds": [...], "readers": [...], "unread": false, "example_labels": false, "labels": false, "headings": "printed"} (sorting.Recipe)')
    sp.add_argument("--name", help="the file's name, without an ending; by default the books' names and the kind")
    sp.add_argument("--layout", type=_layout_arg, default="plain", help=LAYOUT_HELP)
    sp.add_argument("--pdfs", help=PDFS_HELP)

    sp = add("preview", cmd_preview, "the first pages of one book's build, cut and laid out as export would, drawn as pictures beside the book's own pages")
    sp.add_argument("--kind", default=CUSTOM, choices=(*VERSIONS, CUSTOM), help="a preset; with --settings, the settings decide")
    sp.add_argument("--settings", help="the settings, as JSON (see export)")
    sp.add_argument("--layout", type=_layout_arg, default="plain", help=LAYOUT_HELP)
    sp.add_argument("--pdfs", help=PDFS_HELP)
    sp.add_argument("--pages", type=int, default=3, choices=range(1, 9), metavar="1-8", help="pages to draw (3)")
    sp.add_argument("--name", default="preview", help="the folder under the book's srd/preview the pictures are written in")

    sp = add("snips", cmd_snips, "a table locating each rule passage, value and keyword of one book or several, a line each, from their tag stores; no model")
    sp.add_argument("--with", dest="more", nargs="+", help="further books, put after the first in this order")
    sp.add_argument("--name", help="the files' name, without an ending; by default the books' names and 'snips'")

    sp = add("wiki", cmd_wiki, "a TiddlyWiki of one book or several, each section and index term a tiddler, cross-linked; from the source documents, no model")
    sp.add_argument("--with", dest="more", nargs="+", help="further books, put after the first in this order")
    sp.add_argument("--name", help="the file's name, without an ending; by default the books' names and 'wiki'")
    sp.add_argument("--empty", help="TiddlyWiki's own empty file, to write one HTML file to open in a browser; by default vendor/tiddlywiki-empty.html in the program's folder")

    sp = add("audience-compare", cmd_audience_compare, "count where two collected audience runs of a book agree on the headings both were shown; sends nothing")
    sp.add_argument("--run", required=True, help="the first run's name: its --run, or its model's name")
    sp.add_argument("--against", required=True, help="the second run's name")
    sp.add_argument("--list", default="trialled", help="the list of audiences the first run was made with")
    sp.add_argument("--against-list", help="the list the second run was made with; the first run's when omitted")

    sp = add("srd", cmd_srd, "lay the book's text out fresh as a PDF under its data directory, everything kept, and check what was written")
    sp.add_argument("--leave-unread", action="store_true", help="leave out the parts a collected outline names as names, licence, index, or contents, and the pages kept from that outline; written beside the whole one")
    sp.add_argument("--outline-run", help="which collected outline run --leave-unread goes by, when there are several")
    sp.add_argument("--mechanics", action="store_true", help="also leave out examples a label names, tables of templates, and what the book's stored readings name; the written file is searched for them")
    sp.add_argument("--pages", help="lay out only these pdf pages of the book, e.g. 9-60")
    sp.add_argument("--markdown", action="store_true", help="write one Markdown file and no PDF: needs no layout and no PDF library, and the written file is read back block by block")
    sp.add_argument("--redact", action="store_true", help="with --markdown: apply the book's stored redactions, and print each rewording with a footnote of its original with REDACTED over each listed name")
    sp.add_argument("--columns", type=int, choices=(1, 2, 3), help="columns to an upright page of the PDF; a table too wide for a column is laid across the page, and the file is named for it; by default 1, or the book's in its design")
    sp.add_argument("--layout", type=_layout_arg, default="plain", help=LAYOUT_HELP)
    sp.add_argument("--pdf-dir", help=f"with --layout book: a folder holding the book's PDF under the name Docling recorded (or set {paths.PDF_DIR_ENV})")

    sp = add("source", cmd_source, "write the book's source document: its flow as one Markdown file with a metadata line before each entry, a manifest of what is not printed, and a read-back")
    sp.add_argument("--outline-run", help="which collected outline run says what is left unread, when there are several")
    sp.add_argument("--pdf", help="the book's source PDF, the one the extraction was made from: each picture is cropped from it")
    sp.add_argument("--pdf-dir", help="a folder holding the book's source PDF under the file name Docling recorded, found when one file has it or every file that has it holds the same bytes")

    sp = add("walls", cmd_walls, "make a map on a square grid into walls and doors for a virtual tabletop: a recipe, a Universal VTT file and an overlay to check; no model")
    sp.add_argument("--picture", required=True, help="the map's picture block, e.g. 12 for #/pictures/12")
    sp.add_argument("--box", type=_box_arg, help="the part of its page that is the map, x0,top,x1,bottom in page points, to leave out a legend or a title; by default the picture's box")
    sp.add_argument("--feet", type=float, help="the feet one square stands for, kept in the recipe")
    sp.add_argument("--square", type=int, default=100, choices=range(50, 301), metavar="50-300", help="pixels to a square of the picture written (100)")
    sp.add_argument("--pick", metavar="MODE[@THRESHOLD]", help="write the walls of this one of the stored recipe's offers, e.g. stroke, or of a threshold you state, stroke@120")
    sp.add_argument("--retrace", action="store_true", help="go by the stored recipe, its grid, settings and corrections, and find only what it lacks")
    sp.add_argument("--replace", action="store_true", help="find a new recipe in place of the stored one")
    sp.add_argument("--tracer", help=f"a checkout of foundryvtt-acks-extras, whose wall tracer is run (or set {TRACER_ENV}); needs Node")
    sp.add_argument("--pdf", help="the book's source PDF")
    sp.add_argument("--pdf-dir", help=f"a folder holding the book's PDF under the name Docling recorded (or set {paths.PDF_DIR_ENV})")

    sp = sub.add_parser("walls-check", help="score `walls` against the finished map recipes of a foundryvtt-acks-extras checkout; prints figures only")
    sp.set_defaults(func=cmd_walls_check)
    sp.add_argument("--module", required=True, help="the checkout")
    sp.add_argument("--pdfs", required=True, help='each book\'s PDF by the register\'s name for it, as JSON: {"ax1": "path"}')
    sp.add_argument("--only", help="only these scene ids, comma-separated")

    sp = add("tags", cmd_tags, "read every stored classification of the book into its tag store, each tag with its run and its check, and count what was refused")
    sp.add_argument("--outline-run", help="which collected outline run says what is unread today, for the projection, when there are several")

    sp = add("srd-redact", cmd_srd_redact, "read a redaction against the composition srd prints with the same options, and store what stands")
    sp.add_argument("--name", required=True, help="the name the redaction is stored under; redactions apply in the order of their names")
    sp.add_argument("--answers", required=True, help='a file of answers, one JSON object a line: {"id", "original", "reworded"} for a line, {"id", "row", "column", "reworded"} for a cell, {"id", "row"} or {"id", "column"} to leave one out')
    sp.add_argument("--names", required=True, help="a file of the names looked for, one a line; a trailing * takes any ending, a leading = keeps the name in its own case, # opens a comment")
    sp.add_argument("--source", required=True, help="who ruled, e.g. the operator, or a session agent and its model")
    sp.add_argument("--leave-unread", action="store_true", help="as for srd")
    sp.add_argument("--outline-run", help="as for srd")
    sp.add_argument("--mechanics", action="store_true", help="as for srd")
    sp.add_argument("--pages", help="as for srd")

    sp = add("srd-ask", cmd_srd_ask, "write what a reader is shown to say what an SRD leaves out: blocks with their sentences numbered")
    sp.add_argument("--name", required=True, help="a name for this ask; the answers are taken under the same name")
    sp.add_argument("--pages", help="show every block of these pdf pages, e.g. 9-60")
    sp.add_argument("--after-labels", type=int, help="show each block that opens with an example label and this many blocks after it")
    sp.add_argument("--labels-inside", action="store_true", help="show each block that holds an example label after its start")
    sp.add_argument(
        "--around-templates",
        type=int,
        help="show each table of templates a header row leaves out, this many blocks on each side of it, and each block that names templates",
    )
    sp.add_argument(
        "--bare-headings",
        type=int,
        help="show each heading the mechanics SRD prints with nothing printed before the next heading and a left-out block between, this many blocks on each side of it",
    )

    sp = add("srd-inks", cmd_srd_inks, "read the ink of each symbol the profile names from the book's PDF and store it for the SRD")
    sp.add_argument("--pdf", required=True, help="the book's source PDF, the one the extraction was made from")

    sp = add("srd-take", cmd_srd_take, "read a reader's answers against their ask and store what stands")
    sp.add_argument("--name", required=True, help="the ask the answers are to")
    sp.add_argument("--answers", required=True, help='a file of answers, one JSON object a line: {"id": block id, "class": example|lore|note|content, "sentences": [numbers]}')
    sp.add_argument("--source", required=True, help="who read, e.g. 'reader agent, sonnet'")
    sp.add_argument("--second", action="store_true", help="a second reader's answers: stored apart, compared with the first's, never used for a cut")

    sp = add("outline", cmd_outline, "size the request of a book's headings, ask a model where its parts begin, or collect a finished batch")
    sp.add_argument("--model", help="the model to ask; without it the request is sized and nothing is sent")
    sp.add_argument("--contents-pages", help="pdf pages of the book's own contents page, e.g. 5-7; their text goes beside the headings")
    sp.add_argument("--skip-pages", help="pdf pages whose headings stay out of the request, e.g. 1-6")
    sp.add_argument("--run", help="a name for this run's directory; the default is the model's name")
    sp.add_argument("--max-tokens", type=int, default=8000, help="output cap of the request")
    sp.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="how hard the model works; omitted, the model's own default applies",
    )
    sp.add_argument("--yes-spend", action="store_true", help="confirm that the headings are sent and tokens are spent")
    sp.add_argument("--collect", action="store_true", help="fetch the results of the submitted batch")
    sp.add_argument("--connection", default="", help="ask the model at this connection of the service's web page, instead of Anthropic's batch API")
    sp.add_argument("--minutes", type=float, default=10.0, help="with --collect, how long a model that answers at once is asked before the command ends; the next call goes on")
    sp.add_argument("--force", action="store_true")

    sp = add("build", cmd_build, "verify, stitch, gate, and write the index from stored responses")
    sp.add_argument("--prompt-version", help="build from an earlier prompt version's stored responses")
    sp.add_argument("--local-run", help="build from this tag-local run's responses instead of the batch's")
    sp.add_argument("--allow-shrink", action="store_true", help="permit an index with fewer entries than the last one")
    sp.add_argument("--accept-ledger", action="store_true", help="record the current findings as the known set")
    sp.add_argument("--no-index", action="store_true", help="report only; write no index")
    sp.add_argument("--findings", type=int, default=0, help="list up to this many findings per gate")

    add("tables", cmd_tables, "list every table's shape for a spot-check against the printed page")

    sp = add("audit", cmd_audit, "draw every block on its page, coloured by what the build did with it")
    sp.add_argument("--pdf", help="the source PDF; with it, text and images that no block covers are marked as gaps")
    sp.add_argument("--pages", help="pdf pages, e.g. 3,7-9; the default is every extracted page")
    sp.add_argument("--prompt-version", help="audit an earlier prompt version's stored responses")
    sp.add_argument("--scale", type=float, default=2.0, help="page image pixels per point")
    sp.add_argument("--no-model-parts", action="store_true", help="draw only what is read locally, leaving stored rule-parts runs out")

    sp = add("marks", cmd_marks, "draw a sample of term marks for a person to judge, or read their answers back")
    sp.add_argument("--score", help="a file of answers exported from the marking page; report what they say of the sample")
    sp.add_argument("--seed", type=int, default=0, help="seed of the draw")
    sp.add_argument("--added", type=int, default=marking_sizes["added"], help="marks to draw of those a model run's terms add")
    sp.add_argument(
        "--registered", type=int, default=marking_sizes["registered"], help="marks to draw of keywords the book registered by counting"
    )
    sp.add_argument("--printed", type=int, default=marking_sizes["printed"], help="marks to draw of those read from the print alone")
    sp.add_argument("--skip-pages", help="pdf pages whose marks are left out of the draw and counted, e.g. a page of backers' names")
    sp.add_argument("--no-model-parts", action="store_true", help="read with the book's own vocabulary only")
    sp.add_argument("--force", action="store_true", help="draw again over an existing sample (with --check-of: over an existing check only)")
    sp.add_argument("--check-of", help="a first reader's answers to the marking page; draw a check of them and write its page for a second reader")
    sp.add_argument("--check-told", help="item numbers whose answer the second reader was told, e.g. 6-12,34; their keywords are never drawn")
    sp.add_argument("--check-term", type=int, default=marking_check_sizes["term"], help="keywords to draw per cell of the first reader's term answers")
    sp.add_argument("--check-extent", type=int, default=marking_check_sizes["extent"], help="the same, of the wrong-extent answers")
    sp.add_argument("--check-not", type=int, default=marking_check_sizes["not"], help="the same, of the not-a-term answers")
    sp.add_argument("--agree", help="a second reader's answers exported from the check page; report how they compare with the first reader's")
    sp.add_argument("--agree-digits", help="the same answers as one digit per card in the order shown: 1 term, 2 wrong extent, 3 not a term, 4 unsure, 0 none")

    sp = add("stream", cmd_stream, "store what the PDF itself holds: text with font, size and colour, pictures as they are, links, bookmarks, metadata; and the book's style")
    sp.add_argument("--pdf", help="the book's PDF")
    sp.add_argument("--pdf-dir", help=f"a folder holding it under the name Docling recorded (or set {paths.PDF_DIR_ENV})")

    sp = add("ocr", cmd_ocr, "read the book's pages by OCR, a second reading beside the extraction; pages read before are kept")
    sp.add_argument("--pdf", help="the book's PDF")
    sp.add_argument("--pdf-dir", help=f"a folder holding it under the name Docling recorded (or set {paths.PDF_DIR_ENV})")
    sp.add_argument("--pages", help="pdf pages, e.g. 3,7-9; default: every page of the extraction")
    sp.add_argument("--dpi", type=int, default=200, help="pixels per inch of the page image read")
    sp.add_argument("--threads", type=int, help="processor threads the engine uses; default: its own choice")
    sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cuda needs onnxruntime-gpu in place of onnxruntime")
    sp.add_argument("--model", choices=("small", "medium"), default="small", help="medium: a larger model, about three times as slow, fetched once and kept apart from the reading other steps use; the two are then counted side by side")
    sp.add_argument("--replace", action="store_true", help="read again over a reading made with another PDF, engine or dpi")

    sp = add("readings", cmd_readings, "compare the extraction with the OCR reading and list where they disagree; corrects nothing")
    sp.add_argument("--limit", type=int, default=40, help="findings to print; all are stored")

    sp = add("convert", cmd_convert, "set another game's version of each mechanic in place of the book's own, and lay the book out as printed, page for page")
    sp.add_argument("--from", dest="source", default="shadowdark", help="the game the book's mechanics are written for (games.toml)")
    sp.add_argument("--to", default="acks", help="the game to set in their place (games.toml)")
    sp.add_argument("--catalog-pages", required=True, help="the book's pages that hold the other game's versions, e.g. 242-272")
    sp.add_argument("--drop", action="store_true", help="leave the catalog's pages out of the written book; the folios run on")
    sp.add_argument("--pages", help="lay out only these pages of the book, e.g. 120-160")
    sp.add_argument("--pdf", help="the book's PDF (else --pdf-dir or " + paths.PDF_DIR_ENV + ")")
    sp.add_argument("--pdf-dir", help="a folder of the books' PDFs")
    sp.add_argument("--rounds", type=int, default=3, help="layouts at most while the fit still moves a piece")
    sp.add_argument("--inline", choices=("stats", "matching", "all"), default="stats", help="what of a catalog entry is set in the text: its stat lines cut to a monster's block (the short build), each block that stands for a stat the text printed, or the whole entry; the rest stays in the catalog")
    sp.add_argument("--ocr", action="store_true", help="read the written pages back with OCR and check what a reader sees")
    sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="for --ocr")

    sp = sub.add_parser("abbreviations", help="list what each book says its short forms stand for, and which it never says, beside the other books'")
    sp.set_defaults(func=cmd_abbreviations)
    sp.add_argument("--book", help="read this book again and take the others as stored; without it, read every book")
    sp.add_argument("--limit", type=int, default=20, help="short forms with more than one sense to print; all are stored")

    sp = sub.add_parser("cells", help="compare every table's cells with the text its page holds, over the whole library: printed rows merged, phrases cut between columns, columns joined, words left out; changes nothing but with --splits --apply (3: a table has a defect)")
    sp.set_defaults(func=cmd_cells)
    sp.add_argument("--book", help="check this book alone; without it, every stored book, with the list in cells.csv")
    sp.add_argument("--splits", action="store_true", help="also write each book's merged rows, before and after they are split, to row-splits.md in its folder")
    sp.add_argument("--apply", action="store_true", help="with --splits: rule the splits in each book's profile; the source document and the SRD then print the rows apart when they are next made")
    sp.add_argument("--limit", type=int, default=30, help="tables to print, those with the most defects first; all are stored")

    sp = sub.add_parser("witness", help="read each table's place on the page again with a cell detector, and with --read the doubtful ones with a small vision model, both on this machine; stores what they say as evidence and changes nothing")
    sp.set_defaults(func=cmd_witness)
    sp.add_argument("--book", nargs="+", help="these books alone; without it, every stored book")
    sp.add_argument("--pdf-dir", help=f"a folder holding the books' PDFs under the names Docling recorded (or set {paths.PDF_DIR_ENV})")
    sp.add_argument("--read", action="store_true", help="also ask the vision model about the tables that have a defect or that the detector sees otherwise")
    sp.add_argument("--most", type=int, default=25, help="with --read: tables to ask it about in a book at most, spread over the book")
    sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="where the vision model runs; the detector runs on the processor")
    sp.add_argument("--threads", type=int, help="processor threads; default: every core this machine gives")

    sp = sub.add_parser("navigation", help="match the book's contents, bookmarks and index to its headings and blocks, from the PDF's own links; no model")
    sp.set_defaults(func=cmd_navigation)
    sp.add_argument("--book", required=True)
    sp.add_argument("--outline-run", help="the collected outline run that says which pages are the contents and the index, when there are several")

    sp = sub.add_parser("serve", help="watch a folder and move every PDF in it through the pipeline, sending model batches only within the limit the settings give")
    sp.set_defaults(func=cmd_serve)
    sp.add_argument("--inbox", required=True, help="the folder to watch; PDFs in folders under it count")
    sp.add_argument("--settings", help="a TOML file: models, the spending limit, prices, device; without it nothing is sent to a model")
    sp.add_argument("--once", action="store_true", help="make one pass and stop (3: a book waits for a person)")
    sp.add_argument("--every", type=float, default=60.0, help="seconds between passes")
    sp.add_argument("--retry", action="store_true", help="try stages again that were refused or failed")

    sp = add("search", cmd_search, "look up entries in the built index")
    sp.add_argument("query")
    sp.add_argument("--limit", type=int, default=10)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from .audit import AuditError
    from .connections import ConnectionsError
    from .extract import ExtractionError
    from .index import IndexRefusedError
    from .mapwalls import MapWallsError
    from .marking import MarkingError
    from .tagger import ImageError, KeyRefusedError

    args = _parser().parse_args(argv)
    try:
        root = paths.data_dir(args.data_dir)
        return args.func(args, root)
    except (paths.DataDirError, store.StoreError, IndexRefusedError, CoherenceError, ExtractionError, AuditError, MarkingError, KeyRefusedError, ConnectionsError, ImageError, MapWallsError) as exc:
        _say(f"REFUSED: {exc}")
        return EXIT_REFUSED
    except ValidationError as exc:
        # Field path and error type only: the message and the input would
        # carry stored text into the console.
        first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        _say(f"REFUSED: a stored {exc.title} does not match its schema: {exc.error_count()} error(s), first at {where}: {first['type']}")
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
