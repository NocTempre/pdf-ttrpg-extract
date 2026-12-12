"""Gates and the ratcheting ledger.

Every class of defect gets a gate, and every gate says what it could and could
not check: `checked` of `total`, plus a `note` in words. A gate gives a verdict
only where the page can answer. An entry it cannot answer for is left out of
`checked`; it is never counted as a pass.

Gates, in the order `run_gates` returns them:

    start      an entry begins where its term is
    stop       an entry does not end mid-sentence
    residue    every capturable block on a tagged page is claimed (total capture)
    overlap    no block is the body of two entries
    coherence  every cited block is in this book, on the pages the record says
    tables     table blocks have cells and text; table entries have a term and a table block
    glyphs     no block's text holds a character that is not text
    repeats    no text that repeats on half the pages lies outside furniture
    labels     no line of a list of labelled fields is read as a heading
    folios     the profile's page offset is the one the book's margins print
    openings   what the build did at each opening the layout shows; reports, never fails

Known defects are named in a `Ledger`. `check_ledger` fails on a finding the
ledger does not name; `ratchet` rewrites the ledger from the current findings.
The ledger knows a finding by its ledger keys: the block ids in
`Finding.members` when the finding folds several blocks, else its `key`.

Reports are structural: ids, counts, pages, and snippets of at most 40
characters. A `Finding.snippet` is either the opening (or, for the stop gate,
the closing) characters of a block, or a short structural detail where no
block text applies. Finding keys are stable across runs so the ledger can
store them:

    start, stop   the entry id
    overlap       the block id
    residue       the block id, or 'fold:<hash>' for repeated identical text;
                  a folded finding lists its block ids in `members`, and those
                  are what the ledger stores
    coherence     '<defect>|<record id>' or 'unknown_block|<record id>|<block id>'
    tables        '<defect>|<block id or entry id>'
    glyphs        the block id
    repeats       the block id
    labels        the block id
    folios        'folio_offset': the book has one
    openings      none: the gate has no findings

The refuse-to-shrink check is not here; it lives in the index writer.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Sequence

from . import openings, tables, textnorm
from .calibration import PLACE_Y_TOL, Calibration
from .models import Block, Entry, Finding, GateReport, Instance, Ledger, LedgerCheck, VerifiedPage
from .profile import printed_offset

GATE_ORDER: tuple[str, ...] = (
    "start",
    "stop",
    "residue",
    "overlap",
    "coherence",
    "tables",
    "glyphs",
    "repeats",
    "labels",
    "list_lines",
    "strays",
    "splits",
    "names",
    "folios",
    "openings",
)

# The term tables.with_tables gives a table nothing on the page names: this
# prefix plus the table's block id. It is a structural stand-in, printed nowhere.
_TABLE_FALLBACK = "table@"
_HEADING_KINDS: frozenset[str] = frozenset({"heading", "section_heading"})

_DIGITS = re.compile(r"\d")
_CELL_JOIN = " | "  # how extract.py joins the cells of a table row
_FOLD_HASH_LEN = 12

# Why the start gate could not answer for an entry, in the order the note lists them.
_START_REASONS: tuple[str, ...] = (
    "of kind table named only by a block id",
    "of kind sidebar named only by opening words",
    "with an unknown first block",
)

# Why the stop gate could not answer for an entry, in the order the note lists them.
_STOP_REASONS: tuple[str, ...] = (
    "ending in a table",
    "ending in a list item",
    "ending in a caption",
    "ending in a heading",
    "ending in a block with no real word",
    "ending in another non-prose block",
    "with an unknown last block",
)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _sort_key(f: Finding) -> tuple:
    """By page, then key. Findings without a page sort first. The remaining
    fields only break ties, so input order never reaches the output."""
    return (f.page is not None, f.page or 0, f.key, f.block_id or "", f.snippet, f.count)


def _report(gate: str, total: int, checked: int, findings: Iterable[Finding], note: str) -> GateReport:
    ordered = tuple(sorted(findings, key=_sort_key))
    return GateReport(
        gate=gate,
        status="fail" if ordered else "pass",
        total=total,
        checked=checked,
        findings=ordered,
        note=note,
    )


def _coverage_note(checked: int, total: int, unit: str, unanswered: Sequence[tuple[int, str]]) -> str:
    """'checked 4 of 9 entries; not checkable: 3 ending in a table, 2 ending in a list item'."""
    if total == 0:
        return f"no {unit} to check"
    note = f"checked {checked} of {total} {unit}"
    parts = [f"{n} {why}" for n, why in unanswered if n]
    if parts:
        note += "; not checkable: " + ", ".join(parts)
    return note


def _heading_above(cal: Calibration, block: Block) -> Block | None:
    """The heading directly above `block` in the flow, if the block directly
    above it is one."""
    i = cal.flow_index.get(block.id)
    if i is None or i == 0:
        return None
    above = cal.flow[i - 1]
    return above if cal.kind(above) in _HEADING_KINDS else None


def _pages_text(pages: Iterable[int]) -> str:
    return ",".join(str(p) for p in sorted(set(pages))) or "none"


# --------------------------------------------------------------------------
# start
# --------------------------------------------------------------------------


def _page_heading_above(cal: Calibration, block: Block) -> Block | None:
    """The nearest display heading above `block` on its own page, or the
    nearer table ruled to open with a name: where tables.with_tables borrows a
    title for a table that has no caption."""
    i = cal.flow_index.get(block.id)
    if i is None:
        return None
    for j in range(i - 1, -1, -1):
        above = cal.flow[j]
        if above.page != block.page:
            return None
        if above.id in cal.name_tables or cal.kind(above) == "heading":
            return above
    return None


def _start_unanswerable(cal: Calibration, entry: Entry, first: Block | None) -> str | None:
    """Why the page cannot say whether `entry` begins where its term is, or
    None when it can. The three cases are the terms nothing on the page prints."""
    if first is None:
        return "with an unknown first block"
    if entry.kind == "table" and any(entry.term == f"{_TABLE_FALLBACK}{block_id}" for block_id in entry.block_ids):
        return "of kind table named only by a block id"
    if (
        entry.kind == "sidebar"
        and cal.kind(first) not in _HEADING_KINDS
        and entry.term == textnorm.snippet(first.text)
    ):
        return "of kind sidebar named only by opening words"
    return None


def _start_places(cal: Calibration, entry: Entry, first: Block) -> Iterable[Block]:
    """The blocks in which an entry's term may be printed for the entry to
    begin where its term is."""
    yield first
    above = _heading_above(cal, first)
    if above is not None:
        yield above
    if entry.kind in ("table", "sidebar"):
        for attachment in entry.attachments:
            block = cal.by_id.get(attachment.block_id)
            if block is not None:
                yield block
    if entry.kind == "table":
        heading = _page_heading_above(cal, first)
        if heading is not None:
            yield heading


def gate_start(cal: Calibration, entries: Sequence[Entry]) -> GateReport:
    """An entry begins where it should: its term occurs, after folding, where
    the page prints the entry's name.

    Every kind is checked. The places a term may be printed:

        every kind   the first body block, or the heading directly above it
                     in the flow
        table        also a block attached to the entry (its caption), or the
                     nearest display heading above it on its page, or the
                     nearer table ruled to open with a name, which is the
                     title tables.with_tables gives an uncaptioned table
        sidebar      also a block attached to the entry

    So prose claimed as a table or a sidebar under a name the page does not
    print there is a finding, and so is a table named only in earlier prose
    (`Entry.title_in_prose_first`): the name is printed, but not where the
    entry begins.

    Three cases cannot be asked and are left out of `checked`, each counted
    in the note. All three are terms that nothing on the page prints:

    - a table whose term is the structural stand-in 'table@<block id>';
    - a sidebar whose term is the opening of its own first block, cut to a
      snippet: the stand-in the stitcher gives a sidebar with no heading;
    - an entry whose first block id is not in this book (the coherence gate
      reports that).
    """
    findings: list[Finding] = []
    unanswered: Counter[str] = Counter()
    checked = 0
    for entry in entries:
        first = cal.by_id.get(entry.block_ids[0])
        why = _start_unanswerable(cal, entry, first)
        if why is not None:
            unanswered[why] += 1
            continue
        checked += 1
        if any(textnorm.contains(block.text, entry.term) for block in _start_places(cal, entry, first)):
            continue
        findings.append(
            Finding(
                gate="start",
                key=entry.entry_id,
                page=first.page,
                block_id=first.id,
                snippet=textnorm.snippet(entry.term),
            )
        )
    note = _coverage_note(checked, len(entries), "entries", [(unanswered[why], why) for why in _START_REASONS])
    return _report("start", len(entries), checked, findings, note)


# --------------------------------------------------------------------------
# stop
# --------------------------------------------------------------------------


def _stop_unanswerable(cal: Calibration, block: Block | None) -> str | None:
    """Why the page cannot say whether an entry ending on `block` ended
    mid-sentence, or None when it can: the block is prose."""
    if block is None:
        return "with an unknown last block"
    kind = cal.kind(block)
    if kind == "table":
        return "ending in a table"
    if kind == "caption":
        return "ending in a caption"
    if kind in _HEADING_KINDS:
        return "ending in a heading"
    if kind != "body":
        return "ending in another non-prose block"
    if block.label == "list_item":
        return "ending in a list item"
    if block.label != "text":
        return "ending in another non-prose block"
    if not textnorm.has_real_word(block.text):
        return "ending in a block with no real word"
    return None


def gate_stop(cal: Calibration, entries: Sequence[Entry]) -> GateReport:
    """An entry does not end mid-sentence.

    A verdict is given only where the page can answer: the entry's last body
    block is prose (calibration kind `body`, label `text`, holding a real
    word). It then passes when the block closes on terminal punctuation.
    Tables, list items, captions, and everything else are not checkable: a
    list item or a table row legitimately ends without a full stop, so neither
    a pass nor a fail would mean anything.

    The snippet of a finding is the closing words of the block (at most 40
    characters), because the end is where the defect is.
    """
    findings: list[Finding] = []
    unanswered: Counter[str] = Counter()
    checked = 0
    for entry in entries:
        last = cal.by_id.get(entry.block_ids[-1])
        why = _stop_unanswerable(cal, last)
        if why is not None:
            unanswered[why] += 1
            continue
        checked += 1
        if textnorm.ends_sentence(last.text):
            continue
        text = textnorm.clean(last.text)
        tail = text[-textnorm.SNIPPET_MAX :]
        if len(text) > len(tail) and text[-len(tail) - 1] != " " and " " in tail:
            tail = tail.split(" ", 1)[1]  # the cut fell inside a word: open on the next whole one
        findings.append(
            Finding(
                gate="stop",
                key=entry.entry_id,
                page=last.page,
                block_id=last.id,
                snippet=textnorm.snippet(tail),
            )
        )
    note = _coverage_note(checked, len(entries), "entries", [(unanswered[why], why) for why in _STOP_REASONS])
    return _report("stop", len(entries), checked, findings, note)


# --------------------------------------------------------------------------
# residue
# --------------------------------------------------------------------------


def _fold_identity(text: str) -> str | None:
    """What makes two unclaimed blocks 'the same noise': their folded text
    with digits removed, so 'Table 3' and 'Table 7' are one class.

    None when nothing but digits and punctuation is left. Letterless blocks
    are never folded: every bare number, and every numeric grid of one shape,
    would share an identity, and a ledger key for that identity would hide
    unrelated blocks for good.
    """
    identity = _DIGITS.sub("", textnorm.fold(text))
    return identity if any(ch.isalpha() for ch in identity) else None


def _fold_key(identity: str) -> str:
    return "fold:" + hashlib.sha1(identity.encode("utf-8")).hexdigest()[:_FOLD_HASH_LEN]


def gate_residue(
    cal: Calibration,
    pages: Sequence[VerifiedPage],
    entries: Sequence[Entry],
    instances: Sequence[Instance],
) -> GateReport:
    """Total capture: every block in `cal.capturable()` on a tagged page is
    claimed by an entry's body, an entry's attachment, or an instance.

    A page is tagged when `pages` holds a `VerifiedPage` for it, and a block
    belongs to its primary page (`block.page`), the page whose request made it
    citable. A page nobody asked the model about cannot say what was missed
    on it, so its blocks get no verdict: `total` is every capturable block in
    the book, `checked` is those on tagged pages, and the note states how many
    pages were tagged and how many blocks were therefore not checked. A block
    on an untagged page is outside `checked` whether or not something claims
    it (tables.with_tables makes an entry for every table in the book), and is
    never a finding.

    A page that was requested and whose response failed must stay checked,
    with every unclaimed block on it a finding. verify.verify_all leaves such
    a page out of its pages and names it only in
    `VerifyReport.failed_request_ids`, so the caller passes it here as a
    `VerifiedPage` with no claims. Left out, it reads as untagged.

    Furniture, recorded skips, pictures, and headings are not capturable and
    are not counted. Each unclaimed block is a finding keyed by its block id,
    except that unclaimed blocks with the same folded text (digits ignored) on
    two or more tagged pages become one finding with a `count`, keyed by a
    hash of that text, so many copies of one stray line cannot bury a real
    unclaimed block. A folded finding lists its blocks in `members`, in block
    order; the ledger knows it by those, so a copy that goes away is fixed and
    a copy that appears is new. Identical blocks confined to one page stay
    separate findings.
    """
    claimed: set[str] = set()
    for entry in entries:
        claimed.update(entry.block_ids)
        claimed.update(a.block_id for a in entry.attachments)
    claimed.update(i.block_id for i in instances)

    tagged = {vp.page for vp in pages}
    capturable = cal.capturable()
    answerable = [b for b in capturable if b.page in tagged]
    unclaimed = [b for b in answerable if b.id not in claimed]

    groups: dict[str, list[Block]] = {}
    single: list[Block] = []
    for block in unclaimed:
        identity = _fold_identity(block.text)
        if identity is None:
            single.append(block)
        else:
            groups.setdefault(identity, []).append(block)

    findings: list[Finding] = []
    folded_blocks = folded_findings = 0
    for identity, blocks in groups.items():
        if len({b.page for b in blocks}) < 2:
            single.extend(blocks)
            continue
        first = min(blocks, key=lambda b: (b.page, b.order))
        folded_blocks += len(blocks)
        folded_findings += 1
        findings.append(
            Finding(
                gate="residue",
                key=_fold_key(identity),
                page=first.page,
                block_id=first.id,
                snippet=textnorm.snippet(first.text),
                count=len(blocks),
                members=tuple(b.id for b in sorted(blocks, key=lambda b: b.order)),
            )
        )
    for block in single:
        findings.append(
            Finding(
                gate="residue",
                key=block.id,
                page=block.page,
                block_id=block.id,
                snippet=textnorm.snippet(block.text),
            )
        )

    total, checked = len(capturable), len(answerable)
    if total == 0:
        note = "no capturable blocks to check"
    else:
        holding = {b.page for b in capturable}
        note = (
            f"checked {checked} of {total} capturable blocks; "
            f"pages tagged: {len(holding & tagged)} of the {len(holding)} that hold one"
        )
        if checked < total:
            note += f", so {total - checked} block(s) on {len(holding - tagged)} untagged page(s) were not checked"
        note += f"; {len(unclaimed)} unclaimed"
        if folded_findings:
            plural = "" if folded_findings == 1 else "s"
            note += f", {folded_blocks} of them folded as repeated text into {folded_findings} finding{plural}"
        note += "; furniture, recorded skips, pictures and headings are outside capture"
        lettering = len(cal.lettering())
        if lettering:
            note += f"; so are {lettering} text block(s) printed inside pictures"
        carried = len(cal.carried())
        if carried:
            note += f"; so are {carried} block(s) with a span where furniture repeats, whose other text is not captured"
    return _report("residue", total, checked, findings, note)


# --------------------------------------------------------------------------
# overlap
# --------------------------------------------------------------------------


def gate_overlap(cal: Calibration, entries: Sequence[Entry]) -> GateReport:
    """No block is the body of two entries.

    One finding per block claimed as body more than once; `count` is the
    number of claims. A block listed twice in one entry's body counts too.
    Attachments and instances may share a block with a body and are not
    checked here.
    """
    claims: Counter[str] = Counter()
    for entry in entries:
        claims.update(entry.block_ids)
    findings: list[Finding] = []
    for block_id, n in claims.items():
        if n < 2:
            continue
        block = cal.by_id.get(block_id)
        findings.append(
            Finding(
                gate="overlap",
                key=block_id,
                page=block.page if block else None,
                block_id=block_id,
                snippet=textnorm.snippet(block.text) if block else "",
                count=n,
            )
        )
    total = len(claims)
    if total == 0:
        note = "no body blocks to check"
    else:
        note = f"checked {total} of {total} body blocks; attachments and instances are not checked for sharing"
    return _report("overlap", total, total, findings, note)


# --------------------------------------------------------------------------
# coherence
# --------------------------------------------------------------------------


def gate_coherence(cal: Calibration, entries: Sequence[Entry], instances: Sequence[Instance]) -> GateReport:
    """Every record belongs to this book: its `book` alias is this book's,
    every block id it cites (body, attachment, instance) exists in
    `cal.by_id`, and its pages match its blocks.

    An entry's `pages` must include the primary page of every body block and
    hold nothing but pages its body or attachment blocks are placed on. An
    instance's `page` must be a page its block is placed on. The page match is
    not made for a record with an unknown block id; that record already has a
    finding, so it is not a pass.

    Limit: Docling ids are positional ('#/texts/12'), so most ids exist in
    most books. A record from another book whose id falls on the same page
    here, and whose `book` field was rewritten, is not detectable by this gate.
    """
    book = cal.book.book
    findings: list[Finding] = []
    unknown_records = 0

    def add(key: str, page: int | None, block_id: str | None, detail: str) -> None:
        findings.append(
            Finding(gate="coherence", key=key, page=page, block_id=block_id, snippet=textnorm.snippet(detail))
        )

    for entry in entries:
        if entry.book != book:
            add(f"book|{entry.entry_id}", None, None, f"book {entry.book}")
        cited = dict.fromkeys((*entry.block_ids, *(a.block_id for a in entry.attachments)))
        unknown = [block_id for block_id in cited if block_id not in cal.by_id]
        for block_id in unknown:
            add(f"unknown_block|{entry.entry_id}|{block_id}", None, block_id, "")
        if unknown:
            unknown_records += 1
            continue
        body = [cal.by_id[block_id] for block_id in entry.block_ids]
        required = {b.page for b in body}
        allowed = {span.page for block_id in cited for span in cal.by_id[block_id].spans}
        listed = set(entry.pages)
        if not required <= listed <= allowed:
            add(
                f"pages|{entry.entry_id}",
                min(required),
                body[0].id,
                f"listed {_pages_text(listed)}; blocks on {_pages_text(required)}",
            )

    for instance in instances:
        if instance.book != book:
            add(f"book|{instance.instance_id}", None, None, f"book {instance.book}")
        block = cal.by_id.get(instance.block_id)
        if block is None:
            add(f"unknown_block|{instance.instance_id}|{instance.block_id}", None, instance.block_id, "")
            unknown_records += 1
            continue
        placed = {span.page for span in block.spans}
        if instance.page not in placed:
            add(
                f"page|{instance.instance_id}",
                block.page,
                block.id,
                f"listed {instance.page}; block on {_pages_text(placed)}",
            )

    total = len(entries) + len(instances)
    if total == 0:
        note = "no entries or instances to check"
    else:
        note = (
            f"checked {total} of {total} records ({len(entries)} entries, {len(instances)} instances) "
            f"for book alias and block ids; pages compared for {total - unknown_records}"
        )
        if unknown_records:
            note += f", not for {unknown_records} with an unknown block id"
        note += "; a foreign record with the same id on the same page is not detectable"
    return _report("coherence", total, total, findings, note)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


def _one_cell_rows(block: Block) -> bool:
    """True for a table block every row of which holds exactly one filled
    cell: a list of labelled values that the layout model drew as a grid
    (a pseudo-table). A grid has a row with two filled cells."""
    rows = [row for row in block.text.split("\n") if row.strip()]
    return bool(rows) and all(
        sum(1 for cell in row.split(_CELL_JOIN) if textnorm.clean(cell)) == 1 for row in rows
    )


def gate_tables(cal: Calibration, entries: Sequence[Entry]) -> GateReport:
    """A table block has cells and text; a table entry has a term and a table
    block.

    A table block (calibration kind `table`, in the flow) is a finding when
    its `table_shape` is missing or has zero rows or columns, and a separate
    finding when its text is empty once cell separators are removed.

    A `table` entry whose term is empty is a finding ('empty_term'). A `table`
    entry none of whose body blocks has calibration kind `table` is a finding
    ('no_table'): the kind is the model's word, and prose claimed as a table
    is not one. Verification drops such a claim; this is the second line. The
    question cannot be asked of an entry that holds no table block and cites a
    body block this book does not have (the coherence gate reports that id);
    it is left out of `checked` and counted in the note.

    Cell contents are not compared with the printed page; that is the
    spot-check list in tables.py.

    A table block whose every row holds one filled cell is a list of
    labelled values, not a grid. `tables.labelled_values` reads it as label
    and value per row; the note counts those it read and those it could not.
    Neither is a finding.
    """
    findings: list[Finding] = []
    blocks = [b for b in cal.flow if cal.kind(b) == "table"]
    for block in blocks:
        shape = block.table_shape
        if shape is None or shape[0] <= 0 or shape[1] <= 0:
            detail = "shape missing" if shape is None else f"shape {shape[0]}x{shape[1]}"
            findings.append(
                Finding(
                    gate="tables",
                    key=f"no_cells|{block.id}",
                    page=block.page,
                    block_id=block.id,
                    snippet=textnorm.snippet(detail),
                )
            )
        if not textnorm.fold(block.text.replace("|", "")):
            findings.append(Finding(gate="tables", key=f"no_text|{block.id}", page=block.page, block_id=block.id))

    table_entries = [e for e in entries if e.kind == "table"]
    unknown = 0
    for entry in table_entries:
        first = cal.by_id.get(entry.block_ids[0])
        if not textnorm.fold(entry.term):
            findings.append(
                Finding(
                    gate="tables",
                    key=f"empty_term|{entry.entry_id}",
                    page=first.page if first else None,
                    block_id=entry.block_ids[0],
                )
            )
        body = [cal.by_id.get(block_id) for block_id in entry.block_ids]
        kinds = {cal.kind(b) for b in body if b is not None}
        if "table" in kinds:
            continue
        if any(b is None for b in body):
            unknown += 1  # an id this book does not have cannot be asked what it is
            continue
        findings.append(
            Finding(
                gate="tables",
                key=f"no_table|{entry.entry_id}",
                page=first.page,
                block_id=first.id,
                snippet=textnorm.snippet("block kinds: " + ", ".join(sorted(kinds))),
            )
        )

    total = len(blocks) + len(table_entries)
    if total == 0:
        note = "no table blocks or table entries to check"
    else:
        note = (
            f"checked {len(blocks)} table blocks for cells and text, {len(table_entries)} table entries "
            f"for a term and {len(table_entries) - unknown} of them for a table block"
        )
        if unknown:
            note += f"; not checkable: {unknown} with an unknown body block"
        read = sum(1 for b in blocks if tables.labelled_values(b) is not None)
        unread = sum(1 for b in blocks if _one_cell_rows(b) and tables.labelled_values(b) is None)
        if read:
            note += f"; {read} table block(s) read as labelled values (label | value per row, marker column dropped)"
        if unread:
            note += f"; {unread} table block(s) hold one filled cell per row and do not read as label and value"
        note += "; cell contents are not compared with the printed page"
    return _report("tables", total, total - unknown, findings, note)


# --------------------------------------------------------------------------
# glyphs
# --------------------------------------------------------------------------


def _marker_places(cal: Calibration, block: Block) -> frozenset[int]:
    """Where a list marker sits when the extraction leaves one in the text:
    the first character of a list item, and of each cell of a table."""
    if block.label == "list_item":
        return frozenset({0})
    if cal.kind(block) != "table":
        return frozenset()
    places = {0}
    for joiner in ("\n", _CELL_JOIN):
        at = block.text.find(joiner)
        while at != -1:
            places.add(at + len(joiner))
            at = block.text.find(joiner, at + 1)
    return frozenset(places)


def unreadable_listed(cal: Calibration, block: Block) -> tuple[tuple[tuple[int, int], ...], int]:
    """(runs, markers) for one block: the (start, length) of each run of
    unreadable characters the glyphs gate lists, and how many single
    characters it counts as list markers instead. The audit reads the same
    function, so the two cannot disagree about a block."""
    runs = textnorm.unreadable_runs(block.text)
    if not runs:
        return (), 0
    places = _marker_places(cal, block)
    # A character the profile names is a symbol that says something, never a bullet: it is listed wherever it stands.
    listed = tuple((start, length) for start, length in runs if not (length == 1 and start in places and block.text[start] not in cal.glyphs))
    return listed, len(runs) - len(listed)


_WRONG_LETTER = re.compile(r"(?<=[^\W\d_])[^\W\d_a-zA-Z]")


def wrong_letters(cal: Calibration, text: str) -> Counter[str]:
    """Letters no word can hold where they stand, by code point: a capital
    outside A-Z right after a small letter ("a\u01a9ack", printed "attack").
    A font whose ligatures are decoded to letters of another alphabet leaves
    them. Letters the profile already names (`Calibration.letters`) are not
    counted."""
    found = (m for m in _WRONG_LETTER.finditer(text) if m.group().isupper() and text[m.start() - 1].islower())
    return Counter(f"U+{ord(m.group()):04X}" for m in found if m.group() not in cal.letters)


def gate_glyphs(cal: Calibration) -> GateReport:
    """No block's text holds a character that is not text.

    A glyph the PDF gives no meaning for reaches the extraction as U+FFFD, a
    control character, or a private-use code point (`textnorm.is_unreadable`).
    Some stand for nothing a reader needs, such as a row of leader dots; some
    stand for something the text now lacks, such as an icon naming a damage
    type. The text cannot say which, so nothing is passed by its shape: every
    block in the flow holding one is a finding, keyed by its block id, with a
    structural detail in place of a snippet (how many, in how many runs, the
    longest run, the code points).

    One shape is counted and not listed: a single unreadable character at the
    very start of a list item or of a table cell. That is where a bullet is
    printed, the label already says the block is a list item, and listing each
    would bury the others. The note gives the count. A character the book's
    profile names as a symbol (`Calibration.glyphs`) is never taken for a
    bullet: it is listed wherever it stands.

    A ligature decoded to one wrong letter is text to every other check. Where
    it is a capital after a small letter no word holds it, and the block is
    listed with it (`wrong_letters`) until the profile's `glyph_letters` names
    the letters printed there.

    The gate needs no tagging: every block in the flow is checked. It cannot
    see any other glyph that was decoded to an ordinary character that is the
    wrong one (a symbol font read as a letter; `readings` can), and it does
    not look at text printed inside pictures; the note says both.
    """
    blocks = [b for b in cal.flow if b.text.strip()]
    findings: list[Finding] = []
    markers = characters = 0
    by_codepoint: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    misspelled = alone = 0
    for block in blocks:
        listed, marks = unreadable_listed(cal, block)
        markers += marks
        misread = wrong_letters(cal, block.text)
        said = f"{sum(misread.values())} wrong letter(s): {' '.join(sorted(misread))}" if misread else ""
        wrong.update(misread)
        misspelled += bool(misread)
        if not listed:
            if misread:
                alone += 1
                findings.append(Finding(gate="glyphs", key=block.id, page=block.page, block_id=block.id, snippet=textnorm.snippet(said)))
            continue
        here = Counter(f"U+{ord(ch):04X}" for start, length in listed for ch in block.text[start : start + length])
        count = sum(here.values())
        characters += count
        by_codepoint.update(here)
        names = sorted(here, key=lambda cp: (-here[cp], cp))
        shown = names[0] + (f" +{len(names) - 1}" if len(names) > 1 else "")
        detail = f"{count} in {len(listed)} run(s), longest {max(length for _, length in listed)}: {shown}"
        if said:
            detail = f"{said}; {detail}"
        findings.append(
            Finding(gate="glyphs", key=block.id, page=block.page, block_id=block.id, snippet=textnorm.snippet(detail))
        )

    total = len(blocks)
    if total == 0:
        note = "no text blocks to check"
    else:
        note = f"checked {total} of {total} text blocks in the flow; {len(findings) - alone} hold {characters} unreadable character(s)"
        if by_codepoint:
            top = sorted(by_codepoint, key=lambda cp: (-by_codepoint[cp], cp))[:3]
            note += " (" + ", ".join(f"{cp} x{by_codepoint[cp]}" for cp in top) + ")"
        if wrong:
            note += f"; {misspelled} hold {sum(wrong.values())} letter(s) no word holds there ({', '.join(f'{cp} x{n}' for cp, n in wrong.most_common(3))})"
        note += f"; {markers} more at the start of a list item or table cell counted as list markers, not listed"
        note += "; not checkable: any other glyph decoded to the wrong ordinary character, and text printed inside pictures"
    return _report("glyphs", total, total, findings, note)


# --------------------------------------------------------------------------
# repeats
# --------------------------------------------------------------------------

REPEAT_MIN_LETTERS = 12
"""A repeating line shorter than this, folded and without its digits, is not
looked for: a folio or a one-word running head is inside ordinary sentences."""

REPEAT_PAGE_SHARE = 0.5
"""A line is a repeating line when it is printed, as a block of its own, on
this share of the book's pages or more (and on three pages at least)."""

REPEAT_BAND_SHARE = 0.25
"""And at one height of the page on this share of the pages or more (three at
least). A running line keeps its height; a heading the book prints over and
over, such as the label of a stat line, falls wherever the text has got to."""

_REPEAT_MIN_PAGES = 3
_BAND_STEP = PLACE_Y_TOL
_STAMP_MARK = re.compile(r"@|\border\s*(?:#|no\b|number\b)|\d{6,}", re.IGNORECASE)
_MARK_IDS_SHOWN = 6


def _repeat_key(text: str) -> str:
    return _DIGITS.sub("", textnorm.fold(text))


def repeating_lines(cal: Calibration) -> dict[str, int]:
    """Folded, digit-free text -> pages, for every text printed as a block of
    its own on `REPEAT_PAGE_SHARE` of the pages or more, and at one height on
    `REPEAT_BAND_SHARE` of them or more. Read from every block whatever its
    kind, so a running line the profile never learned as furniture is still
    a line here."""
    on: dict[str, set[int]] = {}
    bands: dict[str, dict[tuple[int, int], set[int]]] = {}
    for block in cal.book.blocks:
        if block.label in ("picture", "table"):
            continue
        key = _repeat_key(block.text)
        if len(key) >= REPEAT_MIN_LETTERS:
            span = block.spans[0]
            height = cal.book.page_sizes[span.page][1]
            band = (round(span.bbox.top / height / _BAND_STEP), round(span.bbox.bottom / height / _BAND_STEP))
            on.setdefault(key, set()).add(span.page)
            bands.setdefault(key, {}).setdefault(band, set()).add(span.page)
    pages = len(cal.book.page_sizes)
    need = max(_REPEAT_MIN_PAGES, REPEAT_PAGE_SHARE * pages)
    level = max(_REPEAT_MIN_PAGES, REPEAT_BAND_SHARE * pages)
    return {key: len(seen) for key, seen in on.items() if len(seen) >= need and _widest_band(bands[key]) >= level}


def _widest_band(bands: dict[tuple[int, int], set[int]]) -> int:
    """The most pages that print a line at one height: a band and the bands
    one step from it, so a line that sits on the edge of a step is not split."""
    best = 0
    for top, bottom in bands:
        near: set[int] = set()
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                near |= bands.get((top + a, bottom + b), set())
        best = max(best, len(near))
    return best


NOT_SHOWN = "(a purchaser's marks: not shown)"
"""What a report prints in place of a snippet that may be a purchaser's line."""


def holds_stamp_mark(text: str) -> bool:
    """Whether `text` holds an e-mail sign, an order mark, or six digits in a
    row: the marks of a purchaser's line. Such text is never printed."""
    return bool(_STAMP_MARK.search(text))


def stamp_marks(blocks: Iterable[Block]) -> tuple[str, ...]:
    """Ids of the blocks whose text holds an e-mail sign, an order mark, or a
    run of six digits or more: the marks a purchaser's stamp is made of. A
    count to look at, not a finding: a rule can print a long number."""
    return tuple(b.id for b in blocks if _STAMP_MARK.search(b.text))


def gate_repeats(cal: Calibration) -> GateReport:
    """No text that repeats on half the pages or more lies outside furniture.

    A purchaser's watermark is one line on every page. It is furniture, and
    furniture reaches no request and no output. The furniture rules judge a
    block by its mark, its learned id, and its place; this gate asks the text.
    Every block in the flow whose text holds a repeating line
    (`repeating_lines`) is a finding: the line standing alone that the profile
    did not learn, and the line Docling merged into a block of prose. A block
    with an authored override is counted and not listed: a person ruled on it.

    The finding never shows the block's words, which would be the purchaser's
    data. Its snippet is how many pages print the line.

    When no line repeats, nothing was checked, and the note says so: that is
    a book with no running line of twelve letters, or one whose running line
    is never a block of its own. The note also counts the blocks in the flow
    that hold a stamp's marks (`stamp_marks`), which sees a merged line the
    other test cannot."""
    blocks = [b for b in cal.flow if b.text.strip()]
    total, pages = len(blocks), len(cal.book.page_sizes)
    marks = stamp_marks(blocks)
    marked = f"{len(marks)} block(s) in the flow hold an e-mail sign, an order mark, or six digits in a row"
    if marks:
        marked += " (" + ", ".join(marks[:_MARK_IDS_SHOWN]) + (", ..." if len(marks) > _MARK_IDS_SHOWN else "") + ")"
    lines = repeating_lines(cal)
    if not lines:
        note = (
            f"no text of {REPEAT_MIN_LETTERS} letters or more is a block of its own at one height on half of the {pages} page(s): "
            f"nothing was checked, which is not a pass; {marked}"
        )
        return _report("repeats", total, 0, (), note)
    # A ruling that a table opens with a name says nothing of a running line in it.
    authored = {o.block_id for o in cal.profile.overrides if o.action != "name_table"}
    findings: list[Finding] = []
    accepted = 0
    for block in blocks:
        key = _repeat_key(block.text)
        on = max((n for line, n in lines.items() if line in key), default=0)
        if not on:
            continue
        if block.id in authored:
            accepted += 1
            continue
        detail = f"holds a line on {on} of {pages} pages"
        findings.append(Finding(gate="repeats", key=block.id, page=block.page, block_id=block.id, snippet=textnorm.snippet(detail)))
    note = (
        f"{len(lines)} line(s) repeat on half the pages or more, the widest on {max(lines.values())} of {pages}; "
        f"checked {total} of {total} text blocks in the flow for them; {len(findings)} hold one"
        f"; {accepted} more accepted by an authored override; {marked}"
        "; not checkable: a running line that is never a block of its own, one whose words change from page to page, "
        "and one that keeps no height"
    )
    return _report("repeats", total, total, findings, note)


STAMP_LINE = "holds a purchaser's line"
REPEATING_LINE = "holds a line the book prints on half its pages, and no one has ruled on it"


def stamp_lines(cal: Calibration) -> frozenset[str]:
    """The repeating lines (`repeating_lines`) that are a purchaser's: some
    block that is the line and nothing else holds a stamp's mark
    (`holds_stamp_mark`). A running head that names the book is a repeating
    line and is not one of these."""
    lines = repeating_lines(cal)
    if not lines:
        return frozenset()
    found: set[str] = set()
    for block in cal.book.blocks:
        if block.label in ("picture", "table"):
            continue
        key = _repeat_key(block.text)
        if key in lines and holds_stamp_mark(block.text):
            found.add(key)
    return frozenset(found)


def not_to_print(cal: Calibration) -> dict[str, str]:
    """Block id -> why an output made for reading leaves the block out, for
    the flow blocks whose text holds a repeating line.

    A block that holds a purchaser's line (`stamp_lines`) is never printed,
    whatever was ruled on it: the ruling was about the block's kind, and the
    line is still in its text. A block that holds another repeating line is
    left out unless a person ruled on it, which is where the `repeats` gate
    stops listing it too: prose that names the book by its title holds the
    running head's words and is prose."""
    lines = repeating_lines(cal)
    if not lines:
        return {}
    stamps = stamp_lines(cal)
    authored = {o.block_id for o in cal.profile.overrides if o.action != "name_table"}
    out: dict[str, str] = {}
    for block in cal.flow:
        if not block.text.strip():
            continue
        key = _repeat_key(block.text)
        if any(line in key for line in stamps):
            out[block.id] = STAMP_LINE
        elif block.id not in authored and any(line in key for line in lines):
            out[block.id] = REPEATING_LINE
    return out


def stamp_lines_in(cal: Calibration, text: str) -> int | None:
    """How many of the book's purchaser's lines stand in `text`, or None when
    the book has none to look for."""
    stamps = stamp_lines(cal)
    if not stamps:
        return None
    return stamps_in(stamps, text)


def stamps_in(stamps: frozenset[str], text: str) -> int:
    """How many of `stamps` (`stamp_lines`, found once for a book) stand in `text`."""
    key = _repeat_key(text)
    return sum(1 for line in stamps if line in key)


def held_back(cal: Calibration, requests: Iterable) -> tuple[GateReport, tuple[str, ...]]:
    """The repeats report, and the ids of the blocks in `requests` (citable
    or context) that it lists: what must not be sent."""
    report = gate_repeats(cal)
    listed = {f.block_id for f in report.findings}
    sent = [b.id for r in requests for b in (*r.context_before, *r.blocks, *r.context_after)]
    return report, tuple(dict.fromkeys(i for i in sent if i in listed))


# --------------------------------------------------------------------------
# All gates
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# openings
# --------------------------------------------------------------------------


# A colon that closes a label: at the end of the line or before a space. One inside a ratio or a time is neither.
_FIELD_COLON = re.compile(r":(?:\s|$)")

# What a line of a list of fields is, for the finding. Structural: no block text.
FIELD_LABEL = "a label, its value in another block"
FIELD_PAIR = "a label and its value"
FIELD_BESIDE = "beside a label in a list of fields"


def _field_shape(cal: Calibration, block: Block, following: Block | None) -> str | None:
    """What kind of labelled field a heading-shaped line is, or None.

    A label is words, a colon, and then the end of the line or a space. Two
    shapes with a colon are left out because the page shows they are titles:
    a line with no letter before the colon (a numbered key such as a room's
    number), and a line right over a table (the table's title)."""
    text = textnorm.clean(block.text).rstrip()
    colon = _FIELD_COLON.search(text)
    if colon is None or not any(ch.isalpha() for ch in text[: colon.start()]):
        return None
    if following is not None and cal.kind(following) == "table":
        return None
    return FIELD_LABEL if colon.end() >= len(text) else FIELD_PAIR


def field_lines(cal: Calibration) -> dict[str, str]:
    """Block id -> shape, for every line read as a body-size heading by shape
    that stands in a list of labelled fields, in flow order.

    The unit is a run: consecutive lines of that kind with nothing between
    them. When one line of a run is a label (`_field_shape`), the lines of the
    run are of the list: a value the extraction put in a block of its own, or
    a line of the list that has no colon. A run with no label is left alone,
    since nothing on the page says its lines are not headings.

    One line of such a run is left too: its first, when it has no colon and
    no display heading stands right above the run. With nothing over the list
    to name it, that line may be the name the fields are of. Under a display
    heading the name is already there, and the line is of the list."""
    flow = cal.flow
    found: dict[str, str] = {}
    run: list[tuple[Block, str | None]] = []
    named = False  # a display heading stands right above the run being read

    def close() -> None:
        if any(shape is not None for _, shape in run):
            for n, (block, shape) in enumerate(run):
                if n == 0 and shape is None and not named:
                    continue
                found[block.id] = shape or FIELD_BESIDE
        run.clear()

    for i, block in enumerate(flow):
        if cal.kind(block) != "section_heading":
            close()
            continue
        if not run:
            named = i > 0 and cal.kind(flow[i - 1]) == "heading"
        run.append((block, _field_shape(cal, block, flow[i + 1] if i + 1 < len(flow) else None)))
    close()
    return found


def gate_labels(cal: Calibration) -> GateReport:
    """No line of a list of labelled fields is read as a heading.

    A body-size heading is told by shape alone: one short line that does not
    fill the measure. A label of a field has that shape, and so has a short
    value the extraction put in a block of its own. Read as a heading, such a
    line ends the passage above it and is not a block an index must claim
    (`calibration.CAPTURABLE`), so the list is cut at every label, the lines
    are in no entry, and the residue gate does not count them.

    Every line read as a body-size heading by shape that stands in a list of
    fields (`field_lines`) is a finding, keyed by its block id, with its shape
    in place of a snippet. The fix is an authored `body` override for the
    line, written per page (`profile --fields-as-body`); an authored `heading`
    override says the line is a heading after all. Either ends the finding.

    The gate needs no tagging. It cannot see a heading-shaped line that is not
    a heading and stands beside no label (an attribution under a quotation, a
    name in a list of names, a field's line that has no colon and no labelled
    neighbour), and it does not look at a label the extraction joined to other
    text; the note says so, with the count of the lines it passed."""
    heads = [b for b in cal.flow if cal.kind(b) == "section_heading"]
    found = field_lines(cal)
    findings = [
        Finding(gate="labels", key=b.id, page=b.page, block_id=b.id, snippet=found[b.id]) for b in heads if b.id in found
    ]
    total = len(heads)
    if total == 0:
        return _report("labels", 0, 0, (), "no line is read as a body-size heading by shape, so there was nothing to check")
    shapes = Counter(found.values())
    note = (
        f"checked {total} of {total} lines read as body-size headings by shape; {len(findings)} stand in a list of labelled fields "
        f"on {len({f.page for f in findings})} page(s): {shapes[FIELD_LABEL]} a label alone, {shapes[FIELD_PAIR]} a label with its value, "
        f"{shapes[FIELD_BESIDE]} beside one; each ends the passage above it and is outside the residue count"
        f"; not checkable: the other {total - len(findings)} such line(s), which have no label beside them, "
        "and a label the extraction joined to other text"
    )
    return _report("labels", total, total, findings, note)


SPLIT_TABLE = "a table that may go on from the table before the page turn"
"""The snippet of a `splits` finding on a table: its shape, no word of the book."""
SPLIT_PICTURE = "a picture that may be the other half of a spread"
"""The snippet of a `splits` finding on a picture."""

SPLIT_HEADER = "a part after a page turn that may print the header again"
"""The snippet of a `splits` finding on a fused table's part that may open
with the table's header printed again in other words: its shape, no word."""


def _row_cells(block: Block) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(" ".join(c.split()) for c in row.split(_CELL_JOIN)) for row in (block.text or "").split("\n") if row.strip())


def _cell_key(cell: str) -> str:
    return re.sub(r"[^0-9a-z]", "", cell.lower())


HEADER_SECOND_SHARE = 0.75
"""How much of a part's second row must be header cells for it to count as
the header printed again (D109). The part's first row needs half."""


def header_again(cal: Calibration) -> tuple[str, ...]:
    """The parts after a page turn of tables `fuse_ids` fuses by rows that
    hold the table's header again in a row fusing keeps. Fusing leaves out
    by itself only a first row that is the header row exactly (D107); such
    a row is not read, and only the row after it is. Otherwise the part's
    first two rows are read.

    A row holds the header when at least two of its cells are cells of the
    first part's first two rows, letters and figures alone compared, and so
    are half the cells that hold anything in the part's first row, or three
    quarters in its second (`HEADER_SECOND_SHARE`): the first part's second
    row can be data, and a data row can share some of its cells. The second
    row counts since D109: a part can print a title or a section's label
    and then the header again. Fused as they stand, such rows stand inside
    the table."""
    before = {b: a for a, b in cal.fuse.items()}
    found = []
    for a, b in cal.fuse.items():
        if (a, b) in cal.wide or cal.by_id[a].label != "table":
            continue
        first = a
        while first in before:
            first = before[first]
        head, own = _row_cells(cal.by_id[first])[:2], _row_cells(cal.by_id[b])
        if not head or not own:
            continue
        known = {_cell_key(c) for row in head for c in row} - {""}
        kept = 1 if own[0] == head[0] else 0
        for n, row in enumerate(own[kept:2], start=kept):
            keys = [k for k in map(_cell_key, row) if k]
            same = sum(1 for k in keys if k in known)
            if same >= 2 and same >= (0.5 if n == 0 else HEADER_SECOND_SHARE) * len(keys):
                found.append(b)
                break
    return tuple(sorted(found, key=lambda i: (cal.by_id[i].page, i)))


SPREAD_EDGE = 36.0
"""Points from a page's inner edge within which a half of a spread reaches."""
SPREAD_SHARE = 0.8
"""How much of the shorter half's height the two halves of a spread share."""
_GOES_ON = re.compile(r"\bcont(?:inued|'d|d|\.)", re.IGNORECASE)


def split_candidates(cal: Calibration) -> tuple[tuple[str, str, str], ...]:
    """(kind, the part before a page turn, the part after it): every table or
    picture that may be one the page split.

    A table: the last block of a page's flow is a table, and the first of
    the next page's is a table too, or a heading or caption that says it goes
    on ("continued") with a table after it. A picture: on the left page of a
    spread (an even printed folio), a picture reaching within `SPREAD_EDGE`
    of the inner edge, and on the right page one reaching within it of its
    own, sharing `SPREAD_SHARE` of the shorter one's height."""
    out: list[tuple[str, str, str]] = []
    flow: dict[int, list[Block]] = {}
    for block in cal.flow:
        flow.setdefault(block.page, []).append(block)
    for page, here in sorted(flow.items()):
        after = flow.get(page + 1)
        if not after or cal.kind(here[-1]) != "table":
            continue
        first = after[0]
        if cal.kind(first) != "table":
            if not (len(after) > 1 and cal.kind(first) in (*_HEADING_KINDS, "caption") and _GOES_ON.search(first.text) and cal.kind(after[1]) == "table"):
                continue
            first = after[1]
        out.append(("table", here[-1].id, first.id))
    pictures: dict[int, list[Block]] = {}
    for block in cal.book.blocks:
        if block.label == "picture" and cal.kind(block) == "picture":
            pictures.setdefault(block.page, []).append(block)
    for page, left in sorted(pictures.items()):
        if cal.folio(page) % 2 or page + 1 not in pictures:
            continue
        width = cal.book.page_sizes[page][0]
        for a in left:
            if a.bbox.x1 < width - SPREAD_EDGE:
                continue
            for b in pictures[page + 1]:
                shared = min(a.bbox.bottom, b.bbox.bottom) - max(a.bbox.top, b.bbox.top)
                shorter = min(a.bbox.bottom - a.bbox.top, b.bbox.bottom - b.bbox.top)
                if b.bbox.x0 <= SPREAD_EDGE and shorter > 0 and shared >= SPREAD_SHARE * shorter:
                    out.append(("picture", a.id, b.id))
    return tuple(out)


def gate_splits(cal: Calibration) -> GateReport:
    """No table or picture the page split is left as two (D107).

    A table that runs past the foot of a page goes on at the head of the
    next, often under its header row again; a picture printed across a
    spread is two pictures, one on each page. Written apart, the source
    document holds two tables or two pictures where the book prints one.

    Every pair `split_candidates` finds is a finding keyed by the part after
    the turn, with its shape in place of a snippet. The fix is a ruling per
    page after it is read on the page: `fuse_ids` names the pair as one,
    `fuse_wide_ids` as one table too wide for the page (the same rows under
    new columns), `unfused_ids` names the part after the turn as its own.
    Any of them ends the finding.

    A part a table fuses by rows that may open with the table's header
    printed again in other words (`header_again`) is a finding too, until
    the profile's `fuse_header_rows` says how many of its rows do, 0 for none.

    It cannot see a table split across columns on one page, nor one whose
    part after the turn does not open its page's flow, nor a picture split
    from the foot of one page to the head of the next, nor a spread whose
    halves stop short of the inner edge; the note says so."""
    found = split_candidates(cal)
    fused = set(cal.fuse.items())
    findings = [
        Finding(gate="splits", key=b, page=cal.by_id[b].page, block_id=b, snippet=SPLIT_TABLE if kind == "table" else SPLIT_PICTURE)
        for kind, a, b in found
        if (a, b) not in fused and b not in cal.unfused
    ]
    again = header_again(cal)
    findings += [
        Finding(gate="splits", key=b, page=cal.by_id[b].page, block_id=b, snippet=SPLIT_HEADER) for b in again if b not in cal.header_rows
    ]
    tables = sum(1 for kind, _, _ in found if kind == "table")
    note = (
        f"{tables} table(s) at a page turn that may go on from the one before, {len(found) - tables} picture(s) that may be half of a spread; "
        f"{sum(1 for _, a, b in found if (a, b) in fused or b in cal.unfused)} ruled, {len(cal.fuse)} pair(s) fused in all, "
        f"{len(again)} part(s) that may print the header again ({sum(1 for b in again if b in cal.header_rows)} ruled); not checkable: a table split across columns on one page or "
        "one whose part after the turn does not open its page, a picture split from one page's foot to the next's head, "
        "and a spread whose halves stop short of the inner edge"
    )
    return _report("splits", len(found) + len(again), len(found) + len(again), findings, note)


LIST_LINE = "a list's next line, after a comma"
"""The snippet of a `list_lines` finding: its shape, no word of the book."""


def gate_list_lines(cal: Calibration) -> GateReport:
    """No line of a list that runs on from the block before it is read as a
    heading.

    A list of names, of proficiencies, or of a creature's scores can wrap
    onto a line the extraction makes a block of its own. Short and alone,
    that line is read as a heading by shape. A paragraph that goes on across
    a heading is then joined by `srd.mend` to the next paragraph after it,
    on this page or the next, and the line itself is printed as a heading.
    The `labels` gate does not see it, since the line holds no label (D104,
    D106).

    Every line read as a heading that follows, on its page or the next, a
    body block whose text ends with a comma, and that holds a comma itself,
    is a finding keyed by its block id, with its shape in place of a
    snippet. The fix is an authored `body` override for the line, written
    per page after it is read on the page; an authored `heading` override
    says it is a heading after all. Either ends the finding.

    It cannot see a list's next line that holds no comma (one name alone),
    nor one after a block that ends otherwise; the note says so."""
    flow = list(cal.flow)
    checked = 0
    findings = []
    authored = {o.block_id for o in cal.profile.overrides}
    for before, block in zip(flow, flow[1:]):
        if cal.kind(block) not in _HEADING_KINDS:
            continue
        checked += 1
        if block.id in authored:
            continue
        if (
            cal.kind(before) == "body"
            and block.page - before.page <= 1
            and textnorm.clean(before.text).rstrip().endswith(",")
            and "," in textnorm.clean(block.text)
        ):
            findings.append(Finding(gate="list_lines", key=block.id, page=block.page, block_id=block.id, snippet=LIST_LINE))
    if checked == 0:
        return _report("list_lines", 0, 0, (), "no line of the flow is read as a heading, so there was nothing to check")
    note = (
        f"checked {checked} of {checked} lines read as headings; {len(findings)} follow a block that ends with a comma and hold a comma themselves, "
        "a list's next line read as a heading; not checkable: such a line that holds no comma, or that follows a block ending otherwise"
    )
    return _report("list_lines", checked, checked, findings, note)


STRAY = "lies over a paragraph that breaks off"
"""The snippet of a `strays` finding: its shape, no word of the book."""


def gate_strays(cal: Calibration) -> GateReport:
    """No block of text lies over a whole paragraph that breaks off.

    Where the layout model laid one region over several paragraphs, Docling
    can give that region the last line of each, so the paragraphs break off
    and their ends stand together in a block of their own, often behind the
    heading above them (D125). `extract` now leaves such a region out; a book
    extracted before that keeps the fault until it is extracted again.

    A block of prose is a finding when another one of the same left edge, of
    twenty letters or more, lies wholly within its height, ends above its
    end, and does not end as a sentence does. Keyed by the block's id.

    It cannot see paragraphs that were run together into one block; the note
    says so."""
    per: dict[int, list[Block]] = {}
    for block in cal.flow:
        if cal.kind(block) == "body" and block.label != "table" and block.text.strip():
            per.setdefault(block.page, []).append(block)
    findings = []
    for here in per.values():
        for over in here:
            a = over.bbox
            for block in here:
                b, text = block.bbox, textnorm.clean(block.text).rstrip()
                if (
                    block is not over
                    and len(text) >= 20
                    and text[-1] not in ".!?:;)]\"'\u201d\u2019"
                    and abs(a.x0 - b.x0) < 6
                    and a.top <= b.bottom - 0.9 * (b.bottom - b.top)
                    and b.bottom < a.bottom - 4
                ):
                    findings.append(Finding(gate="strays", key=over.id, page=over.page, block_id=over.id, snippet=STRAY))
                    break
    checked = sum(map(len, per.values()))
    if checked == 0:
        return _report("strays", 0, 0, (), "no prose in the flow, so there was nothing to check")
    note = (
        f"checked {checked} of {checked} blocks of prose; {len(findings)} lie over a paragraph that breaks off and may hold its last line; "
        "not checkable: paragraphs the layout ran together into one block"
    )
    return _report("strays", checked, checked, findings, note)


def _table_rows(block: Block) -> list[str]:
    """The rows of a table block's text that hold anything."""
    return [row for row in block.text.splitlines() if row.strip()]


def name_tables(cal: Calibration) -> dict[str, str]:
    """Block id -> shape, for every table of the flow that opens with a name
    set beside labelled fields (`tables.name_of_fields`) and that no ruling
    names (`cal.name_tables`), in flow order. The shape is structural: rows,
    columns, and how many cells open with a label."""
    found: dict[str, str] = {}
    for block in cal.flow:
        if cal.kind(block) != "table" or block.id in cal.name_tables or tables.name_of_fields(block) is None:
            continue
        rows = _table_rows(block)
        cells = [textnorm.clean(cell) for row in rows for cell in row.split(_CELL_JOIN)]
        labelled = sum(1 for cell in cells[1:] if tables.has_label(cell))
        cols = block.table_shape[1] if block.table_shape is not None else max(len(row.split(_CELL_JOIN)) for row in rows)
        found[block.id] = f"{len(rows)} row(s), {cols} col(s), {labelled} with a label"
    return found


def gate_names(cal: Calibration) -> GateReport:
    """No name of a thing stands as the first cell of a table of its own fields.

    Some books print a thing's name on the line of its fields: a spell's name
    and level over its range and duration. The layout model draws the lot as a
    grid of one to three rows, so the name is a cell of a table and not a
    heading. Nothing opens at it: its heading container is that of whatever
    heading stands above (`containers`), and a table entry made for the block
    alone is named by that heading (`tables.with_tables`).

    Every table of the flow that `tables.name_of_fields` reads so is a
    finding, keyed by its block id, with its shape in place of a snippet. The
    gate lists and repairs nothing. The ruling is an authored `name_table`
    override, written per page once the page is read
    (`profile --names-open`): the table stays a table for every stage and a
    heading container opens at it, called by its first cell. That ends the
    finding, and so does any other authored override, since the block is then
    no table.

    The gate needs no tagging. It cannot see a name in a table that has no
    labelled cell or more than three rows, or a name drawn into one cell with
    a level or a field, since that cell holds a digit or a colon and a line of
    fields under a real heading opens the same way. It cannot tell a name from the first
    words of a line of fields that the layout model cut into cells, and lists
    such a table too; the note says so."""
    short = [
        b
        for b in cal.flow
        if cal.kind(b) == "table"
        and (b.table_shape[0] if b.table_shape is not None else len(_table_rows(b))) <= tables.NAME_TABLE_MAX_ROWS
    ]
    found = name_tables(cal)
    findings = [Finding(gate="names", key=b.id, page=b.page, block_id=b.id, snippet=found[b.id]) for b in short if b.id in found]
    total = len(short)
    if total == 0:
        return _report("names", 0, 0, (), f"no table has {tables.NAME_TABLE_MAX_ROWS} rows or fewer, so there was nothing to check")
    ruled = sum(1 for b in short if b.id in cal.name_tables)
    note = (
        f"checked {total} of {total} table(s) of {tables.NAME_TABLE_MAX_ROWS} rows or fewer; {len(findings)} open with a few words and hold a labelled field "
        f"in another cell, on {len({f.page for f in findings})} page(s): a name drawn into the table of its own fields, so nothing opens at it"
        + (f"; {ruled} more are ruled to open with a name, and a container opens at each" if ruled else "")
        + "; not checkable: whether those few words are a name or the start of a line of fields, "
        "and a name in a table with no labelled cell or with more rows, or in a cell that also holds a digit or a colon"
    )
    return _report("names", total, total, findings, note)


def gate_openings(cal: Calibration, pages: Sequence[VerifiedPage], entries: Sequence[Entry]) -> GateReport:
    """What the build did at each opening the layout shows on a tagged page.

    A cue is a place to look, not a defect: a chapter heading opens nothing,
    and "Example:" belongs inside the definition it illustrates. So this gate
    has no findings and never fails. Its note counts the fates
    (`openings.fates`) and names three kinds of page worth a second look, all
    found without a model:

        a cue held by nothing             something the layout marks was skipped
        a run-in label inside an entry    an entry that opened elsewhere may have
                                          swallowed a neighbour with its own label
        capturable blocks, no definition  the model returned nothing for the page

    `total` is every cue in the book; `checked` is those on tagged pages."""
    tagged = {p.page for p in pages}
    marks = openings.cues(cal)
    total = len(marks)
    if not tagged:
        return _report("openings", total, 0, (), "no page was tagged, so no opening was checked")
    fates = openings.fates(cal, entries, tagged)
    count = Counter(fates.values())
    unheld = {cal.by_id[b].page for b, fate in fates.items() if fate == "none"}
    swallowed = [b for b, fate in fates.items() if fate == "inside" and marks[b] == "label"]
    defined = {p.page for p in pages if p.definitions}
    empty = (tagged & {b.page for b in cal.capturable()}) - defined
    note = (
        f"checked {len(fates)} of {total} openings the layout shows; "
        f"{count['opens']} open an entry, {count['inside']} sit inside an entry opened elsewhere, "
        f"{count['attached']} are attached, {count['none']} are held by nothing"
        f"; pages with a cue held by nothing: {_pages_text(unheld)}"
        f"; pages with a run-in label inside another entry ({len(swallowed)} label(s)): "
        f"{_pages_text(cal.by_id[b].page for b in swallowed)}"
        f"; tagged pages with capturable blocks and no definition: {_pages_text(empty)}"
        "; a cue is a place to look, so this gate reports and never fails"
    )
    return _report("openings", total, len(fates), (), note)


def gate_folios(cal: Calibration) -> GateReport:
    """The profile's `folio_offset` is the one the book prints.

    Every citation names the printed page, from the PDF page and this one
    number, so a wrong one makes every citation wrong by the same amount and
    nothing on any page looks broken. The numbers that stand alone in the top
    and bottom margins are read (`profile.printed_offset`); where they agree
    on another offset than the profile's, the gate fails with one finding.
    Where the book prints no number, or the numbers disagree, it can say
    nothing, and says that."""
    total = len(cal.book.page_sizes)
    offset, agree, numbered = printed_offset(cal.book)
    held = cal.profile.folio_offset
    if offset is None:
        return _report("folios", total, 0, (), f"not checkable: {numbered} of {total} page(s) print a number alone in the margin, and at most {agree} agree on an offset")
    findings = [] if offset == held else [Finding(gate="folios", key="folio_offset", snippet=f"profile {held}, printed {offset}", count=agree)]
    return _report("folios", total, numbered, findings, f"{agree} of the {numbered} page(s) that print a number say the offset is {offset}; the profile says {held}; not checkable: {total - numbered} page(s) that print none")


def run_gates(
    cal: Calibration,
    pages: Sequence[VerifiedPage],
    entries: Sequence[Entry],
    instances: Sequence[Instance],
) -> tuple[GateReport, ...]:
    """Every gate, in `GATE_ORDER`.

    `pages` says which pages were tagged, and the residue and openings gates read it:
    a block is checked for capture only on a page that has a `VerifiedPage`
    here. A page that was requested and whose response failed belongs in
    `pages` as a `VerifiedPage` with no claims, so its blocks stay checked;
    see `gate_residue`. The other gates are answered from the calibration,
    the entries, and the instances; the glyphs, repeats, labels, names and
    folios gates from the calibration alone.
    """
    return (
        gate_start(cal, entries),
        gate_stop(cal, entries),
        gate_residue(cal, pages, entries, instances),
        gate_overlap(cal, entries),
        gate_coherence(cal, entries, instances),
        gate_tables(cal, entries),
        gate_glyphs(cal),
        gate_repeats(cal),
        gate_labels(cal),
        gate_list_lines(cal),
        gate_strays(cal),
        gate_splits(cal),
        gate_names(cal),
        gate_folios(cal),
        gate_openings(cal, pages, entries),
    )


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------


def _ledger_keys(finding: Finding) -> tuple[str, ...]:
    """The keys the ledger knows a finding by: the block ids folded into it
    when it has `members`, else its own key. A folded class is therefore
    stored copy by copy, never as its 'fold:' key."""
    return finding.members or (finding.key,)


def _findings(reports: Iterable[GateReport]) -> dict[str, list[Finding]]:
    """gate -> findings, for every gate that has a report. A gate with a
    report and no findings maps to an empty list; a gate that was not run is
    absent, and nothing may be concluded about it."""
    found: dict[str, list[Finding]] = {}
    for report in reports:
        found.setdefault(report.gate, []).extend(report.findings)
    return found


def check_ledger(reports: Sequence[GateReport], ledger: Ledger) -> LedgerCheck:
    """Compare gate findings against the ledger.

    A finding is compared by its ledger keys: the block ids in its `members`
    when it folds several blocks, else its `key`. It is new when any ledger
    key is neither listed under its gate in `ledger.known` nor equal to a
    `Waiver.key` of that gate. A waiver on the finding's own `key`, a 'fold:'
    key included, waives the whole finding, whatever its members are and
    however many it gains.

    `ok` only when no finding is new. `new` holds the new findings, sorted by
    gate, page, then key. A folded finding appears once, with `members` cut
    to the block ids the ledger does not name; its `count`, page, and snippet
    still describe the whole class. `fixed` holds, per gate, the known keys
    that no current finding carries as a ledger key; it is given only for
    gates that have a report, because a gate that was not run has not shown
    anything fixed.

    So one copy of a folded class going away is a fixed key and passes, the
    survivor of a class that no longer folds is still known by its block id,
    and a copy on a new page is a new finding. A 'fold:' key stored as known
    by an older ledger names no ledger key any more: it reads as fixed and
    the class's members read as new, once.

    A waiver names its gate and covers only that gate's finding of that key.
    """
    waived = {(w.gate, w.key) for w in ledger.waivers}
    new: list[Finding] = []
    for report in reports:
        gate = report.gate
        known = set(ledger.known.get(gate, ()))
        for finding in report.findings:
            if (gate, finding.key) in waived:
                continue
            unnamed = tuple(k for k in _ledger_keys(finding) if k not in known and (gate, k) not in waived)
            if not unnamed:
                continue
            new.append(finding.model_copy(update={"members": unnamed}) if finding.members else finding)
    new.sort(key=lambda f: (f.gate, *_sort_key(f)))

    found = _findings(reports)
    fixed: dict[str, tuple[str, ...]] = {}
    for gate in sorted(ledger.known):
        if gate not in found:
            continue
        carried = {k for finding in found[gate] for k in _ledger_keys(finding)}
        gone = tuple(sorted(set(ledger.known[gate]) - carried))
        if gone:
            fixed[gate] = gone
    return LedgerCheck(ok=not new, new=tuple(new), fixed=fixed)


def ratchet(reports: Sequence[GateReport], ledger: Ledger) -> Ledger:
    """The ledger rewritten from the current findings.

    For every gate that has a report, `known` becomes exactly the ledger keys
    of the findings found now (a folded finding's `members`, else the
    finding's `key`), sorted. A finding whose own `key` a waiver covers
    contributes nothing, and a ledger key a waiver covers is left out, so
    deleting a waiver exposes its defect again. Fixed keys therefore drop
    out, and an empty ledger is initialized. A gate with no report keeps its
    known keys: a gate that was not run cannot ratchet. Every other field of
    the ledger, `extraction` and the waivers included, is returned unchanged.

    Growth is the caller's decision, not this function's. The result also
    names findings that `check_ledger` reports as new, so saving it accepts
    them as known. Call `check_ledger` first; when it is not `ok`, save the
    ratcheted ledger only on an explicit decision to accept the new defects.
    When it is `ok`, the result can only be equal or smaller and is safe to
    save.
    """
    found = _findings(reports)
    known: dict[str, tuple[str, ...]] = {}
    for gate in sorted(set(ledger.known) | set(found)):
        if gate not in found:
            known[gate] = tuple(sorted(set(ledger.known[gate])))
            continue
        waived = {w.key for w in ledger.waivers if w.gate == gate}
        keys: set[str] = set()
        for finding in found[gate]:
            if finding.key not in waived:
                keys.update(k for k in _ledger_keys(finding) if k not in waived)
        known[gate] = tuple(sorted(keys))
    return ledger.model_copy(update={"known": known})
