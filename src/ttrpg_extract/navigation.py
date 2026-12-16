"""The book's own navigation matched to its blocks.

A book says where its parts are three ways: its contents page, the PDF's
bookmarks, and its index. Each is read here from what the PDF itself holds
(the stream's links, bookmarks and page labels, D128) and from the
extraction, and matched to the blocks; no model is asked.

- Contents: each entry is a title and a page. From the most certain source
  down: a link on a contents page (its box covers the entry's line, and the
  PDF says the page it goes to); a bookmark (title, level, page); and on a
  contents page with no links, the lines read as "title ... folio". An entry
  is matched to a heading of the flow on its page, the next or the one
  before, by the heading's letters and digits being the title's, or holding
  them, or held by them. One
  that matches none is counted with why. Both ways are accounted: the
  headings no entry names are counted too.
- Index: each reference is a term and a page: from a link on an index page
  (the term is the words before it on its line, in its column), or from the
  index's text read as "term folio, folio-folio". The blocks of that page
  that hold the term are named, as printed, turned about at its comma
  ("Vorl, Grey" as "Grey Vorl"), or by its head word. Every match is of
  whole words (`textnorm.holds_words`): "gate" is not in "investigate".

The contents and index pages are those the book's outline calls so
(`outline.unread`). The record holds titles and terms, the book's words, and
is written under the data directory; `render` reports counts and ids only.
"""

from __future__ import annotations

import bisect
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from . import textnorm
from .calibration import Calibration
from .models import Block

VERSION = 1
HEADING_KINDS = ("heading", "section_heading")
FOLIO = r"\d{1,4}(?:\s*[-–—]\s*\d{1,4})?"
_REFS = re.compile(rf"(?P<term>[^\d]*?[^\W\d_][^\d]*?)[\s,.:;]*(?P<refs>{FOLIO}(?:\s*,\s*{FOLIO})*)(?=\s|$|[;.])")
_LEADERS = re.compile(r"(?:\s*[.·…_]\s*){2,}")
_EDGES = " \t\n,.;:·…_-–—|"
LINE = 2.0
"""Runs whose middles lie this close (points) stand on one line."""
CARRY = 60.0
"""A link over a further folio on the line, no farther than this (points) from the link before it, has that link's words."""


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def title(text: str) -> str:
    """An entry's words without its leaders, its folios, a table's cell
    marks, and unreadable characters."""
    text = _LEADERS.sub(" ", textnorm.readable(text).replace("|", " "))
    text = re.sub(rf"(?:\s|^)(?:{FOLIO})(?:\s*,\s*{FOLIO})*\s*$", "", text.strip(_EDGES))
    return " ".join(text.split()).strip(_EDGES)


def key(text: str) -> str:
    """Letters and digits only, folded, "&" read as "and": "0-Level" and "0 Level" are one."""
    return re.sub(r"[\W_]", "", textnorm.fold(text.replace("&", " and ")))


SEE = re.compile(r"\bsee\b", re.IGNORECASE)


def entries(text: str) -> list[tuple[str, tuple[int, ...]]]:
    """(term, folios) for each "term folio, folio-folio" in an index's or a
    contents page's text; a range gives its first folio."""
    out = []
    for m in _REFS.finditer(_LEADERS.sub(" ", textnorm.readable(text))):
        term = title(m["term"])
        if term and any(c.isalpha() for c in term):
            out.append((term, tuple(int(re.split(r"\D+", f.strip())[0]) for f in m["refs"].split(","))))
    return out


GAP = 40.0
"""Words more than this far (points) from the next word of the line belong to another entry: a column, or an index's letter."""
SKIP_GAP = 80.0
"""How far a link's own folios and a table index's figures may stand from one another."""


def _numeric(text: str) -> bool:
    """A folio, or a figure of a table index's row ("2", "1 hp", "(1d4)", "¼")."""
    return bool(re.search(r"[\d¼½¾]", text)) and sum(c.isalpha() for c in text) <= 2


def _before(runs: Sequence[Sequence], box: Sequence[float]) -> str:
    """The words of an entry whose link is `box`: on the link's one line,
    walking left from its right edge past the folio, the entry's other
    folios and any figures and leaders (but not across a gap of more than
    `SKIP_GAP` between them, which is another column's), then taking words
    until the folio of the entry before, a word farther than `GAP` from the
    last one taken, or the line's start."""
    x0, top, x1, bottom = box[:4]
    middle = (top + bottom) / 2
    near = [r for r in runs if (r[0] + r[2]) / 2 <= x1 + 1 and top - 1 <= (r[1] + r[3]) / 2 <= bottom + 1]
    if not near:
        return ""
    y = min(((r[1] + r[3]) / 2 for r in near), key=lambda v: abs(v - middle))
    line = sorted((r for r in near if abs((r[1] + r[3]) / 2 - y) <= LINE), key=lambda r: r[0])
    taken: list[str] = []
    edge = x1
    for r in reversed(line):
        text = textnorm.readable(r[4]).strip()
        if not any(c.isalnum() for c in text):
            continue
        if not taken:
            if _numeric(text):
                if r[2] < x0 and edge - r[2] > SKIP_GAP:
                    break
                edge = r[0]
                continue
            taken.append(text)
            edge = r[0]
            continue
        if edge - r[2] > GAP or _numeric(text):
            break
        taken.append(text)
        edge = r[0]
    return " ".join(reversed(taken))


def _line(runs: Sequence[Sequence], box: Sequence[float], left: float) -> str:
    """The words on the line of `box`, from `left` to the box's right edge: a
    contents entry's whole title, figures and all ("Chapter 3: Spells")."""
    x0, top, x1, bottom = box[:4]
    middle = (top + bottom) / 2
    near = [r for r in runs if left - 1 <= (r[0] + r[2]) / 2 <= x1 + 1 and top - 1 <= (r[1] + r[3]) / 2 <= bottom + 1]
    if not near:
        return ""
    y = min(((r[1] + r[3]) / 2 for r in near), key=lambda v: abs(v - middle))
    return " ".join(textnorm.readable(r[4]).strip() for r in sorted((r for r in near if abs((r[1] + r[3]) / 2 - y) <= LINE), key=lambda r: r[0]))


def _contents_links(page: Mapping) -> list[tuple[str, int]]:
    """(the words of the link's line in its column, the page it goes to) for each link of a contents page."""
    inner = [link for link in page.get("links", ()) if link[4]]
    out = []
    for link in inner:
        left = max((o[2] for o in inner if o[2] < link[0] - LINE), default=0.0)
        out.append((_line(page["text"], link, left), int(link[4])))
    return out


def _links(page: Mapping) -> list[tuple[str, int]]:
    """(the words of the link's entry, the page it goes to) for each link of a
    page that goes to a page of the book, in reading order (`_before`). A
    link over a second folio of the same term ("Vorl, Grey 9, 22") has only
    the first folio before it, and takes the words of the link before it on
    the line."""
    inner = sorted((link for link in page.get("links", ()) if link[4]), key=lambda l: (round((l[1] + l[3]) / 2 / LINE), l[0]))
    out: list[tuple[str, int]] = []
    for k, link in enumerate(inner):
        words = _before(page["text"], link)
        if not any(c.isalpha() for c in title(words)):
            middle = (link[1] + link[3]) / 2
            before = [(o, w) for o, (w, _) in zip(inner[:k], out) if abs((o[1] + o[3]) / 2 - middle) <= LINE and 0 <= link[0] - o[2] <= CARRY]
            if before:
                words = before[-1][1]
        out.append((words, int(link[4])))
    return out


def entry_term(words: str) -> str:
    """An index entry's term: its words before the figures a table index sets
    after it ("Vorl, Grey 2 20 hp" is "Vorl, Grey"). A figure inside the term
    ("Vorl, Grey 33% Tumbling") stays, since words follow it."""
    tokens = title(words).split()
    for k in range(1, len(tokens)):
        if _numeric(tokens[k]) and all(_numeric(t) or sum(c.isalpha() for c in t) <= 2 for t in tokens[k:]):
            return " ".join(tokens[:k]).strip(_EDGES)
    return " ".join(tokens).strip(_EDGES)


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


def _same(words: str, heading: str) -> str | None:
    a, b = key(words), key(heading)
    if not a or not b:
        return None
    if a == b:
        return "same"
    if min(len(a), len(b)) >= 4 and (textnorm.holds_words(heading, words) or textnorm.holds_words(words, heading)):
        return "within"
    return None


def _heading(heads: Mapping[int, Sequence[Block]], words: str, page: int, alone: Mapping[str, str | None]) -> tuple[str | None, str]:
    """(the heading's id, how) for an entry, or (None, why). An entry whose
    page holds no such heading takes the one heading of the whole book whose
    letters are the title's, if there is exactly one: a bookmark can go to
    the wrong page."""
    if not key(words):
        return None, "no words"
    near = (page, page + 1, page - 1)
    for p in near:
        for want in ("same", "within"):
            for h in heads.get(p, ()):
                if _same(words, h.text) == want:
                    return h.id, want + ("" if p == page else ", next page" if p > page else ", page before")
    if alone.get(key(words)):
        return alone[key(words)], "same, elsewhere in the book"
    if not any(heads.get(p) for p in near):
        return None, "no heading on the page or beside it"
    return None, "no heading there reads like it"


def _holders(blocks: Sequence[Block], term: str) -> tuple[list[str], str]:
    """The ids of the blocks that hold `term`, and how it was found."""
    tries = [("as printed", term)]
    if "," in term:
        head, _, rest = term.partition(",")
        tries += [("turned about", f"{rest.strip()} {head.strip()}"), ("head word", head.strip())]
    held = [(b.id, textnorm.keyed(b.text)) for b in blocks]
    for how, words in tries:
        want = textnorm.keyed(words)
        found = [i for i, text in held if textnorm.holds_words(text, want)]
        if found:
            return found, how
    return [], "not on the page"


# --------------------------------------------------------------------------
# Making
# --------------------------------------------------------------------------


def make(cal: Calibration, stream: Path | None, unread: Mapping[str, str] | None) -> dict:
    """The book's contents, bookmarks and index, each matched to its blocks."""
    document = json.loads((stream / "document.json").read_text(encoding="utf-8")) if stream and (stream / "document.json").is_file() else None
    total = cal.book.fingerprint.page_count or max((b.page for b in cal.book.blocks), default=0)
    labels = {str(v).strip(): int(k) for k, v in (document or {}).get("labels", {}).items()}

    def page_of(folio: int) -> int | None:
        page = labels.get(str(folio), folio + cal.profile.folio_offset)
        return page if 1 <= page <= total else None

    def stream_page(n: int) -> dict:
        path = stream / f"page-{n:04d}.json" if stream else None
        return json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {"text": [], "links": []}

    heads: dict[int, list[Block]] = defaultdict(list)
    for b in cal.flow:
        if cal.kind(b) in HEADING_KINDS:
            heads[b.page].append(b)
    alone: dict[str, str | None] = {}  # a heading's letters -> its id, or None when two headings share them
    for hs in heads.values():
        for h in hs:
            alone[key(h.text)] = None if key(h.text) in alone else h.id
    by_page: dict[int, list[Block]] = defaultdict(list)
    for b in cal.flow:
        for p in {s.page for s in b.spans}:
            by_page[p].append(b)
    kinds = dict(unread or {})
    contents_pages = sorted({cal.by_id[i].page for i, k in kinds.items() if k == "contents" and i in cal.by_id})
    index_pages = sorted({cal.by_id[i].page for i, k in kinds.items() if k == "index" and i in cal.by_id})

    contents: list[dict] = []
    seen: set[tuple] = set()

    def entry(source: str, words: str, page: int | None, level: int | None = None, folio: int | None = None) -> None:
        mark = (source, key(words), page)
        if mark in seen:
            return
        seen.add(mark)
        row: dict = {"source": source, "title": words, "page": page}
        if level is not None:
            row["level"] = level
        if folio is not None:
            row["folio"] = folio
        if page is None:
            row["why"] = "a page the book does not have"
        else:
            found, how = _heading(heads, words, page, alone)
            row.update({"heading": found, "how": how} if found else {"why": how})
        contents.append(row)

    for n in contents_pages:
        links = _contents_links(stream_page(n))
        for words, to in links:
            entry("link", title(words), to if 1 <= to <= total else None)
        if not links:
            for b in by_page[n]:
                if b.id in kinds and kinds[b.id] == "contents" and cal.kind(b) not in HEADING_KINDS:
                    for words, folios in entries(b.text):
                        entry("line", words, page_of(folios[-1]), folio=folios[-1])
    for mark in (document or {}).get("bookmarks", ()):
        entry("bookmark", title(mark["title"]), mark["page"], level=mark["level"])

    index: list[dict] = []
    known: set[tuple] = set()
    dropped: Counter[str] = Counter()

    def ref(source: str, term: str, page: int | None, folio: int | None = None) -> None:
        mark = (key(term), page)
        if not term or not key(term):
            dropped["a link with no words on its line"] += 1
            return
        if mark in known:
            dropped["the same term and page again"] += 1
            return
        known.add(mark)
        row: dict = {"source": source, "term": term, "page": page}
        if folio is not None:
            row["folio"] = folio
        if SEE.search(term):
            row["why"] = "a cross-reference: its page is another term's"
        elif page is None:
            row["why"] = "a page the book does not have"
        else:
            found, how = _holders([b for b in by_page[page] if kinds.get(b.id) != "index"], term)
            row.update({"blocks": found, "how": how} if found else {"why": how})
        index.append(row)

    for n in index_pages:
        links = _links(stream_page(n))
        for words, to in links:
            ref("link", entry_term(words), to if 1 <= to <= total else None)
        if not links:
            for b in by_page[n]:
                if kinds.get(b.id) == "index":
                    for term, folios in entries(b.text):
                        for folio in folios:
                            ref("line", term, page_of(folio), folio)

    named = {row["heading"] for row in contents if row.get("heading")}
    flow_heads = [b.id for b in cal.flow if cal.kind(b) in HEADING_KINDS and kinds.get(b.id) not in ("contents", "index")]
    return {
        "version": VERSION,
        "book": cal.book.book,
        "extraction": cal.book.extraction_id,
        "contents_pages": contents_pages,
        "index_pages": index_pages,
        "stream": document is not None,
        "contents": contents,
        "index": index,
        "headings": len(flow_heads),
        "headings_named": sum(1 for h in flow_heads if h in named),
        "headings_not_named": [h for h in flow_heads if h not in named],
        "index_dropped": dict(dropped),
    }


def sections(cal: Calibration, made: Mapping | None, bookmarks: Sequence[Mapping] | None = None) -> dict[str, tuple[str, ...]]:
    """Each block of the flow's bookmark titles, outermost first (D142).

    `bookmarks` are the PDF's own, every one in the book's order (the
    stream's `document.json`); without them, those of the contents record,
    where two of one title on one page are one. A bookmark starts at the
    heading the contents record matched to it (by its title and page), or,
    when none was, on its page at the first heading after the bookmark
    before it, else where that one starts or at the page's first block. A
    book may keep lists beside its outline (its tables, its classes, A to
    Z) whose bookmarks point back into the chapters: only the longest run of
    bookmarks, in the book's order, whose places never go back is read as
    the outline, and a bookmark out of it gives no section. A bookmark holds
    the flow from its start to the next one of its level or a higher one (a
    smaller number). A book with no bookmark gives none. The layout's
    containers nest one level only; the bookmarks nest as the book's makers
    set them."""
    rows = [r for r in (made or {}).get("contents", ()) if r.get("source") == "bookmark"]
    matched = {(key(str(r.get("title", ""))), r.get("page")): r["heading"] for r in rows if r.get("heading") in cal.by_id}
    marks = [(m.get("level"), title(str(m.get("title", ""))), m.get("page")) for m in bookmarks] if bookmarks is not None else [
        (r.get("level"), str(r.get("title", "")), r.get("page")) for r in rows]
    flow = list(cal.flow)
    where = {b.id: i for i, b in enumerate(flow)}
    first: dict[int, int] = {}
    for i, block in enumerate(flow):
        first.setdefault(block.spans[0].page, i)
    placed: list[tuple[int, int, str, int]] = []  # (order, level, title, place in the flow)
    last = -1
    for n, (level, words, page) in enumerate(marks):
        if not isinstance(level, int):
            continue
        heading = matched.get((key(words), page))
        if heading in where:
            at = where[heading]
        elif page in first:
            at = max(first[page], last)
            at = next((i for i in range(at + 1, len(flow)) if flow[i].spans[0].page == page and cal.kind(flow[i]) in HEADING_KINDS),
                      at if flow[at].spans[0].page == page else first[page])
        else:
            continue
        last = at
        placed.append((n, level, " ".join(words.split()), at))
    starts: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for n, level, words, at in _forward(placed):
        starts[at].append((level, n, words))
    if not starts:
        return {}
    out: dict[str, tuple[str, ...]] = {}
    held: list[tuple[int, str]] = []
    for i, block in enumerate(flow):
        for level, _, words in sorted(starts.get(i, ())):
            while held and held[-1][0] >= level:
                held.pop()
            held.append((level, words))
        out[block.id] = tuple(w for _, w in held)
    return out


def _forward(placed: Sequence[tuple[int, int, str, int]]) -> list[tuple[int, int, str, int]]:
    """The longest run of `placed`, in its order, whose places (the last
    item) never go back; of runs as long, the one the earliest places end."""
    tails: list[int] = []
    ends: list[int] = []
    back: list[int | None] = []
    for i, item in enumerate(placed):
        k = bisect.bisect_right(tails, item[3])
        back.append(ends[k - 1] if k else None)
        if k == len(tails):
            tails.append(item[3])
            ends.append(i)
        else:
            tails[k], ends[k] = item[3], i
    run, i = [], ends[-1] if ends else None
    while i is not None:
        run.append(placed[i])
        i = back[i]
    return run[::-1]


def bookmarks_of(stream: Path) -> list[dict] | None:
    """The PDF's bookmarks in the book's order, from the stream's document
    record; None when the book has no stream."""
    found = stream / "document.json"
    return list(json.loads(found.read_text(encoding="utf-8")).get("bookmarks", ())) if found.is_file() else None


def render(made: Mapping) -> str:
    """What was matched and what was not: counts and ids, no words of the book."""
    c, x = made["contents"], made["index"]
    by = Counter(r["source"] for r in c)
    hit = Counter(r["how"] for r in c if r.get("heading"))
    miss = Counter(r["why"] for r in c if not r.get("heading"))
    held = Counter(r["how"] for r in x if r.get("blocks"))
    lost = Counter(r["why"] for r in x if not r.get("blocks"))
    terms = len({key(r["term"]) for r in x})
    first = made["headings_not_named"][:1]
    return "\n".join([
        f"navigation  {made['book']}: contents pages {_ranges(made['contents_pages']) or 'none found'}; index pages {_ranges(made['index_pages']) or 'none found'}"
        + ("" if made["stream"] else "; no stream: no links, bookmarks or page labels"),
        f"contents    {len(c)} entr(y/ies): {by['link']} from links on contents pages, {by['bookmark']} bookmark(s), {by['line']} from contents lines; "
        + f"{sum(hit.values())} name a heading on their page or the next ({_counts(hit)}); {sum(miss.values())} do not ({_counts(miss) or 'none'})",
        f"headings    {made['headings_named']} of {made['headings']} heading(s) of the flow named by the contents or a bookmark"
        + (f"; first not named: {first[0]}" if first else ""),
        f"index       {len(x)} reference(s) to {terms} term(s): {sum(1 for r in x if r['source'] == 'link')} from links, {sum(1 for r in x if r['source'] == 'line')} from index lines; "
        + f"{sum(held.values())} found in a block of their page ({_counts(held) or 'none'}); {sum(lost.values())} not ({_counts(lost) or 'none'})"
        + (f"; first not found: page {lost_first['page']}" if (lost_first := next((r for r in x if not r.get("blocks") and r["page"]), None)) else "")
        + (f"; dropped: {_counts(Counter(made.get('index_dropped', {})))}" if made.get("index_dropped") else ""),
    ])


def _counts(c: Counter) -> str:
    return ", ".join(f"{n} {k}" for k, n in c.most_common())


def _ranges(pages: Sequence[int]) -> str:
    out, run = [], []
    for p in pages:
        if run and p != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(p)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)
