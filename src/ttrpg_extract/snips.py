"""Rule snips: a table that locates each rule passage, value and keyword of
one book or several, a line each (D141).

Made from each book's tag store (`tagstore`), as the source step wrote it,
and from its extraction; no model is asked and no store is made again. A
store made from another extraction is refused. Rows, by `what`:

- `prose`: a block, or sentences of one, the sorting run read as a rule.
- `keyword`: a term printed in a block: one the book registers by count, or
  one a rule-part run located (`rule` and `rule-model` `term`).
- `value`, `limit`, `condition`, `effect`, `qualification`, `aside`,
  `reference`: a part of a rule on a span of a block, read from notation by
  the local reader or located by a rule-part run.
- `amount`: an amount a tie run located, with the words it is an amount of
  (`of`) and those it holds under (`under`).
- `definition`, or the entry's own kind (`table`, ...): a block the entry
  tagger read as where something is defined.

One span that both the local reader and a run read is one row, with both
checks (`check`: each store's check, and `k of n` where more than one run
was shown the place) and both runs (`source`). Every row repeats where it
is: the book and its name, the extraction, the page and its folio, the
headings over the block (its bookmarks where the book has them,
`navigation.sections`, else the layout's `containers`), the block, the span as offsets into
`textnorm.clean` of the block's text, and the block's box on its first page
(top-origin points: the block's box, not the span's). `passage` and
`reader` say what the sorting run read the block, or the row's sentences,
as, and who may read it (`unread` where it read nothing). `terms` lists the
keywords printed in the same block. A keyword's `basis` is `defined` where it
opens a block the entry tagger read as a definition ("Gribble Wall: ..."),
`index` where the book's index names the term on that block (turned at its
comma, its last word singular), and `first` at its first printing in the
book; a first printing is not a definition.

Text is the extraction's, cut at the span, with each run of white space
made one space, so every row is one line. A prose row of sentences is cut
from the line the sorting run was shown (`srd.line_of`), the text its
sentence numbers count in. The table is written under the data directory
only; `render` prints counts.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import containers, navigation, paths, ruleparts, srd, store, tagstore, textnorm
from .calibration import Calibration

COLUMNS = (
    "book", "name", "extraction", "page", "folio", "section", "block", "sentences", "start", "end",
    "x0", "top", "x1", "bottom", "what", "text", "of", "under", "basis", "passage", "reader", "terms", "check", "source",
)
PARTS = {"term": "keyword"}
"""A span family's value, by the name a row gives it where it differs."""
ENTRY = {"mechanic": "definition"}
UNREAD = "unread"
OPENS = 2
"""A keyword that starts this many characters or fewer into a block opens it."""


@dataclass
class Book:
    alias: str
    name: str
    cal: Calibration
    items: tuple[tagstore.Item, ...]
    navigation: Mapping | None = None
    sections: Mapping[str, Sequence[str]] | None = None  # `navigation.sections`, from the PDF's bookmarks


@dataclass
class Made:
    rows: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)  # "book: what" -> rows, "book: dropped why" -> spans


def load(root: Path, alias: str, cal: Calibration) -> tuple[tuple[tagstore.Item, ...] | None, str]:
    """(the book's stored items, a note), or (None, why) when its tag store is
    missing or was made from another extraction."""
    home = paths.tagstore_dir(root, alias)
    if not (home / "tags.jsonl").exists() or not (home / "runs.jsonl").exists():
        return None, "its tag store is not made yet: it is made with the source document"
    runs = list(store.read_jsonl(home / "runs.jsonl", tagstore.Run))
    tags = list(store.read_jsonl(home / "tags.jsonl", tagstore.Tag))
    if ({t.extraction for t in tags} | {r.extraction for r in runs}) - {cal.book.extraction_id}:
        return None, "its tag store was made from another extraction; make its source document again"
    return tagstore.items(tagstore.Gathered(runs=runs, tags=tags)), f"{len(tags)} tags of {len(runs)} runs"


def flat(text: str) -> str:
    """One line: each run of white space one space."""
    return " ".join(text.split())


def _sections(cal: Calibration, marks: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
    """Each block's headings, outermost first, joined by ' > ': its bookmarks
    where the book has them (they nest as deep as the book does), else the
    layout's headings (one level)."""
    marks = marks or {}
    return {block: " > ".join(h[:120] for h in (marks.get(block) or over)) for block, over in containers.headings_over(cal).items()}


def _term_key(term: str) -> str:
    """A term as an index prints it and as a page prints it, read alike: turned
    at its comma ("Walls, Gribble" is "Gribble Walls"), its last word singular,
    letters and digits only (`navigation.key`)."""
    head, _, tail = navigation.entry_term(term).partition(",")
    words = (f"{tail} {head}" if tail.strip() else head).split()
    return navigation.key(" ".join([*words[:-1], ruleparts._singular(words[-1])])) if words else ""


def _checked(found: Iterable[tagstore.Item]) -> tuple[str, str]:
    """(the checks, the runs) of the items one row stands for."""
    found = list(found)
    checks = sorted({i.check + (f" {i.k}of{i.n}" if i.n > 1 else "") for i in found})
    return "; ".join(checks), "; ".join(sorted({r for i in found for r in i.runs}))


def rows(book: Book) -> Made:
    """The table's rows of one book, in reading order."""
    cal, made = book.cal, Made()
    extraction = cal.book.extraction_id  # worked out from the whole book each time it is read: once here
    sections = _sections(cal, book.sections)
    clean: dict[str, str] = {}

    def text_of(block: str) -> str:
        if block not in clean:
            clean[block] = textnorm.clean(cal.by_id[block].text)
        return clean[block]

    kinds: dict[str, dict[tuple[int, ...], str]] = defaultdict(dict)
    readers: dict[str, dict[tuple[int, ...], str]] = defaultdict(dict)
    for i in book.items:
        if i.family == tagstore.PASSAGE:
            kinds[i.block][i.sentences] = i.value
        elif i.family == tagstore.READER:
            readers[i.block][i.sentences] = i.value

    def passage(block: str, sentences: tuple[int, ...] = ()) -> tuple[str, str]:
        read = kinds.get(block)
        if not read:
            return UNREAD, ""
        if sentences in read:
            return read[sentences], readers[block].get(sentences, "anyone")
        return "|".join(sorted(set(read.values()))), "|".join(sorted({readers[block].get(s, "anyone") for s in read}))

    def where(block: str) -> dict:
        b = cal.by_id[block]
        span = b.spans[0]
        return {
            "book": book.alias, "name": book.name, "extraction": extraction, "page": span.page, "folio": cal.folio(span.page),
            "section": sections.get(block, ""), "block": block, "x0": round(span.bbox.x0, 1), "top": round(span.bbox.top, 1),
            "x1": round(span.bbox.x1, 1), "bottom": round(span.bbox.bottom, 1),
        }

    out: list[tuple[tuple, dict]] = []
    # Parts of rules and amounts: one row a span, the stores that read it together.
    spans: dict[tuple[str, tuple[int, int], str], list[tagstore.Item]] = defaultdict(list)
    ends: dict[tuple[str, tuple[int, int], str], list[tagstore.Item]] = defaultdict(list)  # (block, amount span, of|under)
    for i in book.items:
        if i.family not in tagstore.SPAN_FAMILIES or i.span is None or i.block not in cal.by_id:
            continue
        if i.family == tagstore.TIE_MODEL and i.value != "amount":
            if i.to is not None:
                ends[(i.block, i.to, i.value)].append(i)
            continue
        spans[(i.block, i.span, PARTS.get(i.value, i.value))].append(i)
    terms: dict[str, set[str]] = defaultdict(set)
    for (block, (a, b), what), found in spans.items():
        whole = text_of(block)
        if not 0 <= a < b <= len(whole):
            made.counts[f"{book.alias}: dropped, a span outside its block"] += 1
            continue
        if what == "keyword":
            terms[block].add(flat(whole[a:b]))
    for (block, (a, b), what), found in spans.items():
        whole = text_of(block)
        if not 0 <= a < b <= len(whole):
            continue

        def joined(end: str) -> str:
            words = []
            for e in ends.get((block, (a, b), end), ()):
                if e.span is not None and 0 <= e.span[0] < e.span[1] <= len(whole):
                    words.append(flat(whole[e.span[0]:e.span[1]]))
                else:
                    made.counts[f"{book.alias}: dropped, a tie's end outside its block"] += 1
            return " / ".join(dict.fromkeys(words))

        kind, reader = passage(block)
        check, source = _checked(found)
        row = {**where(block), "sentences": "", "start": a, "end": b, "what": what, "text": flat(whole[a:b]),
               "of": joined("of") if what == "amount" else "", "under": joined("under") if what == "amount" else "", "basis": "",
               "passage": kind, "reader": reader, "terms": "; ".join(sorted(terms[block], key=str.casefold)), "check": check, "source": source}
        out.append(((cal.by_id[block].order, a, b, what), row))
    # What the sorting run read as a rule: the block, or its sentences.
    for i in book.items:
        if i.family != tagstore.PASSAGE or i.value != "rule" or i.block not in cal.by_id:
            continue
        block = cal.by_id[i.block]
        if i.sentences and block.label != "table":
            line = srd.line_of(cal, block)[0]
            cut = srd.sentences(line)
            words = " ".join(line[slice(*cut[n - 1])] for n in i.sentences if 0 < n <= len(cut))
        else:
            words = text_of(i.block)
        kind, reader = passage(i.block, i.sentences)
        check, source = _checked([i])
        row = {**where(i.block), "sentences": ",".join(map(str, i.sentences)), "start": "", "end": "", "what": "prose", "text": flat(words),
               "of": "", "under": "", "basis": "", "passage": kind, "reader": reader, "terms": "; ".join(sorted(terms[i.block], key=str.casefold)), "check": check, "source": source}
        out.append(((block.order, -1, i.sentences[0] if i.sentences else 0, "prose"), row))
    # Where the entry tagger read something as defined.
    defined: set[str] = set()
    for i in book.items:
        if i.family != "entry" or i.block not in cal.by_id:
            continue
        defined.add(i.block)
        kind, reader = passage(i.block)
        check, source = _checked([i])
        row = {**where(i.block), "sentences": "", "start": "", "end": "", "what": ENTRY.get(i.value, i.value), "text": flat(text_of(i.block)),
               "of": "", "under": "", "basis": "", "passage": kind, "reader": reader, "terms": "; ".join(sorted(terms[i.block], key=str.casefold)), "check": check, "source": source}
        out.append(((cal.by_id[i.block].order, -2, 0, "definition"), row))
    out.sort(key=lambda r: r[0])
    # A keyword's basis.
    indexed = {(_term_key(r.get("term", "")), b) for r in (book.navigation or {}).get("index", ()) for b in r.get("blocks", ())}
    seen: set[str] = set()
    for _, row in out:
        if row["what"] != "keyword":
            continue
        word, basis = _term_key(row["text"]), []
        if row["block"] in defined and int(row["start"]) <= OPENS:
            basis.append("defined")
        if (word, row["block"]) in indexed:
            basis.append("index")
        if word not in seen:
            seen.add(word)
            basis.append("first")
        row["basis"] = "|".join(basis)
    made.rows = [row for _, row in out]
    made.counts.update(Counter(f"{book.alias}: {row['what']}" for row in made.rows))
    return made


def write(found: Sequence[dict], csv_path: Path, jsonl_path: Path) -> None:
    """The same rows as CSV and as JSON lines: one line a row in each."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        out = csv.DictWriter(fh, COLUMNS, lineterminator="\n")
        out.writeheader()
        out.writerows(found)
    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in found:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def render(made: Made) -> str:
    """Counts only."""
    by_book: dict[str, list[str]] = defaultdict(list)
    for key, n in sorted(made.counts.items()):
        book, what = key.split(": ", 1)
        by_book[book].append(f"{n} {what}")
    return "\n".join(f"{book:<12} {', '.join(parts)}" for book, parts in by_book.items()) + f"\nrows        {len(made.rows)}"
