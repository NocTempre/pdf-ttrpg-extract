"""The tag store: every classification stored for a book, one record per tag,
each with the run it came from and the check it passed (owner's ruling D102).

Under R2-E every run is stored, and each output names the checks it accepts;
nothing here decides what an output prints. Four stores are read, each by an
adapter, and each gives its tags the check that store can stand behind:

- **The entry tagger's runs** (`tags/<version>/`, and local runs under it):
  a definition's kind (family `entry`) and a block's role (family `role`).
  One model run; every id was one the request held and every quote was found
  again (`verify`). The runs name no extraction, so each stored request's
  blocks are compared with the extraction's blocks of the same ids, and a run
  with one block that differs is refused.
- **The outline's runs** (`outline/<version>/<run>/`): where a part of the
  book begins and its kind (family `part`), a section tag on the heading.
  One model run; the heading's words were found again.
- **SRD readings** (`srd/readings/`, `srd/readings-second/`): a class a
  reader gave a block or a sentence (family `srd`). One reader each.
- **Audience runs** (`audience/<list version>/<run>/`): whom a section's
  rules are for (family `audience.<list>`), a section tag on the heading,
  with the section's blocks as the request held them and the spans of any
  name found again.
- **Rule-part runs** (`parts/<version>/<run>/`): a part of a rule a model
  located and the code found again (family `rule-model`), on a span of a
  block. One model run.
- **Tie runs** (`ties/<version>/<run>/`): an amount a model located, with the
  words it is an amount of and the words it holds under (family
  `tie-model`: `amount`, and `of` and `under` each pointing at its amount's
  span). One model run.
- **The newest sorting run** (`sort/<version>/<run>/`): what a block or a
  sentence is (family `passage`), and `reader` where not everyone may read
  it: `judge`, or `spoiler`. A block with a `passage` tag and no `reader` tag
  was read and is for anyone. It is the run the shorter versions are cut
  from; a block that reads otherwise today has no tag.
- **The local reader** (`ruleparts.find`, no model): the parts of a rule
  read from notation, from the keywords the book registers by count, and
  from the terms the rule-part runs located (family `rule`), on a span of a
  block. Its check is the least of those it needs (`code`, `count`,
  `located`); for a term these are `marking`'s frames (printed, registered,
  added), whose share at their extent D50 and D53 measured on samples.
  What the book registers is written beside the store (`registry`).

A span is a pair of character offsets into `textnorm.clean` of the
extraction block's text, the form both readers read; the source document
prints mended text, so a span is read against the extraction, not the file.

What each run was shown is kept beside its tags (`Run.shown`, `Run.asked`),
so a section a second run saw and left untagged, or a block a second reader
was asked about and kept, counts against the tag and is not read as silence.
From the two, `items` derives what a tag stands on: `k` of the `n` runs that
were shown its place gave it, and the stronger checks R2-E names where they
are met: `runs2` when every run of one list shown the section gave it the
same value and two of those runs were packed differently, `readers2` when
every reading asked about the block named the same class for the sentence
and there were two or more. An ask does not store the classes its brief
offered, so which readings count is read from the brief and from what each
reading named (`counts_for`): `novel` is asked only of whole entries, and a
reading that names exactly one other class is taken for a brief of that
class; the last is the session's and untested. Whether a cheap and a strong model agreeing
counts is not decided here; agreements are counted by the pair of models.

A value is kept only if the vocabulary holds it: the repository's
`vocabulary.json` for generic families, the book's own vocabulary under the
data directory for its words (R7-B), and the run's own list for an audience.

A section tag is stored with its section's blocks as the run saw them and is
projected onto today's sections (`project`), with a count of those whose
section changed since the run (D91 built none).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import audience, marking, modelparts, modelties, outline, paths, ruleparts, sorting, store, textnorm, verify
from .calibration import Calibration
from .models import Model, PageRequest, RawTagResult, SrdReading

VOCABULARY = Path(__file__).with_name("vocabulary.json")
_TOKEN = re.compile(r"[A-Za-z0-9._-]+")

Source = Literal["tag", "outline", "reading", "audience", "parts", "ties", "sort", "code"]
Check = Literal["run", "reader", "code", "count", "located"]

WITHDRAWN = "withdrawn"
"""A reading whose source opens with this word was withdrawn by whoever made
it: it was asked about blocks and holds no answers, and it is not a reader."""

PART = "part"
AUDIENCE = "audience"
RULE = "rule"  # the local reader's rule parts
RULE_MODEL = "rule-model"  # a rule-part run's located parts
TIE_MODEL = "tie-model"  # a tie run's amounts and their ends
PASSAGE = "passage"  # the sorting run: what a block or a sentence is
READER = "reader"  # the same run: who alone may read it
SPAN_FAMILIES = (RULE, RULE_MODEL, TIE_MODEL)
LOCAL = "code/ruleparts"  # the run name of the local reading


class Run(Model):
    """One stored run, and what it was shown."""

    run: str  # "<store>/<version>/<name>": unique within a book
    source: Source
    model: str  # the model, or the reader as the reading names it (no book text)
    extraction: str
    family: str | None = None  # the audience runs' family, audience.<list>
    shown: tuple[str, ...] = ()  # the blocks the run could tag: a tag run's citable blocks, an outline's or an audience run's headings
    asked: dict[str, int] = {}  # a reading: block id -> sentences shown
    packing: dict[str, str] = {}  # an audience run: heading -> digest of the headings its request held


class Tag(Model):
    """One tag of one run."""

    book: str
    extraction: str
    run: str
    family: str
    value: str
    anchor: str  # the block it is first of, or the section's heading
    blocks: tuple[str, ...]  # every block it covers; a section's as the run saw them, heading first
    sentences: tuple[int, ...] = ()  # an SRD reading's sentence numbers in `anchor`; empty: the whole block
    section: bool = False
    check: Check
    quotes: int = 0  # quotes found again
    names: tuple[tuple[str, int, int], ...] = ()  # an audience run's names found again: block, start, end
    span: tuple[int, int] | None = None  # a rule part or an amount: offsets in `textnorm.clean` of the block's text
    to: tuple[int, int] | None = None  # a tie's `of` or `under`: the span of its amount


def is_section(family: str) -> bool:
    return family == PART or family.startswith(AUDIENCE + ".")


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------


def vocabulary(book_file: Path | None = None) -> dict[str, frozenset[str]]:
    """Family -> the values a tag may hold: the repository's generic ones,
    and a book's own where its file exists."""
    generic = json.loads(VOCABULARY.read_text(encoding="utf-8"))["families"]
    out = {family: set(entry["values"]) for family, entry in generic.items()}
    if book_file is not None and book_file.exists():
        for family, entry in json.loads(book_file.read_text(encoding="utf-8")).get("families", {}).items():
            out.setdefault(family, set()).update(entry.get("values", {}))
    return {family: frozenset(values) for family, values in out.items()}


def checks() -> dict[str, str]:
    """Check -> what it says, from the vocabulary file."""
    return dict(json.loads(VOCABULARY.read_text(encoding="utf-8"))["checks"])


def admit(tags: Iterable[Tag], words: Mapping[str, frozenset[str]], lists: Mapping[str, frozenset[str]]) -> tuple[tuple[Tag, ...], Counter[str]]:
    """The tags whose value the vocabulary holds, and the rest counted by
    family. An audience family's words are its run's list (`lists`). A value
    must be a plain token (letters, figures, `.`, `_`, `-`), since the source
    document's metadata line holds it: a book's word with a space in it is
    written in its vocabulary as such a token."""
    kept: list[Tag] = []
    dropped: Counter[str] = Counter()
    for tag in tags:
        allowed = lists.get(tag.family) if tag.family.startswith(AUDIENCE + ".") else words.get(tag.family)
        if allowed is not None and tag.value in allowed and _TOKEN.fullmatch(tag.value):
            kept.append(tag)
        else:
            dropped[tag.family] += 1
    return tuple(kept), dropped


# --------------------------------------------------------------------------
# Adapters: what is stored, as tags
# --------------------------------------------------------------------------


def blocks_differ(cal: Calibration, requests: Sequence[PageRequest]) -> int:
    """Blocks of `requests` that are not the extraction's block of the same
    id: what says a run was made from another extraction when it names none."""
    return sum(
        1
        for request in requests
        for block in (*request.blocks, *request.context_before, *request.context_after)
        if cal.by_id.get(block.id) != block
    )


def from_tag_run(cal: Calibration, run: str, model: str, requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[Run, tuple[Tag, ...]]:
    """A run of the entry tagger, verified again from what is stored."""
    pages, _ = verify.verify_all(requests, raws)
    book, at = cal.book.book, cal.book.extraction_id
    shown = tuple(dict.fromkeys(b.id for r in requests for b in r.blocks))
    tags: list[Tag] = []
    for page in pages:
        for d in page.definitions:
            if d.block_ids:
                tags.append(Tag(book=book, extraction=at, run=run, family="entry", value=d.kind, anchor=d.block_ids[0], blocks=tuple(d.block_ids), check="run", quotes=1))
        for r in page.block_roles:
            tags.append(Tag(book=book, extraction=at, run=run, family="role", value=r.role, anchor=r.block_id, blocks=(r.block_id,), check="run"))
    return Run(run=run, source="tag", model=model, extraction=at, shown=shown), tuple(tags)


def from_outline(cal: Calibration, run: str, model: str, request: PageRequest, result) -> tuple[Run, tuple[Tag, ...]]:
    """An outline run: a part tag on each start, with the part's blocks as
    the flow is cut today (the run stores starts, not parts)."""
    book, at = cal.book.book, cal.book.extraction_id
    blocks_of = {p.start_id: tuple(b.id for b in p.blocks) for p in outline.parts(cal, result) if p.start_id is not None}
    tags = tuple(
        Tag(book=book, extraction=at, run=run, family=PART, value=s.kind, anchor=s.block_id, blocks=blocks_of.get(s.block_id, (s.block_id,)), section=True, check="run", quotes=1)
        for s in result.starts
    )
    shown = tuple(b.id for b in request.blocks)
    return Run(run=run, source="outline", model=model, extraction=at, shown=shown), tags


def from_reading(run: str, reading: SrdReading) -> tuple[Run, tuple[Tag, ...]]:
    """An SRD reading: a class on a whole block, or on sentences of one."""
    tags: list[Tag] = []
    for block_id, cls in sorted(reading.blocks.items()):
        tags.append(Tag(book=reading.book, extraction=reading.extraction, run=run, family="srd", value=cls, anchor=block_id, blocks=(block_id,), check="reader"))
    for block_id, numbered in sorted(reading.sentences.items()):
        by_class: dict[str, list[int]] = defaultdict(list)
        for n, cls in numbered.items():
            by_class[cls].append(int(n))
        for cls, ns in sorted(by_class.items()):
            tags.append(Tag(book=reading.book, extraction=reading.extraction, run=run, family="srd", value=cls, anchor=block_id, blocks=(block_id,), sentences=tuple(sorted(ns)), check="reader"))
    return Run(run=run, source="reading", model=reading.source, extraction=reading.extraction, asked=dict(reading.asked)), tuple(tags)


def packing_of(request: PageRequest) -> str:
    """A digest of the headings an audience request held: two runs whose
    requests held a section with other headings were packed differently."""
    heads = [b.id for b in request.blocks if request.cues.get(b.id) == "heading"]
    return hashlib.sha256("\n".join(heads).encode("utf-8")).hexdigest()[:12]


def from_audience(cal: Calibration, run: str, chosen, model: str, requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[Run, tuple[Tag, ...]]:
    """An audience run made with list `chosen`, verified again from what is stored."""
    book, at = cal.book.book, cal.book.extraction_id
    family = f"{AUDIENCE}.{chosen.name}"
    pages = audience.verify_all(requests, raws, chosen)
    by_id = {r.request_id: r for r in requests}
    failed = {p.request_id for p in pages if p.error}
    shown: list[str] = []
    packing: dict[str, str] = {}
    for request in requests:
        if request.request_id in failed:  # no answer came back: the run was not shown these sections
            continue
        digest = packing_of(request)
        for block in request.blocks:
            if request.cues.get(block.id) == "heading":
                shown.append(block.id)
                packing[block.id] = digest
    tags: list[Tag] = []
    for page in pages:
        request = by_id.get(page.request_id)
        if request is None:
            continue
        members = audience.by_heading(request)
        for t in page.tags:
            blocks = tuple(b.id for b in members.get(t.heading_id, ())) or (t.heading_id,)
            names = tuple((n.block_id, n.start, n.end) for n in t.names)
            tags.append(Tag(book=book, extraction=at, run=run, family=family, value=t.audience, anchor=t.heading_id, blocks=blocks, section=True, check="run", quotes=1, names=names))
    return Run(run=run, source="audience", model=model, extraction=at, family=family, shown=tuple(shown), packing=packing), tuple(tags)


# --------------------------------------------------------------------------
# Reading the stores of a book
# --------------------------------------------------------------------------


def _answered(requests: Sequence[PageRequest], errored: Iterable[str]) -> tuple[str, ...]:
    """The blocks of the requests whose answer came back without an error:
    a request that failed showed its blocks to no one."""
    failed = set(errored)
    return tuple(dict.fromkeys(b.id for r in requests if r.request_id not in failed for b in r.blocks))


def from_parts_run(cal: Calibration, run: str, model: str, requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[Run, tuple[Tag, ...]]:
    """A rule-part run, verified again from what is stored: each located
    part on its span, its quote found again (`modelparts.verify`)."""
    pages = modelparts.verify_all(requests, raws)
    book, at = cal.book.book, cal.book.extraction_id
    tags = tuple(
        Tag(book=book, extraction=at, run=run, family=RULE_MODEL, value=p.role, anchor=p.block_id, blocks=(p.block_id,), span=(p.start, p.end), check="run", quotes=1)
        for page in pages
        for p in page.parts
        if p.block_id in cal.by_id
    )
    shown = _answered(requests, (page.request_id for page in pages if page.error))
    return Run(run=run, source="parts", model=model, extraction=at, family=RULE_MODEL, shown=shown), tags


def from_ties_run(cal: Calibration, run: str, model: str, requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> tuple[Run, tuple[Tag, ...]]:
    """A tie run, verified again from what is stored: each amount on its
    span, and each printing of what it is an amount of and of what it holds
    under, pointing at the amount (`modelties.verify`)."""
    pages = modelties.verify_all(requests, raws)
    book, at = cal.book.book, cal.book.extraction_id
    tags: list[Tag] = []
    for page in pages:
        for t in page.ties:
            if t.block_id not in cal.by_id:
                continue
            amount = (t.value_start, t.value_end)
            base = dict(book=book, extraction=at, run=run, family=TIE_MODEL, anchor=t.block_id, blocks=(t.block_id,), check="run", quotes=1)
            tags.append(Tag(**base, value="amount", span=amount))
            tags.extend(Tag(**base, value="of", span=tuple(of), to=amount) for of in t.of)
            tags.extend(Tag(**base, value="under", span=tuple(under), to=amount) for under in t.under)
    shown = _answered(requests, (page.request_id for page in pages if page.error))
    return Run(run=run, source="ties", model=model, extraction=at, family=TIE_MODEL, shown=shown), tuple(tags)


@dataclass
class Registry:
    """What the book registers (`ruleparts.learn`): without and with the
    terms the rule-part runs located, and which runs those were."""

    plain: ruleparts.Vocabulary
    whole: ruleparts.Vocabulary
    located: Counter[str]  # keyword -> printings a run located it at
    runs: tuple[str, ...]


def local_reading(cal: Calibration, parts_tags: Iterable[Tag], parts_runs: Sequence[str] = ()) -> tuple[Run, tuple[Tag, ...], Registry]:
    """The local reader over every block of running text (`marking.running`,
    as `audit` and `marking` read), with the book's vocabulary and the terms
    the rule-part runs located. Each part's check is the least it needs: a
    term's is its `marking` frame (`added`: only the located terms find it,
    `located`; `registered`: a keyword the book counted, `count`; `printed`,
    `code`); any other part's is the first of the readings with no
    vocabulary, with the counted one, and with the located terms too that
    holds it at the same span."""
    book, at = cal.book.book, cal.book.extraction_id
    blocks, texts, heads = marking.running(cal)
    located_words = [textnorm.clean(cal.by_id[t.anchor].text)[t.span[0] : t.span[1]] for t in parts_tags if t.value == "term" and t.span is not None and t.anchor in cal.by_id]
    plain = ruleparts.learn(texts, names=heads)
    whole = ruleparts.learn(texts, names=heads, located=located_words) if located_words else plain
    tags: list[Tag] = []
    for block, text in zip(blocks, texts):
        found = ruleparts.find(text, whole)
        if not found:
            continue
        bare = {(p.role, p.start, p.end) for p in ruleparts.find(text, ruleparts.EMPTY)}
        counted = {(p.role, p.start, p.end) for p in ruleparts.find(text, plain)} if whole is not plain else None
        for part in found:
            key = (part.role, part.start, part.end)
            if part.role == "term":
                alone = counted is not None and key not in counted
                check = "located" if alone else "count" if dict(part.detail).get("kind", "").startswith("registered") else "code"
            else:
                check = "code" if key in bare else "count" if counted is None or key in counted else "located"
            tags.append(Tag(book=book, extraction=at, run=LOCAL, family=RULE, value=part.role, anchor=block.id, blocks=(block.id,), span=(part.start, part.end), check=check))
    located = Counter(k for k in map(ruleparts.keyword, located_words) if k is not None)
    model = "ruleparts with the book's vocabulary" + (f" and the terms of {', '.join(parts_runs)}" if located_words else "")
    run = Run(run=LOCAL, source="code", model=model, extraction=at, family=RULE, shown=tuple(b.id for b in blocks))
    return run, tuple(tags), Registry(plain, whole, located, tuple(parts_runs))


def registry_record(cal: Calibration, reg: Registry) -> dict:
    """What the book registers, as a file: each unit, case, name, kind of
    name, and located term with its count, and every keyword matched
    wherever it is printed with what registered it (`case` or `name` by
    count, `located` by a run). Book words: written under the data
    directory only, never printed to a report."""
    v = reg.whole
    merged: Counter[str] = Counter()
    for key, n in v.case_counts.items():
        words = key.split()
        merged[" ".join(words[:-1] + [ruleparts._singular(words[-1])])] += n
    by = {**{k: "located" for k in v.located}, **{k: "name" for k in v.names}, **{k: "case" for k in v.cases}}
    count = {**{k: reg.located[k] for k in v.located}, **{k: v.name_counts[k] for k in v.names}, **{k: merged[k] for k in v.cases}}
    return {
        "book": cal.book.book,
        "extraction": cal.book.extraction_id,
        "located_from": list(reg.runs),
        "offsets": "character offsets into textnorm.clean of the extraction block's text",
        "thresholds": {
            "unit_min_count": ruleparts.UNIT_MIN_COUNT,
            "keyword_min_count": ruleparts.KEYWORD_MIN_COUNT,
            "class_min_names": ruleparts.CLASS_MIN_NAMES,
        },
        "units": {u: v.unit_counts[u] for u in sorted(v.units)},
        "cases": {k: merged[k] for k in sorted(v.cases)},
        "names": {k: {"count": v.name_counts[k], "inside": v.seen_inside[k], "layout": k in v.layout} for k in sorted(v.names)},
        "classes": {w: v.class_counts[w] for w in sorted(v.classes)},
        "located": {k: reg.located[k] for k in sorted(v.located)},
        "keywords": {k: {"by": by[k], "count": count[k]} for k in sorted(by)},
        "without_located": {"cases": len(reg.plain.cases), "names": len(reg.plain.names), "keywords": len(reg.plain.cases | reg.plain.names)},
    }


def from_sort_run(cal: Calibration, run: str, model: str, found: "sorting.Sorted") -> tuple[Run, tuple[Tag, ...]]:
    """A sorting run as its answers were read (`sorting.verify_all`)."""
    book, at = cal.book.book, cal.book.extraction_id
    tags: list[Tag] = []
    for block_id in found.still_reads(cal):
        by: dict[tuple[str, str], list[int]] = defaultdict(list)
        for n, (kind, reader) in found.parts.get(block_id, {}).items():
            by[(PASSAGE, kind)].append(n)
            by[(READER, reader)].append(n)
        if block_id in found.whole:
            kind, reader = found.whole[block_id]
            by = {(PASSAGE, kind): [], (READER, reader): []}  # type: ignore[assignment]
        tags.extend(
            Tag(book=book, extraction=at, run=run, family=family, value=value, anchor=block_id, blocks=(block_id,), sentences=tuple(sorted(ns)), check="run")
            for (family, value), ns in sorted(by.items())
            if value != "anyone"
        )
    return Run(run=run, source="sort", model=model, extraction=at, shown=tuple(found.shown)), tuple(tags)


@dataclass
class Gathered:
    """Every run of a book that could be read, its tags, and what was refused."""

    runs: list[Run] = field(default_factory=list)
    tags: list[Tag] = field(default_factory=list)
    refused: Counter[str] = field(default_factory=Counter)  # "store: why" -> runs
    dropped: Counter[str] = field(default_factory=Counter)  # family -> tags whose value no vocabulary holds
    registry: Registry | None = None  # what the book registers, when it has running text


def _run_files(home: Path) -> tuple[dict, tuple[PageRequest, ...], tuple[RawTagResult, ...]] | None:
    files = home / "batch.json", home / "requests.jsonl", home / "raw.jsonl"
    if not all(f.exists() for f in files):
        return None
    return store.read_json(files[0]), store.read_jsonl(files[1], PageRequest), store.read_jsonl(files[2], RawTagResult)


def gather(root: Path, cal: Calibration) -> Gathered:
    """Every stored classification of the book, run by run. A run made from
    another extraction, one whose responses were not collected for the
    requests it holds, and one made with a list no longer in the code are
    refused and counted, never mixed."""
    book, at = cal.book.book, cal.book.extraction_id
    found = Gathered()

    def refuse(where: str, why: str) -> None:
        found.refused[f"{where}: {why}"] += 1

    def keep(run: Run, tags: Iterable[Tag]) -> None:
        found.runs.append(run)
        found.tags.extend(tags)

    home = paths.book_dir(root, book)
    # The entry tagger: the batch run of each prompt version, and its local runs.
    for vdir in sorted(p for p in (home / "tags").iterdir() if p.is_dir()) if (home / "tags").is_dir() else ():
        homes = [(vdir, f"tag/{vdir.name}")]
        if (vdir / "local").is_dir():
            homes += [(p, f"tag/{vdir.name}/local/{p.name}") for p in sorted((vdir / "local").iterdir()) if p.is_dir()]
        for run_home, run in homes:
            files = _run_files(run_home)
            if files is None:
                if run_home != vdir or (vdir / "requests.jsonl").exists():
                    refuse("tag", "not collected")
                continue
            batch, requests, raws = files
            if batch.get("collected_sha") != store.jsonl_digest(requests):
                refuse("tag", "the responses were not collected for the requests on disk")
            elif batch.get("extraction") not in (None, at) or blocks_differ(cal, requests):
                refuse("tag", "made from another extraction")
            else:
                keep(*from_tag_run(cal, run, str(batch.get("model", "")), requests, raws))
    # The outline.
    for vdir in sorted(p for p in (home / "outline").iterdir() if p.is_dir()) if (home / "outline").is_dir() else ():
        for run_home in sorted(p for p in vdir.iterdir() if p.is_dir()):
            files = _run_files(run_home)
            if files is None:
                refuse("outline", "no complete run")
                continue
            batch, requests, raws = files
            if batch.get("extraction") != at:
                refuse("outline", "made from another extraction")
                continue
            if batch.get("collected_sha") != store.jsonl_digest(requests) or not requests:
                refuse("outline", "the responses were not collected for the requests on disk")
                continue
            raw = next((r for r in raws if r.request_id == requests[0].request_id), None)
            result = outline.verify(requests[0], raw) if raw is not None else None
            if result is None or result.error:
                refuse("outline", "no usable response")
                continue
            keep(*from_outline(cal, f"outline/{vdir.name}/{run_home.name}", str(batch.get("model", "")), requests[0], result))
    # SRD readings, a first reader's and a second's.
    for second in (False, True):
        rdir = paths.srd_readings_dir(root, book, second)
        for file in sorted(rdir.glob("*.json")) if rdir.is_dir() else ():
            reading = store.read_model(file, SrdReading)
            if reading.book != book or reading.extraction != at:
                refuse("reading", "made from another book or another extraction")
            elif reading.source.strip().lower().startswith(WITHDRAWN):
                refuse("reading", "withdrawn by its source")
            else:
                keep(*from_reading(f"reading/{rdir.name}/{file.stem}", reading))
    # Audience runs, each under its list's prompt version.
    lists = {audience.version(chosen): chosen for chosen in audience.LISTS.values()}
    adir = home / "audience"
    for vdir in sorted(p for p in adir.iterdir() if p.is_dir()) if adir.is_dir() else ():
        chosen = lists.get(vdir.name)
        for run_home in sorted(p for p in vdir.iterdir() if p.is_dir()):
            if chosen is None:
                refuse("audience", "made with a list of audiences no longer in the code")
                continue
            files = _run_files(run_home)
            if files is None:
                refuse("audience", "not collected")
                continue
            batch, requests, raws = files
            if batch.get("extraction") != at:
                refuse("audience", "made from another extraction")
            elif batch.get("collected_sha") != store.jsonl_digest(requests):
                refuse("audience", "the responses were not collected for the requests on disk")
            else:
                keep(*from_audience(cal, f"audience/{vdir.name}/{run_home.name}", chosen, str(batch.get("model", "")), requests, raws))
    # Rule-part and tie runs, each at its request's prompt version.
    for store_name, current, adapter in (("parts", modelparts.PROMPT_VERSION, from_parts_run), ("ties", modelties.PROMPT_VERSION, from_ties_run)):
        sdir = home / store_name
        for vdir in sorted(p for p in sdir.iterdir() if p.is_dir()) if sdir.is_dir() else ():
            for run_home in sorted(p for p in vdir.iterdir() if p.is_dir()):
                if vdir.name != current:
                    refuse(store_name, "made with a prompt no longer in the code")
                    continue
                files = _run_files(run_home)
                if files is None:
                    refuse(store_name, "not collected")
                    continue
                batch, requests, raws = files
                if batch.get("extraction") != at:
                    refuse(store_name, "made from another extraction")
                elif batch.get("collected_sha") != store.jsonl_digest(requests):
                    refuse(store_name, "the responses were not collected for the requests on disk")
                else:
                    keep(*adapter(cal, f"{store_name}/{vdir.name}/{run_home.name}", str(batch.get("model", "")), requests, raws))
    # The sorting run the shorter versions are cut from.
    if (home / "sort").is_dir():
        answers, name = sorting.stored(root, cal)
        if answers is None:
            refuse("sort", "not collected, or made from another extraction")
        else:
            keep(*from_sort_run(cal, f"sort/{name}", str(store.read_json(home / "sort" / name / "batch.json").get("model", "")), answers))  # type: ignore[union-attr]
    # The local reader, with the terms the rule-part runs located.
    parts_runs = [r.run for r in found.runs if r.source == "parts"]
    run, tags, found.registry = local_reading(cal, (t for t in found.tags if t.family == RULE_MODEL), parts_runs)
    keep(run, tags)
    words = vocabulary(paths.book_dir(root, book) / "vocabulary.json")
    audience_words = {f"{AUDIENCE}.{c.name}": frozenset(c.words) for c in audience.LISTS.values()}
    kept, dropped = admit(found.tags, words, audience_words)
    found.tags, found.dropped = list(kept), dropped
    return found


# --------------------------------------------------------------------------
# What a tag stands on
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """A tag as an output reads it: a value on one block, the check it
    passed, and how many of the runs shown its place gave it."""

    family: str
    value: str
    block: str  # where it is printed: a block of a block tag, a section's heading
    sentences: tuple[int, ...]
    check: str
    k: int
    n: int
    runs: tuple[str, ...]
    models: tuple[str, ...] = ()
    span: tuple[int, int] | None = None  # offsets in `textnorm.clean` of the block's text
    to: tuple[int, int] | None = None  # a tie's end: its amount's span

    def text(self, qualify: bool = False) -> str:
        """`family:value[@sentences][[start:end[>start:end]]][^block]~check[~kofn]`:
        no space, comma only between sentence numbers, `;` never, so items
        join with `;`. A span is in brackets; a tie's end names its amount's
        span after `>`."""
        out = f"{self.family}:{self.value}"
        if self.sentences:
            out += "@" + ",".join(str(n) for n in self.sentences)
        if self.span is not None:
            out += f"[{self.span[0]}:{self.span[1]}" + (f">{self.to[0]}:{self.to[1]}" if self.to is not None else "") + "]"
        if qualify:
            out += "^" + self.block
        out += "~" + self.check
        if self.n > 1:
            out += f"~{self.k}of{self.n}"
        return out


ASKED_APART = frozenset({"novel"})
"""SRD classes asked only on an ask of whole entries, never in a reading of
pages (docs/SRD-READER-BRIEF.md, D83)."""


def counts_for(named: Iterable[str], cls: str) -> bool:
    """Whether a reading that names the classes `named` anywhere counts as
    having been asked about `cls`. An ask stores no list of the classes its
    brief offered, so this is read from the brief and what the reading named:
    a class of `ASKED_APART` only by a reading that names it; any other class
    not by a reading that names one of `ASKED_APART` (an ask of entries), nor
    by one that names exactly one other class (a brief of that class). The
    last part is the session's and untested: a page reading that found only
    one class is not counted either."""
    named = set(named)
    if cls in ASKED_APART:
        return cls in named
    if named & ASKED_APART:
        return False
    return not (len(named) == 1 and cls not in named)


def items(found: Gathered) -> tuple[Item, ...]:
    """Every stored tag as items, each with `k` of `n` and the check it meets."""
    runs = {r.run: r for r in found.runs}
    out: list[Item] = []
    # Block families of the entry tagger: per block.
    by_block: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for tag in found.tags:
        if tag.family in ("entry", "role"):
            for block in tag.blocks:
                by_block[(tag.family, tag.value, block)].add(tag.run)
    tag_runs = [r for r in found.runs if r.source == "tag"]
    shown_by = {r.run: set(r.shown) for r in tag_runs}
    for (family, value, block), giving in sorted(by_block.items()):
        n = sum(1 for r in tag_runs if block in shown_by[r.run])
        out.append(Item(family, value, block, (), "run", len(giving), max(n, len(giving)), tuple(sorted(giving)), tuple(sorted({runs[g].model for g in giving}))))
    # SRD readings: per block and sentence, among the readings asked about the
    # block with the same count that `counts_for` takes to have been asked
    # about the class (D103).
    readings = [r for r in found.runs if r.source == "reading"]
    named: dict[tuple[str, str, int], set[str]] = defaultdict(set)  # (run, block, sentence) -> classes
    uses: dict[str, set[str]] = defaultdict(set)  # reading -> the classes it names anywhere
    for tag in found.tags:
        if tag.family == "srd":
            uses[tag.run].add(tag.value)
            count = runs[tag.run].asked.get(tag.anchor, 0)
            for s in tag.sentences or range(1, count + 1):
                named[(tag.run, tag.anchor, s)].add(tag.value)
    groups: dict[tuple[str, int], list[str]] = defaultdict(list)  # (block, count) -> readings asked
    for r in readings:
        for block, count in r.asked.items():
            groups[(block, count)].append(r.run)
    for (block, count), asked_by in sorted(groups.items()):
        per: dict[tuple[str, int, int, tuple[str, ...]], list[int]] = defaultdict(list)
        for s in range(1, count + 1):
            for cls in sorted({c for r in asked_by for c in named.get((r, block, s), ())}):
                giving = tuple(sorted(r for r in asked_by if cls in named.get((r, block, s), ())))
                per[(cls, len(giving), sum(1 for r in asked_by if r in giving or counts_for(uses[r], cls)), giving)].append(s)
        for (cls, k, n, giving), ss in sorted(per.items()):
            check = "readers2" if k == n >= 2 else "reader"
            sentences = () if len(ss) == count else tuple(ss)
            out.append(Item("srd", cls, block, sentences, check, k, n, giving, tuple(sorted({runs[g].model for g in giving}))))
    # The one sorting run: per block and sentences, as it answered.
    for tag in found.tags:
        if tag.family in (PASSAGE, READER):
            out.append(Item(tag.family, tag.value, tag.anchor, tag.sentences, tag.check, 1, 1, (tag.run,), (runs[tag.run].model,)))
    # Span families: per span of a block, among the runs of the same store
    # shown the block. The local reading is one run; its check is the tag's.
    by_span: dict[tuple[str, str, str, tuple[int, int] | None, tuple[int, int] | None, str], set[str]] = defaultdict(set)
    for tag in found.tags:
        if tag.family in SPAN_FAMILIES:
            by_span[(tag.family, tag.value, tag.anchor, tag.span, tag.to, tag.check)].add(tag.run)
    shown_in = {f: [(r, set(r.shown)) for r in found.runs if r.family == f] for f in SPAN_FAMILIES}
    for (family, value, block, span, to, check), giving in sorted(by_span.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or (0, 0), kv[0][4] or (0, 0), kv[0][5])):
        n = sum(1 for _, shown in shown_in[family] if block in shown)
        out.append(Item(family, value, block, (), check, len(giving), max(n, len(giving)), tuple(sorted(giving)), tuple(sorted({runs[g].model for g in giving})), span, to))
    # Section families: per heading, among the runs of the family shown it.
    by_section: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for tag in found.tags:
        if tag.section:
            by_section[(tag.family, tag.anchor, tag.value)].add(tag.run)
    for (family, heading, value), giving in sorted(by_section.items()):
        family_runs = [r for r in found.runs if (r.source == "outline" if family == PART else r.family == family)]
        n = sum(1 for r in family_runs if heading in r.shown)
        k = len(giving)
        check = "run"
        if family != PART and k == n >= 2 and len({runs[g].packing.get(heading) for g in giving}) >= 2:
            check = "runs2"
        out.append(Item(family, value, heading, (), check, k, max(n, k), tuple(sorted(giving)), tuple(sorted({runs[g].model for g in giving}))))
    return tuple(out)


SHOWN = 40
"""The most of a reader's or a model's own description a report prints."""


def unplaced(found: Gathered, found_items: Iterable[Item]) -> Counter[str]:
    """Tags that items do not stand for whole, by family: some block of the
    tag (a section tag: its heading), or some sentence it names, has no item
    naming the tag's run. Every stored tag must be one an output can read,
    so this is to be empty."""
    whole = 0
    held: dict[tuple, set[int]] = defaultdict(set)
    for i in found_items:
        for run in i.runs:
            held[(run, i.family, i.value, i.block, i.span, i.to)].update(i.sentences or (whole,))
    asked = {r.run: r.asked for r in found.runs}
    out: Counter[str] = Counter()
    for tag in found.tags:
        places = (tag.anchor,) if tag.section else tag.blocks
        for b in places:
            got = held.get((tag.run, tag.family, tag.value, b, tag.span, tag.to))
            # A whole-block class may stand in several items, each holding the
            # sentences on which the readings agreed the same way.
            need = set(tag.sentences) or set(range(1, asked.get(tag.run, {}).get(b, 0) + 1)) or {whole}
            if got is None or (whole not in got and not need <= got):
                out[tag.family] += 1
                break
    return out


def agreements_by_models(found_items: Iterable[Item]) -> Counter[str]:
    """Items that met `runs2` or `readers2`, by the models or readers that
    made them, each named by at most `SHOWN` characters of its description."""
    return Counter(" + ".join(sorted({m[:SHOWN] for m in i.models})) for i in found_items if i.check in ("runs2", "readers2"))


# --------------------------------------------------------------------------
# Projection of section tags onto today's sections
# --------------------------------------------------------------------------


def project(cal: Calibration, found: Gathered, unread_today: Iterable[str] = ()) -> Counter[str]:
    """Each audience section tag's blocks, as its run saw them, against
    today's section of the same heading with what is unread today left out,
    as the runs left out what was unread then. And each outline start that
    cuts nothing in today's flow."""
    gone = set(unread_today)
    today = {s.heading.id: s for s in audience.sections(cal)}
    out: Counter[str] = Counter()
    for tag in found.tags:
        if tag.family == PART:
            out["part starts"] += 1
            if tag.anchor not in cal.flow_index:
                out["part starts that cut nothing in today's flow"] += 1
            continue
        if not tag.family.startswith(AUDIENCE + "."):
            continue
        out["section tags"] += 1
        if tag.anchor in gone:
            out["heading left unread today"] += 1
        elif tag.anchor not in today:
            out["heading no longer opens a section"] += 1
        elif {b.id for b in today[tag.anchor].blocks if b.id not in gone} == set(tag.blocks) - {tag.anchor}:
            out["same section"] += 1
        else:
            out["section changed since the run"] += 1
    return out


# --------------------------------------------------------------------------
# Writing and reports: structural, ids and counts only
# --------------------------------------------------------------------------


def write(found: Gathered, home: Path, cal: Calibration | None = None) -> str:
    """The store as files under the book's data directory, with what the
    book registers beside it (`registry.json`) when `cal` is given; returns
    the digest of the tags file, which the source document names."""
    store.write_jsonl(home / "runs.jsonl", found.runs)
    store.write_jsonl(home / "tags.jsonl", found.tags)
    if cal is not None and found.registry is not None:
        store.write_json(home / "registry.json", registry_record(cal, found.registry))
    return store.jsonl_digest(found.tags)[:16]


def registry_counts(found: Gathered) -> dict[str, int]:
    """How many of each kind the book registers: counts only."""
    if found.registry is None:
        return {}
    v = found.registry.whole
    return {
        "units": len(v.units),
        "cases": len(v.cases),
        "names": len(v.names),
        "kinds of name": len(v.classes),
        "located": len(v.located),
        "keywords": len(v.cases | v.names | v.located),
    }


def render(found: Gathered, found_items: Sequence[Item], projected: Mapping[str, int]) -> str:
    by_source = Counter(r.source for r in found.runs)
    by_family = Counter(t.family for t in found.tags)
    by_check = Counter(i.check for i in found_items)
    contested = sum(1 for i in found_items if i.k < i.n)
    lines = [
        "tag runs    " + (", ".join(f"{n} {s}" for s, n in sorted(by_source.items())) or "none") + " read; refused: " + (", ".join(f"{n} {why}" for why, n in sorted(found.refused.items())) or "none"),
        f"tags        {len(found.tags)} stored, by family: " + (", ".join(f"{n} {f}" for f, n in sorted(by_family.items())) or "none") + "; dropped for a value no vocabulary holds: " + (", ".join(f"{n} {f}" for f, n in sorted(found.dropped.items())) or "none"),
        f"items       {len(found_items)} (a value on a block or a section), by check: " + (", ".join(f"{n} {c}" for c, n in sorted(by_check.items())) or "none") + f"; {contested} given by fewer than all the runs or readers shown the place",
    ]
    registered = registry_counts(found)
    if registered:
        lines.append("registers   " + ", ".join(f"{n} {what}" for what, n in registered.items()) + " (keywords matched wherever printed; the words are in registry.json)")
    lost = unplaced(found, found_items)
    lines.append("unplaced    " + (", ".join(f"{n} {f}" for f, n in sorted(lost.items())) + " tag(s) no item stands for" if lost else "every stored tag stands in an item"))
    pairs = agreements_by_models(found_items)
    if pairs:
        lines.append("agreements  " + ", ".join(f"{n} by {who}" for who, n in sorted(pairs.items())))
    if projected:
        lines.append("projection  " + ", ".join(f"{n} {what}" for what, n in sorted(projected.items())))
    return "\n".join(lines)


def manifest(found: Gathered, found_items: Sequence[Item], projected: Mapping[str, int], digest: str) -> dict:
    return {
        "runs": [{"run": r.run, "source": r.source, "model": r.model, "family": r.family, "shown": len(r.shown), "asked": len(r.asked)} for r in found.runs],
        "tags": len(found.tags),
        "tags_digest": digest,
        "refused": dict(found.refused),
        "dropped": dict(found.dropped),
        "items_by_check": dict(Counter(i.check for i in found_items)),
        "unplaced": dict(unplaced(found, found_items)),
        "agreements_by_models": dict(agreements_by_models(found_items)),
        "projection": dict(projected),
        "registry": registry_counts(found),
        "items_by_family_and_check": {f"{f} {c}": n for (f, c), n in sorted(Counter((i.family, i.check) for i in found_items).items())},
    }
