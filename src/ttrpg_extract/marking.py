"""A marking page: a drawn sample of the term marks a book's reading holds, for a person to judge.

The local reader marks a term wherever the book's vocabulary is printed
(`ruleparts`), and a model run's located terms join that vocabulary
(`modelparts.located_terms`). How many of those marks are right is something
no count can say and no model is asked: a person reads a sample and answers.
This module draws the sample, writes the page, and reads the answers back.

The marks of one book are the term parts the reader finds in its running text
with the whole vocabulary. They fall into three frames, each a different way
a mark came about, and each is drawn and reported on its own:

    added       marks the reading without the model's terms does not hold:
                what a model pass adds through the vocabulary
    registered  marks both readings hold, of a keyword the book registered by
                counting (a case of its effects, a name seen inside a sentence)
    printed     marks both readings hold, read from the print alone (a run of
                capitals, a label, an abbreviation)

The draw is seeded and uniform over the marks of a frame, so a frequent
keyword is drawn in proportion to how often it is printed and the share that
comes back is a share of marks. Printings of one keyword are shown together
so they can be answered together. The sample is saved with what it was drawn
from; the page carries its digest and so does every export, and answers made
of another sample or another extraction are refused.

The page is blind: it shows the marked words in their text and nothing of
the frame, the keyword, or how the reader came to the mark.

How answers are read (`score`), fixed before any answer exists:

    term     the marked words are a term of the game, marked at their extent
    extent   they are part of a term, or hold one, and the extent is wrong
    not      ordinary words here
    unsure   no answer either way

"At its extent" is term / (term + extent + not); "touching a term" is
(term + extent) / the same. Unsure and unanswered marks are in neither share
and are counted beside it. The interval is Wilson's at 95%, of the answered
marks only: it says nothing of the marks left unanswered, and a sample
answered in part is not the random sample that was drawn.

What this does not measure: recall (a term nobody marked is never drawn),
any role but term, and the marks left out of the frames, which are counted:
those on a block no run read, on a page the operator skipped, and on a block
that holds a line this book prints on half its pages (a purchaser's stamp
the extraction merged into prose).

A check (`check_draw`, `agree`) puts some of the drawn marks before a second
reader, to see whether two readers give the same answer. Its marks are chosen
by the first reader's answers and by frame, one mark per keyword, with every
mark the first reader left unsure; a keyword whose answer the second reader
was told is never drawn. That is no random sample of the draw, so `score`
refuses answers given on a check page and `agree` prints no frame share:
only the first reader's answer against the second's, in counts.

The check page holds its cards in the file as well as in its data: a viewer
that shows a local file without running its script shows the cards, each
numbered, and the answers can then be given as one digit per card
(`from_digits`).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import gates, modelparts, ruleparts, store, textnorm
from .calibration import CAPTURABLE, Calibration
from .models import Block, Judgements, MarkCheck, MarkFrame, MarkItem, MarkSample

FRAMES: tuple[MarkFrame, ...] = ("added", "registered", "printed")
SIZES: dict[MarkFrame, int] = {"added": 60, "registered": 40, "printed": 20}
CONTEXT_CHARS = 220  # letters of the block shown on each side of a mark
SAMPLE_FILE = "sample.json"
PAGE_FILE = "index.html"
_Z = 1.959964  # 95%, two-sided

NOT_READ = "block no run read"
PAGE_SKIPPED = "page skipped"
REPEATED_LINE = "block holds a line the book repeats"


class MarkingError(ValueError):
    """A sample, a page, or a set of answers that does not belong together."""


# --------------------------------------------------------------------------
# The frames
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One term mark of the reading, before any draw."""

    frame: MarkFrame
    block: Block
    start: int
    end: int
    keyword: str
    source: str


@dataclass(frozen=True)
class Reading:
    """Every term mark of a book's running text, by frame, with what was
    left out of the frames and why."""

    frames: Mapping[MarkFrame, tuple[Candidate, ...]]
    excluded: Mapping[str, int]  # "frame, why" -> marks
    support: Mapping[str, int]  # keyword -> blocks in which a run located it
    blocks: int  # blocks of running text the marks were read from


def running(cal: Calibration) -> tuple[list[Block], list[str], list[str]]:
    """The blocks of running text, their display text, and the headings:
    what `audit.claims` learns the vocabulary from."""
    blocks, texts, heads = [], [], []
    for block in cal.flow:
        kind = cal.kind(block)
        if kind in ("heading", "section_heading"):
            heads.append(textnorm.clean(block.text))
        elif kind in CAPTURABLE and block.label != "table":
            blocks.append(block)
            texts.append(textnorm.clean(block.text))
    return blocks, texts, heads


def read(cal: Calibration, runs: Sequence[modelparts.Run] = (), skip_pages: Iterable[int] = ()) -> Reading:
    """Read every block of running text twice, without and with the terms
    the runs located, and sort the term marks of the second reading into
    frames. With runs, only blocks a run read are in the frames: a page that
    was never sent is not judged either. `skip_pages` leaves further pages
    out, and so is a block the repeats gate lists: one that holds a line
    this book prints on half its pages, which is what a purchaser's stamp is.
    What a stamp is made of is read from the book and never assumed: a book
    may carry no stamp, and a rule may print an at-sign or a long number.
    Every mark left out is counted, by frame and reason."""
    blocks, texts, heads = running(cal)
    located: list[str] = []
    where: dict[str, set[str]] = {}
    for run in runs:
        for page in run.pages:
            for part in page.parts:
                if part.role == "term" and part.block_id in cal.by_id:
                    words = textnorm.clean(cal.by_id[part.block_id].text)[part.start : part.end]
                    located.append(words)
                    key = ruleparts.keyword(words)
                    if key is not None:
                        where.setdefault(key, set()).add(part.block_id)
    plain = ruleparts.learn(texts, names=heads)
    whole = ruleparts.learn(texts, names=heads, located=located) if located else plain
    read_ids = frozenset().union(*(run.read for run in runs)) if runs else None
    skipped = set(skip_pages)
    # The page shows a block's text around a mark, so a block that holds this book's repeating line is never drawn.
    repeated = {f.block_id for f in gates.gate_repeats(cal).findings}
    frames: dict[MarkFrame, list[Candidate]] = {frame: [] for frame in FRAMES}
    excluded: Counter[str] = Counter()
    for block, text in zip(blocks, texts):
        alone = {(p.start, p.end) for p in ruleparts.find(text, plain) if p.role == "term"} if whole is not plain else None
        for part in ruleparts.find(text, whole):
            if part.role != "term":
                continue
            detail = dict(part.detail)
            source = detail.get("kind", "")
            words = text[part.start : part.end]
            frame: MarkFrame = (
                "added"
                if alone is not None and (part.start, part.end) not in alone
                else "registered"
                if source.startswith("registered")
                else "printed"
            )
            if block.page in skipped:
                excluded[f"{frame}, {PAGE_SKIPPED}"] += 1
                continue
            if read_ids is not None and block.id not in read_ids:
                excluded[f"{frame}, {NOT_READ}"] += 1
                continue
            if block.id in repeated:
                excluded[f"{frame}, {REPEATED_LINE}"] += 1
                continue
            keyword = detail.get("keyword") or ruleparts.keyword(words) or textnorm.fold(words)
            frames[frame].append(Candidate(frame, block, part.start, part.end, keyword, source))
    return Reading(
        frames={frame: tuple(found) for frame, found in frames.items()},
        excluded=dict(excluded),
        support={key: len(ids) for key, ids in where.items()},
        blocks=len(blocks),
    )


# --------------------------------------------------------------------------
# The draw
# --------------------------------------------------------------------------


def draw(
    cal: Calibration,
    reading: Reading,
    *,
    seed: int = 0,
    sizes: Mapping[MarkFrame, int] = SIZES,
    runs: Sequence[str] = (),
    prompt_version: str = "",
    skipped_pages: Iterable[int] = (),
) -> MarkSample:
    """A uniform draw without replacement from each frame, of the size asked
    or the whole frame when it is smaller; then one shuffled order over all
    of it, with the printings of one keyword brought together at the place
    of the first. The same seed over the same reading draws the same marks."""
    drawn: list[Candidate] = []
    counts: dict[tuple[MarkFrame, str], int] = Counter()
    for frame in FRAMES:
        found = sorted(reading.frames[frame], key=lambda c: (c.block.order, c.start, c.end))
        for candidate in found:
            counts[frame, candidate.keyword] += 1
        size = max(0, min(sizes.get(frame, 0), len(found)))
        drawn.extend(random.Random(f"{seed}/{frame}").sample(found, size))
    random.Random(f"{seed}/order").shuffle(drawn)
    place: dict[str, int] = {}
    for at, candidate in enumerate(drawn):
        place.setdefault(candidate.keyword, at)
    drawn.sort(key=lambda c: (place[c.keyword], c.block.order, c.start))
    items = tuple(
        MarkItem(
            id=f"m{at + 1:03d}",
            frame=c.frame,
            block_id=c.block.id,
            page=c.block.page,
            start=c.start,
            end=c.end,
            keyword=c.keyword,
            source=c.source,
            printings=counts[c.frame, c.keyword],
            support=reading.support.get(c.keyword, 0),
        )
        for at, c in enumerate(drawn)
    )
    return MarkSample(
        book=cal.book.book,
        extraction=cal.book.extraction_id,
        runs=tuple(runs),
        prompt_version=prompt_version,
        seed=seed,
        skipped_pages=tuple(sorted(set(skipped_pages))),
        frames={frame: len(reading.frames[frame]) for frame in FRAMES},
        excluded=dict(reading.excluded),
        items=items,
    )


def cards(sample: MarkSample) -> tuple[tuple[MarkItem, ...], ...]:
    """The drawn marks as they are shown: the printings of one keyword on
    one card, in the sample's order."""
    out: list[list[MarkItem]] = []
    for item in sample.items:
        if out and out[-1][0].keyword == item.keyword:
            out[-1].append(item)
        else:
            out.append([item])
    return tuple(tuple(card) for card in out)


def render_draw(sample: MarkSample) -> str:
    """Counts only: what each frame holds, what was drawn, what was left out."""
    drawn = Counter(item.frame for item in sample.items)
    lines = [f"sample    {sample.digest} of extraction {sample.extraction}, seed {sample.seed}"]
    lines.extend(f"{frame:<10}{drawn[frame]:>4} drawn of {sample.frames.get(frame, 0)} marks" for frame in FRAMES)
    left = "; ".join(f"{why} {n}" for why, n in sorted(sample.excluded.items())) or "none"
    lines.append(f"left out  {left}" + (f"; pages skipped {list(sample.skipped_pages)}" if sample.skipped_pages else ""))
    lines.append(f"shown     {len(sample.items)} marks on {len(cards(sample))} cards")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------


def _window(text: str, start: int, end: int) -> tuple[str, str]:
    """The text before and after a mark, cut at a space and closed with an
    ellipsis where the block goes on."""
    before, after = text[max(0, start - CONTEXT_CHARS) : start], text[end : end + CONTEXT_CHARS]
    if start > CONTEXT_CHARS:
        before = textnorm.ELLIPSIS + before[before.find(" ") + 1 :]
    if len(text) - end > CONTEXT_CHARS:
        cut = after.rfind(" ")
        after = (after[:cut] if cut > 0 else after) + textnorm.ELLIPSIS
    return before, after


def page_data(cal: Calibration, sample: MarkSample) -> dict:
    """What the page is given: for every card, its printings with their
    text. Nothing of the frame, the keyword, or the source goes in."""
    return _page_data(cal, sample, cards(sample))


def _page_data(cal: Calibration, sample: MarkSample, groups: Iterable[Sequence[MarkItem]]) -> dict:
    if sample.extraction != cal.book.extraction_id:
        raise MarkingError("the sample was drawn from another extraction of this book; draw it again")
    listed = {f.block_id for f in gates.gate_repeats(cal).findings}
    out = []
    for card in groups:
        shown = []
        for item in card:
            block = cal.by_id.get(item.block_id)
            if block is None:
                raise MarkingError(f"the sample names a block the extraction does not hold: {item.block_id}")
            if item.block_id in listed:
                raise MarkingError(f"a drawn block holds text that repeats on half the pages: {item.block_id}; rule on it first")
            text = textnorm.clean(block.text)
            before, after = _window(text, item.start, item.end)
            shown.append(
                {
                    "id": item.id,
                    "page": item.page,
                    "folio": cal.folio(item.page),
                    "block": item.block_id,
                    "before": before,
                    "words": text[item.start : item.end],
                    "after": after,
                }
            )
        out.append(shown)
    return {"book": sample.book, "extraction": sample.extraction, "sample": sample.digest, "cards": out}


def render_page(cal: Calibration, sample: MarkSample) -> str:
    return _fill(_MARKING_PARTS, sample.book, page_data(cal, sample))


def _fill(parts: Mapping[str, str], book: str, page: dict) -> str:
    data = json.dumps(page, ensure_ascii=False, separators=(",", ":"))
    # Inside a script element only "<" can end the element or open a comment.
    data = data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    html = _PAGE
    for name, text in parts.items():
        html = html.replace(name, text)
    html = html.replace("__BOOK__", book)
    # One pass over the template: book text put in is never searched again for a placeholder.
    filled = {"__STATIC__": _static_cards(page) if parts.get("__CLEAR__") else "", "__DATA__": data}
    return re.sub("__STATIC__|__DATA__", lambda found: filled[found.group(0)], html)


def _static_cards(page: dict) -> str:
    """The cards as markup, for a viewer that shows the file and runs no
    script: each numbered in the order shown, so an answer can be given by
    its number. The script, where it runs, draws the cards again over these."""
    cards = page["cards"]
    out = []
    for at, card in enumerate(cards, 1):
        rows = "".join(
            f'<div class="row"><p class="text">{html_escape(i["before"])}<mark>{html_escape(i["words"])}</mark>{html_escape(i["after"])}</p>'
            f'<div class="foot"><span class="where">Card {at} of {len(cards)} \u00b7 page {i["page"]}</span></div></div>'
            for i in card
        )
        out.append(f'<section class="card">{rows}</section>')
    return "\n" + "\n".join(out) + "\n"


def write(cal: Calibration, sample: MarkSample, out_dir: Path) -> Path:
    """Write the sample and its page into `out_dir`; returns the page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    page = render_page(cal, sample)
    store.write_model(out_dir / SAMPLE_FILE, sample)
    with open(out_dir / PAGE_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    return out_dir / PAGE_FILE


# --------------------------------------------------------------------------
# The answers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tally:
    """The answers on one set of drawn marks."""

    label: str
    drawn: int
    term: int = 0
    extent: int = 0
    not_term: int = 0
    unsure: int = 0

    @property
    def decided(self) -> int:
        return self.term + self.extent + self.not_term

    @property
    def unanswered(self) -> int:
        return self.drawn - self.decided - self.unsure


def wilson(hits: int, of: int) -> tuple[float, float] | None:
    """Wilson's 95% interval for a share of `hits` in `of`; None of nothing."""
    if of <= 0:
        return None
    share = hits / of
    width = 1 + _Z * _Z / of
    centre = (share + _Z * _Z / (2 * of)) / width
    half = _Z * math.sqrt(share * (1 - share) / of + _Z * _Z / (4 * of * of)) / width
    return max(0.0, centre - half), min(1.0, centre + half)


def _tally(label: str, items: Sequence[MarkItem], verdicts: Mapping[str, str]) -> Tally:
    given = Counter(verdicts[item.id] for item in items if item.id in verdicts)
    return Tally(label, len(items), given["term"], given["extent"], given["not"], given["unsure"])


def _same_sample(sample: MarkSample, answers: Judgements, strangers: bool = True) -> None:
    if answers.book != sample.book:
        raise MarkingError(f"the answers are of book {answers.book!r}, not {sample.book!r}")
    if answers.extraction != sample.extraction:
        raise MarkingError("the answers were made of another extraction of this book")
    if answers.sample != sample.digest:
        raise MarkingError(f"the answers are of sample {answers.sample}, not {sample.digest}: another draw")
    unknown = sorted(set(answers.verdicts) - {item.id for item in sample.items}) if strangers else ()
    if unknown:
        raise MarkingError(f"{len(unknown)} answer(s) name an item the sample does not hold, first {unknown[0]}")


def score(sample: MarkSample, answers: Judgements) -> tuple[Tally, ...]:
    """The answers by frame, and the added frame again by how many blocks
    the model located the keyword in. Answers of another book, another
    extraction, or another draw are refused, and so is an answer to an item
    the sample does not hold: nothing is matched up by guess."""
    _same_sample(sample, answers)
    if answers.check is not None:
        raise MarkingError(
            "the answers were given on a check page, whose marks were chosen by another reader's answers: "
            "no frame share can be read from them (read them with --agree)"
        )
    out = []
    for frame in FRAMES:
        items = [item for item in sample.items if item.frame == frame]
        if items:
            out.append(_tally(frame, items, answers.verdicts))
    added = [item for item in sample.items if item.frame == "added"]
    for label, keep in (
        ("added, located in 1 block", lambda n: n == 1),
        ("added, located in 2+ blocks", lambda n: n >= 2),
        ("added, not located as marked", lambda n: n == 0),
    ):
        items = [item for item in added if keep(item.support)]
        if items:
            out.append(_tally(label, items, answers.verdicts))
    return tuple(out)


def _share(hits: int, of: int) -> str:
    bounds = wilson(hits, of)
    if bounds is None:
        return "no answer to read"
    return f"{round(100 * hits / of)}% ({round(100 * bounds[0])} to {round(100 * bounds[1])})"


def render_score(sample: MarkSample, tallies: Sequence[Tally]) -> str:
    """Counts and shares only. Each row says what was not answered: a share
    is of the answered marks and of nothing else."""
    lines = [f"sample    {sample.digest}, book {sample.book}"]
    for t in tallies:
        holds = f" of {sample.frames[t.label]} in the frame" if t.label in sample.frames else ""
        lines.append(
            f"{t.label}: drawn {t.drawn}{holds}; term {t.term}, wrong extent {t.extent}, not a term {t.not_term}, "
            f"unsure {t.unsure}, not answered {t.unanswered}"
        )
        lines.append(
            f"    at its extent {_share(t.term, t.decided)}; touching a term {_share(t.term + t.extent, t.decided)}"
            + ("" if not t.unanswered else f"; {t.unanswered} unanswered, so this is not the sample that was drawn")
        )
    lines.append("Shares are of the marks answered term, wrong extent, or not a term; the interval is Wilson's at 95%.")
    lines.append("Not measured: terms nobody marked, roles other than term, and the marks left out of the frames.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# A check: a second reader over a first reader's answers
# --------------------------------------------------------------------------

CHECK_FILE = "check.json"
CHECK_SIZES: dict[str, int] = {"term": 3, "extent": 1, "not": 2}
CHECK_CELLS = ("added, located in 2+ blocks", "added, located in fewer", "registered", "printed")
TOLD = "keyword whose answer the second reader was told"
FIRST_SILENT = "mark the first reader did not answer"
_DECIDED = ("term", "extent", "not")


def _cell(item: MarkItem) -> str:
    if item.frame != "added":
        return item.frame
    return CHECK_CELLS[0] if item.support >= 2 else CHECK_CELLS[1]


def check_draw(
    sample: MarkSample,
    first: Judgements,
    *,
    first_sha: str,
    seed: int = 0,
    sizes: Mapping[str, int] = CHECK_SIZES,
    told: Iterable[str] = (),
) -> MarkCheck:
    """The marks a second reader is shown. Every mark the first reader left
    unsure; then, for each answer the first reader gave and each cell (the
    added frame by the model's support, registered, printed), up to
    `sizes[answer]` keywords drawn uniformly, and of each one mark drawn
    uniformly. A keyword is shown once. A keyword that holds an item of
    `told` is never drawn, and its marks are counted as left out."""
    _same_sample(sample, first)
    if first.check is not None:
        raise MarkingError("the first reader's answers were given on a check page; a check is drawn from answers to the marking page")
    by_id = {item.id: item for item in sample.items}
    told = tuple(sorted(set(told)))
    strangers = [i for i in told if i not in by_id]
    if strangers:
        raise MarkingError(f"{len(strangers)} told item(s) are not in the sample, first {strangers[0]}")
    told_words = {by_id[i].keyword for i in told}
    left: Counter[str] = Counter()
    chosen = [item for item in sample.items if first.verdicts.get(item.id) == "unsure"]
    taken = {item.keyword for item in chosen}
    left[FIRST_SILENT] = sum(item.id not in first.verdicts for item in sample.items)
    for verdict in _DECIDED:
        for cell in CHECK_CELLS:
            pool = [i for i in sample.items if first.verdicts.get(i.id) == verdict and _cell(i) == cell]
            left[TOLD] += sum(i.keyword in told_words for i in pool)
            words = sorted({i.keyword for i in pool} - told_words - taken)
            rng = random.Random(f"{seed}/{verdict}/{cell}")
            for word in rng.sample(words, max(0, min(sizes.get(verdict, 0), len(words)))):
                chosen.append(rng.choice([i for i in pool if i.keyword == word]))
                taken.add(word)
    random.Random(f"{seed}/check-order").shuffle(chosen)
    return MarkCheck(
        book=sample.book,
        extraction=sample.extraction,
        sample=sample.digest,
        first_sha=first_sha,
        seed=seed,
        sizes={v: sizes.get(v, 0) for v in _DECIDED},
        told=told,
        left_out={why: n for why, n in sorted(left.items()) if n},
        ids=tuple(item.id for item in chosen),
        first={item.id: first.verdicts[item.id] for item in chosen},
    )


def _shown_in(sample: MarkSample, check: MarkCheck) -> list[MarkItem]:
    if check.book != sample.book or check.extraction != sample.extraction or check.sample != sample.digest:
        raise MarkingError("the check was drawn from another sample; draw it again")
    by_id = {item.id: item for item in sample.items}
    missing = [i for i in check.ids if i not in by_id]
    if missing:
        raise MarkingError(f"the check names an item the sample does not hold: {missing[0]}")
    return [by_id[i] for i in check.ids]


def render_check_draw(sample: MarkSample, check: MarkCheck) -> str:
    """Counts only: what is shown, by the first reader's answer and by cell,
    and what was kept out. None of it is on the page."""
    items = _shown_in(sample, check)
    lines = [f"check     {check.digest} of sample {check.sample}, seed {check.seed}; first reader's file sha256 {check.first_sha[:12]}"]
    given = Counter(check.first[i.id] for i in items)
    lines.append(f"shown     {len(items)} marks, one card each: " + ", ".join(f"{v} {given[v]}" for v in (*_DECIDED, "unsure")))
    for cell in CHECK_CELLS:
        here = Counter(check.first[i.id] for i in items if _cell(i) == cell)
        lines.append(f"    {cell}: " + ", ".join(f"{v} {here[v]}" for v in (*_DECIDED, "unsure")))
    lines.append("left out  " + ("; ".join(f"{why} {n}" for why, n in sorted(check.left_out.items())) or "none"))
    return "\n".join(lines)


def check_page_data(cal: Calibration, sample: MarkSample, check: MarkCheck) -> dict:
    """What the check page is given: one card per mark, in the check's order,
    and the check's digest. Nothing of either reader's answers goes in."""
    data = _page_data(cal, sample, [(item,) for item in _shown_in(sample, check)])
    data["check"] = check.digest
    return data


def render_check_page(cal: Calibration, sample: MarkSample, check: MarkCheck) -> str:
    return _fill(_CHECK_PARTS, sample.book, check_page_data(cal, sample, check))


def write_check(cal: Calibration, sample: MarkSample, check: MarkCheck, out_dir: Path) -> Path:
    """Write the check and its page into `out_dir`; returns the page. The
    sample and its page are not touched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    page = render_check_page(cal, sample, check)
    store.write_model(out_dir / CHECK_FILE, check)
    with open(out_dir / PAGE_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    return out_dir / PAGE_FILE


def agree(sample: MarkSample, check: MarkCheck, second: Judgements) -> Counter:
    """(first reader's answer, second reader's answer) -> marks, over the
    marks the check shows; the second answer is "" where none was given.
    Answers not given on this check's page are refused."""
    items = _shown_in(sample, check)
    _same_sample(sample, second, strangers=False)
    if second.check != check.digest:
        raise MarkingError(
            "the answers were not given on this check's page"
            + ("" if second.check else ": they name no check, so they are answers to the marking page")
        )
    strangers = sorted(set(second.verdicts) - set(check.ids))
    if strangers:
        raise MarkingError(f"{len(strangers)} answer(s) name an item the check does not show, first {strangers[0]}")
    return Counter((check.first[item.id], second.verdicts.get(item.id, "")) for item in items)


DIGITS = {"1": "term", "2": "extent", "3": "not", "4": "unsure"}


def from_digits(check: MarkCheck, digits: str) -> Judgements:
    """A second reader's answers given as one digit per card, in the order
    the check shows them: 1 term, 2 wrong extent, 3 not a term, 4 unsure, 0 no
    answer. Spaces and commas are ignored. A string of another length is
    refused: nothing is matched up by guess."""
    given = [c for c in digits if not c.isspace() and c != ","]
    if len(given) != len(check.ids):
        raise MarkingError(f"{len(given)} answer(s) were given for the {len(check.ids)} cards the check shows")
    strange = sum(c not in DIGITS and c != "0" for c in given)
    if strange:
        raise MarkingError(f"{strange} character(s) are not an answer: 1 to 4, or 0 for none")
    verdicts = {item: DIGITS[c] for item, c in zip(check.ids, given) if c != "0"}
    return Judgements(book=check.book, extraction=check.extraction, sample=check.sample, verdicts=verdicts, check=check.digest)


def render_agree(check: MarkCheck, table: Mapping[tuple[str, str], int]) -> str:
    """Counts, and one share with its interval: the same answer, of the marks
    both readers decided. No frame share: the marks were chosen by the first
    reader's answers."""
    names = {"term": "term", "extent": "wrong extent", "not": "not a term", "unsure": "unsure", "": "not answered"}
    lines = [f"check     {check.digest} of sample {check.sample}, book {check.book}; first reader's file sha256 {check.first_sha[:12]}"]
    lines.append("first reader's answer -> second reader's: " + ", ".join(names[v] for v in (*_DECIDED, "unsure", "")))
    for first in (*_DECIDED, "unsure"):
        row = [table.get((first, second), 0) for second in (*_DECIDED, "unsure", "")]
        lines.append(f"    {names[first]:<13}{sum(row):>3} shown: " + ", ".join(f"{n}" for n in row))
    both = sum(n for (a, b), n in table.items() if a in _DECIDED and b in _DECIDED)
    same = sum(n for (a, b), n in table.items() if a in _DECIDED and a == b)
    side = sum(n for (a, b), n in table.items() if a in _DECIDED and b in _DECIDED and (a == "not") == (b == "not"))
    lines.append(f"same answer on {same} of {both} marks both readers decided: {_share(same, both)}")
    lines.append(f"same side (term or wrong extent against not a term) on {side} of {both}: {_share(side, both)}")
    unanswered = sum(n for (_, b), n in table.items() if not b)
    if unanswered:
        lines.append(f"{unanswered} shown mark(s) not answered: this is not the check that was drawn")
    lines.append("The interval is Wilson's at 95%. The marks were chosen by the first reader's answers and by frame, one per keyword:")
    lines.append("this says how often two readers agree on them, and no share of any frame can be read from it.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The page itself: one file, no request to anywhere
# --------------------------------------------------------------------------

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__KIND__: __BOOK__</title>
<style>
:root {
  --bg: #f6f4ef; --card: #ffffff; --ink: #1d1c1a; --soft: #6a665e; --line: #d9d4c8; --accent: #2f5d8a;
  --hl: #ffe08a; --hl-ink: #1d1c1a;
  --term: #2e7d4f; --extent: #b26a00; --not: #a33a32; --unsure: #5d6470;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #17181a; --card: #202225; --ink: #e8e6e1; --soft: #9a968d; --line: #35383d; --accent: #8fb8e0;
    --hl: #7a5c00; --hl-ink: #fff6d6;
    --term: #58b582; --extent: #e0a040; --not: #e07a70; --unsure: #9aa3b0;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.5 system-ui, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line); }
.bar, main, .how { max-width: 860px; margin: 0 auto; padding: 0 16px; }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; padding-top: 10px; padding-bottom: 10px; }
h1 { font-size: 18px; margin: 0; font-weight: 650; }
.count { color: var(--soft); font-variant-numeric: tabular-nums; flex: 1 1 260px; }
.count b { color: var(--ink); font-weight: 600; }
button { font: inherit; color: var(--ink); background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  padding: 5px 11px; cursor: pointer; }
button:hover { border-color: var(--accent); }
button.main { background: var(--accent); border-color: var(--accent); color: var(--bg); font-weight: 600; }
.how { color: var(--soft); font-size: 14px; padding-top: 14px; padding-bottom: 4px; }
.how dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; margin: 8px 0; }
.how dt { font-weight: 600; color: var(--ink); }
.how dd { margin: 0; }
kbd { font: 12px ui-monospace, Consolas, monospace; border: 1px solid var(--line); border-bottom-width: 2px;
  border-radius: 4px; padding: 0 5px; background: var(--card); color: var(--ink); }
.warn { color: var(--not); font-weight: 600; }
main { padding-top: 8px; padding-bottom: 60vh; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; margin: 12px 0; padding: 4px 16px;
  scroll-margin-top: 90px; }
.card.cur { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent); }
.row { padding: 10px 0; }
.row + .row { border-top: 1px dashed var(--line); }
.text { margin: 0 0 6px; overflow-wrap: anywhere; }
mark { background: var(--hl); color: var(--hl-ink); padding: 1px 2px; border-radius: 3px; font-weight: 600; }
.foot { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; }
.where { color: var(--soft); font-size: 13px; margin-right: auto; font-variant-numeric: tabular-nums; }
.foot button { font-size: 13px; padding: 3px 9px; }
.foot button[aria-pressed="true"] { color: var(--bg); font-weight: 600; }
.foot button[data-v="term"][aria-pressed="true"] { background: var(--term); border-color: var(--term); }
.foot button[data-v="extent"][aria-pressed="true"] { background: var(--extent); border-color: var(--extent); }
.foot button[data-v="not"][aria-pressed="true"] { background: var(--not); border-color: var(--not); }
.foot button[data-v="unsure"][aria-pressed="true"] { background: var(--unsure); border-color: var(--unsure); }
__STYLE__</style>
</head>
<body__BODY__>
<header>
  <div class="bar">
    <h1>__KIND__: __BOOK__</h1>
    <div class="count" id="count"></div>
    <button id="export" class="main" type="button">Export answers</button>__BUTTONS__
    <button id="clear" type="button">Clear answers</button>
  </div>
</header>
<div class="how">
__HOW__
</div>
<main id="cards">__STATIC__</main>
<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
  "use strict";
  var data = JSON.parse(document.getElementById("data").textContent);
  var KEY = __STORE__;
  var VERDICTS = [["term", "Game term"], ["extent", "Wrong extent"], ["not", "Not a term"], ["unsure", "Unsure"]];
  var verdicts = {};
  var kept = true;
  try { verdicts = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { kept = false; verdicts = {}; }
  var known = {};
  data.cards.forEach(function (card) { card.forEach(function (item) { known[item.id] = true; }); });
  Object.keys(verdicts).forEach(function (id) { if (!known[id]) { delete verdicts[id]; } });
  var total = Object.keys(known).length;
  var cur = 0;
  var cardEls = [];
  var buttons = {};

  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(verdicts)); } catch (e) { kept = false; }
    document.getElementById("warn").hidden = kept;
  }

  function paint() {
    var given = {term: 0, extent: 0, not: 0, unsure: 0};
    var answered = 0;
    Object.keys(known).forEach(function (id) {
      var v = verdicts[id];
      if (v) { answered += 1; given[v] += 1; }
      buttons[id].forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.v === v ? "true" : "false"); });
    });
    var done = data.cards.filter(function (card) { return card.every(function (i) { return verdicts[i.id]; }); }).length;
    document.getElementById("count").innerHTML = "<b>" + answered + "</b> of " + total + " marks answered, <b>" + done +
      "</b> of " + data.cards.length + " cards &middot; term " + given.term + ", extent " + given.extent + ", not " +
      given.not + ", unsure " + given.unsure;
  }

  function select(at, scroll) {
    cur = Math.max(0, Math.min(data.cards.length - 1, at));
    cardEls.forEach(function (el, i) { el.classList.toggle("cur", i === cur); });
    if (scroll && cardEls[cur]) { cardEls[cur].scrollIntoView({block: "center", behavior: "smooth"}); }
  }

  function answer(ids, verdict) {
    ids.forEach(function (id) { if (verdict) { verdicts[id] = verdict; } else { delete verdicts[id]; } });
    save();
    paint();
  }

  var host = document.getElementById("cards");__CLEAR__
  data.cards.forEach(function (card, at) {
    var el = document.createElement("section");
    el.className = "card";
    el.addEventListener("click", function () { select(at, false); });
    card.forEach(function (item) {
      var row = document.createElement("div");
      row.className = "row";
      var text = document.createElement("p");
      text.className = "text";
      var mark = document.createElement("mark");
      mark.textContent = item.words;
      text.append(document.createTextNode(item.before), mark, document.createTextNode(item.after));
      var foot = document.createElement("div");
      foot.className = "foot";
      var where = document.createElement("span");
      where.className = "where";
      where.textContent = item.id + " \\u00b7 page " + item.page + (item.folio !== item.page ? " (printed " + item.folio + ")" : "") +
        " \\u00b7 " + item.block;
      foot.append(where);
      buttons[item.id] = VERDICTS.map(function (pair) {
        var b = document.createElement("button");
        b.type = "button";
        b.dataset.v = pair[0];
        b.textContent = pair[1];
        b.addEventListener("click", function () { answer([item.id], verdicts[item.id] === pair[0] ? null : pair[0]); });
        foot.append(b);
        return b;
      });
      row.append(text, foot);
      el.append(row);
    });
    host.append(el);
    cardEls.push(el);
  });

  document.addEventListener("keydown", function (event) {
    if (event.ctrlKey || event.metaKey || event.altKey || !data.cards.length) { return; }
    var ids = data.cards[cur].map(function (item) { return item.id; });
    if (event.key >= "1" && event.key <= "4") {
      answer(ids, VERDICTS[Number(event.key) - 1][0]);
      select(cur + 1, true);
    } else if (event.key === "0") {
      answer(ids, null);
    } else if (event.key === "ArrowDown" || event.key === "j") {
      select(cur + 1, true);
    } else if (event.key === "ArrowUp" || event.key === "k") {
      select(cur - 1, true);
    } else {
      return;
    }
    event.preventDefault();
  });

  document.getElementById("export").addEventListener("click", function () {
    var out = {book: data.book, extraction: data.extraction, sample: data.sample, verdicts: verdicts__OUT__};
    var link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1) + "\\n"], {type: "application/json"}));
    link.download = __NAME__;
    document.body.append(link);
    link.click();
    link.remove();
  });

  document.getElementById("clear").addEventListener("click", function () {
    if (window.confirm("Clear every answer on this page? Export first if you want to keep them.")) {
      verdicts = {};
      save();
      paint();
    }
  });

__SCRIPT__  var first = data.cards.findIndex(function (card) { return !card.every(function (i) { return verdicts[i.id]; }); });
  select(first < 0 ? 0 : first, false);
  save();
  paint();
}());
</script>
</body>
</html>
"""

_MARKING_PARTS = {
    "__KIND__": "Marking",
    "__BUTTONS__": "",
    "__HOW__": """  Each card shows one or more printings of the same words, highlighted where a reader marked them as a term.
  Answer for the highlighted words in that sentence.
  <dl>
    <dt><kbd>1</kbd> Game term</dt><dd>a term of the game's rules, highlighted at its right extent</dd>
    <dt><kbd>2</kbd> Wrong extent</dt><dd>part of a term, or a term with more around it: the highlight is too short or too long</dd>
    <dt><kbd>3</kbd> Not a term</dt><dd>ordinary words here</dd>
    <dt><kbd>4</kbd> Unsure</dt><dd>no answer either way</dd>
  </dl>
  A key answers every printing on the current card and moves on; a button answers one printing.
  <kbd>&uarr;</kbd> <kbd>&darr;</kbd> move between cards, <kbd>0</kbd> clears the current card.
  Answers are kept in this browser only. <b>Export answers</b> saves them as a file that holds item numbers and answers, no book text.
  <span class="warn" id="warn" hidden>This browser is not keeping answers between visits: export before you close the page.</span>""",
    "__STORE__": '"ttrpg-marks:" + data.sample',
    "__OUT__": "",
    "__NAME__": '"marks-" + data.book + "-" + data.sample + ".json"',
    "__SCRIPT__": "",
    "__CLEAR__": "",
    "__STYLE__": "",
    "__BODY__": "",
}

_CHECK_PARTS = {
    "__CLEAR__": '\n  host.textContent = "";\n  document.getElementById("static").hidden = true;'
    '\n  document.body.classList.remove("still");',
    "__STYLE__": ".still header button, .still .live { display: none; }\n",
    "__BODY__": ' class="still"',
    "__KIND__": "Check",
    "__BUTTONS__": '\n    <button id="copy" type="button">Copy answers</button>',
    "__HOW__": """  Each card shows a passage of the book with some words highlighted.
  The question is the same on every card: is the highlighted part, exactly as highlighted, a word or name the game gives a meaning of its own?
  <dl>
    <dt><kbd>1</kbd> Game term</dt><dd>yes, and the highlight starts and stops in the right place</dd>
    <dt><kbd>2</kbd> Wrong extent</dt><dd>it touches a term, but the highlight is too short or too long</dd>
    <dt><kbd>3</kbd> Not a term</dt><dd>ordinary words here</dd>
    <dt><kbd>4</kbd> Unsure</dt><dd>the card does not show enough to tell</dd>
  </dl>
  There is no key to match: answer as you read it.
  <span class="live">A number key answers the current card and moves on; a button does the same for its card.
  <kbd>&uarr;</kbd> <kbd>&darr;</kbd> move between cards, <kbd>0</kbd> clears the current card.
  Answers are kept in this browser only. <b>Export answers</b> saves a file of item numbers and answers, no book text;
  <b>Copy answers</b> shows the same to copy and paste.</span>
  <span class="warn" id="warn" hidden>This browser is not keeping answers between visits: export or copy before you close the page.</span>
  <textarea id="copied" readonly hidden rows="6" style="width:100%;margin-top:8px;font:12px ui-monospace,Consolas,monospace"></textarea>
  <p id="static"><b>This view has no buttons.</b> Send your answers in the chat as one digit for each card, in card order,
  using the numbers above; 0 skips a card.</p>""",
    "__STORE__": '"ttrpg-check:" + data.check',
    "__OUT__": ", check: data.check",
    "__NAME__": '"check-" + data.book + "-" + data.check + ".json"',
    "__SCRIPT__": """  document.getElementById("copy").addEventListener("click", function () {
    var out = {book: data.book, extraction: data.extraction, sample: data.sample, verdicts: verdicts, check: data.check};
    var box = document.getElementById("copied");
    box.value = JSON.stringify(out);
    box.hidden = false;
    box.focus();
    box.select();
    if (navigator.clipboard && navigator.clipboard.writeText) { navigator.clipboard.writeText(box.value).catch(function () {}); }
  });

""",
}
