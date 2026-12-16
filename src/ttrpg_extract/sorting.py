"""What each passage is and who may read it, and the three
shorter versions of a book made from that (D124).

One request shows a model some pages as `srdcut.ask` would show them to a
reader, each sentence numbered, and asks for a kind of each passage and who
may read it (`READERS`): anyone, the judge alone because it is the judge's
work, or the judge alone because it would spoil play (D125). It points at passages and sentences by
number and writes no text. Passages are numbered within a request because a
model asked for block ids shortened four in ten of them. A number the request
did not show, a word the list does not hold, and a number the passage does not have are dropped and counted.

The versions are cuts of one text, printed by `srd`. Each is a `Recipe`,
the settings a build is made by (D139), and the named ones (`PRESETS`)
are:

- `srd`: the rules. What is read as lore, an example, a note, ready-made
  content or front matter is left out, with what the book's stored SRD
  readings and labels leave out already.
- `player`: everything but what is for the judge and what is a spoiler.
- `primer`: the lore anyone may read, and no rule.
- `judge`: everything but the front matter, for every reader (D145).
- `secrets`: what is for the judge only and what is a spoiler (D145).
- `lore`: the lore, for every reader, and no rule (D145).

A recipe that withholds a reader's passages keeps only what was read: a
passage or a sentence no answer covers is left out and counted, since it
may hold a secret.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from . import containers, gates, paths, srd, srdcut, store, textnorm
from .audience import _JUDGE, _example_block
from .calibration import Calibration
from .models import Block, PageRequest, RawTagResult, SrdReading

VERSION_PREFIX = "sort3"
TOOL_NAME = "record_sorting"
DEFAULT_MAX_TOKENS = 16_000
REQUEST_CHARS = 9_000
HEADINGS_BEFORE = 4

KINDS: Mapping[str, str] = {
    "rule": "anything that says how the game is played: a number, a roll, a cost, a limit, a condition, a procedure, an effect, or a table of them. A sentence that holds a rule and a description is a rule.",
    "lore": "the world and its people, and what a player's choices (a class, a people, a skill, a spell, a piece of gear) are like in that world, with no rule in it.",
    "example": "a worked example of play or of a rule, or a piece of one.",
    "note": "the author's advice, reasons, or explanation, or how to use the book, with no rule in it.",
    "content": "ready-made things to pick or roll: random tables, lists of names, templates, sample characters.",
    "front": "names of the makers, licence, contents, index, advertising.",
}
READERS: Mapping[str, str] = {
    "anyone": "what a player may read.",
    "judge": _JUDGE,
    "spoiler": "what would spoil play for a player who read it beforehand: a secret of an adventure or of the world, what a numbered room, an encounter or a hiding place holds, what a creature, a person or a place hides, how a trap or a riddle is undone, what is going to happen. Where `judge` fits too, it is a spoiler.",
}
HEADING_RULES: Mapping[str, str] = {
    "printed": "a heading goes when nothing printed stands under it",
    "walls": "and one that stands between two passages withheld from a reader goes too, since its words may tell what they hold",
    "under": "a heading stays only with a passage printed under it, by three ranks: as tall as the book's titles, display, body-size",
}
"""How a build leaves out headings, beside the passages it leaves out."""


@dataclass(frozen=True)
class Recipe:
    """What one build prints: the settings each version is made by (D139).

    `kinds` and `readers` are the answers printed. `unread` prints what no
    answer covers; a recipe that withholds a reader's passages cannot, since
    what was not read may be for the judge. `example_labels` leaves out a
    sentence that says itself it is an example. `labels` adds what the
    book's own labels and stored SRD readings leave out, and keeps an
    entry's name while any of it is printed. `headings` is one of
    `HEADING_RULES`. `only` words why a kind is out ("read as lore, and ONLY"),
    and the book's wording for each kind is used without it. `subjects`, when
    any, prints only passages under a heading that names one of them, whole
    words, a plural too ("fighter" is in "Fighters", not in "Firefighting"):
    the headings are the book's own containers (`containers.headings_over`),
    made from the layout, so every book has them, and its bookmarks where it
    has them, which nest deeper (`navigation.sections`) (D142). `redact`
    applies the book's stored redactions (`srdredact`): each rewording is
    printed with a footnote of its original, so the build is written as
    Markdown only, and a book with none stored is not built (D144)."""

    kinds: frozenset[str]
    readers: frozenset[str]
    unread: bool = False
    example_labels: bool = False
    labels: bool = False
    headings: str = "printed"
    only: str = ""
    subjects: frozenset[str] = frozenset()
    redact: bool = False
    compact: bool = False

    def problem(self) -> str:
        """Why these settings make no build, or ''."""
        if not self.kinds or not self.kinds <= set(KINDS):
            return f"the kinds printed are some of: {', '.join(KINDS)}"
        if not self.readers or not self.readers <= set(READERS):
            return f"the readers are some of: {', '.join(READERS)}"
        if self.unread and self.readers != set(READERS):
            return "a build that withholds a reader's passages leaves out what no answer covers, since it may be for the judge"
        if self.headings not in HEADING_RULES:
            return f"the heading rule is one of: {', '.join(HEADING_RULES)}"
        if any(not textnorm.keyed(s)[0] or len(s) > 60 for s in self.subjects):
            return "a subject is a word or a few, with a letter or a figure, of 60 characters at most"
        if self.compact and self.redact:
            return "terse lines are not redacted: a redaction is made for the book's words, which the lines replace"
        return ""

    def settings(self) -> dict:
        """The settings as a build record holds them."""
        return {f.name: sorted(v) if isinstance(v := getattr(self, f.name), frozenset) else v for f in fields(self)}

    @classmethod
    def of(cls, held: Mapping) -> Recipe:
        """The recipe a build record holds; ValueError when it makes no build."""
        known = {f.name for f in fields(cls)}
        if not isinstance(held, Mapping) or not {"kinds", "readers"} <= set(held) or set(held) - known:
            raise ValueError(f"settings are {', '.join(sorted(known))}, with kinds and readers")
        if not all(isinstance(held.get(k, ()), (list, tuple)) for k in ("kinds", "readers", "subjects")):
            raise ValueError("kinds, readers and subjects are lists")
        made = cls(**{k: frozenset(" ".join(str(x).split()) for x in v) if k == "subjects" else frozenset(v) if k in ("kinds", "readers") else v for k, v in held.items()})
        if not all(isinstance(getattr(made, k), bool) for k in ("unread", "example_labels", "labels", "redact", "compact")) or not isinstance(made.only, str) or not all(isinstance(x, str) for x in (*made.kinds, *made.readers)):
            raise ValueError("unread, example_labels, labels, redact and compact are true or false, and only is words")
        if why := made.problem():
            raise ValueError(why)
        return made


@dataclass(frozen=True)
class Preset:
    title: str
    recipe: Recipe


_ALL_READERS = frozenset(READERS)
PRESETS: Mapping[str, Preset] = {
    "srd": Preset("SRD: the rules only, with no examples and no lore",
                  Recipe(kinds=frozenset({"rule"}), readers=_ALL_READERS, unread=True, example_labels=True, labels=True)),
    "player": Preset("Player version: no spoilers, and nothing for the judge only",
                     Recipe(kinds=frozenset(KINDS) - {"front"}, readers=frozenset({"anyone"}), headings="walls")),
    "primer": Preset("Primer: the lore and what the players' choices are like, with no rules, no spoilers and nothing for the judge",
                     Recipe(kinds=frozenset({"lore"}), readers=frozenset({"anyone"}), example_labels=True, headings="under", only="a primer holds lore only")),
    "judge": Preset("The judge's book: everything but the front matter, for every reader, with what no answer covers",
                    Recipe(kinds=frozenset(KINDS) - {"front"}, readers=_ALL_READERS, unread=True)),
    "secrets": Preset("What the players are not told: what is for the judge only and the spoilers",
                      Recipe(kinds=frozenset(KINDS) - {"front"}, readers=frozenset({"judge", "spoiler"}))),
    "lore": Preset("Lore: the setting with no rules, spoilers and the judge's lore with it",
                   Recipe(kinds=frozenset({"lore"}), readers=_ALL_READERS, example_labels=True, headings="under", only="this build holds lore only")),
    "ultra": Preset("Ultra-lite: the player's rules said in terse lines, with no examples, no lore and nothing for the judge",
                    Recipe(kinds=frozenset({"rule"}), readers=frozenset({"anyone"}), example_labels=True, labels=True, headings="walls", compact=True)),
}
"""The named versions, each a recipe (D139)."""

VERSIONS: Mapping[str, str] = {name: p.title for name, p in PRESETS.items()}
CUSTOM = "custom"
"""A build made by settings that are no preset's."""


def preset_of(recipe: Recipe) -> str:
    """The name of the preset these settings are, or `CUSTOM`."""
    return next((name for name, p in PRESETS.items() if p.recipe == recipe), CUSTOM)


def describe(recipe: Recipe) -> str:
    """A build's settings in words: a preset's title, or what is printed and for whom."""
    if (name := preset_of(recipe)) != CUSTOM:
        return PRESETS[name].title
    readers = "every reader" if recipe.readers == set(READERS) else " and ".join(r for r in READERS if r in recipe.readers)
    about = (f"; only under headings naming {', '.join(sorted(recipe.subjects, key=str.casefold))}" if recipe.subjects else "") + (
        "; with the setting's names taken out, as Markdown" if recipe.redact else "") + ("; said in terse lines" if recipe.compact and preset_of(replace(recipe, subjects=frozenset())) == CUSTOM else "")
    if (name := preset_of(replace(recipe, subjects=frozenset(), redact=False))) != CUSTOM:
        return PRESETS[name].title + about
    return f"Own settings: {', '.join(k for k in KINDS if k in recipe.kinds)}, for {readers}" + (", with what no answer covers" if recipe.unread else "") + about

APART: tuple[str, ...] = ("wiki", "snips")
"""What the Build tab makes that is no version: each its own command, with no settings."""

BUILDS: Mapping[str, str] = {**VERSIONS, CUSTOM: "Your own settings: pick below what is printed and for whom",
                             "snips": "Rule snips: a table locating each rule passage, value and keyword, a line each, to look a rule up by; with no model", "wiki": "TiddlyWiki: each section and each index term a tiddler, cross-linked within the books picked, with no model"}
"""What the Build tab makes: the versions, and outputs made from the source documents alone."""

JUDGE_ONLY = "for the judge only"
SPOILER = "a spoiler"
_WITHHELD = {"judge": JUDGE_ONLY, "spoiler": SPOILER, "anyone": "for any reader, and this build holds what is withheld from players"}
NOT_READ = "not read, so it may be for the judge"
OFF_SUBJECT = "under no heading that names a subject asked for"
FRONT = "read as front matter"
HEADINGS = ("heading", "section_heading")

SYSTEM_PROMPT = f"""\
You are the sorting step of a pipeline that makes shorter versions of a tabletop roleplaying book from its own text. You say what each passage is and who may read it. You never rewrite, rate, or summarize.

The user message shows passages of the book in reading order. Each passage is headed by its number, its page, and what the layout calls it, and its sentences are numbered [1], [2], and so on. A heading has no number: it is shown so that you know where a passage stands, and gets no answer.

Give every passage one kind:
{chr(10).join(f"- {kind}: {means}" for kind, means in KINDS.items())}

Give every passage one reader:
{chr(10).join(f"- {reader}: {means}" for reader, means in READERS.items())}

Put all passages with the same answer together in one group, with `sentences` empty. Where the sentences of one passage differ in kind or in who may read them, give that passage groups of its own, one passage each, with the numbers of the sentences, and cover every sentence.

Leave no passage out. Call the {TOOL_NAME} tool exactly once."""


# --------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------


def build_requests(cal: Calibration, pages: Iterable[int] | None = None, blocks: Iterable[str] | None = None) -> tuple[PageRequest, ...]:
    """Whole pages in reading order, packed up to `REQUEST_CHARS`. A block's
    text in a request is the text shown: its sentences numbered."""
    on, only = None if pages is None else set(pages), None if blocks is None else set(blocks)
    held = gates.not_to_print(cal)
    runs: list[tuple[int, list[Block], list[Block]]] = []
    headings: list[Block] = []
    size = 0
    for place, block in enumerate(cal.flow):
        heading = cal.kind(block) in HEADINGS
        what = None if block.id in held else srdcut._shown(cal, block)
        if what is not None and (on is None or block.page in on) and (only is None or block.id in only):
            if not runs or size > REQUEST_CHARS or (size + len(what[0]) > REQUEST_CHARS and runs[-1][1][-1].page != block.page):
                runs.append((place, [], headings[-HEADINGS_BEFORE:]))
                size = 0
            runs[-1][1].append(block.model_copy(update={"text": what[0]}))
            size += len(what[0])
        if heading and what is not None:
            headings.append(block)
    return tuple(
        PageRequest(
            request_id=f"{cal.book.book}-s{place:05d}", book=cal.book.book, page=shown[0].page, blocks=tuple(shown), context_before=tuple(before),
            cues={b.id: "heading" for b in shown if cal.kind(b) in HEADINGS},
        )
        for place, shown, before in runs
    )


def numbered(request: PageRequest) -> dict[int, str]:
    """Number -> block id of the passages of a request, headings apart, in the order shown."""
    return dict(enumerate((b.id for b in request.blocks if b.id not in request.cues), 1))


def render(request: PageRequest) -> str:
    before = "".join(f"- {' '.join(b.text.split())[:120]}\n" for b in request.context_before)
    number = {i: n for n, i in numbered(request).items()}
    shown = "\n".join(f"{f'## {number[b.id]} | ' if b.id in number else '# heading | '}p{b.page}{'' if b.id in request.cues else f' | {b.label}'}\n{b.text}\n" for b in request.blocks)
    return (f"Headings before these passages:\n{before}\n" if before else "") + shown


def tool_definition() -> dict:
    group = {
        "type": "object",
        "properties": {
            "passages": {"type": "array", "items": {"type": "integer"}, "description": "The numbers of the passages this answer is for."},
            "sentences": {"type": "array", "items": {"type": "integer"}, "description": "Empty for whole passages; else the numbers of the sentences of the one passage given."},
            "kind": {"type": "string", "enum": list(KINDS)},
            "reader": {"type": "string", "enum": list(READERS), "description": "Who may read it."},
        },
        "required": ["passages", "sentences", "kind", "reader"],
        "additionalProperties": False,
    }
    schema = {"type": "object", "properties": {"groups": {"type": "array", "items": group}}, "required": ["groups"], "additionalProperties": False}
    return {"name": TOOL_NAME, "description": "Record what each passage is and who may read it.", "input_schema": schema}


def version() -> str:
    b = [_example_block(n, 1, f"#/texts/{n}", "text", f"[1] Zorbil {n}.") for n in range(3)]
    probe = render(PageRequest(request_id="x", book="x", page=1, blocks=tuple(b[1:]), context_before=(b[0],), cues={b[1].id: "heading"}))
    whole = json.dumps([SYSTEM_PROMPT, tool_definition(), probe], sort_keys=True)
    return f"{VERSION_PREFIX}-{hashlib.sha256(whole.encode()).hexdigest()[:10]}"


def spec():
    """This request as the batch tagger takes it."""
    from .tagger import PromptSpec

    return PromptSpec(SYSTEM_PROMPT, TOOL_NAME, tool_definition, render, version())


# --------------------------------------------------------------------------
# The answers, read against what was shown
# --------------------------------------------------------------------------

Answer = tuple[str, str]  # (kind, who may read it)


@dataclass
class Sorted:
    """What the answers say of the blocks shown, and what was dropped."""

    shown: dict[str, str] = field(default_factory=dict)  # block id -> its text as it was shown; headings apart
    whole: dict[str, Answer] = field(default_factory=dict)
    parts: dict[str, dict[int, Answer]] = field(default_factory=dict)
    dropped: Counter[str] = field(default_factory=Counter)
    failed: int = 0  # requests with no usable answer

    def still_reads(self, cal: Calibration) -> list[str]:
        """The answered blocks whose text is what was shown, in reading order."""
        return [b.id for b in cal.flow if (b.id in self.whole or b.id in self.parts) and (now := srdcut._shown(cal, b)) is not None and now[0] == self.shown.get(b.id)]


def verify_all(requests: Sequence[PageRequest], raws: Sequence[RawTagResult]) -> Sorted:
    """Every answer read against its own request. The first answer for a
    passage or a sentence stands; nothing is repaired."""
    by_id, out = {r.request_id: r for r in raws}, Sorted()
    for request in requests:
        mine = {b.id: b.text for b in request.blocks if b.id not in request.cues}
        out.shown.update(mine)
        by_number = numbered(request)
        raw = by_id.get(request.request_id)
        groups = raw.payload.get("groups") if raw is not None and raw.error is None and raw.payload else None
        if not isinstance(groups, list):
            out.failed += bool(mine)
            continue
        for group in groups:
            given, numbers, kind, reader = (group.get(k) for k in ("passages", "sentences", "kind", "reader")) if isinstance(group, dict) else (None,) * 4
            if reader is None and isinstance(group, dict) and isinstance(group.get("judge"), bool):
                reader = "judge" if group["judge"] else "anyone"  # the request before `sort3` asked for the judge alone
            if reader not in READERS or not all(isinstance(x, list) and all(type(n) is int for n in x) for x in (given, numbers)):
                out.dropped["not an answer"] += 1
                continue
            if kind not in KINDS:
                out.dropped["a kind that is not in the list"] += 1
                continue
            if numbers and len(given) != 1:
                out.dropped["sentence numbers for more than one passage"] += 1
                continue
            for i in (by_number.get(n) for n in given):
                if i is None:
                    out.dropped["a passage number that was not shown"] += 1
                elif not numbers:
                    if i in out.whole:
                        out.dropped["answered twice"] += 1
                    else:
                        out.whole[i] = (kind, reader)
                else:
                    for n in numbers:
                        if f"[{n}] " not in mine[i]:
                            out.dropped["a sentence number the passage does not have"] += 1
                        elif out.parts.setdefault(i, {}).setdefault(n, (kind, reader)) != (kind, reader):
                            out.dropped["answered twice"] += 1
    for i in [i for i in out.parts if i in out.whole]:
        out.dropped["sentences of a passage also answered whole"] += 1
        del out.parts[i]
    return out


def render_summary(found: Sorted) -> str:
    kinds = Counter(kind for kind, _ in found.whole.values())
    readers = Counter(reader for _, reader in found.whole.values())
    unread = len(found.shown) - len(found.whole) - len(found.parts)
    return (
        f"sorted    {len(found.whole)} passage(s) whole: {', '.join(f'{n} {k}' for k, n in kinds.most_common()) or 'none'}; {readers['judge']} for the judge only, {readers['spoiler']} a spoiler\n"
        f"          {len(found.parts)} by sentence; {unread} of {len(found.shown)} shown got no answer; {found.failed} request(s) with none\n"
        f"dropped   {', '.join(f'{n} {why}' for why, n in found.dropped.most_common()) or 'nothing'}"
    )


def stored(root: Path, cal: Calibration) -> tuple[Sorted | None, str]:
    """(the book's newest collected answers, the run's name), or (None, why)."""
    home = paths.book_dir(root, cal.book.book) / "sort"
    for raw in sorted(home.glob("*/*/raw.jsonl"), key=lambda p: -p.stat().st_mtime):
        if store.read_json(raw.with_name("batch.json")).get("extraction") == cal.book.extraction_id:  # type: ignore[union-attr]
            found = verify_all(store.read_jsonl(raw.with_name("requests.jsonl"), PageRequest), store.read_jsonl(raw, RawTagResult))
            return found, f"{raw.parent.parent.name}/{raw.parent.name}"
    return None, "its passages have not been sorted (`sort`), or were in another extraction"


# --------------------------------------------------------------------------
# The versions
# --------------------------------------------------------------------------


def recipe_of(which: str | Recipe) -> Recipe:
    """A preset's recipe by its name, or the recipe itself."""
    if isinstance(which, Recipe):
        return which
    if which not in PRESETS:
        raise ValueError(f"no such version: {which}")
    return PRESETS[which].recipe


def _why_out(kind: str, reader: str, recipe: Recipe) -> str | None:
    """Why a build leaves out what got this answer, or None when it keeps it."""
    if reader not in recipe.readers:
        return _WITHHELD[reader]
    if kind in recipe.kinds:
        return None
    if kind == "front":
        return FRONT
    return f"read as {kind}, and {recipe.only}" if recipe.only else srdcut.READ_AS.get(kind, f"read as a {kind}")


def _headings_out(cal: Calibration, out: Mapping[str, str], rule: str) -> dict[str, str]:
    """Headings a build leaves out beside those `compose` does (`HEADING_RULES`).
    It keeps a heading that holds nothing in the book itself, which is often a
    line read as a heading. `under` keeps only headings with a passage of the
    build under them, by three ranks: as tall as the book's titles, display,
    body-size. `walls` leaves out one that stands between two passages
    withheld from a reader, since its words may tell what they hold."""
    if rule == "printed":
        return {}
    tall, gone, under = srd.tall_headings(cal), {}, [False] * 3
    after: str | None = None  # why the next passage is out; None when it is printed
    waiting: list[str] = []  # headings since that passage
    for block in reversed(cal.flow):
        kind = cal.kind(block)
        if kind not in HEADINGS:
            if rule == "walls" and {after, out.get(block.id)} <= set(_WITHHELD.values()):
                gone.update(dict.fromkeys(waiting, out[block.id]))
            after, waiting = out.get(block.id), []
            under = under if block.id in out else [True] * 3
            continue
        waiting.append(block.id)
        rank = 0 if block.id in tall else 1 if kind == "heading" else 2
        if rule == "under" and not under[rank]:
            gone[block.id] = srd.HEADS_NOTHING
        under = [u and r < rank for r, u in enumerate(under)]
    return gone


def cut(cal: Calibration, found: Sorted | None, which: str | Recipe, readings: Sequence[SrdReading] = (), sections: Mapping[str, Sequence[str]] | None = None) -> srdcut.Made:
    """What the version leaves out, by a preset's name or a recipe. Answers
    are used only where the block still reads as it was shown. `sections`
    are the bookmark titles over each block (`navigation.sections`), read
    beside the layout's headings when the recipe names subjects."""
    recipe, found = recipe_of(which), found or Sorted()
    if why := recipe.problem():
        raise ValueError(why)
    off: set[str] = set()
    if recipe.subjects:
        over, marks = containers.headings_over(cal), sections or {}
        off = {b.id for b in cal.flow if not any(textnorm.holds_words(h, s) for h in (*over.get(b.id, ()), *marks.get(b.id, ())) for s in recipe.subjects)}
    blocks: dict[str, str] = {}
    sentences: dict[str, dict[int, str]] = {}
    stale = 0
    for block in cal.flow:
        if cal.kind(block) in HEADINGS:
            continue  # a heading goes when nothing is printed under it
        if block.id in off:
            blocks[block.id] = OFF_SUBJECT
            continue
        now = srdcut._shown(cal, block)
        if now is None:
            continue
        read = block.id in found.whole or block.id in found.parts
        if read and found.shown.get(block.id) != now[0]:
            stale, read = stale + 1, False
        if not read:
            if not recipe.unread:
                blocks[block.id] = NOT_READ
        else:
            part = found.parts.get(block.id) or dict.fromkeys(range(1, now[1] + 1), found.whole.get(block.id))
            named = {n: _why_out(*part[n], recipe) if n in part else None if recipe.unread else NOT_READ for n in range(1, now[1] + 1)}
            if recipe.example_labels and block.label != "table":  # a sentence that says itself it is an example, whatever was read
                line = srd.line_of(cal, block)[0]
                named.update({n: srdcut.EXAMPLE_LABEL for n, (a, b) in enumerate(srd.sentences(line), 1) if not named[n] and srdcut.example_label(line[a:b])})
            out = {n: why for n, why in named.items() if why}
            if len(out) == now[1]:
                blocks[block.id] = Counter(out.values()).most_common(1)[0][0]
            elif out:
                sentences[block.id] = out
    if not recipe.labels:
        blocks.update(_headings_out(cal, blocks, recipe.headings))
        return srdcut.Made(srd.Cut(blocks=blocks, sentences=sentences, asked=frozenset(found.shown)), 0, len(blocks), len(sentences), stale)
    # What the labels and the stored readings leave out, and what was read here.
    base = srdcut.cut(cal, readings)
    whole = {**blocks, **base.cut.blocks}
    whole.update(_headings_out(cal, whole, recipe.headings))
    parts = {i: {**sentences.get(i, {}), **base.cut.sentences.get(i, {})} for i in {*sentences, *base.cut.sentences} if i not in whole}
    for i, out in parts.items():  # an entry's name stays on it while any of it is printed, unless it is withheld from a reader or was not read
        line = srd.line_of(cal, cal.by_id[i])[0]
        spans = srd.sentences(line)
        if 1 in out and len(out) < len(spans) and out[1] not in {*_WITHHELD.values(), NOT_READ} and srdcut.name_label(line[slice(*spans[0])]):
            del out[1]
    made = replace(base.cut, blocks=whole, sentences={i: out for i, out in parts.items() if out}, asked=base.cut.asked | frozenset(found.shown))
    return srdcut.Made(made, base.by_label, len(whole) - base.by_label, len(made.sentences), base.stale + stale, base.names_kept)
