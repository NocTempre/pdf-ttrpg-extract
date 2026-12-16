"""Which game's statistics a passage prints, read from its field labels.

A book that prints one creature in two games prints each in that game's own
fields: one game's line reads `AC 14, HP 14, ATK 1 pick +3 (1d6), MV near,
S +2, ... AL L, LV 3`, another's `Spd 60', AC 6, HD 2, hp 12, ATK 1 ...,
Save D1, ML +1, AL N, XP 20`. A shape is a game's labels, each with the form
of the value printed after it; a passage is a stat line of the shape when it
holds at least `needs` different labels in that form.

`marks` are a game's rules written into running prose rather than a stat
line: a check against a difficulty, an ability's short name, a range word in
brackets, a page of the game's rulebook. They find text for a resolver or a
person to rule on; they decide nothing by themselves.

The notations are data (`games.toml`): a game's generic notation, not any
book's words (D149).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

GAMES_FILE = Path(__file__).with_name("games.toml")


@dataclass(frozen=True)
class Shape:
    """A game's stat-line fields and prose marks: label -> pattern."""

    name: str
    fields: tuple[tuple[str, re.Pattern[str]], ...]
    needs: int
    marks: tuple[tuple[str, re.Pattern[str]], ...] = ()
    cut: tuple[str, ...] = ()
    keep: tuple[re.Pattern[str], ...] = ()  # what else is set on one line, unbroken: a short bracketed group
    concepts: tuple[tuple[str, re.Pattern[str]], ...] = ()  # what a stat stands for, shared by games: concept -> this game's pattern


def _shape(name: str, entry: dict) -> Shape:
    return Shape(
        name,
        tuple((k, re.compile(v)) for k, v in entry.get("fields", {}).items()),
        int(entry["needs"]),
        tuple((k, re.compile(v)) for k, v in entry.get("marks", {}).items()),
        tuple(entry.get("cut", ())),
        tuple(re.compile(v) for v in entry.get("keep", ())),
        tuple((k, re.compile(v)) for k, v in entry.get("concepts", {}).items()),
    )


@lru_cache(maxsize=4)
def load(path: Path = GAMES_FILE) -> dict[str, Shape]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return {name: _shape(name, entry) for name, entry in data["games"].items()}


SHAPES: dict[str, Shape] = load()
SHADOWDARK = SHAPES["shadowdark"]
ACKS = SHAPES["acks"]

# A bracketed group: cut whole when it holds only a game's marks.
_BRACKET = re.compile(r"\s?\(([^()]{1,40})\)")


KEEP_MAX = 18  # letters a field's label and value may run to and still be set unbroken
_VALUE_END = re.compile(r"[,;(]")


def kept(text: str, shape: Shape) -> tuple[tuple[int, int], ...]:
    """(start, end) of each run of `text` set on one line, unbroken: each
    field's label with its value, to the next comma, semicolon or bracket
    (no more than `KEEP_MAX` letters, else to the end of the word the
    field's pattern ends in), and what the shape's `keep` patterns find."""
    out: list[tuple[int, int]] = []
    for _label, pattern in shape.fields:
        for m in pattern.finditer(text):
            stop = _VALUE_END.search(text, m.end())
            end = len(text) if stop is None else stop.start()
            if end - m.start() > KEEP_MAX:
                space = text.find(" ", m.end())
                end = len(text) if space < 0 else space
            out.append((m.start(), len(text[: end].rstrip())))
    for pattern in shape.keep:
        out.extend((m.start(), m.end()) for m in pattern.finditer(text))
    return tuple(sorted(set(out)))


def _segments(text: str) -> list[tuple[int, int]]:
    """(start, end) of each comma-separated part of `text`, a comma inside brackets not counted."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += ch in "([" and 1 or (-1 if ch in ")]" and depth else 0)
        if ch == "," and depth == 0:
            out.append((start, i))
            start = i + 1
    out.append((start, len(text)))
    return out


def trimmed(text: str, shape: Shape) -> str:
    """A stat line cut down to the fields the game's stat block prints (a
    monster's): each comma-separated part that holds none of the shape's
    fields left out (`Init +1`, `Surprise +1`), with its comma. The first
    part, which names what the line is for, stays."""
    keep = [text[s:e].strip() for k, (s, e) in enumerate(_segments(text)) if k == 0 or any(p.search(text[s:e]) for _k, p in shape.fields)]
    return ", ".join(keep) if keep else text


def concepts(text: str, shape: Shape) -> frozenset[str]:
    """What `text` prints a stat for, in the words games share (armour, hits, attack, ...)."""
    return frozenset(k for k, pattern in shape.concepts if pattern.search(text))


def labels(text: str, shape: Shape) -> tuple[str, ...]:
    """The shape's labels `text` prints with a value, in the shape's order."""
    return tuple(label for label, pattern in shape.fields if pattern.search(text))


def own_labels(text: str, shape: Shape, other: Shape) -> tuple[str, ...]:
    """The labels `text` prints that `other` does not also use in the same form."""
    theirs = set(labels(text, other))
    return tuple(label for label in labels(text, shape) if label not in theirs)


def is_stat_line(text: str, shape: Shape) -> bool:
    return len(labels(text, shape)) >= shape.needs


def which(text: str, shapes: tuple[Shape, ...] | None = None) -> str | None:
    """The one shape `text` is a stat line of, by its labels; None when none
    is, or more than one is as strongly."""
    shapes = tuple(SHAPES.values()) if shapes is None else shapes
    scored = sorted(((len(labels(text, s)), s.name) for s in shapes if is_stat_line(text, s)), reverse=True)
    if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
        return None
    return scored[0][1]


def marks(text: str, shape: Shape) -> tuple[tuple[str, int, int], ...]:
    """Each place `text` writes the shape's rules into prose: (kind, start, end)."""
    found = [(kind, m.start(), m.end()) for kind, pattern in shape.marks for m in pattern.finditer(text)]
    return tuple(sorted(found, key=lambda f: (f[1], f[2])))


def cuttable(text: str, shape: Shape) -> tuple[tuple[int, int], ...]:
    """Bracketed groups that hold only the shape's marks (and its `cut`
    words): (start, end) of each, the space before it included. Cutting them
    changes no other word. A bracket that holds anything else is not
    cuttable; it is a case to rule on."""
    words = "|".join(re.escape(w) for w in shape.cut)
    extra = re.compile(rf"\b(?:{words})\b\.?" if words else r"(?!)")
    out = []
    for m in _BRACKET.finditer(text):
        group = "(" + m.group(1) + ")"
        rest = group
        for _kind, pattern in shape.marks:
            rest = pattern.sub(" ", rest)
        rest = re.sub(r"[(),;\s]", "", extra.sub("", rest))
        if rest == "" and marks(group, shape):
            out.append((m.start(), m.end()))
    return tuple(out)


def cut(text: str, spans: tuple[tuple[int, int], ...]) -> str:
    """`text` without `spans`, nothing else touched."""
    out, at = [], 0
    for start, end in sorted(spans):
        out.append(text[at:start])
        at = end
    out.append(text[at:])
    return "".join(out)
