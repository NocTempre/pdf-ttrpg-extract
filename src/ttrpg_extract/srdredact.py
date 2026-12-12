"""Names of a setting taken out of a composition, after the cut.

The cut (`srdcut`) leaves out whole blocks and whole sentences and changes no
word. Three things it cannot do are done here, on the composed nodes, and
only where the caller asks for them:

- a row or a column of a table is left out;
- a sentence, a heading or a cell is printed in other words (a rewording),
  and a footnote gives the original with `REDACTED` over each listed name;
- the nodes are searched for the listed names, so what is left is counted.

Nothing here decides what to take out. A stored `SrdRedaction` names every
row, column and line together with the text it was made from, and each is
refused and counted when the composition no longer holds that text. A
rewording is checked, never trusted: it holds no listed name, it adds no
figure, and the words it puts in are counted.

A rewording is the one place this tool prints words the book does not hold.
It is printed only with its footnote, and the footnote is made here from the
stored original, so the two cannot drift apart.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from . import srd
from .models import SrdRedaction, SrdRewording

REDACTED = "REDACTED"
NOTE_OPEN, NOTE_CLOSE = "", ""  # around a footnote's number inside a node's words; private-use, so never the book's
NOTE = re.compile(f"{NOTE_OPEN}(\\d+){NOTE_CLOSE}")
EVERY_ROW = "every row was left out as naming the setting"

_LETTER = r"[^\W\d_]"
_FIGURE = re.compile(r"\d+(?:[.,/]\d+)*")
_WORD = re.compile(r"[^\W_]+")


def pattern(names: Iterable[str]) -> re.Pattern[str] | None:
    """The listed names as one search. A name is matched as whole words in
    any case; a trailing `*` takes any ending (a people from a land), and a
    leading `=` matches in the name's own case only. Of two names that begin
    at the same place the one with more letters is taken, so a name of two
    words is covered whole where its first word is listed too. None when no
    name is listed."""
    any_case: list[tuple[int, str]] = []
    own_case: list[tuple[int, str]] = []
    for name in names:
        name = name.strip()
        if not name:
            continue
        own = name.startswith("=")
        name = name.lstrip("=")
        ending = f"{_LETTER}*" if name.endswith("*") else ""
        words = r"\s+".join(re.escape(w) for w in name.rstrip("*").split())
        if words:
            (own_case if own else any_case).append((len(name.rstrip("*")), words + ending))
    if not any_case and not own_case:
        return None
    longest_first = lambda found: [words for _, words in sorted(found, key=lambda f: -f[0])]  # noqa: E731
    parts = longest_first(own_case)
    if any_case:
        parts.insert(0, f"(?i:{'|'.join(longest_first(any_case))})")
    return re.compile(f"(?<!{_LETTER})(?:{'|'.join(parts)})(?!{_LETTER})")


def without_notes(text: str) -> str:
    return NOTE.sub("", text)


def footnote(original: str, names: re.Pattern[str] | None, redact: Sequence[str] = ()) -> str:
    """The original with `REDACTED` over each span the rewording names and
    over each listed name."""
    for span in sorted(redact, key=len, reverse=True):
        original = original.replace(span, REDACTED)
    return names.sub(REDACTED, original) if names is not None else original


def _figures(text: str) -> Counter[str]:
    return Counter(_FIGURE.findall(text))


def words_put_in(original: str, reworded: str) -> int:
    """Words of the rewording the original does not hold, each as often as
    it stands there."""
    return sum((Counter(w.lower() for w in _WORD.findall(reworded)) - Counter(w.lower() for w in _WORD.findall(original))).values())


# --------------------------------------------------------------------------
# Taking a redaction: answers read against the composition
# --------------------------------------------------------------------------


def take(comp: srd.Composition, extraction: str, lines: Iterable[str], names: Sequence[str], source: str) -> SrdRedaction:
    """Answers read against the composition they are for. Each is a JSON
    object on a line of its own:

        {"id": block, "original": text, "reworded": text, "redact": [spans]}
        {"id": table, "row": r, "column": c, "reworded": text, "redact": [spans]}
        {"id": table, "row": r}          the row is left out
        {"id": table, "column": c}       the column is left out

    Rows and columns count from 0 in the table as it is composed. The text a
    row, a column or a cell holds is stored with it. An answer is dropped,
    and counted by why, when it is no such object, names a block that is not
    printed, text the block does not hold exactly once, or a row or column
    the table does not have; and a rewording is dropped when it still holds
    a listed name, adds a figure, or rewords a line that names nothing.
    Nothing is repaired."""
    rx = pattern(names)
    by_block: dict[str, srd.Node] = {}
    for node in comp.nodes:
        by_block[node.block_id] = node
        for joined in node.joined:
            by_block[joined] = node
    rewordings: list[SrdRewording] = []
    rows: dict[str, dict[int, tuple[str, ...]]] = {}
    columns: dict[str, dict[int, tuple[str, ...]]] = {}
    dropped: Counter[str] = Counter()
    seen: set[tuple] = set()

    def stands(original: str, reworded: str, redact: Sequence[str]) -> str | None:
        if rx is not None and rx.search(reworded):
            return "a rewording that still holds a listed name"
        if any(span not in original for span in redact):
            return "a span to redact that the original does not hold"
        if not redact and (rx is None or not rx.search(original)):
            return "a rewording of text that names nothing"
        if _figures(reworded) - _figures(original):
            return "a rewording that adds a figure"
        return None

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError:
            answer = None
        if not isinstance(answer, dict) or not isinstance(answer.get("id"), str):
            dropped["not an answer"] += 1
            continue
        node = by_block.get(answer["id"])
        if node is None:
            dropped["a block that is not printed"] += 1
            continue
        row, column, reworded = answer.get("row"), answer.get("column"), answer.get("reworded")
        redact = answer.get("redact") or []
        if not isinstance(redact, list) or not all(isinstance(s, str) and s for s in redact):
            dropped["not an answer"] += 1
            continue
        if node.kind != "table":
            original = answer.get("original")
            if row is not None or column is not None or not isinstance(original, str) or not isinstance(reworded, str) or not original or not reworded.strip():
                dropped["not an answer"] += 1
            elif node.text.count(original) != 1:
                dropped["text the block does not hold exactly once"] += 1
            elif (why := stands(original, reworded, redact)) is not None:
                dropped[why] += 1
            elif (answer["id"], original) in seen:
                dropped["a line answered twice"] += 1
            else:
                seen.add((answer["id"], original))
                rewordings.append(SrdRewording(id=answer["id"], original=original, reworded=reworded, redact=tuple(redact)))
            continue
        whole = lambda n: isinstance(n, int) and not isinstance(n, bool)  # noqa: E731
        if row is not None and (not whole(row) or not 0 <= row < len(node.rows)):
            dropped["a row the table does not have"] += 1
        elif column is not None and (not whole(column) or not any(0 <= column < len(r) for r in node.rows)):
            dropped["a column the table does not have"] += 1
        elif row is not None and column is not None:
            if column >= len(node.rows[row]) or not isinstance(reworded, str):
                dropped["a cell the table does not have"] += 1
            elif (why := stands(node.rows[row][column], reworded, redact)) is not None:
                dropped[why] += 1
            elif (answer["id"], row, column) in seen:
                dropped["a line answered twice"] += 1
            else:
                seen.add((answer["id"], row, column))
                rewordings.append(SrdRewording(id=answer["id"], row=row, column=column, original=node.rows[row][column], reworded=reworded, redact=tuple(redact)))
        elif row is not None:
            rows.setdefault(answer["id"], {})[row] = node.rows[row]
        elif column is not None:
            columns.setdefault(answer["id"], {})[column] = tuple(r[column] for r in node.rows if column < len(r))
        else:
            dropped["not an answer"] += 1
    return SrdRedaction(
        book=comp.book,
        extraction=extraction,
        source=source,
        names=tuple(n.strip() for n in names if n.strip()),
        rewordings=tuple(rewordings),
        rows={i: dict(sorted(r.items())) for i, r in rows.items()},
        columns={i: dict(sorted(c.items())) for i, c in columns.items()},
        dropped=dict(dropped),
    )


# --------------------------------------------------------------------------
# Applying redactions to a composition
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Applied:
    """A composition with its redactions applied, and what was done."""

    comp: srd.Composition
    notes: tuple[tuple[int, str], ...] = ()  # (number, the original with REDACTED), in the order the file prints them
    reworded: int = 0  # sentences, headings and cells printed in other words
    rows: int = 0
    columns: int = 0
    tables_emptied: tuple[str, ...] = ()  # tables with no row left, left out whole
    stale: tuple[str, ...] = ()  # blocks whose text is no longer what a redaction was made from
    put_in: int = 0  # words the rewordings hold that their originals do not
    most_put_in: int = 0  # the most in one rewording
    figures_gone: tuple[str, ...] = ()  # blocks where a rewording lost a figure of its original
    names_left: tuple[str, ...] = ()  # blocks still printed with a listed name
    names: int = 0  # names listed


def _mark(number: int) -> str:
    return f"{NOTE_OPEN}{number}{NOTE_CLOSE}"


def apply(comp: srd.Composition, redactions: Sequence[SrdRedaction]) -> Applied:
    """The composition with every stored row and column left out and every
    stored rewording in place of its original, a footnote's mark after each.
    A row, a column or a rewording is applied only where the node still
    holds the text it was made from; otherwise the node is printed as it
    was, and its block is listed. The footnotes are numbered in the order of
    the file."""
    names = tuple(dict.fromkeys(n for r in redactions for n in r.names))
    rx = pattern(names)
    lines: dict[str, list[SrdRewording]] = {}
    cells: dict[str, dict[tuple[int, int], SrdRewording]] = {}
    rows: dict[str, dict[int, tuple[str, ...]]] = {}
    columns: dict[str, dict[int, tuple[str, ...]]] = {}
    for redaction in redactions:
        for r in redaction.rewordings:
            if r.row is None or r.column is None:
                lines.setdefault(r.id, []).append(r)
            else:
                cells.setdefault(r.id, {}).setdefault((r.row, r.column), r)
        for table, named in redaction.rows.items():
            for row, held in named.items():
                rows.setdefault(table, {}).setdefault(row, tuple(held))
        for table, named in redaction.columns.items():
            for column, held in named.items():
                columns.setdefault(table, {}).setdefault(column, tuple(held))

    notes: list[tuple[int, str]] = []
    stale: list[str] = []
    emptied: list[str] = []
    figures_gone: list[str] = []
    left_out = dict(comp.left_out)
    counts: Counter[str] = Counter()
    most = 0

    def note(r: SrdRewording) -> str:
        nonlocal most
        notes.append((len(notes) + 1, footnote(r.original, rx, r.redact)))
        counts["reworded"] += 1
        put_in = words_put_in(r.original, r.reworded)
        counts["put_in"] += put_in
        most = max(most, put_in)
        if _figures(r.original) - _figures(r.reworded):
            figures_gone.append(r.id)
        return _mark(len(notes))

    out: list[srd.Node] = []
    for node in comp.nodes:
        ids = (node.block_id, *node.joined)
        if node.kind == "table":
            table = [list(r) for r in node.rows]
            for (r, c), rewording in sorted(cells.get(node.block_id, {}).items()):
                if r < len(table) and c < len(table[r]) and table[r][c] == rewording.original:
                    table[r][c] = rewording.reworded + note(rewording)
                else:
                    stale.append(node.block_id)
            gone_rows = set()
            for r, held in rows.get(node.block_id, {}).items():
                if r < len(node.rows) and tuple(node.rows[r]) == held:
                    gone_rows.add(r)
                else:
                    stale.append(node.block_id)
            gone_columns = set()
            for c, held in columns.get(node.block_id, {}).items():
                if tuple(r[c] for r in node.rows if c < len(r)) == held:
                    gone_columns.add(c)
                else:
                    stale.append(node.block_id)
            counts["rows"] += len(gone_rows)
            counts["columns"] += len(gone_columns)
            width = max(len(r) for r in node.rows)
            kept = tuple(
                tuple(cell for c, cell in enumerate(row) if not (c in gone_columns and len(row) == width))
                for r, row in enumerate(table)
                if r not in gone_rows
            )
            kept = tuple(row for row in kept if row)
            if not kept:
                emptied.append(node.block_id)
                left_out[node.block_id] = EVERY_ROW
                continue
            out.append(dataclasses.replace(node, rows=kept) if kept != node.rows else node)
            continue
        text = node.text
        found = []
        for rewording in [r for i in ids for r in lines.get(i, ())]:
            if node.text.count(rewording.original) == 1:
                found.append((node.text.index(rewording.original), rewording))
            else:
                stale.append(rewording.id)
        found.sort(key=lambda pair: pair[0])
        if any(a + len(r.original) > b for (a, r), (b, _) in zip(found, found[1:])):
            stale.extend(r.id for _, r in found)  # two originals that overlap: neither is applied
            found = []
        marks = [note(rewording) for _, rewording in found]  # numbered in the order of the file, put in from the end
        for (at, rewording), mark in reversed(list(zip(found, marks))):
            text = text[:at] + rewording.reworded + mark + text[at + len(rewording.original) :]
        out.append(dataclasses.replace(node, text=text) if text != node.text else node)

    done = dataclasses.replace(comp, nodes=tuple(out), left_out=left_out)
    return Applied(
        comp=done,
        notes=tuple(notes),
        reworded=counts["reworded"],
        rows=counts["rows"],
        columns=counts["columns"],
        tables_emptied=tuple(emptied),
        stale=tuple(dict.fromkeys(stale)),
        put_in=counts["put_in"],
        most_put_in=most,
        figures_gone=tuple(dict.fromkeys(figures_gone)),
        names_left=names_left(done, rx),
        names=len(names),
    )


def names_left(comp: srd.Composition, names: re.Pattern[str] | None) -> tuple[str, ...]:
    """The blocks of the nodes that still hold a listed name: in their
    words, or in a cell."""
    if names is None:
        return ()
    found = []
    for node in comp.nodes:
        text = " | ".join(c for row in node.rows for c in row) if node.kind == "table" else node.text
        if names.search(without_notes(text)):
            found.append(node.block_id)
    return tuple(found)


def names_in(texts: Iterable[str], redactions: Sequence[SrdRedaction]) -> int:
    """How many of the texts hold a listed name: the footnotes, as written."""
    rx = pattern(n for r in redactions for n in r.names)
    return sum(1 for t in texts if rx is not None and rx.search(t))


def _ids(ids: Sequence[str], shown: int = 6) -> str:
    return (": " + ", ".join(ids[:shown]) + (" ..." if len(ids) > shown else "")) if ids else ""


def render_take(redaction: SrdRedaction) -> str:
    dropped = "; ".join(f"{n} {why}" for why, n in sorted(redaction.dropped.items())) or "none"
    return (
        f"redaction   {len(redaction.names)} name(s) listed; {len(redaction.rewordings)} rewording(s), "
        f"{sum(len(r) for r in redaction.rows.values())} row(s) and {sum(len(c) for c in redaction.columns.values())} column(s) stand\n"
        f"dropped     {dropped}"
    )


def render(applied: Applied, notes_same: int | None = None, notes_with_name: int | None = None) -> str:
    lines = [
        f"redacted    {applied.reworded} sentence(s), heading(s) and cell(s) printed in other words, each with a footnote of its original; "
        f"{applied.rows} table row(s) and {applied.columns} column(s) left out; {len(applied.tables_emptied)} table(s) left with no row{_ids(applied.tables_emptied)}",
        f"rewordings  {applied.put_in} word(s) put in that the originals do not hold, at most {applied.most_put_in} in one; "
        f"{len(applied.figures_gone)} lost a figure of its original{_ids(applied.figures_gone)}",
        f"stale       {len(applied.stale)} block(s) no longer hold the text a redaction was made from, printed as they were{_ids(applied.stale)}",
        f"names       {len(applied.names_left)} printed block(s) still hold one of the {applied.names} listed name(s){_ids(applied.names_left)}",
    ]
    if notes_same is not None:
        lines.append(
            f"footnotes   {notes_same} of {len(applied.notes)} read back from the written file as made"
            + ("" if notes_with_name is None else f"; {notes_with_name} hold a listed name")
        )
    lines.append("not done    the list of names is the operator's: a name that is not listed is not looked for, and no reader checked that a rewording says what its original says")
    return "\n".join(lines)
