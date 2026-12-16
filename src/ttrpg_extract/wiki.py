"""A TiddlyWiki of one book or several, cross-linked within them.

Made from each book's written source document (`sourcedoc`), its heading
containers (`containers`) and its matched contents and index (`navigation`);
no model. The output is a JSON file of tiddlers that TiddlyWiki imports: an
array of objects whose every value is a string (TiddlerFiles, tiddlywiki.com).

- One tiddler for each book, holding what stands before its first heading
  and the tree of its sections (`<<toc-selective-expandable>>`).
- One tiddler for each heading: the entries under it, in reading order,
  tagged with the heading above it (or the book), so the tree follows the
  book; the tag tiddler's `list` field keeps the order.
- One tiddler for each index term, across the books picked, linking to each
  section whose block the index matched to it, with its page.
- Each section ends with links to the index terms and the contents headings
  its words name: only targets the books' own contents and index resolved.

The book's words are printed as written. TiddlyWiki reads some sequences as
markup (`''`, `//`, `[[`, a line opening with `!`); each such sequence is
broken by an invisible zero-width joiner, and CamelCase words are kept from
linking by `\\rules except wikilink`. A `|` inside a table cell, which no
WikiText escape keeps, is printed as `∣` and counted.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import containers, navigation, sourcedoc, textnorm
from .calibration import Calibration

VERSION = 1
HEADINGS = ("heading", "section_heading")
JOIN = "‍"
PIPE = "∣"
PRAGMA = "\\rules except wikilink"
ROOT = "Contents"
INDEX = "Index"
# Each character of a doubled mark ('' // __ ^^ ,, ~~ [[ ]] {{ }} << >> @@ `` --)
# that the same character follows, so a run of three is broken twice; a "<"
# that opens an HTML tag or widget; an entity.
_INLINE = re.compile(r"(['/_^,~\[\]{}<>@`-])(?=\1)|<(?=[A-Za-z/!$])|&(?=[#A-Za-z]\w*;)")
_CELL_START = re.compile(r"^(?=[~<>^,!])")
"""A cell's first character that WikiText reads as a mark: ~ < > merge it with the cell above, left or right, ^ and , align it, ! makes it a header."""
_LINE_START = re.compile(r"^(?=[!*#;:>|]|---|\$\$\$|<<<|```)", re.MULTILINE)


@dataclass(frozen=True)
class Book:
    """One book as the wiki reads it."""

    alias: str
    name: str
    cal: Calibration
    entries: Sequence[sourcedoc.Read]
    source: Path  # the folder the source document and its assets stand in
    navigation: Mapping | None = None


@dataclass
class Made:
    tiddlers: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


# --------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------


def plain(text: str) -> str:
    """The book's words, with each sequence WikiText would read as markup broken by a zero-width joiner."""
    return _LINE_START.sub(JOIN, _INLINE.sub(lambda m: m.group(0) + JOIN, text))


def _quoted(title: str) -> str:
    return f"[[{title}]]" if re.search(r"\s", title) else title


def _link(title: str, shown: str | None = None) -> str:
    return f"[[{plain(shown)}|{title}]]" if shown and shown != title else f"[[{title}]]"


def _clean_title(text: str) -> str:
    """A tiddler's title: the heading's words on one line, without what breaks a link or a title list."""
    text = " ".join(text.replace("|", "/").replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")").split())
    return text.strip() or "(untitled)"


def _table(rows: Sequence[Sequence[str]], made: Made) -> str:
    lines = []
    for r, row in enumerate(rows):
        cells = []
        for cell in row:
            made.counts["pipes"] += cell.count("|")
            cells.append(("!" if r == 0 else "") + _CELL_START.sub(JOIN, plain(" ".join(cell.replace("|", PIPE).split()))))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Making
# --------------------------------------------------------------------------


def make(books: Sequence[Book], when: datetime | None = None) -> Made:
    """Every tiddler of the wiki, in a fixed order."""
    made = Made()
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%d%H%M%S%f")[:17]
    taken: set[str] = {ROOT, INDEX}

    def unique(title: str, *more: str, bare: bool = True) -> str:
        for t in ((title,) if bare else ()) + tuple(f"{title} ({m})" for m in more):
            if t not in taken:
                taken.add(t)
                return t
        n = 2
        while f"{title} ({n})" in taken:
            n += 1
        taken.add(f"{title} ({n})")
        return f"{title} ({n})"

    names = {b.alias: unique(_clean_title(b.name)) for b in books}
    # Titles that recur, in one book or across them, are told apart by the heading above, then by book and folio.
    heads: dict[tuple[str, str], str] = {}  # (book, heading id) -> its words
    for b in books:
        for meta, block in b.entries:
            if meta and meta.get("kind") in HEADINGS:
                heads[(b.alias, str(meta["id"]))] = _clean_title(block[1])
    often = Counter(heads.values())
    # A container the document holds no heading for (one opened by a table
    # that names what it holds, a `name_table` ruling) has no tiddler: what
    # stands in it goes to the nearest heading above it, or else to the
    # section it is printed in, the last heading before it in reading order.
    above: dict[tuple[str, str], str | None] = {}
    home: dict[tuple[str, str], str | None] = {}
    for b in books:
        by_head = {c.heading_id: c for c in containers.contain(b.cal) if c.heading_id}
        by_id = {c.container_id: c for c in by_head.values()}
        last: str | None = None
        printed_in: dict[str, str | None] = {}
        for meta, _ in b.entries:
            if meta:
                printed_in[str(meta["id"])] = last
                if meta.get("kind") in HEADINGS:
                    last = str(meta["id"])

        def up(c, alias=b.alias, by_id=by_id, printed_in=printed_in):
            """The nearest heading above `c`; past the top, the section the
            highest container without one is printed in."""
            passed = c
            c = by_id.get(c.parent_id) if c.parent_id else None
            while c is not None and (alias, c.heading_id) not in heads:
                passed = c
                c = by_id.get(c.parent_id) if c.parent_id else None
            return c.heading_id if c is not None else printed_in.get(passed.heading_id)

        for ident, c in by_head.items():
            if (b.alias, ident) in heads:
                home[(b.alias, ident)] = ident
                above[(b.alias, ident)] = up(c) if c.parent_id else None
            else:
                home[(b.alias, ident)] = up(c)
    folios = {(b.alias, str(m["id"])): m.get("folio", "") for b in books for m, _ in b.entries if m}
    titles: dict[tuple[str, str], str] = {}
    for (alias, ident), words in heads.items():
        if often[words] == 1 and words not in taken:
            titles[(alias, ident)] = unique(words)
    for (alias, ident), words in heads.items():
        if (alias, ident) not in titles:
            up = above.get((alias, ident))
            titles[(alias, ident)] = unique(words, *([heads[(alias, up)]] if up and (alias, up) in heads else []), f"{names[alias]}, p. {folios.get((alias, ident), '')}", bare=False)

    # The index, across the books: a term's key -> its words and the sections that hold it.
    terms: dict[str, dict] = {}
    section_of: dict[tuple[str, str], str] = {}  # (book, block id) -> the heading id it stands under
    for b in books:
        for meta, _ in b.entries:
            if meta:
                for i in (meta["id"], *meta.get("holds", ())):
                    section_of[(b.alias, str(i))] = str(meta["id"]) if meta.get("kind") in HEADINGS else str(meta.get("under") or "")
    for b in books:
        for row in (b.navigation or {}).get("index", ()):
            if not row.get("blocks"):
                continue
            key = navigation.key(row["term"])
            entry = terms.setdefault(key, {"words": _clean_title(row["term"]), "at": []})
            for block in row["blocks"]:
                under = section_of.get((b.alias, block))
                under = under if (b.alias, under) in titles else home.get((b.alias, under or ""))
                target = titles.get((b.alias, under)) if under else names[b.alias]
                if target and (target, row["page"]) not in entry["at"]:
                    entry["at"].append((target, row["page"]))
    term_titles = {key: unique(t["words"], "index") for key, t in sorted(terms.items(), key=lambda x: x[1]["words"].casefold()) if t["at"]}
    # What a section's words may link to: the index's terms and the contents' headings, by their letters.
    named = {key: (textnorm.keyed(terms[key]["words"]), term_titles[key]) for key in term_titles}
    for b in books:
        for row in (b.navigation or {}).get("contents", ()):
            if row.get("heading") and (b.alias, row["heading"]) in titles and len(navigation.key(row["title"])) >= 6:
                named.setdefault(navigation.key(row["title"]), (textnorm.keyed(row["title"]), titles[(b.alias, row["heading"])]))

    def tiddler(title: str, text: str, tags: Sequence[str] = (), **fields: object) -> dict:
        out = {"title": title, "text": text, "created": stamp, "modified": stamp}
        if tags:
            out["tags"] = " ".join(_quoted(t) for t in tags)
        out.update({k: str(v) for k, v in fields.items() if v not in (None, "")})
        return out

    made.tiddlers.append(tiddler(ROOT, f"<<toc-selective-expandable tag:\"\"\"{ROOT}\"\"\">>", list=" ".join(_quoted(names[b.alias]) for b in books)))
    for b in books:
        bodies: dict[str | None, list[str]] = defaultdict(list)
        words: dict[str | None, list[str]] = defaultdict(list)
        order: dict[str | None, list[str]] = defaultdict(list)  # a tag's children, in reading order
        pages: dict[str, tuple] = {}
        for meta, block in b.entries:
            kind = meta.get("kind") if meta else block[0]
            ident = str(meta["id"]) if meta else ""
            if kind in HEADINGS:
                pages[ident] = (meta.get("folio"), next((r.get("page") for r in meta.get("blocks", ()) if r.get("id") == ident), None))
                order[above.get((b.alias, ident))].append(titles[(b.alias, ident)])
                made.counts["sections"] += 1
                continue
            under = (str(meta.get("under")) if meta and meta.get("under") else None)
            under = under if (b.alias, under) in titles else home.get((b.alias, under or ""))
            under = under if (b.alias, under) in titles else None
            if block[0] == "table":
                rows = sourcedoc.read_csv((b.source / block[1]).read_text(encoding="utf-8")) if block[1] and (b.source / block[1]).is_file() else block[2]
                text = _table(rows, made)
                words[under].append(" ".join(c for r in rows for c in r))
                made.counts["tables"] += 1
            elif block[0] == "picture":
                if not block[1]:
                    continue
                text = f"[img[{plain(Path('..', b.alias, 'source', block[1]).as_posix())}]]"
                made.counts["pictures"] += 1
            else:
                text = plain(block[1])
                text = ("* " + text) if kind == "list_item" else (f"//{text}//" if kind == "caption" else text)
                words[under].append(block[1])
            bodies[under].append(text)
        for ident, (folio, page) in pages.items():
            title = titles[(b.alias, ident)]
            parent = above.get((b.alias, ident))
            text = "\n\n".join(bodies.get(ident, ()))
            said = textnorm.keyed(" ".join(words.get(ident, ())))
            links = sorted({t for k, (want, t) in named.items() if t != title and textnorm.holds_words(said, want)}, key=str.casefold)
            made.counts["links"] += len(links)
            text += ("\n\n" if text else "") + f"//{plain(names[b.alias])}, page {folio}.//" + ("\n\n''See:'' " + " · ".join(_link(t) for t in links) if links else "")
            tags = [titles[(b.alias, parent)] if parent else names[b.alias]]
            kids = order.get(ident, ())
            made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n{text}", tags, book=b.alias, folio=folio, page=page, block=ident,
                                         list=" ".join(_quoted(k) for k in kids) if kids else None))
        front = "\n\n".join(bodies.get(None, ()))
        tree = f"<<toc-selective-expandable tag:\"\"\"{names[b.alias]}\"\"\">>"
        made.tiddlers.append(tiddler(names[b.alias], f"{PRAGMA}\n\n{front}\n\n{tree}" if front else tree, [ROOT], book=b.alias, list=" ".join(_quoted(k) for k in order.get(None, ()))))
    for key, title in sorted(term_titles.items(), key=lambda x: x[1].casefold()):
        at = terms[key]["at"]
        lines = [f"* {_link(target)}, page {page}" for target, page in at]
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n" + "\n".join(lines), [INDEX]))
        made.counts["terms"] += 1
    if term_titles:
        made.tiddlers.append(tiddler(INDEX, "\n".join(f"* {_link(t)}" for t in sorted(term_titles.values(), key=str.casefold)), [ROOT]))
    return made


STORE_AREA = '<div id="storeArea"'
"""Where an empty TiddlyWiki (5.2 or later) ends its tiddler stores; a store put before it is read after the others."""

EMPTY = "tiddlywiki-empty.html"
"""The name TiddlyWiki's own empty file is kept under, in the program's `vendor` folder (`deploy/install.sh` fetches it)."""


def as_html(made: Made, empty: str, title: str) -> str:
    """One TiddlyWiki file to open in a browser (D138): TiddlyWiki's own empty
    file, with the tiddlers in a store of their own before its store area,
    the site's title, and the contents shown first. `<` is written `\\u003C`
    in the store, as TiddlyWiki writes it, so no word of a book ends the script."""
    at = empty.find(STORE_AREA)
    if at < 0 or 'class="tiddlywiki-tiddler-store"' not in empty[:at]:
        raise ValueError("not an empty TiddlyWiki of version 5.2 or later: it has no tiddler store before its store area")
    own = [{"title": "$:/SiteTitle", "text": title}, {"title": "$:/SiteSubtitle", "text": "made from the books' own text"}, {"title": "$:/DefaultTiddlers", "text": f"[[{ROOT}]]"}]
    data = json.dumps([*made.tiddlers, *own], ensure_ascii=False).replace("<", "\\u003C").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return empty[:at] + f'<script class="tiddlywiki-tiddler-store" type="application/json">{data}</script>\n' + empty[at:]


def write(made: Made, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made.tiddlers, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")


def render(made: Made, books: Sequence[Book]) -> str:
    """Counts only: no words of the books."""
    c = made.counts
    return "\n".join([
        f"wiki        {len(made.tiddlers)} tiddler(s) from {len(books)} book(s): {c['sections']} section(s), {c['terms']} index term(s), {c['tables']} table(s), {c['pictures']} picture(s) linked as files beside the books",
        f"links       {c['links']} link(s) from a section to a term or heading its words name; " + (f"{c['pipes']} '|' in table cells printed as '{PIPE}'" if c["pipes"] else "no '|' in a table cell"),
        "no index    " + (", ".join(b.alias for b in books if not (b.navigation or {}).get("index")) or "every book has a matched index"),
    ])
