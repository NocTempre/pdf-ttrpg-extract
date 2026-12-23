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
- Every link is answered: a tiddler that a section's words name lists that
  section under "Named in", so each link can be walked both ways.
- A name is gathered in one tiddler: an index term holds where the index
  points, every section printed under a heading of its letters, and the
  sections that name it; a heading's name that more than one section is
  printed under, in one book or across them, and that is no index term, is
  gathered the same way (tagged "Shared headings"). Each such section links
  to where its name is gathered, and a link to such a heading goes there.
- One tiddler for each short form a book's abbreviations record says (D116):
  what it stands for, in which book, where that is said, and the gathered
  name of those words; then the sections that print it. Each section that
  prints or says one links to it.
- When a book has a tag store, the keywords it located (D141): each joins the
  gathered name of its words or is a tiddler of its own, which lists the
  sections that define it and those it is located in, and each such section
  links to it. A book without a tag store is built without them.
- When a book has a collected picture run (D153), what a model said each
  picture shows (D158): one tiddler for each kind, listing its pictures by the
  section each stands in, with their subjects; and each subject, joined to the
  gathered name or keyword of its words or a tiddler of its own, listing the
  sections it is pictured in. Each such section links to the kinds and
  subjects of its pictures. The tags are printed as stored, and the list of
  them says that no check was made of what a picture shows. A book without
  such a run is built without them.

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

from . import containers, gates, navigation, snips, sourcedoc, textnorm
from .calibration import Calibration
from .modeldepicts import KINDS, Depicted

VERSION = 5
HEADINGS = ("heading", "section_heading")
JOIN = "‍"
PIPE = "∣"
PRAGMA = "\\rules except wikilink"
ROOT = "Contents"
INDEX = "Index"
SHARED = "Shared headings"
ABBREVIATIONS = "Abbreviations"
KEYWORDS = "Keywords"
PICTURES = "Pictures"
PICTURES_NOTE = "//What each picture shows was said by a model shown the picture, its caption and the text around it. It was not checked against the picture.//"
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
    abbreviations: Mapping | None = None  # the book's `abbreviations.record`, made from the same extraction
    keywords: Sequence[Mapping] | None = None  # the `keyword` rows of `snips.rows` (text, block, basis, folio), from the same extraction
    depicted: Sequence[Depicted] | None = None  # what `modeldepicts.stored` holds for the same extraction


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
    taken: set[str] = {ROOT, INDEX, SHARED, ABBREVIATIONS, KEYWORDS}
    if any(b.depicted is not None for b in books):  # a wiki with no picture run keeps the titles it had
        taken.add(PICTURES)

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
    indexed: dict[str, list[str]] = defaultdict(list)  # a section's or book's title -> the keys of the terms the index points there with
    section_of: dict[tuple[str, str], str] = {}  # (book, block id) -> the heading id it stands under
    for b in books:
        for meta, _ in b.entries:
            if meta:
                for i in (meta["id"], *meta.get("holds", ())):
                    section_of[(b.alias, str(i))] = str(meta["id"]) if meta.get("kind") in HEADINGS else str(meta.get("under") or "")

    def place(alias: str, block: str) -> str | None:
        """The tiddler a block of the book is printed in: its section's, or the book's before the first heading."""
        under = section_of.get((alias, block))
        under = under if (alias, under) in titles else home.get((alias, under or ""))
        return titles.get((alias, under)) if under else names[alias]

    for b in books:
        for row in (b.navigation or {}).get("index", ()):
            if not row.get("blocks"):
                continue
            key = navigation.key(row["term"])
            entry = terms.setdefault(key, {"words": _clean_title(row["term"]), "at": []})
            for block in row["blocks"]:
                target = place(b.alias, block)
                if target and (target, row["page"]) not in entry["at"]:
                    entry["at"].append((target, row["page"]))
                if target and key not in indexed[target]:
                    indexed[target].append(key)
    term_titles = {key: unique(t["words"], "index") for key, t in sorted(terms.items(), key=lambda x: x[1]["words"].casefold()) if t["at"]}
    # A name gathered: the sections headed by the same letters, in one book or across them, in reading order.
    head_key = {k: navigation.key(w) for k, w in heads.items()}
    of_name: dict[str, list[str]] = defaultdict(list)
    for k in heads:
        if head_key[k]:
            of_name[head_key[k]].append(titles[k])
    # A tiddler gathers each index term, and each heading's name that more than one section is printed under.
    first = {}
    for k in heads:
        first.setdefault(head_key[k], k)
    shared = {key: unique(_clean_title(heads[first[key]]), "all")
              for key in sorted((k for k, t in of_name.items() if len(t) > 1 and k not in term_titles), key=lambda k: of_name[k][0].casefold())}
    gathered = {**term_titles, **shared}
    # What a section's words may link to: the index's terms and the contents' headings, by their letters;
    # a heading whose name is gathered links to where it is gathered.
    named = {key: (textnorm.keyed(terms[key]["words"]), term_titles[key]) for key in term_titles}
    for b in books:
        for row in (b.navigation or {}).get("contents", ()):
            if row.get("heading") and (b.alias, row["heading"]) in titles and len(navigation.key(row["title"])) >= 6:
                there = (b.alias, row["heading"])
                named.setdefault(navigation.key(row["title"]), (textnorm.keyed(row["title"]), gathered.get(head_key[there]) or titles[there]))
    # The short forms the books' records say, across the books: each sense with its book, where it is said, and the gathered name of its words.
    shorts: dict[str, list[dict]] = {}
    said_at: dict[str, set[str]] = defaultdict(set)  # a section's or book's title -> the short forms said there
    for b in books:
        for short, found in ((b.abbreviations or {}).get("abbreviations") or {}).items():
            for sense in found.get("senses", ()):
                at = [(t, p.get("folio", "")) for t, p in ((place(b.alias, str(p["id"])), p) for p in sense.get("at", ())) if t]
                shorts.setdefault(short, []).append({"book": b.alias, "words": sense["words"], "at": list(dict.fromkeys(at)),
                                                     "name": gathered.get(navigation.key(sense["words"]))})
                for t, _ in at:
                    said_at[t].add(short)
    short_titles = {s: unique(_clean_title(s), "abbreviation") for s in sorted(shorts, key=str.casefold)}
    short_of: dict[str, set[str]] = defaultdict(set)  # a gathered name -> the short forms that stand for it
    for short, found in shorts.items():
        for sense in found:
            if sense["name"]:
                short_of[sense["name"]].add(short)
    printing = re.compile(r"(?<![^\W\d_])(" + "|".join(re.escape(s) for s in sorted(shorts, key=len, reverse=True)) + r")s?(?![\w&/])") if shorts else None
    printed_in: dict[str, list[str]] = defaultdict(list)  # a short form -> the sections that print it, in reading order

    # The keywords the books' tag stores located: a key (turned at its comma, its last word singular) -> its
    # printed words, the places that define it and those it is located in; each joins the gathered name of its words.
    kw: dict[str, dict] = {}
    for b in books:
        for row in b.keywords or ():
            key, target = snips._term_key(str(row["text"])), place(b.alias, str(row["block"]))
            if not key or not target:
                continue
            k = kw.setdefault(key, {"words": Counter(), "defined": [], "in": []})
            k["words"][_clean_title(str(row["text"]))] += 1
            if "defined" in str(row.get("basis", "")).split("|"):
                k["defined"].append((target, row.get("folio", "")))
            k["in"].append(target)
    by_term = {snips._term_key(terms[key]["words"]): title for key, title in term_titles.items()}
    by_term.update({snips._term_key(heads[first[key]]): title for key, title in shared.items() if snips._term_key(heads[first[key]]) not in by_term})
    kw_titles = {key: by_term.get(key) or unique(k["words"].most_common(1)[0][0], "keyword")
                 for key, k in sorted(kw.items(), key=lambda x: x[1]["words"].most_common(1)[0][0].casefold())}
    kw_at: dict[str, set[str]] = defaultdict(set)  # a section's or book's title -> the keyword tiddlers located there
    for key, k in kw.items():
        for t in k["in"]:
            kw_at[t].add(kw_titles[key])
    kw_of = {title: kw[key] for key, title in kw_titles.items()}

    def kw_line(target: str, listed: Sequence[str | None]) -> str:
        found = sorted(kw_at.get(target, set()) - set(listed) - {target}, key=str.casefold)
        made.counts["keyword links"] += len(found)
        return ("\n\n''Keywords:'' " + " · ".join(_link(t) for t in found)) if found else ""

    def kw_parts(title: str, listed: Sequence[str]) -> list[str]:
        """Where the keyword of this tiddler is defined, and the sections it is located in but those `listed`."""
        k = kw_of.get(title)
        if not k:
            return []
        defined = list(dict.fromkeys(t for t in k["defined"] if t[0] != title))
        found = [t for t in dict.fromkeys(k["in"]) if t not in listed and t != title and t not in {d for d, _ in defined}]
        made.counts["longest keyword"] = max(made.counts["longest keyword"], len(found))
        parts = [("''Defined in:'' " + " · ".join(f"{_link(t)}, page {f}" for t, f in defined))] if defined else []
        return parts + ([grouped("Keyword in", found)] if found else [])

    # What the books' picture runs say each picture shows: a row a picture, in reading order, with the section
    # it stands in; each subject joins the gathered name or the keyword of its words, keyed as a keyword is.
    shown: list[dict] = []
    subjects: dict[str, Counter] = {}  # a subject's key -> its words as given
    for b in books:
        stamps = gates.stamp_lines(b.cal) if b.depicted else frozenset()
        for p in b.depicted or ():
            if p.error:
                made.counts["pictures unanswered"] += 1
                continue
            if (b.alias, p.picture_id) not in section_of:  # ruled out of the source document since it was asked
                made.counts["pictures not in the document"] += 1
                continue
            held: dict[str, str] = {}  # key -> where the book prints the subject, when it does
            for s in p.subjects:
                if gates.holds_stamp_mark(s.words) or (stamps and gates.stamps_in(stamps, s.words)):
                    made.counts["subjects held"] += 1
                    continue
                if key := snips._term_key(s.words):
                    subjects.setdefault(key, Counter())[_clean_title(s.words)] += 1
                    held[key] = held.get(key) or ("named in its caption" if s.in_caption else "named in the text around it" if s.in_text else "")
            if p.kinds or held:
                shown.append({"at": place(b.alias, p.picture_id), "folio": b.cal.folio(p.page), "kinds": p.kinds, "subjects": held})
    kind_titles = {k: unique(f"{PICTURES}: {k}") for k in KINDS if any(k in p["kinds"] for p in shown)}
    subject_titles = {key: by_term.get(key) or kw_titles.get(key) or unique(words.most_common(1)[0][0], "pictured")
                      for key, words in sorted(subjects.items(), key=lambda x: x[1].most_common(1)[0][0].casefold())}
    subject_of = {title: key for key, title in subject_titles.items()}
    shown_at: dict[str, list[dict]] = defaultdict(list)  # a section's or book's title -> the pictures that stand in it
    for p in shown:
        shown_at[p["at"]].append(p)

    def picture_line(target: str) -> str:
        """The kinds, then the subjects, of the pictures that stand in this section."""
        here = shown_at.get(target, ())
        found = [kind_titles[k] for k in KINDS if any(k in p["kinds"] for p in here)]
        found += sorted({subject_titles[s] for p in here for s in p["subjects"]}, key=str.casefold)
        made.counts["picture links"] += len(found)
        return (f"\n\n''{PICTURES}:'' " + " · ".join(_link(t) for t in found)) if found else ""

    def picture_row(p: Mapping, tags: Sequence[str], note: str = "") -> str:
        book = f", //{plain(names[book_of[p['at']]])}//" if len(books) > 1 and p["at"] not in names.values() else ""
        return f"* {_link(p['at'])}{book}, page {p['folio']}" + (": " + " · ".join(_link(t) for t in tags) if tags else "") + (f" ({note})" if note else "")

    def pictured(title: str) -> list[str]:
        """The pictures the subject of this tiddler is said to be in, by the section each stands in."""
        key = subject_of.get(title)
        rows = [picture_row(p, [kind_titles[k] for k in p["kinds"]], p["subjects"][key]) for p in shown if key in p["subjects"]] if key else []
        made.counts["longest subject"] = max(made.counts["longest subject"], len(rows))
        return ["''Pictured in:''\n\n" + "\n".join(rows)] if rows else []

    def short_line(target: str, found: set[str]) -> str:
        found = found | said_at.get(target, set())
        made.counts["short links"] += len(found)
        return ("\n\n''Abbreviations:'' " + " · ".join(_link(short_titles[s]) for s in sorted(found, key=str.casefold))) if found else ""

    def tiddler(title: str, text: str, tags: Sequence[str] = (), **fields: object) -> dict:
        out = {"title": title, "text": text, "created": stamp, "modified": stamp}
        if tags:
            out["tags"] = " ".join(_quoted(t) for t in tags)
        out.update({k: str(v) for k, v in fields.items() if v not in (None, "")})
        return out

    def grouped(label: str, found: Sequence[str]) -> str:
        """`found` linked after a label: on one line for one book, a line a book for several."""
        if len(books) == 1:
            return f"''{label}:'' " + " · ".join(_link(t) for t in found)
        lines = [f"* //{plain(names[b.alias])}//: " + " · ".join(_link(t) for t in found if book_of[t] == b.alias) for b in books if any(book_of[t] == b.alias for t in found)]
        return f"''{label}:''\n\n" + "\n".join(lines)

    def back(target: str, listed: Sequence[str] = ()) -> str:
        """The sections whose words name `target` (its "See:" lists), but those `listed` already."""
        found = [t for t in dict.fromkeys(named_in.get(target, ())) if t not in listed]
        made.counts["back"] += len(found)
        made.counts["longest"] = max(made.counts["longest"], len(found))
        return grouped("Named in", found) if found else ""

    is_term = set(term_titles.values())

    def indexed_under(target: str, listed: Sequence[str | None]) -> str:
        """The index's terms that point at `target`, but those `listed` already: the way back from each term."""
        found = sorted({term_titles[k] for k in indexed.get(target, ()) if k in term_titles} - set(listed), key=str.casefold)
        made.counts["indexed"] += len(found)
        return ("\n\n''Indexed under:'' " + " · ".join(_link(t) for t in found)) if found else ""

    book_of: dict[str, str] = {names[b.alias]: b.alias for b in books}  # a section's or book's title -> its book
    named_in: dict[str, list[str]] = defaultdict(list)  # a link's target -> the sections that link to it, in reading order
    sections: dict[str, dict] = {}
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
            book_of[title] = b.alias
            own = gathered.get(head_key[(b.alias, ident)])
            parent = above.get((b.alias, ident))
            text = "\n\n".join(bodies.get(ident, ()))
            said = textnorm.keyed(" ".join(words.get(ident, ())))
            links = sorted({t for k, (want, t) in named.items() if t not in (title, own) and textnorm.holds_words(said, want)}, key=str.casefold)
            made.counts["links"] += len(links)
            for t in links:
                named_in[t].append(title)
            text += ("\n\n" if text else "") + f"//{plain(names[b.alias])}, page {folio}.//" + ("\n\n''See:'' " + " · ".join(_link(t) for t in links) if links else "")
            if own:
                text += f"\n\n''{'Index' if own in is_term else 'Every section of this name'}:'' {_link(own)}"
            text += indexed_under(title, [*links, own])
            prints = {m[1] for m in printing.finditer(" ".join(words.get(ident, ())))} if printing else set()
            for s in prints:
                printed_in[s].append(title)
            text += short_line(title, prints)
            text += kw_line(title, [*links, own])
            text += picture_line(title)
            tags = [titles[(b.alias, parent)] if parent else names[b.alias]]
            kids = order.get(ident, ())
            sections[title] = tiddler(title, f"{PRAGMA}\n\n{text}", tags, book=b.alias, folio=folio, page=page, block=ident,
                                      list=" ".join(_quoted(k) for k in kids) if kids else None)
            made.tiddlers.append(sections[title])
        front = "\n\n".join(bodies.get(None, ()))
        tree = f"<<toc-selective-expandable tag:\"\"\"{names[b.alias]}\"\"\">>"
        front += indexed_under(names[b.alias], ()) + short_line(names[b.alias], set()) + kw_line(names[b.alias], ()) + picture_line(names[b.alias])
        made.tiddlers.append(tiddler(names[b.alias], f"{PRAGMA}\n\n{front.strip()}\n\n{tree}" if front else tree, [ROOT], book=b.alias, list=" ".join(_quoted(k) for k in order.get(None, ()))))
    # Each link back: a section that another's words name lists that other.
    for title, made_one in sections.items():
        if said := back(title):
            made_one["text"] += "\n\n" + said
    # Each gathered name: where the index points, the sections printed under it, and the sections that name it.
    for key, title in sorted(gathered.items(), key=lambda x: x[1].casefold()):
        at = terms[key]["at"] if key in term_titles else []
        headed = [t for t in of_name.get(key, ()) if t != title]
        parts = ["\n".join(f"* {_link(target)}, page {page}" for target, page in at)] if at else []
        if headed:
            parts.append(grouped("Every section of this name", headed))
            made.counts["joined"] += bool(at)
        if said := back(title, [t for t, _ in at] + headed):
            parts.append(said)
        if short_of.get(title):
            parts.append("''Short form:'' " + " · ".join(_link(short_titles[s]) for s in sorted(short_of[title], key=str.casefold)))
        if title in kw_of:
            parts += kw_parts(title, [t for t, _ in at] + headed + named_in.get(title, []))
            made.counts["keywords joined"] += 1
        parts += pictured(title)
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n" + "\n\n".join(parts), [INDEX if at else SHARED]))
        made.counts["terms" if at else "names"] += 1
    if term_titles:
        made.tiddlers.append(tiddler(INDEX, "\n".join(f"* {_link(t)}" for t in sorted(term_titles.values(), key=str.casefold)), [ROOT]))
    if shared:
        made.tiddlers.append(tiddler(SHARED, "\n".join(f"* {_link(t)}" for t in sorted(shared.values(), key=str.casefold)), [ROOT]))
    # Each keyword that no gathered name took.
    own_kw = sorted((t for t in kw_of if t not in gathered.values()), key=str.casefold)
    for title in own_kw:
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n" + "\n\n".join(kw_parts(title, []) + pictured(title)), [KEYWORDS]))
        made.counts["keywords"] += 1
    if own_kw:
        made.tiddlers.append(tiddler(KEYWORDS, "\n".join(f"* {_link(t)}" for t in own_kw), [ROOT]))
    # Each kind of picture and each subject no other tiddler took, then the list of them all.
    for kind, title in kind_titles.items():
        rows = [picture_row(p, [subject_titles[s] for s in p["subjects"]]) for p in shown if kind in p["kinds"]]
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n" + "\n".join(rows), [PICTURES]))
    own_subjects = sorted((t for t in subject_of if t not in kw_of and t not in gathered.values()), key=str.casefold)
    for title in own_subjects:
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n" + "\n\n".join(pictured(title)), [PICTURES]))
    made.counts["pictures tagged"] = len(shown)
    made.counts["subjects"], made.counts["subjects joined"] = len(own_subjects), len(subject_of) - len(own_subjects)
    if shown:
        text = f"{PRAGMA}\n\n{PICTURES_NOTE}"
        if kind_titles:
            text += "\n\n''By kind:''\n\n" + "\n".join(f"* {_link(t)}: {sum(k in p['kinds'] for p in shown)}" for k, t in kind_titles.items())
        if subject_of:
            text += "\n\n''By subject:''\n\n" + "\n".join(f"* {_link(t)}" for t in sorted(subject_of, key=str.casefold))
        made.tiddlers.append(tiddler(PICTURES, text, [ROOT], list=" ".join(_quoted(t) for t in [*kind_titles.values(), *own_subjects])))
    # Each short form: what it stands for and where that is said, then the sections that print it.
    for short, title in sorted(short_titles.items(), key=lambda x: x[1].casefold()):
        lines = []
        for sense in shorts[short]:
            line = f"* {plain(sense['words'])}" + (f", in //{plain(names[sense['book']])}//" if len(books) > 1 else "")
            line += f" ({_link(sense['name'])})" if sense["name"] else ""
            line += ("; said in " + " · ".join(f"{_link(t)}, page {f}" for t, f in sense["at"])) if sense["at"] else ""
            lines.append(line)
        said = {t for sense in shorts[short] for t, _ in sense["at"]}
        found = [t for t in dict.fromkeys(printed_in.get(short, ())) if t not in said]
        made.counts["longest printed"] = max(made.counts["longest printed"], len(found))
        text = "''Stands for:''\n\n" + "\n".join(lines) + ("\n\n" + grouped("Printed in", found) if found else "")
        made.tiddlers.append(tiddler(title, f"{PRAGMA}\n\n{text}", [ABBREVIATIONS]))
        made.counts["abbreviations"] += 1
    if short_titles:
        made.tiddlers.append(tiddler(ABBREVIATIONS, "\n".join(f"* {_link(t)}" for t in sorted(short_titles.values(), key=str.casefold)), [ROOT]))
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
        f"back        {c['back']} link(s) back to a section that names the tiddler, at most {c['longest']} on one; {c['indexed']} link(s) back from a section to an index term its words do not name; {c['joined']} index term(s) joined to the section(s) of their name; {c['names']} heading name(s) over more than one section, gathered",
        f"links       {c['links']} link(s) from a section to a term or heading its words name; " + (f"{c['pipes']} '|' in table cells printed as '{PIPE}'" if c["pipes"] else "no '|' in a table cell"),
        f"short forms {c['abbreviations']} abbreviation(s) from the books' records, {c['short links']} link(s) from a section that prints or says one, at most {c['longest printed']} sections printing one; no record: " + (", ".join(b.alias for b in books if not (b.abbreviations or {}).get("abbreviations")) or "none"),
        f"keywords    {c['keywords']} keyword(s) of their own and {c['keywords joined']} joined to a gathered name, from the tag stores; {c['keyword links']} link(s) from a section to one, at most {c['longest keyword']} sections on one; no tag store: " + (", ".join(b.alias for b in books if b.keywords is None) or "none"),
        f"shown       {c['pictures tagged']} picture(s) listed by what a model said they show, not checked against the picture; {c['subjects']} subject(s) of their own and {c['subjects joined']} joined to a gathered name or keyword; {c['picture links']} link(s) from a section to a kind or subject, at most {c['longest subject']} pictures on one subject; "
        f"left out: {c['pictures unanswered']} with no answer, {c['pictures not in the document']} not in the source document, {c['subjects held']} subject(s) with a purchaser's marks; no picture run: " + (", ".join(b.alias for b in books if b.depicted is None) or "none"),
        "no index    " + (", ".join(b.alias for b in books if not (b.navigation or {}).get("index")) or "every book has a matched index"),
    ])
