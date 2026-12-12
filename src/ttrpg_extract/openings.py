"""Openings the layout itself shows, found without a model.

Two typographic conventions mark the place where something begins:

    heading  a heading with something under it that is not another heading
    label    a body block that opens with a short run-in label and a colon,
             as in "Term: what the term does"

Both are read from block kinds and the opening characters of a block. Neither
says that a mechanic is defined there: a chapter heading is a heading, and
"Example:" is a label. A cue is a place to look. The request stage hands cues
to the model as candidates to resolve and uses them to size the context it
sends; nothing here reaches the index. After a build, `fates` says what the
build did at each cue, which is how a page the model skipped or an entry
that swallowed its neighbours is seen without a second model.

The label limits below are part of the convention being recognised (a label
is a name, not a sentence), not a fit to one book. A block they miss is still
citable; it only goes without a cue.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from . import textnorm
from .calibration import Calibration
from .models import Block, Cue, CueFate, Entry

HEADING_KINDS: frozenset[str] = frozenset({"heading", "section_heading"})

LABEL_MAX_WORDS = 6
LABEL_MAX_CHARS = 60

# One or two symbol characters and a space before the text: a printed bullet.
_MARKER = re.compile(r"^[^\w\s\"'(\[]{1,2}\s+")
_LABEL = re.compile(r"^([^:\n]{1,%d}):\s+\S" % LABEL_MAX_CHARS)
_SENTENCE_END = re.compile(r"[.!?]\s")


def run_in_label(text: str) -> str | None:
    """The label `text` opens with, or None when it opens with none.

    A label is at most `LABEL_MAX_WORDS` words and `LABEL_MAX_CHARS`
    characters, starts with a capital or a digit, holds a letter, ends at a
    colon followed by a space and more text, and does not contain the end of
    a sentence. A printed bullet before it is ignored."""
    cleaned = _MARKER.sub("", textnorm.clean(text), count=1)
    match = _LABEL.match(cleaned)
    if match is None:
        return None
    label = match.group(1).strip()
    if not label or len(label.split()) > LABEL_MAX_WORDS:
        return None
    if not (label[0].isupper() or label[0].isdigit()) or not any(ch.isalpha() for ch in label):
        return None
    if _SENTENCE_END.search(label):
        return None
    return label


def cue(cal: Calibration, block: Block, following: Block | None) -> Cue | None:
    """The cue `block` carries, given the block after it in the flow."""
    kind = cal.kind(block)
    if kind in HEADING_KINDS:
        if following is not None and cal.kind(following) not in HEADING_KINDS:
            return "heading"
        return None
    if kind == "body" and run_in_label(block.text) is not None:
        return "label"
    return None


def cues(cal: Calibration) -> dict[str, Cue]:
    """Block id -> cue, for every block in the flow that carries one."""
    flow = cal.flow
    found: dict[str, Cue] = {}
    for i, block in enumerate(flow):
        mark = cue(cal, block, flow[i + 1] if i + 1 < len(flow) else None)
        if mark is not None:
            found[block.id] = mark
    return found


def fates(cal: Calibration, entries: Sequence[Entry], tagged_pages: Iterable[int]) -> dict[str, CueFate]:
    """Block id -> what the build did at that cue, for every cue on a tagged page.

        opens     an entry opens at the block
        inside    an entry that opened elsewhere holds the block in its body
        attached  an entry holds the block as an attachment
        none      no entry holds the block

    An entry may open under its heading without holding it, so a heading takes
    the fate of the block right under it when that is the better one. The
    first that applies, in the order above, is the fate."""
    tagged = set(tagged_pages)
    opening: set[str] = set()
    body: set[str] = set()
    attached: set[str] = set()
    for entry in entries:
        if entry.block_ids:
            opening.add(entry.block_ids[0])
        body.update(entry.block_ids)
        attached.update(a.block_id for a in entry.attachments)
    flow, index = cal.flow, cal.flow_index
    out: dict[str, CueFate] = {}
    for block_id, mark in cues(cal).items():
        if cal.by_id[block_id].page not in tagged:
            continue
        places = [block_id]
        under = index[block_id] + 1
        if mark == "heading" and under < len(flow):
            places.append(flow[under].id)
        if any(p in opening for p in places):
            out[block_id] = "opens"
        elif any(p in body for p in places):
            out[block_id] = "inside"
        elif any(p in attached for p in places):
            out[block_id] = "attached"
        else:
            out[block_id] = "none"
    return out
