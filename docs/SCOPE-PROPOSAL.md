---
type: guide
title: Scope proposal - the tool and its uses
description: Proposed and not ruled. A rewording of CLAUDE.md after the owner's ruling that the uses were written as the tool; where the existing work sits under that ruling; the work left to reach the target; and the rulings it needs, each option applied to one invented page.
---

# Scope proposal: the tool and its uses

**Audience**: the owner, who rules on it; the agent that applies the ruling to `CLAUDE.md`, `docs/ARCHITECTURE.md`, and `README.md` afterwards.

**Status**: proposed, not ruled, and nothing in it applied. Section 1 quotes the owner. Every other line is the session's reading, drafted on 2026-12-11. Section 4 marks the source of each line of the proposed `CLAUDE.md`, and section 5 puts every reading of the owner's words that changes the result to the owner as a ruling.

## 1. What the owner said

On 2026-12-11 the owner wrote:

> My desired output for this project is pdf in + extrat/llm pipeline to a 1:1 .md tagged with metadata plus a library of extract content like font, color guide, images, etc. Then that plus transform settings -> new pdf + .md out.  It should use a mostly deterministic extraction pipeline with LLM for repairs, tagging, and sorting. Some tags are as simple as Item, map, monster, class, etc while others are deeper contextual like setting, player-facing, gm-facing, rules, procedures, example. etc.

The session answered that `CLAUDE.md` names a mechanics index (goal 1) and an SRD (goal 6) as the products. The owner then wrote:

> Okay, it looks like the use cases got flipped with the tool itself. Correct that understanding and map work efforts. Draft the proposal in full details.

What earlier rulings said. D60 stated part of this: the tool is a pipeline of several phases, extraction is its foundation, and a later step tags by audience. It named no source document, no asset library, and no transform, and it read goal 3 as speaking of the model's part in extraction. D71 then wrote the SRD into `CLAUDE.md` as "a goal of the tool". The session reads the owner's ruling of 2026-12-11 as superseding D71 on that point, with the SRD a use; the owner's words name neither the SRD nor D71.

## 2. The correction

`CLAUDE.md` names two uses as the product. The owner's target names the tool:

```text
PDF ──extract (deterministic)──► blocks ──repair, tag, sort (model, checked)──► source document (1:1 tagged .md)
                                     └─────────────────────────────────────────► asset library (type, colour, images)
source document + asset library + transform settings ──► new PDF + new .md
```

The mechanics index becomes a consumer of the source document and its tags. The SRD becomes one preset of transform settings, and so do a reference for one audience and a compilation of the lore.

What the code shows: the two uses already stand apart, which makes the flip cheap in code; it does not show that they are uses, which is the owner's ruling. The SRD modules (`srd`, `srdcut`, `srdpdf`, `srdmd`, `srdredact`) import `calibration`, `containers`, `gates`, `textnorm`, and `models`, and never import `tagger`, `verify`, `stitch`, `index`, or `pipeline`. `pipeline` imports `verify`, `stitch`, `tables`, `containers`, `gates`, and `index`.

### Terms, as this proposal uses them

| Term | Meaning here | Source |
|------|--------------|--------|
| source document | The 1:1 tagged Markdown file of one book | Owner's "1:1 .md tagged with metadata"; the name is the session's |
| 1:1 | Every block of the flow once, in reading order, a paragraph the extraction broke printed whole, in the repaired text; furniture and the parts the outline leaves unread listed beside it | Owner's word; the owner's ruling of R0 (D100) |
| asset library | The book's type styles, colours, images, and page geometry, each tied to block ids | Owner's "library of extract content like font, color guide, images"; geometry and the tie to blocks are the session's |
| transform settings | A file that says what to select, in what order, what wording change is allowed, and how to lay it out | Owner's "transform settings"; the four parts are the session's |
| repair | A change to how a block is read: heading or body, joined or apart, what an unreadable character stands for, a word the extraction broke at a line's end. A repair never puts in words the page does not print | Session's reading of the owner's "repairs"; ruling R1 |
| sorting | What it covers is ruling R5 | Owner's word; reading open |
| classification | A model's or reader's answer that is not a place on the page: a tag, a sort, a repair | Session's term |
| use | A preset of transform settings, or a consumer of the source document, that adds no stage to the tool | Owner's "use cases"; the definition is the session's |

## 3. The tag vocabulary

Both of the owner's lists end in "etc.", so the list is open.

| Owner's word | Depth | Nearest thing in the tool | State |
|--------------|-------|---------------------------|-------|
| item | simple | none | absent |
| map | simple | a `picture` block, with no class | absent |
| monster | simple | `stat_block` (a block role and an entry kind: a block of game statistics, not a creature as such) | partial |
| class | simple | none; the audience trial reads class names off the page as words that name an audience (D92) | absent |
| setting | contextual | reader classes `lore` and `novel` (D79, D82, D83); the redaction's list of setting names (D90) | partial: recorded only on blocks a reading cut, not on every block |
| player-facing | contextual | audience `all` and `some` (D91-D96) | trial; nothing reads it into the index |
| gm-facing | contextual | audience `judge` (D91-D96) | trial. On the 30 sections a reader placed with certainty, the run of D95 (6 requests) agreed with the reader on 30, and the run of D94 (8 requests) on 29 with 1 untagged |
| rules | contextual | entry kind `mechanic`; rule parts and ties (D36-D59) | built, as located spans |
| procedures | contextual | none | absent |
| example | contextual | block role `example`; reader class `example`; the example-label rule of `srdcut.by_label` | built in three places |

The tool also holds tags the owner's list did not name: `note`, `sidebar`, `table`, `caption`, reader classes `content` and `novel`, and the outline's part kinds `body`, `front`, `contents`, `names`, `licence`, `index`, `advert`.

Several of these are classifications already stored today, and proposed hard rule 7 would bind them: block roles from the entry tagger (one model run, its quotes found again), the outline's part kinds (one model run per book, its headings found again), and the SRD reader classes (reader agents, a second reader on some asks, D75 and D86). Section 5's R2 says what check each is given.

## 4. Proposed `CLAUDE.md`, in full

The text below replaces the whole file and shows the options section 5 recommends; a different ruling changes the lines its table names. Goals 2 to 5 keep their numbers, and goal 6 becomes a pointer, because 24 citations of "goal 6" in `docs/DECISIONS.md`, `docs/GOTCHAS.md`, and one source comment mean the SRD, and the log is append-only. Goal 3 is cited three times (twice in D60, once in D91) and goal 5 three times; goal 5's meaning holds, and goal 3's citations read against its old text, "the language model as a prep tier that locates and never judges", which the Decisions entry that records the ruling quotes. Goal 1 is cited nowhere.

```markdown
# pdf-ttrpg-extract

**Audience**: AI agents and humans developing or running this tool.

## Goals

1. Turn a tabletop RPG rulebook PDF into a **source document** and an **asset library**. The source document is one Markdown file holding every block of the book's flow once, in reading order, a paragraph the extraction broke printed whole, in the words the page prints as the extraction read them and the repairs mended them, each block with its metadata: block id, page, box, kind, the heading it stands under, and its tags. Furniture and the parts the book's outline leaves unread are listed beside it. The asset library holds what the book looks like: type styles (font, size, weight, colour), colours, images, and page geometry, each tied to the blocks that carry it.
2. Keep every location and every asset deterministic: all block ids and bounding boxes come from one saved Docling extraction per book, and type, colour, and images from the same PDF's text and image layers, never from a model.
3. Use a language model to repair, to tag, to sort, and to reword where a transform allows a kind of rewording the owner has ruled. A model's claim of a place (a block id, a printed quote, a heading) is re-executed against the saved extraction and dropped when it is not found. A classification (a tag, a sort, a repair) cannot be re-executed against the page; it is stored with the check it passed, and an output uses it only under a check its settings accept.
4. Report honestly: every stage states what it checked and what it could not check; every block of the extraction is in the source document or listed beside it with a reason; every block of an output traces to blocks of the source document.
5. Keep licensed book content out of version control: this repository holds code, synthetic fixtures, structural calibration, and generic transform settings only.
6. Moved: the SRD is use U2 below. Decisions before D97 cite it as goal 6.
7. Produce new documents by **transform**: a settings file says what to select (by tag, part, heading, or page), in what order, what change of wording is allowed, and how to lay it out; the tool writes a new PDF and a new Markdown file from the source document, the asset library, and the settings, and reads both back against what was asked.

## Uses

A use is a preset of transform settings or a consumer of the source document, and adds no stage to the tool.

- U1, the **mechanics index**: where each game mechanic is defined, where it is used, and the page geometry of both, in a form a retrieval (RAG) layer can query. Every body block is claimed by an entry or explicitly skipped.
- U2, the **system reference document (SRD)**: a book's or a series' rules stripped to bare mechanics, as a PDF laid out fresh from the text of the index and the heading containers. It holds no examples, no designer's notes or explanation, no lore, and no content tables (random rolls, templates, names of levels), while tables that state a rule (experience or saving throws by level) stay, and a sidebar stays only when it states an optional rule; its wording may later be changed for grammar only, once the SRD has been seen without such changes. A topic or audience filter (a short fighter SRD) is applied on top of it. Other output paths, such as a compilation of the lore without the mechanics, are separate. Like every book-derived output, an SRD is written under the data directory. Its redacted Markdown prints a line that names the setting in other words, with a footnote of the original (D90).
- U3, a reference for one audience: U2 filtered by an audience tag and what that tag reaches (D60).
- U4, a compilation of the lore without the mechanics.
- U5, the ultra-lite: a player's reference cut from U2 by tier and reworded (D83, D85, D93).
- U6, a lexicon of a game's terms, the groundwork for cross-references, and the map by which another tool reads values out of a reader's own copy of a book (D59).

## Non-goals

- Changing what a book says. A transform selects, orders, and lays out the book's words. A change of wording is allowed only of a kind the owner has ruled, each recorded with its check: grammar after a cut (U2), a line that names the setting printed in other words with a footnote of its original (D90), and the reworded ultra-lite (D85).
- Reproducing the source page. A new PDF is laid out fresh from the source document, as a flow in one or more columns, and styled from the asset library or a theme. Docling owns reading the layout; this tool reads no more of a PDF than its text and image layers.
- Embeddings, hosted search, or any published data product.

## Hard rules

- Book-derived data (Docling JSON, source documents, asset libraries, model responses, tags, indexes, outputs, audit packages) MUST be written under the data directory, and the tool MUST refuse a data directory inside this repository.
- Tests MUST use synthetic fixtures. A test MUST NOT require a real book and MUST NOT embed book text or book assets.
- Reports printed to the console or CI MUST be structural: ids, counts, coordinates, and snippets of at most 40 characters.
- A model's tool schema MUST NOT contain a verdict field (pass/fail, valid, confidence-as-gate).
- A model-supplied block id that the request did not contain MUST be dropped and counted, never repaired.
- A model repair MUST reach the source document only as a ruling in the book profile (an override or a profile value), stored with the run that proposed it and the check it passed.
- A classification MUST be stored with the check it passed, and a transform MUST name the checks it accepts.
- A change to extraction (Docling version, ordering, block ids) invalidates every stored tag, repair, asset, and output; every stored profile, ledger, request, tag set, asset library, and output names or holds the extraction it was made from, and the build refuses to mix.
- When a detector fails on a page, the fix is a per-page override in the book profile, not a retuned global constant.
- A whole-book model run MUST NOT start without the owner's explicit go-ahead on spend.

## Where things are

| Document | Scope |
|----------|-------|
| [Architecture](docs/ARCHITECTURE.md) | Layers, module graph, contracts, design rules and their evidence |
| [Decisions](docs/DECISIONS.md) | Dated, append-only log: problem, ruling, what was rejected, cost |
| [Gotchas](docs/GOTCHAS.md) | Ledger of symptoms, causes, and where the fix or gate lives; rows are never deleted |
| [README](README.md) | Install and command usage |
| [Local compute](docs/LOCAL-COMPUTE.md) | Extraction and model endpoints on machines the owner runs |

## Conventions

- Python, `src/` layout, package `ttrpg_extract`; tests in `tests/`, one test module per source module.
- Shared types live in `src/ttrpg_extract/models.py`; text comparison lives in `src/ttrpg_extract/textnorm.py`. Other modules import these and do not redefine them.
- Run `python -m pytest` before every commit; commit each finished slice.
- A mechanism change is measured as a whole-corpus diff of the source documents, and of the index where the change reaches it, and the changed blocks are read against the page before the change is kept.
- A new defect class gets a gate and a Gotchas row in the same change.
- A new use is added as transform settings or a consumer module, never as a stage of the tool.
```

### Source of each line

K: kept word for word. R: reworded from the current line. O: new, from the owner's words of section 1. I: new, the session's inference. A ruling named in the last column changes the line if it goes another way.

| Line | Mark | What changed and why | Ruling |
|------|------|----------------------|--------|
| Goal 1 | O + I | The owner's 1:1 tagged Markdown and library replace the mechanics index. What "1:1" holds is the owner's ruling of R0 (D100). "The flow", "once, in reading order", the metadata fields, "as the extraction read them and the repairs mended them", and "tied to the blocks" are I. The repair clause is there because `srd.mend` makes broken words whole (D77) and `glyph_names` prints a symbol by its name (D78) | R0, R1 |
| Goal 2 | R | "Every asset" and the PDF's text and image layers added; the Docling clause is K | R4 |
| Goal 3 | R + O + I | "Repair, tag, sort" is O. "Reword where a transform allows" is I, from D85 and D90, where a model or an agent wrote the rewording. "Locates and never judges" is replaced, because the owner's contextual tags are judgements: places are re-executed as before, and classifications carry their check (I) | R1, R2, R5 |
| Goal 4 | R | "Every body block is either claimed or explicitly skipped" is index vocabulary and moves to U1. The tool-level rule, "in the source document or listed as left out", and the trace from output to source are I | R0 |
| Goal 5 | R | "Book text" becomes "book content" so images and fonts are covered; "generic transform settings" added (I) | R4, R7 |
| Goal 6 | I | A pointer, so 24 citations of "goal 6" still lead to the SRD | |
| Goal 7 | O + I | The owner's "transform settings -> new pdf + .md out". The four parts of a settings file and the read-back are I | R3 |
| Uses intro | I | Defines a use, so the list does not grow stages | |
| U1 | R | The old goal 1 from its colon on, word for word, with the claimed-or-skipped clause of old goal 4 | |
| U2 | K + R | The old goal 6 from its colon on, word for word (D71's ruling); the last sentence on the redacted Markdown is I, from D90. "From the text of the index and the heading containers" is left as the owner ruled it; under goal 1 the session would read it as "from the source document", which is the owner's to reword | |
| U3, U4 | R | The fighter SRD and the lore compilation of old goal 6 and D60, given numbers | |
| U5 | I | The ultra-lite of D83, D85, and D93, built today by scripts outside the tool | |
| U6 | R | The owner's three uses of the finer reading of ties, recorded in D59 | |
| Non-goal 1 | R | The old non-goal on rewriting, with the kinds ruled since (D85, D90) listed. D85's open question asks whether the non-goal names the ultra-lite, and D90 put the same gap to the owner | R6 |
| Non-goal 2 | R | The old non-goal "a general PDF layout engine", reworded to allow a styled flow in columns and a read of the PDF's text and image layers. D87's open question asks for the columns wording | R3, R4 |
| Non-goal 3 | K | | |
| Hard rules 1, 2 | R | Source documents, asset libraries, tags, and outputs added to book-derived data; "or book assets" added to tests | |
| Hard rule 3 | K | | |
| Hard rule 4 | R | "The tagger tool schema" becomes "a model's tool schema": the outline, parts, ties, and audience requests carry tools too | |
| Hard rules 5, 9, 10 | K | | |
| Hard rule 6 | I | The form a model repair takes inside goal 3 | R1 |
| Hard rule 7 | I | The check a classification carries. It binds classifications stored today, so R2 gives each its check | R2 |
| Hard rule 8 | R | Repairs, assets, tag sets, and outputs added to what an extraction change invalidates | |
| Where things are | R | "Pipeline stages" becomes "Layers", to match the re-sectioned Architecture | |
| Conventions 1-3, 5 | K | | |
| Convention 4 | R | The corpus diff is of the source documents, and of the index where the change reaches it | |
| Convention 6 | I | Keeps uses from growing stages of their own | |

Counted: goals 1, 3, 4, and 7 change in meaning; four hard rules are reworded and two are new; two non-goals are reworded.

## 5. Rulings this needs

A ruling is asked where a written rule conflicts with the target, where an owner's word has more than one reading that changes the result, or where an open question of Decisions is touched. Every option is applied to the same invented page, which holds no book's words.

### The invented page

Page 14 of an invented book, as printed, in two columns:

```text
CHAPTER 3: HIRELINGS                                        14     <- running head and folio
TORCHBEARERS                                                       <- display heading
A torchbearer carries a light for the party                        <- foot of the left column
and asks 2 gp a day.                                               <- head of the right column; the extraction made two blocks
Morale:                                                            <- a label the layout drew as its own line
7
Range ........ 30 feet                                             <- leader dots the PDF gives no meaning for
In the Free March, torchbearers keep a guild.                      <- names the invented setting
Example: Odrun hires two torchbearers before the crypt and pays 4 gp each day.
[boxed] Designer's note: we wanted light to matter.                <- the extraction reads it between the two halves of the paragraph
[picture of a floor plan]
Map 2: The Old Crypt                                               <- caption
Purchased by a.reader@example.com                                  <- purchaser's stamp, every page
```

The book's page 3 is its credits, a part of kind `names` that the outline leaves unread (D49).

### R0. What "1:1" holds

Ruled by the owner on 2026-12-11 (D100): furniture A, unread parts B, the broken paragraph B, the text A. The tables stay as the options were put.

Four questions, one table each.

Furniture:

| Option | The page's part of the source document |
|--------|----------------------------------------|
| A. Listed beside the flow (recommended) | The running head, the folio, and the stamp are in the book's manifest as furniture, with page and box and no words; the folio is metadata of every block on the page |
| B. Printed in place | The running head, the folio, and the stamp are blocks in the file, in reading order |

Under B the purchaser's stamp is in every source document and every output made from one, which D42 and every `srd` run refuse today.

Unread parts:

| Option | The credits page |
|--------|------------------|
| A. In the file, tagged with their part (recommended) | The credits are printed in place, each block tagged `part=names`; an output's settings leave them out by tag |
| B. Listed beside the flow | The credits are in the manifest as an unread part with their pages, like furniture |

A keeps the file 1:1 with the book's flow, and the outline's sort becomes a tag (R5).

A paragraph the extraction broke at a column:

| Option | The torchbearer paragraph |
|--------|---------------------------|
| A. Two blocks, the join marked (recommended) | `A torchbearer carries a light for the party` and `and asks 2 gp a day.` stay two blocks with their own ids and boxes; the second carries `joins=prev`, from the rule `srd.mend` uses today; an output prints them as one paragraph |
| B. One block | The file prints one paragraph under the first block's id, and the second id is listed as merged into it |

A keeps one entry of the file for one block of the extraction, so every id and box stays where the extraction put it.

Extracted or repaired text:

| Option | The leader-dots line |
|--------|----------------------|
| A. The repaired text, each repair named in the metadata line (recommended) | `Range 30 feet`, its metadata line holding `repair=leader_run`; the extracted characters stay in `blocks.json` under the same id |
| B. The extracted text, repairs in metadata only | `Range [?] 30 feet`, as `srd` prints an unreadable run today, with `repair=leader_run` in the metadata line for an output to apply |

A reads as the page reads, and goal 1's text says so; B keeps the file to the extraction's characters. A repair comes from a ruling in the profile (`leader_run`, `glyph_names`) or from a rule in code (`srd.mend`'s joins and whole words), and the metadata line names which.

### R1. What a model repair may do

| Option | What happens to "Morale:" and "7", and to the leader dots |
|--------|----------------------------------------------------------|
| A. No model repair; people and reader agents write overrides, as now | The `labels` gate lists "Morale:" as a label read as a heading. It stays a heading, and "7" stays cut off from its rule, until a person or a reader agent writes a `body` override (D65, D72). The dots print as a mark of unreadable characters until a person sets `leader_run` in the profile (D78) |
| B. The model proposes, a second reader agrees, and only then is it stored (recommended) | The model is shown the gate's finding and the blocks around it, and proposes a `body` override for "Morale:" and `leader_run = 4` for the dots. Code checks what code can: the action is one the block allows, the run removes only unreadable characters, and the gates report no new finding. That confirms nothing about whether "Morale:" is a label, since the `labels` finding ends for any override written on its line (`gates.py:1069-1071`). So a second reader (a reader agent, as in D72, or a person) is shown the same finding and the proposal; the override is stored, with the run and the reader, only when the two agree. A seeded sample of stored overrides is scored by a person |
| C. The model rewrites the block's text | The source document prints "Morale: 7" and "Range: 30 feet" in the model's words, with the extracted text kept beside them. The words are no longer the extraction's |

Recommended B. It is the owner's "LLM for repairs", and it treats a repair as what it is: a classification ("this line is a label"), which hard rules 6 and 7 store with its check. C breaks goal 2 and non-goal 1.

### R2. When a classification may reach an output

Ruled by the owner on 2026-12-11 (D102): E. The defaults in option E stay the session's and untested.

The model tags the torchbearer paragraph `player-facing` in one run and `gm-facing` in another.

| Option | What a player's reference made from the page prints |
|--------|------------------------------------------------------|
| A. One run's word | Whichever run is used. In D95 the same model and prompt, in two runs that differed in packing and were two draws, put one stretch of sections under two audiences, one audience to a request |
| B. Two runs, packed differently, must agree | Nothing for the paragraph; the output's report counts it. D95's stretch would leave 12 of its 20 sections untagged |
| C. A printed cue must be found | Nothing, unless the section prints words that name whom it is for and the run cited them. The cheapest tier's whole-book run named no one on 444 of its 667 `some` tags (D92); the middle tier named no one on 20 of 89 on the stretch on magic research (corrections to D92) |
| D. A seeded sample read by a second reader, its error rate stored | The run's tag, with the book's error rate for that tag in the output's report |
| E. Every run stored; each output's settings name the checks they accept, with defaults (recommended) | Proposed defaults, the session's and untested: a reference made to be shared accepts B, and its report gives D's error rate where a sample has been read; a draft accepts A and says so; a printed cue found again (C) is stored as evidence and is not a check alone, since D91 says a found name is not shown to name whom a section is for. Here: the shared reference prints nothing for the paragraph and counts it; a draft prints it under the run's tag and names the run. B itself is untested: whether one request sent twice unchanged agrees with itself is not known (corrections to D96) |

The checks given to classifications stored today, under E: block roles from the entry tagger and the outline's part kinds, "one model run, places found again"; SRD reader classes, "one reader", or "two readers" where a second reading exists (D75, D86). The preset that reproduces today's mechanics SRD accepts "one reader" for reader classes, so it is byte-identical to today's command; whether a shared SRD keeps accepting one reader is part of this ruling.

Four rulings on the audience step stay open as D92 put them: the list of audiences, the unit, the check, and where following stops. E answers the check for what reaches an output and leaves the other three.

### R3. How a new PDF looks

| Option | The page in a new PDF |
|--------|-----------------------|
| A. A plain flow, as `srdpdf` writes today | Helvetica throughout, one or more columns, the heading larger, no picture, the note as a paragraph |
| B. A flow styled from the asset library or a named theme (recommended) | The same flow, with the book's heading style, body size, and ink colours, or a theme's; the floor plan placed with its caption when the settings keep pictures; the note boxed |
| C. A copy of the source page's layout | The page as printed: the note boxed where it stood, the plan at its place, the two columns as cut. This needs a layout engine of the kind the current non-goal rules out |

Recommended B: the owner's "font, color guide, images" plus "new pdf" asks for it, and the flow layout with its checks (D73, D87) carries over. B answers D87's open question on columns with non-goal 2's text. B also adds to the writer's dependence on PyMuPDF, which is under the AGPL; whether the writer may depend on it has been open since D73.

### R4. Reading the PDF for assets, and what is kept of fonts and images

D1 rejected "a second geometric extractor beside Docling for cross-checking", and its cost line says font face and size are unavailable. The audit (D28, D33) and the symbol inks (D78) already read the PDF's text layer as a witness and store nothing of its geometry as block data.

Where assets come from:

| Option | What the library holds for the page |
|--------|-------------------------------------|
| A. Docling's export only | The floor plan cropped from Docling's picture box; no type and no colour, which Docling does not give |
| B. Type and colour from the PDF's text layer, images from its image streams (recommended) | For each run of type: font name, size, weight, and ink, tied to the block whose box holds it. The floor plan from its image stream, or cropped from the page render where no stream is found. Block ids, boxes, and order are still Docling's alone |

What is kept of fonts:

| Option | What an output can do with the heading "TORCHBEARERS" |
|--------|------------------------------------------------------|
| A. Names and metrics only (recommended) | Set it in an open font of the same class (a serif display face) at the book's size and ink |
| B. Font programs copied as well | Set it in the book's own face, from the program saved under the data directory |

Recommended: B for where assets come from, A for fonts. Embedded fonts are commonly subsets that hold only the glyphs the book printed [inferred — verify per book], so a rewording or a redaction can need a letter the subset lacks. A book's licence does not cover a font's redistribution [inferred — not checked]. Under every option, images and fonts stay under the data directory, as goal 5 and hard rule 1 require.

### R5. What "sorting" covers

| Option | What sorting does with the page |
|--------|---------------------------------|
| A. The book's parts only, as built | The outline sorts page 3 into `names` and page 14 into `body` (D47-D49); nothing else is sorted |
| B. Parts, and the order of sections in an output (recommended) | As A, and an output's settings may order its sections by tag: a creature book's entries grouped by kind, the hirelings before the spells. The source document keeps the book's order |
| C. Also reading order inside the source document | As B, and a repair may move a block the extraction reads in the wrong place, such as the boxed note read before the heading it sits under. This needs an override of order, and the Architecture's contract "Block order is Docling's reading order, unchanged" changes |

Recommended B. Under R0's ruling the broken paragraph is printed whole at its first block's place and the note follows it, as `srd.mend` does today; under A and B of R5 nothing else moves.

### R6. Which rewordings non-goal 1 names

The page's setting line under the redacted Markdown of U2, under every option: `Torchbearers keep a guild.[^1]`, and the footnote `[^1]: In the REDACTED, torchbearers keep a guild.` (D90's form). The options change what `CLAUDE.md` says of it.

| Option | Non-goal 1 says |
|--------|-----------------|
| A. Grammar only, as now | Only a grammar change after a cut. The redacted line and the reworded ultra-lite contradict `CLAUDE.md`, as D90 records |
| B. The kinds ruled so far (recommended) | Grammar after a cut, the setting line with its footnote (D90), and the reworded ultra-lite (D85). A new kind is added to the list by the owner |
| C. A clause with no list | "A kind of rewording the owner has ruled, recorded in Decisions with its check." `CLAUDE.md` does not change when a kind is added |

Recommended B: a kind of rewording is a change to what the tool may print, and B keeps every such change in the owner's own text.

### R7. Where a list of tag values lives

Ruled by the owner on 2026-12-11 (D102): B.

D91 rejected a closed list in code, and D96 left where a list's file is stored to the owner.

| Option | Where "monster" and "Free March" are written |
|--------|----------------------------------------------|
| A. In code | Both in a module; rejected by D91 for the second, which is one book's word |
| B. Generic values in the repository, a book's values under the data directory (recommended) | "monster" in a vocabulary file in the repository; "Free March" in the book's vocabulary under the data directory, beside the redaction's list of names |
| C. Every list per book, under the data directory | Both in the book's vocabulary; each book starts with no list |
| D. In the book's profile | Both in `profile.json`, which `profile --relearn` keeps |

Recommended B: a generic word is not book text and can be tested on synthetic fixtures; a book's own names are book text and goal 5 keeps them out.

### Not rulings: the session's recommendations

- The Markdown syntax for metadata: an HTML comment before each block, `<!-- id=#/texts/12 p=14 kind=body box=45,100,284,158 tags=mechanic,note@s4 -->`. It prints nothing in a Markdown viewer, reads back by line, and diffs cleanly. Rejected: a Pandoc fenced div around each block (common viewers show the `:::` lines) and plain Markdown with a JSON sidecar (the two drift apart). One page of the rulebook written all three ways, from the stored extraction, index entries, and SRD readings, is under the data directory; it holds book text, so its path is not given here.
- The settings format: TOML, one file per output, with sections `select`, `order`, `rewrite`, `layout`, and `output`. Generic presets, such as today's mechanics SRD, live in the repository; settings that name a book's headings, names, or pages live under the data directory.
- The work order of section 6.

## 6. Where the work sits, and what is left

### 6.1 The existing work, by layer

Line counts are of whole source files on 2026-12-11. A file that spans layers is named by its function groups in each, and its lines are not split: those rows say "part of".

| Layer | Modules and function groups | Lines | State | Decisions |
|-------|-----------------------------|-------|-------|-----------|
| L1 Extract | `extract`, `store`, `paths`, `models`, `textnorm` | 2,168 | Built; 100 books extracted | D1-D5, D16, D19, D27 |
| L2 Calibrate and structure | `profile`, `calibration`, `containers`, `tables`, `symbols`; `outline` (a model's sort of the book's parts) | 2,080 | Built; heading ranks not built (D67) | D11, D17, D30, D40-D42, D47-D49, D66-D72 |
| L3 Repair | profile overrides (`heading`, `body`, `furniture`, `skip`, `name_table`) and profile values (`apart_ids`, `join_ids`, `glyph_names`, `glyph_signs`, `leader_run`, `ink_names`, `unread_pages`); extraction gates `gate_glyphs`, `gate_repeats`, `gate_labels`, `gate_names`; `srd.mend` (paragraphs, words, and ranks the extraction broke); `audit` (every block drawn over the page, and what no block covers) | part of `profile`, `gates`, `srd`, `audit` | Built for people and reader agents; no model repair | D27, D28, D42, D65, D68-D72, D77, D78 |
| L4 Source document | `srd.compose` with nothing cut (the `srd` command without `--mechanics`), the `srdmd` writer and read-back, `containers.jsonl` | part of `srd`; `srdmd` | Partial: a file of the whole flow exists, with a page mark on each heading; no block ids, no tags, no metadata | D66, D73, D77 |
| L5 Asset library | `audit`'s PDF helpers (word boxes, bold, image objects, repeated image streams, page render); `audit.read_inks` and `symbols.place` (the ink of each named symbol) | part of `audit`; `symbols` | Not started as a library; the readers exist | D28, D33, D67, D78 |
| L6 Tagging | `tagger` (batch and local transport), `prompt` and `verify` (entries), `ruleparts` and `chunks` (rule parts and ties by notation), `modelparts`, `modelties`, `audience`, `marking` (a person's scoring of marks), `trainset`, `canon`; `srdcut`'s asks and takes (reader classes) | 5,759, plus part of `srdcut` | Built for location; classification on trial (audience) or as SRD readings | D6-D8, D29-D39, D43-D59, D61-D64, D74-D76, D91-D96 |
| L7 Transforms | `srdcut.cut`, `by_label`, `level_titles`; `outline.unread`; `srdredact`; scripts outside the tool for the ultra-lite, the series join, and following one class | `srdredact` 395, plus part of `srd`, `srdcut`, `outline` | One family built (leave-outs and redaction); no settings file | D74-D90, D92, D93 |
| L8 Renderers | `srdpdf` (flow layout, columns, wide tables) with `srd.placement`, `srd.read_back`, `srd.astray`; `srdmd` | `srdpdf` 400, `srdmd` 188, plus part of `srd` | Built and checked; one font, no pictures | D73, D77, D87, D88, D90 |
| U1 Mechanics index | `openings` (cues for the entry tagger), `stitch`, entry gates (`gate_start`, `gate_stop`, `gate_residue`, `gate_overlap`, `gate_coherence`, `gate_tables`, `gate_openings`), `tables.with_tables`, `index` with `index.search`, `pipeline` | 1,574, plus part of `gates`, `tables` | Four whole books on the cheapest tier; 18% to 65% of body blocks in no entry (D61) | D9-D26, D29, D34, D61, D62 |
| U2 SRD | the CLI's `srd`, `srd-ask`, `srd-take`, `srd-redact`, `srd-inks`; `docs/SRD-READER-BRIEF.md`; stored readings | part of `cli` | Four core books read whole; the series joined by hand | D71-D90 |

`cli.py`, `gates.py`, and `audit.py` together are 5,807 lines and span several layers; the CLI wires every one.

### 6.2 Work packages to reach the target

Sizes are relative and inferred. S is about `srdmd` and its tests, one slice; M about `containers` or `symbols` with their rulings, a few slices; L about `audience` from D91 to D96, about a week of sessions. The basis is this repository's history: about 20,000 lines of source in 192 commits from 2026-11-15 to 2026-12-11.

| WP | What | Builds on | Spend | Ruling | Size | Done when |
|----|------|-----------|-------|--------|------|-----------|
| 1 | Apply the ruling: `CLAUDE.md`, Architecture re-sectioned by layer, README, the `pyproject.toml` description, the docstrings of the package and the CLI | this proposal | none | the whole proposal | S | No file calls the index the product; every use is listed as one |
| 2 | Source document writer: every flow block in order with its metadata line; display and body-size headings as two Markdown levels until WP4; a picture block as a placeholder named by its id, which WP5's library resolves with no second pass; R0's merged paragraphs and repaired text, as `srd.mend` makes them, each node naming every block it holds; the book's manifest of furniture, skips, unread parts, and blocks left out with their reasons; a read-back that finds each block once with its words | L2, L4, `srdmd` | none | R0 | S-M | All 100 books written and read back with no finding; per book, blocks, furniture, skips, and unread parts add up to the extraction |
| 3 | Tag store: one record per tag (block or section, family, value, quotes found again, the run, the check, the extraction); adapters from what is stored (entry kinds and roles, outline parts, SRD readings, audience runs), each with the check R2 gives it; a section tag stored with its section's block ids, and projected onto today's containers with a count of those whose section changed since the run (the projection D91 did not build) | L6 stores | none | R2, R7 | M | The source documents of the four core books carry every stored tag with its check; a tag of another extraction is refused; the projection's count is printed per book |
| 4 | Heading ranks, so the source document's levels follow the book | D67's measure, per-book classes in the profile | none | how display headings are ranked (open since D66) | M-L | Ranks for the four core books; a gate lists headings left unranked |
| 5 | Asset library: type runs per block (font, size, weight, ink); images from streams, else page crops, deduplicated, page decoration marked; a palette; type classes tied to the calibration's kinds; a side store keyed by the extraction id, as the symbol inks are, so no stored tag is invalidated | L5 readers | none | R4 | L | Every block of the four core books has its type runs; every picture block has an image or a reason; a gate lists images no block holds |
| 6 | Model repair loop: from gate findings the model proposes overrides; code checks form and finds no new finding; a second reader agrees; a person scores a seeded sample | L3, `tagger`, `marking` | small, per book, on the owner's go-ahead | R1 | M | On the four core books, every stored override names its run and its reader, drops are counted by reason, and the sample's score is recorded |
| 7 | Simple tags (item, monster, class, map; any further family named by the owner): local rules first (a stat block's fields, a ruled name table, a picture with a caption), then a model at the section, in the request shape of `audience`. A map needs a model that reads images, a new kind of spend | WP3, WP5 | yes | R7 | M per family | Each family on the four core books with its check, and a seeded sample scored by a person |
| 8 | Contextual tags: the audience step and the SRD reader classes as families of the store; procedures as a new family; each with its check under R2 | WP3, D96 | yes | R2 and the four of D92 | L | Each family on the four core books with a stated check and its measured agreement |
| 9 | Transform settings: the schema; ordering by tag (R5); today's `srd` flags as the preset `srd-mechanics`; the ultra-lite, the series join, and following one class moved in from scripts | WP2, WP3 | none | R3, R5, R6 | M-L | The preset's mechanics SRD of the four core books is byte-identical to today's command; the ultra-lite is made by the tool |
| 10 | Styled renderer: a theme from the asset library or a named theme; fonts under R4; pictures placed; Markdown with a folder of assets | WP5, WP9, L8 | none | R3, R4, PyMuPDF (open since D73) | L | A styled SRD and a styled lore compilation of one book pass the placement, read-back, and astray checks |
| 11 | Several books in one output: an entry two books print, a rule one book refines | WP2, WP9 | none | the open question of D80 | M-L | The four core books joined by the tool |
| 12 | The index on the new base: entries read from the source document and the tag store; the whole-book pass on the strongest tier waits | WP3 | the owner's, sized at $33 to $42 | none new | M | The index of the four books rebuilt from the tag store and diffed against the stored one |

### 6.3 Recommended order

- WP1, once the owner rules.
- WP2, then WP3: they make the target's central file real with no spend, and every later package reads them. WP2 was built on 2026-12-11 (D101): a picture's id stands on its metadata line, and its placeholder prints no id. The owner then asked for the full record on each entry and for tables and images as files, fused across page turns (D107): each entry's metadata is a record of every block it holds, a table is a CSV file, and a picture is a crop from the page, so WP5's images from streams, deduplication, type, and palette remain, and the crops stand where its library has none.
- WP4, WP5, and WP6 depend on none of each other and run side by side. WP4 and WP6 change containers and headings, which WP3's projection counts.
- WP9, proven by reproducing today's mechanics SRD to the byte before any new preset.
- WP7 and WP8, which spend, once the store and the settings exist to receive them.
- WP10, WP11, and WP12 last.

The SRD of the four core books exists today and does not wait on any of this.

### 6.4 Open questions of Decisions this touches

| Open question | Where it goes |
|---------------|---------------|
| D85: whether non-goal 1 names the reworded ultra-lite | R6 |
| D87: whether the layout non-goal names a flow in columns | R3 |
| D90: `CLAUDE.md` still states the grammar-only limit | R6 |
| D73: whether the writer may depend on PyMuPDF (AGPL) | WP10; R3 adds to the dependence |
| D66, D67: how display headings are ranked | WP4 |
| D80: a series' SRD | WP11 |
| D92: the list of audiences, the unit, the check, where following stops | R2 answers the check for outputs; WP8 needs the other three |
| D96: where a list's file is stored | R7 |

## 7. The strongest case against this proposal

Strong, and it bears on goal 3 as proposed, not on the flip, which is the owner's ruling. Goal 3 as proposed lets classifications into outputs under a check chosen per output. The project's rigour was built for places, which code can re-execute, and no contextual family has a measured check yet. D95 found the middle tier putting one stretch of sections under two audiences in two runs; R2's defaults would leave most of such a stretch untagged in a shared output, and nothing yet says how large that hole is across a book. Two named outputs, the index and the SRD, gave every slice a measurable end. A source document with open tag families has none unless each package carries a "done when", as section 6.2 tries to, and those criteria are the session's, unmeasured.

The alternative keeps goal 3 as written: the model locates and never judges, and the deeper tags stay out of every output until a check exists. The cost of that: the owner's contextual tags (setting, player-facing, gm-facing, procedures) reach no output, and U3 cannot be built.

Consequences, either way:

- Ruled as proposed: goals 1, 3, 4, and 7 change in meaning; four hard rules are reworded and two added; two non-goals are reworded; the 24 citations of goal 6 still resolve; the mechanics SRD of the four core books is unchanged.
- Not ruled: the target is reached only as far as the SRD's transforms reach, and the source document, the asset library, and the settings file have no goal to be built under.

## 8. What changes when the ruling is applied

- `CLAUDE.md`: replaced by the text of section 4, as ruled.
- `docs/ARCHITECTURE.md`: the opening line, which says the pipeline "turns a rulebook PDF into a mechanics index"; the pipeline table re-sectioned into layers L1 to L8 and uses U1 and U2; a section for the source document's format and one for the asset library's store; the contract on block order if R5 goes to C.
- `README.md`: the opening line ("Builds a **mechanics index**"); the workflow table split into the tool's commands and each use's commands.
- `pyproject.toml`: the `description` field.
- `src/ttrpg_extract/__init__.py` and `src/ttrpg_extract/cli.py`: the first line of each docstring.
- `docs/DECISIONS.md`: the ruling recorded as its own entry; nothing earlier is edited.
