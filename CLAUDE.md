# pdf-ttrpg-extract

**Audience**: AI agents and humans developing or running this tool.

## Goals

1. Build a per-book **mechanics index** from tabletop RPG rulebook PDFs: where each game mechanic is defined, where it is used, and the page geometry of both, in a form a retrieval (RAG) layer can query.
2. Keep every location deterministic: all block ids and bounding boxes come from one saved Docling extraction per book, never from a model.
3. Treat the language model as a prep tier that locates and never judges: every model claim is re-executed against the saved blocks before it reaches the index.
4. Report honestly: every gate states what it checked and what it could not check, and every body block is either claimed or explicitly skipped.
5. Keep licensed book text out of version control: this repository holds code, synthetic fixtures, and structural calibration only.
6. Produce a **system reference document (SRD)**: a book's or a series' rules stripped to bare mechanics, as a PDF laid out fresh from the text of the index and the heading containers. It holds no examples, no designer's notes or explanation, no lore, and no content tables (random rolls, templates, names of levels), while tables that state a rule (experience or saving throws by level) stay, and a sidebar stays only when it states an optional rule; its wording may later be changed for grammar only, once the SRD has been seen without such changes. A topic or audience filter (a short fighter SRD) is applied on top of it. Other output paths, such as a compilation of the lore without the mechanics, are separate. Like every book-derived output, an SRD is written under the data directory.

## Non-goals

- Rewriting, summarizing, or paraphrasing book text. The index points at the printed page and does not restate it. The SRD's one exception is a change of wording for grammar only, where cutting out examples and lore leaves a sentence broken; the mechanic it states must not change.
- A general PDF layout engine. Docling owns layout; this tool owns verification, stitching, gating, and indexing.
- Embeddings, hosted search, or any published data product.

## Hard rules

- Book-derived data (Docling JSON, model responses, index files, audit packages) MUST be written under the data directory, and the tool MUST refuse a data directory inside this repository.
- Tests MUST use synthetic fixtures. A test MUST NOT require a real book and MUST NOT embed book text.
- Reports printed to the console or CI MUST be structural: ids, counts, coordinates, and snippets of at most 40 characters.
- The tagger tool schema MUST NOT contain a verdict field (pass/fail, valid, confidence-as-gate).
- A model-supplied block id that the request did not contain MUST be dropped and counted, never repaired.
- Every stored profile, ledger, and request names or holds the extraction it was made from, and the build refuses to mix. After a change to extraction (Docling version, ordering, block ids) stored work is used again only by `carry.py`'s two tests: an answer whose request reads the same, a ruling whose blocks are unchanged (D165). Never by block id alone.
- When a detector fails on a page, the fix is a per-page override in the book profile, not a retuned global constant.
- A whole-book model run MUST NOT start without the owner's explicit go-ahead on spend.

## Where things are

| Document | Scope |
|----------|-------|
| [Architecture](docs/ARCHITECTURE.md) | Pipeline stages, module graph, contracts, design rules and their evidence |
| [Decisions](docs/DECISIONS.md) | Dated, append-only log: problem, ruling, what was rejected, cost |
| [Gotchas](docs/GOTCHAS.md) | Ledger of symptoms, causes, and where the fix or gate lives; rows are never deleted |
| [README](README.md) | Install and command usage |
| [Style guide](docs/STYLE-GUIDE.md) | How the service's web page looks and works; read it before a change to the page |
| [Local compute](docs/LOCAL-COMPUTE.md) | Extraction and model endpoints on machines the owner runs |

## Conventions

- Python, `src/` layout, package `ttrpg_extract`; tests in `tests/`, one test module per source module.
- Shared types live in `src/ttrpg_extract/models.py`; text comparison lives in `src/ttrpg_extract/textnorm.py`. Other modules import these and do not redefine them.
- Run `python -m pytest` before every commit; commit each finished slice.
- A mechanism change is measured as a whole-corpus diff of the index, and the changed entries are read against the page before the change is kept.
- A new defect class gets a gate and a Gotchas row in the same change.
