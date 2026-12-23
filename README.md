# pdf-ttrpg-extract

Builds a **mechanics index** from a tabletop RPG rulebook PDF: where each game mechanic is defined, where it is used, and the page geometry of both.

Docling reads the layout once. A language model proposes where mechanics are defined and used, citing block ids and exact quotes. Code re-executes every proposal against the saved blocks, stitches passages across page turns, gates the result, and writes the index. Goals and hard rules are in [CLAUDE.md](CLAUDE.md); the design and its reasons are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install

Requires Python 3.11 or later.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -e ".[extract,tag,dev]"
```

- `extract` installs Docling (large: it brings PyTorch, and downloads layout models on first use).
- `ocr` installs RapidOCR, which brings its own models and reads pages on the CPU.
- `tag` installs the Anthropic SDK, needed only to send pages to the batch API. `tag-local`, which sends them to servers you run, needs nothing extra.
- Running extraction or a model on your own machines: see [Local compute](docs/LOCAL-COMPUTE.md).
- Every stage after extraction runs without either.

## Data directory

Everything derived from a book is written under one data directory, which must be outside this repository. There is no default.

```bash
export TTRPG_EXTRACT_DATA=/path/outside/the/repo
```

Or pass `--data-dir` before the command. A path inside the repository is refused.

## Run it over a folder

```bash
ttrpg-extract --data-dir /srv/ttrpg/data serve --inbox /srv/ttrpg/inbox --settings settings.toml
```

`serve` watches the folder and moves every PDF in it through the pipeline by itself: extraction, calibration, the PDF's own stream, OCR, the outline, the source document with its tables, pictures, tags and highlighted pages, and the OCR comparison. `<data>/index.html` lists every book, where it stands, what it waits for, and links to its output. It can be stopped and started anywhere, and goes on from what is on disk; `--once` makes one pass and stops.

- It sends nothing to a model unless the settings or the web page name one for the task. Naming it is the go-ahead on spend, held to the limit in dollars you set; **a limit of 0 is no limit**. Every answer paid for is kept until you delete it. [settings.example.toml](deploy/settings.example.toml) explains each setting and spends nothing as it stands.
- A book a stage refuses waits for you, with the reason on the status page, and the other books go on.
- To keep it running in a container of its own: [Local compute](docs/LOCAL-COMPUTE.md#the-service-a-folder-in-finished-books-out).
- The entry tagger, the audience and rule-part runs, and the repair steps are not in it yet; `source` picks up any that were run by hand.

The same stages by hand, one command each:

## Workflow

Each command is one stage. `--book` is a short name you choose for the book, in lower case (`rules`, `bestiary`); `BOOK` stands for it below and in the names of its files, and `FILE.pdf` for its PDF.

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `ttrpg-extract extract FILE.pdf --book BOOK` | Runs Docling once and saves the blocks. `--pages 90-99` extracts a range for piloting. |
| 2 | `ttrpg-extract profile --book BOOK` | Learns body size, heading floor, pitch break, running furniture, and the offset between the PDF's pages and the printed page numbers from the book's own blocks, and prints the evidence. Where the margins print no number, give the offset: `--folio-offset 2`. |
| 3 | `ttrpg-extract tables --book BOOK` | Lists every table's shape for a spot-check against the printed page. |
| 4 | `ttrpg-extract requests --book BOOK --canon canon/acks.toml --draw 5 --seed 1` | Builds the per-page requests and prints the cost exposure. `--pages` and `--all` also select pages. |
| 5 | `ttrpg-extract tag --book BOOK --model MODEL --yes-spend` | Submits the requests as one batch. Without `--yes-spend` it prints the exposure and stops. |
| 6 | `ttrpg-extract tag --book BOOK --model MODEL --collect` | Stores the responses once the batch has ended. |
| 5-6 alt | `ttrpg-extract tag-local --book BOOK --model ALIAS --endpoint http://host:8080/v1 --yes-send` | Sends the requests to OpenAI-compatible servers you run instead; repeat `--endpoint` to spread them. Build from it with `build --local-run ALIAS`. See [Local compute](docs/LOCAL-COMPUTE.md). |
| opt | `ttrpg-extract train-export --book BOOK --exclude-canon canon/BOOK.yaml` | Writes fine-tuning examples from the stored responses that verified whole, holding the canon out. See [Local compute](docs/LOCAL-COMPUTE.md). |
| 7 | `ttrpg-extract build --book BOOK --findings 20` | Verifies, stitches, gates, and writes the index from the stored responses. Makes no model call. |
| 8 | `ttrpg-extract search --book BOOK "saving throw"` | Looks up entries in the built index. |
| 8a | `ttrpg-extract parts --book BOOK --model MODEL --pages 28-30 --yes-spend`, then the same with `--collect` | Optional. Asks a model to locate rule parts (effect, value, condition, limit, qualification, term) in the running text of those pages, blind to what was read locally. Without `--yes-spend` it prints the exposure and stops. `--blocks ID,ID` sends chosen blocks alone; `--run NAME` keeps a second run of one model apart; `--max-tokens` caps a response. Each located quote is found again in its block or dropped and counted. Stored under `<data>/BOOK/parts/`, apart from the tags. |
| 8b | `ttrpg-extract marks --book BOOK`, then `ttrpg-extract marks --book BOOK --score ANSWERS.json` | Optional. Draws a seeded sample of the term marks the reading holds and writes `<data>/BOOK/marking/index.html` for a person to judge; `--score` reads the answers the page exports. See Judging the marks. |
| 8c | `ttrpg-extract outline --book BOOK --contents-pages 5-7`, then with `--model MODEL --yes-spend`, then `--collect` | Optional. Sizes one request of the book's headings (no text under them) and, when told to, asks a model where the book's parts begin and what kind each is: body, front, contents, names, licence, index, advert. `--collect` re-executes the response and prints the parts by kind with their pages. `parts` then leaves names, licence, index, and contents unread. |
| 8d | `ttrpg-extract audience --book BOOK --model MODEL --pages 26-33`, then with `--yes-spend`, then `--collect` | Optional, a trial. Asks a model whom the rules under each heading are for (`all`, `some`, `judge`; the list is proposed, not ruled) and which printed words name them. A request is a run of whole sections, each a heading with every block down to the next; `--pages` takes the sections whose heading is on those pages, `--blocks` the ids of headings, `--all` the book less what its outline leaves unread. Without `--yes-spend` it prints what the requests hold and their size and stops. `--collect` looks each cited heading up again and finds each name again in its section, and prints headings shown against headings tagged. Whether an audience is right is not checked. Stored under `<data>/BOOK/audience/`; nothing reads it into the index. `ttrpg-extract audience-compare --book BOOK --run A --against B` counts where two collected runs agree on the headings both were shown, and sends nothing. `--list` names the list of audiences a run is made with: `trialled`, or one of three wordings on trial (`holder`, `holder-some`, `holder-all`) for rules a character of any class may come to hold; each list has its own prompt version and keeps its runs apart, so `--collect` takes the same `--list`, and `audience-compare` takes `--list` for the first run and `--against-list` for the second. Both commands also count how often the audience changes between neighbouring sections inside a request and where a request ends, and, at each request's end, in the pair just before it, across it, and just after it: more change across the ends than in the pairs beside them means the audience follows how the sections were packed. |
| 2a | `ttrpg-extract stream --book BOOK --pdf FILE.pdf` | Optional, about 20 seconds for 550 pages. Stores what the PDF itself holds under `<data>/BOOK/stream/`: every run of text with its font, size and colour, every picture as the file holds it, shapes, links, bookmarks and metadata; and `style.json`, the book's style counted from them. Takes about as much room as the PDF. No model. |
| 8e | `ttrpg-extract ocr --book BOOK --pdf FILE.pdf`, then `ttrpg-extract readings --book BOOK` | Optional. Reads every page's image by OCR (about 5 to 7 seconds a page on 8 cores; a stopped run goes on where it stopped) and lists where it and the extraction disagree: tables with no text, characters that could not be read, words in no block, lettering in pictures. Corrects nothing. Needs the `ocr` extra. |
| 8e2 | `ttrpg-extract cells` | Optional, no model and no PDF; `--book BOOK` checks one book. Compares every table's cells with the text its page holds, from the saved extraction and the stored stream (2a), and lists printed rows merged into one, phrases cut between two columns, columns joined in one cell, and words no cell holds; apart from these, rows nothing decides and rows of one entry over several lines. A contents or index list is counted, not checked. Writes `<book>/cells.json`, and `cells.csv` in the data directory for the whole library. A book with no stream is named and not checked. `--splits` also writes `<book>/row-splits.md`: each merged row as extracted and as the printed rows it can be split into, or why it is left whole, to read against the page; `--splits --apply` rules those splits in the profile (`split_rows`), and the source document and the SRD print the rows apart when they are next made. Changes nothing else; exits 3 when a table has a defect |
| 8f | `ttrpg-extract abbreviations` | Optional, about 12 seconds for 100 books; `--book BOOK` reads one again. Lists what each book says its short forms stand for and on which page, in `<book>/abbreviations.json`, and every book's side by side in `abbreviations.json` and `abbreviations.csv` in the data directory: the senses, the books that print a short form and never explain it, and the books that do. |
| 8g | `ttrpg-extract navigation --book BOOK` | Optional, a second or two a book, no model. Matches the book's contents, bookmarks and index to its headings and blocks, from the PDF's own links where it has them, in `<book>/navigation.json`; the contents and index pages are those the book's outline found. The service runs it after the source. |
| 8h | `ttrpg-extract export --book BOOK [--with BOOK2 ...] (--kind srd\|player\|primer \| --settings JSON) [--layout plain\|book\|JSON] [--pdfs JSON] [--name NAME]` | Optional, seconds a book, no model; also on the Build tab, where a preset fills the settings and any change makes a build of its own settings. Writes `<data>/_exports/NAME.md` (and `.pdf` with PyMuPDF) cut from the stored sorting run: the kinds and readers printed, whether what no answer covers is printed, the example-label rule, the book's labels and stored SRD readings, the heading rule, and subjects: words a heading or bookmark over the passage must name, so `{..., "subjects": ["fighter"]}` on the SRD's settings is a fighter's SRD, and redact: the book's stored redactions applied, Markdown only, each rewording with a footnote of its original; a book with none stored is refused (`sorting.Recipe`, D139–D144). The presets are `srd`, `player`, `primer`, `judge` (everything, for every reader), `secrets` (what the players are not told) and `lore` (the setting, no rules); on the Build tab, settings of your own are saved under a name, with their layout, and picked again (D145, D147). `--layout` lays it out plain (default) or in each book's own design, with its pictures and furniture or without, in its own columns or others (`booklayout.Settings`, D146–D147); the design's fonts and furniture come from the book's PDF (`--pdfs`, or the folder `TTRPG_EXTRACT_PDFS` names). `ttrpg-extract preview --book BOOK` with the same settings draws the first pages as pictures beside the book's own, under `<data>/BOOK/srd/preview/`; the Build tab's Preview button runs it. A redacted build is Markdown only and is not laid out or previewed. |
| 8i | `ttrpg-extract snips --book BOOK [--with BOOK2 ...] [--name NAME]` | Optional, seconds a book, no model; also on the Build tab ("Rule snips"). Writes `<data>/_exports/NAME.csv` and `NAME.jsonl`, the same rows, one line a row: each rule passage, part of a rule (value, limit, condition, effect, ...), amount with what it is an amount of, keyword printing and definition the book's tag store holds, each with where it is (book, page and folio, headings, block, span, box) and what the sorting run read it as and for whom, to look a rule up by `grep` or a filter. Waits for the tag store, which the source document step makes. A spreadsheet turns some values (`3-18`, `1/2`, `+1`) into dates or sums: open the CSV as text, or use the JSONL. |
| 8j | `ttrpg-extract wiki --book BOOK [--with BOOK2 ...] [--name NAME] [--empty EMPTY.html]` | Optional, seconds a book, no model; also on the Build tab. Writes `<data>/_exports/NAME.html`, one TiddlyWiki file to open in a browser (the Build tab's "TiddlyWiki" link), and `NAME.tiddlers.json`, the same tiddlers alone to import into another TiddlyWiki (drag the file onto it): a tiddler for each book, each heading and each index term, cross-linked both ways (a section lists what its words name, and each of those lists it back), a heading's name printed over several sections gathered in one tiddler, and a tiddler for each abbreviation the book says (from `abbreviations`, made at import), linked from every section that prints it, and the keywords a book's tag store located, when it has one, and what its pictures show, when it has a collected `depicts` run (8l): a list of pictures by kind and by subject, each linked to and from the section the picture stands in. The HTML file is TiddlyWiki's own empty file with the tiddlers put in; `deploy/install.sh` fetches that file once into `vendor/`, and `--empty` names another. Without one, only the tiddlers file is written. Pictures are linked as `../BOOK/source/assets/...`, so they show when the wiki is opened from the `_exports` folder. |
| 8k | `ttrpg-extract fixes --book BOOK --model MODEL --all`, then with `--yes-spend`, then `--collect` | Optional; the service's "LLM corrections". Asks a model about each page where code found something to repair: OCR that disagrees with the extraction, a paragraph left unfinished, a table or picture a page turn split, a label read as a heading. Each request shows the page's blocks, its OCR lines, its picture (`source/audit/page-NNNN.jpg`, sent by reference and checked by its digest; a Claude Code connection refuses pictures) and the book's abbreviations and index terms. Proposals (join, fuse, a reading, heading or body) are checked against the request and the OCR and stored under `<data>/BOOK/fixes/`; nothing is applied to the profile or the document (D150). Without `--yes-spend` it prints what it would send and stops. |
| 8l | `ttrpg-extract depicts --book BOOK --model MODEL --all`, then with `--yes-spend`, then `--collect` | Optional; the service's "LLM pictures". Asks a model what each picture of the flow shows: one to three kinds (creature, character, map, diagram, ornament, scene, object, text, other) and up to eight short subjects. Each request is the picture's crop from `source/assets/pictures` (sent by reference and checked by its digest), its caption and the text around it (its heading and a few blocks either side), so a character or creature the book names is tagged by name; a picture is asked only when `source` cut its crop with this extraction and profile and the page's OCR finds no purchaser's line in it. Answers are checked for their form and stored under `<data>/BOOK/depicts/` (D153). Without `--yes-spend` it prints what it would send and stops. |
| 8m | `ttrpg-extract walls --book BOOK --picture N --pdf FILE.pdf --tracer MODULE_DIR [--feet 10] [--box x0,top,x1,bottom] [--pick MODE[@THRESHOLD] \| --retrace \| --replace]` | Optional, no model; needs Node and a checkout of foundryvtt-acks-extras, whose wall tracer it runs (`TTRPG_EXTRACT_WALL_TRACER` names it when `--tracer` is not given). Makes a map printed on a square grid into walls (D160), in two steps. The first run finds the grid, tries each of the tracer's modes, and writes `N.recipe.json` and one overlay a mode (`N.stroke.png`) to `<data>/BOOK/walls/`, then exits 3 for you to look. `--pick stroke` writes the walls of that one: `N.walls.json`, `N.uvtt` (Universal VTT, with the picture) and `N.png`. `--retrace` traces again by the recipe, with any corrections written into it. `walls-check --module MODULE_DIR --pdfs JSON` scores the same steps against the maps already walled by hand in that module. |
| 9 | `ttrpg-extract audit --book BOOK --pdf FILE.pdf` | Writes `<data>/BOOK/audit/index.html`: every page with each block drawn and coloured by what the build did with it, and anything on the page that no block covers. |

Run with `python -X utf8 -m ttrpg_extract.cli` on a Windows console that is not UTF-8.

Extraction runs Docling in a child process and retries it, because Docling's native parser can crash outright. Expect roughly four to five seconds a page on a CPU.

`requests` shows the model two things beyond the page, both on unless turned off: the openings the layout itself shows (a heading with text under it, a paragraph that opens with a short label and a colon), marked as candidates to resolve (`--no-cues` leaves them out), and the passage in progress before the page with the start of what follows it (`--window fixed` sends a fixed two blocks instead). They are measured together; either alone did worse than neither on some books. The request file records both, and the batch file records which requests it answers: `tag --collect`, `build`, and `audit` refuse responses made from other requests, so tag again with `tag --force` after changing them.

## Reading the audit

Open `index.html` in a browser. Each page shows the page image with one rectangle per block. The colour is the block's state: part of an entry (by kind), attached to one, cited only by an instance, a heading, on a page that was not tagged, or **unclaimed**. With `--pdf`, words and images that the PDF holds and no block covers are drawn as **text gaps** and **image gaps**; without it the page says gaps were not checked. The table under the image gives each block's characters, words, estimated lines, table shape, picture resolution, unreadable characters, and tags. Three layers sit over the blocks, each with a checkbox: **titles** (a heading, a table's header cells, or the printed term or run-in label of a block, in yellow; in red when the layout shows an opening and no entry holds it), **bold keywords** (words the PDF sets in bold inside text that is not, in green), **rule parts** (read from notation with no model, using the units, cases, and names the extraction's own text registers: an effect in pink with its value boxed, a term in teal, a when / if / unless / until condition in violet, a cannot / only / do not / up to limit in orange, an aside in a dashed box, a page reference in a dashed blue box; hover an effect, a value, a term, or a reference for its parse, such as the sign and amount of a modifier and the case it applies to, or the keyword a term was matched to), **table grids** (rows and columns from the saved Docling document; a bulleted list of `Label: value` lines is drawn with one line where its values begin), and **tags** (hover a block for the entry, term, place in the entry, uses, and cue; a short label is printed above it, and each use is underlined). The report also lists the keywords registered from the cases the effects name (what the book attaches its values to), most named first. Terms, uses, rule parts, and bold keywords are located in the PDF text layer, so they need `--pdf`; grids need `<data>/<book>/docling.json`. A page says which of these it could not draw. When a `parts` run has been collected, the layer **model parts** draws what the model located as dashed outlines; hover an outline's edge for the run that located it and how it meets the local reading (same role, other role, or model only). The terms a model located join the vocabulary, so the local reader marks their other printings in teal on every page. `audit --no-model-parts` draws the local reading alone. Running heads, feet, and the buyer's stamp are painted out of the image and listed once at the head of the index. The package holds page images, so it is written under the data directory and never in the repository.

## Judging the marks

How many of the term marks are right is something no count says, and no model is asked. `marks` draws a sample for a person.

- The marks are the term parts the local reader finds in running text, with the terms of every collected `parts` run in the vocabulary. They are drawn from three frames, each reported on its own: **added** (marks the reading without the model's terms does not hold), **registered** (a keyword the book registered by counting), **printed** (read from capitals, a label, or an abbreviation). `--added`, `--registered`, and `--printed` set how many are drawn (60, 40, 20); `--seed` sets the draw. Use the same sizes for every book.
- Said for each rule-parts run that is read: how many blocks on the pages it read are running text now and were not in its requests, which is what a ruling written after the run leaves behind.
- Left out and counted: blocks no run read, pages named with `--skip-pages`, and blocks that hold a line the book prints on half its pages (a purchaser's stamp the extraction joined to prose; the `repeats` gate lists them). Nothing is left out for holding an at-sign or a long number: a rule can print either, and a book may carry no stamp. The `repeats` line under the draw says when the book repeats no line, so nothing could be checked.
- Open `<data>/<book>/marking/index.html`. Each card shows the printings of one keyword with the marked words highlighted in their text. Answer `1` game term, `2` wrong extent, `3` not a term, `4` unsure; a key answers the whole card and moves on, a button answers one printing. The page does not show which frame a mark is from. Answers are kept in the browser; **Export answers** saves a file of item numbers and answers, with no book text.
- `marks --score FILE` reports each frame: the answers, the share marked at the right extent, the share touching a term, and Wilson's 95% interval over the answered marks. The added frame is given again by how many blocks the model located the keyword in. Answers of another book, extraction, or draw are refused.
- The sample is drawn once. `marks` again rewrites the page from the stored sample; `--force` draws another and strands the answers given to the first.
- The page holds book text, so it is written under the data directory. It measures the marks that exist: a term nobody marked is never drawn.
- A check puts some of one reader's marks before a second reader. `marks --check-of ANSWERS.json` draws it from the first reader's answers and writes `<data>/BOOK/marking/check/index.html`: every mark the first reader left unsure, and a few keywords of each answer from each frame, one mark on a card. `--check-told 6-12,34` names items whose answer the second reader was told; their keywords are never drawn. `marks --agree CHECK-ANSWERS.json` prints the first reader's answer against the second's, in counts, and the share on which they gave the same answer. The check page also holds its cards in the file, numbered, so a viewer that runs no script still shows them; `marks --agree-digits 1312...` reads the answers as one digit per card in the order shown (1 term, 2 wrong extent, 3 not a term, 4 unsure, 0 none).
- A check is not a sample of the draw: its marks are chosen by the first reader's answers. `--score` refuses answers given on a check page, and `--agree` prints no frame share. A check never draws or rewrites the sample; `--force` with `--check-of` draws the check again.

## The outline

A book holds more than its game: credits, a contents page, backers, a licence, an index. The extraction reads all of it as running text. `outline` asks a model about the book's shape before any page is read.

- With no `--model` it sends nothing. It prints how many headings the flow holds, the pages on which Docling labels a table as an index (candidates for the contents page, and often wrong), and the size of the request in characters.
- `--contents-pages` names the book's own contents page; its text goes beside the headings as context the model cannot cite. `--skip-pages` keeps a page's headings out of the request.
- The request holds every heading with its page and id and none of the text under it. The model answers with the headings where a part begins, a kind for each, and the heading's words.
- `--collect` keeps a start only when the id is a heading of the request and the words are that heading's; the rest is dropped and counted. The parts are cut from the reading order, so every block is in one. Blocks before the first start are `unassigned` and are read like body, and so are the blocks after a heading whose claim was dropped, up to the next start.
- Parts of kind names, licence, index, and contents are left unread; front and body are read. `parts` goes by the book's collected outline: it drops the blocks of those parts, and of any page kept from the outline with `--skip-pages`, and prints what it dropped by reason and page. A whole-book `parts --all` is refused when the book has no collected outline of the current prompt version. `parts --read-all` reads everything; `--outline-run` names the outline when a book holds more than one. The tag request and the vocabulary do not use the outline yet.

## The source document

`source --book BOOK` writes the book's flow as one Markdown file, `<data>/BOOK/source/BOOK.md`, with a manifest beside it (`BOOK.manifest.json`) and the tables and pictures as files in `assets/`. It asks no model. `--pdf FILE`, or `--pdf-dir DIR` holding the file under the name Docling recorded (one copy, or copies of the same bytes), crops each picture from the book's PDF; without one, the crops an earlier run stored are linked, each found again by its digest.

- Each entry has a line of metadata before it, an HTML comment a Markdown viewer does not show, holding one JSON object: its id, kind, folio, the heading it stands under, the blocks it holds after its first (`holds`), a picture's `lettering`, the counts of its `repairs`, `marks` for unreadable runs nothing names (printed as `[?]`), `unfinished` for a paragraph that ends with no sentence end and goes on in nothing the join rule finds, a table's or picture's `asset`, the tag store's `tags`, and `blocks`: a record of every block it holds. The report counts the unfinished paragraphs; they do not make the command exit 3.
- A block's record is its page and the box of each span, the profile's rulings that name it in full (`fixes`: an override with its action and reason, `furniture_ids`, `apart_ids`, `join_ids`, `fuse_ids`, `fuse_wide_ids` and `unfused_ids` with the block before, `unread_pages` with the page and kind), how it was `joined` onto the block before it (that block; by the rule, `join_ids`, `fuse_ids`, or `fuse_wide_ids`; across a page, a column, or a line; and the printed blocks the join passed over), and the `values` the profile's characters changed in its own text (`glyph_names`, `glyph_signs`, `leader_run`, `marks`, and the code points read).
- A paragraph the extraction broke at a column, a page, or a table is one entry under its first block's id. The text is the repaired text: leader dots the profile rules are gone, a symbol is printed by its name, a word broken at a line's end is whole.
- A table is a link to `assets/tables/<n>.csv`, its cells as the entry prints them; its `asset` names the file, its rows, and a digest. A picture is a link to `assets/pictures/<n>.png`, the page rendered at 150 dpi and cut to Docling's box, with its digest, pixel size, and the purchaser's lines painted out of it; with no image it is a placeholder, and its `asset` says why. The lettering inside a picture is named and not printed. `assets/pictures.json` records each crop with the extraction it was made from.
- A table or picture the page split, once the profile rules it (the `splits` gate), is one entry and one file under its first part's id: a table's rows in order, a header row the part after the turn prints again left out and said (printed in other words, the profile's `fuse_header_rows` counts its rows, and they are kept on the part's record); a table too wide for the page (`fuse_wide_ids`) set row by row, the labels it repeats once; a picture's halves side by side. Each part names its rows, its columns, or its place in the image.
- Running heads, folios, purchaser's stamps, and blocks ruled `skip` are listed in the manifest with page and box and no words, each with its rulings in full. So are the parts a collected outline leaves unread (names, licence, index, contents); with no outline collected, only the pages the profile rules unread are left out, and the report says so. `--outline-run` names the outline when a book holds more than one. The manifest's `rulings` holds every ruling in full, with where its block landed and whether a ruled join or fuse was made.
- The file is read back entry by entry, by its whole metadata line and its words, and each linked file by its digest and cells; each block an entry names is found again in its words by the block's own text (a fused table's block in its own part); every block of the extraction must be in the file or the manifest once; every profile ruling that names a block must be found whole on the record or manifest row that holds it; every join and fuse must be named on the block it joined, by what made it; a file in `assets/` that no entry links (and no crop record holds) is a finding; the entries must stand in reading order; and the file, its words with the Markdown escaping taken out, and the table files are searched for the book's purchaser's lines. A finding exits 3. The checks compare the file with the extraction, not with the page.

- Every run also writes the highlighted pages, `<data>/BOOK/source/audit/index.html`: each page of the book with every block drawn and coloured by what the document did with it (heading, text, list item, caption, table, picture, or only listed beside the file), its entry, its stored tags, and the rulings on it. Words and images in the PDF that no block covers are drawn as gaps, as in [Reading the audit](#reading-the-audit). With no PDF the blocks are drawn on blank pages and the report says so. Furniture is painted over in the page images. Expect about half a second and 0.26 MB a page.
- `TTRPG_EXTRACT_PDFS` names a folder of PDFs to use when neither `--pdf` nor `--pdf-dir` is given. With it set, every `source` run crops the pictures again.

## The tag store

`tags --book BOOK` reads every classification stored for the book into `<data>/BOOK/tagstore/`: the entry tagger's runs (a definition's kind, a block's role), the outline's runs (where a part begins), SRD readings (a class on a block or a sentence), and audience runs (whom a section is for). It asks no model. `source` does the same each time it writes, so the source document never carries a store older than the runs.

- Each tag is stored with its run and the check it passed: `run` (one model run, the places it cited found again) or `reader` (one reader). What each run was shown is stored beside it.
- On the source document's metadata line, `tags` holds items `family:value[@sentences][^block]~check[~kofn]`, a list. `k of n` is how many of the runs or readers shown the place gave that value. `runs2` means every run of one list of audiences shown the section agreed and two were packed differently; `readers2` means every reading asked about the block named that class; a reading counts for `novel` only if it names `novel` (the brief asks it only of whole entries), and for another class not if it names `novel` or exactly one other class (the session's rule, untested). An item names its block when the entry holds more than one.
- A run made from another extraction is refused and counted, as are runs whose responses were not collected, readings their source marks withdrawn, and audience runs made with a list no longer in the code. A value that neither `vocabulary.json` nor the book's own `<data>/BOOK/vocabulary.json` holds, or that is not a plain token (letters, figures, `.`, `_`, `-`), is dropped and counted.
- The report counts the section tags whose section changed since the run, and the outline starts that cut nothing in today's flow.
- Rule parts and ties are stored on spans of a block, `[start:end]` in `textnorm.clean` of the extraction block's text: the local reader's parts (`rule`, no model), with the check `code` (notation alone), `count` (the keywords and units the book registers by count), or `located` (only once the terms a rule-part run located are registered); a rule-part run's located parts (`rule-model`); and a tie run's amounts, each with what it is an amount of and what it holds under (`tie-model`, the ends written `[start:end>start:end]` after their amount's span). For a term the three checks are the frames the marking pages measured (printed, registered, added). These are kept in the store and not printed on the source document's metadata line.
- What the book registers is written beside the store, `<data>/BOOK/tagstore/registry.json`: units, cases, names, kinds of name, the terms the rule-part runs located, and every keyword the local reader matches wherever it is printed, with what registered it and its count. The report prints counts only.
- `tags` and `source` exit 3 when a stored tag is not stood for whole by items; `source` also exits 3 when an entry carries an item the store does not hold on its blocks.

## The SRD

`srd --book BOOK` lays the book's text out fresh as a PDF, `<data>/BOOK/srd/BOOK-srd-all.pdf`, with a report beside it. This is the first step toward a system reference document: everything is kept. It needs PyMuPDF (the `integration` extra).

- Every block of the flow is printed or is left out with a reason, and the two add up. Left out: a block with no text, a block that holds a purchaser's line, and a block that holds another line the book prints on half its pages when no override has ruled on it.
- A table too wide for the page goes on a page turned on its side, or on one made as wide as it needs, so the PDF can hold pages of more than one size.
- `--columns 2` (or 3) sets an upright page in columns and writes a file of its own, `BOOK-srd-all-2col.pdf`. A table too wide for a column and not for the page is laid across the page, and the columns begin again under it.
- The words are the extraction's. Where it holds characters that are not text, the page prints `[?]`.
- `--leave-unread` also leaves out the parts a collected outline names as names, licence, index, or contents, and the pages that were kept from that outline with `--skip-pages`, counts them by reason, and writes `BOOK-srd-less-unread.pdf` beside the whole one.
- After writing, two checks read the result: every node placed once, inside the page frame and inside the column it was asked into, and over no other, as the layout engine reports it; and every node's words found again in the text of the file, on the pages it was put on, with no word of the file standing outside every rectangle the layout drew in. A finding in either makes the command exit 3.
- Not done yet, and printed with every run: no rule is told from an example, a note, or lore; headings are not ranked; a table's cells are as right as the extraction's grid.
- The file is the book's text. It stays under the data directory.

### Leaving out what is not mechanics

`srd --book BOOK --mechanics` writes `BOOK-srd-mechanics.pdf` (with `--leave-unread`, `BOOK-srd-mechanics-less-unread.pdf`). `srd` alone still writes the everything-kept file, which is the rules extract.

- Left out with no one reading: a block that opens with an example label, a table whose header row says it lists templates, and a heading with nothing left printed under it. A heading as tall as the book's display size stays while a section under a shorter labelled heading below it is printed.
- Left out by a stored reading. `srd-ask --book BOOK --name first --pages 9-60` writes what a reader is shown under `<data>/BOOK/srd/asks/`: every block of those pages as the SRD would print it, with its sentences numbered. The reader answers one JSON object a line, `{"id": block id, "class": "example" | "lore" | "note" | "content" | "novel", "sentences": [numbers]}`, the numbers left off for a whole block. `srd-take --book BOOK --name first --answers FILE --source WHO` reads the answers against the ask and stores what stands.
- An answer that names a block the ask did not show, a class not offered, or a sentence the block does not have is dropped and counted, never repaired. A reader cannot write or change a word: an answer takes a whole block or a whole sentence out.
- A reader is a person, a reader agent, or a model pass. A model pass over a whole book is spend and waits for the owner's go-ahead.
- `srd-ask --after-labels 4` shows each labelled example and the four blocks after it, to say where the example ends. `srd-ask --labels-inside` shows each block with an example label after its start. `srd-ask --around-templates 3` shows each left-out table of templates with the three blocks on each side of it, and each block that names templates, to say which heading, notes line, or rest of a table belongs to it.
- `srd-ask --bare-headings 3` shows each heading the mechanics SRD prints with nothing printed before the next heading and a left-out block between, with the three blocks on each side of it, each marked with why it is gone. `srd --mechanics` counts these headings on its `bare` line. A title that stays by the rule above is not one of them. Its `untitled` line counts the headings left out where the next printed block is a heading on the same side of the book's display size: the layout does not say which of the two stands over the other.
- What a reader is told is in [SRD reader brief](docs/SRD-READER-BRIEF.md): the classes, what stays, and the answer format.
- The class `novel` is for an entry that is the game's own invention (D83). It is answered for every block of the entry, on an ask made of entries, and a reading of pages does not use it.
- A table of levels is printed without the column that names each level, with no one reading: the table's first or second row has one cell that reads as the title beside cells for the level and the experience. The `columns` line of `srd --mechanics` counts the tables.
- The `gone` line searches the written file for every left-out text. A text found there only as often as printed blocks hold the same words is counted apart and does not stop the run: a cut entry and a kept one may share a line or a table's head.
- `srd-take` prints the place of the last block with an answer, and warns when an ask of 60 blocks or more has no answer after three quarters of the way: a reader that stopped reading and pages with nothing to leave out both give that.
- `srd-take --second` stores a second reader's answers apart, prints how the two compare sentence by sentence, and never uses them for the cut.
- The cut is what any stored reading names. A later reading cannot withdraw an earlier answer.
- A first sentence that opens with its entry's name before a colon is printed even when a reading names it, as long as more of the entry is printed; one read as content is cut all the same. The `readings` line of `srd --mechanics` counts them.
- After writing, the file is searched for every left-out text of 60 letters or more and for example labels. Either one found makes the command exit 3.
- `srd --markdown` writes the same composition as `BOOK-srd-mechanics.md` and needs no PDF library. The file is read back block by block, and a node that is not the block at its place makes the command exit 3, as do the searches above.
- `srd --markdown --redact` applies the book's stored redactions and writes `BOOK-srd-mechanics-redacted.md` beside the other file: rows and columns of tables are left out, and a line that names the game's setting is printed in other words, with a footnote that gives the original with `REDACTED` over each listed name. The command exits 3 while a listed name is still printed, a footnote holds one, or a redaction no longer finds the text it was made from. The PDF has no footnotes, so `--redact` without `--markdown` is refused.
- `srd-redact --book BOOK --name setting --answers answers.jsonl --names names.txt --source "the operator" --mechanics --leave-unread` reads a redaction against the composition `srd` prints with the same options and stores what stands under `<data>/BOOK/srd/redactions/`. An answer is one JSON object a line: `{"id", "original", "reworded"}` for a sentence or a heading, `{"id", "row", "column", "reworded"}` for a cell, `{"id", "row"}` or `{"id", "column"}` to leave one out. In the names file a trailing `*` takes any ending and a leading `=` keeps the name's own case. A rewording that still holds a listed name, adds a figure, or rewords a line that names nothing is dropped and counted. A whole block or a whole sentence is still left out by a reading, not here.
- Before writing, PDF or Markdown, a paragraph the extraction broke at a column, a page, or a table is printed as one, a word broken at a line's end is made whole where the book prints it whole elsewhere, and a rank's ending is joined to its figure. The `mended` and `not mended` lines count what was and was not done. Where the join rule is wrong on a page, the book's profile rules: `apart_ids` keeps a block apart from the one before, `join_ids` joins a pair the rule does not find.
- A symbol the extraction cannot read is printed by name where the book's profile names it: `glyph_names` maps a code point to the legend's word, and the SRD prints it in square brackets. Where the book prints a symbol in more than one ink and means something by the ink, `srd-inks --book BOOK --pdf FILE.pdf` reads each symbol's ink from the PDF and stores it with the book, `ink_names` in the profile gives each ink its word, and the SRD prints the ink's word before the name. The `symbols` line of `srd` counts the symbols named, those with no word for an ink, and the marks left.
- A profile may also say that a character is a typographic sign (`glyph_signs`, printed as the sign), that a letter stands where the page prints a ligature (`glyph_letters`, such as `"U+01A9": "tt"`, written out wherever text is printed; the stored text and the tags' offsets into it stay as they are), that a run of unreadable characters of some length is a row of leader dots (`leader_run`, left out and counted), and that a page is of a kind an outline leaves unread where the outline did not find it (`unread_pages`).
- `--pages 9-60` lays out only those pages of the book, in a file of another name.
- Not done, and printed with every run: lore inside a sentence that also states a rule is printed, since a sentence is cut whole or not at all; a block no reader was shown is printed unless a label or a header row catches it.

### Terse lines (the ultra-lite)

`compact --book BOOK --model MODEL --pages 9-60` (or `--all`), then with `--yes-spend`, then `--collect`, asks a model to write each headed section's sentences again as terse lines, each line citing the sentences it says, and each sentence left out given why. `reread --book BOOK --model MODEL --pages 9-60` asks a second reader what the stored lines lose, change or add (D148).

- Each section's answer is checked against the request before it is used: every sentence in a line or left out, figures and "not" kept, nothing longer than what it says, a repeat named with the earlier section that says it. A section that fails, one the second reader did not list, and one it found a loss in print the book's words.
- `export --kind ultra` (the Build tab's Ultra-lite) prints the rules for anyone in those lines; the setting `compact` puts them in any build. A line is printed only when every sentence it cites is printed by the build.
- The summary of either command is counts only; the lines are book-derived text and stay under the data directory.

## Converting a book to another game

`convert --book BOOK --from shadowdark --to acks --catalog-pages 242-272 --drop --pdf BOOK.pdf` sets another game's version of each mechanic in place of the book's own and lays the book out as printed, page for page (D156). It writes under `<data>/BOOK/convert/`: `plan.json`, `BOOK-acks.pdf` and a report beside it.

- The other game's versions are looked up in the book's own pages (`--catalog-pages`, an appendix). Each stat block, trap, treasure and rulebook reference located in the text is given its equivalent by entry, by name or by room; a reference to the source game's rulebook is cut. What no resolver settles is a case, printed with its page and block, for the owner to rule on; `rulings.json` in the same folder holds the answers, item id -> catalog block ids, and wins over every resolver.
- `--drop` leaves the catalog's pages out of the written book; the folios run on and every page before them keeps its number.
- As printed, every piece of the book stands where the book prints it: its page, column, baselines, line breaks, size and colour, the edge of each line's first letter, the book's panels and pictures. A replacement begins where the block it replaces stood and goes on by the frame's rules; where it runs over a picture, the picture is drawn smaller, its foot and middle kept, and the type keeps its size.
- The layout is compared with the book's pages line by line and laid out again with what is still off, until a round is no better (`asprinted.fit`). The report gives each round's score and names what keeps a page from exact: `converted`, `spill`, `table`, `words` (the extraction's text) or `place`.
- A stat line set in keeps each field's label and value, and each short bracketed group, on one line (`keep` in `games.toml`).
- `--inline stats` (the default, the short build) sets only the other game's stat lines, each cut to the fields a monster's block prints; the rest of each entry stays in the catalog, whose pages are kept wherever anything is left on them and set again from their top. `--inline matching` sets each block that stands for a stat the book printed (`concepts` in `games.toml`); `--inline all` sets whole entries. With `--drop`, only the catalog pages nothing is left on are left out.
- `--ocr` reads the written pages back with OCR (the `ocr` extra) and checks what a reader sees: every piece the book keeps and every piece set in is read on its page, and no piece taken out is. A piece set in that is not read, or one taken out that is, makes the command exit 3, as does a placement gate.
- `--pages 120-160` lays out only those pages, in a file of another name. `--rounds` bounds the fit.
- The written file is the book's text. It stays under the data directory.

## Before sending pages to a model

- Read the `profile` output. The body line should match the book's leading, and the furniture examples should be the running heads, folios, any purchaser watermark, and any ornament that repeats in the margin. `margin_pictures_left` counts margin pictures that did not repeat on three pages; on a short page range, look at those pages.
- A watermark that carries a name is furniture once it repeats on three pages. On a short page-range pilot it may not, so check that the stored requests (`<data>/<book>/tags/<prompt version>/requests.jsonl`) do not contain it before running `tag`. A running line that Docling joined to another block as a second span takes that whole block out of the flow; the residue gate's note counts such blocks.
- `requests` prints the size of what would be sent. `tag` sends nothing without `--yes-spend`.

## API key

`tag` uses the first credential it finds:

1. `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, or `ANTHROPIC_PROFILE` in the environment, handled by the SDK.
2. A key file: `~/.ttrpg-extract/anthropic-api-key.txt`, or the path in `TTRPG_EXTRACT_KEY_FILE`. The key is the first line that is not blank and does not start with `#`.

A key file inside this repository is refused without being read. The key is passed to the SDK client and is never printed or stored.

The service's web page can hold more than one account, and servers of your own; `--connection ID` on `outline`, `tag`, `parts`, `ties` and `sort` asks there instead. See [Connections](docs/LOCAL-COMPUTE.md#connections-other-accounts-apis-and-servers-of-your-own).

## Re-extracting a book

`extract --replace` reads the book again. Block ids then name other text, so everything stored for the old extraction is refused rather than reused: learn the profile again (`profile --relearn`, which drops the rulings that name old blocks and keeps the rest), build the requests again, tag again, and start the ledger again with `build --accept-ledger`. A page-range pilot is its own extraction and belongs under its own alias.

## Reading a build

The numbers below are illustrative, not from a real book.

```text
pages     8 requested, 0 failed
claims    kept 141 of 150
  dropped     6  quote_not_found
  dropped     3  unknown_block_id
entries   38 mechanic, 5 table
gate stop       fail checked 31 of 43, 2 finding(s)
gate residue    fail checked 212 of 212, 17 finding(s)
```

- **claims kept** is what survived re-execution. A dropped claim was not repaired; a high drop rate is a prompt defect.
- **checked N of M** is what a gate could answer. The difference is not a pass: a table cannot be asked whether it ends mid-sentence.
- **residue** is body text that no entry, attachment, or instance claims, on the pages that were tagged. When only some pages were tagged, `checked` is below the total and the build adds to the ledger without removing anything from it.
- **glyphs** lists every block whose text holds a character that is not text (a leader dot, bullet, or icon the PDF gives no meaning for). Entry text never carries them; the finding says how many were removed and which code points. It cannot see a glyph decoded to the wrong ordinary letter.
- **repeats** lists every block in the flow that holds a line the book prints on half its pages at one height: a purchaser's watermark, or a running head, that is not furniture. The finding shows a page count and never the words. `requests`, `tag`, and `parts` refuse to write or send while a block they would send is listed; rule on it with a profile override. When no line repeats the gate says it checked nothing, which is not a pass.
- **labels** lists every line that is read as a body-size heading and stands in a list of labelled fields: a label, a label with its value, or a line beside one. Such a line ends the passage above it and is outside the residue count. The finding shows the line's shape and never its words. It needs no tagging.
- **list_lines** lists every line read as a heading that holds a comma and follows, on its page or the next, a body block that ends with a comma: the next line of a list of names, proficiencies, or scores, which the join rule would pass over to carry the paragraph to the one after it. The finding shows the line's shape and never its words. The fix is a `body` override for the line, written after it is read on the page. It cannot see such a line that holds no comma. It needs no tagging.
- **splits** lists every table or picture that may be one the page split: a table that ends a page's flow and a table that opens the next page's (or follows a heading or caption there that says it goes on), and on a spread a picture reaching the inner edge of the left page with one reaching the inner edge of the right. It holds until a person reads the pages and rules the pair in the profile: `fuse_ids` makes it one entry and one file in the source document, `fuse_wide_ids` does so for a table too wide for the page (the same rows under new columns, set beside the part before's row by row), and `unfused_ids` keeps the part after the turn its own. It does not see a table split across columns on one page, nor a spread whose halves stop short of the inner edge.
- **names** lists every table of up to three rows that opens with a few words and holds a labelled field in another cell: a name the extraction drew into the table of its own fields, so nothing opens at it and a container above holds its text. The finding shows the table's shape and never its words. It cannot tell a name from the start of a line of fields that was cut into cells. It lists and changes nothing, and needs no tagging. A table ruled to open with a name (below) is no longer listed and is counted in the gate's note.
- **folios** fails when the page numbers the margins print say another offset than the profile's `folio_offset`, which makes every citation wrong by the same amount. A book that prints no numbers is not checkable, and the note says so.
- **openings** reports what the build did at each opening the layout shows: an entry opens there, an entry opened elsewhere holds it, it is attached, or nothing holds it. It names the pages with a cue nothing holds, with a run-in label inside another entry, and with body text for which the model returned no definition. A cue is a place to look, so this gate never fails; those pages are the ones to read in the audit or to send to a stronger model.
- **held** is every block under the nearest heading above it, made from the layout with no model: how many blocks stand under a heading, in how many containers, and of those on pages a request asked about how many an entry claims. Held is never added to claimed, and no gate reads it. A container opened by a body-size line names the container of the display heading above it; display headings are not ranked among themselves. A table ruled to open with a name opens a container too, called by its first cell, and holds itself as the first block. `containers.jsonl` in the index holds each container with its heading, its blocks and their text, the entries inside it, and its blocks that something claims.
- Exit code 3 means a gate found a defect the ledger does not know, and nothing was written.

## The ledger

The first build of a book records its findings as the known set. After that, a finding that is not known fails the build. To move on, fix the defect, add a waiver with a reason to `<data>/<book>/ledger.json`, or accept the growth with `--accept-ledger`. Known findings that stop occurring are removed automatically.

## Per-page overrides

When a page defeats detection, the fix is an override in `<data>/<book>/profile.json`, not a retuned constant:

```json
{"block_id": "#/texts/412", "action": "skip", "reason": "margin tab"}
```

Actions are `heading`, `body`, `furniture`, `skip`, and `name_table`. `profile --relearn` keeps every ruling written for the same extraction, and a folio offset that is not 0.

`profile --book BOOK --fields-as-body 196-263` writes a `body` override for each line the `labels` gate lists on those pages, and learns nothing again. Read a page before naming it: a line that heads its own text gets a `heading` override by hand instead. A ruled line becomes a block the index must claim. The stored requests and answers still show it as a heading; `build` reads them as they are. Building the requests again would replace the file the stored answers belong to, so that is a new tagger run and not a step of this.

`profile --book BOOK --names-open 197-208,210` writes a `name_table` override for each table the `names` gate lists on those pages, and learns nothing again. The table stays a table: no block moves between entries and no stored request or answer changes. `build` opens a heading container at it. A table that no entry claims, the ruled table itself or one under it on its page, is then called by the ruled table's first cell and not by a heading further up, and the **start** gate takes the ruled table as the place that name is printed. Read a page before naming it; the gate also lists tables that hold no name, and those are left listed and accepted in the ledger. The override is refused on a block that is not a table.

`profile --book BOOK --names-cut tables/178=2` rules one table, named by its id, to open with a name that is the first two words of its first cell. It is for a name the extraction drew into one cell with a level or a field, which the `names` gate cannot list. The words are the cell's own; only the count is authored. In `profile.json` it is a `name_table` override with `"name_words": 2`.

`codes` in `profile.json` names a code the book's file printed unexpanded and the label it stands for, `{"\\AT": "ATK"}`. A layout prints the label in the font the book sets that label in elsewhere (bold, as a stat's label); the stored text is unchanged. A run of nothing but ASCII signs in a font that prints no letter anywhere in the book (a fallback's stray backslash) is cut from every layout as printed, and counted.

## The canon

`canon/acks.toml` names pages that are known to be hard, by alias and printed folio. Tag them on every prompt or mechanism change, plus a seeded random draw; when the draw turns up a new class of error, add its page to the canon.

## Tests

```bash
.venv/Scripts/python -X utf8 -m pytest
```

Tests use synthetic pages only. The one test that runs real Docling builds its own two-page PDF and skips when Docling is absent.

## Licence

The source is published to be read; all rights are reserved, and no open-source licence is granted for now. See [LICENSE](LICENSE). What this program installs has licences of its own: PyMuPDF, which only the PDF output needs, is AGPL-3.0 or commercial; TiddlyWiki, whose empty file the installer fetches for the wiki build, is BSD 3-clause, and each wiki file built carries its notice.
