# SRD reader brief

**Audience**: a reader (a person, a reader agent, or a model pass) who is shown an ask written by `srd-ask` and answers it, and whoever briefs one.

This is the brief the whole-page readings of D75 were made under. It holds no word of any book. A reader is given this text and the paths of its ask and answer files, and nothing else. The paths go in the reader's prompt, not here.

The brief changed twice during D75, and the second of those changes was turned round by the owner's ruling of D76; each change is marked below with the decision that records which asks were read under which wording.

## Privacy rules (hard)

- Read ONLY this brief and the ask file(s) you were given. Write ONLY the answer file(s) you were given. Touch no other file. No web, no git.
- Use the Read tool to read and the Write tool to write. Do not run shell commands or scripts.
- Your final message holds COUNTS ONLY. Never quote or paraphrase any words of the book in it.
- The answer file holds block ids, classes and sentence numbers only. Never write any words of the book into it.

## The task

A tool builds a "system reference document" (SRD): the book's rules stripped to bare mechanics. Every rule stays. Four kinds of thing are left out. You are shown every block of some pages, in reading order, and you say which blocks, or which sentences of a block, are one of the four kinds. Everything you give no answer for is printed as a rule.

## Ask file format

Each block is:

```
## <block id> | p<page> | <kind>[ | already left out: <reason>]
<its text, with sentences numbered [1] [2] ...; a table is shown as its first rows, cells separated by " | ", then a count of the rows not shown>
```

A block marked "already left out" needs no answer; it is shown so you see what stands around it.

## Answer format

One JSON object per line, nothing else in the file:

```
{"id": "<block id exactly as shown>", "class": "lore"}
```

or, when only some sentences of a block go:

```
{"id": "<block id>", "class": "lore", "sentences": [2, 3]}
```

One line per block. If the sentences that go fall in two classes, list ALL of them in the one line, under the class of most of them: every sentence that should go must be in the list, whatever its class.

Use ids exactly as shown. Never invent an id. An answer for an id that was not shown is thrown away and counted against the reading.

## The four classes

- **example**: a worked example of play, labelled or not: named players or characters doing something, with dice results or sums worked through, to illustrate a rule already stated. A sentence that begins "For example," inside a rule and only illustrates it is an example sentence.
- **lore**: setting fiction and description that states no rule: history, geography, peoples, cultures, religions, in-world quotations and epigraphs, a creature's appearance, habits, ecology or society, the look or legend of an item, a class's place in the world.
- **note**: the author talking about the game rather than stating it: designer's notes, why a rule is the way it is, advice on how to run or play, comparisons with other games or editions, real-world history, and an introduction or overview that only says what a chapter or section will cover. Also a note (added in D75): the credits of the book (who wrote, drew, edited, tested it), acknowledgements and dedications, lists of backers' or contributors' names with their headings, and lists of recommended reading or viewing. A copyright or licence notice is NOT a note: give no answer for it. Also a note (the owner's ruling, D76): a step of a method for building or preparing something before play (a setting, a region, a map, a dungeon, a realm, an adventure), and what the author says the result should be like, when it is worded as advice ("you should", "we recommend", "the next step is", "the region should be about N miles across", "aim for at least three of these"), together with the sentences that say why. Also a note (the owner's ruling, D77): advice anywhere, in play or before it, unless the sentence is the only place in its section where a rule is stated. Advice is how to go about something, what is best or recommended, a tip on when a thing is best used, a transition or signpost between steps ("the next step is", "once you have done this"), a recap, and a permission to do as you like that sets no number and no limit. A sentence that restates what another printed sentence, list or table of its section states is advice and goes. A sentence that states a rule and is merely written to the reader ("you should roll 1d6 every two turns") is a rule and stays, and so does a sentence that holds a rule and a tip together, since a sentence is taken out whole or not at all. Keep such a sentence only if you can name the rule it alone states.
- **content**: ready-made material rather than rules:
  - a table that is rolled on to generate what exists in the game world (random encounters, random treasure, random names, random events, rumours, random features of a place or a person);
  - ready-made character templates and pre-generated characters;
  - a sample or ready-made thing given whole (a sample dungeon, realm, settlement, party, non-player character);
  - a bare list of the names of levels;
  - a heading, caption, opening line or notes line that belongs only to one of these.

## A fifth class, on an ask of entries only

- **novel** (the owner's ruling, D83): an entry for a thing this game designed. It is asked only on an ask made of whole entries, never in a reading of pages, and the answer is for the entry whole. The test is one question, on the entry's text and not its title: can you name the specific earlier thing this is, a thing the classic games of the genre already had, or a thing of myth, folklore, or public-domain literature, under whatever name this book gives it? If you can, it stays and you say which. If you cannot, it is novel, also when it is built of familiar parts.

## What is a rule and stays (give no answer)

- Any procedure, number, condition, limit, cost, or definition of a game term that a player or judge needs in order to play.
- The mechanical entry of a class, a proficiency, a spell, a monster, an item, a vehicle, a hireling: its statistics, what it can do, what its powers and effects are, what it costs. A monster's statistics and the effects of its attacks and abilities are rules; a paragraph on what it looks like and how it lives is lore.
- A table that states a rule: values by level, modifiers, costs, ranges, statistics, and a table that resolves an action in play even though it is rolled on (reactions, wounds, turning, morale and the like). The test for a rolled table: does it resolve something a character does (a rule), or does it generate what is there (content)?
- A procedure stated as a rule, even one for preparing something before play: what is rolled and on which table, what a result means, a cost, a number or a limit stated flatly ("each hex holds 1d4 of these", "a stronghold of this size costs N"). Advice on how to go about preparing is a note, as the classes say; this bullet is for what is stated as a rule and not as advice.
- A sentence that states a rule and also holds lore in it. A sentence is taken out whole or not at all, so it stays.
- Cross-references ("see p. 12") inside rule text.
- Headings. Give no answer for a heading unless its words name only something you are leaving out (the heading of a content table, of a lore section, of an example). The tool takes out a heading by itself when everything under it is gone.

When in doubt, give no answer. Leaving a rule out is the worse mistake.

## Sentences

When a block holds both rules and something else, answer with the numbers of the sentences that go. When every sentence of a block goes, leave "sentences" off.

## An ask of bare headings

An ask written by `srd-ask --bare-headings` is narrower, and its reader is told so on top of this brief. It shows headings that are printed with nothing printed under them, with the blocks on each side, each block that is gone marked with why.

- Answer only for a heading that is not marked as already left out.
- A heading gets an answer when its words name only what is gone (the heading of a left-out table, of a ready-made character's sheet, of a group of such tables, of a lore section), under the class of what it headed.
- A heading that names a chapter, a section, or a topic whose rules are still printed gets no answer, even when the first thing under it is gone.

## How to work

1. Read the whole ask file, in parts with the Read tool's offset and limit, until you reach its end. Note the id of the last block; your reading is not done before you have seen it.
2. Decide block by block, in order. Do not skim tables of statistics: most are rules and get no answer.
3. Write the answer file once, complete: one line for every block that goes, however many. If nothing on these pages is to be left out, write an empty file.
4. Final message, counts only: `<book> <ask name>: read N blocks; example N, lore N, note N, content N; of those by sentence N`.
