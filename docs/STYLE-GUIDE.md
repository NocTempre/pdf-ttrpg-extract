---
type: standard
title: Style guide
description: How the service's web page looks and works. Read it before a change to the page.
---

# Style guide

**Audience**: AI agents and humans changing `src/ttrpg_extract/panel.html`.

The rules come from the owner's UI playbook (2026-12-24), those of it that fit one page of tools. `tests/test_page.py` checks the ones marked *checked*.

## Values

- Every colour and letter size is named once, in `:root` at the top of the page, and used by name. *Checked.*
- One colour, one meaning. Colour goes on the mark; the words beside it keep the text colour, and a mark never stands without its word.

| Name | What it says | Mark |
|------|--------------|------|
| `go` | done; the open tab; the one filled button | ✓ |
| `out` | running, or out at a model | ▶ → |
| `look` | stopped, needs a person, or deletes for good | ✗, dashed outline |
| `quiet` | waiting, off, or a side remark | · – |
| `llm-ink` | the heading of a step a model does | none |

## Screens

- The smallest screen is 1366 by 768. Nothing scrolls sideways there, in the light and the dark setting. *Checked.*
- Words have a contrast of 4.5 to 1. What is pressed is at least 24 pixels each way. *Checked.*
- One filled button to a tab: what the tab is for. *Checked.* What is open or picked is filled, the rest outlined.
- A tab at the top is a queue, and says how much is to do and how much is done in it.

## Lists and tables

- Each queue has its own lists, "queue" first, then "done". No list mixes two queues (D168).
- Every column that holds a value sorts by its heading. The order is kept in the browser, one for each table. Build a table with `table(head, rows, {id, keys, make})`; a table that keeps its rows uses `sortHead` and `inOrder`.
- Numbers stand at the right, and what can be done to a row at its right end.
- A table is drawn again only when what it shows has changed, so the keyboard and an open menu keep their place.

## Finding one's way

- A list to choose from that can grow long (books, chapters) is a list with a search field, not a dropdown. A dropdown is for a few fixed choices.
- What is open is in the page's address, so back, reload and a sent link work.
- Everything pressed has a name and works from the keyboard.
