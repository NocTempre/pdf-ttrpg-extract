# TTRPG Extract

The tool turns a tabletop RPG rulebook into an index of its mechanics and into printed versions cut from it. These are the words for the answers a book's models gave.

## Language

**Extraction**:
The one saved reading of a book's PDF into blocks. Everything else about the book is held to it by its id.

**Task**:
One kind of question a model is asked about a book, such as its outline or the sorting of its passages.
_Avoid_: Feature

**Run**:
One time a task was asked of one model for one book: what was asked, and what came back once it is collected.
_Avoid_: Stored run, answer set

**Collected**:
Said of a run whose answers have come back and are kept.

**In use**:
Said of a run that lies in its book's own folder, where every step looks for it. Several runs of a task can be in use at once.
_Avoid_: Live, stored

**Set aside**:
Said of a run that gave way to another and was put away. No step reads it until a person puts it back in use.
_Avoid_: Stored, shelved, put by, cleared

**Usable**:
Said of a collected run whose answers were made from the book's present extraction and were collected for the requests kept with them. A step goes by the newest usable run in use.
_Avoid_: Valid, trusted

**Outcome**:
How a stage that the service ran ended: ok, a check found something, refused with why, its batch still out, or broken down.
_Avoid_: Exit code, status
