"""Where book-derived data may live.

Everything derived from a book (Docling JSON, model responses, index files)
is written under one data directory, and that directory may not sit inside
this repository. The check is structural, not a convention:
`data_dir` is the only way the pipeline obtains a writable path.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_VAR = "TTRPG_EXTRACT_DATA"
KEY_FILE_ENV = "TTRPG_EXTRACT_KEY_FILE"
CONNECTIONS_ENV = "TTRPG_EXTRACT_CONNECTIONS"
PDF_DIR_ENV = "TTRPG_EXTRACT_PDFS"
"""A folder holding the source PDFs, for a command given no `--pdf` and no `--pdf-dir`."""
REPO_ROOT = Path(__file__).resolve().parents[2]

_ALIAS = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


class DataDirError(ValueError):
    """The data directory is missing or would put book data in the repository."""


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _in_repo(path: Path, repo_root: Path) -> bool:
    """True when `path` is the repository or lies under it, however the path
    is spelt. Compared by name, and by file identity for every ancestor that
    exists, since one directory has several names (a device path, a share)."""
    repo = repo_root.resolve()
    return _inside(path, repo) or any(_same_file(p, repo) for p in (path, *path.parents))


def data_dir(explicit: str | os.PathLike[str] | None = None, *, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve the data directory from an explicit path or the environment.

    Refuses a path inside the repository. There is no default location: a
    silent default is how book text ends up somewhere nobody chose.
    """
    raw = explicit if explicit is not None else os.environ.get(ENV_VAR)
    if not raw:
        raise DataDirError(f"no data directory: pass --data-dir or set {ENV_VAR}")
    path = Path(raw).expanduser().resolve()
    if _in_repo(path, repo_root):
        raise DataDirError(f"data directory must be outside the repository ({repo_root})")
    return path


def connections_file() -> Path:
    """Where the service keeps the API accounts and servers entered on its web
    page, keys included: `TTRPG_EXTRACT_CONNECTIONS`, else
    `~/.ttrpg-extract/connections.json`. Never in the repository."""
    raw = os.environ.get(CONNECTIONS_ENV)
    path = Path(raw).expanduser() if raw else Path.home() / ".ttrpg-extract" / "connections.json"
    if _in_repo(path.resolve(), REPO_ROOT):
        raise KeyFileError(f"the file of connections must be outside the repository ({REPO_ROOT})")
    return path


class KeyFileError(ValueError):
    """The API key file sits where a key must never be kept."""


def key_file(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Where the API key file is looked for: an explicit path, else
    `TTRPG_EXTRACT_KEY_FILE`, else `~/.ttrpg-extract/anthropic-api-key.txt`."""
    raw = explicit if explicit is not None else os.environ.get(KEY_FILE_ENV)
    return Path(raw).expanduser() if raw else Path.home() / ".ttrpg-extract" / "anthropic-api-key.txt"


def read_api_key(explicit: str | os.PathLike[str] | None = None, *, repo_root: Path = REPO_ROOT) -> str | None:
    """The key held in the key file, or None when the file is absent or holds
    none. The key is the first line that is not blank and not a `#` comment.

    A key file inside the repository is refused rather than read: a key next
    to tracked files is one `git add` from being published. The value is
    returned to the caller and never logged, printed, or put in an error."""
    path = key_file(explicit)
    if _in_repo(path.resolve(), repo_root):
        raise KeyFileError(f"API key file must be outside the repository ({repo_root})")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


def check_alias(book: str) -> str:
    """A book alias is a short lower-case slug; it becomes a directory name."""
    if not _ALIAS.match(book):
        raise ValueError(f"book alias must match {_ALIAS.pattern}: {book!r}")
    return book


def book_dir(root: Path, book: str, *, repo_root: Path = REPO_ROOT) -> Path:
    """The directory that holds one book's data. Refused when it lands in the
    repository: a data directory that is the repository's parent, with an
    alias that is the repository's folder name, would otherwise do so."""
    path = root / check_alias(book)
    if _in_repo(path, repo_root):
        raise DataDirError(f"book directory must be outside the repository ({repo_root})")
    return path


def docling_json_path(root: Path, book: str) -> Path:
    return book_dir(root, book) / "docling.json"


def blocks_path(root: Path, book: str) -> Path:
    return book_dir(root, book) / "blocks.json"


def profile_path(root: Path, book: str) -> Path:
    return book_dir(root, book) / "profile.json"


def earlier_dir(root: Path, book: str, extraction: str) -> Path:
    """Where an extraction that `extract --replace` wrote over is kept, with
    the profile, ledger, readings and redactions made on it (D165)."""
    return book_dir(root, book) / "earlier" / re.sub(r"[^0-9a-f]", "_", extraction)


def carried_path(root: Path, book: str) -> Path:
    """What was carried from the extraction before this one, and which rulings were left behind: ids and counts (D165)."""
    return book_dir(root, book) / "carried.json"


def ledger_path(root: Path, book: str) -> Path:
    return book_dir(root, book) / "ledger.json"


def tags_dir(root: Path, book: str, prompt_version: str) -> Path:
    return book_dir(root, book) / "tags" / prompt_version


def local_tags_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one run of the tag requests on local endpoints is kept: its own
    copy of the requests, its run record, and its responses. Apart from the
    batch's files, so a local run never overwrites a paid one."""
    return tags_dir(root, book, prompt_version) / "local" / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def train_dir(root: Path, book: str, prompt_version: str) -> Path:
    """Where fine-tuning examples made from a book's stored responses are
    written. They hold book text, so they live with the book's data."""
    return book_dir(root, book) / "train" / prompt_version


def parts_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one rule-parts run is kept, apart from the tag requests. A run
    is named, by default after its model: a book may hold several at one
    prompt version."""
    return book_dir(root, book) / "parts" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def ties_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one tie run is kept, apart from every other request. Named like a rule-parts run."""
    return book_dir(root, book) / "ties" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def sort_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one run that sorts passages is kept. Named like a rule-parts run."""
    return book_dir(root, book) / "sort" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def fixes_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one run of the corrections step is kept (D150). Named like a rule-parts run."""
    return book_dir(root, book) / "fixes" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def depicts_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one run that says what each picture shows is kept (D153). Named like a rule-parts run."""
    return book_dir(root, book) / "depicts" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def walls_dir(root: Path, book: str) -> Path:
    """Where a book's maps made into walls are written (D160): each map's
    recipe, resolved walls, Universal VTT file and overlay. The last two hold
    the map's picture."""
    return book_dir(root, book) / "walls"


def exports_dir(root: Path) -> Path:
    """The versions built of one or several books (`export`)."""
    return root / "_exports"


def outline_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one outline run is kept: the request of a book's headings, its
    batch, and the response. Named like a rule-parts run."""
    return book_dir(root, book) / "outline" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def audience_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one audience run is kept, apart from every other request. Named like a rule-parts run."""
    return book_dir(root, book) / "audience" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def compact_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one compaction run is kept (D148)."""
    return book_dir(root, book) / "compact" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def reread_dir(root: Path, book: str, prompt_version: str, run: str) -> Path:
    """Where one second reading of a compaction run is kept (D148)."""
    return book_dir(root, book) / "reread" / prompt_version / re.sub(r"[^A-Za-z0-9._-]", "_", run)


def audit_dir(root: Path, book: str) -> Path:
    """Where the visual audit package of a book is written: page images and
    snippets of book text, so it lives with the book's data."""
    return book_dir(root, book) / "audit"


def marking_dir(root: Path, book: str) -> Path:
    """Where a book's marking sample and its page are written: the page
    shows book text around each drawn mark, so it lives with the book's data."""
    return book_dir(root, book) / "marking"


def index_dir(root: Path, book: str) -> Path:
    return book_dir(root, book) / "index"


def tagstore_dir(root: Path, book: str) -> Path:
    """Where a book's tag store is written: every stored classification as
    one record per tag, with its run and check (D103)."""
    return book_dir(root, book) / "tagstore"


def source_dir(root: Path, book: str) -> Path:
    """Where a book's source document and its manifest are written: the
    book's flow as Markdown, so it lives with the book's data."""
    return book_dir(root, book) / "source"


def source_audit_dir(root: Path, book: str) -> Path:
    """Where `source` draws every block on its page, coloured by what the
    source document did with it (D111). The `audit` command's own folder,
    coloured by the build, is `audit_dir`."""
    return source_dir(root, book) / "audit"


def source_audit_record(root: Path, book: str) -> Path:
    """What the page pictures of `source_audit_dir` were made from: the
    extraction and the profile whose furniture they paint out (D150)."""
    return source_audit_dir(root, book) / "made-from.json"


def stream_dir(root: Path, book: str) -> Path:
    """Where what the PDF itself holds is stored (D128): its runs of text with
    font, size and colour, its pictures, shapes, links and bookmarks. It
    holds the words printed on every page, purchaser's lines included."""
    return book_dir(root, book) / "stream"


def ocr_dir(root: Path, book: str) -> Path:
    """Where a book's OCR reading is stored, one file a page (D113). It holds
    the words printed on every page, purchaser's lines included."""
    return book_dir(root, book) / "ocr"


def ocr_medium_dir(root: Path, book: str) -> Path:
    """The same pages read with the larger OCR model, kept apart from the reading other steps use (D167)."""
    return ocr_dir(root, book) / "medium"


def stored_books(root: Path) -> list[str]:
    """Every book with an extraction and a profile, by alias. The data
    directory holds other files and folders beside the books."""
    names = [d.name for d in sorted(root.iterdir()) if d.is_dir() and _ALIAS.match(d.name)] if root.is_dir() else []
    return [n for n in names if blocks_path(root, n).exists() and profile_path(root, n).exists()]


def abbreviations_path(root: Path, book: str) -> Path:
    """The book's short forms, what each stands for, and where the book says
    so. The library's are in `abbreviations.json` and `.csv` in the data
    directory itself."""
    return book_dir(root, book) / "abbreviations.json"


def cells_path(root: Path, book: str) -> Path:
    """What the check of the book's table cells against its page text found (`cellcheck`, D159)."""
    return book_dir(root, book) / "cells.json"


def row_splits_path(root: Path, book: str) -> Path:
    """The merged rows `cells --splits` can part, before and after, to read against the page (D163). Holds words of the book."""
    return book_dir(root, book) / "row-splits.md"


def witness_path(root: Path, book: str) -> Path:
    """What the cell detector and the vision model make of the book's tables (`witness`, D167). Holds words of the book."""
    return book_dir(root, book) / "witness.json"


def navigation_path(root: Path, book: str) -> Path:
    """The book's contents, bookmarks and index, each matched to its blocks."""
    return book_dir(root, book) / "navigation.json"


def readings_path(root: Path, book: str) -> Path:
    """Where the extraction and the OCR reading disagree."""
    return book_dir(root, book) / "readings.json"


def srd_dir(root: Path, book: str) -> Path:
    """Where a book's system reference document is written. It is the book's
    text laid out fresh, so it lives with the book's data and nowhere else."""
    return book_dir(root, book) / "srd"


def convert_dir(root: Path, book: str) -> Path:
    """Where a book converted to another game is written: its plan, the
    owner's rulings on what the plan could not resolve, and the book laid out
    as printed with the other game's pieces in place."""
    return book_dir(root, book) / "convert"


def srd_inks_path(root: Path, book: str) -> Path:
    """Where the ink of a book's named symbols is kept, as read from its PDF."""
    return srd_dir(root, book) / "symbol-inks.json"


def srd_asks_dir(root: Path, book: str) -> Path:
    """Where what a reader was shown is kept: the text, which is the book's, and the record of what it showed."""
    return srd_dir(root, book) / "asks"


def srd_readings_dir(root: Path, book: str, second: bool = False) -> Path:
    """Where readings are kept after they were read against their ask. A
    second reader's are kept apart: they are compared with the first's and
    never used for a cut."""
    return srd_dir(root, book) / ("readings-second" if second else "readings")


def srd_redactions_dir(root: Path, book: str) -> Path:
    """Where a book's redactions are kept: the rows, columns and rewordings
    that take a setting's names out of its SRD, with the names looked for."""
    return srd_dir(root, book) / "redactions"
