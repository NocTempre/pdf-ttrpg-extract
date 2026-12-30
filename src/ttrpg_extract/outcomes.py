"""How a command that the service ran ended, as data (D174).

The service runs one process per stage and keeps what it prints for people
in a log. Beside the log the command leaves a small record: how it ended,
why, whether its batch is still out and what that waits for, and how many
books of a build it has begun. The service reads the record and never the
sentences. A command run by hand is given no place for a record and leaves
none.

    begin -> say / still_out / book_begun -> end      in the command
    clear -> (the command runs) -> read               in the service
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import store

PLACE = "TTRPG_EXTRACT_OUTCOME"
"""The environment variable that names where a command leaves its record."""

OK, GATE, REFUSED, OUT, BROKE = "ok", "gate", "refused", "out", "broke"
"""How a stage ended. `out`: nothing went wrong, and its batch has not
ended. `broke`: the process ended without saying how."""

EXIT_OK, EXIT_REFUSED, EXIT_GATE = 0, 2, 3
_ENDS = {EXIT_OK: OK, EXIT_REFUSED: REFUSED, EXIT_GATE: GATE}


class CutShort(Exception):
    """A person stopped the stage that ran. It is not a failure, and what it had stored is kept."""


@dataclass(frozen=True)
class Outcome:
    ended: str = BROKE  # what a record says until the command has ended
    why: str = ""  # its refusal, or the last line it printed
    progress: str = ""  # how far its batch is
    waits: str = ""  # why the place that answers gives no more now
    begun: int = 0  # books of a build begun


def path_of(log: Path) -> Path:
    return log.with_suffix(".json")


# -- in the command ----------------------------------------------------------

_place: Path | None = None
_held: dict = {}


def begin() -> None:
    """Start a command's record. Its place is taken out of the environment, so that no program it starts writes there."""
    global _place
    named = os.environ.pop(PLACE, "")
    _place = Path(named) if named else None
    _held.clear()
    _write()


def _write() -> None:
    if _place is not None:
        store.write_json(_place, asdict(Outcome(**{k: v for k, v in _held.items() if k != "last"})))


def say(line: str) -> None:
    """Hear a printed line: a refusal is why the command ends, and with none the last line is."""
    if line.startswith("REFUSED"):
        _held["why"] = line
    if line.strip():
        _held["last"] = line.strip()


def still_out(progress: str, waits: str) -> None:
    _held.update(ended=OUT, progress=progress, waits=waits)


def book_begun() -> None:
    _held["begun"] = _held.get("begun", 0) + 1
    _write()


def end(code: int) -> None:
    if not (code == EXIT_REFUSED and _held.get("ended") == OUT):
        _held["ended"] = _ENDS.get(code, BROKE)
    _held["why"] = _short(_held.get("why") or _held.get("last", ""))
    _write()


# -- in the service ----------------------------------------------------------


def clear(log: Path) -> Path:
    """Forget the record of the last run of a stage. Returns where the next one goes."""
    path_of(log).unlink(missing_ok=True)
    return path_of(log)


def write(log: Path, outcome: Outcome) -> None:
    store.write_json(path_of(log), asdict(outcome))


def read(log: Path, code: int | None = None) -> Outcome:
    """How the stage of a log ended, or how far it is. A process that broke
    down leaves no reason in its record: the last line of its log is shown
    to a person as it stands, and nothing is decided by it."""
    try:
        held: dict = store.read_json(path_of(log))  # type: ignore[assignment]
        found = Outcome(**{f.name: held[f.name] for f in fields(Outcome) if f.name in held})
    except (OSError, ValueError, AttributeError):
        found = Outcome()
    if found.why:
        return found
    lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if log.exists() else []
    return Outcome(**{**asdict(found), "why": _short((lines or [f"exit {code}"])[-1])})


def _short(why: str) -> str:
    return why if len(why) <= 300 else f"{why[:119]}\u2026{why[-180:]}"  # a program's error says what failed first and why last
