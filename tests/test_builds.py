"""The builds a person asks for, held to what the service offers them (D175)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from ttrpg_extract import builds, outcomes, paths, store


class Host:
    """The least a `builds.Host` can be: one book, and a command that does as told."""

    def __init__(self, root):
        self.root, self.now, self.said, self.asked, self.end = root, {}, [], [], outcomes.EXIT_OK
        self.books = [types.SimpleNamespace(alias="aaa", pdf=Path("aaa.pdf"), notes=[])]
        self.settings = types.SimpleNamespace(sort_model="")
        self.control = types.SimpleNamespace(paused=False, ask=lambda *a: self.asked.append(a[0]), wake=types.SimpleNamespace(set=lambda: None))
        self.say, self.label = self.said.append, lambda book: "Vorls"
        self.halt, self.failed = lambda: "", lambda book: {}
        self.why = lambda book, stage, code: f"exit {code}"

    def perform(self, book, stage, arguments, fine, **shown):
        self.ran = (list(arguments), shown)
        if self.end is None:
            raise outcomes.CutShort
        if self.end in fine:
            name = arguments[arguments.index("--name") + 1]
            (paths.exports_dir(self.root)).mkdir(parents=True, exist_ok=True)
            (paths.exports_dir(self.root) / f"{name}.html").write_text("")
            store.write_json(paths.exports_dir(self.root) / f"{name}.json", {"files": [f"{name}.html"], "books": {}, "checks_clean": True})
        return self.end


@pytest.fixture
def made(tmp_path):
    host = Host(tmp_path)
    return builds.Builds(tmp_path, host), host


def ready(root):
    (paths.source_dir(root, "aaa")).mkdir(parents=True)
    (paths.source_dir(root, "aaa") / "aaa.md").write_text("")


def test_a_build_waits_for_its_book_is_made_and_is_deleted_with_its_files(made, tmp_path):
    b, host = made
    b.ask("wiki", ["aaa"])
    b.make()
    assert b.entries[0]["why"] == "aaa: its source document is not made yet" and host.asked == ["include", "first"]
    ready(tmp_path)
    b.make()
    assert host.ran == (["wiki", "--book", "aaa", "--name", "vorls-wiki"], {"build": "vorls-wiki", "books": ["aaa"]})
    assert b.entries[0]["state"] == "done" and builds.Builds(tmp_path, host).entries == b.entries
    assert b.drop("vorls-wiki") == 2 and not b.entries and not list(paths.exports_dir(tmp_path).iterdir())


def test_a_build_that_is_stopped_or_fails_says_so(made, tmp_path):
    b, host = made
    ready(tmp_path)
    for end, why in ((None, "stopped by you; build it again when you want it"), (2, "exit 2")):
        b.ask("wiki", ["aaa"])
        host.end = end
        b.make()
        assert (b.entries[0]["state"], b.entries[0]["why"]) == ("stopped", why)
    host.now = {"build": "vorls-wiki"}
    with pytest.raises(ValueError, match="being built"):
        b.drop("vorls-wiki")
    assert b.clear() == 0
