"""One table says what each step needs and when it is out of date; the service walks it and the page shows it (D176)."""

from __future__ import annotations

import os

from ttrpg_extract import panel, paths, steps

from test_service import make, place, put, stages  # noqa: F401


def finished(place):
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    return s, c, steps.At(s.root, "aaa", s.books[0].pdf)


def newer(path):
    """Written after all that is there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("{}")
    when = max(p.stat().st_mtime_ns for p in path.parents[1].rglob("*")) + 10**9
    os.utime(path, ns=(when, when))


def test_a_step_stands_after_what_it_needs_and_each_command_is_of_one_step():
    keys = [s.key for s in steps.TABLE]
    names = [n for s in steps.TABLE for n in s.commands]
    assert len(set(names)) == len(names) and all(s.stages or s.llm for s in steps.TABLE)
    assert all(set(s.needs) | set(s.uses) <= set(keys) for s in steps.TABLE)
    assert not any(steps.BY_KEY[n].llm for s in steps.HERE for n in s.needs), "no step made here waits for a model"
    assert [s.key for s in steps.answers_needed("reread")] == ["outline", "compact"] and not list(steps.answers_needed("fixes"))
    assert "readings" in steps.forgets(steps.BY_KEY["ocr"]) and "reread-collect" in steps.forgets(steps.BY_KEY["compact"])


def test_what_the_page_calls_out_of_date_is_what_the_service_makes_again(place):  # noqa: F811
    s, c, at = finished(place)
    late = lambda: {x.key for x in steps.HERE if steps.later(x, at)}  # noqa: E731
    shown = lambda: panel.steps(s, "aaa", {})[0]  # noqa: E731
    assert late() == set() and shown()["images"] == ["done", ""]
    for changed, keys, again in (
        (paths.sort_dir(s.root, "aaa", "v", "m") / "raw.jsonl", {"images"}, ["source"]),
        (at.ocr / steps.ocr.META, {"readings"}, ["readings"]),
        (at.profile, {"images", "readings", "abbreviations", "navigation"}, ["source", "readings", "abbreviations", "navigation"]),
    ):
        newer(changed)
        assert late() == keys and all(shown()[k] == ["done", "to be made again"] for k in keys)
        assert shown()["queues"]["extract"] == "done", "pages drawn again leave the extraction done (D168)"
        c.calls.clear()
        os.utime(changed, ns=(changed.stat().st_mtime_ns - 10**9 + 1,) * 2)  # the clock has caught up when it is made again
        s.once()
        assert stages(c, "aaa") == again and late() == set()


def test_a_step_the_settings_leave_out_is_neither_made_nor_out_of_date(place):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place, ocr=False)
    (book,) = s.once()
    assert book.state == "done" and not {"ocr", "readings"} & set(stages(c))
    assert panel.steps(s, "aaa", {})[0]["ocr"] == ["off", ""]


def test_a_step_that_stops_late_leaves_the_others_to_be_made(place):  # noqa: F811
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    c.fail["abbreviations"] = (2, "REFUSED: no list")
    (book,) = s.once()
    assert book.state == "abbreviations stopped" and book.needs_you == "REFUSED: no list" and "navigation" in stages(c)
    c.fail["source"] = (2, "REFUSED: no page")
    newer(paths.profile_path(s.root, "aaa"))
    c.calls.clear()
    (book,) = s.once()
    assert book.state == "source stopped" and stages(c) == ["source"], "nothing is made after a source that stopped"
