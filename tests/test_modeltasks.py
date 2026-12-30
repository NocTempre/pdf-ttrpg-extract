"""One path for every model task: planned, priced, sent, collected (D172)."""

from __future__ import annotations

import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import modeltasks, outline, paths, runs, service, sorting, store, tagger
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import RawTagResult

SORT = modeltasks.TASKS["sort"]


class Worker:
    """Stands in for the batch API: keeps what it is sent, and answers when told to."""

    last_usage = {"input_tokens": 7, "output_tokens": 3}

    def __init__(self):
        self.sent, self.ended = [], False

    def submit(self, requests):
        self.sent.append(tuple(requests))
        return "batch-1"

    def status(self, ident):
        return tagger.BatchStatus(ident, "ended" if self.ended else "in_progress")

    def collect(self, ident, requests):
        return tuple(RawTagResult(request_id=r.request_id, model="m", prompt_version=sorting.version(), payload={}) for r in requests)


@pytest.fixture
def book(tmp_path):
    """(the data directory, the calibration, the block of the page of names)."""
    tmp_path = tmp_path / "data"
    b = BookBuilder("vorls")
    b.heading("VAULTING")
    b.text("A vorl vaults a wall no taller than itself, and lands prone.")
    b.page_turn()
    b.heading("BACKERS")
    names = b.text("Zed Quibble, Mo Tarrow and Fen Osk gave coin for this book.")
    built = b.build()
    store.save_extraction(tmp_path, "vorls", {"origin": {}}, built)
    store.save_profile(tmp_path, profile_for(built))
    cal = Calibration(store.load_blocks(tmp_path, "vorls"), store.load_profile(tmp_path, "vorls"))
    return tmp_path, cal, names


def outlined(root, cal, names):
    """A collected outline that calls the second page's heading the start of a list of names."""
    request = outline.build_request(cal)
    first, second = request.blocks
    home = paths.outline_dir(root, "vorls", outline.spec().version, "m")
    payload = {"sections": [{"block_id": b.id, "kind": k, "quote": b.text} for b, k in ((first, "body"), (second, "names"))]}
    store.write_jsonl(home / "requests.jsonl", [request])
    store.write_jsonl(home / "raw.jsonl", [RawTagResult(request_id=request.request_id, model="m", prompt_version=outline.spec().version, payload=payload)])
    store.write_json(home / "batch.json", {"extraction": cal.book.extraction_id, "collected_sha": store.jsonl_digest([request])})


def sent(root, cal, worker, force=False):
    asked = modeltasks.ask(root, cal, modeltasks.plan(root, cal, "sort"), "m")
    home = SORT.home(root, "vorls", sorting.version(), "m")
    modeltasks.send(cal, asked, worker, home, 500, force)
    return asked, home


def test_a_plan_goes_by_the_outline_and_says_what_it_takes_out(book):
    root, cal, names = book
    bare = modeltasks.plan(root, cal, "sort")
    assert bare.outline is None and "no outline is collected" in bare.no_outline
    assert names.id in {b.id for r in bare.requests for b in r.blocks}
    outlined(root, cal, names)
    made = modeltasks.plan(root, cal, "sort")
    assert made.outline == "m" and names.id not in {b.id for r in made.requests for b in r.blocks}
    assert names.id in {b.id for b in made.unread["names"]} and made.record["left_unread"] == {"names": len(made.unread["names"])}
    assert modeltasks.plan(root, cal, "sort", read_all=True).requests == bare.requests


def test_the_service_prices_the_requests_the_command_sends(book, tmp_path):
    root, cal, names = book
    s = service.Service(root, tmp_path / "in", service.Settings(), run=lambda *a: 0)
    whole = s._size("vorls", "sort", 1, "m")[0]
    outlined(root, cal, names)  # collected after the first pricing: it is priced again
    worker = Worker()
    asked, _home = sent(root, cal, worker)
    size, cap = s._size("vorls", "sort", 1, "m")
    assert worker.sent == [asked.left] and size == tagger.estimate(worker.sent[0], sorting.spec()) and cap == sorting.DEFAULT_MAX_TOKENS
    assert size != whole


def test_a_batch_is_sent_once_and_its_answers_can_be_used_once_it_ends(book):
    root, cal, _names = book
    worker = Worker()
    asked, home = sent(root, cal, worker)
    with pytest.raises(modeltasks.Refused, match="already submitted"):
        sent(root, cal, worker)
    assert len(worker.sent) == 1
    batch, requests = modeltasks.out(home, SORT)
    assert (batch["model"], batch["max_tokens"], batch["requests"]) == ("m", 500, len(requests)) and requests == asked.plan.requests
    got = modeltasks.collect(home, batch, requests, worker, 0)
    assert got.raws is None and "in_progress" in got.status and runs.held_to(cal, home).why == runs.NOT_COLLECTED
    worker.ended = True
    got = modeltasks.collect(home, batch, requests, worker, 0)
    assert [r.request_id for r in got.raws] == [r.request_id for r in requests] and got.usage == Worker.last_usage
    assert runs.held_to(cal, home).why == "" and store.read_json(home / "batch.json")["usage"] == Worker.last_usage


def test_answers_are_not_stored_beside_other_requests(book):
    root, cal, _names = book
    with pytest.raises(modeltasks.Refused, match="no submitted sorting batch"):
        modeltasks.out(SORT.home(root, "vorls", "v", "m"), SORT)
    _asked, home = sent(root, cal, Worker())
    with pytest.raises(modeltasks.Refused, match="another extraction"):
        modeltasks.out(home, SORT, "another")
    store.write_jsonl(home / "requests.jsonl", sorting.build_requests(cal, pages=[1]))
    with pytest.raises(modeltasks.Refused, match="requests file changed"):
        modeltasks.out(home, SORT)


def test_every_task_of_the_service_has_its_folder_and_its_module(book):
    root, cal, _names = book
    assert {f: modeltasks.TASKS[f].folder for f, _ in service.KEPT} == dict(service.KEPT)
    for name in ("parts", "ties", "sort", "compact", "audience", "fixes", "depicts"):
        assert modeltasks.plan(root, cal, name).spec.version
    with pytest.raises(modeltasks.Refused, match="no compaction"):
        modeltasks.plan(root, cal, "reread")
