import pytest
from synth import BookBuilder, profile_for

from ttrpg_extract import paths, store
from ttrpg_extract.models import Fingerprint, Ledger, RawTagResult


def small_book():
    b = BookBuilder()
    b.heading("Tumbling")
    b.text("Tumbling lets a character roll past a foe.")
    return b.build()


def test_extraction_round_trips(tmp_path):
    book = small_book()
    store.save_extraction(tmp_path, "synth", {"name": "doc"}, book)
    assert store.load_blocks(tmp_path, "synth") == book
    assert store.read_json(paths.docling_json_path(tmp_path, "synth")) == {"name": "doc"}


def test_writes_are_byte_deterministic(tmp_path):
    book = small_book()
    store.save_extraction(tmp_path / "a", "synth", {"b": 1, "a": 2}, book)
    store.save_extraction(tmp_path / "b", "synth", {"a": 2, "b": 1}, book)
    for name in ("blocks.json", "docling.json"):
        one = (tmp_path / "a" / "synth" / name).read_bytes()
        two = (tmp_path / "b" / "synth" / name).read_bytes()
        assert one == two
        assert b"\r\n" not in one


def test_re_extraction_needs_an_explicit_replace(tmp_path):
    book = small_book()
    store.save_extraction(tmp_path, "synth", {}, book)
    with pytest.raises(store.StoreError, match="invalidates"):
        store.save_extraction(tmp_path, "synth", {}, book)
    store.save_extraction(tmp_path, "synth", {}, book, replace=True)


def test_a_different_book_cannot_take_an_existing_alias(tmp_path):
    book = small_book()
    store.save_extraction(tmp_path, "synth", {}, book)
    other = book.model_copy(update={"fingerprint": Fingerprint(page_count=300, title="Another Book")})
    with pytest.raises(store.StoreError, match="different book"):
        store.save_extraction(tmp_path, "synth", {}, other, replace=True)


def test_blocks_must_match_the_alias_they_are_filed_under(tmp_path):
    with pytest.raises(store.StoreError):
        store.save_extraction(tmp_path, "other", {}, small_book())


def test_missing_extraction_and_profile_say_what_to_run(tmp_path):
    with pytest.raises(store.StoreError, match="extract"):
        store.load_blocks(tmp_path, "synth")
    with pytest.raises(store.StoreError, match="profile"):
        store.load_profile(tmp_path, "synth")
    assert store.load_ledger(tmp_path, "synth") is None


def test_profile_and_ledger_round_trip(tmp_path):
    book = small_book()
    prof = profile_for(book, folio_offset=2)
    store.save_profile(tmp_path, prof)
    assert store.load_profile(tmp_path, "synth") == prof

    ledger = Ledger(book="synth", known={"stop": ("synth:#/texts/1",)})
    store.save_ledger(tmp_path, ledger)
    assert store.load_ledger(tmp_path, "synth") == ledger


def test_jsonl_round_trips_in_order_with_non_ascii(tmp_path):
    rows = [
        RawTagResult(request_id="synth-p0002", prompt_version="v1", model="m", payload={"definitions": []}),
        RawTagResult(request_id="synth-p0001", prompt_version="v1", model="m", payload=None, error="expired — retry"),
    ]
    path = tmp_path / "raw.jsonl"
    assert store.write_jsonl(path, rows) == 2
    assert store.read_jsonl(path, RawTagResult) == tuple(rows)
    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 2 and "—" in text


def test_how_an_extraction_was_run_is_kept_beside_it_and_never_changes_its_id(tmp_path):
    book = BookBuilder().build()
    store.save_extraction(tmp_path, "synth", {}, book, run={"device": "cuda", "host": "box"})
    held = store.read_json(paths.book_dir(tmp_path, "synth") / "extraction-run.json")
    assert held == {"device": "cuda", "host": "box", "extraction": book.extraction_id}
    assert store.load_blocks(tmp_path, "synth").extraction_id == book.extraction_id
    store.save_extraction(tmp_path, "synth", {}, book, replace=True)  # no record: none is left behind
    assert not (paths.book_dir(tmp_path, "synth") / "extraction-run.json").exists()
