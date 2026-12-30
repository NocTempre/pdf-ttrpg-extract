from __future__ import annotations

import json
import os

import pytest
from synth import PAGE_H, PAGE_W, BookBuilder, profile_for

from ttrpg_extract import builds, extract, naming, ocr, outcomes, outline, paths, service, store, stream
from ttrpg_extract.models import PageRequest

MODEL = "some-model"
PRICED = dict(outline_model=MODEL, prices={MODEL: (1.0, 5.0)})


def sent(root, home, book, ident="b0", **more):
    """Requests on disk, and the record of a batch sent for them."""
    if not (home / "requests.jsonl").exists():
        store.write_jsonl(home / "requests.jsonl", [])
    return {"batch_id": ident, "extraction": store.load_blocks(root, book).extraction_id, **more}


def answered(root, home, book, raw="", **more):
    """A run collected for the requests beside it."""
    home.mkdir(parents=True, exist_ok=True)
    batch = store.read_json(home / "batch.json") if (home / "batch.json").exists() else sent(root, home, book)
    (home / "raw.jsonl").write_text(raw)
    store.write_json(home / "batch.json", {**batch, "collected_sha": store.jsonl_digest(store.read_jsonl(home / "requests.jsonl", PageRequest)), **more})


def leave(log, code, line, progress="", waits="", begun=0):
    """What a command leaves: its printed line, and the record beside it (`outcomes`)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(line, encoding="utf-8")
    ended = outcomes.OUT if progress else {0: outcomes.OK, 2: outcomes.REFUSED, 3: outcomes.GATE}.get(code, outcomes.BROKE)
    outcomes.write(log, outcomes.Outcome(ended, line if ended != outcomes.BROKE else "", progress, waits, begun))


class Commands:
    """Stands in for the command line: each stage writes what the real one
    writes, and fails when told to."""

    def __init__(self, root):
        self.root, self.calls, self.fail, self.ended = root, [], {}, False
        self.usage = {"input_tokens": 1000, "output_tokens": 200}

    def __call__(self, book, stage, arguments):
        self.calls.append((book, stage))
        self.given = list(arguments)
        assert all(isinstance(a, str) for a in arguments)
        log = self.root / service.HOME / "logs" / book / f"{stage}.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        if stage in self.fail:
            code, line = self.fail[stage]
            leave(log, code, line)
            return code
        leave(log, 0, "fine")
        getattr(self, "_" + stage.replace("-", "_"))(book)
        if stage == "outline-collect" and not self.ended:
            leave(log, 2, "batch b1: in_progress", progress="in_progress")
            return service.EXIT_REFUSED
        return service.EXIT_OK

    def _extract(self, book):
        b = BookBuilder(book)
        b.heading("Tumbling")
        b.text("A vorl may tumble past a tarrow.")
        store.save_extraction(self.root, book, {"origin": {"filename": "x.pdf"}}, b.build())

    def _profile(self, book):
        store.save_profile(self.root, profile_for(store.load_blocks(self.root, book)))

    def _stream(self, book):
        home = paths.stream_dir(self.root, book)
        home.mkdir(parents=True)
        for name in ("document.json", "style.json"):
            (home / name).write_text(json.dumps({"version": stream.VERSION}))

    def _ocr(self, book):
        folder = paths.ocr_dir(self.root, book)
        folder.mkdir(parents=True)
        (folder / "page-0001.json").write_text(json.dumps({"page": 1, "size": [PAGE_W, PAGE_H], "lines": []}))
        (folder / ocr.META).write_text(json.dumps({"made_from": {}, "unusable": {}}))

    def _source(self, book):
        home = paths.source_dir(self.root, book)
        (home / "audit").mkdir(parents=True, exist_ok=True)
        for name in (f"{book}.md", f"{book}.manifest.json", "audit/index.html"):
            (home / name).write_text("{}")
        paths.source_audit_record(self.root, book).write_text('{"crops": true}')

    def _abbreviations(self, book):
        paths.abbreviations_path(self.root, book).write_text("{}")

    def _navigation(self, book):
        paths.navigation_path(self.root, book).write_text("{}")

    def _readings(self, book):
        paths.readings_path(self.root, book).write_text("{}")

    def _folder(self, book):
        return paths.outline_dir(self.root, book, outline.spec().version, MODEL)

    def _outline(self, book):
        store.write_json(self._folder(book) / "batch.json", sent(self.root, self._folder(book), book, "b1"))

    def _outline_collect(self, book):
        if self.ended:
            answered(self.root, self._folder(book), book, usage=self.usage)


@pytest.fixture
def place(tmp_path, monkeypatch):
    (tmp_path / "in").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: None)
    return tmp_path


def put(place, name="The Book of Vorls (v2).pdf", data=b"%PDF one"):
    path = place / "in" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def make(place, commands=None, **settings):
    root = place / "data"
    commands = commands or Commands(root)
    return service.Service(root, place / "in", service.Settings(**settings), run=commands, sleep=lambda s: None, say=lambda line: None), commands


def stages(commands, book=None):
    return [s for b, s in commands.calls if book in (None, b)]


def test_a_pdf_put_in_the_folder_goes_all_the_way_and_is_left_alone_after(place):
    put(place)
    s, c = make(place)
    (book,) = s.once()
    assert book.alias == "the-book-of-vorls-v2" and book.state == "done" and not book.needs_you
    assert stages(c) == ["extract", "profile", "stream", "ocr", "source", "readings", "abbreviations", "navigation"]
    c.calls.clear()
    assert [b.state for b in s.once()] == ["done"] and c.calls == []
    again, c2 = make(place)  # a service started anew knows what is on disk
    again.once()
    assert c2.calls == []
    page = (place / "data" / "index.html").read_text(encoding="utf-8")
    assert "the-book-of-vorls-v2/source/audit/index.html" in page and "no limit set" in page


def test_a_changed_input_runs_what_is_made_from_it_again_and_nothing_else(place):
    put(place)
    s, c = make(place)
    s.once()
    c.calls.clear()
    later = os.stat(paths.source_dir(s.root, "the-book-of-vorls-v2") / "the-book-of-vorls-v2.manifest.json").st_mtime_ns + 10**9
    os.utime(paths.profile_path(s.root, "the-book-of-vorls-v2"), ns=(later, later))
    s.once()
    assert stages(c)[0] == "source" and "extract" not in stages(c) and "ocr" not in stages(c)


def test_a_newer_stream_makes_the_source_again_and_asks_no_model(place):
    put(place)
    s, c = make(place, **PRICED)
    c.ended = True
    s.once()
    s.once()
    alias = s.books[0].alias
    assert s.books[0].state == "done" and "outline-collect" in stages(c)
    spent, rows = s.purse.held(), dict(s.purse.rows())
    c.calls.clear()
    style = paths.stream_dir(s.root, alias) / "style.json"
    later = os.stat(paths.source_dir(s.root, alias) / f"{alias}.manifest.json").st_mtime_ns + 10**9
    os.utime(style, ns=(later, later))  # what a new version of the stream leaves: the turns of tables and pictures
    s.once()
    assert stages(c)[0] == "source" and not any(x.startswith("outline") for x in stages(c)), "only machine steps"
    assert s.purse.held() == spent and dict(s.purse.rows()) == rows


def test_one_file_under_two_names_is_one_book_and_two_files_of_one_name_are_two(place):
    put(place, "a/Vorls.pdf", b"%PDF one")
    put(place, "b/Vorls copy.pdf", b"%PDF one")
    put(place, "c/Vorls.pdf", b"%PDF two")
    s, c = make(place)
    books = s.once()
    assert len(books) == 2 and len({b.alias for b in books}) == 2
    assert all(b.alias.startswith("vorls") for b in books)
    assert sorted(x["alias"] for x in json.loads((s.root / "_service" / "books.json").read_text()).values()) == sorted(b.alias for b in books)


def test_a_file_still_being_copied_waits_for_the_next_pass(place):
    path = put(place)
    s, c = make(place)
    s.sleep = lambda seconds: path.write_bytes(path.read_bytes() + b" more")
    assert s.once() == [] and c.calls == []
    s.sleep = lambda seconds: None
    assert len(s.once()) == 1


def test_a_refusal_waits_for_a_person_and_the_other_books_go_on(place):
    put(place, "one.pdf", b"%PDF 1")
    put(place, "two.pdf", b"%PDF 2")
    s, c = make(place)
    real = c.__call__
    s.run = lambda book, stage, a: (c.fail.update(profile=(2, "REFUSED: no body text")) if book == "one" else c.fail.clear()) or real(book, stage, a)
    one, two = s.once()
    assert one.needs_you == "REFUSED: no body text" and one.state == "profile stopped" and two.state == "done"
    c.calls.clear()
    s.once()
    assert c.calls == [], "a refusal is not tried again as it is"
    c.fail.clear()
    s.run, s.retry = c, True
    assert [b.state for b in s.once()] == ["done", "done"]


def test_a_crash_is_tried_three_times(place):
    put(place)
    s, c = make(place)
    c.fail["extract"] = (1, "Killed")
    asked = [s.once()[0].needs_you for _ in range(5)]
    assert stages(c) == ["extract"] * 3 and asked == ["", "", "Killed", "Killed", "Killed"]


def test_a_book_goes_on_without_ocr(place):
    put(place)
    s, c = make(place)
    c.fail["ocr"] = (1, "no engine")
    (book,) = s.once()
    assert "source" in stages(c) and "readings" not in stages(c) and book.state == "ocr stopped"


def test_a_limit_of_nothing_is_no_limit_and_no_model_is_no_request(place):
    put(place)
    s, c = make(place)
    s.once()
    assert "outline" not in stages(c) and s.purse.held() == 0
    s, c = make(place, **PRICED)
    s.once()
    assert "outline" in stages(c) and s.purse.held() > 0, "what is spent is counted all the same"


def test_a_batch_is_reserved_at_its_most_waited_for_and_settled_at_its_cost(place):
    put(place)
    s, c = make(place, limit_usd=1.0, **PRICED)
    (book,) = s.once()
    assert book.state == "a batch is out: outline" and "source" not in stages(c)
    reserved = s.purse.held()
    assert reserved > outline.DEFAULT_MAX_TOKENS * 5.0 / 1e6
    assert s.once()[0].state == "a batch is out: outline"
    c.ended = True
    assert s.once()[0].state == "done" and stages(c).count("outline") == 1
    assert s.purse.held() == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6)


def test_the_limit_holds_over_every_book_and_a_raised_one_is_used(place):
    put(place, "one.pdf", b"%PDF 1")
    put(place, "two.pdf", b"%PDF 2")
    s, c = make(place, limit_usd=0.06, **PRICED)  # room for one request at its most, about $0.04
    s.once()
    assert stages(c).count("outline") == 1 and s.purse.held() <= 0.06
    assert stages(c, "two")[-1] == "navigation" and "outline" not in stages(c, "two")
    more, c2 = make(place, commands=c, limit_usd=1.0, **PRICED)
    c.calls.clear()
    more.once()
    assert "outline" in stages(c, "two")


def test_the_limit_for_one_book(place):
    put(place)
    s, c = make(place, limit_usd=5.0, book_limit_usd=0.01, **PRICED)
    (book,) = s.once()
    assert "outline" not in stages(c) and "for one book" in book.notes[0]


def test_money_of_a_refused_batch_comes_back_and_of_a_crashed_one_does_not(place):
    put(place)
    s, c = make(place, limit_usd=1.0, **PRICED)
    c.fail["outline"] = (2, "REFUSED: held back")
    s.once()
    assert s.purse.held() == 0.0
    c.fail["outline"] = (1, "Traceback")
    s.retry = True
    s.once()
    one = s.purse.held()
    assert one > 0.0
    for _ in range(5):
        s.once()
    assert s.purse.held() == pytest.approx(3 * one), "each of the three tries may have sent it; a stage that is stopped puts nothing aside"
    assert len(s.purse.rows()) == 4


def test_settings_are_read_and_a_word_they_do_not_know_is_refused(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(
        'device = "cuda"\nocr = false\n[models]\noutline = "some-model"\n[budget]\nlimit_usd = 5\n'
        '[prices."some-model"]\ninput = 0.05\noutput = 0.25\n[aliases]\n"Vorls.pdf" = "vv"\n', encoding="utf-8"
    )
    s = service.read_settings(path)
    assert (s.device, s.ocr, s.limit_usd, s.prices["some-model"], s.aliases["Vorls.pdf"]) == ("cuda", False, 5.0, (0.05, 0.25), "vv")
    assert service.read_settings(None) == service.Settings() and service.Settings().limit_usd == 0
    for bad in ("[budget]\nlimit = 5", "[bugdet]\nlimit_usd = 5", "devise = 'cpu'", "device = 'gpu'", "[budget]\nlimit_usd = -1",
                "[models]\noutline = 'x'\n[budget]\nlimit_usd = 1", "[aliases]\n'a.pdf' = '../up'", "not toml"):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(service.ServiceError):
            service.read_settings(path)


def test_two_services_do_not_share_a_data_directory(tmp_path):
    with service.only_one(tmp_path):
        with pytest.raises(service.ServiceError, match="another service"):
            with service.only_one(tmp_path):
                pass
    with service.only_one(tmp_path):
        pass


def test_the_status_page_says_who_waits_and_holds_no_word_of_a_book(place):
    put(place)
    s, c = make(place)
    c.fail["profile"] = (2, "REFUSED: <b> no body text")
    s.once()
    page = (s.root / "index.html").read_text(encoding="utf-8")
    assert "1 waiting for you" in page and "&lt;b&gt; no body text" in page and "tarrow" not in page
    assert json.loads((s.root / "_service" / "status.json").read_text())["books"][0]["needs_you"].startswith("REFUSED")


def test_the_example_settings_are_read_and_spend_nothing():
    """The file the installer copies, as it stands."""
    from pathlib import Path

    s = service.read_settings(Path(__file__).resolve().parents[1] / "deploy" / "settings.example.toml")
    assert s.limit_usd == 0 and s.outline_model == "" and s.ocr


def test_every_stage_is_a_command_the_parser_knows(place):
    """The service builds command lines as text; each must still parse."""
    from ttrpg_extract import cli

    seen = []
    put(place)
    s, c = make(place, limit_usd=1.0, ocr_threads=2, **PRICED)
    s.run = lambda book, stage, a: (seen.append(cli._parser().parse_args(list(a)).command), c(book, stage, a))[1]
    s.once()
    c.ended = True
    s.once()
    assert seen == ["extract", "profile", "stream", "ocr", "outline", "outline", "source", "readings", "abbreviations", "navigation"]


def test_a_book_made_before_the_service_came_is_known_by_its_file_and_not_made_again(place, monkeypatch):
    b = BookBuilder("vv")
    b.text("A vorl may tumble.")
    book = b.build()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: book.fingerprint)
    s, c = make(place)
    store.save_extraction(s.root, "vv", {"origin": {"filename": "Vorls.pdf"}}, book)
    store.save_profile(s.root, profile_for(book))
    put(place, "Vorls.pdf")
    put(place, "Other.pdf", b"%PDF other")
    books = {b.pdf.name: b.alias for b in s.once()}
    assert books == {"Vorls.pdf": "vv", "Other.pdf": "other"}
    assert stages(c, "vv") == ["stream", "ocr", "source", "readings", "abbreviations", "navigation"] and "extract" in stages(c, "other")


def test_a_file_of_the_same_name_that_is_another_book_gets_a_folder_of_its_own(place, monkeypatch):
    b = BookBuilder("vorls")
    b.text("A vorl may tumble.")
    s, c = make(place)
    store.save_extraction(s.root, "vorls", {"origin": {"filename": "Vorls.pdf"}}, b.build())
    put(place, "Vorls.pdf")  # `place` gives it no fingerprint, so it is not the stored book
    (book,) = s.once()
    assert book.alias != "vorls" and book.alias.startswith("vorls-") and "extract" in stages(c)


def test_the_two_folders_and_the_key_are_settings(tmp_path):
    path, put_in, out = tmp_path / "s.toml", tmp_path / "books" / "in", tmp_path / "books" / "out"
    path.write_text(f"[folders]\nin = '{put_in}'\nout = '{out}'\n[api]\nkey = ' not-a-key '\n", encoding="utf-8")
    s = service.read_settings(path)
    assert (s.folder_in, s.folder_out, s.api_key) == (put_in, out, "not-a-key") and "not-a-key" not in repr(s)
    path.write_text("[folders]\nin = ''\nout = ''\n[api]\nkey = ''\n", encoding="utf-8")
    assert service.read_settings(path) == service.Settings()
    for bad in ("[folders]\nin = 'books'", f"[folders]\nin = '{tmp_path}'\nout = '{out}'", "[api]\nkye = 'x'"):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(service.ServiceError):
            service.read_settings(path)


def test_a_pdf_goes_from_one_folder_and_the_book_comes_out_in_the_other(place):
    for name in ("books-in", "books-out"):
        (place / name).mkdir()
    (place / "books-in" / "Vorls.pdf").write_bytes(b"%PDF one")
    os.utime(place / "books-in" / "Vorls.pdf", (1e9, 1e9))
    s, c = make(place, folder_in=place / "books-in", folder_out=place / "books-out")
    s.once()
    assert "source" in stages(c, "vorls") and (place / "in" / "Vorls.pdf").exists()
    assert (place / "books-out" / "vorls" / "source" / "vorls.md").exists() and "1 done" in (place / "books-out" / "index.html").read_text(encoding="utf-8")
    assert not (place / "books-out" / "vorls" / "blocks.json").exists()


def test_the_work_goes_on_when_the_drives_are_away_and_the_page_says_so(place):
    put(place)
    s, c = make(place, folder_in=place / "gone-in", folder_out=place / "gone-out")
    s.once()
    s.once()
    page = (s.root / "index.html").read_text(encoding="utf-8")
    assert "1 done" in page and page.count("is the drive attached?") == 2 and not (place / "gone-out").exists()


def test_the_folders_may_not_hold_the_services_own(place):
    for wrong in (dict(folder_in=place / "in"), dict(folder_out=place / "data" / "out"), dict(folder_out=place)):
        with pytest.raises(service.ServiceError, match="may not hold one another"):
            make(place, **wrong)
    with pytest.raises(paths.DataDirError):
        make(place, folder_out=paths.REPO_ROOT / "out")


def test_only_a_stage_that_asks_a_model_is_given_the_key(place, monkeypatch):
    given = {}
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(service.subprocess, "Popen", lambda argv, env, **k: given.update({argv[-1]: (env.get("ANTHROPIC_API_KEY"), "not-a-key" in " ".join(argv))}) or type("R", (), {"wait": lambda self: 0})())
    s = service.Service(place / "data", place / "in", service.Settings(api_key="not-a-key"))
    for stage in ("extract", "ocr", "source", "outline", "outline-collect"):
        s.run("vorls", stage, [stage])
    assert given == {"extract": (None, False), "ocr": (None, False), "source": (None, False), "outline": ("not-a-key", False), "outline-collect": ("not-a-key", False)}


class Asks(Commands):
    """The stand-in with the steps that ask a model beyond the outline."""

    def _home(self, book, kind):
        from ttrpg_extract import compact, modeldepicts, modelfixes, modelparts, modelties, prompt, reread, sorting

        if kind == "tag":
            return paths.tags_dir(self.root, book, prompt.PROMPT_VERSION)
        module, folder = {"fixes": (modelfixes, paths.fixes_dir), "depicts": (modeldepicts, paths.depicts_dir), "parts": (modelparts, paths.parts_dir), "ties": (modelties, paths.ties_dir), "sort": (sorting, paths.sort_dir),
                          "compact": (compact, paths.compact_dir), "reread": (reread, paths.reread_dir)}[kind]
        return folder(self.root, book, module.spec().version, MODEL)

    def _requests(self, book):
        from ttrpg_extract import prompt
        from ttrpg_extract.calibration import Calibration

        cal = Calibration(store.load_blocks(self.root, book), store.load_profile(self.root, book))
        self._home(book, "tag").mkdir(parents=True, exist_ok=True)
        store.write_jsonl(self._home(book, "tag") / "requests.jsonl", prompt.build_requests(cal))

    def __getattr__(self, name):
        kind = name.removeprefix("_").removesuffix("_collect")
        if kind not in ("tag", "fixes", "depicts", "parts", "ties", "sort", "compact", "reread"):
            raise AttributeError(name)

        def send(book):
            self.sent = {**getattr(self, "sent", {}), kind: list(self.given)}
            store.write_json(self._home(book, kind) / "batch.json", sent(self.root, self._home(book, kind), book, "b2", model=MODEL))

        def collect(book):
            answered(self.root, self._home(book, kind), book, usage=self.usage)

        return collect if name.endswith("_collect") else send


def asking(place, **settings):
    commands = Asks(place / "data")
    s, c = make(place, commands, prices={MODEL: (1.0, 5.0)}, **{"limit_usd": 5.0, **settings})
    s.poll_every = 0
    return s, c


def test_a_book_is_tagged_within_the_limit_and_its_document_made_again(place):
    put(place)
    s, c = asking(place, tag_model=MODEL)
    s.once()
    alias = s.books[0].alias
    assert stages(c).count("tag") == 1 and "sent to a model, no answer yet: tag" in s.books[0].notes and s.books[0].state == "done"
    out = s.purse.held()
    assert out > 0 and s.answers["tag"] == [0, 1]
    c.calls.clear()
    s.once()
    assert stages(c) == ["tag-collect", "source"] and s.answers["tag"] == [1, 0]
    assert s.purse.held(alias) == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6) and s.purse.held() < out
    c.calls.clear()
    s.once()
    assert not c.calls


def test_nothing_is_sent_for_a_feature_that_is_off_or_over_the_limit(place):
    put(place)
    for settings, why in (({}, ""), ({"tag_model": MODEL, "limit_usd": 0.0001}, "limit is left")):
        s, c = asking(place, **settings)
        s.once()
        assert "tag" not in stages(c) and s.purse.held() == 0 and why in " ".join(s.books[0].notes)


def test_rule_parts_wait_for_the_outline(place):
    put(place)
    s, c = asking(place, parts_model=MODEL)
    s.once()
    assert "parts" not in stages(c) and "goes by the book's outline" in " ".join(s.books[0].notes)
    answered(s.root, c._folder(s.books[0].alias), s.books[0].alias)
    s.once()
    s.once()
    assert stages(c).count("parts") == 1 and s.answers["parts"] == [1, 0]


def outlined(place, **models):
    put(place)
    s, c = asking(place, **models)
    s.once()
    answered(s.root, c._folder(s.books[0].alias), s.books[0].alias)
    c.calls.clear()
    return s, c


def test_the_second_reading_is_sent_once_the_terse_lines_are_collected_and_redoing_them_sets_both_aside(place):
    from ttrpg_extract import service

    s, c = outlined(place, compact_model=MODEL, reread_model=MODEL)
    s.once()
    s.once()
    done = stages(c)
    assert done.count("compact") == 1 and done.count("reread") == 1 and done.index("compact-collect") < done.index("reread")
    assert service.REDO["compact"][0] == ("compact", "reread") and "reread-collect" in service.REDO["compact"][1]


def test_the_second_reading_waits_while_there_are_no_terse_lines(place):
    s, c = outlined(place, compact_model=MODEL, reread_model=MODEL)
    c.fail["compact"] = (2, "REFUSED: a line repeats")
    s.once()
    assert "compact" in stages(c) and "reread" not in stages(c)
    assert "no reread: it reads the terse lines again, and none are collected" in s.books[0].notes


def test_a_refused_tag_step_gives_its_money_back_and_the_book_goes_on(place):
    put(place)
    s, c = asking(place, tag_model=MODEL)
    c.fail["tag"] = (2, "REFUSED: a line repeats")
    s.once()
    s.once()
    assert s.purse.held() == 0 and stages(c).count("tag") == 1 and "source" in stages(c)


def test_choices_stand_after_a_restart_until_the_file_says_something_else(place):
    put(place)
    s, _ = asking(place, limit_usd=1.0)
    s.choose({"limit_usd": 40, "tag_model": "claude-opus-5-5"})
    assert (s.settings.limit_usd, s.purse.settings.limit_usd, s.settings.tag_model) == (40.0, 40.0, "claude-opus-5-5")
    s, _ = asking(place, limit_usd=1.0)
    assert s.settings.limit_usd == 40.0 and s.settings.tag_model == "claude-opus-5-5"
    s, _ = asking(place, limit_usd=0.0)
    assert s.settings.limit_usd == 0.0 and s.settings.tag_model == "claude-opus-5-5"
    for bad in ({"limit_usd": -1}, {"limit_usd": "9"}, {"limit_usd": True}, {"limit_usd": float("nan")}, {"limit_usd": 1e9}, {"tag_model": "unknown"}, {"api_key": "x"}):
        with pytest.raises(service.ServiceError):
            s.choose({"book_limit_usd": 3, **bad})
    assert s.settings.book_limit_usd == 0


def test_a_finished_book_is_known_by_the_hash_of_its_pdf_whatever_the_name(place):
    import hashlib

    data = b"%PDF the very bytes"
    low = int(hashlib.sha256(data).hexdigest(), 16) & 0xFFFFFFFFFFFFFFFF
    s, c = make(place)
    for alias, held in (("other", low + 1), ("vorls", low), ("vorls-again", low)):
        b = BookBuilder(alias)
        b.text("A vorl may tumble past a tarrow.")
        store.save_extraction(s.root, alias, {"origin": {"filename": "Old name.pdf", "binary_hash": held}}, b.build())
    put(place, "Old name.pdf", b"%PDF of another book")
    put(place, "Renamed.pdf", data)
    s.once()
    assert {b.pdf.name: b.alias for b in s.books} == {"Old name.pdf": "old-name", "Renamed.pdf": "vorls"} and ("vorls", "extract") not in c.calls


def test_a_second_copy_is_refused_and_said_and_hashed_once(place, monkeypatch):
    put(place, "A.pdf", b"%PDF one")
    put(place, "sub/B.pdf", b"%PDF one")
    s, c = make(place)
    s.once()
    assert [b.alias for b in s.books] == ["a"] and s.twins == [("sub/B.pdf", "a", "A.pdf", "copy")] and "sub/B.pdf is the same file as A.pdf" in (s.root / "index.html").read_text(encoding="utf-8")
    monkeypatch.setattr(service, "_sha", lambda path: 1 / 0)
    s.once()
    assert len(s.twins) == 1 and len(s.books) == 1
    (place / "in" / "A.pdf").unlink()
    monkeypatch.undo()
    monkeypatch.setattr(extract, "fingerprint", lambda pdf: None)
    s.once()
    assert [(b.alias, b.pdf.name) for b in s.books] == [("a", "B.pdf")] and not s.twins


def test_a_build_waits_for_its_books_and_puts_them_first(place):
    put(place, "Aaa.pdf", b"%PDF a")
    put(place, "Bbb.pdf", b"%PDF b")
    s, c = asking(place, outline_model=MODEL)
    s.once()
    s.control.ask("skip", "bbb", {"bbb"})
    s.builds.ask("player", ["bbb"], "For Us!")
    assert s.queue()[0] == "bbb" and s.builds.entries[0]["id"] == "for-us-player"
    s.once()
    assert s.builds.entries[0]["state"] == "waiting" and "no model is picked" in s.builds.entries[0]["why"]
    s.choose({"sort_model": MODEL})
    c.ended = True
    made = []

    def export(book):
        made.append(book)
        store.write_json(paths.exports_dir(s.root) / "for-us-player.json", {"files": ["for-us-player.md"], "books": {}, "checks_clean": True})

    c._export = export
    for _ in range(4):
        s.once()
    assert made == ["_exports"] and s.builds.entries[0]["state"] == "done" and s.builds.entries[0]["files"] == ["for-us-player.md"]
    assert service.Service(s.root, place / "in", s.settings).builds.entries == s.builds.entries
    for kind, books in (("novel", ["bbb"]), ("srd", []), ("srd", ["zzz"]), ("srd", "bbb")):
        with pytest.raises(ValueError):
            s.builds.ask(kind, books)


def test_a_wiki_is_built_from_the_source_documents_with_no_model(place):
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    asked = []

    def wiki(book):
        asked.append(c.calls[-1])
        store.write_json(paths.exports_dir(s.root) / "lore-wiki.json", {"files": ["lore-wiki.tiddlers.json"], "books": {}, "checks_clean": True})

    c._wiki = wiki
    s.builds.ask("wiki", ["aaa"], "Lore")
    assert s.builds.unsorted("aaa", "wiki") == "", "a wiki waits for no sorting, only for the source document"
    s.once()
    assert asked == [("_exports", "wiki")] and s.builds.entries[0]["id"] == "lore-wiki" and s.builds.entries[0]["state"] == "done" and s.builds.entries[0]["files"] == ["lore-wiki.tiddlers.json"]


def test_two_books_of_one_name_make_two_builds_and_each_is_built_again_in_its_own_place(place):
    put(place, "Aaa.pdf", b"%PDF a")
    put(place, "Bbb.pdf", b"%PDF b")
    s, _ = make(place)
    s.once()
    s.rename("aaa", "The Vorl Hold")
    s.rename("bbb", "The Vorl Hold")
    s.builds.ask("wiki", ["aaa"])
    s.builds.ask("wiki", ["bbb"])
    first, second = (b["id"] for b in s.builds.entries)
    assert first == "the-vorl-hold-wiki" and second != first and second.endswith("-wiki") and len(s.builds.entries) == 2
    s.builds.ask("wiki", ["bbb"], second[: -len("-wiki")])
    s.builds.ask("wiki", ["aaa"], first[: -len("-wiki")])
    assert sorted(b["id"] for b in s.builds.entries) == sorted([first, second]) and len(s.builds.entries) == 2


def stamped(stamp: str, revised: bool = False, pages: int = 6) -> bytes:
    """A real PDF of a few pages, each with a purchaser's line and words of its own."""
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 40), stamp)
        words = "The vorl hides in the fourth wall" if revised and i == 2 else "The vorl hides in the third wall"
        for line in range(6):
            page.insert_text((72, 100 + 20 * line), f"{words}, page {i}, line {line}.")
    return doc.tobytes()


def test_a_copy_with_another_watermark_is_the_same_book_and_either_copy_can_be_deleted(place):
    os = __import__("os")
    (place / "books-in" / "sub").mkdir(parents=True)
    for name, data in (("sub/Vorls.pdf", stamped("Sold to A. Reader #1")), ("Vorls again.pdf", stamped("Sold to B. Other #2")), ("Vorls twin.pdf", None)):
        (place / "books-in" / name).write_bytes(data if data is not None else (place / "books-in" / "sub" / "Vorls.pdf").read_bytes())
        os.utime(place / "books-in" / name, (1e9, 1e9))
    (place / "books-in" / "Vorls revised.pdf").write_bytes(stamped("Sold to A. Reader #1", revised=True))
    os.utime(place / "books-in" / "Vorls revised.pdf", (1e9, 1e9))
    s, _ = make(place, folder_in=place / "books-in", panel_password="w")
    s.once()
    twins = {t[0]: t for t in s.twins}
    assert [b.alias for b in s.books if b.alias] == ["vorls", "vorls-revised"]
    assert twins["Vorls again.pdf"][1:] == ("vorls", "sub/Vorls.pdf", "watermark") and twins["Vorls twin.pdf"][3] == "copy"
    assert "another version of Vorls: 1 of 6 pages differ" in next(b for b in s.books if b.alias == "vorls-revised").notes
    s.keep_copy("Vorls twin.pdf")
    assert "Vorls twin.pdf" in s.control.kept_copies
    with pytest.raises(ValueError):
        s.drop_copy("sub/Vorls.pdf")  # the book's own file is no refused copy
    s.drop_copy("Vorls again.pdf")
    s.drop_copy("Vorls twin.pdf")
    assert not (place / "in" / "Vorls again.pdf").exists() and not (place / "books-in" / "Vorls again.pdf").exists()
    assert not (place / "books-in" / "Vorls twin.pdf").exists() and "Vorls twin.pdf" not in s.control.kept_copies
    assert (place / "books-in" / "sub" / "Vorls.pdf").exists() and (place / "in" / "sub" / "Vorls.pdf").exists()
    s.once()
    assert s.twins == [] and [b.alias for b in s.books if b.alias] == ["vorls", "vorls-revised"]


def test_a_copy_is_not_deleted_when_it_is_no_longer_the_same(place):
    put(place, "Aaa.pdf", b"%PDF one")
    put(place, "Bbb.pdf", b"%PDF one")
    s, _ = make(place)
    s.once()
    assert [t[0] for t in s.twins] == ["Bbb.pdf"]
    (place / "in" / "Bbb.pdf").write_bytes(b"%PDF two")
    with pytest.raises(ValueError, match="no longer the same"):
        s.drop_copy("Bbb.pdf")
    assert (place / "in" / "Bbb.pdf").exists()


def test_the_book_is_its_registered_file_whichever_comes_first_in_the_folder(place):
    put(place, "b/Vorls.pdf", b"%PDF one")
    s, _ = make(place)
    s.once()
    put(place, "a/Vorls.pdf", b"%PDF one")
    s.once()
    assert [b.pdf.relative_to(place / "in").as_posix() for b in s.books] == ["b/Vorls.pdf"] and [t[0] for t in s.twins] == ["a/Vorls.pdf"]


def test_a_build_is_the_running_step_and_says_which_book_of_how_many_it_is_on(place):
    from ttrpg_extract import panel

    put(place, "Aaa.pdf", b"%PDF a")
    put(place, "Bbb.pdf", b"%PDF b")
    s, c = make(place)
    s.once()
    s.builds.ask("wiki", ["aaa", "bbb"], "Lore")
    s.builds.ask("wiki", ["bbb"], "Bee")
    assert [(b["id"], b["place"]) for b in panel.state(s)["builds"]] == [("bee-wiki", 2), ("lore-wiki", 1)]
    seen = []

    def wiki(book):
        log = s._log("_exports", "wiki")
        leave(log, 0, "read", begun=2 if s.now["build"] == "lore-wiki" else 0)
        seen.append(panel.state(s)["now"])
        store.write_json(paths.exports_dir(s.root) / f"{s.now['build']}.json", {"files": [], "books": {}, "checks_clean": True})

    c._wiki = wiki
    s.once()
    assert [(n["build"], n["built"], n["books"]) for n in seen] == [("lore-wiki", (2, 2), ["aaa", "bbb"]), ("bee-wiki", (0, 1), ["bbb"])]
    assert s.now == {} and all(b["place"] is None for b in panel.state(s)["builds"])


def test_a_build_by_its_own_settings_is_held_with_them_and_built_again_by_them(place):
    import re

    from ttrpg_extract import sorting

    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    s.builds.ask("custom", ["aaa"], "Secrets", {"kinds": ["lore"], "readers": ["judge", "spoiler"]})
    one = s.builds.entries[-1]
    assert one["id"] == "secrets-custom" and one["kind"] == "custom" and one["settings"]["readers"] == ["judge", "spoiler"] and one["settings"]["headings"] == "printed"
    s.builds.ask("custom", ["aaa"], "Secrets", sorting.PRESETS["srd"].recipe.settings())
    assert s.builds.entries[-1]["id"] == "secrets-srd" and s.builds.entries[-1]["kind"] == "srd", "the SRD's settings are the SRD"
    s.builds.ask("custom", ["aaa"], "Secrets", {"kinds": ["rule"], "readers": ["anyone"]})
    assert re.fullmatch(r"secrets-[0-9a-f]{6}-custom", s.builds.entries[-1]["id"]), "one name and other settings: a place of its own"
    s.builds.ask("custom", ["aaa"], "Secrets", {"kinds": ["lore"], "readers": ["judge", "spoiler"]})
    assert [b["id"] for b in s.builds.entries] == ["secrets-srd", s.builds.entries[1]["id"], "secrets-custom"], "built again in its own place"
    old = {"id": "old-player", "kind": "player", "books": ["aaa"], "state": "done", "why": "", "files": []}
    assert s.builds.settings_of(old) == sorting.PRESETS["player"].recipe.settings() and s.builds.settings_of({**old, "kind": "wiki"}) is None
    for bad in ({"kinds": ["rule"], "readers": ["anyone"], "unread": True}, {"kinds": []}, None):
        with pytest.raises(ValueError):
            s.builds.ask("custom", ["aaa"], "X", bad)
    run = paths.book_dir(s.root, "aaa") / "sort" / "v" / "r"
    answered(s.root, run, "aaa")
    sent = {}

    def export(book):
        name = c.given[c.given.index("--name") + 1]
        sent[name] = c.given
        store.write_json(paths.exports_dir(s.root) / f"{name}.json", {"files": [], "books": {}, "checks_clean": True})

    c._export = export
    s.once()
    assert all(b["state"] == "done" for b in s.builds.entries) and len(sent) == 3
    held = sent["secrets-custom"]
    assert held[held.index("--kind") + 1] == "custom" and json.loads(held[held.index("--settings") + 1]) == s.builds.entries[-1]["settings"]
    assert "--settings" not in sent["secrets-srd"] and sent["secrets-srd"][sent["secrets-srd"].index("--kind") + 1] == "srd"


def test_rule_snips_wait_for_the_tag_store_and_are_built_with_no_settings(place):
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    s.builds.ask("snips", ["aaa"], "Vaults", {"kinds": ["rule"], "readers": ["anyone"]})
    one = s.builds.entries[-1]
    assert one["id"] == "vaults-snips" and one["settings"] is None and "tag store" in s.builds.unsorted("aaa", "snips")
    sent = []

    def snips(book):
        sent.append(c.given)
        store.write_json(paths.exports_dir(s.root) / "vaults-snips.json", {"files": ["vaults-snips.csv"], "books": {}, "checks_clean": True})

    c._snips = snips
    s.once()
    assert not sent and one["state"] == "waiting" and "tag store" in one["why"]
    home = paths.tagstore_dir(s.root, "aaa")
    home.mkdir(parents=True)
    (home / "tags.jsonl").write_text("", encoding="utf-8")
    s.once()
    assert sent == [["snips", "--book", "aaa", "--name", "vaults-snips"]] and s.builds.entries[-1]["state"] == "done"


def test_a_redacted_build_waits_for_a_stored_redaction_and_says_so(place):
    from ttrpg_extract import sorting

    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    settings = {**sorting.PRESETS["srd"].recipe.settings(), "redact": True}
    assert s.builds.unsorted("aaa", "custom", settings).startswith("it has no stored redaction")
    home = paths.srd_redactions_dir(s.root, "aaa")
    home.mkdir(parents=True)
    (home / "names.json").write_text("{}", encoding="utf-8")
    assert not s.builds.unsorted("aaa", "custom", settings).startswith("it has no stored redaction")
    assert not s.builds.unsorted("aaa", "srd").startswith("it has no stored redaction")


def test_a_build_whose_checks_find_something_is_done_with_its_files_and_says_so(place):
    from ttrpg_extract import sorting

    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    answered(s.root, paths.book_dir(s.root, "aaa") / "sort" / "v" / "m", "aaa")
    paths.srd_redactions_dir(s.root, "aaa").mkdir(parents=True, exist_ok=True)
    (paths.srd_redactions_dir(s.root, "aaa") / "names.json").write_text("{}", encoding="utf-8")
    s.builds.ask("custom", ["aaa"], "Named out", {**sorting.PRESETS["srd"].recipe.settings(), "redact": True})
    asked = []

    def run(book, stage, arguments):
        asked.append(list(arguments))
        store.write_json(paths.exports_dir(s.root) / "named-out-custom.json", {"files": ["named-out-custom.md"], "books": {"aaa": {}}, "checks_clean": False})
        return outcomes.EXIT_GATE

    s.run = run
    s.builds.make()
    one = s.builds.entries[-1]
    assert asked and "--settings" in asked[0] and '"redact": true' in asked[0][asked[0].index("--settings") + 1]
    assert one["state"] == "done" and one["files"] == ["named-out-custom.md"] and one["why"].startswith("a check found something")



def test_a_build_holds_its_layout_and_two_layouts_of_one_name_are_two_builds_with_files_of_their_own(place):
    import re

    from ttrpg_extract import booklayout

    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    s.builds.ask("player", ["aaa"], "Lay")
    plain = s.builds.entries[-1]
    assert plain["id"] == "lay-player" and plain["layout"] == booklayout.PLAIN.settings(), "a preset build laid out plain keeps the id it always had"
    s.builds.ask("player", ["aaa"], "Lay", None, {"design": "book", "art": "kept"})
    styled = s.builds.entries[-1]
    assert re.fullmatch(r"lay-[0-9a-f]{6}-player", styled["id"]) and styled["layout"]["design"] == "book" and len(s.builds.entries) == 2
    assert s.builds.unlaid("aaa", styled["layout"]) == "its pictures are not cropped yet: the source step crops them"
    old = {"id": "old-player", "kind": "player", "books": ["aaa"], "state": "done", "why": "", "files": []}
    assert s.builds.layout_of(old) == booklayout.PLAIN.settings() and s.builds.layout_of({**old, "kind": "wiki"}) is None
    for bad in ({"design": "grand"}, {"columns": 9}, "sideways"):
        with pytest.raises(ValueError):
            s.builds.ask("player", ["aaa"], "X", None, bad)
    (paths.source_dir(s.root, "aaa") / "assets").mkdir(parents=True, exist_ok=True)
    (paths.source_dir(s.root, "aaa") / "assets" / "pictures.json").write_text("{}", encoding="utf-8")
    assert s.builds.unlaid("aaa", styled["layout"]) == ""
    style = paths.stream_dir(s.root, "aaa") / "style.json"
    held = style.read_bytes()
    style.unlink()
    assert s.builds.unlaid("aaa", styled["layout"]) == "its design is not read yet: the stream step reads it"
    style.write_bytes(held)
    assert s.builds.unlaid("aaa", styled["layout"]) == ""
    run = paths.book_dir(s.root, "aaa") / "sort" / "v" / "r"
    answered(s.root, run, "aaa")
    sent = {}

    def export(book):
        name = c.given[c.given.index("--name") + 1]
        sent[name] = c.given
        store.write_json(paths.exports_dir(s.root) / f"{name}.json", {"files": [], "books": {}, "checks_clean": True})

    c._export = export
    s.builds.entries.append({**old, "state": "waiting"})  # asked for before a build held its layout: built plain
    s.once()
    assert all(b["state"] == "done" for b in s.builds.entries) and len(sent) == 3
    assert "--layout" not in sent["lay-player"] and "--layout" not in sent["old-player"] and "--pdfs" not in sent["lay-player"]
    given = sent[styled["id"]]
    assert json.loads(given[given.index("--layout") + 1]) == styled["layout"]
    assert json.loads(given[given.index("--pdfs") + 1]) == {"aaa": str(place / "in" / "Aaa.pdf")}, "the book's own file, the one stream and source ran on"
    s.builds.entries.append({**old, "id": "bad-player", "state": "waiting", "layout": {"design": "grand"}})
    s.once()
    assert s.builds.entries[-1]["state"] == "stopped" and "its settings" in s.builds.entries[-1]["why"]


def test_a_preview_runs_a_command_of_its_own_and_queues_nothing_for_a_book_not_ready(place):
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    asked_before = (list(s.control.first), set(s.control.include) if hasattr(s.control, "include") else None)
    with pytest.raises(ValueError, match="aaa|Aaa"):
        s.builds.preview("aaa", "player", None, {"design": "book"})
    assert (list(s.control.first), set(s.control.include) if hasattr(s.control, "include") else None) == asked_before, "a preview asks the queue for nothing"
    with pytest.raises(ValueError, match="TiddlyWiki"):
        s.builds.preview("aaa", "wiki")
    run = paths.book_dir(s.root, "aaa") / "sort" / "v" / "r"
    answered(s.root, run, "aaa")
    shown = []

    def show(book, arguments):
        shown.append(arguments)
        home = paths.srd_dir(s.root, book) / "preview" / builds.PREVIEW_NAME
        home.mkdir(parents=True, exist_ok=True)
        store.write_json(home / "preview.json", {"pages": ["page-1.png"], "sources": [None], "why_no_source": "no PDF was given", "nodes": 4, "of": 9, "clean": True, "seconds": 0.5})
        return service.EXIT_OK

    s.show = show
    seen = s.builds.preview("aaa", "srd")
    assert seen["pages"][0].startswith("/files/aaa/srd/preview/build-tab/page-1.png?v=") and seen["sources"] == [None] and seen["nodes"] == 4
    given = shown[-1]
    assert given[:2] == ["preview", "--book"] and json.loads(given[given.index("--layout") + 1])["design"] == "plain" and json.loads(given[given.index("--pdfs") + 1]) == {"aaa": str(place / "in" / "Aaa.pdf")}
    assert s.process is None, "the step's own slot, which Stop ends, is not the preview's"
    s.show = lambda book, arguments: None
    with pytest.raises(ValueError):
        s.builds.preview("aaa", "srd")


def test_a_redacted_build_is_markdown_only_so_it_is_held_plain_and_has_no_preview(place):
    from ttrpg_extract import booklayout, sorting

    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    redacted = {**sorting.PRESETS["srd"].recipe.settings(), "redact": True}
    s.builds.ask("custom", ["aaa"], "Hidden", redacted, {"design": "book", "art": "kept"})
    assert s.builds.entries[-1]["layout"] == booklayout.PLAIN.settings(), "the stored redactions are applied to Markdown only, which has no layout"
    with pytest.raises(ValueError, match="Markdown only"):
        s.builds.preview("aaa", "custom", redacted, {"design": "book"})
    with pytest.raises(ValueError, match="no pages to preview"):
        s.builds.preview("aaa", "snips")
    s.builds.ask("snips", ["aaa"], "Snips", None, {"design": "book"})
    assert s.builds.entries[-1]["layout"] is None and s.builds.layout_of(s.builds.entries[-1]) is None, "the rule snips are no version and have no layout"


def test_a_name_holds_its_settings_and_how_they_are_laid_out(place):
    from ttrpg_extract import booklayout, sorting

    s, c = make(place)
    srd = sorting.PRESETS["srd"].recipe.settings()
    s.builds.save("Fighter", {**srd, "subjects": ["fighter"]}, {"design": "book", "art": "kept"})
    assert store.read_json(s.builds.saved_path)["Fighter"] == {"settings": {**srd, "subjects": ["fighter"]}, "layout": {"design": "book", "art": "kept", "furniture": True, "columns": None}}
    s.builds.save("Hidden", {**srd, "redact": True}, {"design": "book"})
    assert s.builds.saved["Hidden"]["layout"] == booklayout.PLAIN.settings(), "the stored redactions are Markdown only"
    with pytest.raises(ValueError):
        s.builds.save("Odd", srd, {"design": "scroll"})
    assert "Odd" not in s.builds.saved
    store.write_json(s.builds.saved_path, {"Before": srd})  # a name saved before it held a layout
    again, _ = make(place)
    assert again.builds.saved["Before"] == {"settings": srd, "layout": booklayout.PLAIN.settings()}


def test_corrections_wait_for_the_pages_drawn_from_this_profile_need_no_outline_and_read_every_block(place):
    put(place)
    s, c = asking(place, fixes_model=MODEL)
    s.once()
    alias = s.books[0].alias
    assert "fixes" not in stages(c) and "no fixes: it waits for the page images" in s.books[0].notes
    s.once()
    assert stages(c).count("fixes") == 1 and "--read-all" in c.sent["fixes"] and "--all" in c.sent["fixes"]
    assert s.purse.held(alias) > 0, "its money is counted"
    assert "fixes-collect" in stages(c) and s.answers["fixes"] == [1, 0]
    c.calls.clear()
    s.once()
    assert "fixes" not in stages(c), "an answered book is not asked again"


def test_several_tasks_at_one_model_change_nothing_when_one_is_refused_and_keep_answers_unless_asked_again(place):
    put(place)
    s, c = asking(place, tag_model=MODEL)
    s.once()
    s.once()
    alias = s.books[0].alias
    assert s.has_answer(alias, "tag") and not s.has_answer(alias, "parts")
    with pytest.raises(ValueError, match="no such task"):
        s.tasks([alias], ["parts", "poems"], MODEL)
    assert alias not in s.control.picks
    s.tasks([alias], ["tag", "parts"], MODEL, again=False)
    assert s.control.picks[alias] == {"tag": MODEL, "parts": MODEL} and s.control.redo.get(alias) == ["parts"]
    assert s.estimate([alias], ["tag"], MODEL, again=False)["kept"] == 1
    s.tasks([alias], ["tag"], MODEL)
    assert "tag" in s.control.redo[alias]


def test_the_most_a_batch_could_cost_counts_its_pictures():
    purse = service.Purse.__new__(service.Purse)
    purse.settings = service.Settings(prices={MODEL: (1.0, 5.0)})
    plain = purse.at_most(MODEL, {"total_chars": 2000, "requests": 1}, 100)
    assert purse.at_most(MODEL, {"total_chars": 2000, "requests": 1, "image_tokens": 1500}, 100) == pytest.approx(plain + 1500 / 1e6)


def crops_record(s, alias, files=True, profile=True):
    """What `source` writes beside the crops of a book's pictures, as the service reads it."""
    from ttrpg_extract import pictures

    record = paths.source_dir(s.root, alias) / "assets" / pictures.RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    held = {"#/pictures/0": {"file": "assets/pictures/0.png"} if files else {"file": None, "why": "no crop"}}
    store.write_json(record, {"extraction": "x", **({"profile": "p"} if profile else {}), "pictures": held})


def test_pictures_wait_for_crops_naming_a_profile_and_the_ocr_need_no_outline_and_read_every_block(place):
    put(place)
    s, c = asking(place, depicts_model=MODEL)
    s.once()
    alias = s.books[0].alias
    assert "depicts" not in stages(c) and "no depicts: it waits for the crops of its pictures, cut with the PDF" in s.books[0].notes
    crops_record(s, alias, profile=False)
    assert s._depicts_lack(alias) == "the crops of its pictures, cut with the PDF", "a record that names no profile may be older than a ruling"
    crops_record(s, alias)
    assert s._depicts_lack(alias) == ""
    s.once()
    assert stages(c).count("depicts") == 1 and "--read-all" in c.sent["depicts"] and "--all" in c.sent["depicts"]
    assert "depicts-collect" in stages(c) and s.has_answer(alias, "depicts")


def test_pictures_wait_for_the_ocr_and_say_so_when_the_settings_turn_it_off(place):
    put(place)
    s, c = asking(place, ocr=False)
    s.once()
    alias = s.books[0].alias
    crops_record(s, alias)
    assert s._depicts_lack(alias) == "the OCR, which the settings turn off"


def test_a_book_with_no_crop_has_no_picture_to_ask_and_its_step_stands_done(place):
    from ttrpg_extract import panel

    put(place)
    s, c = asking(place, depicts_model=MODEL)
    s.once()
    alias = s.books[0].alias
    crops_record(s, alias, files=False)
    assert s.no_pictures(alias)
    c.calls.clear()
    s.once()
    assert "depicts" not in stages(c) and not any(n.startswith("no depicts") for n in s.books[0].notes)
    assert panel.steps(s, alias, {})[0]["depicts"] == ["done", "no picture to ask"]


def test_corrections_wait_again_when_the_profile_is_newer_than_the_pages_drawn(place):
    import os

    put(place)
    s, c = asking(place)
    s.once()
    alias = s.books[0].alias
    assert s._fixes_lack(alias) == ""
    profile = paths.profile_path(s.root, alias)
    later = os.path.getmtime(profile) + 60
    os.utime(profile, (later, later))
    assert s._fixes_lack(alias) == "the page images", "a picture painted with older furniture is not sent"


def test_a_source_drawn_before_its_pictures_kept_a_record_is_drawn_again_once(place):
    put(place)
    s, c = asking(place)
    s.once()
    alias = s.books[0].alias
    paths.source_audit_record(s.root, alias).unlink()
    c.calls.clear()
    s.once()
    s.once()
    assert stages(c).count("source") == 1
    paths.source_audit_record(s.root, alias).write_text("{}")  # drawn before its crops' record named a profile (D153)
    c.calls.clear()
    s.once()
    s.once()
    assert stages(c).count("source") == 1


def titled_pdf(title: str) -> bytes:
    """One empty page, and a title in the file's metadata."""
    made = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>", b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>", b"<< /Title (%s) >>" % title.encode()]
    out, at = b"%PDF-1.5\n", []
    for n, body in enumerate(made, 1):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(made) + 1) + b"".join(b"%010d 00000 n \n" % x for x in at)
    return out + b"trailer\n<< /Size %d /Root 1 0 R /Info 4 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(made) + 1, table)


def test_a_new_book_is_named_by_its_pdfs_title_before_any_stage_runs(place):
    put(place, "vorl_scan_final.pdf", titled_pdf("VH 12 The Tumbling Vorl"))
    s, commands = make(place)
    s.control.paused = True
    s.once()
    book = next(b for b in s.books if b.alias)
    assert not commands.calls and not paths.stream_dir(s.root, book.alias).exists()
    assert s.title(book) == "VH 12 The Tumbling Vorl" and s.suggested_code(book) == "VH12"
    assert naming.named(s.root, book.alias) == "VH 12 The Tumbling Vorl"
    # A book registered before titles were kept is given its title on the next pass.
    del s.register.entry(book.alias)["title"]
    s.register._save()
    s, _ = make(place)
    s.control.paused = True
    s.once()
    book = next(b for b in s.books if b.alias)
    assert s.title(book) == "VH 12 The Tumbling Vorl" and s.register.entry(book.alias)["title"] == "VH 12 The Tumbling Vorl"


def test_a_file_whose_title_cannot_be_read_is_named_by_its_file(place):
    put(place, "Vorl_Hold.pdf", b"%PDF not a pdf")
    s, _ = make(place)
    s.control.paused = True
    s.once()
    book = next(b for b in s.books if b.alias)
    assert s.title(book) == "Vorl Hold" and s.register.entry(book.alias)["title"] == ""


def test_answers_that_cannot_be_used_stop_their_step_with_the_reason_and_are_not_asked_again_by_themselves(place):
    from ttrpg_extract import panel

    s, c = outlined(place, parts_model=MODEL)
    alias = s.books[0].alias
    run = c._folder(alias)
    assert s.has_answer(alias, "outline") and s.unusable(alias, "outline") == ""
    store.write_json(run / "batch.json", {**store.read_json(run / "batch.json"), "extraction": "another"})
    assert s.unusable(alias, "outline") == "made from another extraction" and not s.has_answer(alias, "outline")
    table = panel.steps(s, alias, {})[0]
    assert table["outline"][0] == "stopped" and "made from another extraction" in table["outline"][1]
    assert any("made from another extraction" in why for why in table["stuck"][panel.MODEL])
    s.once()
    assert "outline" not in stages(c) and "parts" not in stages(c), "nothing is asked, and nothing goes by it"
    assert "the one stored cannot be used: made from another extraction" in " ".join(s.books[0].notes)
    # Another run that can be used, beside it, is enough.
    answered(s.root, run.parent / "second", alias)
    assert s.has_answer(alias, "outline") and panel.steps(s, alias, {})[0]["outline"][0] == "done"


def test_a_build_stopped_by_a_person_does_not_count_against_the_step_after_it(place):
    put(place, "Aaa.pdf", b"%PDF a")
    s, c = make(place)
    s.once()
    s.builds.ask("wiki", ["aaa"], "Lore")
    real = s.run

    def run(book, stage, arguments):
        s.cutting = True
        return -15

    s.run = run
    s.builds.make()
    s.run = real
    assert s.builds.entries[0]["why"].startswith("stopped by you") and not s.cutting and s.now == {}
    c.fail["stream"] = (2, "REFUSED: no style")
    s.control.again.add("aaa")
    assert not s.do(s.books[0], "stream", ["stream"], 1) and s.failed("aaa")["stream"]["why"] == "REFUSED: no style"
