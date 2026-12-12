import pytest

from ttrpg_extract import paths


def test_data_dir_refuses_a_path_inside_the_repository():
    with pytest.raises(paths.DataDirError):
        paths.data_dir(paths.REPO_ROOT / "data")
    with pytest.raises(paths.DataDirError):
        paths.data_dir(paths.REPO_ROOT)


def test_data_dir_has_no_default(monkeypatch):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    with pytest.raises(paths.DataDirError):
        paths.data_dir()


def test_data_dir_accepts_an_outside_path(tmp_path, monkeypatch):
    assert paths.data_dir(tmp_path) == tmp_path.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.data_dir() == tmp_path.resolve()


def test_data_dir_resolves_dot_dot_before_checking():
    with pytest.raises(paths.DataDirError):
        paths.data_dir(paths.REPO_ROOT / "src" / ".." / "out")
    outside = paths.data_dir(paths.REPO_ROOT / ".." / "somewhere-else")
    assert outside == (paths.REPO_ROOT.parent / "somewhere-else").resolve()


@pytest.mark.parametrize("alias", ["rr", "bta-2e", "ax1_sakkara"])
def test_alias_accepts_slugs(alias):
    assert paths.check_alias(alias) == alias


@pytest.mark.parametrize("alias", ["", "RR", "../rr", "a/b", "rr.json", "-rr"])
def test_alias_refuses_anything_that_could_leave_the_book_dir(alias):
    with pytest.raises(ValueError):
        paths.check_alias(alias)


def test_layout_is_one_directory_per_book(tmp_path):
    assert paths.blocks_path(tmp_path, "rr") == tmp_path / "rr" / "blocks.json"
    assert paths.tags_dir(tmp_path, "rr", "v1") == tmp_path / "rr" / "tags" / "v1"
    assert paths.index_dir(tmp_path, "rr") == tmp_path / "rr" / "index"


def test_a_book_directory_inside_the_repository_is_refused(tmp_path):
    # The data directory is the repository's parent and the alias is the
    # repository's own folder name: each passes alone, together they do not.
    repo = tmp_path / "work" / "the-repo"
    repo.mkdir(parents=True)
    root = paths.data_dir(tmp_path / "work", repo_root=repo)
    with pytest.raises(paths.DataDirError):
        paths.book_dir(root, "the-repo", repo_root=repo)
    assert paths.book_dir(root, "rr", repo_root=repo) == root / "rr"


def test_the_repository_is_recognised_under_another_name(tmp_path):
    # One directory, two names: compared by file identity, not by spelling.
    import os

    repo = tmp_path / "the-repo"
    (repo / "data").mkdir(parents=True)
    link = tmp_path / "alias"
    try:
        os.symlink(repo, link, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create a directory link here")
    assert paths._in_repo(link / "data", repo)
    assert paths._in_repo(link / "not-made-yet" / "deeper", repo)
    assert not paths._in_repo(tmp_path / "elsewhere", repo)



def test_key_file_defaults_to_the_home_folder(monkeypatch, tmp_path):
    monkeypatch.delenv(paths.KEY_FILE_ENV)
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.key_file() == tmp_path / ".ttrpg-extract" / "anthropic-api-key.txt"


def test_key_file_is_named_by_the_environment_or_the_caller(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.KEY_FILE_ENV, str(tmp_path / "env.txt"))
    assert paths.key_file() == tmp_path / "env.txt"
    assert paths.key_file(tmp_path / "given.txt") == tmp_path / "given.txt"


def test_an_absent_or_empty_key_file_holds_no_key(tmp_path):
    assert paths.read_api_key(tmp_path / "absent.txt") is None
    empty = tmp_path / "empty.txt"
    empty.write_text("\n# paste the key on the next line\n   \n", encoding="utf-8")
    assert paths.read_api_key(empty) is None


def test_the_key_is_the_first_line_that_is_not_blank_or_a_comment(tmp_path):
    held = tmp_path / "key.txt"
    held.write_text("﻿# synthetic\n\n  not-a-real-key-1  \nnot-a-real-key-2\n", encoding="utf-8")
    assert paths.read_api_key(held) == "not-a-real-key-1"


def test_a_key_file_inside_the_repository_is_refused_unread(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    held = repo / "key.txt"
    held.write_text("not-a-real-key", encoding="utf-8")
    with pytest.raises(paths.KeyFileError) as caught:
        paths.read_api_key(held, repo_root=repo)
    assert "not-a-real-key" not in str(caught.value)
