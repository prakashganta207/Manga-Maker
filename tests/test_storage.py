import os

import pytest

from adapters.mock import MemoryStorage
from adapters.storage import files
from adapters.storage.files import FileStorage
from core.domain import Chapter, Page, Panel, Series, ShotType, Stage


def tree() -> Series:
    panel = Panel(number=1, shot=ShotType.wide, characters=["Kenji"])
    chapter = Chapter(story="…", pages=[Page(number=1, panels=[panel])])
    return Series(id="s1", title="Courier – 配達", chapters=[chapter], done=[Stage.write_beats])


@pytest.fixture(params=["memory", "files"])
def storage(request, tmp_path):
    return MemoryStorage() if request.param == "memory" else FileStorage(tmp_path)


def test_the_tree_survives_saving(storage):
    storage.save(tree())
    assert storage.load("s1") == tree()
    assert storage.list() == ["s1"]
    assert storage.load("nope") is None


def test_files(storage):
    name = storage.write("s1", "panels/a.png", b"data")
    assert storage.read("s1", name) == b"data"


@pytest.mark.parametrize("series_id,name", [("s1", "../../evil.txt"), ("..", "x"), ("s1", "/etc/passwd")])
def test_names_cannot_escape_the_project_folder(tmp_path, series_id, name):
    with pytest.raises(ValueError):
        FileStorage(tmp_path / "out").write(series_id, name, b"")


def test_replace_retries_when_windows_says_access_denied(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError("Access is denied")
        real(a, b)

    monkeypatch.setattr(files.os, "replace", flaky)
    storage = FileStorage(tmp_path)
    storage.save(tree())
    assert len(calls) == 3 and storage.load("s1") == tree()


def test_index_is_rebuilt_from_folders(tmp_path):
    FileStorage(tmp_path).save(tree())
    (tmp_path / "index.sqlite").unlink()
    assert FileStorage(tmp_path).list() == ["s1"]
