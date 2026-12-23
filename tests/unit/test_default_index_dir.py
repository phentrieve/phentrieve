"""Where indexes are looked for when nothing is configured."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pytest

from phentrieve import utils

pytestmark = pytest.mark.unit


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    for name in (
        "PHENTRIEVE_INDEX_DIR",
        "PHENTRIEVE_DATA_DIR",
        "PHENTRIEVE_DATA_ROOT_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(utils, "get_user_config_dir", lambda: tmp_path)
    monkeypatch.setattr(utils, "load_user_config", dict)
    utils._warn_legacy_index_dir.cache_clear()
    return tmp_path


def _index(index_dir: Path, *names: str) -> Path:
    index_dir.mkdir(parents=True)
    connection = sqlite3.connect(index_dir / "chroma.sqlite3")
    connection.execute("CREATE TABLE collections (name TEXT)")
    connection.executemany("INSERT INTO collections VALUES (?)", [(n,) for n in names])
    connection.commit()
    connection.close()
    return index_dir


def test_default_is_where_bundles_are_installed(home):
    assert utils.get_default_index_dir() == utils.get_default_data_dir() / "indexes"


def test_configured_data_dir_moves_the_indexes_too(home, monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "load_user_config", lambda: {"data_dir": str(tmp_path)})
    assert utils.get_default_index_dir() == tmp_path / "indexes"


def test_existing_index_at_the_old_location_keeps_working(home, caplog):
    legacy = _index(home / "hpo_chroma_index", "a")

    with caplog.at_level(logging.WARNING):
        assert utils.get_default_index_dir() == legacy
        assert utils.get_default_index_dir("a") == legacy

    assert len([r for r in caplog.records if "old default" in r.message]) == 1


def test_directory_that_holds_the_collection_wins(home):
    legacy = _index(home / "hpo_chroma_index", "old", "both")
    current = _index(home / "data" / "indexes", "new", "both")

    assert utils.get_default_index_dir("old") == legacy
    assert utils.get_default_index_dir("new") == current
    assert utils.get_default_index_dir("both") == current
    assert utils.get_default_index_dir("neither") == current


def test_old_directory_without_collections_is_ignored(home, caplog):
    """Failed queries of earlier versions left an empty database behind."""
    current = home / "data" / "indexes"
    (home / "hpo_chroma_index").mkdir()
    assert utils.get_default_index_dir() == current
    (home / "hpo_chroma_index").rmdir()

    _index(home / "hpo_chroma_index")
    assert utils.get_default_index_dir() == current
    assert utils.get_default_index_dir("a") == current
    assert caplog.records == []


def test_current_directory_wins_when_no_collection_is_named(home):
    legacy = _index(home / "hpo_chroma_index", "old")
    current = _index(home / "data" / "indexes")
    assert utils.get_default_index_dir() == legacy
    _index(home / "data2", "new").rename(current / "x")
    (current / "chroma.sqlite3").write_bytes(
        (current / "x" / "chroma.sqlite3").read_bytes()
    )
    assert utils.get_default_index_dir() == current


def test_index_in_use_counts_as_installed(home, monkeypatch):
    def locked(index_dir):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(utils, "list_index_collections", locked)
    assert utils.get_default_index_dir("a") == home / "data" / "indexes"


def test_new_indexes_are_never_built_in_the_old_directory(home):
    _index(home / "hpo_chroma_index", "old")
    assert utils.get_build_index_dir() == home / "data" / "indexes"


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize(
    ("legacy", "current", "expected"),
    [
        ((), (), None),
        (("m",), ("m_multi",), None),
        ((), ("m",), False),
        ((), ("m_multi",), True),
        (("m",), (), False),
        (("m",), ("other_multi",), False),
        (("m_multi",), ("other",), True),
    ],
)
def test_index_type_follows_what_is_installed(
    home, monkeypatch, default, legacy, current, expected
):
    """``expected=None``: both types or none are installed, so the default counts."""
    monkeypatch.setattr(utils, "generate_collection_name", lambda model: model)
    _index(home / "hpo_chroma_index", *legacy)
    _index(home / "data" / "indexes", *current)
    chosen = utils.select_installed_index_type("m", default)
    assert chosen is (default if expected is None else expected)


def test_environment_overrides_the_old_location(home, monkeypatch, tmp_path):
    _index(home / "hpo_chroma_index", "a")
    monkeypatch.setenv("PHENTRIEVE_INDEX_DIR", str(tmp_path / "x"))
    assert utils.get_default_index_dir("a") == tmp_path / "x"


def test_listing_collections(tmp_path):
    assert utils.list_index_collections(tmp_path / "missing") == set()
    index_dir = _index(tmp_path / "i", "a", "b")
    (index_dir / "c.vectors.npy").touch()
    assert utils.list_index_collections(index_dir) == {"a", "b", "c"}
    (index_dir / "chroma.sqlite3").write_bytes(b"not a database, just some bytes")
    assert utils.list_index_collections(index_dir) == {"c"}
