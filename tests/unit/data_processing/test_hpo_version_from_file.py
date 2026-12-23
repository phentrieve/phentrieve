"""The recorded HPO release must be the one inside hp.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from phentrieve.data_processing import hpo_parser
from phentrieve.data_processing.hpo_database import HPODatabase

pytestmark = pytest.mark.unit

_RELEASES = "http://purl.obolibrary.org/obo/hp/releases"


def _hp_json(version: str | None) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "nodes": [
            {"id": "HP:0000001", "lbl": "All"},
            {"id": "HP:0000118", "lbl": "Phenotypic abnormality"},
        ],
        "edges": [{"sub": "HP:0000118", "pred": "is_a", "obj": "HP:0000001"}],
    }
    if version:
        graph["meta"] = {"version": f"{_RELEASES}/{version}/hp.json"}
    return {"graphs": [graph]}


class Data:
    """A data directory plus a fake HPO download server."""

    def __init__(self, root: Path) -> None:
        self.hp_json = root / "hp.json"
        self.database = root / "hpo_data.db"
        self.latest = "v2026-09-01"
        self.offline = False
        self.downloads: list[str] = []

    def install(self, version: str | None) -> None:
        self.hp_json.write_text(json.dumps(_hp_json(version)))

    def prepare(self, **kwargs: Any) -> tuple[bool, str | None, str | None]:
        return hpo_parser.prepare_hpo_data(
            hpo_file_path=self.hp_json, db_path=self.database, **kwargs
        )

    def recorded(self, key: str) -> str | None:
        with HPODatabase(self.database) as db:
            return db.get_metadata(key)

    def _get_latest(self) -> str:
        if self.offline:
            raise RuntimeError("Failed to fetch latest HPO version from GitHub")
        return self.latest

    def _download(self, path: Path, version: str, expected_sha256: str | None) -> bool:
        self.downloads.append(version)
        if self.offline:
            return False
        self.install(version.removeprefix("v"))
        return True


@pytest.fixture
def data(tmp_path, monkeypatch) -> Data:
    fake = Data(tmp_path)
    monkeypatch.setattr(hpo_parser, "get_latest_hpo_version", fake._get_latest)
    monkeypatch.setattr(hpo_parser, "download_hpo_json", fake._download)
    monkeypatch.setattr(hpo_parser, "HPO_VERSION", "latest")
    return fake


def test_local_file_is_recorded_as_what_it_is_and_needs_no_network(data):
    data.install("2025-03-03")
    data.offline = True

    success, error, version = data.prepare()

    assert success, error
    assert version == data.recorded("hpo_version") == "v2025-03-03"
    assert data.recorded("hpo_release_date") == "2025-03-03"
    assert "v2025-03-03" in (data.recorded("hpo_source_url") or "")
    assert data.downloads == []


def test_configured_version_does_not_relabel_an_installed_file(data, monkeypatch):
    monkeypatch.setattr(hpo_parser, "HPO_VERSION", "v2026-09-01")
    data.install("2025-03-03")

    assert data.prepare()[2] == "v2025-03-03"
    assert data.downloads == []


def test_configured_version_is_downloaded_when_no_file_exists(data, monkeypatch):
    monkeypatch.setattr(hpo_parser, "HPO_VERSION", "v2025-11-24")
    assert data.prepare()[2] == "v2025-11-24"
    assert data.downloads == ["v2025-11-24"]


@pytest.mark.parametrize("requested", ["v2025-11-24", "latest"])
def test_requesting_another_version_replaces_the_file(data, requested):
    data.install("2025-03-03")

    success, error, version = data.prepare(hpo_version=requested)

    assert success, error
    expected = data.latest if requested == "latest" else requested
    assert version == data.recorded("hpo_version") == expected
    assert data.downloads == [expected]


@pytest.mark.parametrize("requested", ["v2025-03-03", "2025-03-03"])
def test_requesting_the_installed_version_does_not_download(data, requested):
    data.install("2025-03-03")
    data.offline = True
    assert data.prepare(hpo_version=requested)[2] == "v2025-03-03"
    assert data.downloads == []


@pytest.mark.parametrize("requested", ["v2025-11-24", "latest"])
def test_failed_switch_keeps_the_installed_data(data, requested):
    data.install("2025-03-03")
    data.prepare()
    before = data.hp_json.read_bytes()
    data.offline = True

    success, error, _ = data.prepare(hpo_version=requested)

    assert not success
    assert error
    assert data.hp_json.read_bytes() == before
    assert data.recorded("hpo_version") == "v2025-03-03"


def test_file_without_version_must_be_named(data):
    data.install(None)

    success, error, _ = data.prepare()
    assert not success
    assert "--hpo-version" in (error or "")

    assert data.prepare(hpo_version="v2025-03-03")[2] == "v2025-03-03"
    assert data.downloads == []


def test_force_downloads_again(data):
    data.install("2025-03-03")
    assert data.prepare(force_update=True)[2] == data.latest


def test_corrupt_file_gives_a_clear_error(data):
    data.hp_json.write_text("{not json")
    success, error, _ = data.prepare()
    assert not success
    assert "--force" in (error or "")


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"version": f"{_RELEASES}/2025-11-24/hp.json"}, "v2025-11-24"),
        (
            {
                "basicPropertyValues": [
                    {
                        "pred": "http://www.w3.org/2002/07/owl#versionInfo",
                        "val": "2025-11-24",
                    }
                ]
            },
            "v2025-11-24",
        ),
        ({"version": "unknown"}, None),
        (None, None),
    ],
)
def test_read_hpo_json_version(meta, expected):
    assert hpo_parser.read_hpo_json_version({"graphs": [{"meta": meta}]}) == expected


@pytest.mark.parametrize("content", [{}, {"graphs": []}, {"graphs": ["x"]}])
def test_read_hpo_json_version_without_graph(content):
    assert hpo_parser.read_hpo_json_version(content) is None


def test_alias_map_does_not_hide_database_errors(tmp_path, monkeypatch):
    """A missing table means "old database"; anything else is a real problem."""
    import sqlite3

    with HPODatabase(tmp_path / "old.db") as old:
        with old._connection_scope() as connection:
            connection.execute("CREATE TABLE other (x)")
        assert old.load_alias_map() == {}

        def locked():
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(old, "_connection_scope", locked)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            old.load_alias_map()
