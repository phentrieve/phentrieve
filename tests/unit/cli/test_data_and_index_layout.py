"""``data`` and ``index`` commands agree on directories, index type and manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR
from phentrieve.data_processing.bundle_downloader import BundleAsset
from phentrieve.data_processing.bundle_manifest import (
    BundleInstallError,
    BundleManifest,
    EmbeddingModelInfo,
)
from phentrieve.data_processing.bundle_packager import _open_client
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.utils import generate_collection_name

pytestmark = pytest.mark.unit

DOWNLOADER = "phentrieve.data_processing.bundle_downloader"
COLLECTION = generate_collection_name(DEFAULT_MODEL)


@pytest.fixture
def run(tmp_path, monkeypatch):
    from phentrieve.cli import app
    from phentrieve.config import _load_yaml_config
    from phentrieve.utils import load_user_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHENTRIEVE_DATA_ROOT_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("PHENTRIEVE_INDEX_DIR", raising=False)
    monkeypatch.delenv("PHENTRIEVE_DATA_DIR", raising=False)
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()
    yield lambda *args: CliRunner().invoke(app, list(args))
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()


def _database(data_dir: Path, version: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with HPODatabase(data_dir / "hpo_data.db") as db:
        db.initialize_schema()
        db.set_metadata("hpo_version", version)


def _fake_build(**kwargs: Any) -> bool:
    """Stand-in for the index build: creates the collection it was asked for."""
    from phentrieve.utils import get_default_index_dir, resolve_data_path

    index_dir = resolve_data_path(
        kwargs["index_dir_override"], "index_dir", get_default_index_dir
    )
    multi = kwargs["multi_vector"]
    client = _open_client(index_dir)
    client.create_collection(
        f"{COLLECTION}_multi" if multi else COLLECTION,
        metadata={
            "model": DEFAULT_MODEL,
            "index_type": "multi_vector" if multi else "single_vector",
            "dimension": 2,
        },
    ).add(ids=["1"], embeddings=[[1.0, 0.0]])
    client.close()
    return True


@pytest.fixture
def _build(monkeypatch):
    monkeypatch.setattr(
        "phentrieve.indexing.chromadb_orchestrator.orchestrate_index_building",
        _fake_build,
    )


@pytest.mark.usefixtures("_build")
class TestLocalBuild:
    def test_index_build_writes_the_manifest_docker_reads(self, run, tmp_path):
        _database(tmp_path / "data", "v2026-09-01")

        result = run("index", "build")

        assert result.exit_code == 0, result.output
        manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
        assert manifest["hpo_version"] == "v2026-09-01"
        assert manifest["model"]["name"] == DEFAULT_MODEL
        assert manifest["model"]["multi_vector"] is DEFAULT_MULTI_VECTOR
        assert "Warning" not in result.stderr

    def test_index_elsewhere_is_not_described_but_warned_about(self, run, tmp_path):
        _database(tmp_path / "data", "v2026-09-01")

        result = run("index", "build", "--index-dir", str(tmp_path / "other"))

        assert result.exit_code == 0, result.output
        assert not (tmp_path / "data" / "manifest.json").exists()
        assert "PHENTRIEVE_INDEX_DIR" in result.stderr

    @pytest.mark.parametrize(
        ("new_version", "warns"), [("v2026-09-01", False), ("v2026-12-01", True)]
    )
    def test_prepare_warns_when_the_index_is_outdated(
        self, run, tmp_path, monkeypatch, new_version, warns
    ):
        _database(tmp_path / "data", "v2026-09-01")
        run("index", "build")

        def prepare(**kwargs: Any) -> bool:
            _database(tmp_path / "data", new_version)
            return True

        monkeypatch.setattr(
            "phentrieve.data_processing.hpo_parser.orchestrate_hpo_preparation",
            prepare,
        )
        result = run("data", "prepare")

        assert result.exit_code == 0, result.output
        assert ("Rebuild it" in result.stderr) is warns

    @pytest.mark.parametrize("multi_vector", [True, False])
    def test_status_shows_the_directory_queries_read(
        self, run, tmp_path, monkeypatch, multi_vector
    ):
        """One index type in the old default directory, the other model elsewhere."""
        monkeypatch.delenv("PHENTRIEVE_DATA_ROOT_DIR")
        monkeypatch.setenv("HOME", str(tmp_path))
        legacy = tmp_path / ".phentrieve" / "hpo_chroma_index"
        legacy.mkdir(parents=True)
        name = f"{COLLECTION}_multi" if multi_vector else COLLECTION
        for index_dir, collection in (
            (legacy, name),
            (tmp_path / ".phentrieve" / "data" / "indexes", "another_model"),
        ):
            index_dir.mkdir(parents=True, exist_ok=True)
            client = _open_client(index_dir)
            client.create_collection(collection)
            client.close()

        result = run("data", "status")

        assert result.exit_code == 0, result.output
        assert f"Index directory: {legacy}\n" in result.stdout
        assert f"• {name}\n" in result.stdout

    def test_status_and_bundle_list_name_the_collection(self, run, tmp_path):
        _database(tmp_path / "data", "v2026-09-01")
        run("index", "build", "--no-multi-vector")

        status = run("data", "status", "--data-dir", str(tmp_path / "data"))
        listed = run("data", "bundle", "list")

        assert f"• {COLLECTION}\n" in status.stdout
        assert "chroma.sqlite3" not in status.stdout
        assert "biolord (single-vector)" in listed.stdout


class TestDownload:
    @pytest.fixture
    def published(self, mocker):
        """Pretend that bundles of the given index types were released."""

        def publish(*multi_vector: bool):
            mocker.patch(
                f"{DOWNLOADER}.find_bundle",
                side_effect=lambda **kwargs: (
                    BundleAsset("bundle", "https://example.test", 1)
                    if kwargs["multi_vector"] in multi_vector
                    else None
                ),
            )
            return mocker.patch(
                f"{DOWNLOADER}.download_and_extract_bundle",
                side_effect=lambda **kwargs: BundleManifest(
                    hpo_version="v2026-09-01",
                    model=EmbeddingModelInfo.from_model_name(
                        DEFAULT_MODEL, 768, multi_vector=kwargs["multi_vector"]
                    ),
                ),
            )

        return publish

    def test_default_is_the_index_type_queries_read(self, run, published):
        install = published(True, False)
        result = run("data", "download")
        assert result.exit_code == 0, result.output
        assert install.call_args.kwargs["multi_vector"] is DEFAULT_MULTI_VECTOR
        assert "Warning" not in result.stderr

    def test_falls_back_to_the_published_type(self, run, published):
        install = published(not DEFAULT_MULTI_VECTOR)
        assert run("data", "download").exit_code == 0
        assert install.call_args.kwargs["multi_vector"] is not DEFAULT_MULTI_VECTOR

    def test_explicit_type_is_not_replaced(self, run, published):
        install = published(True)
        assert run("data", "download", "--no-multi-vector").exit_code == 1
        install.assert_not_called()

    def test_refusal_is_explained(self, run, published):
        install = published(True)
        install.side_effect = BundleInstallError("would delete x. Use --force")

        result = run("data", "download")

        assert result.exit_code == 1
        assert "Use --force" in result.stderr
        assert install.call_args.kwargs["force"] is False

    def test_target_that_commands_do_not_read_warns(self, run, published, tmp_path):
        published(True)
        result = run("data", "download", "--force", "--data-dir", str(tmp_path / "x"))
        assert result.exit_code == 0, result.output
        assert "PHENTRIEVE_INDEX_DIR" in result.stderr
