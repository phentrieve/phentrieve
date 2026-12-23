"""Bundles hold one collection, and installing one never deletes others silently."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from phentrieve.config import DEFAULT_MODEL
from phentrieve.data_processing.bundle_downloader import (
    BundleAsset,
    download_and_extract_bundle,
)
from phentrieve.data_processing.bundle_manifest import (
    BundleInstallError,
    BundleManifest,
)
from phentrieve.data_processing.bundle_packager import (
    _open_client,
    _verify_bundle_checksums,
    create_bundle,
    extract_bundle,
    refresh_manifest_database,
    write_local_manifest,
)
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.utils import generate_collection_name, list_index_collections

pytestmark = pytest.mark.unit

OTHER_MODEL = "BAAI/bge-m3"
BIOLORD = generate_collection_name(DEFAULT_MODEL)
OTHER = generate_collection_name(OTHER_MODEL)
VERSION = "v2026-09-01"


def _database(data_dir: Path, version: str = VERSION) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with HPODatabase(data_dir / "hpo_data.db") as db:
        db.initialize_schema()
        for key, value in {
            "hpo_version": version,
            "hpo_source_sha256": "a" * 64,
            "active_terms_count": "3",
            "obsolete_terms_filtered": "0",
        }.items():
            db.set_metadata(key, value)


def _collections(index_dir: Path, *models: str, count: int = 3) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    client = _open_client(index_dir)
    try:
        for model in models:
            name = generate_collection_name(model)
            client.create_collection(
                name,
                metadata={
                    "hpo_version": VERSION,
                    "hpo_source_sha256": "a" * 64,
                    "model": model,
                    "model_revision": "b" * 40,
                    "index_type": "single_vector",
                    "expected_document_count": count,
                    "dimension": 2,
                },
            ).add(
                ids=[str(i) for i in range(count)],
                embeddings=[[1.0, float(i)] for i in range(count)],
                documents=[f"text of {name} {i}" for i in range(count)],
            )
    finally:
        client.close()


@pytest.fixture
def source(tmp_path) -> Path:
    """Data directory with two collections and a flat sidecar for each."""
    data_dir = tmp_path / "source"
    _database(data_dir)
    _collections(data_dir / "indexes", DEFAULT_MODEL, OTHER_MODEL)
    for name in (BIOLORD, OTHER):
        (data_dir / "indexes" / f"{name}.vectors.npy").write_bytes(b"x")
        (data_dir / "indexes" / f"{name}.meta.json").write_text("{}")
    return data_dir


@pytest.fixture
def bundle(source, tmp_path) -> Path:
    return create_bundle(
        tmp_path / "out", model_name=DEFAULT_MODEL, data_dir=source, multi_vector=False
    )


class TestCreate:
    def test_only_the_selected_collection_is_packed(self, bundle, source, tmp_path):
        target = tmp_path / "target"
        extract_bundle(bundle, target)

        assert list_index_collections(target / "indexes") == {BIOLORD}
        content = (target / "indexes" / "chroma.sqlite3").read_bytes()
        assert f"text of {BIOLORD}".encode() in content
        assert f"text of {OTHER}".encode() not in content
        assert not (target / "indexes" / f"{OTHER}.vectors.npy").exists()
        assert (target / "indexes" / f"{BIOLORD}.vectors.npy").exists()

        client = _open_client(target / "indexes")
        try:
            result = client.get_collection(BIOLORD).query(
                query_embeddings=[[1.0, 0.0]], n_results=1
            )
        finally:
            client.close()
        assert result["ids"] == [["0"]]
        assert list_index_collections(source / "indexes") == {BIOLORD, OTHER}

    def test_active_index_directory_is_used_by_default(
        self, source, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(source))
        monkeypatch.setenv("PHENTRIEVE_INDEX_DIR", str(tmp_path / "elsewhere"))
        (source / "indexes").rename(tmp_path / "elsewhere")

        created = create_bundle(tmp_path / "out", model_name=DEFAULT_MODEL)

        assert created.is_file()


class TestInstall:
    def test_other_collections_are_not_deleted_without_force(self, bundle, tmp_path):
        target = tmp_path / "target"
        _database(target, "v2025-03-03")
        _collections(target / "indexes", OTHER_MODEL)
        before = sorted(str(path) for path in target.rglob("*"))

        with pytest.raises(BundleInstallError, match=OTHER):
            extract_bundle(bundle, target)

        assert sorted(str(path) for path in target.rglob("*")) == before
        assert list_index_collections(target / "indexes") == {OTHER}

        manifest = extract_bundle(bundle, target, force=True)
        assert list_index_collections(target / "indexes") == {BIOLORD}
        _verify_bundle_checksums(manifest, target)

    def test_flat_index_without_chroma_counts_as_a_collection(self, bundle, tmp_path):
        target = tmp_path / "target"
        (target / "indexes").mkdir(parents=True)
        (target / "indexes" / f"{OTHER}.vectors.npy").write_bytes(b"x")
        with pytest.raises(BundleInstallError, match=OTHER):
            extract_bundle(bundle, target)

    def test_upgrade_of_the_same_collection_needs_no_force(self, bundle, tmp_path):
        target = tmp_path / "target"
        extract_bundle(bundle, target)
        manifest = extract_bundle(bundle, target)
        _verify_bundle_checksums(manifest, target)

    def test_other_index_type_of_the_model_is_replaced_but_kept(
        self, bundle, tmp_path, caplog
    ):
        target = tmp_path / "target"
        _collections(target / "indexes", DEFAULT_MODEL)
        (target / "indexes" / "chroma.sqlite3").rename(tmp_path / "db")
        with sqlite3.connect(tmp_path / "db") as connection:
            connection.execute("UPDATE collections SET name = ?", (f"{BIOLORD}_multi",))
        connection.close()
        (tmp_path / "db").rename(target / "indexes" / "chroma.sqlite3")

        manifest = extract_bundle(bundle, target)

        assert list_index_collections(target / "indexes") == {BIOLORD}
        _verify_bundle_checksums(manifest, target)
        (kept,) = target.glob("indexes.previous-*")
        assert list_index_collections(kept) == {f"{BIOLORD}_multi"}
        assert str(kept) in caplog.text
        assert not list(target.glob(".bundle_backup_*"))

        # Nothing else is left behind once the type stays the same
        extract_bundle(bundle, target)
        assert list(target.glob("indexes.previous-*")) == [kept]

    @pytest.mark.parametrize("stop_at", range(1, 7))
    @pytest.mark.parametrize("after_move", [False, True])
    def test_interruption_keeps_the_live_data(
        self, bundle, tmp_path, monkeypatch, stop_at, after_move
    ):
        target = tmp_path / "target"
        _database(target, "v2025-03-03")
        _collections(target / "indexes", DEFAULT_MODEL)
        (target / "manifest.json").write_text("{}")
        before = {
            path.relative_to(target): path.read_bytes()
            for path in target.rglob("*")
            if path.is_file()
        }
        calls = 0

        def interrupt(move):
            def wrapped(source, destination, *args):
                nonlocal calls
                calls += 1
                if calls == stop_at and not after_move:
                    raise KeyboardInterrupt
                result = move(source, destination, *args)
                if calls == stop_at:
                    raise KeyboardInterrupt
                return result

            return wrapped

        module = "phentrieve.data_processing.bundle_packager"
        monkeypatch.setattr(f"{module}.shutil.move", interrupt(shutil.move))
        monkeypatch.setattr(f"{module}.os.replace", interrupt(os.replace))
        with pytest.raises(KeyboardInterrupt):
            extract_bundle(bundle, target)

        assert calls >= stop_at
        assert {
            path.relative_to(target): path.read_bytes()
            for path in target.rglob("*")
            if path.is_file()
        } == before

    def test_backup_is_kept_when_the_rollback_fails(
        self, bundle, tmp_path, monkeypatch, caplog
    ):
        target = tmp_path / "target"
        _collections(target / "indexes", DEFAULT_MODEL)
        move = shutil.move

        def broken_move(source, destination, *args):
            if ".bundle_backup_" in str(destination):
                return move(source, destination, *args)
            raise OSError("disk full")

        monkeypatch.setattr(
            "phentrieve.data_processing.bundle_packager.shutil.move", broken_move
        )
        with pytest.raises(OSError, match="disk full"):
            extract_bundle(bundle, target)

        (backup,) = target.glob(".bundle_backup_*")
        assert list_index_collections(backup / "indexes") == {BIOLORD}
        assert str(backup) in caplog.text

    def test_download_is_refused_before_it_starts(self, tmp_path, mocker):
        target = tmp_path / "target"
        _collections(target / "indexes", OTHER_MODEL)
        module = "phentrieve.data_processing.bundle_downloader"
        mocker.patch(
            f"{module}.find_bundle",
            return_value=BundleAsset(
                name="phentrieve-data-v2026-09-01-biolord.tar.gz",
                download_url="https://example.test/x.tar.gz",
                size=1,
                model_slug="biolord",
            ),
        )
        download = mocker.patch(f"{module}.download_bundle")

        with pytest.raises(BundleInstallError, match="--force"):
            download_and_extract_bundle("biolord", target_data_dir=target)

        download.assert_not_called()


class TestManifestVersions:
    def test_fields_of_later_versions_are_ignored(self):
        data = BundleManifest(hpo_version=VERSION).to_dict()
        data.update(manifest_version="1.7.0", new_field=1)
        data["model"] = {"name": "m", "slug": "m", "dimension": 2, "new_field": 1}

        manifest = BundleManifest.from_dict(data)

        assert manifest.hpo_version == VERSION
        assert manifest.model is not None
        assert manifest.model.dimension == 2

    def test_other_major_version_is_refused(self):
        with pytest.raises(BundleInstallError, match="Update Phentrieve"):
            BundleManifest.from_dict({"manifest_version": "2.0.0"})


def _entrypoint_keeps(volume: Path, image: Path, image_version: str) -> bool:
    """Boot the Docker entrypoint; True if the volume's data is still in place.

    The image brings the same model, so only the origin of the data can decide.
    """
    shutil.rmtree(image, ignore_errors=True)
    _collections(image / "indexes", DEFAULT_MODEL)
    _database(image, image_version)
    embedded = write_local_manifest(image, image / "indexes", BIOLORD)
    assert embedded is not None
    before = (volume / "manifest.json").read_bytes()
    bin_dir = image.parent / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "id").write_text("#!/bin/sh\necho 10001\n", encoding="utf-8")
    (bin_dir / "id").chmod(0o755)
    script = Path(__file__).resolve().parents[3] / "api" / "docker-entrypoint.sh"
    result = subprocess.run(  # noqa: S603
        ["bash", str(script), "echo", "API-STARTED"],  # noqa: S607
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PHENTRIEVE_DATA_ROOT_DIR": str(volume),
            "PHENTRIEVE_EMBEDDED_DATA_DIR": str(image),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert "API-STARTED" in result.stdout, result.stdout + result.stderr
    return (volume / "manifest.json").read_bytes() == before


class TestLocalManifest:
    def test_describes_a_local_build(self, source):
        manifest = write_local_manifest(source, source / "indexes", BIOLORD)

        assert manifest is not None
        assert manifest.model is not None
        assert manifest.model.name == DEFAULT_MODEL
        assert manifest.model.revision == "b" * 40
        assert manifest.model.multi_vector is False
        assert set(manifest.checksums) == {"hpo_data.db", "indexes/"}
        _verify_bundle_checksums(BundleManifest.load(source / "manifest.json"), source)

    @pytest.mark.parametrize(
        ("image_version", "kept"), [(VERSION, True), ("v1999-01-01", False)]
    )
    def test_container_start_keeps_the_index_the_user_built(
        self, image_version, kept, source, tmp_path
    ):
        write_local_manifest(source, source / "indexes", BIOLORD)
        assert _entrypoint_keeps(source, tmp_path / "image", image_version) is kept

    def test_checksums_survive_opening_the_index(self, tmp_path):
        # Below 1000 documents Chroma has not written the vector files yet
        _database(tmp_path)
        _collections(tmp_path / "indexes", DEFAULT_MODEL, count=1000)
        manifest = write_local_manifest(tmp_path, tmp_path / "indexes", BIOLORD)
        assert manifest is not None
        client = _open_client(tmp_path / "indexes")
        client.get_collection(BIOLORD).query(query_embeddings=[[1.0, 0.0]], n_results=1)
        client.close()
        _verify_bundle_checksums(manifest, tmp_path)

    def test_second_model_keeps_the_described_model(self, source):
        write_local_manifest(source, source / "indexes", BIOLORD)
        manifest = write_local_manifest(source, source / "indexes", OTHER)
        assert manifest is not None
        assert manifest.model is not None
        assert manifest.model.name == DEFAULT_MODEL

    def test_nothing_is_written_without_a_usable_index(self, source, tmp_path):
        """A manifest without an index would stop Docker from installing one."""
        elsewhere = tmp_path / "elsewhere"
        _collections(elsewhere, DEFAULT_MODEL)
        assert write_local_manifest(source, elsewhere, BIOLORD) is None
        assert write_local_manifest(source, source / "indexes", "missing") is None
        assert not (source / "manifest.json").exists()

    def test_database_rebuild_updates_only_an_existing_manifest(self, source):
        assert refresh_manifest_database(source) is True
        assert not (source / "manifest.json").exists()

        write_local_manifest(source, source / "indexes", BIOLORD)
        with sqlite3.connect(source / "hpo_data.db") as connection:
            connection.execute("CREATE TABLE extra (x)")
        connection.close()
        assert refresh_manifest_database(source) is True
        _verify_bundle_checksums(BundleManifest.load(source / "manifest.json"), source)

    def test_other_hpo_release_leaves_the_manifest_to_the_index_build(self, source):
        write_local_manifest(source, source / "indexes", BIOLORD)
        _database(source, "v2026-12-01")

        assert refresh_manifest_database(source) is False
        saved = json.loads((source / "manifest.json").read_text())
        assert saved["hpo_version"] == VERSION
