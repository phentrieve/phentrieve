"""Unit tests for bundle packager module.

Tests for bundle creation and extraction functions from bundle_packager.py.
Follows best practices with clear Arrange-Act-Assert structure.

Issue #117: Pre-built data distribution system.
"""

import os
import sqlite3
import subprocess
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from phentrieve.data_processing.bundle_manifest import (
    BundleManifest,
    compute_directory_checksum,
)
from phentrieve.data_processing.bundle_packager import (
    _open_collection,
    _populate_manifest_from_db,
    _validate_collection_provenance,
    _verify_bundle_checksums,
    _verify_collection_exists,
    create_bundle,
    extract_bundle,
    list_available_bundles,
)

pytestmark = pytest.mark.unit


# =============================================================================
# Tests for create_bundle()
# =============================================================================


class TestCreateBundle:
    """Tests for create_bundle() function."""

    def test_raises_error_when_database_missing(self, tmp_path):
        """Test that FileNotFoundError is raised when database is missing."""
        # Arrange
        output_dir = tmp_path / "output"
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        # Act & Assert
        with pytest.raises(FileNotFoundError) as exc_info:
            create_bundle(
                output_dir=output_dir,
                model_name=None,
                data_dir=data_dir,
            )

        assert "hpo_data.db" in str(exc_info.value)

    def test_raises_error_when_index_missing(self, tmp_path):
        """Test that ValueError is raised when model index doesn't exist."""
        # Arrange
        output_dir = tmp_path / "output"
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        # Create mock database
        db_path = data_dir / "hpo_data.db"
        db_path.touch()

        # Act & Assert
        with pytest.raises(ValueError) as exc_info:
            with patch(
                "phentrieve.data_processing.bundle_packager._populate_manifest_from_db"
            ):
                create_bundle(
                    output_dir=output_dir,
                    model_name="FremyCompany/BioLORD-2023-M",
                    data_dir=data_dir,
                )

        assert "ChromaDB index not found" in str(exc_info.value)

    def test_creates_minimal_bundle_from_explicit_data_dir(self, tmp_path):
        """Test minimal bundle creation uses the provided data directory."""
        # Arrange
        output_dir = tmp_path / "output"
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "hpo_data.db").write_text("mock database")

        def populate_manifest(manifest, _db_path):
            manifest.hpo_version = "v2025-03-03"
            manifest.active_terms = 17
            manifest.total_terms = 17

        # Act
        with patch(
            "phentrieve.data_processing.bundle_packager._populate_manifest_from_db",
            side_effect=populate_manifest,
        ):
            bundle_path = create_bundle(
                output_dir=output_dir,
                model_name=None,
                data_dir=data_dir,
            )

        # Assert
        assert bundle_path.name == "phentrieve-data-v2025-03-03-minimal.tar.gz"
        with tarfile.open(bundle_path, "r:gz") as tar:
            assert {"hpo_data.db", "manifest.json"} <= set(tar.getnames())

    def test_keeps_chromadb_client_open_until_collection_validation_finishes(
        self, tmp_path
    ):
        """A collection must not outlive the client that owns its Rust bindings."""
        collection = MagicMock()
        client = MagicMock()
        client.get_collection.return_value = collection

        with patch("chromadb.PersistentClient", return_value=client):
            with _open_collection(tmp_path, "test_collection") as resolved:
                assert resolved is collection
                client.close.assert_not_called()

        client.close.assert_called_once()

    @pytest.mark.parametrize(
        ("metadata_update", "count", "message"),
        [
            ({"hpo_version": "latest"}, 2, "HPO version"),
            ({"model": "other/model"}, 2, "model"),
            ({"index_type": "multi_vector"}, 2, "index type"),
            ({}, 1, "document count"),
        ],
    )
    def test_rejects_collection_with_invalid_release_metadata(
        self, tmp_path, metadata_update, count, message
    ):
        """A bundle must not hide an incomplete or mismatched index."""
        manifest = BundleManifest(
            hpo_version="v2026-06-23",
            hpo_source_sha256="a" * 64,
            active_terms=2,
        )
        metadata = {
            "hpo_version": "v2026-06-23",
            "hpo_source_sha256": "a" * 64,
            "model": "FremyCompany/BioLORD-2023-M",
            "model_revision": "b" * 40,
            "index_type": "single_vector",
            "expected_document_count": 2,
            "dimension": 768,
        }
        metadata.update(metadata_update)
        collection = MagicMock()
        collection.metadata = metadata
        collection.count.return_value = count

        with pytest.raises(ValueError, match=message):
            _validate_collection_provenance(
                collection=collection,
                manifest=manifest,
                model_name="FremyCompany/BioLORD-2023-M",
                index_type="single_vector",
                expected_document_count=2,
            )


# =============================================================================
# Tests for extract_bundle()
# =============================================================================


class TestExtractBundle:
    """Tests for extract_bundle() function."""

    def test_extracts_bundle_with_manifest(self, tmp_path):
        """Test bundle extraction with manifest verification."""
        # Arrange
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()

        # Create mock files
        manifest = BundleManifest(hpo_version="v2025-03-03", active_terms=17000)
        manifest_path = bundle_dir / "manifest.json"
        manifest.save(manifest_path)

        db_file = bundle_dir / "hpo_data.db"
        db_file.write_text("mock database")
        manifest.add_file_checksum(db_file)
        manifest.save(manifest_path)  # Save with checksum

        # Create tarball
        bundle_path = tmp_path / "test-bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(manifest_path, arcname="manifest.json")
            tar.add(db_file, arcname="hpo_data.db")

        # Extract directory
        extract_dir = tmp_path / "extract"
        extract_dir.mkdir()

        # Act
        result = extract_bundle(
            bundle_path=bundle_path,
            target_dir=extract_dir,
            verify_checksums=True,
        )

        # Assert
        assert result.hpo_version == "v2025-03-03"
        assert result.active_terms == 17000
        assert (extract_dir / "manifest.json").exists()
        assert (extract_dir / "hpo_data.db").exists()

    def test_raises_error_when_manifest_missing(self, tmp_path):
        """Test that ValueError is raised when manifest is missing."""
        # Arrange
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()

        # Create tarball without manifest
        db_file = bundle_dir / "hpo_data.db"
        db_file.write_text("mock database")

        bundle_path = tmp_path / "test-bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(db_file, arcname="hpo_data.db")

        extract_dir = tmp_path / "extract"
        extract_dir.mkdir()

        # Act & Assert
        with pytest.raises(ValueError) as exc_info:
            extract_bundle(bundle_path=bundle_path, target_dir=extract_dir)

        assert "manifest.json" in str(exc_info.value)


# =============================================================================
# Tests for _verify_bundle_checksums()
# =============================================================================


class TestVerifyBundleChecksums:
    """Tests for _verify_bundle_checksums() function."""

    def test_passes_when_checksums_match(self, tmp_path):
        """Test verification passes when checksums match."""
        # Arrange
        test_file = tmp_path / "test.txt"
        test_file.write_text("content")

        manifest = BundleManifest()
        manifest.add_file_checksum(test_file)

        # Act - should not raise (function returns None on success)
        _verify_bundle_checksums(manifest, tmp_path)

        # Assert - manifest still contains the checksum (no side effects)
        assert len(manifest.checksums) == 1

    def test_raises_when_checksum_mismatch(self, tmp_path):
        """Test verification raises when checksum doesn't match."""
        # Arrange
        test_file = tmp_path / "test.txt"
        test_file.write_text("content")

        manifest = BundleManifest()
        manifest.add_file_checksum(test_file)

        # Modify file after checksumming
        test_file.write_text("modified content")

        # Act & Assert
        with pytest.raises(ValueError) as exc_info:
            _verify_bundle_checksums(manifest, tmp_path)

        assert "test.txt" in str(exc_info.value)

    def test_raises_when_file_missing(self, tmp_path):
        """Test verification raises when file is missing."""
        # Arrange
        manifest = BundleManifest()
        manifest.checksums["missing.txt"] = "fake_checksum"

        # Act & Assert
        with pytest.raises(ValueError) as exc_info:
            _verify_bundle_checksums(manifest, tmp_path)

        assert "missing" in str(exc_info.value)

    def test_raises_for_empty_inventory(self, tmp_path):
        with pytest.raises(ValueError, match="empty"):
            _verify_bundle_checksums(BundleManifest(), tmp_path)

    @pytest.mark.parametrize(
        "unsafe_key",
        ["../outside.txt", "/absolute.txt", "C:\\absolute.txt"],
    )
    def test_rejects_unsafe_checksum_paths(self, tmp_path, unsafe_key):
        manifest = BundleManifest(checksums={unsafe_key: "0" * 64})

        with pytest.raises(ValueError, match="unsafe checksum path"):
            _verify_bundle_checksums(manifest, tmp_path)

    def test_raises_when_directory_missing(self, tmp_path):
        manifest = BundleManifest(checksums={"indexes/": "0" * 64})

        with pytest.raises(ValueError, match="indexes/.*missing"):
            _verify_bundle_checksums(manifest, tmp_path)

    @pytest.mark.skipif(os.name != "nt", reason="Windows junction behavior")
    def test_rejects_junction_inside_checksum_directory(self, tmp_path):
        indexes = tmp_path / "indexes"
        indexes.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "sentinel.bin").write_bytes(b"outside")
        junction = indexes / "linked"
        cmd_executable = os.environ.get("COMSPEC")
        if not cmd_executable:
            pytest.skip("COMSPEC is unavailable")
        created = subprocess.run(  # noqa: S603 - resolved Windows interpreter
            [cmd_executable, "/c", "mklink", "/J", str(junction), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode != 0:
            pytest.skip(f"junction creation unavailable: {created.stderr}")
        try:
            manifest = BundleManifest(checksums={"indexes/": "0" * 64})
            with pytest.raises(ValueError, match="links or junctions"):
                _verify_bundle_checksums(manifest, tmp_path)
            assert (outside / "sentinel.bin").read_bytes() == b"outside"
        finally:
            junction.rmdir()


def _write_chroma_like_sqlite(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE acquire_write (id INTEGER PRIMARY KEY, lock_status INTEGER);"
        "INSERT INTO acquire_write VALUES (1, 1);"
        "CREATE TABLE embeddings (id INTEGER PRIMARY KEY, seq TEXT);"
        "CREATE INDEX ix_seq ON embeddings (seq);"
    )
    connection.executemany(
        "INSERT INTO embeddings VALUES (?, ?)",
        [(i, f"value-{i:04d}") for i in range(40)],
    )
    connection.commit()
    connection.close()


def _corrupt_index_leaf_page(path: Path, index_name: str) -> None:
    """Overwrite key bytes in an index page; table rows stay untouched."""
    connection = sqlite3.connect(path)
    page_size = connection.execute("PRAGMA page_size").fetchone()[0]
    root_page = connection.execute(
        "SELECT rootpage FROM sqlite_master WHERE name = ?", (index_name,)
    ).fetchone()[0]
    connection.close()
    data = bytearray(path.read_bytes())
    start = (root_page - 1) * page_size
    page = bytes(data[start : start + page_size])
    offset = page.find(b"value-0011")
    assert offset >= 0
    data[start + offset : start + offset + 10] = b"value-9999"
    path.write_bytes(bytes(data))


class TestVerifyBundleChecksumsChromaStable:
    """Stable (lock-row tolerant) checksum for indexes/ (issue #398)."""

    def _install(self, tmp_path: Path) -> tuple[BundleManifest, Path]:
        indexes = tmp_path / "indexes"
        indexes.mkdir()
        chroma = indexes / "chroma.sqlite3"
        _write_chroma_like_sqlite(chroma)
        manifest = BundleManifest(
            checksums={"indexes/": compute_directory_checksum(indexes)}
        )
        return manifest, chroma

    def test_accepts_lock_rows_and_reports_actual_stable_hash(self, tmp_path):
        manifest, chroma = self._install(tmp_path)
        first = _verify_bundle_checksums(manifest, tmp_path)

        connection = sqlite3.connect(chroma)
        connection.execute("INSERT INTO acquire_write VALUES (2, 1)")
        connection.commit()
        connection.close()
        assert (
            compute_directory_checksum(chroma.parent) != manifest.checksums["indexes/"]
        )

        second = _verify_bundle_checksums(manifest, tmp_path)
        # The inventory reports a hash computed from the data on both paths,
        # and it stays stable across Chroma lock-row writes.
        assert second == first
        assert second["indexes/"] != manifest.checksums["indexes/"]

    def test_rejects_corrupted_index_page_with_unchanged_dump(self, tmp_path):
        manifest, chroma = self._install(tmp_path)
        _verify_bundle_checksums(manifest, tmp_path)  # records stable checksum
        dump_before = list(sqlite3.connect(chroma).iterdump())

        _corrupt_index_leaf_page(chroma, "ix_seq")

        connection = sqlite3.connect(chroma)
        assert list(connection.iterdump()) == dump_before
        assert connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
        connection.close()

        with pytest.raises(ValueError, match="Checksum verification failed.*indexes/"):
            _verify_bundle_checksums(manifest, tmp_path)


# =============================================================================
# Tests for _verify_collection_exists()
# =============================================================================


class TestVerifyCollectionExists:
    """Tests for _verify_collection_exists() function."""

    def test_accepts_chromadb_0_6_collection_name_lists(self, tmp_path):
        """Test collection lookup with ChromaDB 0.6 list_collections names."""
        # Arrange
        index_dir = tmp_path / "index"
        index_dir.mkdir()

        with patch("chromadb.PersistentClient") as mock_client_class:
            mock_client = MagicMock()
            mock_client.list_collections.return_value = ["test_collection"]
            mock_client_class.return_value = mock_client

            # Act
            exists = _verify_collection_exists(index_dir, "test_collection")

        # Assert
        assert exists is True

    def test_uses_telemetry_disabled_chromadb_settings(self, tmp_path):
        """Test collection lookup uses the project's ChromaDB settings."""
        # Arrange
        index_dir = tmp_path / "index"
        index_dir.mkdir()

        with patch("chromadb.PersistentClient") as mock_client_class:
            mock_client = MagicMock()
            mock_client.list_collections.return_value = []
            mock_client_class.return_value = mock_client

            # Act
            _verify_collection_exists(index_dir, "test_collection")

        # Assert
        settings = mock_client_class.call_args.kwargs["settings"]
        assert settings.anonymized_telemetry is False
        assert settings.is_persistent is True


# =============================================================================
# Tests for list_available_bundles()
# =============================================================================


class TestListAvailableBundles:
    """Tests for list_available_bundles() function."""

    def test_returns_ready_for_models_with_indexes(self, tmp_path):
        """Test that models with indexes are marked as ready."""
        # Arrange
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        # Create database
        (data_dir / "hpo_data.db").touch()

        # Create indexes directory
        index_dir = data_dir / "indexes"
        index_dir.mkdir(parents=True)

        # Mock _verify_collection_exists to return True for BioLORD collection
        with patch(
            "phentrieve.data_processing.bundle_packager._verify_collection_exists",
            side_effect=lambda path, name: name == "phentrieve_biolord_2023_m",
        ):
            # Act
            bundles = list_available_bundles(data_dir=data_dir)

        # Assert
        biolord = next(b for b in bundles if b["model_slug"] == "biolord")
        assert biolord["status"] == "ready"

    def test_returns_missing_index_for_models_without_indexes(self, tmp_path):
        """Test that models without indexes are marked as missing_index."""
        # Arrange
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        # Create database
        (data_dir / "hpo_data.db").touch()

        # Mock _verify_collection_exists to return False for all collections
        with patch(
            "phentrieve.data_processing.bundle_packager._verify_collection_exists",
            return_value=False,
        ):
            # Act
            bundles = list_available_bundles(data_dir=data_dir)

        # Assert
        biolord = next(b for b in bundles if b["model_slug"] == "biolord")
        assert biolord["status"] == "missing_index"


# =============================================================================
# Tests for _populate_manifest_from_db()
# =============================================================================


class TestPopulateManifestFromDb:
    """Tests for _populate_manifest_from_db() function."""

    def test_populates_manifest_with_metadata(self, tmp_path):
        """Test that manifest is populated with database metadata."""
        # Arrange
        manifest = BundleManifest()
        db_path = tmp_path / "test.db"

        # Mock HPODatabase as context manager (patching at import location)
        with patch(
            "phentrieve.data_processing.hpo_database.HPODatabase"
        ) as MockHPODatabase:
            mock_db = MagicMock()
            mock_db.get_metadata.side_effect = lambda key: {
                "hpo_version": "v2025-03-03",
                "hpo_release_date": "2025-03-03",
                "hpo_source_url": "https://example.com/hp.json",
                "hpo_source_sha256": "a" * 64,
                "active_terms_count": "17000",
                "obsolete_terms_filtered": "2000",
            }.get(key)
            # Configure context manager protocol
            MockHPODatabase.return_value.__enter__.return_value = mock_db
            MockHPODatabase.return_value.__exit__.return_value = None

            # Act
            _populate_manifest_from_db(manifest, db_path)

        # Assert
        assert manifest.hpo_version == "v2025-03-03"
        assert manifest.hpo_release_date == "2025-03-03"
        assert manifest.hpo_source_sha256 == "a" * 64
        assert manifest.active_terms == 17000
        assert manifest.obsolete_terms == 2000
        assert manifest.total_terms == 19000

    def test_handles_missing_metadata(self, tmp_path):
        """Test handling when metadata is missing."""
        # Arrange
        manifest = BundleManifest(hpo_version="default")
        db_path = tmp_path / "test.db"

        # Mock HPODatabase as context manager with missing values (patching at import location)
        with patch(
            "phentrieve.data_processing.hpo_database.HPODatabase"
        ) as MockHPODatabase:
            mock_db = MagicMock()
            mock_db.get_metadata.return_value = None
            # Configure context manager protocol
            MockHPODatabase.return_value.__enter__.return_value = mock_db
            MockHPODatabase.return_value.__exit__.return_value = None

            # Act
            _populate_manifest_from_db(manifest, db_path)

        # Assert
        assert manifest.hpo_version == "default"  # Unchanged
        assert manifest.active_terms == 0
        assert manifest.obsolete_terms == 0


class TestWalAndChromaLifecycle:
    """Regression tests for SQLite WAL safety (R3) and ChromaDB refcount lifecycle (R4)."""

    def test_create_bundle_snapshots_uncheckpointed_wal_rows(self, tmp_path):
        """create_bundle must fold active WAL frames via sqlite3.Connection.backup()."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        output_dir = tmp_path / "out"
        db_path = data_dir / "hpo_data.db"

        writer = sqlite3.connect(str(db_path))
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        writer.execute("INSERT INTO items VALUES (1, 'committed_before_wal')")
        writer.commit()

        # Hold a reader snapshot so WAL frames cannot be auto-checkpointed into main DB
        reader = sqlite3.connect(str(db_path))
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM items").fetchall()

        writer.execute("INSERT INTO items VALUES (2, 'wal_only_row')")
        writer.commit()
        assert (data_dir / "hpo_data.db-wal").exists()

        def populate_manifest(manifest, _db_path):
            manifest.hpo_version = "v2026-01-01"
            manifest.active_terms = 2
            manifest.total_terms = 2

        try:
            with patch(
                "phentrieve.data_processing.bundle_packager._populate_manifest_from_db",
                side_effect=populate_manifest,
            ):
                bundle_path = create_bundle(
                    output_dir=output_dir, model_name=None, data_dir=data_dir
                )
        finally:
            reader.close()
            writer.close()

        extract_dir = tmp_path / "extracted"
        extract_bundle(bundle_path, extract_dir)
        check = sqlite3.connect(str(extract_dir / "hpo_data.db"))
        try:
            rows = check.execute("SELECT id, name FROM items ORDER BY id").fetchall()
        finally:
            check.close()
        assert rows == [(1, "committed_before_wal"), (2, "wal_only_row")]

    def test_extract_bundle_cleans_and_rolls_back_sqlite_wal_sidecars(self, tmp_path):
        """extract_bundle removes stale -wal/-shm sidecars and restores them on rollback."""
        data_dir = tmp_path / "src_data"
        data_dir.mkdir()
        db_path = data_dir / "hpo_data.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
        conn.close()

        def populate_manifest(manifest, _db_path):
            manifest.hpo_version = "v2026-01-01"
            manifest.active_terms = 1
            manifest.total_terms = 1

        with patch(
            "phentrieve.data_processing.bundle_packager._populate_manifest_from_db",
            side_effect=populate_manifest,
        ):
            bundle_path = create_bundle(
                output_dir=tmp_path / "out", model_name=None, data_dir=data_dir
            )

        # Case 1: Successful extract removes stale sidecars
        target_dir = tmp_path / "target_ok"
        target_dir.mkdir()
        (target_dir / "hpo_data.db").write_bytes(b"old-db")
        (target_dir / "hpo_data.db-wal").write_bytes(b"stale-wal")
        (target_dir / "hpo_data.db-shm").write_bytes(b"stale-shm")

        extract_bundle(bundle_path, target_dir)
        assert not (target_dir / "hpo_data.db-wal").exists()
        assert not (target_dir / "hpo_data.db-shm").exists()

        # Case 2: Failed replace restores original db AND its -wal/-shm sidecars
        target_rb = tmp_path / "target_rollback"
        target_rb.mkdir()
        (target_rb / "hpo_data.db").write_bytes(b"orig-db")
        (target_rb / "hpo_data.db-wal").write_bytes(b"orig-wal")
        (target_rb / "hpo_data.db-shm").write_bytes(b"orig-shm")

        real_replace = os.replace

        def fail_on_manifest(src, dst):
            if Path(dst).name == "manifest.json":
                raise OSError("disk full")
            return real_replace(src, dst)

        with (
            patch(
                "phentrieve.data_processing.bundle_packager.os.replace",
                side_effect=fail_on_manifest,
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            extract_bundle(bundle_path, target_rb)

        assert (target_rb / "hpo_data.db").read_bytes() == b"orig-db"
        assert (target_rb / "hpo_data.db-wal").read_bytes() == b"orig-wal"
        assert (target_rb / "hpo_data.db-shm").read_bytes() == b"orig-shm"

    def test_verify_collection_exists_preserves_live_chromadb_client(self, tmp_path):
        """Calling _verify_collection_exists must not stop a shared live PersistentClient."""
        import chromadb

        from phentrieve.config import VectorStoreConfig

        index_dir = tmp_path / "chroma_live"
        index_dir.mkdir()
        cfg = VectorStoreConfig(path=str(index_dir), collection_name="live_col")
        live_client = chromadb.PersistentClient(
            path=str(index_dir), settings=cfg.to_chromadb_settings()
        )
        try:
            col = live_client.get_or_create_collection("live_col")
            col.add(ids=["id1"], embeddings=[[1.0, 0.0]], documents=["doc1"])

            assert _verify_collection_exists(index_dir, "live_col") is True
            # Live client must still be usable after _verify_collection_exists closes its handle
            assert col.count() == 1
        finally:
            live_client.close()

    def test_verify_bundle_checksums_tolerates_auto_exported_flat_sidecars(
        self, tmp_path
    ):
        """Auto-exported flat mmap sidecars in indexes/ must not break bundle verification."""
        from phentrieve.data_processing.bundle_packager import (
            BundleManifest,
            _verify_bundle_checksums,
            compute_directory_checksum,
        )

        indexes_dir = tmp_path / "indexes"
        indexes_dir.mkdir()
        db_path = indexes_dir / "chroma.sqlite3"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE acquire_write (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("CREATE TABLE collections (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO collections VALUES ('col1')")
        conn.commit()
        conn.close()

        expected = compute_directory_checksum(indexes_dir)
        manifest = BundleManifest(
            hpo_version="v2026-01-01",
            checksums={"indexes/": expected},
        )

        # First verification records the stable checksum
        verified_initial = _verify_bundle_checksums(manifest, tmp_path)
        assert "indexes/" in verified_initial

        # Simulate auto-export of flat mmap sidecars + a Chroma lock-row write
        (indexes_dir / "phentrieve_test_multi.vectors.npy").write_bytes(b"fake-npy")
        (indexes_dir / "phentrieve_test_multi.meta.json").write_text(
            "{}", encoding="utf-8"
        )
        conn = sqlite3.connect(str(db_path))
        conn.execute("INSERT INTO acquire_write VALUES (1, 'open')")
        conn.commit()
        conn.close()

        # Verification must still succeed with the same stable identity
        verified_after = _verify_bundle_checksums(manifest, tmp_path)
        assert verified_after["indexes/"] == verified_initial["indexes/"]

        # Unrelated tampering inside indexes/ must still fail verification
        (indexes_dir / "tampered.bin").write_bytes(b"evil")
        with pytest.raises(ValueError, match="Checksum verification failed"):
            _verify_bundle_checksums(manifest, tmp_path)
