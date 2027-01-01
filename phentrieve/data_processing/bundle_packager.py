"""
Bundle packager for pre-built data distribution (Issue #117).

This module handles creating tar.gz bundles containing:
- SQLite database (hpo_data.db)
- ChromaDB vector indexes
- Manifest with checksums

Bundles are designed for GitHub Releases distribution and Docker integration.

See: https://github.com/phentrieve/phentrieve/issues/117
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from phentrieve.config import (
    DEFAULT_HPO_DB_FILENAME,
    DEFAULT_MULTI_VECTOR,
    HPO_VERSION,
    VectorStoreConfig,
)
from phentrieve.data_processing.bundle_manifest import (
    BundleInstallError,
    BundleManifest,
    EmbeddingModelInfo,
    compute_directory_checksum,
    compute_file_checksum,
    get_model_slug,
)
from phentrieve.data_processing.release_contract import DataReleaseSpec
from phentrieve.utils import (
    generate_collection_name,
    get_default_data_dir,
    get_default_index_dir,
    list_index_collections,
    path_is_link,
    resolve_data_path,
)

_SQLITE_HEADER = b"SQLite format 3\x00"


def _is_sqlite_file(path: Path) -> bool:
    """Return True iff path starts with the 16-byte SQLite 3 file header."""
    try:
        with path.open("rb") as fh:
            return fh.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER
    except OSError:
        return False


def _copy_sqlite_or_file(src: Path, dest: Path) -> None:
    """Snapshot a SQLite database via online backup (folding WAL) or copy raw file."""
    if not _is_sqlite_file(src):
        shutil.copy2(src, dest)
        return
    src_conn = sqlite3.connect(str(src))
    try:
        dest_conn = sqlite3.connect(str(dest))
        try:
            src_conn.backup(dest_conn)
        finally:
            dest_conn.close()
    finally:
        src_conn.close()


if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _collection_name(collection: object) -> str:
    """Return a Chroma collection name across ChromaDB 0.6 and 1.x APIs."""
    if isinstance(collection, str):
        return collection
    return str(cast(Any, collection).name)


def create_bundle(
    output_dir: Path,
    model_name: str | None = None,
    data_dir: Path | None = None,
    include_hpo_json: bool = False,
    hpo_version: str | None = None,
    multi_vector: bool = False,
    release_spec: DataReleaseSpec | None = None,
) -> Path:
    """
    Create a pre-built data bundle for distribution.

    Args:
        output_dir: Directory to write the bundle file
        model_name: Embedding model name (None for minimal bundle)
        data_dir: Source data directory (default: from config)
        include_hpo_json: Include original hp.json file
        hpo_version: Override HPO version (default: from config)
        multi_vector: If True, bundle multi-vector index (with _multi suffix)
        release_spec: Immutable release contract required for a published data build.

    Returns:
        Path to created bundle file

    Raises:
        FileNotFoundError: If required files are missing
        ValueError: If model index doesn't exist
    """
    # Resolve paths
    explicit_data_dir = data_dir
    data_dir = data_dir or get_default_data_dir()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hpo_version = hpo_version or HPO_VERSION

    # Verify source files exist
    db_path = data_dir / DEFAULT_HPO_DB_FILENAME
    if not db_path.exists():
        raise FileNotFoundError(
            f"HPO database not found: {db_path}. Run 'phentrieve data prepare' first."
        )

    # Initialize manifest
    manifest = BundleManifest(
        hpo_version=hpo_version,
        hpo_source_url=f"https://github.com/obophenotype/human-phenotype-ontology/releases/download/{hpo_version}/hp.json",
    )

    # Get term statistics from database
    _populate_manifest_from_db(manifest, db_path)
    if release_spec is not None:
        _apply_release_spec_provenance(manifest, release_spec)

    # Handle embedding model
    index_base_dir = None
    if model_name:
        base_collection_name = generate_collection_name(model_name)
        # Multi-vector collections have "_multi" suffix
        collection_name = (
            f"{base_collection_name}_multi" if multi_vector else base_collection_name
        )
        index_type_str = "multi-vector" if multi_vector else "single-vector"
        index_base_dir = _source_index_dir(explicit_data_dir, collection_name)

        # ChromaDB stores all collections in a single directory with chroma.sqlite3
        chroma_db_path = index_base_dir / "chroma.sqlite3"
        if not chroma_db_path.exists():
            raise ValueError(
                f"ChromaDB index not found at {index_base_dir}. "
                f"Run 'phentrieve index build --model-name \"{model_name}\"' first."
            )

        model_revision = _expected_model_revision(
            model_name=model_name,
            release_spec=release_spec,
        )
        model_trust_remote_code = _expected_model_trust_remote_code(
            model_name=model_name,
            release_spec=release_spec,
        )
        model_code_revision = _expected_model_code_revision(
            model_name=model_name,
            release_spec=release_spec,
        )
        with _open_collection(index_base_dir, collection_name) as collection:
            expected_document_count = _expected_document_count(
                collection=collection,
                manifest=manifest,
                multi_vector=multi_vector,
                release_spec=release_spec,
            )
            dimension = _validate_collection_provenance(
                collection=collection,
                manifest=manifest,
                model_name=model_name,
                index_type="multi_vector" if multi_vector else "single_vector",
                expected_document_count=expected_document_count,
                expected_model_revision=model_revision,
            )
            resolved_model_revision = str(
                cast(Any, collection).metadata.get("model_revision", "")
            )
        logger.info(f"Found validated {index_type_str} collection: {collection_name}")

        manifest.model = EmbeddingModelInfo.from_model_name(
            model_name,
            dimension=dimension,
            multi_vector=multi_vector,
            revision=resolved_model_revision,
            trust_remote_code=model_trust_remote_code,
            code_revision=model_code_revision,
        )

    # Create bundle in temp directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        bundle_root = temp_path / "bundle"
        bundle_root.mkdir()

        # Copy database (snapshot via SQLite backup when valid SQLite to fold WAL)
        db_dest = bundle_root / DEFAULT_HPO_DB_FILENAME
        _copy_sqlite_or_file(db_path, db_dest)
        manifest.add_file_checksum(db_dest)
        logger.info(f"Added database: {DEFAULT_HPO_DB_FILENAME}")

        # Copy index if model specified
        if index_base_dir and model_name:
            indexes_dest = bundle_root / "indexes"
            chroma_src = index_base_dir / "chroma.sqlite3"
            snapshot_chroma_sqlite = chroma_src.exists() and _is_sqlite_file(chroma_src)
            ignore_patterns = [
                "*.sqlite3-wal",
                "*.sqlite3-shm",
                "*.db-wal",
                "*.db-shm",
            ]
            if snapshot_chroma_sqlite:
                ignore_patterns.append("chroma.sqlite3")
            # Copy ChromaDB directory excluding WAL/SHM sidecars; snapshot chroma.sqlite3 once via backup()
            shutil.copytree(
                index_base_dir,
                indexes_dest,
                ignore=shutil.ignore_patterns(*ignore_patterns),
            )
            if snapshot_chroma_sqlite:
                chroma_dest = indexes_dest / "chroma.sqlite3"
                _copy_sqlite_or_file(chroma_src, chroma_dest)
                _keep_only_collection(indexes_dest, collection_name)
            manifest.checksums["indexes/"] = compute_directory_checksum(indexes_dest)
            logger.info(f"Added ChromaDB index for model: {model_name}")

        # Optionally include hp.json
        if include_hpo_json:
            hp_json_path = data_dir / "hp.json"
            if hp_json_path.exists():
                hp_dest = bundle_root / "hp.json"
                shutil.copy2(hp_json_path, hp_dest)
                manifest.add_file_checksum(hp_dest)
                logger.info("Added hp.json")
            else:
                logger.warning("hp.json not found, skipping")

        # Save manifest
        manifest_path = bundle_root / "manifest.json"
        manifest.save(manifest_path)

        # Create tarball
        bundle_filename = manifest.get_bundle_filename()
        bundle_path = output_dir / bundle_filename

        with tarfile.open(bundle_path, "w:gz") as tar:
            for item in bundle_root.iterdir():
                tar.add(item, arcname=item.name)

        bundle_size = bundle_path.stat().st_size
        logger.info(
            f"Created bundle: {bundle_path} ({bundle_size / 1024 / 1024:.1f} MB)"
        )

        return bundle_path


def _source_index_dir(data_dir: Path | None, collection_name: str) -> Path:
    """Index directory to read: next to an explicit data dir, else the active one."""
    if data_dir is not None:
        return data_dir / "indexes"
    return resolve_data_path(
        None,
        "index_dir",
        lambda: get_default_index_dir(collection_name),
        ensure_exists=False,
    )


def _open_client(index_dir: Path) -> Any:
    """Open a Chroma client on a directory, for work on several collections."""
    import chromadb

    config = VectorStoreConfig(path=str(index_dir), collection_name="_bundle")
    return chromadb.PersistentClient(
        path=str(index_dir), settings=config.to_chromadb_settings()
    )


def _keep_only_collection(index_dir: Path, collection_name: str) -> None:
    """Remove every other collection from a staged copy of an index directory."""
    others = list_index_collections(index_dir) - {collection_name}
    if not others:
        return
    logger.info("Leaving out other collections: %s", ", ".join(sorted(others)))
    client = _open_client(index_dir)
    try:
        for collection in client.list_collections():
            name = _collection_name(collection)
            if name != collection_name:
                client.delete_collection(name)
    finally:
        client.close()
    for name in others:
        for suffix in _FLAT_SIDECAR_SUFFIXES:
            (index_dir / f"{name}{suffix}").unlink(missing_ok=True)

    # Chroma leaves the vector files of deleted collections behind, and SQLite
    # keeps the deleted documents in free pages until VACUUM.
    connection = sqlite3.connect(str(index_dir / _CHROMA_SQLITE_FILENAME))
    try:
        segments = {row[0] for row in connection.execute("SELECT id FROM segments")}
        connection.execute("VACUUM")
    finally:
        connection.close()
    for path in index_dir.iterdir():
        if path.is_dir() and path.name not in segments:
            shutil.rmtree(path)


def refuse_collection_loss(index_dir: Path, bundle_collections: set[str]) -> set[str]:
    """Raise if installing a bundle would delete the index of another model.

    Returns the other collections that the bundle replaces: the single-vector
    index of a model whose multi-vector index is installed, or the reverse. It is
    not a reason to refuse, but the caller must keep a copy.
    """
    try:
        lost = list_index_collections(index_dir) - bundle_collections
    except sqlite3.OperationalError as error:
        raise BundleInstallError(
            f"The vector index in {index_dir} is in use ({error}). Stop the process "
            "that uses it and try again."
        ) from error
    bundle_models = {name.removesuffix("_multi") for name in bundle_collections}
    other_models = {
        name for name in lost if name.removesuffix("_multi") not in bundle_models
    }
    if other_models:
        raise BundleInstallError(
            f"Installing this bundle would delete other vector indexes in "
            f"{index_dir}: {', '.join(sorted(other_models))}. Use --force to replace "
            "them, or --data-dir to install the bundle elsewhere."
        )
    return lost


def write_local_manifest(
    data_dir: Path, index_dir: Path, collection_name: str
) -> BundleManifest | None:
    """Describe a locally built installation in ``<data_dir>/manifest.json``.

    The Docker entrypoint compares its ``hpo_version`` with that of the mounted
    data, and benchmarks verify its checksums. The manifest names one collection:
    the one it already names if that still exists, otherwise ``collection_name``.

    Returns None without writing anything if the index is not part of
    ``data_dir``, or if the database or the collection is missing.
    """
    from phentrieve.retrieval.model_policy import lookup_release_model_spec

    db_path = data_dir / DEFAULT_HPO_DB_FILENAME
    if index_dir.resolve() != (data_dir / "indexes").resolve() or not db_path.is_file():
        return None
    installed = list_index_collections(index_dir)
    if collection_name not in installed:
        return None

    manifest_path = data_dir / "manifest.json"
    manifest = BundleManifest(created_by="phentrieve index build")
    _populate_manifest_from_db(manifest, db_path)
    try:
        previous = BundleManifest.load(manifest_path).model
    except (OSError, ValueError, TypeError, AttributeError):  # absent or unusable
        previous = None
    if previous is not None:
        named = generate_collection_name(previous.name)
        named = f"{named}_multi" if previous.multi_vector else named
        collection_name = named if named in installed else collection_name

    with _open_collection(index_dir, collection_name) as collection:
        metadata = cast(Any, collection).metadata or {}
    model_name = str(metadata.get("model") or "")
    release = lookup_release_model_spec(model_name)
    manifest.model = EmbeddingModelInfo.from_model_name(
        model_name,
        dimension=int(metadata.get("dimension") or 0),
        multi_vector=metadata.get("index_type") == "multi_vector",
        revision=str(metadata.get("model_revision") or ""),
        trust_remote_code=release.trust_remote_code if release else False,
        code_revision=release.code_revision if release else None,
    )
    manifest.add_file_checksum(db_path)
    checksum = compute_directory_checksum(index_dir)
    manifest.checksums["indexes/"] = checksum
    manifest.save(manifest_path)
    _record_stable_checksum(data_dir, "indexes/", checksum, index_dir)
    return manifest


def refresh_manifest_database(data_dir: Path) -> bool:
    """Update the database checksum in an existing manifest after a rebuild.

    Returns False if the manifest describes an index of another HPO release. It
    is left alone then: it is replaced when the index is rebuilt.
    """
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        return True
    manifest = BundleManifest.load(manifest_path)
    indexed_version = manifest.hpo_version
    db_path = data_dir / DEFAULT_HPO_DB_FILENAME
    _populate_manifest_from_db(manifest, db_path)
    if manifest.hpo_version != indexed_version:
        return False
    manifest.add_file_checksum(db_path)
    manifest.save(manifest_path)
    return True


def _populate_manifest_from_db(manifest: BundleManifest, db_path: Path) -> None:
    """
    Populate manifest with metadata from HPO database.

    Args:
        manifest: Manifest to populate
        db_path: Path to HPO database
    """
    from phentrieve.data_processing.hpo_database import HPODatabase

    with HPODatabase(db_path) as db:
        # Get metadata
        manifest.hpo_version = db.get_metadata("hpo_version") or manifest.hpo_version
        manifest.hpo_release_date = db.get_metadata("hpo_release_date") or ""
        manifest.hpo_source_url = (
            db.get_metadata("hpo_source_url") or manifest.hpo_source_url
        )
        manifest.hpo_source_sha256 = db.get_metadata("hpo_source_sha256") or ""

        # Get term statistics
        active_str = db.get_metadata("active_terms_count")
        obsolete_str = db.get_metadata("obsolete_terms_filtered")

        if active_str:
            manifest.active_terms = int(active_str)
        if obsolete_str:
            manifest.obsolete_terms = int(obsolete_str)

        manifest.total_terms = manifest.active_terms + manifest.obsolete_terms


def _apply_release_spec_provenance(
    manifest: BundleManifest, release_spec: DataReleaseSpec
) -> None:
    """Require database provenance to match an immutable data-release specification."""
    for field_name, actual, expected in (
        ("HPO version", manifest.hpo_version, release_spec.hpo_version),
        ("HPO release date", manifest.hpo_release_date, release_spec.hpo_release_date),
        ("HPO source URL", manifest.hpo_source_url, release_spec.hpo_source_url),
        ("HPO source SHA-256", manifest.hpo_source_sha256, release_spec.hpo_sha256),
        ("active term count", manifest.active_terms, release_spec.active_terms),
    ):
        if actual != expected:
            raise ValueError(
                f"Database {field_name} does not match release spec: "
                f"expected {expected!r}, got {actual!r}"
            )

    manifest.source_commit = release_spec.source_commit
    manifest.lockfile_sha256 = release_spec.lockfile_sha256
    manifest.phentrieve_version = release_spec.phentrieve_version


def _expected_model_revision(
    model_name: str, release_spec: DataReleaseSpec | None
) -> str | None:
    """Return the required model revision for a release build."""
    if release_spec is None:
        return None
    for model in release_spec.models:
        if model.name == model_name:
            return model.revision
    raise ValueError(f"Model {model_name!r} is not declared in the release spec")


def _expected_model_trust_remote_code(
    model_name: str,
    release_spec: DataReleaseSpec | None,
) -> bool:
    """Return the custom-code policy pinned for a release model."""
    if release_spec is None:
        return False
    for model in release_spec.models:
        if model.name == model_name:
            return model.trust_remote_code
    raise ValueError(
        f"Model {model_name!r} is not present in the release specification"
    )


def _expected_model_code_revision(
    model_name: str,
    release_spec: DataReleaseSpec | None,
) -> str | None:
    """Return the immutable custom-code revision required by a release model."""
    if release_spec is None:
        return None
    for model in release_spec.models:
        if model.name == model_name:
            return model.code_revision
    raise ValueError(
        f"Model {model_name!r} is not present in the release specification"
    )


def _expected_document_count(
    collection: object,
    manifest: BundleManifest,
    multi_vector: bool,
    release_spec: DataReleaseSpec | None,
) -> int:
    """Resolve the expected count from the release spec or validated collection metadata."""
    index_type = "multi_vector" if multi_vector else "single_vector"
    if release_spec is not None:
        return release_spec.expected_document_count(index_type)
    if not multi_vector:
        return manifest.active_terms

    metadata = cast(Any, collection).metadata or {}
    raw_count = metadata.get("expected_document_count")
    if not isinstance(raw_count, int) or raw_count <= 0:
        raise ValueError(
            "Multi-vector collection is missing a valid expected document count"
        )
    return raw_count


@contextmanager
def _open_collection(index_dir: Path, collection_name: str) -> Iterator[object]:
    """Keep the owning Chroma client alive while using its collection."""
    import chromadb

    vector_store_config = VectorStoreConfig(
        path=str(index_dir),
        collection_name=collection_name,
    )
    client: Any = chromadb.PersistentClient(
        path=str(index_dir),
        settings=vector_store_config.to_chromadb_settings(),
    )
    try:
        yield cast(object, client.get_collection(collection_name))
    finally:
        client.close()


def _validate_collection_provenance(
    collection: object,
    manifest: BundleManifest,
    model_name: str,
    index_type: str,
    expected_document_count: int,
    expected_model_revision: str | None = None,
) -> int:
    """Reject collections that cannot be proven to match the bundle inputs."""
    metadata = cast(Any, collection).metadata or {}
    expected_metadata = {
        "hpo_version": manifest.hpo_version,
        "hpo_source_sha256": manifest.hpo_source_sha256,
        "model": model_name,
        "index_type": index_type,
        "expected_document_count": expected_document_count,
    }
    labels = {
        "hpo_version": "HPO version",
        "hpo_source_sha256": "HPO source SHA-256",
        "model": "model",
        "index_type": "index type",
        "expected_document_count": "expected document count",
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Collection {labels[key]} does not match bundle input: "
                f"expected {expected!r}, got {metadata.get(key)!r}"
            )
    if expected_model_revision is not None and (
        metadata.get("model_revision") != expected_model_revision
    ):
        raise ValueError(
            "Collection model revision does not match release spec: "
            f"expected {expected_model_revision!r}, got {metadata.get('model_revision')!r}"
        )

    actual_document_count = cast(Any, collection).count()
    if actual_document_count != expected_document_count:
        raise ValueError(
            "Collection document count does not match bundle input: "
            f"expected {expected_document_count}, got {actual_document_count}"
        )

    dimension = metadata.get("dimension")
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError(f"Collection has invalid embedding dimension: {dimension!r}")
    return dimension


def _verify_collection_exists(index_dir: Path, collection_name: str) -> bool:
    """
    Verify that a collection exists in ChromaDB.

    Args:
        index_dir: Path to ChromaDB index directory
        collection_name: Name of collection to check

    Returns:
        True if collection exists, False otherwise
    """
    client: Any = None
    try:
        import chromadb

        vector_store_config = VectorStoreConfig(
            path=str(index_dir),
            collection_name=collection_name,
        )
        client = chromadb.PersistentClient(
            path=str(index_dir),
            settings=vector_store_config.to_chromadb_settings(),
        )
        collections = client.list_collections()
        collection_names = [_collection_name(c) for c in collections]
        return collection_name in collection_names
    except Exception as e:
        logger.warning(f"Could not verify collection existence: {e}")
        return False
    finally:
        if client is not None:
            client.close()


def extract_bundle(
    bundle_path: Path,
    target_dir: Path,
    verify_checksums: bool = True,
    force: bool = False,
) -> BundleManifest:
    """
    Extract a bundle to target directory atomically via a staging directory.

    Extraction and checksum verification run inside a sibling staging directory
    before replacing live files so a corrupt archive or failed upgrade never
    corrupts existing data. The bundle replaces the whole ``indexes`` directory,
    so it is refused if that would delete the index of another model. If only the
    other index type of the same model is replaced, the previous directory is kept
    as ``indexes.previous-<time>``. An interrupted or failed swap is rolled back.

    Args:
        bundle_path: Path to bundle tar.gz file
        target_dir: Directory to extract to
        verify_checksums: Verify file checksums after extraction
        force: Replace the indexes even if other collections are deleted

    Returns:
        Manifest from extracted bundle

    Raises:
        BundleInstallError: If the index of another model would be deleted
        ValueError: If checksum verification fails
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Extracting bundle: {bundle_path}")

    staging_dir = Path(tempfile.mkdtemp(prefix=".bundle_stage_", dir=str(target_dir)))
    backup_dir: Path | None = None
    replaced: list[tuple[Path, Path | None]] = []
    replaced_index_type: set[str] = set()
    live_data_in_backup = False
    try:
        with tarfile.open(bundle_path, "r:gz") as tar:
            # Use data filter for security (prevents path traversal attacks)
            tar.extractall(path=staging_dir, filter="data")  # noqa: S202

        # Load and verify manifest inside staging before touching target_dir
        manifest_path = staging_dir / "manifest.json"
        if not manifest_path.exists():
            raise ValueError("Bundle missing manifest.json")

        manifest = BundleManifest.load(manifest_path)

        if verify_checksums:
            _verify_bundle_checksums(manifest, staging_dir)

        staged_indexes = staging_dir / "indexes"
        if staged_indexes.is_dir() and not force:
            replaced_index_type = refuse_collection_loss(
                target_dir / "indexes", list_index_collections(staged_indexes)
            )

        backup_dir = Path(
            tempfile.mkdtemp(prefix=".bundle_backup_", dir=str(target_dir))
        )
        live_data_in_backup = True
        try:
            for item in sorted(staging_dir.iterdir(), key=lambda p: p.name):
                dest = target_dir / item.name
                backup_path: Path | None = None
                if dest.exists() or dest.is_symlink():
                    backup_path = backup_dir / item.name
                # Record before moving anything, so that rollback also covers an
                # interruption (Ctrl-C) between two steps.
                replaced.append((dest, backup_path))
                if backup_path is not None:
                    shutil.move(str(dest), str(backup_path))
                if dest.suffix in {".db", ".sqlite3"}:
                    for sidecar_suffix in ("-wal", "-shm"):
                        sidecar = dest.with_name(dest.name + sidecar_suffix)
                        if sidecar.exists() or sidecar.is_symlink():
                            sidecar_backup = backup_dir / sidecar.name
                            replaced.append((sidecar, sidecar_backup))
                            shutil.move(str(sidecar), str(sidecar_backup))
                if item.is_file() or item.is_symlink():
                    os.replace(item, dest)
                else:
                    shutil.move(str(item), str(dest))
        except BaseException:
            for dest, backup_path in reversed(replaced):
                if backup_path is not None and not (
                    backup_path.exists() or backup_path.is_symlink()
                ):
                    continue  # interrupted before the live item was moved
                if dest.exists() or dest.is_symlink():
                    if dest.is_dir() and not dest.is_symlink():
                        shutil.rmtree(dest, ignore_errors=True)
                    else:
                        dest.unlink(missing_ok=True)
                if backup_path is not None:
                    shutil.move(str(backup_path), str(dest))
            live_data_in_backup = False
            raise
        if replaced_index_type:
            kept = target_dir / f"indexes.previous-{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.move(str(backup_dir / "indexes"), str(kept))
            logger.warning(
                "The bundle replaces %s. The previous indexes were moved to %s: "
                "delete that directory, or set PHENTRIEVE_INDEX_DIR to use them.",
                ", ".join(sorted(replaced_index_type)),
                kept,
            )
        live_data_in_backup = False
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if live_data_in_backup:
            logger.error(
                "Installation was interrupted. Previous data was left in %s",
                backup_dir,
            )
        elif backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)

    logger.info(
        f"Extracted bundle: HPO {manifest.hpo_version}, "
        f"{manifest.active_terms} active terms"
    )

    return manifest


def _normalize_checksum_key(filename: str) -> tuple[str, bool]:
    """Return a portable relative manifest path and its directory marker."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Bundle manifest contains an unsafe checksum path: empty key")
    portable = filename.replace("\\", "/")
    is_directory = portable.endswith("/")
    portable = portable.rstrip("/")
    path = PurePosixPath(portable)
    if (
        path.is_absolute()
        or re.match(r"^[A-Za-z]:", portable)
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Bundle manifest contains unsafe checksum path: {filename}")
    normalized = path.as_posix()
    return (f"{normalized}/" if is_directory else normalized, is_directory)


def _reject_symlink_components(target_dir: Path, target: Path) -> None:
    current = target_dir
    for part in target.relative_to(target_dir).parts:
        current = current / part
        if path_is_link(current):
            raise ValueError(
                f"Bundle checksum path must not contain links or junctions: {target}"
            )


# Chroma appends a row to its ``acquire_write`` table every time it opens
# ``chroma.sqlite3``, so the raw ``indexes/`` checksum stops matching after the
# first query. A stable checksum that ignores those rows is recorded next to the
# bundle while the raw checksum still matches and accepted for later runs.
# ``iterdump`` only reads table rows, never index pages, so the stable checksum
# is accepted only if ``PRAGMA integrity_check`` (which, unlike ``quick_check``,
# also verifies index-vs-table consistency) reports ``ok`` (issue #398).
_CHROMA_SQLITE_FILENAME = "chroma.sqlite3"
_CHROMA_LOCK_ROW_PREFIX = 'INSERT INTO "acquire_write"'
_FLAT_SIDECAR_SUFFIXES = (".vectors.npy", ".meta.json")
STABLE_CHECKSUMS_FILENAME = ".bundle_stable_checksums.json"


def _is_derived_flat_sidecar(file_name: str) -> bool:
    """True for flat mmap sidecars (or their in-flight .part files) derived from ChromaDB."""
    if file_name.endswith(_FLAT_SIDECAR_SUFFIXES):
        return True
    return file_name.endswith(".part") and (
        ".vectors.npy." in file_name or ".meta.json." in file_name
    )


def _chroma_sqlite_logical_checksum(path: Path) -> str:
    """SHA-256 of the SQLite dump without Chroma's write-lock bookkeeping rows."""
    hasher = hashlib.sha256()
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        for line in connection.iterdump():
            if not line.startswith(_CHROMA_LOCK_ROW_PREFIX):
                hasher.update(line.encode("utf-8") + b"\n")
    finally:
        connection.close()
    return hasher.hexdigest()


def _sqlite_integrity_ok(path: Path) -> bool:
    """Return True if ``PRAGMA integrity_check`` reports a healthy database."""
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = connection.execute("PRAGMA integrity_check").fetchall()
        finally:
            connection.close()
    except sqlite3.DatabaseError as exc:
        logger.warning("SQLite integrity check failed for %s: %s", path.name, exc)
        return False
    if rows != [("ok",)]:
        logger.warning("SQLite integrity check failed for %s: %s", path.name, rows[:5])
        return False
    return True


def _stable_directory_checksum(dir_path: Path) -> str:
    """Like ``compute_directory_checksum`` but tolerant of Chroma lock rows and flat sidecars."""
    hasher = hashlib.sha256()
    for file_path in sorted(dir_path.rglob("*")):
        if file_path.is_file():
            if file_path.parent == dir_path and _is_derived_flat_sidecar(
                file_path.name
            ):
                continue
            hasher.update(file_path.relative_to(dir_path).as_posix().encode("utf-8"))
            if file_path.name == _CHROMA_SQLITE_FILENAME:
                file_hash = _chroma_sqlite_logical_checksum(file_path)
            else:
                file_hash = compute_file_checksum(file_path)
            hasher.update(file_hash.encode())
    return hasher.hexdigest()


def _load_stable_checksums(root: Path) -> dict[str, dict[str, str]]:
    path = root / STABLE_CHECKSUMS_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _record_stable_checksum(
    root: Path, key: str, expected_hash: str, directory: Path
) -> str | None:
    """Record the stable checksum of a raw-verified directory and return it.

    Returns None when the directory holds no Chroma SQLite file.
    """
    if not (directory / _CHROMA_SQLITE_FILENAME).is_file():
        return None
    stable = _load_stable_checksums(root)
    entry = stable.get(key)
    if (
        isinstance(entry, dict)
        and entry.get("expected") == expected_hash
        and _is_sha256(entry.get("stable"))
    ):
        return entry["stable"]
    stable_hash = _stable_directory_checksum(directory)
    stable[key] = {"expected": expected_hash, "stable": stable_hash}
    try:
        (root / STABLE_CHECKSUMS_FILENAME).write_text(
            json.dumps(stable, indent=2, sort_keys=True), encoding="utf-8"
        )
    except OSError as exc:  # read-only data dir: raw verification still works
        logger.warning("Could not record stable bundle checksum: %s", exc)
    return stable_hash


def _verified_stable_checksum(
    root: Path, key: str, expected_hash: str, directory: Path
) -> str | None:
    """Return the actual stable checksum if it matches the recorded one.

    The stable checksum hashes table rows only, so every SQLite file in the
    directory must also pass ``PRAGMA integrity_check``; otherwise a corrupted
    index page would go unnoticed.
    """
    entry = _load_stable_checksums(root).get(key)
    if not isinstance(entry, dict) or entry.get("expected") != expected_hash:
        return None
    if not all(
        _sqlite_integrity_ok(path)
        for path in sorted(directory.rglob(_CHROMA_SQLITE_FILENAME))
        if path.is_file()
    ):
        return None
    actual_stable = _stable_directory_checksum(directory)
    return actual_stable if entry.get("stable") == actual_stable else None


def _verify_bundle_checksums(
    manifest: BundleManifest, target_dir: Path
) -> dict[str, str]:
    """
    Verify all checksums in extracted bundle.

    Args:
        manifest: Bundle manifest
        target_dir: Directory containing extracted files

    Raises:
        ValueError: If any checksum fails
    """
    if not manifest.checksums:
        raise ValueError("Bundle checksum inventory is empty")

    root = target_dir.resolve()
    failed = []
    verified: dict[str, str] = {}

    for filename, expected_hash in manifest.checksums.items():
        normalized, is_directory = _normalize_checksum_key(filename)
        if normalized in verified:
            raise ValueError(f"Duplicate normalized bundle checksum path: {normalized}")
        portable = normalized.rstrip("/")
        target = root.joinpath(*PurePosixPath(portable).parts)
        _reject_symlink_components(root, target)
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(root):
            raise ValueError(f"Bundle checksum path escapes data root: {filename}")
        if not isinstance(expected_hash, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", expected_hash
        ):
            raise ValueError(f"Invalid SHA-256 checksum for bundle path: {filename}")

        if is_directory:
            # Directory checksum
            if resolved_target.is_dir():
                descendants = list(resolved_target.rglob("*"))
                for path in descendants:
                    _reject_symlink_components(root, path)
                    if not path.resolve().is_relative_to(root):
                        raise ValueError(
                            f"Bundle checksum path escapes data root: {filename}"
                        )
                if any(path.is_symlink() for path in descendants):
                    raise ValueError(
                        f"Bundle checksum directory must not contain symlinks: {filename}"
                    )
                # The inventory records hashes actually computed from the
                # data. Directories holding chroma.sqlite3 report their stable
                # (lock-row tolerant) checksum on both paths, so the identity
                # does not change every time Chroma opens the index.
                actual_hash = compute_directory_checksum(resolved_target)
                if actual_hash == expected_hash:
                    stable_hash = _record_stable_checksum(
                        root, normalized, expected_hash, resolved_target
                    )
                    verified[normalized] = stable_hash or actual_hash
                else:
                    stable_hash = _verified_stable_checksum(
                        root, normalized, expected_hash, resolved_target
                    )
                    if stable_hash is not None:
                        verified[normalized] = stable_hash
                    else:
                        failed.append(filename)
            else:
                failed.append(f"{filename} (missing)")
        else:
            # File checksum
            if resolved_target.is_file():
                actual_hash = compute_file_checksum(resolved_target)
                if actual_hash != expected_hash:
                    failed.append(filename)
                else:
                    verified[normalized] = actual_hash
            else:
                failed.append(f"{filename} (missing)")

    if failed:
        raise ValueError(f"Checksum verification failed for: {', '.join(failed)}")

    logger.info("All checksums verified successfully")
    return verified


def list_available_bundles(
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    List available bundles that can be created from local data.

    A model with both a single-vector and a multi-vector index is listed twice.

    Args:
        data_dir: Data directory to check

    Returns:
        List of bundle info dicts with model_name, model_slug, multi_vector, status
    """
    from phentrieve.config import BENCHMARK_MODELS

    index_base_dir = _source_index_dir(
        data_dir, generate_collection_name(BENCHMARK_MODELS[0])
    )

    existing_collections: set[str] | None = None
    if (index_base_dir / "chroma.sqlite3").exists():
        client: Any = None
        try:
            import chromadb

            vector_store_config = VectorStoreConfig(
                path=str(index_base_dir),
                collection_name="_bundle_list_probe",
            )
            client = chromadb.PersistentClient(
                path=str(index_base_dir),
                settings=vector_store_config.to_chromadb_settings(),
            )
            existing_collections = {
                _collection_name(c) for c in client.list_collections()
            }
        except Exception as e:
            logger.warning(f"Could not list ChromaDB collections: {e}")
            existing_collections = None
        finally:
            if client is not None:
                client.close()

    bundles = []

    # Check each benchmark model against the single collection snapshot
    for model_name in BENCHMARK_MODELS:
        base_name = generate_collection_name(model_name)
        ready = [
            multi_vector
            for multi_vector, name in (
                (False, base_name),
                (True, f"{base_name}_multi"),
            )
            if (
                name in existing_collections
                if existing_collections is not None
                else _verify_collection_exists(index_base_dir, name)
            )
        ]
        for multi_vector in ready or [DEFAULT_MULTI_VECTOR]:
            bundles.append(
                {
                    "model_name": model_name,
                    "model_slug": get_model_slug(model_name),
                    "multi_vector": multi_vector,
                    "status": "ready" if ready else "missing_index",
                    "index_path": str(index_base_dir) if ready else None,
                }
            )

    return bundles
