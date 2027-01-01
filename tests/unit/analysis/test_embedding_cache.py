"""Unit tests for phentrieve.analysis.embedding_cache."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import chromadb
import numpy as np
import pytest

from phentrieve.analysis.embedding_cache import (
    load_cached_embeddings,
    remove_legacy_cache,
)
from phentrieve.config import VectorStoreConfig
from phentrieve.utils import generate_collection_name

MODEL = "FremyCompany/BioLORD-2023-M"


def _make_mock_client_with_collection(
    ids, embeddings, collection_id="build-1"
) -> MagicMock:
    """Return a mock chromadb.PersistentClient that exposes a collection
    whose .get(include=['embeddings']) returns the given ids/embeddings."""
    client = MagicMock()
    collection = MagicMock()
    collection.id = collection_id
    collection.get.return_value = {
        "ids": list(ids),
        "embeddings": [list(row) for row in embeddings],
    }
    client.get_collection.return_value = collection
    return client


def test_embedding_cache_first_call_reads_chroma_and_writes_files(tmp_path):
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    ids = ["HP:0000001", "HP:0000002", "HP:0000003"]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    client = _make_mock_client_with_collection(ids, vecs)

    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=client,
    ):
        got_ids, got_vecs = load_cached_embeddings(
            model_name="FremyCompany/BioLORD-2023-M",
            index_dir_override=str(index_dir),
        )

    assert got_ids == ids
    np.testing.assert_allclose(got_vecs, vecs)

    # The index directory is covered by a bundle checksum and must not change.
    assert list(index_dir.iterdir()) == []
    cache_root = tmp_path / "ontology_fidelity_cache" / "indexes"
    subdirs = list(cache_root.iterdir())
    assert len(subdirs) == 1
    cache_dir = subdirs[0]
    assert (cache_dir / "embeddings.npy").exists()
    assert (cache_dir / "hpo_ids.json").exists()
    assert (cache_dir / "meta.json").exists()
    meta = json.loads((cache_dir / "meta.json").read_text())
    assert meta["model_name"] == "FremyCompany/BioLORD-2023-M"
    assert meta["n_terms"] == 3
    assert meta["dim"] == 2


def test_embedding_cache_uses_telemetry_disabled_chromadb_settings(tmp_path):
    ids = ["HP:0000001"]
    vecs = np.array([[1.0, 0.0]], dtype=np.float32)
    client = _make_mock_client_with_collection(ids, vecs)

    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=client,
    ) as mock_client_class:
        load_cached_embeddings(
            model_name="FremyCompany/BioLORD-2023-M",
            index_dir_override=str(tmp_path),
        )

    settings = mock_client_class.call_args.kwargs["settings"]
    assert settings.anonymized_telemetry is False
    assert settings.is_persistent is True


def test_embedding_cache_second_call_does_not_read_embeddings_from_chroma(tmp_path):
    ids = ["HP:0000001", "HP:0000002"]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    client = _make_mock_client_with_collection(ids, vecs)

    # Warm the cache.
    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=client,
    ):
        load_cached_embeddings(
            "FremyCompany/BioLORD-2023-M", index_dir_override=str(tmp_path)
        )

    client.get_collection.return_value.get.side_effect = AssertionError(
        "should not be called"
    )
    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=client,
    ):
        got_ids, got_vecs = load_cached_embeddings(
            "FremyCompany/BioLORD-2023-M", index_dir_override=str(tmp_path)
        )

    assert got_ids == ids
    np.testing.assert_allclose(got_vecs, vecs)


def test_embedding_cache_refresh_overwrites(tmp_path):
    ids_v1 = ["HP:0000001", "HP:0000002"]
    vecs_v1 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ids_v2 = ["HP:0000001", "HP:0000002", "HP:0000003"]
    vecs_v2 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=_make_mock_client_with_collection(ids_v1, vecs_v1),
    ):
        load_cached_embeddings(
            "FremyCompany/BioLORD-2023-M", index_dir_override=str(tmp_path)
        )

    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=_make_mock_client_with_collection(ids_v2, vecs_v2),
    ):
        got_ids, got_vecs = load_cached_embeddings(
            "FremyCompany/BioLORD-2023-M",
            refresh=True,
            index_dir_override=str(tmp_path),
        )

    assert got_ids == ids_v2
    assert got_vecs.shape == (3, 2)


def test_embedding_cache_missing_collection_raises(tmp_path):
    client = MagicMock()
    client.get_collection.side_effect = ValueError("not found")
    with patch(
        "phentrieve.analysis.embedding_cache.chromadb.PersistentClient",
        return_value=client,
    ):
        with pytest.raises(FileNotFoundError):
            load_cached_embeddings(
                "FremyCompany/BioLORD-2023-M", index_dir_override=str(tmp_path)
            )


def _create_collection(index_dir, vectors, *, replace=False):
    client = chromadb.PersistentClient(
        path=str(index_dir),
        settings=VectorStoreConfig(
            path=str(index_dir), collection_name="unused"
        ).to_chromadb_settings(),
    )
    name = generate_collection_name(MODEL)
    if replace:
        client.delete_collection(name)
    collection = client.create_collection(name)
    collection.add(
        ids=[f"HP:000000{i}" for i in range(1, len(vectors) + 1)], embeddings=vectors
    )


def test_cache_is_not_used_after_the_index_was_rebuilt(tmp_path):
    index_dir = tmp_path / "indexes"
    _create_collection(index_dir, [[1.0, 0.0], [0.0, 1.0]])
    load_cached_embeddings(MODEL, index_dir_override=str(index_dir))

    _create_collection(index_dir, [[3.0, 0.0], [0.0, 3.0]], replace=True)
    ids, vectors = load_cached_embeddings(MODEL, index_dir_override=str(index_dir))

    rows = dict(zip(ids, vectors.tolist(), strict=True))
    assert rows == {"HP:0000001": [3.0, 0.0], "HP:0000002": [0.0, 3.0]}


def test_loading_works_when_the_cache_cannot_be_written(tmp_path):
    index_dir = tmp_path / "indexes"
    _create_collection(index_dir, [[1.0, 0.0]])
    (tmp_path / "ontology_fidelity_cache").write_text("a file, not a directory")

    ids, _ = load_cached_embeddings(MODEL, index_dir_override=str(index_dir))

    assert ids == ["HP:0000001"]


def test_old_cache_inside_the_index_directory_is_removed(tmp_path):
    old_cache = tmp_path / "ontology_fidelity_cache" / "collection"
    old_cache.mkdir(parents=True)
    for name in ("embeddings.npy", "hpo_ids.json", "meta.json"):
        (old_cache / name).write_text("x")
    (tmp_path / "chroma.sqlite3").write_text("index")

    remove_legacy_cache(tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == ["chroma.sqlite3"]


def test_removing_the_old_cache_keeps_files_of_others(tmp_path):
    index_dir = tmp_path / "indexes"
    old_cache = index_dir / "ontology_fidelity_cache"
    own, linked_target = old_cache / "collection", tmp_path / "elsewhere"
    own.mkdir(parents=True)
    linked_target.mkdir()
    (own / "meta.json").write_text("x")
    (own / "notes.txt").write_text("mine")
    (linked_target / "meta.json").write_text("mine")
    (old_cache / "linked").symlink_to(linked_target, target_is_directory=True)

    remove_legacy_cache(index_dir)

    assert [path.name for path in own.iterdir()] == ["notes.txt"]
    assert (linked_target / "meta.json").read_text() == "mine"
