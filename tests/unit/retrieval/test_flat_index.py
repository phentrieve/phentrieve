"""Unit tests for mmap flat vector index, DenseRetriever backend selection, and LRU cache."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import chromadb
import numpy as np
import pytest

from phentrieve.indexing import chromadb_indexer
from phentrieve.retrieval import dense_retriever, flat_index
from phentrieve.retrieval.aggregation import AggregationStrategy
from phentrieve.retrieval.dense_retriever import (
    DenseRetriever,
    _resolve_model_device,
)
from phentrieve.retrieval.flat_index import (
    FlatVectorCollection,
    delete_flat_index,
    export_flat_index_from_chroma,
    flat_index_paths,
    load_flat_index,
    write_flat_index,
)
from phentrieve.utils import generate_collection_name

pytestmark = pytest.mark.unit


def _sample_data():
    embeddings = np.array(
        [
            [3.0, 4.0, 0.0],  # unit: [0.6, 0.8, 0.0]
            [0.0, 2.0, 0.0],  # unit: [0.0, 1.0, 0.0]
            [0.0, 0.0, 5.0],  # unit: [0.0, 0.0, 1.0]
            [0.0, 0.0, 0.0],  # zero vector stays zero
        ],
        dtype=np.float32,
    )
    ids = [
        "HP:0001__label__0",
        "HP:0001__syn__0",
        "HP:0002__label__0",
        "HP:0003__label__0",
    ]
    metadatas = [
        {"hpo_id": "HP:0001", "component": "label", "label": "Seizure"},
        {"hpo_id": "HP:0001", "component": "synonym", "label": "Seizure"},
        {"hpo_id": "HP:0002", "component": "label", "label": "Ataxia"},
        {"hpo_id": "HP:0003", "component": "label", "label": "Zero"},
    ]
    documents = ["Seizure", "Convulsions", "Ataxia", "Zero"]
    col_meta = {
        "hnsw:space": "cosine",
        "index_type": "multi_vector",
        "expected_document_count": 4,
    }
    return embeddings, ids, metadatas, documents, col_meta


class TestFlatIndexPersistence:
    def test_write_load_roundtrip_mmap_and_sha256(self, tmp_path: Path) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        vec_path, meta_path = write_flat_index(
            tmp_path,
            "test_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        assert vec_path.is_file() and meta_path.is_file()

        col = load_flat_index(tmp_path, "test_col", verify_sha256=True)
        assert col is not None
        try:
            assert col.count() == 4
            assert col._is_flat_exact is True
            assert col.name == "test_col"
            assert col.metadata == col_meta
            assert isinstance(col.vectors, np.memmap)
            assert col.vectors.dtype == np.float32
            assert col.vectors.shape == (4, 3)
            # Rows L2-normalized and stably reordered by component (labels first, zero vector stays zero)
            np.testing.assert_allclose(col.vectors[0], [0.6, 0.8, 0.0], atol=1e-6)
            np.testing.assert_allclose(col.vectors[2], [0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(col.vectors[3], [0.0, 1.0, 0.0], atol=1e-6)
        finally:
            col.close()

        # Corrupt vector bytes -> sha256 verification fails
        with vec_path.open("r+b") as fh:
            fh.seek(-1, os.SEEK_END)
            b = fh.read(1)
            fh.seek(-1, os.SEEK_END)
            fh.write(bytes([b[0] ^ 0xFF]))
        assert load_flat_index(tmp_path, "test_col", verify_sha256=True) is None

    def test_write_validation_and_delete(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="2D"):
            write_flat_index(
                tmp_path,
                "bad",
                embeddings=np.array([1.0, 2.0], dtype=np.float32),
                ids=["a"],
                metadatas=[{}],
                documents=["d"],
            )
        with pytest.raises(ValueError, match="Length mismatch"):
            write_flat_index(
                tmp_path,
                "bad",
                embeddings=np.ones((2, 3), dtype=np.float32),
                ids=["a"],
                metadatas=[{}, {}],
                documents=["d1", "d2"],
            )

        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        vec_path, meta_path = write_flat_index(
            tmp_path,
            "del_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        delete_flat_index(tmp_path, "del_col")
        assert not vec_path.exists() and not meta_path.exists()
        delete_flat_index(tmp_path, "del_col")  # idempotent

    @pytest.mark.parametrize(
        "bad_name",
        [
            "",
            "../evil",
            "/tmp/evil",  # noqa: S108
            "sub/col",
            "sub\\col",
            ".",
            "..",
            "a..b",
        ],
    )
    def test_flat_index_paths_rejects_path_traversal(
        self, tmp_path: Path, bad_name: str
    ) -> None:
        with pytest.raises(ValueError):
            flat_index_paths(tmp_path, bad_name)

    def test_write_renames_vectors_before_meta_and_cleans_part_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        replaced: list[tuple[str, str]] = []
        orig_replace = Path.replace

        def _spy_replace(self_path: Path, target: Path) -> Path:
            replaced.append((self_path.name, target.name))
            return orig_replace(self_path, target)

        monkeypatch.setattr(Path, "replace", _spy_replace)
        write_flat_index(
            tmp_path,
            "order_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        assert len(replaced) == 2
        assert replaced[0][1] == "order_col.vectors.npy"
        assert replaced[1][1] == "order_col.meta.json"
        assert f".{os.getpid()}." in replaced[0][0]
        assert replaced[0][0].endswith(".part")
        assert list(tmp_path.glob("*.part")) == []

        # Failure during second replace cleans up remaining .part files
        def _fail_meta_replace(self_path: Path, target: Path) -> Path:
            if target.name.endswith(".meta.json"):
                raise OSError("simulated rename failure")
            return orig_replace(self_path, target)

        monkeypatch.setattr(Path, "replace", _fail_meta_replace)
        with pytest.raises(OSError, match="simulated rename failure"):
            write_flat_index(
                tmp_path,
                "fail_col",
                embeddings=embeddings,
                ids=ids,
                metadatas=metadatas,
                documents=documents,
                collection_metadata=col_meta,
            )
        assert list(tmp_path.glob("*.part")) == []

    def test_load_ignores_chroma_mtime_and_rejects_invalid_metadata(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        _, meta_path = write_flat_index(
            tmp_path,
            "valid_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )

        # Touching chroma.sqlite3 newer does NOT falsely invalidate a valid sidecar
        chroma_db = tmp_path / "chroma.sqlite3"
        chroma_db.write_bytes(b"sqlite")
        meta_mtime = meta_path.stat().st_mtime
        os.utime(chroma_db, (meta_mtime + 10.0, meta_mtime + 10.0))
        loaded = load_flat_index(tmp_path, "valid_col")
        assert loaded is not None
        loaded.close()

        # Legacy format_version == 1 -> None with INFO log (triggers v2 re-export in auto mode)
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        assert payload["format_version"] == 2
        payload["format_version"] = 1
        meta_path.write_text(json.dumps(payload), encoding="utf-8")
        with caplog.at_level("INFO"):
            assert load_flat_index(tmp_path, "valid_col") is None
        assert any(
            "format_version=1" in rec.message and "expected 2" in rec.message
            for rec in caplog.records
        )

        # Wrong format_version -> None
        caplog.clear()
        payload["format_version"] = 999
        meta_path.write_text(json.dumps(payload), encoding="utf-8")
        with caplog.at_level("INFO"):
            assert load_flat_index(tmp_path, "valid_col") is None
        assert any(
            "format_version=999" in rec.message and "expected 2" in rec.message
            for rec in caplog.records
        )

        # expected_document_count mismatch -> None
        payload["format_version"] = flat_index.FLAT_INDEX_FORMAT_VERSION
        payload["metadata"]["expected_document_count"] = 99
        meta_path.write_text(json.dumps(payload), encoding="utf-8")
        assert load_flat_index(tmp_path, "valid_col") is None

    def test_write_reorders_components_contiguously_and_loads_v2_slices(
        self, tmp_path: Path
    ) -> None:
        # Interleaved definition, synonym, label, other, missing-component rows
        embeddings = np.array(
            [
                [0.0, 0.0, 1.0],  # def 0
                [0.0, 1.0, 0.0],  # syn 0
                [1.0, 0.0, 0.0],  # label 0
                [0.5, 0.5, 0.0],  # other 0
                [0.0, 0.6, 0.8],  # def 1
                [0.6, 0.8, 0.0],  # label 1
                [0.8, 0.6, 0.0],  # syn 1
                [0.0, 0.8, 0.6],  # missing component
            ],
            dtype=np.float32,
        )
        ids = [
            "HP:0001__def__0",
            "HP:0001__syn__0",
            "HP:0001__label__0",
            "HP:0001__other__0",
            "HP:0002__def__0",
            "HP:0002__label__0",
            "HP:0002__syn__0",
            "HP:0003__none__0",
        ]
        metadatas = [
            {"hpo_id": "HP:0001", "component": "definition", "label": "T1"},
            {"hpo_id": "HP:0001", "component": "synonym", "label": "T1"},
            {"hpo_id": "HP:0001", "component": "label", "label": "T1"},
            {"hpo_id": "HP:0001", "component": "custom", "label": "T1"},
            {"hpo_id": "HP:0002", "component": "definition", "label": "T2"},
            {"hpo_id": "HP:0002", "component": "label", "label": "T2"},
            {"hpo_id": "HP:0002", "component": "synonym", "label": "T2"},
            {"hpo_id": "HP:0003", "label": "T3"},
        ]
        documents = [f"doc_{i}" for i in range(len(ids))]

        _, meta_path = write_flat_index(
            tmp_path,
            "contig_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={"index_type": "multi_vector"},
        )
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        assert payload["format_version"] == 2
        assert payload["ids"] == [
            "HP:0001__label__0",
            "HP:0002__label__0",
            "HP:0001__syn__0",
            "HP:0002__syn__0",
            "HP:0001__def__0",
            "HP:0002__def__0",
            "HP:0001__other__0",
            "HP:0003__none__0",
        ]
        assert payload["documents"] == [
            "doc_2",
            "doc_5",
            "doc_1",
            "doc_6",
            "doc_0",
            "doc_4",
            "doc_3",
            "doc_7",
        ]
        assert "component_slices" not in payload

        col = load_flat_index(tmp_path, "contig_col")
        assert col is not None
        try:
            assert col._component_slices == {
                "label": (0, 2),
                "synonym": (2, 4),
                "definition": (4, 6),
                "custom": (6, 7),
            }
            np.testing.assert_allclose(col.vectors[0], [1.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(col.vectors[2], [0.0, 1.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(col.vectors[4], [0.0, 0.0, 1.0], atol=1e-6)
        finally:
            col.close()


class TestFlatVectorCollectionQueryAndGet:
    def test_query_exact_cosine_filtering_and_include(self, tmp_path: Path) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "q_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "q_col")
        assert col is not None
        try:
            # Query with unnormalized list-of-lists
            res = col.query([[0.0, 10.0, 0.0], [0.0, 0.0, 2.0]], n_results=2)
            assert res["ids"] == [
                ["HP:0001__syn__0", "HP:0001__label__0"],
                ["HP:0002__label__0", "HP:0001__label__0"],
            ]
            assert res["distances"][0][0] == pytest.approx(0.0, abs=1e-6)
            assert res["distances"][0][1] == pytest.approx(0.2, abs=1e-6)
            assert "metadatas" in res and "documents" in res

            # Filter by component before matmul
            label_only = col.query(
                np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
                n_results=2,
                where={"component": "label"},
                include=["metadatas", "distances"],
            )
            assert label_only["ids"] == [["HP:0001__label__0", "HP:0002__label__0"]]
            assert "documents" not in label_only

            # Filter by hpo_id $in
            subset = col.query(
                [[0.0, 1.0, 0.0]],
                n_results=5,
                where={"hpo_id": {"$in": ["HP:0002", "HP:0003"]}},
            )
            assert set(subset["ids"][0]) == {"HP:0002__label__0", "HP:0003__label__0"}
            assert subset["ids"][0][0] == "HP:0002__label__0"  # deterministic tie-break
        finally:
            col.close()

    def test_get_by_ids_where_pagination_and_embeddings(self, tmp_path: Path) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "g_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "g_col")
        assert col is not None
        try:
            by_hpo = col.get(
                where={"hpo_id": {"$in": ["HP:0001"]}},
                include=["embeddings", "metadatas", "documents"],
            )
            assert by_hpo["ids"] == ["HP:0001__label__0", "HP:0001__syn__0"]
            assert by_hpo["embeddings"].shape == (2, 3)

            paged = col.get(limit=2, offset=1, include=["documents"])
            assert paged["ids"] == ["HP:0002__label__0", "HP:0003__label__0"]
            assert paged["documents"] == ["Ataxia", "Zero"]
            assert "metadatas" not in paged

            by_ids = col.get(ids=["HP:0002__label__0", "MISSING"])
            assert by_ids["ids"] == ["HP:0002__label__0"]

            by_ids_and_where = col.get(
                ids=["HP:0001__label__0", "HP:0001__syn__0", "HP:0002__label__0"],
                where={"component": "label"},
            )
            assert by_ids_and_where["ids"] == ["HP:0001__label__0", "HP:0002__label__0"]
        finally:
            col.close()

    def test_query_edge_cases_zero_n_over_count_empty_and_zero_norm(
        self, tmp_path: Path
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "edge_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "edge_col")
        assert col is not None
        try:
            # n_results == 0 and negative return empty cleanly
            res_zero = col.query([[0.0, 1.0, 0.0]], n_results=0)
            assert res_zero["ids"] == [[]]
            assert res_zero["distances"] == [[]]
            res_neg = col.query([[0.0, 1.0, 0.0]], n_results=-3)
            assert res_neg["ids"] == [[]]

            # n_results > count() returns all rows
            res_over = col.query([[0.0, 1.0, 0.0]], n_results=50)
            assert len(res_over["ids"][0]) == 4

            # Zero-norm query vector returns finite distances (1.0) without NaN
            res_znorm = col.query([[0.0, 0.0, 0.0]], n_results=2)
            assert len(res_znorm["ids"][0]) == 2
            assert all(np.isfinite(d) for d in res_znorm["distances"][0])
            assert res_znorm["distances"][0] == [pytest.approx(1.0), pytest.approx(1.0)]
        finally:
            col.close()

        # Empty collection (count == 0)
        empty_col = FlatVectorCollection(
            name="empty",
            metadata={},
            vectors=np.empty((0, 3), dtype=np.float32),
            ids=[],
            metadatas=[],
            documents=[],
        )
        assert empty_col.count() == 0
        assert empty_col.query([[1.0, 0.0, 0.0]], n_results=5)["ids"] == [[]]
        assert (
            empty_col.get(include=["embeddings", "metadatas", "documents"])["ids"] == []
        )

    def test_query_and_get_after_close_return_empty_cleanly(
        self, tmp_path: Path
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "close_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "close_col")
        assert col is not None
        col.close()
        col.close()  # idempotent

        assert col.count() == 0
        assert col.vectors.shape == (0, 0)
        assert col._component_slices == {}
        q_res = col.query([[0.0, 1.0, 0.0]], n_results=3)
        assert q_res == {
            "ids": [[]],
            "distances": [[]],
            "metadatas": [[]],
            "documents": [[]],
        }
        g_res = col.get(include=["embeddings", "metadatas", "documents"])
        assert g_res["ids"] == []
        assert g_res["metadatas"] == []
        assert g_res["documents"] == []
        assert g_res["embeddings"].shape == (0, 0)

    def test_contiguous_slice_zero_copy_and_bit_exact_vs_interleaved(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(42)
        raw_vectors = rng.standard_normal((12, 8)).astype(np.float32)
        unit_vectors = flat_index._l2_normalize(raw_vectors)
        components = [
            "definition",
            "label",
            "synonym",
            "label",
            "definition",
            "synonym",
            "label",
            "synonym",
            "definition",
            "label",
            "synonym",
            "definition",
        ]
        ids = [f"HP:{i:04d}__{comp}__0" for i, comp in enumerate(components)]
        metadatas = [
            {"hpo_id": f"HP:{i:04d}", "component": comp, "label": f"Term {i}"}
            for i, comp in enumerate(components)
        ]
        documents = [f"Doc {i}" for i in range(len(components))]

        # Manually constructed interleaved collection (non-contiguous components -> fallback)
        interleaved = FlatVectorCollection(
            name="interleaved",
            metadata={"index_type": "multi_vector"},
            vectors=unit_vectors.copy(),
            ids=list(ids),
            metadatas=[dict(m) for m in metadatas],
            documents=list(documents),
        )
        assert interleaved._component_slices == {}
        assert interleaved._contiguous_slice_for_where({"component": "label"}) is None
        assert (
            interleaved._contiguous_slice_for_where(
                {"component": {"$in": ["label", "synonym"]}}
            )
            is None
        )

        # Persisted v2 collection (reordered into contiguous blocks)
        write_flat_index(
            tmp_path,
            "contiguous",
            embeddings=raw_vectors,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={"index_type": "multi_vector"},
        )
        contiguous = load_flat_index(tmp_path, "contiguous")
        assert contiguous is not None
        try:
            assert contiguous._component_slices == {
                "label": (0, 4),
                "synonym": (4, 8),
                "definition": (8, 12),
            }
            assert contiguous._contiguous_slice_for_where({"component": "label"}) == (
                0,
                4,
            )
            assert contiguous._contiguous_slice_for_where({"component": "synonym"}) == (
                4,
                8,
            )
            assert contiguous._contiguous_slice_for_where(
                {"component": {"$in": ["label", "synonym"]}}
            ) == (0, 8)
            assert contiguous._contiguous_slice_for_where(
                {"component": {"$in": ["synonym", "definition"]}}
            ) == (4, 12)
            assert (
                contiguous._contiguous_slice_for_where(
                    {"component": {"$in": ["label", "definition"]}}
                )
                is None
            )
            assert (
                contiguous._contiguous_slice_for_where(
                    {"component": "label", "hpo_id": "HP:0001"}
                )
                is None
            )
            assert contiguous._contiguous_slice_for_where({"component": "missing"}) == (
                0,
                0,
            )

            # In-memory contiguous FlatVectorCollection gets identical slices
            in_mem_contig = FlatVectorCollection(
                name="in_mem_contig",
                metadata={},
                vectors=np.array(contiguous.vectors, copy=True),
                ids=list(contiguous._ids),
                metadatas=list(contiguous._metadatas),
                documents=list(contiguous._documents),
            )
            assert in_mem_contig._component_slices == contiguous._component_slices

            queries = rng.standard_normal((3, 8)).astype(np.float32)

            # Assert contiguous queries never fall back to _matching_rows
            orig_matching_rows = contiguous._matching_rows

            def _forbid_matching_rows(*_args, **_kwargs):
                raise AssertionError(
                    "_matching_rows must not be called for contiguous component slices"
                )

            contiguous._matching_rows = _forbid_matching_rows  # type: ignore[method-assign]
            for where in (
                {"component": "label"},
                {"component": "synonym"},
                {"component": {"$in": ["label", "synonym"]}},
                {"component": "missing"},
            ):
                got = contiguous.query(queries, n_results=5, where=where)
                expected = interleaved.query(queries, n_results=5, where=where)
                assert got["ids"] == expected["ids"]
                assert got["distances"] == expected["distances"]

            # Non-contiguous filter falls back cleanly to _matching_rows
            contiguous._matching_rows = orig_matching_rows  # type: ignore[method-assign]
            non_contig_where = {"component": {"$in": ["label", "definition"]}}
            got_nc = contiguous.query(queries, n_results=5, where=non_contig_where)
            exp_nc = interleaved.query(queries, n_results=5, where=non_contig_where)
            assert got_nc["ids"] == exp_nc["ids"]
            assert got_nc["distances"] == exp_nc["distances"]
        finally:
            contiguous.close()
            interleaved.close()


class TestFlatIndexExport:
    def test_export_paginates_and_handles_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        get_calls: list[tuple[int, int]] = []

        class _FakeChroma:
            name = "paged_col"
            metadata = col_meta

            def count(self) -> int:
                return len(ids)

            def get(self, *, limit: int, offset: int, include: list[str]):
                get_calls.append((limit, offset))
                return {
                    "ids": ids[offset : offset + limit],
                    "embeddings": embeddings[offset : offset + limit].tolist(),
                    "metadatas": metadatas[offset : offset + limit],
                    "documents": documents[offset : offset + limit],
                }

        monkeypatch.setattr(flat_index, "_EXPORT_BATCH_SIZE", 2)
        exported = export_flat_index_from_chroma(_FakeChroma(), tmp_path)
        assert exported is not None
        try:
            assert get_calls == [(2, 0), (2, 2)]
            assert exported.count() == 4
        finally:
            exported.close()

        # OSError during write returns None cleanly
        def _fail_write(*_args, **_kwargs):
            raise OSError("Read-only file system")

        monkeypatch.setattr(flat_index, "write_flat_index", _fail_write)
        assert export_flat_index_from_chroma(_FakeChroma(), tmp_path) is None


class TestDenseRetrieverFlatAndCache:
    def test_connect_collection_uses_flat_without_importing_chromadb(
        self, tmp_path: Path
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        model_name = "unit/flat-only-model"
        col_name = generate_collection_name(model_name)
        write_flat_index(
            tmp_path,
            col_name,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )

        # Subprocess verifies chromadb is never imported when flat sidecar exists
        code = (
            "import sys; "
            "from pathlib import Path; "
            "from phentrieve.retrieval.dense_retriever import DenseRetriever; "
            f"res = DenseRetriever.connect_collection({model_name!r}, index_dir=Path({str(tmp_path)!r})); "
            "assert res is not None and getattr(res[0], '_is_flat_exact', False) is True; "
            "assert 'chromadb' not in sys.modules; "
            "res[0].close()"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr

    def test_connect_collection_backend_modes_and_auto_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_name = "unit/auto-export-model"
        col_name = generate_collection_name(model_name)
        embeddings, ids, metadatas, documents, col_meta = _sample_data()

        # Backend=flat fails cleanly when flat files are absent
        monkeypatch.setenv("PHENTRIEVE_VECTOR_BACKEND", "flat")
        assert DenseRetriever.connect_collection(model_name, index_dir=tmp_path) is None

        # Build a real ChromaDB collection (without flat sidecar)
        client = chromadb.PersistentClient(path=str(tmp_path))
        chroma_col = client.create_collection(name=col_name, metadata=col_meta)
        chroma_col.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=documents,
        )
        client.close()

        # Backend=auto connects to ChromaDB, exports flat sidecar, and returns FlatVectorCollection
        monkeypatch.setenv("PHENTRIEVE_VECTOR_BACKEND", "auto")
        connected = DenseRetriever.connect_collection(model_name, index_dir=tmp_path)
        assert connected is not None
        flat_col, _ = connected
        assert isinstance(flat_col, FlatVectorCollection)
        assert flat_col.count() == 4
        flat_col.close()
        vec_path, meta_path = flat_index_paths(tmp_path, col_name)
        assert vec_path.is_file() and meta_path.is_file()

        # Backend=chromadb forces ChromaDB even when flat sidecar exists
        monkeypatch.setenv("PHENTRIEVE_VECTOR_BACKEND", "chromadb")
        connected_chroma = DenseRetriever.connect_collection(
            model_name, index_dir=tmp_path
        )
        assert connected_chroma is not None
        chroma_res, _ = connected_chroma
        assert not isinstance(chroma_res, FlatVectorCollection)
        DenseRetriever(Mock(), chroma_res).close()

    def test_query_batch_flat_exact_skips_slicing_and_keeps_overfetch(self) -> None:
        seen_calls: list[dict] = []

        class _SpyFlat:
            _is_flat_exact = True
            metadata = {"hnsw:space": "cosine"}

            def query(self, *, query_embeddings, n_results, include, where=None):
                seen_calls.append(
                    {
                        "type": type(query_embeddings),
                        "shape": getattr(query_embeddings, "shape", None),
                        "n_results": n_results,
                        "include": include,
                    }
                )
                n = len(query_embeddings)
                return {
                    "ids": [["HP:0001"] for _ in range(n)],
                    "documents": [["Seizure"] for _ in range(n)],
                    "metadatas": [[{"hpo_id": "HP:0001"}] for _ in range(n)],
                    "distances": [[0.1] for _ in range(n)],
                }

        n_texts = 100  # > CHROMA_QUERY_BATCH_SIZE (64)
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.ones(
                (len(texts), 3), dtype=np.float32
            ),
        )
        retriever = DenseRetriever(fake_model, _SpyFlat())  # type: ignore[arg-type]
        results = retriever.query_batch([f"t{i}" for i in range(n_texts)], n_results=5)

        assert len(results) == n_texts
        assert len(seen_calls) == 1
        assert seen_calls[0]["type"] is np.ndarray
        assert seen_calls[0]["shape"] == (n_texts, 3)
        assert seen_calls[0]["n_results"] == 15

    def test_label_only_flat_pushes_where_and_returns_exact_n_results(
        self, tmp_path: Path
    ) -> None:
        # 20 synonym rows align perfectly with query [1, 0, 0], while 3 label rows
        # score lower — without pushing where={"component": "label"}, a small top-k
        # would fill with synonyms and under-return labels.
        vectors_list = [[1.0, 0.0, 0.0] for _ in range(20)] + [
            [0.7, 0.71, 0.0],
            [0.6, 0.8, 0.0],
            [0.5, 0.86, 0.0],
        ]
        ids = [f"HP:100{i:02d}__syn__0" for i in range(20)] + [
            "HP:0000001__label__0",
            "HP:0000002__label__0",
            "HP:0000003__label__0",
        ]
        metadatas = [
            {
                "hpo_id": f"HP:100{i:02d}",
                "component": "synonym",
                "label": f"SynTerm {i}",
            }
            for i in range(20)
        ] + [
            {"hpo_id": "HP:0000001", "component": "label", "label": "LabelOne"},
            {"hpo_id": "HP:0000002", "component": "label", "label": "LabelTwo"},
            {"hpo_id": "HP:0000003", "component": "label", "label": "LabelThree"},
        ]
        documents = [m["label"] for m in metadatas]
        write_flat_index(
            tmp_path,
            "label_only_col",
            embeddings=np.asarray(vectors_list, dtype=np.float32),
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={
                "hnsw:space": "cosine",
                "index_type": "multi_vector",
                "expected_document_count": len(ids),
            },
        )
        col = load_flat_index(tmp_path, "label_only_col")
        assert col is not None
        seen_wheres: list[dict | None] = []
        orig_query = col.query

        def _spy_query(*args, **kwargs):
            seen_wheres.append(kwargs.get("where"))
            return orig_query(*args, **kwargs)

        col.query = _spy_query  # type: ignore[method-assign]
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        try:
            mv = retriever.query_multi_vector(
                "query",
                n_results=3,
                aggregation_strategy=AggregationStrategy.LABEL_ONLY,
            )
            assert [r["hpo_id"] for r in mv] == [
                "HP:0000001",
                "HP:0000002",
                "HP:0000003",
            ]
            assert seen_wheres[-1] == {"component": "label"}

            batch_mv = retriever.query_batch_multi_vector(
                ["query1", "query2"],
                n_results=3,
                aggregation_strategy=AggregationStrategy.LABEL_ONLY,
            )
            assert len(batch_mv) == 2
            assert batch_mv[0]["ids"] == [["HP:0000001", "HP:0000002", "HP:0000003"]]
            assert seen_wheres[-1] == {"component": "label"}
        finally:
            retriever.close()

    def test_label_synonyms_flat_pushes_where_and_chromadb_receives_none(
        self, tmp_path: Path
    ) -> None:
        # 20 definition rows match query [1, 0, 0] perfectly, while 2 label + 2 synonym
        # rows score lower — pushing where={"component": {"$in": ["label", "synonym"]}}
        # on FlatVectorCollection skips all definitions cleanly.
        vectors_list = [[1.0, 0.0, 0.0] for _ in range(20)] + [
            [0.8, 0.6, 0.0],  # HP:0000001 label
            [0.9, 0.43589, 0.0],  # HP:0000001 synonym (higher than label)
            [0.7, 0.71414, 0.0],  # HP:0000002 label
            [0.5, 0.86603, 0.0],  # HP:0000002 synonym
        ]
        ids = [f"HP:200{i:02d}__def__0" for i in range(20)] + [
            "HP:0000001__label__0",
            "HP:0000001__syn__0",
            "HP:0000002__label__0",
            "HP:0000002__syn__0",
        ]
        metadatas = [
            {
                "hpo_id": f"HP:200{i:02d}",
                "component": "definition",
                "label": f"DefTerm {i}",
            }
            for i in range(20)
        ] + [
            {"hpo_id": "HP:0000001", "component": "label", "label": "TermOne"},
            {
                "hpo_id": "HP:0000001",
                "component": "synonym",
                "label": "TermOne",
                "synonym_text": "SynOne",
            },
            {"hpo_id": "HP:0000002", "component": "label", "label": "TermTwo"},
            {
                "hpo_id": "HP:0000002",
                "component": "synonym",
                "label": "TermTwo",
                "synonym_text": "SynTwo",
            },
        ]
        documents = [m["label"] for m in metadatas]
        write_flat_index(
            tmp_path,
            "label_syn_col",
            embeddings=np.asarray(vectors_list, dtype=np.float32),
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={
                "hnsw:space": "cosine",
                "index_type": "multi_vector",
                "expected_document_count": len(ids),
            },
        )
        col = load_flat_index(tmp_path, "label_syn_col")
        assert col is not None
        seen_wheres: list[dict | None] = []
        orig_query = col.query

        def _spy_query(*args, **kwargs):
            seen_wheres.append(kwargs.get("where"))
            return orig_query(*args, **kwargs)

        col.query = _spy_query  # type: ignore[method-assign]
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        expected_where = {"component": {"$in": ["label", "synonym"]}}
        try:
            for strategy in (
                AggregationStrategy.LABEL_SYNONYMS_MAX,
                AggregationStrategy.LABEL_SYNONYMS_MIN,
                AggregationStrategy.LABEL_SYNONYMS_CONSENSUS,
            ):
                mv = retriever.query_multi_vector(
                    "query",
                    n_results=2,
                    aggregation_strategy=strategy,
                )
                assert [r["hpo_id"] for r in mv] == ["HP:0000001", "HP:0000002"]
                assert seen_wheres[-1] == expected_where

                batch_mv = retriever.query_batch_multi_vector(
                    ["q1", "q2"],
                    n_results=2,
                    aggregation_strategy=strategy,
                )
                assert len(batch_mv) == 2
                assert batch_mv[0]["ids"] == [["HP:0000001", "HP:0000002"]]
                assert seen_wheres[-1] == expected_where

            # allowed_term_ids path works identically with component $in filter
            allowed_mv = retriever.query_multi_vector(
                "query",
                n_results=2,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
                allowed_term_ids={"HP:0000001", "HP:0000002", "HP:20000"},
            )
            assert [r["hpo_id"] for r in allowed_mv] == ["HP:0000001", "HP:0000002"]
            assert allowed_mv[0]["component_scores"]["definition"] is None
        finally:
            retriever.close()

        # ChromaDB collection must NEVER receive a pushed `where` filter
        chroma_wheres: list[dict | None] = []

        class _FakeChromaCol:
            metadata = {"hnsw:space": "cosine", "index_type": "multi_vector"}

            def query(self, *, query_embeddings, n_results, include, where=None):
                chroma_wheres.append(where)
                n = len(query_embeddings)
                return {
                    "ids": [["HP:0000001__label__0"] for _ in range(n)],
                    "metadatas": [
                        [
                            {
                                "hpo_id": "HP:0000001",
                                "component": "label",
                                "label": "TermOne",
                            }
                        ]
                        for _ in range(n)
                    ],
                    "distances": [[0.1] for _ in range(n)],
                }

            def get(self, *, where, include):
                assert where == {"hpo_id": {"$in": ["HP:0000001"]}}
                return {
                    "ids": ["HP:0000001__label__0"],
                    "embeddings": [[1.0, 0.0, 0.0]],
                    "metadatas": [
                        {
                            "hpo_id": "HP:0000001",
                            "component": "label",
                            "label": "TermOne",
                        }
                    ],
                }

        chroma_retriever = DenseRetriever(fake_model, _FakeChromaCol())  # type: ignore[arg-type]
        for strategy in (
            AggregationStrategy.LABEL_ONLY,
            AggregationStrategy.LABEL_SYNONYMS_MAX,
            AggregationStrategy.LABEL_SYNONYMS_MIN,
            AggregationStrategy.LABEL_SYNONYMS_CONSENSUS,
        ):
            chroma_retriever.query_multi_vector(
                "query", n_results=2, aggregation_strategy=strategy
            )
            chroma_retriever.query_batch_multi_vector(
                ["q1", "q2"], n_results=2, aggregation_strategy=strategy
            )
        assert chroma_wheres == [None] * 8

    def test_direct_flat_allowed_term_ids_over_2000_without_get_or_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        n_terms = 2100  # > MAX_EXACT_SUBTREE_IDS (2000)
        angles = np.linspace(0.0, np.pi / 2, n_terms, dtype=np.float32)
        embeddings = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        ids = [f"HP:{i:07d}__label__0" for i in range(n_terms)]
        metadatas = [
            {"hpo_id": f"HP:{i:07d}", "component": "label", "label": f"Term {i}"}
            for i in range(n_terms)
        ]
        documents = [f"Term {i}" for i in range(n_terms)]
        write_flat_index(
            tmp_path,
            "large_subtree_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={
                "hnsw:space": "cosine",
                "index_type": "multi_vector",
                "expected_document_count": n_terms,
            },
        )
        col = load_flat_index(tmp_path, "large_subtree_col")
        assert col is not None

        def _forbid_get(*_args, **_kwargs):
            raise AssertionError(
                "collection.get must not be called for FlatVectorCollection"
            )

        col.get = _forbid_get  # type: ignore[method-assign]
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        allowed = {f"HP:{i:07d}" for i in range(n_terms)}
        try:
            with caplog.at_level("WARNING"):
                top_res = retriever._query_allowed_term_ids(
                    ["q"], allowed_term_ids=allowed, n_results=3
                )
                all_res = retriever._query_allowed_term_ids(
                    ["q"],
                    allowed_term_ids=allowed,
                    n_results=None,
                    where={"component": "label"},
                )

            assert top_res[0]["ids"] == [
                ["HP:0000000__label__0", "HP:0000001__label__0", "HP:0000002__label__0"]
            ]
            assert len(top_res[0]["similarities"][0]) == 3
            assert len(all_res[0]["ids"][0]) == n_terms
            assert not any(
                "MAX_EXACT_SUBTREE_IDS" in rec.message or "HNSW" in rec.message
                for rec in caplog.records
            )
            assert len(retriever._subtree_cache) == 0
            assert len(retriever._flat_subtree_rows_cache) == 2
        finally:
            retriever.close()

    def test_query_multi_vector_inserts_single_cache_entry(
        self, tmp_path: Path
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "single_cache_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "single_cache_col")
        assert col is not None
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        try:
            retriever.query_multi_vector("seizure", n_results=2)
            assert len(retriever._query_cache) == 1
            only_key = next(iter(retriever._query_cache))
            assert only_key[0] == "multi_vector"
        finally:
            retriever.close()

    def test_single_term_lru_cache_hit_isolation_eviction_and_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embeddings, ids, metadatas, documents, col_meta = _sample_data()
        write_flat_index(
            tmp_path,
            "cache_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata=col_meta,
        )
        col = load_flat_index(tmp_path, "cache_col")
        assert col is not None

        class _CountingModel:
            device = "cpu"

            def __init__(self) -> None:
                self.encode_calls = 0

            def encode(self, texts, device="cpu", show_progress_bar=False):
                self.encode_calls += 1
                return np.tile(
                    np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(texts), 1)
                )

        monkeypatch.setattr(dense_retriever, "MAX_QUERY_CACHE_ENTRIES", 2)
        model = _CountingModel()
        retriever = DenseRetriever(model, col)  # type: ignore[arg-type]
        try:
            r1 = retriever.query("seizure", n_results=2)
            assert model.encode_calls == 1
            # Mutate returned dict -> cached copy must remain intact
            r1["ids"][0].append("MUTATED")

            r2 = retriever.query("seizure", n_results=2)
            assert model.encode_calls == 1
            assert "MUTATED" not in r2["ids"][0]

            # Multi-vector cache hit & mutation isolation
            mv1 = retriever.query_multi_vector("ataxia", n_results=2)
            calls_after_mv1 = model.encode_calls
            mv1.append({"hpo_id": "MUTATED"})
            mv2 = retriever.query_multi_vector("ataxia", n_results=2)
            assert model.encode_calls == calls_after_mv1
            assert all(item["hpo_id"] != "MUTATED" for item in mv2)

            # Eviction when exceeding MAX_QUERY_CACHE_ENTRIES=2
            retriever.query("term_a", n_results=1)
            retriever.query("term_b", n_results=1)
            retriever.query("term_c", n_results=1)
            assert len(retriever._query_cache) == 2

            # close() clears cache
            retriever.close()
            assert len(retriever._query_cache) == 0
        finally:
            col.close()

    def test_resolve_model_device_handles_onnx_and_empty_params(self) -> None:
        onnx_empty_params = SimpleNamespace(parameters=lambda: iter(()))
        assert _resolve_model_device(onnx_empty_params) == "cpu"

        explicit_device = SimpleNamespace(device="cuda:0", parameters=lambda: iter(()))
        assert _resolve_model_device(explicit_device) == "cuda:0"

        class _StopIterDeviceProp:
            @property
            def device(self):
                raise StopIteration

            def parameters(self):
                return iter(())

        assert _resolve_model_device(_StopIterDeviceProp()) == "cpu"


class TestIndexerWritesFlatSidecar:
    def test_build_chromadb_index_writes_and_cleans_flat_sidecar(
        self, tmp_path: Path
    ) -> None:
        class _OnnxLikeModel:
            device = "cpu"

            def parameters(self):
                return iter(())

            def get_sentence_embedding_dimension(self) -> int:
                return 3

            def encode(self, docs: list[str], device: str) -> np.ndarray:
                assert device == "cpu"
                return np.ones((len(docs), 3), dtype=np.float32)

        model_name = "unit/sidecar-build-model"
        col_name = generate_collection_name(model_name)
        ok = chromadb_indexer.build_chromadb_index(
            documents=["Seizure", "Ataxia"],
            metadatas=[
                {"hpo_id": "HP:0001250", "label": "Seizure"},
                {"hpo_id": "HP:0001251", "label": "Ataxia"},
            ],
            ids=["HP:0001250", "HP:0001251"],
            model=_OnnxLikeModel(),  # type: ignore[arg-type]
            model_name=model_name,
            batch_size=1,
            recreate=True,
            index_dir=tmp_path,
            hpo_version="v2026-06-23",
        )
        assert ok is True

        flat = load_flat_index(tmp_path, col_name, verify_sha256=True)
        assert flat is not None
        assert flat.count() == 2
        flat.close()

        # Delete flat sidecar, re-run without recreate -> matching Chroma collection backfills flat
        delete_flat_index(tmp_path, col_name)
        assert load_flat_index(tmp_path, col_name) is None
        ok_reuse = chromadb_indexer.build_chromadb_index(
            documents=["Seizure", "Ataxia"],
            metadatas=[
                {"hpo_id": "HP:0001250", "label": "Seizure"},
                {"hpo_id": "HP:0001251", "label": "Ataxia"},
            ],
            ids=["HP:0001250", "HP:0001251"],
            model=_OnnxLikeModel(),  # type: ignore[arg-type]
            model_name=model_name,
            batch_size=1,
            recreate=False,
            index_dir=tmp_path,
            hpo_version="v2026-06-23",
        )
        assert ok_reuse is True
        backfilled = load_flat_index(tmp_path, col_name, verify_sha256=True)
        assert backfilled is not None
        assert backfilled.count() == 2
        backfilled.close()

        # Failed rebuild deletes stale flat sidecar
        class _FailingModel(_OnnxLikeModel):
            def encode(self, docs: list[str], device: str) -> np.ndarray:
                raise RuntimeError("boom")

        ok_fail = chromadb_indexer.build_chromadb_index(
            documents=["Seizure", "Ataxia"],
            metadatas=[
                {"hpo_id": "HP:0001250", "label": "Seizure"},
                {"hpo_id": "HP:0001251", "label": "Ataxia"},
            ],
            ids=["HP:0001250", "HP:0001251"],
            model=_FailingModel(),  # type: ignore[arg-type]
            model_name=model_name,
            recreate=True,
            index_dir=tmp_path,
            hpo_version="v2026-06-23",
        )
        assert ok_fail is False
        vec_path, meta_path = flat_index_paths(tmp_path, col_name)
        assert not vec_path.exists() and not meta_path.exists()


class TestExactAliasLookupAndCharRescoring:
    def test_flat_exact_alias_matches_filtering_dedup_and_close(
        self, tmp_path: Path
    ) -> None:
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],  # HP:0001508 synonym (Spanish)
                [0.0, 1.0, 0.0],  # HP:0001508 label
                [0.0, 0.0, 1.0],  # HP:0001250 synonym (same text as label below)
                [0.6, 0.8, 0.0],  # HP:0001250 label
                [0.8, 0.6, 0.0],  # HP:0001250 definition (must not be indexed)
                [0.5, 0.5, 0.7],  # HP:0001631 synonym "ASD"
                [0.7, 0.5, 0.5],  # HP:0000729 synonym "ASD"
                [0.3, 0.7, 0.5],  # HP:0001658 synonym "MI"
                [0.4, 0.6, 0.6],  # HP:0012075 synonym "ODD"
            ],
            dtype=np.float32,
        )
        ids = [
            "HP:0001508__synonym_es__0",
            "HP:0001508__label__0",
            "HP:0001250__synonym__0",
            "HP:0001250__label__0",
            "HP:0001250__definition__0",
            "HP:0001631__synonym__0",
            "HP:0000729__synonym__0",
            "HP:0001658__synonym__0",
            "HP:0012075__synonym__0",
        ]
        metadatas = [
            {
                "hpo_id": "HP:0001508",
                "component": "synonym",
                "label": "Failure to thrive",
                "synonym_text": "Fallo de medro",
                "lang": "es",
            },
            {
                "hpo_id": "HP:0001508",
                "component": "label",
                "label": "Failure to thrive",
            },
            {
                "hpo_id": "HP:0001250",
                "component": "synonym",
                "label": "Seizure",
                "synonym_text": "seizure",
            },
            {
                "hpo_id": "HP:0001250",
                "component": "label",
                "label": "Seizure",
            },
            {
                "hpo_id": "HP:0001250",
                "component": "definition",
                "label": "Seizure",
            },
            {
                "hpo_id": "HP:0001631",
                "component": "synonym",
                "label": "Atrial septal defect",
                "synonym_text": "ASD",
            },
            {
                "hpo_id": "HP:0000729",
                "component": "synonym",
                "label": "Autistic behavior",
                "synonym_text": "ASD",
            },
            {
                "hpo_id": "HP:0001658",
                "component": "synonym",
                "label": "Myocardial infarction",
                "synonym_text": "MI",
            },
            {
                "hpo_id": "HP:0012075",
                "component": "synonym",
                "label": "Oppositional defiant disorder",
                "synonym_text": "ODD",
            },
        ]
        documents = [
            "Fallo de medro",
            "Failure to thrive",
            "seizure",
            "Seizure",
            "Definition-only text",
            "ASD",
            "ASD",
            "MI",
            "ODD",
        ]
        # Construct directly with synonym before label to verify dedup prefers label
        col = FlatVectorCollection(
            name="alias_col",
            metadata={"hnsw:space": "cosine", "index_type": "multi_vector"},
            vectors=flat_index._l2_normalize(embeddings),
            ids=ids,
            metadatas=metadatas,
            documents=documents,
        )

        # Case-insensitive OOV recovery
        es_hits = col.exact_alias_matches("fallo de medro")
        assert es_hits == [
            {
                "hpo_id": "HP:0001508",
                "label": "Failure to thrive",
                "component": "synonym",
                "matched_text": "Fallo de medro",
            }
        ]

        # Deduplicates same hpo_id preferring "label" over "synonym"
        seizure_hits = col.exact_alias_matches("  SEIZURE! ")
        assert seizure_hits == [
            {
                "hpo_id": "HP:0001250",
                "label": "Seizure",
                "component": "label",
                "matched_text": "Seizure",
            }
        ]

        # Definitions are not indexed in exact alias table
        assert col.exact_alias_matches("Definition-only text") == []
        assert col.exact_alias_matches("   ...  ") == []

        # allowed_components & allowed_term_ids filtering + short-acronym case guard
        assert (
            col.exact_alias_matches("fallo de medro", allowed_components={"label"})
            == []
        )
        assert col.exact_alias_matches("asd") == []
        assert col.exact_alias_matches("mi") == []
        assert col.exact_alias_matches("odd") == []
        asd_all = col.exact_alias_matches("ASD")
        assert {h["hpo_id"] for h in asd_all} == {"HP:0001631", "HP:0000729"}
        asd_filtered = col.exact_alias_matches("ASD", allowed_term_ids={"HP:0001631"})
        assert [h["hpo_id"] for h in asd_filtered] == ["HP:0001631"]
        mi_hits = col.exact_alias_matches("MI")
        assert [h["hpo_id"] for h in mi_hits] == ["HP:0001658"]
        odd_hits = col.exact_alias_matches(" ODD ")
        assert [h["hpo_id"] for h in odd_hits] == ["HP:0012075"]

        # close() clears normalized alias table cleanly
        col.close()
        assert col._normalized_alias_rows == {}
        assert col.exact_alias_matches("fallo de medro") == []

    def test_oov_exact_alias_recovery_and_tie_preservation(
        self, tmp_path: Path
    ) -> None:
        # Three terms:
        # - HP:0001508 ("Failure to thrive" / "Fallo de medro") has low dense cosine (0.42)
        #   simulating OOV lowercase fragmentation on BioLORD.
        # - HP:0001631 & HP:0000729 both have exact alias "ASD" with dense >= 0.99
        #   so their dense tie-breaking order must stay intact.
        embeddings = np.array(
            [
                [0.85, 0.5268, 0.0],  # Distractor label (dense 0.85)
                [
                    0.42,
                    0.9075,
                    0.0,
                ],  # HP:0001508 Spanish synonym "Fallo de medro" (dense 0.42)
                [0.996, 0.08935, 0.0],  # HP:0001631 synonym "ASD" (dense 0.996)
                [0.985, 0.17255, 0.0],  # HP:0000729 synonym "ASD" (dense 0.985)
                [0.40, 0.91652, 0.0],  # HP:0001658 synonym "MI" (dense 0.40)
                [0.35, 0.93675, 0.0],  # HP:0012075 synonym "ODD" (dense 0.35)
            ],
            dtype=np.float32,
        )
        ids = [
            "HP:9999999__label__0",
            "HP:0001508__synonym_es__0",
            "HP:0001631__synonym__0",
            "HP:0000729__synonym__0",
            "HP:0001658__synonym__0",
            "HP:0012075__synonym__0",
        ]
        metadatas = [
            {"hpo_id": "HP:9999999", "component": "label", "label": "Distractor"},
            {
                "hpo_id": "HP:0001508",
                "component": "synonym",
                "label": "Failure to thrive",
                "synonym_text": "Fallo de medro",
                "lang": "es",
            },
            {
                "hpo_id": "HP:0001631",
                "component": "synonym",
                "label": "Atrial septal defect",
                "synonym_text": "ASD",
            },
            {
                "hpo_id": "HP:0000729",
                "component": "synonym",
                "label": "Autistic behavior",
                "synonym_text": "ASD",
            },
            {
                "hpo_id": "HP:0001658",
                "component": "synonym",
                "label": "Myocardial infarction",
                "synonym_text": "MI",
            },
            {
                "hpo_id": "HP:0012075",
                "component": "synonym",
                "label": "Oppositional defiant disorder",
                "synonym_text": "ODD",
            },
        ]
        documents = ["Distractor", "Fallo de medro", "ASD", "ASD", "MI", "ODD"]
        write_flat_index(
            tmp_path,
            "oov_alias_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={
                "hnsw:space": "cosine",
                "index_type": "multi_vector",
                "expected_document_count": len(ids),
            },
        )
        col = load_flat_index(tmp_path, "oov_alias_col")
        assert col is not None
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        try:
            # Lowercase OOV query recovers "Fallo de medro" to rank 1
            mv = retriever.query_multi_vector(
                "fallo de medro",
                n_results=2,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            assert (
                mv[0]["hpo_id"] == "HP:0001631"
            )  # dense 0.996 stays above 0.9899 boost
            assert mv[1]["hpo_id"] == "HP:0001508"
            assert mv[1]["similarity"] == pytest.approx(0.9899)
            assert mv[1]["matched_text"] == "Fallo de medro"

            # Same recovery in query_batch_multi_vector
            batch_mv = retriever.query_batch_multi_vector(
                ["fallo de medro"],
                n_results=2,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            assert batch_mv[0]["ids"][0][1] == "HP:0001508"
            assert batch_mv[0]["similarities"][0][1] == pytest.approx(0.9899)

            # Min strategy does NOT override min math with exact alias boost
            min_mv = retriever.query_multi_vector(
                "fallo de medro",
                n_results=6,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MIN,
            )
            hp1508_min = next(r for r in min_mv if r["hpo_id"] == "HP:0001508")
            assert hp1508_min["similarity"] == pytest.approx(0.42, abs=1e-4)

            # Boosted term (0.985 -> 0.9899) NEVER outranks a >= 0.99 dense match (0.996)
            asd_mv = retriever.query_multi_vector(
                "ASD",
                n_results=2,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            assert [r["hpo_id"] for r in asd_mv] == ["HP:0001631", "HP:0000729"]
            assert asd_mv[0]["similarity"] == pytest.approx(0.996, abs=1e-4)
            assert asd_mv[1]["similarity"] == pytest.approx(0.9899, abs=1e-4)

            # Lowercase "mi" and "odd" do NOT trigger boost against uppercase "MI"/"ODD"
            mi_lower = retriever.query_multi_vector(
                "mi",
                n_results=6,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            hp1658_lower = next(r for r in mi_lower if r["hpo_id"] == "HP:0001658")
            assert hp1658_lower["similarity"] == pytest.approx(0.40, abs=1e-4)

            odd_lower = retriever.query_multi_vector(
                "odd",
                n_results=6,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            hp12075_lower = next(r for r in odd_lower if r["hpo_id"] == "HP:0012075")
            assert hp12075_lower["similarity"] == pytest.approx(0.35, abs=1e-4)

            # Uppercase "MI" DOES trigger exact-alias boost
            mi_upper = retriever.query_multi_vector(
                "MI",
                n_results=6,
                aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
            )
            hp1658_upper = next(r for r in mi_upper if r["hpo_id"] == "HP:0001658")
            assert hp1658_upper["similarity"] == pytest.approx(0.9899, abs=1e-4)
        finally:
            retriever.close()

    def test_char_rescore_promotes_cognate_preserves_dense_and_splits_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embeddings = np.array(
            [
                [0.84, 0.54259, 0.0],  # HP:0008064 "Ichthyosis" (dense 0.84)
                [
                    0.83,
                    0.55776,
                    0.0,
                ],  # HP:0000958 "Dry skin" / syn "Xeroderma" (dense 0.83)
            ],
            dtype=np.float32,
        )
        ids = ["HP:0008064__label__0", "HP:0000958__synonym__0"]
        metadatas = [
            {"hpo_id": "HP:0008064", "component": "label", "label": "Ichthyosis"},
            {
                "hpo_id": "HP:0000958",
                "component": "synonym",
                "label": "Dry skin",
                "synonym_text": "Xeroderma",
            },
        ]
        documents = ["Ichthyosis", "Xeroderma"]
        write_flat_index(
            tmp_path,
            "rescore_col",
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            collection_metadata={
                "hnsw:space": "cosine",
                "index_type": "multi_vector",
                "expected_document_count": len(ids),
            },
        )
        col = load_flat_index(tmp_path, "rescore_col")
        assert col is not None
        fake_model = SimpleNamespace(
            device="cpu",
            encode=lambda texts, device="cpu", show_progress_bar=False: np.tile(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)
            ),
        )
        retriever = DenseRetriever(fake_model, col)  # type: ignore[arg-type]
        try:
            # Default alpha=0.0 keeps pure dense ranking
            base = retriever.query_multi_vector("Xerodermie", n_results=2)
            assert [r["hpo_id"] for r in base] == ["HP:0008064", "HP:0000958"]

            # alpha=0.05 promotes cognate HP:0000958 ("Xeroderma"), preserves dense similarity,
            # and uses a distinct cache key from alpha=0.0
            rescored = retriever.query_multi_vector(
                "Xerodermie", n_results=2, char_rescore_alpha=0.05
            )
            assert [r["hpo_id"] for r in rescored] == ["HP:0000958", "HP:0008064"]
            assert rescored[0]["similarity"] == pytest.approx(0.83, abs=1e-4)
            assert rescored[1]["similarity"] == pytest.approx(0.84, abs=1e-4)
            assert len(retriever._query_cache) == 2

            # Works identically in query_batch_multi_vector
            batch_rescored = retriever.query_batch_multi_vector(
                ["Xerodermie"], n_results=2, char_rescore_alpha=0.05
            )
            assert batch_rescored[0]["ids"] == [["HP:0000958", "HP:0008064"]]
            assert batch_rescored[0]["similarities"][0][0] == pytest.approx(
                0.83, abs=1e-4
            )

            # Env var fallback works and invalid env var warns and falls back to 0.0
            monkeypatch.setenv("PHENTRIEVE_CHAR_RESCORE_ALPHA", "0.05")
            env_res = retriever.query_multi_vector("Xerodermie", n_results=2)
            assert env_res[0]["hpo_id"] == "HP:0000958"

            monkeypatch.setenv("PHENTRIEVE_CHAR_RESCORE_ALPHA", "not-a-float")
            bad_env_res = retriever.query_multi_vector("Xerodermie", n_results=2)
            assert bad_env_res[0]["hpo_id"] == "HP:0008064"

            # Explicit invalid alpha raises ValueError
            with pytest.raises(ValueError, match="char_rescore_alpha"):
                retriever.query_multi_vector(
                    "Xerodermie", n_results=2, char_rescore_alpha=1.5
                )
        finally:
            retriever.close()
