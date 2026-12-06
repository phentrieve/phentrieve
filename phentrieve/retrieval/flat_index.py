"""Exact mmap-backed flat float32 vector index for HPO retrieval.

Stores L2-normalized float32 embeddings in a C-contiguous ``.npy`` file paired
with a JSON metadata sidecar. Multiple uvicorn workers map the same ``.npy``
file read-only so Linux page cache shares physical RAM across processes while
providing 100% exact cosine search without HNSW approximation or ChromaDB
SQLite overhead.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

import numpy as np

from phentrieve.utils import sanitize_log_value as _sanitize

FLAT_INDEX_FORMAT_VERSION = 1
_EXPORT_BATCH_SIZE = 5000


def flat_index_paths(index_dir: Path, collection_name: str) -> tuple[Path, Path]:
    """Return ``(vectors_path, meta_path)`` for a flat index collection."""
    if (
        not isinstance(collection_name, str)
        or not collection_name
        or "/" in collection_name
        or "\\" in collection_name
        or ".." in collection_name
        or Path(collection_name).name != collection_name
    ):
        raise ValueError(f"Invalid flat index collection name: {collection_name!r}")
    base = Path(index_dir)
    base_resolved = base.resolve()
    vectors_path = base / f"{collection_name}.vectors.npy"
    meta_path = base / f"{collection_name}.meta.json"
    if (
        vectors_path.resolve().parent != base_resolved
        or meta_path.resolve().parent != base_resolved
    ):
        raise ValueError(
            f"Flat index path escapes index directory for collection: {collection_name!r}"
        )
    return vectors_path, meta_path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return C-contiguous float32 L2-normalized rows (zero-norm rows stay zero)."""
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float32)
    np.divide(arr, norms, out=out, where=norms > 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _matches_clause(meta: Mapping[str, Any], key: str, expected: Any) -> bool:
    actual = meta.get(key)
    if isinstance(expected, Mapping) and "$in" in expected:
        values = expected["$in"]
        return actual in values
    return bool(actual == expected)


class FlatVectorCollection:
    """ChromaDB-compatible exact cosine search over an mmap'd float32 matrix."""

    _is_flat_exact: bool = True

    def __init__(
        self,
        *,
        name: str,
        metadata: dict[str, Any],
        vectors: np.ndarray,
        ids: list[str],
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None:
        self.name = name
        self.metadata = metadata
        self.vectors = vectors
        self._ids = ids
        self._metadatas = metadatas
        self._documents = documents
        self._id_to_row: dict[str, int] = {
            doc_id: idx for idx, doc_id in enumerate(ids)
        }
        hpo_rows: dict[str, list[int]] = {}
        comp_rows: dict[str, list[int]] = {}
        for idx, meta in enumerate(metadatas):
            term_id = meta.get("hpo_id") or meta.get("id")
            if isinstance(term_id, str) and term_id:
                hpo_rows.setdefault(term_id, []).append(idx)
            comp = meta.get("component")
            if isinstance(comp, str) and comp:
                comp_rows.setdefault(comp, []).append(idx)
        self._hpo_id_rows = hpo_rows
        self._component_rows: dict[str, np.ndarray] = {
            comp: np.asarray(rows, dtype=np.intp) for comp, rows in comp_rows.items()
        }

    def count(self) -> int:
        return len(self._ids)

    def close(self) -> None:
        """Drop the mmap reference and clear in-memory tables cleanly (idempotent)."""
        mmap_obj = getattr(self.vectors, "_mmap", None)
        self._ids = []
        self._metadatas = []
        self._documents = []
        self._id_to_row = {}
        self._hpo_id_rows = {}
        self._component_rows = {}
        self.vectors = np.empty((0, 0), dtype=np.float32)
        if mmap_obj is not None:
            try:
                mmap_obj.close()
            except Exception as exc:
                logging.debug(
                    "Ignoring error closing flat index mmap: %s", _sanitize(exc)
                )

    def _matching_rows(
        self,
        where: Mapping[str, Any] | None,
        *,
        metadatas: list[dict[str, Any]] | None = None,
        hpo_id_rows: dict[str, list[int]] | None = None,
        component_rows: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        if not where:
            return None

        metas = self._metadatas if metadatas is None else metadatas
        hpo_map = self._hpo_id_rows if hpo_id_rows is None else hpo_id_rows
        comp_map = self._component_rows if component_rows is None else component_rows

        if len(where) == 1 and "component" in where:
            comp_val = where["component"]
            if isinstance(comp_val, str):
                rows = comp_map.get(comp_val)
                return rows if rows is not None else np.empty(0, dtype=np.intp)

        other_clauses: list[tuple[str, Any]] = []
        candidate_rows: list[int] | None = None
        seeded_key: str | None = None

        if "hpo_id" in where:
            hpo_clause = where["hpo_id"]
            if isinstance(hpo_clause, Mapping) and "$in" in hpo_clause:
                matched: set[int] = set()
                for term_id in hpo_clause["$in"]:
                    rows_list = hpo_map.get(term_id)
                    if rows_list:
                        matched.update(rows_list)
                candidate_rows = sorted(matched)
                seeded_key = "hpo_id"
            elif isinstance(hpo_clause, str):
                candidate_rows = list(hpo_map.get(hpo_clause, ()))
                seeded_key = "hpo_id"
            else:
                other_clauses.append(("hpo_id", hpo_clause))
        elif "component" in where and isinstance(where["component"], str):
            comp_arr = comp_map.get(where["component"])
            candidate_rows = comp_arr.tolist() if comp_arr is not None else []
            seeded_key = "component"

        for key, val in where.items():
            if key == seeded_key and candidate_rows is not None:
                continue
            if isinstance(val, Mapping) and "$in" in val:
                other_clauses.append((key, {"$in": set(val["$in"])}))
            else:
                other_clauses.append((key, val))

        if candidate_rows is None:
            if not other_clauses:
                return None
            matched_rows = [
                idx
                for idx, meta in enumerate(metas)
                if all(_matches_clause(meta, k, v) for k, v in other_clauses)
            ]
            return np.asarray(matched_rows, dtype=np.intp)

        if other_clauses:
            candidate_rows = [
                idx
                for idx in candidate_rows
                if all(_matches_clause(metas[idx], k, v) for k, v in other_clauses)
            ]
        return np.asarray(candidate_rows, dtype=np.intp)

    def matching_rows_for_hpo_ids(
        self,
        allowed_term_ids: AbstractSet[str],
        where: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Return sorted unique row indices matching ``allowed_term_ids`` and optional ``where``."""
        if not allowed_term_ids:
            return np.empty(0, dtype=np.intp)
        metadatas = self._metadatas
        hpo_id_rows = self._hpo_id_rows
        component_rows = self._component_rows
        if not metadatas:
            return np.empty(0, dtype=np.intp)

        matched: set[int] = set()
        for term_id in allowed_term_ids:
            rows = hpo_id_rows.get(term_id)
            if rows:
                matched.update(rows)
        if not matched:
            return np.empty(0, dtype=np.intp)

        candidate_arr = np.asarray(sorted(matched), dtype=np.intp)
        if not where:
            return candidate_arr
        where_rows = self._matching_rows(
            where,
            metadatas=metadatas,
            hpo_id_rows=hpo_id_rows,
            component_rows=component_rows,
        )
        if where_rows is None:
            return candidate_arr
        if len(where_rows) == 0:
            return np.empty(0, dtype=np.intp)
        return np.intersect1d(candidate_arr, where_rows, assume_unique=True)

    def query(
        self,
        query_embeddings: Any,
        n_results: int = 10,
        where: Mapping[str, Any] | None = None,
        include: Sequence[str] | None = None,
    ) -> dict[str, list[Any]]:
        vectors = self.vectors
        ids = self._ids
        metadatas = self._metadatas
        documents = self._documents
        hpo_id_rows = self._hpo_id_rows
        component_rows = self._component_rows

        include_set = (
            set(include)
            if include is not None
            else {"metadatas", "documents", "distances"}
        )
        want_metas = "metadatas" in include_set
        want_docs = "documents" in include_set

        q_arr = np.asarray(query_embeddings, dtype=np.float32)
        if q_arr.ndim == 1:
            if q_arr.size == 0:
                n_queries = 0
            else:
                q_arr = q_arr.reshape(1, -1)
                n_queries = q_arr.shape[0]
        else:
            n_queries = q_arr.shape[0]

        def _empty() -> dict[str, list[Any]]:
            res: dict[str, list[Any]] = {
                "ids": [[] for _ in range(n_queries)],
                "distances": [[] for _ in range(n_queries)],
            }
            if want_metas:
                res["metadatas"] = [[] for _ in range(n_queries)]
            if want_docs:
                res["documents"] = [[] for _ in range(n_queries)]
            return res

        if (
            n_queries == 0
            or n_results <= 0
            or vectors.ndim != 2
            or vectors.shape[0] == 0
            or len(ids) == 0
        ):
            return _empty()

        row_indices = self._matching_rows(
            where,
            metadatas=metadatas,
            hpo_id_rows=hpo_id_rows,
            component_rows=component_rows,
        )
        q_unit = _l2_normalize(q_arr)
        if row_indices is not None:
            total = len(row_indices)
            if total == 0:
                return _empty()
            # Fancy-indexing vectors[row_indices] copies total*D*4 bytes per call
            # (~59 MB for ~19k label rows). Only copy small subsets; for large
            # subsets a zero-copy full-matrix SGEMM + 1D score slice is ~4x faster.
            if total <= 1024:
                scores = np.clip(q_unit @ vectors[row_indices].T, -1.0, 1.0)
            else:
                scores = np.clip((q_unit @ vectors.T)[:, row_indices], -1.0, 1.0)
        else:
            total = len(ids)
            scores = np.clip(q_unit @ vectors.T, -1.0, 1.0)
        k = min(int(n_results), total)

        ids_out: list[list[str]] = []
        dists_out: list[list[float]] = []
        metas_out: list[list[dict[str, Any]]] = []
        docs_out: list[list[str]] = []

        for q_idx in range(n_queries):
            row_scores = scores[q_idx]
            if k < total:
                cand = np.sort(np.argpartition(-row_scores, k - 1)[:k])
                top_local = cand[np.argsort(-row_scores[cand], kind="stable")]
            else:
                top_local = np.argsort(-row_scores, kind="stable")

            if row_indices is not None:
                top_rows = row_indices[top_local]
            else:
                top_rows = top_local

            ids_out.append([ids[int(r)] for r in top_rows])
            dists_out.append(
                [max(0.0, 1.0 - float(row_scores[int(loc)])) for loc in top_local]
            )
            if want_metas:
                metas_out.append([metadatas[int(r)] for r in top_rows])
            if want_docs:
                docs_out.append([documents[int(r)] for r in top_rows])

        result: dict[str, list[Any]] = {
            "ids": ids_out,
            "distances": dists_out,
        }
        if want_metas:
            result["metadatas"] = metas_out
        if want_docs:
            result["documents"] = docs_out
        return result

    def get(
        self,
        ids: Sequence[str] | None = None,
        where: Mapping[str, Any] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        include: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        vectors = self.vectors
        ids_all = self._ids
        metadatas = self._metadatas
        documents = self._documents
        id_to_row = self._id_to_row
        hpo_id_rows = self._hpo_id_rows
        component_rows = self._component_rows

        include_set = (
            set(include) if include is not None else {"metadatas", "documents"}
        )

        if vectors.ndim != 2 or vectors.shape[0] == 0 or len(ids_all) == 0:
            empty_res: dict[str, Any] = {"ids": []}
            if "metadatas" in include_set:
                empty_res["metadatas"] = []
            if "documents" in include_set:
                empty_res["documents"] = []
            if "embeddings" in include_set:
                dim = vectors.shape[1] if vectors.ndim == 2 else 0
                empty_res["embeddings"] = np.empty((0, dim), dtype=np.float32)
            return empty_res

        selected: list[int]
        if ids is not None:
            selected = [id_to_row[i] for i in ids if i in id_to_row]
            if where:
                matched = self._matching_rows(
                    where,
                    metadatas=metadatas,
                    hpo_id_rows=hpo_id_rows,
                    component_rows=component_rows,
                )
                allowed = {int(r) for r in matched} if matched is not None else set()
                selected = [r for r in selected if r in allowed]
        elif where is not None:
            matched = self._matching_rows(
                where,
                metadatas=metadatas,
                hpo_id_rows=hpo_id_rows,
                component_rows=component_rows,
            )
            selected = [int(r) for r in matched] if matched is not None else []
        else:
            selected = list(range(len(ids_all)))

        start = max(int(offset), 0) if offset is not None else 0
        if limit is not None:
            selected = selected[start : start + max(int(limit), 0)]
        elif start > 0:
            selected = selected[start:]

        result: dict[str, Any] = {"ids": [ids_all[r] for r in selected]}
        if "metadatas" in include_set:
            result["metadatas"] = [metadatas[r] for r in selected]
        if "documents" in include_set:
            result["documents"] = [documents[r] for r in selected]
        if "embeddings" in include_set:
            if selected:
                result["embeddings"] = np.asarray(vectors[selected], dtype=np.float32)
            else:
                dim = vectors.shape[1] if vectors.ndim == 2 else 0
                result["embeddings"] = np.empty((0, dim), dtype=np.float32)
        return result


def write_flat_index(
    index_dir: Path | str,
    collection_name: str,
    *,
    embeddings: np.ndarray | Sequence[Sequence[float]],
    ids: Sequence[str],
    metadatas: Sequence[Mapping[str, Any]],
    documents: Sequence[str],
    collection_metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Atomically write L2-normalized vectors and JSON metadata sidecar."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {emb.shape}")
    n_rows = emb.shape[0]
    if not (len(ids) == len(metadatas) == len(documents) == n_rows):
        raise ValueError(
            "Length mismatch writing flat index: "
            f"embeddings={n_rows}, ids={len(ids)}, "
            f"metadatas={len(metadatas)}, documents={len(documents)}"
        )

    norm_emb = _l2_normalize(emb)
    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_path, meta_path = flat_index_paths(out_dir, collection_name)
    suffix = f".{os.getpid()}.{threading.get_ident()}.part"
    vectors_part = vectors_path.with_name(vectors_path.name + suffix)
    meta_part = meta_path.with_name(meta_path.name + suffix)

    try:
        with vectors_part.open("wb") as fh:
            np.save(fh, norm_emb, allow_pickle=False)
        vectors_sha256 = _sha256_file(vectors_part)
        payload = {
            "format_version": FLAT_INDEX_FORMAT_VERSION,
            "collection_name": collection_name,
            "vectors_sha256": vectors_sha256,
            "metadata": dict(collection_metadata or {}),
            "ids": list(ids),
            "metadatas": [dict(m) if isinstance(m, Mapping) else {} for m in metadatas],
            "documents": [d if isinstance(d, str) else "" for d in documents],
        }
        meta_part.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        vectors_part.replace(vectors_path)
        meta_part.replace(meta_path)
        return vectors_path, meta_path
    except BaseException:
        vectors_part.unlink(missing_ok=True)
        meta_part.unlink(missing_ok=True)
        raise


def delete_flat_index(index_dir: Path | str, collection_name: str) -> None:
    """Remove flat index sidecar files if present."""
    vectors_path, meta_path = flat_index_paths(Path(index_dir), collection_name)
    vectors_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def load_flat_index(
    index_dir: Path | str,
    collection_name: str,
    *,
    verify_sha256: bool = False,
) -> FlatVectorCollection | None:
    """Load an mmap-backed flat index, returning ``None`` if missing or invalid."""
    base = Path(index_dir)
    vectors_path, meta_path = flat_index_paths(base, collection_name)
    if not (vectors_path.is_file() and meta_path.is_file()):
        return None

    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logging.warning(
            "Unable to read flat index metadata '%s': %s",
            _sanitize(collection_name),
            _sanitize(exc),
        )
        return None

    if not isinstance(payload, dict):
        return None
    if payload.get("format_version") != FLAT_INDEX_FORMAT_VERSION:
        return None

    ids = payload.get("ids")
    metadatas = payload.get("metadatas")
    documents = payload.get("documents")
    metadata = payload.get("metadata")
    if (
        not isinstance(ids, list)
        or not isinstance(metadatas, list)
        or not isinstance(documents, list)
        or not isinstance(metadata, dict)
    ):
        return None

    n_docs = len(ids)
    if len(metadatas) != n_docs or len(documents) != n_docs:
        return None

    expected = metadata.get("expected_document_count")
    if (
        isinstance(expected, int)
        and not isinstance(expected, bool)
        and expected > 0
        and n_docs != expected
    ):
        return None

    if verify_sha256:
        expected_sha = payload.get("vectors_sha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            return None
        try:
            if _sha256_file(vectors_path) != expected_sha:
                return None
        except OSError:
            return None

    vectors: Any = None
    try:
        vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
        if (
            not isinstance(vectors, np.ndarray)
            or vectors.ndim != 2
            or vectors.dtype != np.float32
            or vectors.shape[0] != n_docs
        ):
            mmap_obj = getattr(vectors, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            return None
    except Exception as exc:
        logging.warning(
            "Unable to mmap flat vectors '%s': %s",
            _sanitize(collection_name),
            _sanitize(exc),
        )
        return None

    return FlatVectorCollection(
        name=str(payload.get("collection_name") or collection_name),
        metadata=metadata,
        vectors=vectors,
        ids=ids,
        metadatas=metadatas,
        documents=documents,
    )


def export_flat_index_from_chroma(
    collection: Any,
    index_dir: Path | str,
) -> FlatVectorCollection | None:
    """Paginate a ChromaDB collection into a flat sidecar and load it."""
    raw_name = getattr(collection, "name", None)
    if not isinstance(raw_name, str) or not raw_name:
        return None

    try:
        total = collection.count()
    except Exception as exc:
        logging.warning(
            "Unable to count ChromaDB collection '%s' for flat export: %s",
            _sanitize(raw_name),
            _sanitize(exc),
        )
        return None

    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        return None

    ids_acc: list[str] = []
    metas_acc: list[dict[str, Any]] = []
    docs_acc: list[str] = []
    emb_chunks: list[np.ndarray] = []

    try:
        offset = 0
        while offset < total:
            part = collection.get(
                limit=_EXPORT_BATCH_SIZE,
                offset=offset,
                include=["embeddings", "metadatas", "documents"],
            )
            if not isinstance(part, Mapping):
                return None
            part_ids = part.get("ids")
            if not isinstance(part_ids, list):
                return None
            if not part_ids:
                break
            part_embs = part.get("embeddings")
            if part_embs is None or len(part_embs) != len(part_ids):
                return None
            emb_arr = np.asarray(part_embs, dtype=np.float32)
            if emb_arr.ndim != 2 or emb_arr.shape[0] != len(part_ids):
                return None

            raw_metas = part.get("metadatas")
            raw_docs = part.get("documents")
            part_metas = (
                [dict(m) if isinstance(m, Mapping) else {} for m in raw_metas]
                if isinstance(raw_metas, list) and len(raw_metas) == len(part_ids)
                else [{} for _ in part_ids]
            )
            part_docs = (
                [d if isinstance(d, str) else "" for d in raw_docs]
                if isinstance(raw_docs, list) and len(raw_docs) == len(part_ids)
                else ["" for _ in part_ids]
            )

            ids_acc.extend(str(i) for i in part_ids)
            metas_acc.extend(part_metas)
            docs_acc.extend(part_docs)
            emb_chunks.append(emb_arr)
            offset += len(part_ids)
            if len(part_ids) < _EXPORT_BATCH_SIZE:
                break

        if not emb_chunks or len(ids_acc) != total:
            return None

        col_meta = getattr(collection, "metadata", None)
        write_flat_index(
            index_dir,
            raw_name,
            embeddings=np.vstack(emb_chunks),
            ids=ids_acc,
            metadatas=metas_acc,
            documents=docs_acc,
            collection_metadata=col_meta if isinstance(col_meta, Mapping) else {},
        )
    except OSError as exc:
        logging.warning(
            "Unable to write flat index sidecar for '%s' (read-only or I/O error): %s",
            _sanitize(raw_name),
            _sanitize(exc),
        )
        return None
    except Exception as exc:
        logging.warning(
            "Flat index export failed for '%s': %s",
            _sanitize(raw_name),
            _sanitize(exc),
        )
        return None

    return load_flat_index(index_dir, raw_name)
