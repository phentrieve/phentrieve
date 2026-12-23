"""Exact mmap-backed flat float32 vector index for HPO retrieval.

Stores L2-normalized float32 embeddings in a C-contiguous ``.npy`` file paired
with a JSON metadata sidecar. Multiple uvicorn workers map the same ``.npy``
file read-only so Linux page cache shares physical RAM across processes while
providing 100% exact cosine search without HNSW approximation or ChromaDB
SQLite overhead.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO, Any

import numpy as np

from phentrieve.retrieval.lexical_rescore import normalize_alias_text
from phentrieve.utils import sanitize_log_value as _sanitize

FLAT_INDEX_FORMAT_VERSION = 2
_EXPORT_BATCH_SIZE = 5000
_WRITE_BATCH_ROWS = 4096
_COMPONENT_ORDER: dict[str, int] = {
    "label": 0,
    "synonym": 1,
    "definition": 2,
}


def _component_rank(meta: Any) -> int:
    if isinstance(meta, Mapping):
        comp = meta.get("component")
        if isinstance(comp, str):
            return _COMPONENT_ORDER.get(comp, 3)
    return 3


def _contiguous_component_slices(
    comp_rows: Mapping[str, Sequence[int]],
) -> dict[str, tuple[int, int]]:
    """Return ``{component: (lo, hi)}`` for components whose sorted rows are contiguous."""
    slices: dict[str, tuple[int, int]] = {}
    for comp, rows in comp_rows.items():
        if rows and rows[-1] - rows[0] + 1 == len(rows):
            slices[comp] = (rows[0], rows[-1] + 1)
    return slices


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
        self._state_lock = threading.Lock()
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
        alias_rows: dict[str, list[int]] = {}
        n_docs = len(documents)
        for idx, meta in enumerate(metadatas):
            term_id = meta.get("hpo_id") or meta.get("id")
            if isinstance(term_id, str) and term_id:
                hpo_rows.setdefault(term_id, []).append(idx)
            comp = meta.get("component")
            if isinstance(comp, str) and comp:
                comp_rows.setdefault(comp, []).append(idx)
                if comp in {"label", "synonym"}:
                    doc = documents[idx] if idx < n_docs else ""
                    raw_alias = (
                        doc
                        if isinstance(doc, str) and doc
                        else (meta.get("synonym_text") or meta.get("label") or "")
                    )
                    if isinstance(raw_alias, str) and raw_alias:
                        norm_alias = normalize_alias_text(raw_alias)
                        if norm_alias:
                            alias_rows.setdefault(norm_alias, []).append(idx)
        self._hpo_id_rows = hpo_rows
        self._normalized_alias_rows = alias_rows
        self._component_rows: dict[str, np.ndarray] = {
            comp: np.asarray(rows, dtype=np.intp) for comp, rows in comp_rows.items()
        }
        self._component_slices: dict[str, tuple[int, int]] = (
            _contiguous_component_slices(comp_rows)
        )

    def count(self) -> int:
        return len(self._ids)

    def snapshot(self) -> FlatVectorCollection:
        """Return a consistent view that stays usable after ``close()``."""
        with self._state_lock:
            return copy.copy(self)

    def close(self) -> None:
        """Release the vectors and in-memory tables (idempotent, thread-safe).

        The file is unmapped when the last reference to it goes away. It must
        not be unmapped here: a query running in another thread still reads the
        mapped pages, and unmapping them under it kills the process.
        """
        with self._state_lock:
            self._ids = []
            self._metadatas = []
            self._documents = []
            self._id_to_row = {}
            self._hpo_id_rows = {}
            self._normalized_alias_rows = {}
            self._component_rows = {}
            self._component_slices = {}
            self.vectors = np.empty((0, 0), dtype=np.float32)

    def exact_alias_matches(
        self,
        query: str,
        *,
        allowed_term_ids: AbstractSet[str] | None = None,
        allowed_components: AbstractSet[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return case- and Unicode-normalized exact label/synonym matches in O(1)."""
        norm_query = normalize_alias_text(query)
        if not norm_query:
            return []

        with self._state_lock:
            alias_rows = self._normalized_alias_rows
            metadatas = self._metadatas
            documents = self._documents
            ids = self._ids
        if not ids or not alias_rows:
            return []

        row_indices = alias_rows.get(norm_query)
        if not row_indices:
            return []

        by_hpo: dict[str, dict[str, Any]] = {}
        n_metas = len(metadatas)
        n_docs = len(documents)
        query_stripped = query.strip()
        is_short_query = len(norm_query) <= 3
        for idx in row_indices:
            if idx >= n_metas:
                continue
            meta = metadatas[idx]
            hpo_id = meta.get("hpo_id") or meta.get("id")
            if not isinstance(hpo_id, str) or not hpo_id:
                continue
            if allowed_term_ids is not None and hpo_id not in allowed_term_ids:
                continue
            comp = meta.get("component")
            if not isinstance(comp, str) or not comp:
                continue
            if allowed_components is not None and comp not in allowed_components:
                continue

            raw_label = meta.get("label")
            label = raw_label if isinstance(raw_label, str) else ""
            raw_doc = documents[idx] if idx < n_docs else ""
            raw_syn = meta.get("synonym_text")
            matched_text = (
                raw_doc
                if isinstance(raw_doc, str) and raw_doc
                else (raw_syn if isinstance(raw_syn, str) and raw_syn else label)
            )
            matched_stripped = matched_text.strip()
            if (
                is_short_query
                and matched_stripped.isupper()
                and query_stripped != matched_stripped
            ):
                continue

            existing = by_hpo.get(hpo_id)
            if existing is not None and (
                existing["component"] == "label" or comp != "label"
            ):
                continue

            by_hpo[hpo_id] = {
                "hpo_id": hpo_id,
                "label": label,
                "component": comp,
                "matched_text": matched_text,
            }

        return list(by_hpo.values())

    def _contiguous_slice_for_where(
        self,
        where: Mapping[str, Any] | None,
        component_slices: Mapping[str, tuple[int, int]] | None = None,
        *,
        component_rows: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[int, int] | None:
        """Return ``(lo, hi)`` if ``where`` selects one contiguous block of component rows."""
        if not where or len(where) != 1 or "component" not in where:
            return None
        slices = (
            self._component_slices if component_slices is None else component_slices
        )
        rows_map = self._component_rows if component_rows is None else component_rows
        comp_val = where["component"]

        if isinstance(comp_val, str):
            if not comp_val:
                return None
            sl = slices.get(comp_val)
            if sl is not None:
                return sl
            return (0, 0) if comp_val not in rows_map else None

        if isinstance(comp_val, Mapping) and len(comp_val) == 1 and "$in" in comp_val:
            raw_vals = comp_val["$in"]
            if isinstance(raw_vals, (str, bytes)) or not isinstance(
                raw_vals, (list, tuple, set, frozenset)
            ):
                return None
            matched: list[tuple[int, int]] = []
            seen: set[str] = set()
            for item in raw_vals:
                if not isinstance(item, str) or not item:
                    return None
                if item in seen:
                    continue
                seen.add(item)
                sl = slices.get(item)
                if sl is not None:
                    matched.append(sl)
                elif item in rows_map:
                    return None
            if not matched:
                return (0, 0)
            matched.sort()
            cur_lo, cur_hi = matched[0]
            for lo, hi in matched[1:]:
                if lo != cur_hi:
                    return None
                cur_hi = hi
            return (cur_lo, cur_hi)

        return None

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
        with self._state_lock:
            metadatas = self._metadatas
            hpo_id_rows = self._hpo_id_rows
            component_rows = self._component_rows
            component_slices = self._component_slices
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
        comp_slice = self._contiguous_slice_for_where(
            where, component_slices, component_rows=component_rows
        )
        if comp_slice is not None:
            lo, hi = comp_slice
            if lo >= hi:
                return np.empty(0, dtype=np.intp)
            return candidate_arr[(candidate_arr >= lo) & (candidate_arr < hi)]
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
        with self._state_lock:
            vectors = self.vectors
            ids = self._ids
            metadatas = self._metadatas
            documents = self._documents
            hpo_id_rows = self._hpo_id_rows
            component_rows = self._component_rows
            component_slices = self._component_slices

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

        comp_slice = self._contiguous_slice_for_where(
            where, component_slices, component_rows=component_rows
        )
        row_indices: np.ndarray | None = None
        slice_offset = 0
        if comp_slice is not None:
            lo, hi = comp_slice
            if lo >= hi:
                return _empty()
            total = hi - lo
            slice_offset = lo
            q_unit = _l2_normalize(q_arr)
            # Zero-copy contiguous slice view into mmap'd float32 vectors.
            sub = vectors[lo:hi]
            scores = np.clip(q_unit @ sub.T, -1.0, 1.0)
        else:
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
            elif slice_offset:
                top_rows = top_local + slice_offset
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
        with self._state_lock:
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


def _write_npy_header(handle: IO[bytes], shape: tuple[int, int]) -> None:
    """Write the header ``np.save`` writes for a C-contiguous float32 matrix."""
    np.lib.format.write_array_header_1_0(
        handle,
        {
            "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
            "fortran_order": False,
            "shape": shape,
        },
    )


@contextmanager
def flat_export_lock(index_dir: Path | str, collection_name: str) -> Iterator[None]:
    """Let only one process at a time write a collection's sidecar (best effort).

    Without it every API worker that starts before the sidecar exists exports
    the whole index at once. Exports stay safe without the lock (unique part
    files, atomic rename), so platforms without ``fcntl`` and read-only index
    directories simply go on unlocked.

    Whoever gets the lock removes the part files of writers that were killed: the
    live ones all hold this lock.
    """
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return

    vectors_path, _ = flat_index_paths(Path(index_dir), collection_name)
    # The ".vectors.npy.*.part" name keeps the file out of bundle checksums.
    lock_path = vectors_path.with_name(f"{vectors_path.name}.lock.part")
    handle: IO[bytes] | None = None
    try:
        while handle is None:
            handle = lock_path.open("a+b")
            fcntl.flock(handle, fcntl.LOCK_EX)
            if not _is_same_file(handle, lock_path):
                # The last holder removed the file while this one waited for it.
                handle.close()
                handle = None
        _remove_part_files(Path(index_dir), collection_name, keep=lock_path)
    except OSError as exc:  # e.g. read-only, or a network file system
        logging.debug("Flat index export runs unlocked: %s", _sanitize(exc))
        if handle is not None:
            handle.close()
            with suppress(OSError):
                lock_path.unlink(missing_ok=True)
        yield
        return
    with handle:
        try:
            yield
        finally:
            with suppress(OSError):
                lock_path.unlink(missing_ok=True)


def _is_same_file(handle: IO[bytes], path: Path) -> bool:
    try:
        return os.path.samestat(os.fstat(handle.fileno()), path.stat())
    except FileNotFoundError:
        return False


def _remove_part_files(index_dir: Path, collection_name: str, *, keep: Path) -> None:
    """Remove what killed writers left; each file can be as large as the index."""
    prefixes = tuple(
        f"{path.name}." for path in flat_index_paths(index_dir, collection_name)
    )
    for path in index_dir.iterdir():
        if (
            path.name.startswith(prefixes)
            and path.name.endswith(".part")
            and path != keep
        ):
            logging.info("Removing unfinished flat index file '%s'", path.name)
            with suppress(OSError):
                path.unlink(missing_ok=True)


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
    """Atomically write L2-normalized vectors and JSON metadata sidecar.

    ``embeddings`` may be a read-only memmap: rows are normalized, reordered and
    written in small batches, so no second copy of the matrix is held in memory.
    """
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

    ids_list = list(ids)
    norm_metas = [dict(m) if isinstance(m, Mapping) else {} for m in metadatas]
    norm_docs = [d if isinstance(d, str) else "" for d in documents]

    # Store components in contiguous blocks (label, synonym, definition, other)
    # so component-filtered queries run zero-copy SGEMM on mmap slices.
    order = sorted(range(n_rows), key=lambda i: _component_rank(norm_metas[i]))
    reordered = any(idx != pos for pos, idx in enumerate(order))
    if reordered:
        ids_list = [ids_list[i] for i in order]
        norm_metas = [norm_metas[i] for i in order]
        norm_docs = [norm_docs[i] for i in order]

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors_path, meta_path = flat_index_paths(out_dir, collection_name)
    suffix = f".{os.getpid()}.{threading.get_ident()}.part"
    vectors_part = vectors_path.with_name(vectors_path.name + suffix)
    meta_part = meta_path.with_name(meta_path.name + suffix)

    try:
        with vectors_part.open("wb") as fh:
            _write_npy_header(fh, (n_rows, emb.shape[1]))
            for start in range(0, n_rows, _WRITE_BATCH_ROWS):
                end = start + _WRITE_BATCH_ROWS
                rows = emb[order[start:end]] if reordered else emb[start:end]
                fh.write(_l2_normalize(rows).data)
        vectors_sha256 = _sha256_file(vectors_part)
        payload = {
            "format_version": FLAT_INDEX_FORMAT_VERSION,
            "collection_name": collection_name,
            "vectors_sha256": vectors_sha256,
            "metadata": dict(collection_metadata or {}),
            "ids": ids_list,
            "metadatas": norm_metas,
            "documents": norm_docs,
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
        logging.info(
            "Ignoring flat index '%s' with format_version=%s (expected %s)",
            _sanitize(collection_name),
            _sanitize(payload.get("format_version")),
            FLAT_INDEX_FORMAT_VERSION,
        )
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
    """Paginate a ChromaDB collection into a flat sidecar and load it.

    Embeddings are spooled to a temporary file next to the index instead of
    memory, because their final order depends on the metadata of all rows.
    """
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
    spool_path: Path | None = None
    spool: IO[bytes] | None = None
    dim = 0

    try:
        Path(index_dir).mkdir(parents=True, exist_ok=True)
        vectors_path, _ = flat_index_paths(Path(index_dir), raw_name)
        spool_path = vectors_path.with_name(
            f"{vectors_path.name}.{os.getpid()}.{threading.get_ident()}.spool.part"
        )
        spool = spool_path.open("wb")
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
            if not ids_acc:
                dim = emb_arr.shape[1]
                _write_npy_header(spool, (total, dim))
            elif emb_arr.shape[1] != dim:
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
            spool.write(np.ascontiguousarray(emb_arr).data)
            offset += len(part_ids)
            if len(part_ids) < _EXPORT_BATCH_SIZE:
                break

        if len(ids_acc) != total:
            return None
        spool.close()

        col_meta = getattr(collection, "metadata", None)
        write_flat_index(
            index_dir,
            raw_name,
            embeddings=np.load(spool_path, mmap_mode="r", allow_pickle=False),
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
    finally:
        if spool is not None:
            spool.close()
        if spool_path is not None:
            with suppress(OSError):
                spool_path.unlink(missing_ok=True)

    return load_flat_index(index_dir, raw_name)
