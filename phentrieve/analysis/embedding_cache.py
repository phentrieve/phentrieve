"""Read HPO embeddings once from ChromaDB, then serve from a local `.npy` cache.

Cache layout:
    <index_dir>/../ontology_fidelity_cache/<index_dir name>/<collection_name>/
        embeddings.npy    # (N, D) float32
        hpo_ids.json      # ["HP:0000001", ...] aligned with embeddings rows
        meta.json         # {"model_name", "collection_name", "written_at",
                          #  "n_terms", "dim", "collection_id"}

The cache lives next to the index directory because data bundles are verified by a
checksum over everything inside it. It is used only while ``collection_id`` is the
ID of the current collection, which changes with every index build.

index_dir defaults to phentrieve.utils.get_default_index_dir(), override via
`index_dir_override`. collection_name comes from
phentrieve.utils.generate_collection_name(model_name).
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import chromadb
import numpy as np

from phentrieve.config import VectorStoreConfig
from phentrieve.utils import generate_collection_name, get_default_index_dir

logger = logging.getLogger(__name__)


_CACHE_DIR_NAME = "ontology_fidelity_cache"
_CACHE_FILES = ("embeddings.npy", "hpo_ids.json", "meta.json")


def _cache_dir_for(index_dir: Path, collection_name: str) -> Path:
    index_dir = index_dir.absolute()
    return index_dir.parent / _CACHE_DIR_NAME / index_dir.name / collection_name


def remove_legacy_cache(index_dir: Path) -> None:
    """Delete the cache that earlier versions wrote inside the index directory.

    It changes the directory checksum, so an intact data bundle fails verification.
    Only the files written by this module are deleted; links are not followed.
    """
    legacy_root = index_dir / _CACHE_DIR_NAME
    if legacy_root.is_symlink() or not legacy_root.is_dir():
        return
    try:
        for cache_dir in legacy_root.iterdir():
            if cache_dir.is_symlink() or not cache_dir.is_dir():
                continue
            _clear_cache(cache_dir)
            if not any(cache_dir.iterdir()):
                cache_dir.rmdir()
        if not any(legacy_root.iterdir()):
            legacy_root.rmdir()
            logger.info("Removed old ontology-fidelity cache from %s", index_dir)
    except OSError as e:
        logger.warning("Could not remove old cache %s: %s", legacy_root, e)


def _read_cache(
    cache_dir: Path, collection_id: str
) -> tuple[list[str], np.ndarray] | None:
    """Return (ids, embeddings) if the cache is valid, else None.

    Any missing/malformed file yields None (caller will refresh from Chroma).
    """
    emb_path = cache_dir / "embeddings.npy"
    ids_path = cache_dir / "hpo_ids.json"
    meta_path = cache_dir / "meta.json"
    if not (emb_path.exists() and ids_path.exists() and meta_path.exists()):
        return None
    try:
        embeddings = np.load(emb_path)
        ids = json.loads(ids_path.read_text())
        meta = json.loads(meta_path.read_text())
    except (ValueError, OSError, json.JSONDecodeError) as e:
        logger.error("Ontology-fidelity cache unreadable at %s: %s", cache_dir, e)
        return None
    if not isinstance(ids, list) or len(ids) != embeddings.shape[0]:
        logger.error(
            "Ontology-fidelity cache mismatch: %d ids vs %d embedding rows",
            len(ids) if isinstance(ids, list) else -1,
            embeddings.shape[0],
        )
        return None
    if meta.get("n_terms") != embeddings.shape[0]:
        logger.error("Ontology-fidelity cache meta.n_terms mismatch")
        return None
    if meta.get("collection_id") != collection_id:
        logger.info("Index was rebuilt since %s was written", cache_dir)
        return None
    return list(ids), embeddings


def _write_cache(
    cache_dir: Path,
    ids: list[str],
    embeddings: np.ndarray,
    model_name: str,
    collection_name: str,
    collection_id: str,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "embeddings.npy", embeddings.astype(np.float32))
    (cache_dir / "hpo_ids.json").write_text(json.dumps(list(ids)))
    (cache_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "collection_name": collection_name,
                "written_at": datetime.now(UTC).isoformat(),
                "n_terms": int(embeddings.shape[0]),
                "dim": int(embeddings.shape[1]),
                "collection_id": collection_id,
            }
        )
    )


def _clear_cache(cache_dir: Path) -> None:
    for fname in _CACHE_FILES:
        p = cache_dir / fname
        if p.exists():
            p.unlink()


def _open_collection(index_dir: Path, collection_name: str) -> chromadb.Collection:
    try:
        vector_store_config = VectorStoreConfig(
            path=str(index_dir),
            collection_name=collection_name,
        )
        client = chromadb.PersistentClient(
            path=str(index_dir),
            settings=vector_store_config.to_chromadb_settings(),
        )
        return client.get_collection(collection_name)
    except Exception as e:  # chromadb raises a variety of types
        raise FileNotFoundError(
            f"ChromaDB collection {collection_name!r} not found in {index_dir}. "
            "Run 'phentrieve index build --model-name ...' first."
        ) from e


def _read_from_chroma(
    collection: chromadb.Collection,
) -> tuple[list[str], np.ndarray]:
    got = collection.get(include=cast(Any, ["embeddings"]))
    ids = list(got["ids"])
    embeddings = np.asarray(got["embeddings"], dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(ids):
        raise ValueError(
            f"Malformed Chroma payload: {len(ids)} ids vs embeddings shape "
            f"{embeddings.shape}"
        )
    return ids, embeddings


def load_cached_embeddings(
    model_name: str,
    refresh: bool = False,
    index_dir_override: str | None = None,
) -> tuple[list[str], np.ndarray]:
    """Return (hpo_ids, embeddings) for the given model.

    First call: queries ChromaDB, writes cache, returns arrays.
    Later calls: only ask ChromaDB whether the collection is still the same one and
    read the cache. `refresh=True` forces a re-read.

    Raises FileNotFoundError if the ChromaDB collection for `model_name`
    does not exist.
    """
    collection_name = generate_collection_name(model_name)
    index_dir = (
        Path(index_dir_override)
        if index_dir_override
        else get_default_index_dir(collection_name)
    )
    cache_dir = _cache_dir_for(index_dir, collection_name)
    remove_legacy_cache(index_dir)
    collection = _open_collection(index_dir, collection_name)
    collection_id = str(collection.id)

    if not refresh:
        cached = _read_cache(cache_dir, collection_id)
        if cached is not None:
            logger.info("Loaded ontology-fidelity cache from %s", cache_dir)
            return cached
        if any((cache_dir / f).exists() for f in _CACHE_FILES):
            logger.warning(
                "Ontology-fidelity cache at %s is outdated or malformed; refreshing "
                "from Chroma",
                cache_dir,
            )

    ids, embeddings = _read_from_chroma(collection)
    try:
        _clear_cache(cache_dir)
        _write_cache(
            cache_dir, ids, embeddings, model_name, collection_name, collection_id
        )
    except OSError as e:
        logger.warning("Could not write ontology-fidelity cache: %s", e)
        return ids, embeddings
    logger.info(
        "Wrote ontology-fidelity cache: %d terms x %d dims -> %s",
        len(ids),
        embeddings.shape[1],
        cache_dir,
    )
    return ids, embeddings
