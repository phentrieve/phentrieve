"""
Dense retrieval functionality for HPO terms.

This module provides functionality for querying the ChromaDB index to retrieve
relevant HPO terms based on semantic similarity with input text.
"""

import copy
import logging
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, cast

# NOTE: Heavy dependencies (chromadb, SentenceTransformer) are only imported
# for type hints (TYPE_CHECKING) or lazily inside functions where actually used.
# This avoids the 2.8+ second chromadb import cost at module load time.
# chromadb alone loads: API, telemetry, OpenTelemetry, jsonschema, numpy typing.
if TYPE_CHECKING:
    import chromadb
    from sentence_transformers import SentenceTransformer

    from phentrieve.retrieval.flat_index import FlatVectorCollection

from phentrieve.config import (
    DEFAULT_AGGREGATION_STRATEGY,
    MIN_SIMILARITY_THRESHOLD,
    MULTI_VECTOR_RESULT_MULTIPLIER,
    VectorStoreConfig,
)
from phentrieve.embeddings import get_model_identity
from phentrieve.retrieval.aggregation import (
    AggregationStrategy,
    aggregate_multi_vector_results,
)
from phentrieve.retrieval.lexical_rescore import rescore_candidates_with_char_ngrams
from phentrieve.retrieval.utils import convert_multi_vector_to_chromadb_format
from phentrieve.utils import (
    calculate_similarity,
    generate_collection_name,
    get_default_index_dir,
    get_model_slug,
    parse_index_roots_metadata,
    resolve_data_path,
)
from phentrieve.utils import (
    sanitize_log_value as _sanitize,
)

# Maximum number of query embeddings sent to ChromaDB in one collection.query()
# call. Chroma binds per-embedding variables into a single SQLite statement, so
# large batches (long clinical notes with hundreds of chunks) exceed SQLite's
# bound-variable limit ("too many SQL variables"). See issue #402.
CHROMA_QUERY_BATCH_SIZE = 64

# Maximum number of HPO IDs sent to ChromaDB in one collection.get($in) call
# when fetching subtree vectors into memory.
CHROMA_SUBTREE_GET_BATCH_SIZE = 200

# Bounded LRU cap for in-memory subtree vector caches on long-lived retrievers.
MAX_SUBTREE_CACHE_ENTRIES = 16

# Above this subtree size, pulling every vector into RAM is slower and riskier
# than running an overfetched HNSW query and post-filtering.
MAX_EXACT_SUBTREE_IDS = 2000

# Bounded LRU cap for single-term query() and query_multi_vector() results.
MAX_QUERY_CACHE_ENTRIES = 512

_VALID_VECTOR_BACKENDS = frozenset({"auto", "flat", "chromadb"})
_EXACT_ALIAS_STRATEGIES = frozenset(
    {
        AggregationStrategy.LABEL_ONLY,
        AggregationStrategy.LABEL_SYNONYMS_MAX,
        AggregationStrategy.LABEL_SYNONYMS_CONSENSUS,
        AggregationStrategy.ALL_MAX,
    }
)
# These combine several components of a term, so every vector of a candidate must
# be scored: one that missed the truncated top-K is weak, not absent. The other
# strategies only need the best vector, which a candidate always has.
_ALL_COMPONENT_STRATEGIES = frozenset(
    {
        AggregationStrategy.LABEL_SYNONYMS_MIN,
        AggregationStrategy.LABEL_SYNONYMS_CONSENSUS,
        AggregationStrategy.ALL_WEIGHTED,
        AggregationStrategy.ALL_MIN,
        AggregationStrategy.CUSTOM,
    }
)
# Candidates are found by their best vector, while these strategies rank them by
# another score. On the flat index a wider pool is nearly free and keeps the
# ranking from depending on a small n_results.
_MIN_FLAT_RESCORE_RESULTS = 20
_EXACT_ALIAS_FLOOR = 0.99
_EXACT_ALIAS_BOOST = 0.9899
_UNCACHEABLE = object()
_FLAT_EXPORT_LOCKS_GUARD = threading.Lock()
_FLAT_EXPORT_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _flat_component_where(
    is_flat_exact: bool,
    strategy: AggregationStrategy,
) -> dict[str, Any] | None:
    """Return a pushdown component filter for FlatVectorCollection only (never ChromaDB)."""
    if not is_flat_exact:
        return None
    if strategy == AggregationStrategy.LABEL_ONLY:
        return {"component": "label"}
    if strategy in (
        AggregationStrategy.LABEL_SYNONYMS_MAX,
        AggregationStrategy.LABEL_SYNONYMS_MIN,
        AggregationStrategy.LABEL_SYNONYMS_CONSENSUS,
    ):
        return {"component": {"$in": ["label", "synonym"]}}
    return None


def _resolve_char_rescore_alpha(override: float | None = None) -> float:
    """Resolve and validate character n-gram rescoring weight alpha in [0.0, 1.0]."""
    if override is not None:
        if (
            isinstance(override, bool)
            or not isinstance(override, (int, float))
            or not math.isfinite(override)
            or override < 0.0
            or override > 1.0
        ):
            raise ValueError(
                f"char_rescore_alpha must be finite and in [0.0, 1.0], got {override!r}"
            )
        return float(override)

    raw_env = os.getenv("PHENTRIEVE_CHAR_RESCORE_ALPHA")
    if raw_env is None or not raw_env.strip():
        return 0.0

    try:
        parsed = float(raw_env.strip())
    except ValueError:
        logging.warning(
            "Invalid PHENTRIEVE_CHAR_RESCORE_ALPHA='%s'; falling back to 0.0.",
            _sanitize(raw_env),
        )
        return 0.0

    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        logging.warning(
            "Out-of-range PHENTRIEVE_CHAR_RESCORE_ALPHA='%s' (expected [0.0, 1.0]); "
            "falling back to 0.0.",
            _sanitize(raw_env),
        )
        return 0.0

    return parsed


def _get_flat_export_lock(index_dir: Path, collection_name: str) -> threading.Lock:
    key = (str(index_dir.resolve()), collection_name)
    with _FLAT_EXPORT_LOCKS_GUARD:
        lock = _FLAT_EXPORT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _FLAT_EXPORT_LOCKS[key] = lock
        return lock


def _format_device(device: Any) -> str | None:
    if isinstance(device, str):
        normalized = device.strip().lower()
        if normalized in {"cpu", "mps", "cuda"} or normalized.startswith("cuda:"):
            return normalized
        return None
    raw_type = getattr(device, "type", None)
    if raw_type in {"cuda", "mps", "cpu"}:
        raw_index = getattr(device, "index", None)
        return (
            f"{raw_type}:{raw_index}"
            if isinstance(raw_index, int) and not isinstance(raw_index, bool)
            else raw_type
        )
    return None


def _resolve_model_device(model: Any) -> str:
    """Resolve encode() device safely across PyTorch, ONNX, OpenVINO, and mocks."""
    try:
        raw_device = getattr(model, "device", None)
    except StopIteration:
        raw_device = None
    resolved = _format_device(raw_device)
    if resolved is not None:
        return resolved

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        first_param = next(iter(params_fn()), None)
        if first_param is not None:
            resolved = _format_device(getattr(first_param, "device", None))
            if resolved is not None:
                return resolved
    return "cpu"


def _freeze_cache_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        items = []
        for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
            frozen = _freeze_cache_value(v)
            if frozen is _UNCACHEABLE:
                return _UNCACHEABLE
            items.append((str(k), frozen))
        return ("dict", tuple(items))
    if isinstance(value, (list, tuple)):
        elems = []
        for v in value:
            frozen = _freeze_cache_value(v)
            if frozen is _UNCACHEABLE:
                return _UNCACHEABLE
            elems.append(frozen)
        return ("seq", tuple(elems))
    if isinstance(value, (set, frozenset)):
        elems = []
        for v in value:
            frozen = _freeze_cache_value(v)
            if frozen is _UNCACHEABLE:
                return _UNCACHEABLE
            elems.append(frozen)
        return ("set", frozenset(elems))
    return _UNCACHEABLE


class RetrievalError(RuntimeError):
    """Raised when querying the HPO vector index fails.

    Retrieval failures must not be reported as "no matching terms": callers
    (API, CLI, MCP) need to surface them as errors.
    """


class IndexRootsMismatchError(RetrievalError):
    """Raised when a collection's stored index_roots is incompatible with requirements."""


class ModelIndexMismatchError(RetrievalError):
    """Raised when an index would be queried with another model's embeddings."""


def _get_collection_name(collection: Any) -> str:
    """Return a Chroma collection name across ChromaDB 0.6 and 1.x APIs."""
    if isinstance(collection, str):
        return collection
    return str(collection.name)


def _close_chroma_client(client: Any) -> None:
    """Close a ChromaDB client if it exposes a callable close() method."""
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:
            logging.debug("Ignoring error closing ChromaDB client: %s", _sanitize(exc))


def _attach_owning_client(collection: Any, client: Any) -> None:
    """Attach the owning PersistentClient to a collection for lifecycle cleanup."""
    with suppress(AttributeError):
        collection._phentrieve_client = client


def _extract_owning_client(collection: Any) -> Any | None:
    """Retrieve an attached owning client without triggering Mock attribute creation."""
    col_dict = getattr(collection, "__dict__", None)
    if isinstance(col_dict, dict):
        return col_dict.get("_phentrieve_client")
    return None


def _validate_collection_count(collection: Any, collection_name: str) -> bool:
    """Verify collection count against expected_document_count metadata when present."""
    count = collection.count()
    meta = getattr(collection, "metadata", None)
    if isinstance(meta, Mapping):
        expected = meta.get("expected_document_count")
        if (
            isinstance(expected, int)
            and not isinstance(expected, bool)
            and expected > 0
            and count != expected
        ):
            logging.error(
                "Collection '%s' document count mismatch: found %s, expected %s",
                _sanitize(collection_name),
                _sanitize(count),
                _sanitize(expected),
            )
            return False
    logging.info(
        "Connected to collection '%s' with %s docs",
        _sanitize(collection_name),
        _sanitize(count),
    )
    return True


def connect_to_chroma(
    index_dir: str, collection_name: str, model_name: str | None = None
) -> Optional["chromadb.Collection"]:
    """
    Connect to the ChromaDB index and retrieve the specified collection.

    Args:
        index_dir: Directory where ChromaDB indices are stored
        collection_name: Name of the collection to connect to
        model_name: Optional model name to handle dimension-specific
            collections

    Returns:
        ChromaDB collection or None if connection failed
    """
    # Lazy import - only load chromadb when actually connecting to database
    # Avoids 2.8s import overhead for CLI commands that don't use ChromaDB
    from pathlib import Path

    import chromadb

    client: Any = None
    try:
        # Convert Path to string and ensure it exists
        index_dir_str = str(index_dir)

        # Create vector store configuration
        # Note: We use model_name or collection_name for config creation
        # to maintain backward compatibility with existing collections
        if model_name:
            vector_store_config = VectorStoreConfig.for_chromadb(
                model_name=model_name,
                index_dir=Path(index_dir_str),
            )
        else:
            # Fallback: create config with default settings if no model_name
            # This handles edge cases where only collection_name is provided
            vector_store_config = VectorStoreConfig(
                path=index_dir_str,
                collection_name=collection_name,
            )

        # Initialize ChromaDB client with config
        client = chromadb.PersistentClient(
            path=vector_store_config.path,
            settings=vector_store_config.to_chromadb_settings(),
        )

        try:
            # Get the collection
            collection: chromadb.Collection = client.get_collection(
                name=collection_name
            )
            if not _validate_collection_count(collection, collection_name):
                _close_chroma_client(client)
                return None
            _attach_owning_client(collection, client)
            return collection
        except Exception as e:
            logging.error(
                "Error getting collection '%s': %s",
                _sanitize(collection_name),
                _sanitize(e),
            )

            # List available collections for debugging
            collections = client.list_collections()
            if collections:
                collection_names = [_get_collection_name(c) for c in collections]
                collection_list = ", ".join(collection_names)
                logging.info("Available collections: %s", _sanitize(collection_list))

                # If model_name is provided, check if we need to create a new format.
                # Never silently fall back from a missing multi-vector (*_multi)
                # collection to a single-vector collection.
                if model_name and not collection_name.endswith("_multi"):
                    alternate_name = generate_collection_name(model_name)
                    if (
                        alternate_name != collection_name
                        and alternate_name in collection_names
                    ):
                        logging.info(
                            "Found alternate collection: %s", _sanitize(alternate_name)
                        )
                        alt_collection: chromadb.Collection = client.get_collection(
                            name=alternate_name
                        )
                        if not _validate_collection_count(
                            alt_collection, alternate_name
                        ):
                            _close_chroma_client(client)
                            return None
                        _attach_owning_client(alt_collection, client)
                        return alt_collection
            else:
                logging.error("No collections found in %s", _sanitize(index_dir))
                logging.error("Please run setup script to build the index first.")

            _close_chroma_client(client)
            return None

    except Exception as e:
        if client is not None:
            _close_chroma_client(client)
        logging.error(
            "Error connecting to ChromaDB: %s: %s", _sanitize(index_dir), _sanitize(e)
        )
        return None


class DenseRetriever:
    """
    Dense retriever for HPO terms using ChromaDB.

    This class handles connecting to a ChromaDB collection and querying it
    to retrieve relevant HPO terms based on semantic similarity.
    """

    def __init__(
        self,
        model: "SentenceTransformer",
        collection: "chromadb.Collection | FlatVectorCollection",
        min_similarity: float = MIN_SIMILARITY_THRESHOLD,
        client: Any | None = None,
        char_rescore_alpha: float | None = None,
    ):
        """
        Initialize the dense retriever.

        Args:
            model: SentenceTransformer model for encoding queries
            collection: ChromaDB or FlatVectorCollection to query
            min_similarity: Minimum similarity threshold for results
            client: Optional owning ChromaDB PersistentClient to release on close()
            char_rescore_alpha: Optional default character n-gram rescoring weight
                in [0.0, 1.0]; None falls back to PHENTRIEVE_CHAR_RESCORE_ALPHA (0.0).
        """
        self.model = model
        self.collection = collection
        self.min_similarity = min_similarity
        self.char_rescore_alpha: float | None = (
            _resolve_char_rescore_alpha(char_rescore_alpha)
            if char_rescore_alpha is not None
            else None
        )
        self._client: Any | None = (
            client if client is not None else _extract_owning_client(collection)
        )
        # These will be set in from_model_name
        self.model_name: str | None = None
        self.index_base_path: Path | None = None
        self._index_type: str | None = None  # Cached index type
        self._subtree_cache: OrderedDict[frozenset[str], dict[str, Any]] = OrderedDict()
        self._flat_subtree_rows_cache: OrderedDict[tuple[frozenset[str], Any], Any] = (
            OrderedDict()
        )
        self._subtree_cache_lock = threading.Lock()
        self._subtree_inflight: dict[frozenset[str], threading.Event] = {}
        self._query_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._query_cache_lock = threading.Lock()
        meta = getattr(collection, "metadata", None)
        if isinstance(meta, Mapping):
            space = meta.get("hnsw:space")
            if isinstance(space, str) and space != "cosine":
                logging.warning(
                    "Collection uses distance space '%s' instead of 'cosine'; "
                    "similarity conversion (1 - distance) may be inaccurate.",
                    _sanitize(space),
                )

    def _get_cached_query(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        cache = getattr(self, "_query_cache", None)
        lock = getattr(self, "_query_cache_lock", None)
        if cache is None or lock is None:
            return False, None
        with lock:
            if key not in cache:
                return False, None
            cache.move_to_end(key)
            val = cache[key]
        return True, copy.deepcopy(val)

    def _put_cached_query(self, key: tuple[Any, ...], value: Any) -> None:
        cache = getattr(self, "_query_cache", None)
        lock = getattr(self, "_query_cache_lock", None)
        if cache is None or lock is None:
            return
        cached_copy = copy.deepcopy(value)
        with lock:
            cache[key] = cached_copy
            cache.move_to_end(key)
            while len(cache) > MAX_QUERY_CACHE_ENTRIES:
                cache.popitem(last=False)

    def close(self) -> None:
        """Close the owning client/mmap handle and clear query caches (idempotent)."""
        cache = getattr(self, "_query_cache", None)
        lock = getattr(self, "_query_cache_lock", None)
        if cache is not None and lock is not None:
            with lock:
                cache.clear()
        subtree_lock = getattr(self, "_subtree_cache_lock", None)
        flat_rows_cache = getattr(self, "_flat_subtree_rows_cache", None)
        if flat_rows_cache is not None and subtree_lock is not None:
            with subtree_lock:
                flat_rows_cache.clear()
        collection = getattr(self, "collection", None)
        if getattr(collection, "_is_flat_exact", False) is True:
            close_fn = getattr(collection, "close", None)
            if callable(close_fn):
                close_fn()
        client = getattr(self, "_client", None)
        if client is not None:
            self._client = None
            _close_chroma_client(client)

    def check_model_identity(self) -> None:
        """Verify that the query encoder is the model that built the index.

        Vectors of different models are not comparable, but often have the same
        dimension, so a mix-up gives plausible but meaningless scores.

        Names are compared by slug, as collection names are, so a local copy or
        a short name of the same model is accepted. Unknown identities and
        differing revisions only log a warning: older indexes and ONNX exports do
        not record them.

        Raises:
            ModelIndexMismatchError: If both models are known and differ.
        """
        metadata = getattr(self.collection, "metadata", None)
        if not isinstance(metadata, Mapping):
            metadata = {}
        index_model = metadata.get("model")
        if not isinstance(index_model, str) or not index_model:
            logging.warning(
                "The index for '%s' does not record its embedding model; "
                "cannot verify that queries use the same one.",
                _sanitize(self.model_name),
            )
            # The collection was found under this name.
            index_model = self.model_name

        identity = get_model_identity(self.model)
        if identity is None or not index_model:
            logging.debug("Query encoder identity unknown; index check skipped")
            return
        encoder_name, encoder_revision = identity
        if get_model_slug(encoder_name) != get_model_slug(index_model):
            raise ModelIndexMismatchError(
                f"The index was built with embedding model '{index_model}', but "
                f"queries would be encoded with '{encoder_name}'. Load "
                f"'{index_model}' as the query encoder."
            )
        index_revision = metadata.get("model_revision")
        if (
            encoder_revision
            and isinstance(index_revision, str)
            and index_revision not in ("", "unpinned", encoder_revision)
        ):
            logging.warning(
                "The index for '%s' was built with model revision %s, but queries "
                "use %s; rebuild the index if scores look off.",
                _sanitize(index_model),
                _sanitize(index_revision),
                _sanitize(encoder_revision),
            )

    def get_index_roots(self) -> tuple[str, ...]:
        """Return the canonical index_roots stored on the ChromaDB collection.

        Returns an empty tuple ``()`` when metadata is missing or empty,
        representing an unrestricted index over all active HPO terms.
        """
        try:
            metadata = self.collection.metadata or {}
            raw = metadata.get("index_roots")
        except Exception as e:
            logging.warning(
                "Could not read index_roots metadata, assuming unrestricted: %s",
                _sanitize(e),
            )
            return ()
        return parse_index_roots_metadata(raw if isinstance(raw, str) else None)

    def check_index_roots_compatibility(
        self,
        *,
        configured_index_roots: Sequence[str] = (),
        required_roots: Sequence[str] = (),
        ancestors_map: Mapping[str, AbstractSet[str]] | None = None,
        strict: bool = False,
    ) -> list[str]:
        """Verify that collection ``index_roots`` metadata matches configuration.

        Detects two mismatch conditions:
        1. ``configured_index_roots`` differs from the collection's stored
           ``index_roots`` (after canonical sorting/deduplication).
        2. The collection is restricted (non-empty stored ``index_roots``) and
           a root in ``required_roots`` is not covered by the stored roots
           (either directly or via ``ancestors_map``).

        Logs a warning for each mismatch and raises ``IndexRootsMismatchError``
        when ``strict=True``. Returns the list of warning messages (empty when
        compatible).
        """
        if isinstance(configured_index_roots, (str, bytes)):
            raise TypeError(
                "configured_index_roots must be a sequence of CURIE strings, not a bare string."
            )
        if isinstance(required_roots, (str, bytes)):
            raise TypeError(
                "required_roots must be a sequence of CURIE strings, not a bare string."
            )
        stored_roots = self.get_index_roots()
        normalized_configured = tuple(
            sorted(
                {
                    root.strip()
                    for root in configured_index_roots
                    if root and root.strip()
                }
            )
        )
        normalized_required = tuple(
            sorted({root.strip() for root in required_roots if root and root.strip()})
        )

        warnings: list[str] = []

        if normalized_configured != stored_roots:
            stored_desc = ",".join(stored_roots) if stored_roots else "<all>"
            configured_desc = (
                ",".join(normalized_configured) if normalized_configured else "<all>"
            )
            warnings.append(
                "Index roots mismatch: collection has "
                f"index_roots={stored_desc} but configured index_roots={configured_desc}"
            )

        if stored_roots and normalized_required:
            stored_set = set(stored_roots)
            missing_required: list[str] = []
            for root in normalized_required:
                if root in stored_set:
                    continue
                if ancestors_map is not None:
                    root_ancestors = ancestors_map.get(root)
                    if root_ancestors and any(
                        ancestor in stored_set for ancestor in root_ancestors
                    ):
                        continue
                missing_required.append(root)
            if missing_required:
                warnings.append(
                    "Restricted index is missing required roots "
                    f"{','.join(missing_required)} (collection index_roots="
                    f"{','.join(stored_roots)})"
                )

        for warning_msg in warnings:
            logging.warning("%s", _sanitize(warning_msg))

        if strict and warnings:
            raise IndexRootsMismatchError("; ".join(warnings))

        return warnings

    def detect_index_type(self) -> str:
        """
        Detect if collection uses single-vector or multi-vector format.

        Reads the index_type from collection metadata. Returns "single_vector"
        if not found (backward compatibility).

        Returns:
            "single_vector" or "multi_vector"
        """
        if self._index_type is not None:
            return self._index_type

        try:
            metadata = self.collection.metadata
            self._index_type = metadata.get("index_type", "single_vector")
            logging.debug("Detected index type: %s", _sanitize(self._index_type))
        except Exception as e:
            logging.warning(
                "Could not detect index type, assuming single_vector: %s", _sanitize(e)
            )
            self._index_type = "single_vector"

        return self._index_type

    @classmethod
    def connect_collection(
        cls,
        model_name: str,
        index_dir: str | Path | None = None,
        multi_vector: bool = False,
    ) -> tuple["chromadb.Collection | FlatVectorCollection", Path] | None:
        """Resolve index_dir and connect to the flat or ChromaDB collection."""
        collection_name = generate_collection_name(model_name)
        if multi_vector:
            collection_name = f"{collection_name}_multi"
        final_index_dir: Path
        if index_dir is not None:
            final_index_dir = Path(index_dir)
            logging.info(
                "DenseRetriever.connect_collection: Using explicit index_dir: %s",
                _sanitize(final_index_dir),
            )
        else:
            # This will use get_default_index_dir(), which checks ENV VARS first
            final_index_dir = resolve_data_path(
                config_key="index_dir",  # Check phentrieve.yaml for 'index_dir' key
                default_func=lambda: get_default_index_dir(collection_name),
            )
            logging.info(
                "DenseRetriever.connect_collection: Resolved index dir: %s",
                _sanitize(final_index_dir),
            )

        if not final_index_dir.exists() or not final_index_dir.is_dir():
            logging.error(
                "DenseRetriever: Index dir '%s' not found or not a directory.",
                _sanitize(final_index_dir),
            )
            env_index_dir_val = os.getenv("PHENTRIEVE_INDEX_DIR")
            env_data_root_val = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
            logging.error(
                "  ENV VARS: PHENTRIEVE_INDEX_DIR='%s', PHENTRIEVE_DATA_ROOT_DIR='%s'",
                _sanitize(env_index_dir_val),
                _sanitize(env_data_root_val),
            )
            return None

        backend = (
            os.getenv("PHENTRIEVE_VECTOR_BACKEND", "auto").strip().lower() or "auto"
        )
        if backend not in _VALID_VECTOR_BACKENDS:
            logging.warning(
                "Unknown PHENTRIEVE_VECTOR_BACKEND='%s'; defaulting to 'auto'.",
                _sanitize(backend),
            )
            backend = "auto"

        if backend in {"auto", "flat"}:
            from phentrieve.retrieval.flat_index import load_flat_index

            flat_collection = load_flat_index(final_index_dir, collection_name)
            if flat_collection is not None:
                logging.info(
                    "Connected to mmap flat index '%s' with %s docs",
                    _sanitize(collection_name),
                    _sanitize(flat_collection.count()),
                )
                return flat_collection, final_index_dir
            if backend == "flat":
                logging.error(
                    "DenseRetriever: Flat index '%s' not found or invalid at '%s'.",
                    _sanitize(collection_name),
                    _sanitize(final_index_dir),
                )
                return None

        collection = connect_to_chroma(
            str(final_index_dir), collection_name, model_name
        )
        if not collection:
            logging.error(
                "DenseRetriever: Failed to connect to Chroma collection '%s' at '%s'.",
                _sanitize(collection_name),
                _sanitize(final_index_dir),
            )
            return None

        if backend == "auto":
            owning_client = _extract_owning_client(collection)
            if owning_client is not None and final_index_dir.is_dir():
                from phentrieve.retrieval.flat_index import (
                    export_flat_index_from_chroma,
                    flat_export_lock,
                    load_flat_index,
                )

                raw_name = getattr(collection, "name", None)
                export_name = (
                    raw_name
                    if isinstance(raw_name, str) and raw_name
                    else collection_name
                )
                with (
                    _get_flat_export_lock(final_index_dir, export_name),
                    flat_export_lock(final_index_dir, export_name),
                ):
                    flat_collection = load_flat_index(final_index_dir, export_name)
                    if flat_collection is None:
                        flat_collection = export_flat_index_from_chroma(
                            collection, final_index_dir
                        )
                    if flat_collection is not None:
                        _close_chroma_client(owning_client)
                        return flat_collection, final_index_dir

        return collection, final_index_dir

    @classmethod
    def from_model_name(
        cls,
        model: "SentenceTransformer",
        model_name: str,
        index_dir: str | Path | None = None,
        min_similarity: float = MIN_SIMILARITY_THRESHOLD,
        multi_vector: bool = False,
    ) -> Optional["DenseRetriever"]:
        """
        Create a retriever instance from a model name.

        Args:
            model: SentenceTransformer model instance
            model_name: Name of the model (used for collection naming)
            index_dir: Directory where ChromaDB indices are stored
            min_similarity: Minimum similarity threshold for results
            multi_vector: Connect to multi-vector index instead of single-vector

        Returns:
            DenseRetriever instance or None if connection failed

        Raises:
            ModelIndexMismatchError: If ``model`` is known to be a different model
                than the one that built the index.
        """
        connected = cls.connect_collection(
            model_name=model_name,
            index_dir=index_dir,
            multi_vector=multi_vector,
        )
        if connected is None:
            return None
        collection, final_index_dir = connected
        instance = cls(
            model,
            collection,
            min_similarity,
            client=_extract_owning_client(collection),
        )
        instance.model_name = model_name  # Store for reference
        instance.index_base_path = final_index_dir  # Store resolved path
        try:
            instance.check_model_identity()
        except ModelIndexMismatchError:
            instance.close()
            raise
        return instance

    def _cache_subtree_entry(
        self, cache_key: frozenset[str], entry: dict[str, Any]
    ) -> dict[str, Any]:
        with self._subtree_cache_lock:
            self._subtree_cache[cache_key] = entry
            self._subtree_cache.move_to_end(cache_key)
            while len(self._subtree_cache) > MAX_SUBTREE_CACHE_ENTRIES:
                self._subtree_cache.popitem(last=False)
            return entry

    def _fetch_term_vectors(self, term_ids: list[str]) -> dict[str, Any]:
        """Fetch all ChromaDB vectors of ``term_ids`` and L2-normalize them."""
        import numpy as np

        ids_acc: list[str] = []
        docs_acc: list[str] = []
        metas_acc: list[dict[str, Any]] = []
        emb_chunks: list[Any] = []

        for start in range(0, len(term_ids), CHROMA_SUBTREE_GET_BATCH_SIZE):
            batch_ids = term_ids[start : start + CHROMA_SUBTREE_GET_BATCH_SIZE]
            part = self.collection.get(
                where=cast(Any, {"hpo_id": {"$in": batch_ids}}),
                include=cast(Any, ["embeddings", "metadatas", "documents"]),
            )
            part_ids = list(part.get("ids") or [])
            if not part_ids:
                continue
            part_embs = part.get("embeddings")
            if part_embs is None or len(part_embs) == 0:
                continue
            raw_docs = list(part.get("documents") or [""] * len(part_ids))
            raw_metas = list(part.get("metadatas") or [{}] * len(part_ids))
            part_docs = [doc if isinstance(doc, str) else "" for doc in raw_docs]
            part_metas = [meta if isinstance(meta, dict) else {} for meta in raw_metas]

            ids_acc.extend(part_ids)
            docs_acc.extend(part_docs)
            metas_acc.extend(part_metas)
            emb_chunks.append(np.asarray(part_embs, dtype=np.float32))

        if not ids_acc:
            return {
                "ids": [],
                "documents": [],
                "metadatas": [],
                "unit_embeddings": None,
            }
        stored_matrix = np.vstack(emb_chunks)
        norms = np.linalg.norm(stored_matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        return {
            "ids": ids_acc,
            "documents": docs_acc,
            "metadatas": metas_acc,
            "unit_embeddings": stored_matrix / safe_norms,
        }

    def _load_allowed_term_cache(self, cache_key: frozenset[str]) -> dict[str, Any]:
        """Fetch and L2-normalize all collection vectors for ``cache_key``."""
        while True:
            with self._subtree_cache_lock:
                if cache_key in self._subtree_cache:
                    self._subtree_cache.move_to_end(cache_key)
                    return self._subtree_cache[cache_key]
                inflight = self._subtree_inflight.get(cache_key)
                if inflight is None:
                    inflight = threading.Event()
                    self._subtree_inflight[cache_key] = inflight
                    is_owner = True
                else:
                    is_owner = False

            if not is_owner:
                inflight.wait()
                continue

            try:
                return self._cache_subtree_entry(
                    cache_key, self._fetch_term_vectors(sorted(cache_key))
                )
            finally:
                with self._subtree_cache_lock:
                    self._subtree_inflight.pop(cache_key, None)
                    inflight.set()

    def _get_flat_subtree_rows(
        self,
        flat_collection: Any,
        allowed_key: frozenset[str],
        where: Mapping[str, Any] | None,
    ) -> Any:
        where_key = _freeze_cache_value(where)
        cache = getattr(self, "_flat_subtree_rows_cache", None)
        lock = getattr(self, "_subtree_cache_lock", None)
        cache_key = (allowed_key, where_key)
        if where_key is not _UNCACHEABLE and cache is not None and lock is not None:
            with lock:
                if cache_key in cache:
                    cache.move_to_end(cache_key)
                    return cache[cache_key]

        rows = flat_collection.matching_rows_for_hpo_ids(allowed_key, where=where)
        if where_key is not _UNCACHEABLE and cache is not None and lock is not None:
            with lock:
                cache[cache_key] = rows
                cache.move_to_end(cache_key)
                while len(cache) > MAX_SUBTREE_CACHE_ENTRIES:
                    cache.popitem(last=False)
        return rows

    def _query_allowed_term_ids(
        self,
        texts: list[str],
        *,
        allowed_term_ids: set[str] | frozenset[str],
        n_results: int | None,
        include_similarities: bool = True,
        overfetch_base: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run exact in-memory cosine search restricted to ``allowed_term_ids``.

        When ``n_results`` is ``None``, returns every cached vector in the
        allowed subset without truncation (used by multi-vector aggregation).
        """
        if not texts:
            return []

        def _empty_result() -> dict[str, Any]:
            result: dict[str, Any] = {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }
            if include_similarities:
                result["similarities"] = [[]]
            return result

        if not allowed_term_ids:
            return [_empty_result() for _ in texts]

        if getattr(self.collection, "_is_flat_exact", False) is True and hasattr(
            self.collection, "matching_rows_for_hpo_ids"
        ):
            try:
                import numpy as np

                # One view for rows and vectors, also if close() runs meanwhile.
                flat_col = cast(Any, self.collection).snapshot()
                vectors = flat_col.vectors
                col_ids = flat_col._ids
                col_docs = flat_col._documents
                col_metas = flat_col._metadatas
                if vectors.ndim != 2 or vectors.shape[0] == 0 or len(col_ids) == 0:
                    return [_empty_result() for _ in texts]

                rows = self._get_flat_subtree_rows(
                    flat_col, frozenset(allowed_term_ids), where
                )
                if len(rows) == 0:
                    return [_empty_result() for _ in texts]
                if n_results is not None and n_results <= 0:
                    return [_empty_result() for _ in texts]

                device_name = _resolve_model_device(self.model)
                query_embeddings = self.model.encode(
                    texts, device=device_name, show_progress_bar=False
                )
                query_matrix = np.asarray(query_embeddings, dtype=np.float32)
                if query_matrix.ndim == 1:
                    query_matrix = query_matrix.reshape(1, -1)
                flat_q_norms = np.linalg.norm(query_matrix, axis=1, keepdims=True)
                flat_query_unit = np.zeros_like(query_matrix, dtype=np.float32)
                np.divide(
                    query_matrix,
                    flat_q_norms,
                    out=flat_query_unit,
                    where=flat_q_norms > 0.0,
                )

                total = len(rows)
                if total <= 1024:
                    sim_matrix = np.clip(flat_query_unit @ vectors[rows].T, -1.0, 1.0)
                else:
                    sim_matrix = np.clip(
                        (flat_query_unit @ vectors.T)[:, rows], -1.0, 1.0
                    )

                flat_results_list: list[dict[str, Any]] = []
                if n_results is None:
                    res_ids_all = [col_ids[int(r)] for r in rows]
                    res_docs_all = [col_docs[int(r)] for r in rows]
                    res_metas_all = [col_metas[int(r)] for r in rows]
                    for i in range(len(texts)):
                        row_sims = sim_matrix[i]
                        res_dists = [max(0.0, 1.0 - float(sim)) for sim in row_sims]
                        flat_entry: dict[str, Any] = {
                            "ids": [res_ids_all],
                            "documents": [res_docs_all],
                            "metadatas": [res_metas_all],
                            "distances": [res_dists],
                        }
                        if include_similarities:
                            flat_entry["similarities"] = [
                                [calculate_similarity(d) for d in res_dists]
                            ]
                        flat_results_list.append(flat_entry)
                else:
                    k = min(int(n_results), total)
                    for i in range(len(texts)):
                        row_sims = sim_matrix[i]
                        if k < total:
                            cand = np.sort(np.argpartition(-row_sims, k - 1)[:k])
                            top_local = cand[np.argsort(-row_sims[cand], kind="stable")]
                        else:
                            top_local = np.argsort(-row_sims, kind="stable")
                        top_rows = rows[top_local]
                        res_ids = [col_ids[int(r)] for r in top_rows]
                        res_docs = [col_docs[int(r)] for r in top_rows]
                        res_metas = [col_metas[int(r)] for r in top_rows]
                        res_dists = [
                            max(0.0, 1.0 - float(row_sims[int(loc)]))
                            for loc in top_local
                        ]
                        flat_entry = {
                            "ids": [res_ids],
                            "documents": [res_docs],
                            "metadatas": [res_metas],
                            "distances": [res_dists],
                        }
                        if include_similarities:
                            flat_entry["similarities"] = [
                                [calculate_similarity(d) for d in res_dists]
                            ]
                        flat_results_list.append(flat_entry)

                return flat_results_list
            except Exception as e:
                logging.error(
                    "Error in subtree-restricted batch query to HPO index: %s",
                    _sanitize(e),
                )
                raise RetrievalError(
                    f"Subtree-restricted batch query to HPO index failed: {e}"
                ) from e

        if len(allowed_term_ids) > MAX_EXACT_SUBTREE_IDS:
            logging.warning(
                "Subtree filter has %s allowed term IDs (exceeds MAX_EXACT_SUBTREE_IDS=%s); "
                "falling back to overfetched HNSW search with post-filtering.",
                _sanitize(len(allowed_term_ids)),
                _sanitize(MAX_EXACT_SUBTREE_IDS),
            )
            overfetch_n = (
                max(n_results * 4, 20)
                if n_results is not None
                else max(overfetch_base, 10) * MULTI_VECTOR_RESULT_MULTIPLIER
            )
            fallback_kwargs: dict[str, Any] = {
                "texts": texts,
                "n_results": overfetch_n,
                "include_similarities": include_similarities,
            }
            if where is not None:
                fallback_kwargs["where"] = where
            raw_batch = self.query_batch(**fallback_kwargs)
            filtered_batch: list[dict[str, Any]] = []
            for raw_res in raw_batch:
                r_ids = (raw_res.get("ids") or [[]])[0]
                r_docs = (raw_res.get("documents") or [[]])[0]
                r_metas = (raw_res.get("metadatas") or [[]])[0]
                r_dists = (raw_res.get("distances") or [[]])[0]
                r_sims = (raw_res.get("similarities") or [[]])[0]
                kept: list[int] = []
                for j, meta in enumerate(r_metas):
                    term_id = (
                        meta.get("hpo_id") or meta.get("id")
                        if isinstance(meta, Mapping)
                        else None
                    )
                    if term_id is None and j < len(r_ids):
                        term_id = r_ids[j]
                    if term_id in allowed_term_ids:
                        kept.append(j)
                if n_results is not None:
                    kept = kept[: max(n_results, 0)]
                entry: dict[str, Any] = {
                    "ids": [[r_ids[j] for j in kept if j < len(r_ids)]],
                    "documents": [[r_docs[j] for j in kept if j < len(r_docs)]],
                    "metadatas": [[r_metas[j] for j in kept if j < len(r_metas)]],
                    "distances": [[r_dists[j] for j in kept if j < len(r_dists)]],
                }
                if include_similarities:
                    entry["similarities"] = [
                        [
                            r_sims[j]
                            if j < len(r_sims)
                            else calculate_similarity(r_dists[j])
                            for j in kept
                            if j < len(r_dists) or j < len(r_sims)
                        ]
                    ]
                filtered_batch.append(entry)
            return filtered_batch

        try:
            import numpy as np

            cached = self._load_allowed_term_cache(frozenset(allowed_term_ids))
            stored_unit = cached["unit_embeddings"]
            if stored_unit is None or not cached["ids"]:
                return [_empty_result() for _ in texts]

            device_name = _resolve_model_device(self.model)
            query_embeddings = self.model.encode(
                texts, device=device_name, show_progress_bar=False
            )
            query_matrix = np.asarray(query_embeddings, dtype=np.float32)
            if query_matrix.ndim == 1:
                query_matrix = query_matrix.reshape(1, -1)
            q_norms = np.linalg.norm(query_matrix, axis=1, keepdims=True)
            q_safe_norms = np.where(q_norms > 0.0, q_norms, 1.0)
            query_unit = query_matrix / q_safe_norms

            sim_matrix = np.clip(query_unit @ stored_unit.T, -1.0, 1.0)

            stored_ids: list[str] = cached["ids"]
            stored_docs: list[str] = cached["documents"]
            stored_metas: list[dict[str, Any]] = cached["metadatas"]

            if where:
                keep_indices = [
                    idx
                    for idx, meta in enumerate(stored_metas)
                    if isinstance(meta, Mapping)
                    and all(
                        meta.get(k) in v["$in"]
                        if isinstance(v, Mapping) and "$in" in v
                        else meta.get(k) == v
                        for k, v in where.items()
                    )
                ]
                if not keep_indices:
                    return [_empty_result() for _ in texts]
                sim_matrix = sim_matrix[:, keep_indices]
                stored_ids = [stored_ids[idx] for idx in keep_indices]
                stored_docs = [stored_docs[idx] for idx in keep_indices]
                stored_metas = [stored_metas[idx] for idx in keep_indices]

            results_list: list[dict[str, Any]] = []
            for i in range(len(texts)):
                row_sims = sim_matrix[i]
                if n_results is None:
                    res_ids = stored_ids
                    res_docs = stored_docs
                    res_metas = stored_metas
                    res_dists = [max(0.0, 1.0 - float(sim)) for sim in row_sims]
                else:
                    order = np.argsort(-row_sims, kind="stable")
                    top_indices = order[: max(n_results, 0)]
                    res_ids = [stored_ids[int(idx)] for idx in top_indices]
                    res_docs = [stored_docs[int(idx)] for idx in top_indices]
                    res_metas = [stored_metas[int(idx)] for idx in top_indices]
                    res_dists = [
                        max(0.0, 1.0 - float(row_sims[int(idx)])) for idx in top_indices
                    ]

                result: dict[str, Any] = {
                    "ids": [res_ids],
                    "documents": [res_docs],
                    "metadatas": [res_metas],
                    "distances": [res_dists],
                }
                if include_similarities:
                    result["similarities"] = [
                        [calculate_similarity(d) for d in res_dists]
                    ]
                results_list.append(result)

            return results_list
        except Exception as e:
            logging.error(
                "Error in subtree-restricted batch query to HPO index: %s",
                _sanitize(e),
            )
            raise RetrievalError(
                f"Subtree-restricted batch query to HPO index failed: {e}"
            ) from e

    def query_batch(
        self,
        texts: list[str],
        n_results: int = 10,
        include_similarities: bool = True,
        allowed_term_ids: set[str] | frozenset[str] | None = None,
        where: dict[str, Any] | None = None,
        _include_documents: bool = True,
        _query_embeddings: Any | None = None,
    ) -> list[dict[str, Any]]:
        """
        Generate embeddings for multiple texts and query the HPO index in batch.

        This method is more efficient than calling query() multiple times sequentially,
        as it:
        1. Encodes all texts in a single batch (faster)
        2. Queries ChromaDB with many embeddings per call (10-20x faster), in
           slices of CHROMA_QUERY_BATCH_SIZE to stay under SQLite's limit

        Args:
            texts: List of input texts to query
            n_results: Number of results to retrieve per text
            include_similarities: Whether to include similarity scores in results
            allowed_term_ids: Optional set of HPO IDs to restrict retrieval to via
                cached exact cosine search. When None, searches the full collection.
            where: Optional ChromaDB metadata filter forwarded to collection.query.

        Returns:
            List of dictionaries, one per input text, each containing query results
            with distances and/or similarities

        Raises:
            RetrievalError: If encoding or querying the index fails.
        """
        if not texts:
            return []

        max_len = getattr(self.model, "max_seq_length", None)
        if isinstance(max_len, int) and not isinstance(max_len, bool) and max_len > 0:
            over_limit = sum(1 for t in texts if len(t.split()) > max_len)
            if over_limit:
                logging.warning(
                    "%s of %s query text(s) exceed model max_seq_length=%s words and may be truncated.",
                    _sanitize(over_limit),
                    _sanitize(len(texts)),
                    _sanitize(max_len),
                )

        if allowed_term_ids is not None:
            return self._query_allowed_term_ids(
                texts,
                allowed_term_ids=allowed_term_ids,
                n_results=n_results,
                include_similarities=include_similarities,
                where=where,
            )

        logging.info("Processing batch query with %s texts", _sanitize(len(texts)))

        try:
            # Encode all texts in one batch - this is much faster than encoding one at a time
            query_embeddings = (
                self.model.encode(
                    texts,
                    device=_resolve_model_device(self.model),
                    show_progress_bar=False,
                )
                if _query_embeddings is None
                else _query_embeddings
            )

            is_flat_exact = getattr(self.collection, "_is_flat_exact", False) is True
            # Keep 3x candidate margin even for flat exact: the full matmul already ran
            # and argpartition of 3*k vs k costs <0.02ms while preventing under-returning
            # after downstream phenotype filtering or multi-vector synonym aggregation.
            query_n_results = n_results * 3
            logging.debug(
                "Batch querying %s texts with %s results each",
                _sanitize(len(texts)),
                _sanitize(query_n_results),
            )

            include_fields = (
                ["documents", "metadatas", "distances"]
                if _include_documents
                else ["metadatas", "distances"]
            )
            batch_results: dict[str, list[Any]] = {
                "ids": [],
                "documents": [],
                "metadatas": [],
                "distances": [],
            }
            if is_flat_exact:
                import numpy as np

                flat_query_kwargs: dict[str, Any] = {
                    "query_embeddings": np.asarray(query_embeddings, dtype=np.float32),
                    "n_results": query_n_results,
                    "include": cast(Any, include_fields),
                }
                if where is not None:
                    flat_query_kwargs["where"] = where
                part = self.collection.query(**flat_query_kwargs)
                for key, values in batch_results.items():
                    if key == "documents" and not _include_documents:
                        continue
                    values.extend(cast(list[Any], part.get(key) or []))
            else:
                # Query ChromaDB in slices of CHROMA_QUERY_BATCH_SIZE embeddings.
                # Batch queries are much faster than sequential ones, but a single
                # query with too many embeddings exceeds SQLite's bound-variable
                # limit, so slice and concatenate the per-text result lists.
                embeddings = [emb.tolist() for emb in query_embeddings]
                for start in range(0, len(embeddings), CHROMA_QUERY_BATCH_SIZE):
                    query_kwargs: dict[str, Any] = {
                        "query_embeddings": embeddings[
                            start : start + CHROMA_QUERY_BATCH_SIZE
                        ],
                        "n_results": query_n_results,
                        "include": cast(Any, include_fields),
                    }
                    if where is not None:
                        query_kwargs["where"] = where
                    part = self.collection.query(**query_kwargs)
                    for key, values in batch_results.items():
                        if key == "documents" and not _include_documents:
                            continue
                        values.extend(cast(list[Any], part.get(key) or []))

            # Convert batch results to list of individual results (one per text)
            # ChromaDB returns results as {"ids": [[...], [...]], "documents": [[...], [...]]}
            # We need to split this into [{"ids": [[...]], "documents": [[...]]}, ...]

            # Extract lists once (more efficient than per-iteration)
            ids_list = batch_results.get("ids")
            docs_list = batch_results.get("documents")
            metas_list = batch_results.get("metadatas")
            dists_list = batch_results.get("distances")

            # Validate result count matches input count
            if ids_list and len(ids_list) != len(texts):
                logging.warning(
                    "Batch result count mismatch: expected %s, got %s. Using available results.",
                    _sanitize(len(texts)),
                    _sanitize(len(ids_list)),
                )

            results_list = []
            for i in range(len(texts)):
                # Bounds check to prevent IndexError
                if ids_list and i >= len(ids_list):
                    logging.warning(
                        "Skipping text %s/%s: no result available from ChromaDB",
                        _sanitize(i + 1),
                        _sanitize(len(texts)),
                    )
                    break

                result: dict[str, Any] = {
                    "ids": [ids_list[i]] if ids_list else [[]],
                    "documents": (
                        [docs_list[i]]
                        if _include_documents and docs_list and i < len(docs_list)
                        else [[]]
                    ),
                    "metadatas": [metas_list[i]] if metas_list else [[]],
                    "distances": [dists_list[i]] if dists_list else [[]],
                }

                # Add similarity scores if requested
                if include_similarities and result["distances"][0]:
                    similarities = []
                    for distance in result["distances"][0]:
                        similarity = calculate_similarity(distance)
                        similarities.append(similarity)

                    result["similarities"] = [similarities]

                results_list.append(result)

            return results_list

        except Exception as e:
            logging.error("Error in batch query to HPO index: %s", _sanitize(e))
            # Do not turn a failed query into "no matching terms" (issue #402).
            raise RetrievalError(f"Batch query to HPO index failed: {e}") from e

    def query(
        self,
        text: str,
        n_results: int = 10,
        include_similarities: bool = True,
        allowed_term_ids: set[str] | frozenset[str] | None = None,
        where: dict[str, Any] | None = None,
        _include_documents: bool = True,
        _use_cache: bool = True,
        _query_embeddings: Any | None = None,
    ) -> dict[str, Any]:
        """
        Generate embedding for input text and query the HPO index.

        This method is now a convenience wrapper around query_batch() to avoid
        code duplication (DRY principle).

        Args:
            text: The input text to query
            n_results: Number of results to retrieve
            include_similarities: Whether to include similarity scores in result
            allowed_term_ids: Optional set of HPO IDs to restrict retrieval to.
            where: Optional ChromaDB metadata filter forwarded to query_batch.

        Returns:
            Dictionary containing query results with distances and/or similarities
        """
        logging.info("Processing query text_chars=%s", _sanitize(len(text)))

        frozen_where = _freeze_cache_value(where) if _use_cache else _UNCACHEABLE
        cache_key: tuple[Any, ...] | None = (
            (
                "query",
                text,
                n_results,
                include_similarities,
                frozenset(allowed_term_ids) if allowed_term_ids is not None else None,
                frozen_where,
                _include_documents,
            )
            if _use_cache and frozen_where is not _UNCACHEABLE
            else None
        )
        if cache_key is not None:
            hit, cached_res = self._get_cached_query(cache_key)
            if hit:
                return cast(dict[str, Any], cached_res)

        # Use query_batch() internally to avoid code duplication
        extra_kwargs: dict[str, Any] = {}
        if allowed_term_ids is not None:
            extra_kwargs["allowed_term_ids"] = allowed_term_ids
        if where is not None:
            extra_kwargs["where"] = where
        if not _include_documents:
            extra_kwargs["_include_documents"] = _include_documents
        if _query_embeddings is not None:
            extra_kwargs["_query_embeddings"] = _query_embeddings
        batch_results = self.query_batch(
            [text], n_results, include_similarities, **extra_kwargs
        )

        # Return the single result
        result = (
            batch_results[0]
            if batch_results
            else {
                "ids": [],
                "documents": [],
                "metadatas": [],
                "distances": [],
            }
        )
        if cache_key is not None:
            self._put_cached_query(cache_key, result)
        return result

    def filter_results(
        self,
        results: dict[str, Any],
        min_similarity: float | None = None,
        max_results: int | None = None,
    ) -> dict[str, Any]:
        """
        Filter query results by similarity threshold and maximum count.

        Args:
            results: Results dictionary from query method
            min_similarity: Override for minimum similarity threshold
            max_results: Maximum number of results to include

        Returns:
            Filtered results dictionary
        """
        if not results or not results.get("ids") or not results["ids"][0]:
            return results

        threshold = (
            min_similarity if min_similarity is not None else self.min_similarity
        )

        # Create filtered results
        filtered_ids = []
        filtered_documents = []
        filtered_metadatas = []
        filtered_distances = []
        filtered_similarities = []

        # Calculate similarities if not already included
        similarities = results.get("similarities", [[]])
        if not similarities[0]:
            similarities = [[calculate_similarity(d) for d in results["distances"][0]]]

        # Filter by similarity threshold
        filtered_indices = []
        for i, similarity in enumerate(similarities[0]):
            if similarity >= threshold:
                filtered_indices.append(i)

        # Sort by similarity (descending)
        filtered_indices.sort(key=lambda i: similarities[0][i], reverse=True)

        # Apply max_results limit if provided
        if max_results is not None and max_results > 0:
            filtered_indices = filtered_indices[:max_results]

        # Build filtered results
        for i in filtered_indices:
            filtered_ids.append(results["ids"][0][i])
            filtered_documents.append(results["documents"][0][i])
            filtered_metadatas.append(results["metadatas"][0][i])
            filtered_distances.append(results["distances"][0][i])
            filtered_similarities.append(similarities[0][i])

        return {
            "ids": [filtered_ids],
            "documents": [filtered_documents],
            "metadatas": [filtered_metadatas],
            "distances": [filtered_distances],
            "similarities": [filtered_similarities],
        }

    def _encode_for_rescoring(self, texts: list[str]) -> Any:
        """Encode query texts once for both retrieval and candidate rescoring."""
        import numpy as np

        try:
            embeddings = self.model.encode(
                texts, device=_resolve_model_device(self.model), show_progress_bar=False
            )
            matrix = np.asarray(embeddings, dtype=np.float32)
            return matrix.reshape(len(texts), -1)
        except Exception as e:
            logging.error("Error encoding HPO query texts: %s", _sanitize(e))
            raise RetrievalError(f"Encoding HPO query texts failed: {e}") from e

    def _rescore_candidate_terms(
        self,
        query_embeddings: Any,
        raw_results: list[dict[str, Any]],
        *,
        where: Mapping[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Score every vector of the terms found in ``raw_results``, per text.

        shortcut: candidates still come from the best-vector search, so a term
        with no vector in that pool is not considered; its score would be exact
        but it may be missing from the ranking. The ChromaDB backend uses the
        smaller pool of ``n_results`` and needs one extra ``get`` per 200 terms.
        """
        import numpy as np

        try:
            candidates = [
                frozenset(
                    meta["hpo_id"]
                    for meta in (result.get("metadatas") or [[]])[0]
                    if meta.get("hpo_id")
                )
                for result in raw_results
            ]
            rows_per_text: list[Any]
            if getattr(self.collection, "_is_flat_exact", False) is True:
                view = cast(Any, self.collection).snapshot()
                vectors, ids, metadatas = view.vectors, view._ids, view._metadatas
                rows_per_text = [
                    view.matching_rows_for_hpo_ids(terms, where=where)
                    for terms in candidates
                ]
            else:
                fetched = self._fetch_term_vectors(
                    sorted(frozenset[str]().union(*candidates))
                )
                vectors = fetched["unit_embeddings"]
                ids, metadatas = fetched["ids"], fetched["metadatas"]
                rows_by_term: dict[str, list[int]] = {}
                for row, meta in enumerate(metadatas):
                    rows_by_term.setdefault(meta.get("hpo_id", ""), []).append(row)
                rows_per_text = [
                    [row for term in terms for row in rows_by_term.get(term, ())]
                    for terms in candidates
                ]

            norms = np.linalg.norm(query_embeddings, axis=1, keepdims=True)
            unit_queries = query_embeddings / np.where(norms > 0.0, norms, 1.0)
            # Copying rows out of the mmap is only cheaper for a small share of it.
            total_rows = sum(len(rows) for rows in rows_per_text)
            all_scores = (
                unit_queries @ vectors.T if total_rows * 8 > len(ids) > 0 else None
            )
            rescored: list[dict[str, Any]] = []
            for idx, rows in enumerate(rows_per_text):
                similarities: list[float] = []
                if len(rows) > 0:
                    scores = (
                        vectors[rows] @ unit_queries[idx]
                        if all_scores is None
                        else all_scores[idx, rows]
                    )
                    similarities = [
                        calculate_similarity(1.0 - float(score)) for score in scores
                    ]
                rescored.append(
                    {
                        "ids": [[ids[int(row)] for row in rows]],
                        "metadatas": [[metadatas[int(row)] for row in rows]],
                        "similarities": [similarities],
                    }
                )
            return rescored
        except Exception as e:
            logging.error("Error rescoring HPO candidate terms: %s", _sanitize(e))
            raise RetrievalError(f"Rescoring HPO candidate terms failed: {e}") from e

    def _postprocess_multi_vector_candidates(
        self,
        query_text: str,
        aggregated: list[dict[str, Any]],
        *,
        resolved_strategy: AggregationStrategy,
        allowed_term_ids: set[str] | frozenset[str] | None,
        is_flat_exact: bool,
        effective_alpha: float,
    ) -> list[dict[str, Any]]:
        """Apply flat-index exact alias recovery and optional char n-gram rescoring."""
        if (
            is_flat_exact
            and resolved_strategy in _EXACT_ALIAS_STRATEGIES
            and hasattr(self.collection, "exact_alias_matches")
        ):
            allowed_comps = (
                frozenset({"label"})
                if resolved_strategy == AggregationStrategy.LABEL_ONLY
                else frozenset({"label", "synonym"})
            )
            exact_hits = cast(Any, self.collection).exact_alias_matches(
                query_text,
                allowed_term_ids=allowed_term_ids,
                allowed_components=allowed_comps,
            )
            if exact_hits:
                by_hpo = {item["hpo_id"]: item for item in aggregated}
                changed = False
                for hit in exact_hits:
                    hpo_id = hit["hpo_id"]
                    existing = by_hpo.get(hpo_id)
                    if existing is not None:
                        dense_sim = float(existing.get("similarity", 0.0))
                        comp_scores = existing.get("component_scores") or {}
                        comp_vals = [
                            float(s)
                            for s in (
                                comp_scores.get("label"),
                                *(comp_scores.get("synonyms") or ()),
                            )
                            if s is not None
                        ]
                        best_comp = max(comp_vals) if comp_vals else dense_sim
                        if (
                            dense_sim >= _EXACT_ALIAS_FLOOR
                            or best_comp >= _EXACT_ALIAS_FLOOR
                        ):
                            continue
                        existing["similarity"] = max(dense_sim, _EXACT_ALIAS_BOOST)
                        existing["matched_component"] = hit["component"]
                        existing["matched_text"] = hit["matched_text"]
                        changed = True
                    else:
                        new_entry: dict[str, Any] = {
                            "hpo_id": hpo_id,
                            "label": hit["label"],
                            "similarity": _EXACT_ALIAS_BOOST,
                            "component_scores": {
                                "label": (
                                    _EXACT_ALIAS_BOOST
                                    if hit["component"] == "label"
                                    else None
                                ),
                                "synonyms": (
                                    [_EXACT_ALIAS_BOOST]
                                    if hit["component"] == "synonym"
                                    else []
                                ),
                                "definition": None,
                            },
                            "matched_component": hit["component"],
                            "matched_text": hit["matched_text"],
                        }
                        aggregated.append(new_entry)
                        by_hpo[hpo_id] = new_entry
                        changed = True
                if changed:
                    aggregated.sort(
                        key=lambda item: float(item["similarity"]), reverse=True
                    )

        if effective_alpha > 0.0:
            aggregated = rescore_candidates_with_char_ngrams(
                query_text,
                aggregated,
                alpha=effective_alpha,
                preserve_dense_score=True,
            )

        return aggregated

    def query_multi_vector(
        self,
        text: str,
        n_results: int = 10,
        aggregation_strategy: str | AggregationStrategy = DEFAULT_AGGREGATION_STRATEGY,
        component_weights: dict[str, float] | None = None,
        custom_formula: str | None = None,
        allowed_term_ids: set[str] | frozenset[str] | None = None,
        char_rescore_alpha: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query a multi-vector index with score aggregation.

        This method queries the multi-vector index, groups results by HPO ID,
        and aggregates component scores using the specified strategy.

        Args:
            text: The input text to query
            n_results: Number of HPO terms to return (after aggregation)
            aggregation_strategy: Strategy for combining component scores
            component_weights: Weights for "all_weighted" strategy
            custom_formula: Formula for "custom" strategy
            allowed_term_ids: Optional set of HPO IDs to restrict retrieval to.
            char_rescore_alpha: Optional character n-gram rescoring blend weight
                in [0.0, 1.0]; overrides instance default and env var when set.

        Returns:
            List of result dictionaries sorted by aggregated score:
            [
                {
                    "hpo_id": "HP:0001250",
                    "label": "Seizure",
                    "similarity": 0.92,
                    "component_scores": {
                        "label": 0.85,
                        "synonyms": [0.92, 0.78],
                        "definition": 0.65,
                    },
                }
            ]
        """
        # Verify this is a multi-vector index
        index_type = self.detect_index_type()
        if index_type != "multi_vector":
            logging.warning(
                "query_multi_vector called on %s index. Results may be incorrect.",
                _sanitize(index_type),
            )

        logging.info(
            "Multi-vector query text_chars=%s with strategy %s",
            _sanitize(len(text)),
            _sanitize(str(aggregation_strategy)),
        )

        resolved_strategy = (
            aggregation_strategy
            if isinstance(aggregation_strategy, AggregationStrategy)
            else AggregationStrategy(aggregation_strategy)
        )
        effective_alpha = _resolve_char_rescore_alpha(
            char_rescore_alpha
            if char_rescore_alpha is not None
            else getattr(self, "char_rescore_alpha", None)
        )

        weights_key = (
            tuple(sorted(component_weights.items()))
            if component_weights is not None
            else None
        )
        mv_cache_key: tuple[Any, ...] = (
            "multi_vector",
            text,
            n_results,
            resolved_strategy.value,
            weights_key,
            custom_formula,
            frozenset(allowed_term_ids) if allowed_term_ids is not None else None,
            effective_alpha,
        )
        hit, cached_mv = self._get_cached_query(mv_cache_key)
        if hit:
            return cast(list[dict[str, Any]], cached_mv)

        # Do NOT push ChromaDB `where` filters for any strategy: in ChromaDB 1.5.x
        # even equality filters trigger a ~50ms SQLite scan per query, whereas on
        # FlatVectorCollection contiguous component blocks make component filters a
        # zero-copy mmap slice SGEMM with exact recall.
        is_flat_exact = getattr(self.collection, "_is_flat_exact", False) is True
        component_where = _flat_component_where(is_flat_exact, resolved_strategy)
        raw_n_results = (
            n_results
            if (
                is_flat_exact
                and resolved_strategy == AggregationStrategy.LABEL_ONLY
                and effective_alpha == 0.0
            )
            else (
                max(n_results, _MIN_FLAT_RESCORE_RESULTS)
                if is_flat_exact and resolved_strategy in _ALL_COMPONENT_STRATEGIES
                else n_results
            )
            * MULTI_VECTOR_RESULT_MULTIPLIER
        )

        # Query the index via query(..., _use_cache=False) so callers/tests mocking
        # retriever.query keep working without double-caching raw dicts in _query_cache.
        if allowed_term_ids is None:
            query_kwargs: dict[str, Any] = {
                "text": text,
                "n_results": raw_n_results,
                "include_similarities": True,
                "_include_documents": False,
                "_use_cache": False,
            }
            if component_where is not None:
                query_kwargs["where"] = component_where
            if resolved_strategy in _ALL_COMPONENT_STRATEGIES:
                embeddings = self._encode_for_rescoring([text])
                raw_results = self._rescore_candidate_terms(
                    embeddings,
                    [self.query(**query_kwargs, _query_embeddings=embeddings)],
                    where=component_where,
                )[0]
            else:
                raw_results = self.query(**query_kwargs)
        else:
            # Score every cached vector of the allowed subset without truncation
            # so all component vectors participate in multi-vector aggregation.
            allowed_kwargs: dict[str, Any] = {
                "allowed_term_ids": allowed_term_ids,
                "n_results": None,
                "include_similarities": True,
                "overfetch_base": n_results,
            }
            if component_where is not None:
                allowed_kwargs["where"] = component_where
            raw_results = self._query_allowed_term_ids([text], **allowed_kwargs)[0]

        # Aggregate results by HPO ID without prematurely dropping low-scoring
        # candidates; callers apply their own threshold (matches query/query_batch).
        aggregated = aggregate_multi_vector_results(
            results=raw_results,
            strategy=resolved_strategy,
            weights=component_weights,
            custom_formula=custom_formula,
            min_similarity=0.0,
        )
        aggregated = self._postprocess_multi_vector_candidates(
            text,
            aggregated,
            resolved_strategy=resolved_strategy,
            allowed_term_ids=allowed_term_ids,
            is_flat_exact=is_flat_exact,
            effective_alpha=effective_alpha,
        )

        # Return top n_results
        top_results = aggregated[:n_results]
        self._put_cached_query(mv_cache_key, top_results)
        return top_results

    def query_batch_multi_vector(
        self,
        texts: list[str],
        n_results: int = 10,
        aggregation_strategy: str | AggregationStrategy = DEFAULT_AGGREGATION_STRATEGY,
        component_weights: dict[str, float] | None = None,
        custom_formula: str | None = None,
        allowed_term_ids: set[str] | frozenset[str] | None = None,
        char_rescore_alpha: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query a multi-vector index for multiple texts with per-text HPO aggregation.

        Returns one ChromaDB-style result dictionary per input text, matching
        the shape consumed by process_chunk_matches().

        Raises:
            RetrievalError: If querying the index fails.
            ValueError: If the aggregation strategy, formula, or alpha is invalid.
        """
        if not texts:
            return []

        resolved_strategy = (
            aggregation_strategy
            if isinstance(aggregation_strategy, AggregationStrategy)
            else AggregationStrategy(aggregation_strategy)
        )
        effective_alpha = _resolve_char_rescore_alpha(
            char_rescore_alpha
            if char_rescore_alpha is not None
            else getattr(self, "char_rescore_alpha", None)
        )

        index_type = self.detect_index_type()
        if index_type != "multi_vector":
            logging.warning(
                "query_batch_multi_vector called on %s index. Results may be incorrect.",
                _sanitize(index_type),
            )

        is_flat_exact = getattr(self.collection, "_is_flat_exact", False) is True
        component_where = _flat_component_where(is_flat_exact, resolved_strategy)
        raw_n_results = (
            n_results
            if (
                is_flat_exact
                and resolved_strategy == AggregationStrategy.LABEL_ONLY
                and effective_alpha == 0.0
            )
            else (
                max(n_results, _MIN_FLAT_RESCORE_RESULTS)
                if is_flat_exact and resolved_strategy in _ALL_COMPONENT_STRATEGIES
                else n_results
            )
            * MULTI_VECTOR_RESULT_MULTIPLIER
        )

        if allowed_term_ids is None:
            qb_kwargs: dict[str, Any] = {
                "texts": texts,
                "n_results": raw_n_results,
                "include_similarities": True,
                "_include_documents": False,
            }
            if component_where is not None:
                qb_kwargs["where"] = component_where
            if resolved_strategy in _ALL_COMPONENT_STRATEGIES:
                embeddings = self._encode_for_rescoring(texts)
                raw_batch_results = self._rescore_candidate_terms(
                    embeddings,
                    self.query_batch(**qb_kwargs, _query_embeddings=embeddings),
                    where=component_where,
                )
            else:
                raw_batch_results = self.query_batch(**qb_kwargs)
        else:
            allowed_kwargs: dict[str, Any] = {
                "allowed_term_ids": allowed_term_ids,
                "n_results": None,
                "include_similarities": True,
                "overfetch_base": n_results,
            }
            if component_where is not None:
                allowed_kwargs["where"] = component_where
            raw_batch_results = self._query_allowed_term_ids(texts, **allowed_kwargs)

        converted_results: list[dict[str, Any]] = []
        for q_text, raw_results in zip(texts, raw_batch_results, strict=False):
            aggregated = aggregate_multi_vector_results(
                results=raw_results,
                strategy=resolved_strategy,
                weights=component_weights,
                custom_formula=custom_formula,
                min_similarity=0.0,
            )
            aggregated = self._postprocess_multi_vector_candidates(
                q_text,
                aggregated,
                resolved_strategy=resolved_strategy,
                allowed_term_ids=allowed_term_ids,
                is_flat_exact=is_flat_exact,
                effective_alpha=effective_alpha,
            )[:n_results]
            converted_results.append(
                convert_multi_vector_to_chromadb_format(
                    aggregated,
                    include_similarities=True,
                )
            )

        while len(converted_results) < len(texts):
            converted_results.append(
                convert_multi_vector_to_chromadb_format(
                    [],
                    include_similarities=True,
                )
            )
        return converted_results
