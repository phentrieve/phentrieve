"""
ChromaDB index management for HPO terms.

This module provides functionality for building and managing ChromaDB vector indices
for HPO terms, allowing efficient semantic search.
"""

import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.api.types import Metadatas
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from phentrieve.config import VectorStoreConfig
from phentrieve.retrieval.dense_retriever import _resolve_model_device
from phentrieve.retrieval.flat_index import (
    delete_flat_index,
    export_flat_index_from_chroma,
    load_flat_index,
    write_flat_index,
)
from phentrieve.utils import get_embedding_dimension, get_model_slug


def format_index_roots_metadata(index_roots: Sequence[str] | None) -> str:
    """Format index root CURIEs as a canonical ChromaDB metadata string.

    Empty or ``None`` returns ``""``, representing an unrestricted index over
    all active HPO terms. Non-empty sequences return comma-separated,
    deduplicated, sorted CURIE strings (e.g. ``"HP:0000118,HP:0012823"``).
    """
    if isinstance(index_roots, (str, bytes)):
        raise TypeError(
            "index_roots must be a sequence of CURIE strings, not a bare string."
        )
    if not index_roots:
        return ""
    cleaned = sorted({root.strip() for root in index_roots if root and root.strip()})
    return ",".join(cleaned)


def parse_index_roots_metadata(raw: str | None) -> tuple[str, ...]:
    """Parse ChromaDB ``index_roots`` metadata into a canonical sorted tuple.

    Missing or empty metadata returns ``()``, representing an unrestricted index.
    """
    if not raw:
        return ()
    cleaned = sorted({part.strip() for part in raw.split(",") if part.strip()})
    return tuple(cleaned)


def format_translation_languages_metadata(
    translation_languages: Sequence[str] | None,
) -> str:
    """Format Babelon translation languages as a canonical ChromaDB metadata string.

    Empty or ``None`` returns ``""``, representing no localized Babelon translations.
    Non-empty sequences return comma-separated, deduplicated, sorted lowercase
    ISO 639 codes (e.g. ``"de,fr"``).
    """
    if isinstance(translation_languages, (str, bytes)):
        raise TypeError(
            "translation_languages must be a sequence of language codes, not a bare string."
        )
    if not translation_languages:
        return ""
    cleaned = sorted(
        {
            lang.strip().lower()
            for lang in translation_languages
            if lang and lang.strip()
        }
    )
    return ",".join(cleaned)


def parse_translation_languages_metadata(raw: str | None) -> tuple[str, ...]:
    """Parse ChromaDB ``translation_languages`` metadata into a canonical sorted tuple.

    Missing or empty metadata returns ``()``.
    """
    if not raw:
        return ()
    cleaned = sorted({part.strip().lower() for part in raw.split(",") if part.strip()})
    return tuple(cleaned)


def _resolve_model_dimension(model: Any, model_name: str) -> int:
    """Resolve embedding dimension from the loaded model before name-based fallback."""
    for method_name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        getter = getattr(model, method_name, None)
        if callable(getter):
            dim = getter()
            if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
                return dim
    return get_embedding_dimension(model_name)


def build_chromadb_index(
    documents: list[str],
    metadatas: Metadatas,
    ids: list[str],
    model: SentenceTransformer,
    model_name: str,
    batch_size: int = 100,
    recreate: bool = False,
    index_dir: Path | None = None,
    index_type: str = "single_vector",
    hpo_version: str | None = None,
    hpo_source_sha256: str | None = None,
    model_revision: str | None = None,
    index_roots: Sequence[str] | None = None,
    translation_languages: Sequence[str] | None = None,
) -> bool:
    """
    Build a ChromaDB index for the given documents using the specified embedding model.

    Args:
        documents: List of document strings to index
        metadatas: List of metadata dictionaries
        ids: List of document IDs
        model: SentenceTransformer model instance
        model_name: Name of the model (used for collection naming)
        batch_size: Number of documents to process at once
        recreate: Whether to recreate the collection if it exists
        index_dir: Directory to store the index
        index_type: Type of index - "single_vector" or "multi_vector"
        hpo_version: Resolved HPO release tag used to create the source database.
        hpo_source_sha256: Verified SHA-256 for the source hp.json.
        model_revision: Optional immutable Hugging Face revision for the model.
        index_roots: Optional sequence of HPO root CURIEs restricting the index.
            Empty or None represents an unrestricted index over all active terms.
        translation_languages: Optional sequence of ISO 639 language codes
            indexed from Babelon translations. Empty or None represents none.

    Returns:
        bool: True if indexing was successful, False otherwise
    """
    if not documents:
        logging.error("No documents provided for indexing")
        return False

    if not hpo_version or hpo_version == "latest":
        logging.error("A resolved, pinned HPO version is required for indexing")
        return False

    # Validate index_dir is provided
    if index_dir is None:
        logging.error("index_dir must be provided for indexing")
        return False

    # Validate model name
    get_model_slug(model_name)

    # Make sure index directory exists
    os.makedirs(index_dir, exist_ok=True)

    # Record start time for performance measurement
    start_time = time.time()
    client: Any | None = None

    def finish(result: bool) -> bool:
        """Release the persistent database handle before returning."""
        if client is not None:
            try:
                client.close()
            except Exception as error:
                logging.warning("Unable to close ChromaDB client: %s", error)
        return result

    # Initialize ChromaDB
    logging.info(f"Initializing ChromaDB at {index_dir}")
    try:
        # Convert Path to string and ensure it exists
        index_dir_str = str(index_dir)
        os.makedirs(index_dir_str, exist_ok=True)

        # Create vector store configuration
        multi_vector = index_type == "multi_vector"
        vector_store_config = VectorStoreConfig.for_chromadb(
            model_name=model_name,
            index_dir=index_dir,
            multi_vector=multi_vector,
        )

        # Initialize ChromaDB client with config
        client = chromadb.PersistentClient(
            path=vector_store_config.path,
            settings=vector_store_config.to_chromadb_settings(),
        )

        # Check if collection already exists
        try:
            existing_collection = client.get_collection(
                name=vector_store_config.collection_name
            )

            existing_count = existing_collection.count()
            if recreate or existing_count == 0:
                logging.info(
                    f"Deleting existing collection: {vector_store_config.collection_name}"
                )
                client.delete_collection(name=vector_store_config.collection_name)
                delete_flat_index(index_dir, vector_store_config.collection_name)
            else:
                logging.info(
                    f"Collection {vector_store_config.collection_name} already exists with {existing_count} documents"
                )
                formatted_index_roots = format_index_roots_metadata(index_roots)
                formatted_translation_languages = format_translation_languages_metadata(
                    translation_languages
                )
                expected_metadata = {
                    "hpo_version": hpo_version,
                    "hpo_source_sha256": hpo_source_sha256 or "",
                    "model": model_name,
                    "model_revision": model_revision or "unpinned",
                    "index_type": index_type,
                    "expected_document_count": len(documents),
                    "index_roots": formatted_index_roots,
                    "translation_languages": formatted_translation_languages,
                }
                existing_metadata = existing_collection.metadata or {}
                mismatched_metadata = {}
                for key, value in expected_metadata.items():
                    # Legacy collections without "index_roots" or
                    # "translation_languages" keys are treated as empty ("").
                    if key == "index_roots":
                        raw_existing = existing_metadata.get(key)
                        actual: Any = format_index_roots_metadata(
                            parse_index_roots_metadata(
                                raw_existing if isinstance(raw_existing, str) else None
                            )
                        )
                    elif key == "translation_languages":
                        raw_existing = existing_metadata.get(key)
                        actual = format_translation_languages_metadata(
                            parse_translation_languages_metadata(
                                raw_existing if isinstance(raw_existing, str) else None
                            )
                        )
                    else:
                        actual = existing_metadata.get(key)
                    if actual != value:
                        mismatched_metadata[key] = (actual, value)
                if mismatched_metadata:
                    logging.error(
                        "Existing collection metadata does not match this build: %s. "
                        "Use recreate=True to rebuild it.",
                        mismatched_metadata,
                    )
                    return finish(False)
                if existing_count == len(documents):
                    logging.info("Using an existing complete, matching collection")
                    existing_flat = load_flat_index(
                        index_dir, vector_store_config.collection_name
                    )
                    if existing_flat is not None:
                        existing_flat.close()
                    else:
                        exported_flat = export_flat_index_from_chroma(
                            existing_collection, index_dir
                        )
                        if exported_flat is not None:
                            exported_flat.close()
                    return finish(True)
                logging.error(
                    "Existing collection has %d documents; expected %d. "
                    "Use recreate=True to rebuild it.",
                    existing_count,
                    len(documents),
                )
                return finish(False)
        except Exception as e:
            # Collection didn't exist or some other error
            logging.debug(f"Note: {e}")

        # Always remove any pre-existing flat sidecar before creating a new collection
        delete_flat_index(index_dir, vector_store_config.collection_name)

        # Check model embedding dimension
        model_dimension = _resolve_model_dimension(model, model_name)
        logging.info(
            f"Using embedding dimension {model_dimension} for model {model_name}"
        )

        formatted_index_roots = format_index_roots_metadata(index_roots)
        formatted_translation_languages = format_translation_languages_metadata(
            translation_languages
        )
        collection_metadata: dict[str, Any] = {
            "hpo_version": hpo_version,
            "hpo_source_sha256": hpo_source_sha256 or "",
            "model": model_name,
            "model_revision": model_revision or "unpinned",
            "dimension": model_dimension,
            "expected_document_count": len(documents),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hnsw:space": vector_store_config.distance_metric,
            "index_type": index_type,
            "index_roots": formatted_index_roots,
            "translation_languages": formatted_translation_languages,
        }
        collection = client.create_collection(
            name=vector_store_config.collection_name,
            metadata=collection_metadata,
        )
        logging.info(
            f"Created new collection: {vector_store_config.collection_name} with dimension {model_dimension}"
        )
    except Exception as e:
        logging.error(f"Error initializing ChromaDB: {e}")
        return finish(False)

    # Get the device the model is on
    device_name = _resolve_model_device(model)

    # Generate embeddings and add to ChromaDB in batches
    total_batches = len(documents) // batch_size + (
        1 if len(documents) % batch_size > 0 else 0
    )
    logging.info(
        f"Computing embeddings for {len(documents)} HPO terms using {device_name}..."
    )

    all_embedding_batches: list[np.ndarray] = []

    # Add a clear progress bar for batch processing
    for i in tqdm(
        range(0, len(documents), batch_size),
        desc="Batches",
        total=total_batches,
        unit="batch",
    ):
        batch_docs = documents[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]

        try:
            # Generate embeddings for the batch
            embeddings = model.encode(batch_docs, device=device_name)
            batch_emb_list = embeddings.tolist()
            batch_emb_array = (
                np.asarray(embeddings, dtype=np.float32)
                if isinstance(embeddings, np.ndarray)
                else np.asarray(batch_emb_list, dtype=np.float32)
            )
            all_embedding_batches.append(batch_emb_array)

            # Add to ChromaDB
            # Cast to satisfy ChromaDB's strict type requirements
            collection.add(
                documents=batch_docs,
                embeddings=batch_emb_list,
                metadatas=list(batch_meta),
                ids=batch_ids,
            )
        except Exception as e:
            logging.error(
                f"Error processing batch {i // batch_size + 1}/{total_batches}: {e}"
            )
            try:
                client.delete_collection(name=vector_store_config.collection_name)
            except Exception as cleanup_err:
                logging.warning(
                    "Failed to delete partial collection '%s': %s",
                    vector_store_config.collection_name,
                    cleanup_err,
                )
            delete_flat_index(index_dir, vector_store_config.collection_name)
            return finish(False)

    try:
        persisted_count = collection.count()
    except Exception as count_err:
        logging.error(
            "Failed to verify persisted document count for '%s': %s",
            vector_store_config.collection_name,
            count_err,
        )
        try:
            client.delete_collection(name=vector_store_config.collection_name)
        except Exception as cleanup_err:
            logging.warning(
                "Failed to delete unverified collection '%s': %s",
                vector_store_config.collection_name,
                cleanup_err,
            )
        delete_flat_index(index_dir, vector_store_config.collection_name)
        return finish(False)

    if persisted_count != len(documents):
        logging.error(
            "Incomplete index build: collection contains %d documents; expected %d",
            persisted_count,
            len(documents),
        )
        try:
            client.delete_collection(name=vector_store_config.collection_name)
        except Exception as cleanup_err:
            logging.warning(
                "Failed to delete incomplete collection '%s': %s",
                vector_store_config.collection_name,
                cleanup_err,
            )
        delete_flat_index(index_dir, vector_store_config.collection_name)
        return finish(False)

    try:
        write_flat_index(
            index_dir,
            vector_store_config.collection_name,
            embeddings=np.vstack(all_embedding_batches),
            ids=ids,
            metadatas=[dict(m) if isinstance(m, Mapping) else {} for m in metadatas],
            documents=documents,
            collection_metadata=collection_metadata,
        )
    except Exception as flat_err:
        logging.warning(
            "Failed to write flat vector sidecar for '%s': %s",
            vector_store_config.collection_name,
            flat_err,
        )
        delete_flat_index(index_dir, vector_store_config.collection_name)

    end_time = time.time()
    logging.info(f"Index built successfully in {end_time - start_time:.2f} seconds!")
    logging.info(f"Indexed {len(documents)} documents ({index_type} index).")
    logging.info(f"Index location: {os.path.abspath(str(index_dir))}")
    return finish(True)
