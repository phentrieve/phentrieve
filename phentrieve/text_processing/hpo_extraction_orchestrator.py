"""Module for orchestrating HPO term extraction from text.

This module provides functionality to extract HPO terms from text using a
pipeline-based approach with dense retrieval.
"""

import logging
from typing import Any

from phentrieve.retrieval.dense_retriever import DenseRetriever
from phentrieve.retrieval.utils import query_chunk_candidates
from phentrieve.text_processing._hpo_extraction_helpers import (
    _find_negated_scope_spans,
    aggregate_and_rank,
    build_evidence_map,
    load_term_details,
    process_chunk_matches,
)
from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.orchestration_result import OrchestrationResult

logger = logging.getLogger(__name__)

_RESULT_KEYS = ("ids", "documents", "metadatas", "distances", "similarities")
# Small over-fetch buffer so skipping non-phenotype hits (e.g. clinical
# modifiers like HP:0033349) does not shrink num_results_per_chunk=1 to 0 (#468).
_NON_PHENOTYPE_OVERFETCH = 3


def _scope_in_chunk(chunk_text: str, scope: str) -> str:
    """Part of a negated scope that lies in the chunk, or all of it if not found.

    In a list ("no cysts, stones or masses") the scope of the first chunk goes on in
    the next ones, which are searched themselves.
    """
    lowered = same_length_lower(scope)
    for start, end in _find_negated_scope_spans(chunk_text, [scope]):
        inside = same_length_lower(chunk_text[start:end])
        # Punctuation at the edges is not worth a separate search text.
        if (at := lowered.find(inside)) >= 0 and len(inside) < len(
            scope.rstrip(".,;:")
        ):
            return scope[at : at + len(inside)]
    return scope


def _collect_negated_scopes(
    text_chunks: list[str],
    assertion_statuses: list[str | None] | None,
    chunk_negated_scope_texts: list[list[str]] | None,
) -> dict[int, str]:
    """Return chunk_idx -> non-empty scope text for negated chunks."""
    if not assertion_statuses or not chunk_negated_scope_texts:
        return {}
    limit = min(
        len(text_chunks), len(assertion_statuses), len(chunk_negated_scope_texts)
    )
    scopes: dict[int, str] = {}
    for idx in range(limit):
        if assertion_statuses[idx] == "negated":
            scope = " ".join(
                _scope_in_chunk(text_chunks[idx], text)
                for text in chunk_negated_scope_texts[idx]
            ).strip()
            if scope:
                scopes[idx] = scope
    return scopes


def _row_sort_key(row: dict[str, Any]) -> tuple[float, float]:
    """Return ``(blend_or_sim, dense_sim)`` preserving char-rescore rank order."""
    row_sim = float(row.get("similarities") or 0.0)
    metadata = row.get("metadatas")
    if isinstance(metadata, dict):
        raw_blend = metadata.get("blend_score")
        if isinstance(raw_blend, (int, float)) and not isinstance(raw_blend, bool):
            return (float(raw_blend), row_sim)
    return (row_sim, row_sim)


def _merge_query_results(
    first: dict[str, Any], second: dict[str, Any], n_results: int
) -> dict[str, Any]:
    """Union of two single-query results; per HPO ID the higher score wins."""
    keys = [
        key
        for key in _RESULT_KEYS
        if first.get(key) is not None or second.get(key) is not None
    ]
    best: dict[str, dict[str, Any]] = {}
    for result in (first, second):
        columns = {key: (result.get(key) or [[]])[0] for key in keys}
        for i, metadata in enumerate(columns.get("metadatas") or []):
            hpo_id = metadata.get("id") or metadata.get("hpo_id")
            row = {
                key: column[i] if i < len(column) else None
                for key, column in columns.items()
            }
            if hpo_id and (
                hpo_id not in best or _row_sort_key(row) > _row_sort_key(best[hpo_id])
            ):
                best[hpo_id] = row
    ranked = sorted(best.values(), key=_row_sort_key, reverse=True)[:n_results]
    return {key: [[row[key] for row in ranked]] for key in keys}


def orchestrate_hpo_extraction(
    text_chunks: list[str],
    retriever: DenseRetriever,
    num_results_per_chunk: int = 10,
    chunk_retrieval_threshold: float = 0.3,
    language: str = "en",
    top_term_per_chunk: bool = False,
    min_confidence_for_aggregated: float = 0.0,
    assertion_statuses: list[str | None] | None = None,
    include_details: bool = False,
    precomputed_query_results: list[dict] | None = None,
    chunk_negated_scope_texts: list[list[str]] | None = None,
    skip_aggregation: bool = False,
) -> OrchestrationResult:
    """Orchestrate HPO term extraction from text.

    Process involves:
    1. Getting matches for each chunk
    2. Aggregating and deduplicating results

    Args:
        text_chunks: List of text chunks to process
        retriever: Dense retriever for HPO terms
        num_results_per_chunk: Number of results per chunk
        chunk_retrieval_threshold: Min similarity threshold for HPO term matches per chunk
        language: Language code (e.g. 'en', 'de')
        top_term_per_chunk: If True, only keep top term per chunk
        min_confidence_for_aggregated: Minimum score that the best match of an
            aggregated term must reach for the term to be kept
        assertion_statuses: Optional list of assertion statuses per chunk
        include_details: If True, include HPO term definitions and synonyms in results
        precomputed_query_results: Optional pre-fetched per-chunk raw retrieval
            results (same shape as ``DenseRetriever.query_batch`` output, one
            entry per chunk). When provided, retrieval is skipped and
            aggregation runs over the supplied data. Used by the adaptive
            rechunker to re-aggregate over a curated mix of original and
            child-chunk raw results without re-querying.

    Returns:
        OrchestrationResult dataclass exposing ``aggregated_results``,
        ``chunk_results``, and ``raw_query_results``. Iteration and indexing
        yield the legacy 2-tuple ``(aggregated_results, chunk_results)`` for
        backward compatibility with existing call sites.
    """
    # OPTIMIZATION: Query all chunks at once using batch API (10-20x faster!)
    # This replaces the sequential query loop with a single batch query to ChromaDB.
    # If precomputed_query_results is supplied (e.g. from the adaptive
    # rechunker's re-aggregation pass), skip retrieval and use it directly.
    if precomputed_query_results is not None:
        if len(precomputed_query_results) != len(text_chunks):
            raise ValueError(
                f"precomputed_query_results length ({len(precomputed_query_results)}) "
                f"does not match text_chunks length ({len(text_chunks)})"
            )
        all_query_results = precomputed_query_results
        logger.info(
            "Using %d precomputed query results (skipping retrieval)",
            len(all_query_results),
        )
    else:
        fetch_n_results = num_results_per_chunk + _NON_PHENOTYPE_OVERFETCH
        if not text_chunks:
            all_query_results = []
        else:
            # Coalesce primary chunks and unique negated scopes into one batch
            # query to avoid a second encode + retrieval round-trip.
            scopes = _collect_negated_scopes(
                text_chunks,
                assertion_statuses,
                chunk_negated_scope_texts,
            )
            combined_texts = list(text_chunks)
            text_to_idx: dict[str, int] = {}
            for i, chunk_text in enumerate(text_chunks):
                text_to_idx.setdefault(chunk_text, i)
            for scope in scopes.values():
                if scope not in text_to_idx:
                    text_to_idx[scope] = len(combined_texts)
                    combined_texts.append(scope)

            combined_results = query_chunk_candidates(
                retriever=retriever,
                text_chunks=combined_texts,
                n_results=fetch_n_results,
                include_similarities=True,
            )
            all_query_results = list(combined_results[: len(text_chunks)])
            for idx, scope in scopes.items():
                all_query_results[idx] = _merge_query_results(
                    all_query_results[idx],
                    combined_results[text_to_idx[scope]],
                    fetch_n_results,
                )

    chunk_results = process_chunk_matches(
        text_chunks=text_chunks,
        all_query_results=all_query_results,
        num_results_per_chunk=num_results_per_chunk,
        chunk_retrieval_threshold=chunk_retrieval_threshold,
        top_term_per_chunk=top_term_per_chunk,
        assertion_statuses=assertion_statuses,
        chunk_negated_scope_texts=chunk_negated_scope_texts,
    )
    if skip_aggregation:
        return OrchestrationResult(
            aggregated_results=[],
            chunk_results=chunk_results,
            raw_query_results=list(all_query_results),
        )
    all_hpo_ids = {
        match["id"]
        for chunk_result in chunk_results
        for match in chunk_result.get("matches", [])
    }
    hpo_synonyms_cache, hpo_definitions_cache = load_term_details(
        all_hpo_ids=all_hpo_ids,
        include_details=include_details,
    )
    evidence_map = build_evidence_map(
        chunk_results=chunk_results,
        hpo_synonyms_cache=hpo_synonyms_cache,
    )
    aggregated_results_list = aggregate_and_rank(
        evidence_map=evidence_map,
        min_confidence_for_aggregated=min_confidence_for_aggregated,
        hpo_synonyms_cache=hpo_synonyms_cache,
        hpo_definitions_cache=hpo_definitions_cache,
        include_details=include_details,
    )

    logger.info(
        f"Found {len(aggregated_results_list)} unique HPO terms "
        f"above threshold {min_confidence_for_aggregated}"
    )

    return OrchestrationResult(
        aggregated_results=aggregated_results_list,
        chunk_results=chunk_results,
        raw_query_results=list(all_query_results),
    )
