"""Unit tests for negated-scope batch coalescing in orchestrate_hpo_extraction."""

from __future__ import annotations

from typing import Any

import pytest

from phentrieve.retrieval.utils import query_chunk_candidates
from phentrieve.text_processing.hpo_extraction_orchestrator import (
    _NON_PHENOTYPE_OVERFETCH,
    _collect_negated_scopes,
    _merge_query_results,
    orchestrate_hpo_extraction,
)

pytestmark = pytest.mark.unit

_CATALOG: dict[str, list[tuple[str, str, float]]] = {
    "Seizures were ruled out.": [("HP:0002121", "Absence seizure", 0.70)],
    "No seizures reported.": [("HP:0002121", "Absence seizure", 0.65)],
    "Seizures": [
        ("HP:0001250", "Seizure", 0.90),
        ("HP:0002121", "Absence seizure", 0.60),
    ],
    "No ataxia noted.": [("HP:0002066", "Gait ataxia", 0.68)],
    "Ataxia": [
        ("HP:0001251", "Ataxia", 0.92),
        ("HP:0002066", "Gait ataxia", 0.62),
    ],
    "Epilepsy": [("HP:0001250", "Seizure", 0.85)],
}


class _RecordingRetriever:
    def __init__(self, catalog: dict[str, list[tuple[str, str, float]]]) -> None:
        self._catalog = catalog
        self.calls: list[list[str]] = []

    def detect_index_type(self) -> str:
        return "single_vector"

    def query_batch(
        self,
        texts: list[str],
        n_results: int = 10,
        include_similarities: bool = True,
    ) -> list[dict[str, Any]]:
        del include_similarities
        self.calls.append(list(texts))
        results: list[dict[str, Any]] = []
        for text in texts:
            rows = self._catalog.get(text, [])[:n_results]
            results.append(
                {
                    "ids": [[hpo_id for hpo_id, _, _ in rows]],
                    "documents": [[label for _, label, _ in rows]],
                    "metadatas": [
                        [{"id": hpo_id, "label": label} for hpo_id, label, _ in rows]
                    ],
                    "distances": [[1.0 - score for _, _, score in rows]],
                    "similarities": [[score for _, _, score in rows]],
                }
            )
        return results


def test_negated_scopes_coalesced_into_single_query_call() -> None:
    retriever = _RecordingRetriever(_CATALOG)

    result = orchestrate_hpo_extraction(
        text_chunks=["Seizures were ruled out.", "No ataxia noted."],
        retriever=retriever,  # type: ignore[arg-type]
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.0,
        assertion_statuses=["negated", "negated"],
        chunk_negated_scope_texts=[["Seizures"], ["Ataxia"]],
    )

    assert len(retriever.calls) == 1
    assert retriever.calls[0] == [
        "Seizures were ruled out.",
        "No ataxia noted.",
        "Seizures",
        "Ataxia",
    ]
    assert [m["id"] for m in result.chunk_results[0]["matches"]] == [
        "HP:0001250",
        "HP:0002121",
    ]
    assert [m["id"] for m in result.chunk_results[1]["matches"]] == [
        "HP:0001251",
        "HP:0002066",
    ]


def test_duplicate_negated_scopes_are_queried_once() -> None:
    retriever = _RecordingRetriever(_CATALOG)

    result = orchestrate_hpo_extraction(
        text_chunks=["Seizures were ruled out.", "No seizures reported."],
        retriever=retriever,  # type: ignore[arg-type]
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.0,
        assertion_statuses=["negated", "negated"],
        chunk_negated_scope_texts=[["Seizures"], ["Seizures"]],
    )

    assert retriever.calls == [
        ["Seizures were ruled out.", "No seizures reported.", "Seizures"]
    ]
    assert [m["id"] for m in result.chunk_results[0]["matches"]] == [
        "HP:0001250",
        "HP:0002121",
    ]
    assert [m["id"] for m in result.chunk_results[1]["matches"]] == [
        "HP:0001250",
        "HP:0002121",
    ]


def test_scope_matching_chunk_text_reuses_raw_chunk_result() -> None:
    retriever = _RecordingRetriever(_CATALOG)

    # Chunk 0 text is "Ataxia" (also negated with scope "Epilepsy"),
    # while chunk 1 has negated scope "Ataxia" matching chunk 0's text.
    # Chunk 1 must reuse chunk 0's raw result, not chunk 0's merged result.
    result = orchestrate_hpo_extraction(
        text_chunks=["Ataxia", "No ataxia noted.", "Seizures"],
        retriever=retriever,  # type: ignore[arg-type]
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.0,
        assertion_statuses=["negated", "negated", "negated"],
        chunk_negated_scope_texts=[["Epilepsy"], ["Ataxia"], ["Seizures"]],
    )

    # "Ataxia" and "Seizures" are already in text_chunks; only "Epilepsy" is added.
    assert retriever.calls == [["Ataxia", "No ataxia noted.", "Seizures", "Epilepsy"]]
    assert [m["id"] for m in result.chunk_results[0]["matches"]] == [
        "HP:0001251",
        "HP:0001250",
        "HP:0002066",
    ]
    # Chunk 1 must NOT contain Epilepsy's HP:0001250 from chunk 0's merge.
    assert [m["id"] for m in result.chunk_results[1]["matches"]] == [
        "HP:0001251",
        "HP:0002066",
    ]
    # Chunk 2 scope matches itself; still merged cleanly with no duplicate query.
    assert [m["id"] for m in result.chunk_results[2]["matches"]] == [
        "HP:0001250",
        "HP:0002121",
    ]


def test_empty_text_chunks_skips_query_call() -> None:
    retriever = _RecordingRetriever(_CATALOG)

    result = orchestrate_hpo_extraction(
        text_chunks=[],
        retriever=retriever,  # type: ignore[arg-type]
        assertion_statuses=["negated"],
        chunk_negated_scope_texts=[["Seizures"]],
    )

    assert retriever.calls == []
    assert result.aggregated_results == []
    assert result.chunk_results == []
    assert result.raw_query_results == []


def _legacy_add_negated_scope_candidates(
    retriever: Any,
    text_chunks: list[str],
    all_query_results: list[dict[str, Any]],
    assertion_statuses: list[str | None] | None,
    chunk_negated_scope_texts: list[list[str]] | None,
    n_results: int,
) -> list[dict[str, Any]]:
    """Legacy 2-call reference helper for parity testing against coalescing."""
    scopes = _collect_negated_scopes(
        text_chunks,
        assertion_statuses,
        chunk_negated_scope_texts,
    )
    if not scopes:
        return all_query_results

    scope_results = query_chunk_candidates(
        retriever=retriever,
        text_chunks=list(scopes.values()),
        n_results=n_results,
        include_similarities=True,
    )
    merged = list(all_query_results)
    for idx, scope_result in zip(scopes, scope_results, strict=True):
        merged[idx] = _merge_query_results(merged[idx], scope_result, n_results)
    return merged


def test_coalesced_output_matches_legacy_two_call_path() -> None:
    text_chunks = [
        "Seizures were ruled out.",
        "No seizures reported.",
        "Ataxia",
        "No ataxia noted.",
    ]
    assertion_statuses: list[str | None] = [
        "negated",
        "negated",
        "affirmed",
        "negated",
    ]
    chunk_negated_scope_texts = [["Seizures"], ["Seizures"], ["Ataxia"], ["Ataxia"]]
    num_results = 4
    fetch_n = num_results + _NON_PHENOTYPE_OVERFETCH

    coalesced_retriever = _RecordingRetriever(_CATALOG)
    coalesced = orchestrate_hpo_extraction(
        text_chunks=text_chunks,
        retriever=coalesced_retriever,  # type: ignore[arg-type]
        num_results_per_chunk=num_results,
        chunk_retrieval_threshold=0.0,
        assertion_statuses=assertion_statuses,
        chunk_negated_scope_texts=chunk_negated_scope_texts,
    )

    legacy_retriever = _RecordingRetriever(_CATALOG)
    primary = query_chunk_candidates(
        retriever=legacy_retriever,
        text_chunks=text_chunks,
        n_results=fetch_n,
        include_similarities=True,
    )
    merged = _legacy_add_negated_scope_candidates(
        legacy_retriever,
        text_chunks,
        primary,
        assertion_statuses,
        chunk_negated_scope_texts,
        fetch_n,
    )
    legacy = orchestrate_hpo_extraction(
        text_chunks=text_chunks,
        retriever=legacy_retriever,  # type: ignore[arg-type]
        num_results_per_chunk=num_results,
        chunk_retrieval_threshold=0.0,
        assertion_statuses=assertion_statuses,
        chunk_negated_scope_texts=chunk_negated_scope_texts,
        precomputed_query_results=merged,
    )

    assert len(coalesced_retriever.calls) == 1
    assert len(legacy_retriever.calls) == 2
    assert coalesced.raw_query_results == legacy.raw_query_results
    assert coalesced.chunk_results == legacy.chunk_results
    assert coalesced.aggregated_results == legacy.aggregated_results


def test_scope_search_stays_inside_the_chunk() -> None:
    """The next chunks of a negated list are searched on their own."""
    scopes = _collect_negated_scopes(
        ["Severe scoliosis with no kyphosis", "lordosis", "evidence"],
        ["negated", "negated", "negated"],
        [["kyphosis, lordosis"], [], ["evidence of hearing loss"]],
    )
    assert scopes == {0: "kyphosis", 2: "evidence"}


def test_scope_that_is_not_in_the_chunk_is_searched_as_a_whole() -> None:
    assert _collect_negated_scopes(["Tremor"], ["negated"], [["seizures"]]) == {
        0: "seizures"
    }
