"""Unit tests for overlapping ConText cues, caller scope parity (#126), and #468 over-fetch."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

import phentrieve.llm.ontology_guard as ontology_guard
from phentrieve.benchmark.extraction_benchmark import ExtractionConfig, HPOExtractor
from phentrieve.cli.text_interactive import interactive_text_mode
from phentrieve.config import PHENOTYPE_ROOT
from phentrieve.retrieval import adaptive_rechunker, query_orchestrator
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    KeywordAssertionDetector,
)
from phentrieve.text_processing.hpo_extraction_orchestrator import (
    orchestrate_hpo_extraction,
)

pytestmark = pytest.mark.unit


class TestOverlappingConTextCues:
    def test_english_were_ruled_out_does_not_duplicate_ruled_out(self) -> None:
        detector = KeywordAssertionDetector(language="en")
        status, details = detector.detect("Seizures were ruled out")

        assert status == AssertionStatus.NEGATED
        assert details["negated_scope_texts"] == ["seizures"]
        assert len(details["keyword_negated_scopes"]) == 1

    def test_french_na_pas_de_fievre_does_not_duplicate_pas_de(self) -> None:
        detector = KeywordAssertionDetector(language="fr")
        status, details = detector.detect("Le patient n'a pas de fièvre")

        assert status == AssertionStatus.NEGATED
        assert len(details["negated_scope_texts"]) == 1
        assert "fièvre" in details["negated_scope_texts"][0]
        assert "fièvre de fièvre" not in " ".join(details["negated_scope_texts"])

    def test_french_ne_presente_pas_de_fievre_deduplicates_overlap(self) -> None:
        detector = KeywordAssertionDetector(language="fr")
        status, details = detector.detect("Ne présente pas de fièvre")

        assert status == AssertionStatus.NEGATED
        assert len(details["negated_scope_texts"]) == 1
        assert "fièvre" in details["negated_scope_texts"][0]

    def test_multi_clause_non_overlapping_negations_are_both_preserved(self) -> None:
        detector = KeywordAssertionDetector(language="en")
        status, details = detector.detect("No fever; seizures were ruled out.")

        assert status == AssertionStatus.NEGATED
        assert len(details["negated_scope_texts"]) == 2
        joined = " | ".join(details["negated_scope_texts"])
        assert "fever" in joined
        assert "seizures" in joined

    def test_pseudo_negation_still_blocks_overlapping_negation(self) -> None:
        detector = KeywordAssertionDetector(language="en")
        status, details = detector.detect("Seizures cannot be ruled out.")

        assert status == AssertionStatus.AFFIRMED
        assert details["negated_scope_texts"] == []


class TestNegatedScopeCallerParity:
    def test_adaptive_rechunker_forwards_chunk_negated_scope_texts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_orchestrate(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return MagicMock()

        monkeypatch.setattr(
            "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
            fake_orchestrate,
        )

        chunks = [
            {
                "text": "Seizures were ruled out.",
                "status": "negated",
                "assertion_details": {"negated_scope_texts": ["seizures"]},
            },
            {"text": "Patient has ataxia.", "status": "affirmed"},
        ]
        adaptive_rechunker._aggregate(
            chunks=chunks,
            raw=[{}, {}],
            retriever=MagicMock(),
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.3,
            language="en",
            min_confidence_for_aggregated=0.3,
            include_details=False,
            assertion_statuses=["negated", "affirmed"],
        )

        assert captured["chunk_negated_scope_texts"] == [["seizures"], []]

    def test_text_interactive_forwards_chunk_negated_scope_texts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}
        prompt_inputs = iter(["Seizures were ruled out.", "q"])

        class FakePipeline:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def process(
                self, raw_text: str, include_positions: bool = False
            ) -> list[dict[str, Any]]:
                del include_positions
                return [
                    {
                        "text": raw_text,
                        "status": AssertionStatus.NEGATED,
                        "assertion_details": {"negated_scope_texts": ["seizures"]},
                    }
                ]

        def fake_orchestrate(**kwargs: Any) -> MagicMock:
            captured.update(kwargs)
            return MagicMock(
                aggregated_results=[],
                chunk_results=[],
                raw_query_results=[],
            )

        monkeypatch.setattr(
            "phentrieve.cli.text_interactive.resolve_chunking_pipeline_config",
            lambda **_kwargs: [],
        )
        monkeypatch.setattr(
            "phentrieve.cli.text_interactive.TextProcessingPipeline", FakePipeline
        )
        monkeypatch.setattr(
            "phentrieve.cli.text_interactive.DenseRetriever.from_model_name",
            lambda **_kwargs: object(),
        )
        monkeypatch.setattr(
            "phentrieve.embeddings.load_embedding_model", lambda **_kwargs: object()
        )
        monkeypatch.setattr(
            "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
            fake_orchestrate,
        )
        monkeypatch.setattr(
            "phentrieve.cli.text_interactive._display_interactive_text_results",
            lambda **_kwargs: None,
        )
        monkeypatch.setattr(
            "rich.prompt.Prompt.ask", lambda *_args, **_kwargs: next(prompt_inputs)
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)

        interactive_text_mode(assertion_preference="keyword")

        assert captured["chunk_negated_scope_texts"] == [["seizures"]]

    def test_extraction_benchmark_forwards_chunk_negated_scope_texts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class FakePipeline:
            def process(self, text: str) -> list[dict[str, Any]]:
                return [
                    {
                        "text": text,
                        "status": AssertionStatus.NEGATED,
                        "assertion_details": {"negated_scope_texts": ["seizures"]},
                    }
                ]

        fake_result = MagicMock(
            aggregated_results=[],
            chunk_results=[],
            raw_query_results=[],
        )

        def fake_orchestrate(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return fake_result

        monkeypatch.setattr(
            "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
            fake_orchestrate,
        )

        extractor = HPOExtractor(ExtractionConfig())
        extractor._pipeline = FakePipeline()  # type: ignore[assignment]
        extractor._retriever = MagicMock()
        extractor.extract_with_details("Seizures were ruled out.")

        assert captured["chunk_negated_scope_texts"] == [["seizures"]]


class TestMultiVectorModifierOverfetch:
    def test_rank_one_modifier_is_replaced_by_overfetched_phenotype(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modifier_id = "HP:0033349"
        phenotype_id = "HP:0001250"
        monkeypatch.setattr(
            ontology_guard,
            "_ancestors_map",
            lambda: {
                modifier_id: frozenset({"HP:0000001", "HP:0012823"}),
                phenotype_id: frozenset({"HP:0000001", PHENOTYPE_ROOT}),
            },
        )

        seen_n_results: list[int] = []
        retriever = MagicMock()
        retriever.detect_index_type.return_value = "multi_vector"

        def fake_mv_batch(*, texts: list[str], n_results: int) -> list[dict[str, Any]]:
            seen_n_results.append(n_results)
            rows = [
                (modifier_id, "Clinical modifier", 0.95),
                (phenotype_id, "Seizure", 0.88),
            ][:n_results]
            return [
                {
                    "ids": [[h for h, _, _ in rows]],
                    "metadatas": [[{"hpo_id": h, "label": lbl} for h, lbl, _ in rows]],
                    "similarities": [[s for _, _, s in rows]],
                    "distances": [[1.0 - s for _, _, s in rows]],
                    "documents": [[lbl for _, lbl, _ in rows]],
                }
            ]

        retriever.query_batch_multi_vector.side_effect = fake_mv_batch

        result = orchestrate_hpo_extraction(
            text_chunks=["Severe seizures"],
            retriever=retriever,
            num_results_per_chunk=1,
            chunk_retrieval_threshold=0.3,
        )

        assert seen_n_results == [4]
        assert [m["id"] for m in result.chunk_results[0]["matches"]] == [phenotype_id]
        assert [t["id"] for t in result.aggregated_results] == [phenotype_id]


class TestCliQueryOrchestratorMultilingualAssertion:
    @pytest.mark.parametrize(
        ("query", "expected_status", "expected_embedded"),
        [
            ("Kein Erythem", "negated", "erythem"),
            ("Sin fiebre", "negated", "fiebre"),
            ("Pas de fièvre", "negated", "fièvre"),
            ("Geen koorts", "negated", "koorts"),
            ("non ambulatory", "affirmed", "non ambulatory"),
        ],
    )
    def test_orchestrate_query_auto_detects_five_languages(
        self,
        monkeypatch: pytest.MonkeyPatch,
        query: str,
        expected_status: str,
        expected_embedded: str,
    ) -> None:
        captured_queries: list[str] = []
        mock_retriever = MagicMock()
        mock_retriever.collection.count.return_value = 10

        def fake_query(text: str, n_results: int = 10) -> dict[str, Any]:
            captured_queries.append(text)
            return {
                "ids": [["HP:0001945"]],
                "metadatas": [[{"hpo_id": "HP:0001945", "label": "Fever"}]],
                "distances": [[0.1]],
            }

        mock_retriever.query.side_effect = fake_query

        monkeypatch.setattr(
            query_orchestrator, "load_embedding_model", lambda **_kwargs: object()
        )
        monkeypatch.setattr(
            query_orchestrator.DenseRetriever,
            "from_model_name",
            lambda **_kwargs: mock_retriever,
        )

        results = query_orchestrator.orchestrate_query(
            query_text=query,
            num_results=3,
            similarity_threshold=0.1,
            device_override="cpu",
            output_func=lambda _msg: None,
            detect_query_assertion=True,
            query_assertion_language=None,
            query_assertion_preference="keyword",
        )

        assert isinstance(results, list) and len(results) == 1
        assert captured_queries == [expected_embedded]
        assert results[0]["original_query_assertion_status"] == expected_status
