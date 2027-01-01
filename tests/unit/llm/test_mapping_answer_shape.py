"""A mapping answer of the wrong shape loses its batch, not the document."""

from __future__ import annotations

import json
from typing import Any

import pytest

from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_retry import LLMPipelinePhaseError
from phentrieve.llm.pipeline_trace import incomplete_extraction_signal
from phentrieve.llm.types import LLMPipelineConfig

pytestmark = pytest.mark.unit

_TERMS = {
    "ataxia": ("HP:0001251", "Ataxia"),
    "unsteady": ("HP:0002317", "Unsteady gait"),
    "fits": ("HP:0001250", "Seizure"),
}
_TEXT = "ataxia. unsteady. fits."
_WRONG_SHAPE = '{"findings": [{"item_id": "item_1", "hpo_id": "HP:0001251"}]}'


class _Provider:
    """Extracts every phrase; ``mapping_answers`` maps the batches in order."""

    last_finish_reason = None

    def __init__(
        self, mapping_answers: list[str], findings: list[dict[str, Any]]
    ) -> None:
        self.mapping_answers = mapping_answers
        self.findings = findings
        self.last_usage: dict[str, int] = {}
        self.last_request_count = 0
        self.requests = 0

    def run_structured_prompt(self, *, response_model, **_kwargs):
        self.requests += 1
        self.last_usage = {"prompt_tokens": 10, "total_tokens": 10}
        self.last_request_count = 1
        if "Mapping" not in response_model.__name__:
            return response_model.model_validate({"phenotypes": self.findings})
        return response_model.model_validate_json(self.mapping_answers.pop(0))


class _Retriever:
    def query_batch_hpo_terms(self, *, phrases, language, n_results):
        return [
            {
                "candidates": [
                    {
                        "hpo_id": _TERMS[phrase][0],
                        "term_name": _TERMS[phrase][1],
                        "score": 0.5,
                    }
                ]
            }
            for phrase in phrases
        ]


def _run(monkeypatch, mapping_answers, *, batch_size=2, **axes):
    monkeypatch.setenv("PHENTRIEVE_LLM_MAX_WORKERS", "1")
    findings = [
        {
            "phrase": phrase,
            "evidence_text": phrase,
            "chunk_ids": [1],
            "category": "Abnormal",
            **axes,
        }
        for phrase in _TERMS
    ]
    provider = _Provider(mapping_answers, findings)
    pipeline = TwoPhaseLLMPipeline(
        provider, tool_executor=_Retriever(), mapping_batch_size=batch_size
    )
    result = pipeline.run(
        text=_TEXT,
        grounded_chunks=[
            {"chunk_id": 1, "text": _TEXT, "start_char": 0, "end_char": len(_TEXT)}
        ],
        config=LLMPipelineConfig(model="m"),
    )
    return result, provider


def _answer(*phrases: str) -> str:
    return json.dumps(
        {
            "mappings": [
                {"item_id": f"item_{index}", "hpo_id": _TERMS[phrase][0]}
                for index, phrase in enumerate(phrases, start=1)
            ]
        }
    )


def test_the_other_batches_and_local_matches_are_kept(monkeypatch) -> None:
    result, provider = _run(monkeypatch, [_WRONG_SHAPE, _answer("fits")])

    # "ataxia" matches its term by name; "unsteady" needed the model.
    assert {term.term_id for term in result.terms} == {"HP:0001251", "HP:0001250"}
    assert result.meta.phase_counts["mapping_failed_batches"] == 1
    signal = incomplete_extraction_signal(result.meta.phase_counts)
    assert signal["incomplete"] is True
    assert "1 phrase batch(es)" in signal["incomplete_reason"]
    assert result.meta.request_count == provider.requests == 3
    assert result.meta.token_usage["total_tokens"] == 30


def test_a_single_mapping_of_the_wrong_shape_is_unanswered(monkeypatch) -> None:
    result, _provider = _run(
        monkeypatch, ['{"id": 1}', '{"id": 1}', '{"id": 1}'], batch_size=1
    )

    assert [term.term_id for term in result.terms] == ["HP:0001251"]
    assert result.meta.phase_counts["mapping_failed_batches"] == 3


@pytest.mark.parametrize(
    ("experiencer", "prefix"), [("family_history", "family"), ("other", "other_person")]
)
def test_other_persons_batches_are_reported_too(
    monkeypatch, experiencer, prefix
) -> None:
    result, _provider = _run(
        monkeypatch, [_WRONG_SHAPE, _answer("fits")], experiencer=experiencer
    )

    assert result.terms == []
    assert result.meta.phase_counts[f"{prefix}_mapping_failed_batches"] == 1
    assert incomplete_extraction_signal(result.meta.phase_counts)["incomplete"]


def test_an_empty_answer_is_no_failure(monkeypatch) -> None:
    result, _provider = _run(monkeypatch, ['{"mappings": []}', _answer("fits")])

    assert "mapping_failed_batches" not in result.meta.phase_counts
    assert incomplete_extraction_signal(result.meta.phase_counts) == {}


def test_an_unreadable_answer_still_fails_the_document(monkeypatch) -> None:
    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(monkeypatch, [_answer("ataxia", "unsteady"), '{"mappings": [{"item'])

    assert raised.value.phase == "phase2b"
    assert raised.value.request_count == 3
