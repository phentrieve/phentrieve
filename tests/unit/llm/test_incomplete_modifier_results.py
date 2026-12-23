"""A result that lost modifiers says so instead of looking complete."""

from __future__ import annotations

import pytest

from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_trace import incomplete_extraction_signal
from phentrieve.llm.types import LLMPipelineConfig

pytestmark = pytest.mark.unit

_TEXT = "severe ataxia"


class _Provider:
    last_request_count = 1
    last_finish_reason = None

    def __init__(self, *, fail_modifiers: bool) -> None:
        self.fail_modifiers = fail_modifiers
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 1}

    def run_structured_prompt(self, *, user_prompt, response_model, **_kwargs):
        if "finding_term" not in user_prompt:
            return response_model.model_validate(
                {
                    "phenotypes": [
                        {
                            "phrase": "ataxia",
                            "evidence_text": _TEXT,
                            "chunk_ids": [1],
                            "category": "Abnormal",
                            "modifiers": ["severe"],
                        }
                    ]
                }
            )
        if self.fail_modifiers:
            raise RuntimeError("503 unavailable")
        return response_model.model_validate(
            {"phrase": "severe", "hpo_id": "HP:0012828"}
        )


class _Retriever:
    def __init__(self, *, fail_modifiers: bool) -> None:
        self.fail_modifiers = fail_modifiers

    def query_batch_hpo_terms(self, *, phrases, language, n_results):
        if phrases == ["severe"]:
            if self.fail_modifiers:
                raise RuntimeError("index unavailable")
            candidate = {"hpo_id": "HP:0012828", "term_name": "Severe degree"}
        else:
            candidate = {"hpo_id": "HP:0001251", "term_name": "Ataxia"}
        return [{"candidates": [{**candidate, "score": 0.9}]}]


def _run(*, fail_retrieval: bool = False, fail_mapping: bool = False):
    return TwoPhaseLLMPipeline(
        _Provider(fail_modifiers=fail_mapping),
        tool_executor=_Retriever(fail_modifiers=fail_retrieval),
    ).run(
        text=_TEXT,
        grounded_chunks=[
            {"chunk_id": 1, "text": _TEXT, "start_char": 0, "end_char": len(_TEXT)}
        ],
        config=LLMPipelineConfig(model="m", extract_modifiers=True),
    )


@pytest.mark.parametrize(
    ("failure", "count_key", "reason"),
    [
        ("fail_retrieval", "modifier_retrieval_failed", "Modifier retrieval failed"),
        ("fail_mapping", "modifier_failed_batches", "1 modifier batch(es)"),
    ],
)
def test_lost_modifiers_mark_the_result_incomplete(failure, count_key, reason) -> None:
    result = _run(**{failure: True})

    assert [term.term_id for term in result.terms] == ["HP:0001251"]
    assert result.terms[0].modifiers == []
    assert result.meta.phase_counts[count_key] == 1
    signal = incomplete_extraction_signal(result.meta.phase_counts)
    assert signal["incomplete"] is True
    assert reason in signal["incomplete_reason"]


def test_modifier_retrieval_failure_is_traced() -> None:
    result = _run(fail_retrieval=True)

    assert result.meta.trace["modifiers"] == {"retrieval_error": "RuntimeError"}


def test_failed_modifier_batch_keeps_its_token_usage() -> None:
    failed, succeeded = _run(fail_mapping=True), _run()

    assert failed.meta.token_usage == succeeded.meta.token_usage
    assert failed.meta.token_input == succeeded.meta.token_input
    assert failed.meta.request_count == succeeded.meta.request_count


def test_resolved_modifiers_leave_the_result_complete() -> None:
    result = _run()

    assert [modifier.term_id for modifier in result.terms[0].modifiers] == [
        "HP:0012828"
    ]
    assert "modifier_retrieval_failed" not in result.meta.phase_counts
    assert "modifier_failed_batches" not in result.meta.phase_counts
    assert incomplete_extraction_signal(result.meta.phase_counts) == {}


def test_all_reasons_are_reported_together() -> None:
    signal = incomplete_extraction_signal(
        {
            "phase1_unrecovered_groups": 2,
            "negated_qualifier_failures": 1,
            "modifier_failed_batches": 3,
        }
    )

    assert "2 chunk group(s)" in signal["incomplete_reason"]
    assert "negated qualifiers" in signal["incomplete_reason"]
    assert "3 modifier batch(es)" in signal["incomplete_reason"]
