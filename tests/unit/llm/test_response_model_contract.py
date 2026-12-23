"""A provider response of the wrong shape must fail, not read as "nothing found"."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_retry import LLMPipelinePhaseError
from phentrieve.llm.providers.base import build_response_json_schema
from phentrieve.llm.types import (
    LLMBatchMappingSelections,
    LLMExtractedPhenotypes,
    LLMExtractedPhenotypesWithModifiers,
    LLMGroundedExtractedPhenotypes,
    LLMGroundedExtractedPhenotypesWithModifiers,
    LLMPipelineConfig,
)

pytestmark = pytest.mark.unit

_RESPONSE_MODELS = [
    (LLMExtractedPhenotypes, "phenotypes"),
    (LLMExtractedPhenotypesWithModifiers, "phenotypes"),
    (LLMGroundedExtractedPhenotypes, "phenotypes"),
    (LLMGroundedExtractedPhenotypesWithModifiers, "phenotypes"),
    (LLMBatchMappingSelections, "mappings"),
]


@pytest.mark.parametrize(("model", "key"), _RESPONSE_MODELS)
def test_top_level_list_is_required(model, key) -> None:
    for payload in ("{}", '{"findings": [{"phrase": "ataxia"}]}'):
        with pytest.raises(ValidationError):
            model.model_validate_json(payload)
    assert build_response_json_schema(model)["required"] == [key]


@pytest.mark.parametrize(("model", "key"), _RESPONSE_MODELS)
def test_empty_list_stays_a_valid_answer(model, key) -> None:
    assert getattr(model.model_validate({key: []}), key) == []


class _RawProvider:
    last_usage: dict[str, int] = {}
    last_request_count = 1
    last_finish_reason = None

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def run_structured_prompt(self, *, response_model, **_kwargs):
        return response_model.model_validate_json(self.raw)

    def count_tokens(self, **_kwargs):
        raise NotImplementedError


def _run(raw: str):
    return TwoPhaseLLMPipeline(_RawProvider(raw)).run(
        text="ataxia",
        grounded_chunks=[{"chunk_id": 1, "text": "ataxia"}],
        config=LLMPipelineConfig(model="m"),
    )


def test_wrong_shape_fails_the_document_as_a_schema_failure() -> None:
    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run('{"findings": [{"phrase": "ataxia"}]}')

    assert raised.value.failure_class == "structured_schema_validation_failed"


def test_document_without_phenotypes_still_succeeds() -> None:
    assert _run('{"phenotypes": []}').terms == []
