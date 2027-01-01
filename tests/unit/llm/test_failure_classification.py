"""Failure classes and request accounting do not depend on clinical wording."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from phentrieve.llm.pipeline import LLMPipelinePhaseError
from phentrieve.llm.pipeline_phase2 import run_mapping_batch
from phentrieve.llm.pipeline_retry import (
    LLMStructuredRefusalError,
    classify_phase1_failure,
)
from phentrieve.llm.prompts.loader import get_batch_mapping_prompt
from phentrieve.llm.providers.anthropic import AnthropicStructuredOutputProvider
from phentrieve.llm.providers.base import LLMProvider
from phentrieve.llm.providers.gemini import GeminiStructuredOutputProvider
from phentrieve.llm.providers.openai import OpenAIStructuredOutputProvider
from phentrieve.llm.types import LLMExtractedPhenotypes

pytestmark = pytest.mark.unit

_CLINICAL_WORDS = (
    "food refusal; timeout seizures; billing dispute; unsupported gait; "
    "extra data; 401; blocked; safety"
)


def _validation_error(raw: str) -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        LLMExtractedPhenotypes.model_validate_json(raw)
    return raised.value


def _phase_error(cause: Exception) -> LLMPipelinePhaseError:
    error = LLMPipelinePhaseError("phase1", "Phase 1 structured extraction failed")
    error.__cause__ = cause
    return error


_TRUNCATED = '{"phenotypes": [{"phrase": "' + _CLINICAL_WORDS + " food refusal"
_WRONG_SCHEMA = json.dumps({"phenotypes": [{"phrase": _CLINICAL_WORDS}]})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (_TRUNCATED, "structured_json_invalid"),
        (_WRONG_SCHEMA, "structured_schema_validation_failed"),
    ],
)
def test_clinical_words_in_the_response_do_not_change_the_class(raw, expected) -> None:
    assert classify_phase1_failure(_phase_error(_validation_error(raw))) == expected


@pytest.mark.parametrize(
    "provider_class",
    [
        AnthropicStructuredOutputProvider,
        GeminiStructuredOutputProvider,
        OpenAIStructuredOutputProvider,
    ],
)
def test_only_malformed_json_is_resent(provider_class) -> None:
    is_retryable = provider_class._is_retryable_structured_error

    assert is_retryable(_validation_error(_TRUNCATED))
    assert not is_retryable(_validation_error(_WRONG_SCHEMA))
    assert not is_retryable(LLMStructuredRefusalError("invalid json"))


def _refusals() -> list:
    refusing = [
        (
            AnthropicStructuredOutputProvider(model_name="m", api_key="k"),
            "_parse_anthropic_structured_response",
            SimpleNamespace(stop_reason="refusal", content=[]),
        ),
        (
            GeminiStructuredOutputProvider(model_name="m", api_key="k"),
            "_validate_structured_response",
            SimpleNamespace(finish_reason="SAFETY"),
        ),
        (
            OpenAIStructuredOutputProvider(model_name="gpt-5.4", api_key="k"),
            "_parse_openai_structured_response",
            SimpleNamespace(output=[SimpleNamespace(type="refusal", refusal="json")]),
        ),
    ]
    return [pytest.param(*item, id=item[0].provider_name) for item in refusing]


@pytest.mark.parametrize(("provider", "parse", "response"), _refusals())
def test_provider_refusals_are_typed(provider, parse, response) -> None:
    with pytest.raises(LLMStructuredRefusalError) as raised:
        getattr(provider, parse)(
            response=response, response_model=LLMExtractedPhenotypes
        )

    assert classify_phase1_failure(_phase_error(raised.value)) == "structured_refusal"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        # A rejected request schema is not a malformed answer: smaller groups
        # would be rejected too.
        (400, "provider_config_error"),
        (403, "provider_auth_error"),
        (504, "provider_timeout"),
    ],
)
def test_http_status_decides_before_the_message(status, expected) -> None:
    error = RuntimeError("output_config.format.schema: invalid JSON schema")
    error.status_code = status

    assert classify_phase1_failure(_phase_error(error)) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("insufficient_quota", "provider_auth_error"),
        ("rate_limit_exceeded", "provider_execution_error"),
    ],
)
def test_only_a_429_without_billing_cause_is_a_rate_limit(code, expected) -> None:
    error = RuntimeError("You exceeded your current quota")
    error.status_code = 429
    error.code = code

    assert classify_phase1_failure(_phase_error(error)) == expected


@pytest.mark.parametrize(
    ("message", "code", "expected"),
    [
        (
            "Failed to generate JSON. Please adjust your prompt.",
            None,
            "structured_json_invalid",
        ),
        ("Error code: 400", "json_validate_failed", "structured_json_invalid"),
        (
            "Error code: 400 - {'error': {'code': 'json_validate_failed'}}",
            None,
            "structured_json_invalid",
        ),
        (
            "Invalid schema for response_format",
            "invalid_json_schema",
            "provider_config_error",
        ),
        ("model does not support json mode", None, "provider_config_error"),
    ],
)
def test_bad_request_for_a_malformed_generation(message, code, expected) -> None:
    error = RuntimeError(message)
    error.status_code = 400
    error.code = code

    assert classify_phase1_failure(_phase_error(error)) == expected


class _Provider(LLMProvider):
    provider_name = "fake"
    model_name = "fake"

    def __init__(self, outcomes: list) -> None:
        super().__init__()
        self.outcomes = outcomes
        self.transient_retries = 2
        self.structured_retries = 0

    def complete(self, messages):
        raise NotImplementedError

    def _call(self):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _extract_usage(self, response):
        return {"prompt_tokens": response["prompt_tokens"]}

    def _extract_finish_reason(self, response):
        return response["finish_reason"]

    def run_structured_prompt(
        self, *, system_prompt, user_prompt, response_model, max_output_tokens=None
    ):
        return self._run_structured_with_recovery(
            invoke=lambda _tokens: self._run_with_transient_retry(
                call=self._call,
                is_retryable=lambda _exc: True,
                provider_label="Fake",
                sleep_fn=lambda _delay: None,
            ),
            parse=lambda response: response_model.model_validate_json(response["raw"]),
            initial_output_tokens=100,
            max_output_tokens=100,
            structured_retries=self.structured_retries,
            structured_retry_token_multiplier=1,
        )


def test_failed_attempts_count_as_requests() -> None:
    provider = _Provider([TimeoutError("timed out") for _ in range(3)])

    with pytest.raises(TimeoutError):
        provider.run_structured_prompt(
            system_prompt="", user_prompt="", response_model=LLMExtractedPhenotypes
        )

    assert provider.last_request_count == 3


@pytest.mark.parametrize(
    ("cause", "billable"),
    [(httpx.ConnectTimeout("x"), False), (httpx.ReadTimeout("x"), True)],
)
def test_a_wrapped_connect_timeout_is_not_billable(cause, billable) -> None:
    class APITimeoutError(Exception):
        """How the OpenAI and Anthropic SDKs wrap every timeout."""

    error = APITimeoutError("Request timed out.")
    error.__cause__ = cause
    provider = _Provider([error])
    provider.transient_retries = 0

    with pytest.raises(APITimeoutError):
        provider.run_structured_prompt(
            system_prompt="", user_prompt="", response_model=LLMExtractedPhenotypes
        )

    assert provider.last_call_billable is billable


def test_failed_truncation_retry_keeps_the_usage_of_both_calls() -> None:
    truncated = {"raw": "{", "finish_reason": "max_tokens"}
    provider = _Provider(
        [{**truncated, "prompt_tokens": 100}, {**truncated, "prompt_tokens": 7}]
    )

    with pytest.raises(ValidationError):
        run_mapping_batch(
            provider=provider,
            batch=[
                {"phrase": phrase, "category": "Abnormal", "candidates": []}
                for phrase in ("ataxia", "seizures")
            ],
            mapping_prompt=get_batch_mapping_prompt("en"),
        )

    assert provider.last_usage["prompt_tokens"] == 107
    assert provider.last_request_count == 2
