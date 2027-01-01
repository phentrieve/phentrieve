from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from phentrieve.llm.types import Phase1FailureClass, Phase1Mode


class LLMRequestCancelledError(RuntimeError):
    """Raised when an in-flight LLM extraction request is cancelled by the caller."""


class LLMStructuredRefusalError(RuntimeError):
    """Raised when the provider declined to answer a structured request."""


class LLMPipelinePhaseError(RuntimeError):
    def __init__(
        self,
        phase: str,
        message: str,
        *,
        usage: dict[str, int] | None = None,
        request_count: int = 0,
        elapsed_seconds: float | None = None,
        groups_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.usage = dict(usage or {})
        self.request_count = int(request_count or 0)
        self.elapsed_seconds = elapsed_seconds
        self.groups_trace = list(groups_trace or [])
        self.phase1_trace: dict[str, Any] = {}
        self.phase_counts: dict[str, int] = {}
        self.phase_request_counts: dict[str, int] = {}
        self.initial_mode: Phase1Mode | None = None
        self.final_mode: Phase1Mode | None = None
        self.fallback_triggered = False
        self.failure_class: Phase1FailureClass = None
        # True when the provider reported that the response hit its output budget.
        self.output_truncated = False
        # True when a truncated phase-1 group was already retried once at the
        # fixed truncation-retry ceiling.
        self.truncation_retried = False


def is_invalid_json_error(exc: BaseException) -> bool:
    """Whether a response failed to parse as JSON (rather than as the schema)."""
    if isinstance(exc, ValidationError):
        return any(
            error["type"].startswith("json_")
            for error in exc.errors(include_url=False, include_input=False)
        )
    return isinstance(exc, json.JSONDecodeError)


_FAILURE_CLASS_BY_STATUS: dict[int, Phase1FailureClass] = {
    400: "provider_config_error",
    401: "provider_auth_error",
    403: "provider_auth_error",
    404: "provider_config_error",
    408: "provider_timeout",
    504: "provider_timeout",
}


# Some OpenAI-compatible backends answer a generation that broke the JSON mode
# with a 400: the request was fine, so asking again or for less can work.
_MALFORMED_GENERATION_MARKERS = (
    "json_validate_failed",
    "failed to generate json",
    "failed to validate json",
)


def _is_malformed_generation_error(exc: BaseException) -> bool:
    message = f"{getattr(exc, 'code', None)} {exc}".lower()
    return any(marker in message for marker in _MALFORMED_GENERATION_MARKERS)


# A 429 with one of these needs a new billing plan; any other is a rate limit,
# also when its text speaks of a "quota" as Gemini's does.
_BILLING_MARKERS = ("insufficient_quota", "billing_not_active")


def _is_rate_limit_error(exc: BaseException) -> bool:
    message = f"{getattr(exc, 'code', None)} {exc}".lower()
    return not any(marker in message for marker in _BILLING_MARKERS)


def _typed_failure_class(exc: Exception) -> Phase1FailureClass:
    """Failure class from exception types and HTTP status along the cause chain."""
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, LLMStructuredRefusalError):
            return "structured_refusal"
        if is_invalid_json_error(current):
            return "structured_json_invalid"
        if isinstance(current, ValidationError):
            return "structured_schema_validation_failed"
        for status in (
            getattr(current, "status_code", None),
            getattr(current, "code", None),
            getattr(getattr(current, "response", None), "status_code", None),
        ):
            if status == 400 and _is_malformed_generation_error(current):
                return "structured_json_invalid"
            if status == 429 and _is_rate_limit_error(current):
                return "provider_execution_error"
            if isinstance(status, int) and status in _FAILURE_CLASS_BY_STATUS:
                return _FAILURE_CLASS_BY_STATUS[status]
        current = current.__cause__
    return None


def phase1_failure_message(exc: Exception) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    while current is not None:
        parts.append(type(current).__name__.lower())
        message = str(current).strip().lower()
        if message:
            parts.append(message)
        current = current.__cause__
    return " ".join(parts)


def classify_phase1_failure(exc: Exception) -> Phase1FailureClass:
    if isinstance(exc, LLMPipelinePhaseError) and exc.failure_class is not None:
        return exc.failure_class
    # Types first: the text of a validation error quotes the response, i.e.
    # clinical words such as "food refusal".
    typed_class = _typed_failure_class(exc)
    if typed_class is not None:
        return typed_class
    message = phase1_failure_message(exc)
    if "refusal" in message:
        return "structured_refusal"
    if "timeout" in message or "deadline_exceeded" in message or "timed out" in message:
        return "provider_timeout"
    if (
        "json" in message
        or "unterminated" in message
        or "no structured response payload" in message
    ):
        return "structured_json_invalid"
    if (
        "validationerror" in message
        or "schema" in message
        or "field required" in message
        or "input should" in message
        or "literal" in message
        or "pydantic" in message
    ):
        return "structured_schema_validation_failed"
    if (
        "unauthorized" in message
        or "forbidden" in message
        or "authentication" in message
        or "api key" in message
        or "permission" in message
        or "billing" in message
        or "quota" in message
        or "401" in message
        or "403" in message
    ):
        return "provider_auth_error"
    if (
        "connection" in message
        or "network" in message
        or "transport" in message
        or "dns" in message
        or "ssl" in message
        or "remoteprotocol" in message
        or "readerror" in message
        or "connecterror" in message
    ):
        return "provider_transport_error"
    if (
        "unsupported" in message
        or "misconfig" in message
        or "configuration" in message
        or "invalid base_url" in message
        or "model not found" in message
        or "unknown provider" in message
    ):
        return "provider_config_error"
    return "provider_execution_error"


def group_source_chunk_ids(group_trace: dict[str, Any]) -> list[int]:
    chunk_ids = group_trace.get("source_chunk_ids")
    if not isinstance(chunk_ids, list):
        chunk_ids = group_trace.get("chunk_ids", [])
    return [int(chunk_id) for chunk_id in chunk_ids]
