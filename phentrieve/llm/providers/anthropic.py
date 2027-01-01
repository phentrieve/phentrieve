from __future__ import annotations

import importlib
import logging
import os
import re
import threading
import time
from typing import Any

import httpx2
from pydantic import BaseModel

from phentrieve.llm.config import (
    DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS,
    DEFAULT_PROVIDER_MAX_TOKENS,
    DEFAULT_PROVIDER_RETRYABLE_STATUS_CODES,
    DEFAULT_PROVIDER_TEMPERATURE,
    DEFAULT_PROVIDER_TIMEOUT_SECONDS,
    DEFAULT_PROVIDER_TRANSIENT_RETRIES,
)
from phentrieve.llm.pipeline_retry import LLMStructuredRefusalError
from phentrieve.llm.providers.base import (
    LLMProvider,
    _render_messages,
    build_response_json_schema,
    canonicalize_llm_base_url,
)
from phentrieve.llm.types import LLMResponse

logger = logging.getLogger(__name__)


# The model families that accept ``temperature``. Opus 4.7 and later, and every
# model of the 5 generation, answer it with a 400, so unknown (newer) models are
# called without it.
_SAMPLING_PARAMETER_MODELS = re.compile(
    r"^claude-(?:instant|2|3-"
    r"|(?:opus|sonnet|haiku)-4(?:-[0-6])?(?:[-@](?:\d{8}|latest))?$)"
)

# The newer models think unless told otherwise, and ``max_tokens`` caps thinking
# and answer together, so a budget sized for the answer alone can end before it.
# It is a cap, not a cost: unused tokens are not billed.
_MIN_OUTPUT_TOKENS_WITH_THINKING = 16384


def _without_max_items(schema: Any) -> Any:
    """Drop ``maxItems``: Anthropic structured outputs do not support it."""
    if isinstance(schema, dict):
        return {
            key: _without_max_items(value)
            for key, value in schema.items()
            if key != "maxItems"
        }
    if isinstance(schema, list):
        return [_without_max_items(item) for item in schema]
    return schema


def _load_anthropic_module() -> Any:
    try:
        return importlib.import_module("anthropic")
    except ImportError as exc:
        raise RuntimeError(
            "Anthropic support requires the optional llm dependencies. "
            "Install them with `uv sync --extra llm`."
        ) from exc


class AnthropicStructuredOutputProvider(LLMProvider):
    provider_name = "anthropic"
    token_count_source = "exact"  # noqa: S105
    _DEFAULT_MODEL_MAX_OUTPUT_TOKENS = 64000
    _OPUS_MODEL_MAX_OUTPUT_TOKENS = 128000

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str | None = None,
        base_url: str | None = None,
        seed: int | None = None,
        temperature: float = DEFAULT_PROVIDER_TEMPERATURE,
        max_tokens: int = DEFAULT_PROVIDER_MAX_TOKENS,
        timeout_seconds: int = DEFAULT_PROVIDER_TIMEOUT_SECONDS,
        transient_retries: int = DEFAULT_PROVIDER_TRANSIENT_RETRIES,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.base_url = canonicalize_llm_base_url(base_url)
        self.seed = seed
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.transient_retries = transient_retries
        self._api_key = (
            api_key
            or os.getenv("PHENTRIEVE_ANTHROPIC_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
            or os.getenv("CLAUDE_API_KEY")
        )
        if not self._api_key:
            raise RuntimeError(
                "Anthropic API key not configured. Set PHENTRIEVE_ANTHROPIC_API_KEY, "
                "ANTHROPIC_API_KEY, or CLAUDE_API_KEY."
            )
        self._client_lock = threading.Lock()
        self._client: Any | None = None

    def _get_client(self, *, anthropic_module: Any) -> Any:
        with self._client_lock:
            if self._client is None:
                self._client = self._create_client(anthropic_module=anthropic_module)
            return self._client

    def close(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            close_client = getattr(client, "close", None)
            if callable(close_client):
                close_client()

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_usage = {}
        self.last_finish_reason = None
        self.last_request_count = 0
        system_prompt, user_prompt = _render_messages(messages)
        response, request_count = self._create_message_with_transient_retry(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        usage = self._extract_usage(response)
        self.last_usage = usage
        self.last_finish_reason = self._extract_finish_reason(response)
        self.last_request_count = request_count
        return LLMResponse(
            content=self._extract_text_content(response),
            model=self.model_name,
            provider=self.provider_name,
            finish_reason=self.last_finish_reason,
            usage=usage,
            temperature=self.temperature,
        )

    def run_structured_prompt(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        max_output_tokens: int | None = None,
    ) -> BaseModel:
        self.last_usage = {}
        self.last_finish_reason = None
        self.last_request_count = 0
        response_schema = _without_max_items(build_response_json_schema(response_model))
        if (
            max_output_tokens is not None
            and _SAMPLING_PARAMETER_MODELS.match(self.model_name) is None
        ):
            max_output_tokens = max(max_output_tokens, _MIN_OUTPUT_TOKENS_WITH_THINKING)
        initial_output_tokens = max_output_tokens or self.max_tokens
        retry_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else max(self.max_tokens, DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS)
        )
        return self._run_structured_with_recovery(
            invoke=lambda output_tokens: self._create_message_with_transient_retry(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_output_tokens=output_tokens,
                output_schema=response_schema,
            ),
            parse=lambda response: self._parse_anthropic_structured_response(
                response=response,
                response_model=response_model,
            ),
            initial_output_tokens=initial_output_tokens,
            max_output_tokens=retry_output_tokens,
            structured_retries=self.structured_retries,
            structured_retry_token_multiplier=self.structured_retry_token_multiplier,
        )

    def count_tokens(self, *, system_prompt: str, user_prompt: str) -> dict[str, int]:
        anthropic = _load_anthropic_module()
        count_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if system_prompt:
            count_kwargs["system"] = system_prompt

        def _call() -> Any:
            client = self._get_client(anthropic_module=anthropic)
            return client.messages.count_tokens(**count_kwargs)

        response, _request_count = self._run_with_transient_retry(
            call=_call,
            is_retryable=self._is_retryable_provider_error,
            provider_label="Anthropic",
            delay_fn=self._next_retry_delay,
            sleep_fn=time.sleep,
            extra_context="count_tokens=True",
        )
        prompt_tokens = int(getattr(response, "input_tokens", 0) or 0)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 0,
            "total_tokens": prompt_tokens,
        }

    def _supports_sampling_parameters(self) -> bool:
        # The 1.x and later SDKs no longer take ``temperature`` for any model.
        sdk_version = str(getattr(_load_anthropic_module(), "__version__", "0"))
        return (
            sdk_version.startswith("0")
            and _SAMPLING_PARAMETER_MODELS.match(self.model_name) is not None
        )

    def _repeats_deterministically(self, exc: Exception) -> bool:
        return self._supports_sampling_parameters() and (
            super()._repeats_deterministically(exc)
        )

    def _create_message_with_transient_retry(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> tuple[Any, int]:
        anthropic = _load_anthropic_module()

        def _call() -> Any:
            client = self._get_client(anthropic_module=anthropic)
            create_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "max_tokens": self._resolve_max_output_tokens(
                    requested_max_tokens=max_output_tokens or self.max_tokens
                ),
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if system_prompt:
                create_kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            if self._supports_sampling_parameters():
                create_kwargs["temperature"] = self.temperature
            if output_schema is not None:
                create_kwargs["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": output_schema,
                    }
                }
            return client.messages.create(**create_kwargs)

        return self._run_with_transient_retry(
            call=_call,
            is_retryable=self._is_retryable_provider_error,
            provider_label="Anthropic",
            delay_fn=self._next_retry_delay,
            sleep_fn=time.sleep,
        )

    def _create_client(self, *, anthropic_module: Any) -> Any:
        client_kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": self.timeout_seconds,
            "max_retries": 0,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        return anthropic_module.Anthropic(**client_kwargs)

    @staticmethod
    def _extract_text_content(response: Any) -> str:
        content_blocks = getattr(response, "content", None)
        if not isinstance(content_blocks, list):
            return ""
        text_parts = [
            str(getattr(block, "text", "") or "")
            for block in content_blocks
            if getattr(block, "type", None) == "text"
        ]
        return "".join(text_parts)

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {}
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        cache_read_tokens = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cache_creation_tokens = int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )
        prompt_tokens = input_tokens + cache_read_tokens + cache_creation_tokens
        completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        extracted = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if cache_read_tokens:
            extracted["cached_content_tokens"] = cache_read_tokens
        if cache_creation_tokens:
            extracted["cache_creation_input_tokens"] = cache_creation_tokens
        return extracted

    @staticmethod
    def _extract_finish_reason(response: Any) -> str | None:
        stop_reason = getattr(response, "stop_reason", None)
        return str(stop_reason) if stop_reason is not None else None

    @staticmethod
    def _is_retryable_provider_error(exc: Exception) -> bool:
        if isinstance(exc, httpx2.TransportError):
            return True
        message = str(exc).lower()
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            if status_code == 429 and (
                "billing_not_active" in message
                or "insufficient_quota" in message
                or "check your billing details" in message
            ):
                return False
            return status_code in DEFAULT_PROVIDER_RETRYABLE_STATUS_CODES
        return (
            type(exc).__name__ in {"APITimeoutError", "APIConnectionError"}
            or "timeout" in message
            or "timed out" in message
            or "connection" in message
        )

    def _resolve_max_output_tokens(self, *, requested_max_tokens: int) -> int:
        model_name = self.model_name.lower()
        if "opus" in model_name:
            return min(requested_max_tokens, self._OPUS_MODEL_MAX_OUTPUT_TOKENS)
        return min(requested_max_tokens, self._DEFAULT_MODEL_MAX_OUTPUT_TOKENS)

    def _parse_anthropic_structured_response(
        self,
        *,
        response: Any,
        response_model: type[BaseModel],
    ) -> BaseModel:
        refusal = self._extract_finish_reason(response)
        if refusal is not None and "refusal" in refusal.lower():
            raise LLMStructuredRefusalError(
                f"Anthropic structured output refusal: {refusal}"
            )
        content = self._extract_text_content(response)
        if not content.strip():
            raise RuntimeError("Anthropic returned no structured response payload.")
        return response_model.model_validate_json(content)
