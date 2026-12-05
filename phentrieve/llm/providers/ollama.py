from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel

from phentrieve.llm.config import (
    DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS,
    DEFAULT_OLLAMA_TIMEOUT_SECONDS,
    DEFAULT_PROVIDER_MAX_TOKENS,
    DEFAULT_PROVIDER_RETRYABLE_STATUS_CODES,
    DEFAULT_PROVIDER_TEMPERATURE,
    DEFAULT_PROVIDER_TRANSIENT_RETRIES,
)
from phentrieve.llm.providers.base import (
    LLMProvider,
    build_response_json_schema,
    canonicalize_llm_base_url,
)
from phentrieve.llm.types import LLMResponse

logger = logging.getLogger(__name__)


class OllamaStructuredOutputProvider(LLMProvider):
    provider_name = "ollama"

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        seed: int | None = None,
        temperature: float = DEFAULT_PROVIDER_TEMPERATURE,
        timeout_seconds: int = DEFAULT_OLLAMA_TIMEOUT_SECONDS,
        transient_retries: int = DEFAULT_PROVIDER_TRANSIENT_RETRIES,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        canonical_base_url = canonicalize_llm_base_url(base_url)
        if canonical_base_url is None:
            raise ValueError("Ollama base URL must be non-empty")
        self.base_url = canonical_base_url
        self.seed = seed
        self.temperature = temperature
        self.max_tokens = DEFAULT_PROVIDER_MAX_TOKENS
        self.timeout_seconds = timeout_seconds
        self.transient_retries = transient_retries
        self._counting_mode = "estimated"

    @property
    def token_count_source(self) -> str:
        return self._counting_mode

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_usage = {}
        self.last_finish_reason = None
        self.last_request_count = 0
        options: dict[str, Any] = {
            "temperature": self.temperature,
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "messages": messages,
            "options": options,
        }
        if self.seed is not None:
            options["seed"] = self.seed

        response, request_count = self._post_with_transient_retry(payload=payload)

        body = response.json()
        usage = self._extract_ollama_usage(body)
        self.last_usage = usage
        self.last_finish_reason = body.get("done_reason")
        self.last_request_count = request_count
        return LLMResponse(
            content=str(body.get("message", {}).get("content", "") or ""),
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
        response_schema = build_response_json_schema(response_model)
        initial_output_tokens = max_output_tokens or self.max_tokens
        retry_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else max(self.max_tokens, DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS)
        )
        return self._run_structured_with_recovery(
            invoke=lambda output_tokens: self._post_structured_with_transient_retry(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=response_schema,
                max_output_tokens=output_tokens,
            ),
            parse=lambda response: self._parse_ollama_structured_response(
                response=response,
                response_model=response_model,
            ),
            initial_output_tokens=initial_output_tokens,
            max_output_tokens=retry_output_tokens,
            structured_retries=self.structured_retries,
            structured_retry_token_multiplier=self.structured_retry_token_multiplier,
        )

    @staticmethod
    def _safe_response_json(response: Any) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {}

    @staticmethod
    def _extract_structured_usage(response: Any) -> dict[str, int]:
        body = OllamaStructuredOutputProvider._safe_response_json(response)
        return OllamaStructuredOutputProvider._extract_ollama_usage(body)

    @staticmethod
    def _extract_structured_finish_reason(response: Any) -> str | None:
        body = OllamaStructuredOutputProvider._safe_response_json(response)
        done_reason = body.get("done_reason")
        return str(done_reason) if done_reason is not None else None

    @staticmethod
    def _augment_prompt_with_schema(
        *,
        user_prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        schema_text = json.dumps(
            response_schema,
            separators=(",", ":"),
            ensure_ascii=True,
            sort_keys=True,
        )
        return (
            f"{user_prompt}\n\n"
            "Return JSON only. Follow this JSON schema exactly:\n"
            f"{schema_text}"
        )

    def count_tokens(self, *, system_prompt: str, user_prompt: str) -> dict[str, int]:
        estimated_total = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        return {
            "prompt_tokens": estimated_total,
            "completion_tokens": 0,
            "total_tokens": estimated_total,
        }

    @staticmethod
    def _extract_ollama_usage(body: dict[str, Any]) -> dict[str, int]:
        prompt_tokens = int(body.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(body.get("eval_count", 0) or 0)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    def _post_with_transient_retry(
        self,
        *,
        payload: dict[str, Any],
    ) -> tuple[httpx.Response, int]:
        def _call() -> httpx.Response:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                return response

        return self._run_with_transient_retry(
            call=_call,
            is_retryable=self._is_retryable_error,
            provider_label="Ollama",
            delay_fn=self._next_retry_delay,
            status_code_fn=lambda exc: (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else None
            ),
            sleep_fn=time.sleep,
            catch_exceptions=(httpx.TimeoutException, httpx.HTTPStatusError),
        )

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, httpx.TimeoutException):
            return True
        return (
            isinstance(exc, httpx.HTTPStatusError)
            and exc.response.status_code in DEFAULT_PROVIDER_RETRYABLE_STATUS_CODES
        )

    def _should_disable_thinking(self) -> bool:
        normalized_name = self.model_name.strip().lower()
        base_name = normalized_name.split(":", 1)[0]
        return base_name == "gemma4"

    def _post_structured_with_transient_retry(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any],
        max_output_tokens: int,
    ) -> tuple[httpx.Response, int]:
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "num_predict": max_output_tokens,
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": self._augment_prompt_with_schema(
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                    ),
                },
            ],
            "format": response_schema,
            "options": options,
        }
        if self._should_disable_thinking():
            payload["think"] = False
        if self.seed is not None:
            options["seed"] = self.seed

        return self._post_with_transient_retry(payload=payload)

    @staticmethod
    def _parse_ollama_structured_response(
        *,
        response: Any,
        response_model: type[BaseModel],
    ) -> BaseModel:
        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Ollama returned non-JSON structured response payload."
            ) from exc
        if not isinstance(body, dict):
            raise RuntimeError("Ollama returned non-JSON structured response payload.")
        content = str(body.get("message", {}).get("content", "") or "")
        if not content.strip():
            raise RuntimeError("Ollama returned no structured response payload.")
        stripped_content = content.strip()
        if stripped_content.startswith("```"):
            fence_lines = stripped_content.splitlines()
            if len(fence_lines) >= 3 and fence_lines[-1].strip() == "```":
                stripped_content = "\n".join(fence_lines[1:-1]).strip()
        first_non_whitespace = stripped_content.lstrip()[:1]
        if first_non_whitespace not in {"{", "["}:
            raise RuntimeError("Ollama returned non-JSON structured response payload.")
        return response_model.model_validate_json(stripped_content)
