"""Unit tests for Ollama num_ctx, Gemma 4 thinking guard, and transport retry (#597)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from phentrieve.llm.providers.ollama import OllamaStructuredOutputProvider
from phentrieve.text_processing.full_text_service import run_llm_backend

pytestmark = pytest.mark.unit


class _DummyOut(BaseModel):
    ok: bool


def test_ollama_num_ctx_and_gemma4_thinking_variants(monkeypatch) -> None:
    monkeypatch.setenv("PHENTRIEVE_OLLAMA_NUM_CTX", "32768")
    for model in ("gemma4:31b", "gemma-4:31b", "hf.co/google/gemma-4-31b-it"):
        prov = OllamaStructuredOutputProvider(
            model_name=model, base_url="http://localhost:11434"
        )
        assert prov.num_ctx == 32768
        assert prov._should_disable_thinking() is True

    other = OllamaStructuredOutputProvider(
        model_name="llama3.1:8b", base_url="http://localhost:11434", num_ctx=16384
    )
    assert other.num_ctx == 16384
    assert other._should_disable_thinking() is False

    # Invalid env value logs warning and falls back to None instead of crashing
    monkeypatch.setenv("PHENTRIEVE_OLLAMA_NUM_CTX", "32k")
    bad_env = OllamaStructuredOutputProvider(
        model_name="gemma4:31b", base_url="http://localhost:11434"
    )
    assert bad_env.num_ctx is None


def test_ollama_retries_on_transport_error_and_sends_num_ctx(mocker) -> None:
    prov = OllamaStructuredOutputProvider(
        model_name="gemma-4:31b",
        base_url="http://localhost:11434",
        seed=7,
        num_ctx=32768,
        transient_retries=1,
    )
    captured: list[dict] = []
    calls = 0

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "message": {"content": '{"ok": true}'},
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            }

    class _FakeClient:
        def __init__(self, *a, **kw) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def post(self, url: str, json: dict):
            nonlocal calls
            calls += 1
            captured.append(json)
            if calls == 1:
                raise httpx.ConnectError("connection reset")
            return _FakeResp()

    mocker.patch("phentrieve.llm.providers.ollama.httpx.Client", _FakeClient)
    mocker.patch("phentrieve.llm.providers.ollama.time.sleep")
    out = prov.run_structured_prompt(
        system_prompt="sys", user_prompt="usr", response_model=_DummyOut
    )
    assert out == _DummyOut(ok=True)
    assert calls == 2
    assert captured[0]["think"] is False
    assert captured[0]["options"]["num_ctx"] == 32768
    assert captured[0]["options"]["seed"] == 7


def test_run_llm_backend_forwards_seed_and_token_usage() -> None:
    seen_provider_kwargs: dict = {}

    class _FakeProvider:
        provider_name = "gemini"
        model_name = "gemini-3.1-flash-lite"
        base_url = None

    def _provider_factory(
        *,
        llm_model: str,
        llm_provider: str | None = None,
        llm_base_url: str | None = None,
        seed: int | None = None,
    ):
        seen_provider_kwargs["seed"] = seed
        return _FakeProvider()

    class _FakePipeline:
        def __init__(self, provider) -> None:
            self.provider = provider

        def run(self, **kwargs):
            return SimpleNamespace(
                terms=[],
                family_history_findings=[],
                other_person_findings=[],
                meta=SimpleNamespace(
                    llm_provider="gemini",
                    llm_model="gemini-3.1-flash-lite",
                    llm_mode="two_phase",
                    prompt_version="v3.5.0",
                    token_input=100,
                    token_output=50,
                    token_count_source="exact",
                    token_usage={
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "thoughts_tokens": 12,
                    },
                    request_count=2,
                    phase_counts={},
                    phase_request_counts={},
                    phase_timings={},
                    trace={},
                ),
            )

    res = run_llm_backend(
        text="Patient has seizures.",
        llm_model="gemini-3.1-flash-lite",
        llm_internal_mode="whole_document_legacy",
        seed=42,
        provider_factory=_provider_factory,
        pipeline_factory=_FakePipeline,
    )
    assert seen_provider_kwargs["seed"] == 42
    assert res["meta"]["token_count_source"] == "exact"
    assert res["meta"]["token_usage"]["thoughts_tokens"] == 12
