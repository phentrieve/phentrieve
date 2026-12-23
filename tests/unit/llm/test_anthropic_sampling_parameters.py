"""Requests are shaped for the Claude model: ``temperature`` and output budget."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import ValidationError

from phentrieve.llm.providers.anthropic import AnthropicStructuredOutputProvider
from phentrieve.llm.types import LLMExtractedPhenotypes

pytestmark = pytest.mark.unit


def _create_calls(
    monkeypatch,
    model: str,
    *,
    text='{"phenotypes": []}',
    sdk="0.96.0",
    attempts=1,
    budget=100,
) -> list[dict]:
    calls: list[dict] = []

    def _create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=None,
        )

    module = ModuleType("anthropic")
    module.__version__ = sdk
    module.Anthropic = lambda **_kwargs: SimpleNamespace(
        messages=SimpleNamespace(create=_create)
    )
    monkeypatch.setitem(sys.modules, "anthropic", module)
    provider = AnthropicStructuredOutputProvider(
        model_name=model, api_key="test-key", temperature=0
    )
    provider.structured_retries = attempts - 1
    provider.run_structured_prompt(
        system_prompt="system",
        user_prompt="user",
        response_model=LLMExtractedPhenotypes,
        max_output_tokens=budget,
    )
    return calls


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-opus-5-6",
        "claude-sonnet-5",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-fable-5-2",
        "claude-opus-4-10",
        "claude-something-new",
    ],
)
def test_temperature_is_omitted_for_models_that_reject_it(monkeypatch, model) -> None:
    (call,) = _create_calls(monkeypatch, model)

    assert "temperature" not in call


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-6",
        "claude-opus-4-5-20251101",
        "claude-opus-4-20250514",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5@20250929",
        "claude-haiku-4-5",
        "claude-3-5-sonnet-latest",
    ],
)
def test_temperature_is_still_sent_to_models_that_accept_it(monkeypatch, model) -> None:
    (call,) = _create_calls(monkeypatch, model)

    assert call["temperature"] == 0


@pytest.mark.parametrize("sdk", ["1.0.0", "2.3.1"])
def test_temperature_is_omitted_when_the_sdk_dropped_it(monkeypatch, sdk) -> None:
    (call,) = _create_calls(monkeypatch, "claude-sonnet-4-6", sdk=sdk)

    assert "temperature" not in call


@pytest.mark.parametrize(
    ("model", "expected_calls"), [("claude-opus-5-6", 2), ("claude-sonnet-4-6", 1)]
)
def test_malformed_output_is_resent_only_when_it_can_differ(
    monkeypatch, model, expected_calls
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        AnthropicStructuredOutputProvider,
        "_extract_usage",
        staticmethod(lambda response: calls.append(response) or {}),
    )

    with pytest.raises(ValidationError):
        _create_calls(monkeypatch, model, text='{"phenotypes": [', attempts=2)

    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    ("model", "budget", "expected"),
    [
        # Thinking counts towards the budget of these models ...
        ("claude-opus-5-6", 512, 16384),
        ("claude-sonnet-5", 2048, 16384),
        ("claude-opus-5-6", 65536, 65536),
        # ... while the older ones do not think unless asked to.
        ("claude-sonnet-4-6", 512, 512),
        ("claude-haiku-4-5", 2048, 2048),
    ],
)
def test_small_budgets_leave_room_for_thinking(
    monkeypatch, model, budget, expected
) -> None:
    (call,) = _create_calls(monkeypatch, model, budget=budget)

    assert call["max_tokens"] == expected
