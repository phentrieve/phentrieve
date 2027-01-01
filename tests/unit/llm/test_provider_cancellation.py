"""Cancelling a provider stops its retries and backoff."""

from __future__ import annotations

import threading
import time

import pytest

from phentrieve.llm.pipeline_retry import LLMRequestCancelledError
from phentrieve.llm.providers.base import LLMProvider

pytestmark = pytest.mark.unit


class _Provider(LLMProvider):
    provider_name = "fake"
    model_name = "fake"

    def complete(self, messages):
        raise NotImplementedError

    def run_structured_prompt(self, **_kwargs):
        raise NotImplementedError


def _run(provider: _Provider, call, *, sleep_fn=None):
    return provider._run_with_transient_retry(
        call=call,
        is_retryable=lambda _exc: True,
        provider_label="Fake",
        sleep_fn=sleep_fn,
    )


def test_no_attempt_starts_once_cancelled() -> None:
    provider = _Provider()
    provider.cancel_event = threading.Event()
    provider.cancel_event.set()
    calls: list[int] = []

    with pytest.raises(LLMRequestCancelledError):
        _run(provider, lambda: calls.append(1))

    assert calls == []


def test_cancelling_during_the_backoff_ends_it_without_another_attempt() -> None:
    provider = _Provider()
    provider.cancel_event = threading.Event()
    provider.transient_retries = 5
    provider.retry_initial_backoff_seconds = 30.0
    provider.retry_max_backoff_seconds = 30.0
    calls: list[int] = []

    def _fail():
        calls.append(1)
        threading.Timer(0.05, provider.cancel_event.set).start()
        raise ConnectionError("provider unavailable")

    started = time.monotonic()
    with pytest.raises(LLMRequestCancelledError):
        _run(provider, _fail, sleep_fn=lambda _delay: None)

    assert time.monotonic() - started < 10
    assert calls == [1]


@pytest.mark.parametrize("with_event", [False, True])
def test_transient_errors_are_still_retried_when_not_cancelled(with_event) -> None:
    provider = _Provider()
    provider.retry_initial_backoff_seconds = 0.0
    provider.retry_jitter_seconds = 0.0
    if with_event:
        provider.cancel_event = threading.Event()
    outcomes = [ConnectionError("unavailable"), "answer"]

    def _call():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert _run(provider, _call, sleep_fn=lambda _delay: None) == ("answer", 2)
