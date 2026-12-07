"""REST LLM-error fallback and LLM-path retriever reuse (#418, #420)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas.text_processing_schemas import TextProcessingRequest
from api.services import text_processing_execution

pytestmark = pytest.mark.unit

_EMPTY_RESULT = {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def stub_retrievers(monkeypatch):
    """Avoid real model/index loads on both the standard and the LLM path."""
    retriever = MagicMock(model=MagicMock())
    for target in (
        "api.services.text_processing_execution.get_dense_retriever_dependency",
        "api.services.text_processing_context.get_dense_retriever_dependency",
        "api.services.text_processing_context.get_sbert_model_dependency",
    ):
        monkeypatch.setattr(target, AsyncMock(return_value=retriever))
    monkeypatch.setattr(
        "api.services.text_processing_context.TextProcessingPipeline", MagicMock()
    )
    return retriever


# --------------------------------------------------------------------------- #
# #418: REST allow_standard_fallback covers LLM backend errors
# --------------------------------------------------------------------------- #
def _flaky_llm_service(**kwargs):
    if kwargs["extraction_backend"] == "llm":
        raise RuntimeError("provider exploded")
    return {
        "meta": {"extraction_backend": "standard"},
        "processed_chunks": [],
        "aggregated_hpo_terms": [],
    }


def test_llm_backend_error_falls_back_to_standard_when_allowed(
    client, monkeypatch, stub_retrievers
):
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    response = client.post(
        "/api/v1/text/process",
        json={
            "text": "Patient had recurrent seizures.",
            "language": "en",
            "extraction_backend": "llm",
        },
        headers={"X-Phentrieve-Allow-Standard-Fallback": "true"},
    )

    assert response.status_code == 200
    meta = response.json()["meta"]
    assert meta["fallback_reason"] == "llm_backend_error"
    assert meta["extraction_backend"] == "standard"
    assert "provider exploded" not in response.text


def test_llm_backend_error_body_flag_also_enables_fallback(
    client, monkeypatch, stub_retrievers
):
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    response = client.post(
        "/api/v1/text/process",
        json={
            "text": "Patient had recurrent seizures.",
            "language": "en",
            "extraction_backend": "llm",
            "allow_standard_fallback": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["meta"]["fallback_reason"] == "llm_backend_error"


def test_llm_backend_error_without_fallback_is_500(
    client, monkeypatch, stub_retrievers
):
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    response = client.post(
        "/api/v1/text/process",
        json={"text": "Patient had recurrent seizures.", "extraction_backend": "llm"},
    )

    assert response.status_code == 500


def test_llm_backend_fallback_does_not_consume_quota(
    tmp_path, monkeypatch, stub_retrievers
):
    from api.llm_quota import hash_subject_key, read_llm_quota

    quota_db = tmp_path / "llm_quota.db"
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_DAILY_LIMIT", 2)
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_DB_PATH", str(quota_db))
    monkeypatch.setattr("api.config.PHENTRIEVE_TRUSTED_PROXY_CIDRS", "172.16.0.0/12")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    with TestClient(
        app, raise_server_exceptions=False, client=("172.18.0.10", 50000)
    ) as local_client:
        response = local_client.post(
            "/api/v1/text/process",
            json={
                "text": "Patient had recurrent seizures.",
                "language": "en",
                "extraction_backend": "llm",
                "allow_standard_fallback": True,
            },
            headers={"X-Forwarded-For": "203.0.113.7"},
        )

    assert response.status_code == 200
    meta = response.json()["meta"]
    assert meta["fallback_reason"] == "llm_backend_error"
    assert "quota_remaining" not in meta
    # The failed LLM attempt's reservation was released.
    status = read_llm_quota(subject_key=hash_subject_key("203.0.113.7"), daily_limit=2)
    assert status.quota_used == 0


def _post_llm_with_fallback_and_quota(tmp_path, monkeypatch, service):
    """POST an opted-in LLM request under an enforced quota; return (response, used)."""
    from api.llm_quota import hash_subject_key, read_llm_quota

    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_DAILY_LIMIT", 2)
    monkeypatch.setattr(
        "api.config.PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "llm_quota.db")
    )
    monkeypatch.setattr("api.config.PHENTRIEVE_TRUSTED_PROXY_CIDRS", "172.16.0.0/12")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service", service
    )
    with TestClient(
        app, raise_server_exceptions=False, client=("172.18.0.10", 50000)
    ) as local_client:
        response = local_client.post(
            "/api/v1/text/process",
            json={
                "text": "Patient had recurrent seizures.",
                "language": "en",
                "extraction_backend": "llm",
                "allow_standard_fallback": True,
            },
            headers={"X-Forwarded-For": "203.0.113.7"},
        )
    used = read_llm_quota(
        subject_key=hash_subject_key("203.0.113.7"), daily_limit=2
    ).quota_used
    return response, used


def test_llm_fallback_after_paid_calls_keeps_the_reservation(
    tmp_path, monkeypatch, stub_retrievers
):
    """A failure after a paid LLM call still falls back, but is charged."""

    def failing_after_spend(**kwargs):
        if kwargs["extraction_backend"] == "llm":
            kwargs["cancel_event"].llm_calls_started = 1
            raise RuntimeError("provider exploded in phase 2")
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    response, used = _post_llm_with_fallback_and_quota(
        tmp_path, monkeypatch, failing_after_spend
    )

    assert response.status_code == 200
    assert response.json()["meta"]["fallback_reason"] == "llm_backend_error"
    assert used == 1


@pytest.mark.parametrize(("llm_calls_started", "expected_used"), [(0, 0), (1, 1)])
def test_cancelled_llm_request_never_falls_back(
    tmp_path, monkeypatch, stub_retrievers, llm_calls_started, expected_used
):
    """The client is gone: no standard rerun; refund only before paid calls."""
    from phentrieve.text_processing.full_text_service import LLMRequestCancelledError

    backends: list[str] = []

    def cancelled(**kwargs):
        backends.append(kwargs["extraction_backend"])
        if kwargs["extraction_backend"] == "llm":
            kwargs["cancel_event"].llm_calls_started = llm_calls_started
            kwargs["cancel_event"].set()  # what the disconnect watcher does
            raise LLMRequestCancelledError("LLM request cancelled by caller")
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    response, used = _post_llm_with_fallback_and_quota(tmp_path, monkeypatch, cancelled)

    assert backends == ["llm"]
    assert response.status_code == 500
    assert used == expected_used


# --------------------------------------------------------------------------- #
# #420: the LLM path reuses the cached retriever
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_llm_execution_passes_cached_retriever(monkeypatch, stub_retrievers):
    captured: dict[str, object] = {}

    async def fake_run_in_threadpool(func, **kwargs):
        captured.update(kwargs)
        return _EMPTY_RESULT

    monkeypatch.setattr(
        text_processing_execution, "run_in_threadpool", fake_run_in_threadpool
    )

    await text_processing_execution.execute_llm_text_processing(
        TextProcessingRequest(text="Patient has seizures.", extraction_backend="llm")
    )

    dependency = text_processing_execution.get_dense_retriever_dependency
    dependency.assert_awaited_once()  # type: ignore[attr-defined]
    assert captured["retriever"] is stub_retrievers
    assert captured["sbert_model_for_semantic_chunking"] is stub_retrievers.model


def test_llm_fallback_caps_timeout_to_remaining_deadline(
    client, monkeypatch, stub_retrievers
):
    """Fallback after a slow LLM failure must not get a full fresh timeout budget."""
    import asyncio

    import api.routers.text_processing_router as tp_router

    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    # Simulate monotonic clock advancing by 175s during the failed LLM call
    # (out of a 180s LLM budget -> only 5s remaining, below the 30s standard budget).
    ticks = iter([100.0, 275.0])
    monkeypatch.setattr(tp_router, "_monotonic", lambda: next(ticks))

    observed_timeouts: list[float | None] = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(aw, timeout):
        observed_timeouts.append(timeout)
        return await real_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(tp_router.asyncio, "wait_for", recording_wait_for)

    response = client.post(
        "/api/v1/text/process",
        json={
            "text": "Patient had recurrent seizures.",
            "language": "en",
            "extraction_backend": "llm",
            "allow_standard_fallback": True,
        },
    )

    assert response.status_code == 200
    assert observed_timeouts == [180, 5.0]


def test_llm_fallback_returns_504_when_deadline_already_exhausted(
    client, monkeypatch, stub_retrievers
):
    import api.routers.text_processing_router as tp_router

    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    # 185s elapsed > 180s budget -> remaining <= 0 -> immediate 504 without running fallback.
    ticks = iter([100.0, 285.0])
    monkeypatch.setattr(tp_router, "_monotonic", lambda: next(ticks))

    response = client.post(
        "/api/v1/text/process",
        json={
            "text": "Patient had recurrent seizures.",
            "language": "en",
            "extraction_backend": "llm",
            "allow_standard_fallback": True,
        },
    )

    assert response.status_code == 504


def test_quota_exhausted_fallback_recomputes_standard_timeout(
    client, monkeypatch, stub_retrievers
):
    """Quota-exhausted fallback should use the standard timeout, not the LLM timeout."""
    import asyncio

    import api.routers.text_processing_router as tp_router
    from api.llm_quota import QuotaExceededError

    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")

    def raise_quota(_req):
        raise QuotaExceededError(
            quota_used=3,
            quota_limit=3,
            quota_remaining=0,
            usage_date_utc="2026-04-22",
        )

    monkeypatch.setattr(tp_router, "reserve_llm_quota_or_raise", raise_quota)
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        _flaky_llm_service,
    )

    observed_timeouts: list[float | None] = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(aw, timeout):
        observed_timeouts.append(timeout)
        return await real_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(tp_router.asyncio, "wait_for", recording_wait_for)

    response = client.post(
        "/api/v1/text/process",
        json={
            "text": "Patient had recurrent seizures.",
            "language": "en",
            "extraction_backend": "llm",
            "allow_standard_fallback": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["meta"]["fallback_reason"] == "llm_quota_exhausted"
    assert observed_timeouts == [30]


def test_unconfigured_llm_returns_503_without_running_service(
    client, monkeypatch, stub_retrievers
):
    monkeypatch.setattr("api.config.PHENTRIEVE_LLM_QUOTA_ENFORCE", "false")
    monkeypatch.setattr(
        "api.routers.text_processing_router.public_llm_configured",
        lambda: False,
    )
    called = False

    def fail_if_called(**_kwargs):
        nonlocal called
        called = True
        raise AssertionError("service must not run when LLM backend is unconfigured")

    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service",
        fail_if_called,
    )

    response = client.post(
        "/api/v1/text/process",
        json={"text": "Patient had recurrent seizures.", "extraction_backend": "llm"},
    )

    assert response.status_code == 503
    assert called is False
