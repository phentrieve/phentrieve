"""Startup warm-up of the default Chroma index (#419)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import create_app

pytestmark = [pytest.mark.unit, pytest.mark.real_lifespan]


@pytest.fixture
def stub_sbert(monkeypatch):
    monkeypatch.setattr(
        "api.main.get_sbert_model_dependency", AsyncMock(return_value=MagicMock())
    )


def _start_app() -> None:
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        assert client.get("/").status_code == 200


def test_lifespan_warms_default_index(monkeypatch, stub_sbert) -> None:
    retriever = MagicMock()
    monkeypatch.setattr(
        "api.main.get_dense_retriever_dependency", AsyncMock(return_value=retriever)
    )

    _start_app()

    retriever.query.assert_called_once_with("warmup", n_results=1)


def test_lifespan_survives_failed_warmup_query(monkeypatch, stub_sbert) -> None:
    retriever = MagicMock()
    retriever.query.side_effect = RuntimeError("collection missing")
    monkeypatch.setattr(
        "api.main.get_dense_retriever_dependency", AsyncMock(return_value=retriever)
    )

    _start_app()

    retriever.query.assert_called_once()


def test_lifespan_survives_missing_index(monkeypatch, stub_sbert) -> None:
    monkeypatch.setattr(
        "api.main.get_dense_retriever_dependency",
        AsyncMock(side_effect=HTTPException(status_code=503, detail="no index")),
    )

    _start_app()


def test_lifespan_deferred_warmup_after_sbert_timeout_makes_ready(
    monkeypatch, caplog
) -> None:
    import asyncio
    import time

    import api.dependencies as dependencies
    from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR
    from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy

    default_model_name = resolve_retrieval_model_policy(DEFAULT_MODEL).model_name
    cache_key = dependencies.retriever_cache_key_for(
        default_model_name, DEFAULT_MULTI_VECTOR
    )
    retriever = MagicMock()

    async def fake_get_sbert(**_kwargs):
        async def _slow_bg_load():
            await asyncio.sleep(0.05)
            dependencies.MODEL_LOADING_STATUS[default_model_name] = "loaded"
            dependencies.LOADED_SBERT_MODELS[default_model_name] = MagicMock()

        dependencies.MODEL_LOADING_STATUS[default_model_name] = "loading"
        dependencies.MODEL_LOADING_TASKS[default_model_name] = asyncio.create_task(
            _slow_bg_load()
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model '{default_model_name}' is taking longer than expected to load. "
                "Please try again in 30 seconds."
            ),
        )

    async def fake_get_retriever(**_kwargs):
        dependencies.LOADED_RETRIEVERS[cache_key] = retriever
        return retriever

    monkeypatch.setattr("api.main.get_sbert_model_dependency", fake_get_sbert)
    monkeypatch.setattr("api.main.get_dense_retriever_dependency", fake_get_retriever)
    caplog.set_level("WARNING", logger="api.main")

    with TestClient(create_app(), raise_server_exceptions=False) as client:
        # Initially still loading in background, then becomes ready once deferred warm-up finishes.
        deadline = time.monotonic() + 2.0
        ready_status = 503
        while time.monotonic() < deadline:
            ready_status = client.get("/api/v1/health/ready").status_code
            if ready_status == 200:
                break
            time.sleep(0.02)
        assert ready_status == 200

    retriever.query.assert_called_once_with("warmup", n_results=1)
    assert "still loading in the background" in caplog.text


def test_lifespan_deferred_warmup_holds_readiness_until_warmup_query_finishes(
    monkeypatch,
) -> None:
    """/health/ready must stay 503 while deferred index warm-up is still in flight."""
    import asyncio
    import threading
    import time

    import api.dependencies as dependencies
    from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR
    from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy

    default_model_name = resolve_retrieval_model_policy(DEFAULT_MODEL).model_name
    cache_key = dependencies.retriever_cache_key_for(
        default_model_name, DEFAULT_MULTI_VECTOR
    )
    warmup_started = threading.Event()
    allow_warmup_finish = threading.Event()
    retriever = MagicMock()

    def blocking_warmup(text: str, *, n_results: int = 1) -> dict:
        assert text == "warmup"
        assert n_results == 1
        warmup_started.set()
        assert allow_warmup_finish.wait(timeout=2.0)
        return {}

    retriever.query.side_effect = blocking_warmup

    async def fake_get_sbert(**_kwargs):
        async def _bg_load():
            await asyncio.sleep(0.01)
            dependencies.MODEL_LOADING_STATUS[default_model_name] = "loaded"
            dependencies.LOADED_SBERT_MODELS[default_model_name] = MagicMock()

        dependencies.MODEL_LOADING_STATUS[default_model_name] = "loading"
        dependencies.MODEL_LOADING_TASKS[default_model_name] = asyncio.create_task(
            _bg_load()
        )
        raise HTTPException(
            status_code=503,
            detail=f"Model '{default_model_name}' is taking longer than expected to load.",
        )

    async def fake_get_retriever(**_kwargs):
        dependencies.LOADED_RETRIEVERS[cache_key] = retriever
        return retriever

    monkeypatch.setattr("api.main.get_sbert_model_dependency", fake_get_sbert)
    monkeypatch.setattr("api.main.get_dense_retriever_dependency", fake_get_retriever)

    with TestClient(create_app(), raise_server_exceptions=False) as client:
        assert warmup_started.wait(timeout=2.0)
        # Both caches are populated, yet warm-up is still running -> must stay 503.
        assert default_model_name in dependencies.LOADED_SBERT_MODELS
        assert dependencies.default_retriever_loaded() is True
        mid_warmup = client.get("/api/v1/health/ready")
        assert mid_warmup.status_code == 503
        assert mid_warmup.json()["status"] == "loading"

        allow_warmup_finish.set()
        deadline = time.monotonic() + 2.0
        ready_status = 503
        while time.monotonic() < deadline:
            ready_status = client.get("/api/v1/health/ready").status_code
            if ready_status == 200:
                break
            time.sleep(0.01)
        assert ready_status == 200

    retriever.query.assert_called_once_with("warmup", n_results=1)
