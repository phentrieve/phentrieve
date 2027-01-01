"""A failed default-model preload heals without a request and is reported."""

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api.dependencies as dependencies
import api.main as api_main
from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR
from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy

pytestmark = [pytest.mark.unit, pytest.mark.real_lifespan]

MODEL = resolve_retrieval_model_policy(DEFAULT_MODEL).model_name
RETRIEVER_KEY = dependencies.retriever_cache_key_for(MODEL, DEFAULT_MULTI_VECTOR)


@pytest.fixture
def loader(monkeypatch):
    """Stub the model loader and the index; ``failures`` loads fail first."""
    state = {"failures": 0, "loads": 0}

    def load(**_kwargs):
        state["loads"] += 1
        if state["loads"] <= state["failures"]:
            raise RuntimeError("download hiccup")
        return MagicMock()

    monkeypatch.setattr(dependencies, "load_embedding_model", load)
    monkeypatch.setattr(
        dependencies.DenseRetriever,
        "connect_collection",
        MagicMock(return_value=(MagicMock(), "index")),
    )
    monkeypatch.setattr(dependencies, "MODEL_LOAD_RETRY_COOLDOWN_SECONDS", 0.05)
    return state


def _wait_for(client, status_code, *, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        response = client.get("/api/v1/health/ready")
        if response.status_code == status_code:
            return response
        time.sleep(0.01)
    raise AssertionError(f"no {status_code}, last: {response.json()}")


def test_ready_recovers_after_failed_startup_loads(loader):
    loader["failures"] = 3
    with TestClient(api_main.create_app()) as client:
        assert _wait_for(client, 200).json()["status"] == "ready"
    assert loader["loads"] == 4


def test_ready_reports_failed_while_waiting_for_the_next_attempt(loader, monkeypatch):
    monkeypatch.setattr(dependencies, "MODEL_LOAD_RETRY_COOLDOWN_SECONDS", 60.0)
    loader["failures"] = 1
    with TestClient(api_main.create_app()) as client:
        response = client.get("/api/v1/health/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "failed"
        assert response.headers["Retry-After"] == "30"
        assert client.get("/api/v1/health").status_code == 200

        # A request that loads the model in the meantime makes the server ready.
        dependencies.LOADED_SBERT_MODELS[MODEL] = MagicMock()
        dependencies.LOADED_RETRIEVERS[RETRIEVER_KEY] = MagicMock()
        assert client.get("/api/v1/health/ready").json()["status"] == "ready"


def test_missing_index_is_retried_as_well(loader, monkeypatch):
    connect = MagicMock(side_effect=[None, None, (MagicMock(), "index")])
    monkeypatch.setattr(dependencies.DenseRetriever, "connect_collection", connect)
    with TestClient(api_main.create_app()) as client:
        _wait_for(client, 200)
    assert connect.call_count == 3
    assert loader["loads"] == 1


@pytest.mark.asyncio
async def test_retries_back_off_and_never_spin(monkeypatch):
    delays: list[float] = []

    async def fake_sleep(delay):
        delays.append(delay)
        if len(delays) == 8:
            raise asyncio.CancelledError

    async def always_failing(**_kwargs):
        raise HTTPException(status_code=503, detail="failed to load")

    monkeypatch.setattr(api_main.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(api_main, "get_dense_retriever_dependency", always_failing)
    app = MagicMock()
    with pytest.raises(asyncio.CancelledError):
        await api_main._finish_default_preload(app, "not-loaded")

    assert delays == [30.0, 60.0, 120.0, 240.0, 480.0, 600.0, 600.0, 600.0]
    assert app.state.default_warmup_pending is False
    assert app.state.default_preload_failed is True


def test_shutdown_stops_the_retry_task(loader, monkeypatch):
    monkeypatch.setattr(dependencies, "MODEL_LOAD_RETRY_COOLDOWN_SECONDS", 60.0)
    loader["failures"] = 99
    started = time.monotonic()
    with TestClient(api_main.create_app()):
        pass
    assert time.monotonic() - started < 10
    assert loader["loads"] == 1
