import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import api.dependencies as dependencies
from phentrieve.config import DEFAULT_MODEL

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clean_dependency_caches():
    dependencies.LOADED_RETRIEVERS.clear()
    dependencies.LOADED_SBERT_MODELS.clear()
    dependencies._CONNECTED_COLLECTIONS.clear()
    yield
    dependencies.LOADED_RETRIEVERS.clear()
    dependencies.LOADED_SBERT_MODELS.clear()
    dependencies._CONNECTED_COLLECTIONS.clear()


@pytest.mark.asyncio
async def test_dense_retriever_cache_miss_constructs_retriever_in_threadpool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sbert_model = object()
    collection = object()
    index_dir = tmp_path / "test-index"
    sbert_calls: list[dict[str, Any]] = []
    connect_calls: list[dict[str, Any]] = []
    threadpool_calls: list[Callable[..., Any]] = []
    call_order: list[str] = []

    async def fake_get_sbert_model_dependency(**kwargs: Any) -> object:
        call_order.append("sbert")
        sbert_calls.append(kwargs)
        return sbert_model

    def fake_connect_collection(**kwargs: Any) -> tuple[object, Path]:
        call_order.append("connect")
        connect_calls.append(kwargs)
        return (collection, index_dir)

    async def fake_run_in_threadpool(
        func: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> object:
        threadpool_calls.append(func)
        return func(*args, **kwargs)

    monkeypatch.setattr(
        dependencies,
        "get_sbert_model_dependency",
        fake_get_sbert_model_dependency,
    )
    monkeypatch.setattr(
        dependencies.DenseRetriever,
        "connect_collection",
        staticmethod(fake_connect_collection),
    )
    monkeypatch.setattr(dependencies, "run_in_threadpool", fake_run_in_threadpool)

    result = await dependencies.get_dense_retriever_dependency(
        DEFAULT_MODEL,
        multi_vector=False,
    )

    assert isinstance(result, dependencies.DenseRetriever)
    assert result.model is sbert_model
    assert result.collection is collection
    assert result.model_name == DEFAULT_MODEL
    assert result.index_base_path == index_dir
    assert call_order == ["connect", "sbert"]
    assert len(threadpool_calls) == 1
    assert sbert_calls == [
        {
            "model_name_requested": DEFAULT_MODEL,
            "trust_remote_code": False,
        }
    ]
    assert connect_calls == [
        {
            "model_name": DEFAULT_MODEL,
            "multi_vector": False,
        }
    ]


@pytest.mark.asyncio
async def test_dense_retriever_cache_hit_does_not_use_threadpool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached_retriever = object()
    cache_key = f"retriever_for_{DEFAULT_MODEL}_multi=True"
    dependencies.LOADED_RETRIEVERS[cache_key] = cached_retriever

    async def fail_get_sbert_model_dependency(**_kwargs: Any) -> object:
        raise AssertionError("cached retriever should not load an SBERT model")

    def fail_connect_collection(**_kwargs: Any) -> object:
        raise AssertionError("cached retriever should not reconnect collection")

    async def fail_run_in_threadpool(
        _func: Callable[..., Any], *_args: Any, **_kwargs: Any
    ) -> object:
        raise AssertionError("cached retriever should not use the threadpool")

    monkeypatch.setattr(
        dependencies,
        "get_sbert_model_dependency",
        fail_get_sbert_model_dependency,
    )
    monkeypatch.setattr(
        dependencies.DenseRetriever,
        "connect_collection",
        staticmethod(fail_connect_collection),
    )
    monkeypatch.setattr(dependencies, "run_in_threadpool", fail_run_in_threadpool)

    result = await dependencies.get_dense_retriever_dependency(DEFAULT_MODEL)

    assert result is cached_retriever


@pytest.mark.asyncio
async def test_concurrent_cold_retriever_requests_connect_collection_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sbert_model = object()
    collection = object()
    index_dir = tmp_path / "test-index"
    connect_calls: list[dict[str, Any]] = []
    sbert_started = asyncio.Event()
    release_sbert = asyncio.Event()
    sbert_waiters = 0

    async def fake_get_sbert_model_dependency(**_kwargs: Any) -> object:
        nonlocal sbert_waiters
        sbert_waiters += 1
        if sbert_waiters == 2:
            sbert_started.set()
        await release_sbert.wait()
        return sbert_model

    def fake_connect_collection(**kwargs: Any) -> tuple[object, Path]:
        connect_calls.append(kwargs)
        return (collection, index_dir)

    async def fake_run_in_threadpool(
        func: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> object:
        return func(*args, **kwargs)

    monkeypatch.setattr(
        dependencies,
        "get_sbert_model_dependency",
        fake_get_sbert_model_dependency,
    )
    monkeypatch.setattr(
        dependencies.DenseRetriever,
        "connect_collection",
        staticmethod(fake_connect_collection),
    )
    monkeypatch.setattr(dependencies, "run_in_threadpool", fake_run_in_threadpool)

    task1 = asyncio.create_task(
        dependencies.get_dense_retriever_dependency(DEFAULT_MODEL, multi_vector=False)
    )
    task2 = asyncio.create_task(
        dependencies.get_dense_retriever_dependency(DEFAULT_MODEL, multi_vector=False)
    )

    # Both concurrent cold callers must reach SBERT await without deadlocking on retriever_lock.
    await asyncio.wait_for(sbert_started.wait(), timeout=2.0)
    assert len(connect_calls) == 1
    assert len(dependencies._CONNECTED_COLLECTIONS) == 1

    release_sbert.set()
    r1, r2 = await asyncio.gather(task1, task2)

    assert r1 is r2
    assert len(connect_calls) == 1
    assert dependencies._CONNECTED_COLLECTIONS == {}
