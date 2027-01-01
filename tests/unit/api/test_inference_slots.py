"""Full-text, query and LLM work use separate slot pools that never leak."""

import asyncio
import threading
import time

import anyio
import pytest

from api.schemas.text_processing_schemas import TextProcessingRequest
from api.services import text_processing_execution as tpe

pytestmark = pytest.mark.unit


@pytest.fixture
def slots(monkeypatch):
    for name, size in (("inference_slots", 2), ("query_slots", 2), ("llm_slots", 2)):
        monkeypatch.setattr(tpe, name, anyio.Semaphore(size))
    return tpe


@pytest.fixture
def gate():
    event = threading.Event()
    yield event
    event.set()


async def _until(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_query_route_answers_while_documents_hold_every_slot(
    slots, gate, monkeypatch
):
    """Exercise the real /query route, so it must pick the reserved pool."""
    from unittest.mock import AsyncMock, MagicMock

    from api.routers import query_router
    from api.schemas.query_schemas import QueryRequest

    monkeypatch.setattr(
        query_router,
        "get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock(model_name="m")),
    )
    monkeypatch.setattr(
        query_router, "execute_hpo_retrieval_for_api", lambda **_kwargs: {"results": []}
    )
    monkeypatch.setattr(
        tpe, "run_full_text_service", lambda **_kwargs: gate.wait(timeout=10)
    )
    documents = [
        asyncio.create_task(tpe._run_full_text_service_limited()) for _ in range(3)
    ]
    await _until(lambda: slots.inference_slots.value == 0)

    response = await asyncio.wait_for(
        query_router.run_hpo_query(
            QueryRequest(text="ataxia", language="en"), MagicMock(headers={})
        ),
        timeout=5,
    )
    assert response.results == []

    gate.set()
    await asyncio.gather(*documents)
    assert slots.inference_slots.value == 2
    assert slots.query_slots.value == 2


@pytest.mark.asyncio
async def test_query_slots_survive_timeouts_errors_and_cancelled_waiters(slots, gate):
    """Every way out of a query gives the slot back exactly once."""

    async def query(fn, timeout=None):
        return await tpe.run_inference_in_thread(
            fn, timeout_seconds=timeout, slots=slots.query_slots
        )

    # Two abandoned threads keep their slots until they exit. On a busy machine a
    # thread may not start before the timeout; that query returns its slot at once.
    for _ in range(100):
        with pytest.raises(TimeoutError):
            await query(lambda: gate.wait(timeout=10), timeout=0.05)
        if slots.query_slots.value == 0:
            break
    assert slots.query_slots.value == 0
    # Queries that give up while waiting take none ...
    with pytest.raises(TimeoutError):
        await query(lambda: None, timeout=0.05)
    waiter = asyncio.create_task(query(lambda: None))
    await asyncio.sleep(0.02)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    # ... and the pool recovers completely.
    gate.set()
    await _until(lambda: slots.query_slots.value == 2)

    def boom():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await query(boom)
    assert await asyncio.wait_for(query(lambda: "ok"), timeout=5) == "ok"
    assert slots.query_slots.value == 2


@pytest.mark.asyncio
async def test_llm_runs_leave_worker_threads_for_auth_and_quota(
    slots, gate, monkeypatch
):
    """More LLM requests than threads must not stop other threadpool work."""
    from unittest.mock import AsyncMock, MagicMock

    from fastapi.concurrency import run_in_threadpool

    monkeypatch.setattr(
        tpe, "get_dense_retriever_dependency", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(
        tpe,
        "run_full_text_service",
        lambda **_kwargs: (
            gate.wait(timeout=10),
            {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []},
        )[1],
    )
    request = TextProcessingRequest(
        text="Seizures.", language="en", extraction_backend="llm"
    )
    limiter = anyio.to_thread.current_default_thread_limiter()
    runs = [
        asyncio.create_task(tpe.execute_llm_text_processing(request))
        for _ in range(int(limiter.total_tokens) + 5)
    ]
    await _until(lambda: slots.llm_slots.value == 0)

    login = await asyncio.wait_for(run_in_threadpool(lambda: "ok"), timeout=5)
    assert login == "ok"
    assert limiter.borrowed_tokens <= 2

    gate.set()
    await asyncio.gather(*runs)
    assert slots.llm_slots.value == 2


@pytest.mark.asyncio
async def test_standard_run_receives_the_cancel_event(slots, monkeypatch):
    from unittest.mock import MagicMock

    from phentrieve.text_processing.full_text_service import LLMCancelToken

    captured = {}

    def service(**kwargs):
        captured.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    async def context(_request):
        return {
            "actual_language": "en",
            "retrieval_model_name": "m",
            "chunking_pipeline_config": [],
            "retriever": MagicMock(),
            "text_pipeline": MagicMock(),
        }

    monkeypatch.setattr(tpe, "run_full_text_service", service)
    monkeypatch.setattr(tpe, "prepare_standard_text_processing_context", context)
    token = LLMCancelToken()
    await tpe.process_text_via_shared_service(
        TextProcessingRequest(text="Seizures.", language="en"), token
    )
    assert captured["cancel_event"] is token
