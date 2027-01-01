"""Wiring between the API layer, the MCP tools and the text service."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from api.schemas.text_processing_schemas import TextProcessingRequest
from api.services import text_processing_execution as tpe

pytestmark = pytest.mark.unit


def test_chunk_match_keeps_experiencer_in_rest_response() -> None:
    match = {"id": "HP:0003002", "name": "Breast carcinoma", "score": 0.9}
    response = tpe.adapt_shared_service_response_to_api(
        {
            "meta": {},
            "processed_chunks": [
                {
                    "chunk_id": 1,
                    "text": "Mother had breast carcinoma",
                    "status": "affirmed",
                    "hpo_matches": [match | {"experiencer": "family_history"}, match],
                }
            ],
            "aggregated_hpo_terms": [],
        },
        request=TextProcessingRequest(text="Mother had breast carcinoma"),
    )
    matches = response.processed_chunks[0].hpo_matches
    assert [m.experiencer for m in matches] == ["family_history", None]


def test_chunk_match_keeps_its_own_assertion_in_rest_response() -> None:
    """A present finding in a negated chunk: only the match says that it is present."""
    match = {"id": "HP:0001252", "name": "Hypotonia", "score": 0.9}
    response = tpe.adapt_shared_service_response_to_api(
        {
            "meta": {},
            "processed_chunks": [
                {
                    "chunk_id": 1,
                    "text": "hypotonic",
                    "status": "negated",
                    "hpo_matches": [match | {"assertion_status": "present"}, match],
                }
            ],
            "aggregated_hpo_terms": [],
        },
        request=TextProcessingRequest(text="hypotonic"),
    )
    matches = response.processed_chunks[0].hpo_matches
    assert [m.assertion_status for m in matches] == ["present", None]


@pytest.mark.parametrize(
    ("body", "assertion", "experiencer"),
    [
        ({"text": "her brother has no seizures"}, "negated", "family_history"),
        ({"text": "seizures"}, "affirmed", "proband"),
        ({"text": "She has ataxia. Her mother has seizures."}, "affirmed", "unknown"),
        ({"text": "brother", "detect_query_assertion": False}, None, None),
    ],
)
def test_rest_query_says_whose_finding_the_query_is(
    monkeypatch: pytest.MonkeyPatch,
    body: dict[str, Any],
    assertion: str | None,
    experiencer: str | None,
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.routers import query_router

    class Retriever:
        model_name = "model"

        def detect_index_type(self) -> str:
            return "multi_vector"

        def query_multi_vector(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"hpo_id": "HP:0001250", "label": "Seizure", "similarity": 0.9}]

    async def fake_retriever(_request: Any) -> Retriever:
        return Retriever()

    monkeypatch.setattr(query_router, "get_retriever_for_request", fake_retriever)
    app = FastAPI()
    app.include_router(query_router.router, prefix="/query")
    response = TestClient(app).post("/query/", json=body)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["query_assertion_status"] == assertion
    assert payload["query_experiencer"] == experiencer
    assert payload["results"][0]["hpo_id"] == "HP:0001250"


@pytest.mark.asyncio
async def test_mcp_search_uses_the_reserved_query_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.dependencies as deps
    from api.mcp import service_adapters

    seen: dict[str, Any] = {}

    async def fake_retriever(**_kwargs: Any) -> object:
        return object()

    async def fake_run(_fn: Any, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"results": []}

    monkeypatch.setattr(deps, "get_dense_retriever_dependency", fake_retriever)
    monkeypatch.setattr(tpe, "run_inference_in_thread", fake_run)

    await service_adapters.search_hpo_terms_service(
        text="seizures",
        language="en",
        num_results=3,
        similarity_threshold=0.1,
        include_details=False,
    )
    assert seen["slots"] is tpe.query_slots


def test_importing_the_api_applies_the_configured_log_level() -> None:
    """A dependency that configured root logging first must not win."""
    code = (
        "import logging; logging.basicConfig(level=logging.WARNING); "
        "import api.main; print(logging.getLogger().level)"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code],
        env={**os.environ, "LOG_LEVEL": "INFO"},
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip().splitlines()[-1] == str(logging.INFO)
