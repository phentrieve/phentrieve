"""Clients cannot make the server load arbitrary benchmark models."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api.config as api_config
from api import dependencies
from api.schemas.text_processing_schemas import TextProcessingRequest
from api.services import text_processing_context
from phentrieve.config import DEFAULT_MODEL
from phentrieve.retrieval import model_policy

pytestmark = pytest.mark.unit

OTHER = "org/other-model"
THIRD = "org/third-model"


@pytest.fixture
def loads(monkeypatch):
    """Three allowlisted models; record which ones would be loaded."""
    monkeypatch.setattr(model_policy, "BENCHMARK_MODELS", [DEFAULT_MODEL, OTHER, THIRD])
    get_model = AsyncMock(return_value=MagicMock())
    monkeypatch.setattr(
        text_processing_context, "get_sbert_model_dependency", get_model
    )
    monkeypatch.setattr(
        text_processing_context,
        "get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(text_processing_context, "TextProcessingPipeline", MagicMock())
    return lambda: [c.kwargs["model_name_requested"] for c in get_model.await_args_list]


async def _prepare(**fields):
    return await text_processing_context.prepare_standard_text_processing_context(
        TextProcessingRequest(text="Seizures.", language="en", **fields)
    )


@pytest.mark.asyncio
async def test_semantic_model_without_an_index_is_not_loaded(loads):
    with pytest.raises(HTTPException) as exc_info:
        await _prepare(semantic_model_name=OTHER)
    assert exc_info.value.status_code == 400
    assert "semantic_model_name" in exc_info.value.detail
    assert loads() == []


@pytest.mark.asyncio
async def test_served_and_retrieval_models_remain_selectable(loads, monkeypatch):
    # What the frontend sends: one selected model for both purposes.
    await _prepare(retrieval_model_name=OTHER, semantic_model_name=OTHER)
    # The default model is always loaded anyway.
    await _prepare(retrieval_model_name=OTHER, semantic_model_name=DEFAULT_MODEL)
    # Strategies that need no semantic model never load it.
    await _prepare(semantic_model_name=THIRD, chunking_strategy="simple")
    assert loads() == [OTHER, OTHER, DEFAULT_MODEL, DEFAULT_MODEL]

    monkeypatch.setattr(api_config, "PHENTRIEVE_SERVING_MODELS", (OTHER,))
    await _prepare(semantic_model_name=OTHER)
    assert loads()[-1] == OTHER


@pytest.mark.asyncio
async def test_serving_list_limits_retrieval_models(loads, monkeypatch):
    monkeypatch.setattr(api_config, "PHENTRIEVE_SERVING_MODELS", (OTHER,))
    with pytest.raises(HTTPException) as exc_info:
        await _prepare(retrieval_model_name=THIRD)
    assert exc_info.value.status_code == 400
    with pytest.raises(HTTPException) as exc_info:
        await dependencies.get_dense_retriever_dependency(THIRD)
    assert exc_info.value.status_code == 400

    assert dependencies.resolve_serving_model_policy(None).model_name == DEFAULT_MODEL
    assert dependencies.resolve_serving_model_policy(OTHER).model_name == OTHER
    # The serving list narrows the allowlist; it cannot extend it.
    monkeypatch.setattr(api_config, "PHENTRIEVE_SERVING_MODELS", ("evil/model",))
    with pytest.raises(ValueError, match="Unsupported retrieval model"):
        dependencies.resolve_serving_model_policy("evil/model")


def test_info_lists_only_served_models(monkeypatch):
    from api.main import create_app
    from phentrieve import config as phentrieve_config

    monkeypatch.setattr(
        phentrieve_config, "BENCHMARK_MODELS", [DEFAULT_MODEL, OTHER, THIRD]
    )
    client = TestClient(create_app())

    def listed():
        models = client.get("/api/v1/info").json()["available_embedding_models"]
        return [model["id"] for model in models]

    assert listed() == [DEFAULT_MODEL, OTHER, THIRD]
    monkeypatch.setattr(api_config, "PHENTRIEVE_SERVING_MODELS", (OTHER,))
    assert listed() == [DEFAULT_MODEL, OTHER]
