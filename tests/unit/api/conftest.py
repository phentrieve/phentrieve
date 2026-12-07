"""Shared fixtures for API unit tests."""

from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture(autouse=True)
def _stub_lifespan_model_preload(request, monkeypatch):
    """Avoid loading real BioLORD + ChromaDB on every TestClient lifespan in unit tests.

    Tests that specifically exercise lifespan model/index preloading opt out with
    ``@pytest.mark.real_lifespan``.
    """
    if request.node.get_closest_marker("real_lifespan") is not None:
        return
    monkeypatch.setattr(
        "api.main.get_sbert_model_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        "api.main.get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        "api.routers.text_processing_router.public_llm_configured",
        lambda: True,
    )
