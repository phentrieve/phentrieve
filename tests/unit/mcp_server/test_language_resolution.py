"""Unit tests for MCP adapter language='auto' resolution (#560)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

import api.config as api_config
import api.dependencies as dependencies
from api.mcp import service_adapters

pytestmark = pytest.mark.unit

GERMAN_NOTE = (
    "Der Patient zeigt rezidivierende Krampfanfaelle und ausgepraegte Hypotonie."
)


@pytest.mark.parametrize("language_arg", ["auto", "AUTO", None, ""])
def test_extract_hpo_terms_service_resolves_auto_language(
    language_arg: str | None,
) -> None:
    captured: dict[str, Any] = {}

    def fake_service(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    service_adapters.extract_hpo_terms_service(
        text=GERMAN_NOTE,
        language=language_arg,
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        service=fake_service,
    )

    assert captured["language"] == "de"
    assert captured["language"] != "auto"


def test_extract_hpo_terms_llm_service_never_passes_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development", raising=False)
    captured: dict[str, Any] = {}

    def fake_service(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    service_adapters.extract_hpo_terms_llm_service(
        text=GERMAN_NOTE,
        language="auto",
        include_details=True,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        llm_mode="two_phase",
        llm_internal_mode="whole_document_grounded",
        allow_standard_fallback=False,
        service=fake_service,
    )

    assert captured["language"] == "de"
    assert captured["assertion_config"]["language"] == "de"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "language_arg", "expected_lang"),
    [
        ("seizures", None, "en"),
        ("seizures", "auto", "en"),
        (GERMAN_NOTE, "auto", "de"),
        (GERMAN_NOTE, "fr", "fr"),
    ],
)
async def test_search_hpo_terms_service_resolves_language(
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    language_arg: str | None,
    expected_lang: str,
) -> None:
    captured: dict[str, Any] = {}
    retriever = MagicMock()

    async def fake_get_dense_retriever_dependency(**_kwargs: Any) -> MagicMock:
        return retriever

    def fake_execute_hpo_retrieval_for_api(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"results": []}

    monkeypatch.setattr(
        dependencies,
        "get_dense_retriever_dependency",
        fake_get_dense_retriever_dependency,
    )
    monkeypatch.setattr(
        service_adapters,
        "execute_hpo_retrieval_for_api",
        fake_execute_hpo_retrieval_for_api,
    )

    await service_adapters.search_hpo_terms_service(
        text=query,
        language=language_arg,
        num_results=5,
        similarity_threshold=0.3,
        include_details=False,
    )

    assert captured["language"] == expected_lang
    assert captured["language"] != "auto"


def test_chunk_text_service_resolves_auto_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakePipeline:
        def __init__(self, **kwargs: Any) -> None:
            captured["language"] = kwargs["language"]

        def process(
            self, text: str, include_positions: bool = False
        ) -> list[dict[str, Any]]:
            return [{"text": text, "start_char": 0, "end_char": len(text)}]

    monkeypatch.setattr(service_adapters, "TextProcessingPipeline", _FakePipeline)

    service_adapters.chunk_text_service(
        text=GERMAN_NOTE,
        language="auto",
        strategy="simple",
    )

    assert captured["language"] == "de"
    assert captured["language"] != "auto"
