"""A search for "no seizures" says that the query is negated."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from api.mcp.facade import create_phentrieve_mcp
from api.mcp.next_commands import after_search
from api.mcp.tools._common import DEFAULT_EXTRACT_NUM_RESULTS
from api.mcp.tools.retrieval import _standard_timeout_seconds

pytestmark = pytest.mark.unit


class _Retriever:
    """Returns one fixed hit and records the text it was asked to embed."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def detect_index_type(self) -> str:
        return "multi_vector"

    def query_multi_vector(self, *, text: str, **_kwargs: Any) -> list[dict[str, Any]]:
        self.queries.append(text)
        return [{"hpo_id": "HP:0001250", "label": "Seizure", "similarity": 0.9}]


def _search(monkeypatch, text: str, **args: Any) -> tuple[dict, _Retriever]:
    retriever = _Retriever()

    async def fake_dependency(**_kwargs: Any) -> _Retriever:
        return retriever

    monkeypatch.setattr(
        "api.dependencies.get_dense_retriever_dependency", fake_dependency
    )
    envelope = asyncio.run(
        create_phentrieve_mcp().call_tool("search_hpo_terms", {"text": text, **args})
    ).structured_content
    assert envelope["success"] is True
    return envelope, retriever


@pytest.mark.parametrize("mode", ["minimal", "compact", "standard", "full"])
@pytest.mark.parametrize(
    "args,expected",
    [
        ({"text": "no seizures"}, "negated"),
        # Too short for language detection, so every language's cues are tried.
        ({"text": "keine Krampfanfälle"}, "negated"),
        ({"text": "keine Krampfanfälle", "language": "de"}, "negated"),
        ({"text": "seizures"}, "affirmed"),
    ],
)
def test_search_reports_the_query_assertion(monkeypatch, mode, args, expected):
    envelope, _ = _search(monkeypatch, response_mode=mode, **args)
    assert envelope["query_assertion_status"] == expected
    assert envelope["results"][0]["hpo_id"] == "HP:0001250"
    hint = envelope["_meta"]["next_commands"][0]
    assert hint["tool"] == "export_phenopacket"
    assert hint["arguments"]["phenotypes"][0]["assertion"] == expected


@pytest.mark.parametrize(
    "text,experiencer",
    [
        ("brother has scoliosis", "family_history"),
        ("her brother has no seizures", "family_history"),
        ("Bruder hat Skoliose", "family_history"),
    ],
)
def test_query_about_a_relative_gets_no_export_step(monkeypatch, text, experiencer):
    envelope, _ = _search(monkeypatch, text)
    assert envelope["query_experiencer"] == experiencer
    assert envelope["results"][0]["hpo_id"] == "HP:0001250"
    tools = [step["tool"] for step in envelope["_meta"]["next_commands"]]
    assert tools == ["get_capabilities"]


def test_query_about_both_persons_leaves_the_person_to_the_client(monkeypatch):
    envelope, _ = _search(monkeypatch, "He has ataxia. His mother has seizures.")
    assert envelope["query_experiencer"] == "unknown"
    [step] = envelope["_meta"]["next_commands"]
    result = asyncio.run(
        create_phentrieve_mcp().call_tool(step["tool"], step["arguments"])
    ).structured_content
    # The placeholder has to be filled in first.
    assert result["error_code"] == "invalid_input"
    assert result["field"] == "phenotypes[0].experiencer"


def test_query_about_the_patient_keeps_its_export_step(monkeypatch):
    envelope, _ = _search(monkeypatch, "child of healthy parents with seizures")
    assert envelope["query_experiencer"] == "proband"
    [step] = envelope["_meta"]["next_commands"]
    assert step["tool"] == "export_phenopacket"
    assert "experiencer" not in step["arguments"]["phenotypes"][0]


def test_failed_experiencer_detection_is_unknown(monkeypatch):
    def broken(*_args: Any):
        raise RuntimeError("no rules")

    monkeypatch.setattr(
        "phentrieve.retrieval.api_helpers.detect_query_experiencer", broken
    )
    envelope, _ = _search(monkeypatch, "seizures")
    assert envelope["query_experiencer"] == "unknown"


def test_failed_detection_is_unknown_not_affirmed(monkeypatch):
    def broken(**_kwargs: Any):
        raise RuntimeError("no rules")

    monkeypatch.setattr(
        "phentrieve.retrieval.api_helpers.detect_query_assertion_multilingual", broken
    )
    envelope, _ = _search(monkeypatch, "no seizures")
    assert envelope["query_assertion_status"] == "unknown"
    phenotype = envelope["_meta"]["next_commands"][0]["arguments"]["phenotypes"][0]
    # The exporter rejects this placeholder until the caller states the polarity.
    assert phenotype["assertion"] == "<affirmed|negated|uncertain>"


def test_single_hit_hint_follows_the_query_assertion():
    hit = [{"hpo_id": "HP:0001250", "label": "Seizure"}]
    hint = after_search(hit, "negated")[0]["arguments"]["phenotypes"][0]
    assert hint["assertion"] == "negated"


def test_llm_tool_fallback_uses_the_standard_tools_candidate_count():
    tools = {
        t.name: t.parameters["properties"]
        for t in asyncio.run(create_phentrieve_mcp().list_tools())
    }
    for name in ("extract_hpo_terms", "extract_hpo_terms_llm"):
        assert (
            tools[name]["num_results_per_chunk"]["default"]
            == DEFAULT_EXTRACT_NUM_RESULTS
        )


@pytest.mark.parametrize("length", [1, 499, 500, 1999, 2000, 4999, 5000, 50_000])
def test_standard_timeout_matches_rest(length):
    from api.routers.text_processing_router import _timeout_seconds

    assert _standard_timeout_seconds("x" * length) == _timeout_seconds(
        length, "standard"
    )
