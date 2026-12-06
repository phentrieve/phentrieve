"""Functional tests calling tools through the assembled server.

Covers lightweight tools that need no embedding model / vector index:
get_capabilities, diagnostics, chunk_text, and compare (ontology data),
plus the argument-validation middleware and response_mode behaviour.
"""

from __future__ import annotations

import asyncio

import pytest

from api.mcp.facade import create_phentrieve_mcp
from phentrieve.evaluation.metrics import load_hpo_graph_data
from tests.unit.tiny_hpo_db import use_hpo_data_dir, write_tiny_hpo_db


def _ontology_terms_available(*term_ids: str) -> bool:
    """True when the prepared HPO graph contains the given terms.

    ``load_hpo_graph_data`` returns empty dicts when the SQLite graph is absent
    (e.g. the fast CI matrix, which does not run ``phentrieve data prepare``),
    so the real ontology-similarity path cannot be exercised there. Tests that
    need it are skipped rather than reported as failures.
    """
    try:
        _ancestors, depths = load_hpo_graph_data()
    except Exception:
        return False
    return all(term_id in depths for term_id in term_ids)


requires_compare_ontology = pytest.mark.skipif(
    not _ontology_terms_available("HP:0001250", "HP:0002133"),
    reason="HPO ontology graph unavailable; run `phentrieve data prepare`",
)


def _call(tool: str, args: dict) -> dict:
    mcp = create_phentrieve_mcp()
    result = asyncio.run(mcp.call_tool(tool, args))
    sc = result.structured_content
    return {**sc.get("result", {}), **sc}  # payload keys from the `result` frame


def _meta_invariants(data: dict) -> None:
    meta = data["_meta"]
    assert meta["tool"]
    assert meta["request_id"]
    assert meta["unsafe_for_clinical_use"] is True
    assert meta["capabilities_version"].startswith("sha256:")


def test_get_capabilities_success_envelope():
    data = _call("get_capabilities", {})
    assert data["success"] is True
    assert data["server"] == "phentrieve"
    assert data["capabilities_version"].startswith("sha256:")
    _meta_invariants(data)


def test_diagnostics_reports_subsystems():
    data = _call("get_diagnostics", {})
    assert data["success"] is True
    assert "ontology_data" in data["subsystems"]
    assert "recent_errors" in data
    _meta_invariants(data)


def test_chunk_text_returns_chunks_and_next_commands():
    data = _call(
        "chunk_text",
        {"text": "First finding. Second finding. Third finding.", "strategy": "simple"},
    )
    assert data["success"] is True
    assert data["chunk_count"] >= 1
    assert data["chunks"][0]["chunk_id"] == 1
    assert data["_meta"]["next_commands"]
    _meta_invariants(data)


def test_arg_validation_middleware_unknown_arg():
    data = _call("get_capabilities", {"nope": 1})
    assert data["success"] is False
    assert data["error_code"] == "invalid_input"
    assert data["field"] == "nope"


def test_arg_alias_normalization_disclosed():
    import json

    # 'sections' is an alias for 'details' on get_capabilities
    mcp = create_phentrieve_mcp()
    result = asyncio.run(
        mcp.call_tool("get_capabilities", {"sections": ["sample_calls"]})
    )
    sc = result.structured_content
    data = {**sc.get("result", {}), **sc}
    assert data["success"] is True
    assert "sample_calls" in data
    assert data["_meta"]["argument_aliases_applied"] == [["sections", "details"]]
    # M5: text content mirrors structured_content with argument_aliases_applied.
    text_payload = json.loads(result.content[0].text)
    assert text_payload["_meta"]["argument_aliases_applied"] == [
        ["sections", "details"]
    ]


@requires_compare_ontology
def test_compare_real_similarity():
    data = _call(
        "compare_hpo_terms",
        {"term1_id": "HP:0001250", "term2_id": "HP:0002133"},
    )
    assert data["success"] is True
    assert 0.0 <= data["similarity_score"] <= 1.0
    assert data["_meta"]["next_commands"]


def test_compare_not_found_envelope(tmp_path, monkeypatch):
    # Use a tiny prepared ontology so "not found" is tested independently of
    # whether `phentrieve data prepare` has run (missing data is now reported
    # as temporarily_unavailable, not not_found).
    use_hpo_data_dir(monkeypatch, tmp_path / "data")
    write_tiny_hpo_db(tmp_path / "data")
    try:
        data = _call(
            "compare_hpo_terms",
            {"term1_id": "HP:0000001", "term2_id": "HP:9999999"},
        )
    finally:
        load_hpo_graph_data.cache_clear()
    assert data["success"] is False
    assert data["error_code"] == "not_found"
    assert data["retryable"] is False
    # D4: resolve the bogus id via search, not reformulate (no free text here).
    assert data["recovery_action"] == "resolve_identifier"
    next_tools = {c["tool"] for c in data["_meta"]["next_commands"]}
    assert "search_hpo_terms" in next_tools


def test_compare_missing_ontology_is_temporarily_unavailable(tmp_path, monkeypatch):
    use_hpo_data_dir(monkeypatch, tmp_path / "data")
    try:
        data = _call(
            "compare_hpo_terms",
            {"term1_id": "HP:0001250", "term2_id": "HP:0002133"},
        )
    finally:
        load_hpo_graph_data.cache_clear()
    assert data["success"] is False
    assert data["error_code"] == "upstream_unavailable"
    assert data["retryable"] is True


@requires_compare_ontology
def test_compare_standard_mode_includes_citation():
    data = _call(
        "compare_hpo_terms",
        {
            "term1_id": "HP:0001250",
            "term2_id": "HP:0002133",
            "response_mode": "standard",
        },
    )
    assert "recommended_citation" in data["_meta"]
    assert data["_meta"]["response_mode"] == "standard"


def test_export_at_minimal_returns_whole_packet_without_json_blob():
    """R1: export_phenopacket at minimal must still return the complete
    phenopacket object (the tool's sole product) and only drop the redundant
    phenopacket_json string -- not an empty packet."""
    data = _call(
        "export_phenopacket",
        {
            "case_id": "CASE-9",
            "phenotypes": [
                {"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "affirmed"}
            ],
            "include_annotation_sidecar": False,
            "response_mode": "minimal",
        },
    )
    assert data["success"] is True
    assert data["phenopacket"]["id"] == "CASE-9"
    assert data["phenopacket"]["phenotypicFeatures"]  # non-empty, whole document
    assert "phenopacket_json" not in data  # redundant blob gated out at minimal


def test_invalid_response_mode_is_rejected():
    # Literal type -> middleware validation_failed before the body runs.
    data = _call("chunk_text", {"text": "x", "response_mode": "verbose"})
    assert data["success"] is False
    assert data["error_code"] == "invalid_input"
    assert data["field"] == "response_mode"


def test_bad_hpo_id_pattern_rejected():
    data = _call(
        "compare_hpo_terms",
        {"term1_id": "not-an-id", "term2_id": "HP:0001250"},
    )
    assert data["success"] is False
    assert data["error_code"] == "invalid_input"


def test_minimal_mode_smoke_chunk_export_extract_search(monkeypatch):
    """M1: minimal mode preserves core outputs & safety flags across tools."""
    # 1. chunk_text keeps chunk text at minimal.
    chunk_data = _call(
        "chunk_text",
        {
            "text": "Seizures noted.",
            "strategy": "simple",
            "response_mode": "minimal",
        },
    )
    assert chunk_data["success"] is True
    assert chunk_data["chunks"][0]["text"] == "Seizures noted."

    # 2. export_phenopacket keeps annotation_sidecar whole at minimal.
    export_data = _call(
        "export_phenopacket",
        {
            "case_id": "CASE-MIN",
            "phenotypes": [
                {"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "affirmed"}
            ],
            "include_annotation_sidecar": True,
            "response_mode": "minimal",
        },
    )
    assert export_data["success"] is True
    assert export_data["annotation_sidecar"]["annotations"]

    # 3. extract_hpo_terms keeps meta, safety flags, and shaped hpo_matches.
    async def fake_retriever(**_kwargs):
        return object()

    monkeypatch.setattr(
        "api.dependencies.get_dense_retriever_dependency", fake_retriever
    )
    monkeypatch.setattr(
        "api.mcp.tools.retrieval.extract_hpo_terms_service",
        lambda **_kwargs: {
            "meta": {"extraction_backend": "standard"},
            "processed_chunks": [
                {
                    "chunk_id": 1,
                    "text": "No seizures.",
                    "status": "negated",
                    "hpo_matches": [
                        {"id": "HP:0001250", "name": "Seizure", "score": 0.9}
                    ],
                }
            ],
            "aggregated_hpo_terms": [
                {
                    "id": "HP:0001250",
                    "name": "Seizure",
                    "score": 0.9,
                    "status": "negated",
                    "experiencer": "proband",
                    "temporality": "current",
                    "excluded": True,
                    "evidence_count": 1,
                    "source_chunk_ids": [1],
                }
            ],
        },
    )
    extract_data = _call(
        "extract_hpo_terms",
        {"text": "No seizures.", "response_mode": "minimal"},
    )
    assert extract_data["success"] is True
    assert extract_data["meta"] == {"extraction_backend": "standard"}
    term = extract_data["aggregated_hpo_terms"][0]
    assert term["excluded"] is True
    assert term["experiencer"] == "proband"
    assert term["temporality"] == "current"
    assert extract_data["processed_chunks"][0]["hpo_matches"][0]["hpo_id"] == (
        "HP:0001250"
    )

    # 4. search_hpo_terms keeps confidence_band at minimal.
    async def fake_search(**_kwargs):
        return {
            "results": [
                {
                    "hpo_id": "HP:0001250",
                    "label": "Seizure",
                    "similarity": 0.92,
                }
            ]
        }

    monkeypatch.setattr("api.mcp.tools.retrieval.search_hpo_terms_service", fake_search)
    search_data = _call(
        "search_hpo_terms",
        {"text": "seizures", "response_mode": "minimal"},
    )
    assert search_data["success"] is True
    assert search_data["results"][0]["confidence_band"] == "high"


@pytest.mark.parametrize("tool_name", ["extract_hpo_terms", "extract_hpo_terms_llm"])
def test_extract_full_mode_gracefully_truncates_over_256kib(monkeypatch, tool_name):
    """M7: full-mode extract payloads >256 KiB are trimmed instead of failing."""
    huge_chunks = [
        {
            "chunk_id": i + 1,
            "text": "x" * 2000,
            "status": "present",
            "hpo_matches": [{"id": "HP:0001250", "name": "Seizure", "score": 0.9}],
        }
        for i in range(160)
    ]
    payload = {
        "meta": {"extraction_backend": "standard"},
        "processed_chunks": huge_chunks,
        "aggregated_hpo_terms": [
            {
                "id": "HP:0001250",
                "name": "Seizure",
                "score": 0.9,
                "status": "present",
                "evidence_count": 1,
                "source_chunk_ids": [1],
            }
        ],
    }

    async def fake_retriever(**_kwargs):
        return object()

    monkeypatch.setattr(
        "api.dependencies.get_dense_retriever_dependency", fake_retriever
    )
    target = (
        "api.mcp.tools.retrieval.extract_hpo_terms_llm_service"
        if tool_name == "extract_hpo_terms_llm"
        else "api.mcp.tools.retrieval.extract_hpo_terms_service"
    )
    monkeypatch.setattr(target, lambda **_kwargs: payload)

    data = _call(
        tool_name,
        {"text": "Seizures.", "response_mode": "full"},
    )
    assert data["success"] is True
    assert data["aggregated_hpo_terms"][0]["hpo_id"] == "HP:0001250"
    assert len(data["processed_chunks"]) < 160
    assert data["_meta"]["processed_chunks_truncated"]["total"] == 160


def test_get_capabilities_rejects_invalid_detail_section():
    """M11: _Details Literal rejects bogus section names at schema validation."""
    data = _call("get_capabilities", {"details": ["models"]})
    assert data["success"] is False
    assert data["error_code"] == "invalid_input"


def test_cli_mcp_info_renders_tools_from_build_capabilities(capsys):
    """M12: phentrieve mcp info builds its table from build_capabilities()."""
    from phentrieve.cli.mcp_commands import mcp_info

    mcp_info()
    out = capsys.readouterr().out
    assert "search_hpo_terms" in out
    assert "get_diagnostics" in out
    assert "/mcp" in out


def test_chunk_text_model_strategy_loads_sbert_dependency_and_passes_timeout(
    monkeypatch,
):
    """M3 & M7: model-dependent chunk_text resolves SBERT dependency & sets timeout."""
    from api import dependencies
    from api.services import text_processing_execution

    fake_model = object()
    captured: dict[str, object] = {}

    async def fake_sbert(**kwargs):
        captured["sbert_kwargs"] = kwargs
        return fake_model

    async def fake_run(fn, **kwargs):
        captured["timeout_seconds"] = kwargs.get("timeout_seconds")
        return fn()

    def fake_chunk_service(**kwargs):
        captured["service_kwargs"] = kwargs
        return {
            "chunks": [{"chunk_id": 1, "text": "hi", "start_char": 0, "end_char": 2}],
            "chunk_count": 1,
        }

    monkeypatch.setattr(dependencies, "get_sbert_model_dependency", fake_sbert)
    monkeypatch.setattr(text_processing_execution, "run_inference_in_thread", fake_run)
    monkeypatch.setattr(
        "api.mcp.tools.retrieval.chunk_text_service", fake_chunk_service
    )

    data = _call("chunk_text", {"text": "x" * 600, "strategy": "sliding_window"})
    assert data["success"] is True
    assert captured["timeout_seconds"] == 60.0
    assert captured["service_kwargs"]["sbert_model"] is fake_model


def test_chunk_text_full_mode_gracefully_truncates_over_256kib(monkeypatch):
    """chunk_text in full mode enforces the 256 KiB ceiling via enforce_budget."""
    huge_chunks = [
        {"chunk_id": i + 1, "text": "x" * 2000, "start_char": 0, "end_char": 2000}
        for i in range(160)
    ]
    monkeypatch.setattr(
        "api.mcp.tools.retrieval.chunk_text_service",
        lambda **_kwargs: {
            "chunks": huge_chunks,
            "chunk_count": len(huge_chunks),
            "strategy": "simple",
        },
    )

    data = _call(
        "chunk_text",
        {"text": "Seizures.", "strategy": "simple", "response_mode": "full"},
    )
    assert data["success"] is True
    assert 0 < len(data["chunks"]) < 160
    assert data["_meta"]["truncated"] == {
        "field": "chunks",
        "returned": len(data["chunks"]),
        "total": 160,
    }
