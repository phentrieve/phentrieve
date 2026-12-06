"""Unit tests for research-use acknowledgement parity in hosted mode."""

from __future__ import annotations

import pytest

import api.config as api_config
from api.mcp.envelope import McpToolError
from api.mcp.tools._common import require_research_ack


def test_ack_required_in_hosted_mode(monkeypatch):
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_HOSTED_MODE", True, raising=False
    )
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_REQUIRE_RESEARCH_ACK", False, raising=False
    )
    with pytest.raises(McpToolError) as ei:
        require_research_ack(acknowledged=False)
    assert ei.value.error_code == "invalid_input"
    assert ei.value.details.get("field") == "research_use_acknowledged"


def test_ack_satisfied(monkeypatch):
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_HOSTED_MODE", True, raising=False
    )
    require_research_ack(acknowledged=True)  # no raise


def test_ack_required_via_require_research_ack_flag(monkeypatch):
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_HOSTED_MODE", False, raising=False
    )
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_REQUIRE_RESEARCH_ACK", True, raising=False
    )
    with pytest.raises(McpToolError):
        require_research_ack(acknowledged=False)


def test_ack_not_required_when_unconfigured(monkeypatch):
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_HOSTED_MODE", False, raising=False
    )
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_REQUIRE_RESEARCH_ACK", False, raising=False
    )
    require_research_ack(acknowledged=False)  # no raise


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("search_hpo_terms", {"text": "seizures"}),
        ("extract_hpo_terms", {"text": "Patient has seizures."}),
        ("extract_hpo_terms_llm", {"text": "Patient has seizures."}),
        ("chunk_text", {"text": "Patient has seizures.", "strategy": "simple"}),
        (
            "export_phenopacket",
            {
                "case_id": "CASE-1",
                "phenotypes": [
                    {
                        "hpo_id": "HP:0001250",
                        "label": "Seizure",
                        "assertion": "affirmed",
                    }
                ],
            },
        ),
    ],
)
def test_all_five_data_tools_require_research_ack_in_hosted_mode(
    monkeypatch, tool_name, args
):
    """M2: hosted-mode research_use_acknowledged parity across all 5 tools."""
    import asyncio

    from api.mcp.facade import create_phentrieve_mcp

    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_HOSTED_MODE", True, raising=False
    )
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_REQUIRE_RESEARCH_ACK", False, raising=False
    )

    mcp = create_phentrieve_mcp()
    res = asyncio.run(mcp.call_tool(tool_name, args))
    assert res.is_error is True
    env = res.structured_content
    assert env["success"] is False
    assert env["error_code"] == "invalid_input"
    assert env["field"] == "research_use_acknowledged"
    assert "this tool" in env["message"]
