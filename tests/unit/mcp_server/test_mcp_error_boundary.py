"""Server faults are not blamed on the caller, and leave a trace in the logs that
never carries message text (which can hold clinical text)."""

from __future__ import annotations

import asyncio
import logging

import pytest
from pydantic import BaseModel, ValidationError

from api.error_logging import describe_exception
from api.mcp.envelope import (
    McpToolError,
    get_recent_errors,
    recovery_action_for,
    retryable_for,
    run_mcp_tool,
)
from api.mcp.service_adapters import extract_hpo_terms_llm_service

pytestmark = pytest.mark.unit

NOTE = "Patient Jane Doe has seizures"


def _run_raising(exc: BaseException) -> dict:
    async def call():
        raise exc

    return asyncio.run(run_mcp_tool("extract_hpo_terms", call)).structured_content


def _pydantic_error() -> ValidationError:
    class LlmAnswer(BaseModel):
        category: int

    with pytest.raises(ValidationError) as info:
        LlmAnswer(category=NOTE)
    return info.value


@pytest.mark.parametrize(
    "exc",
    [
        ValueError(f"matmul: shape mismatch for {NOTE}"),
        KeyError("embedding_dim"),
        RuntimeError("chroma: collection corrupted"),
        _pydantic_error(),
    ],
    ids=["value_error", "key_error", "runtime_error", "pydantic_error"],
)
def test_server_fault_is_internal_and_logged_without_its_message(exc, caplog):
    with caplog.at_level(logging.INFO, logger="phentrieve.mcp"):
        envelope = _run_raising(exc)

    assert envelope["error_code"] == "internal"
    assert envelope["retryable"] is False
    assert str(exc) not in envelope["message"]
    # Rendered message, not extras: the default formatter does not print extras.
    failed = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(failed) == 1
    assert type(exc).__name__ in failed[0]
    assert "test_mcp_error_boundary.py" in failed[0]
    assert envelope["_meta"]["request_id"] in failed[0]
    assert "Jane" not in caplog.text and "corrupted" not in caplog.text
    assert get_recent_errors()[-1]["error_type"] == type(exc).__name__


def test_typed_input_error_keeps_its_message():
    envelope = _run_raising(McpToolError("invalid_input", "term1_id is empty."))
    assert envelope["error_code"] == "invalid_input"
    assert envelope["message"] == "term1_id is empty."


def test_a_non_retryable_error_does_not_advise_a_retry():
    for code in ("invalid_input", "not_found", "ambiguous_query", "internal"):
        assert not retryable_for(code)
        assert recovery_action_for(code) != "retry_backoff"


def test_describe_exception_follows_causes_without_messages():
    try:
        try:
            raise KeyError(NOTE)
        except KeyError as inner:
            raise RuntimeError(NOTE) from inner
    except RuntimeError as exc:
        described = describe_exception(exc)
    assert described.startswith("RuntimeError at [")
    assert "caused by KeyError at [" in described
    assert "Jane" not in described


def _extract_llm(service, *, allow_standard_fallback: bool):
    return extract_hpo_terms_llm_service(
        text=NOTE,
        language="en",
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=3,
        chunk_retrieval_threshold=0.5,
        llm_mode="two_phase",
        llm_internal_mode="whole_document_grounded",
        allow_standard_fallback=allow_standard_fallback,
        service=service,
    )


def test_llm_fallback_logs_why_it_fell_back(caplog):
    def service(**kwargs):
        if kwargs["extraction_backend"] == "llm":
            raise RuntimeError(f"provider said: {NOTE}")
        return {"meta": {}}

    with caplog.at_level(logging.WARNING, logger="phentrieve.mcp"):
        out = _extract_llm(service, allow_standard_fallback=True)
    assert out["meta"]["fallback_reason"] == "llm_backend_error"
    assert "mcp_llm_fallback_to_standard" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "Jane" not in caplog.text


def test_unsplittable_text_is_still_an_input_error():
    """The one library ValueError on this path that the caller can fix."""
    from phentrieve.llm.preprocessing import GroundedChunk, build_extraction_groups

    class Provider:
        def count_tokens(self, **_kwargs):
            return {"total_tokens": 10_000}

    def service(**_kwargs):
        build_extraction_groups(
            grounded_chunks=[
                GroundedChunk(
                    chunk_id=1,
                    text=NOTE,
                    start_char=0,
                    end_char=len(NOTE),
                    status="affirmed",
                )
            ],
            provider=Provider(),
            system_prompt="",
            max_prompt_tokens=100,
        )

    with pytest.raises(McpToolError) as info:
        _extract_llm(service, allow_standard_fallback=False)
    assert info.value.error_code == "invalid_input"
    assert info.value.details == {"field": "text"}


@pytest.mark.parametrize("arguments", [{"text": [NOTE]}, {"text": "x", NOTE: 1}, NOTE])
def test_rejected_arguments_are_not_logged(caplog, monkeypatch, arguments):
    """FastMCP quotes them in its own warning."""
    from starlette.testclient import TestClient

    from api.mcp.facade import create_phentrieve_mcp
    from api.mcp.server import build_mcp_asgi

    monkeypatch.setattr(logging.getLogger("fastmcp"), "propagate", True)
    caplog.set_level(logging.DEBUG)
    with TestClient(build_mcp_asgi(create_phentrieve_mcp())) as client:
        response = client.post(
            "/mcp",
            headers={"accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "search_hpo_terms", "arguments": arguments},
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert "error" in body or body["result"]["isError"] is True
    # The MCP SDK answers arguments that are no object itself, without a log record.
    assert "mcp_arg_error" in caplog.text or arguments == NOTE
    assert "Jane" not in caplog.text
