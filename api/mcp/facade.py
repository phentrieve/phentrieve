"""MCP facade for Phentrieve (Streamable HTTP, FastMCP v3).

``create_phentrieve_mcp`` assembles a FastMCP server with the eight read-only
Phentrieve tools, the ``phentrieve://`` resources, the research prompts, and the
argument-validation middleware. Tools reuse the ``phentrieve.*`` service layer
directly via api.mcp.service_adapters; the envelope/_meta and error handling are
provided by api.mcp.envelope.run_mcp_tool.
"""

from __future__ import annotations

import logging

from fastmcp import FastMCP

from api.mcp.config import settings
from api.mcp.middleware import ArgValidationMiddleware
from api.mcp.prompts import (
    annotate_research_text_prompt,
    extract_research_case_phenotypes_prompt,
    review_hpo_research_annotations_prompt,
)
from api.mcp.resources import SERVER_INSTRUCTIONS, register_resources
from api.mcp.tools import (
    register_discovery_tools,
    register_phenopacket_tools,
    register_retrieval_tools,
    register_similarity_tools,
)
from api.version import get_api_version

logger = logging.getLogger("phentrieve.mcp")


async def _warmup_retriever() -> None:
    """Load the embedding model + vector index into the process cache."""
    from api.dependencies import get_dense_retriever_dependency
    from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR

    await get_dense_retriever_dependency(
        sbert_model_name_for_retriever=DEFAULT_MODEL,
        multi_vector=DEFAULT_MULTI_VECTOR,
    )


async def warmup() -> None:
    """Best-effort warmup so the first diagnostics/extract call is warm (defect D9).

    Loads the embedding model and vector index ahead of the first request. Any
    failure is logged and swallowed -- warmup must never prevent the server from
    starting.
    """
    try:
        await _warmup_retriever()
        logger.info("MCP warmup complete: embedding model + vector index loaded.")
    except Exception as exc:  # noqa: BLE001 - warmup is strictly best-effort
        logger.warning("MCP warmup skipped (%s): first call will load lazily.", exc)


def _keep_rejected_values_out_of_logs(record: logging.LogRecord) -> bool:
    """Log filter: FastMCP and the MCP SDK quote the arguments of a rejected call."""
    message = str(record.msg)
    if message.startswith("Invalid arguments for tool"):
        return False  # ArgValidationMiddleware logs the same call without values
    if message.startswith(("Failed to validate", "Message that failed validation")):
        record.msg, record.args = message.partition(":")[0], ()
    return True


def create_phentrieve_mcp() -> FastMCP:
    """Build the Phentrieve FastMCP server (tools, resources, prompts, middleware)."""
    # The SDK logs on the root logger. addFilter ignores a filter that is present.
    for log in (logging.getLogger("fastmcp.server.server"), logging.getLogger()):
        log.addFilter(_keep_rejected_values_out_of_logs)
    mcp = FastMCP(
        name=settings.name,
        version=get_api_version(),
        instructions=SERVER_INSTRUCTIONS,
        mask_error_details=True,
    )

    register_retrieval_tools(mcp)
    register_similarity_tools(mcp)
    register_phenopacket_tools(mcp)
    register_discovery_tools(mcp)
    register_resources(mcp)
    _register_prompts(mcp)
    _register_health(mcp)
    mcp.add_middleware(ArgValidationMiddleware())

    return mcp


def _register_health(mcp: FastMCP) -> None:
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "phentrieve",
                "version": get_api_version(),
                "transport": "streamable-http-stateless",
            }
        )


def _register_prompts(mcp: FastMCP) -> None:
    @mcp.prompt(name="annotate_research_text", title="Annotate Research Text")
    def annotate_research_text(language: str = "en") -> str:
        return annotate_research_text_prompt(language=language)

    @mcp.prompt(
        name="review_hpo_research_annotations",
        title="Review HPO Research Annotations",
    )
    def review_hpo_research_annotations() -> str:
        return review_hpo_research_annotations_prompt()

    @mcp.prompt(
        name="extract_research_case_phenotypes",
        title="Extract Research Case Phenotypes",
    )
    def extract_research_case_phenotypes(language: str = "en") -> str:
        return extract_research_case_phenotypes_prompt(language=language)
