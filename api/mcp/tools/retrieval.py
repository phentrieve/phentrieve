"""Retrieval and extraction tools: search, extract (standard + LLM), chunk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

import anyio
from fastmcp.tools import ToolResult
from pydantic import Field

from api.mcp.annotations import READ_ONLY_OPEN_WORLD
from api.mcp.confidence import annotate_search_confidence
from api.mcp.envelope import McpErrorContext, run_mcp_tool
from api.mcp.next_commands import after_chunk, after_extract, after_search
from api.mcp.projection import project_extract_payload
from api.mcp.resources import recommended_citation
from api.mcp.schemas import CHUNK_SCHEMA, EXTRACT_SCHEMA, SEARCH_SCHEMA
from api.mcp.service_adapters import (
    chunk_text_service,
    extract_hpo_terms_llm_service,
    extract_hpo_terms_service,
    search_hpo_terms_service,
)
from api.mcp.shaping import apply_response_mode, enforce_budget, resolve_mode
from api.mcp.tools._common import (
    DEFAULT_EXTRACT_NUM_RESULTS,
    ChunkRetrievalThreshold,
    ChunkStrategy,
    IncludeChunkPositions,
    IncludeDetails,
    IncludeUnmatchedChunks,
    LanguageArg,
    NumResults,
    NumResultsPerChunk,
    ResearchAck,
    ResponseMode,
    SimilarityThreshold,
    TextArg,
    require_research_ack,
)
from api.services import text_processing_execution
from phentrieve.config import (
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_NUM_RESULTS,
    MIN_SIMILARITY_THRESHOLD,
)
from phentrieve.llm.pipeline_trace import incomplete_extraction_signal

if TYPE_CHECKING:
    from fastmcp import FastMCP


# Detail fields that include_details=True keeps even at compact verbosity (M5).
_DETAIL_KEEP = ("definition", "synonyms")


def _detail_keep(include_details: bool) -> tuple[str, ...]:
    return _DETAIL_KEEP if include_details else ()


def _maybe_citation(meta: dict[str, Any], mode: str) -> None:
    # Emit in every response mode (incl. minimal/compact). It is one line and the
    # attribution/safety contract must hold regardless of verbosity (safety fix).
    meta["recommended_citation"] = recommended_citation()


def register_retrieval_tools(mcp: FastMCP) -> None:
    """Register search, extract, extract_llm, and chunk tools."""

    @mcp.tool(
        name="search_hpo_terms",
        title="Search HPO Terms",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=SEARCH_SCHEMA,
        description=(
            "Map a short research phenotype phrase to ranked HPO candidates by "
            "dense retrieval. Use for single phrases, not documents. Each hit "
            "carries a confidence_band (high>=0.7, moderate>=0.4, else low) and "
            "the response sets no_high_confidence_match=true when the top hit is "
            "below 0.7, so a nearest-neighbour match for out-of-domain text is not "
            "mistaken for a real one. Research use only; not for diagnosis, "
            "treatment, triage, patient management, or clinical decision support. "
            "Signature: search_hpo_terms(text, language=, num_results=, "
            "similarity_threshold=, include_details=, response_mode=)."
        ),
    )
    async def search_hpo_terms(
        text: TextArg,
        language: LanguageArg = None,
        num_results: NumResults = DEFAULT_NUM_RESULTS,
        similarity_threshold: SimilarityThreshold = MIN_SIMILARITY_THRESHOLD,
        include_details: IncludeDetails = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            raw = await search_hpo_terms_service(
                text=text,
                language=language,
                num_results=num_results,
                similarity_threshold=similarity_threshold,
                include_details=include_details,
            )
            # Signal low confidence so a caller does not treat a nearest-neighbour
            # hit for gibberish as a real match (defect D6). Computed over the full
            # result set before token-budget truncation.
            raw = annotate_search_confidence(raw, score_key="similarity")
            shaped = apply_response_mode(
                raw, mode, keep_detail_fields=_detail_keep(include_details)
            )
            shaped, trunc = enforce_budget(shaped, mode, list_field="results")
            meta: dict[str, Any] = {
                "next_commands": after_search(shaped.get("results", []))
            }
            if trunc:
                meta["truncated"] = trunc
            _maybe_citation(meta, mode)
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "search_hpo_terms",
            call,
            response_mode=mode,
            context=McpErrorContext("search_hpo_terms", {"text": text}),
        )

    @mcp.tool(
        name="extract_hpo_terms",
        title="Extract HPO Terms",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=EXTRACT_SCHEMA,
        description=(
            "Returns HPO terms extracted from multi-sentence text by deterministic "
            "retrieval (chunking + assertion detection + aggregation), no LLM calls. For full abstracts or syndrome/eponym-heavy text prefer "
            "extract_hpo_terms_llm. Research use only; not for clinical "
            "use. Signature: extract_hpo_terms(text, language=, "
            "include_details=, include_chunk_positions=, num_results_per_chunk=, "
            "chunk_retrieval_threshold=, research_use_acknowledged=, response_mode=)."
        ),
    )
    async def extract_hpo_terms(
        text: TextArg,
        language: LanguageArg = None,
        include_details: IncludeDetails = False,
        include_chunk_positions: IncludeChunkPositions = True,
        include_unmatched_chunks: IncludeUnmatchedChunks = False,
        num_results_per_chunk: NumResultsPerChunk = DEFAULT_EXTRACT_NUM_RESULTS,
        chunk_retrieval_threshold: ChunkRetrievalThreshold = DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
        research_use_acknowledged: ResearchAck = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            require_research_ack(research_use_acknowledged)
            timeout_seconds = (
                30.0 if len(text) < 500 else (60.0 if len(text) < 2000 else 120.0)
            )
            raw = await text_processing_execution.run_inference_in_thread(
                lambda: extract_hpo_terms_service(
                    text=text,
                    language=language,
                    include_details=include_details,
                    include_chunk_positions=include_chunk_positions,
                    num_results_per_chunk=num_results_per_chunk,
                    chunk_retrieval_threshold=chunk_retrieval_threshold,
                ),
                timeout_seconds=timeout_seconds,
            )
            raw = project_extract_payload(
                raw, include_unmatched_chunks=include_unmatched_chunks
            )
            shaped = apply_response_mode(
                raw, mode, keep_detail_fields=_detail_keep(include_details)
            )
            # Trim in reverse clinical priority toward the SAME total-payload
            # char budget (enforce_budget measures the whole payload each call):
            # other-person findings first, then family history, then processed
            # chunks, and the patient's own aggregated terms only if still over
            # budget. A large chunk list must never wipe aggregated_hpo_terms.
            shaped, other_trunc = enforce_budget(
                shaped, mode, list_field="other_person_findings"
            )
            shaped, family_trunc = enforce_budget(
                shaped, mode, list_field="family_history_findings"
            )
            shaped, chunks_trunc = enforce_budget(
                shaped, mode, list_field="processed_chunks"
            )
            shaped, trunc = enforce_budget(
                shaped, mode, list_field="aggregated_hpo_terms"
            )
            meta: dict[str, Any] = {
                "next_commands": after_extract(
                    shaped.get("aggregated_hpo_terms", []), mode
                )
            }
            if trunc:
                meta["truncated"] = trunc
            if chunks_trunc:
                meta["processed_chunks_truncated"] = chunks_trunc
            if family_trunc:
                meta["family_history_findings_truncated"] = family_trunc
            if other_trunc:
                meta["other_person_findings_truncated"] = other_trunc
            _maybe_citation(meta, mode)
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "extract_hpo_terms",
            call,
            response_mode=mode,
            context=McpErrorContext("extract_hpo_terms", {"text": text}),
        )

    @mcp.tool(
        name="extract_hpo_terms_llm",
        title="Extract HPO Terms With LLM",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=EXTRACT_SCHEMA,
        description=(
            "Returns HPO terms extracted by LLM-assisted two-phase extraction, for "
            "full abstracts, publication-style annotation, syndrome/eponym-heavy "
            "text, and review workflows. "
            "Uses only the server-configured LLM target; clients cannot override "
            "provider/model/base URL. Subject to a daily quota in hosted mode; set "
            "allow_standard_fallback=true to fall back to deterministic extraction. "
            "Research use only; not for clinical use. Signature: "
            "extract_hpo_terms_llm(text, language=, llm_internal_mode=, "
            "allow_standard_fallback=, include_details=, include_chunk_positions=, "
            "num_results_per_chunk=, chunk_retrieval_threshold=, "
            "research_use_acknowledged=, response_mode=)."
        ),
    )
    async def extract_hpo_terms_llm(
        text: TextArg,
        language: LanguageArg = None,
        llm_internal_mode: Annotated[
            Literal["whole_document_grounded", "whole_document_legacy"],
            Field(
                description="Inner LLM extraction mode: whole_document_grounded "
                "(default, grounded in the source text) or whole_document_legacy."
            ),
        ] = "whole_document_grounded",
        allow_standard_fallback: Annotated[
            bool,
            Field(
                description="Fall back to deterministic extraction when the LLM "
                "quota is exhausted instead of returning an error."
            ),
        ] = False,
        include_details: IncludeDetails = False,
        include_chunk_positions: IncludeChunkPositions = True,
        include_unmatched_chunks: IncludeUnmatchedChunks = False,
        num_results_per_chunk: NumResultsPerChunk = DEFAULT_NUM_RESULTS,
        chunk_retrieval_threshold: ChunkRetrievalThreshold = DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
        research_use_acknowledged: ResearchAck = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            require_research_ack(research_use_acknowledged)
            from phentrieve.text_processing.full_text_service import LLMCancelToken

            timeout_seconds = 180.0 if len(text) < 5000 else 270.0
            cancel_event = LLMCancelToken()
            raw = await text_processing_execution.run_inference_in_thread(
                lambda: extract_hpo_terms_llm_service(
                    text=text,
                    language=language,
                    include_details=include_details,
                    include_chunk_positions=include_chunk_positions,
                    num_results_per_chunk=num_results_per_chunk,
                    chunk_retrieval_threshold=chunk_retrieval_threshold,
                    llm_mode="two_phase",
                    llm_internal_mode=llm_internal_mode,
                    allow_standard_fallback=allow_standard_fallback,
                    cancel_event=cancel_event,
                ),
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
            raw = project_extract_payload(
                raw, include_unmatched_chunks=include_unmatched_chunks
            )
            shaped = apply_response_mode(
                raw, mode, keep_detail_fields=_detail_keep(include_details)
            )
            # Trim in reverse clinical priority toward the SAME total-payload
            # char budget: other-person findings first, then family history,
            # then processed chunks, and aggregated_hpo_terms last.
            shaped, other_trunc = enforce_budget(
                shaped, mode, list_field="other_person_findings"
            )
            shaped, family_trunc = enforce_budget(
                shaped, mode, list_field="family_history_findings"
            )
            shaped, chunks_trunc = enforce_budget(
                shaped, mode, list_field="processed_chunks"
            )
            shaped, trunc = enforce_budget(
                shaped, mode, list_field="aggregated_hpo_terms"
            )
            meta: dict[str, Any] = {
                "next_commands": after_extract(
                    shaped.get("aggregated_hpo_terms", []), mode
                )
            }
            if trunc:
                meta["truncated"] = trunc
            if chunks_trunc:
                meta["processed_chunks_truncated"] = chunks_trunc
            if family_trunc:
                meta["family_history_findings_truncated"] = family_trunc
            if other_trunc:
                meta["other_person_findings_truncated"] = other_trunc
            # A partial LLM result (a phase-1 group lost for good) is flagged
            # here, where every response mode keeps it (#395).
            raw_meta = raw.get("meta")
            meta.update(
                incomplete_extraction_signal(
                    raw_meta.get("observability")
                    if isinstance(raw_meta, dict)
                    else None
                )
            )
            _maybe_citation(meta, mode)
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "extract_hpo_terms_llm",
            call,
            response_mode=mode,
            context=McpErrorContext("extract_hpo_terms_llm", {"text": text}),
        )

    @mcp.tool(
        name="chunk_text",
        title="Chunk Text",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=CHUNK_SCHEMA,
        description=(
            "Returns the text split into chunks, without HPO retrieval, for clients "
            "driving their own loop. Defaults to the 'simple' (paragraph + sentence) "
            "strategy. Research use only. Signature: "
            "chunk_text(text, language=, strategy=, response_mode=)."
        ),
    )
    async def chunk_text(
        text: TextArg,
        language: LanguageArg = None,
        strategy: ChunkStrategy = None,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            raw = await anyio.to_thread.run_sync(
                lambda: chunk_text_service(
                    text=text, language=language, strategy=strategy
                )
            )
            shaped = apply_response_mode(raw, mode)
            shaped, trunc = enforce_budget(shaped, mode, list_field="chunks")
            meta: dict[str, Any] = {
                "next_commands": after_chunk(shaped.get("chunks", []))
            }
            if trunc:
                meta["truncated"] = trunc
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "chunk_text",
            call,
            response_mode=mode,
            context=McpErrorContext("chunk_text", {"text": text}),
        )
