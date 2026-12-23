"""Retrieval and extraction tools: search, extract (standard + LLM), chunk."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

import anyio
from fastmcp.tools import ToolResult
from pydantic import Field

from api.mcp.annotations import READ_ONLY_OPEN_WORLD
from api.mcp.confidence import annotate_search_confidence
from api.mcp.envelope import MAX_RESPONSE_BYTES, run_mcp_tool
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
    QueryTextArg,
    ResearchAck,
    ResponseMode,
    SimilarityThreshold,
    TextArg,
    require_research_ack,
)
from api.services import text_processing_execution
from phentrieve.config import (
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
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


_FULL_CEILING_BYTES = MAX_RESPONSE_BYTES - 8192

# (list, _meta key that reports the cut), least important first.
_EXTRACT_TRIM_ORDER = (
    ("processed_chunks", "processed_chunks_truncated"),
    ("other_person_findings", "other_person_findings_truncated"),
    ("family_history_findings", "family_history_findings_truncated"),
    ("aggregated_hpo_terms", "truncated"),
)


# Share of the budget that family and other-person findings each keep on long notes.
_OTHER_PEOPLE_SHARE = 0.1


def _standard_timeout_seconds(text: str) -> float:
    """Timeout of a local (non-LLM) run, the same ladder as REST /text/process."""
    if len(text) < 500:
        return 30.0
    if len(text) < 2000:
        return 60.0
    return 120.0 if len(text) < 5000 else 180.0


def _budget_extract_payload(
    shaped: dict[str, Any], mode: Literal["minimal", "compact", "standard", "full"]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trim extract lists in reverse clinical priority under mode or 256 KiB cap.

    ``processed_chunks`` is the evidence view, repeats the findings and is usually
    the largest list, so it goes first; the patient's own terms go last, but
    findings of other people keep a small share, so that a long note cannot hide
    that there are any.
    """
    budget_override: int | None = None
    if (
        mode == "full"
        and len(json.dumps(shaped, default=str).encode("utf-8")) > _FULL_CEILING_BYTES
    ):
        budget_override = _FULL_CEILING_BYTES

    trunc_meta: dict[str, Any] = {}
    for list_field, meta_key in _EXTRACT_TRIM_ORDER:
        shaped, trunc = enforce_budget(
            shaped,
            mode,
            list_field=list_field,
            budget_override=budget_override,
            reserved_share=_OTHER_PEOPLE_SHARE
            if list_field in ("other_person_findings", "family_history_findings")
            else 0.0,
        )
        if trunc:
            trunc_meta[meta_key] = trunc
    return shaped, trunc_meta


def register_retrieval_tools(mcp: FastMCP) -> None:
    """Register search, extract, extract_llm, and chunk tools."""

    @mcp.tool(
        name="search_hpo_terms",
        title="Search HPO Terms",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=SEARCH_SCHEMA,
        description=(
            "Map a short phenotype phrase to ranked HPO candidates by dense "
            "retrieval (phrases, not documents). A negated query or one "
            "about a relative still returns its term: see query_assertion_status "
            "and query_experiencer. no_high_confidence_match: best score "
            "<0.7. Research use only; not for clinical use."
        ),
    )
    async def search_hpo_terms(
        text: QueryTextArg,
        language: LanguageArg = None,
        num_results: NumResults = DEFAULT_NUM_RESULTS,
        similarity_threshold: SimilarityThreshold = MIN_SIMILARITY_THRESHOLD,
        include_details: IncludeDetails = False,
        research_use_acknowledged: ResearchAck = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            require_research_ack(research_use_acknowledged)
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
                "next_commands": after_search(
                    shaped.get("results", []),
                    raw.get("query_assertion_status"),
                    raw.get("query_experiencer"),
                )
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
        )

    @mcp.tool(
        name="extract_hpo_terms",
        title="Extract HPO Terms",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=EXTRACT_SCHEMA,
        description=(
            "Extract HPO terms from multi-sentence text via deterministic "
            "local retrieval (chunking, assertion detection, aggregation; no "
            "LLM calls). Prefer extract_hpo_terms_llm for full abstracts or "
            "syndrome-heavy text. Research use only; not for clinical use."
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
            from api.dependencies import get_dense_retriever_dependency
            from phentrieve.text_processing.full_text_service import LLMCancelToken

            retriever = await get_dense_retriever_dependency(
                sbert_model_name_for_retriever=DEFAULT_MODEL,
                multi_vector=DEFAULT_MULTI_VECTOR,
            )
            timeout_seconds = _standard_timeout_seconds(text)
            # Set on timeout, so the abandoned worker stops and frees its slot.
            cancel_event = LLMCancelToken()
            raw = await text_processing_execution.run_inference_in_thread(
                lambda: extract_hpo_terms_service(
                    text=text,
                    language=language,
                    include_details=include_details,
                    include_chunk_positions=include_chunk_positions,
                    num_results_per_chunk=num_results_per_chunk,
                    chunk_retrieval_threshold=chunk_retrieval_threshold,
                    retriever=retriever,
                    cancel_event=cancel_event,
                ),
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
            raw = project_extract_payload(
                raw, include_unmatched_chunks=include_unmatched_chunks
            )
            shaped = apply_response_mode(
                raw,
                mode,
                keep_detail_fields=_detail_keep(include_details),
                opaque_keys=("meta",),
            )
            shaped, trunc_meta = _budget_extract_payload(shaped, mode)
            meta: dict[str, Any] = {
                "next_commands": after_extract(
                    shaped.get("aggregated_hpo_terms", []),
                    mode,
                    total=len(raw.get("aggregated_hpo_terms") or []),
                ),
                **trunc_meta,
            }
            _maybe_citation(meta, mode)
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "extract_hpo_terms",
            call,
            response_mode=mode,
        )

    @mcp.tool(
        name="extract_hpo_terms_llm",
        title="Extract HPO Terms With LLM",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=EXTRACT_SCHEMA,
        description=(
            "Extract HPO terms using server-configured external LLM "
            "two-phase extraction; best for full abstracts and "
            "syndrome/eponym-heavy text. Subject to daily quota (use "
            "allow_standard_fallback=true for deterministic fallback). Sends "
            "text to external LLM; research use only."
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
                "quota is exhausted or the LLM backend is unavailable."
            ),
        ] = False,
        include_details: IncludeDetails = False,
        include_chunk_positions: IncludeChunkPositions = True,
        include_unmatched_chunks: IncludeUnmatchedChunks = False,
        # Only the standard fallback reads this, so it shares that tool's default.
        num_results_per_chunk: NumResultsPerChunk = DEFAULT_EXTRACT_NUM_RESULTS,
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
                slots=text_processing_execution.llm_slots,
            )
            raw = project_extract_payload(
                raw, include_unmatched_chunks=include_unmatched_chunks
            )
            shaped = apply_response_mode(
                raw,
                mode,
                keep_detail_fields=_detail_keep(include_details),
                opaque_keys=("meta",),
            )
            shaped, trunc_meta = _budget_extract_payload(shaped, mode)
            meta: dict[str, Any] = {
                "next_commands": after_extract(
                    shaped.get("aggregated_hpo_terms", []),
                    mode,
                    total=len(raw.get("aggregated_hpo_terms") or []),
                ),
                **trunc_meta,
            }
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
            "chunk_text(text, language=, strategy=, research_use_acknowledged=, response_mode=)."
        ),
    )
    async def chunk_text(
        text: TextArg,
        language: LanguageArg = None,
        strategy: ChunkStrategy = None,
        research_use_acknowledged: ResearchAck = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            require_research_ack(research_use_acknowledged)
            timeout_seconds = _standard_timeout_seconds(text)
            if strategy is not None and strategy.lower() != "simple":
                from api.dependencies import get_sbert_model_dependency
                from phentrieve.retrieval.model_policy import (
                    resolve_retrieval_model_policy,
                )

                policy = resolve_retrieval_model_policy(DEFAULT_MODEL)
                sbert_model = await get_sbert_model_dependency(
                    model_name_requested=policy.model_name,
                    trust_remote_code=policy.trust_remote_code,
                )
                raw = await text_processing_execution.run_inference_in_thread(
                    lambda: chunk_text_service(
                        text=text,
                        language=language,
                        strategy=strategy,
                        sbert_model=sbert_model,
                    ),
                    timeout_seconds=timeout_seconds,
                )
            else:
                with anyio.fail_after(timeout_seconds):
                    raw = await anyio.to_thread.run_sync(
                        lambda: chunk_text_service(
                            text=text, language=language, strategy=strategy
                        ),
                        abandon_on_cancel=True,
                    )
            shaped = apply_response_mode(raw, mode)
            shaped, trunc = enforce_budget(
                shaped,
                mode,
                list_field="chunks",
                budget_override=_FULL_CEILING_BYTES if mode == "full" else None,
            )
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
        )
