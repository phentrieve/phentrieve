"""Domain service adapters for the Phentrieve MCP tools.

Each function reuses the existing ``phentrieve.*`` / ``api.*`` service layer
directly (no HTTP round-trip) and returns a plain dict. Verbosity shaping,
``_meta`` injection, and error enveloping happen in the tool layer; these
adapters hold only the domain logic (including the LLM quota / fallback policy).
"""

from __future__ import annotations

import json
import os
from contextlib import suppress
from typing import Any

from fastmcp.server.dependencies import get_http_request
from starlette.exceptions import HTTPException as StarletteHTTPException

import api.config as api_config
from api.llm_quota import (
    QuotaExceededError,
    QuotaStatus,
    QuotaStoreUnavailableError,
    anonymous_subject_key,
    quota_enforced,
    quota_reset_at_iso,
    release_llm_quota,
    reserve_llm_quota,
)
from api.mcp.envelope import McpToolError
from api.mcp.projection import cap_response_synonyms
from phentrieve.assertion_vocab import canonicalize_assertion, is_excluded
from phentrieve.config import (
    DEFAULT_ASSERTION_CONFIG,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
    get_default_chunk_pipeline_config,
)
from phentrieve.evaluation.metrics import SimilarityFormula, load_hpo_graph_data
from phentrieve.evaluation.term_similarity import (
    HPODataUnavailableError,
    HPOTermNotFoundError,
    TermSimilarityResult,
    compute_term_similarity,
)
from phentrieve.llm.security_policy import resolve_public_llm_target
from phentrieve.retrieval.api_helpers import execute_hpo_retrieval_for_api
from phentrieve.text_processing.config_resolver import resolve_chunking_config
from phentrieve.text_processing.full_text_service import (
    LLMCancelToken,
    run_full_text_service,
)
from phentrieve.text_processing.pipeline import TextProcessingPipeline
from phentrieve.utils import normalize_id, resolve_language

McpResult = dict[str, Any]


# --------------------------------------------------------------------------- #
# LLM quota subject
# --------------------------------------------------------------------------- #
def _mcp_quota_subject_key() -> str:
    """Key MCP callers by trusted client IP, exactly like the REST endpoint."""
    try:
        request = get_http_request()
    except RuntimeError as exc:
        raise McpToolError(
            "upstream_unavailable",
            "Unable to resolve HTTP request context for LLM quota enforcement.",
        ) from exc
    subject_key = anonymous_subject_key(request)
    if subject_key is None:
        raise McpToolError(
            "upstream_unavailable",
            "Unable to resolve a trusted anonymous subject for LLM quota "
            "enforcement. Verify proxy forwarding headers and "
            "PHENTRIEVE_TRUSTED_PROXY_CIDRS.",
        )
    return subject_key


# --------------------------------------------------------------------------- #
# Retrieval / extraction
# --------------------------------------------------------------------------- #
async def search_hpo_terms_service(
    *,
    text: str,
    language: str | None,
    num_results: int,
    similarity_threshold: float,
    include_details: bool,
) -> McpResult:
    from api.dependencies import get_dense_retriever_dependency
    from api.services.text_processing_execution import run_inference_in_thread

    retriever = await get_dense_retriever_dependency(
        sbert_model_name_for_retriever=DEFAULT_MODEL,
        multi_vector=DEFAULT_MULTI_VECTOR,
    )
    result = await run_inference_in_thread(
        lambda: execute_hpo_retrieval_for_api(
            text=text,
            language=resolve_language(language, text, default_lang=DEFAULT_LANGUAGE),
            retriever=retriever,
            num_results=num_results,
            similarity_threshold=similarity_threshold,
            include_details=include_details,
            detect_query_assertion=False,
            debug=False,
            multi_vector=DEFAULT_MULTI_VECTOR,
        ),
        timeout_seconds=30.0,
    )
    results = result.get("results", [])
    # R3: cap each result's synonym list in the response (the attribution layer
    # keeps the full list); include_details otherwise dumps it uncapped.
    for record in results:
        if isinstance(record, dict):
            cap_response_synonyms(record)
    return {"results": results}


def _retriever_kwargs(retriever: Any | None) -> dict[str, Any]:
    if retriever is None:
        return {}
    kwargs: dict[str, Any] = {"retriever": retriever}
    model = getattr(retriever, "model", None)
    if model is not None:
        kwargs["sbert_model_for_semantic_chunking"] = model
    return kwargs


def _resolve_retriever_from_thread() -> dict[str, Any]:
    import anyio.from_thread

    from api.dependencies import get_dense_retriever_dependency

    try:
        retriever = anyio.from_thread.run(
            get_dense_retriever_dependency,
            DEFAULT_MODEL,
            DEFAULT_MULTI_VECTOR,
        )
    except RuntimeError as exc:
        if type(exc).__name__ in (
            "NoEventLoopError",
            "MissingTokenError",
        ) or "worker thread" in str(exc):
            return {}
        raise
    return _retriever_kwargs(retriever)


def extract_hpo_terms_service(
    *,
    text: str,
    language: str | None,
    include_details: bool,
    include_chunk_positions: bool,
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    retriever: Any = None,
    service: Any = run_full_text_service,
) -> McpResult:
    extra_kwargs = (
        _retriever_kwargs(retriever) if service is run_full_text_service else {}
    )
    result: McpResult = service(
        text=text,
        extraction_backend="standard",
        # language=None or "auto" means autodetect per the tool contract; resolve
        # it here because the chunking pipeline requires a concrete language code.
        language=resolve_language(language, text, default_lang=DEFAULT_LANGUAGE),
        include_details=include_details,
        include_positions=include_chunk_positions,
        num_results_per_chunk=num_results_per_chunk,
        chunk_retrieval_threshold=chunk_retrieval_threshold,
        **extra_kwargs,
    )
    return result


def _standard_fallback_result(
    *,
    text: str,
    language: str | None,
    include_details: bool,
    include_chunk_positions: bool,
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    fallback_meta: dict[str, Any],
    service: Any,
    cancel_event: LLMCancelToken | None = None,
) -> McpResult:
    # Resolve the dense retriever before acquiring an inference slot so a cold
    # load does not hold a CPU slot while waiting on I/O.
    import anyio.from_thread

    from api.services import text_processing_execution

    extra_kwargs = (
        _resolve_retriever_from_thread() if service is run_full_text_service else {}
    )
    if cancel_event is not None and cancel_event.is_set():
        raise TimeoutError("MCP fallback cancelled before inference")

    # Acquire an inference slot when running inside an AnyIO worker thread (the
    # LLM caller ran with use_slot=False so network I/O does not starve CPU).
    acquired_slot = False
    try:
        anyio.from_thread.run(text_processing_execution.inference_slots.acquire)
        acquired_slot = True
    except RuntimeError:
        # Direct synchronous call (e.g. unit tests) outside an AnyIO worker thread.
        acquired_slot = False

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise TimeoutError("MCP fallback cancelled after acquiring inference slot")
        result: McpResult = service(
            text=text,
            extraction_backend="standard",
            language=language,
            include_details=include_details,
            include_positions=include_chunk_positions,
            num_results_per_chunk=num_results_per_chunk,
            chunk_retrieval_threshold=chunk_retrieval_threshold,
            **extra_kwargs,
        )
    finally:
        if acquired_slot:
            # Best-effort release; the portal/event loop may already be closed on shutdown.
            with suppress(RuntimeError):
                anyio.from_thread.run_sync(
                    text_processing_execution.inference_slots.release
                )
    result.setdefault("meta", {})
    result["meta"].update(fallback_meta)
    return result


def extract_hpo_terms_llm_service(
    *,
    text: str,
    language: str | None,
    include_details: bool,
    include_chunk_positions: bool,
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    llm_mode: str,
    llm_internal_mode: str,
    allow_standard_fallback: bool,
    cancel_event: LLMCancelToken | None = None,
    service: Any = run_full_text_service,
) -> McpResult:
    target = resolve_public_llm_target()
    actual_language = resolve_language(language, text, default_lang=DEFAULT_LANGUAGE)
    active_cancel_event = cancel_event or LLMCancelToken()
    fallback_kwargs = {
        "text": text,
        "language": actual_language,
        "include_details": include_details,
        "include_chunk_positions": include_chunk_positions,
        "num_results_per_chunk": num_results_per_chunk,
        "chunk_retrieval_threshold": chunk_retrieval_threshold,
        "service": service,
        "cancel_event": active_cancel_event,
    }
    llm_kwargs = {
        "text": text,
        "extraction_backend": "llm",
        "language": actual_language,
        "llm_provider": target.provider,
        "llm_model": target.model,
        "llm_base_url": target.base_url,
        "llm_mode": llm_mode,
        "llm_internal_mode": llm_internal_mode,
        "include_details": include_details,
        "include_positions": include_chunk_positions,
        "num_results_per_chunk": num_results_per_chunk,
        "chunk_retrieval_threshold": chunk_retrieval_threshold,
        "chunking_pipeline_config": get_default_chunk_pipeline_config(),
        "assertion_config": {
            **DEFAULT_ASSERTION_CONFIG,
            "disable": False,
            "language": actual_language,
        },
        "retrieval_model_name": DEFAULT_MODEL,
        "cancel_event": active_cancel_event,
    }

    quota_status: QuotaStatus | None = None
    if quota_enforced():
        try:
            # Reserve before the LLM call so parallel requests cannot all pass.
            quota_status = reserve_llm_quota(
                subject_key=_mcp_quota_subject_key(),
                daily_limit=api_config.PHENTRIEVE_LLM_DAILY_LIMIT,
            )
        except QuotaStoreUnavailableError as exc:
            raise McpToolError("upstream_unavailable", str(exc)) from exc
        except QuotaExceededError as exc:
            if not allow_standard_fallback:
                raise
            return _standard_fallback_result(
                fallback_meta={
                    "fallback_reason": "llm_quota_exhausted",
                    "llm_quota_limit": exc.quota_limit,
                    "llm_quota_reset_at": quota_reset_at_iso(exc.usage_date_utc),
                },
                **fallback_kwargs,
            )

    try:
        if service is run_full_text_service:
            llm_kwargs.update(_resolve_retriever_from_thread())
        result: McpResult = service(**llm_kwargs)
    except StarletteHTTPException:
        if quota_status is not None and active_cancel_event.llm_calls_started == 0:
            release_llm_quota(quota_status)
        raise
    except Exception:
        # Only refund if no paid provider call started; after spend, keep the reservation.
        if quota_status is not None and active_cancel_event.llm_calls_started == 0:
            release_llm_quota(quota_status)
        if not allow_standard_fallback or active_cancel_event.is_set():
            raise
        return _standard_fallback_result(
            fallback_meta={
                "fallback_reason": "llm_backend_error",
            },
            **fallback_kwargs,
        )

    if quota_status is not None:
        result.setdefault("meta", {})
        result["meta"].update(
            {
                "quota_limit": quota_status.quota_limit,
                "quota_remaining": quota_status.quota_remaining,
                "quota_reset_at": quota_reset_at_iso(quota_status.usage_date_utc),
            }
        )
    return result


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #
def _build_lca_details(result: TermSimilarityResult) -> dict[str, Any]:
    """Explain a similarity score: MICA, per-term depth + normalized depth, path.

    D2: the per-term structural proxy is depth/max_depth -- normalized ontology
    depth, NOT corpus information content. It is labelled ``normalized_depth`` so
    consumers do not mistake it for a Resnik-style IC (the bundle ships no corpus
    to compute true IC).
    """
    lca = result.lca_id
    lca_depth = result.lca_depth
    max_depth = result.max_depth

    def _normalized_depth(depth: float | None) -> float | None:
        if depth is None or not max_depth:
            return None
        return round(depth / max_depth, 4)

    path_length: int | None = None
    if lca_depth is not None:
        if result.term1_id == result.term2_id:
            path_length = 0
        else:
            computed_path: int | None = None
            try:
                from phentrieve.analysis.ontology_fidelity import graph_shortest_path
                from phentrieve.evaluation.metrics import load_hpo_graph_data

                ancestors, depths = load_hpo_graph_data()
                if result.term1_id in ancestors and result.term2_id in ancestors:
                    computed_path = int(
                        graph_shortest_path(
                            result.term1_id, result.term2_id, ancestors, depths
                        )
                    )
            except Exception:
                computed_path = None
            if computed_path is not None:
                path_length = computed_path
            else:
                path_length = max(
                    1,
                    int(
                        (result.term1_depth - lca_depth)
                        + (result.term2_depth - lca_depth)
                    ),
                )

    return {
        "mica": {
            "hpo_id": lca,
            "label": result.lca_label,
            "depth": lca_depth,
        },
        "lca_depth": lca_depth,
        "term1": {
            "hpo_id": result.term1_id,
            "label": result.term1_label,
            "depth": result.term1_depth,
            "normalized_depth": _normalized_depth(result.term1_depth),
        },
        "term2": {
            "hpo_id": result.term2_id,
            "label": result.term2_label,
            "depth": result.term2_depth,
            "normalized_depth": _normalized_depth(result.term2_depth),
        },
        "path_length": path_length,
    }


def compare_hpo_terms_service(
    *, term1_id: str, term2_id: str, formula: str, include_lca_details: bool = False
) -> McpResult:
    t1 = normalize_id(term1_id)
    t2 = normalize_id(term2_id)
    try:
        result = compute_term_similarity(
            t1, t2, SimilarityFormula(formula), with_lca=include_lca_details
        )
    except HPODataUnavailableError as exc:
        raise McpToolError(
            "upstream_unavailable",
            "HPO ontology data is currently unavailable; run "
            "`phentrieve data prepare` or retry later.",
            details={"term1_id": t1, "term2_id": t2},
        ) from exc
    except HPOTermNotFoundError as exc:
        raise McpToolError(
            "not_found",
            f"HPO term(s) not found in ontology data: {', '.join(exc.missing)}.",
            details={"term1_id": t1, "term2_id": t2},
        ) from exc
    response: McpResult = {
        "term1_id": result.term1_id,
        "term2_id": result.term2_id,
        "formula_used": result.formula.value,
        "similarity_score": result.similarity_score,
    }
    # At standard/full, explain the score with the MICA, per-term IC and the
    # subsumer path so the number is not a bare scalar (defect D5).
    if include_lca_details:
        response["lca_details"] = _build_lca_details(result)
    return response


# --------------------------------------------------------------------------- #
# Phenopacket export (reuses the REST router's mapping + bundle logic)
# --------------------------------------------------------------------------- #
def _coerce_export_phenotype(request_cls: Any, p: dict[str, Any], idx: int) -> Any:
    """Map a phenotype dict onto ExportPhenotypeRequest, accepting both the
    canonical {hpo_id, label, assertion} shape and the extractor's
    {id, name, assertion_status} shape, and carrying score -> confidence.

    Raises a typed invalid_input error (not a raw KeyError) when the id is
    missing, with a did-you-mean mapping hint (defects M2, H3, M3).
    """
    hpo_id = p.get("hpo_id") or p.get("id")
    if not hpo_id:
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}] missing 'hpo_id' (got keys: {sorted(p)}); map "
            "id->hpo_id, name->label, assertion_status->assertion. Hand the "
            "aggregated_hpo_terms from an extract call directly.",
            details={"field": f"phenotypes[{idx}].hpo_id"},
        )
    assertion = p.get("assertion") or p.get("status") or p.get("assertion_status")
    # A family-history mention is not a proband phenotypic feature; never fold it
    # into an affirmed feature on the subject (LLM-1). Drop it from the packet.
    # Experiencer (not assertion) now carries family-ness (B1 split them into
    # separate axes); key the guard on experiencer, keeping the legacy
    # assertion check as a defensive OR fallback (B2). A finding of another
    # person who is not a relative (experiencer "other") is dropped likewise.
    experiencer = str(p.get("experiencer") or "").strip().lower()
    if (
        experiencer in {"family_history", "other"}
        or str(assertion).strip().lower() == "family_history"
    ):
        return None
    confidence = p.get("score")
    if confidence is None:
        confidence = p.get("confidence", p.get("max_score_from_evidence"))
    raw_chunk_ids = (
        p["source_chunk_ids"]
        if p.get("source_chunk_ids") is not None
        else p.get("chunk_ids")
    )
    if raw_chunk_ids is None:
        chunk_ids: list[int] = []
    elif not isinstance(raw_chunk_ids, (list, tuple)):
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}].source_chunk_ids must be a list of integers.",
            details={"field": f"phenotypes[{idx}].source_chunk_ids"},
        )
    else:
        chunk_ids = [
            c for c in raw_chunk_ids if isinstance(c, int) and not isinstance(c, bool)
        ]
    # Honest provenance: a phenotype handed to export without extractor
    # provenance is client-supplied, not a dictionary match. Preserve any
    # provenance the caller did pass through (defect D11).
    match_method = p.get("match_method") or "client_supplied"
    source_mode = p.get("source_mode") or "unknown"
    extra_kwargs: dict[str, Any] = {}
    if "modifiers" in p and p["modifiers"] is not None:
        extra_kwargs["modifiers"] = p["modifiers"]
    raw_attrs = p.get("text_attributions")
    if raw_attrs is not None:
        if not isinstance(raw_attrs, list):
            raise McpToolError(
                "invalid_input",
                f"phenotypes[{idx}].text_attributions must be a list.",
                details={"field": f"phenotypes[{idx}].text_attributions"},
            )
        normalized_attrs: list[dict[str, Any]] = []
        for attr_idx, attr in enumerate(raw_attrs):
            if not isinstance(attr, dict):
                raise McpToolError(
                    "invalid_input",
                    f"phenotypes[{idx}].text_attributions[{attr_idx}] must be an object.",
                    details={
                        "field": f"phenotypes[{idx}].text_attributions[{attr_idx}]"
                    },
                )
            item = dict(attr)
            if item.get("chunk_id") is None:
                chunk_idx = item.pop("chunk_idx", None)
                if isinstance(chunk_idx, int) and not isinstance(chunk_idx, bool):
                    item["chunk_id"] = chunk_idx + 1
            else:
                item.pop("chunk_idx", None)
            normalized_attrs.append(item)
        extra_kwargs["text_attributions"] = normalized_attrs
    return request_cls(
        hpo_id=hpo_id,
        label=p.get("label") or p.get("name") or hpo_id,
        # The extractor's ``excluded`` flag is authoritative; the assertion
        # string is checked too so negation synonyms are never exported as
        # present (#407). Uncertain stays uncertain so the exporter can leave it
        # out rather than exporting it as observed (#399).
        assertion_status=(
            "negated"
            if p.get("excluded") is True or is_excluded(assertion)
            else canonicalize_assertion(assertion)
        ),
        temporality=p.get("temporality"),
        certainty=p.get("certainty"),
        confidence=confidence,
        evidence_text=p.get("evidence_text"),
        source_chunk_ids=chunk_ids,
        match_method=match_method,
        source_mode=source_mode,
        **extra_kwargs,
    )


# --------------------------------------------------------------------------- #
def export_phenopacket_service(
    *,
    case_id: str,
    case_label: str | None,
    input_text: str | None,
    subject: dict[str, Any] | None,
    phenotypes: list[dict[str, Any]],
    include_annotation_sidecar: bool,
) -> McpResult:
    from api.routers.phenopacket_router import (
        _apply_request_metadata_to_bundle,
        _map_phenotype_for_export,
        export_phenopacket_bundle,
    )
    from api.schemas.phenopacket_schemas import (
        ExportPhenotypeRequest,
        ExportSubjectRequest,
        PhenopacketExportRequest,
        PhenopacketExportResponse,
    )

    export_phenotypes = [
        coerced
        for idx, p in enumerate(phenotypes)
        if (coerced := _coerce_export_phenotype(ExportPhenotypeRequest, p, idx))
        is not None
    ]
    export_request = PhenopacketExportRequest(
        case_id=case_id,
        case_label=case_label,
        input_text=input_text,
        subject=ExportSubjectRequest(**subject) if subject else None,
        include_annotation_sidecar=include_annotation_sidecar,
        phenotypes=export_phenotypes,
    )
    aggregated = [_map_phenotype_for_export(p) for p in export_request.phenotypes]
    bundle = export_phenopacket_bundle(
        aggregated_results=aggregated,
        input_text=export_request.input_text,
        include_annotation_sidecar=export_request.include_annotation_sidecar,
    )
    bundle = _apply_request_metadata_to_bundle(bundle, export_request)
    result = PhenopacketExportResponse.model_validate(bundle).model_dump(
        exclude_none=True
    )
    # Return the phenopacket as a native JSON object (MCP/Anthropic guidance:
    # structured content should be real JSON, not a stringified blob). The
    # serialized ``phenopacket_json`` string is kept for backwards
    # compatibility (defect D4).
    raw_json = result.get("phenopacket_json")
    if isinstance(raw_json, str):
        try:
            result["phenopacket"] = json.loads(raw_json)
        except (TypeError, ValueError):
            # Non-JSON/invalid payload: intentionally keep only the serialized
            # ``phenopacket_json`` string (backward compat) and skip the parsed
            # ``phenopacket`` field rather than failing the whole response.
            pass
    return result


# --------------------------------------------------------------------------- #
# Chunking (no retrieval, no assertion)
# --------------------------------------------------------------------------- #
def chunk_text_service(
    *,
    text: str,
    language: str | None,
    strategy: str | None,
    sbert_model: Any = None,
) -> McpResult:
    from phentrieve.text_processing.config_resolver import KNOWN_CHUNK_STRATEGIES

    # Reject unknown strategies explicitly (config_resolver silently falls back to
    # the default for unknown names, so without this an invalid value would be
    # accepted on a model-loaded server -- defect L4).
    if strategy is not None and strategy.lower() not in KNOWN_CHUNK_STRATEGIES:
        raise McpToolError(
            "invalid_input",
            f"Unknown chunking strategy '{strategy}'. Valid strategies: "
            f"{', '.join(KNOWN_CHUNK_STRATEGIES)}.",
            details={
                "field": "strategy",
                "allowed_values": list(KNOWN_CHUNK_STRATEGIES),
            },
        )
    try:
        config = resolve_chunking_config(strategy or "simple")
    except Exception as exc:  # invalid strategy name (when it raises)
        raise McpToolError(
            "invalid_input",
            f"Unknown chunking strategy '{strategy}'. Use a predefined strategy "
            "such as 'simple', 'detailed', or 'sliding_window_punct_conj_cleaned'.",
            details={"field": "strategy"},
        ) from exc

    # B2: 6 of 7 strategies need a semantic model (any config with a
    # sliding_window stage). The MCP tool resolves the shared SBERT dependency
    # before dispatching; direct synchronous callers fall back to loading it here.
    needs_model = any(
        isinstance(stage, dict) and stage.get("type") == "sliding_window"
        for stage in config
    )
    if needs_model and sbert_model is None:
        try:
            from phentrieve.config import DEFAULT_DEVICE
            from phentrieve.embeddings import load_embedding_model
            from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy

            policy = resolve_retrieval_model_policy(DEFAULT_MODEL)
            sbert_model = load_embedding_model(
                policy.model_name,
                trust_remote_code=policy.trust_remote_code,
                device=DEFAULT_DEVICE,
                revision=policy.revision,
                code_revision=policy.code_revision,
            )
        except Exception as exc:
            # A genuine load failure is a transient server condition, not a bad
            # argument: surface it as retryable rather than blaming the strategy.
            raise McpToolError(
                "upstream_unavailable",
                "The embedding model required for this chunking strategy could "
                "not be loaded; retry shortly or use the 'simple' strategy.",
                details={"field": "strategy"},
            ) from exc

    try:
        pipeline = TextProcessingPipeline(
            language=resolve_language(language, text, default_lang=DEFAULT_LANGUAGE),
            chunking_pipeline_config=config,
            assertion_config={"disable": True},
            sbert_model_for_semantic_chunking=sbert_model,
        )
        processed = pipeline.process(text, include_positions=True)
    except Exception as exc:  # genuine processing failure, not a bad argument
        raise McpToolError(
            "internal",
            "Failed to process text with the requested chunking strategy.",
            details={"field": "strategy"},
        ) from exc

    chunks = [
        {
            "chunk_id": index + 1,
            "text": chunk.get("text", ""),
            "start_char": chunk.get("start_char"),
            "end_char": chunk.get("end_char"),
        }
        for index, chunk in enumerate(processed)
    ]
    return {"chunks": chunks, "chunk_count": len(chunks)}


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def _probe_ontology_data() -> str:
    try:
        _ancestors, depths = load_hpo_graph_data()
        return "ok" if depths else "error"
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return "error"


def _probe_embedding_model() -> str:
    """Report loaded | loading | cold | error for the default embedding model.

    D3: membership tests on the live caches (no load, no lock). The search path
    warms api.dependencies.LOADED_SBERT_MODELS; extract/chunk warm the standalone
    phentrieve.embeddings registry -- either counts as loaded.
    """
    try:
        from api.dependencies import LOADED_SBERT_MODELS, MODEL_LOADING_STATUS
        from phentrieve.embeddings import _MODEL_REGISTRY

        if DEFAULT_MODEL in LOADED_SBERT_MODELS or any(
            key == DEFAULT_MODEL or key.startswith(f"{DEFAULT_MODEL}@")
            for key in list(_MODEL_REGISTRY)
        ):
            return "loaded"
        status = MODEL_LOADING_STATUS.get(DEFAULT_MODEL)
        if status == "loading":
            return "loading"
        if status == "failed":
            return "error"
        return "cold"
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return "error"


_LLM_PROVIDER_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "gemini": ("PHENTRIEVE_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("PHENTRIEVE_OPENAI_API_KEY", "OPENAI_API_KEY", "CHATGPT_API_KEY"),
    "anthropic": (
        "PHENTRIEVE_ANTHROPIC_API_KEY",
        "ANTHROPIC_API_KEY",
        "CLAUDE_API_KEY",
    ),
    "openrouter": (
        "PHENTRIEVE_OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY",
        "PHENTRIEVE_OPENAI_API_KEY",
        "OPENAI_API_KEY",
        "CHATGPT_API_KEY",
    ),
}


def _probe_llm_backend() -> str:
    """Report configured | unconfigured | error for the public LLM provider."""
    try:
        provider = resolve_public_llm_target().provider.strip().lower()
        if provider == "ollama":
            return "configured"
        env_vars = _LLM_PROVIDER_KEY_ENV_VARS.get(provider, ())
        if any(os.getenv(name, "").strip() for name in env_vars):
            return "configured"
        return "unconfigured"
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return "error"


def _probe_vector_index() -> str:
    """Report loaded | cold | error for the default dense retriever cache (D3)."""
    try:
        from api.dependencies import default_retriever_loaded

        return "loaded" if default_retriever_loaded() else "cold"
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return "error"


def diagnostics_service() -> McpResult:
    from api.mcp.capabilities import capabilities_version
    from api.mcp.envelope import get_recent_errors

    subsystems = {
        "ontology_data": _probe_ontology_data(),
        "embedding_model": _probe_embedding_model(),
        "llm_backend": _probe_llm_backend(),
        "vector_index": _probe_vector_index(),
    }
    status = "ok" if all(v != "error" for v in subsystems.values()) else "degraded"
    return {
        "status": status,
        "subsystems": subsystems,
        "recent_errors": get_recent_errors()[-10:],
        "minimum_workflow": [
            "search_hpo_terms",
            "extract_hpo_terms",
            "export_phenopacket",
        ],
        "capabilities_version": capabilities_version(),
    }
