"""Domain service adapters for the Phentrieve MCP tools.

Each function reuses the existing ``phentrieve.*`` / ``api.*`` service layer
directly (no HTTP round-trip) and returns a plain dict. Verbosity shaping,
``_meta`` injection, and error enveloping happen in the tool layer; these
adapters hold only the domain logic (including the LLM quota / fallback policy).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from types import MappingProxyType
from typing import Any

from fastmcp.server.dependencies import get_http_request
from pydantic import ValidationError as PydanticValidationError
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
from api.mcp.envelope import McpToolError, describe_exception
from api.mcp.projection import cap_response_synonyms
from phentrieve.assertion_vocab import (
    ASSERTION_VALUES,
    EXPERIENCER_VALUES,
    FAMILY_HISTORY,
    NEGATED,
    UNKNOWN,
    first_assertion_value,
    has_conflicting_assertions,
    is_excluded,
    is_family_history_assertion,
    parse_assertion,
    parse_excluded_flag,
    parse_experiencer,
)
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
    load_hpo_labels,
)
from phentrieve.llm.security_policy import (
    public_llm_configured,
    resolve_public_llm_target,
)
from phentrieve.phenopackets.utils import drop_reason
from phentrieve.retrieval.api_helpers import execute_hpo_retrieval_for_api
from phentrieve.text_processing.config_resolver import resolve_chunking_config
from phentrieve.text_processing.full_text_service import (
    LLMCancelToken,
    run_full_text_service,
)
from phentrieve.text_processing.pipeline import TextProcessingPipeline
from phentrieve.utils import normalize_id, resolve_language

logger = logging.getLogger("phentrieve.mcp")

McpResult = dict[str, Any]

# Raised by phentrieve.llm.preprocessing.build_extraction_groups.
_TEXT_TOO_LONG_MARKER = "chunk exceeds max_prompt_tokens"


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
    from api.services.text_processing_execution import (
        query_slots,
        run_inference_in_thread,
    )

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
            detect_query_assertion=True,
            # The raw request language, as on REST: "auto" lets assertion
            # detection try every language, because language detection is
            # unreliable on short queries.
            query_assertion_language=language or "auto",
            debug=False,
            multi_vector=DEFAULT_MULTI_VECTOR,
        ),
        timeout_seconds=30.0 if len(text) < 500 else 60.0,
        # Same reserved pool as REST /query, so long extractions cannot block search.
        slots=query_slots,
    )
    results = result.get("results", [])
    # R3: cap each result's synonym list in the response (the attribution layer
    # keeps the full list); include_details otherwise dumps it uncapped.
    for record in results:
        if isinstance(record, dict):
            cap_response_synonyms(record)
    # "unknown" when detection failed: never let that read as an affirmed query.
    return {
        "query_assertion_status": result.get("original_query_assertion_status")
        or UNKNOWN,
        "query_experiencer": result.get("original_query_experiencer") or UNKNOWN,
        "results": results,
    }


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
    cancel_event: LLMCancelToken | None = None,
    service: Any = run_full_text_service,
) -> McpResult:
    extra_kwargs = (
        _retriever_kwargs(retriever) if service is run_full_text_service else {}
    )
    if cancel_event is not None:
        extra_kwargs["cancel_event"] = cancel_event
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
    if cancel_event is not None:
        extra_kwargs["cancel_event"] = cancel_event
    if cancel_event is not None and cancel_event.is_set():
        raise TimeoutError("MCP fallback cancelled before inference")

    # Acquire an inference slot when running inside an AnyIO worker thread (the
    # LLM caller holds only an LLM slot, so network I/O does not starve CPU).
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

    # Typed, non-retryable error instead of the provider's opaque RuntimeError;
    # injected services bypass the real provider, so only probe the real one.
    if (
        not allow_standard_fallback
        and service is run_full_text_service
        and _probe_llm_backend() == "unconfigured"
    ):
        raise McpToolError(
            "upstream_unavailable",
            "No LLM backend is configured on this server. Use extract_hpo_terms, "
            "or retry with allow_standard_fallback=true.",
            details={
                "retryable": False,
                "recovery_action": "reformulate_input",
                "llm_backend": "unconfigured",
            },
        )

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
    except Exception as exc:
        # Only refund if no paid provider call started; after spend, keep the reservation.
        if quota_status is not None and active_cancel_event.llm_calls_started == 0:
            release_llm_quota(quota_status)
        if not allow_standard_fallback or active_cancel_event.is_set():
            # The one library ValueError here that the caller can fix.
            if isinstance(exc, ValueError) and _TEXT_TOO_LONG_MARKER in str(exc):
                raise McpToolError(
                    "invalid_input",
                    "The text has a passage without sentence breaks that is too long "
                    "for LLM extraction; split it into shorter sentences or texts.",
                    details={"field": "text"},
                ) from exc
            raise
        logger.warning("mcp_llm_fallback_to_standard cause=%s", describe_exception(exc))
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
# What the extract and search tools return per term, plus the export request fields.
# Any other key is rejected: {"negated": true} or {"person": "mother"} would
# otherwise be exported as an observed finding of the patient.
_EXPORT_PHENOTYPE_KEYS = frozenset(
    {
        *("hpo_id", "id", "label", "name", "definition", "synonyms"),
        *("synonyms_truncated", "assertion", "assertion_status", "status"),
        *("excluded", "experiencer", "temporality", "certainty", "modifiers"),
        *("score", "avg_score", "confidence", "similarity", "confidence_band"),
        *("max_score_from_evidence", "component_scores", "rank", "count"),
        *("evidence", "evidence_text", "evidence_count", "evidence_records"),
        *("chunks", "chunk_ids", "source_chunk_ids", "top_evidence_chunk_idx"),
        *("top_evidence_chunk_id", "invalid_chunk_reference_count"),
        *("text_attributions", "negated_qualifier", "qualifier_surface_text"),
        *("match_method", "source_mode", "warnings"),
    }
)


def _reject_unreadable_polarity(p: dict[str, Any], idx: int) -> None:
    """Reject unknown keys and fields that contradict each other."""
    unknown = sorted(str(key) for key in p if key not in _EXPORT_PHENOTYPE_KEYS)
    if unknown:
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}] has unknown keys: {', '.join(unknown)[:200]}. State "
            "the polarity as `assertion` and the person as `experiencer`. Nothing "
            "was exported.",
            details={
                "field": f"phenotypes[{idx}]",
                "allowed_values": sorted(_EXPORT_PHENOTYPE_KEYS),
            },
        )
    if has_conflicting_assertions(p):
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}]: assertion, assertion_status and status contradict "
            "each other; send only `assertion`. Nothing was exported.",
            details={"field": f"phenotypes[{idx}].assertion"},
        )


def _unrecognized_value(idx: int, key: str, allowed: tuple[str, ...]) -> McpToolError:
    # The value itself is not echoed: it is free text written by the caller.
    return McpToolError(
        "invalid_input",
        f"phenotypes[{idx}].{key} is not a recognized value; use one of: "
        f"{', '.join(allowed)}. Nothing was exported.",
        details={"field": f"phenotypes[{idx}].{key}", "allowed_values": list(allowed)},
    )


def _resolve_export_status(p: dict[str, Any], idx: int) -> tuple[str, str]:
    """Return the canonical ``(assertion, experiencer)`` of a phenotype dict.

    Callers write these dicts by hand, so an unrecognized assertion, experiencer
    or ``excluded`` flag is rejected instead of being read as an observed finding
    of the patient. ``excluded: true`` is authoritative over the assertion (#407).
    An assertion that is null or empty was not determined: ``unknown``.
    """
    raw_assertion = first_assertion_value(p)
    experiencer = parse_experiencer(p.get("experiencer"))
    if experiencer is None:
        raise _unrecognized_value(idx, "experiencer", EXPERIENCER_VALUES)
    # Legacy extractor output carries family-ness in the assertion (B1/B2).
    if is_family_history_assertion(raw_assertion):
        return UNKNOWN, FAMILY_HISTORY
    assertion = parse_assertion(raw_assertion)
    if assertion is None:
        raise _unrecognized_value(idx, "assertion", ASSERTION_VALUES)
    try:
        excluded = parse_excluded_flag(p.get("excluded"))
    except ValueError as exc:
        raise _unrecognized_value(idx, "excluded", ("true", "false")) from exc
    if excluded is False and is_excluded(assertion):
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}]: excluded is false but the assertion rules the "
            "finding out. Nothing was exported.",
            details={"field": f"phenotypes[{idx}].excluded"},
        )
    # A normalcy verdict is a ruled-out abnormality; uncertain stays uncertain so
    # the exporter can leave it out rather than export it as observed (#399).
    if excluded or is_excluded(assertion):
        assertion = NEGATED
    return assertion, experiencer


def _coerce_export_phenotype(
    request_cls: Any,
    p: dict[str, Any],
    idx: int,
    labels: Mapping[str, str] = MappingProxyType({}),
) -> Any:
    """Map a phenotype dict onto ExportPhenotypeRequest, accepting both the
    canonical {hpo_id, label, assertion} shape and the extractor's
    {id, name, assertion_status} shape, and carrying score -> confidence.
    ``labels`` supplies the HPO label when the dict has none. Returns None for a
    finding that is not the subject's (see :func:`_resolve_export_status`).

    Raises a typed invalid_input error (not a raw KeyError) when the id is
    missing, with a did-you-mean mapping hint (defects M2, H3, M3).
    """
    hpo_id = _phenotype_id(p)
    if not hpo_id:
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}] missing 'hpo_id' (got keys: {sorted(p)}); map "
            "id->hpo_id, name->label, assertion_status->assertion. Hand the "
            "aggregated_hpo_terms from an extract call directly.",
            details={"field": f"phenotypes[{idx}].hpo_id"},
        )
    # Checked here, not only by the schema, so a dropped item is reported by a
    # real term id rather than by arbitrary caller text.
    if not re.fullmatch(r"HP:\d{7}", str(hpo_id)):
        raise McpToolError(
            "invalid_input",
            f"phenotypes[{idx}].hpo_id must be an HPO id such as HP:0001250.",
            details={"field": f"phenotypes[{idx}].hpo_id"},
        )
    _reject_unreadable_polarity(p, idx)
    assertion, experiencer = _resolve_export_status(p, idx)
    # A finding of a relative or another person, or one without a readable
    # assertion, is not a phenotypic feature of the subject. The request schema
    # carries no experiencer, so it has to be left out here.
    reason = drop_reason(assertion, experiencer)
    if reason is not None and reason != "uncertain":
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
        label=p.get("label") or p.get("name") or labels.get(hpo_id) or hpo_id,
        assertion_status=assertion,
        temporality=p.get("temporality"),
        certainty=p.get("certainty"),
        confidence=confidence,
        evidence_text=p.get("evidence_text"),
        source_chunk_ids=chunk_ids,
        match_method=match_method,
        source_mode=source_mode,
        **extra_kwargs,
    )


@contextmanager
def _request_errors_as_invalid_input(prefix: str = "") -> Iterator[None]:
    """Report a request-schema violation as the caller's error, naming the field.

    Only the request models are built under this: a ``ValueError`` from anywhere
    else in the server is a server fault and stays ``internal``.
    """
    try:
        yield
    except PydanticValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        loc = prefix + ".".join(str(part) for part in first.get("loc", ()))
        raise McpToolError(
            "invalid_input",
            f"Invalid input -- `{loc}`: {first['msg']}",
            details={"field": loc},
        ) from exc


def _phenotype_id(p: dict[str, Any]) -> Any:
    return p.get("hpo_id") or p.get("id")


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

    # The lean extract hints and hand-written items may omit the label.
    labels = load_hpo_labels(
        str(_phenotype_id(p))
        for p in phenotypes
        if _phenotype_id(p) and not (p.get("label") or p.get("name"))
    )
    export_phenotypes = []
    dropped: list[dict[str, Any]] = []
    for idx, p in enumerate(phenotypes):
        with _request_errors_as_invalid_input(f"phenotypes[{idx}]."):
            coerced = _coerce_export_phenotype(ExportPhenotypeRequest, p, idx, labels)
        if coerced is None:
            reason = drop_reason(*_resolve_export_status(p, idx))
            dropped.append({"hpo_id": _phenotype_id(p), "reason": reason})
        else:
            export_phenotypes.append(coerced)
    with _request_errors_as_invalid_input("subject."):
        export_subject = ExportSubjectRequest(**subject) if subject else None
    with _request_errors_as_invalid_input():
        export_request = PhenopacketExportRequest(
            case_id=case_id,
            case_label=case_label,
            input_text=input_text,
            subject=export_subject,
            include_annotation_sidecar=include_annotation_sidecar,
            phenotypes=export_phenotypes,
        )
    aggregated = [_map_phenotype_for_export(p) for p in export_request.phenotypes]
    bundle = export_phenopacket_bundle(
        aggregated_results=aggregated,
        input_text=export_request.input_text,
        include_annotation_sidecar=export_request.include_annotation_sidecar,
    )
    # Findings that are not in the packet, so a caller never takes an empty or
    # shorter packet for "nothing was found".
    dropped.extend(bundle.get("dropped_phenotypes") or [])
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
    result["dropped_phenotypes"] = dropped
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


def _probe_llm_backend() -> str:
    """Report configured | unconfigured | error for the public LLM provider."""
    try:
        return "configured" if public_llm_configured() else "unconfigured"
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
