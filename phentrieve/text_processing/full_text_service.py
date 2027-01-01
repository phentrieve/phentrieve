"""Shared full-text service and stable response adapter.

This module provides a thin service boundary that dispatches between standard
and LLM extraction backends while normalizing responses into a stable shape.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import Any

from phentrieve.assertion_vocab import is_excluded
from phentrieve.config import (
    DEFAULT_ASSERTION_CONFIG,
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_LANGUAGE,
    DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
)
from phentrieve.llm.config import (
    DEFAULT_LLM_MODE,
    DEFAULT_LLM_MODEL,
    DEFAULT_PROVIDER_NAME,
)
from phentrieve.llm.evidence_offsets import is_located
from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_phase1 import render_phase1_user_prompt
from phentrieve.llm.pipeline_retry import LLMRequestCancelledError
from phentrieve.llm.preprocessing import (
    build_extraction_groups,
    build_grounded_chunks_from_text_pipeline,
)
from phentrieve.llm.prompts.loader import (
    get_modifier_extraction_prompt,
    get_prompt,
)
from phentrieve.llm.provider import LLMProvider, get_llm_provider
from phentrieve.llm.tools import ToolExecutor
from phentrieve.llm.types import AnnotationMode, LLMPipelineConfig
from phentrieve.text_processing.cleaners import RejoinedText, rejoin_line_break_hyphens
from phentrieve.utils import resolve_language

StableBackendResponse = dict[str, Any]
BackendCallable = Callable[..., StableBackendResponse | Mapping[str, Any] | None]
logger = logging.getLogger(__name__)
MAX_GROUNDED_PHASE1_INPUT_TOKENS = 30000
# Chunks queried between two cancellation checks.
CANCEL_CHECK_CHUNKS = 64


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return []


def _normalize_status(status: Any) -> str:
    if hasattr(status, "value"):
        return str(status.value)
    if status is None:
        return "unknown"
    return str(status)


def _build_provider_factory_kwargs(
    provider_factory: Any,
    **candidate_kwargs: Any,
) -> dict[str, Any]:
    try:
        signature = inspect.signature(provider_factory)
    except (TypeError, ValueError):
        return candidate_kwargs

    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return candidate_kwargs

    return {
        key: value
        for key, value in candidate_kwargs.items()
        if key in signature.parameters
    }


def _retriever_is_multi_vector(retriever: Any) -> bool:
    """Whether a supplied retriever points at a multi-vector index."""
    detect_index_type = getattr(retriever, "detect_index_type", None)
    if callable(detect_index_type):
        return bool(detect_index_type() == "multi_vector")
    return True


@dataclass(frozen=True)
class _PreprocessedGroundedDocument:
    grounded_chunks: list[dict[str, Any]]
    extraction_groups: list[dict[str, Any]]
    phase1_token_counts: dict[str, int] | None = None
    phase1_user_prompt_chars: int = 0


def preprocess_grounded_document(
    *,
    text: str,
    language: str,
    provider: Any,
    extraction_prompt: Any,
    chunking_pipeline_config: list[dict[str, Any]] | None,
    assertion_config: dict[str, Any] | None,
    retrieval_model_name: str,
    include_positions: bool = True,
    sbert_model_for_semantic_chunking: Any | None = None,
) -> _PreprocessedGroundedDocument:
    grounded_chunks = build_grounded_chunks_from_text_pipeline(
        text=text,
        language=language,
        chunking_pipeline_config=chunking_pipeline_config,
        assertion_config=assertion_config,
        retrieval_model_name=retrieval_model_name,
        include_positions=include_positions,
        sbert_model_for_semantic_chunking=sbert_model_for_semantic_chunking,
    )
    extraction_groups: list[dict[str, Any]] = []
    phase1_token_counts: dict[str, int] | None = None
    phase1_user_prompt_chars = 0
    token_count_fn = getattr(provider, "count_tokens", None)
    if callable(token_count_fn):
        try:
            grounded_chunk_payload = [asdict(chunk) for chunk in grounded_chunks]
            user_prompt = render_phase1_user_prompt(
                extraction_prompt=extraction_prompt,
                text=text,
                grounded_chunks=grounded_chunk_payload,
            )
            phase1_user_prompt_chars = (
                len(user_prompt) if isinstance(user_prompt, str) else 0
            )
            system_prompt = extraction_prompt.render_system_prompt()
            if (
                isinstance(provider, LLMProvider)
                and isinstance(system_prompt, str)
                and isinstance(user_prompt, str)
                and len(system_prompt) + len(user_prompt)
                <= MAX_GROUNDED_PHASE1_INPUT_TOKENS * 2
            ):
                total_tokens = 0
            else:
                token_counts = provider.count_tokens(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
                if isinstance(token_counts, Mapping):
                    phase1_token_counts = {
                        str(key): int(value or 0) for key, value in token_counts.items()
                    }
                total_tokens = int(
                    (phase1_token_counts or {}).get("total_tokens")
                    or (phase1_token_counts or {}).get("prompt_tokens")
                    or 0
                )
            if total_tokens > MAX_GROUNDED_PHASE1_INPUT_TOKENS:
                extraction_groups = [
                    asdict(group)
                    for group in build_extraction_groups(
                        grounded_chunks=grounded_chunks,
                        provider=provider,
                        system_prompt=system_prompt,
                        max_prompt_tokens=MAX_GROUNDED_PHASE1_INPUT_TOKENS,
                    )
                ]
        except (NotImplementedError, TypeError):
            extraction_groups = []
    return _PreprocessedGroundedDocument(
        grounded_chunks=[asdict(chunk) for chunk in grounded_chunks],
        extraction_groups=extraction_groups,
        phase1_token_counts=phase1_token_counts,
        phase1_user_prompt_chars=phase1_user_prompt_chars,
    )


def adapt_full_text_response(
    response: Mapping[str, Any] | None,
    *,
    extraction_backend: str,
) -> StableBackendResponse:
    """Normalize backend output into the stable full-text response shape."""
    meta: dict[str, Any] = {}
    processed_chunks: list[Any] = []
    aggregated_hpo_terms: list[Any] = []
    family_history_findings: list[Any] = []
    other_person_findings: list[Any] = []

    if response is not None:
        response_meta = response.get("meta")
        if isinstance(response_meta, Mapping):
            meta.update(response_meta)

        processed_chunks = _coerce_list(
            response.get("processed_chunks") or response.get("chunks")
        )
        aggregated_hpo_terms = _coerce_list(
            response.get("aggregated_hpo_terms") or response.get("aggregated_results")
        )
        # Family-history findings are a distinct list keyed by experiencer; carry
        # them through normalization so both the direct LLM payload path and the
        # generic path preserve them (B2, F4).
        family_history_findings = _coerce_list(response.get("family_history_findings"))
        other_person_findings = _coerce_list(response.get("other_person_findings"))

    meta["extraction_backend"] = extraction_backend
    return {
        "meta": meta,
        "processed_chunks": processed_chunks,
        "aggregated_hpo_terms": aggregated_hpo_terms,
        "family_history_findings": family_history_findings,
        "other_person_findings": other_person_findings,
    }


def _adapt_processed_chunks(
    processed_chunks: list[Mapping[str, Any]],
    chunk_results: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    chunk_result_by_idx = {
        chunk_result.get("chunk_idx"): chunk_result for chunk_result in chunk_results
    }

    adapted_chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(processed_chunks):
        status = chunk.get("status")
        chunk_result = chunk_result_by_idx.get(idx)
        # Without it, a relative's match reads as the patient's.
        experiencer = (chunk.get("assertion_details") or {}).get("experiencer")
        adapted_chunks.append(
            {
                "chunk_id": idx + 1,
                "text": chunk.get("text", ""),
                "status": _normalize_status(status),
                "assertion_details": chunk.get("assertion_details"),
                "hpo_matches": [
                    {
                        "id": match.get("id"),
                        "name": match.get("name"),
                        "score": match.get("score", 0.0),
                        "assertion_status": match.get("assertion_status"),
                        **({"experiencer": experiencer} if experiencer else {}),
                    }
                    for match in _coerce_list(
                        chunk_result.get("matches") if chunk_result else None
                    )
                ],
                "start_char": chunk.get("start_char"),
                "end_char": chunk.get("end_char"),
            }
        )

    return adapted_chunks


def _adapt_aggregated_terms(
    aggregated_results: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    adapted_terms: list[dict[str, Any]] = []
    for term in aggregated_results:
        adapted_term = dict(term)
        source_chunk_ids = [chunk_idx + 1 for chunk_idx in term.get("chunks", [])]
        top_evidence_chunk_idx = term.get("top_evidence_chunk_idx")
        text_attributions: list[dict[str, Any]] = []
        for attribution in _coerce_list(term.get("text_attributions")):
            text_attributions.append(
                {
                    "chunk_id": attribution.get("chunk_idx", 0) + 1,
                    "start_char": attribution.get("start_char"),
                    "end_char": attribution.get("end_char"),
                    "matched_text_in_chunk": attribution.get("matched_text_in_chunk"),
                }
            )

        adapted_term.update(
            {
                "confidence": term.get("confidence", term.get("avg_score", 0.0)),
                "status": term.get("status", term.get("assertion_status", "unknown")),
                "evidence_count": term.get("evidence_count", term.get("count", 0)),
                "source_chunk_ids": source_chunk_ids,
                "max_score_from_evidence": term.get("score", 0.0),
                "top_evidence_chunk_id": (
                    top_evidence_chunk_idx + 1
                    if top_evidence_chunk_idx is not None
                    else None
                ),
                "text_attributions": text_attributions,
                "score": term.get("score", 0.0),
            }
        )
        adapted_terms.append(adapted_term)

    return adapted_terms


def _coerce_chunk_id(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _score_evidence_record(record: Mapping[str, Any]) -> float | None:
    return max(
        (
            score
            for score in (
                _coerce_float(record.get("score")),
                _coerce_float(record.get("confidence")),
                _coerce_float(record.get("retrieval_score")),
            )
            if score is not None
        ),
        default=None,
    )


def _infer_text_attribution_offsets(
    *,
    chunk_text: str,
    matched_text: str | None,
) -> tuple[int | None, int | None]:
    if not matched_text:
        return None, None
    # Search the original string: lowering it first can change its length
    # ("İ" lowers to two code points) and shift every later offset (#411).
    match = re.search(re.escape(matched_text), chunk_text, re.IGNORECASE)
    if match is None:
        return None, None
    return match.start(), match.end()


def _chunk_relative_span(
    chunk: Mapping[str, Any], start_char: Any, end_char: Any
) -> tuple[int, int] | None:
    """Clip a document span to a chunk and make it relative to the chunk start."""
    if not (
        isinstance(start_char, int)
        and isinstance(end_char, int)
        and is_located(chunk.get("start_char"), chunk.get("end_char"))
    ):
        return None
    chunk_start, chunk_end = int(chunk["start_char"]), int(chunk["end_char"])
    start, end = max(start_char, chunk_start), min(end_char, chunk_end)
    if start >= end:
        return None
    return start - chunk_start, end - chunk_start


_WHITESPACE_RUN = re.compile(r"\s+")


def _cleaned_length(raw_prefix: str) -> int:
    """Length of a chunk prefix after chunk cleanup collapsed its whitespace."""
    return len(_WHITESPACE_RUN.sub(" ", raw_prefix).lstrip())


def _raw_to_rejoined_offset(rejoined: RejoinedText, raw_offset: int) -> int:
    """Map an offset in the raw string into ``rejoined.text``."""
    removed = 0
    for index, cut_pos in enumerate(rejoined.cut_positions):
        prev_removed = rejoined.removed_before[index - 1] if index else 0
        cur_removed = rejoined.removed_before[index]
        raw_cut_start = cut_pos + prev_removed
        raw_cut_end = cut_pos + cur_removed
        if raw_offset <= raw_cut_start:
            break
        if raw_offset < raw_cut_end:
            return cut_pos
        removed = cur_removed
    return max(0, raw_offset - removed)


def _cleaned_chunk_span(
    *,
    document_text: str,
    chunk: Mapping[str, Any],
    chunk_text: str,
    span: tuple[int, int],
) -> tuple[int, int]:
    """Map a span relative to the chunk's document slice into its cleaned text.

    Chunk positions point at the raw document slice, while chunk ``text`` has
    its whitespace runs collapsed, optional line-break hyphens rejoined, and
    its ends stripped.
    """
    raw_chunk = document_text[int(chunk["start_char"]) : int(chunk["end_char"])]
    source_text = raw_chunk
    start_offset, end_offset = span
    if _WHITESPACE_RUN.sub(" ", raw_chunk).strip() != chunk_text:
        rejoined = rejoin_line_break_hyphens(raw_chunk)
        if rejoined.text != raw_chunk and (
            _WHITESPACE_RUN.sub(" ", rejoined.text).strip() == chunk_text
            or rejoined.cut_positions
        ):
            source_text = rejoined.text
            start_offset = _raw_to_rejoined_offset(rejoined, span[0])
            end_offset = _raw_to_rejoined_offset(rejoined, span[1])
    start = min(_cleaned_length(source_text[:start_offset]), len(chunk_text))
    end = min(_cleaned_length(source_text[:end_offset]), len(chunk_text))
    return start, max(start, end)


def _adapt_llm_text_attributions(
    evidence_records: list[Mapping[str, Any]],
    *,
    chunk_by_id: Mapping[int, Mapping[str, Any]],
    document_text: str | None = None,
) -> list[dict[str, Any]]:
    text_attributions: list[dict[str, Any]] = []
    seen: set[tuple[int, int | None, int | None, str | None]] = set()

    for record in evidence_records:
        chunk_ids = [
            _coerce_chunk_id(chunk_id) for chunk_id in record.get("chunk_ids", [])
        ]
        record_start, record_end = record.get("start_char"), record.get("end_char")
        if record.get("offset_basis") == "chunk_span":
            # The evidence was not found and the span is the whole cited chunk;
            # showing it would look like an exact quote (#397). Search the
            # chunk for the evidence instead and skip it when absent.
            record_start = record_end = None
        for chunk_id in chunk_ids:
            if chunk_id is None or chunk_id not in chunk_by_id:
                continue
            chunk = chunk_by_id[chunk_id]
            chunk_text = str(chunk.get("text", ""))
            matched_text = record.get("evidence_text") or record.get("phrase")
            # Evidence records carry document offsets, while attributions are
            # relative to their chunk (consumers add the chunk position).
            start_char: int | None
            end_char: int | None
            span = _chunk_relative_span(chunk, record_start, record_end)
            if span is not None:
                if document_text is not None:
                    span = _cleaned_chunk_span(
                        document_text=document_text,
                        chunk=chunk,
                        chunk_text=chunk_text,
                        span=span,
                    )
                start_char, end_char = span
                matched_text = chunk_text[start_char:end_char]
            elif isinstance(record_start, int) and is_located(
                chunk.get("start_char"), chunk.get("end_char")
            ):
                # The evidence span lies outside this cited chunk.
                continue
            else:
                start_char, end_char = _infer_text_attribution_offsets(
                    chunk_text=chunk_text, matched_text=matched_text
                )
            if start_char is None or end_char is None or start_char >= end_char:
                continue
            key = (
                chunk_id,
                start_char,
                end_char,
                matched_text,
            )
            if key in seen:
                continue
            seen.add(key)
            text_attributions.append(
                {
                    "chunk_id": chunk_id,
                    "start_char": start_char,
                    "end_char": end_char,
                    "matched_text_in_chunk": matched_text,
                }
            )

    return text_attributions


def _adapt_llm_aggregated_terms(
    terms: Sequence[Any],
    *,
    grounded_chunks: Sequence[Mapping[str, Any]],
    document_text: str | None = None,
    include_modifier_fields: bool = False,
) -> list[dict[str, Any]]:
    adapted_terms: list[dict[str, Any]] = []
    chunk_by_id = {
        chunk_id: chunk
        for chunk in grounded_chunks
        if (chunk_id := _coerce_chunk_id(chunk.get("chunk_id"))) is not None
    }
    valid_chunk_ids = set(chunk_by_id)

    for term in terms:
        evidence_records = [
            record.model_dump() if hasattr(record, "model_dump") else dict(record)
            for record in getattr(term, "evidence_records", [])
        ]
        evidence_scores = [
            score
            for record in evidence_records
            for score in (
                _coerce_float(record.get("score")),
                _coerce_float(record.get("confidence")),
                _coerce_float(record.get("retrieval_score")),
            )
            if score is not None
        ]
        term_score = _coerce_float(getattr(term, "score", None))
        term_confidence = _coerce_float(getattr(term, "confidence", None))
        max_evidence_score = (
            max(
                [*evidence_scores, term_score]
                if term_score is not None
                else evidence_scores
            )
            if evidence_scores or term_score is not None
            else 0.0
        )
        raw_source_chunk_ids = [
            chunk_id
            for record in evidence_records
            for chunk_id in (
                _coerce_chunk_id(value) for value in record.get("chunk_ids", [])
            )
            if chunk_id is not None
        ]
        invalid_chunk_reference_count = sum(
            1 for chunk_id in raw_source_chunk_ids if chunk_id not in valid_chunk_ids
        )
        source_chunk_ids = sorted(
            {
                chunk_id
                for chunk_id in raw_source_chunk_ids
                if chunk_id in valid_chunk_ids
            }
        )
        if raw_source_chunk_ids and not source_chunk_ids:
            continue
        text_attributions = _adapt_llm_text_attributions(
            evidence_records,
            chunk_by_id=chunk_by_id,
            document_text=document_text,
        )
        top_evidence_chunk_id = None
        top_evidence_score = None
        for record in evidence_records:
            record_score = _score_evidence_record(record)
            if record_score is None:
                continue
            for chunk_id in (
                _coerce_chunk_id(value) for value in record.get("chunk_ids", [])
            ):
                if chunk_id is None or chunk_id not in valid_chunk_ids:
                    continue
                if top_evidence_score is None or record_score > top_evidence_score:
                    top_evidence_score = record_score
                    top_evidence_chunk_id = chunk_id
                break

        adapted_terms.append(
            {
                "id": term.term_id,
                "name": term.label,
                "evidence": term.evidence,
                "status": term.assertion,
                # Who the finding belongs to (proband / family_history / other),
                # orthogonal to the present/negated assertion. Shared by proband
                # and family terms since both flow through this adapter.
                "experiencer": getattr(term, "experiencer", None),
                # current / historical / unknown, orthogonal to the other axes.
                "temporality": getattr(term, "temporality", None),
                # Derived, non-breaking excluded signal (F2): the extract surface
                # still reports the raw pipeline ``status`` (present/negated/...),
                # but a consumer gets the actionable ruled-out flag here too.
                "excluded": is_excluded(term.assertion),
                "evidence_records": evidence_records,
                "confidence": (
                    term_confidence
                    if term_confidence is not None
                    else (term_score if term_score is not None else max_evidence_score)
                ),
                "evidence_count": len(evidence_records),
                "source_chunk_ids": source_chunk_ids,
                "max_score_from_evidence": max_evidence_score,
                "top_evidence_chunk_id": top_evidence_chunk_id
                if top_evidence_chunk_id is not None
                else (source_chunk_ids[0] if source_chunk_ids else None),
                "text_attributions": text_attributions,
                "invalid_chunk_reference_count": invalid_chunk_reference_count,
                "score": term_score if term_score is not None else max_evidence_score,
            }
        )
        # LLM-2: trust the LLM's per-phrase assertion (already set as ``status``).
        # The coarse "all source chunks NegEx-negated -> negated" override is
        # dropped -- it lacked the span-overlap check the standard path has and
        # wrongly flipped a present finding in an "X without Y" chunk to negated.
        negated_qualifier = getattr(term, "negated_qualifier", None)
        if negated_qualifier:
            adapted_terms[-1]["negated_qualifier"] = negated_qualifier
        # B3/F5: carry the negated_qualifier-derived excluded finding's shape.
        # ``match_method="negated_qualifier_derived"`` marks a generated term;
        # ``qualifier_surface_text`` is the retrieved-and-mapped surface Y. Both
        # are truthy-gated so ordinary (non-derived) terms surface unchanged.
        match_method = getattr(term, "match_method", None)
        if match_method:
            adapted_terms[-1]["match_method"] = match_method
            if match_method == "negated_qualifier_derived":
                # B3 coherence fix: the generated term INHERITS the source
                # finding's evidence records verbatim (F5) purely to carry
                # valid ``source_chunk_ids`` past the drop guard above. Those
                # evidence records' text belongs to the SOURCE finding X (the
                # "rash" in "rash without fever"), not to this generated
                # excluded term Y ("fever") -- so the ``text_attributions``
                # computed from them would highlight the wrong span. Suppress
                # the highlight while leaving chunk provenance untouched.
                adapted_terms[-1]["text_attributions"] = []
        qualifier_surface_text = getattr(term, "qualifier_surface_text", None)
        if qualifier_surface_text:
            adapted_terms[-1]["qualifier_surface_text"] = qualifier_surface_text
        raw_modifiers = getattr(term, "modifiers", None) or []
        adapted_modifiers = [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
            for item in raw_modifiers
        ]
        if adapted_modifiers or include_modifier_fields:
            adapted_terms[-1]["modifiers"] = adapted_modifiers
        raw_warnings = getattr(term, "warnings", None) or []
        adapted_warnings = [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
            for item in raw_warnings
        ]
        if adapted_warnings:
            adapted_terms[-1]["warnings"] = adapted_warnings

    return adapted_terms


def _adapt_llm_processed_chunks(
    grounded_chunks: Sequence[Mapping[str, Any]],
    adapted_terms: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    matches_by_chunk_id: dict[int, list[dict[str, Any]]] = {
        chunk_id: []
        for chunk in grounded_chunks
        if (chunk_id := _coerce_chunk_id(chunk.get("chunk_id"))) is not None
    }

    for term in adapted_terms:
        for chunk_id in term.get("source_chunk_ids", []):
            if chunk_id not in matches_by_chunk_id:
                continue
            match = {
                "id": term.get("id"),
                "name": term.get("name"),
                "score": term.get("score", 0.0),
                "assertion_status": term.get("status", "unknown"),
            }
            if term.get("experiencer"):
                match["experiencer"] = term["experiencer"]
            matches_by_chunk_id[chunk_id].append(match)

    adapted_chunks: list[dict[str, Any]] = []
    for chunk in grounded_chunks:
        chunk_id = _coerce_chunk_id(chunk.get("chunk_id"))
        if chunk_id is None:
            continue
        adapted_chunks.append(
            {
                "chunk_id": chunk_id,
                "text": chunk.get("text", ""),
                "status": _normalize_status(chunk.get("status")),
                "assertion_details": chunk.get("assertion_details"),
                "hpo_matches": matches_by_chunk_id.get(chunk_id, []),
                "start_char": chunk.get("start_char"),
                "end_char": chunk.get("end_char"),
            }
        )

    return adapted_chunks


def adapt_standard_response(
    pipeline_result: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
    extraction_result: tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]
    | Mapping[str, Any]
    | None,
    extra_meta: dict[str, Any] | None = None,
    family_results: Sequence[Mapping[str, Any]] = (),
) -> StableBackendResponse:
    """Convert pipeline and extraction outputs into the stable response shape.

    extra_meta: optional dict merged into the response's meta block. Used by
    adaptive rechunking to surface its meta.adaptive_rechunking summary.
    Canonical keys (extraction_backend, num_processed_chunks,
    num_aggregated_hpo_terms) always win on conflict.
    """
    if isinstance(pipeline_result, Mapping):
        processed_chunks = _coerce_list(
            pipeline_result.get("processed_chunks") or pipeline_result.get("chunks")
        )
    else:
        processed_chunks = _coerce_list(pipeline_result)

    if isinstance(extraction_result, Mapping):
        aggregated_results = _coerce_list(
            extraction_result.get("aggregated_hpo_terms")
            or extraction_result.get("aggregated_results")
        )
        chunk_results = _coerce_list(
            extraction_result.get("chunk_results")
            or extraction_result.get("detailed_chunk_results")
        )
    elif extraction_result is None:
        aggregated_results = []
        chunk_results = []
    else:
        aggregated_results = list(extraction_result[0])
        chunk_results = list(extraction_result[1])

    adapted_chunks = _adapt_processed_chunks(processed_chunks, chunk_results)
    adapted_terms = _adapt_aggregated_terms(aggregated_results)

    # Build meta starting from extra_meta so canonical keys override.
    meta_block: dict[str, Any] = dict(extra_meta or {})
    meta_block["num_processed_chunks"] = len(adapted_chunks)
    meta_block["num_aggregated_hpo_terms"] = len(adapted_terms)

    return adapt_full_text_response(
        {
            "meta": meta_block,
            "processed_chunks": adapted_chunks,
            "aggregated_hpo_terms": adapted_terms,
            "family_history_findings": _adapt_aggregated_terms(list(family_results)),
        },
        extraction_backend="standard",
    )


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise LLMRequestCancelledError("Text processing cancelled by caller")


class _CancellableRetriever:
    """Retriever view that checks for cancellation between batches of chunks."""

    _BATCHED_METHODS = frozenset({"query_batch", "query_batch_multi_vector"})

    def __init__(self, retriever: Any, cancel_event: threading.Event) -> None:
        self._retriever = retriever
        self._cancel_event = cancel_event

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._retriever, name)
        if name not in self._BATCHED_METHODS:
            return attribute

        def query_in_batches(texts: list[str], **kwargs: Any) -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            for start in range(0, len(texts), CANCEL_CHECK_CHUNKS):
                _raise_if_cancelled(self._cancel_event)
                batch = texts[start : start + CANCEL_CHECK_CHUNKS]
                results.extend(attribute(texts=batch, **kwargs))
            return results

        return query_in_batches


def _family_chunk_indices(processed_chunks: Sequence[Mapping[str, Any]]) -> set[int]:
    """Indices of the chunks that are about a relative, not the patient."""
    from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

    return {
        idx
        for idx, chunk in enumerate(processed_chunks)
        if (chunk.get("assertion_details") or {}).get("experiencer")
        == FAMILY_EXPERIENCER
    }


def _aggregate_by_experiencer(
    processed_chunks: Sequence[Mapping[str, Any]],
    chunk_results: list[dict[str, Any]],
    *,
    min_confidence_for_aggregated: float,
    include_details: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate matches into separate patient and family term lists."""
    from phentrieve.text_processing._hpo_extraction_helpers import (
        aggregate_and_rank,
        build_evidence_map,
        load_term_details,
    )
    from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

    synonyms_cache, definitions_cache = load_term_details(
        all_hpo_ids={
            match["id"]
            for chunk_result in chunk_results
            for match in chunk_result.get("matches", [])
        },
        include_details=include_details,
    )

    def aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return aggregate_and_rank(
            evidence_map=build_evidence_map(
                chunk_results=results,
                hpo_synonyms_cache=synonyms_cache,
            ),
            min_confidence_for_aggregated=min_confidence_for_aggregated,
            hpo_synonyms_cache=synonyms_cache,
            hpo_definitions_cache=definitions_cache,
            include_details=include_details,
        )

    family_idx = _family_chunk_indices(processed_chunks)
    patient_terms = aggregate(
        [c for c in chunk_results if c["chunk_idx"] not in family_idx]
    )
    family_terms = aggregate([c for c in chunk_results if c["chunk_idx"] in family_idx])
    for term in family_terms:
        term["experiencer"] = FAMILY_EXPERIENCER
    return patient_terms, family_terms


def run_standard_backend(
    *, text: str, cancel_event: threading.Event | None = None, **kwargs: Any
) -> StableBackendResponse:
    """Run the existing pipeline and extraction orchestrator for standard mode.

    Raises:
        LLMRequestCancelledError: If ``cancel_event`` is set before the work is
            done. It is checked between stages and between batches of chunks.
    """
    _raise_if_cancelled(cancel_event)
    from phentrieve.embeddings import load_embedding_model
    from phentrieve.retrieval.dense_retriever import DenseRetriever
    from phentrieve.text_processing.hpo_extraction_orchestrator import (
        orchestrate_hpo_extraction,
    )
    from phentrieve.text_processing.pipeline import TextProcessingPipeline

    text_pipeline = kwargs.pop("text_pipeline", None)
    retriever = kwargs.pop("retriever", None)

    language = kwargs.pop("language", DEFAULT_LANGUAGE)
    chunking_pipeline_config = kwargs.pop("chunking_pipeline_config", None)
    assertion_config = kwargs.pop("assertion_config", None) or dict(
        DEFAULT_ASSERTION_CONFIG
    )
    include_positions = kwargs.pop("include_positions", False)
    retrieval_model_name = kwargs.pop("retrieval_model_name", DEFAULT_MODEL)
    sbert_model_for_semantic_chunking = kwargs.pop(
        "sbert_model_for_semantic_chunking", None
    )

    from phentrieve.retrieval.model_policy import lookup_release_model_spec

    def _load_model_with_policy(model_name: str) -> Any:
        spec = lookup_release_model_spec(model_name)
        if spec is not None:
            return load_embedding_model(
                model_name,
                trust_remote_code=spec.trust_remote_code,
                revision=spec.revision,
                code_revision=spec.code_revision,
            )
        return load_embedding_model(model_name)

    retrieval_model: Any | None = None
    if text_pipeline is None:
        if chunking_pipeline_config is None:
            from phentrieve.config import get_default_chunk_pipeline_config

            chunking_pipeline_config = get_default_chunk_pipeline_config()
        if sbert_model_for_semantic_chunking is None:
            retrieval_model = _load_model_with_policy(retrieval_model_name)
            sbert_model_for_semantic_chunking = retrieval_model

        text_pipeline = TextProcessingPipeline(
            language=language,
            chunking_pipeline_config=chunking_pipeline_config,
            assertion_config=assertion_config,
            sbert_model_for_semantic_chunking=sbert_model_for_semantic_chunking,
        )

    if retriever is None:
        # Queries have to be encoded by the model that built the index; the
        # chunking model may be another one. Loaded models are cached, so this is
        # free when both are the same.
        if retrieval_model is None:
            retrieval_model = _load_model_with_policy(retrieval_model_name)
        retriever = DenseRetriever.from_model_name(
            model=retrieval_model,
            model_name=retrieval_model_name,
            multi_vector=DEFAULT_MULTI_VECTOR,
        )
        if retriever is None:
            raise RuntimeError(
                f"Failed to initialize dense retriever for model '{retrieval_model_name}'"
            )

    _raise_if_cancelled(cancel_event)
    processed_chunks = text_pipeline.process(text, include_positions=include_positions)
    if not processed_chunks:
        return adapt_standard_response([], ([], []))

    text_chunks = [chunk["text"] for chunk in processed_chunks]
    assertion_statuses: list[str | None] = [
        _normalize_status(chunk.get("status")) for chunk in processed_chunks
    ]
    # Per-chunk negated concept text(s) from assertion detection, used to negate
    # only the matches whose phrase overlaps a negated scope (defect D1).
    chunk_negated_scope_texts: list[list[str]] = [
        list((chunk.get("assertion_details") or {}).get("negated_scope_texts") or [])
        for chunk in processed_chunks
    ]

    # Pop kwargs once so the values are reusable across initial + adaptive paths.
    num_results_per_chunk = kwargs.pop("num_results_per_chunk", 10)
    chunk_retrieval_threshold = kwargs.pop(
        "chunk_retrieval_threshold", DEFAULT_CHUNK_RETRIEVAL_THRESHOLD
    )
    top_term_per_chunk = kwargs.pop("top_term_per_chunk", False)
    min_confidence_for_aggregated = kwargs.pop(
        "min_confidence_for_aggregated", DEFAULT_MIN_CONFIDENCE_AGGREGATED
    )
    include_details = kwargs.pop("include_details", False)

    adaptive_cfg = kwargs.pop("adaptive_rechunking", None)
    adaptive_enabled = adaptive_cfg is not None and getattr(
        adaptive_cfg, "enabled", False
    )
    # Findings of relatives leave the patient's aggregate (#400), and adaptive
    # rechunking changes the matches. Both aggregate once afterwards, which
    # avoids double load_term_details/build_evidence_map.
    aggregate_later = adaptive_enabled or bool(_family_chunk_indices(processed_chunks))
    orchestrate_kwargs: dict[str, Any] = {}
    if aggregate_later:
        orchestrate_kwargs["skip_aggregation"] = True

    if cancel_event is not None:
        _raise_if_cancelled(cancel_event)
        retriever = _CancellableRetriever(retriever, cancel_event)
    extraction_result = orchestrate_hpo_extraction(
        text_chunks=text_chunks,
        retriever=retriever,
        num_results_per_chunk=num_results_per_chunk,
        chunk_retrieval_threshold=chunk_retrieval_threshold,
        language=language,
        top_term_per_chunk=top_term_per_chunk,
        min_confidence_for_aggregated=min_confidence_for_aggregated,
        assertion_statuses=assertion_statuses,
        include_details=include_details,
        chunk_negated_scope_texts=chunk_negated_scope_texts,
        **orchestrate_kwargs,
    )
    aggregated_results = extraction_result.aggregated_results
    chunk_results = extraction_result.chunk_results

    # Adaptive rechunking - opt-in. No behavior change when config is absent
    # or disabled.
    adaptive_meta: dict[str, Any] | None = None
    if adaptive_enabled:
        from phentrieve.retrieval.adaptive_rechunker import run_adaptive_rechunking

        rechunk = run_adaptive_rechunking(
            processed_chunks=processed_chunks,
            chunk_results=chunk_results,
            raw_query_results=extraction_result.raw_query_results,
            retriever=retriever,
            language=language,
            config=adaptive_cfg,
            num_results_per_chunk=num_results_per_chunk,
            chunk_retrieval_threshold=chunk_retrieval_threshold,
            assertion_statuses=assertion_statuses,
            top_term_per_chunk=top_term_per_chunk,
            # A caller-owned pipeline brings its own assertion settings.
            assertion_config=getattr(
                text_pipeline, "assertion_config", assertion_config
            ),
        )
        processed_chunks = rechunk.processed_chunks
        chunk_results = rechunk.chunk_results
        adaptive_meta = rechunk.meta

    _raise_if_cancelled(cancel_event)
    family_results: list[dict[str, Any]] = []
    if aggregate_later:
        aggregated_results, family_results = _aggregate_by_experiencer(
            processed_chunks,
            chunk_results,
            min_confidence_for_aggregated=min_confidence_for_aggregated,
            include_details=include_details,
        )

    return adapt_standard_response(
        processed_chunks,
        (aggregated_results, chunk_results),
        extra_meta={"adaptive_rechunking": adaptive_meta} if adaptive_meta else None,
        family_results=family_results,
    )


def run_llm_backend(*, text: str, **kwargs: Any) -> StableBackendResponse:
    """Run the shared LLM backend through the full-text service boundary."""
    llm_provider = kwargs.get("llm_provider") or os.getenv("PHENTRIEVE_LLM_PROVIDER")
    llm_model = (
        kwargs.get("llm_model")
        or os.getenv("PHENTRIEVE_LLM_MODEL")
        or DEFAULT_LLM_MODEL
    )
    # The provider resolver reads the environment itself and ignores it for Gemini.
    llm_base_url = kwargs.get("llm_base_url")

    llm_mode = (kwargs.get("llm_mode") or "two_phase").strip()
    if llm_mode != DEFAULT_LLM_MODE:
        raise ValueError(
            f"Unsupported LLM mode: {llm_mode!r}. Expected {DEFAULT_LLM_MODE!r}."
        )
    llm_internal_mode = kwargs.get("llm_internal_mode", "whole_document_grounded")
    if llm_internal_mode not in {
        "whole_document_legacy",
        "whole_document_grounded",
    }:
        raise ValueError(
            "Unsupported llm_internal_mode: "
            f"{llm_internal_mode!r}. Expected 'whole_document_legacy' or "
            "'whole_document_grounded'."
        )

    provider_factory = kwargs.get("provider_factory") or get_llm_provider
    pipeline_factory = kwargs.get("pipeline_factory") or TwoPhaseLLMPipeline

    logger.info("Running LLM backend: model=%s, mode=%s", llm_model, llm_mode)
    logger.debug(
        "LLM backend request context: language=%s, text_chars=%d",
        kwargs.get("language") or "en",
        len(text),
    )

    provider_candidates: dict[str, Any] = {
        "llm_model": llm_model,
        "llm_provider": llm_provider,
        "llm_base_url": llm_base_url,
    }
    if kwargs.get("seed") is not None:
        provider_candidates["seed"] = kwargs["seed"]
    provider_factory_kwargs = _build_provider_factory_kwargs(
        provider_factory,
        **provider_candidates,
    )
    provider = provider_factory(**provider_factory_kwargs)
    try:
        cancel_event = kwargs.get("cancel_event")
        if cancel_event is not None:
            # Lets the provider also stop while it waits between its own retries.
            cancellable: Any = provider
            with suppress(AttributeError):
                cancellable.cancel_event = cancel_event
            provider.run_structured_prompt = _stop_when_cancelled(  # type: ignore[method-assign]
                provider.run_structured_prompt, cancel_event, provider
            )
        extract_modifiers = bool(kwargs.get("extract_modifiers", False))
        ontology_profile = kwargs.get("ontology_profile")
        resolved_language = resolve_language(
            kwargs.get("language"), text, default_lang=DEFAULT_LANGUAGE
        )
        extraction_prompt = (
            get_modifier_extraction_prompt(resolved_language)
            if extract_modifiers
            else get_prompt(AnnotationMode.TWO_PHASE, resolved_language)
        )
        grounded_chunks: list[dict[str, Any]] = []
        extraction_groups: list[dict[str, Any]] = []
        active_extraction_groups: list[dict[str, Any]] = []
        if llm_internal_mode == "whole_document_grounded":
            preprocessed = preprocess_grounded_document(
                text=text,
                language=resolved_language,
                provider=provider,
                extraction_prompt=extraction_prompt,
                chunking_pipeline_config=kwargs.get("chunking_pipeline_config"),
                assertion_config=kwargs.get("assertion_config"),
                retrieval_model_name=kwargs.get("retrieval_model_name", DEFAULT_MODEL),
                sbert_model_for_semantic_chunking=kwargs.get(
                    "sbert_model_for_semantic_chunking"
                ),
            )
            grounded_chunks = preprocessed.grounded_chunks
            extraction_groups = preprocessed.extraction_groups
            active_extraction_groups = (
                extraction_groups if len(extraction_groups) > 1 else []
            )
            logger.info(
                "LLM grounding summary: language=%s chunks=%d groups=%d mode=%s",
                resolved_language,
                len(grounded_chunks),
                len(extraction_groups),
                llm_internal_mode,
            )
            try:
                if active_extraction_groups:
                    grouped_prompt_tokens_total = sum(
                        int(group.get("estimated_prompt_tokens", 0) or 0)
                        for group in active_extraction_groups
                    )
                    grouped_prompt_tokens_max = max(
                        (
                            int(group.get("estimated_prompt_tokens", 0) or 0)
                            for group in active_extraction_groups
                        ),
                        default=0,
                    )
                    grouped_prompt_chars_total = sum(
                        len(str(group.get("text", "")))
                        for group in active_extraction_groups
                    )
                    logger.debug(
                        "LLM phase1 preflight: grouped_prompt_tokens_max=%s grouped_prompt_tokens_total=%s grouped_prompt_chars_total=%s text_chars=%d grounded_chunks=%d extraction_groups=%d",
                        grouped_prompt_tokens_max,
                        grouped_prompt_tokens_total,
                        grouped_prompt_chars_total,
                        len(text),
                        len(grounded_chunks),
                        len(active_extraction_groups),
                    )
                    if grouped_prompt_tokens_max > MAX_GROUNDED_PHASE1_INPUT_TOKENS:
                        logger.warning(
                            "LLM phase1 grouped prompt exceeds configured token budget"
                        )
                elif preprocessed.phase1_token_counts is not None:
                    token_counts = preprocessed.phase1_token_counts
                    logger.debug(
                        "LLM phase1 preflight: prompt_tokens=%s total_tokens=%s text_chars=%d grounded_chunks=%d extraction_groups=%d user_prompt_chars=%d",
                        token_counts.get("prompt_tokens"),
                        token_counts.get("total_tokens"),
                        len(text),
                        len(grounded_chunks),
                        len(active_extraction_groups),
                        preprocessed.phase1_user_prompt_chars,
                    )
                    if (
                        int(token_counts.get("total_tokens", 0) or 0)
                        > MAX_GROUNDED_PHASE1_INPUT_TOKENS
                    ):
                        logger.warning(
                            "LLM phase1 prompt exceeds configured token budget"
                        )
                else:
                    logger.debug("Provider does not support token preflight counting")
            except (AttributeError, NotImplementedError):
                logger.debug("Provider does not support token preflight counting")

        # Hand a caller-owned (e.g. API-cached) retriever to the tool executor so
        # the pipeline does not open a new Chroma collection per request. Without
        # one, the executor opens the index of the requested retrieval model; the
        # pipeline's own default would open the default model's.
        retriever = kwargs.get("retriever")
        tool_executor = ToolExecutor(
            retriever=retriever,
            model_name=kwargs.get("retrieval_model_name", DEFAULT_MODEL),
            multi_vector=(
                DEFAULT_MULTI_VECTOR
                if retriever is None
                else _retriever_is_multi_vector(retriever)
            ),
        )
        pipeline = pipeline_factory(
            **_build_provider_factory_kwargs(
                pipeline_factory, provider=provider, tool_executor=tool_executor
            )
        )
        resolved_provider_name = getattr(provider, "provider_name", None)
        if not isinstance(resolved_provider_name, str) or not resolved_provider_name:
            resolved_provider_name = llm_provider or DEFAULT_PROVIDER_NAME

        resolved_model_name = getattr(provider, "model_name", None)
        if not isinstance(resolved_model_name, str) or not resolved_model_name:
            resolved_model_name = llm_model
        resolved_base_url = getattr(provider, "base_url", None)
        if not isinstance(resolved_base_url, str) or not resolved_base_url:
            resolved_base_url = llm_base_url

        pipeline_kwargs: dict[str, Any] = {
            "text": text,
            "grounded_chunks": grounded_chunks,
            "config": LLMPipelineConfig(
                provider=resolved_provider_name,
                model=resolved_model_name,
                base_url=resolved_base_url,
                mode=llm_mode,
                language=resolved_language,
                extract_modifiers=extract_modifiers,
                ontology_profile=ontology_profile,
            ),
        }
        if llm_internal_mode == "whole_document_grounded" and active_extraction_groups:
            pipeline_kwargs["extraction_groups"] = active_extraction_groups
        result = pipeline.run(**pipeline_kwargs)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    phase_counts = dict(result.meta.phase_counts)
    phase_request_counts = dict(result.meta.phase_request_counts)
    phase_timings = dict(getattr(result.meta, "phase_timings", {}) or {})
    trace = dict(result.meta.trace)

    adapted_terms = _adapt_llm_aggregated_terms(
        result.terms,
        grounded_chunks=grounded_chunks,
        document_text=text,
        include_modifier_fields=extract_modifiers,
    )
    adapted_family = _adapt_llm_aggregated_terms(
        getattr(result, "family_history_findings", []),
        grounded_chunks=grounded_chunks,
        document_text=text,
        include_modifier_fields=extract_modifiers,
    )
    adapted_other = _adapt_llm_aggregated_terms(
        getattr(result, "other_person_findings", []),
        grounded_chunks=grounded_chunks,
        document_text=text,
        include_modifier_fields=extract_modifiers,
    )
    if kwargs.get("include_details"):
        from phentrieve.text_processing._hpo_extraction_helpers import (
            load_term_details,
        )

        all_term_lists = (adapted_terms, adapted_family, adapted_other)
        hpo_ids = {
            str(term["id"])
            for terms in all_term_lists
            for term in terms
            if term.get("id")
        }
        synonyms_cache, definitions_cache = load_term_details(
            all_hpo_ids=hpo_ids,
            include_details=True,
        )
        for terms in all_term_lists:
            for term in terms:
                hpo_id = str(term.get("id") or "")
                if not hpo_id:
                    continue
                term["definition"] = definitions_cache.get(hpo_id)
                term["synonyms"] = synonyms_cache.get(hpo_id, [])
    adapted_chunks = _adapt_llm_processed_chunks(grounded_chunks, adapted_terms)

    meta_payload: dict[str, Any] = {
        "extraction_backend": "llm",
        "llm_provider": result.meta.llm_provider,
        "llm_model": result.meta.llm_model,
        "llm_mode": result.meta.llm_mode,
        "llm_internal_mode": llm_internal_mode,
        "prompt_version": result.meta.prompt_version,
        "num_processed_chunks": len(adapted_chunks),
        "num_aggregated_hpo_terms": len(adapted_terms),
        "token_input": result.meta.token_input,
        "token_output": result.meta.token_output,
        "token_count_source": getattr(result.meta, "token_count_source", None),
        "token_usage": dict(getattr(result.meta, "token_usage", {}) or {}),
        "observability": {
            "request_count": int(result.meta.request_count or 0),
            # Per-phase wall-clock so the multi-second LLM latency is
            # explainable (chunking vs phase1 vs phase2a vs phase2b).
            "phase_timings": phase_timings,
            **phase_counts,
            "phase2b_local_accept_count": int(
                phase_counts.get("phase2b_local_accept_count", 0) or 0
            ),
            "phase2b_deferred_count": int(
                phase_counts.get("phase2b_deferred_count", 0) or 0
            ),
            "phase2b_no_candidate_skip_count": int(
                phase_counts.get("phase2b_no_candidate_skip_count", 0) or 0
            ),
            "grounded_chunks": len(grounded_chunks),
            "extraction_groups": len(active_extraction_groups),
            "failed_groups": int(phase_counts.get("phase1_failed_groups", 0) or 0),
            "deduplicated_phase1_mentions": _count_deduplicated_phase1_mentions(trace),
            "deduplicated_unresolved_mappings": _count_deduplicated_mappings(trace),
            "phase1_completed_groups": int(
                phase_counts.get("phase1_completed_groups", 0) or 0
            ),
            "phase1_failed_groups": int(
                phase_counts.get("phase1_failed_groups", 0) or 0
            ),
            "phase1_partial_failures": int(
                phase_counts.get("phase1_partial_failures", 0) or 0
            ),
            "phase1_requests": int(phase_request_counts.get("phase1_requests", 0) or 0),
            "phase2b_llm_requests": int(
                phase_request_counts.get("phase2b_llm_requests", 0) or 0
            ),
        },
    }
    if extract_modifiers:
        meta_payload["extract_modifiers"] = True

    result_payload: dict[str, Any] = {
        "meta": meta_payload,
        "processed_chunks": adapted_chunks,
        "aggregated_hpo_terms": adapted_terms,
        "family_history_findings": adapted_family,
        "other_person_findings": adapted_other,
    }

    logger.info(
        "LLM backend completed: model=%s, mode=%s, terms=%d",
        result.meta.llm_model,
        result.meta.llm_mode,
        len(result.terms),
    )
    return result_payload


def _count_deduplicated_phase1_mentions(trace: dict[str, Any]) -> int:
    phase1_trace = trace.get("phase1")
    if not isinstance(phase1_trace, dict):
        return 0
    phase1_groups = phase1_trace.get("groups", [])
    phase1_extracted = phase1_trace.get("extracted", [])
    if not isinstance(phase1_groups, list) or not isinstance(phase1_extracted, list):
        return 0
    raw_mentions = sum(
        int(group.get("extracted_count", 0) or 0)
        for group in phase1_groups
        if isinstance(group, dict)
    )
    return max(raw_mentions - len(phase1_extracted), 0)


def _count_deduplicated_mappings(trace: dict[str, Any]) -> int:
    phase2b_llm_trace = trace.get("phase2b_llm")
    if not isinstance(phase2b_llm_trace, dict):
        return 0
    resolved = phase2b_llm_trace.get("resolved", [])
    if not isinstance(resolved, list):
        return 0
    unique_keys = {
        (
            str(item.get("phrase", "")),
            str(item.get("category", "")),
            str(item.get("selected_id", "")),
            str(item.get("term_id", "")),
            str(item.get("label", "")),
            str(item.get("assertion", "")),
            bool(item.get("local_fallback", False)),
            str(item.get("match_method", "")),
        )
        for item in resolved
        if isinstance(item, dict)
    }
    return max(len(resolved) - len(unique_keys), 0)


class FullTextService:
    """Dispatch between full-text extraction backends and normalize responses."""

    def __init__(
        self,
        *,
        standard_backend: BackendCallable,
        llm_backend: BackendCallable,
    ) -> None:
        self._standard_backend = standard_backend
        self._llm_backend = llm_backend

    def process(
        self,
        *,
        text: str,
        extraction_backend: str,
        **kwargs: Any,
    ) -> StableBackendResponse:
        backend_name = extraction_backend.strip().lower()
        if backend_name not in {"standard", "llm"}:
            raise ValueError(
                f"Unsupported extraction backend: {extraction_backend!r}. "
                "Expected one of: standard, llm."
            )
        backend = self._llm_backend if backend_name == "llm" else self._standard_backend
        response = backend(text=text, **kwargs)
        return adapt_full_text_response(response, extraction_backend=backend_name)


_DEFAULT_FULL_TEXT_SERVICE = FullTextService(
    standard_backend=run_standard_backend,
    llm_backend=run_llm_backend,
)


class LLMCancelToken(threading.Event):
    """Set when the caller goes away; counts the paid LLM calls.

    ``llm_calls_started`` counts calls that are running or got a response. A call
    the provider rejected, or that never reached it, is taken back.
    """

    def __init__(self) -> None:
        super().__init__()
        self.llm_calls_started = 0
        self._count_lock = threading.Lock()

    def count_llm_call(self, change: int) -> None:
        # Phase-1 groups run in parallel, and a lost update would break the
        # quota rule, which refunds only at zero.
        with self._count_lock:
            self.llm_calls_started += change


def _stop_when_cancelled(
    call: Callable[..., Any], cancel_event: LLMCancelToken, provider: Any = None
) -> Callable[..., Any]:
    """Wrap a provider call so no new LLM request starts after cancellation.

    Counts the call as paid unless ``provider`` reports that it got no response.
    """

    def guarded(*args: Any, **kwargs: Any) -> Any:
        if cancel_event.is_set():
            raise LLMRequestCancelledError("LLM request cancelled by caller")
        # Counted before the call, so a request that ends while the call is still
        # running (timeout, failed sibling) is charged.
        cancel_event.count_llm_call(1)
        try:
            return call(*args, **kwargs)
        except Exception:
            if not getattr(provider, "last_call_billable", True):
                cancel_event.count_llm_call(-1)
            raise

    return guarded


def run_full_text_service(
    *, text: str, extraction_backend: str, **kwargs: Any
) -> StableBackendResponse:
    """Run the shared full-text service boundary used by CLI and API paths."""
    return _DEFAULT_FULL_TEXT_SERVICE.process(
        text=text,
        extraction_backend=extraction_backend,
        **kwargs,
    )
