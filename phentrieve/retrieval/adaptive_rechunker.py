"""Adaptive re-chunking for poor-quality retrieval results.

Implements Spec B (.planning/specs/2026-04-25-adaptive-rechunking-spec.md).

This module owns the runtime configuration shape (`AdaptiveRechunkingConfig`)
and the Pydantic profile block schema (`AdaptiveRechunkingProfileBlock`) that
Plan A's `Profile` model imports. Keeping the canonical block here keeps
`phentrieve.profiles` free of feature-specific schema and avoids circular
imports - this module does not import from `phentrieve.profiles`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from phentrieve.config import DEFAULT_ASSERTION_CONFIG
from phentrieve.retrieval.utils import query_chunk_candidates

if TYPE_CHECKING:
    from phentrieve.text_processing.pipeline import TextProcessingPipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdaptiveRechunkingConfig:
    """End-to-end configuration carried through the pipeline.

    Frozen so it can be safely passed across function boundaries without
    risk of mutation. Defaults are calibrated for BioLORD-class biomedical
    encoders; users on other encoders should retune via YAML or CLI flags.
    """

    enabled: bool = False
    quality_threshold: float = 0.55
    margin_threshold: float = 0.03
    use_ontology_coherence: bool = False  # reserved, inert in v1
    max_depth: int = 2
    min_chunk_chars: int = 30
    max_sentences_per_subchunk: int = 3
    overlap_sentences: int = 1
    score_improvement_gate: float = 0.05


class AdaptiveRechunkingProfileBlock(BaseModel):
    """Pydantic block on `Profile.adaptive_rechunking`.

    `extra="forbid"` so YAML typos error at load time. All fields are
    optional - `None` means "this profile does not preset this knob" and
    the resolution chain falls through to YAML / built-in defaults.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    quality_threshold: float | None = None
    margin_threshold: float | None = None
    use_ontology_coherence: bool | None = None
    max_depth: int | None = None
    min_chunk_chars: int | None = None
    max_sentences_per_subchunk: int | None = None
    overlap_sentences: int | None = None
    score_improvement_gate: float | None = None


def adaptive_config_from_profile_block(
    block: AdaptiveRechunkingProfileBlock | None,
    yaml_block: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AdaptiveRechunkingConfig:
    """Resolve an `AdaptiveRechunkingConfig` with CLI > profile > YAML > defaults.

    Args:
        block: Profile-level block (typically `Profile.adaptive_rechunking`).
            `None` means no profile contribution.
        yaml_block: Raw YAML mapping under `extraction.adaptive_rechunking`.
            `None` means no YAML contribution.
        cli_overrides: Mapping of CLI-supplied values keyed by config field
            name. `None` (or values of `None`) means no CLI contribution
            for the affected fields.

    Returns:
        A frozen `AdaptiveRechunkingConfig` populated by walking the
        precedence stack for each field.
    """
    defaults = AdaptiveRechunkingConfig()
    fields = set(defaults.__dataclass_fields__)

    resolved: dict[str, Any] = {}
    for name in fields:
        cli_value = (cli_overrides or {}).get(name)
        if cli_value is not None:
            resolved[name] = cli_value
            continue
        profile_value = getattr(block, name, None) if block is not None else None
        if profile_value is not None:
            resolved[name] = profile_value
            continue
        yaml_value = (yaml_block or {}).get(name)
        if yaml_value is not None:
            resolved[name] = yaml_value
            continue
        resolved[name] = getattr(defaults, name)
    return AdaptiveRechunkingConfig(**resolved)


@dataclass(frozen=True)
class ChunkQualitySignals:
    """Quality assessment of one chunk's retrieval result."""

    chunk_idx: int
    top_1: float | None
    top_2: float | None
    margin: float | None
    n_matches_above_threshold: int
    is_poor: bool
    reason: str  # "low_score" | "low_margin" | "no_matches" | "ok"


def assess_chunk_quality(
    raw_query_result: dict[str, Any],
    chunk_idx: int,
    chunk_retrieval_threshold: float,
    config: AdaptiveRechunkingConfig,
) -> ChunkQualitySignals:
    """Read top-K from raw query_batch output, decide if the chunk is poor.

    Reads from ``raw_query_result["similarities"][0]`` (the unfiltered list of
    top-K similarity scores from ``query_batch``). Crucially, this is NOT the
    threshold-filtered ``chunk_results`` - see Spec B Architecture for why.

    Trigger conjunction:
        is_poor = top_1 < quality_threshold AND
                  (margin < margin_threshold OR top_2 is None)
    """
    similarities_outer = raw_query_result.get("similarities") or []
    similarities = similarities_outer[0] if similarities_outer else []

    if not similarities:
        return ChunkQualitySignals(
            chunk_idx=chunk_idx,
            top_1=None,
            top_2=None,
            margin=None,
            n_matches_above_threshold=0,
            is_poor=True,
            reason="no_matches",
        )

    top_1 = similarities[0]
    top_2 = similarities[1] if len(similarities) > 1 else None
    margin = (top_1 - top_2) if top_2 is not None else None
    n_above = sum(1 for s in similarities if s >= chunk_retrieval_threshold)

    score_low = top_1 < config.quality_threshold
    margin_low_or_unknown = top_2 is None or (
        margin is not None and margin < config.margin_threshold
    )

    is_poor = score_low and margin_low_or_unknown
    if not is_poor:
        reason = "ok"
    elif top_2 is None:
        reason = "low_score"  # only one match, score too low
    else:
        reason = "low_margin"

    return ChunkQualitySignals(
        chunk_idx=chunk_idx,
        top_1=top_1,
        top_2=top_2,
        margin=margin,
        n_matches_above_threshold=n_above,
        is_poor=is_poor,
        reason=reason,
    )


def _create_sentence_pipeline(
    language: str, assertion_config: dict[str, Any] | None
) -> TextProcessingPipeline:
    """The normal text pipeline, but with sentences as chunks."""
    # Lazy import: the pipeline pulls in the chunkers and the assertion detector.
    from phentrieve.text_processing.pipeline import TextProcessingPipeline

    return TextProcessingPipeline(
        language=language,
        chunking_pipeline_config=[{"type": "sentence"}],
        assertion_config=(
            DEFAULT_ASSERTION_CONFIG if assertion_config is None else assertion_config
        ),
        rejoin_line_break_hyphens=False,  # Done when the parent was made.
    )


def _status_value(chunk: dict[str, Any]) -> str | None:
    status = chunk.get("status")
    return None if status is None else str(getattr(status, "value", status)).lower()


def _is_family(chunk: dict[str, Any]) -> bool:
    from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

    details = chunk.get("assertion_details") or {}
    return bool(details.get("experiencer") == FAMILY_EXPERIENCER)


def _restore_outer_status(
    parent: dict[str, Any], sentences: list[dict[str, Any]]
) -> None:
    """Give the first sentence a status that comes from text before the parent.

    Chunking may cut the cue off ("No" | "seizures or ataxia. Short stature."),
    so the parent is negated although its own text does not show why. A cue does
    not reach past its sentence, so only the first one can depend on it.
    """
    from phentrieve.text_processing._hpo_extraction_helpers import (
        _find_negated_scope_spans,
    )

    first = sentences[0]
    status = _status_value(parent)
    if status in (None, "affirmed", "unknown") or _status_value(first) == status:
        return
    details = parent.get("assertion_details") or {}
    same_status = [s for s in sentences if _status_value(s) == status]
    # Scopes that no sentence explains by itself.
    outer_scopes = [
        scope
        for scope in details.get("negated_scope_texts") or []
        if not any(_find_negated_scope_spans(s["text"], [scope]) for s in same_status)
    ]
    if (
        not same_status
        or details.get("propagated_negation")
        or _find_negated_scope_spans(first["text"], outer_scopes)
    ):
        first["status"] = parent["status"]
        first["assertion_details"] = {**details, "negated_scope_texts": outer_scopes}


def _carry_family_experiencer(
    parent: dict[str, Any], sentences: list[dict[str, Any]], language: str
) -> None:
    """Keep a relative as the owner of the sentences that follow ("Family history:
    diabetes. Epilepsy."), if the whole parent was marked as the relative's.

    Sentences before the relative, and from the patient's next mention on, are
    the patient's.
    """
    from phentrieve.text_processing.family_context import mentions_patient
    from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

    if not _is_family(parent):
        return
    # No relative in the text itself: the mark comes from text before the parent.
    is_family = not any(_is_family(sentence) for sentence in sentences)
    for sentence in sentences:
        if _is_family(sentence):
            is_family = True
        elif mentions_patient(sentence["text"].lower(), language):
            is_family = False
        elif is_family:
            sentence["assertion_details"] = {
                **sentence["assertion_details"],
                "experiencer": FAMILY_EXPERIENCER,
            }


def _sentence_windows(
    sentences: list[dict[str, Any]], config: AdaptiveRechunkingConfig
) -> list[tuple[int, int]]:
    """Group sentences into ``(first, end)`` windows that cover every sentence.

    A window has one status and one person, so it never mixes sentences that
    differ in either. A window shorter than ``min_chunk_chars`` joins the one
    before it, or the next one at the start, and stays alone if those differ. It
    is never dropped: the children replace the parent, so a dropped sentence
    would take its findings with it.
    """
    windows: list[tuple[int, int]] = []
    keys = [(_status_value(s), _is_family(s)) for s in sentences]
    run_end = 0
    for _, run in groupby(keys):
        run_start, run_end = run_end, run_end + len(list(run))
        # Clamp strictly below len(sentences): one window must not be the parent.
        window = min(
            max(1, config.max_sentences_per_subchunk),
            run_end - run_start,
            len(sentences) - 1,
        )
        step = window - max(0, min(config.overlap_sentences, window - 1))

        run_windows: list[tuple[int, int]] = []
        pending_first: int | None = None
        for first in range(run_start, run_end, step):
            end = min(first + window, run_end)
            if pending_first is not None:
                first, pending_first = pending_first, None
            length = len(" ".join(s["text"] for s in sentences[first:end]))
            if length >= config.min_chunk_chars:
                run_windows.append((first, end))
            elif run_windows:
                run_windows[-1] = (run_windows[-1][0], end)
            else:
                pending_first = first
            if end >= run_end:
                break
        windows.extend(run_windows or [(run_start, run_end)])
    return windows


def _merged_details(sentences: list[dict[str, Any]]) -> dict[str, Any]:
    """Assertion details of a child made of sentences with the same status."""
    details = dict(sentences[0]["assertion_details"])
    if len(sentences) > 1:
        # No scope means that all of a negated sentence is in scope.
        details["negated_scope_texts"] = [
            scope
            for s in sentences
            for scope in s["assertion_details"].get("negated_scope_texts")
            or ([s["text"]] if _status_value(s) == "negated" else [])
        ]
    return details


def subdivide_parent_chunk(
    parent_chunk: dict[str, Any],
    language: str,
    config: AdaptiveRechunkingConfig,
    depth: int,
    sentence_pipeline: TextProcessingPipeline | None = None,
) -> list[dict[str, Any]]:
    """Generate sentence-bounded sub-chunks from a parent chunk.

    Returns sub-chunks in the same dict shape as the upstream
    ``TextProcessingPipeline`` output. ``status`` and ``assertion_details`` are
    detected again per sentence, because a parent has only one status: in "No
    tremor. She has ataxia." the ataxia is not negated. A status or relative that
    the sentence cannot show by itself is taken over from the parent.
    The sub-chunks together cover all sentences of the parent.
    Returns ``[]`` if no useful subdivision is possible (single-sentence
    parent, empty text, or sentences too short to stand alone).

    Each sub-chunk's ``source_indices.processing_stages`` gets the parent's
    stages plus ``"adaptive_rechunker_depth_<N>"`` for traceability, and its
    ``start_char`` / ``end_char`` are the sentence positions inside the parent
    text offset by the parent's ``start_char`` for absolute document positions.

    ``sentence_pipeline`` splits and judges the sentences; by default it is
    created with the default assertion settings.
    """
    parent_text = parent_chunk.get("text", "")
    if not parent_text:
        return []

    if sentence_pipeline is None:
        sentence_pipeline = _create_sentence_pipeline(language, None)
    sentences = sentence_pipeline.process(parent_text, include_positions=True)
    if len(sentences) <= 1:
        return []  # Single sentence - no useful subdivision.
    _restore_outer_status(parent_chunk, sentences)
    _carry_family_experiencer(parent_chunk, sentences, language)

    windows = _sentence_windows(sentences, config)
    if len(windows) <= 1:
        return []  # The only window is the whole parent.

    parent_start = parent_chunk.get("start_char")
    parent_end = parent_chunk.get("end_char")
    parent_stages = list(
        parent_chunk.get("source_indices", {}).get("processing_stages", [])
    )

    children: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None, bool]] = set()
    for first, end in windows:
        members = sentences[first:end]
        sub_text = " ".join(s["text"] for s in members)
        # The same words about a relative and the patient are two findings.
        key = (sub_text, _status_value(members[0]), _is_family(members[0]))
        if key in seen:
            continue
        seen.add(key)
        start_char, end_char = parent_start, parent_end
        if parent_start is not None and parent_start >= 0:
            if members[0]["start_char"] >= 0:
                start_char = parent_start + members[0]["start_char"]
            if members[-1]["end_char"] >= 0:
                end_char = parent_start + members[-1]["end_char"]

        children.append(
            {
                "text": sub_text,
                "status": members[0]["status"],
                "assertion_details": _merged_details(members),
                "source_indices": {
                    "processing_stages": parent_stages
                    + [f"adaptive_rechunker_depth_{depth}"],
                },
                "start_char": start_char,
                "end_char": end_char,
            }
        )

    return children


def apply_score_improvement_gate(
    parent_to_children: dict[int, list[int]],
    parent_top_1: dict[int, float],
    child_top_1: dict[int, float],
    config: AdaptiveRechunkingConfig,
) -> tuple[set[int], set[int]]:
    """Decide per parent whether subdivision improved retrieval enough to keep.

    Returns:
        ``(revert_parents, keep_parents)`` - indices of parents whose
        children should be reverted (sub-chunks dropped, parent restored)
        vs kept (sub-chunks replace the parent in the final flat list).

    A parent is kept iff at least one of its children's ``top_1`` is at
    least ``parent_top_1 + config.score_improvement_gate``. Parents with
    no children, no recorded ``parent_top_1``, or no recorded child scores
    are skipped (no children) or reverted (children but no scores).

    Operates on raw ``top_1`` values from ``raw_query_results`` (parent)
    and from this recursion level's child query (children). No
    re-aggregation runs before the gate decision.
    """
    revert: set[int] = set()
    keep: set[int] = set()
    for parent_idx, children in parent_to_children.items():
        if not children:
            continue
        parent_t1 = parent_top_1.get(parent_idx)
        if parent_t1 is None:
            continue
        child_scores = [
            score
            for score in (child_top_1.get(c) for c in children)
            if score is not None
        ]
        if not child_scores:
            revert.add(parent_idx)
            continue
        best = max(child_scores)
        if best >= parent_t1 + config.score_improvement_gate:
            keep.add(parent_idx)
        else:
            revert.add(parent_idx)
    return revert, keep


@dataclass(frozen=True)
class AdaptiveRechunkingResult:
    """Return value of ``run_adaptive_rechunking``.

    Holds the (possibly expanded / curated) ``processed_chunks`` with their
    matches in ``chunk_results`` and a ``meta`` dict with bookkeeping for
    telemetry / logging. Chunks are not aggregated here: only the caller knows
    how to keep the findings of relatives apart from the patient's.
    """

    processed_chunks: list[dict[str, Any]]
    chunk_results: list[dict[str, Any]]
    meta: dict[str, Any]


def _placeholder_raw() -> dict[str, Any]:
    """Empty raw query slot used while child slots are reserved before
    the depth-N batch query has run.
    """
    return {
        "ids": [[]],
        "metadatas": [[]],
        "similarities": [[]],
        "distances": [[]],
        "documents": [[]],
    }


def _no_op_result(
    processed_chunks: list[dict[str, Any]],
    chunk_results: list[dict[str, Any]],
    meta: dict[str, Any],
) -> AdaptiveRechunkingResult:
    """Return a result that mirrors the inputs without doing anything."""
    return AdaptiveRechunkingResult(
        processed_chunks=list(processed_chunks),
        chunk_results=list(chunk_results),
        meta=meta,
    )


def _match_chunks(
    chunks: list[dict[str, Any]],
    raw: list[dict[str, Any]],
    retriever: Any,
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    language: str,
    assertion_statuses: list[str | None] | None,
    top_term_per_chunk: bool = False,
) -> list[dict[str, Any]]:
    """Rebuild per-chunk matches via ``orchestrate_hpo_extraction`` with
    precomputed raw results so retrieval is skipped (cost-model invariant).
    """
    # Lazy import to avoid an import cycle: the orchestrator depends on
    # the retriever module, and this module is imported from CLI / API
    # paths that may not need the orchestrator on every call.
    from phentrieve.text_processing.hpo_extraction_orchestrator import (
        orchestrate_hpo_extraction,
    )

    text_chunks = [c.get("text", "") for c in chunks]
    chunk_negated_scope_texts: list[list[str]] = [
        list((c.get("assertion_details") or {}).get("negated_scope_texts") or [])
        for c in chunks
    ]
    return orchestrate_hpo_extraction(
        text_chunks=text_chunks,
        retriever=retriever,
        num_results_per_chunk=num_results_per_chunk,
        chunk_retrieval_threshold=chunk_retrieval_threshold,
        language=language,
        top_term_per_chunk=top_term_per_chunk,
        assertion_statuses=assertion_statuses,
        precomputed_query_results=raw,  # KEY: skips query_batch.
        chunk_negated_scope_texts=chunk_negated_scope_texts,
        skip_aggregation=True,
    ).chunk_results


def run_adaptive_rechunking(
    processed_chunks: list[dict[str, Any]],
    chunk_results: list[dict[str, Any]],
    raw_query_results: list[dict[str, Any]],
    retriever: Any,
    language: str,
    config: AdaptiveRechunkingConfig,
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    assertion_statuses: list[str | None] | None = None,
    top_term_per_chunk: bool = False,
    assertion_config: dict[str, Any] | None = None,
) -> AdaptiveRechunkingResult:
    """Top-level adaptive re-chunking orchestration.

    Cost contract: at most ``config.max_depth`` additional retrieval calls
    (one per recursion level where chunks flag as poor). The final matches come
    from ``orchestrate_hpo_extraction(precomputed_query_results=...)`` so
    existing chunk results are not re-queried.

    The function:
      1. If disabled, returns inputs unchanged with no retrieval calls.
      2. Detects poor chunks via ``assess_chunk_quality`` over the raw
         (unfiltered) query results.
      3. Subdivides each poor parent via ``subdivide_parent_chunk``.
      4. Issues a single retrieval call for all children at this depth.
      5. Applies the score-improvement gate to keep / revert per parent.
      6. Rebuilds the flat chunk list (originals for non-flagged or
         reverted parents, accepted children for kept parents).
      7. Recurses on the new list up to ``config.max_depth``.
      8. Rebuilds the per-chunk matches once at the end. The caller
         aggregates them, split by who the finding belongs to.

    Sub-chunks get their own assertion status, detected with
    ``assertion_config`` (the default settings if None).
    """
    meta: dict[str, Any] = {
        "enabled": config.enabled,
        "trigger_count": 0,
        "subdivided_count": 0,
        "reverted_count": 0,
        "max_depth_reached": 0,
        "extra_chunks_added": 0,
    }

    if not config.enabled:
        return _no_op_result(processed_chunks, chunk_results, meta)

    # Detect poor chunks at depth 0 (the initial pass already done by the
    # caller). Used only for the trigger_count meta and the early-exit
    # path - the recursion loop re-assesses against ``current_raw``.
    initial_quality = [
        assess_chunk_quality(raw, idx, chunk_retrieval_threshold, config)
        for idx, raw in enumerate(raw_query_results)
    ]
    initial_poor = [s.chunk_idx for s in initial_quality if s.is_poor]
    meta["trigger_count"] = len(initial_poor)

    if not initial_poor:
        # Nothing to subdivide - keep inputs as-is.
        return _no_op_result(processed_chunks, chunk_results, meta)

    from phentrieve.text_processing.hpo_extraction_orchestrator import (
        _NON_PHENOTYPE_OVERFETCH,
    )

    # Recursion loop. Each iteration performs at most ONE retrieval call.
    current_chunks: list[dict[str, Any]] = list(processed_chunks)
    current_raw: list[dict[str, Any]] = list(raw_query_results)
    raw_assertions = (
        assertion_statuses
        if assertion_statuses is not None
        else [c.get("status") for c in current_chunks]
    )
    current_assertions: list[str | None] = [
        getattr(s, "value", s) for s in raw_assertions
    ]

    sentence_pipeline = _create_sentence_pipeline(language, assertion_config)
    any_kept = False
    reverted_mask: list[bool] = [False] * len(current_chunks)
    for depth in range(1, config.max_depth + 1):
        # Identify chunks still flagged as poor at this depth, against the
        # raw scores attached to the *current* flat list, excluding parents
        # already reverted in an earlier pass.
        depth_quality = [
            assess_chunk_quality(raw, idx, chunk_retrieval_threshold, config)
            for idx, raw in enumerate(current_raw)
        ]
        depth_poor = {
            s.chunk_idx
            for s in depth_quality
            if s.is_poor and not reverted_mask[s.chunk_idx]
        }
        if not depth_poor:
            break

        # Subdivide each poor parent and reserve slots for its children
        # in the new flat list. Non-flagged chunks are copied through.
        new_chunks: list[dict[str, Any]] = []
        new_assertions: list[str | None] = []
        new_raw: list[dict[str, Any]] = []
        new_reverted: list[bool] = []
        children_texts: list[str] = []
        # Maps original-index-in-current_chunks -> new-flat-list slots.
        child_slots: dict[int, list[int]] = {}

        for idx, parent in enumerate(current_chunks):
            if idx not in depth_poor:
                new_chunks.append(parent)
                new_assertions.append(current_assertions[idx])
                new_raw.append(current_raw[idx])
                new_reverted.append(reverted_mask[idx])
                continue
            children = subdivide_parent_chunk(
                parent, language, config, depth, sentence_pipeline
            )
            if not children:
                # Subdivision impossible - keep parent as-is.
                new_chunks.append(parent)
                new_assertions.append(current_assertions[idx])
                new_raw.append(current_raw[idx])
                new_reverted.append(True)
                continue
            slot_indices: list[int] = []
            for child in children:
                slot_indices.append(len(new_chunks))
                new_chunks.append(child)
                new_assertions.append(_status_value(child))
                new_raw.append(_placeholder_raw())
                new_reverted.append(False)
                children_texts.append(child["text"])
            child_slots[idx] = slot_indices

        if not children_texts:
            # No useful subdivision was possible at this depth.
            break

        # ONE retrieval call per recursion level (the cost-model
        # invariant). Returned list is one entry per child text.
        child_raw = query_chunk_candidates(
            retriever=retriever,
            text_chunks=children_texts,
            n_results=num_results_per_chunk + _NON_PHENOTYPE_OVERFETCH,
            include_similarities=True,
        )
        meta["max_depth_reached"] = depth

        # Fill placeholders with real raw results in the same order they
        # were appended to ``children_texts``.
        ci = 0
        for slot_indices in child_slots.values():
            for slot in slot_indices:
                new_raw[slot] = child_raw[ci]
                ci += 1

        # Score-improvement gate decides per parent: keep children, or
        # revert to the original parent. Treat an empty parent result list as
        # top_1 = 0.0 so a child recovering a real match passes the gate.
        parent_top_1: dict[int, float] = {}
        for parent_idx in child_slots:
            sims_outer = current_raw[parent_idx].get("similarities") or []
            sims = sims_outer[0] if sims_outer else []
            parent_top_1[parent_idx] = sims[0] if sims else 0.0

        # Re-key child top_1 onto the parent_idx -> child slot mapping
        # used by ``apply_score_improvement_gate``.
        child_top_1: dict[int, float] = {}
        for slot_indices in child_slots.values():
            for slot in slot_indices:
                sims_outer = new_raw[slot].get("similarities") or []
                sims = sims_outer[0] if sims_outer else []
                if sims:
                    child_top_1[slot] = sims[0]

        revert, keep = apply_score_improvement_gate(
            child_slots, parent_top_1, child_top_1, config
        )

        if revert:
            # Rebuild flat list: restore reverted parents, drop their
            # children. Non-flagged chunks and kept-parent children pass
            # through. Iterate ``current_chunks`` so we preserve original
            # ordering for parents and pull children from ``new_*`` for
            # kept parents.
            keep_chunks: list[dict[str, Any]] = []
            keep_assertions: list[str | None] = []
            keep_raw: list[dict[str, Any]] = []
            keep_reverted: list[bool] = []
            for idx, parent in enumerate(current_chunks):
                if idx in child_slots and idx in revert:
                    # Flagged + subdivided + reverted: restore parent and mark
                    # it reverted so deeper passes do not re-subdivide it.
                    keep_chunks.append(parent)
                    keep_assertions.append(current_assertions[idx])
                    keep_raw.append(current_raw[idx])
                    keep_reverted.append(True)
                elif idx in child_slots:
                    # Flagged + subdivided + kept: append children.
                    for slot in child_slots[idx]:
                        keep_chunks.append(new_chunks[slot])
                        keep_assertions.append(new_assertions[slot])
                        keep_raw.append(new_raw[slot])
                        keep_reverted.append(False)
                else:
                    # Not flagged or subdivision failed: copy parent.
                    keep_chunks.append(parent)
                    keep_assertions.append(current_assertions[idx])
                    keep_raw.append(current_raw[idx])
                    keep_reverted.append(reverted_mask[idx] or idx in depth_poor)
            new_chunks, new_assertions, new_raw, new_reverted = (
                keep_chunks,
                keep_assertions,
                keep_raw,
                keep_reverted,
            )

        meta["subdivided_count"] += len(keep)
        meta["reverted_count"] += len(revert)
        if keep:
            any_kept = True

        current_chunks = new_chunks
        current_assertions = new_assertions
        current_raw = new_raw
        reverted_mask = new_reverted

        if not keep:
            # All subdivisions reverted - no point recursing further.
            break

    meta["extra_chunks_added"] = len(current_chunks) - len(processed_chunks)

    if not any_kept:
        # Nothing accepted - the flat list is unchanged from the input.
        return _no_op_result(processed_chunks, chunk_results, meta)

    return AdaptiveRechunkingResult(
        processed_chunks=current_chunks,
        chunk_results=_match_chunks(
            current_chunks,
            current_raw,
            retriever,
            num_results_per_chunk,
            chunk_retrieval_threshold,
            language,
            current_assertions,
            top_term_per_chunk=top_term_per_chunk,
        ),
        meta=meta,
    )
