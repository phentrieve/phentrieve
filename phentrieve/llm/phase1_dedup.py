"""Merge duplicate phase-1 extractions and anchor them in the document."""

from __future__ import annotations

from typing import Any

from phentrieve.llm.modifier_spans import build_evidence_locator
from phentrieve.llm.pipeline_phase1 import (
    normalize_category,
    normalize_modifiers,
    normalized_evidence_text,
    phase1_extraction_dedup_key,
    prefer_richer_text,
    sorted_chunk_ids,
    temporality_axis,
)


def deduplicate_phase1_extractions(
    extracted: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    deduplicated: list[dict[str, Any]] = []
    seen_items: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in extracted:
        key = phase1_extraction_dedup_key(item)
        if key in seen_items:
            if "modifiers" in item:
                merge_phase1_modifiers(seen_items[key], item)
            if item.get("negated_qualifier") or seen_items[key].get(
                "negated_qualifier"
            ):
                seen_items[key]["negated_qualifier"] = prefer_richer_text(
                    seen_items[key].get("negated_qualifier"),
                    item.get("negated_qualifier"),
                )
            continue
        merged = False
        for existing in deduplicated:
            if not should_merge_phase1_extractions(existing, item):
                continue
            merge_phase1_extraction(existing, item)
            seen_items[key] = existing
            merged = True
            break
        if merged:
            continue
        copied = dict(item)
        if "modifiers" in item:
            copied["modifiers"] = normalize_modifiers(item.get("modifiers"))
        deduplicated.append(copied)
        seen_items[key] = copied
    return deduplicated


def should_merge_phase1_extractions(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> bool:
    # ``experiencer`` and ``assertion`` are orthogonal axes (B1). The fuzzy
    # merge exists only to consolidate fragments/duplicates of the SAME
    # finding; a differing experiencer (proband vs family_history) or
    # assertion (present vs absent) marks a genuinely DIFFERENT finding, so
    # refuse the merge before any span/evidence heuristics run. This runs
    # BEFORE the B2 family partition, so collapsing here would silently drop
    # a co-located family or opposite-polarity mention.
    for axis in ("experiencer", "assertion"):
        if (
            str(existing.get(axis) or "").strip().lower()
            != str(incoming.get(axis) or "").strip().lower()
        ):
            return False
    if temporality_axis(existing) != temporality_axis(incoming):
        return False
    if (
        str(existing.get("phrase", "")).strip().lower()
        != str(incoming.get("phrase", "")).strip().lower()
    ):
        return False
    if normalize_category(str(existing.get("category", ""))) != normalize_category(
        str(incoming.get("category", ""))
    ):
        return False

    existing_chunk_ids = set(sorted_chunk_ids(existing.get("chunk_ids", [])))
    incoming_chunk_ids = set(sorted_chunk_ids(incoming.get("chunk_ids", [])))
    if not existing_chunk_ids or not incoming_chunk_ids:
        return False
    if not (existing_chunk_ids & incoming_chunk_ids):
        return False

    existing_evidence = normalized_evidence_text(existing)
    incoming_evidence = normalized_evidence_text(incoming)
    if not existing_evidence or not incoming_evidence:
        return False
    return (
        existing_evidence == incoming_evidence
        or existing_evidence in incoming_evidence
        or incoming_evidence in existing_evidence
    )


def merge_phase1_modifiers(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> None:
    if "modifiers" in existing or "modifiers" in incoming:
        existing["modifiers"] = normalize_modifiers(
            [
                *(existing.get("modifiers") or []),
                *(incoming.get("modifiers") or []),
            ]
        )


def merge_phase1_extraction(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> None:
    existing["chunk_ids"] = sorted_chunk_ids(
        [*existing.get("chunk_ids", []), *incoming.get("chunk_ids", [])]
    )
    existing["evidence_text"] = prefer_richer_text(
        existing.get("evidence_text"),
        incoming.get("evidence_text"),
    )
    if existing.get("negated_qualifier") or incoming.get("negated_qualifier"):
        existing["negated_qualifier"] = prefer_richer_text(
            existing.get("negated_qualifier"),
            incoming.get("negated_qualifier"),
        )
    merge_phase1_modifiers(existing, incoming)


def attach_document_offsets(
    extracted: list[dict[str, Any]],
    *,
    text: str,
    grounded_chunks: list[dict[str, Any]],
) -> None:
    """Replace model-reported offsets with document offsets of the evidence.

    A chunk whose phase-1 rendering (``prompt_text``) carries the text that
    cleanup dropped around it is searched over exactly the source text that
    rendering shows, because the model may quote that text.
    """
    locator = build_evidence_locator(text, grounded_chunks)
    for item in extracted:
        located = locator.locate(item.get("evidence_text"), item.get("chunk_ids") or [])
        item["start_char"] = located.start
        item["end_char"] = located.end
        item["offset_basis"] = located.basis
