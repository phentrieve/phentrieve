"""Keep finding evidence spans and modifier segments disjoint."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from phentrieve.llm.evidence_offsets import (
    EvidenceLocator,
    carve_modifier_span,
    rendered_regions,
)
from phentrieve.llm.ontology_guard import merge_modifier_segments
from phentrieve.llm.types import LLMPhenotype, LLMPhenotypeEvidence
from phentrieve.modifier_models import CURIE_PATTERN, Modifier, ModifierSegment

CURIE_RE = re.compile(CURIE_PATTERN)
_TEntry = TypeVar("_TEntry")


def build_evidence_locator(
    text: str, grounded_chunks: list[dict[str, Any]]
) -> EvidenceLocator:
    chunk_spans: dict[int, tuple[int, int]] = {}
    search_spans: dict[int, tuple[int, int]] = {}
    for region in rendered_regions(
        text,
        [(chunk.get("start_char"), chunk.get("end_char")) for chunk in grounded_chunks],
    ):
        chunk = grounded_chunks[region.index]
        chunk_id = int(chunk["chunk_id"])
        chunk_spans[chunk_id] = (region.chunk_start, region.chunk_end)
        search_spans[chunk_id] = (
            (region.start, region.end)
            if chunk.get("prompt_text")
            else (region.chunk_start, region.chunk_end)
        )
    return EvidenceLocator(text, chunk_spans, search_spans=search_spans)


def _peel_edges(
    pending: list[_TEntry],
    *,
    leading_key: Callable[[_TEntry], Any],
    trailing_key: Callable[[_TEntry], Any],
    try_carve: Callable[[_TEntry], bool],
) -> None:
    """Carve entries off the leading, then the trailing edge until none fits.

    Carving one modifier can expose the next, so both passes repeat as long as
    one of them made progress.
    """
    while pending:
        remaining = len(pending)
        for key in (leading_key, trailing_key):
            pending = [
                entry for entry in sorted(pending, key=key) if not try_carve(entry)
            ]
        if len(pending) == remaining:
            return


def attach_and_carve_modifiers(
    *,
    finding: LLMPhenotype,
    resolved_mods: list[tuple[str, str, str]],
    text: str,
    locator: EvidenceLocator,
) -> None:
    # Only carve a genuinely located evidence span, never a ``chunk_span``
    # fallback (#397): trimming a whole-chunk fallback and writing
    # ``text[start:end]`` back into ``evidence_text`` would fabricate a
    # fake exact quote out of surrounding chunk wording.
    primary_ev = next(
        (
            ev
            for ev in finding.evidence_records
            if ev.start_char is not None
            and ev.end_char is not None
            and ev.offset_basis != "chunk_span"
        ),
        None,
    )
    finding_chunk_ids = [cid for ev in finding.evidence_records for cid in ev.chunk_ids]
    anchor_span: tuple[int, int] | None = (
        (primary_ev.start_char, primary_ev.end_char)
        if primary_ev is not None
        and primary_ev.start_char is not None
        and primary_ev.end_char is not None
        else None
    )

    located_spans: dict[int, tuple[int, int] | None] = {}
    for idx, (_term_id, _label, raw_phrase) in enumerate(resolved_mods):
        if not finding_chunk_ids or not text:
            located_spans[idx] = None
            continue
        located = locator.locate_nearest(
            raw_phrase,
            finding_chunk_ids,
            anchor_span=anchor_span,
            include_neighbors=True,
        )
        if (
            located.start is not None
            and located.end is not None
            and 0 <= located.start < located.end <= len(text)
        ):
            located_spans[idx] = (located.start, located.end)
        else:
            located_spans[idx] = None

    segments_by_idx: dict[int, list[ModifierSegment]] = {
        idx: [] for idx in range(len(resolved_mods))
    }
    accepted_mod_spans: list[tuple[int, int]] = []

    def _try_record_modifier_segment(idx: int, m_start: int, m_end: int) -> bool:
        if any(
            m_start < a_end and a_start < m_end for a_start, a_end in accepted_mod_spans
        ):
            return False
        accepted_mod_spans.append((m_start, m_end))
        segments_by_idx[idx].append(
            ModifierSegment(
                start=m_start,
                end=m_end,
                text=text[m_start:m_end],
            )
        )
        return True

    if primary_ev is not None and anchor_span is not None:
        current_span = anchor_span
        pending: list[tuple[int, int, int]] = []
        for idx, m_span in located_spans.items():
            if m_span is None:
                continue
            m_start, m_end = m_span
            if m_end <= current_span[0] or m_start >= current_span[1]:
                _try_record_modifier_segment(idx, m_start, m_end)
            else:
                pending.append((idx, m_start, m_end))

        def _try_carve(entry: tuple[int, int, int]) -> bool:
            nonlocal current_span
            idx, m_start, m_end = entry
            if any(
                m_start < a_end and a_start < m_end
                for a_start, a_end in accepted_mod_spans
            ):
                return False
            new_span, keep = carve_modifier_span(text, current_span, (m_start, m_end))
            if keep:
                current_span = new_span
                _try_record_modifier_segment(idx, m_start, m_end)
            return keep

        _peel_edges(
            pending,
            leading_key=lambda entry: (entry[1], -(entry[2] - entry[1])),
            trailing_key=lambda entry: (-entry[2], -(entry[2] - entry[1])),
            try_carve=_try_carve,
        )

        if current_span != anchor_span:
            primary_ev.start_char, primary_ev.end_char = current_span
            primary_ev.evidence_text = text[current_span[0] : current_span[1]]
    else:
        for idx, m_span in sorted(
            ((i, s) for i, s in located_spans.items() if s is not None),
            key=lambda item: (item[1][0], -(item[1][1] - item[1][0])),
        ):
            _try_record_modifier_segment(idx, m_span[0], m_span[1])

    existing_by_id = {
        modifier.term_id: idx for idx, modifier in enumerate(finding.modifiers)
    }
    for idx, (term_id, label, _raw_phrase) in enumerate(resolved_mods):
        cleaned_id = (term_id or "").strip()
        cleaned_label = (label or "").strip()
        if not cleaned_id or not cleaned_label or not CURIE_RE.match(cleaned_id):
            continue
        new_segments = segments_by_idx[idx]
        existing_idx = existing_by_id.get(cleaned_id)
        if existing_idx is None:
            existing_by_id[cleaned_id] = len(finding.modifiers)
            finding.modifiers.append(
                Modifier(
                    term_id=cleaned_id,
                    label=cleaned_label,
                    segments=new_segments,
                    source="llm",
                )
            )
        else:
            current = finding.modifiers[existing_idx]
            merged_segs = merge_modifier_segments(current.segments, new_segments)
            finding.modifiers[existing_idx] = current.model_copy(
                update={"segments": merged_segs, "source": current.source or "llm"}
            )


def reconcile_post_dedup_spans(
    *,
    finding: LLMPhenotype,
    text: str,
) -> None:
    """Ensure finding evidence spans and modifier segments stay disjoint after dedup.

    When ``_deduplicate_terms`` merges two mentions of the same finding (one
    carved and one uncarved), an inherited evidence record could overlap a
    surviving modifier segment. Re-carve any overlapping located evidence
    record iteratively (peeling edges in span order with rollback on
    failure), or drop modifier segments that still overlap an uncarvable span.
    """
    located_records = [
        ev
        for ev in finding.evidence_records
        if ev.start_char is not None
        and ev.end_char is not None
        and ev.offset_basis != "chunk_span"
    ]
    if not located_records or not finding.modifiers:
        return

    # Flatten all modifier segments with their owner index so iterative
    # edge-peeling works regardless of modifier attachment order.
    all_segments: list[tuple[int, int, ModifierSegment]] = []
    for mod_idx, modifier in enumerate(finding.modifiers):
        for seg_idx, seg in enumerate(modifier.segments):
            all_segments.append((mod_idx, seg_idx, seg))

    current_spans: list[tuple[int, int]] = [
        (int(ev.start_char), int(ev.end_char))
        for ev in located_records
        if ev.start_char is not None and ev.end_char is not None
    ]
    accepted_keys: set[tuple[int, int]] = set()
    pending = list(all_segments)

    def _try_apply_segment(
        seg: ModifierSegment, spans: list[tuple[int, int]]
    ) -> list[tuple[int, int]] | None:
        tentative = list(spans)
        for rec_idx, f_span in enumerate(tentative):
            if seg.end <= f_span[0] or seg.start >= f_span[1]:
                continue
            if text and 0 <= f_span[0] < f_span[1] <= len(text):
                new_span, keep = carve_modifier_span(text, f_span, (seg.start, seg.end))
                if keep:
                    tentative[rec_idx] = new_span
                    continue
            return None
        return tentative

    # First accept segments already disjoint from all located records.
    overlapping: list[tuple[int, int, ModifierSegment]] = []
    for entry in pending:
        mod_idx, seg_idx, seg = entry
        if all(
            seg.end <= f_start or seg.start >= f_end for f_start, f_end in current_spans
        ):
            accepted_keys.add((mod_idx, seg_idx))
        else:
            overlapping.append(entry)

    def _try_accept(entry: tuple[int, int, ModifierSegment]) -> bool:
        nonlocal current_spans
        mod_idx, seg_idx, seg = entry
        tentative = _try_apply_segment(seg, current_spans)
        if tentative is None:
            return False
        current_spans = tentative
        accepted_keys.add((mod_idx, seg_idx))
        return True

    _peel_edges(
        overlapping,
        leading_key=lambda item: (item[2].start, item[2].end),
        trailing_key=lambda item: (-item[2].end, -item[2].start),
        try_carve=_try_accept,
    )

    for ev, new_span in zip(located_records, current_spans, strict=True):
        if (ev.start_char, ev.end_char) != new_span:
            ev.start_char, ev.end_char = new_span
            if text and 0 <= new_span[0] < new_span[1] <= len(text):
                ev.evidence_text = text[new_span[0] : new_span[1]]

    updated_modifiers: list[Modifier] = []
    for mod_idx, modifier in enumerate(finding.modifiers):
        kept_segments = [
            seg
            for seg_idx, seg in enumerate(modifier.segments)
            if (mod_idx, seg_idx) in accepted_keys
        ]
        if len(kept_segments) != len(modifier.segments):
            updated_modifiers.append(
                modifier.model_copy(update={"segments": kept_segments})
            )
        else:
            updated_modifiers.append(modifier)
    finding.modifiers = updated_modifiers

    deduped_records: list[LLMPhenotypeEvidence] = []
    seen_spans: dict[tuple[int | None, int | None, str | None], int] = {}
    for ev in finding.evidence_records:
        key = (ev.start_char, ev.end_char, ev.offset_basis)
        if ev.start_char is not None and ev.end_char is not None:
            existing_pos = seen_spans.get(key)
            if existing_pos is not None:
                merged_cids = sorted(
                    set(deduped_records[existing_pos].chunk_ids) | set(ev.chunk_ids)
                )
                deduped_records[existing_pos].chunk_ids = merged_cids
                continue
            seen_spans[key] = len(deduped_records)
        deduped_records.append(ev)
    finding.evidence_records = deduped_records


def terms_are_colocated(first: LLMPhenotype, second: LLMPhenotype) -> bool:
    first_chunks = {
        cid for record in first.evidence_records for cid in record.chunk_ids
    }
    second_chunks = {
        cid for record in second.evidence_records for cid in record.chunk_ids
    }
    if first_chunks and second_chunks and (first_chunks & second_chunks):
        return True
    for rec_a in first.evidence_records:
        if (
            rec_a.start_char is None
            or rec_a.end_char is None
            or rec_a.offset_basis == "chunk_span"
        ):
            continue
        for rec_b in second.evidence_records:
            if (
                rec_b.start_char is None
                or rec_b.end_char is None
                or rec_b.offset_basis == "chunk_span"
            ):
                continue
            if (
                rec_a.start_char <= rec_b.end_char + 2
                and rec_b.start_char <= rec_a.end_char + 2
            ):
                return True
    return False


def attach_converted_modifier_finding(
    *,
    mod_term: LLMPhenotype,
    target: LLMPhenotype,
    text: str,
) -> None:
    segments: list[ModifierSegment] = []
    mod_ev = next(
        (
            ev
            for ev in mod_term.evidence_records
            if ev.start_char is not None
            and ev.end_char is not None
            and ev.offset_basis != "chunk_span"
        ),
        None,
    )
    target_ev = next(
        (
            ev
            for ev in target.evidence_records
            if ev.start_char is not None
            and ev.end_char is not None
            and ev.offset_basis != "chunk_span"
        ),
        None,
    )
    if (
        mod_ev is not None
        and mod_ev.start_char is not None
        and mod_ev.end_char is not None
    ):
        m_start, m_end = mod_ev.start_char, mod_ev.end_char
        if text and 0 <= m_start < m_end <= len(text):
            if (
                target_ev is not None
                and target_ev.start_char is not None
                and target_ev.end_char is not None
            ):
                f_span = (target_ev.start_char, target_ev.end_char)
                new_span, keep = carve_modifier_span(text, f_span, (m_start, m_end))
                if keep:
                    if new_span != f_span:
                        target_ev.start_char, target_ev.end_char = new_span
                        target_ev.evidence_text = text[new_span[0] : new_span[1]]
                    segments.append(
                        ModifierSegment(
                            start=m_start,
                            end=m_end,
                            text=text[m_start:m_end],
                        )
                    )
            else:
                segments.append(
                    ModifierSegment(
                        start=m_start,
                        end=m_end,
                        text=text[m_start:m_end],
                    )
                )
        elif (
            mod_ev.evidence_text
            and 0 <= m_start < m_end
            and len(mod_ev.evidence_text) == m_end - m_start
            and (
                target_ev is None
                or target_ev.start_char is None
                or target_ev.end_char is None
                or m_end <= target_ev.start_char
                or m_start >= target_ev.end_char
            )
        ):
            segments.append(
                ModifierSegment(
                    start=m_start,
                    end=m_end,
                    text=mod_ev.evidence_text,
                )
            )

    cleaned_id = (mod_term.term_id or "").strip()
    cleaned_label = (mod_term.label or "").strip()
    if not cleaned_id or not cleaned_label or not CURIE_RE.match(cleaned_id):
        return
    target.modifiers.append(
        Modifier(
            term_id=cleaned_id,
            label=cleaned_label,
            segments=segments,
            source="llm",
        )
    )
