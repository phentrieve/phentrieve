"""Resolve the modifiers of accepted findings and attach them."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from phentrieve.llm.batching import run_indexed_batches
from phentrieve.llm.modifier_spans import (
    CURIE_RE,
    attach_and_carve_modifiers,
    build_evidence_locator,
)
from phentrieve.llm.ontology_guard import check_modifier_term, term_ids_under_roots
from phentrieve.llm.pipeline_phase2 import (
    DEFAULT_MAX_MODIFIER_CANDIDATES,
    append_unique_warnings,
    build_grounded_context,
    explicit_null_item_ids,
    extract_first_result_list,
    finding_already_expresses_modifier,
    local_match,
    mapping_batch_item_id,
    normalize_mapping_phrase_key,
    run_modifier_mapping_batch,
    select_candidate_ids,
)
from phentrieve.llm.pipeline_retry import LLMRequestCancelledError
from phentrieve.llm.pipeline_trace import sum_usage_dicts
from phentrieve.llm.prompts.loader import (
    get_batch_modifier_mapping_prompt,
    get_modifier_mapping_prompt,
)
from phentrieve.llm.types import (
    LLMBatchMappingSelections,
    LLMMappingSelection,
    LLMPhenotype,
)
from phentrieve.modifier_models import OntologyWarning
from phentrieve.ontology_profiles import OntologyProfile

logger = logging.getLogger(__name__)

_ModifierTaskKey: TypeAlias = tuple[str, str, str, tuple[int, ...]]


def _extract_candidate_label(candidate: Mapping[str, Any]) -> str:
    return str(candidate.get("term_name") or candidate.get("label") or "").strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class ModifierResolutionOutcome:
    phase2a_seconds: float = 0.0
    phase2b_local_seconds: float = 0.0
    phase2b_llm_seconds: float = 0.0
    modifier_phrases: int = 0
    local_matches: int = 0
    llm_mapped: int = 0
    suppressed_double_encoding: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)
    request_count: int = 0
    phase2b_llm_requests: int = 0
    mapping_ran: bool = False
    retrieval_failed: bool = False
    failed_batches: int = 0
    trace: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModifierResolver:
    """Retrieve, route and map modifier phrases, then carve their spans."""

    provider: Any
    query_hpo_terms: Callable[..., list[dict[str, Any]]]
    decide_routing: Callable[..., str]
    n_results_per_phrase: int
    similarity_threshold: float
    mapping_batch_size: int
    max_workers: int

    def resolve(
        self,
        *,
        findings: list[LLMPhenotype],
        raw_modifiers_by_phenotype: dict[int, list[str]],
        text: str,
        grounded_chunks: list[dict[str, Any]],
        language: str,
        profile: OntologyProfile,
        guard_map: Mapping[str, frozenset[str]],
    ) -> ModifierResolutionOutcome:
        outcome = ModifierResolutionOutcome()
        # Collect unique modifier phrases preserving order.
        unique_phrases: list[str] = []
        phrase_by_key: dict[str, str] = {}
        for finding in findings:
            for raw_phrase in raw_modifiers_by_phenotype.get(id(finding), []):
                key = normalize_mapping_phrase_key(raw_phrase)
                if not key:
                    continue
                if key not in phrase_by_key:
                    phrase_by_key[key] = raw_phrase
                    unique_phrases.append(raw_phrase)

        if not unique_phrases:
            return outcome

        outcome.modifier_phrases = len(unique_phrases)
        modifier_term_ids: set[str] | None = None
        if profile.roots.modifier_roots and guard_map:
            retrieval_roots = (
                *profile.roots.modifier_roots,
                *profile.disallowed_modifier_roots.values(),
            )
            term_ids = term_ids_under_roots(retrieval_roots, guard_map) - set(
                profile.abstract_modifier_terms
            )
            modifier_term_ids = term_ids or None

        phase2a_start = time.perf_counter()
        try:
            batched_results = self.query_hpo_terms(
                phrases=unique_phrases,
                language=language,
                n_results=min(self.n_results_per_phrase, 25),
                allowed_term_ids=modifier_term_ids,
            )
        except Exception as exc:
            logger.warning(
                "Modifier retrieval failed; continuing without modifiers: %s",
                exc,
            )
            outcome.phase2a_seconds = round(time.perf_counter() - phase2a_start, 6)
            outcome.retrieval_failed = True
            outcome.trace = {"retrieval_error": type(exc).__name__}
            return outcome
        candidates_by_phrase_key: dict[str, list[dict[str, Any]]] = {}
        warnings_by_phrase_key: dict[str, list[OntologyWarning]] = {}
        disallowed_phrase_keys: set[str] = set()
        for idx, phrase in enumerate(unique_phrases):
            phrase_key = normalize_mapping_phrase_key(phrase)
            batch_result = batched_results[idx] if idx < len(batched_results) else {}
            accepted_cands, phrase_warnings, matched_disallowed = (
                self._extract_candidates(
                    phrase=phrase,
                    batch_result=batch_result,
                    profile=profile,
                    guard_map=guard_map,
                )
            )
            candidates_by_phrase_key[phrase_key] = accepted_cands
            if phrase_warnings:
                warnings_by_phrase_key[phrase_key] = phrase_warnings
            if matched_disallowed:
                disallowed_phrase_keys.add(phrase_key)
        outcome.phase2a_seconds = round(time.perf_counter() - phase2a_start, 6)

        # Deduplicate tasks by (phrase_key, finding.term_id, finding.label, chunk_ids)
        # so occurrences in distinct chunks retain their own grounded context.
        tasks: dict[_ModifierTaskKey, dict[str, Any]] = {}
        finding_tasks: list[tuple[LLMPhenotype, str, _ModifierTaskKey]] = []
        for finding in findings:
            chunk_ids = [
                cid for record in finding.evidence_records for cid in record.chunk_ids
            ]
            chunk_key = tuple(sorted(set(chunk_ids)))
            for raw_phrase in raw_modifiers_by_phenotype.get(id(finding), []):
                phrase_key = normalize_mapping_phrase_key(raw_phrase)
                if not phrase_key:
                    continue
                task_key: _ModifierTaskKey = (
                    phrase_key,
                    finding.term_id,
                    finding.label,
                    chunk_key,
                )
                finding_tasks.append((finding, raw_phrase, task_key))
                if task_key not in tasks:
                    primary_ev_text = (
                        finding.evidence_records[0].evidence_text
                        if finding.evidence_records
                        else finding.evidence
                    )
                    tasks[task_key] = {
                        "phrase": raw_phrase,
                        "phrase_key": phrase_key,
                        "finding_term": {
                            "id": finding.term_id,
                            "label": finding.label,
                        },
                        "grounded_context": build_grounded_context(
                            item={
                                "chunk_ids": chunk_ids,
                                "evidence_text": primary_ev_text,
                                "phrase": raw_phrase,
                            },
                            grounded_chunks=grounded_chunks,
                        ),
                        "candidates": candidates_by_phrase_key.get(phrase_key, []),
                        "task_key": task_key,
                    }

        # Attach any disallowed warnings to the findings referencing those phrases.
        for finding, _raw_phrase, task_key in finding_tasks:
            disallowed_phrase_warnings = warnings_by_phrase_key.get(task_key[0])
            if disallowed_phrase_warnings:
                append_unique_warnings(finding, disallowed_phrase_warnings)

        # Phase 2B-local for modifiers.
        phase2b_local_start = time.perf_counter()
        resolved_by_task: dict[_ModifierTaskKey, tuple[str, str]] = {}
        deferred_tasks: list[dict[str, Any]] = []
        local_trace: list[dict[str, Any]] = []
        suppressed_trace: list[dict[str, Any]] = []

        for task_key, task in tasks.items():
            phrase_key = task["phrase_key"]
            phrase = task["phrase"]
            finding_label = task["finding_term"]["label"]
            accepted_cands = task["candidates"]

            if phrase_key in disallowed_phrase_keys:
                continue
            if not accepted_cands:
                continue

            if finding_already_expresses_modifier(
                finding_label=finding_label,
                modifier_label="",
                modifier_phrase=phrase,
            ):
                outcome.suppressed_double_encoding += 1
                suppressed_trace.append(
                    {
                        "phrase": phrase,
                        "finding_term_id": task["finding_term"]["id"],
                        "reason": "double_encoding_phrase",
                    }
                )
                continue

            route = self.decide_routing(
                item={"phrase": phrase, "candidates": accepted_cands},
                language=language,
            )
            matched = (
                local_match(phrase=phrase, candidates=accepted_cands)
                if route == "local"
                else None
            )
            if matched is not None:
                if finding_already_expresses_modifier(
                    finding_label=finding_label,
                    modifier_label=str(matched["term_name"]),
                    modifier_phrase=phrase,
                ):
                    outcome.suppressed_double_encoding += 1
                    suppressed_trace.append(
                        {
                            "phrase": phrase,
                            "finding_term_id": task["finding_term"]["id"],
                            "modifier_term_id": matched["hpo_id"],
                            "reason": "double_encoding_local",
                        }
                    )
                    continue
                resolved_by_task[task_key] = (
                    str(matched["hpo_id"]),
                    str(matched["term_name"]),
                )
                outcome.local_matches += 1
                local_trace.append(
                    {
                        "phrase": phrase,
                        "finding_term_id": task["finding_term"]["id"],
                        "term_id": matched["hpo_id"],
                        "label": matched["term_name"],
                        "match_method": "local",
                    }
                )
                continue

            deferred_tasks.append(
                {
                    **task,
                    "candidates": accepted_cands[:DEFAULT_MAX_MODIFIER_CANDIDATES],
                }
            )
        outcome.phase2b_local_seconds = round(
            time.perf_counter() - phase2b_local_start, 6
        )

        # Phase 2B-llm for unresolved modifiers.
        llm_trace: list[dict[str, Any]] = []
        if deferred_tasks:
            outcome.mapping_ran = True
            modifier_mapping_prompt = (
                get_batch_modifier_mapping_prompt(language)
                if len(deferred_tasks) > 1 and self.mapping_batch_size > 1
                else get_modifier_mapping_prompt(language)
            )
            force_modifier_batch_template = (
                len(deferred_tasks) > 1 and self.mapping_batch_size > 1
            )
            phase2b_llm_start = time.perf_counter()
            modifier_batches = [
                deferred_tasks[start : start + self.mapping_batch_size]
                for start in range(0, len(deferred_tasks), self.mapping_batch_size)
            ]

            def _execute_modifier_batch(
                batch: list[dict[str, Any]],
            ) -> tuple[
                list[dict[str, Any]],
                LLMMappingSelection | LLMBatchMappingSelections | None,
                dict[str, int],
                int,
                Exception | None,
            ]:
                try:
                    mapping_response, batch_usage = run_modifier_mapping_batch(
                        provider=self.provider,
                        batch=batch,
                        mapping_prompt=modifier_mapping_prompt,
                        force_batch_template=force_modifier_batch_template,
                    )
                except LLMRequestCancelledError:
                    raise
                except Exception as exc:
                    batch_reqs = int(
                        getattr(self.provider, "last_request_count", 0) or 0
                    )
                    failed_usage = dict(getattr(self.provider, "last_usage", {}) or {})
                    return (batch, None, failed_usage, batch_reqs, exc)
                batch_reqs = int(getattr(self.provider, "last_request_count", 0) or 0)
                return (
                    batch,
                    mapping_response,
                    batch_usage,
                    batch_reqs,
                    None,
                )

            max_workers = min(
                len(modifier_batches),
                self.max_workers,
            )
            modifier_batch_results = run_indexed_batches(
                modifier_batches,
                _execute_modifier_batch,
                max_workers=max_workers,
            )

            for (
                batch,
                mapping_response,
                batch_usage,
                batch_reqs,
                batch_error,
            ) in modifier_batch_results:
                outcome.request_count += batch_reqs
                outcome.phase2b_llm_requests += batch_reqs
                outcome.token_usage = sum_usage_dicts(outcome.token_usage, batch_usage)
                outcome.prompt_tokens += int(batch_usage.get("prompt_tokens", 0) or 0)
                outcome.completion_tokens += int(
                    batch_usage.get("completion_tokens", 0) or 0
                )
                if batch_error is not None:
                    outcome.failed_batches += 1
                    logger.warning(
                        "Modifier mapping batch failed; continuing without LLM "
                        "mappings for %d modifier(s): %s",
                        len(batch),
                        batch_error,
                    )
                    for mod_item in batch:
                        llm_trace.append(
                            {
                                "phrase": mod_item["phrase"],
                                "finding_term_id": mod_item["finding_term"]["id"],
                                "term_id": None,
                                "error": type(batch_error).__name__,
                            }
                        )
                    continue
                assert mapping_response is not None
                selected_ids = select_candidate_ids(
                    mapping_response=mapping_response,
                    batch=batch,
                )
                explicit_nulls = explicit_null_item_ids(
                    mapping_response=mapping_response,
                    batch=batch,
                )
                for index, mod_item in enumerate(batch):
                    item_id = mapping_batch_item_id(index)
                    selected_id = selected_ids.get(item_id)
                    explicit_null = selected_id is None and item_id in explicit_nulls
                    task_key = mod_item["task_key"]
                    finding_label = mod_item["finding_term"]["label"]
                    phrase = mod_item["phrase"]

                    chosen: dict[str, Any] | None = None
                    used_local_fallback = False
                    if selected_id is not None:
                        chosen = next(
                            (
                                c
                                for c in mod_item["candidates"]
                                if c["hpo_id"] == selected_id
                            ),
                            None,
                        )
                    elif not explicit_null:
                        fallback_match = local_match(
                            phrase=phrase,
                            candidates=candidates_by_phrase_key.get(
                                mod_item["phrase_key"], []
                            ),
                        )
                        if (
                            fallback_match is not None
                            and _safe_float(fallback_match.get("score"), 0.0)
                            >= self.similarity_threshold
                        ):
                            chosen = fallback_match
                            used_local_fallback = True

                    if chosen is None:
                        llm_trace.append(
                            {
                                "phrase": phrase,
                                "finding_term_id": mod_item["finding_term"]["id"],
                                "term_id": None,
                                "explicit_null": explicit_null,
                            }
                        )
                        continue

                    if finding_already_expresses_modifier(
                        finding_label=finding_label,
                        modifier_label=str(chosen["term_name"]),
                        modifier_phrase=phrase,
                    ):
                        outcome.suppressed_double_encoding += 1
                        suppressed_trace.append(
                            {
                                "phrase": phrase,
                                "finding_term_id": mod_item["finding_term"]["id"],
                                "modifier_term_id": chosen["hpo_id"],
                                "reason": "double_encoding_llm_guard",
                            }
                        )
                        continue

                    resolved_by_task[task_key] = (
                        str(chosen["hpo_id"]),
                        str(chosen["term_name"]),
                    )
                    if used_local_fallback:
                        outcome.local_matches += 1
                    else:
                        outcome.llm_mapped += 1
                    llm_trace.append(
                        {
                            "phrase": phrase,
                            "finding_term_id": mod_item["finding_term"]["id"],
                            "term_id": chosen["hpo_id"],
                            "label": chosen["term_name"],
                            "match_method": "local" if used_local_fallback else "llm",
                            **({"local_fallback": True} if used_local_fallback else {}),
                        }
                    )
            outcome.phase2b_llm_seconds = round(
                time.perf_counter() - phase2b_llm_start, 6
            )

        # Locate modifier spans and enforce disjoint span carving per finding.
        locator = build_evidence_locator(text, grounded_chunks)
        resolved_per_finding: dict[int, list[tuple[str, str, str]]] = {}
        finding_by_id: dict[int, LLMPhenotype] = {}
        for finding, raw_phrase, task_key in finding_tasks:
            resolved_mod = resolved_by_task.get(task_key)
            if resolved_mod is None:
                continue
            finding_by_id[id(finding)] = finding
            resolved_per_finding.setdefault(id(finding), []).append(
                (resolved_mod[0], resolved_mod[1], raw_phrase)
            )

        for fid, mod_entries in resolved_per_finding.items():
            attach_and_carve_modifiers(
                finding=finding_by_id[fid],
                resolved_mods=mod_entries,
                text=text,
                locator=locator,
            )

        outcome.trace = {
            "local": local_trace,
            "llm": llm_trace,
            "suppressed": suppressed_trace,
        }
        return outcome

    def _extract_candidates(
        self,
        *,
        phrase: str,
        batch_result: dict[str, Any],
        profile: OntologyProfile,
        guard_map: Mapping[str, frozenset[str]],
    ) -> tuple[list[dict[str, Any]], list[OntologyWarning], bool]:
        """Parse and validate retrieved modifier candidates for one phrase.

        Returns ``(accepted_candidates, warnings, matched_disallowed)``.
        """
        if not isinstance(batch_result, Mapping):
            return [], [], False

        raw_candidates: list[dict[str, Any]] = []
        if "candidates" in batch_result:
            for candidate in batch_result.get("candidates") or []:
                if not isinstance(candidate, dict):
                    continue
                hpo_id = str(candidate.get("hpo_id", "")).strip()
                label = _extract_candidate_label(candidate)
                if not hpo_id or not label or not CURIE_RE.match(hpo_id):
                    continue
                raw_candidates.append(
                    {
                        **dict(candidate),
                        "hpo_id": hpo_id,
                        "term_name": label,
                        "score": _safe_float(candidate.get("score"), 0.0),
                        "retrieval_query": phrase,
                    }
                )
        else:
            metadatas = extract_first_result_list(batch_result, "metadatas")
            similarities = extract_first_result_list(batch_result, "similarities")
            for idx, metadata in enumerate(metadatas):
                if not isinstance(metadata, dict):
                    continue
                hpo_id = str(metadata.get("hpo_id", "")).strip()
                label = _extract_candidate_label(metadata)
                score = (
                    _safe_float(similarities[idx], 0.0)
                    if idx < len(similarities)
                    else 0.0
                )
                if hpo_id and label and CURIE_RE.match(hpo_id):
                    raw_candidates.append(
                        {
                            "hpo_id": hpo_id,
                            "term_name": label,
                            "score": score,
                            "retrieval_query": phrase,
                        }
                    )

        deduped: dict[str, dict[str, Any]] = {}
        for candidate in raw_candidates:
            hpo_id = str(candidate.get("hpo_id", "")).strip()
            if not hpo_id:
                continue
            existing = deduped.get(hpo_id)
            if existing is None or _safe_float(
                candidate.get("score"), 0.0
            ) > _safe_float(existing.get("score"), 0.0):
                deduped[hpo_id] = candidate

        ranked = sorted(
            deduped.values(),
            key=lambda candidate: _safe_float(candidate.get("score"), 0.0),
            reverse=True,
        )

        accepted: list[dict[str, Any]] = []
        disallowed: list[dict[str, Any]] = []
        disallowed_warnings: dict[str, tuple[OntologyWarning, ...]] = {}
        for candidate in ranked:
            hpo_id = str(candidate.get("hpo_id", "")).strip()
            decision = check_modifier_term(
                hpo_id, profile=profile, ancestors_map=guard_map
            )
            if decision.accepted:
                accepted.append(candidate)
            elif decision.warnings:
                disallowed.append(candidate)
                disallowed_warnings[hpo_id] = decision.warnings

        warnings: list[OntologyWarning] = []
        matched_disallowed = False
        if disallowed:
            best_accepted_score = (
                _safe_float(accepted[0].get("score"), 0.0) if accepted else -1.0
            )
            local_disallowed = local_match(phrase=phrase, candidates=disallowed)
            local_disallowed_score = (
                _safe_float(local_disallowed.get("score"), 0.0)
                if local_disallowed is not None
                else -1.0
            )
            if (
                local_disallowed is not None
                and local_disallowed_score >= self.similarity_threshold
                and local_disallowed_score >= best_accepted_score
            ):
                warnings.extend(
                    disallowed_warnings.get(str(local_disallowed["hpo_id"]), ())
                )
                matched_disallowed = True
            else:
                top_raw = ranked[0] if ranked else None
                if (
                    top_raw is not None
                    and str(top_raw.get("hpo_id", "")) in disallowed_warnings
                    and _safe_float(top_raw.get("score"), 0.0)
                    >= self.similarity_threshold
                ):
                    warnings.extend(disallowed_warnings[str(top_raw["hpo_id"])])
                    matched_disallowed = True

        return (
            accepted[: min(self.n_results_per_phrase, 25)],
            warnings,
            matched_disallowed,
        )
