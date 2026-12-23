from __future__ import annotations

import json
import re
from functools import cache
from typing import Any, TypeAlias

from phentrieve.llm.config import (
    NEGATED_ASSERTION,
    PRESENT_ASSERTION,
    UNCERTAIN_ASSERTION,
)
from phentrieve.llm.pipeline_phase1 import (
    UNIT_TOKEN_PATTERN,
    clean_text,
    experiencer_for_category,
    normalize_category,
    normalize_phrase_text,
    tokenize,
)
from phentrieve.llm.pipeline_trace import sum_usage_dicts
from phentrieve.llm.prompts.loader import (
    get_batch_mapping_prompt,
    get_batch_modifier_mapping_prompt,
    get_mapping_prompt,
    get_modifier_mapping_prompt,
)
from phentrieve.llm.types import (
    LLMBatchMappingSelection,
    LLMBatchMappingSelections,
    LLMMappingSelection,
    LLMPhenotype,
    LLMPhenotypeEvidence,
)
from phentrieve.llm.utils import parse_assertion
from phentrieve.modifier_models import ModifierSegment

DEFAULT_MAX_MODIFIER_CANDIDATES = 5

# Minimum retrieval score to accept a candidate without the mapping model.
LOCAL_MATCH_MIN_SCORE = 0.85

CATEGORY_TO_ASSERTION = {
    "abnormal": PRESENT_ASSERTION,
    "normal": NEGATED_ASSERTION,
    "suspected": UNCERTAIN_ASSERTION,
    "family_history": "family_history",
    "other": "other",
}

# Project the PIPELINE assertion vocabulary (present | negated | uncertain) back
# onto the legacy proband category enum, so the derived-compat category reflects
# the (experiencer, assertion) axes rather than the raw legacy value (D3).
ASSERTION_TO_CATEGORY = {
    PRESENT_ASSERTION: "abnormal",
    NEGATED_ASSERTION: "normal",
    UNCERTAIN_ASSERTION: "suspected",
}


def derive_category_from_axes(
    experiencer: str | None,
    assertion: str | None,
    fallback_category: str,
) -> str:
    """Derive the legacy-compat category from the orthogonal axes (D3).

    The category enum conflates experiencer and assertion; this rebuilds it from
    the resolved axes so the stored ``category`` stays consistent with the
    model-driven ``assertion``. Non-proband experiencers dominate; otherwise the
    pipeline assertion projects back onto the proband category enum. When the
    axes are absent or the assertion is not a proband-polarity value, the
    supplied ``fallback_category`` is preserved for backward compatibility.
    """
    if experiencer == "family_history":
        return "family_history"
    if experiencer == "other":
        return "other"
    return ASSERTION_TO_CATEGORY.get(assertion or "", fallback_category)


@cache
def _assertion_cue_pattern(language: str) -> re.Pattern[str] | None:
    """Leading or trailing negation/normality cue of the bundled resources."""
    # Imported here: phentrieve.text_processing imports this package.
    from phentrieve.text_processing.resource_loader import load_language_resource

    base_lang = (language or "").strip().lower().split("-", 1)[0]
    if not base_lang:
        return None
    cues: set[str] = set()
    for filename, config_key in (
        ("negation_prefixes.json", "negation_prefixes_file"),
        ("normality_cues.json", "normality_cues_file"),
    ):
        resource = load_language_resource(filename, config_key)
        lang_cues = resource.get(base_lang) or resource.get("en", [])
        cues.update(cue.strip() for cue in lang_cues if cue.strip())
    if not cues:
        return None
    alternatives = "|".join(
        re.escape(cue) for cue in sorted(cues, key=len, reverse=True)
    )
    return re.compile(
        rf"^(?:{alternatives})(?!\w)\W*|\W*(?<!\w)(?:{alternatives})$",
        re.IGNORECASE,
    )


def strip_assertion_cue(phrase: str, language: str) -> str:
    """``phrase`` without a leading or trailing negation/normality cue."""
    base_lang = (language or "").strip().lower().split("-", 1)[0]
    pattern = _assertion_cue_pattern(base_lang)
    if pattern is None:
        return phrase
    return " ".join(pattern.sub(" ", phrase).split())


def prepare_retrieval_queries(
    phrase: str, *, strip_cue: bool = False, language: str = ""
) -> list[str]:
    """Retrieval queries for one phrase.

    With ``strip_cue`` (normal or negated phrases) a variant without the cue
    is added, because the mapping looks for the abnormal concept (#491).
    """
    original = " ".join(str(phrase or "").split()).strip()
    if not original:
        return []

    variants = [original]
    stripped_units = " ".join(UNIT_TOKEN_PATTERN.sub(" ", original).split())
    if stripped_units and stripped_units != original:
        variants.append(stripped_units)
    if strip_cue:
        for variant in list(variants):
            stripped_cue = strip_assertion_cue(variant, language)
            if stripped_cue and stripped_cue not in variants:
                variants.append(stripped_cue)
    return variants


def candidate_match_text(candidate: dict[str, Any]) -> str:
    matched_text = str(candidate.get("matched_text", "") or "").strip()
    if matched_text:
        return matched_text
    return str(candidate.get("term_name", "") or "")


def normalize_mapping_phrase_key(text: str) -> str:
    return normalize_phrase_text(text)


def candidate_id_tuple(item: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                str(candidate.get("hpo_id", "")).strip()
                for candidate in item.get("candidates", [])
                if str(candidate.get("hpo_id", "")).strip()
            }
        )
    )


RetrievalKey: TypeAlias = tuple[str, str]
MappingKey: TypeAlias = tuple[str, str, tuple[str, ...], tuple[str, ...]]


def retrieval_dedupe_key(item: dict[str, Any]) -> RetrievalKey:
    """Key of items that share one candidate retrieval."""
    return (
        normalize_mapping_phrase_key(str(item.get("phrase", ""))),
        normalize_category(str(item.get("category", ""))),
    )


def mapping_dedupe_key(item: dict[str, Any]) -> MappingKey:
    """Key of items that share one mapping decision.

    Includes the context the mapping prompt shows: the same words can name
    different findings ("marked delay" under "Speech" and under "Motor").
    """
    context = item.get("grounded_context") or {}
    return (
        *retrieval_dedupe_key(item),
        candidate_id_tuple(item),
        (
            normalize_grounded_text(context.get("primary_chunk_text")),
            *map(normalize_grounded_text, context.get("neighbor_chunk_texts") or []),
        ),
    )


def normalize_grounded_text(text: Any) -> str:
    return str(text or "").strip()


def mapping_batch_item_id(index: int) -> str:
    return f"item_{index + 1}"


# Decimals kept for ``retrieval_score`` in the mapping payload. Rounding is
# monotonic and candidates stay in list order, so it cannot reorder them; two
# candidates show the same value only when their scores differ by less than
# 1e-4, far below what separates candidates for one phrase.
RETRIEVAL_SCORE_DECIMALS = 4


def _round_retrieval_score(score: Any) -> Any:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return score
    return round(float(score), RETRIEVAL_SCORE_DECIMALS)


def _shared_retrieval_query(candidates: list[dict[str, Any]]) -> str | None:
    """Return the query to state once at item level, or None to keep it per candidate.

    The value is the most frequent ``retrieval_query`` (the earliest one on a
    tie). Nothing is lifted when any candidate has no query, because such a
    candidate would then read as retrieved with the item-level one.
    """
    counts: dict[str, int] = {}
    for candidate in candidates:
        query = candidate.get("retrieval_query")
        if not query or not isinstance(query, str):
            return None
        counts[query] = counts.get(query, 0) + 1
    if not counts:
        return None
    # max() returns the first maximal key; dicts keep insertion order.
    return max(counts, key=lambda query: counts[query])


def _compact_candidates(
    candidates: list[dict[str, Any]],
    *,
    shared_query: str | None,
) -> list[dict[str, Any]]:
    compact_list: list[dict[str, Any]] = []
    for candidate in candidates:
        compact_candidate = {
            "id": candidate["hpo_id"],
            "term": candidate["term_name"],
            "retrieval_score": _round_retrieval_score(candidate.get("score")),
        }
        retrieval_query = candidate.get("retrieval_query")
        if retrieval_query and retrieval_query != shared_query:
            compact_candidate["retrieval_query"] = retrieval_query
        matched_text = candidate.get("matched_text")
        # Exact comparison: a difference in case or spacing is kept.
        if matched_text and matched_text != candidate["term_name"]:
            compact_candidate["matched_text"] = matched_text
        if candidate.get("matched_component"):
            compact_candidate["matched_component"] = candidate.get("matched_component")
        compact_list.append(compact_candidate)
    return compact_list


def compact_mapping_item(
    item: dict[str, Any],
    *,
    item_id: str | None = None,
) -> dict[str, Any]:
    grounded_context = dict(item.get("grounded_context", {}) or {})
    neighbor_texts = [
        normalize_grounded_text(text)
        for text in grounded_context.get("neighbor_chunk_texts", [])
        if normalize_grounded_text(text)
    ]
    # NOTE: ``experiencer`` and ``assertion`` are deliberately NOT serialized into
    # the mapping payload. The mapping task is phrase->HPO-id selection; the axes
    # are orthogonal to *which* term a phrase maps to and the mapping templates
    # (en_mapping*.yaml) never reference them. Including them only perturbed the
    # LLM's near-deterministic candidate pick (flipping bare fragments toward
    # top-scored *modifier* nodes, e.g. "visuospatial"->HP:0012836), causing a
    # measured precision regression. The axes still reach the resolver via the
    # ORIGINAL item in ``phenotype_from_candidate`` (model-assertion-wins, B1),
    # so dropping them here is behavior-preserving for the contract and only
    # restores the baseline mapping input.
    candidates = list(item["candidates"])
    shared_query = _shared_retrieval_query(candidates)
    compact_item: dict[str, Any] = {
        "primary_chunk_text": normalize_grounded_text(
            grounded_context.get("primary_chunk_text")
        ),
    }
    if neighbor_texts:
        compact_item["neighbor_chunk_texts"] = neighbor_texts
    compact_item["phrase"] = str(item["phrase"]).lower().replace("-", " ").strip()
    compact_item["category"] = item["category"]
    # Token compaction, lossless in meaning: a candidate without its own
    # ``retrieval_query`` was retrieved with the item-level one, and a candidate
    # without ``matched_text`` matched on its ``term`` (or the retriever gave no
    # matched text, as before). Candidate count and order are unchanged.
    if shared_query is not None:
        compact_item["retrieval_query"] = shared_query
    compact_item["candidates"] = _compact_candidates(
        candidates, shared_query=shared_query
    )
    if item_id is not None:
        compact_item["item_id"] = item_id
    return compact_item


def compact_modifier_mapping_item(
    item: dict[str, Any],
    *,
    item_id: str | None = None,
    max_candidates: int = DEFAULT_MAX_MODIFIER_CANDIDATES,
) -> dict[str, Any]:
    grounded_context = dict(item.get("grounded_context", {}) or {})
    neighbor_texts = [
        normalize_grounded_text(text)
        for text in grounded_context.get("neighbor_chunk_texts", [])
        if normalize_grounded_text(text)
    ]
    raw_finding = item.get("finding_term") or {}
    finding_term = {
        "id": str(raw_finding.get("id", "")).strip(),
        "label": str(raw_finding.get("label", "")).strip(),
    }
    candidates = list(item.get("candidates", []))[: max(int(max_candidates), 0)]
    shared_query = _shared_retrieval_query(candidates)
    compact_item: dict[str, Any] = {
        "phrase": str(item.get("phrase", "")).strip(),
        "finding_term": finding_term,
        "primary_chunk_text": normalize_grounded_text(
            grounded_context.get("primary_chunk_text")
        ),
    }
    if neighbor_texts:
        compact_item["neighbor_chunk_texts"] = neighbor_texts
    if shared_query is not None:
        compact_item["retrieval_query"] = shared_query
    compact_item["candidates"] = _compact_candidates(
        candidates, shared_query=shared_query
    )
    if item_id is not None:
        compact_item["item_id"] = item_id
    return compact_item


def extract_first_result_list(
    batch_result: dict[str, Any],
    key: str,
) -> list[Any]:
    values = batch_result.get(key)
    if not isinstance(values, list) or not values:
        return []
    first = values[0]
    return first if isinstance(first, list) else []


def build_grounded_context(
    *,
    item: dict[str, Any],
    grounded_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    chunk_lookup = {chunk["chunk_id"]: chunk for chunk in grounded_chunks}
    chunk_ids = [int(chunk_id) for chunk_id in item.get("chunk_ids", [])]
    primary = chunk_lookup.get(chunk_ids[0]) if chunk_ids else None
    neighbor_ids = [chunk_ids[0] - 1, chunk_ids[0] + 1] if chunk_ids else []
    neighbors = [
        chunk_lookup[cid]
        for cid in neighbor_ids
        if cid in chunk_lookup and chunk_lookup[cid] is not primary
    ]
    return {
        "chunk_ids": chunk_ids,
        "primary_chunk_text": (
            primary.get("text", "")
            if primary
            else item.get("evidence_text") or item.get("phrase", "")
        ),
        "neighbor_chunk_texts": [chunk.get("text", "") for chunk in neighbors],
    }


def hybrid_select_candidates(
    *,
    phrase: str,
    metadatas: list[dict[str, Any]],
    similarities: list[float],
    max_unique_candidates: int,
    min_unique_candidates: int,
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    phrase_tokens = tokenize(phrase)

    for index, metadata in enumerate(metadatas):
        if len(selected) >= max_unique_candidates:
            break

        hpo_id = str(metadata.get("hpo_id", "")).strip()
        if not hpo_id or hpo_id in seen_ids:
            continue

        label = str(metadata.get("label", "")).strip()
        similarity = float(similarities[index]) if index < len(similarities) else 0.0
        label_tokens = tokenize(label)

        has_token_overlap = bool(phrase_tokens & label_tokens)
        meets_threshold = similarity >= similarity_threshold
        requires_fill = len(selected) < min_unique_candidates

        if has_token_overlap or meets_threshold or requires_fill:
            seen_ids.add(hpo_id)
            selected.append(
                {
                    "hpo_id": hpo_id,
                    "term_name": label,
                    "score": similarity,
                }
            )
    return selected


def _run_bounded_mapping_prompt(
    *,
    provider: Any,
    system_prompt: str,
    user_prompt: str,
    response_model: type[Any],
    batch_size: int,
) -> tuple[Any, dict[str, int]]:
    """Run a Phase 2B mapping call with a scaled initial cap and one truncation fallback."""
    from phentrieve.llm.config import DEFAULT_PROVIDER_MAX_TOKENS
    from phentrieve.llm.providers.base import is_output_truncation_finish_reason

    initial_budget = min(4096, max(512, 256 * batch_size))
    try:
        response = provider.run_structured_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            max_output_tokens=initial_budget,
        )
        usage = dict(getattr(provider, "last_usage", {}) or {})
        return response, usage
    except Exception:
        finish_reason = getattr(provider, "last_finish_reason", None)
        if (
            not is_output_truncation_finish_reason(finish_reason)
            or initial_budget >= DEFAULT_PROVIDER_MAX_TOKENS
        ):
            raise
        first_usage = dict(getattr(provider, "last_usage", {}) or {})
        first_requests = int(getattr(provider, "last_request_count", 0) or 0)
        try:
            response = provider.run_structured_prompt(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                max_output_tokens=DEFAULT_PROVIDER_MAX_TOKENS,
            )
        finally:
            # Also when the second call fails: both were paid for.
            merged_usage = sum_usage_dicts(
                first_usage, dict(getattr(provider, "last_usage", {}) or {})
            )
            if hasattr(provider, "last_usage"):
                provider.last_usage = merged_usage
            if hasattr(provider, "last_request_count"):
                provider.last_request_count = first_requests + int(
                    getattr(provider, "last_request_count", 0) or 0
                )
        return response, merged_usage


def run_mapping_batch(
    *,
    provider,
    batch: list[dict[str, Any]],
    mapping_prompt,
    force_batch_template: bool = False,
) -> tuple[LLMMappingSelection | LLMBatchMappingSelections, dict[str, int]]:
    response_model: type[LLMMappingSelection] | type[LLMBatchMappingSelections]
    if len(batch) == 1 and not force_batch_template:
        batch_mapping_prompt = get_mapping_prompt(mapping_prompt.language)
        candidate_payload = json.dumps(
            compact_mapping_item(batch[0]),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        response_model = LLMMappingSelection
    else:
        batch_mapping_prompt = get_batch_mapping_prompt(mapping_prompt.language)
        candidate_payload = json.dumps(
            {
                "items": [
                    compact_mapping_item(
                        item,
                        item_id=mapping_batch_item_id(index),
                    )
                    for index, item in enumerate(batch)
                ]
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        response_model = LLMBatchMappingSelections
    return _run_bounded_mapping_prompt(
        provider=provider,
        system_prompt=batch_mapping_prompt.render_system_prompt(
            language=batch_mapping_prompt.language
        ),
        user_prompt=batch_mapping_prompt.render_user_prompt(
            candidate_payload,
            language=batch_mapping_prompt.language,
        ),
        response_model=response_model,
        batch_size=len(batch),
    )


def run_modifier_mapping_batch(
    *,
    provider,
    batch: list[dict[str, Any]],
    mapping_prompt,
    force_batch_template: bool = False,
) -> tuple[LLMMappingSelection | LLMBatchMappingSelections, dict[str, int]]:
    response_model: type[LLMMappingSelection] | type[LLMBatchMappingSelections]
    if len(batch) == 1 and not force_batch_template:
        batch_mapping_prompt = get_modifier_mapping_prompt(mapping_prompt.language)
        candidate_payload = json.dumps(
            compact_modifier_mapping_item(batch[0]),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        response_model = LLMMappingSelection
    else:
        batch_mapping_prompt = get_batch_modifier_mapping_prompt(
            mapping_prompt.language
        )
        candidate_payload = json.dumps(
            {
                "items": [
                    compact_modifier_mapping_item(
                        item,
                        item_id=mapping_batch_item_id(index),
                    )
                    for index, item in enumerate(batch)
                ]
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        response_model = LLMBatchMappingSelections
    return _run_bounded_mapping_prompt(
        provider=provider,
        system_prompt=batch_mapping_prompt.render_system_prompt(
            language=batch_mapping_prompt.language
        ),
        user_prompt=batch_mapping_prompt.render_user_prompt(
            candidate_payload,
            language=batch_mapping_prompt.language,
        ),
        response_model=response_model,
        batch_size=len(batch),
    )


def finding_already_expresses_modifier(
    *,
    finding_label: str,
    modifier_label: str,
    modifier_phrase: str,
) -> bool:
    """Return True when ``finding_label`` already encodes the modifier.

    Conservative deterministic anti-double-encoding check: suppresses obvious
    lexical overlaps (e.g. ``"bilateral"`` on ``"Bilateral cataract"``) before
    local acceptance or LLM mapping.
    """
    finding_tokens = tokenize(finding_label)
    if not finding_tokens:
        return False
    for candidate_text in (modifier_label, modifier_phrase):
        tokens = tokenize(candidate_text)
        if (
            tokens
            and any(len(token) > 1 for token in tokens)
            and tokens <= finding_tokens
        ):
            return True
    return False


def optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


# Categories that encode a polarity other than present.
_POLARITY_CATEGORIES = frozenset({"normal", "suspected"})


def resolve_proband_assertion(category: str, model_assertion: str | None) -> str:
    """The single rule that combines the category and assertion axes.

    An explicit ``negated`` or ``uncertain`` assertion wins over the category.
    A ``present`` assertion never overrides a category that encodes another
    polarity (Normal -> negated, Suspected -> uncertain), because ``present``
    is also the schema default a model may leak (#495). Without an assertion
    the category decides.
    """
    if model_assertion == PRESENT_ASSERTION and category in _POLARITY_CATEGORIES:
        return CATEGORY_TO_ASSERTION[category]
    if model_assertion is not None:
        return model_assertion
    return CATEGORY_TO_ASSERTION.get(category, PRESENT_ASSERTION)


def axes_disagree(item: dict[str, Any]) -> bool:
    """Whether the model's assertion contradicts the polarity of its category."""
    category = normalize_category(str(item.get("category", "")))
    if item.get("assertion") is None or category not in {
        "abnormal",
        "normal",
        "suspected",
    }:
        return False
    return (
        str(parse_assertion(item["assertion"]).value)
        != (CATEGORY_TO_ASSERTION[category])
    )


def phenotype_from_candidate(
    *,
    item: dict[str, Any],
    candidate: dict[str, Any],
    match_method: str = "local",
) -> LLMPhenotype:
    evidence = LLMPhenotypeEvidence(
        phrase=str(item["phrase"]),
        evidence_text=item.get("evidence_text"),
        chunk_ids=list(item.get("chunk_ids", [])),
        start_char=item.get("start_char"),
        end_char=item.get("end_char"),
        offset_basis=item.get("offset_basis"),
        match_method=match_method,
    )
    normalized_category = normalize_category(str(item.get("category", "")))
    model_assertion = (
        parse_assertion(item["assertion"]).value
        if item.get("assertion") is not None
        else None
    )
    resolved_assertion = resolve_proband_assertion(normalized_category, model_assertion)
    resolved_experiencer = (
        item["experiencer"]
        if item.get("experiencer")
        else experiencer_for_category(str(item.get("category", "")))
    )
    return LLMPhenotype(
        term_id=candidate["hpo_id"],
        label=candidate["term_name"],
        evidence=item["phrase"],
        assertion=resolved_assertion,
        experiencer=resolved_experiencer,
        temporality=item.get("temporality") or "unknown",
        negated_qualifier=(item.get("negated_qualifier") or None),
        # Derived-compat: store the category projected from the resolved axes,
        # not the raw legacy value (D3).
        category=derive_category_from_axes(
            resolved_experiencer, resolved_assertion, normalized_category
        ),
        confidence=(
            optional_float(candidate.get("confidence"))
            if candidate.get("confidence") is not None
            else float(candidate.get("score", 0.0) or 0.0)
        ),
        score=float(candidate.get("score", 0.0) or 0.0),
        evidence_records=[evidence],
    )


def select_candidate_id(
    *,
    mapping_response: LLMMappingSelection,
    candidates: list[dict[str, Any]],
) -> str | None:
    candidate_ids = {candidate["hpo_id"] for candidate in candidates}
    return mapping_response.hpo_id if mapping_response.hpo_id in candidate_ids else None


def select_candidate_ids(
    *,
    mapping_response: LLMMappingSelection | LLMBatchMappingSelections,
    batch: list[dict[str, Any]],
) -> dict[str, str | None]:
    if isinstance(mapping_response, LLMMappingSelection):
        if len(batch) != 1:
            return {mapping_batch_item_id(index): None for index, _ in enumerate(batch)}
        return {
            mapping_batch_item_id(0): select_candidate_id(
                mapping_response=mapping_response,
                candidates=batch[0]["candidates"],
            )
        }

    selected: dict[str, str | None] = {
        mapping_batch_item_id(index): None for index, _ in enumerate(batch)
    }
    if not isinstance(mapping_response, LLMBatchMappingSelections):
        return selected

    candidates_by_item_id = {
        mapping_batch_item_id(index): {
            candidate["hpo_id"] for candidate in item["candidates"]
        }
        for index, item in enumerate(batch)
    }
    for mapping in mapping_response.mappings:
        item_id = mapping.item_id
        selected_id = mapping.hpo_id
        if (
            isinstance(selected_id, str)
            and item_id in candidates_by_item_id
            and selected_id in candidates_by_item_id[item_id]
        ):
            selected[item_id] = selected_id
    return selected


def _sent_empty_hpo_id(
    mapping: LLMMappingSelection | LLMBatchMappingSelection,
) -> bool:
    """Whether the response contained ``hpo_id`` with a null or empty value."""
    return "hpo_id" in mapping.model_fields_set and not mapping.hpo_id


def explicit_null_item_ids(
    *,
    mapping_response: LLMMappingSelection | LLMBatchMappingSelections,
    batch: list[dict[str, Any]],
) -> set[str]:
    """Item ids the mapping model explicitly answered with ``hpo_id: null``.

    An explicit null is a decision that no candidate fits; unlike a missing
    item, an omitted ``hpo_id`` key or an id outside the candidates it must not
    trigger the local fallback (#490). ``hpo_id`` defaults to ``None``, so only
    a key the model actually sent counts.
    """
    if isinstance(mapping_response, LLMMappingSelection):
        return (
            {mapping_batch_item_id(0)}
            if _sent_empty_hpo_id(mapping_response)
            else set()
        )
    if not isinstance(mapping_response, LLMBatchMappingSelections):
        return set()
    batch_ids = {mapping_batch_item_id(index) for index in range(len(batch))}
    return {
        mapping.item_id
        for mapping in mapping_response.mappings
        if _sent_empty_hpo_id(mapping) and mapping.item_id in batch_ids
    }


def _merge_modifier_segments_unique(
    existing: list[ModifierSegment], incoming: list[ModifierSegment]
) -> list[ModifierSegment]:
    merged: list[ModifierSegment] = []
    seen: set[tuple[int, int, str]] = set()
    for segment in (*existing, *incoming):
        key = (segment.start, segment.end, segment.text)
        if key not in seen:
            seen.add(key)
            merged.append(segment)
    return merged


def _merge_term_evidence(target: LLMPhenotype, term: LLMPhenotype) -> None:
    target.evidence_records.extend(term.evidence_records)
    if not target.evidence and term.evidence:
        target.evidence = term.evidence
    if term.modifiers:
        index_by_term_id = {
            modifier.term_id: idx for idx, modifier in enumerate(target.modifiers)
        }
        for incoming in term.modifiers:
            existing_idx = index_by_term_id.get(incoming.term_id)
            if existing_idx is None:
                index_by_term_id[incoming.term_id] = len(target.modifiers)
                target.modifiers.append(incoming.model_copy(deep=True))
            else:
                current = target.modifiers[existing_idx]
                merged_segments = _merge_modifier_segments_unique(
                    current.segments, incoming.segments
                )
                source = current.source or incoming.source
                target.modifiers[existing_idx] = current.model_copy(
                    update={"segments": merged_segments, "source": source}
                )
    if term.warnings:
        seen_warnings = {
            (warning.code, warning.term_id, warning.message)
            for warning in target.warnings
        }
        for warning in term.warnings:
            key = (warning.code, warning.term_id, warning.message)
            if key not in seen_warnings:
                seen_warnings.add(key)
                target.warnings.append(warning.model_copy(deep=True))


def deduplicate_terms(terms: list[LLMPhenotype]) -> list[LLMPhenotype]:
    deduplicated: dict[tuple[str, str, str, str], LLMPhenotype] = {}
    for term in terms:
        key = (term.term_id, term.experiencer, term.assertion, term.temporality)
        if key not in deduplicated:
            deduplicated[key] = term
            continue
        _merge_term_evidence(deduplicated[key], term)
    # A term whose temporality is unknown joins its twin with a known
    # temporality; current and historical twins stay separate findings.
    known: dict[tuple[str, str, str], LLMPhenotype] = {}
    for key, term in deduplicated.items():
        if term.temporality != "unknown":
            known.setdefault(key[:3], term)
    result: list[LLMPhenotype] = []
    for key, term in deduplicated.items():
        target = known.get(key[:3]) if term.temporality == "unknown" else None
        if target is None:
            result.append(term)
        else:
            _merge_term_evidence(target, term)
    return result


# Word starts meaning "less of" in the languages with a retrieval vocabulary. A
# phrase that lowers something must not be matched to the bare quantity: HPO
# lists neutral synonyms ("Sweating") for the raised state (Hyperhidrosis).
_DECREASE_WORD_PATTERN = re.compile(
    r"^(?:"
    r"decreas|reduc|diminish|lowered|low$|less$"  # en
    r"|verminder|verringer|reduz|erniedrig|herabgesetzt|niedrig"  # de
    r"|diminu|r[eé]dui|abaiss"  # fr
    r"|disminu|baj[oa]s?$"  # es
    r"|gereduceer|verlaag|afgenomen|laag$|lage$"  # nl
    r")"
)

# Words without clinical meaning: "difficulty in walking" names "Difficulty walking".
_FUNCTION_TOKENS = frozenset({"in", "of", "the"})


def local_match(
    *,
    phrase: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The candidate that ``phrase`` names literally, or ``None``.

    Accepted without the mapping model are only candidates with the same words
    as the phrase (in any order), or whose whole text stands in the phrase and that scored at
    least ``LOCAL_MATCH_MIN_SCORE``. Spelling similarity is deliberately not
    used: opposites and unrelated findings differ by one or two letters in every
    language (hypo-/hyperkalemia, dysphagia/dysphasia, erhöht/erniedrigt).
    """
    phrase_tokens = tokenize(phrase) - _FUNCTION_TOKENS
    if not phrase_tokens:
        return None

    for candidate in candidates:
        match_tokens = tokenize(candidate_match_text(candidate)) - _FUNCTION_TOKENS
        if match_tokens == phrase_tokens:
            return candidate

    if len(phrase_tokens) > 1:
        phrase_clean = clean_text(phrase)
        for candidate in candidates:
            if float(candidate.get("score", 0.0) or 0.0) < LOCAL_MATCH_MIN_SCORE:
                continue
            match_text = candidate_match_text(candidate)
            # Parentheses are kept: "Cysts (liver)" is not named by "renal cysts".
            match_normalized = normalize_phrase_text(match_text)
            if not match_normalized or not re_search_word(
                match_normalized, phrase_clean
            ):
                continue
            unmatched_tokens = phrase_tokens - tokenize(match_text)
            if any(map(_DECREASE_WORD_PATTERN.match, unmatched_tokens)):
                continue
            return candidate
    return None


def re_search_word(needle: str, haystack: str) -> bool:
    # The substring test first: compiling one pattern per candidate dominated
    # local matching and flushed the global ``re`` cache.
    return needle in haystack and bool(re.search(rf"\b{re.escape(needle)}\b", haystack))
