"""Focused helpers for hpo_extraction_orchestrator.

Split out from the 298-LOC god function orchestrate_hpo_extraction()
so each concern can be tested, read, and evolved independently.

The public API surface remains orchestrate_hpo_extraction(); these
helpers are a private implementation detail (leading underscore on
the module name). Tests exercise them via the public function.
"""

import logging
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any

from phentrieve.config import DEFAULT_HPO_DB_FILENAME
from phentrieve.llm.ontology_guard import (
    is_non_phenotypic_abnormality,
    load_guard_map,
)
from phentrieve.retrieval.details_enrichment import get_shared_database
from phentrieve.retrieval.text_attribution import (
    _compile_phrase_pattern,
    get_text_attributions,
)
from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.utils import get_default_data_dir, resolve_data_path

logger = logging.getLogger(__name__)

_EDGE_PUNCTUATION = ".,;:!?()[]\"'"

_STATUS_PRIORITY: dict[str, int] = {
    "affirmed": 3,
    "uncertain": 2,
    "negated": 1,
    "normal": 0,
}


def process_chunk_matches(
    text_chunks: list[str],
    all_query_results: list[dict[str, Any]],
    num_results_per_chunk: int,
    chunk_retrieval_threshold: float,
    top_term_per_chunk: bool,
    assertion_statuses: list[str | None] | None,
    chunk_negated_scope_texts: list[list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Convert batched retriever results into per-chunk match lists.

    Applies chunk_retrieval_threshold, the num_results_per_chunk cap,
    the top_term_per_chunk filter, and propagates assertion_statuses
    from the parallel list onto each match. The chunk-level status is the
    fallback; ``build_evidence_map`` refines it per match using
    ``negated_scope_texts`` (assessment defect D1).

    Terms known to sit outside the Phenotypic abnormality subtree (clinical
    modifier, clinical course, mode of inheritance, ...) are skipped: they are
    not patient phenotypes (#468). A skipped term does not use up one of the
    num_results_per_chunk slots or the top_term_per_chunk slot, so the next
    retrieved candidate takes its place. The guard fails open: unknown terms
    are kept, and nothing is skipped when the HPO graph is unavailable.

    Returns one dict per input chunk with keys: chunk_idx, chunk_text,
    matches (list of {id, name, score, assertion_status}), and
    negated_scope_texts.
    """
    chunk_results: list[dict[str, Any]] = []
    # Loaded once: the guard checks every candidate of every chunk below.
    guard_map = load_guard_map()
    non_phenotype_skipped = 0
    for chunk_idx, chunk_text in enumerate(text_chunks):
        try:
            query_results = all_query_results[chunk_idx]
            current_hpo_matches: list[dict[str, Any]] = []
            metadatas_entry = query_results.get("metadatas") or [[]]
            similarities_entry = query_results.get("similarities") or [[]]
            metadatas_list = metadatas_entry[0] if metadatas_entry else []
            similarities_list = similarities_entry[0] if similarities_entry else []

            matches_added = 0
            for i, metadata in enumerate(metadatas_list):
                if matches_added >= num_results_per_chunk:
                    break
                similarity = similarities_list[i] if i < len(similarities_list) else 0.0
                if similarity < chunk_retrieval_threshold:
                    continue
                hpo_id = metadata.get("id") or metadata.get("hpo_id")
                name = metadata.get("label") or metadata.get("name")
                if not (hpo_id and name):
                    continue
                if is_non_phenotypic_abnormality(hpo_id, guard_map):
                    non_phenotype_skipped += 1
                    continue
                current_hpo_matches.append(
                    {
                        "id": hpo_id,
                        "name": name,
                        "score": similarity,
                        "assertion_status": (
                            assertion_statuses[chunk_idx]
                            if assertion_statuses
                            else None
                        ),
                    }
                )
                matches_added += 1

            logger.debug(
                "Found %d matches for chunk %d", len(current_hpo_matches), chunk_idx + 1
            )

            if top_term_per_chunk and current_hpo_matches:
                current_hpo_matches = [current_hpo_matches[0]]

            chunk_results.append(
                {
                    "chunk_idx": chunk_idx,
                    "chunk_text": chunk_text,
                    "matches": current_hpo_matches,
                    "negated_scope_texts": (
                        chunk_negated_scope_texts[chunk_idx]
                        if chunk_negated_scope_texts
                        and chunk_idx < len(chunk_negated_scope_texts)
                        else []
                    ),
                }
            )
        except Exception:
            logger.exception("Failed to process chunk %s", chunk_idx + 1)
            continue
    if non_phenotype_skipped:
        logger.info(
            "Skipped %d chunk matches outside the Phenotypic abnormality subtree",
            non_phenotype_skipped,
        )
    return chunk_results


def load_term_details(
    all_hpo_ids: set[str],
    include_details: bool,
) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    """Batch-load synonyms (and optionally definitions) for all HPO IDs.

    Returns (synonyms_cache, definitions_cache). definitions_cache is
    always returned but is only populated when include_details is True.
    Both caches are empty dicts if the HPO database file is not found
    or loading fails; the caller treats that as "no enrichment available".
    """
    hpo_synonyms_cache: dict[str, list[str]] = {}
    hpo_definitions_cache: dict[str, str | None] = {}
    if not all_hpo_ids:
        return hpo_synonyms_cache, hpo_definitions_cache

    try:
        data_dir = resolve_data_path(None, "data_dir", get_default_data_dir)
        db_path = data_dir / DEFAULT_HPO_DB_FILENAME
        if not db_path.exists():
            logger.warning(
                f"HPO database not found: {db_path}. Skipping synonym lookup."
            )
            return hpo_synonyms_cache, hpo_definitions_cache

        logger.debug(
            f"Loading {'synonyms and definitions' if include_details else 'synonyms'} "
            f"for {len(all_hpo_ids)} unique HPO terms"
        )
        with get_shared_database.acquire(str(db_path)) as db:
            terms_map = db.get_terms_by_ids(list(all_hpo_ids))

        for hpo_id, term_data in terms_map.items():
            hpo_synonyms_cache[hpo_id] = term_data.get("synonyms", [])
            if include_details:
                hpo_definitions_cache[hpo_id] = term_data.get("definition")

        logger.info(
            f"Loaded {'synonyms and definitions' if include_details else 'synonyms'} "
            f"for {len(hpo_synonyms_cache)} HPO terms"
        )
    except Exception:
        logger.warning("Failed to batch-load HPO term data", exc_info=True)

    return hpo_synonyms_cache, hpo_definitions_cache


def _find_negated_scope_spans(
    chunk_text: str, scope_texts: list[str]
) -> list[tuple[int, int]]:
    """Locate each negated scope concept inside the chunk text.

    The detector reports the negated concept text (e.g. "regression"), lowered
    without changing offsets; we re-find all word-bounded occurrences. The final
    cleaner strips words from both ends of a chunk, so a scope that is not found
    as a whole is located by the longest run of words it shares with the chunk.
    """
    chunk_text = same_length_lower(chunk_text)
    chunk_words = [
        (m.group().strip(_EDGE_PUNCTUATION), m.start(), m.end())
        for m in re.finditer(r"\S+", chunk_text)
    ]
    spans: list[tuple[int, int]] = []
    for raw in scope_texts:
        scope = " ".join((raw or "").split()).strip(_EDGE_PUNCTUATION)
        if not scope:
            continue
        matches = list(_compile_phrase_pattern(scope).finditer(chunk_text))
        if matches:
            spans.extend((m.start(), m.end()) for m in matches)
            continue
        scope_words = [word.strip(_EDGE_PUNCTUATION) for word in scope.split()]
        run = SequenceMatcher(
            None, scope_words, [word for word, _, _ in chunk_words], autojunk=False
        ).find_longest_match()
        shared = chunk_words[run.b : run.b + run.size]
        # A lone letter at an edge is no part of the concept.
        while shared and len(shared[0][0]) < 2:
            shared = shared[1:]
        while shared and len(shared[-1][0]) < 2:
            shared = shared[:-1]
        if any(len(word) > 3 for word, _, _ in shared):
            spans.append((shared[0][1], shared[-1][2]))
    return spans


# "Absent speech", "Lack of sweating", "Inability to walk", "Aplasia/Agenesis of
# the corpus callosum": the term itself says that something is missing.
_ABSENCE = (
    r"absent|absence of|lack of|lacking|no|missing|inability to|unable to|"
    r"cannot|aplasia/agenesis of|agenesis of|aplasia of"
)
_ABSENCE_NAME = re.compile(
    rf"(?:(?:complete|total|congenital)\s+)?(?:{_ABSENCE})\s+(?:the\s+)?(\w.*)"
)


def _absence_verdict(names: list[str], scope_texts: list[str]) -> str | None:
    """Status of a phenotype defined by absence, given what the text negates.

    "No speech at age 4" negates "speech" and thereby affirms "Absent speech";
    "no lack of speech" excludes it, and "no speech delay" says nothing about
    it (None). Only a scope that starts with the missing thing counts.
    """
    lowered = (" ".join(same_length_lower(name).split()) for name in names)
    cores = {m.group(1) for name in lowered if (m := _ABSENCE_NAME.fullmatch(name))}
    if not cores:
        return None
    core = "|".join(re.escape(core) for core in sorted(cores, key=len, reverse=True))
    excluded = re.compile(rf"\b(?:{_ABSENCE})\s+(?:the\s+)?(?:{core})\b")
    affirmed = re.compile(
        rf"(?:(?:the|any|a|an|his|her)\s+)?(?:{core})(?:s|ed|ing)?"
        # "until"/"at night" limit the absence: that is a different finding, and
        # "no breast, ovary or uterus masses" negates the masses.
        r"\s*(?:$|[.;:!?)]|,\s*$|(?:at|by)\s+(?:the\s+)?(?:age|\d))"
    )
    scopes = [" ".join(scope.split()) for scope in scope_texts if scope]
    if any(excluded.search(scope) for scope in scopes):
        return "negated"
    if any(affirmed.match(scope) for scope in scopes):
        return "affirmed"
    return None


def _resolve_match_assertion(
    chunk_status: str | None,
    chunk_text: str,
    scope_texts: list[str],
    attributions: list[dict[str, Any]],
    names: list[str] | None = None,
) -> str | None:
    """Refine a chunk-level negation to the matches it actually scopes.

    Only the NEGATED case is span-gated (the over-negation defect D1); AFFIRMED,
    NORMAL and UNCERTAIN pass through unchanged. When the negated scope cannot be
    localized in the chunk, or the match has no attribution span, fall back to
    the chunk-level status so cue-stripped single-concept chunks stay negated
    (preserves the C1 behaviour).

    ``names`` are the label and synonyms of the matched term. A term that is
    defined by absence is affirmed by the negation of what is missing.
    """
    if chunk_status != "negated" or not scope_texts:
        return chunk_status
    if verdict := _absence_verdict(names or [], scope_texts):
        return verdict
    neg_spans = _find_negated_scope_spans(chunk_text, scope_texts)
    if not neg_spans or not attributions:
        return chunk_status
    for attribution in attributions:
        a_start = attribution.get("start_char")
        a_end = attribution.get("end_char")
        if a_start is None or a_end is None:
            continue
        for n_start, n_end in neg_spans:
            if a_start < n_end and n_start < a_end:
                return "negated"
    return "affirmed"


def build_evidence_map(
    chunk_results: list[dict[str, Any]],
    hpo_synonyms_cache: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Group match evidence by HPO ID, attaching text attributions.

    One list per HPO ID, each element a dict with: score, chunk_idx,
    text, status, name, attributions_in_chunk. The per-match ``status`` is
    refined from the chunk-level assertion using span overlap (defect D1).
    """
    evidence_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk_result in chunk_results:
        chunk_idx: Any = chunk_result["chunk_idx"]
        chunk_text: Any = chunk_result["chunk_text"]
        matches: Any = chunk_result["matches"]
        scope_texts: list[str] = chunk_result.get("negated_scope_texts") or []
        for term in matches:
            hpo_id = term["id"]
            synonyms = hpo_synonyms_cache.get(hpo_id, [])
            attributions_in_chunk = get_text_attributions(
                source_chunk_text=chunk_text,
                hpo_term_label=term["name"],
                hpo_term_synonyms=synonyms,
                hpo_term_id=hpo_id,
            )
            resolved_status = _resolve_match_assertion(
                term.get("assertion_status"),
                chunk_text,
                scope_texts,
                attributions_in_chunk,
                [term["name"], *synonyms],
            )
            evidence_map[hpo_id].append(
                {
                    "score": term["score"],
                    "chunk_idx": chunk_idx,
                    "text": chunk_text,
                    "status": resolved_status,
                    "name": term["name"],
                    "attributions_in_chunk": attributions_in_chunk,
                }
            )
    return evidence_map


def aggregate_and_rank(
    evidence_map: dict[str, list[dict[str, Any]]],
    min_confidence_for_aggregated: float,
    hpo_synonyms_cache: dict[str, list[str]],
    hpo_definitions_cache: dict[str, str | None],
    include_details: bool,
) -> list[dict[str, Any]]:
    """Collapse the evidence map into a ranked list of aggregated HPO terms.

    Each output dict mirrors the contract held by the existing API
    response shape: id, name, score (max), count, evidence_count,
    avg_score, confidence, chunks, top_evidence_chunk_idx,
    text_attributions, assertion_status, status, and optionally
    definition + synonyms when include_details is True. Ranks start at 1.

    A term is kept when its best match (``score``) reaches
    ``min_confidence_for_aggregated``; ``avg_score`` and ``confidence`` stay
    the mean over all evidence and can therefore be below the threshold.
    Terms are ranked by avg_score, then score, then count (all descending).
    """
    aggregated_list: list[dict[str, Any]] = []
    for hpo_id, evidence_list in evidence_map.items():
        if not evidence_list:
            continue
        total_score = sum(e["score"] for e in evidence_list)
        avg_score = total_score / len(evidence_list)
        max_score = max(e["score"] for e in evidence_list)
        # The threshold applies to the term's best match, so one strong match
        # is not hidden by weaker matches of the same term in other chunks.
        if max_score < min_confidence_for_aggregated:
            continue
        top_evidence_chunk_idx = next(
            e["chunk_idx"] for e in evidence_list if e["score"] == max_score
        )
        status_counter = Counter([e["status"] for e in evidence_list if e["status"]])
        assertion_status = (
            max(
                status_counter,
                key=lambda s: (status_counter[s], _STATUS_PRIORITY.get(s, -1)),
            )
            if status_counter
            else None
        )

        text_attributions: list[dict[str, Any]] = []
        for e in evidence_list:
            for attribution in e.get("attributions_in_chunk", []):
                enriched = attribution.copy()
                enriched["chunk_idx"] = e["chunk_idx"]
                text_attributions.append(enriched)

        term: dict[str, Any] = {
            "id": hpo_id,
            "name": evidence_list[0]["name"],
            "score": max_score,
            "count": len(evidence_list),
            "evidence_count": len(evidence_list),
            "avg_score": avg_score,
            "confidence": avg_score,
            "chunks": sorted({e["chunk_idx"] for e in evidence_list}),
            "top_evidence_chunk_idx": top_evidence_chunk_idx,
            "text_attributions": text_attributions,
            "assertion_status": assertion_status,
            "status": assertion_status,
        }
        if include_details:
            term["definition"] = hpo_definitions_cache.get(hpo_id)
            term["synonyms"] = hpo_synonyms_cache.get(hpo_id, [])
        aggregated_list.append(term)

    aggregated_list.sort(key=lambda x: (-x["avg_score"], -x["score"], -x["count"]))
    for idx, term in enumerate(aggregated_list):
        term["rank"] = idx + 1
    return aggregated_list
