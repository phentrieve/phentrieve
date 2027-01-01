import logging
import re
from functools import cache, lru_cache
from typing import Any

from phentrieve.assertion_vocab import PROBAND, UNKNOWN
from phentrieve.config import (
    DEFAULT_AGGREGATION_STRATEGY,
    DEFAULT_ASSERTION_PREFERENCE,
    DEFAULT_MULTI_VECTOR,
)
from phentrieve.retrieval.dense_retriever import DenseRetriever
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    CombinedAssertionDetector,
    load_context_cues,
    retrieval_text_for_assertion,
)
from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.resource_loader import load_language_resource
from phentrieve.utils import resolve_language
from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)

# Languages with bundled ConText rules (default_lang_resources/context_rules_*.json)
_ASSERTION_LANGUAGES = ("en", "de", "fr", "es", "nl")


@cache
def _english_negation_words() -> frozenset[str]:
    prefixes = load_language_resource(
        "negation_prefixes.json", "negation_prefixes_file"
    )
    return frozenset(word.lower() for word in prefixes.get("en", []))


def _cues_are_english_words(details: dict[str, Any]) -> bool:
    """True when every matched keyword cue ("non: ambulatory") is an English word."""
    cues = [
        scope.split(":", 1)[0].strip().lower()
        for scope in details.get("keyword_negated_scopes") or []
    ]
    return bool(cues) and all(cue in _english_negation_words() for cue in cues)


@cache
def _english_normality_words() -> frozenset[str]:
    normality = load_language_resource("normality_cues.json", "normality_cues_file")
    return frozenset(
        word.strip().lower() for word in normality.get("en", []) if word.strip()
    )


def _is_ambiguous_foreign_normal(
    status: AssertionStatus, details: dict[str, Any] | None
) -> bool:
    """True when a foreign NORMAL hit rests on short (<=3 alnum) cues ('RAS', 'g.b.')
    or cues already checked by the English pass (e.g. 'normal' in 'Normal pressure hydrocephalus')."""
    if status != AssertionStatus.NORMAL or not details:
        return False
    scopes = details.get("keyword_normal_scopes") or []
    english_normal = _english_normality_words()
    if scopes:
        cues = [scope.split(":", 1)[0].strip() for scope in scopes]
        return all(
            sum(ch.isalnum() for ch in cue) <= 3 or cue.lower() in english_normal
            for cue in cues
        )
    dep_cues = details.get("dependency_normal_concepts") or []
    if dep_cues:
        return all(
            any(tok.lower() in english_normal for tok in str(c).split())
            for c in dep_cues
        )
    return False


# Extra stem/prefix patterns for dependency-only negations not listed verbatim
# in context_rules_{lang}.json (e.g. German inflected kein*/vernein* forms).
_EXTRA_LANGUAGE_CUE_PATTERNS: dict[str, tuple[str, ...]] = {
    "de": (
        r"\bkein\w*",
        r"\bvernein\w*",
        r"\bnegier\w*",
        r"\bausgeschloss\w*",
    ),
}


@lru_cache(maxsize=16)
def _language_cue_pattern(lang: str) -> re.Pattern[str]:
    """Compiled pattern matching any negation or normality cue for ``lang``."""
    normality = load_language_resource("normality_cues.json", "normality_cues_file")
    cues = [
        cue.strip()
        for cue in (
            *load_context_cues(lang, "NEGATED_EXISTENCE"),
            *(normality.get(lang) or ()),
        )
        if cue and cue.strip()
    ]
    parts = [
        (r"(?<![\w-])" if cue[0].isalnum() else "")
        + re.escape(cue)
        + (r"(?![\w-])" if cue[-1].isalnum() else "")
        for cue in sorted(set(cues), key=len, reverse=True)
    ]
    parts.extend(_EXTRA_LANGUAGE_CUE_PATTERNS.get(lang, ()))
    if not parts:
        return re.compile(r"(?!)")
    return re.compile("|".join(parts), re.IGNORECASE)


def _convert_single_vector_results(
    query_results: dict[str, Any],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    """
    Convert single-vector ChromaDB results to candidate list format.

    Args:
        query_results: Raw ChromaDB query results
        similarity_threshold: Minimum similarity score to include

    Returns:
        List of candidate dicts with hpo_id, label, similarity, comparison_text
    """
    candidates: list[dict[str, Any]] = []

    if not query_results or not query_results.get("ids") or not query_results["ids"][0]:
        return candidates

    for i in range(len(query_results["ids"][0])):
        # Skip items below similarity threshold
        similarity = (
            query_results["similarities"][0][i]
            if "similarities" in query_results
            else None
        )
        if similarity is not None and similarity < similarity_threshold:
            continue

        metadata = (
            query_results["metadatas"][0][i] if query_results.get("metadatas") else {}
        )
        label_text = metadata.get("label", query_results["documents"][0][i])

        candidates.append(
            {
                "hpo_id": metadata.get("hpo_id", query_results["ids"][0][i]),
                "label": label_text,
                "similarity": similarity,
                "comparison_text": label_text,
            }
        )

    return candidates


def _convert_multi_vector_results(
    multi_vector_results: list[dict[str, Any]],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    """
    Convert multi-vector aggregated results to candidate list format.

    Args:
        multi_vector_results: Aggregated results from query_multi_vector()
        similarity_threshold: Minimum similarity score to include

    Returns:
        List of candidate dicts with hpo_id, label, similarity, comparison_text,
        and component_scores
    """
    candidates: list[dict[str, Any]] = []

    for result in multi_vector_results:
        similarity = result.get("similarity", 0.0)
        if similarity < similarity_threshold:
            continue

        candidates.append(
            {
                "hpo_id": result["hpo_id"],
                "label": result["label"],
                "similarity": similarity,
                "comparison_text": result["label"],
                "component_scores": result.get("component_scores"),
            }
        )

    return candidates


@lru_cache(maxsize=32)
def _get_cached_assertion_detector(
    detector_cls: type[CombinedAssertionDetector],
    language: str,
    preference: str,
) -> CombinedAssertionDetector:
    return detector_cls(language=language, preference=preference)


def detect_query_assertion_multilingual(
    text: str,
    language: str | None = None,
    preference: str = DEFAULT_ASSERTION_PREFERENCE,
) -> tuple[AssertionStatus, dict[str, Any] | None]:
    """Detect query assertion in ``language`` or across bundled rule languages.

    When ``language`` is None, empty, or ``"auto"``, short queries defeat
    statistical language detection, so every language in ``_ASSERTION_LANGUAGES``
    is tried and the first non-affirmed hit wins (ignoring foreign matches whose
    cues are English words already ruled on by the English pass).
    """
    normalized = language.strip().lower() if isinstance(language, str) else ""
    explicit_language = None if (not normalized or normalized == "auto") else normalized
    assertion_languages = (
        (explicit_language,) if explicit_language else _ASSERTION_LANGUAGES
    )
    detected_status = AssertionStatus.AFFIRMED
    detected_details: dict[str, Any] | None = None
    for assertion_language in assertion_languages:
        if (
            not explicit_language
            and assertion_language != "en"
            and _language_cue_pattern(assertion_language).search(
                # Folds typographic apostrophes: "pas d\u2019ataxie"
                same_length_lower(text)
            )
            is None
        ):
            continue
        logger.info(
            "Using language '%s' for assertion detection",
            _sanitize(assertion_language),
        )
        assertion_detector = _get_cached_assertion_detector(
            CombinedAssertionDetector,
            assertion_language,
            preference,
        )
        status, status_details = assertion_detector.detect(text)
        if status == AssertionStatus.AFFIRMED:
            continue
        # English already ruled on its own words: French "non" must not
        # re-read "non ambulatory" as negated, and short foreign normality
        # abbreviations ("RAS", "g.b.") must not override English gene/term queries.
        if (
            not explicit_language
            and assertion_language != "en"
            and (
                _cues_are_english_words(status_details)
                or _is_ambiguous_foreign_normal(status, status_details)
            )
        ):
            continue
        detected_status, detected_details = status, status_details
        break
    return detected_status, detected_details


# Splits a query into clauses without a model, so that each has one owner.
_CLAUSE_CHUNKING = (
    {"type": "sentence"},
    {"type": "fine_grained_punctuation"},
    {"type": "conjunction"},
)


# No words of the other bundled languages; tells "her son has" from "son ataxie".
_ENGLISH_FUNCTION_WORD = re.compile(
    r"(?<!\w)(?:her|his|their|whose|the|of|with|has|have|had|is|was)(?!\w)"
)


@lru_cache(maxsize=8)
def _query_clause_pipeline(language: str) -> Any:
    # Imported here: only queries that name a relative need the pipeline.
    from phentrieve.text_processing.pipeline import TextProcessingPipeline

    return TextProcessingPipeline(
        language=language,
        chunking_pipeline_config=list(_CLAUSE_CHUNKING),
        assertion_config={},
    )


@lru_cache(maxsize=16)
def _family_cue_pattern(language: str) -> re.Pattern[str]:
    cues = sorted(load_context_cues(language, "FAMILY"), key=len, reverse=True)
    return re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, cues)) or '(?!)'})(?!\w)")


def detect_query_experiencer(text: str, language: str | None = None) -> str:
    """Whose finding a query describes: proband, family_history or unknown.

    "Her brother has no seizures" says nothing about the patient. This applies the
    family check of the text-processing pipeline to each clause of the query;
    ``unknown`` means that some clauses are about a relative and others are not, so
    the owner of the retrieved term cannot be told. Without a ``language`` (or with
    "auto") the detected language is checked first and then the other bundled ones,
    because language detection is unreliable on short queries.
    """
    lowered = same_length_lower(text)
    detected = resolve_language(language, text)
    is_auto = not language or language.strip().lower() in ("", "auto")
    others = [lang for lang in _ASSERTION_LANGUAGES if lang != detected]
    for candidate in (detected, *others) if is_auto else (detected,):
        cues = {m.group() for m in _family_cue_pattern(candidate).finditer(lowered)}
        # "son" is also the French "his/her"
        if is_auto and not _ENGLISH_FUNCTION_WORD.search(lowered):
            if candidate == detected and cues == {"son"}:
                return UNKNOWN  # Short text, so "detected" is only the default.
            if candidate != detected:
                cues.discard("son")
        if not cues:
            continue
        owners = {
            (clause.get("assertion_details") or {}).get("experiencer") or PROBAND
            for clause in _query_clause_pipeline(candidate).process(text)
        }
        return str(owners.pop()) if len(owners) == 1 else UNKNOWN
    return PROBAND


def execute_hpo_retrieval_for_api(
    text: str,
    language: str | None,
    retriever: DenseRetriever,
    num_results: int,
    similarity_threshold: float,
    include_details: bool = False,
    detect_query_assertion: bool = True,
    query_assertion_language: str | None = None,
    query_assertion_preference: str = DEFAULT_ASSERTION_PREFERENCE,
    debug: bool = False,
    # Multi-vector parameters (Issue #136)
    multi_vector: bool = DEFAULT_MULTI_VECTOR,
    aggregation_strategy: str = DEFAULT_AGGREGATION_STRATEGY,
    component_weights: dict[str, float] | None = None,
    custom_formula: str | None = None,
) -> dict[str, Any]:
    """
    Execute HPO term retrieval for API requests.

    This function adapts the core logic from process_query and orchestrate_query
    for API usage, removing CLI outputs and returning structured data.

    This is a blocking call (assertion detection, embedding, Chroma query,
    SQLite enrichment). Async callers must run it via ``run_in_threadpool``.

    Args:
        text: The clinical text to process and query for HPO terms
        language: ISO 639-1 language code (e.g., 'en', 'de'); None = auto
        retriever: Initialized DenseRetriever instance
        num_results: Number of HPO terms to return
        similarity_threshold: Minimum similarity score for results
        include_details: Include HPO term definitions and synonyms in results
        detect_query_assertion: Enable assertion detection on query text
        query_assertion_language: Language for assertion detection
        query_assertion_preference: Assertion detection strategy
        debug: Enable debug logging
        multi_vector: Use multi-vector index with aggregation (deduplicates results)
        aggregation_strategy: Strategy for combining component scores
        component_weights: Weights for 'all_weighted' strategy
        custom_formula: Formula for 'custom' strategy

    Returns:
        Dictionary with query results matching QueryResponse structure
    """
    if debug:
        logger.debug("Processing API query text_chars=%s", _sanitize(len(text)))
    # Validate input
    if not text or not text.strip():
        return {
            "query_text_processed": text,
            "header": "Error: Empty query text",
            "results": [],
            "original_query_assertion_status": None,
            "original_query_experiencer": None,
        }

    # Detect assertion status if enabled
    original_query_assertion_status = None
    original_query_experiencer: str | None = None
    details: dict[str, Any] | None = None
    if detect_query_assertion:
        # Use the explicitly provided assertion language or fallback to the query
        # language. With neither (auto), short queries defeat language detection,
        # so try every language with cue rules and keep the first non-affirmed hit.
        explicit_language = query_assertion_language or language
        try:
            original_query_assertion_status, details = (
                detect_query_assertion_multilingual(
                    text=text,
                    language=explicit_language,
                    preference=query_assertion_preference,
                )
            )
            logger.info(
                "Query assertion status detected: %s",
                _sanitize(original_query_assertion_status),
            )
            if details:
                logger.debug("Assertion detection details: %s", _sanitize(details))
        except Exception as e:
            logger.warning("Error in assertion detection: %s", _sanitize(e))
            original_query_assertion_status = None
        try:
            original_query_experiencer = detect_query_experiencer(
                text, explicit_language
            )
        except Exception as e:
            # Never reads as "the patient's" when it could not be determined
            logger.warning("Error in experiencer detection: %s", type(e).__name__)
            original_query_experiencer = UNKNOWN
    # Process as a single text segment for now (not sentence mode)
    # Could extract sentence mode logic from process_query if needed later
    segment_to_process = retrieval_text_for_assertion(
        text, original_query_assertion_status, details
    )

    # Determine query method based on multi_vector flag and index type
    # Multi-vector mode uses aggregation to deduplicate results by HPO ID
    n_results_for_query = num_results

    if multi_vector:
        # Detect index type to ensure we're using a multi-vector index
        index_type = retriever.detect_index_type()
        if index_type != "multi_vector":
            message = (
                "Multi-vector mode requested but index type is '%s'. "
                "Check PHENTRIEVE_INDEX_DIR/PHENTRIEVE_DATA_ROOT_DIR and build the "
                "multi-vector index for the configured retrieval model."
            )
            logger.error(message, _sanitize(index_type))
            raise RuntimeError(message % _sanitize(index_type))

    if multi_vector:
        # Use multi-vector query with aggregation (deduplicates by HPO ID)
        logger.debug(
            "Using multi-vector query with aggregation strategy: %s",
            _sanitize(aggregation_strategy),
        )
        multi_vector_results = retriever.query_multi_vector(
            text=segment_to_process,
            n_results=n_results_for_query,
            aggregation_strategy=aggregation_strategy,
            component_weights=component_weights,
            custom_formula=custom_formula,
        )

        # Check for empty results
        if not multi_vector_results:
            logger.info(
                "No HPO terms found for query with threshold %s",
                _sanitize(similarity_threshold),
            )
            return {
                "query_text_processed": segment_to_process,
                "header": f"No HPO terms found with similarity threshold {similarity_threshold}.",
                "results": [],
                "original_query_assertion_status": (
                    original_query_assertion_status.value
                    if original_query_assertion_status
                    else None
                ),
                "original_query_experiencer": original_query_experiencer,
            }

        # Convert multi-vector results to candidate list format
        hpo_embeddings_results = _convert_multi_vector_results(
            multi_vector_results, similarity_threshold
        )
    else:
        # Use single-vector query (original behavior)
        query_results = retriever.query(
            text=segment_to_process,
            n_results=n_results_for_query,
            include_similarities=True,
        )

        # Check for empty results
        if (
            not query_results
            or not query_results.get("ids")
            or not query_results["ids"][0]
        ):
            logger.info(
                "No HPO terms found for query with threshold %s",
                _sanitize(similarity_threshold),
            )
            return {
                "query_text_processed": segment_to_process,
                "header": f"No HPO terms found with similarity threshold {similarity_threshold}.",
                "results": [],
                "original_query_assertion_status": (
                    original_query_assertion_status.value
                    if original_query_assertion_status
                    else None
                ),
                "original_query_experiencer": original_query_experiencer,
            }

        # Convert single-vector results to candidate list format
        hpo_embeddings_results = _convert_single_vector_results(
            query_results, similarity_threshold
        )
    # Limit to requested number of results
    if len(hpo_embeddings_results) > num_results:
        hpo_embeddings_results = hpo_embeddings_results[:num_results]

    # Format results as HPOResultItem compatible structure
    formatted_results = []
    for item in hpo_embeddings_results:
        result_item = {
            "hpo_id": item["hpo_id"],
            "label": item["label"],
            "similarity": item["similarity"],
        }

        formatted_results.append(result_item)

    # Enrich with HPO term details if requested (definitions and synonyms)
    if include_details:
        from phentrieve.retrieval.details_enrichment import enrich_results_with_details

        formatted_results = enrich_results_with_details(formatted_results)

    # Create result dictionary without using language as key to avoid the unhashable slice error
    result_dict = {
        "query_text_processed": segment_to_process,
        "results": formatted_results,
        "original_query_assertion_status": (
            original_query_assertion_status.value
            if original_query_assertion_status
            else None
        ),
        "original_query_experiencer": original_query_experiencer,
    }

    return result_dict
