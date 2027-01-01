"""
Module for text attribution functionality in Phentrieve.

This module provides functions to identify text spans in source chunks that
correspond to HPO terms, supporting attribution of phenotype observations to
specific parts of the text.
"""

import functools
import logging
import re
from typing import Any

from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4096)
def _compile_phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Compile a case-insensitive phrase regex with conditional word boundaries."""
    pre = r"(?<!\w)" if (phrase[0].isalnum() or phrase[0] == "_") else ""
    suf = r"(?!\w)" if (phrase[-1].isalnum() or phrase[-1] == "_") else ""
    escaped_phrase = re.escape(phrase).replace(r"\ ", r"\s+")
    return re.compile(f"{pre}{escaped_phrase}{suf}", re.IGNORECASE)


def get_text_attributions(
    source_chunk_text: str,
    hpo_term_label: str,
    hpo_term_synonyms: list[str] | None = None,
    hpo_term_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Find text spans in a chunk that correspond to an HPO term or its synonyms.

    Args:
        source_chunk_text: The text of a single source chunk to search within.
        hpo_term_label: The primary label of the HPO term.
        hpo_term_synonyms: Optional list of synonyms for the HPO term.
        hpo_term_id: Optional HPO ID for logging/context.

    Returns:
        List of dictionaries, each containing:
        - start_char: Starting character position of the match in the chunk.
        - end_char: Ending character position of the match in the chunk.
        - matched_text_in_chunk: The exact text that matched.
    """
    if not source_chunk_text:
        logger.debug("Empty source chunk text for HPO term %s", _sanitize(hpo_term_id))
        return []

    attribution_spans = []

    # Create a list of phrases to search for
    search_phrases = [hpo_term_label]
    if hpo_term_synonyms:
        search_phrases.extend(hpo_term_synonyms)

    # Remove duplicates and empty phrases
    search_phrases = [phrase for phrase in set(search_phrases) if phrase]

    # Sort by length (descending) to prioritize longer matches
    search_phrases.sort(key=len, reverse=True)

    # Keep track of matched spans to avoid duplicates
    matched_spans: set[tuple[int, int]] = set()
    norm_source = " ".join(source_chunk_text.casefold().split())

    for phrase in search_phrases:
        clean_phrase = " ".join(phrase.split())
        if not clean_phrase or clean_phrase.casefold() not in norm_source:
            continue
        try:
            pattern = _compile_phrase_pattern(clean_phrase)

            # Find all case-insensitive matches
            for match in pattern.finditer(source_chunk_text):
                span = (match.start(), match.end())

                # Check if this span overlaps with any previously matched span
                overlaps = False
                for existing_span in matched_spans:
                    # Check for overlap
                    if max(span[0], existing_span[0]) < min(span[1], existing_span[1]):
                        overlaps = True
                        break

                if not overlaps:
                    matched_spans.add(span)
                    attribution_spans.append(
                        {
                            "start_char": span[0],
                            "end_char": span[1],
                            "matched_text_in_chunk": match.group(0),
                        }
                    )

                    logger.debug(
                        "Found attribution for %s (%s) at positions %s-%s: '%s'",
                        _sanitize(hpo_term_id),
                        _sanitize(phrase),
                        _sanitize(span[0]),
                        _sanitize(span[1]),
                        _sanitize(match.group(0)),
                    )
        except re.error as e:
            logger.warning(
                "Regex error when searching for a phrase (%d chars) in chunk: %s",
                len(phrase),
                type(e).__name__,
            )
            continue

    if attribution_spans:
        logger.debug(
            "Found %s attribution spans for %s",
            _sanitize(len(attribution_spans)),
            _sanitize(hpo_term_id),
        )
    else:
        logger.debug("No attribution spans found for %s", _sanitize(hpo_term_id))

    return attribution_spans
