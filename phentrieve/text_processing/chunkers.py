"""
Text chunking utilities for Phentrieve.

This module provides classes for breaking down text into processable chunks
using various strategies, from simple paragraph splitting to semantic grouping.
The primary semantic chunking is handled by SlidingWindowSemanticSplitter in a separate module.
"""

import logging
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

# Lazy imports for heavy dependencies
# This avoids loading torch/transformers at module import time
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

# Local imports
from phentrieve.text_processing.cleaners import (
    clean_internal_newlines_and_extra_spaces,
    normalize_line_endings,
    same_length_lower,
)
from phentrieve.text_processing.resource_loader import load_language_resource
from phentrieve.utils import load_user_config, normalize_language_code
from phentrieve.utils import sanitize_log_value as _sanitize

# Punctuation to be stripped from the ends of segments
TRAILING_PUNCTUATION_CHARS = ",.;:?!\"')}]"
# Punctuation to be stripped from the beginnings of segments
LEADING_PUNCTUATION_CHARS = "\"'([{"

logger = logging.getLogger(__name__)


def _get_model_embedding_dimension(model: object) -> int | None:
    """Return model embedding dimension using the preferred available accessor."""
    get_dimension = getattr(model, "get_embedding_dimension", None)
    if callable(get_dimension):
        dimension = cast(object, get_dimension())
        return dimension if isinstance(dimension, int) else None

    get_sentence_dimension = getattr(model, "get_sentence_embedding_dimension", None)
    if callable(get_sentence_dimension):
        dimension = cast(object, get_sentence_dimension())
        return dimension if isinstance(dimension, int) else None

    return None


class TextChunker(ABC):
    """
    Abstract base class for text chunking strategies.

    All chunkers must implement a chunk method that takes a list of text
    segments and returns a list of potentially modified or split text segments.
    """

    def __init__(self, language: str = "en", **kwargs):
        """
        Initialize the chunker.

        Args:
            language: ISO language code ('en', 'de', etc.)
            **kwargs: Additional configuration parameters for specific chunker
                implementations
        """
        self.language = normalize_language_code(language)

    @abstractmethod
    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Processes a list of input text segments and returns a new list of
        potentially modified, split, or filtered text segments.
        Each input segment can be split into multiple output segments by a chunker.

        Args:
            text_segments: List of input text segments to process

        Returns:
            List of text chunks
        """
        pass


class FinalChunkCleaner(TextChunker):
    """
    Chunker that post-processes text segments to remove common leading/trailing
    non-semantic elements like conjunctions, articles, and punctuation.

    This is typically used as the final step in a chunking pipeline to clean up
    the output of other chunkers.
    """

    def __init__(
        self,
        language: str = "en",
        min_cleaned_chunk_length_chars: int = 1,  # Minimum chars after cleaning
        filter_short_low_value_chunks_max_words: int = 2,  # Max words for low value check
        max_cleanup_passes: int = 3,  # Prevent infinite loops
        custom_leading_words_to_remove: list[str] | None = None,
        custom_trailing_words_to_remove: list[str] | None = None,
        custom_trailing_punctuation: str | None = None,
        custom_leading_punctuation: str | None = None,
        custom_low_value_words: list[str] | None = None,  # Custom low-value words
        **kwargs,
    ):
        """
        Initialize the FinalChunkCleaner.

        Args:
            language: ISO language code for language-specific cleanup rules
            min_cleaned_chunk_length_chars: Minimum character length a chunk must have after cleaning
            filter_short_low_value_chunks_max_words: Maximum word count for chunks to check for low semantic value
            max_cleanup_passes: Maximum number of cleanup passes to perform
            custom_leading_words_to_remove: Custom list of leading words to remove
            custom_trailing_words_to_remove: Custom list of trailing words to remove
            custom_trailing_punctuation: Custom string of trailing punctuation to remove
            custom_leading_punctuation: Custom string of leading punctuation to remove
            custom_low_value_words: Custom list of words considered to have low semantic value
            **kwargs: Additional arguments passed to the parent class
        """
        super().__init__(language=language, **kwargs)
        self.min_cleaned_chunk_length_chars = max(
            1, min_cleaned_chunk_length_chars
        )  # Minimum 1 character
        self.filter_short_low_value_chunks_max_words = max(
            1, filter_short_low_value_chunks_max_words
        )  # At least 1 word
        self.max_cleanup_passes = max(1, max_cleanup_passes)  # Ensure at least one pass

        # Simple tokenizer for word counting and stop word checks
        self.tokenizer = lambda text: [token for token in text.split() if token.strip()]

        # Load user configuration
        user_config_main = load_user_config()
        language_resources_section = user_config_main.get("language_resources", {})

        # Load language-specific or custom lists
        # Ensure custom lists are all lowercase and have correct spacing if provided
        if custom_leading_words_to_remove is not None:
            self.leading_words_to_strip = [
                w.lower() for w in custom_leading_words_to_remove
            ]
        else:
            # Load from resource files with the new mechanism
            leading_cleanup_resources = load_language_resource(
                default_resource_filename="leading_cleanup_words.json",
                config_key_for_custom_file="leading_cleanup_words_file",
                language_resources_config_section=language_resources_section,
            )
            self.leading_words_to_strip = list(
                leading_cleanup_resources.get(
                    self.language.lower(), leading_cleanup_resources.get("en", [])
                )
            )

        if custom_trailing_words_to_remove is not None:
            self.trailing_words_to_strip = [
                w.lower() for w in custom_trailing_words_to_remove
            ]
        else:
            # Load from resource files with the new mechanism
            trailing_cleanup_resources = load_language_resource(
                default_resource_filename="trailing_cleanup_words.json",
                config_key_for_custom_file="trailing_cleanup_words_file",
                language_resources_config_section=language_resources_section,
            )
            self.trailing_words_to_strip = list(
                trailing_cleanup_resources.get(
                    self.language.lower(), trailing_cleanup_resources.get("en", [])
                )
            )

        self.trailing_punctuation_to_strip = (
            custom_trailing_punctuation
            if custom_trailing_punctuation is not None
            else TRAILING_PUNCTUATION_CHARS
        )
        self.leading_punctuation_to_strip = (
            custom_leading_punctuation
            if custom_leading_punctuation is not None
            else LEADING_PUNCTUATION_CHARS
        )

        # Sort by length descending to attempt removal of longer phrases first (e.g., "negative for " before "for ")
        self.leading_words_to_strip.sort(key=len, reverse=True)
        self.trailing_words_to_strip.sort(key=len, reverse=True)
        # Precompute lowercased, space-adjusted tuples for fast tuple startswith/endswith
        # checks in _clean_single_segment (append trailing space only for alphanumeric
        # endings so French elisions like "l'" / "d'" match directly).
        self._leading_prefixes: tuple[str, ...] = tuple(
            (w + " " if w[-1].isalnum() else w).lower()
            for w in self.leading_words_to_strip
            if w
        )
        self._trailing_suffixes: tuple[str, ...] = tuple(
            (w if w.startswith(" ") else " " + w).lower()
            for w in self.trailing_words_to_strip
            if w
        )

        # Load low_value_words for filtering short chunks
        if custom_low_value_words is not None:
            self.low_value_words = {s.lower() for s in custom_low_value_words}
        else:
            # Load from resource files with the new mechanism
            low_value_resources = load_language_resource(
                default_resource_filename="low_semantic_value_words.json",
                config_key_for_custom_file="low_semantic_value_words_file",
                language_resources_config_section=language_resources_section,
            )
            self.low_value_words = set(
                low_value_resources.get(
                    self.language.lower(), low_value_resources.get("en", [])
                )
            )

        logger.info(
            "Initialized FinalChunkCleaner for language '%s' with "
            "min_chars=%s, filter_short_low_value_max_words=%s, max_passes=%s.",
            _sanitize(self.language),
            self.min_cleaned_chunk_length_chars,
            self.filter_short_low_value_chunks_max_words,
            self.max_cleanup_passes,
        )
        logger.debug(
            "Leading words for cleanup: %s", _sanitize(str(self.leading_words_to_strip))
        )
        logger.debug(
            "Trailing words for cleanup: %s",
            _sanitize(str(self.trailing_words_to_strip)),
        )
        logger.debug(
            "Leading punctuation for cleanup: '%s'",
            _sanitize(self.leading_punctuation_to_strip),
        )
        logger.debug(
            "Trailing punctuation for cleanup: '%s'",
            _sanitize(self.trailing_punctuation_to_strip),
        )
        logger.debug(
            "Low-value words for lang '%s': %s...",
            _sanitize(self.language),
            _sanitize(str(sorted(self.low_value_words)[:20])),
        )

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Process a list of text segments to clean up leading/trailing non-semantic elements.
        Also filters out short segments consisting entirely of low semantic value words.

        Args:
            text_segments: List of input text segments to clean

        Returns:
            List of cleaned text segments, with any segments that are too short after cleaning
            or consist entirely of low semantic value words removed
        """
        cleaned_segments_accumulator: list[str] = []
        for segment_str_input in text_segments:
            if not segment_str_input or not segment_str_input.strip():
                logger.debug(
                    "FinalChunkCleaner: Skipping empty or whitespace-only input segment."
                )
                continue

            # 1. Clean edges (leading/trailing punctuation and words)
            edge_cleaned_segment = self._clean_single_segment(segment_str_input)

            # 2. Basic filter: if empty or below min char length after edge cleaning, discard
            if (
                not edge_cleaned_segment
                or len(edge_cleaned_segment) < self.min_cleaned_chunk_length_chars
            ):
                logger.debug(
                    "Input: '%s...' -> Edge-Cleaned: '%s' "
                    "(Discarded - empty or below char threshold %s)",
                    _sanitize(segment_str_input[:50]),
                    _sanitize(edge_cleaned_segment),
                    self.min_cleaned_chunk_length_chars,
                )
                continue

            # 3. Tokenize for word count and low-value word check
            # Always use the edge_cleaned_segment for tokenization
            words_in_edge_cleaned_segment = [
                word for word in self.tokenizer(edge_cleaned_segment.lower()) if word
            ]
            num_words = len(words_in_edge_cleaned_segment)

            keep_segment = True
            discard_reason = ""

            # 4. Apply the short, low-value-word-only chunk filter
            if (
                num_words > 0
                and num_words <= self.filter_short_low_value_chunks_max_words
            ):
                if self.low_value_words and all(
                    word in self.low_value_words
                    for word in words_in_edge_cleaned_segment
                ):
                    keep_segment = False
                    discard_reason = (
                        f"short ({num_words} words) and all words are low-value: "
                        f"'{_sanitize(', '.join(words_in_edge_cleaned_segment))}'"
                    )

            if keep_segment:
                # IMPORTANT: Append the segment with original casing, not the lowercased one
                cleaned_segments_accumulator.append(edge_cleaned_segment)
                logger.debug(
                    "Input: '%s...' -> Final: '%s' (Kept - words: %s)",
                    _sanitize(segment_str_input[:50]),
                    _sanitize(edge_cleaned_segment),
                    num_words,
                )
            else:
                logger.debug(
                    "Input: '%s...' -> Edge-Cleaned: '%s' (Discarded - %s)",
                    _sanitize(segment_str_input[:50]),
                    _sanitize(edge_cleaned_segment),
                    _sanitize(discard_reason),
                )

        logger.info(
            "FinalChunkCleaner processed %s input segments into %s final segments.",
            len(text_segments),
            len(cleaned_segments_accumulator),
        )
        return cleaned_segments_accumulator

    def _clean_single_segment(self, segment: str) -> str:
        """
        Clean a single text segment by removing leading/trailing non-semantic elements.

        Args:
            segment: Input text segment to clean

        Returns:
            Cleaned text segment
        """
        temp_segment = segment.strip()
        if not temp_segment:
            return ""

        for _pass_num in range(self.max_cleanup_passes):
            original_segment_for_pass = temp_segment

            # 1. Strip leading and trailing punctuation
            # Trailing punctuation
            while (
                temp_segment and temp_segment[-1] in self.trailing_punctuation_to_strip
            ):
                temp_segment = temp_segment[:-1].rstrip()
            # Leading punctuation
            while temp_segment and temp_segment[0] in self.leading_punctuation_to_strip:
                temp_segment = temp_segment[1:].lstrip()

            # 2. Strip leading words (case-insensitive match, actual strip preserves case of rest)
            # Iterate because stripping one might reveal another
            if self._leading_prefixes:
                while temp_segment:
                    lowered = same_length_lower(temp_segment)
                    if not lowered.startswith(self._leading_prefixes):
                        break
                    for prefix in self._leading_prefixes:
                        if lowered.startswith(prefix):
                            temp_segment = temp_segment[len(prefix) :].lstrip()
                            break

            # 3. Strip trailing words (case-insensitive match)
            if self._trailing_suffixes:
                while temp_segment:
                    lowered = same_length_lower(temp_segment)
                    if not lowered.endswith(self._trailing_suffixes):
                        break
                    for suffix in self._trailing_suffixes:
                        if lowered.endswith(suffix):
                            temp_segment = temp_segment[: -len(suffix)].rstrip()
                            break

            if (
                temp_segment == original_segment_for_pass
            ):  # No changes in this entire pass (punct + words)
                break  # Optimization: if nothing changed, further passes won't help

        return temp_segment.strip()  # Final strip after all passes


class NoOpChunker(TextChunker):
    """
    Simple chunker that returns the text segments unchanged.

    This is useful as a baseline or when no chunking is desired.
    """

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Return the text segments after cleaning, without further splitting.

        Args:
            text_segments: List of input text segments

        Returns:
            List of cleaned text segments
        """
        all_output_segments = []
        for segment_str in text_segments:
            if not segment_str or not segment_str.strip():
                logger.debug("NoOpChunker: Skipping empty or whitespace-only segment.")
                continue

            cleaned_text = clean_internal_newlines_and_extra_spaces(segment_str.strip())
            if cleaned_text:
                all_output_segments.append(cleaned_text)

        return all_output_segments


class ParagraphChunker(TextChunker):
    """
    Chunker that splits text into paragraphs based on blank lines.
    """

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Split text segments into paragraphs by looking for blank lines.

        Args:
            text_segments: List of input text segments to split into paragraphs

        Returns:
            List of paragraph chunks
        """
        all_paragraph_chunks = []
        for segment_str in text_segments:
            if not segment_str or not segment_str.strip():
                logger.debug(
                    "ParagraphChunker: Skipping empty or whitespace-only segment."
                )
                continue

            # Apply original paragraph splitting logic to 'segment_str'
            normalized_text = normalize_line_endings(segment_str)
            paragraphs_from_segment = re.split(r"\n\s*\n+", normalized_text)
            # Filter out empty strings that can result from re.split
            all_paragraph_chunks.extend(
                [p.strip() for p in paragraphs_from_segment if p.strip()]
            )

        logger.debug(
            "ParagraphChunker produced %s segments from %s input segments.",
            len(all_paragraph_chunks),
            len(text_segments),
        )
        return all_paragraph_chunks


# pysbd rescans the whole text for each abbreviation, so its cost grows with the
# square of the length. Longer segments are cut at a sentence end first.
_MAX_SENTENCE_SPLITTER_CHARS = 5000
# A sentence end no splitter disputes: a line break, or a word of four or more
# lowercase letters (no abbreviation), a period and a capitalised word.
_CERTAIN_SENTENCE_END = re.compile(
    r"\n|(?<=[^\W\d_A-Z]{4}\.)\s+(?=[^\W\d_a-z][^\W\d_A-Z])"
)


def _split_long_segment(text: str) -> list[str]:
    """Cut a long segment into parts of about 5 kB at certain sentence ends."""
    parts = []
    start = 0
    while len(text) - start > _MAX_SENTENCE_SPLITTER_CHARS:
        cut = _CERTAIN_SENTENCE_END.search(text, start + _MAX_SENTENCE_SPLITTER_CHARS)
        if cut is None:
            break
        parts.append(text[start : cut.end()])
        start = cut.end()
    parts.append(text[start:])
    return parts


@lru_cache(maxsize=128)
def _has_sentence_rules(language: str) -> bool:
    """Whether pysbd covers a language; cached, so it warns once per language."""
    from pysbd.languages import LANGUAGE_CODES

    if language in LANGUAGE_CODES:
        return True
    logger.warning(
        "No pysbd sentence rules for lang '%s'. Using fallback sentence splitting.",
        _sanitize(language),
    )
    return False


class SentenceChunker(TextChunker):
    """
    Chunker that splits text into individual sentences using pysbd.
    """

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Split text segments into sentences using pysbd with fallback method.

        Args:
            text_segments: List of text segments to split into sentences

        Returns:
            List of sentence chunks
        """
        all_sentences = []
        for segment_str in text_segments:
            if not segment_str or not segment_str.strip():
                logger.debug("SentenceChunker: Skipping empty segment.")
                continue

            for part in _split_long_segment(segment_str):
                all_sentences.extend(self._segment_into_sentences(part, self.language))

        logger.debug(
            "SentenceChunker produced %s sentences from %s input segments.",
            len(all_sentences),
            len(text_segments),
        )
        return all_sentences

    def _segment_into_sentences(self, text: str, lang: str = "en") -> list[str]:
        """
        Split text into sentences using pysbd with fallback to regex for errors.

        Args:
            text: Text to segment
            lang: Language code for pysbd

        Returns:
            List of sentence strings
        """
        if not text.strip():
            return []

        norm_lang = normalize_language_code(lang)
        if _has_sentence_rules(norm_lang):
            try:
                # Lazy import pysbd (loads 25+ language modules, adds 30ms to import time)
                import pysbd

                segmenter = pysbd.Segmenter(language=norm_lang, clean=False)
                sentences = segmenter.segment(text)
                return [s.strip() for s in sentences if s.strip()]
            except Exception as e:
                # Neither the text nor the message, which can quote it.
                logger.warning(
                    "pysbd error for lang '%s' on a text of %d chars: %s. "
                    "Using fallback sentence splitting.",
                    _sanitize(norm_lang),
                    len(text),
                    type(e).__name__,
                )
        # Fallback method for sentence splitting
        processed_lines = []
        for line in text.split("\n"):
            stripped_line = line.strip()
            if stripped_line:
                if not stripped_line.endswith((".", "?", "!")):
                    processed_lines.append(stripped_line + ".")
                else:
                    processed_lines.append(stripped_line)

        text_for_fallback_splitting = " ".join(processed_lines)
        sentences_raw = re.findall(r"[^.?!]+(?:[.?!]|$)", text_for_fallback_splitting)
        return [s.strip() for s in sentences_raw if s.strip()]


class FineGrainedPunctuationChunker(TextChunker):
    """
    Chunker that splits text at various punctuation marks while preserving
    special cases like decimal points.
    """

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Split text segments at punctuation marks like periods, commas, semicolons, etc.

        Args:
            text_segments: List of text segments to split

        Returns:
            List of fine-grained chunks
        """
        all_fine_grained_chunks = []
        for segment_str in text_segments:
            if not segment_str or not segment_str.strip():
                logger.debug("FineGrainedPunctuationChunker: Skipping empty segment.")
                continue

            # Temporarily replace abbreviations and decimal numbers with placeholders
            placeholders: dict[str, str] = {}

            def _protect(
                match: re.Match[str], store: dict[str, str] = placeholders
            ) -> str:
                # Keep the matched text, not the pattern, for restoration (#486).
                placeholder = f"__ABBR{len(store)}__"
                store[placeholder] = match.group(0)
                return placeholder

            segment_str = _FINE_GRAINED_ABBR_PATTERN.sub(_protect, segment_str)
            segment_str = _FINE_GRAINED_DECIMAL_PATTERN.sub(_protect, segment_str)

            # Now split on punctuation followed by whitespace
            segments = _FINE_GRAINED_PUNCT_SPLIT_PATTERN.split(segment_str)

            # Restore abbreviations and decimal numbers
            segments = [
                _FINE_GRAINED_PLACEHOLDER_PATTERN.sub(
                    lambda m, store=placeholders: store.get(m.group(0), m.group(0)),
                    segment,
                )
                for segment in segments
            ]

            # Remove empty strings and whitespace
            fine_grained_chunks = [s.strip() for s in segments if s.strip()]
            all_fine_grained_chunks.extend(fine_grained_chunks)

        logger.debug(
            f"FineGrainedPunctuationChunker produced {len(all_fine_grained_chunks)} chunks "
            f"from {len(text_segments)} input segments."
        )
        return all_fine_grained_chunks


class ConjunctionChunker(TextChunker):
    """
    Chunker that splits text segments at specified coordinating conjunctions.
    The split occurs before the conjunction, and the conjunction becomes
    part of the following chunk.
    """

    def __init__(self, language: str = "en", **kwargs):
        super().__init__(language=language, **kwargs)

        # Load user configuration
        user_config_main = load_user_config()
        language_resources_section = user_config_main.get("language_resources", {})

        # Load coordinating conjunctions from resource files
        coordinating_conjunctions = load_language_resource(
            default_resource_filename="coordinating_conjunctions.json",
            config_key_for_custom_file="coordinating_conjunctions_file",
            language_resources_config_section=language_resources_section,
        )

        # Get conjunctions for the current language, defaulting to English
        self.conjunctions = coordinating_conjunctions.get(
            self.language.lower(), coordinating_conjunctions.get("en", [])
        )
        # Multi-word progression/transition markers introduce a second concept
        # ("hypotonia progressing to hypertonia"). Splitting before them lets each
        # distinct phenotype surface as its own best-match chunk without raising
        # num_results_per_chunk (assessment defect D2). The split mechanism is the
        # same as for conjunctions (split before the marker; marker joins the
        # following chunk).
        transition_markers = TRANSITION_MARKERS.get(
            self.language.lower(), TRANSITION_MARKERS.get("en", [])
        )
        self.split_terms = list(self.conjunctions) + list(transition_markers)
        # Create a regex pattern for splitting.
        # We want to split *before* the conjunction.
        # The pattern should match space(s) + conjunction + space(s)
        # We'll use a lookahead to include the conjunction in the next split.
        self.split_pattern: re.Pattern[str] | None
        if self.split_terms:
            # Escape terms in case they contain regex special characters (unlikely).
            # Longer terms first so "progressing to" wins over a bare conjunction.
            escaped_conjunctions = [
                re.escape(c) for c in sorted(self.split_terms, key=len, reverse=True)
            ]
            # Pattern to split *before* " conjunction " (case-insensitive)
            # Using word boundaries (\b) is important
            self.split_pattern = re.compile(
                # The lookbehind keeps long whitespace runs linear.
                r"(?<!\s)\s+(?=(\b(?:" + "|".join(escaped_conjunctions) + r")\b\s+))",
                re.IGNORECASE,
            )
            logger.info(
                "ConjunctionChunker for lang '%s' initialized with conjunctions: %s",
                _sanitize(self.language),
                _sanitize(str(self.conjunctions)),
            )
        else:
            self.split_pattern = None
            logger.warning(
                "ConjunctionChunker for lang '%s' has no conjunctions defined. Will act as a NoOp.",
                _sanitize(self.language),
            )

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Split text segments at coordinating conjunctions.

        Args:
            text_segments: List of text segments to split

        Returns:
            List of conjunction-split chunks
        """
        if not self.split_pattern:
            return text_segments  # Act as NoOp if no conjunctions

        all_conjunction_split_chunks = []
        for segment_str in text_segments:
            if not segment_str or not segment_str.strip():
                logger.debug("ConjunctionChunker: Skipping empty segment.")
                continue

            # Perform the split. re.split with a capturing group in lookahead
            # doesn't directly give what we want (keeping delimiter with next part).
            # A simpler approach is to find all matches and reconstruct.

            parts = []
            last_end = 0
            for match in self.split_pattern.finditer(segment_str):
                start_of_split_point = (
                    match.start()
                )  # This is the space *before* the conjunction
                # The part before the split point (and the conjunction)
                parts.append(segment_str[last_end:start_of_split_point].strip())
                last_end = start_of_split_point  # Next part starts from here (including the space and conjunction)

            # Add the final part of the segment
            parts.append(segment_str[last_end:].strip())

            # Filter out any empty strings resulting from multiple spaces or edge cases
            all_conjunction_split_chunks.extend([p for p in parts if p])

        logger.debug(
            "ConjunctionChunker produced %s chunks from %s input segments.",
            len(all_conjunction_split_chunks),
            len(text_segments),
        )
        return all_conjunction_split_chunks


# Compiled patterns for FineGrainedPunctuationChunker (module-level for speed)
_FINE_GRAINED_ABBR_PATTERN = re.compile(
    "|".join(
        [
            r"\bPh\.D\.",
            r"\b[A-Za-z]\.[A-Za-z]\.",
            r"\b(?:Dr|Ms|Mr|Mrs|ed|p|ie|eg|cf|vs|St|Jr|Sr)\.",
        ]
    )
)
# The lookbehind keeps long digit runs linear: only their start can match.
_FINE_GRAINED_DECIMAL_PATTERN = re.compile(r"(?<!\d)\d+[.,]\d+")
_FINE_GRAINED_PLACEHOLDER_PATTERN = re.compile(r"__ABBR\d+__")
_FINE_GRAINED_PUNCT_SPLIT_PATTERN = re.compile(r"[.,:;?!]\s+")

# Multi-word progression/transition markers that introduce a second clinical
# concept. ConjunctionChunker splits before them (defect D2) so co-occurring
# phenotypes (e.g. "hypotonia progressing to hypertonia") each become a chunk.
# All markers must be lowercase.
TRANSITION_MARKERS = {
    "en": [
        "progressing to",
        "progressing into",
        "evolving to",
        "evolving into",
        "transitioning to",
        "followed by",
    ],
    "de": ["übergehend in", "gefolgt von"],
    "fr": ["évoluant vers", "suivi de", "suivie de"],
    "es": ["progresando a", "seguido de", "seguida de"],
    "nl": ["overgaand in", "gevolgd door"],
}


class SlidingWindowSemanticSplitter(TextChunker):
    """
    Chunker that splits text segments using a sliding window of token embeddings to
    identify semantic boundaries. This enables more fine-grained semantic splitting
    at sub-sentence level, with special handling for negation patterns.
    """

    def __init__(
        self,
        language: str = "en",
        model: "SentenceTransformer | None" = None,
        window_size_tokens: int = 7,
        # Determines overlap. step_size_tokens=window_size_tokens means no overlap.
        step_size_tokens: int = 1,
        splitting_threshold: float = 0.5,
        min_split_segment_length_words: int = 3,
        **kwargs,
    ):
        """
        Initialize the sliding window semantic splitter.

        Args:
            language: ISO language code
            model: Pre-loaded SentenceTransformer model (required)
            window_size_tokens: Number of tokens in each sliding window
            step_size_tokens: Number of tokens to step between windows (1 = maximum overlap)
            splitting_threshold: Cosine similarity threshold below which to split (0-1)
            min_split_segment_length_words: Minimum number of words in a split segment
            **kwargs: Additional parameters
        """
        # Import heavy dependencies only when this class is instantiated

        super().__init__(language=language, **kwargs)
        if model is None:
            raise ValueError(
                "SentenceTransformer model is required for SlidingWindowSemanticSplitter."
            )
        self.model = model
        self.window_size_tokens = max(1, window_size_tokens)
        self.step_size_tokens = max(1, step_size_tokens)  # Ensure step is at least 1
        self.splitting_threshold = splitting_threshold
        self.min_split_segment_length_words = min_split_segment_length_words

        # Simple whitespace tokenizer. Consider enhancing with spaCy for robustness if needed.
        # Simple tokenizer that removes empty tokens
        self.tokenizer = lambda text: [token for token in text.split() if token]

        # Preload negation-aware merging resources once instead of per split segment.
        user_config_main = load_user_config()
        language_resources_section = user_config_main.get("language_resources", {})
        negation_prefixes = load_language_resource(
            default_resource_filename="negation_prefixes.json",
            config_key_for_custom_file="negation_prefixes_file",
            language_resources_config_section=language_resources_section,
        )
        self._neg_standalone_prefixes: frozenset[str] = frozenset(
            prefix.strip()
            for prefix in negation_prefixes.get(
                self.language, negation_prefixes.get("en", [])
            )
        )
        avoid_merge_resources = load_language_resource(
            default_resource_filename="avoid_merge_after_negation_if_next_is.json",
            config_key_for_custom_file="avoid_merge_after_negation_file",
            language_resources_config_section=language_resources_section,
        )
        self._avoid_merge_next_starts_with: frozenset[str] = frozenset(
            avoid_merge_resources.get(
                self.language, avoid_merge_resources.get("en", [])
            )
        )

        logger.info(
            "Initialized SlidingWindowSemanticSplitter: "
            "window_size=%s, step=%s, threshold=%s, min_seg_len=%s",
            self.window_size_tokens,
            self.step_size_tokens,
            self.splitting_threshold,
            self.min_split_segment_length_words,
        )

        # Log model info
        logger.debug("Using model: %s", _sanitize(self.model.__class__.__name__))
        model_embedding_dimension = _get_model_embedding_dimension(self.model)
        if model_embedding_dimension is not None:
            logger.debug("Model embedding dimension: %s", model_embedding_dimension)

    def chunk(self, text_segments: list[str]) -> list[str]:
        """
        Process a list of text segments and split each one semantically.

        Args:
            text_segments: List of text segments to process

        Returns:
            List of semantically split text segments
        """
        logger.debug(
            "SlidingWindowSemanticSplitter received %s segments to process",
            len(text_segments),
        )
        output_segments: list[str] = []

        prepared: list[
            tuple[
                int, str, list[str] | None, list[str], list[str], list[tuple[int, int]]
            ]
        ] = []
        for i, segment in enumerate(text_segments):
            # Skip empty segments
            if not segment or not segment.strip():
                logger.debug("Skipping empty segment #%s", i)
                continue

            logger.debug("Processing segment #%s (length: %s chars)", i, len(segment))
            prepared.append((i, segment, *self._prepare_sliding_windows(segment)))

        # Encode the windows of all segments in one call (#410), then slice the
        # embeddings back per segment. Encoding is per window, so each segment
        # sees the same embeddings as with one encode call per segment.
        all_window_texts = [
            window
            for _, _, early_result, _, window_texts, _ in prepared
            if early_result is None
            for window in window_texts
        ]
        all_window_embeddings: Any = (
            self.model.encode(all_window_texts, show_progress_bar=False)
            if all_window_texts
            else []
        )

        offset = 0
        for i, segment, early_result, tokens, window_texts, spans in prepared:
            if early_result is not None:
                segment_splits = early_result
            else:
                n_windows = len(window_texts)
                segment_splits = self._split_with_window_embeddings(
                    tokens,
                    spans,
                    all_window_embeddings[offset : offset + n_windows],
                    current_text_segment=segment,
                )
                offset += n_windows
            logger.debug(
                "Segment #%s was split into %s sub-segments", i, len(segment_splits)
            )
            output_segments.extend(segment_splits)

        logger.debug(
            "SlidingWindowSemanticSplitter produced %s total segments",
            len(output_segments),
        )
        return output_segments

    def _split_one_segment_by_sliding_window(
        self, current_text_segment: str
    ) -> list[str]:
        """
        Split a single text segment into multiple parts based on semantic boundaries
        detected using a sliding window of token embeddings.

        Args:
            current_text_segment: Single text segment to process

        Returns:
            List of semantically split chunks derived from this segment
        """
        early_result, tokens, window_texts, window_token_spans = (
            self._prepare_sliding_windows(current_text_segment)
        )
        if early_result is not None:
            return early_result
        window_embeddings = self.model.encode(window_texts, show_progress_bar=False)
        return self._split_with_window_embeddings(
            tokens,
            window_token_spans,
            window_embeddings,
            current_text_segment=current_text_segment,
        )

    def _prepare_sliding_windows(
        self, current_text_segment: str
    ) -> tuple[list[str] | None, list[str], list[str], list[tuple[int, int]]]:
        """
        Tokenize a segment and build its sliding windows.

        Returns:
            ``(early_result, tokens, window_texts, window_token_spans)``.
            ``early_result`` is the final split list when the segment is too
            short to split (no encoding needed), otherwise ``None``.
        """
        logger.debug(
            'SlidingWindow: Attempting to split segment: "%s..."',
            _sanitize(current_text_segment[:150]),
        )
        tokens = self.tokenizer(current_text_segment)

        # Heuristic: if shorter than min words, don't try to split
        if (
            len(tokens) < self.window_size_tokens
            or len(tokens) < self.min_split_segment_length_words
        ):
            logger.debug(
                "Segment too short ('%s' tokens) for window splitting, returning as is.",
                len(tokens),
            )
            return (
                [current_text_segment] if current_text_segment.strip() else [],
                tokens,
                [],
                [],
            )

        window_texts: list[str] = []
        window_token_spans: list[tuple[int, int]] = []

        for i in range(
            0, len(tokens) - self.window_size_tokens + 1, self.step_size_tokens
        ):
            start_token_idx = i
            end_token_idx = i + self.window_size_tokens
            current_window_tokens_list = tokens[start_token_idx:end_token_idx]
            window_texts.append(" ".join(current_window_tokens_list))
            window_token_spans.append((start_token_idx, end_token_idx))

        if len(window_texts) < 2:
            logger.debug(
                "Not enough windows generated from segment to perform similarity comparison."
            )
            return (
                [current_text_segment] if current_text_segment.strip() else [],
                tokens,
                [],
                [],
            )

        logger.debug("Generated %s sliding windows for the segment.", len(window_texts))
        return None, tokens, window_texts, window_token_spans

    def _split_with_window_embeddings(
        self,
        tokens: list[str],
        window_token_spans: list[tuple[int, int]],
        window_embeddings: Any,
        current_text_segment: str,
    ) -> list[str]:
        """Split a segment given the embeddings of its sliding windows."""
        import numpy as np

        embeddings = np.asarray(window_embeddings, dtype=np.float64)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = np.divide(
            embeddings, norms, out=np.zeros_like(embeddings), where=norms > 0
        )
        similarities_between_windows: list[float] = (
            (normalized[:-1] * normalized[1:]).sum(axis=1).tolist()
        )

        # Identify indices of the *first* window in a pair that has low similarity to the next one
        # These mark potential *ends* of semantic segments.
        potential_split_marker_indices: list[int] = []
        for k, sim_score in enumerate(similarities_between_windows):
            logger.debug(
                "Similarity between window %s (tokens %s) and "
                "window %s (tokens %s): %.4f",
                k,
                window_token_spans[k],
                k + 1,
                window_token_spans[k + 1],
                sim_score,
            )
            if sim_score < self.splitting_threshold:
                potential_split_marker_indices.append(
                    k
                )  # k is the index of the first window in the dissimilar pair

        if not potential_split_marker_indices:
            logger.debug(
                "No semantic splits found based on threshold, returning original segment."
            )
            return [current_text_segment]

        final_segments: list[str] = []
        current_segment_start_token_idx = 0
        for marker_idx in potential_split_marker_indices:
            # The split occurs AFTER the window at marker_idx.
            # The segment includes all tokens up to the end of window_token_spans[marker_idx].
            split_after_token_idx = window_token_spans[marker_idx][
                1
            ]  # exclusive end index of this window

            segment_tokens = tokens[
                current_segment_start_token_idx:split_after_token_idx
            ]
            if segment_tokens:  # Ensure not empty
                segment_str = " ".join(segment_tokens).strip()
                if (
                    len(segment_tokens) >= self.min_split_segment_length_words
                    and segment_str
                ):
                    final_segments.append(segment_str)
                    logger.debug(
                        "Created segment (split): '%s'", _sanitize(segment_str)
                    )
                elif (
                    final_segments and segment_str
                ):  # Current segment too short, append to previous
                    final_segments[-1] = (
                        final_segments[-1] + " " + segment_str
                    ).strip()
                    logger.debug(
                        "Appended short segment. Previous segment is now: '%s'",
                        _sanitize(final_segments[-1]),
                    )
                elif segment_str:  # First segment and too short
                    final_segments.append(segment_str)  # Keep it for now
                    logger.debug(
                        "Kept short first segment: '%s'", _sanitize(segment_str)
                    )

            current_segment_start_token_idx = (
                split_after_token_idx  # Next segment starts after this one ended
            )

        # Add the last remaining segment
        if current_segment_start_token_idx < len(tokens):
            last_segment_tokens = tokens[current_segment_start_token_idx:]
            last_segment_str = " ".join(last_segment_tokens).strip()
            if (
                len(last_segment_tokens) >= self.min_split_segment_length_words
                and last_segment_str
            ):
                final_segments.append(last_segment_str)
                logger.debug(
                    "Added final remaining segment: '%s'", _sanitize(last_segment_str)
                )
            elif (
                final_segments and last_segment_str
            ):  # Last segment too short, append to previous
                final_segments[-1] = (
                    final_segments[-1] + " " + last_segment_str
                ).strip()
                logger.debug(
                    "Appended short final segment. Previous segment is now: '%s'",
                    _sanitize(final_segments[-1]),
                )
            elif last_segment_str:  # Only one segment in total, and it's short
                final_segments.append(last_segment_str)
                logger.debug(
                    "Kept short (only) final segment: '%s'", _sanitize(last_segment_str)
                )

        # Final filter for any empty strings that might have been created
        final_segments = [s for s in final_segments if s]

        # Apply negation-aware merging to fix splits within negation patterns
        final_segments = self._apply_negation_aware_merging(final_segments)

        return final_segments

    def _apply_negation_aware_merging(self, segments: list[str]) -> list[str]:
        """
        Merge segments that were incorrectly split within negation patterns.

        Args:
            segments: List of text segments to process

        Returns:
            List of segments with negation patterns properly merged
        """
        if not segments or len(segments) < 2:
            return segments

        current_neg_standalone_prefixes = self._neg_standalone_prefixes
        current_avoid_merge_next_starts_with = self._avoid_merge_next_starts_with

        merged_segments: list[str] = []
        i = 0

        while i < len(segments):
            current_segment = segments[i]
            current_segment_lower_stripped = current_segment.lower().strip()

            if (
                not current_segment_lower_stripped
            ):  # Handle empty string after potential splits
                i += 1
                continue

            # Check if current segment is a standalone negation prefix
            is_standalone_neg_prefix = (
                current_segment_lower_stripped in current_neg_standalone_prefixes
                and len(self.tokenizer(current_segment_lower_stripped)) == 1
            )

            # Check if segment ends with a negation word (and is not just the negation word itself)
            ends_with_neg_word = False
            neg_suffix_found_for_log = None
            if not is_standalone_neg_prefix:
                tokenized_current = self.tokenizer(current_segment_lower_stripped)
                if (
                    tokenized_current and len(tokenized_current) > 1
                ):  # More than one word
                    last_word = tokenized_current[-1]
                    if last_word in current_neg_standalone_prefixes:
                        ends_with_neg_word = True
                        neg_suffix_found_for_log = last_word

            # Determine if we should attempt to merge
            attempt_merge = is_standalone_neg_prefix or ends_with_neg_word

            if attempt_merge and (i + 1) < len(segments):
                next_segment = segments[i + 1]
                next_segment_lower_stripped = next_segment.lower().strip()

                if (
                    not next_segment_lower_stripped
                ):  # Next segment is empty, don't merge
                    attempt_merge = False
                else:
                    tokenized_next = self.tokenizer(next_segment_lower_stripped)
                    next_first_word = tokenized_next[0] if tokenized_next else ""

                    # Don't merge if next segment starts with a word to avoid
                    if next_first_word in current_avoid_merge_next_starts_with:
                        attempt_merge = False

                    # Additional heuristic for ends_with_neg_word case to prevent over-merging
                    if (
                        ends_with_neg_word and len(tokenized_next) > 5
                    ):  # Tunable parameter: max 5 words
                        logger.debug(
                            "Segment '%s' ends with negation '%s', "
                            "but next segment '%s...' (len %s) is long. No merge.",
                            _sanitize(current_segment),
                            _sanitize(str(neg_suffix_found_for_log)),
                            _sanitize(next_segment[:30]),
                            len(tokenized_next),
                        )
                        attempt_merge = False

            if attempt_merge and (i + 1) < len(segments):
                merged_text = (
                    current_segment.rstrip() + " " + segments[i + 1].lstrip()
                ).strip()
                merged_segments.append(merged_text)
                log_reason = (
                    "standalone prefix"
                    if is_standalone_neg_prefix
                    else f"suffix '{_sanitize(str(neg_suffix_found_for_log))}'"
                )
                logger.debug(
                    "Merged negation pattern (%s): '%s' + '%s' -> '%s'",
                    _sanitize(log_reason),
                    _sanitize(current_segment),
                    _sanitize(segments[i + 1]),
                    _sanitize(merged_text),
                )
                i += 2
            else:
                merged_segments.append(current_segment)
                i += 1

        logger.debug(
            "After negation merging: %s -> %s segments",
            len(segments),
            len(merged_segments),
        )
        return merged_segments
