"""
Assertion detection for clinical text.

This module provides utilities for detecting negation, normality and
uncertainty in clinical text chunks.
"""

import logging
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import lru_cache
from typing import Any

import spacy
from spacy.language import Language

# Local imports
from phentrieve.text_processing.cleaners import (
    same_length_lower as _same_length_lower,
)
from phentrieve.text_processing.negation_scope import (
    excluded_subject,
    find_new_item,
    uninvolved_cue_spans,
)
from phentrieve.text_processing.normality_scope import is_emphasis
from phentrieve.text_processing.resource_loader import load_language_resource
from phentrieve.utils import load_user_config, normalize_language_code
from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)

# Cache for loaded spaCy models (bounded to configured languages)
_SPACY_MODELS: dict[str, str] = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm",
    "es": "es_core_news_sm",
    "nl": "nl_core_news_sm",
}
NLP_MODELS: dict[str, Language | None] = {}
_NLP_MODELS_LOCK = threading.Lock()


class AssertionStatus(StrEnum):
    """
    Enum representing possible assertion statuses for clinical text.
    """

    AFFIRMED = "affirmed"
    NEGATED = "negated"
    NORMAL = "normal"
    UNCERTAIN = "uncertain"


class Direction(Enum):
    """
    Direction in which a ConText rule operates from the trigger phrase.

    Based on medspaCy ConText algorithm:
    - FORWARD: Rule applies to text AFTER the trigger (e.g., "no [fever]")
    - BACKWARD: Rule applies to text BEFORE the trigger (e.g., "[fever] is absent")
    - BIDIRECTIONAL: Rule applies to text both before and after the trigger
    - TERMINATE: Ends the scope of previous rules (e.g., conjunctions like "but", "however")
    - PSEUDO: Marks false positives (e.g., "not only", "no increase" - NOT negations)
    """

    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    BIDIRECTIONAL = "BIDIRECTIONAL"
    TERMINATE = "TERMINATE"
    PSEUDO = "PSEUDO"


class TriggerCategory(Enum):
    """
    Category of ConText trigger phrase.

    Based on medspaCy ConText categories:
    - NEGATED_EXISTENCE: Negates existence of finding (e.g., "no", "denies", "absent")
    - POSSIBLE_EXISTENCE: Indicates uncertainty (e.g., "possible", "may", "rule out")
    - HISTORICAL: Indicates past condition (e.g., "history of", "previous")
    - HYPOTHETICAL: Indicates non-actual condition (e.g., "if", "should", "in case of")
    - FAMILY: Indicates family member has condition (e.g., "family history", "mother has")
    - TERMINATE: Ends scope of previous triggers (e.g., "but", "however", "although")
    - PSEUDO: False positive trigger (e.g., "not only", "no increase")
    """

    NEGATED_EXISTENCE = "NEGATED_EXISTENCE"
    POSSIBLE_EXISTENCE = "POSSIBLE_EXISTENCE"
    HISTORICAL = "HISTORICAL"
    HYPOTHETICAL = "HYPOTHETICAL"
    FAMILY = "FAMILY"
    TERMINATE = "TERMINATE"
    PSEUDO = "PSEUDO"


@dataclass(frozen=True)
class ConTextRule:
    """
    Represents a ConText rule for assertion detection.

    ConText rules define trigger phrases with their semantic category and
    directionality for identifying negation, uncertainty, temporality, and
    experiencer in clinical text.

    Attributes:
        literal: The trigger phrase text (e.g., "no", "kein", "ausgeschlossen")
        category: Semantic category (NEGATED_EXISTENCE, POSSIBLE_EXISTENCE, etc.)
        direction: Direction the rule operates (FORWARD, BACKWARD, BIDIRECTIONAL)
        metadata: Optional dictionary for source tracking, notes, etc.

    Example:
        >>> rule = ConTextRule(
        ...     literal="Ausschluss",
        ...     category=TriggerCategory.NEGATED_EXISTENCE,
        ...     direction=Direction.FORWARD,
        ...     metadata={"source": "NegEx-DE"}
        ... )
    """

    literal: str
    category: TriggerCategory
    direction: Direction
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        """Validate rule after initialization.

        Note: The isinstance checks are defensive guards against issues during
        JSON deserialization (where strings are converted to enums) and dynamic
        attribute modification. While dataclass type annotations provide static
        hints, they don't enforce types at runtime, so these checks catch
        deserialization errors early with clear messages.
        """
        if not self.literal or not self.literal.strip():
            raise ValueError("ConTextRule literal cannot be empty")
        if not isinstance(self.category, TriggerCategory):
            raise ValueError(f"Invalid category: {self.category}")
        if not isinstance(self.direction, Direction):
            raise ValueError(f"Invalid direction: {self.direction}")


# Keyword detection window size (number of words before/after cue). A forward
# scope runs on past it to the end of the clause (see _forward_scope_end).
KEYWORD_WINDOW = 7

# "and" may open a new clause; "or" goes on with a negated list.
_ADDITIVE_CONJUNCTIONS = {
    "en": ("and", "as well as"),
    "de": ("und", "sowie"),
    "fr": ("et",),
    "es": ("y", "e"),
    "nl": ("en",),
}
_DISJUNCTIVE_CONJUNCTIONS = {
    "en": ("or", "nor"),
    "de": ("oder", "noch"),
    "fr": ("ou", "ni"),
    "es": ("o", "u", "ni"),
    "nl": ("of", "noch"),
}
# No phrase is longer; keeps a note without any punctuation linear.
_MAX_SCOPE_CHARS = 500
# Finite verbs that show that the text before a comma or "and" is a clause.
_FINITE_VERBS = {
    "en": ("has", "have", "had", "is", "are", "was", "were", "shows", "showed"),
    "de": ("hat", "haben", "hatte", "ist", "sind", "war", "waren", "besteht", "zeigt"),
    "fr": ("a", "ont", "avait", "est", "sont", "\u00e9tait"),
    "es": ("tiene", "ten\u00eda", "es", "son", "era", "hay", "presenta"),
    "nl": ("heeft", "hebben", "had", "is", "zijn", "was", "waren"),
}
# Words that lead from the negated phrase into another clause.
_CLAUSE_WORDS = {
    "en": (
        *("that", "which", "who", "whom", "whose", "when", "while", "because"),
        *("due", "resulting", "caused", "if", "than", "can", "could", "may"),
        *("might", "will", "would", "should", "be", "been", "do", "does", "did"),
    ),
    "de": (
        *("dass", "weil", "wenn", "welche", "welcher", "bis", "kann", "k\u00f6nnen"),
        *("konnte", "wurde", "wurden", "wird", "werden"),
    ),
    "fr": ("que", "qui", "quand", "car", "peut", "peuvent", "\u00e9t\u00e9", "fut"),
    "es": ("que", "cuando", "porque", "puede", "pueden", "fue", "fueron", "sido"),
    "nl": (
        *("dat", "die", "omdat", "toen", "kan", "kunnen", "werd", "werden"),
        *("wordt", "worden"),
    ),
}
# "no signs that suggest X" goes on with the same phrase.
_SUGGESTS = re.compile(
    r"(?:\s+\w+){0,2}\s+(?:suggest|indicat|hint|hindeut|sprech|sugg\u00e9r|\u00e9voqu|"
    r"indiqu|sugier|indi[qc]|hag|wijz|duid)"
)
# "does not have any signs of ..." negates a finding; "did not extend as far as
# ..." negates a verb, and what stands further on is not excluded by it.
_VERB_NEGATIONS = ("not", "n't", "cannot")
_FINDING_VERBS = re.compile(
    r"\s*(?:any\b|have\b|had\b|having\b|show|reveal|demonstrate|present|exhibit|"
    r"display|develop|suffer|report|experience|find|detect|observe|identify|note)"
)
# "no A and a B": the article shows that B is not part of what "no" negates.
_DETERMINER_NEGATIONS = frozenset(
    {
        *("no", "kein", "keine", "keinen", "keiner", "keinem", "keines"),
        *("aucun", "aucune", "pas de", "pas d'", "geen", "ning\u00fan", "ninguna"),
    }
)
# "no epilepsy in this patient, who has a nystagmus"
RELATIVE_CLAUSE = re.compile(r",\s*(?:who|which|whose|qui|quien|que|die|dat)\b")
_AFTER_ACTIVITY = re.compile(r",|\s(?:due|owing|because|secondary|from|with|and)\b")
# "neither ... nor": the second word closes the list that the first one opens.
_LIST_CLOSERS = {"neither": "nor", "weder": "noch", "ni": "ni", "noch": "noch"}
_CLAUSE_PUNCTUATION = re.compile(r"[.;:!?](?=\s|$)")
# No scope crosses these; a period after a short word can be an abbreviation.
# What stands behind "because" is a fact.
_CERTAIN_SCOPE_END = re.compile(
    r";|(?<=[^\W\d_]{4})[.!?](?=\s)|"
    r"\b(?:because|weil|wegen|aufgrund|car|en raison|porque|debido|omdat|vanwege|"
    r"wegens)\b"
)
_PRONOUNS = {
    "en": "he|she|it|they|his|her|their|there|the patient",
    "de": "er|sie|es|sein|seine|ihr|ihre",
    "fr": "il|elle|ils|elles|son|sa|ses",
    "es": "su|sus|\u00e9l|ella",
    "nl": "hij|zij|ze|haar",
}


def get_spacy_model(lang_code: str) -> spacy.language.Language | None:
    """
    Load and cache a spaCy model for the given language.

    Args:
        lang_code: ISO language code ('en', 'de', etc.)

    Returns:
        Loaded spaCy model or None if unavailable
    """
    norm = normalize_language_code(lang_code, default="")
    model_name_spacy = _SPACY_MODELS.get(norm)
    if not model_name_spacy:
        logger.warning(
            "No spaCy model configured for lang '%s'. "
            "Dependency parsing will be skipped.",
            _sanitize(lang_code),
        )
        return None

    if norm in NLP_MODELS:
        return NLP_MODELS.get(norm)

    with _NLP_MODELS_LOCK:
        if norm not in NLP_MODELS:
            try:
                NLP_MODELS[norm] = spacy.load(model_name_spacy, exclude=["ner"])
                logger.info(
                    "Loaded spaCy model '%s' for language '%s'.",
                    _sanitize(model_name_spacy),
                    _sanitize(norm),
                )
            except OSError:
                logger.warning(
                    "spaCy model '%s' for lang '%s' not found. "
                    "Download with: python -m spacy download %s. "
                    "Dependency parsing will be skipped for '%s'.",
                    _sanitize(model_name_spacy),
                    _sanitize(norm),
                    _sanitize(model_name_spacy),
                    _sanitize(norm),
                )
                NLP_MODELS[norm] = None

        return NLP_MODELS.get(norm)


def retrieval_text_for_assertion(
    text: str, status: AssertionStatus | None, details: dict[str, Any] | None
) -> str:
    """Text to embed for retrieval: a negated query without its cue.

    "no seizures" embeds as "seizures"; the cue otherwise drags retrieval toward
    terms like "Absence seizure". Falls back to the full text when there is no scope.
    """
    if status == AssertionStatus.NEGATED and details:
        scope = " ".join(details.get("negated_scope_texts") or []).strip()
        if scope:
            return scope
    return text.strip()


@lru_cache(maxsize=1024)
def _multi_word_cue_pattern(cue_lower: str) -> re.Pattern[str]:
    return re.compile(r"\s+".join(re.escape(word) for word in cue_lower.split()))


def _iter_cue_spans(text_lower: str, cue_lower: str) -> Iterator[tuple[int, int]]:
    """Yield every word-bounded (start, end) match of ``cue_lower`` in ``text_lower``.

    The words of a cue may be separated by any whitespace.
    """
    if not cue_lower:
        return
    if " " in cue_lower:
        for match in _multi_word_cue_pattern(cue_lower).finditer(text_lower):
            if _is_cue_match(text_lower, match.group(), match.start()):
                yield match.span()
        return
    index = text_lower.find(cue_lower)
    while index >= 0:
        if _is_cue_match(text_lower, cue_lower, index):
            yield index, index + len(cue_lower)
        index = text_lower.find(cue_lower, index + 1)


def _find_cue_span(text_lower: str, cue_lower: str) -> tuple[int, int] | None:
    """Return the span of the first word-bounded match of a cue, if any."""
    return next(_iter_cue_spans(text_lower, cue_lower), None)


def _find_normality_cue(text_lower: str, cue_lower: str) -> tuple[int, int] | None:
    """First match of a normality cue, without "clear" in "clear hypotonia"."""
    for span in _iter_cue_spans(text_lower, cue_lower):
        if not is_emphasis(text_lower, span[0]):
            return span
    return None


def _uninvolved_cue_spans(text: str, language: str) -> list[tuple[int, int]]:
    return uninvolved_cue_spans(text, language, load_context_cues(language, "FAMILY"))


def pseudo_cue_spans(text: str, language: str) -> list[tuple[int, int]]:
    """Spans of phrases like "cannot be ruled out", which exclude no finding."""
    text_lower = _same_length_lower(text)
    spans = _uninvolved_cue_spans(text, language)
    for cue in load_context_cues(language, "PSEUDO"):
        spans.extend(_iter_cue_spans(text_lower, cue))
    return spans


def _is_cue_match(text_lower: str, cue_lower: str, index: int) -> bool:
    """
    Check if a cue matches at the given position with word boundary awareness.

    Ensures that the cue is a complete word/phrase and not part of a larger word.
    For example, "no" should NOT match inside "Normal".

    Args:
        text_lower: Lowercased text to search in
        cue_lower: Lowercased cue to search for
        index: Position where cue was found

    Returns:
        True if cue matches with proper word boundaries
    """
    if not cue_lower:
        return False
    # Check character before the cue (must be start of string or non-alphanumeric,
    # except clitic "n't" which attaches directly to the auxiliary: "doesn't", "can't")
    if index > 0 and cue_lower != "n't":
        char_before = text_lower[index - 1]
        if char_before.isalnum():
            return False
        # A hyphen joins a compound ("follow-no"), so it is not a word boundary;
        # without a word in front it is a list bullet ("-No seizures").
        if char_before == "-" and index > 1 and text_lower[index - 2].isalnum():
            return False

    # Check character after the cue (only when cue ends with an alphanumeric char;
    # cues ending in punctuation like French elision "pas d'" already end on a boundary)
    cue_end = index + len(cue_lower)
    if cue_end < len(text_lower) and cue_lower[-1].isalnum():
        char_after = text_lower[cue_end]
        # "non-progressive" is a compound adjective, not the negation cue "non"
        if char_after.isalnum() or char_after == "-":
            return False

    return True


def parse_context_rules(context_data: dict[str, Any]) -> list[ConTextRule]:
    """
    Parse ConText rules from medspaCy-style JSON format.

    Expected JSON format:
    {
      "context_rules": [
        {
          "literal": "no",
          "category": "NEGATED_EXISTENCE",
          "direction": "FORWARD",
          "metadata": {"source": "medspaCy", "language": "en"}
        },
        ...
      ]
    }

    Args:
        context_data: Dictionary loaded from JSON file

    Returns:
        List of ConTextRule objects

    Raises:
        ValueError: If JSON format is invalid or required fields are missing
        KeyError: If required fields are missing from rule definitions
    """
    if "context_rules" not in context_data:
        raise ValueError("JSON must contain 'context_rules' key")

    rules = []
    for idx, rule_dict in enumerate(context_data["context_rules"]):
        try:
            # Required fields
            literal = rule_dict["literal"]
            category_str = rule_dict["category"]
            direction_str = rule_dict["direction"]

            # Optional metadata
            metadata = rule_dict.get("metadata", None)

            # Convert string to enum
            try:
                category = TriggerCategory[category_str]
            except KeyError:
                raise ValueError(
                    f"Invalid category '{category_str}' at rule {idx}. "
                    f"Valid categories: {[c.name for c in TriggerCategory]}"
                )

            try:
                direction = Direction[direction_str]
            except KeyError:
                raise ValueError(
                    f"Invalid direction '{direction_str}' at rule {idx}. "
                    f"Valid directions: {[d.name for d in Direction]}"
                )

            # Create rule (validation happens in __post_init__)
            rule = ConTextRule(
                literal=literal,
                category=category,
                direction=direction,
                metadata=metadata,
            )
            rules.append(rule)

        except KeyError as e:
            raise KeyError(
                f"Missing required field {e} in rule at index {idx}: {rule_dict}"
            )
        except ValueError as e:
            raise ValueError(f"Error parsing rule at index {idx}: {e}")

    logger.info("Parsed %s ConText rules from JSON", len(rules))
    return rules


@dataclass(frozen=True)
class _CompiledContextRules:
    """Pre-partitioned, pre-sorted, pre-lowercased ConText rules."""

    rules: tuple[ConTextRule, ...]
    pseudo_cues: tuple[tuple[ConTextRule, str], ...]
    terminate_cues: tuple[tuple[ConTextRule, str], ...]
    active_cues: tuple[tuple[ConTextRule, str], ...]
    multi_word_negation_cues: tuple[tuple[ConTextRule, str], ...]


def _has_flag(rule: ConTextRule, flag: str) -> bool:
    return bool(rule.metadata and rule.metadata.get(flag))


def _is_paired(rule: ConTextRule) -> bool:
    """True for a cue that only counts when repeated (Dutch "noch A noch B")."""
    return _has_flag(rule, "paired")


def _iter_rule_spans(
    text_lower: str, rule: ConTextRule, cue_lower: str
) -> Iterator[tuple[int, int]]:
    """Cue matches of one rule; a paired cue needs at least two.

    "X was not found to be frequent" does not exclude X, so a backward cue with
    an infinitive behind it is left out.
    """
    if rule.direction == Direction.BACKWARD:
        return (
            span
            for span in _iter_cue_spans(text_lower, cue_lower)
            if not re.compile(r"\s+to\s+be\b").match(text_lower, span[1])
        )
    if _is_paired(rule):
        spans = list(_iter_cue_spans(text_lower, cue_lower))
        return iter(spans if len(spans) > 1 else [])
    return _iter_cue_spans(text_lower, cue_lower)


def _compile_context_rules(rules: Sequence[ConTextRule]) -> _CompiledContextRules:
    rules_tuple = tuple(rules)
    pseudo_cues = tuple(
        (rule, rule.literal.lower())
        for rule in rules_tuple
        if rule.direction == Direction.PSEUDO
    )
    terminate_cues = tuple(
        (rule, rule.literal.lower())
        for rule in rules_tuple
        if rule.direction == Direction.TERMINATE
    )
    active_cues = tuple(
        (rule, rule.literal.lower())
        for rule in sorted(
            (
                rule
                for rule in rules_tuple
                if rule.direction not in (Direction.PSEUDO, Direction.TERMINATE)
            ),
            key=lambda rule: len(rule.literal),
            reverse=True,
        )
    )
    multi_word_negation_cues = tuple(
        (rule, cue_lower)
        for rule, cue_lower in active_cues
        if rule.category == TriggerCategory.NEGATED_EXISTENCE
        and (" " in cue_lower or _is_paired(rule))
    )
    return _CompiledContextRules(
        rules=rules_tuple,
        pseudo_cues=pseudo_cues,
        terminate_cues=terminate_cues,
        active_cues=active_cues,
        multi_word_negation_cues=multi_word_negation_cues,
    )


@lru_cache(maxsize=16)
def _load_compiled_context_rules(norm_lang: str) -> _CompiledContextRules | None:
    """Load, parse, and precompile ConText rules for a normalized language."""
    import importlib.resources
    import json

    resources_package = "phentrieve.text_processing.default_lang_resources"
    for rule_lang in dict.fromkeys((norm_lang, "en")):
        context_filename = f"context_rules_{rule_lang}.json"
        try:
            resource_path = importlib.resources.files(resources_package).joinpath(
                context_filename
            )
            with resource_path.open("r", encoding="utf-8") as f:
                context_data = json.load(f)
            if context_data and "context_rules" in context_data:
                rules = parse_context_rules(context_data)
                logger.info(
                    "Loaded %s ConText rules (%s) for language '%s'",
                    len(rules),
                    rule_lang,
                    _sanitize(norm_lang),
                )
                return _compile_context_rules(rules)
        except (FileNotFoundError, AttributeError):
            logger.debug(
                "ConText rules file '%s' not found for '%s'",
                _sanitize(context_filename),
                _sanitize(norm_lang),
            )

    logger.debug("No ConText rules available for language '%s'", _sanitize(norm_lang))
    return None


@lru_cache(maxsize=64)
def _word_pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, words))})(?!\w)")


@lru_cache(maxsize=8)
def _new_clause_pattern(language: str) -> re.Pattern[str]:
    """ "and has ...", "and his ataxia is ...": a clause of its own after "and"."""
    language = language if language in _PRONOUNS else "en"
    additive = "|".join(_ADDITIVE_CONJUNCTIONS[language])
    finite = "|".join(_FINITE_VERBS[language])
    return re.compile(
        rf"(?<!\w)(?:{additive})\s+(?:(?:{finite})\s|"
        rf"(?:{_PRONOUNS[language]})\s(?:[^.;:]{{0,80}}\s)?(?:{finite})\s)"
    )


def unmatched_closing_bracket(text: str) -> int:
    """Index of the first ")" that closes a bracket opened before ``text``, or -1."""
    depth = 0
    for match in re.finditer(r"[()]", text):
        depth += 1 if match.group() == "(" else -1
        if depth < 0:
            return match.start()
    return -1


def is_determiner_negation(cue_lower: str) -> bool:
    """True for "no" and its kin, which negate the one noun phrase they open."""
    return cue_lower in _DETERMINER_NEGATIONS


def opens_clause(text_lower: str, start: int, end: int, language: str) -> bool:
    """True if [start, end) holds a finite verb or starts a relative clause.

    A rough check for languages without a spaCy model.
    """
    finite = _word_pattern(_FINITE_VERBS.get(language, _FINITE_VERBS["en"]))
    return bool(
        RELATIVE_CLAUSE.match(text_lower, start)
        or finite.search(text_lower, start, end)
    )


def goes_on_with_or(text_lower: str, start: int, end: int, language: str) -> bool:
    """True if [start, end) holds an "or"."""
    disjunctive = _word_pattern(_DISJUNCTIVE_CONJUNCTIONS.get(language, ("or",)))
    return disjunctive.search(text_lower, start, end) is not None


def subject_exclusions(text: str, language: str) -> list[tuple[int, int, int]]:
    """Start, end and cue end of every subject that "... was not seen" excludes."""
    norm_lang = normalize_language_code(language)
    compiled = _load_compiled_context_rules(norm_lang)
    text_lower = _same_length_lower(text)
    found = []
    # Longest cue first: "not seen" is no cue of its own in "were not seen".
    seen_ends: set[int] = set()
    for rule, cue in compiled.multi_word_negation_cues if compiled else ():
        if not _has_flag(rule, "subject_only"):
            continue
        for start, end in _iter_rule_spans(text_lower, rule, cue):
            if end in seen_ends:
                continue
            seen_ends.add(end)
            subject = excluded_subject(
                text_lower,
                max(0, start - _MAX_SCOPE_CHARS),
                start,
                end,
                norm_lang,
                symptom=_has_flag(rule, "symptom_only"),
            )
            if subject:
                found.append((*subject, end))
    return sorted(found)


def closed_list_end(
    text_lower: str, cue_lower: str, start: int, end: int, language: str
) -> int:
    """Where "neither A nor B" ends in [start, end), 0 if it does not.

    What follows B after a comma is no part of the list ("Weder Fieber noch
    Husten, Muedigkeit"), and neither is a verb ("nor diet controlled the ...").
    Cues that open no list ("nie Krampfanfaelle, Migraene") end at the comma too.
    """
    if cue_lower == "cannot":
        # "cannot climb stairs due to weakness": only the activity is negated.
        cause = _AFTER_ACTIVITY.search(text_lower, start, end)
        return cause.start() if cause else 0
    if cue_lower in load_single_object_cues(language):
        comma = text_lower.find(",", start, end)
        if comma < 0 or goes_on_with_or(text_lower, comma, end, language):
            return 0
        return comma
    if cue_lower not in _LIST_CLOSERS and cue_lower not in _LIST_CLOSERS.values():
        return 0
    closer = _LIST_CLOSERS.get(cue_lower, cue_lower)
    if cue_lower != closer:
        last = list(re.finditer(rf"\b{closer}\b", text_lower[start:end]))
        if not last:
            return 0
        start += last[-1].end()
    stop = re.compile(rf",(?!\s*(?:{closer})\b)|(?<=\w)\s+\w{{3,}}ed\b").search(
        text_lower, start, end + 20
    )
    return stop.start() if stop and stop.start() < end else 0


def _forward_scope_end(
    text_lower: str, cue_lower: str, cue_end: int, scope_end: int, language: str
) -> int:
    """End of the text a forward cue negates.

    The scope covers ``KEYWORD_WINDOW`` words, but never leaves the brackets the
    cue stands in. A longer phrase ("no signs of a clinically relevant hearing
    impairment") is covered up to the first comma, additive conjunction, verb,
    relative pronoun or clause punctuation, because what follows those may be a
    finding of its own. A list closed by "or" ("no A, B, C or D") is one phrase.
    "No fever, and seizures were noted" holds two clauses.
    """
    bracket = unmatched_closing_bracket(text_lower[cue_end:scope_end])
    if bracket >= 0:
        scope_end = cue_end + bracket
    # "No ataxia and possible scoliosis", "no hydronephrosis and a single kidney".
    if new_item := find_new_item(
        text_lower,
        cue_end,
        scope_end,
        language,
        with_article=is_determiner_negation(cue_lower),
    ):
        scope_end = new_item.start()
    if closed := closed_list_end(text_lower, cue_lower, cue_end, scope_end, language):
        scope_end = closed
    additive = _word_pattern(_ADDITIVE_CONJUNCTIONS.get(language, ("and",)))
    finite = _word_pattern(_FINITE_VERBS.get(language, _FINITE_VERBS["en"]))
    if sentence_end := _CERTAIN_SCOPE_END.search(text_lower, cue_end, scope_end):
        scope_end = sentence_end.start()
    if new_clause := _new_clause_pattern(language).search(
        text_lower, cue_end, scope_end
    ):
        scope_end = new_clause.start()
    comma = text_lower.find(",", cue_end, scope_end)
    if comma >= 0:
        rest = text_lower[comma + 1 : scope_end]
        # A second comma is the one before the last item of a list.
        rest = rest[: rest.index(",")] if "," in rest else rest
        if additive.match(rest.lstrip()) and finite.search(rest):
            scope_end = comma

    for count, word in enumerate(re.finditer(r"\S+", text_lower[cue_end:scope_end]), 1):
        window_end = cue_end + word.end()
        if count == KEYWORD_WINDOW:
            break
    else:
        return scope_end

    punctuation = _CLAUSE_PUNCTUATION.search(text_lower, cue_end, scope_end)
    clause = text_lower[cue_end : punctuation.start() if punctuation else scope_end]
    disjunctive = _word_pattern(_DISJUNCTIVE_CONJUNCTIONS.get(language, ("or",)))
    if cue_lower in _VERB_NEGATIONS and not _FINDING_VERBS.match(clause):
        return window_end
    # The first word can be the negated verb itself ("does not have any ...").
    first_word = re.match(r"\s*\S+", clause)
    after_first = first_word.end() if first_word else 0
    clause_word = _word_pattern(_CLAUSE_WORDS.get(language, _CLAUSE_WORDS["en"]))
    stops = [
        match.start()
        for match in (additive.search(clause), finite.search(clause, after_first))
        if match
    ]
    stops += [
        match.start()
        for match in clause_word.finditer(clause, after_first)
        if not _SUGGESTS.match(clause, match.end())
    ][:1]
    clause = clause[: min(stops, default=len(clause))]
    items = clause.split(",")
    phrase = items[0]
    for index, item in enumerate(items[1:], 1):
        if conjunction := disjunctive.search(item):
            before = item[: conjunction.start()]
            if index > 1 or (0 < len(before.split()) <= 4 and not finite.search(item)):
                phrase = ",".join(items[: index + 1])
            break
        if len(item.split()) > 4:
            break
    return max(window_end, cue_end + len(phrase))


def _backward_scope_start(
    text_lower: str, scope_start: int, cue_index: int, language: str
) -> int:
    """Start of the clause that ends in a backward cue.

    In "she has ataxia, and fever was ruled out" the cue only reaches the text
    after the last comma or conjunction that follows a complete clause.
    """
    before = text_lower[scope_start:cue_index]
    additive = _word_pattern(_ADDITIVE_CONJUNCTIONS.get(language, ("and",)))
    finite = _word_pattern(_FINITE_VERBS.get(language, _FINITE_VERBS["en"]))
    breaks = [m.end() for m in additive.finditer(before)]
    breaks += [m.end() for m in re.finditer(r"[,;](?=\s)|[.!?](?=\s)", before)]
    for position in sorted(breaks, reverse=True):
        if finite.search(before, position):
            break
        if finite.search(before, 0, position):
            return scope_start + position
    return scope_start


def _extract_context_scope(
    text_lower: str,
    cue_index: int,
    cue_lower: str,
    direction: Direction,
    terminate_positions: list[tuple[int, int]] | None = None,
    language: str = "en",
    cue_end: int | None = None,
) -> str:
    """Extract directional ConText scope bounded by TERMINATE triggers.

    Returns an empty string when the extracted scope contains no alphanumeric
    characters (e.g., trailing punctuation like ``"Negative for."``).
    """
    if cue_end is None:
        cue_end = cue_index + len(cue_lower)
    terminate_positions = terminate_positions or []
    scope = ""

    if direction == Direction.FORWARD:
        scope_end = len(text_lower)
        if scope_end - cue_end > _MAX_SCOPE_CHARS:
            space = text_lower.find(" ", cue_end + _MAX_SCOPE_CHARS)
            scope_end = space if space >= 0 else cue_end + _MAX_SCOPE_CHARS
        for term_start, _term_end in terminate_positions:
            if cue_end < term_start < scope_end:
                scope_end = term_start
        scope_end = _forward_scope_end(
            text_lower, cue_lower, cue_end, scope_end, language
        )
        scope = " ".join(text_lower[cue_end:scope_end].split())

    elif direction == Direction.BACKWARD:
        scope_start = 0
        for _term_start, term_end in terminate_positions:
            if scope_start < term_end < cue_index:
                scope_start = term_end
        scope_start = _backward_scope_start(
            text_lower, scope_start, cue_index, language
        )
        words_before = text_lower[scope_start:cue_index].split()
        relevant_words = words_before[-KEYWORD_WINDOW:] if words_before else []
        scope = " ".join(relevant_words)

    elif direction == Direction.BIDIRECTIONAL:
        scope_start = 0
        for _term_start, term_end in terminate_positions:
            if scope_start < term_end < cue_index:
                scope_start = term_end

        scope_end = len(text_lower)
        for term_start, _term_end in terminate_positions:
            if cue_end < term_start < scope_end:
                scope_end = term_start

        words_before = text_lower[scope_start:cue_index].split()
        words_after = text_lower[cue_end:scope_end].split()
        before_scope = " ".join(words_before[-KEYWORD_WINDOW:]) if words_before else ""
        after_scope = " ".join(words_after[:KEYWORD_WINDOW])

        if before_scope and not any(ch.isalnum() for ch in before_scope):
            before_scope = ""
        if after_scope and not any(ch.isalnum() for ch in after_scope):
            after_scope = ""

        if before_scope and after_scope:
            scope = f"{before_scope} [{cue_lower}] {after_scope}"
        elif before_scope:
            scope = before_scope
        else:
            scope = after_scope

    return scope if any(ch.isalnum() for ch in scope) else ""


def _extract_rule_scope(
    text_lower: str,
    cue_span: tuple[int, int],
    rule: ConTextRule,
    cue_lower: str,
    terminate_positions: list[tuple[int, int]],
    language: str,
) -> str:
    """Scope of one cue match, "" if it excludes nothing.

    Rules marked ``subject_only`` ("was not observed") exclude the subject of
    their verb and nothing else (see ``excluded_subject``).
    """
    cue_index, cue_end = cue_span
    if not _has_flag(rule, "subject_only"):
        return _extract_context_scope(
            text_lower,
            cue_index,
            cue_lower,
            rule.direction,
            terminate_positions,
            language,
            cue_end,
        )
    start = max(
        (end for _start, end in terminate_positions if end < cue_index),
        default=0,
    )
    subject = excluded_subject(
        text_lower,
        max(start, cue_index - _MAX_SCOPE_CHARS),
        cue_index,
        cue_end,
        language,
        symptom=_has_flag(rule, "symptom_only"),
    )
    return " ".join(text_lower[slice(*subject)].split()) if subject else ""


@lru_cache(maxsize=32)
def _load_context_cues_cached(
    norm_lang: str, category: str, direction: str | None = None, paired: bool = False
) -> tuple[str, ...]:
    compiled = _load_compiled_context_rules(norm_lang)
    if compiled is None:
        logger.warning(
            "No ConText rules found for lang '%s', returning empty cues",
            _sanitize(norm_lang),
        )
        return ()
    return tuple(
        rule.literal.strip().lower()
        for rule in compiled.rules
        if rule.category.value == category
        and direction in (None, rule.direction.value)
        and (paired or not _is_paired(rule))
    )


@lru_cache(maxsize=8)
def _load_single_object_cues_cached(norm_lang: str) -> frozenset[str]:
    compiled = _load_compiled_context_rules(norm_lang)
    return frozenset(
        rule.literal.strip().lower()
        for rule in (compiled.rules if compiled else ())
        if _has_flag(rule, "single_object")
    )


def load_single_object_cues(lang: str) -> frozenset[str]:
    """Lowercased negation cues that open no list ("cannot walk, ataxia")."""
    return _load_single_object_cues_cached(normalize_language_code(lang))


def load_context_cues(
    lang: str, category: str, direction: str | None = None, *, paired: bool = False
) -> tuple[str, ...]:
    """Lowercased literals of one ConText category (and optionally direction),
    falling back to English. ``paired`` adds the cues that only count in pairs."""
    return _load_context_cues_cached(
        normalize_language_code(lang), category, direction, paired
    )


class AssertionDetector(ABC):
    """
    Abstract base class for assertion detection strategies.

    All assertion detectors must implement a detect method that takes a text
    chunk and returns an assertion status with additional details.
    """

    def __init__(self, language: str = "en", **kwargs):
        """
        Initialize the detector.

        Args:
            language: ISO language code ('en', 'de', etc.)
            **kwargs: Additional configuration parameters
        """
        self.language = normalize_language_code(language)

    @abstractmethod
    def detect(self, text_chunk: str) -> tuple[AssertionStatus, dict[str, Any]]:
        """
        Detect assertion status in text.

        Args:
            text_chunk: Text to analyze

        Returns:
            Tuple of (AssertionStatus, Dict with details)
        """
        pass

    def detect_batch(
        self, text_chunks: list[str]
    ) -> list[tuple[AssertionStatus, dict[str, Any]]]:
        """
        Detect assertion status for several texts.

        Returns the same results as calling ``detect`` on each text in order;
        subclasses override it to batch expensive work.
        """
        return [self.detect(text_chunk) for text_chunk in text_chunks]


class KeywordAssertionDetector(AssertionDetector):
    """
    Assertion detector that uses keyword-based rules.

    This detector looks for negation and normality cues in the text
    and checks their context to determine assertion status.
    """

    def __init__(self, language: str = "en", **kwargs):
        """
        Initialize the KeywordAssertionDetector.

        Args:
            language: ISO language code ('en', 'de', etc.)
            **kwargs: Additional configuration parameters
        """
        super().__init__(language, **kwargs)
        # Cache ConText rules and normality cues per normalized language
        self._context_rules_cache: dict[str, list[ConTextRule] | None] = {}
        self._compiled_rules_cache: dict[str, _CompiledContextRules | None] = {}
        self._normality_cues_cache: dict[str, tuple[tuple[str, str], ...]] = {}
        # Pre-load rules and normality cues for the configured language
        compiled = _load_compiled_context_rules(self.language)
        self._compiled_rules_cache[self.language] = compiled
        self._context_rules_cache[self.language] = (
            list(compiled.rules) if compiled is not None else None
        )
        self._normality_cues_cache[self.language] = self._load_normality_cues(
            self.language
        )

    def detect(self, text_chunk: str) -> tuple[AssertionStatus, dict[str, Any]]:
        """
        Detect assertion status using keyword-based rules.

        Args:
            text_chunk: Text to analyze

        Returns:
            Tuple of (AssertionStatus, Dict with details)
        """
        is_negated, is_normal, negated_scopes, normal_scopes, negated_scope_texts = (
            self._detect_negation_normality_keyword(text_chunk, self.language)
        )

        assertion_details = {
            "keyword_negated_scopes": negated_scopes,
            "keyword_normal_scopes": normal_scopes,
            # Just the negated concept text per cue (no "cue: " prefix), used by
            # the extractor to negate only matches whose phrase overlaps a scope
            # (assessment defect D1).
            "negated_scope_texts": negated_scope_texts,
        }

        if is_negated:
            return AssertionStatus.NEGATED, assertion_details
        elif is_normal:
            return AssertionStatus.NORMAL, assertion_details
        else:
            return AssertionStatus.AFFIRMED, assertion_details

    def _load_context_rules(self, lang: str) -> list[ConTextRule] | None:
        """
        Load ConText rules for the given language.

        Tries to load ConText rules from context_rules_{lang}.json first,
        then falls back to English if not available.

        Args:
            lang: Language code (e.g., 'de', 'en', 'es', 'fr', 'nl')

        Returns:
            List of ConTextRule objects or None if no ConText rules available
        """
        norm_lang = normalize_language_code(lang)
        compiled = _load_compiled_context_rules(norm_lang)
        self._compiled_rules_cache[norm_lang] = compiled
        return list(compiled.rules) if compiled is not None else None

    def _load_normality_cues(self, lang: str) -> tuple[tuple[str, str], ...]:
        """Load and pre-normalize normality cues for ``lang``."""
        norm_lang = normalize_language_code(lang)
        user_config_main = load_user_config()
        language_resources_section = user_config_main.get("language_resources", {})
        normality_cues_resources = load_language_resource(
            default_resource_filename="normality_cues.json",
            config_key_for_custom_file="normality_cues_file",
            language_resources_config_section=language_resources_section,
        )
        lang_normality_cues = normality_cues_resources.get(
            norm_lang, normality_cues_resources.get("en", [])
        )
        return tuple(
            (stripped, stripped.lower())
            for cue in lang_normality_cues
            if (stripped := cue.strip())
        )

    def _detect_negation_normality_keyword(
        self, chunk: str, lang: str = "en"
    ) -> tuple[bool, bool, list[str], list[str], list[str]]:
        """
        Detect negation and normality using ConText-aware keyword rules.

        This method uses ConText rules with direction awareness (FORWARD, BACKWARD,
        BIDIRECTIONAL) to detect negation and normality.

        Args:
            chunk: Text to analyze
            lang: Language code (e.g., 'de', 'en', 'es', 'fr', 'nl')

        Returns:
            Tuple of (is_negated, is_normal, negated_scopes, normal_scopes,
            negated_scope_texts). ``negated_scope_texts`` holds the scoped
            concept text per negation cue (no "cue: " prefix).
        """
        if not chunk:
            return False, False, [], [], []

        norm_lang = normalize_language_code(lang)
        text_lower = _same_length_lower(chunk)

        # Get ConText rules for the requested language (with caching)
        if norm_lang not in self._context_rules_cache:
            self._context_rules_cache[norm_lang] = self._load_context_rules(norm_lang)

        context_rules = self._context_rules_cache[norm_lang]
        compiled_rules = self._compiled_rules_cache.get(norm_lang)

        if not context_rules:
            logger.warning(
                "No ConText rules found for language '%s', keyword detection disabled",
                _sanitize(norm_lang),
            )
            return False, False, [], [], []

        # Use ConText rules with direction awareness
        return self._detect_with_context_rules(
            text_lower,
            context_rules,
            chunk,
            norm_lang,
            compiled_rules=compiled_rules,
        )

    def _detect_with_context_rules(
        self,
        text_lower: str,
        rules: list[ConTextRule],
        original_text: str,
        lang: str = "en",
        compiled_rules: _CompiledContextRules | None = None,
    ) -> tuple[bool, bool, list[str], list[str], list[str]]:
        """
        Detect negation/normality using ConText rules with direction awareness.

        Uses ConText rules for negation detection and legacy normality_cues.json
        for normality detection (since normality is not part of ConText standard).

        Args:
            text_lower: Lowercased text to analyze
            rules: List of ConTextRule objects
            original_text: Original text (for scope attribution)
            lang: Language code for normality detection fallback
            compiled_rules: Optional precompiled ConText rules matching ``rules``

        Returns:
            Tuple of (is_negated, is_normal, negated_scopes, normal_scopes,
            negated_scope_texts).
        """
        negated_scopes: list[str] = []
        negated_scope_texts: list[str] = []
        normal_scopes: list[str] = []
        is_negated = False
        is_normal = False

        compiled = (
            compiled_rules
            if compiled_rules is not None
            else _compile_context_rules(rules)
        )

        # First pass: Check for PSEUDO rules (false positives)
        # Track text spans matched by PSEUDO rules to prevent shorter overlapping matches
        pseudo_spans = _uninvolved_cue_spans(original_text, lang)
        for rule, cue_lower in compiled.pseudo_cues:
            for cue_index, cue_end in _iter_cue_spans(text_lower, cue_lower):
                pseudo_spans.append((cue_index, cue_end))
                logger.debug(
                    "PSEUDO rule matched at %s-%s: '%s' - skipping",
                    cue_index,
                    cue_end,
                    _sanitize(rule.literal),
                )

        # Second pass: Find all TERMINATE trigger positions (scope boundaries)
        terminate_positions: list[tuple[int, int]] = []
        for rule, cue_lower in compiled.terminate_cues:
            for cue_index, cue_end in _iter_cue_spans(text_lower, cue_lower):
                terminate_positions.append((cue_index, cue_end))
                logger.debug(
                    "TERMINATE rule matched at %s-%s: '%s'",
                    cue_index,
                    cue_end,
                    _sanitize(rule.literal),
                )

        # Third pass: Process NEGATED_EXISTENCE and other categories.
        # Match longer cues first and skip overlapping negation cue spans so
        # overlapping rules (e.g. "were ruled out" vs "ruled out", or "n'a pas"
        # vs "pas de") do not emit duplicate negated scope texts (#126).
        matched_negation_spans: list[tuple[int, int]] = []
        for rule, cue_lower in compiled.active_cues:
            for cue_index, cue_end in _iter_rule_spans(text_lower, rule, cue_lower):
                overlaps_pseudo = False
                for pseudo_start, pseudo_end in pseudo_spans:
                    # Check for any overlap: cue starts before pseudo ends AND cue ends after pseudo starts
                    if cue_index < pseudo_end and cue_end > pseudo_start:
                        overlaps_pseudo = True
                        logger.debug(
                            "Skipping '%s' at %s-%s - overlaps with PSEUDO span %s-%s",
                            _sanitize(rule.literal),
                            cue_index,
                            cue_end,
                            pseudo_start,
                            pseudo_end,
                        )
                        break

                if overlaps_pseudo:
                    continue

                if rule.category == TriggerCategory.NEGATED_EXISTENCE and any(
                    cue_index < neg_end and cue_end > neg_start
                    for neg_start, neg_end in matched_negation_spans
                ):
                    logger.debug(
                        "Skipping '%s' at %s-%s - overlaps with matched negation cue",
                        _sanitize(rule.literal),
                        cue_index,
                        cue_end,
                    )
                    continue

                # Found a match - extract scope based on direction with TERMINATE boundaries
                scope_text = _extract_rule_scope(
                    text_lower,
                    (cue_index, cue_end),
                    rule,
                    cue_lower,
                    terminate_positions,
                    lang,
                )

                if scope_text:
                    # Categorize by TriggerCategory
                    if rule.category == TriggerCategory.NEGATED_EXISTENCE:
                        matched_negation_spans.append((cue_index, cue_end))
                        negated_scopes.append(f"{rule.literal}: {scope_text}")
                        negated_scope_texts.append(scope_text)
                        is_negated = True
                    # Note: Normality detection not part of ConText standard
                    # Add support for other categories (POSSIBLE_EXISTENCE, etc.) in future

        # Mask PSEUDO spans (e.g. "normal pressure", "clear cell") before normality check
        searchable_text = text_lower
        for pseudo_start, pseudo_end in pseudo_spans:
            searchable_text = (
                searchable_text[:pseudo_start]
                + " " * (pseudo_end - pseudo_start)
                + searchable_text[pseudo_end:]
            )

        # ConText doesn't define "normality" - use legacy normality detection
        is_normal, normal_scopes = self._detect_normality_legacy(searchable_text, lang)

        return is_negated, is_normal, negated_scopes, normal_scopes, negated_scope_texts

    def _extract_scope(
        self,
        text_lower: str,
        cue_index: int,
        cue_lower: str,
        direction: Direction,
        terminate_positions: list[tuple[int, int]] | None = None,
        language: str = "en",
        cue_end: int | None = None,
    ) -> str:
        """Extract scope text based on ConText rule direction with TERMINATE boundaries."""
        return _extract_context_scope(
            text_lower,
            cue_index,
            cue_lower,
            direction,
            terminate_positions,
            language,
            cue_end,
        )

    def _detect_normality_legacy(
        self, text_lower: str, lang: str
    ) -> tuple[bool, list[str]]:
        """
        Legacy normality detection using normality_cues.json.

        This is kept separate since "normality" is not part of the ConText standard
        but is a Phentrieve-specific feature.

        Args:
            text_lower: Lowercased text to analyze
            lang: Language code

        Returns:
            Tuple of (is_normal, normal_scopes)
        """
        norm_lang = normalize_language_code(lang)
        lang_normality_cues = self._normality_cues_cache.get(norm_lang)
        if lang_normality_cues is None:
            lang_normality_cues = self._load_normality_cues(norm_lang)
            self._normality_cues_cache[norm_lang] = lang_normality_cues

        normal_scopes = []
        is_normal = False

        for cue_stripped, cue_lower in lang_normality_cues:
            span = _find_normality_cue(text_lower, cue_lower)

            if span is not None:
                cue_index, cue_end = span
                # Get words around the cue (simple window approach)
                start_idx = max(0, cue_index - 30)
                end_idx = min(len(text_lower), cue_end + 30)
                context = text_lower[start_idx:end_idx]

                normal_scopes.append(f"{cue_stripped}: {context}")
                is_normal = True

        return is_normal, normal_scopes


class DependencyAssertionDetector(AssertionDetector):
    """
    Assertion detector using dependency parsing.

    This detector uses spaCy's dependency parsing to analyze
    relationships between negation/normality cues and concepts.
    """

    def __init__(self, language: str = "en", **kwargs):
        """
        Initialize the DependencyAssertionDetector.

        Args:
            language: ISO language code ('en', 'de', etc.)
            **kwargs: Additional configuration parameters
        """
        super().__init__(language, **kwargs)
        # Check if spaCy model is available
        nlp = get_spacy_model(self.language)
        if nlp is None:
            raise RuntimeError(
                f"spaCy model for language '{self.language}' is not available. "
                "Please install the required spaCy model (e.g., 'python -m spacy download en_core_web_sm' for English)."
            )
        # Cache negation and normality cues (and precomputed lookup structures) per language
        self._negation_cues_cache: dict[str, list[str]] = {}
        self._normality_cues_cache: dict[str, list[str]] = {}
        self._single_token_neg_cues_cache: dict[str, frozenset[str]] = {}
        self._has_german_kein_cache: dict[str, bool] = {}
        self._single_token_norm_cues_cache: dict[str, frozenset[str]] = {}
        self._multi_token_norm_cues_cache: dict[str, tuple[str, ...]] = {}
        # Pre-load cues for the configured language
        self._ensure_language_cues(self.language)

    def _ensure_language_cues(self, norm_lang: str) -> None:
        if norm_lang not in self._negation_cues_cache:
            neg_cues = self._load_negation_cues(norm_lang)
            self._negation_cues_cache[norm_lang] = neg_cues
            single_neg = frozenset(cue for cue in neg_cues if " " not in cue)
            self._single_token_neg_cues_cache[norm_lang] = single_neg
            self._has_german_kein_cache[norm_lang] = any(
                cue.startswith("kein") for cue in neg_cues
            )
        if norm_lang not in self._normality_cues_cache:
            norm_cues = self._load_normality_cues(norm_lang)
            self._normality_cues_cache[norm_lang] = norm_cues
            self._single_token_norm_cues_cache[norm_lang] = frozenset(
                cue.strip().lower()
                for cue in norm_cues
                if len(cue.strip().split()) == 1
            )
            self._multi_token_norm_cues_cache[norm_lang] = tuple(
                cue.strip().lower() for cue in norm_cues if len(cue.strip().split()) > 1
            )

    def _load_negation_cues(self, lang: str) -> list[str]:
        """
        Load negation cues from ConText rules for the given language.

        Args:
            lang: Language code (e.g., 'de', 'en', 'es', 'fr', 'nl')

        Returns:
            List of negation cue strings (lowercase)
        """
        return list(load_context_cues(lang, "NEGATED_EXISTENCE"))

    def _load_normality_cues(self, lang: str) -> list[str]:
        """
        Load normality cues for the given language.

        Args:
            lang: Language code (e.g., 'de', 'en', 'es', 'fr', 'nl')

        Returns:
            List of normality cue strings (lowercase)
        """
        norm_lang = normalize_language_code(lang)
        user_config_main = load_user_config()
        language_resources_section = user_config_main.get("language_resources", {})

        normality_cues_resources = load_language_resource(
            default_resource_filename="normality_cues.json",
            config_key_for_custom_file="normality_cues_file",
            language_resources_config_section=language_resources_section,
        )
        return normality_cues_resources.get(
            norm_lang, normality_cues_resources.get("en", [])
        )

    def detect(self, text_chunk: str) -> tuple[AssertionStatus, dict[str, Any]]:
        """
        Detect assertion status using dependency parsing.

        Args:
            text_chunk: Text to analyze

        Returns:
            Tuple of (AssertionStatus, Dict with details)
        """
        # Get spaCy model for language
        nlp = get_spacy_model(self.language)
        if not nlp:
            return self._no_parser_result()
        return self.detect_doc(text_chunk, nlp(text_chunk) if text_chunk else None)

    def detect_batch(
        self, text_chunks: list[str]
    ) -> list[tuple[AssertionStatus, dict[str, Any]]]:
        """
        Detect assertion status for several texts with one ``nlp.pipe`` call.

        Same results as ``detect`` on each text, but spaCy parses the texts in
        batches instead of one ``nlp()`` call per text (#410).
        """
        nlp = get_spacy_model(self.language)
        if not nlp:
            return [self._no_parser_result() for _ in text_chunks]
        docs = iter(
            list(nlp.pipe([text for text in text_chunks if text], batch_size=64))
        )
        return [
            self.detect_doc(text, next(docs) if text else None) for text in text_chunks
        ]

    @staticmethod
    def _no_parser_result() -> tuple[AssertionStatus, dict[str, Any]]:
        # If no model available, return AFFIRMED with empty details
        return AssertionStatus.AFFIRMED, {
            "dependency_negated_concepts": [],
            "dependency_normal_concepts": [],
            "dependency_parser": False,
        }

    def detect_doc(
        self, text_chunk: str, doc: spacy.tokens.Doc | None
    ) -> tuple[AssertionStatus, dict[str, Any]]:
        """
        Detect assertion status from an already parsed spaCy ``doc``.

        Args:
            text_chunk: Text that ``doc`` was parsed from
            doc: ``nlp(text_chunk)``, or None for an empty text

        Returns:
            Tuple of (AssertionStatus, Dict with details)
        """
        is_negated, is_normal, negated_concepts, normal_concepts = (
            self._detect_negation_normality_dependency(
                text_chunk, self.language, doc=doc
            )
        )

        assertion_details = {
            "dependency_negated_concepts": negated_concepts,
            "dependency_normal_concepts": normal_concepts,
            "dependency_parser": True,
        }

        if is_negated:
            return AssertionStatus.NEGATED, assertion_details
        elif is_normal:
            return AssertionStatus.NORMAL, assertion_details
        else:
            return AssertionStatus.AFFIRMED, assertion_details

    def _detect_negation_normality_dependency(
        self, chunk: str, lang: str = "en", doc: spacy.tokens.Doc | None = None
    ) -> tuple[bool, bool, list[str], list[str]]:
        """
        Detect negation and normality using dependency parsing.

        Uses ConText rules for negation detection combined with spaCy dependency parsing.

        Args:
            chunk: Text to analyze
            lang: Language code
            doc: ``chunk`` already parsed by the ``lang`` model; parsed here if None

        Returns:
            Tuple of (is_negated, is_normal, negated_concepts, normal_concepts)
        """
        if not chunk:
            return False, False, [], []

        norm_lang = normalize_language_code(lang)
        nlp = get_spacy_model(norm_lang)
        if not nlp:
            return False, False, [], []

        if doc is None:
            doc = nlp(chunk)

        self._ensure_language_cues(norm_lang)
        lang_negation_cues = self._negation_cues_cache[norm_lang]
        single_token_neg_cues = self._single_token_neg_cues_cache[norm_lang]
        has_german_kein = self._has_german_kein_cache[norm_lang]
        single_token_norm_cues = self._single_token_norm_cues_cache[norm_lang]
        multi_token_norm_cues = self._multi_token_norm_cues_cache[norm_lang]

        if not lang_negation_cues:
            logger.warning(
                "No negation cues available for lang '%s', dependency detection disabled",
                _sanitize(norm_lang),
            )
            return False, False, [], []

        # Check for negation
        negated_concepts = []
        is_negated = False

        # Handle German negation directly with a text check first (more reliable for short phrases)
        chunk_lower = _same_length_lower(chunk)
        # "not ruled out" keeps a finding open, so nothing inside it counts as a cue
        pseudo_spans = pseudo_cue_spans(chunk, norm_lang)
        searchable_text = chunk_lower
        for start, end in pseudo_spans:
            searchable_text = (
                searchable_text[:start] + " " * (end - start) + searchable_text[end:]
            )
        # Use most common negation cues (first 5) for quick check - data-driven from ConText rules
        quick_check_cues = lang_negation_cues[:5]
        if norm_lang == "de" and any(
            _find_cue_span(searchable_text, neg_term) is not None
            for neg_term in quick_check_cues
        ):
            is_negated = True
            negated_concepts.append(
                f"German negation term found in: {_sanitize(chunk)}"
            )

        # Also check with spaCy's dependency parsing
        for token in doc:
            if any(start <= token.idx < end for start, end in pseudo_spans):
                continue

            # "no-reflow" / "non-ambulatory": a cue glued to a hyphen is a compound
            # prefix, not a negation (same rule as _is_cue_match)
            if (
                not token.whitespace_
                and token.i + 1 < len(doc)
                and doc[token.i + 1].text == "-"
            ):
                continue
            # "follow-no": the cue ends a compound
            if re.search(r"\w-$", chunk_lower[: token.idx][-2:]):
                continue

            token_text = token.text.lower()
            is_negation_term = (
                (
                    norm_lang == "de"
                    and has_german_kein
                    and token_text.startswith("kein")
                )
                or token_text in single_token_neg_cues
                or token.lemma_.lower() in single_token_neg_cues
            )

            if is_negation_term or token.dep_ == "neg":
                # Found a negation term, follow the dependency chain
                scope = self._get_negation_scope(token)
                if scope:
                    negated_concepts.append(scope)
                    is_negated = True

        # The token loop cannot see phrases such as "ruled out" or "negative for".
        # Require a non-empty directional ConText scope (respecting TERMINATE triggers).
        compiled_rules = _load_compiled_context_rules(norm_lang)
        if compiled_rules is not None and compiled_rules.multi_word_negation_cues:
            terminate_positions: list[tuple[int, int]] | None = None
            for rule, neg_cue in compiled_rules.multi_word_negation_cues:
                for cue_index, cue_end in _iter_rule_spans(
                    searchable_text, rule, neg_cue
                ):
                    if terminate_positions is None:
                        terminate_positions = [
                            span
                            for _term_rule, term_cue in compiled_rules.terminate_cues
                            for span in _iter_cue_spans(searchable_text, term_cue)
                        ]
                    scope_text = _extract_rule_scope(
                        searchable_text,
                        (cue_index, cue_end),
                        rule,
                        neg_cue,
                        terminate_positions,
                        norm_lang,
                    )
                    if scope_text:
                        negated_concepts.append(f"{neg_cue}: {scope_text}")
                        is_negated = True
                        break

        # Check for normality
        normal_concepts = []
        is_normal = False

        # Resources already loaded at top of function (performance fix)
        for token in doc:
            if any(start <= token.idx < end for start, end in pseudo_spans):
                continue
            token_text = token.text.lower()
            if (
                token_text in single_token_norm_cues
                or token.lemma_.lower() in single_token_norm_cues
            ) and not is_emphasis(searchable_text, token.idx):
                scope = self._get_normality_scope(token)
                if scope:
                    normal_concepts.append(scope)
                    is_normal = True

        # Check multi-token normality expressions once per chunk with word boundaries
        for norm_cue in multi_token_norm_cues:
            span = _find_cue_span(searchable_text, norm_cue)
            if span is not None:
                start_idx = max(0, span[0] - 30)
                end_idx = min(len(chunk), span[1] + 30)
                normal_concepts.append(chunk[start_idx:end_idx].strip())
                is_normal = True

        return is_negated, is_normal, negated_concepts, normal_concepts

    def _get_negation_scope(self, token) -> str:
        """
        Get the scope of a negation token.

        Follows dependency relations to find what's being negated.

        Args:
            token: The negation token

        Returns:
            String describing the negation scope
        """
        # For a negation token, find what it's negating
        if token.dep_ == "neg":
            # Negation is usually attached to a verb
            head = token.head

            # Find the subject and object of the negated verb if available
            subject = None
            obj = None

            for child in head.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subject = child
                elif child.dep_ in ("dobj", "pobj", "attr"):
                    obj = child

            if subject and obj:
                return f"{token.text} {head.text}: {subject.text} → {obj.text}"
            elif subject:
                return f"{token.text} {head.text}: {subject.text}"
            elif obj:
                return f"{token.text} {head.text}: {obj.text}"
            else:
                return f"{token.text} {head.text}"
        else:
            # For other negation terms like "absence", "without", etc.
            # Look for prepositional objects or direct objects
            for child in token.children:
                if child.dep_ in ("pobj", "dobj"):
                    return f"{token.text} → {child.text}"

            # Fallback - return the token with its head
            return f"{token.text} → {token.head.text}"

    def _get_normality_scope(self, token) -> str:
        """
        Get the scope of a normality token.

        Args:
            token: The normality token

        Returns:
            String describing the normality scope
        """
        # If token is an adjective, check what it's modifying
        if token.pos_ == "ADJ":
            head = token.head
            return f"{token.text} {head.text}"

        # If token is part of a prepositional phrase
        if token.dep_ == "pobj":
            prep = token.head  # The preposition
            if prep.dep_ == "prep":
                head = prep.head  # What the prep phrase is modifying
                return f"{prep.text} {token.text} ← {head.text}"

        # Check children for a "of" prepositional phrase
        for child in token.children:
            if child.dep_ == "prep" and child.text.lower() == "of":
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj":
                        return f"{token.text} {child.text} {grandchild.text}"

        # Fallback - simple context window
        doc = token.doc
        context_start = max(0, token.i - 2)
        context_end = min(len(doc), token.i + 5)
        return " ".join([t.text for t in doc[context_start:context_end]])


class CombinedAssertionDetector(AssertionDetector):
    """
    Assertion detector that combines keyword and dependency-based approaches.

    This detector can use different combination strategies to determine
    the final assertion status.
    """

    def __init__(
        self,
        language: str = "en",
        enable_keyword: bool = True,
        enable_dependency: bool = True,
        preference: str = "dependency",  # 'keyword', 'dependency', or 'any_negative'
        **kwargs,
    ):
        """
        Initialize the combined detector.

        Args:
            language: ISO language code
            enable_keyword: Whether to use keyword-based detection
            enable_dependency: Whether to use dependency-based detection
            preference: Strategy for combining results ('dependency', 'keyword', 'any_negative')
            **kwargs: Additional configuration parameters
        """
        super().__init__(language=language, **kwargs)
        self.enable_keyword = enable_keyword
        self.enable_dependency = enable_dependency
        self.preference = preference

        # Initialize sub-detectors
        self.keyword_detector = (
            KeywordAssertionDetector(language=self.language) if enable_keyword else None
        )
        self.dependency_detector = None
        if enable_dependency:
            try:
                self.dependency_detector = DependencyAssertionDetector(
                    language=self.language
                )
            except RuntimeError:
                logger.warning(
                    "Dependency-based assertion detection disabled for language '%s' due to missing spaCy model.",
                    _sanitize(self.language),
                )

    def detect(self, text_chunk: str) -> tuple[AssertionStatus, dict[str, Any]]:
        """
        Detect assertion status using multiple strategies.

        Args:
            text_chunk: Text to analyze

        Returns:
            Tuple of (AssertionStatus, Dict with details)
        """
        if not text_chunk.strip():
            return AssertionStatus.AFFIRMED, {"empty_input": True}

        # Initialize results
        keyword_status = None
        keyword_details: dict[str, Any] = {}
        dependency_status = None
        dependency_details: dict[str, Any] = {}

        # Run enabled detectors
        if self.enable_keyword and self.keyword_detector:
            keyword_status, keyword_details = self.keyword_detector.detect(text_chunk)

        if self.enable_dependency and self.dependency_detector:
            dependency_status, dependency_details = self.dependency_detector.detect(
                text_chunk
            )

        return self._combine(
            keyword_status, keyword_details, dependency_status, dependency_details
        )

    def detect_batch(
        self, text_chunks: list[str]
    ) -> list[tuple[AssertionStatus, dict[str, Any]]]:
        """
        Detect assertion status for several texts.

        Same results as ``detect`` on each text; the dependency detector parses
        all non-empty texts in one batched spaCy call (#410).
        """
        non_empty = [text for text in text_chunks if text.strip()]
        dependency_results: list[tuple[AssertionStatus, dict[str, Any]]] = []
        if self.enable_dependency and self.dependency_detector:
            dependency_results = self.dependency_detector.detect_batch(non_empty)
        dependency_iter = iter(dependency_results)

        results: list[tuple[AssertionStatus, dict[str, Any]]] = []
        for text_chunk in text_chunks:
            if not text_chunk.strip():
                results.append((AssertionStatus.AFFIRMED, {"empty_input": True}))
                continue

            keyword_status = None
            keyword_details: dict[str, Any] = {}
            dependency_status = None
            dependency_details: dict[str, Any] = {}
            if self.enable_keyword and self.keyword_detector:
                keyword_status, keyword_details = self.keyword_detector.detect(
                    text_chunk
                )
            if self.enable_dependency and self.dependency_detector:
                dependency_status, dependency_details = next(dependency_iter)
            results.append(
                self._combine(
                    keyword_status,
                    keyword_details,
                    dependency_status,
                    dependency_details,
                )
            )
        return results

    def _combine(
        self,
        keyword_status: AssertionStatus | None,
        keyword_details: dict[str, Any],
        dependency_status: AssertionStatus | None,
        dependency_details: dict[str, Any],
    ) -> tuple[AssertionStatus, dict[str, Any]]:
        """Combine the sub-detector results according to the preference."""
        # Combine the results according to strategy
        combined_details = {
            **keyword_details,
            **dependency_details,
            "keyword_status": keyword_status.value if keyword_status else None,
            "dependency_status": dependency_status.value if dependency_status else None,
            "dependency_parser": self.dependency_detector is not None,
            "combination_strategy": self.preference,
        }

        final_status = self._choose_result_by_preference(
            keyword_status, dependency_status
        )

        combined_details["final_status"] = final_status.value
        return final_status, combined_details

    def _choose_result_by_preference(
        self,
        keyword_result: AssertionStatus | None,
        dependency_result: AssertionStatus | None,
    ) -> AssertionStatus:
        """
        Select the final assertion status according to the configured preference.
        """
        if self.preference == "keyword":
            return keyword_result or dependency_result or AssertionStatus.AFFIRMED

        if self.preference == "dependency":
            return dependency_result or keyword_result or AssertionStatus.AFFIRMED

        if self.preference == "any_negative":
            for priority in (
                AssertionStatus.NEGATED,
                AssertionStatus.UNCERTAIN,
                AssertionStatus.NORMAL,
            ):
                if priority in (dependency_result, keyword_result):
                    return priority
            return dependency_result or keyword_result or AssertionStatus.AFFIRMED

        return dependency_result or keyword_result or AssertionStatus.AFFIRMED
