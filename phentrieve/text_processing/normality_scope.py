"""Keep a normality word away from the abnormal finding next to it.

"Normal height with severe microcephaly" is one chunk for the chunkers, and a
chunk has one status, so "normal" used to rule out the microcephaly as well.
"""

import re
from collections.abc import Sequence
from functools import lru_cache

from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.family_context import is_generic_person
from phentrieve.text_processing.resource_loader import load_language_resource
from phentrieve.utils import load_user_config, normalize_language_code

# Words that set a normal finding against, or next to, another finding.
_CONTRAST_MARKERS = {
    "en": "but|however|in spite of|despite|although|though|whereas|while|except for|apart from|"
    "other than|until|with",
    "de": "aber|jedoch|trotz|obwohl|w\u00e4hrend|bis auf|abgesehen von|au\u00dfer|mit|bei|bis",
    "fr": "mais|cependant|en d\u00e9pit de|en d\u00e9pit d'|malgr\u00e9|bien que|sauf|hormis|jusqu'\u00e0|chez|avec",
    "es": "pero|sin embargo|a pesar de|pese a|aunque|salvo|excepto|hasta|con",
    "nl": "maar|echter|ondanks|hoewel|behalve|tot|bij|met",
}
_AUXILIARIES = {
    "en": "has|had|have|is|was|are|were|shows|showed",
    "de": "hat|hatte|haben|ist|war|sind|waren|zeigt|zeigte",
    "fr": "a|avait|ont|est|\u00e9tait|montre",
    "es": "tiene|ten\u00eda|es|era|muestra",
    "nl": "heeft|had|hebben|is|was|toont",
}
# "clear" is a finding in "lungs clear" and an emphasis in "clear hypotonia".
_CLEAR_AS_EMPHASIS = re.compile(
    r"(?<!\w)clear(?=\s+(?!(?:to|on|in|at|of|and|or|with|but|bilaterally|throughout)\b)\w)"
)


# "No evidence of seizures with fever" is a negation, not a normal finding.
_NEGATION_LED_CUE = re.compile(r"(?:no|nev|kein|nicht)\b")


def load_normality_cues(language: str) -> tuple[str, ...]:
    """Normality cues of ``language`` that call something else normal, lowered."""
    resources = load_language_resource(
        default_resource_filename="normality_cues.json",
        config_key_for_custom_file="normality_cues_file",
        language_resources_config_section=load_user_config().get(
            "language_resources", {}
        ),
    )
    cues = resources.get(normalize_language_code(language), resources.get("en", []))
    lowered = (same_length_lower(cue.strip()) for cue in cues)
    return tuple(c for c in lowered if c and not _NEGATION_LED_CUE.match(c))


def is_emphasis(text_lower: str, start: int) -> bool:
    """True if the cue at ``start`` is "clear" in front of another word."""
    return _CLEAR_AS_EMPHASIS.match(text_lower, start) is not None


@lru_cache(maxsize=16)
def _patterns(
    language: str, cues: tuple[str, ...]
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    language = language if language in _CONTRAST_MARKERS else "en"
    # Single words may be inflected: "normalem EEG", "unauffaelliges MRT".
    cue_words = "|".join(
        r"\s+".join(map(re.escape, cue.split()))
        + ("" if " " in cue or not cue[-1].isalpha() else "(?:e[nmrs]?|s)?")
        for cue in sorted(cues, key=len, reverse=True)
    )
    return (
        re.compile(rf"(?<![\w-])(?:{cue_words or '(?!)'})(?![\w-])"),
        re.compile(rf"(?<!\w)(?:{_CONTRAST_MARKERS[language]})(?!\w)"),
        re.compile(rf"(?<!\w)(?:{_AUXILIARIES[language]})(?!\w)"),
    )


def _names_a_finding(text: str, language: str) -> bool:
    words = re.findall(r"[^\W\d_]{4,}", text)
    return any(not is_generic_person(word, language) for word in words)


def split_normality_contrast(
    chunk: str,
    cues: Sequence[str],
    language: str,
    postposed_negations: Sequence[int] = (),
) -> list[str]:
    """Split ``chunk`` where a normal finding meets one that is not called normal.

    "Seizures despite normal EEG" gives "Seizures" and "normal EEG". A chunk
    without a normality cue, or with nothing else in it, comes back unchanged.
    Every part is a substring of ``chunk``, in order.

    ``postposed_negations`` are the offsets of cues such as "was ruled out". One
    behind the first part negates that part ("Epilepsy with a normal EEG was
    ruled out"), so the chunk stays whole.
    """
    language = normalize_language_code(language)
    cue_pattern, marker_pattern, auxiliary_pattern = _patterns(language, tuple(cues))
    lowered = same_length_lower(chunk)

    def cue_in(start: int, end: int) -> re.Match[str] | None:
        for match in cue_pattern.finditer(lowered, start, end):
            if not is_emphasis(lowered, match.start()):
                return match
        return None

    if cue_in(0, len(chunk)) is None:
        return [chunk]

    # Stretches between the markers, with the marker left out.
    stretches: list[tuple[int, int]] = []
    start = 0
    for marker in marker_pattern.finditer(lowered):
        if lowered[start : marker.start()].strip():
            stretches.append((start, marker.start()))
        start = marker.end()
    stretches.append((start, len(chunk)))

    parts: list[tuple[int, int, bool]] = []
    for index, (start, end) in enumerate(stretches):
        cue = cue_in(start, end)
        # "with ataxia had a normal MRI": the clause after the marker goes on.
        if index and cue:
            auxiliary = auxiliary_pattern.search(lowered, start, cue.start())
            if (
                auxiliary
                and re.match(r"\s+\w", lowered[cue.end() : end])
                and _names_a_finding(lowered[start : auxiliary.start()], language)
            ):
                parts.append((start, auxiliary.start(), False))
                start = cue.start()
        parts.append((start, end, cue is not None))

    # Neighbours of one kind stay together, including the marker between them.
    merged: list[tuple[int, int, bool]] = []
    for start, end, is_normal in parts:
        nothing_new = not is_normal and not _names_a_finding(
            lowered[start:end], language
        )
        if merged and (merged[-1][2] == is_normal or nothing_new):
            merged[-1] = (merged[-1][0], end, merged[-1][2])
        else:
            merged.append((start, end, is_normal))
    if len(merged) > 1 and not merged[0][2]:
        first_start, first_end, _ = merged[0]
        if not _names_a_finding(lowered[first_start:first_end], language):
            merged[:2] = [(first_start, merged[1][1], merged[1][2])]
    if len(merged) < 2:
        return [chunk]
    if not merged[0][2] and any(at >= merged[1][0] for at in postposed_negations):
        return [chunk]
    return [chunk[s:e].strip(" ,;") for s, e, _ in merged]
