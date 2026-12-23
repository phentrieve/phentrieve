"""Form-style findings: "Seizures: no", "Krampfanfaelle: nein", "Epilepsy? No."

The chunkers split such a line at its separator, so the finding loses its answer.
"""

import re
from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.utils import normalize_language_code

# "absent" is left out: "Reflexes: absent" names a finding, not its exclusion.
_NEGATIVE_ANSWERS = {
    "en": "no|none|denied|denies|negative|nil|never|not present|not observed",
    "de": "nein|kein|keine|keiner|verneint|negativ|nicht vorhanden",
    "fr": "non|aucun|aucune|n\u00e9gatif|n\u00e9gative|ni\u00e9|ni\u00e9e",
    "es": "no|ninguno|ninguna|negativo|negativa|negado|negada|niega",
    "nl": "nee|neen|geen|negatief|ontkend|ontkent",
}
_POSITIVE_ANSWERS = {
    "en": "yes|present|positive|confirmed",
    "de": "ja|vorhanden|positiv|bekannt",
    "fr": "oui|pr\u00e9sent|pr\u00e9sente|positif|positive",
    "es": "s\u00ed|si|presente|positivo|positiva",
    "nl": "ja|aanwezig|positief",
}


# Labels that name a finding only as the subject of something else.
_NOT_A_FINDING = re.compile(
    r"\b(?:treat|therap|medi[ck]|drug|surg|operat|respon|change|progress|test|"
    r"screen|genet|behand|\u00e4nderung|ansprechen|antwort|trait|chirurg|r\u00e9pon|"
    r"trata|cirug|respue|cambio)"
)
# "keine Auffaelligkeiten Gehoer: normal": the determiner belongs to what follows.
_DETERMINERS = frozenset("kein keine keiner aucun aucune ninguno ninguna geen".split())


class FormAnswer(NamedTuple):
    """One "label: answer" pair; offsets are exclusive at the end."""

    label_start: int
    label_end: int
    answer_start: int
    answer_end: int
    is_negative: bool
    # False if the answer is about something else: "Medication for epilepsy: none"
    is_about_finding: bool


@lru_cache(maxsize=8)
def _form_pattern(language: str) -> re.Pattern[str]:
    if language not in _NEGATIVE_ANSWERS:
        language = "en"
    return re.compile(
        # The label is one clause on one line, up to the separator.
        r"(?<![^\W_])(?P<label>[^\W\d_][^\r\n\t.,;:?!]{1,79}?)"
        r"(?:[^\S\r\n]*[:?][^\S\r\n]*|[^\S\r\n]+[-\u2013][^\S\r\n]+)"
        rf"(?:(?P<no>{_NEGATIVE_ANSWERS[language]})|{_POSITIVE_ANSWERS[language]})"
        # The answer stands alone: "no change" and "none since 2019" are text.
        r"(?=[^\S\r\n]*(?:$|[\r\n.,;()])"
        # Or the next label follows on the same line: "Fever: no Cough: yes".
        r"|[^\S\r\n]+(?P<next>[^\s:?]+)(?:[^\S\r\n]+[^\s:?]+){0,3}[^\S\r\n]*[:?](?:\s|$))"
    )


def find_form_answers(text: str, language: str) -> Iterator[FormAnswer]:
    """Yield every "label: yes/no" pair of ``text``."""
    pattern = _form_pattern(normalize_language_code(language))
    for match in pattern.finditer(same_length_lower(text)):
        if match.group("next") and (
            match.group("no") in _DETERMINERS or not text[match.start("next")].isupper()
        ):
            continue
        yield FormAnswer(
            match.start("label"),
            match.end("label"),
            match.end("label"),
            match.end(),
            match.group("no") is not None,
            _NOT_A_FINDING.search(match.group("label")) is None,
        )
