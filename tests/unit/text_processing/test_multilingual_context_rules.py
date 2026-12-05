"""Unit tests for multilingual ConText negation/normality rules (#597)."""

from __future__ import annotations

import pytest

from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    KeywordAssertionDetector,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("fr", "Le patient n'a pas d'épilepsie."),
        ("fr", "Absence d'ataxie à l'examen."),
        ("fr", "Le patient nie toute douleur."),
        ("de", "Patient leidet unter keinem Fieber."),
        ("de", "Patient verneint Krampfanfälle."),
        ("es", "El paciente niega fiebre."),
        ("es", "La epilepsia fue descartada."),
    ],
)
def test_multilingual_negation_rules_detect_negated(lang: str, text: str) -> None:
    detector = KeywordAssertionDetector(language=lang)
    status, _ = detector.detect(text)
    assert status == AssertionStatus.NEGATED


def test_normality_cue_matches_before_punctuation() -> None:
    detector = KeywordAssertionDetector(language="en")
    status, _ = detector.detect("Lungs are clear.")
    assert status == AssertionStatus.NORMAL


@pytest.mark.parametrize(
    "text",
    [
        "La epilepsia no excluida.",
        "Los síndromes no excluidos.",
        "Anomalías no excluidas.",
    ],
)
def test_spanish_double_negative_pseudo_rules_stay_affirmed(text: str) -> None:
    detector = KeywordAssertionDetector(language="es")
    status, _ = detector.detect(text)
    assert status == AssertionStatus.AFFIRMED


def test_is_cue_match_handles_empty_cue_safely() -> None:
    from phentrieve.text_processing.assertion_detection import _is_cue_match

    assert _is_cue_match("no fever", "", 0) is False
