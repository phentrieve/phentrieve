"""Whose finding a query describes."""

from __future__ import annotations

import pytest

from phentrieve.retrieval.api_helpers import detect_query_experiencer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("language", [None, "auto", "en"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("her brother has no seizures", "family_history"),
        ("Her mother has seizures and ataxia", "family_history"),
        ("brother has scoliosis", "family_history"),
        ("scoliosis in her brother", "family_history"),
        ("family history of epilepsy", "family_history"),
        ("Her son has seizures", "family_history"),
        ("son with epilepsy", "family_history"),
        # Relatives who do not have the finding
        ("child of healthy parents with microcephaly", "proband"),
        ("lives with his mother and has ataxia", "proband"),
        ("Mother reports seizures", "proband"),
        ("Mother is healthy. The patient has seizures.", "proband"),
        ("seizures", "proband"),
        ("no seizures", "proband"),
        # The top match may belong to either person
        ("She has seizures and her brother has ataxia", "unknown"),
        ("Mother has asthma. Patient has seizures.", "unknown"),
    ],
)
def test_owner_of_an_english_query(text, language, expected):
    assert detect_query_experiencer(text, language) == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Bruder hat Skoliose", "de", "family_history"),
        ("Bruder hat Skoliose", None, "family_history"),
        ("Kind gesunder Eltern mit Mikrozephalie", None, "proband"),
        ("Son frère a une scoliose", None, "family_history"),
        # "son" is a possessive here, not a relative
        ("Son épilepsie est sévère depuis l'enfance", None, "proband"),
        # Too short to tell French from English
        ("son ataxie", None, "unknown"),
        ("son ataxie est sévère", "auto", "unknown"),
        ("son ataxie", "fr", "proband"),
        ("Su madre tiene epilepsia", None, "family_history"),
        ("Zijn broer heeft scoliose", None, "family_history"),
    ],
)
def test_owner_in_other_languages(text, language, expected):
    assert detect_query_experiencer(text, language) == expected
