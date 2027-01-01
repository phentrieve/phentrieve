"""Sub-chunks get the status and the person of their own sentences.

A parent of several sentences has one status and one person, which are wrong for
some of its sentences. Context that a sentence cannot show by itself has to
survive the split, in both directions.
"""

from __future__ import annotations

from typing import Any

import pytest

from phentrieve.config import DEFAULT_ASSERTION_CONFIG
from phentrieve.retrieval.adaptive_rechunker import (
    AdaptiveRechunkingConfig,
    _create_sentence_pipeline,
    subdivide_parent_chunk,
)
from phentrieve.text_processing.pipeline import (
    FAMILY_EXPERIENCER,
    TextProcessingPipeline,
)

pytestmark = pytest.mark.unit

FAMILY = FAMILY_EXPERIENCER


def _parent(text: str, language: str = "en") -> dict[str, Any]:
    pipeline = TextProcessingPipeline(
        language, [{"type": "paragraph"}], dict(DEFAULT_ASSERTION_CONFIG)
    )
    (parent,) = pipeline.process(text, include_positions=True)
    return parent


def _children(
    parent: dict[str, Any], language: str = "en", **config: Any
) -> list[tuple[str, str, str | None]]:
    children = subdivide_parent_chunk(
        parent, language, AdaptiveRechunkingConfig(enabled=True, **config), depth=1
    )
    return [
        (
            child["text"],
            str(child["status"]),
            child["assertion_details"].get("experiencer"),
        )
        for child in children
    ]


def test_findings_next_to_negated_ones_are_not_negated() -> None:
    parent = _parent(
        "She denies headache. She has ataxia. No tremor. "
        "Kidney cysts were found on ultrasound."
    )
    assert str(parent["status"]) == "negated"
    assert _children(parent) == [
        ("She denies headache.", "negated", None),
        ("She has ataxia.", "affirmed", None),
        ("No tremor.", "negated", None),
        ("Kidney cysts were found on ultrasound.", "affirmed", None),
    ]


def test_sentences_with_the_same_status_stay_together_with_their_scopes() -> None:
    parent = _parent("No fever. No ataxia and no tremor. She has severe seizures.")
    children = subdivide_parent_chunk(parent, "en", AdaptiveRechunkingConfig(), depth=1)
    assert [c["text"] for c in children] == [
        "No fever. No ataxia and no tremor.",
        "She has severe seizures.",
    ]
    scopes = " ".join(children[0]["assertion_details"]["negated_scope_texts"])
    assert all(word in scopes for word in ("fever", "ataxia", "tremor"))


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        (
            "Family history: The father had diabetes and the sister had cleft "
            "palate. The proband shows ataxia and microcephaly.",
            "en",
            [FAMILY, None],
        ),
        ("She has ataxia. Her father had diabetes.", "en", [None, FAMILY]),
        ("The proband has ataxia. His father had diabetes.", "en", [None, FAMILY]),
        ("Der Vater hatte Diabetes. Der Patient hat Ataxie.", "de", [FAMILY, None]),
    ],
)
def test_relatives_and_patient_are_told_apart(
    text: str, language: str, expected: list[str | None]
) -> None:
    children = _children(_parent(text, language), language)
    assert [experiencer for *_, experiencer in children] == expected


def test_relative_stays_the_owner_after_the_split() -> None:
    parent = _parent("Family history: diabetes. Epilepsy. Cleft palate.")
    assert parent["assertion_details"]["experiencer"] == FAMILY
    children = _children(
        parent, max_sentences_per_subchunk=1, overlap_sentences=0, min_chunk_chars=1
    )
    assert [experiencer for *_, experiencer in children] == [FAMILY] * 3


def test_relative_named_before_the_parent_is_kept_until_the_patient() -> None:
    parent = {
        "text": "Epilepsy since youth. Cleft palate. The patient has ataxia.",
        "status": "affirmed",
        "assertion_details": {"experiencer": FAMILY},
    }
    assert [(text, exp) for text, _, exp in _children(parent)] == [
        ("Epilepsy since youth. Cleft palate.", FAMILY),
        ("The patient has ataxia.", None),
    ]


@pytest.mark.parametrize(
    "details",
    [
        {"negated_scope_texts": ["seizures or ataxia.", "tremor"]},
        {"negated_scope_texts": [], "propagated_negation": True},
    ],
)
def test_negation_from_before_the_parent_reaches_only_its_first_sentence(
    details: dict[str, Any],
) -> None:
    parent = {
        "text": "seizures or ataxia. Short stature was found. No tremor.",
        "status": "negated",
        "assertion_details": details,
    }
    assert [status for _, status, _ in _children(parent)] == [
        "negated",
        "affirmed",
        "negated",
    ]


def test_negation_later_in_the_parent_does_not_reach_back() -> None:
    parent = _parent("Seizures since birth. No fever or seizures today.")
    assert str(parent["status"]) == "negated"
    assert [status for _, status, _ in _children(parent)] == ["affirmed", "negated"]


def test_same_words_about_two_people_are_both_kept() -> None:
    parent = {
        "text": "Epilepsy. The patient has ataxia. Epilepsy.",
        "status": "affirmed",
        "assertion_details": {"experiencer": FAMILY},
    }
    assert [(text, exp) for text, _, exp in _children(parent, min_chunk_chars=1)] == [
        ("Epilepsy.", FAMILY),
        ("The patient has ataxia. Epilepsy.", None),
    ]


def test_disabled_assertion_detection_stays_disabled() -> None:
    children = subdivide_parent_chunk(
        {"text": "No fever was seen at all. She has severe ataxia.", "status": None},
        "en",
        AdaptiveRechunkingConfig(min_chunk_chars=5),
        depth=1,
        sentence_pipeline=_create_sentence_pipeline("en", {"disable": True}),
    )
    assert [str(child["status"]) for child in children] == ["affirmed"] * 2
    assert all(c["assertion_details"]["detection_disabled"] for c in children)
