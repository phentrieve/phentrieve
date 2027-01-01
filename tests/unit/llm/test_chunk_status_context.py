"""The status of a chunk follows its own sentence, not the text before it."""

from __future__ import annotations

import pytest

from phentrieve.llm.preprocessing import (
    _status_with_left_context,
    build_grounded_chunks_from_text_pipeline,
)
from phentrieve.text_processing.assertion_detection import KeywordAssertionDetector

pytestmark = pytest.mark.unit


_KEYWORDS_ONLY = {"enable_keyword": True, "enable_dependency": False}


def _statuses(
    text: str, language: str = "en", *, assertion_config: dict = _KEYWORDS_ONLY
) -> dict[str, str]:
    chunks = build_grounded_chunks_from_text_pipeline(
        text=text,
        language=language,
        chunking_pipeline_config=[
            {"type": "paragraph"},
            {"type": "sentence"},
            {"type": "fine_grained_punctuation"},
        ],
        assertion_config=assertion_config,
        retrieval_model_name="unused",
        sbert_model_for_semantic_chunking=object(),
    )
    return {chunk.text: chunk.status for chunk in chunks}


def _status_of(finding: str, text: str, language: str = "en") -> str:
    """Status of a chunk that is only ``finding``, detected as affirmed alone."""
    start = text.index(finding)
    return _status_with_left_context(
        text=text,
        chunk={
            "status": "affirmed",
            "text": finding,
            "start_char": start,
            "end_char": start + len(finding),
        },
        assertion_detector=KeywordAssertionDetector(language=language),
        language=language,
    )


@pytest.mark.parametrize(
    ("text", "language", "affirmed"),
    [
        (
            "The patient has no ataxia. She was once hypotonic. She has scoliosis.",
            "en",
            ["She was once hypotonic.", "She has scoliosis."],
        ),
        ("No ataxia\nScoliosis\nHypotonia", "en", ["Scoliosis", "Hypotonia"]),
        ("Denies seizures; has scoliosis.", "en", ["has scoliosis."]),
        ("Keine Ataxie. Skoliose. Hypotonie.", "de", ["Skoliose.", "Hypotonie."]),
        ("No ataxia, but has scoliosis.", "en", ["but has scoliosis."]),
        ("Normal vision, ataxia. Hypotonia.", "en", ["ataxia.", "Hypotonia."]),
    ],
)
def test_earlier_text_does_not_change_the_status(text, language, affirmed) -> None:
    statuses = _statuses(text, language)

    assert [chunk for chunk, status in statuses.items() if status == "affirmed"] == (
        affirmed
    )
    assert len(statuses) > len(affirmed)


@pytest.mark.parametrize(
    ("finding", "text", "language"),
    [
        ("ataxia", "There was no evidence of ataxia.", "en"),
        ("ataxia", "She walks well. There was no evidence of ataxia.", "en"),
        ("ataxia", "She was tired, but showed no signs of ataxia.", "en"),
        ("ataxia", "No signs seen by Dr. Smith of ataxia.", "en"),
        ("ataxia", "No signs since 2.5 years of ataxia.", "en"),
        ("Ataxie", "Es besteht kein Hinweis auf eine Ataxie.", "de"),
    ],
)
def test_a_negation_of_the_same_sentence_still_applies(finding, text, language) -> None:
    assert _status_of(finding, text, language) == "negated"


def test_a_negation_reaches_over_a_hard_wrapped_line() -> None:
    statuses = _statuses(
        "She was examined in the clinic, and there was no evidence of\n"
        "ataxia, tremor, or dystonia. Scoliosis was seen."
    )

    assert list(statuses.values()) == ["affirmed", *["negated"] * 3, "affirmed"]


def test_chunks_are_built_with_assertion_detection_disabled() -> None:
    statuses = _statuses("No ataxia, tremor.", assertion_config={"disable": True})

    assert len(statuses) == 2
    assert "negated" not in statuses.values()
