from __future__ import annotations

from phentrieve.llm.types import AssertionStatus
from phentrieve.llm.utils import (
    parse_assertion,
    token_sort_similarity,
)


def test_token_sort_similarity_ignores_word_order() -> None:
    assert token_sort_similarity("frequent falls", "falls frequent") == 100.0


def test_parse_assertion_maps_synonyms_to_canonical_status() -> None:
    assert parse_assertion("negative") == AssertionStatus.NEGATED
    assert parse_assertion("possible") == AssertionStatus.UNCERTAIN
    assert parse_assertion("present") == AssertionStatus.PRESENT
