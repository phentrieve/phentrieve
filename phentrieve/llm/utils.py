from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any


def token_sort_similarity(left: str, right: str) -> float:
    left_tokens = sorted(left.split())
    right_tokens = sorted(right.split())
    return (
        SequenceMatcher(
            None,
            " ".join(left_tokens),
            " ".join(right_tokens),
        ).ratio()
        * 100.0
    )


def parse_assertion(assertion_str: str | Any) -> Any:
    """Parse an assertion string into the canonical AssertionStatus enum."""
    from phentrieve.llm.types import AssertionStatus

    if isinstance(assertion_str, AssertionStatus):
        return assertion_str

    normalized = str(assertion_str).lower().strip()
    if normalized in {"negated", "negative", "absent", "excluded", "no", "denied"}:
        return AssertionStatus.NEGATED
    if normalized in {"uncertain", "possible", "suspected", "probable"}:
        return AssertionStatus.UNCERTAIN
    return AssertionStatus.PRESENT
