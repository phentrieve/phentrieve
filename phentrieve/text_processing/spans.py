"""Text span with position tracking for chunk localization.

This module provides the TextSpan dataclass for tracking character positions
of text chunks within their source document, enabling text highlighting and
benchmark comparisons with position-annotated datasets like PhenoBERT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Immutable text span with document position.

    Represents a substring of text along with its character positions
    in the source document. Positions follow Python slice conventions:
    start_char is inclusive, end_char is exclusive.

    Attributes:
        text: The text content of the span
        start_char: Start position in document (0-indexed, inclusive)
        end_char: End position in document (exclusive, like Python slicing)

    Example:
        >>> span = TextSpan("hello", start_char=0, end_char=5)
        >>> doc = "hello world"
        >>> doc[span.start_char:span.end_char]
        'hello'
    """

    text: str
    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        """Validate span positions."""
        if self.start_char < 0:
            raise ValueError(f"start_char must be >= 0, got {self.start_char}")
        if self.end_char < self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be >= start_char ({self.start_char})"
            )

    def __str__(self) -> str:
        """Return the text content."""
        return self.text

    def __len__(self) -> int:
        """Return length of text content."""
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


def _has_word_boundaries(haystack: str, start: int, end: int) -> bool:
    """Return True if ``haystack[start:end]`` does not split an alphanumeric word."""
    if start > 0 and haystack[start - 1].isalnum() and haystack[start].isalnum():
        return False
    if end < len(haystack) and haystack[end - 1].isalnum() and haystack[end].isalnum():
        return False
    return True


def find_span_in_text(
    needle: str,
    haystack: str,
    search_start: int = 0,
) -> TextSpan | None:
    """Find text in document and return its position as a TextSpan.

    Returns the earliest word-bounded match at or after ``search_start``. Any
    whitespace run matches any other, because chunkers collapse whitespace: an
    exact match further on is a repetition, not this occurrence. Tokens must be
    separated by whitespace only, so a match never stretches across unrelated
    text. The earliest match inside a longer word is the fallback when no
    word-bounded match exists; French elisions and punctuation are boundaries.

    Args:
        needle: The text to find
        haystack: The document to search in
        search_start: Position to start searching from (for handling duplicates)

    Returns:
        TextSpan with position if found, None otherwise

    Example:
        >>> span = find_span_in_text("world", "hello world")
        >>> span.start_char, span.end_char
        (6, 11)
    """
    if not needle or not haystack:
        return None

    tokens = needle.split()
    if not tokens:
        return None

    first_unbounded: tuple[int, int] | None = None
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
    match = pattern.search(haystack, search_start)
    while match:
        start_char, end_char = match.span()
        if _has_word_boundaries(haystack, start_char, end_char):
            return TextSpan(
                text=haystack[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
            )
        if first_unbounded is None:
            first_unbounded = (start_char, end_char)
        match = pattern.search(haystack, start_char + 1)

    if first_unbounded is not None:
        start_char, end_char = first_unbounded
        return TextSpan(
            text=haystack[start_char:end_char],
            start_char=start_char,
            end_char=end_char,
        )

    return None
