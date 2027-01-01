"""Sentence mode splits a query by the rules of the language it is written in."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from phentrieve.retrieval import query_orchestrator
from phentrieve.retrieval.query_orchestrator import (
    orchestrate_query,
    process_query,
    segment_text,
)

pytestmark = pytest.mark.unit

GERMAN = "Krampfanfaelle seit dem 3. Lebensjahr. Der Patient hat ggf. Mikrozephalie."
GERMAN_SENTENCES = [
    "Krampfanfaelle seit dem 3. Lebensjahr.",
    "Der Patient hat ggf. Mikrozephalie.",
]


class _Retriever:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def query_batch(self, texts: list[str], **_: Any) -> list[dict[str, Any]]:
        self.texts = list(texts)
        return [self.query("") for _ in texts]

    def query(self, text: str, **_: Any) -> dict[str, Any]:
        return {"ids": [[]], "metadatas": [[]], "documents": [[]], "distances": [[]]}


def _sentences(language: str | None, text: str = GERMAN) -> list[str]:
    retriever = _Retriever()
    process_query(
        text,
        retriever,  # type: ignore[arg-type]
        sentence_mode=True,
        multi_vector=False,
        output_func=lambda *_: None,
        language=language,
    )
    return retriever.texts


@pytest.mark.parametrize("language", ["de", "auto", None])
def test_german_ordinals_and_abbreviations_do_not_split(language: str | None) -> None:
    assert _sentences(language) == GERMAN_SENTENCES


def test_english_text_still_splits() -> None:
    text = "Patient has seizures. Also has ataxia."
    assert _sentences("en", text) == ["Patient has seizures.", "Also has ataxia."]
    assert _sentences(None, text) == _sentences("en", text)


def test_language_without_rules_uses_english(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert segment_text("One. Two.", lang="pt") == segment_text(
            "One. Two.", lang="en"
        )
    assert "No sentence segmentation rules" in caplog.text


def test_interactive_query_passes_its_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_process_query(*_: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(query_orchestrator, "process_query", fake_process_query)
    for name in ("model", "retriever"):
        monkeypatch.setattr(query_orchestrator._interactive_state, name, object())
    orchestrate_query(
        query_text=GERMAN,
        interactive_mode=True,
        sentence_mode=True,
        query_assertion_language="de",
        output_func=lambda *_: None,
    )
    assert seen["language"] == "de"
