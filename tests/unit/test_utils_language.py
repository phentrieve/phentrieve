"""Unit tests for language resolution and deterministic language detection (#560)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from phentrieve.cli import app
from phentrieve.utils import (
    detect_language,
    normalize_language_code,
    resolve_language,
)

pytestmark = pytest.mark.unit

GERMAN_TEXT = (
    "Der Patient zeigt rezidivierende Krampfanfaelle und Entwicklungsverzoegerung."
)
ENGLISH_TEXT = "The patient presents with recurrent seizures and developmental delay."


class TestResolveLanguage:
    @pytest.mark.parametrize(
        "raw_language", [None, "", "   ", "auto", "AUTO", " Auto "]
    )
    def test_auto_and_empty_values_detect_language(
        self, raw_language: str | None
    ) -> None:
        assert resolve_language(raw_language, GERMAN_TEXT) == "de"
        assert resolve_language(raw_language, ENGLISH_TEXT) == "en"

    @pytest.mark.parametrize(
        ("raw_language", "expected"),
        [
            ("de", "de"),
            ("DE", "de"),
            (" fr ", "fr"),
            ("en-US", "en"),
            ("de_DE", "de"),
            (" FR-ca ", "fr"),
        ],
    )
    def test_explicit_language_is_normalized_without_detection(
        self, raw_language: str, expected: str
    ) -> None:
        assert resolve_language(raw_language, GERMAN_TEXT) == expected

    def test_short_text_with_auto_uses_default_lang(self) -> None:
        assert resolve_language("auto", "short", default_lang="de") == "de"
        assert resolve_language(None, "short", default_lang="en") == "en"


class TestNormalizeLanguageCode:
    @pytest.mark.parametrize(
        ("raw", "default", "expected"),
        [
            ("en-US", "en", "en"),
            ("de_DE", "en", "de"),
            (" FR ", "en", "fr"),
            ("es-419", "en", "es"),
            (None, "en", "en"),
            ("", "de", "de"),
            ("   ", "", ""),
        ],
    )
    def test_normalize_language_code(
        self, raw: str | None, default: str, expected: str
    ) -> None:
        assert normalize_language_code(raw, default=default) == expected


class TestDetectLanguageDeterminism:
    def test_detect_language_is_deterministic(self) -> None:
        text = "Patient mit Fieber, Husten und Dyspnoe seit drei Tagen."
        results = [detect_language(text) for _ in range(5)]
        assert len(set(results)) == 1
        assert results[0] == "de"

    def test_short_text_returns_default_language(self) -> None:
        assert detect_language("Kein Fieber", default_lang="en") == "en"
        assert detect_language("", default_lang="fr") == "fr"

    def test_unsupported_detected_language_falls_back_to_default(self) -> None:
        # Latinate medical lists like "Ataxia, nystagmus, dysarthria" are mis-classified
        # as Lithuanian ('lt') by langdetect; clamp unsupported codes to default_lang.
        assert (
            detect_language("Ataxia, nystagmus, dysarthria", default_lang="en") == "en"
        )
        assert (
            resolve_language("auto", "Ataxia, nystagmus, dysarthria", default_lang="en")
            == "en"
        )


class TestCliAutoLanguageResolution:
    def test_cli_text_process_resolves_language_auto(self, monkeypatch) -> None:
        captured: dict[str, object] = {}
        monkeypatch.setenv("PHENTRIEVE_LLM_MODEL", "gpt-4o-mini")
        monkeypatch.setattr(
            "phentrieve.text_processing.full_text_service.preprocess_grounded_document",
            lambda **kwargs: SimpleNamespace(
                grounded_chunks=[{"chunk_id": 1, "text": kwargs["text"]}],
                extraction_groups=[],
            ),
        )

        def fake_run_full_text_service(**kwargs):
            captured.update(kwargs)
            return {
                "meta": {"extraction_backend": "llm"},
                "processed_chunks": [],
                "aggregated_hpo_terms": [],
            }

        monkeypatch.setattr(
            "phentrieve.cli.text_commands.run_full_text_service",
            fake_run_full_text_service,
        )

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "text",
                "process",
                GERMAN_TEXT,
                "--extraction-backend",
                "llm",
                "--language",
                "auto",
            ],
        )

        assert result.exit_code == 0, result.output
        assert captured["language"] == "de"
        assert "Auto-detected language: de" in result.stderr

    def test_cli_text_chunk_resolves_language_auto(self, monkeypatch) -> None:
        captured: dict[str, object] = {}

        class FakePipeline:
            def __init__(self, **kwargs):
                captured["language"] = kwargs["language"]

            def process(self, raw_text: str):
                return [{"text": raw_text}]

        monkeypatch.setattr(
            "phentrieve.text_processing.pipeline.TextProcessingPipeline",
            FakePipeline,
        )

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "text",
                "chunk",
                GERMAN_TEXT,
                "--strategy",
                "simple",
                "--language",
                "AUTO",
            ],
        )

        assert result.exit_code == 0, result.output
        assert captured["language"] == "de"
        assert "Auto-detected language: de" in result.stderr
