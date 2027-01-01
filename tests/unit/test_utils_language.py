"""Unit tests for language resolution and deterministic language detection (#560)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from phentrieve.cli import app
from phentrieve.utils import (
    _LANGUAGE_WORDS,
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
        assert detect_language("Fieber, Husten", default_lang="en") == "en"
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


LANGUAGES = ("en", "de", "fr", "es", "nl")


class TestConfiguredLanguageIsKeptWhenInDoubt:
    @pytest.mark.parametrize(
        ("language", "text"),
        [
            # langdetect alone is certain of another language for most of these
            ("de", "Patient ohne Epilepsie"),
            ("de", "Patient mit Epilepsie, Ataxie"),
            ("de", "Café-au-lait-Flecken, kein Neurofibrom"),
            ("de", "Agenesie des Corpus callosum"),
            ("en", "Seizures: No\nAtaxia: Yes\nFever: denied\nVomiting: none"),
            ("en", "Suspected von Willebrand disease, easy bruising"),
            ("en", "PAS-positive inclusions, MET variant, HER2 negative"),
            ("en", "Cafe au lait macules, no neurofibroma"),
            ("fr", "Suspicion de syndrome de Marfan"),
            ("es", "Temblor bilateral, marcha inestable"),
            ("es", "Quistes renales bilaterales, sin proteinuria"),
            ("nl", "Patiënt met epilepsie, ataxie"),
        ],
    )
    def test_correctly_configured_language(self, language: str, text: str) -> None:
        assert detect_language(text, default_lang=language) == language

    @pytest.mark.parametrize("configured", LANGUAGES)
    @pytest.mark.parametrize(
        ("language", "text"),
        [
            ("en", "The patient has no seizures."),
            ("en", "Patient without epilepsy"),
            ("de", "Der Patient hat keine Krampfanfälle."),
            ("de", "KEINE KRAMPFANFÄLLE"),
            ("de", "Kein Fieber"),
            ("fr", "Le patient n'a pas de convulsions."),
            ("es", "El paciente no tiene convulsiones."),
            ("nl", "De patiënt heeft geen aanvallen."),
            # No typical word, but long enough for langdetect
            ("en", "Growth retardation, progressive muscular weakness, hearing loss"),
            ("de", "Entwicklungsverzögerung, Krampfanfälle, Hörminderung beidseits"),
        ],
    )
    def test_clear_text_overrides_a_wrong_configuration(
        self, configured: str, language: str, text: str
    ) -> None:
        assert detect_language(text, default_lang=configured) == language

    @pytest.mark.parametrize("configured", LANGUAGES)
    def test_equal_evidence_for_two_languages(self, configured: str) -> None:
        text = "Patient ohne Epilepsie / patient without epilepsy"
        assert detect_language(text, default_lang=configured) == configured

    def test_typical_words_are_not_shared_between_languages(self) -> None:
        words = [word for typical in _LANGUAGE_WORDS.values() for word in typical]
        assert sorted(words) == sorted(set(words))

    @pytest.mark.parametrize("configured", ["en", "fr"])
    def test_explicit_language_is_never_overridden(self, configured: str) -> None:
        assert resolve_language("de", ENGLISH_TEXT, default_lang=configured) == "de"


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
