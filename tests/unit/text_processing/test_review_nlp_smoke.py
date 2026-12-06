"""Smoke tests for Wave 1A NLP, assertion detection, and chunking fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from phentrieve.config import (
    DEFAULT_MIN_SEGMENT_LENGTH_WORDS,
    DEFAULT_SPLITTING_THRESHOLD,
    DEFAULT_STEP_SIZE_TOKENS,
    DEFAULT_WINDOW_SIZE_TOKENS,
)
from phentrieve.retrieval import api_helpers
from phentrieve.retrieval.api_helpers import detect_query_assertion_multilingual
from phentrieve.text_processing import pipeline as pipeline_module
from phentrieve.text_processing._chunker_registry import build_chunker
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    CombinedAssertionDetector,
    DependencyAssertionDetector,
    KeywordAssertionDetector,
    get_spacy_model,
)
from phentrieve.text_processing.chunkers import (
    FinalChunkCleaner,
    SlidingWindowSemanticSplitter,
)
from phentrieve.text_processing.pipeline import (
    FAMILY_EXPERIENCER,
    TextProcessingPipeline,
)

pytestmark = pytest.mark.unit

_SIMPLE_CFG = [
    {"type": "paragraph"},
    {"type": "sentence"},
    {"type": "fine_grained_punctuation"},
    {"type": "conjunction"},
    {"type": "final_chunk_cleaner"},
]


def _make_pipeline(language: str) -> TextProcessingPipeline:
    return TextProcessingPipeline(
        language=language,
        chunking_pipeline_config=_SIMPLE_CFG,
        assertion_config={
            "enable_keyword": True,
            "enable_dependency": False,
            "preference": "keyword",
        },
    )


class TestF03AssertionStatusStrEnum:
    def test_assertion_status_is_strenum(self) -> None:
        assert isinstance(AssertionStatus.NEGATED, str)
        assert AssertionStatus.NEGATED == "negated"
        assert str(AssertionStatus.NEGATED) == "negated"
        assert AssertionStatus.AFFIRMED == "affirmed"
        assert AssertionStatus.NORMAL == "normal"
        assert AssertionStatus.UNCERTAIN == "uncertain"


class TestF01NormalityCuesAndPseudoMasking:
    def test_normality_cues_json_cleaned(self) -> None:
        path = (
            Path(pipeline_module.__file__).resolve().parent
            / "default_lang_resources"
            / "normality_cues.json"
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "absent" not in data["en"]
        assert " unremarkable" not in data["en"]
        assert "clear" in data["en"]
        assert "clear " not in data["en"]
        assert "oB" not in data["de"]
        assert "absent" not in data["fr"]
        assert "absente" not in data["fr"]
        assert "ausente" not in data["es"]
        assert "afwezig" not in data["nl"]

    @pytest.mark.parametrize(
        ("lang", "text"),
        [
            ("en", "absent deep tendon reflexes"),
            ("en", "Normal pressure hydrocephalus"),
            ("en", "clear cell endometrial carcinoma"),
            ("fr", "réflexe absent"),
            ("fr", "réaction absente"),
            ("es", "reflejo ausente"),
            ("nl", "reflex afwezig"),
            ("de", "Fraglich ob Fieber vorliegt"),
        ],
    )
    def test_false_normality_stays_affirmed_keyword(self, lang: str, text: str) -> None:
        status, _ = KeywordAssertionDetector(language=lang).detect(text)
        assert status == AssertionStatus.AFFIRMED

    @pytest.mark.parametrize(
        "text",
        [
            "Normal blood pressure",
            "Lungs are clear.",
            "abnormal initially, now normal",
            "term-a normal",
        ],
    )
    def test_true_normality_preserved_keyword(self, text: str) -> None:
        status, _ = KeywordAssertionDetector(language="en").detect(text)
        assert status == AssertionStatus.NORMAL

    @pytest.mark.skipif(
        get_spacy_model("en") is None, reason="needs en_core_web_sm spaCy model"
    )
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Normal pressure hydrocephalus", AssertionStatus.AFFIRMED),
            ("clear cell endometrial carcinoma", AssertionStatus.AFFIRMED),
            ("absent deep tendon reflexes", AssertionStatus.AFFIRMED),
            ("Normal blood pressure", AssertionStatus.NORMAL),
            ("Lungs are clear.", AssertionStatus.NORMAL),
        ],
    )
    def test_normality_pseudo_masking_dependency(
        self, text: str, expected: AssertionStatus
    ) -> None:
        status, _ = DependencyAssertionDetector(language="en").detect(text)
        assert status == expected


class TestF09AContractionNegation:
    @pytest.mark.parametrize(
        "text",
        [
            "Patient doesn't have seizures",
            "Child didn't develop fever",
            "She hasn't experienced syncope",
        ],
    )
    def test_contraction_nt_negates_in_keyword_detector(self, text: str) -> None:
        status, _ = KeywordAssertionDetector(language="en").detect(text)
        assert status == AssertionStatus.NEGATED

    def test_cant_be_ruled_out_stays_affirmed(self) -> None:
        status, _ = KeywordAssertionDetector(language="en").detect(
            "Seizures can't be ruled out"
        )
        assert status == AssertionStatus.AFFIRMED


class TestF02MultilingualWithoutSpacy:
    def test_french_list_negation_without_spacy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("fr")
        chunks = pipe.process(
            "Pas de fièvre, toux ou éruption.", include_positions=True
        )
        by_text = {c["text"].lower(): c["status"] for c in chunks}
        assert len(by_text) == 3
        assert by_text["toux"] == AssertionStatus.NEGATED
        assert by_text["éruption"] == AssertionStatus.NEGATED
        assert set(by_text.values()) == {AssertionStatus.NEGATED}

    def test_spanish_list_negation_with_ni_without_spacy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("es")
        chunks = pipe.process("Sin fiebre, tos o convulsiones.", include_positions=True)
        by_text = {c["text"].lower(): c["status"] for c in chunks}
        assert by_text == {
            "fiebre": AssertionStatus.NEGATED,
            "tos": AssertionStatus.NEGATED,
            "convulsiones": AssertionStatus.NEGATED,
        }
        status, _ = KeywordAssertionDetector(language="es").detect("ni convulsiones")
        assert status == AssertionStatus.NEGATED

    def test_family_experiencer_without_spacy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("fr")
        chunks = pipe.process("Son frère a une scoliose.", include_positions=True)
        hit = next(c for c in chunks if "scoliose" in c["text"].lower())
        assert hit["assertion_details"].get("experiencer") == FAMILY_EXPERIENCER

    @pytest.mark.parametrize(
        ("lang", "text", "needle"),
        [
            ("fr", "Selon le père, ataxie.", "ataxie"),
            ("de", "Laut Mutter Krampfanfälle.", "krampfanfälle"),
            ("es", "Según la madre, ataxia.", "ataxia"),
            ("nl", "Volgens de moeder, ataxie.", "ataxie"),
        ],
    )
    def test_informant_stays_proband_without_spacy(
        self,
        monkeypatch: pytest.MonkeyPatch,
        lang: str,
        text: str,
        needle: str,
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline(lang)
        chunks = pipe.process(text, include_positions=True)
        hit = next(c for c in chunks if needle in c["text"].lower())
        assert hit["assertion_details"].get("experiencer") is None


class TestF10DecimalAndAbbreviationPeriods:
    def test_decimal_does_not_break_list_negation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("en")
        chunks = pipe.process(
            "No fever at 38.5 C, rash, or vomiting.", include_positions=True
        )
        statuses = {c["text"].lower(): c["status"] for c in chunks}
        assert statuses["rash"] == AssertionStatus.NEGATED
        assert statuses["vomiting"] == AssertionStatus.NEGATED

    def test_abbreviation_does_not_break_list_negation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("en")
        chunks = pipe.process(
            "No seizures, e.g. myoclonic, or ataxia.", include_positions=True
        )
        statuses = {c["text"].lower(): c["status"] for c in chunks}
        assert any(
            "ataxia" in k and v == AssertionStatus.NEGATED for k, v in statuses.items()
        )

    def test_decimal_does_not_break_family_scope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline_module, "get_spacy_model", lambda _lang: None)
        pipe = _make_pipeline("en")
        chunks = pipe.process(
            "His mother (age 55.5) has scoliosis.", include_positions=True
        )
        hit = next(c for c in chunks if "scoliosis" in c["text"].lower())
        assert hit["assertion_details"].get("experiencer") == FAMILY_EXPERIENCER


class TestF17AndF34BAutoLanguageAssertion:
    @pytest.mark.parametrize(
        "query",
        [
            "OB complications",
            "RAS pathway mutation",
            "g.b. syndrome",
            "Normal pressure hydrocephalus",
            "Clear cell renal carcinoma",
        ],
    )
    def test_ambiguous_short_foreign_normal_skipped_in_auto_mode(
        self, query: str
    ) -> None:
        status, _ = detect_query_assertion_multilingual(
            query, language=None, preference="dependency"
        )
        assert status == AssertionStatus.AFFIRMED

    def test_explicit_french_ras_still_normal(self) -> None:
        status, _ = detect_query_assertion_multilingual(
            "RAS", language="fr", preference="keyword"
        )
        assert status == AssertionStatus.NORMAL

    def test_long_french_normal_still_detected_in_auto_mode(self) -> None:
        status, _ = detect_query_assertion_multilingual(
            "résultats normaux", language=None, preference="keyword"
        )
        assert status == AssertionStatus.NORMAL

    def test_affirmed_english_query_skips_secondary_language_detectors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called_langs: list[str] = []
        orig_cls = CombinedAssertionDetector

        def tracking_detector(
            language: str = "en", preference: str = "dependency"
        ) -> CombinedAssertionDetector:
            called_langs.append(language)
            return orig_cls(language=language, preference=preference)

        api_helpers._get_cached_assertion_detector.cache_clear()
        monkeypatch.setattr(api_helpers, "CombinedAssertionDetector", tracking_detector)

        status, _ = detect_query_assertion_multilingual(
            "short stature", language=None, preference="keyword"
        )
        assert status == AssertionStatus.AFFIRMED
        assert called_langs == ["en"]

    @pytest.mark.skipif(
        get_spacy_model("de") is None, reason="needs de_core_news_sm spaCy model"
    )
    def test_german_sentence_final_nicht_still_caught_in_auto_mode(self) -> None:
        status, _ = detect_query_assertion_multilingual(
            "er krampft nicht", language=None, preference="dependency"
        )
        assert status == AssertionStatus.NEGATED


class TestF34AndF30CChunkersAndRegistry:
    def test_empty_custom_low_value_words_disables_default_filtering(self) -> None:
        cleaner = FinalChunkCleaner(language="en", custom_low_value_words=[])
        assert cleaner.low_value_words == set()
        assert cleaner.chunk(["due"]) == ["due"]

    def test_french_elision_leading_words_stripped(self) -> None:
        cleaner = FinalChunkCleaner(language="fr")
        assert cleaner.chunk(["l'ataxie", "d'épilepsie"]) == ["ataxie", "épilepsie"]

    def test_sliding_window_numpy_cosine_similarity_handles_zero_norm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "sklearn.metrics.pairwise", None)
        mock_model = MagicMock()
        splitter = SlidingWindowSemanticSplitter(
            language="en",
            model=mock_model,
            window_size_tokens=2,
            step_size_tokens=1,
            splitting_threshold=0.5,
            min_split_segment_length_words=2,
        )
        tokens = ["alpha", "beta", "gamma", "delta"]
        spans = [(0, 2), (1, 3), (2, 4)]
        # Zero-norm window 0 vs unit vectors in windows 1 & 2 -> split after window 0 only
        embeddings = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        segments = splitter._split_with_window_embeddings(
            tokens=tokens,
            window_token_spans=spans,
            window_embeddings=embeddings,
            current_text_segment="alpha beta gamma delta",
        )
        assert segments == ["alpha beta", "gamma delta"]

    def test_chunker_registry_uses_config_defaults_for_sliding_window(self) -> None:
        mock_model = MagicMock()
        chunker = build_chunker("sliding_window", {}, "en", mock_model)
        assert isinstance(chunker, SlidingWindowSemanticSplitter)
        assert chunker.window_size_tokens == DEFAULT_WINDOW_SIZE_TOKENS
        assert chunker.step_size_tokens == DEFAULT_STEP_SIZE_TOKENS
        assert chunker.splitting_threshold == DEFAULT_SPLITTING_THRESHOLD
        assert (
            chunker.min_split_segment_length_words == DEFAULT_MIN_SEGMENT_LENGTH_WORDS
        )
