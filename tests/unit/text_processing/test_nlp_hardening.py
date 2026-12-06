"""Regression tests for NLP text processing hardening (N1, N5, N7, N12)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from phentrieve.text_processing import (
    assertion_detection,
    chunkers,
    resource_loader,
)
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    DependencyAssertionDetector,
    KeywordAssertionDetector,
    get_spacy_model,
    load_context_cues,
    pseudo_cue_spans,
)
from phentrieve.text_processing.chunkers import (
    FinalChunkCleaner,
    SentenceChunker,
    SlidingWindowSemanticSplitter,
)
from phentrieve.text_processing.pipeline import (
    TextProcessingPipeline,
    _SentenceContext,
)

pytestmark = pytest.mark.unit


class TestLanguageNormalizationAndBoundedModels:
    def test_unknown_languages_do_not_grow_nlp_models_cache(self) -> None:
        before = set(assertion_detection.NLP_MODELS.keys())
        for bad in ("xx-FAKE-1", "yy_FAKE_2", "zz", "", "   "):
            assert get_spacy_model(bad) is None
        after = set(assertion_detection.NLP_MODELS.keys())
        assert after == before
        assert len(assertion_detection.NLP_MODELS) <= 5

    def test_region_language_tags_normalize_across_components(self) -> None:
        pipeline = TextProcessingPipeline(
            language="de_DE",
            chunking_pipeline_config=[{"type": "sentence"}],
            assertion_config={"enable_keyword": True, "enable_dependency": False},
        )
        assert pipeline.language == "de"
        assert pipeline.chunkers[0].language == "de"
        assert pipeline.assertion_detector.language == "de"

        assert load_context_cues("de-DE", "NEGATED_EXISTENCE") == load_context_cues(
            "de", "NEGATED_EXISTENCE"
        )
        chunker = SentenceChunker(language="en-US")
        assert chunker.language == "en"
        assert chunker._segment_into_sentences("Fever. Cough.", lang="en-US") == [
            "Fever.",
            "Cough.",
        ]


class TestSameLengthLowerUnicodeAlignment:
    def test_same_length_lower_preserves_length_for_turkish_dotted_i(self) -> None:
        text = "İstanbul seizures cannot be ruled out."
        lowered = assertion_detection._same_length_lower(text)
        assert len(lowered) == len(text)
        assert lowered.startswith("istanbul")

    def test_pseudo_cue_spans_and_sentence_context_align_after_turkish_i(self) -> None:
        text = "İstanbul seizures cannot be ruled out."
        spans = pseudo_cue_spans(text, "en")
        assert len(spans) == 1
        start, end = spans[0]
        assert text[start:end].lower() == "cannot be ruled out"

        ctx = _SentenceContext(text, "en", spans)
        assert len(ctx.lower) == len(text)
        assert ctx.lower[start:end] == " " * (end - start)

    def test_final_chunk_cleaner_preserves_alignment_with_turkish_i(self) -> None:
        cleaner = FinalChunkCleaner(
            language="en", custom_leading_words_to_remove=["and"]
        )
        assert cleaner.chunk(["and İstanbul fever"]) == ["İstanbul fever"]

    def test_dependency_detector_masks_pseudo_cue_after_turkish_i(self) -> None:
        if get_spacy_model("en") is None:
            pytest.skip("en_core_web_sm not installed")
        detector = DependencyAssertionDetector(language="en")
        status, _ = detector.detect("İstanbul seizures were not ruled out.")
        assert status is not AssertionStatus.NEGATED


class TestHotLoopCaching:
    def test_resource_loader_fast_path_skips_lock_when_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Warm cache
        first = resource_loader.load_language_resource(
            "coordinating_conjunctions.json",
            "coordinating_conjunctions_file",
            None,
        )

        class FailLock:
            def __enter__(self):
                raise AssertionError("Lock should not be acquired on cache hit")

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(resource_loader, "_RESOURCE_CACHE_LOCK", FailLock())
        second = resource_loader.load_language_resource(
            "coordinating_conjunctions.json",
            "coordinating_conjunctions_file",
            None,
        )
        assert second is first

    def test_sliding_window_loads_negation_resources_once_in_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0
        orig = chunkers.load_language_resource

        def counting_load(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(chunkers, "load_language_resource", counting_load)
        splitter = SlidingWindowSemanticSplitter(language="en", model=MagicMock())
        init_calls = calls
        assert init_calls == 2

        merged = splitter._apply_negation_aware_merging(["no", "fever"])
        assert merged == ["no fever"]
        assert calls == init_calls

    def test_keyword_detector_caches_normality_cues_across_chunks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0
        orig = assertion_detection.load_language_resource

        def counting_load(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(
            assertion_detection, "load_language_resource", counting_load
        )
        detector = KeywordAssertionDetector(language="en")
        init_calls = calls
        assert detector.detect("normal exam")[0] is AssertionStatus.NORMAL
        assert detector.detect("normal heart")[0] is AssertionStatus.NORMAL
        assert calls == init_calls


class TestChunkerEdgeCasesAndDeadCode:
    def test_window_size_tokens_clamped_to_at_least_one(self) -> None:
        splitter = SlidingWindowSemanticSplitter(
            language="en", model=MagicMock(), window_size_tokens=0
        )
        assert splitter.window_size_tokens == 1
        neg_splitter = SlidingWindowSemanticSplitter(
            language="en", model=MagicMock(), window_size_tokens=-5
        )
        assert neg_splitter.window_size_tokens == 1

    def test_dead_coordinating_conjunctions_constant_removed(self) -> None:
        assert not hasattr(chunkers, "COORDINATING_CONJUNCTIONS")
