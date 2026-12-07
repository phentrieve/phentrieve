"""Unit tests for character n-gram lexical rescoring and alias normalization."""

from __future__ import annotations

import copy
import math

import pytest

from phentrieve.retrieval.lexical_rescore import (
    char_ngram_cosine,
    char_ngram_counts,
    char_ngram_norm,
    normalize_alias_text,
    rescore_candidates_with_char_ngrams,
)

pytestmark = pytest.mark.unit


class TestNormalizeAliasText:
    """Tests for Unicode/case-normalized alias text helper."""

    def test_case_normalization_fixes_multilingual_casing(self) -> None:
        assert normalize_alias_text("Fallo de medro") == normalize_alias_text(
            "fallo de medro"
        )
        assert normalize_alias_text("  FALLO   DE   MEDRO! ") == "fallo de medro"

    def test_unicode_nfkc_umlauts_eszett_and_accents(self) -> None:
        # NFKC normalizes fullwidth characters and ligatures
        assert normalize_alias_text("Ｆａｌｌｏ ﬁt") == "fallo fit"
        # German umlauts preserved; eszett casefolds consistently
        assert normalize_alias_text("Übermäßige Müdigkeit!") == "übermässige müdigkeit"
        # Spanish and French accents preserved and lowercased
        assert normalize_alias_text("Épilepsie généralisée.") == "épilepsie généralisée"
        assert normalize_alias_text("¿Retraso psicomotor?") == "retraso psicomotor"

    def test_strips_edge_punctuation_preserves_internal_punctuation(self) -> None:
        assert normalize_alias_text('  "1st degree A-V block,"  ') == (
            "1st degree a-v block"
        )

    def test_empty_and_punctuation_only(self) -> None:
        assert normalize_alias_text("") == ""
        assert normalize_alias_text("   ...---!!!   ") == ""


class TestCharNgramCosine:
    """Tests for word-boundary char 3-5 n-gram cosine similarity."""

    def test_exact_match_is_one(self) -> None:
        q = char_ngram_counts("Xeroderma")
        q_norm = char_ngram_norm(q)
        assert char_ngram_cosine(q, q_norm, "xeroderma") == pytest.approx(1.0)

    def test_ranks_cognates_higher_than_unrelated_terms(self) -> None:
        q = char_ngram_counts("Xerodermie")
        q_norm = char_ngram_norm(q)
        cognate = char_ngram_cosine(q, q_norm, "Xeroderma")
        unrelated = char_ngram_cosine(q, q_norm, "Ichthyosis")
        assert cognate > 0.5
        assert cognate > unrelated

    def test_abbreviated_clinical_phrase_scores_well(self) -> None:
        q = char_ngram_counts("1st degree A-V block")
        q_norm = char_ngram_norm(q)
        target = char_ngram_cosine(q, q_norm, "First degree atrioventricular block")
        other = char_ngram_cosine(q, q_norm, "Bundle branch block")
        assert target > other

    def test_optional_idf_weights(self) -> None:
        q = char_ngram_counts("rare term")
        idf = {" ra": 5.0, "rar": 5.0, "are": 5.0, " te": 0.1, "ter": 0.1, "erm": 0.1}
        q_norm = char_ngram_norm(q, idf=idf)
        sim_rare = char_ngram_cosine(q, q_norm, "rare", idf=idf)
        sim_common = char_ngram_cosine(q, q_norm, "term", idf=idf)
        assert sim_rare > sim_common

    def test_empty_or_disjoint_returns_zero(self) -> None:
        q = char_ngram_counts("abc")
        q_norm = char_ngram_norm(q)
        assert char_ngram_cosine(q, q_norm, "") == 0.0
        assert char_ngram_cosine(q, 0.0, "abc") == 0.0
        assert char_ngram_cosine(q, q_norm, "xyz") == 0.0

    def test_invalid_ngram_range_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid n-gram range"):
            char_ngram_counts("test", n_min=0, n_max=3)
        with pytest.raises(ValueError, match="Invalid n-gram range"):
            char_ngram_counts("test", n_min=5, n_max=3)


class TestRescoreCandidatesWithCharNgrams:
    """Tests for rescore_candidates_with_char_ngrams."""

    def test_promotes_exact_cognate_and_preserves_dense_score(self) -> None:
        candidates = [
            {
                "hpo_id": "HP:0008064",
                "label": "Ichthyosis",
                "similarity": 0.84,
                "matched_text": "Ichthyosis",
            },
            {
                "hpo_id": "HP:0000958",
                "label": "Dry skin",
                "similarity": 0.83,
                "matched_text": "Xeroderma",
            },
        ]
        original = copy.deepcopy(candidates)

        rescored = rescore_candidates_with_char_ngrams(
            "Xerodermie",
            candidates,
            alpha=0.05,
            preserve_dense_score=True,
        )

        # Original input dicts and list are never mutated
        assert candidates == original
        # Cognate candidate promoted to rank 1
        assert rescored[0]["hpo_id"] == "HP:0000958"
        # Original dense similarity preserved untouched
        assert rescored[0]["similarity"] == 0.83
        assert rescored[1]["similarity"] == 0.84
        # Lexical and blend scores recorded
        assert rescored[0]["lexical_score"] > rescored[1]["lexical_score"]
        assert rescored[0]["blend_score"] > rescored[1]["blend_score"]

    def test_preserve_dense_score_false_updates_similarity(self) -> None:
        candidates = [
            {"hpo_id": "HP:0000958", "label": "Xeroderma", "similarity": 0.80}
        ]
        rescored = rescore_candidates_with_char_ngrams(
            "Xeroderma",
            candidates,
            alpha=0.10,
            preserve_dense_score=False,
        )
        assert rescored[0]["similarity"] == pytest.approx(0.82)
        assert rescored[0]["blend_score"] == pytest.approx(0.82)
        assert candidates[0]["similarity"] == 0.80

    def test_uses_extra_aliases_by_hpo(self) -> None:
        candidates = [
            {"hpo_id": "HP:0001", "label": "Short stature", "similarity": 0.81},
            {"hpo_id": "HP:0002", "label": "Failure to thrive", "similarity": 0.80},
        ]
        rescored = rescore_candidates_with_char_ngrams(
            "Fallo de medro",
            candidates,
            alpha=0.05,
            extra_aliases_by_hpo={"HP:0002": ["fallo de medro"]},
        )
        assert rescored[0]["hpo_id"] == "HP:0002"
        assert rescored[0]["lexical_score"] == pytest.approx(1.0)

    def test_alpha_zero_and_empty_inputs_are_noops(self) -> None:
        candidates = [{"hpo_id": "HP:0001", "label": "Seizure", "similarity": 0.9}]
        assert (
            rescore_candidates_with_char_ngrams("Seizure", candidates, alpha=0.0)
            is candidates
        )
        assert rescore_candidates_with_char_ngrams("Seizure", [], alpha=0.05) == []
        assert (
            rescore_candidates_with_char_ngrams("   ", candidates, alpha=0.05)
            is candidates
        )
        assert (
            rescore_candidates_with_char_ngrams("...", candidates, alpha=0.05)
            is candidates
        )

    @pytest.mark.parametrize("bad_alpha", [-0.01, 1.01, math.nan, math.inf, -math.inf])
    def test_invalid_alpha_raises_value_error(self, bad_alpha: float) -> None:
        candidates = [{"hpo_id": "HP:0001", "label": "Seizure", "similarity": 0.9}]
        with pytest.raises(ValueError, match="alpha"):
            rescore_candidates_with_char_ngrams("Seizure", candidates, alpha=bad_alpha)

    def test_deterministic_tie_breaking(self) -> None:
        candidates = [
            {"hpo_id": "HP:0000001", "label": "Alpha", "similarity": 0.8},
            {"hpo_id": "HP:0000002", "label": "Alpha", "similarity": 0.8},
        ]
        rescored = rescore_candidates_with_char_ngrams("Alpha", candidates, alpha=0.05)
        assert [c["hpo_id"] for c in rescored] == ["HP:0000002", "HP:0000001"]
