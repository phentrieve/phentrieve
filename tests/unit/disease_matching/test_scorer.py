"""Scorer: vectorised implementation against a naive reading of the formula."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from phentrieve.disease_matching import scorer
from phentrieve.disease_matching.index import ALPHA_F, DiseaseIndex

pytestmark = pytest.mark.unit


def _naive(ix: DiseaseIndex, present: dict[int, float]) -> np.ndarray:
    lanes, weights = scorer.prepare(ix, present)

    def sim(a: int, b: int) -> float:
        common = set(ix.ancestors(a).tolist()) & set(ix.ancestors(b).tolist())
        return max((float(ix.ic[c]) for c in common), default=0.0)

    out = np.zeros(ix.n_diseases)
    for d in range(ix.n_diseases):
        terms, freqs, _ = ix.annotations(d)
        num = den = 0.0
        for p, w in zip(lanes, weights, strict=True):
            # Frequency factor is rounded to float32 to match index storage precision.
            r = (
                max(
                    sim(p, int(t)) * float(np.float32(1 - ALPHA_F + ALPHA_F * float(f)))
                    for t, f in zip(terms, freqs, strict=True)
                )
                / ix.self_ic[p]
            )
            num += w * ix.self_ic[p] * r
            den += w * ix.self_ic[p]
        fwd = num / den
        rev = sum(
            float(f) * max(sim(p, int(t)) for p in lanes) / ix.self_ic[int(t)]
            for t, f in zip(terms, freqs, strict=True)
        ) / (scorer.F0 + float(freqs.sum()))
        out[d] = scorer.GAMMA * fwd + (1 - scorer.GAMMA) * rev
    return out


def _ids(ix: DiseaseIndex, *hpo: str) -> dict[int, float]:
    return {ix.term_index[h]: 1.0 for h in hpo}


@pytest.mark.parametrize(
    "profile",
    [
        ("HP:0000003",),
        ("HP:0000003", "HP:0000020"),
        ("HP:0000012", "HP:0000004"),
        ("HP:0000011", "HP:0000020", "HP:0000004"),
    ],
)
def test_vectorised_score_matches_naive_formula(
    mini_index: DiseaseIndex, profile
) -> None:
    w = _ids(mini_index, *profile)
    got = scorer.score(mini_index, w)
    assert got is not None
    np.testing.assert_allclose(got.scores, _naive(mini_index, w), rtol=0, atol=1e-12)


def test_key_weight_changes_forward_share(mini_index: DiseaseIndex) -> None:
    a1, c = mini_index.term_index["HP:0000003"], mini_index.term_index["HP:0000020"]
    plain = scorer.score(mini_index, {a1: 1.0, c: 1.0})
    keyed = scorer.score(mini_index, {a1: scorer.KEY_WEIGHT, c: 1.0})
    assert plain is not None and keyed is not None
    np.testing.assert_allclose(
        keyed.scores, _naive(mini_index, {a1: 2.0, c: 1.0}), atol=1e-12
    )
    assert not np.allclose(plain.scores, keyed.scores)


def test_prepare_drops_ancestors_and_keeps_max_weight(mini_index: DiseaseIndex) -> None:
    organ, a1 = mini_index.term_index["HP:0000002"], mini_index.term_index["HP:0000003"]
    lanes, weights = scorer.prepare(mini_index, {organ: 2.0, a1: 1.0})
    assert lanes == [a1]
    assert weights == [2.0]


def test_root_only_profile_has_no_score(mini_index: DiseaseIndex) -> None:
    assert scorer.score(mini_index, _ids(mini_index, "HP:0000118")) is None
    assert scorer.score(mini_index, {}) is None


@pytest.mark.parametrize(
    "bad_weight",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_non_positive_or_non_finite_weights_return_none_not_nan(
    mini_index: DiseaseIndex, bad_weight: float
) -> None:
    t = mini_index.term_index["HP:0000003"]
    assert scorer.prepare(mini_index, {t: bad_weight}) == ([], [])
    assert scorer.score(mini_index, {t: bad_weight}) is None


def test_mixed_valid_and_invalid_weights_ignores_invalid_entries(
    mini_index: DiseaseIndex,
) -> None:
    good = mini_index.term_index["HP:0000003"]
    bad = mini_index.term_index["HP:0000020"]
    got = scorer.score(mini_index, {good: 1.0, bad: 0.0})
    ref = scorer.score(mini_index, {good: 1.0})
    assert got is not None and ref is not None
    assert np.all(np.isfinite(got.scores))
    np.testing.assert_allclose(got.scores, ref.scores, rtol=0, atol=1e-12)


def test_scores_are_in_unit_interval(mini_index: DiseaseIndex) -> None:
    terms = ["HP:0000003", "HP:0000004", "HP:0000011", "HP:0000012", "HP:0000020"]
    for combo in itertools.combinations(terms, 2):
        got = scorer.score(mini_index, _ids(mini_index, *combo))
        assert got is not None
        assert np.all(got.scores >= 0) and np.all(got.scores <= 1 + 1e-12)


def test_avg_rank_averages_ties() -> None:
    values = np.array([0.5, 0.9, 0.5, 0.1])
    assert scorer.avg_rank(values, 1) == 1.0
    assert scorer.avg_rank(values, 0) == 2.5
    assert scorer.avg_rank(values, 3) == 4.0


def test_score_disease_prefixes_matches_vectorised_score(
    mini_index: DiseaseIndex,
) -> None:
    # Non-redundant antichain sequence of 3 terms
    seq = [
        mini_index.term_index["HP:0000003"],
        mini_index.term_index["HP:0000020"],
        mini_index.term_index["HP:0000012"],
    ]
    anc_sets = {
        int(t): set(mini_index.ancestors(int(t)).tolist())
        for t in range(len(mini_index.term_ids))
    }
    with np.errstate(divide="ignore"):
        inv_ic = np.where(mini_index.self_ic > 0, 1.0 / mini_index.self_ic, 0.0)
    ann_inv_ic = inv_ic[mini_index.ann_term]
    seq_ancs = [anc_sets[t] for t in seq]
    seq_ics = [float(mini_index.self_ic[t]) for t in seq]

    for d in range(mini_index.n_diseases):
        got = scorer._score_disease_prefixes(
            mini_index, d, seq_ancs, seq_ics, anc_sets, ann_inv_ic
        )
        for k in range(1, len(seq) + 1):
            ref = scorer.score(mini_index, dict.fromkeys(seq[:k], 1.0))
            assert ref is not None
            assert got[k - 1] == pytest.approx(float(ref.scores[d]), abs=1e-12)


def test_empirical_p_value_boundaries_ties_and_clamping() -> None:
    null = np.array(
        [
            [0.1, 0.2, 0.2, 0.5],  # k=1
            [0.2, 0.4, 0.6, 0.8],  # k=2
        ],
        dtype=np.float32,
    )
    # Above all null draws -> (0 + 1) / (4 + 1) = 0.2
    assert scorer.empirical_p_value(null, 1, 0.9) == pytest.approx(1 / 5)
    # Exact tie with two draws (0.2, 0.2) + 0.5 above -> 3 draws >= 0.2 -> 4/5
    assert scorer.empirical_p_value(null, 1, 0.2) == pytest.approx(4 / 5)
    # Below all draws -> (4 + 1) / (4 + 1) = 1.0
    assert scorer.empirical_p_value(null, 1, 0.0) == pytest.approx(1.0)
    # k > max_k clamps to last row (k=2)
    assert scorer.empirical_p_value(null, 99, 0.5) == pytest.approx(3 / 5)
    # None / empty / k <= 0 returns None
    assert scorer.empirical_p_value(None, 1, 0.5) is None
    assert scorer.empirical_p_value(null, 0, 0.5) is None
    assert (
        scorer.build_empirical_null(
            mini_index_empty := DiseaseIndex(
                term_ids=[],
                term_labels=[],
                aliases={},
                ic=np.array([]),
                self_ic=np.array([]),
                anc_ptr=np.array([0]),
                anc_idx=np.array([], dtype=np.int64),
                disease_ids=[],
                disease_labels=[],
                dis_ptr=np.array([0]),
                ann_term=np.array([], dtype=np.int64),
                ann_f=np.array([]),
                ann_source=np.array([], dtype=np.int8),
                gene_diseases={},
                twins={},
            )
        )
        is None
    )
    assert mini_index_empty.n_diseases == 0


@pytest.mark.parametrize(
    (
        "fixture_name",
        "expected_ic",
        "expected_scores",
        "expected_ranks",
        "expected_genes",
    ),
    [
        (
            "mini_index",
            {
                "HP:0000002": 0.28768209,
                "HP:0000003": 0.69314718,
                "HP:0000004": 1.38629436,
                "HP:0000010": 0.28768209,
                "HP:0000011": 0.28768209,
                "HP:0000012": 1.38629436,
                "HP:0000020": 1.38629436,
                "HP:0000118": 0.0,
            },
            {
                "OMIM:100001": 0.72770063,
                "OMIM:100002": 0.09232198,
                "ORPHA:900001": 0.65785934,
                "ORPHA:900002": 0.0,
            },
            {
                "OMIM:100001": 1.0,
                "ORPHA:900001": 2.0,
                "OMIM:100002": 3.0,
                "ORPHA:900002": 4.0,
            },
            {
                "GENEA": (0.72770063, "OMIM:100001"),
                "GENEB": (0.09232198, "OMIM:100002"),
                "GENEC": (0.0, "ORPHA:900002"),
            },
        ),
        (
            "mini_index_plain",
            {
                "HP:0000002": 0.22314355,
                "HP:0000003": 0.51082563,
                "HP:0000004": 1.60943794,
                "HP:0000010": 0.51082563,
                "HP:0000011": 0.51082563,
                "HP:0000012": 1.60943794,
                "HP:0000020": 1.60943794,
                "HP:0000118": 0.0,
            },
            {
                "OMIM:100001": 0.30077908,
                "OMIM:100002": 0.06792699,
                "ORPHA:900001": 0.66262412,
                "ORPHA:900002": 0.0,
            },
            {
                "ORPHA:900001": 1.0,
                "OMIM:100001": 2.0,
                "OMIM:100002": 3.0,
                "ORPHA:900002": 4.0,
            },
            {
                "GENEA": (0.66262412, "ORPHA:900001"),
                "GENEB": (0.06792699, "OMIM:100002"),
                "GENEC": (0.0, "ORPHA:900002"),
            },
        ),
    ],
)
def test_deterministic_mini_golden_snapshot(
    request: pytest.FixtureRequest,
    fixture_name: str,
    expected_ic: dict[str, float],
    expected_scores: dict[str, float],
    expected_ranks: dict[str, float],
    expected_genes: dict[str, tuple[float, str]],
) -> None:
    """Deterministic CI conformance snapshot over tests/data/disease_matching/mini."""
    ix: DiseaseIndex = request.getfixturevalue(fixture_name)
    assert scorer.SCORER_VERSION == "resnik-v2/phentrieve-1"
    for term_id, ic_val in expected_ic.items():
        assert float(ix.ic[ix.term_index[term_id]]) == pytest.approx(ic_val, abs=1e-7)

    got = scorer.score(ix, _ids(ix, "HP:0000003", "HP:0000020"))
    assert got is not None
    for dis_id, exp_score in expected_scores.items():
        d = ix.disease_index[dis_id]
        assert float(got.scores[d]) == pytest.approx(exp_score, abs=1e-7)
        assert scorer.avg_rank(got.scores, d) == expected_ranks[dis_id]

    genes = scorer.gene_scores(ix, got.scores)
    for gene, (exp_score, exp_dis) in expected_genes.items():
        score_val, best_d = genes[gene]
        assert score_val == pytest.approx(exp_score, abs=1e-7)
        assert ix.disease_ids[best_d] == exp_dis
