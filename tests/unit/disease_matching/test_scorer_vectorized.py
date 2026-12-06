"""Bit-for-bit parity tests for inverted-CSR scoring and vectorized gene_scores."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phentrieve.disease_matching import scorer
from phentrieve.disease_matching.index import DiseaseIndex, index_exists, load_index

pytestmark = pytest.mark.unit

REAL_INDEX_DIR = Path(__file__).resolve().parents[3] / "data" / "disease_index"


def _reference_score(
    index: DiseaseIndex, weights: dict[int, float]
) -> scorer.ScoredProfile | None:
    """Reference scorer using the original anc_idx mask + reduceat loop."""
    present, w = scorer.prepare(index, weights)
    if not present:
        return None
    p_idx = np.asarray(present)
    lane_w = np.asarray(w, dtype=np.float64) * index.self_ic[p_idx]
    w_sum = float(lane_w.sum())
    if not math.isfinite(w_sum) or w_sum <= 0:
        return None
    lane_w = lane_w / w_sum / index.self_ic[p_idx]

    k = len(present)
    anc_ic = index.ic[index.anc_idx].astype(np.float32)
    starts = index.anc_ptr[:-1]
    sim = np.empty((len(index.term_ids), k), dtype=np.float32)
    mask = np.zeros(len(index.term_ids), dtype=bool)
    for lane, p in enumerate(present):
        mask[:] = False
        mask[index.ancestors(p)] = True
        sim[:, lane] = np.maximum.reduceat(anc_ic * mask[index.anc_idx], starts)

    reverse = sim.max(axis=1) * index.inv_ic
    n = index.n_diseases
    fwd = np.zeros(n, dtype=np.float64)
    if index.starts_nonempty.size:
        for lane in range(k):
            fwd[index.nonempty] += lane_w[lane] * np.maximum.reduceat(
                sim[index.ann_term, lane] * index.ann_factor, index.starts_nonempty
            )
    rev = np.bincount(index.ann_dis, index.ann_f * reverse[index.ann_term], n)
    scores = scorer.GAMMA * fwd + (1 - scorer.GAMMA) * rev / (
        scorer.F0 + index.freq_sum
    )
    return scorer.ScoredProfile(
        scores=scores, lanes=present, lane_weights=list(w), sim=sim
    )


def _reference_gene_scores(
    index: DiseaseIndex, scores: np.ndarray
) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    for gene, ds in index.gene_diseases.items():
        if not ds:
            continue
        best = max(ds, key=lambda d: (round(float(scores[d]), 12), -d))
        out[gene] = (float(scores[best]), best)
    return out


def _make_diamond_index(
    gene_diseases: dict[str, list[int]] | None = None,
) -> DiseaseIndex:
    """Synthetic DAG with zero-IC root, diamond inheritance, and identical-IC ancestors.

    DAG edges (child -> parents):
      0: root (ic=0.0)
      1: A -> 0 (ic=0.5)
      2: B -> 0 (ic=0.5)  # identical IC to A
      3: C -> 1, 2 (ic=1.2)  # diamond child of A and B
      4: D -> 1, 2 (ic=1.8)  # second diamond child of A and B
      5: E -> 3, 4 (ic=2.5)  # double diamond
      6: F -> 2 (ic=0.0)     # zero-IC non-root node whose ancestor B has ic=0.5
      7: G -> 6 (ic=3.0)
    """
    ancestors = [
        [0],
        [0, 1],
        [0, 2],
        [0, 1, 2, 3],
        [0, 1, 2, 4],
        [0, 1, 2, 3, 4, 5],
        [0, 2, 6],
        [0, 2, 6, 7],
    ]
    anc_ptr = np.zeros(len(ancestors) + 1, dtype=np.int32)
    anc_flat: list[int] = []
    for i, a in enumerate(ancestors):
        anc_flat.extend(a)
        anc_ptr[i + 1] = len(anc_flat)
    ic = np.array([0.0, 0.5, 0.5, 1.2, 1.8, 2.5, 0.0, 3.0], dtype=np.float64)
    self_ic = np.array([max(ic[a] for a in anc) for anc in ancestors], dtype=np.float64)
    # 5 diseases (including one empty disease at index 4)
    dis_anns = [
        [(3, 1.0), (7, 0.5)],
        [(4, 0.8), (2, 1.0)],
        [(5, 1.0)],
        [(3, 1.0), (7, 0.5)],  # identical annotations to disease 0 -> exact score tie
        [],
    ]
    dis_ptr = np.zeros(len(dis_anns) + 1, dtype=np.int32)
    ann_term: list[int] = []
    ann_f: list[float] = []
    for i, rows in enumerate(dis_anns):
        for t, f in rows:
            ann_term.append(t)
            ann_f.append(f)
        dis_ptr[i + 1] = len(ann_term)

    if gene_diseases is None:
        gene_diseases = {
            "G_TIE_UNSORTED": [3, 0, 1],
            "G_SINGLE": [2],
            "G_ALL_UNSORTED": [4, 2, 1, 3, 0],
        }
    return DiseaseIndex(
        term_ids=[f"HP:{i:07d}" for i in range(len(ancestors))],
        term_labels=[f"T{i}" for i in range(len(ancestors))],
        aliases={},
        ic=ic,
        self_ic=self_ic,
        anc_ptr=anc_ptr,
        anc_idx=np.asarray(anc_flat, dtype=np.int32),
        disease_ids=[f"OMIM:{100000 + i}" for i in range(len(dis_anns))],
        disease_labels=[f"D{i}" for i in range(len(dis_anns))],
        dis_ptr=dis_ptr,
        ann_term=np.asarray(ann_term, dtype=np.int32),
        ann_f=np.asarray(ann_f, dtype=np.float64),
        ann_source=np.ones(len(ann_term), dtype=np.int8),
        gene_diseases=gene_diseases,
        twins={},
    )


def test_diamond_dag_exact_bit_parity() -> None:
    ix = _make_diamond_index()
    profiles = [
        {3: 1.0},
        {5: 1.0, 7: 2.0},
        {1: 1.0, 2: 1.0, 6: 1.5},
        {4: 1.0, 7: 1.0},
        {0: 1.0, 6: 1.0},
    ]
    for weights in profiles:
        got = scorer.score(ix, weights)
        ref = _reference_score(ix, weights)
        assert got is not None and ref is not None
        assert float(np.max(np.abs(got.sim - ref.sim))) == 0.0
        assert float(np.max(np.abs(got.scores - ref.scores))) == 0.0
        assert scorer.gene_scores(ix, got.scores) == _reference_gene_scores(
            ix, ref.scores
        )


def test_gene_scores_ties_within_1e13_and_unsorted_lists() -> None:
    ix = _make_diamond_index(
        gene_diseases={
            "G_EXACT_TIE": [3, 0],
            "G_NEAR_TIE_UNSORTED": [4, 2, 1],
            "G_DISTINCT": [4, 3, 2],
            "G_EMPTY_LIST": [],
        }
    )
    # Diseases 1 and 2 differ by 2e-13 (within 1e-12 rounding window -> smallest d=1 wins).
    # Disease 4 is strictly smaller; diseases 0 and 3 are an exact tie -> smallest d=0 wins.
    scores = np.array([0.5, 0.75 + 1e-13, 0.75 + 3e-13, 0.5, 0.25], dtype=np.float64)
    got = scorer.gene_scores(ix, scores)
    ref = _reference_gene_scores(ix, scores)

    assert got == ref
    assert got["G_EXACT_TIE"] == (0.5, 0)
    assert got["G_NEAR_TIE_UNSORTED"] == (float(scores[1]), 1)
    assert got["G_DISTINCT"] == (float(scores[2]), 2)
    assert "G_EMPTY_LIST" not in got


def test_gene_scores_nan_handling() -> None:
    ix = _make_diamond_index(
        gene_diseases={
            "G_MIXED_NAN_FIRST": [0, 2, 1],
            "G_MIXED_NEG": [4, 0],
            "G_ALL_NAN_UNSORTED": [3, 0],
            "G_SINGLE_NAN": [3],
        }
    )
    scores = np.array([np.nan, 0.4, np.nan, np.nan, -0.2], dtype=np.float64)

    got = scorer.gene_scores(ix, scores)

    assert got["G_MIXED_NAN_FIRST"] == (0.4, 1)
    assert got["G_MIXED_NEG"] == (-0.2, 4)

    all_nan_score, all_nan_dis = got["G_ALL_NAN_UNSORTED"]
    assert math.isnan(all_nan_score)
    assert all_nan_dis == 0

    single_nan_score, single_nan_dis = got["G_SINGLE_NAN"]
    assert math.isnan(single_nan_score)
    assert single_nan_dis == 3


def test_empty_index_and_empty_gene_diseases() -> None:
    empty = DiseaseIndex(
        term_ids=[],
        term_labels=[],
        aliases={},
        ic=np.array([], dtype=np.float64),
        self_ic=np.array([], dtype=np.float64),
        anc_ptr=np.array([0], dtype=np.int32),
        anc_idx=np.array([], dtype=np.int32),
        disease_ids=[],
        disease_labels=[],
        dis_ptr=np.array([0], dtype=np.int32),
        ann_term=np.array([], dtype=np.int32),
        ann_f=np.array([], dtype=np.float64),
        ann_source=np.array([], dtype=np.int8),
        gene_diseases={},
        twins={},
    )
    assert empty.desc_ptr.tolist() == [0]
    assert empty.desc_idx.size == 0
    assert scorer.gene_scores(empty, np.array([], dtype=np.float64)) == {}

    no_edges = DiseaseIndex(
        term_ids=["HP:0000001", "HP:0000002"],
        term_labels=["T1", "T2"],
        aliases={},
        ic=np.array([0.0, 1.0], dtype=np.float64),
        self_ic=np.array([0.0, 1.0], dtype=np.float64),
        anc_ptr=np.array([0, 0, 0], dtype=np.int32),
        anc_idx=np.array([], dtype=np.int32),
        disease_ids=["OMIM:1"],
        disease_labels=["D1"],
        dis_ptr=np.array([0, 0], dtype=np.int32),
        ann_term=np.array([], dtype=np.int32),
        ann_f=np.array([], dtype=np.float64),
        ann_source=np.array([], dtype=np.int8),
        gene_diseases={},
        twins={},
    )
    assert no_edges.desc_ptr.tolist() == [0, 0, 0]
    assert no_edges.desc_idx.size == 0
    assert scorer.gene_scores(no_edges, np.array([0.0], dtype=np.float64)) == {}


@pytest.mark.skipif(
    not index_exists(REAL_INDEX_DIR),
    reason="Real disease_index not present on disk",
)
def test_real_disease_index_exact_parity() -> None:
    ix = load_index(REAL_INDEX_DIR)
    rng = np.random.default_rng(42)
    usable = np.flatnonzero(ix.self_ic > 0)

    for k in (1, 5, 20):
        chosen = rng.choice(usable, size=k, replace=False).tolist()
        weights = {t: (2.0 if i == 0 else 1.0) for i, t in enumerate(chosen)}
        got = scorer.score(ix, weights)
        ref = _reference_score(ix, weights)
        assert got is not None and ref is not None
        assert float(np.max(np.abs(got.sim - ref.sim))) == 0.0
        assert float(np.max(np.abs(got.scores - ref.scores))) == 0.0
        got_genes = scorer.gene_scores(ix, got.scores)
        ref_genes = _reference_gene_scores(ix, ref.scores)
        assert got_genes == ref_genes
