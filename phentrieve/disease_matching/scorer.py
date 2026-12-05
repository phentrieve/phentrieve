"""Phenotype similarity scorer (VarLens phenotype scoring v2, shipped setting).

Phentrieve's copy of the issue #451 port. The setting is frozen: tau = 1, background
correction off, exclusions ``conflictsOnly`` (excluded terms never change the score).

    sim(a, b) = IC(MICA(a, b)), IC from phenotype.hpoa (diseases propagate to ancestors)
    r(p, d)   = max_t sim(p, t) * (1 - a_f + a_f * f(d, t)) / IC(p)
    Fwd(d)    = sum_p w_p IC(p) r(p, d) / sum_p w_p IC(p)
    Rev(d)    = sum_t f(d, t) max_p sim(p, t) / IC(t) / (f0 + sum_t f(d, t))
    S(d)      = gamma Fwd(d) + (1 - gamma) Rev(d);  S(gene) = max over its diseases
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phentrieve.disease_matching.index import DiseaseIndex

GAMMA = 0.55
F0 = 1.0
KEY_WEIGHT = 2.0
SCORER_VERSION = "varlens-v2-shipped/phentrieve-1"


@dataclass
class ScoredProfile:
    """Disease scores plus what the explanation needs."""

    scores: np.ndarray  # S(d) for every disease
    lanes: list[int]  # present term indices after ancestor pruning
    lane_weights: list[float]
    sim: np.ndarray  # (n_terms, lanes): IC of the MICA of term t and lane l


def prepare(
    index: DiseaseIndex, weights: dict[int, float]
) -> tuple[list[int], list[float]]:
    """Drop present terms that are ancestors of other present terms; the descendant keeps the max weight."""
    w = {t: v for t, v in weights.items() if index.self_ic[t] > 0}
    terms = list(w)
    weight = [w[t] for t in terms]
    dropped = [False] * len(terms)
    for i, q in enumerate(terms):
        anc = set(index.ancestors(q).tolist())
        for j, p in enumerate(terms):
            if j != i and p in anc:
                dropped[j] = True
                weight[i] = max(weight[i], weight[j])
    keep = [i for i in range(len(terms)) if not dropped[i]]
    return [terms[i] for i in keep], [weight[i] for i in keep]


def score(index: DiseaseIndex, weights: dict[int, float]) -> ScoredProfile | None:
    """Score every disease; ``weights`` maps present term indices to w_p. None without a usable term."""
    present, w = prepare(index, weights)
    if not present:
        return None
    k = len(present)
    anc_ic = index.ic[index.anc_idx]
    starts = index.anc_ptr[:-1]
    sim = np.empty((len(index.term_ids), k))
    mask = np.zeros(len(index.term_ids), dtype=bool)
    for lane, p in enumerate(present):
        mask[:] = False
        mask[index.ancestors(p)] = True
        sim[:, lane] = np.maximum.reduceat(anc_ic * mask[index.anc_idx], starts)
    p_idx = np.asarray(present)
    lane_w = np.asarray(w) * index.self_ic[p_idx]
    lane_w = lane_w / lane_w.sum() / index.self_ic[p_idx]
    with np.errstate(divide="ignore"):
        inv_ic = np.where(index.self_ic > 0, 1 / index.self_ic, 0.0)
    reverse = sim.max(axis=1) * inv_ic
    n = index.n_diseases
    nonempty = np.diff(index.dis_ptr) > 0
    # One lane at a time: an (annotations x lanes) temporary would cost hundreds of MB.
    lane_max = np.zeros((n, k))
    starts_nonempty = index.dis_ptr[:-1][nonempty]
    for lane in range(k):
        lane_max[nonempty, lane] = np.maximum.reduceat(
            sim[index.ann_term, lane] * index.ann_factor, starts_nonempty
        )
    rev = np.bincount(index.ann_dis, index.ann_f * reverse[index.ann_term], n)
    fwd = lane_max @ lane_w
    scores = GAMMA * fwd + (1 - GAMMA) * rev / (F0 + index.freq_sum)
    return ScoredProfile(scores=scores, lanes=present, lane_weights=list(w), sim=sim)


def gene_scores(
    index: DiseaseIndex, scores: np.ndarray
) -> dict[str, tuple[float, int]]:
    """Gene -> (max score over its diseases, the disease that reaches it)."""
    out: dict[str, tuple[float, int]] = {}
    for gene, ds in index.gene_diseases.items():
        best = max(ds, key=lambda d: (round(float(scores[d]), 12), -d))
        out[gene] = (float(scores[best]), best)
    return out


def _score_disease_prefixes(
    index: DiseaseIndex,
    d: int,
    seq_ancs: list[set[int]],
    seq_ics: list[float],
    anc_sets: dict[int, set[int]],
    ann_inv_ic: np.ndarray,
) -> list[float]:
    """Exact S(d) for every prefix 1..len(seq_ancs) in one incremental pass."""
    k_len = len(seq_ancs)
    lo, hi = int(index.dis_ptr[d]), int(index.dis_ptr[d + 1])
    if lo == hi:
        return [0.0] * k_len
    terms = index.ann_term[lo:hi]
    factors = index.ann_factor[lo:hi]
    freqs = index.ann_f[lo:hi]
    inv_ics = ann_inv_ic[lo:hi]
    ic = index.ic
    n_ann = hi - lo
    term_ancs = [anc_sets[int(t)] for t in terms]
    rev_max = [0.0] * n_ann
    denom_rev = F0 + float(index.freq_sum[d])
    fwd_sum = 0.0
    ic_sum = 0.0
    out: list[float] = []
    for p_anc, p_ic in zip(seq_ancs, seq_ics, strict=True):
        best_lane = 0.0
        for i, t_anc in enumerate(term_ancs):
            common = p_anc & t_anc
            sim = float(max(ic[c] for c in common)) if common else 0.0
            if sim > rev_max[i]:
                rev_max[i] = sim
            val = sim * float(factors[i])
            if val > best_lane:
                best_lane = val
        fwd_sum += best_lane
        ic_sum += p_ic
        rev = sum(
            float(freqs[i]) * rev_max[i] * float(inv_ics[i]) for i in range(n_ann)
        )
        out.append(float(GAMMA * (fwd_sum / ic_sum) + (1.0 - GAMMA) * rev / denom_rev))
    return out


def build_empirical_null(
    index: DiseaseIndex,
    *,
    max_k: int = 20,
    n_draws: int = 2000,
    seed: int = 20261205,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Precompute query-size-stratified empirical null score tables (disease and gene).

    shortcut: pooled disease/gene null across the universe rather than per-disease null;
    upgrade if per-disease calibration is needed.
    """
    if n_draws <= 0 or max_k <= 0 or index.n_diseases == 0 or len(index.ann_term) == 0:
        return None
    n_terms = len(index.term_ids)
    ann_counts = np.bincount(index.ann_term, minlength=n_terms).astype(np.float64)
    ann_counts[index.self_ic <= 0] = 0.0
    cand_terms = np.flatnonzero(ann_counts > 0)
    if len(cand_terms) == 0:
        return None
    probs = ann_counts[cand_terms] / ann_counts[cand_terms].sum()

    # Precompute ancestor sets for annotated terms (used for both antichain check and MICA)
    anc_sets: dict[int, set[int]] = {
        int(t): set(index.ancestors(int(t)).tolist()) for t in cand_terms
    }
    with np.errstate(divide="ignore"):
        inv_ic = np.where(index.self_ic > 0, 1.0 / index.self_ic, 0.0)
    ann_inv_ic = inv_ic[index.ann_term]

    non_twin_diseases = [d for d in range(index.n_diseases) if d not in index.twin_of]
    if not non_twin_diseases:
        non_twin_diseases = list(range(index.n_diseases))
    gene_disease_lists = [
        index.gene_diseases[g]
        for g in sorted(index.gene_diseases)
        if index.gene_diseases[g]
    ]

    rng = np.random.default_rng(seed)
    dis_draws: list[list[float]] = [[] for _ in range(max_k)]
    gene_draws: list[list[float]] = [[] for _ in range(max_k)]
    n_cand = len(cand_terms)

    for _ in range(n_draws):
        perm = rng.choice(
            cand_terms, size=min(n_cand, max_k * 4), replace=False, p=probs
        )
        seq: list[int] = []
        seq_ancs: list[set[int]] = []
        seq_ics: list[float] = []
        for raw_t in perm:
            t = int(raw_t)
            t_anc = anc_sets[t]
            if any((t in a or s in t_anc) for s, a in zip(seq, seq_ancs, strict=True)):
                continue
            seq.append(t)
            seq_ancs.append(t_anc)
            seq_ics.append(float(index.self_ic[t]))
            if len(seq) == max_k:
                break
        if not seq:
            continue

        d_pick = non_twin_diseases[int(rng.integers(len(non_twin_diseases)))]
        d_group = [d_pick, *index.twins.get(d_pick, ())]
        d_prefix_lists = [
            _score_disease_prefixes(index, m, seq_ancs, seq_ics, anc_sets, ann_inv_ic)
            for m in d_group
        ]
        for k_idx in range(len(seq)):
            dis_draws[k_idx].append(max(vals[k_idx] for vals in d_prefix_lists))

        if gene_disease_lists:
            g_group = gene_disease_lists[int(rng.integers(len(gene_disease_lists)))]
            g_prefix_lists = [
                _score_disease_prefixes(
                    index, m, seq_ancs, seq_ics, anc_sets, ann_inv_ic
                )
                for m in g_group
            ]
            for k_idx in range(len(seq)):
                gene_draws[k_idx].append(max(vals[k_idx] for vals in g_prefix_lists))

    # Keep only prefix sizes k where every draw produced an antichain of length >= k
    usable_k = sum(1 for row in dis_draws if len(row) == n_draws)
    if usable_k == 0:
        return None
    null_dis = np.sort(np.asarray(dis_draws[:usable_k], dtype=np.float32), axis=1)
    if gene_disease_lists and all(len(row) == n_draws for row in gene_draws[:usable_k]):
        null_gene = np.sort(np.asarray(gene_draws[:usable_k], dtype=np.float32), axis=1)
    else:
        null_gene = null_dis.copy()
    return null_dis, null_gene


def empirical_p_value(
    null_table: np.ndarray | None, k: int, observed_score: float
) -> float | None:
    """Display-only Phipson-Smyth empirical p-value from a precomputed sorted null table."""
    if null_table is None or null_table.size == 0 or k <= 0:
        return None
    row = null_table[min(k, null_table.shape[0]) - 1]
    n_draws = int(row.shape[0])
    # Count null draws >= observed_score (float32 comparison matches stored null precision)
    idx = int(np.searchsorted(row, np.float32(observed_score), side="left"))
    n_ge = n_draws - idx
    return float((n_ge + 1) / (n_draws + 1))


def avg_rank(values: np.ndarray, i: int) -> float:
    """1-based rank of values[i], ties averaged; rounded to 1e-12 so summation noise never splits a tie."""
    v = np.round(values, 12)
    return float((v > v[i]).sum() + ((v == v[i]).sum() + 1) / 2)
