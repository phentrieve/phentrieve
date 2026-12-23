"""
Statistical analysis utilities for benchmark evaluation.

This module provides functions for calculating confidence intervals and
significance tests for model comparison in information retrieval benchmarks.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


def bootstrap_confidence_interval(
    values: list[float],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int | None = 42,
) -> tuple[float, float, float]:
    """
    Calculate bootstrap confidence interval for a metric.

    Args:
        values: Per-query metric values
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        seed: Optional random seed for reproducibility

    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper)
    """
    if not values:
        return 0.0, 0.0, 0.0

    values_array = np.array(values)
    n = len(values_array)

    # Vectorized bootstrap resampling for performance
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=(n_bootstrap, n), replace=True)
    bootstrap_means = values_array[indices].mean(axis=1)

    # Calculate confidence interval
    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(bootstrap_means, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))
    point_estimate = float(np.mean(values_array))

    return point_estimate, ci_lower, ci_upper


# A two-sided sign-flip test over n pairs cannot go below p = 2 / 2**n. With five
# pairs that is 0.0625, so no result could ever be significant at 0.05.
MIN_PAIRED_OBSERVATIONS = 6
SIGNIFICANCE_LEVEL = 0.05
_MAX_EXACT_PAIRS = 16


@dataclass(frozen=True, slots=True)
class PairedTestResult:
    """Outcome of :func:`paired_permutation_test`.

    ``p_value`` and ``significant`` are ``None`` when there are too few pairs for
    any verdict; that is "insufficient data", not "no difference".
    """

    n_pairs: int
    p_value: float | None
    significant: bool | None
    exact: bool

    @property
    def sufficient_data(self) -> bool:
        return self.p_value is not None


def paired_permutation_test(
    values_a: list[float],
    values_b: list[float],
    n_permutations: int = 10000,
    seed: int | None = 42,
) -> PairedTestResult:
    """Two-sided paired sign-flip permutation test on the mean difference.

    Under the null hypothesis the two systems are exchangeable within each pair,
    so every difference is equally likely to have either sign. The p-value is the
    share of sign assignments whose mean difference is at least as extreme as the
    observed one. All assignments are enumerated for up to 16 non-zero
    differences, which bounds the false-positive rate by the nominal level at any
    sample size; larger samples use ``n_permutations`` random assignments with the
    ``(count + 1) / (n_permutations + 1)`` estimator. Global RNG state is not
    touched.

    Fewer than ``MIN_PAIRED_OBSERVATIONS`` pairs return no verdict.
    """
    if len(values_a) != len(values_b):
        raise ValueError("Must have same number of queries for paired test")

    n_pairs = len(values_a)
    if n_pairs < MIN_PAIRED_OBSERVATIONS:
        return PairedTestResult(n_pairs, None, None, exact=False)

    differences = np.asarray(values_a, dtype=np.float64) - np.asarray(
        values_b, dtype=np.float64
    )
    # Ties do not change under a sign flip, so they carry no evidence.
    differences = differences[differences != 0.0]
    n_nonzero = len(differences)
    # Rounding must not make an assignment that ties the observed sum look less
    # extreme than it.
    threshold = abs(float(differences.sum())) - 1e-9 * float(np.abs(differences).sum())

    exact = n_nonzero <= _MAX_EXACT_PAIRS
    if exact:
        # Assignment i flips pair j when bit j of i is set.
        assignments = np.arange(2**n_nonzero)[:, None] >> np.arange(n_nonzero) & 1
        sums = (1.0 - 2.0 * assignments) @ differences
        p_value = float(np.mean(np.abs(sums) >= threshold))
    else:
        rng = np.random.default_rng(seed)
        count_extreme = 0
        remaining = n_permutations
        while remaining > 0:
            batch = min(2000, remaining)
            signs = rng.integers(0, 2, size=(batch, n_nonzero)) * 2.0 - 1.0
            count_extreme += int(np.sum(np.abs(signs @ differences) >= threshold))
            remaining -= batch
        p_value = (count_extreme + 1) / (n_permutations + 1)

    return PairedTestResult(n_pairs, p_value, p_value < SIGNIFICANCE_LEVEL, exact)


def calculate_bootstrap_ci_for_metrics(
    results: dict[str, Any],
    k_values: tuple[int, ...] = (1, 3, 5, 10),
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int | None = 42,
) -> dict[str, dict[str, float]]:
    """
    Calculate bootstrap confidence intervals for all metrics in benchmark results.

    Args:
        results: Benchmark results dictionary from run_evaluation
        k_values: K values to calculate CIs for
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for CIs
        seed: Optional random seed for reproducibility

    Returns:
        Dictionary with CI information for each metric
    """
    ci_results: dict[str, dict[str, float]] = {}

    # MRR metric
    if "mrr_dense" in results and results["mrr_dense"]:
        point, lower, upper = bootstrap_confidence_interval(
            results["mrr_dense"], n_bootstrap, confidence_level, seed=seed
        )
        ci_results["mrr_dense"] = {
            "point_estimate": point,
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_level": confidence_level,
        }

    # K-dependent metrics
    metric_types = [
        "hit_rate",
        "max_ont_similarity",
        "ndcg",
        "recall",
        "precision",
        "map",
    ]

    for metric_type in metric_types:
        for k in k_values:
            key = f"{metric_type}_dense@{k}"
            if key in results and results[key]:
                point, lower, upper = bootstrap_confidence_interval(
                    results[key], n_bootstrap, confidence_level, seed=seed
                )
                ci_results[key] = {
                    "point_estimate": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "ci_level": confidence_level,
                }

    return ci_results
