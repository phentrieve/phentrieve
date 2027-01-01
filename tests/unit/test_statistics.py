"""
Unit tests for statistical analysis utilities (bootstrap CI, significance tests).

Tests cover:
- Bootstrap confidence interval calculation
- Paired bootstrap significance testing
- CI calculation for all benchmark metrics
- Model comparison with significance tests
- Edge cases (empty data, single value, identical distributions)
"""

import numpy as np
import pytest

from phentrieve.evaluation.statistics import (
    bootstrap_confidence_interval,
    calculate_bootstrap_ci_for_metrics,
    paired_permutation_test,
)

pytestmark = pytest.mark.unit

# ============================================================================
# Bootstrap Confidence Interval Tests
# ============================================================================


def test_bootstrap_ci_basic():
    """Bootstrap CI should produce interval around mean for normal data."""
    values = [0.5, 0.6, 0.7, 0.8, 0.9]
    point, ci_lower, ci_upper = bootstrap_confidence_interval(
        values, n_bootstrap=1000, confidence_level=0.95
    )

    # Point estimate should be close to mean
    assert point == pytest.approx(np.mean(values), abs=1e-6)

    # CI should contain the mean
    assert ci_lower <= point <= ci_upper

    # CI width should be reasonable (not too wide or narrow)
    ci_width = ci_upper - ci_lower
    assert 0 < ci_width < 1.0


def test_bootstrap_ci_empty_values():
    """Bootstrap CI should return zeros for empty input."""
    point, ci_lower, ci_upper = bootstrap_confidence_interval([])
    assert point == 0.0
    assert ci_lower == 0.0
    assert ci_upper == 0.0


def test_bootstrap_ci_single_value():
    """Bootstrap CI should collapse to single value when only one data point."""
    values = [0.75]
    point, ci_lower, ci_upper = bootstrap_confidence_interval(values, n_bootstrap=100)

    # All should be the same value
    assert point == pytest.approx(0.75, abs=1e-6)
    assert ci_lower == pytest.approx(0.75, abs=1e-6)
    assert ci_upper == pytest.approx(0.75, abs=1e-6)


def test_bootstrap_ci_confidence_levels():
    """Wider confidence level should produce wider interval."""
    values = [0.1, 0.3, 0.5, 0.7, 0.9]

    _, ci_lower_95, ci_upper_95 = bootstrap_confidence_interval(
        values, n_bootstrap=1000, confidence_level=0.95
    )
    _, ci_lower_80, ci_upper_80 = bootstrap_confidence_interval(
        values, n_bootstrap=1000, confidence_level=0.80
    )

    # 95% CI should be wider than 80% CI
    width_95 = ci_upper_95 - ci_lower_95
    width_80 = ci_upper_80 - ci_lower_80
    assert width_95 >= width_80


def test_bootstrap_ci_reasonable_bounds():
    """Bootstrap CI should produce reasonable confidence bounds."""
    values = [0.1, 0.2, 0.3, 0.4, 0.5]

    point, ci_lower, ci_upper = bootstrap_confidence_interval(values, n_bootstrap=1000)

    # Point estimate should be mean
    assert point == pytest.approx(np.mean(values), abs=1e-6)
    # CI should contain the point estimate
    assert ci_lower <= point <= ci_upper
    # CI bounds should be within data range (with some tolerance)
    assert ci_lower >= 0.0
    assert ci_upper <= 1.0


def test_bootstrap_ci_deterministic_point_estimate():
    """Bootstrap CI point estimate should always equal the mean."""
    values = [0.5, 0.6, 0.7, 0.8, 0.9]

    # Run multiple times - point estimate should always be the same
    point1, _, _ = bootstrap_confidence_interval(values, n_bootstrap=100)
    point2, _, _ = bootstrap_confidence_interval(values, n_bootstrap=100)

    # Point estimates should be identical (they're just the mean)
    assert point1 == pytest.approx(point2, abs=1e-6)
    assert point1 == pytest.approx(np.mean(values), abs=1e-6)


def test_bootstrap_ci_high_variance_data():
    """Bootstrap CI should produce wider intervals for high variance data."""
    low_variance = [0.50, 0.51, 0.49, 0.50, 0.51]
    high_variance = [0.10, 0.90, 0.20, 0.80, 0.50]

    _, lower_lv, upper_lv = bootstrap_confidence_interval(
        low_variance, n_bootstrap=1000
    )
    _, lower_hv, upper_hv = bootstrap_confidence_interval(
        high_variance, n_bootstrap=1000
    )

    width_lv = upper_lv - lower_lv
    width_hv = upper_hv - lower_hv

    # High variance should have wider CI
    assert width_hv > width_lv


# ============================================================================
# Paired Permutation Test
# ============================================================================


def test_paired_test_finds_no_difference_in_identical_scores():
    values = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    result = paired_permutation_test(values, values)

    assert result.p_value == 1.0
    assert result.significant is False


def test_paired_test_exact_p_value_of_six_equal_differences():
    """Only all-plus and all-minus of the 2**6 sign patterns are as extreme."""
    result = paired_permutation_test([0.9] * 6, [0.1] * 6)

    assert result.exact
    assert result.p_value == pytest.approx(2 / 64)
    assert result.significant is True


def test_paired_test_exact_p_value_counts_every_sign_pattern():
    """Differences 1..5 and -6 sum to 9 of 21.

    For a pattern whose negative ranks sum to s the total is 21 - 2s, so at least
    as extreme means s <= 6 or s >= 15. Subsets of {1..6} with sum 0..6 number
    1, 1, 1, 2, 2, 3, 4 = 14, hence p = 2 * 14 / 64.
    """
    result = paired_permutation_test([1.0, 2.0, 3.0, 4.0, 5.0, 0.0], [0.0] * 5 + [6.0])

    assert result.p_value == pytest.approx(28 / 64)
    assert result.significant is False


@pytest.mark.parametrize("n_pairs", [0, 1, 3, 5])
def test_paired_test_gives_no_verdict_on_too_few_documents(n_pairs):
    """Below six pairs even the clearest difference cannot reach p < 0.05."""
    result = paired_permutation_test([1.0] * n_pairs, [0.0] * n_pairs)

    assert not result.sufficient_data
    assert result.p_value is None
    assert result.significant is None
    assert result.n_pairs == n_pairs


def test_paired_test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="Must have same number of queries"):
        paired_permutation_test([0.5, 0.6, 0.7], [0.5, 0.6])


def test_paired_test_is_reproducible_and_symmetric_when_sampling():
    rng = np.random.default_rng(1)
    values_a = rng.normal(0.6, 0.1, 40).tolist()
    values_b = rng.normal(0.5, 0.1, 40).tolist()

    first = paired_permutation_test(values_a, values_b, n_permutations=500)

    assert not first.exact
    assert first == paired_permutation_test(values_a, values_b, n_permutations=500)
    swapped = paired_permutation_test(values_b, values_a, n_permutations=500)
    assert swapped.p_value == first.p_value


@pytest.mark.parametrize("n_pairs", [6, 10, 30])
def test_paired_test_false_positive_rate_stays_at_the_nominal_level(n_pairs):
    """Two equally good systems must differ "significantly" in at most ~5% of runs."""
    rng = np.random.default_rng(7)
    runs = 400
    false_positives = 0
    for _ in range(runs):
        shared = rng.normal(0, 1, n_pairs)
        outcome = paired_permutation_test(
            shared + rng.normal(0, 1, n_pairs),
            shared + rng.normal(0, 1, n_pairs),
            n_permutations=500,
        )
        false_positives += bool(outcome.significant)

    # Three standard errors above 5% for 400 runs.
    assert false_positives / runs <= 0.05 + 3 * (0.05 * 0.95 / runs) ** 0.5


def test_paired_test_detects_a_real_difference():
    rng = np.random.default_rng(11)
    detected = 0
    for _ in range(100):
        base = rng.normal(0.5, 0.1, 30)
        better = base + rng.normal(0.1, 0.1, 30)
        detected += bool(
            paired_permutation_test(better, base, n_permutations=500).significant
        )
    assert detected >= 95


# ============================================================================
# Calculate Bootstrap CI for All Metrics
# ============================================================================


@pytest.fixture
def mock_benchmark_results():
    """Mock benchmark results with all metric types."""
    return {
        "mrr_dense": [0.5, 0.6, 0.7],
        "hit_rate_dense@1": [0.3, 0.4, 0.5],
        "hit_rate_dense@3": [0.5, 0.6, 0.7],
        "hit_rate_dense@5": [0.6, 0.7, 0.8],
        "hit_rate_dense@10": [0.7, 0.8, 0.9],
        "ndcg_dense@1": [0.3, 0.4, 0.5],
        "ndcg_dense@3": [0.5, 0.6, 0.7],
        "ndcg_dense@5": [0.6, 0.7, 0.8],
        "ndcg_dense@10": [0.7, 0.8, 0.9],
        "recall_dense@1": [0.2, 0.3, 0.4],
        "recall_dense@3": [0.4, 0.5, 0.6],
        "recall_dense@5": [0.5, 0.6, 0.7],
        "recall_dense@10": [0.6, 0.7, 0.8],
        "precision_dense@1": [0.9, 1.0, 1.0],
        "precision_dense@3": [0.8, 0.9, 1.0],
        "precision_dense@5": [0.7, 0.8, 0.9],
        "precision_dense@10": [0.6, 0.7, 0.8],
        "map_dense@1": [0.3, 0.4, 0.5],
        "map_dense@3": [0.5, 0.6, 0.7],
        "map_dense@5": [0.6, 0.7, 0.8],
        "map_dense@10": [0.7, 0.8, 0.9],
        "max_ont_similarity_dense@1": [0.7, 0.8, 0.9],
        "max_ont_similarity_dense@3": [0.8, 0.9, 1.0],
        "max_ont_similarity_dense@5": [0.9, 1.0, 1.0],
        "max_ont_similarity_dense@10": [1.0, 1.0, 1.0],
    }


def test_calculate_bootstrap_ci_all_metrics(mock_benchmark_results):
    """CI calculation should process all metric types (dense only)."""
    ci_results = calculate_bootstrap_ci_for_metrics(
        mock_benchmark_results, k_values=(1, 3, 5, 10), n_bootstrap=100
    )

    # Check MRR metric
    assert "mrr_dense" in ci_results

    # Check structure of CI results
    mrr_ci = ci_results["mrr_dense"]
    assert "point_estimate" in mrr_ci
    assert "ci_lower" in mrr_ci
    assert "ci_upper" in mrr_ci
    assert "ci_level" in mrr_ci
    assert mrr_ci["ci_level"] == 0.95


def test_calculate_bootstrap_ci_k_values(mock_benchmark_results):
    """CI calculation should respect k_values parameter."""
    ci_results = calculate_bootstrap_ci_for_metrics(
        mock_benchmark_results, k_values=(1, 5), n_bootstrap=100
    )

    # Should have CIs for k=1 and k=5
    assert "ndcg_dense@1" in ci_results
    assert "ndcg_dense@5" in ci_results

    # Should NOT have CIs for k=3 and k=10
    assert "ndcg_dense@3" not in ci_results
    assert "ndcg_dense@10" not in ci_results


def test_calculate_bootstrap_ci_missing_metrics():
    """CI calculation should handle missing metrics gracefully."""
    minimal_results = {
        "mrr_dense": [0.5, 0.6, 0.7],
        # Missing all other metrics
    }

    ci_results = calculate_bootstrap_ci_for_metrics(
        minimal_results, k_values=(1, 3), n_bootstrap=100
    )

    # Should only have MRR CI
    assert "mrr_dense" in ci_results
    assert len(ci_results) == 1


def test_calculate_bootstrap_ci_empty_lists():
    """CI calculation should skip metrics with empty value lists."""
    results_with_empty = {
        "mrr_dense": [0.5, 0.6, 0.7],
        "ndcg_dense@1": [],  # Empty list
    }

    ci_results = calculate_bootstrap_ci_for_metrics(
        results_with_empty, k_values=(1,), n_bootstrap=100
    )

    # Should have MRR but not NDCG
    assert "mrr_dense" in ci_results
    assert "ndcg_dense@1" not in ci_results


def test_calculate_bootstrap_ci_confidence_level(mock_benchmark_results):
    """CI calculation should respect custom confidence levels."""
    ci_results_95 = calculate_bootstrap_ci_for_metrics(
        mock_benchmark_results, k_values=(1,), n_bootstrap=100, confidence_level=0.95
    )
    ci_results_80 = calculate_bootstrap_ci_for_metrics(
        mock_benchmark_results, k_values=(1,), n_bootstrap=100, confidence_level=0.80
    )

    mrr_95 = ci_results_95["mrr_dense"]
    mrr_80 = ci_results_80["mrr_dense"]

    # 95% CI should be wider than 80% CI
    width_95 = mrr_95["ci_upper"] - mrr_95["ci_lower"]
    width_80 = mrr_80["ci_upper"] - mrr_80["ci_lower"]
    assert width_95 + 0.01 >= width_80


def test_calculate_bootstrap_ci_all_metric_types(mock_benchmark_results):
    """CI calculation should cover all 6 metric types."""
    ci_results = calculate_bootstrap_ci_for_metrics(
        mock_benchmark_results, k_values=(1,), n_bootstrap=100
    )

    # All metric types should be present for k=1
    expected_metrics = [
        "hit_rate_dense@1",
        "max_ont_similarity_dense@1",
        "ndcg_dense@1",
        "recall_dense@1",
        "precision_dense@1",
        "map_dense@1",
    ]

    for metric in expected_metrics:
        assert metric in ci_results
