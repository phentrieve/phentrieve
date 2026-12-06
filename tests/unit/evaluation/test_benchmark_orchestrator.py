from __future__ import annotations

from pathlib import Path

import pandas as pd

from phentrieve.evaluation import benchmark_orchestrator


def test_orchestrate_benchmark_uses_results_dir_override_for_dirs_and_csv(
    tmp_path: Path, monkeypatch
) -> None:
    default_data_dir = tmp_path / "default_data"
    override_results_dir = tmp_path / "custom_results"
    test_file = tmp_path / "cases.json"
    test_file.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(
        benchmark_orchestrator, "get_default_data_dir", lambda: default_data_dir
    )
    monkeypatch.setattr(
        benchmark_orchestrator, "get_default_index_dir", lambda: tmp_path / "indexes"
    )
    monkeypatch.setattr(
        benchmark_orchestrator,
        "get_default_results_dir",
        lambda: default_data_dir / "results",
    )
    monkeypatch.setattr(
        benchmark_orchestrator,
        "run_evaluation",
        lambda **kwargs: {"model_name": kwargs["model_name"], "mrr": 0.9},
    )
    monkeypatch.setattr(
        benchmark_orchestrator,
        "compare_models",
        lambda results_list: pd.DataFrame(results_list),
    )

    result = benchmark_orchestrator.orchestrate_benchmark(
        test_file=str(test_file),
        model_list="model-a,model-b",
        results_dir_override=str(override_results_dir),
    )

    assert isinstance(result, list)
    assert len(result) == 2
    assert (override_results_dir / "summaries").is_dir()
    assert (override_results_dir / "detailed").is_dir()
    assert list(override_results_dir.glob("benchmark_comparison_*.csv"))
    assert not (default_data_dir / "results").exists()
