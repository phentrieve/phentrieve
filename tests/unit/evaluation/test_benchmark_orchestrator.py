from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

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
        pd.DataFrame,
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


@pytest.fixture
def orchestrate(tmp_path, monkeypatch):
    """Benchmark models of which "crash" raises and "empty" returns nothing."""
    test_file = tmp_path / "cases.json"
    test_file.write_text("[]", encoding="utf-8")

    def run_evaluation(*, model_name, **kwargs):
        if model_name == "crash":
            raise OSError("no such model")
        if model_name == "empty":
            return None
        return {"model_name": model_name, "model_slug": model_name, "mrr_dense": [1]}

    monkeypatch.setattr(benchmark_orchestrator, "run_evaluation", run_evaluation)
    return lambda **kwargs: benchmark_orchestrator.orchestrate_benchmark(
        test_file=str(test_file), results_dir_override=str(tmp_path / "r"), **kwargs
    )


def test_models_that_cannot_be_evaluated_are_reported(orchestrate, tmp_path) -> None:
    result = orchestrate(model_list="a,crash,empty,b")

    assert [entry["model_name"] for entry in result] == ["a", "crash", "empty", "b"]
    assert [entry.get("status") for entry in result] == [None, "failed", "failed", None]
    assert result[1]["error"] == "no such model"
    # The comparison table contains the models that have scores.
    (table,) = (tmp_path / "r").glob("benchmark_comparison_*.csv")
    assert list(pd.read_csv(table)["Model"]) == ["a", "b"]


def test_one_scored_model_of_several_still_shows_the_failure(orchestrate) -> None:
    result = orchestrate(model_list="a,crash")
    assert [entry.get("status") for entry in result] == [None, "failed"]


@pytest.mark.parametrize("model_name", ["crash", "empty"])
def test_single_model_failure_is_reported(orchestrate, model_name) -> None:
    assert orchestrate(model_name=model_name)["status"] == "failed"


def test_single_model_success_is_returned_alone(orchestrate) -> None:
    result = orchestrate(model_name="a")
    assert (result["model_name"], "error" in result) == ("a", False)
