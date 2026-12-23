"""Defaults and result reporting of ``phentrieve benchmark run``."""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from phentrieve import config
from phentrieve.cli.benchmark_commands import _display_vector_comparison, app

pytestmark = pytest.mark.unit


@pytest.fixture
def run(mocker):
    orchestrate = mocker.patch(
        "phentrieve.evaluation.benchmark_orchestrator.orchestrate_benchmark"
    )
    mocker.patch("phentrieve.cli.benchmark_commands._save_vector_comparison")

    def invoke(result: Any, *args: str):
        orchestrate.return_value = result
        return CliRunner().invoke(app, list(args)), orchestrate

    return invoke


@pytest.mark.parametrize("command", ["run", "compare-vectors"])
def test_configured_scoring_is_the_default(run, command):
    _, orchestrate = run({"model_name": "m"}, command)

    kwargs = orchestrate.call_args.kwargs
    assert kwargs["similarity_threshold"] == config.DEFAULT_SIMILARITY_THRESHOLD
    assert kwargs["similarity_formula"] == config.DEFAULT_SIMILARITY_FORMULA


def test_configured_index_is_the_default(run):
    _, orchestrate = run({"model_name": "m"}, "run")
    kwargs = orchestrate.call_args.kwargs
    assert kwargs["multi_vector"] is config.DEFAULT_MULTI_VECTOR
    assert kwargs["aggregation_strategy"] == config.DEFAULT_AGGREGATION_STRATEGY

    _, orchestrate = run({"model_name": "m"}, "run", "--no-multi-vector")
    assert orchestrate.call_args.kwargs["multi_vector"] is False


def _result(status: str | None, failed: int = 0) -> dict[str, Any]:
    result: dict[str, Any] = {"model_name": "m", "failed_cases": failed}
    if status:
        result["status"] = status
    return result


@pytest.mark.parametrize("status", ["complete", None])
def test_complete_run_is_a_success(run, status):
    result, _ = run(_result(status), "run")
    assert result.exit_code == 0
    assert "completed successfully" in result.stdout


@pytest.mark.parametrize(("status", "exit_code"), [("partial", 0), ("failed", 1)])
def test_incomplete_run_is_not_called_a_success(run, status, exit_code):
    result, _ = run(_result(status, 3), "run")
    assert result.exit_code == exit_code
    assert f"{status}: 3 case(s) failed" in result.stderr
    assert "successfully" not in result.output


def test_one_failed_model_of_several(run):
    result, _ = run([_result("complete"), _result("failed", 9)], "run")
    assert result.exit_code == 0
    assert "1 of 2 benchmarks completed" in result.stdout
    assert "successfully" not in result.output


@pytest.mark.parametrize(("value", "shown"), [(None, "n/a"), (0.0, "0.0000")])
def test_missing_ontology_similarity_is_not_shown_as_zero(capsys, value, shown):
    result = {f"avg_hit_rate_dense@{k}": 0.5 for k in (1, 3, 5, 10)}
    result["avg_mrr_dense"] = 0.5
    if value is not None:
        result["avg_max_ont_similarity_dense@1"] = value

    _display_vector_comparison([result])

    assert shown in capsys.readouterr().out
