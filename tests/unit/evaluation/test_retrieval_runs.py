"""Retrieval benchmark runs must not hide missing data or failed cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.data_processing.test_data_loader import create_sample_test_data
from phentrieve.evaluation import benchmark_orchestrator, metrics, runner
from phentrieve.evaluation.comparison_orchestrator import (
    compare_benchmark_summaries,
    load_benchmark_summaries,
)
from tests.unit.tiny_hpo_db import write_tiny_hpo_db

pytestmark = pytest.mark.unit


class _Retriever:
    """Always finds Status epilepticus, a sibling of the expected Seizure."""

    def query(self, text: str, n_results: int) -> dict:
        if text == "boom":
            raise RuntimeError("query failed")
        return {
            "ids": [["row"]],
            "metadatas": [[{"hpo_id": "HP:0002133", "label": "Status epilepticus"}]],
            "documents": [["Status epilepticus"]],
            "distances": [[0.1]],
            "similarities": [[0.9]],
        }

    def filter_results(self, results: dict, min_similarity=None, **kwargs) -> dict:
        return results


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(path))
    monkeypatch.setattr(runner, "load_embedding_model", lambda **kwargs: object())
    monkeypatch.setattr(
        runner.DenseRetriever, "from_model_name", lambda **kwargs: _Retriever()
    )
    metrics._load_hpo_graph_data_impl.cache_clear()
    yield path
    metrics._load_hpo_graph_data_impl.cache_clear()


def _evaluate(tmp_path: Path, texts: list[str], gold: str = "HP:0001250", **kwargs):
    test_file = tmp_path / "set.json"
    test_file.write_text(
        json.dumps([{"text": t, "expected_hpo_ids": [gold]} for t in texts])
    )
    return runner.run_evaluation(
        model_name="Org/Model",
        test_file=str(test_file),
        k_values=(1,),
        results_dir=tmp_path / "results",
        index_dir=tmp_path,
        **kwargs,
    )


def _summary(tmp_path: Path) -> dict:
    return json.loads(next((tmp_path / "results").rglob("summary.json")).read_text())


def test_ontology_metrics_are_omitted_without_the_hpo_graph(tmp_path, data_dir):
    result = _evaluate(tmp_path, ["seizures"])

    assert result is not None
    assert result["ontology_metrics_available"] is False
    assert result["hit_rate_dense@1"] == [0.0]
    for values in (result, result["confidence_intervals"], _summary(tmp_path)):
        assert not [key for key in values if "max_ont_similarity" in key]
    frame = compare_benchmark_summaries([_summary(tmp_path)])
    assert not [column for column in frame.columns if "MaxOntSim" in column]


def test_ontology_metrics_are_reported_with_the_hpo_graph(tmp_path, data_dir):
    write_tiny_hpo_db(data_dir)

    result = _evaluate(tmp_path, ["seizures"])

    assert result["ontology_metrics_available"] is True
    assert 0.0 < result["avg_max_ont_similarity_dense@1"] < 1.0
    assert _summary(tmp_path)["max_ont_similarity_dense@1"] > 0.0


@pytest.mark.parametrize("aliases", [False, True])
def test_gold_id_mapping_is_recorded(tmp_path, data_dir, aliases):
    db_path = write_tiny_hpo_db(data_dir)
    if aliases:
        with HPODatabase(db_path) as db:
            db.bulk_insert_aliases([("HP:0009999", "HP:0002133", "replaced_by")])

    result = _evaluate(tmp_path, ["seizures"], gold="HP:0009999")

    assert result["hit_rate_dense@1"] == [1.0 if aliases else 0.0]
    for record in (result, _summary(tmp_path)):
        mapping = record["gold_canonicalization"]
        assert mapping["applied"] is aliases
        assert (mapping["remapped"], mapping["missing"]) == (
            (1, 0) if aliases else (0, 1)
        )


@pytest.mark.parametrize(
    ("texts", "status", "failed"),
    [
        (["a", "b"], "complete", 0),
        (["a", "boom", "b"], "partial", 1),
        (["boom", "boom"], "failed", 2),
    ],
)
def test_failed_cases_are_visible_in_summary_and_comparison(
    tmp_path, data_dir, texts, status, failed
):
    result = _evaluate(tmp_path, texts)

    assert (result["status"], result["failed_cases"]) == (status, failed)
    summaries = load_benchmark_summaries(str(tmp_path / "results"))
    row = compare_benchmark_summaries(summaries).iloc[0]
    assert (row["Status"], row["Failed Cases"]) == (status, failed)


def test_comparison_reads_the_status_of_older_summaries_from_the_manifest(
    tmp_path, data_dir
):
    _evaluate(tmp_path, ["a", "boom"])
    path = next((tmp_path / "results").rglob("summary.json"))
    summary = json.loads(path.read_text())
    del summary["status"], summary["failed_cases"]
    path.write_text(json.dumps(summary))

    row = compare_benchmark_summaries(
        load_benchmark_summaries(str(tmp_path / "results"))
    ).iloc[0]

    assert (row["Status"], row["Failed Cases"]) == ("partial", 1)


def test_overwrite_keeps_the_old_run_if_the_new_one_cannot_start(
    tmp_path, data_dir, monkeypatch
):
    _evaluate(tmp_path, ["a"], run_id="run")
    before = _summary(tmp_path)

    def fail(**kwargs):
        raise OSError("no such model")

    monkeypatch.setattr(runner, "load_embedding_model", fail)
    assert _evaluate(tmp_path, ["a"], run_id="run", overwrite=True) is None
    assert _summary(tmp_path) == before


def test_graph_is_only_read_from_the_configured_data_directory(
    tmp_path, data_dir, monkeypatch
):
    working_dir = tmp_path / "somewhere"
    (working_dir / "data").mkdir(parents=True)
    write_tiny_hpo_db(working_dir / "data")
    monkeypatch.chdir(working_dir)

    assert metrics._resolve_hpo_db_path() == str(data_dir / "hpo_data.db")


@pytest.fixture
def evaluated(tmp_path, monkeypatch) -> list[str]:
    """Record the test files that reach the evaluation."""
    files: list[str] = []

    def fake_run_evaluation(**kwargs):
        files.append(kwargs["test_file"])
        return {"model_slug": "model", "mrr_dense": [1.0]}

    monkeypatch.setattr(benchmark_orchestrator, "run_evaluation", fake_run_evaluation)
    return files


def _orchestrate(tmp_path: Path, test_file: Path | str, **kwargs):
    return benchmark_orchestrator.orchestrate_benchmark(
        test_file=str(test_file), results_dir_override=str(tmp_path / "r"), **kwargs
    )


def test_a_missing_test_file_is_an_error(tmp_path, evaluated, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert _orchestrate(tmp_path, "typo.json") is None

    assert evaluated == []
    assert not (tmp_path / "typo.json").exists()
    assert str(tmp_path / "typo.json") in caplog.text


def test_create_sample_writes_a_missing_file(tmp_path, evaluated):
    test_file = tmp_path / "new" / "sample.json"

    assert _orchestrate(tmp_path, test_file, create_sample=True) is not None

    assert evaluated == [str(test_file)]
    assert json.loads(test_file.read_text(encoding="utf-8"))


def test_create_sample_never_changes_an_existing_file(tmp_path, evaluated, caplog):
    test_file = tmp_path / "mine.json"
    test_file.write_text('["my data"]')

    assert _orchestrate(tmp_path, test_file, create_sample=True) is not None

    assert evaluated == [str(test_file)]
    assert test_file.read_text() == '["my data"]'
    assert "already exists" in caplog.text
    with pytest.raises(FileExistsError):
        create_sample_test_data(str(test_file))
    assert test_file.read_text() == '["my data"]'
