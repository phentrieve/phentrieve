"""Behaviour of whole extraction benchmark runs with a fake extractor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from phentrieve.benchmark.comparability import SCORING_CONTRACT
from phentrieve.benchmark.extraction_benchmark import (
    ExtractionBenchmark,
    ExtractionConfig,
    HPOExtractor,
)
from phentrieve.benchmark.extraction_cli import app
from phentrieve.benchmark.result_store import create_run_layout
from phentrieve.config import DEFAULT_HPO_DB_FILENAME
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.text_processing.assertion_detection import AssertionStatus
from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

pytestmark = pytest.mark.unit

SEIZURE = "HP:0001250"
FEVER = "HP:0001945"

runner = CliRunner()


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(data_dir))
    return data_dir


def _use_extractor(monkeypatch, extract) -> list[str]:
    """Replace extraction by ``extract(text) -> pairs``; return the texts seen."""
    seen: list[str] = []

    def extract_with_details(self, text):
        seen.append(text)
        return extract(text), {}

    monkeypatch.setattr(HPOExtractor, "extract_with_details", extract_with_details)
    return seen


def _documents(path: Path, gold: dict[str, list[tuple[str, str]]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "id": doc_id,
                        "text": f"text of {doc_id}",
                        "gold_hpo_terms": [
                            {"id": hpo_id, "assertion": assertion}
                            for hpo_id, assertion in pairs
                        ],
                    }
                    for doc_id, pairs in gold.items()
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _run_cli(test_file: Path, results: Path, *args: str):
    return runner.invoke(
        app,
        ["run", str(test_file), "--output-dir", str(results), "--no-bootstrap-ci"]
        + ["--run-id", "run", *args],
    )


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _summary(results: Path) -> dict:
    return json.loads(next(results.rglob("extraction_summary.json")).read_text())


def test_cases_with_the_same_description_keep_their_own_text(tmp_path, monkeypatch):
    _use_extractor(monkeypatch, lambda text: [(SEIZURE, "PRESENT")])
    texts = ["Epilepsie", "Krampfneigung", "Anfall"]
    test_file = tmp_path / "terms.json"
    test_file.write_text(
        json.dumps(
            [
                {"description": name, "text": text, "expected_hpo_ids": [SEIZURE]}
                for name, text in zip(["Seizure", "Seizure", "Fit"], texts, strict=True)
            ]
        )
    )

    assert _run_cli(test_file, tmp_path / "results").exit_code == 0

    cases = _jsonl(next((tmp_path / "results").rglob("cases.jsonl")))
    assert [case["text"] for case in cases] == texts
    assert len({case["doc_id"] for case in cases}) == 3


@pytest.mark.parametrize(
    "option",
    [
        ("--averaging", "mirco"),
        ("--scoring-mode", "present_only"),
        ("--bootstrap-samples", "0", "--bootstrap-ci"),
    ],
)
def test_invalid_settings_are_rejected_before_any_document(
    tmp_path, monkeypatch, option
):
    seen = _use_extractor(monkeypatch, lambda text: [])
    test_file = _documents(tmp_path / "set.json", {"a": [(SEIZURE, "PRESENT")]})
    results = tmp_path / "results"

    result = _run_cli(test_file, results, *option)

    assert result.exit_code == 1
    assert seen == []
    assert not results.exists()


def test_overwrite_keeps_the_previous_run_until_there_is_a_new_one(
    tmp_path, monkeypatch
):
    test_file = _documents(tmp_path / "set.json", {"a": [(SEIZURE, "PRESENT")]})
    results = tmp_path / "results"
    _use_extractor(monkeypatch, lambda text: [(SEIZURE, "PRESENT")])
    assert _run_cli(test_file, results).exit_code == 0

    def crash(text):
        raise RuntimeError("out of memory")

    _use_extractor(monkeypatch, crash)
    assert _run_cli(test_file, results, "--overwrite").exit_code == 1
    assert _summary(results)["micro_f1"] == 1.0
    assert len(_jsonl(next(results.rglob("cases.jsonl")))) == 1

    _use_extractor(monkeypatch, lambda text: [])
    assert _run_cli(test_file, results, "--overwrite").exit_code == 0
    assert _summary(results)["micro_f1"] == 0.0


def test_one_failing_document_does_not_discard_the_run(tmp_path, monkeypatch):
    def extract(text):
        if text == "text of b":
            raise RuntimeError("boom")
        return [(SEIZURE, "PRESENT")]

    _use_extractor(monkeypatch, extract)
    test_file = _documents(
        tmp_path / "set.json",
        {"a": [(SEIZURE, "PRESENT")], "b": [], "c": [(SEIZURE, "PRESENT")]},
    )
    results = tmp_path / "results"

    result = _run_cli(test_file, results)

    assert result.exit_code == 0
    assert "failed for 1 of 3 documents" in result.stdout.replace("\n", " ")
    summary = _summary(results)
    assert (summary["status"], summary["failed_documents"]) == ("partial", 1)
    # "b" has no gold terms, but nothing is known about it, so it scores 0.0.
    assert summary["macro_f1"] == pytest.approx(2 / 3)
    cases = {
        case["doc_id"]: case for case in _jsonl(next(results.rglob("cases.jsonl")))
    }
    assert cases["b"]["status"] == "failed"
    assert cases["b"]["error"] == {"type": "RuntimeError", "message": "boom"}
    assert cases["a"]["status"] == "complete"
    manifest = json.loads(next(results.rglob("manifest.json")).read_text())
    assert manifest["status"] == "partial"
    assert manifest["counts"]["failed"] == 1


def test_a_model_that_cannot_be_loaded_stops_the_run_at_once(tmp_path, monkeypatch):
    attempts = []

    def fail(self):
        attempts.append(1)
        raise OSError("no such model")

    monkeypatch.setattr(HPOExtractor, "_lazy_init", fail)
    test_file = _documents(tmp_path / "set.json", {"a": [], "b": [], "c": []})
    results = tmp_path / "results"

    result = _run_cli(test_file, results)

    assert result.exit_code == 1
    assert "no such model" in result.stdout
    assert len(attempts) == 1
    assert not list(results.rglob("*.jsonl"))


def _write_db(data_dir: Path) -> None:
    with HPODatabase(data_dir / DEFAULT_HPO_DB_FILENAME) as db:
        db.initialize_schema()
        db.bulk_insert_terms(
            [
                {
                    "id": SEIZURE,
                    "label": "Seizure",
                    "definition": "",
                    "synonyms": "[]",
                    "comments": "[]",
                }
            ]
        )
        db.bulk_insert_aliases([("HP:0009999", SEIZURE, "replaced_by")])


def test_obsolete_gold_ids_match_their_replacement(tmp_path, monkeypatch, _data_dir):
    _write_db(_data_dir)
    _use_extractor(monkeypatch, lambda text: [(SEIZURE, "PRESENT")])
    test_file = _documents(tmp_path / "set.json", {"a": [("HP:0009999", "PRESENT")]})
    results = tmp_path / "results"

    assert _run_cli(test_file, results).exit_code == 0

    summary = _summary(results)
    assert summary["micro_f1"] == 1.0
    assert summary["scoring_contract"] == SCORING_CONTRACT
    assert summary["gold_canonicalization"]["applied"] is True
    assert summary["gold_canonicalization"]["remapped"] == 1


def test_obsolete_gold_ids_are_reported_as_not_mapped_without_a_database(
    tmp_path, monkeypatch
):
    _use_extractor(monkeypatch, lambda text: [(SEIZURE, "PRESENT")])
    test_file = _documents(tmp_path / "set.json", {"a": [("HP:0009999", "PRESENT")]})
    results = tmp_path / "results"

    assert _run_cli(test_file, results).exit_code == 0

    summary = _summary(results)
    assert summary["micro_f1"] == 0.0
    assert summary["gold_canonicalization"]["applied"] is False


def test_terms_file_has_one_row_per_scored_assertion(tmp_path, monkeypatch):
    """The metrics count (ID, assertion) pairs, so the term rows must as well."""
    benchmark = ExtractionBenchmark(
        "model", config=ExtractionConfig(bootstrap_ci=False, scoring_mode="strict")
    )
    monkeypatch.setattr(
        benchmark.extractor,
        "extract_with_details",
        lambda text: (
            [(SEIZURE, "PRESENT"), (SEIZURE, "FAMILY_HISTORY"), (FEVER, "PRESENT")],
            {
                "aggregated_results": [
                    {"id": SEIZURE, "score": 0.9, "assertion_status": "affirmed"},
                    {
                        "id": SEIZURE,
                        "score": 0.5,
                        "assertion_status": "affirmed",
                        "experiencer": "family_history",
                    },
                    {"id": FEVER, "score": 0.7, "assertion_status": "affirmed"},
                ]
            },
        ),
    )
    test_file = _documents(
        tmp_path / "set.json",
        {"a": [(SEIZURE, "PRESENT"), (FEVER, "ABSENT")]},
    )
    layout = create_run_layout(
        tmp_path / "results", "extraction", "set", "model", run_id="run"
    )

    metrics = benchmark.run_benchmark(test_file, layout.legacy_dir, run_layout=layout)

    rows = {
        (row["hpo_id"], row["predicted_assertion"], row["gold_assertion"]): row
        for row in _jsonl(layout.terms_path)
    }
    assert {key: row["outcome"] for key, row in rows.items()} == {
        (SEIZURE, "PRESENT", "PRESENT"): "tp",
        (SEIZURE, "FAMILY_HISTORY", None): "fp",
        (FEVER, "PRESENT", None): "fp",
        (FEVER, None, "ABSENT"): "fn",
    }
    assert rows[(SEIZURE, "FAMILY_HISTORY", None)]["final_score"] == 0.5
    assert rows[(FEVER, None, "ABSENT")]["filter_stage"] == "assertion_mismatch"
    # tp=1, fp=2, fn=1
    assert metrics.micro["precision"] == pytest.approx(1 / 3)
    assert metrics.micro["recall"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    ("status", "scored"),
    [
        ("negated", []),
        ("normal", []),
        ("affirmed", [(SEIZURE, "FAMILY_HISTORY")]),
        ("uncertain", [(SEIZURE, "FAMILY_HISTORY")]),
    ],
)
def test_findings_ruled_out_in_a_relative_are_not_scored(
    tmp_path, monkeypatch, status, scored
):
    """'Family history is negative for epilepsy.' is no family-history finding."""
    chunk = {
        "text": "family history",
        "status": AssertionStatus(status),
        "assertion_details": {"experiencer": FAMILY_EXPERIENCER},
    }

    def orchestrate(**kwargs):
        queries = kwargs.get("precomputed_query_results", [{"hit": 1}])
        found = [{"id": SEIZURE, "score": 0.9, "status": status}] if queries[0] else []
        return SimpleNamespace(
            aggregated_results=found, chunk_results=[], raw_query_results=queries
        )

    monkeypatch.setattr(
        "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
        orchestrate,
    )
    benchmark = ExtractionBenchmark(
        "model", config=ExtractionConfig(bootstrap_ci=False, detailed_output=True)
    )
    benchmark.extractor._pipeline = SimpleNamespace(process=lambda text: [chunk])
    benchmark.extractor._retriever = object()

    assert benchmark.extractor.extract("text") == scored

    layout = create_run_layout(
        tmp_path / "results", "extraction", "set", "model", run_id="run"
    )
    benchmark.run_benchmark(
        _documents(tmp_path / "set.json", {"a": [(FEVER, "PRESENT")]}),
        layout.legacy_dir,
        run_layout=layout,
    )
    (row,) = [r for r in _jsonl(layout.terms_path) if r["hpo_id"] == SEIZURE]
    assert row["is_pipeline_prediction"] is bool(scored)
    assert row["outcome"] == ("fp" if scored else "filtered")
    assert row["filter_stage"] == (None if scored else "excluded_in_relative")


def test_correct_silence_scores_as_a_perfect_document(tmp_path, monkeypatch):
    _use_extractor(
        monkeypatch,
        lambda text: [(FEVER, "ABSENT")] if text == "text of negated" else [],
    )
    test_file = _documents(
        tmp_path / "set.json",
        {"negated": [(FEVER, "ABSENT")], "missed": [(SEIZURE, "PRESENT")]},
    )
    results = tmp_path / "results"

    # present-only drops the absent pair on both sides and leaves "negated" empty.
    result = _run_cli(test_file, results, "--scoring-mode", "present-only")

    assert result.exit_code == 0
    summary = _summary(results)
    assert summary["macro_f1"] == pytest.approx(0.5)
    assert summary["micro_f1"] == 0.0
