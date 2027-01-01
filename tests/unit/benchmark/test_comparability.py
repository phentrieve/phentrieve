"""Only results with the same rules, documents and gold may be compared."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phentrieve.benchmark.comparability import (
    SCORING_CONTRACT,
    comparability_problems,
    documents_sha256,
    gold_sha256,
)
from phentrieve.benchmark.extraction_cli import app

pytestmark = pytest.mark.unit

runner = CliRunner()

FIELDS = {
    "scoring_contract": SCORING_CONTRACT,
    "scoring_mode": "strict",
    "include_assertions": True,
    "dataset_sha256": "d1",
    "num_documents": 8,
    "gold_sha256": "g1",
    "failed_documents": 0,
}


def _problems(**changes) -> list[str]:
    return comparability_problems(
        FIELDS, {**FIELDS, **changes}, names=("first", "second")
    )


def test_identical_scoring_fields_are_comparable():
    assert _problems() == []


@pytest.mark.parametrize(
    "change",
    [
        {"scoring_contract": "phentrieve-scoring-contract/v2"},
        {"scoring_mode": "present-only"},
        {"include_assertions": False},
        {"dataset_sha256": "d2"},
        {"num_documents": 7},
        {"gold_sha256": "g2"},
        {"failed_documents": 1},
    ],
)
def test_every_difference_makes_runs_incomparable(change):
    assert len(_problems(**change)) == 1


def test_a_missing_field_is_a_problem_even_if_both_lack_it():
    old = {"scoring_mode": "strict"}
    problems = comparability_problems(old, old, names=("first", "second"))
    assert any(
        "scoring contract: not recorded in first and second" in p for p in problems
    )


def _document(doc_id="a", text="t", gold=(("HP:1", "PRESENT"),)):
    return {
        "id": doc_id,
        "text": text,
        "gold_hpo_terms": [{"id": h, "assertion": a} for h, a in gold],
    }


def test_document_hash_ignores_order_and_detects_content_changes():
    first, second = _document("a"), _document("b")
    reference = documents_sha256([first, second])

    assert documents_sha256([second, first]) == reference
    assert documents_sha256([first]) != reference
    assert documents_sha256([first, _document("b", text="other")]) != reference
    changed = _document("b", gold=(("HP:1", "ABSENT"),))
    assert documents_sha256([first, changed]) != reference
    assert gold_sha256([first, changed]) != gold_sha256([first, second])
    assert gold_sha256([first, _document("b", text="other")]) == gold_sha256(
        [first, second]
    )


def _summary(path: Path, **changes) -> str:
    fields = {"micro_f1": 0.5, "micro_precision": 0.5, "micro_recall": 0.5}
    summary = {**fields, **FIELDS, **changes}
    path.write_text(json.dumps({k: v for k, v in summary.items() if v is not None}))
    return str(path)


def _gate(baseline: str, candidate: str, *args: str):
    return runner.invoke(
        app,
        ["assert-no-regression", "--baseline", baseline, "--candidate", candidate]
        + list(args),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"include_assertions": False},
        {"dataset_sha256": "d2", "num_documents": 1},
        {"failed_documents": 2},
        # A summary written before the scoring contract was recorded.
        {"scoring_contract": None, "dataset_sha256": None, "gold_sha256": None},
    ],
)
def test_gate_refuses_an_incomparable_candidate_unless_overridden(tmp_path, change):
    baseline = _summary(tmp_path / "base.json")
    candidate = _summary(tmp_path / "cand.json", micro_f1=1.0, **change)

    refused = _gate(baseline, candidate)
    assert refused.exit_code == 2
    assert "NOT COMPARABLE" in refused.stdout
    assert "No regression" not in refused.stdout

    allowed = _gate(baseline, candidate, "--allow-incomparable")
    assert allowed.exit_code == 0
    assert "NOT COMPARABLE" in allowed.stdout


def test_override_still_detects_a_regression(tmp_path):
    baseline = _summary(tmp_path / "base.json", scoring_contract=None)
    candidate = _summary(tmp_path / "cand.json", micro_f1=0.4)
    assert _gate(baseline, candidate, "--allow-incomparable").exit_code == 1


def test_override_does_not_accept_a_scoring_mode_mismatch(tmp_path):
    baseline = _summary(tmp_path / "base.json")
    candidate = _summary(tmp_path / "cand.json", scoring_mode="present-only")
    assert _gate(baseline, candidate, "--allow-incomparable").exit_code == 2


def _results(path: Path, correct: int, total: int, **scoring) -> Path:
    """Write a result with ``correct`` perfect documents and no output otherwise."""
    gold = [["HP:1", "PRESENT"]]
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "model": path.stem,
                    "scoring": {**FIELDS, "num_documents": total, **scoring},
                },
                "corpus_metrics": {"micro": {"f1": 0.5}},
                "results": [
                    {
                        "doc_id": f"doc-{i}",
                        "predicted": gold if i < correct else [],
                        "gold": gold,
                    }
                    for i in range(total)
                ],
            }
        )
    )
    return path


def _compare(tmp_path: Path, *args: str):
    out = tmp_path / "comparison.json"
    result = runner.invoke(
        app,
        ["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")]
        + ["--output-file", str(out), *args],
    )
    return result, json.loads(out.read_text()) if out.exists() else None


def test_compare_refuses_different_assertion_scoring(tmp_path):
    _results(tmp_path / "a.json", 4, 8)
    _results(tmp_path / "b.json", 8, 8, include_assertions=False)

    result, saved = _compare(tmp_path)
    assert result.exit_code == 2
    assert "significant" not in result.stdout
    assert saved is None

    result, saved = _compare(tmp_path, "--allow-incomparable")
    assert result.exit_code == 0
    assert saved is not None
    assert len(saved["comparability_problems"]) == 1


def test_compare_does_not_test_a_single_document(tmp_path):
    _results(tmp_path / "a.json", 0, 1)
    _results(tmp_path / "b.json", 1, 1)

    result, saved = _compare(tmp_path)

    assert result.exit_code == 0
    assert "insufficient data" in result.stdout
    assert "p=" not in result.stdout
    assert saved["significance"]["f1"]["p_value"] is None


def test_compare_tests_all_documents(tmp_path):
    _results(tmp_path / "a.json", 0, 8)
    _results(tmp_path / "b.json", 8, 8)

    _, saved = _compare(tmp_path)

    # Two of the 2**8 sign patterns are as extreme as eight equal differences.
    assert saved["significance"]["f1"]["p_value"] == pytest.approx(2 / 256)
    assert saved["significance"]["f1"]["significant"] is True


def test_compare_skips_the_test_when_documents_differ(tmp_path):
    """The paired test must not silently use only the shared documents."""
    _results(tmp_path / "a.json", 0, 8)
    _results(tmp_path / "b.json", 9, 9)

    result, saved = _compare(tmp_path, "--allow-incomparable")

    assert "different documents" in result.stdout.replace("\n", " ")
    assert saved["significance"] == {}
