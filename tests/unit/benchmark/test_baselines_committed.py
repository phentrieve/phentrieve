"""The committed baselines must be usable by the regression gate as it is now."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phentrieve.benchmark.comparability import SCORING_CONTRACT, documents_sha256
from phentrieve.benchmark.data_loader import load_benchmark_data
from phentrieve.benchmark.extraction_cli import app

BASE = Path("tests/data/benchmarks/baselines")
DATASET = Path("tests/data/extraction/tiny_extraction_test.json")
STRICT = BASE / "tiny_strict_summary.json"
PRESENT_ONLY = BASE / "tiny_present_only_summary.json"


def _gate(baseline: Path, candidate: Path):
    return CliRunner().invoke(
        app,
        ["assert-no-regression", "--baseline", str(baseline)]
        + ["--candidate", str(candidate)],
    )


def _candidate(tmp_path: Path, baseline: Path, **changes) -> Path:
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps({**json.loads(baseline.read_text()), **changes}))
    return path


@pytest.mark.parametrize("baseline", [STRICT, PRESENT_ONLY])
def test_gate_accepts_an_equal_run_with_the_current_rules(tmp_path, baseline):
    # What a run of today records, independent of what the baseline says.
    documents = load_benchmark_data(DATASET)["documents"]
    candidate = _candidate(
        tmp_path,
        baseline,
        scoring_contract=SCORING_CONTRACT,
        dataset_sha256=documents_sha256(documents),
        num_documents=len(documents),
    )

    result = _gate(baseline, candidate)

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("baseline", [STRICT, PRESENT_ONLY])
def test_gate_rejects_a_worse_run(tmp_path, baseline):
    worse = json.loads(baseline.read_text())["micro_f1"] - 0.05

    result = _gate(baseline, _candidate(tmp_path, baseline, micro_f1=worse))

    assert result.exit_code == 1, result.output
    assert "REGRESSION" in result.output


def test_gate_refuses_to_mix_the_two_scoring_modes():
    assert _gate(STRICT, PRESENT_ONLY).exit_code == 2
