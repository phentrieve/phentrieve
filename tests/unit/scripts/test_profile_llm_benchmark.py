"""Tests for the LLM benchmark profiling script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import profile_llm_benchmark  # noqa: E402


def test_phase_timings_are_read_from_per_document_prediction_files(tmp_path) -> None:
    directory = tmp_path / "predictions" / "two_phase"
    directory.mkdir(parents=True)
    for doc_id, seconds in (("a", 1.0), ("b", 3.0)):
        timing = {"total_seconds": 2 * seconds, "phase1_seconds": seconds}
        (directory / f"{doc_id}.json").write_text(
            json.dumps({"doc_id": doc_id, "metadata": {"timing_breakdown": timing}})
        )
    # Written next to them by every run, but without phase timings.
    (tmp_path / "cases.jsonl").write_text(json.dumps({"doc_id": "a"}) + "\n")

    report = profile_llm_benchmark.build_markdown_report(tmp_path)

    assert "| Documents | 2 |" in report
    assert "| Phase 1 (extraction) | 4.00 | 2.00 | 50.0% |" in report
