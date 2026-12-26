"""Append-only checkpoint of a running LLM benchmark."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from phentrieve.benchmark import llm_benchmark, llm_cli
from phentrieve.benchmark.result_store import create_run_layout, reset_run_artifacts
from phentrieve.benchmark.run_identity import RetrievalAssetIdentity
from phentrieve.llm.types import LLMExtractionResult, LLMMeta, LLMPhenotype

pytestmark = pytest.mark.unit


def _records(count: int) -> dict[str, list]:
    return {
        "results": [{"doc_id": f"doc-{i}"} for i in range(count)],
        "prediction_records": [{"doc_id": f"doc-{i}", "x": i} for i in range(count)],
    }


def test_journal_restores_what_was_appended(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    journal = llm_cli._CheckpointJournal(path)
    for count in (1, 2, 4):
        header = {"run": "r", "timing_breakdown": {"wall_clock_seconds": count}}
        journal.append(header, _records(count))

    assert llm_cli._read_checkpoint_journal(path) == {
        "run": "r",
        "timing_breakdown": {"wall_clock_seconds": 4},
        **_records(4),
    }


def test_each_record_is_written_once(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    journal = llm_cli._CheckpointJournal(path)
    for count in range(1, 51):
        journal.append({"run": "r"}, _records(count))

    content = path.read_text()
    assert content.count('"doc-7"') == 2  # one result, one prediction record
    assert len(content.splitlines()) == 1 + 50


def test_cut_off_last_line_only_loses_its_own_documents(tmp_path, caplog):
    path = tmp_path / "checkpoint.jsonl"
    journal = llm_cli._CheckpointJournal(path)
    for count in (1, 2, 3):
        journal.append({"run": "r"}, _records(count))
    path.write_bytes(path.read_bytes()[:-15])

    restored = llm_cli._read_checkpoint_journal(path)

    assert restored["results"] == _records(2)["results"]
    assert "cut-off last line" in caplog.text

    # The next run replaces the damaged file instead of appending to it.
    resumed = llm_cli._CheckpointJournal(path)
    resumed.append({"run": "r"}, _records(3))
    assert llm_cli._read_checkpoint_journal(path)["results"] == _records(3)["results"]


def test_damage_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    journal = llm_cli._CheckpointJournal(path)
    for count in (1, 2, 3):
        journal.append({"run": "r"}, _records(count))
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join([lines[0], "{broken\n", *lines[2:]]))

    with pytest.raises(ValueError, match="must be valid JSON"):
        llm_cli._load_checkpoint_payload(path=path, allow_completed=True)


def test_resetting_a_run_keeps_the_journal(tmp_path):
    layout = create_run_layout(tmp_path, "llm", "set", "model", run_id="run")
    layout.checkpoint_journal_path.write_text("{}\n")
    layout.cases_path.write_text("{}\n")

    reset_run_artifacts(layout)

    assert layout.checkpoint_journal_path.exists()
    assert not layout.cases_path.exists()


class _InterruptedError(BaseException):
    """Stands for the process being killed."""


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Return ``run(stop_at)``: a benchmark of 12 documents, killed at ``stop_at``."""
    monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(tmp_path / "data"))
    test_file = tmp_path / "set.json"
    test_file.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "id": f"doc-{i}",
                        "text": f"text {i}",
                        "gold_hpo_terms": [{"id": "HP:1", "assertion": "PRESENT"}],
                    }
                    for i in range(12)
                ]
            }
        )
    )
    monkeypatch.setattr(
        llm_cli,
        "load_retrieval_asset_identity",
        lambda _data_dir=None: RetrievalAssetIdentity(
            asset_type="single_vector",
            embedding_model="BAAI/bge-m3",
            hpo_version="v2026-06-23",
            manifest_sha256="a" * 64,
        ),
    )
    monkeypatch.setattr(
        llm_benchmark, "get_llm_provider", lambda **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        llm_benchmark,
        "_build_grounded_chunks",
        lambda **kwargs: [{"chunk_id": 1, "text": kwargs["text"]}],
    )

    def start(stop_at: int | None, phase_counts: dict[str, dict] | None = None):
        processed: list[str] = []

        class Pipeline:
            def __init__(self, provider):
                pass

            def run(self, *, text, grounded_chunks, config):
                if stop_at is not None and len(processed) == stop_at:
                    raise _InterruptedError
                processed.append(text)
                return LLMExtractionResult(
                    terms=[LLMPhenotype(term_id="HP:1", label="x", evidence=text)],
                    meta=LLMMeta(
                        llm_model="m",
                        llm_mode="two_phase",
                        phase_counts=(phase_counts or {}).get(text, {}),
                    ),
                )

        monkeypatch.setattr(llm_benchmark, "TwoPhaseLLMPipeline", Pipeline)
        result = None
        try:
            result = llm_cli.run_llm_benchmark_cli(
                test_file=str(test_file),
                llm_model="gemini-2.5-flash",
                output_dir=str(tmp_path / "results"),
                run_id="run",
                overwrite=True,
            )
        except _InterruptedError:
            pass  # the test resumes this run
        return processed, result

    start.run_dir = lambda: next((tmp_path / "results").rglob("manifest.json")).parent
    return start


def test_killed_run_resumes_after_its_last_document(run):
    first, _ = run(stop_at=5)
    assert len(first) == 5

    second, result = run(stop_at=None)

    assert second == [f"text {i}" for i in range(5, 12)]
    assert result["cases"] == 12
    assert result["metrics"]["assertion_aware"]["micro"]["f1"] == 1.0
    final = json.loads((run.run_dir() / "checkpoint.json").read_text())
    assert len(final["results"]) == 12
    assert not (run.run_dir() / "checkpoint.jsonl").exists()

    # A finished run is not processed again.
    third, result = run(stop_at=None)
    assert third == []
    assert result["cases"] == 12


@pytest.mark.parametrize(
    "lost",
    [
        "phase1_unrecovered_groups",
        "negated_qualifier_failures",
        "modifier_retrieval_failed",
        "modifier_failed_batches",
    ],
)
@pytest.mark.parametrize("stop_at", [5, None])
def test_incomplete_document_is_replaced_on_resume(run, lost, stop_at):
    run(stop_at=stop_at, phase_counts={"text 2": {lost: 1}})

    retried, result = run(stop_at=None)

    expected = {2} | set(range(12 if stop_at is None else stop_at, 12))
    assert sorted(retried) == sorted(f"text {i}" for i in expected)
    assert (result["cases"], result["incomplete_cases"]) == (12, 0)
    final = json.loads((run.run_dir() / "checkpoint.json").read_text())
    for records in ("results", "prediction_records"):
        doc_ids = [record["doc_id"] for record in final[records]]
        assert sorted(doc_ids) == sorted(f"doc-{i}" for i in range(12))


def test_run_without_a_live_journal_resumes_from_the_committed_checkpoint(run):
    run(stop_at=5)
    # Only the copy that the manifest committed at the first document is left.
    (run.run_dir() / "checkpoint.jsonl").unlink()

    processed, result = run(stop_at=None)

    assert processed == [f"text {i}" for i in range(1, 12)]
    assert result["cases"] == 12


def test_checkpoint_of_an_earlier_version_can_be_resumed(run):
    run(stop_at=5)
    journal_path = run.run_dir() / "checkpoint.jsonl"
    payload = llm_cli._read_checkpoint_journal(journal_path)
    # Earlier versions wrote one JSON object; the manifest is written by them too,
    # a version 1 manifest points at this file in the run directory.
    (run.run_dir() / "checkpoint.json").write_text(json.dumps(payload))
    (run.run_dir() / "manifest.json").write_text(json.dumps({"schema_version": 1}))
    journal_path.unlink()

    processed, result = run(stop_at=None)

    assert processed == [f"text {i}" for i in range(5, 12)]
    assert result["cases"] == 12
