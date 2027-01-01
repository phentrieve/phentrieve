"""How ``phentrieve text`` picks models, index type, language and output."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from phentrieve.config import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR
from phentrieve.utils import generate_collection_name

pytestmark = pytest.mark.unit


def make_index(index_dir: Path, *collections: str) -> None:
    """Create a minimal Chroma database that lists ``collections``."""
    index_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(index_dir / "chroma.sqlite3")
    connection.execute("CREATE TABLE collections (id TEXT, name TEXT)")
    connection.executemany(
        "INSERT INTO collections VALUES (?, ?)", [(name, name) for name in collections]
    )
    connection.commit()
    connection.close()


@pytest.fixture
def run(monkeypatch, tmp_path):
    from phentrieve.cli import app
    from phentrieve.config import _load_yaml_config
    from phentrieve.utils import load_user_config

    calls: dict[str, Any] = {"loaded": [], "service": []}

    def load_model(**kwargs: Any) -> str:
        calls["loaded"].append(kwargs["model_name"])
        return f"encoder:{kwargs['model_name']}"

    def from_model_name(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    def service(**kwargs: Any) -> dict[str, Any]:
        calls["service"].append(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    monkeypatch.setattr("phentrieve.embeddings.load_embedding_model", load_model)
    monkeypatch.setattr(
        "phentrieve.retrieval.dense_retriever.DenseRetriever.from_model_name",
        from_model_name,
    )
    monkeypatch.setattr("phentrieve.cli.text_commands.run_full_text_service", service)
    monkeypatch.setattr(
        "phentrieve.text_processing.pipeline.TextProcessingPipeline",
        lambda **kwargs: kwargs,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHENTRIEVE_DATA_ROOT_DIR", str(tmp_path))
    monkeypatch.delenv("PHENTRIEVE_INDEX_DIR", raising=False)

    def invoke(*args: str):
        _load_yaml_config.cache_clear()
        load_user_config.cache_clear()
        return CliRunner().invoke(app, ["text", *args])

    invoke.calls = calls  # type: ignore[attr-defined]
    yield invoke
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()


class TestQueryEncoder:
    def test_queries_use_the_retrieval_model_not_the_chunking_model(self, run):
        result = run(
            "process",
            "Seizures.",
            "--strategy",
            "semantic",
            "--semantic-model",
            "chunker/model",
            "--model",
            "retrieval/model",
        )

        assert result.exit_code == 0, result.output
        retriever = run.calls["service"][0]["retriever"]
        assert retriever["model"] == "encoder:retrieval/model"
        assert retriever["model_name"] == "retrieval/model"
        assert sorted(run.calls["loaded"]) == ["chunker/model", "retrieval/model"]

    def test_same_model_is_loaded_once(self, run):
        result = run("process", "Seizures.", "--strategy", "semantic")

        assert result.exit_code == 0, result.output
        assert run.calls["loaded"] == [DEFAULT_MODEL]
        assert "retriever" not in run.calls["service"][0]


class TestIndexType:
    single = generate_collection_name(DEFAULT_MODEL)

    @pytest.mark.parametrize("installed_multi", [True, False])
    def test_only_installed_index_is_used(self, run, tmp_path, installed_multi):
        name = f"{self.single}_multi" if installed_multi else self.single
        make_index(tmp_path / "indexes", name)

        result = run("process", "Seizures.", "--strategy", "simple")

        assert result.exit_code == 0, result.output
        kwargs = run.calls["service"][0]
        if installed_multi is DEFAULT_MULTI_VECTOR:
            assert "retriever" not in kwargs
        else:
            assert kwargs["retriever"]["multi_vector"] is installed_multi
            assert "Warning: no " in result.stderr

    def test_configured_type_wins_when_both_are_installed(self, run, tmp_path):
        make_index(tmp_path / "indexes", self.single, f"{self.single}_multi")
        result = run("process", "Seizures.", "--strategy", "simple")
        assert "retriever" not in run.calls["service"][0]
        assert "Warning: no " not in result.stderr

    def test_explicit_request_is_never_overridden(self, tmp_path, monkeypatch):
        from phentrieve.cli.utils import resolve_multi_vector

        monkeypatch.setenv("PHENTRIEVE_INDEX_DIR", str(tmp_path))
        make_index(tmp_path, self.single)
        assert resolve_multi_vector(DEFAULT_MODEL, True) is True


GERMAN = "Der Patient hat seit drei Jahren starke Kopfschmerzen und Fieber."


class TestLanguage:
    @pytest.fixture(autouse=True)
    def _default_language(self, tmp_path, monkeypatch):
        (tmp_path / "phentrieve.yaml").write_text("default_language: fr\n")
        monkeypatch.setattr("phentrieve.cli.text_commands.DEFAULT_LANGUAGE", "fr")

    def test_configured_default_does_not_disable_detection(self, run):
        run("process", GERMAN, "--strategy", "simple")
        assert run.calls["service"][0]["language"] == "de"

    def test_configured_default_is_used_when_detection_fails(self, run):
        run("process", "12345", "--strategy", "simple")
        assert run.calls["service"][0]["language"] == "fr"

    def test_explicit_language_wins(self, run):
        run("process", GERMAN, "--strategy", "simple", "--language", "en")
        assert run.calls["service"][0]["language"] == "en"


class TestInvalidOptions:
    @pytest.mark.parametrize(
        "args",
        [
            ("process", "Seizures.", "-o", "xml"),
            (
                "process",
                "Seizures.",
                "-o",
                "phenopacket_v2_json",
                "--phenopacket-sidecar",
            ),
            ("chunk", "Seizures.", "-o", "xml"),
        ],
    )
    def test_rejected_before_any_model_or_service_runs(self, run, args):
        result = run(*args)

        assert result.exit_code != 0
        assert run.calls["loaded"] == []
        assert run.calls["service"] == []


class TestTextArgument:
    def test_file_name_as_text_warns(self, run, tmp_path):
        (tmp_path / "note.txt").write_text("Seizures.")

        result = run("process", "note.txt", "--strategy", "simple")

        assert run.calls["service"][0]["text"] == "note.txt"
        assert "--input-file" in result.stderr

    def test_ordinary_text_does_not_warn(self, run):
        result = run("process", "Seizures. " * 2000, "--strategy", "simple")
        assert result.exit_code == 0, result.output
        assert "--input-file" not in result.stderr


def test_interactive_flag_uses_the_interactive_profile(run, monkeypatch):
    """``text -i`` and ``text interactive`` must behave the same."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.interactive_text_mode",
        lambda **kwargs: calls.append(kwargs),
    )

    for args in (("interactive",), ("-i",)):
        result = run(*args)
        assert result.exit_code == 0, result.output

    assert calls[0] == calls[1]
    assert calls[0]["chunk_retrieval_threshold"] == 0.3


def test_json_lines_does_not_label_chunks_as_aggregated_terms(run, monkeypatch):
    """Consumers read ``aggregated_hpo_terms`` as the patient's findings."""
    monkeypatch.setattr(
        "phentrieve.cli.text_commands.run_full_text_service",
        lambda **kwargs: {
            "meta": {},
            "processed_chunks": [
                {
                    "chunk_id": 1,
                    "text": "Mother has seizures",
                    "status": "affirmed",
                    "hpo_matches": [{"id": "HP:0001250", "name": "Seizure"}],
                }
            ],
            "aggregated_hpo_terms": [],
        },
    )
    result = run("process", "x", "--strategy", "simple", "-o", "json_lines")

    records = [json.loads(line) for line in result.stdout.splitlines() if line]
    assert not any("aggregated_hpo_terms" in record for record in records)
    assert any("chunk_results" in record for record in records)
