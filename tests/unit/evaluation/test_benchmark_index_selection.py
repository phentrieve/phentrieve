"""Benchmarks read the index that is installed for each model."""

from __future__ import annotations

import sqlite3

import pytest

from phentrieve import utils
from phentrieve.config import DEFAULT_MULTI_VECTOR
from phentrieve.evaluation import benchmark_orchestrator
from phentrieve.utils import generate_collection_name

pytestmark = pytest.mark.unit

ONLY_SINGLE, ONLY_MULTI, BOTH, NONE = "org/single", "org/multi", "org/both", "org/none"


@pytest.fixture
def evaluated(tmp_path, monkeypatch):
    """Run the orchestrator with fakes; returns {model: (multi_vector, index_dir)}."""
    for name in ("INDEX_DIR", "DATA_ROOT_DIR", "DATA_DIR"):
        monkeypatch.delenv(f"PHENTRIEVE_{name}", raising=False)
    monkeypatch.setattr(utils, "get_user_config_dir", lambda: tmp_path)
    monkeypatch.setattr(utils, "load_user_config", dict)
    for directory, names in (
        ("hpo_chroma_index", [generate_collection_name(ONLY_SINGLE)]),
        (
            "data/indexes",
            [
                f"{generate_collection_name(ONLY_MULTI)}_multi",
                generate_collection_name(BOTH),
                f"{generate_collection_name(BOTH)}_multi",
            ],
        ),
    ):
        (tmp_path / directory).mkdir(parents=True)
        connection = sqlite3.connect(tmp_path / directory / "chroma.sqlite3")
        connection.execute("CREATE TABLE collections (name TEXT)")
        connection.executemany(
            "INSERT INTO collections VALUES (?)", [(name,) for name in names]
        )
        connection.commit()
        connection.close()
    test_file = tmp_path / "cases.json"
    test_file.write_text("[]")
    monkeypatch.setattr(
        benchmark_orchestrator, "compare_models", lambda results: _Csv()
    )

    def run(**kwargs):
        calls = {}

        def fake_evaluation(**arguments):
            calls[arguments["model_name"]] = (
                arguments["multi_vector"],
                arguments["index_dir"].relative_to(tmp_path).as_posix(),
            )
            return {"model_name": arguments["model_name"]}

        monkeypatch.setattr(benchmark_orchestrator, "run_evaluation", fake_evaluation)
        benchmark_orchestrator.orchestrate_benchmark(
            test_file=str(test_file),
            model_list=",".join([ONLY_SINGLE, ONLY_MULTI, BOTH, NONE]),
            results_dir_override=str(tmp_path / "results"),
            **kwargs,
        )
        return calls

    return run


class _Csv:
    def to_csv(self, path):
        pass


def test_each_model_uses_its_installed_index(evaluated):
    assert evaluated(multi_vector=None) == {
        ONLY_SINGLE: (False, "hpo_chroma_index"),
        ONLY_MULTI: (True, "data/indexes"),
        BOTH: (DEFAULT_MULTI_VECTOR, "data/indexes"),
        NONE: (DEFAULT_MULTI_VECTOR, "data/indexes"),
    }


@pytest.mark.parametrize("multi_vector", [True, False])
def test_explicit_index_type_is_never_replaced(evaluated, multi_vector):
    calls = evaluated(multi_vector=multi_vector)
    assert {used for used, _ in calls.values()} == {multi_vector}
