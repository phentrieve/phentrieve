"""Corpus-specific assertion rules must not leak into other benchmark files."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from phentrieve.benchmark import llm_benchmark
from phentrieve.config import DEFAULT_HPO_DB_FILENAME
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.llm.types import LLMExtractionResult, LLMMeta, LLMPhenotype

pytestmark = pytest.mark.unit

ALL_ASSERTIONS = [
    ("HP:1", "present", "PRESENT"),
    ("HP:2", "absent", "ABSENT"),
    ("HP:3", "uncertain", "UNCERTAIN"),
]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Return ``run(predicted, gold, ...)`` for a single-document JSON file."""
    monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        llm_benchmark, "get_llm_provider", lambda **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        llm_benchmark,
        "_build_grounded_chunks",
        lambda **kwargs: [{"chunk_id": 1, "text": kwargs["text"]}],
    )

    def start(predicted, gold, *, name="my_cases", metadata=None, **kwargs):
        class Pipeline:
            def __init__(self, provider):
                pass

            def run(self, *, text, grounded_chunks, config):
                return LLMExtractionResult(
                    terms=[
                        LLMPhenotype(term_id=i, label=i, evidence=text, assertion=a)
                        for i, a in predicted
                    ],
                    meta=LLMMeta(llm_model="m", llm_mode="two_phase"),
                )

        monkeypatch.setattr(llm_benchmark, "TwoPhaseLLMPipeline", Pipeline)
        test_file = tmp_path / f"{name}.json"
        test_file.write_text(
            json.dumps(
                {
                    "metadata": metadata or {},
                    "documents": [
                        {
                            "id": "a",
                            "text": "text",
                            "gold_hpo_terms": [
                                {"id": i, "assertion": a} for i, a in gold
                            ],
                        }
                    ],
                }
            )
        )
        return llm_benchmark.run_llm_benchmark(
            test_file=str(test_file), llm_model="m", **kwargs
        )

    return start


def _perfect():
    return (
        [(hpo_id, raw) for hpo_id, raw, _ in ALL_ASSERTIONS],
        [(hpo_id, gold) for hpo_id, _, gold in ALL_ASSERTIONS],
    )


@pytest.mark.parametrize("name", ["my_cases", "GeneReviews", "GSC", "all"])
def test_perfect_predictions_on_a_json_file_score_one(run, name):
    result = run(*_perfect(), name=name)

    assert result["metrics"]["assertion_aware"]["micro"]["f1"] == 1.0
    assert result["dataset"] == name


def test_json_file_is_labelled_with_its_own_dataset_name(run):
    result = run(*_perfect(), metadata={"dataset_name": "edge cases"})
    assert result["dataset"] == "edge cases"


def test_explicit_dataset_still_applies_its_projection(run):
    result = run(*_perfect(), dataset="GeneReviews")

    # ABSENT is dropped and UNCERTAIN becomes PRESENT: one hit out of two
    # predictions and three gold terms.
    micro = result["metrics"]["assertion_aware"]["micro"]
    assert micro["precision"] == pytest.approx(1 / 2)
    assert micro["recall"] == pytest.approx(1 / 3)
    assert result["dataset"] == "GeneReviews"


def test_directories_keep_the_corpus_default():
    assert llm_benchmark.resolve_benchmark_dataset(Path("tests/data/en"), None) == (
        "GeneReviews",
        "GeneReviews",
    )


@pytest.mark.parametrize("dataset", [None, "GeneReviews"])
def test_other_predictions_never_count_as_present(run, dataset):
    result = run(
        [("HP:1", "present"), ("HP:2", "other")], [("HP:1", "PRESENT")], dataset=dataset
    )
    assert result["metrics"]["assertion_aware"]["micro"]["precision"] == 1.0


def test_obsolete_gold_ids_match_their_replacement(run, tmp_path):
    with HPODatabase(tmp_path / DEFAULT_HPO_DB_FILENAME) as db:
        db.initialize_schema()
        db.bulk_insert_terms(
            [
                {
                    "id": "HP:0001250",
                    "label": "Seizure",
                    "definition": "",
                    "synonyms": "[]",
                    "comments": "[]",
                }
            ]
        )
        db.bulk_insert_aliases([("HP:0009999", "HP:0001250", "replaced_by")])

    result = run([("HP:0001250", "present")], [("HP:0009999", "PRESENT")])

    assert result["metrics"]["assertion_aware"]["micro"]["f1"] == 1.0
    assert result["gold_canonicalization"]["remapped"] == 1
