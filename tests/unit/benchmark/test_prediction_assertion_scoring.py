"""Which predictions a benchmark scores, and with which assertion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from phentrieve.benchmark import llm_benchmark
from phentrieve.benchmark.data_loader import normalize_benchmark_assertion
from phentrieve.benchmark.extraction_benchmark import _pipeline_assertion
from phentrieve.llm.types import LLMPhenotype

pytestmark = pytest.mark.unit


def _serialize(dataset: str | None) -> list[tuple[str | None, str | None]]:
    def finding(term_id: str, assertion: str, experiencer: str) -> LLMPhenotype:
        return LLMPhenotype(
            term_id=term_id,
            label=term_id,
            assertion=assertion,
            experiencer=experiencer,
        )

    result = SimpleNamespace(
        terms=[finding("HP:1", "present", "proband")],
        family_history_findings=[
            finding("HP:2", "present", "family_history"),
            finding("HP:3", "negated", "family_history"),
        ],
        other_person_findings=[finding("HP:4", "present", "other")],
    )
    terms = llm_benchmark._serialize_predicted_terms(result, dataset=dataset)
    return [(t["term_id"], t["assertion"]) for t in terms]


def test_family_findings_are_scored_when_the_gold_can_contain_them() -> None:
    assert _serialize(None) == [("HP:1", "PRESENT"), ("HP:2", "FAMILY_HISTORY")]


@pytest.mark.parametrize("dataset", ["GeneReviews", "CSC", "GSC"])
def test_present_only_corpora_still_ignore_family_findings(dataset: str) -> None:
    assert _serialize(dataset) == [("HP:1", "PRESENT")]


def test_unrecognized_prediction_status_is_not_scored_as_present() -> None:
    assert _pipeline_assertion({"status": "garbled"}) == "UNCERTAIN"
    assert _pipeline_assertion({"status": "unknown"}) == "UNCERTAIN"
    assert _pipeline_assertion({}) == "PRESENT"
    assert normalize_benchmark_assertion("garbled", reject_unknown=False) == "UNCERTAIN"
    assert normalize_benchmark_assertion(None, reject_unknown=False) == "PRESENT"
