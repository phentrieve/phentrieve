from pathlib import Path

from phentrieve.benchmark.data_loader import load_benchmark_data, parse_gold_terms
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    CombinedAssertionDetector,
)

FIXTURE = Path("tests/data/benchmarks/en/assertion_edge_cases.json")


def test_fixture_parses_assertion_field_not_assertion_status():
    data = load_benchmark_data(FIXTURE, dataset="all")
    docs = {d["id"]: d for d in data["documents"]}
    gold = dict(parse_gold_terms(docs["no_nystagmus"]["gold_hpo_terms"]))
    assert gold == {
        "HP:0000639": "ABSENT"
    }  # proves .assertion is read, default not applied


def test_present_case_reads_present():
    data = load_benchmark_data(FIXTURE, dataset="all")
    docs = {d["id"]: d for d in data["documents"]}
    gold = dict(parse_gold_terms(docs["plain_present"]["gold_hpo_terms"]))
    assert gold == {"HP:0001250": "PRESENT"}


def test_live_combined_assertion_detector_on_golden_fixture():
    data = load_benchmark_data(FIXTURE, dataset="all")
    docs = {d["id"]: d for d in data["documents"]}
    detector = CombinedAssertionDetector(language="en")

    neg_status, neg_details = detector.detect(docs["no_nystagmus"]["text"])
    assert neg_status == AssertionStatus.NEGATED
    assert any(
        "nystagmus" in scope.lower()
        for scope in neg_details.get("negated_scope_texts", [])
    )

    pos_status, pos_details = detector.detect(docs["plain_present"]["text"])
    assert pos_status == AssertionStatus.AFFIRMED
    assert pos_details.get("negated_scope_texts", []) == []

    # "Severe intellectual disability without regression of milestones."
    # Negation scope must stay confined to regression, never covering intellectual disability.
    scoped_status, scoped_details = detector.detect(
        docs["id_without_regression"]["text"]
    )
    scopes = [s.lower() for s in scoped_details.get("negated_scope_texts", [])]
    if scoped_status == AssertionStatus.NEGATED:
        assert any("regression" in s for s in scopes)
        assert not any("intellectual disability" in s for s in scopes)
