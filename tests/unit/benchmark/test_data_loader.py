from __future__ import annotations

import json
import logging

import pytest

from phentrieve.benchmark.data_loader import (
    HPOIdentifierMap,
    _get_case_text,
    _validate_document_benchmark_payload,
    canonicalize_document_gold,
    load_benchmark_data,
    load_hpo_identifier_map,
    load_json_benchmark_data,
    load_phenobert_data,
    normalize_benchmark_assertion,
    parse_gold_terms,
)
from phentrieve.data_processing.hpo_database import HPODatabase
from tests.unit.tiny_hpo_db import write_tiny_hpo_db


def test_load_json_benchmark_data_uses_generic_list_error(tmp_path) -> None:
    test_file = tmp_path / "cases.json"
    test_file.write_text('{"unexpected": true}', encoding="utf-8")

    with pytest.raises(
        ValueError, match="Benchmark JSON objects must contain a 'documents' list."
    ):
        load_json_benchmark_data(test_file)


def test_validate_document_benchmark_payload_uses_generic_empty_error() -> None:
    with pytest.raises(ValueError, match="No benchmark documents found"):
        _validate_document_benchmark_payload({"documents": []}, source_name="sample")


def test_get_case_text_uses_generic_non_empty_text_error() -> None:
    with pytest.raises(
        ValueError, match="Each benchmark case must provide non-empty text."
    ):
        _get_case_text({})


def test_load_phenobert_data_accepts_raghpo_paper_datasets(tmp_path) -> None:
    annotations_dir = tmp_path / "CSC" / "annotations"
    annotations_dir.mkdir(parents=True)
    (annotations_dir / "CSC_1.json").write_text(
        json.dumps(
            {
                "doc_id": "CSC_1",
                "full_text": "Patient has obesity.",
                "annotations": [
                    {
                        "hpo_id": "HP:0001513",
                        "label": "Obesity",
                        "assertion_status": "affirmed",
                        "evidence_spans": [],
                    },
                    {
                        "hpo_id": "HP:0001250",
                        "label": "Seizure",
                        "assertion_status": "family_history",
                        "evidence_spans": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = load_phenobert_data(tmp_path, dataset="CSC")

    assert payload["metadata"]["dataset_name"] == "rag_hpo_CSC"
    assert payload["metadata"]["source"] == "rag_hpo_paper"
    assert payload["metadata"]["dataset_namespace"] == "rag_hpo_paper"
    assert payload["documents"][0]["id"] == "CSC_1"
    assert payload["documents"][0]["source_dataset"] == "CSC"
    assert payload["documents"][0]["gold_hpo_terms"] == [
        {
            "id": "HP:0001513",
            "label": "Obesity",
            "assertion": "PRESENT",
            "evidence_spans": [],
        }
    ]


def _write_directory_document(base_dir, dataset: str, doc_id: str) -> None:
    annotations_dir = base_dir / dataset / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (annotations_dir / f"{doc_id}.json").write_text(
        json.dumps(
            {
                "doc_id": doc_id,
                "full_text": "The child has a wide thumb.",
                "annotations": [
                    {
                        "hpo_id": "HP:0011304",
                        "label": "Broad thumb",
                        "assertion_status": "affirmed",
                        "evidence_spans": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _incomplete_copy_warnings(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "#520" in record.getMessage()
    ]


@pytest.mark.parametrize("raw", ["normal", " Normal ", "NORMAL"])
def test_normal_assertion_scores_as_absent(raw) -> None:
    assert normalize_benchmark_assertion(raw, reject_unknown=True) == "ABSENT"
    assert normalize_benchmark_assertion(raw, reject_unknown=False) == "ABSENT"


def test_normal_gold_term_is_parsed_as_absent() -> None:
    assert parse_gold_terms([{"id": "HP:0011304", "assertion": "normal"}]) == [
        ("HP:0011304", "ABSENT")
    ]


@pytest.mark.parametrize("dataset", ["ID_68", "all"])
def test_load_phenobert_data_warns_once_for_incomplete_id_68(
    tmp_path, caplog, dataset
) -> None:
    _write_directory_document(tmp_path, "ID_68", "ID_68_1")
    _write_directory_document(tmp_path, "ID_68", "ID_68_2")
    _write_directory_document(tmp_path, "GeneReviews", "GeneReviews_1")

    with caplog.at_level(logging.WARNING, logger="phentrieve.benchmark.data_loader"):
        payload = load_phenobert_data(tmp_path, dataset=dataset)

    assert sum(doc["source_dataset"] == "ID_68" for doc in payload["documents"]) == 2
    warnings = _incomplete_copy_warnings(caplog)
    assert len(warnings) == 1
    assert "ID-68" in warnings[0]
    assert "incomplete" in warnings[0]
    assert "reported results" in warnings[0]


def test_load_phenobert_data_does_not_warn_for_other_dataset(tmp_path, caplog) -> None:
    _write_directory_document(tmp_path, "ID_68", "ID_68_1")
    _write_directory_document(tmp_path, "GeneReviews", "GeneReviews_1")

    with caplog.at_level(logging.WARNING, logger="phentrieve.benchmark.data_loader"):
        payload = load_phenobert_data(tmp_path, dataset="GeneReviews")

    assert [doc["id"] for doc in payload["documents"]] == ["GeneReviews_1"]
    assert _incomplete_copy_warnings(caplog) == []


def test_repeated_descriptions_become_distinct_reproducible_ids(tmp_path) -> None:
    names = ["Seizure", "Fever", "Seizure", None, "Seizure [1]", "case_4"]
    test_file = tmp_path / "cases.json"
    test_file.write_text(
        json.dumps(
            [
                {"description": n, "text": str(i), "expected_hpo_ids": ["HP:1"]}
                for i, n in enumerate(names)
            ]
        )
    )

    ids = [d["id"] for d in load_json_benchmark_data(test_file)["documents"]]

    assert len(set(ids)) == len(names)
    # Unique descriptions are unchanged, so results of such files stay joinable.
    assert ids[1] == "Fever"
    assert ids[4] == "Seizure [1]"
    assert ids[2] == "Seizure [3]"
    assert ids == [d["id"] for d in load_json_benchmark_data(test_file)["documents"]]


def test_repeated_explicit_document_ids_are_rejected(tmp_path) -> None:
    document = {"id": "a", "text": "x", "gold_hpo_terms": []}
    test_file = tmp_path / "cases.json"
    test_file.write_text(json.dumps({"documents": [document, document]}))

    with pytest.raises(ValueError, match="Duplicate loaded document IDs: a"):
        load_benchmark_data(test_file)


def test_canonicalized_gold_keeps_the_original_id() -> None:
    identifiers = HPOIdentifierMap(
        aliases={"HP:OLD": "HP:NEW"}, active_ids=frozenset({"HP:NEW"})
    )
    documents = [
        {
            "id": "a",
            "gold_hpo_terms": [
                {"id": "HP:OLD", "label": "x", "assertion": "ABSENT"},
                {"id": "HP:GONE", "assertion": "PRESENT"},
            ],
        }
    ]

    converted, stats = canonicalize_document_gold(documents, identifiers)

    first, second = converted[0]["gold_hpo_terms"]
    assert first == {
        "id": "HP:NEW",
        "label": "x",
        "assertion": "ABSENT",
        "original_id": "HP:OLD",
    }
    assert second["id"] == "HP:GONE"
    assert (stats["applied"], stats["remapped"], stats["missing"]) == (True, 1, 1)
    assert documents[0]["gold_hpo_terms"][0]["id"] == "HP:OLD"


def _write_db(data_dir, *, alias_table: bool) -> None:
    db_path = write_tiny_hpo_db(data_dir)
    with HPODatabase(db_path) as db:
        if alias_table:
            db.bulk_insert_aliases([("HP:0009999", "HP:0001250", "replaced_by")])
            return
        # Like the published bundles that predate the alias table.
        with db._connection_scope() as conn:
            conn.execute("DROP TABLE hpo_term_aliases")


@pytest.mark.parametrize("alias_table", [False, True])
def test_gold_mapping_is_only_reported_as_applied_with_aliases(
    tmp_path, caplog, alias_table
) -> None:
    _write_db(tmp_path, alias_table=alias_table)
    documents = [{"id": "a", "gold_hpo_terms": ["HP:0009999", "HP:0001250"]}]

    with caplog.at_level(logging.WARNING):
        identifiers = load_hpo_identifier_map(tmp_path)
    converted, stats = canonicalize_document_gold(documents, identifiers)

    assert stats["applied"] is alias_table
    assert (stats["remapped"], stats["missing"]) == ((1, 0) if alias_table else (0, 1))
    assert converted[0]["gold_hpo_terms"][0]["id"] == (
        "HP:0001250" if alias_table else "HP:0009999"
    )
    # An unmappable database is a problem of the user, who is told the remedy.
    assert ("phentrieve data prepare" in caplog.text) is not alias_table
