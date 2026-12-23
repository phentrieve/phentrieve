"""export_phenopacket reads hand-written phenotype dicts without ever turning an
unclear or foreign finding into an observed feature of the patient."""

from __future__ import annotations

import asyncio

import pytest

from api.mcp.facade import create_phentrieve_mcp
from tests.unit.tiny_hpo_db import use_hpo_data_dir, write_tiny_hpo_db

pytestmark = pytest.mark.unit


def _export(*phenotypes: dict, **args) -> dict:
    return asyncio.run(
        create_phentrieve_mcp().call_tool(
            "export_phenopacket",
            {"case_id": "C1", "phenotypes": list(phenotypes), **args},
        )
    ).structured_content


def _seizure(**fields) -> dict:
    return {"hpo_id": "HP:0001250", "label": "Seizure", **fields}


def _features(envelope: dict) -> list[tuple[str, bool]]:
    assert envelope["success"] is True, envelope
    return [
        (f["type"]["id"], f.get("excluded", False))
        for f in envelope["result"]["phenopacket"].get("phenotypicFeatures", [])
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"assertion": "affirmed"},
        {"assertion": "Present"},
        {"assertion": "confirmed", "experiencer": "patient"},
        {"assertion": "affirmed", "excluded": False, "experiencer": None},
        {"assertion": "affirmed", "excluded": "false", "experiencer": "proband"},
    ],
)
def test_patient_findings_are_exported_as_observed(fields):
    envelope = _export(_seizure(**fields))
    assert _features(envelope) == [("HP:0001250", False)]
    assert "dropped_phenotypes" not in envelope["_meta"]


@pytest.mark.parametrize(
    "fields",
    [
        {"assertion": "ruled out"},
        {"assertion": "ruled_out"},
        {"assertion": "not present"},
        {"assertion": "absent"},
        {"assertion": "Denied"},
        {"assertion": False},
        {"assertion": "affirmed", "excluded": True},
        {"assertion": "affirmed", "excluded": "true"},
        {"assertion": "affirmed", "excluded": "True"},
    ],
)
def test_ruled_out_findings_are_exported_as_excluded(fields):
    assert _features(_export(_seizure(**fields))) == [("HP:0001250", True)]


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"experiencer": "family_member"}, "family_history"),
        ({"experiencer": "family history"}, "family_history"),
        ({"experiencer": "relative"}, "family_history"),
        ({"experiencer": "Mother"}, "family_history"),
        ({"experiencer": "maternal aunt"}, "family_history"),
        ({"assertion": "family_history"}, "family_history"),
        # What a relative does not have is not a negative finding of the patient.
        ({"assertion": "family_history", "excluded": True}, "family_history"),
        ({"experiencer": "mother", "excluded": True}, "family_history"),
        ({"experiencer": "donor"}, "other_person"),
        ({"experiencer": "unknown"}, "unknown_experiencer"),
        ({"assertion": "uncertain"}, "uncertain"),
        ({"assertion": "suspected"}, "uncertain"),
        ({"assertion": "unknown"}, "unknown_assertion"),
    ],
)
@pytest.mark.parametrize("mode", ["minimal", "compact", "standard", "full"])
def test_findings_left_out_are_reported(fields, reason, mode):
    envelope = _export(
        _seizure(**fields),
        {"hpo_id": "HP:0001251", "label": "Ataxia", "assertion": "affirmed"},
        response_mode=mode,
    )
    assert _features(envelope) == [("HP:0001251", False)]
    assert envelope["_meta"]["dropped_phenotypes"] == [
        {"hpo_id": "HP:0001250", "reason": reason}
    ]


@pytest.mark.parametrize(
    "fields,field",
    [
        ({"assertion": "maybe-ish"}, "assertion"),
        # "rule out X" in a note means X is suspected, not excluded.
        ({"assertion": "rule out"}, "assertion"),
        ({"status": "seen by neurology"}, "assertion"),
        # "child" can be the patient; the caller has to say.
        ({"experiencer": "child"}, "experiencer"),
        ({"experiencer": "cat"}, "experiencer"),
        ({"excluded": "partly"}, "excluded"),
    ],
)
def test_unrecognized_values_are_rejected_with_the_allowed_ones(fields, field):
    envelope = _export({"hpo_id": "HP:0001251", "label": "Ataxia"}, _seizure(**fields))
    assert envelope["success"] is False
    assert envelope["error_code"] == "invalid_input"
    assert envelope["field"] == f"phenotypes[1].{field}"
    assert envelope["allowed_values"]
    # The caller's free text is not echoed back.
    assert str(next(iter(fields.values()))) not in envelope["message"]


@pytest.mark.parametrize(
    "fields",
    [
        {"negated": True},
        {"present": False},
        {"polarity": "negative"},
        {"person": "mother"},
        {"Experiencer": "mother"},
        {"assertion": "affirmed", "status": "negated"},
        {"assertion": "negated", "excluded": False},
    ],
)
def test_unknown_keys_and_contradictions_are_rejected(fields):
    envelope = _export(_seizure(**fields))
    assert envelope["success"] is False
    assert envelope["error_code"] == "invalid_input"
    assert envelope["field"].startswith("phenotypes[0]")


@pytest.mark.parametrize("empty", [None, "", " "])
def test_an_empty_assertion_was_not_determined(empty):
    envelope = _export(_seizure(assertion=empty))
    assert _features(envelope) == []
    assert envelope["_meta"]["dropped_phenotypes"] == [
        {"hpo_id": "HP:0001250", "reason": "unknown_assertion"}
    ]


def test_every_field_of_an_extracted_term_is_accepted():
    """Raw and projected terms of both backends can be handed over unchanged."""
    from api.mcp.projection import project_aggregated_terms_for_mcp
    from phentrieve.text_processing._hpo_extraction_helpers import aggregate_and_rank

    evidence = {
        "score": 0.9,
        "chunk_idx": 0,
        "text": "seizures",
        "name": "Seizure",
        "status": "affirmed",
        "text_attributions": [],
    }
    standard = aggregate_and_rank(
        evidence_map={"HP:0001250": [evidence]},
        min_confidence_for_aggregated=0.0,
        hpo_synonyms_cache={},
        hpo_definitions_cache={},
        include_details=True,
    )
    llm = _seizure(
        status="affirmed",
        experiencer="proband",
        temporality=None,
        excluded=False,
        evidence="seizures",
        evidence_records=[],
        invalid_chunk_reference_count=0,
        max_score_from_evidence=0.9,
        negated_qualifier="fever",
        qualifier_surface_text="fever",
        warnings=[],
        modifiers=[],
    )
    for term in (*standard, llm):
        for record in (term, *project_aggregated_terms_for_mcp([term])):
            assert _features(_export(record)) == [("HP:0001250", False)]


@pytest.mark.parametrize(
    "args,field",
    [
        ({"phenotypes": [{"hpo_id": "seizure", "label": "x"}]}, "phenotypes[0].hpo_id"),
        ({"phenotypes": [_seizure(score=7)]}, "phenotypes[0].confidence"),
        ({"subject": {"id": "P1", "sex": "purple"}}, "subject.sex"),
        ({"subject": {"id": "P1", "age": 4}}, "subject.age"),
        ({"case_id": "   "}, "case_id"),
    ],
)
def test_bad_request_fields_stay_invalid_input(args, field):
    envelope = asyncio.run(
        create_phentrieve_mcp().call_tool(
            "export_phenopacket",
            {"case_id": "C1", "phenotypes": [_seizure()], **args},
        )
    ).structured_content
    assert envelope["error_code"] == "invalid_input"
    assert envelope["field"] == field


def test_missing_label_is_resolved_from_the_hpo_database(tmp_path, monkeypatch):
    use_hpo_data_dir(monkeypatch, tmp_path / "data")
    write_tiny_hpo_db(tmp_path / "data")
    envelope = _export({"hpo_id": "HP:0000001", "assertion": "affirmed"})
    feature = envelope["result"]["phenopacket"]["phenotypicFeatures"][0]
    assert feature["type"]["label"] == "All"
