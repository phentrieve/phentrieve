"""Library exports: only findings of the patient with a readable polarity become
features, and whatever is left out is listed."""

from __future__ import annotations

import json

import pytest

from phentrieve.phenopackets.ontospan_export import export_to_ontospan_document
from phentrieve.phenopackets.utils import (
    NON_PROBAND_EXPERIENCERS,
    export_phenopacket_bundle,
    format_as_phenopacket_v2,
    is_proband_experiencer,
)

pytestmark = pytest.mark.unit

ATAXIA = {"id": "HP:0001251", "name": "Ataxia", "status": "affirmed"}


def _term(**fields) -> dict:
    return {"id": "HP:0001250", "name": "Seizure", "rank": 2, **fields}


def _features(packet_json: str) -> dict[str, bool]:
    return {
        f["type"]["id"]: f.get("excluded", False)
        for f in json.loads(packet_json).get("phenotypicFeatures", [])
    }


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"status": "affirmed", "experiencer": "mother"}, "family_history"),
        ({"status": "affirmed", "experiencer": "family_history"}, "family_history"),
        ({"assertion": "family_history", "excluded": True}, "family_history"),
        ({"status": "affirmed", "experiencer": "donor"}, "other_person"),
        ({"status": "affirmed", "experiencer": "???"}, "unknown_experiencer"),
        ({"assertion_status": "uncertain"}, "uncertain"),
        ({"status": "unknown"}, "unknown_assertion"),
        ({"status": "see letter"}, "unknown_assertion"),
        ({"status": "affirmed", "excluded": "partly"}, "unknown_assertion"),
    ],
)
def test_finding_that_is_not_an_observation_of_the_patient(fields, reason):
    bundle = export_phenopacket_bundle(
        aggregated_results=[ATAXIA, _term(**fields)],
        hpo_version="v",
        include_annotation_sidecar=True,
    )
    assert _features(bundle["phenopacket_json"]) == {"HP:0001251": False}
    assert bundle["dropped_phenotypes"] == [{"hpo_id": "HP:0001250", "reason": reason}]
    assert len(bundle["annotation_sidecar"]["annotations"]) == 1


@pytest.mark.parametrize(
    "fields,excluded",
    [
        ({}, False),
        ({"status": "present", "experiencer": "patient"}, False),
        ({"status": "affirmed", "excluded": "false"}, False),
        ({"assertion_status": "negated"}, True),
        ({"status": "ruled out"}, True),
        ({"status": "affirmed", "excluded": "true"}, True),
    ],
)
def test_patient_finding_keeps_its_polarity(fields, excluded):
    bundle = export_phenopacket_bundle(
        aggregated_results=[_term(**fields)], hpo_version="v"
    )
    assert _features(bundle["phenopacket_json"]) == {"HP:0001250": excluded}
    assert bundle["dropped_phenotypes"] == []


def test_both_entry_points_build_the_same_packet():
    import datetime

    args = {
        "aggregated_results": [ATAXIA, _term(status="negated", score=0.7)],
        "hpo_version": "v",
        "phenopacket_id": "P",
        "input_text": "note",
        "subject_id": "S",
        "created": datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
    }
    assert (
        format_as_phenopacket_v2(**args)
        == export_phenopacket_bundle(**args)["phenopacket_json"]
    )


def test_shared_experiencer_helpers_are_public():
    assert "family_history" in NON_PROBAND_EXPERIENCERS
    assert is_proband_experiencer(None)
    assert not is_proband_experiencer("sister")


@pytest.mark.parametrize(
    "fields,assertion,experiencer",
    [
        ({"assertion": "present"}, "present", "patient"),
        ({"assertion": "ruled out"}, "absent", "patient"),
        ({"assertion": "see letter"}, "uncertain", "patient"),
        ({"assertion": "present", "excluded": "true"}, "absent", "patient"),
        ({"assertion": "present", "experiencer": "mother"}, "present", "family_member"),
        ({"assertion": "family_history"}, "present", "family_member"),
        ({"assertion": "present", "experiencer": "???"}, "present", "unknown"),
        ({"assertion": None}, "uncertain", "patient"),
        ({"assertion": "present", "status": "negated"}, "uncertain", "patient"),
        (
            {"assertion": "family_history", "status": "affirmed"},
            "present",
            "family_member",
        ),
    ],
)
def test_ontospan_axes_use_the_same_vocabulary(fields, assertion, experiencer):
    doc = export_to_ontospan_document(
        [{"term_id": "HP:0001250", **fields}], "text", document_id="d", hpo_version="v"
    )
    axes = doc["annotation_set"]["annotations"][0]["axes"]
    assert axes["assertion"]["value"] == assertion
    assert axes["experiencer"]["value"] == experiencer


@pytest.mark.parametrize(
    "match,excluded", [({}, True), ({"status": "affirmed"}, False)]
)
def test_match_without_assertion_has_the_status_of_its_chunk(match, excluded):
    chunk = {"chunk_text": "no seizures", "status": "negated"}
    packet = format_as_phenopacket_v2(
        chunk_results=[{**chunk, "matches": [_term(**match)]}], hpo_version="v"
    )
    assert _features(packet) == {"HP:0001250": excluded}
