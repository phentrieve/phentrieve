"""Unit tests for GA4GH Phenopacket v2 ECO resource and subject export (#597)."""

from __future__ import annotations

import datetime
import json

import pytest

from phentrieve.phenopackets.utils import (
    export_phenopacket_bundle,
    format_as_phenopacket_v2,
)

pytestmark = pytest.mark.unit


def test_phenopacket_declares_eco_resource_and_optional_subject() -> None:
    fixed_ts = datetime.datetime(2026, 12, 5, 12, 0, 0, tzinfo=datetime.UTC)
    raw = format_as_phenopacket_v2(
        aggregated_results=[
            {
                "id": "HP:0001250",
                "name": "Seizure",
                "confidence": 0.95,
                "rank": 1,
                "status": "present",
            },
            {
                "id": "HP:0000252",
                "name": "Microcephaly",
                "confidence": 0.90,
                "rank": 2,
                "status": "negated",
            },
        ],
        phentrieve_version="0.37.0",
        hpo_version="v2026-09-01",
        phenopacket_id="case-42",
        subject_id="proband-42",
        subject_sex="FEMALE",
        created=fixed_ts,
    )
    data = json.loads(raw)
    assert data["id"] == "case-42"
    assert data["subject"] == {"id": "proband-42", "sex": "FEMALE"}
    assert data["metaData"]["created"] == "2026-12-05T12:00:00Z"
    prefixes = {r["namespacePrefix"] for r in data["metaData"]["resources"]}
    assert {"HP", "ECO"} <= prefixes
    by_id = {pf["type"]["id"]: pf for pf in data["phenotypicFeatures"]}
    assert "excluded" not in by_id["HP:0001250"]
    assert by_id["HP:0000252"]["excluded"] is True


def test_export_phenopacket_bundle_forwards_subject_and_id() -> None:
    bundle = export_phenopacket_bundle(
        aggregated_results=[],
        phentrieve_version="0.37.0",
        hpo_version="v2026-09-01",
        phenopacket_id="empty-case",
        subject_id="subj-1",
    )
    data = json.loads(bundle["phenopacket_json"])
    assert data["id"] == "empty-case"
    assert data["subject"]["id"] == "subj-1"
    prefixes = {r["namespacePrefix"] for r in data["metaData"]["resources"]}
    assert {"HP", "ECO"} <= prefixes


def test_phenopacket_blank_subject_omitted_and_invalid_sex_raises() -> None:
    raw = format_as_phenopacket_v2(
        aggregated_results=[],
        phentrieve_version="0.37.0",
        hpo_version="v2026-09-01",
        subject_id="   ",
        subject_sex="FEMALE",
    )
    assert "subject" not in json.loads(raw)

    with pytest.raises(ValueError, match="Invalid subject_sex"):
        format_as_phenopacket_v2(
            aggregated_results=[],
            phentrieve_version="0.37.0",
            hpo_version="v2026-09-01",
            subject_id="proband-1",
            subject_sex="F",
        )
