"""A relative's finding stays visible, and never reads as the patient's, whatever
the response mode and however much the token budget has to trim."""

from __future__ import annotations

import asyncio
import json

import pytest

from api.mcp.facade import create_phentrieve_mcp
from api.mcp.projection import project_extract_payload
from api.mcp.shaping import BUDGETS
from phentrieve.text_processing.full_text_service import adapt_standard_response

pytestmark = pytest.mark.unit

FAMILY_ID = "HP:0003002"
MODES = ["minimal", "compact", "standard", "full"]


def _standard_payload(n_chunks: int) -> dict:
    """Shared-service output for a note whose second sentence is about the mother."""
    chunks, chunk_results, aggregated = [], [], []
    for i in range(n_chunks):
        family = i == 1
        text = (
            "Mother had breast carcinoma at age 40"
            if family
            else f"patient had clinical finding number {i} noted"
        )
        chunks.append(
            {
                "text": text,
                "status": "affirmed",
                "assertion_details": {"experiencer": "family_history"}
                if family
                else {},
            }
        )
        matches = [
            {
                "id": FAMILY_ID if family and j == 0 else f"HP:{i * 10 + j:07d}",
                "name": f"Some phenotype label {i}-{j}",
                "score": 0.8 - j / 20,
                "assertion_status": "affirmed",
            }
            for j in range(3)
        ]
        chunk_results.append({"chunk_idx": i, "matches": matches})
        term = {
            "id": matches[0]["id"],
            "name": matches[0]["name"],
            "score": 0.8,
            "chunks": [i],
            "status": "affirmed",
            "top_evidence_chunk_idx": i,
        }
        if not family:
            aggregated.append(term)
    family_term = {**aggregated[0], "id": FAMILY_ID, "chunks": [1]}
    return adapt_standard_response(
        chunks, (aggregated, chunk_results), family_results=[family_term]
    )


def _extract(monkeypatch, payload: dict, mode: str) -> tuple[dict, dict]:
    async def fake_retriever(**_kwargs):
        return object()

    monkeypatch.setattr(
        "api.dependencies.get_dense_retriever_dependency", fake_retriever
    )
    monkeypatch.setattr(
        "api.mcp.tools.retrieval.extract_hpo_terms_service", lambda **_kwargs: payload
    )
    envelope = asyncio.run(
        create_phentrieve_mcp().call_tool(
            "extract_hpo_terms", {"text": "x", "response_mode": mode}
        )
    ).structured_content
    assert envelope["success"] is True
    return envelope["result"], envelope["_meta"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n_chunks", [10, 20, 40])
def test_family_finding_is_never_trimmed_while_chunks_remain(
    monkeypatch, mode, n_chunks
):
    result, meta = _extract(monkeypatch, _standard_payload(n_chunks), mode)

    if result["processed_chunks"]:
        assert [t["hpo_id"] for t in result["family_history_findings"]] == [FAMILY_ID]
        assert "family_history_findings_truncated" not in meta
        assert len(result["aggregated_hpo_terms"]) == n_chunks - 1
        assert "truncated" not in meta
    else:
        assert meta["processed_chunks_truncated"]["returned"] == 0


def test_chunks_are_trimmed_first_in_the_default_mode(monkeypatch):
    result, meta = _extract(monkeypatch, _standard_payload(20), "compact")
    trunc = meta["processed_chunks_truncated"]
    assert 0 < trunc["returned"] < trunc["total"] == 20
    assert len(result["family_history_findings"]) == 1
    assert len(json.dumps(result)) <= 12_000


@pytest.mark.parametrize("mode", MODES)
def test_family_sentence_matches_name_their_experiencer(monkeypatch, mode):
    result, _meta = _extract(monkeypatch, _standard_payload(4), mode)
    chunks = {c["chunk_id"]: c for c in result["processed_chunks"]}
    assert chunks[2]["experiencer"] == "family_history"
    assert {m["experiencer"] for m in chunks[2]["hpo_matches"]} == {"family_history"}
    # The patient's own sentences are not relabelled.
    assert "experiencer" not in chunks[1]
    assert all("experiencer" not in m for m in chunks[1]["hpo_matches"])


def test_experiencer_written_on_the_match_is_kept():
    payload = {
        "processed_chunks": [
            {
                "chunk_id": 1,
                "text": "Donor had hepatitis.",
                "hpo_matches": [
                    {"id": "HP:0012115", "name": "Hepatitis", "experiencer": "other"}
                ],
            }
        ]
    }
    match = project_extract_payload(payload)["processed_chunks"][0]["hpo_matches"][0]
    assert match["experiencer"] == "other"


def test_patient_term_in_a_shared_sentence_stays_the_patients():
    """LLM backend: "she and her mother have seizures" is marked as a family
    sentence, but the finding was resolved as the patient's."""
    payload = {
        "processed_chunks": [
            {
                "chunk_id": 1,
                "text": "She and her mother have seizures.",
                "assertion_details": {"experiencer": "family_history"},
                "hpo_matches": [{"id": "HP:0001250", "name": "Seizure"}],
            }
        ],
        "aggregated_hpo_terms": [
            {"id": "HP:0001250", "name": "Seizure", "source_chunk_ids": [1]}
        ],
    }
    match = project_extract_payload(payload)["processed_chunks"][0]["hpo_matches"][0]
    assert match["experiencer"] == "proband"


def test_terms_of_the_family_and_other_lists_always_name_their_experiencer():
    term = {"id": "HP:0001250", "name": "Seizure", "status": "affirmed"}
    out = project_extract_payload(
        {
            "aggregated_hpo_terms": [term],
            "family_history_findings": [term],
            "other_person_findings": [term],
        }
    )
    assert out["family_history_findings"][0]["experiencer"] == "family_history"
    assert out["other_person_findings"][0]["experiencer"] == "other"
    assert "experiencer" not in out["aggregated_hpo_terms"][0]


def test_evidence_chunks_are_trimmed_before_other_person_findings(monkeypatch):
    payload = _standard_payload(20)
    [family_term] = payload["family_history_findings"]
    payload["other_person_findings"] = [
        {**family_term, "id": f"HP:{9_000_000 + i}", "experiencer": "other"}
        for i in range(20)
    ]
    result, meta = _extract(monkeypatch, payload, "compact")
    assert len(result["other_person_findings"]) == 20
    assert "other_person_findings_truncated" not in meta
    assert meta["processed_chunks_truncated"]["returned"] < 20


@pytest.mark.parametrize("mode", ["minimal", "compact", "standard"])
def test_long_notes_keep_some_findings_of_other_people(monkeypatch, mode):
    """The patient's terms alone are over budget here."""
    payload = _standard_payload(200)
    [family_term] = payload["family_history_findings"]
    for field, person in (
        ("family_history_findings", "family_history"),
        ("other_person_findings", "other"),
    ):
        payload[field] = [
            {**family_term, "id": f"HP:{9_000_000 + i}", "experiencer": person}
            for i in range(50)
        ]
    result, meta = _extract(monkeypatch, payload, mode)
    assert len(json.dumps(result)) <= BUDGETS[mode]
    for field in ("family_history_findings", "other_person_findings"):
        trunc = meta[f"{field}_truncated"]
        assert 1 <= trunc["returned"] == len(result[field]) < trunc["total"] == 50
        # The reserve is small: most of the space is for the patient's terms.
        assert len(json.dumps(result[field])) <= 0.11 * BUDGETS[mode]
    assert len(result["aggregated_hpo_terms"]) > len(result["family_history_findings"])


def test_a_single_family_finding_survives_a_long_note(monkeypatch):
    result, meta = _extract(monkeypatch, _standard_payload(80), "compact")
    assert [t["hpo_id"] for t in result["family_history_findings"]] == [FAMILY_ID]
    assert "family_history_findings_truncated" not in meta
    assert meta["truncated"]["total"] == 79


def test_an_empty_list_is_not_reported_as_truncated(monkeypatch):
    payload = _standard_payload(60)
    payload["other_person_findings"] = []
    result, meta = _extract(monkeypatch, payload, "minimal")
    assert result["other_person_findings"] == []
    assert "other_person_findings_truncated" not in meta
    # The larger lists were trimmed, so the budget was in force.
    assert meta["processed_chunks_truncated"]["total"] == 60


def test_export_hint_never_prefills_part_of_the_patients_terms(monkeypatch):
    # More terms than the pre-fill cap: the hint names the list.
    _result, meta = _extract(monkeypatch, _standard_payload(12), "compact")
    assert meta["next_commands"][0]["arguments"]["phenotypes"] == (
        "<result.aggregated_hpo_terms>"
    )
    # The response itself was cut: the hint says how many terms are missing.
    result, meta = _extract(monkeypatch, _standard_payload(60), "minimal")
    hint = meta["next_commands"][0]["arguments"]["phenotypes"]
    assert len(result["aggregated_hpo_terms"]) < 59
    assert "all 59" in hint and "_meta.truncated" in hint
