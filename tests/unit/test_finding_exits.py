"""One mixed set of findings through every exit of the extraction result.

Whatever leaves Phentrieve must keep a finding's polarity and person, or say that the
finding was left out. A finding that silently changes either, or silently disappears,
is the failure that matters most to a reader of the output.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from phentrieve.assertion_vocab import (
    canonicalize_assertion,
    first_assertion_value,
    is_excluded,
    parse_experiencer,
)
from phentrieve.cli.disease_commands import _iter_input_cases
from phentrieve.cli.text_commands import _format_and_output_results
from phentrieve.phenopackets.utils import findings_for_export

pytestmark = pytest.mark.unit

SEIZURE, ATAXIA, FEVER = "HP:0001250", "HP:0001251", "HP:0001945"
MYOPIA, CATARACT, SCOLIOSIS = "HP:0000545", "HP:0000518", "HP:0002650"

# (term, person) -> polarity. Ataxia and fever are found in two people each, with
# opposite polarity: neither may be mixed up with the patient's.
FINDINGS = {
    (SEIZURE, "proband"): "affirmed",
    (ATAXIA, "proband"): "negated",
    (MYOPIA, "proband"): "uncertain",
    (FEVER, "proband"): "affirmed",
    (ATAXIA, "family_history"): "affirmed",
    (CATARACT, "family_history"): "affirmed",
    (SCOLIOSIS, "family_history"): "negated",
    (FEVER, "other"): "negated",
}
PATIENT = {term: p for (term, person), p in FINDINGS.items() if person == "proband"}
OTHER_PEOPLE = {key: p for key, p in FINDINGS.items() if key[1] != "proband"}
FOUND_IN_OTHERS = {term for term, _person in OTHER_PEOPLE}

View = dict[tuple[str, str], str]


def _service_result() -> dict[str, Any]:
    """The finding lists as the text service returns them."""

    def terms(person: str) -> list[dict[str, Any]]:
        return [
            {
                "id": term,
                "name": f"label {term}",
                "score": 0.9,
                "confidence": 0.9,
                "count": 1,
                "evidence_count": 1,
                "chunks": [0],
                "rank": rank,
                "status": polarity,
                "assertion_status": polarity,
                "text_attributions": [],
                **({"experiencer": person} if person != "proband" else {}),
            }
            for rank, ((term, owner), polarity) in enumerate(FINDINGS.items(), 1)
            if owner == person
        ]

    return {
        "meta": {},
        "processed_chunks": [
            {
                "chunk_id": 1,
                "text": "text",
                "status": "affirmed",
                "hpo_matches": [
                    {
                        "id": term,
                        "name": f"label {term}",
                        "score": 0.9,
                        "assertion_status": polarity,
                        "experiencer": person,
                    }
                    for (term, person), polarity in FINDINGS.items()
                ],
            }
        ],
        "aggregated_hpo_terms": terms("proband"),
        "family_history_findings": terms("family_history"),
        "other_person_findings": terms("other"),
    }


def _view(records: list[dict[str, Any]], default_person: str = "proband") -> View:
    """What a reader who follows the documented fields takes from the records."""
    view: View = {}
    for record in records:
        person = parse_experiencer(record.get("experiencer") or default_person)
        assert person is not None
        polarity = canonicalize_assertion(first_assertion_value(record))
        if record.get("excluded") or is_excluded(polarity):
            polarity = "negated"
        key = (record.get("hpo_id") or record["id"], person)
        assert key not in view
        view[key] = polarity
    return view


def _view_of_lists(result: dict[str, Any]) -> View:
    return (
        _view(result["aggregated_hpo_terms"])
        | _view(result["family_history_findings"], "unknown")
        | _view(result["other_person_findings"], "unknown")
    )


def _rest_result() -> dict[str, Any]:
    from api.schemas.text_processing_schemas import TextProcessingRequest
    from api.services.text_processing_execution import (
        adapt_shared_service_response_to_api,
    )

    response = adapt_shared_service_response_to_api(
        _service_result(), request=TextProcessingRequest(text="text")
    )
    return response.model_dump(mode="json", by_alias=True)


def _mcp_envelope(monkeypatch: pytest.MonkeyPatch, mode: str) -> dict[str, Any]:
    async def fake_retriever(**_kwargs: Any) -> object:
        return object()

    monkeypatch.setattr(
        "api.dependencies.get_dense_retriever_dependency", fake_retriever
    )
    monkeypatch.setattr(
        "api.mcp.tools.retrieval.extract_hpo_terms_service",
        lambda **_kwargs: _service_result(),
    )
    return _mcp_call("extract_hpo_terms", text="text", response_mode=mode)


def _mcp_call(tool: str, **arguments: Any) -> dict[str, Any]:
    import asyncio

    from api.mcp.facade import create_phentrieve_mcp

    content = asyncio.run(
        create_phentrieve_mcp().call_tool(tool, arguments)
    ).structured_content
    assert content is not None
    return content


def _cli_output(capsys: pytest.CaptureFixture[str], output_format: Any) -> Any:
    result = _service_result()
    capsys.readouterr()
    _format_and_output_results(
        [{"chunk_idx": 0, "chunk_text": "text", "matches": []}],
        result["aggregated_hpo_terms"],
        [{"text": "text"}],
        "en",
        output_format,
        input_text="text",
        family_history_findings=result["family_history_findings"],
        other_person_findings=result["other_person_findings"],
    )
    return capsys.readouterr()


# --------------------------------------------------------------------------- #
# Exits that return the lists: nothing changes and nothing is missing
# --------------------------------------------------------------------------- #
def test_rest_response_keeps_every_finding() -> None:
    result = _rest_result()
    assert _view_of_lists(result) == FINDINGS
    assert _view(result["processed_chunks"][0]["hpo_matches"]) == FINDINGS


@pytest.mark.parametrize("mode", ["minimal", "compact", "standard", "full"])
def test_mcp_response_keeps_every_finding(monkeypatch, mode) -> None:
    result = _mcp_envelope(monkeypatch, mode)["result"]
    assert _view_of_lists(result) == FINDINGS
    assert _view(result["processed_chunks"][0]["hpo_matches"]) == FINDINGS


def test_cli_json_lines_keep_every_finding(capsys) -> None:
    records = [
        json.loads(line) for line in _cli_output(capsys, "json_lines").out.splitlines()
    ]
    extras = {
        k: v for record in records if "id" not in record for k, v in record.items()
    }
    assert (
        _view_of_lists(
            {"aggregated_hpo_terms": [r for r in records if "id" in r], **extras}
        )
        == FINDINGS
    )


def test_cli_rich_summary_keeps_every_finding(capsys) -> None:
    document = json.loads(_cli_output(capsys, "rich_json_summary").out)["document"]
    assert (
        _view_of_lists({**document, "aggregated_hpo_terms": document["hpo_terms"]})
        == FINDINGS
    )


def test_csv_holds_the_patients_findings_and_names_the_others(capsys) -> None:
    output = _cli_output(capsys, "csv_hpo_list")
    rows = list(csv.DictReader(io.StringIO(output.out.strip())))
    assert {row["hpo_id"]: row["status"] for row in rows} == PATIENT
    assert all(term in output.err for term in FOUND_IN_OTHERS)


# --------------------------------------------------------------------------- #
# Exits to a Phenopacket: only certain findings of the patient, the rest is named
# --------------------------------------------------------------------------- #
def _packet_from_cli(monkeypatch, capsys) -> tuple[str, str]:
    output = _cli_output(capsys, "phenopacket_v2_json")
    return output.out, output.err


def _packet_from_interactive_cli(monkeypatch, capsys) -> tuple[str, str]:
    from phentrieve.cli import text_interactive as module

    answers = iter(["text", "!p", "q"])
    monkeypatch.setattr("rich.prompt.Prompt.ask", lambda *_a, **_k: next(answers))
    monkeypatch.setattr(
        "phentrieve.embeddings.load_embedding_model", lambda **_kwargs: object()
    )
    monkeypatch.setattr(
        module.DenseRetriever, "from_model_name", lambda **_kwargs: object()
    )
    monkeypatch.setattr(module, "TextProcessingPipeline", lambda **_kwargs: object())
    monkeypatch.setattr(
        module, "run_full_text_service", lambda **_kwargs: _service_result()
    )
    module.interactive_text_mode(strategy="simple")
    output = capsys.readouterr()
    return output.out[output.out.index("{\n") : output.out.rindex("}") + 1], output.err


def _packet_from_rest(monkeypatch, capsys) -> tuple[str, str]:
    """The REST request has no field for the person: only the patient's list goes in."""
    from fastapi.testclient import TestClient

    from api.main import app

    body = {
        "case_id": "C",
        "phenotypes": [
            {"hpo_id": term, "label": term, "assertion_status": polarity}
            for term, polarity in PATIENT.items()
        ],
    }
    response = TestClient(app).post("/api/v1/phenopackets/export", json=body)
    assert response.status_code == 200, response.text
    payload = response.json()
    return payload["phenopacket_json"], json.dumps(payload["dropped_phenotypes"])


def _packet_from_mcp(monkeypatch, capsys) -> tuple[str, str]:
    result = _mcp_envelope(monkeypatch, "compact")["result"]
    envelope = _mcp_call(
        "export_phenopacket",
        case_id="C",
        phenotypes=[
            *result["aggregated_hpo_terms"],
            *result["family_history_findings"],
            *result["other_person_findings"],
        ],
    )
    assert envelope["success"] is True, envelope
    return (
        json.dumps(envelope["result"]["phenopacket"]),
        json.dumps(envelope["_meta"]["dropped_phenotypes"]),
    )


@pytest.mark.parametrize(
    ("export", "receives_other_people"),
    [
        (_packet_from_cli, True),
        (_packet_from_interactive_cli, True),
        (_packet_from_mcp, True),
        (_packet_from_rest, False),
    ],
)
def test_phenopacket_holds_the_patient_only_and_names_the_rest(
    monkeypatch, capsys, export: Callable[..., tuple[str, str]], receives_other_people
) -> None:
    packet, disclosure = export(monkeypatch, capsys)
    features = {
        f["type"]["id"]: "negated" if f.get("excluded") else "affirmed"
        for f in json.loads(packet)["phenotypicFeatures"]
    }
    certain = {term: p for term, p in PATIENT.items() if p != "uncertain"}
    assert features == certain
    assert MYOPIA in disclosure
    if receives_other_people:
        assert all(term in disclosure for term in FOUND_IN_OTHERS)


# --------------------------------------------------------------------------- #
# Exits to `disease rank`
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "source",
    [
        "rest",
        "mcp_envelope",
        "mcp_result",
        "json_lines",
        "rich_json_summary",
        "phenopacket_v2_json",
    ],
)
def test_disease_rank_reads_the_patients_findings(
    monkeypatch, capsys, tmp_path: Path, source: str
) -> None:
    if source == "rest":
        text = json.dumps(_rest_result())
    elif source.startswith("mcp"):
        envelope = _mcp_envelope(monkeypatch, "standard")
        text = json.dumps(envelope if source == "mcp_envelope" else envelope["result"])
    else:
        text = _cli_output(capsys, source).out
    path = tmp_path / "case.json"
    path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    [(_case_id, terms)] = _iter_input_cases([path])

    profile = {
        term: "negated" if is_excluded(raw) else canonicalize_assertion(raw)
        for term, raw in terms
    }
    if source == "phenopacket_v2_json":  # hedged findings were left out before
        assert profile == {t: p for t, p in PATIENT.items() if p != "uncertain"}
    else:
        assert profile == PATIENT
        warnings = capsys.readouterr().err
        assert all(term in warnings for term in FOUND_IN_OTHERS)


# --------------------------------------------------------------------------- #
# Records whose fields contradict each other, or say that nothing was determined
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "fields",
    [
        {"assertion": "affirmed", "status": "negated"},
        {"assertion_status": "negated", "status": "affirmed"},
        {"assertion": "uncertain", "assertion_status": "affirmed"},
        {"assertion": None},
        {"status": ""},
    ],
)
def test_unclear_polarity_is_never_read_as_present_or_absent(tmp_path, fields) -> None:
    from phentrieve.phenopackets.utils import export_phenopacket_bundle

    record = {"hpo_id": SEIZURE, "label": "Seizure", **fields}

    bundle = export_phenopacket_bundle(aggregated_results=[record], hpo_version="v")
    assert "phenotypicFeatures" not in json.loads(bundle["phenopacket_json"])
    assert [d["hpo_id"] for d in bundle["dropped_phenotypes"]] == [SEIZURE]

    envelope = _mcp_call("export_phenopacket", case_id="C", phenotypes=[record])
    if envelope["success"]:
        assert "phenotypicFeatures" not in envelope["result"]["phenopacket"]
        assert envelope["_meta"]["dropped_phenotypes"] == [
            {"hpo_id": SEIZURE, "reason": "unknown_assertion"}
        ]
    else:
        assert envelope["error_code"] == "invalid_input"

    path = tmp_path / "case.json"
    path.write_text(json.dumps({"terms": [record]}))
    try:
        [(_case_id, terms)] = _iter_input_cases([path])
    except ValueError as error:
        assert "contradict" in str(error)
    else:
        assert terms == [(SEIZURE, "unknown")]


def test_agreeing_assertion_fields_are_no_contradiction() -> None:
    from phentrieve.assertion_vocab import has_conflicting_assertions

    for record in (
        {"assertion": "affirmed", "status": "present"},
        {"assertion": "negated", "status": "normal", "assertion_status": None},
        {"status": "uncertain"},
        {},
    ):
        assert not has_conflicting_assertions(record), record


def test_findings_for_export_never_lose_the_person() -> None:
    term = {"id": SEIZURE, "status": "affirmed"}
    findings = findings_for_export([term], [term], [{**term, "experiencer": "donor"}])
    assert [f.get("experiencer") for f in findings] == [None, "family_history", "donor"]
    assert "experiencer" not in term
