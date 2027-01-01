"""``disease rank`` reads ``text process`` output and rejects unknown formats."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from phentrieve.cli.disease_commands import _iter_input_cases
from phentrieve.cli.text_commands import _format_and_output_results

pytestmark = pytest.mark.unit

SEIZURE, FEVER, ATAXIA = "HP:0001250", "HP:0001945", "HP:0001251"


def _term(hpo_id: str, status: str | None = "affirmed", **extra: Any) -> dict[str, Any]:
    return {
        "id": hpo_id,
        "name": hpo_id,
        "score": 0.9,
        "confidence": 0.9,
        "assertion_status": status,
        "chunks": [0],
        **extra,
    }


def _write(path: Path, *records: Any) -> list[Path]:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    return [path]


@pytest.fixture
def text_process_output(capsys):
    def render(output_format: str) -> str:
        capsys.readouterr()
        _format_and_output_results(
            [
                {
                    "chunk_idx": 0,
                    "chunk_text": "text",
                    "matches": [{"id": ATAXIA, "name": "Ataxia", "score": 0.4}],
                }
            ],
            [_term(SEIZURE), _term(FEVER, "negated")],
            [{"text": "text"}],
            "en",
            output_format,
            family_history_findings=[_term(ATAXIA, experiencer="family_history")],
        )
        return capsys.readouterr().out

    return render


@pytest.mark.parametrize("name", ["out.json", "out.jsonl"])
def test_json_lines_output_is_one_case(tmp_path, text_process_output, name):
    path = tmp_path / name
    path.write_text(text_process_output("json_lines"))

    assert _iter_input_cases([path]) == [
        ("out", [(SEIZURE, "affirmed"), (FEVER, "negated")])
    ]


def test_json_lines_output_from_stdin(monkeypatch, text_process_output):
    monkeypatch.setattr("sys.stdin", io.StringIO(text_process_output("json_lines")))
    cases = _iter_input_cases([Path("-")])
    assert cases == [("stdin", [(SEIZURE, "affirmed"), (FEVER, "negated")])]


def test_rich_summary_output(tmp_path, text_process_output):
    path = tmp_path / "out.json"
    path.write_text(text_process_output("rich_json_summary"))
    assert _iter_input_cases([path]) == [
        ("out", [(SEIZURE, "affirmed"), (FEVER, "negated")])
    ]


def test_output_of_earlier_versions(tmp_path):
    """The chunks used to be labelled like the aggregated terms."""
    chunk = {"chunk_idx": 0, "matches": [{"id": ATAXIA}]}
    path = _write(
        tmp_path / "old.jsonl", _term(SEIZURE), {"aggregated_hpo_terms": [chunk]}
    )
    assert _iter_input_cases(path) == [("old", [(SEIZURE, "affirmed")])]


def test_batches_still_have_one_case_per_line(tmp_path):
    path = _write(
        tmp_path / "b.jsonl", {"case_id": "x", "terms": [SEIZURE]}, {"hpo_ids": [FEVER]}
    )
    assert _iter_input_cases(path) == [
        ("x", [(SEIZURE, "affirmed")]),
        ("b:2", [(FEVER, "affirmed")]),
    ]


@pytest.mark.parametrize(
    "payload",
    [{"foo": 1}, {"id": "case-1", "phenotypes": [SEIZURE]}, {"terms": [{"name": "x"}]}],
)
def test_unknown_format_is_an_error_not_an_empty_profile(tmp_path, payload):
    with pytest.raises(ValueError, match="HPO"):
        _iter_input_cases(_write(tmp_path / "a.json", payload))


def test_mixing_a_text_and_a_batch_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="mixes"):
        _iter_input_cases(
            _write(tmp_path / "a.jsonl", _term(SEIZURE), {"terms": [FEVER]})
        )


@pytest.mark.parametrize("payload", [{"terms": []}, {"phenotypicFeatures": None}])
def test_explicitly_empty_profile_is_allowed(tmp_path, payload):
    assert _iter_input_cases(_write(tmp_path / "a.json", payload)) == [("a", [])]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({}, [(SEIZURE, "affirmed")]),
        ({"status": None}, [(SEIZURE, "unknown")]),
        ({"assertion": ""}, [(SEIZURE, "unknown")]),
        ({"assertion_status": None, "status": "negated"}, [(SEIZURE, "negated")]),
        ({"excluded": "true"}, [(SEIZURE, "excluded")]),
        ({"excluded": "false"}, [(SEIZURE, "affirmed")]),
        ({"experiencer": "proband"}, [(SEIZURE, "affirmed")]),
        ({"experiencer": "family_history"}, []),
        ({"experiencer": "unknown"}, []),
    ],
)
def test_only_the_patients_findings_count_as_present(tmp_path, capsys, entry, expected):
    terms = [{"hpo_id": SEIZURE, **entry}, FEVER]
    path = _write(tmp_path / "a.json", {"terms": terms})
    assert _iter_input_cases(path) == [("a", [*expected, (FEVER, "affirmed")])]
    # Left-out findings are named, never dropped silently
    assert (SEIZURE in capsys.readouterr().err) is (not expected)


@pytest.mark.parametrize(
    "fields",
    [
        {"negated": True},
        {"present": False},
        {"Experiencer": "mother"},
        {"person": "mother"},
        {"assertion": "affirmed", "status": "negated"},
        {"assertion": "negated", "excluded": False},
    ],
)
@pytest.mark.parametrize("shape", ["terms", "list", "phenotypicFeatures"])
def test_status_that_is_not_read_is_an_error(tmp_path, fields, shape):
    """Ignoring the field would score a present finding of the patient."""
    entry = {"hpo_id": SEIZURE, "type": {"id": SEIZURE}, **fields}
    payload = [entry] if shape == "list" else {shape: [entry]}
    with pytest.raises(ValueError, match=f"{SEIZURE}: "):
        _iter_input_cases(_write(tmp_path / "a.json", payload))


def test_other_extra_fields_of_a_profile_are_ignored(tmp_path):
    entry = {
        "hpo_id": SEIZURE,
        "label": "Seizure",
        "patient": "P1",
        "notes": "no fever, mother well",
        "score": 0.9,
        "severity": {"id": "HP:0012828"},
        "other": "x",
    }
    path = _write(tmp_path / "a.json", {"id": "case", "terms": [entry]})
    assert _iter_input_cases(path) == [("case", [(SEIZURE, "affirmed")])]


def test_status_fields_of_a_phenotypic_feature_are_read(tmp_path, capsys):
    features = [
        {"type": {"id": SEIZURE}, "assertion": "negated"},
        {"type": {"id": ATAXIA}, "experiencer": "mother"},
        {"type": {"id": FEVER}, "excluded": False},
    ]
    path = _write(tmp_path / "a.json", {"phenotypicFeatures": features})
    expected = [(SEIZURE, "negated"), (FEVER, "affirmed")]
    assert _iter_input_cases(path) == [("a", expected)]
    assert ATAXIA in capsys.readouterr().err


def test_unreadable_excluded_flag_is_an_error(tmp_path):
    feature = {"type": {"id": SEIZURE}, "excluded": "maybe"}
    with pytest.raises(ValueError, match="excluded"):
        _iter_input_cases(
            _write(tmp_path / "a.json", {"phenotypicFeatures": [feature]})
        )


QUERY_HITS = [{"rank": 1, "hpo_id": SEIZURE, "name": "Seizure", "confidence": 1.0}]


@pytest.mark.parametrize(
    "payload",
    [
        # `phentrieve query --output-format json`, plain and per sentence
        {"query_text_processed": "no seizures", "hpo_terms": QUERY_HITS},
        [{"query_text_processed": "no seizures", "hpo_terms": QUERY_HITS}],
        {"original_query_assertion_status": "negated", "hpo_terms": QUERY_HITS},
        # REST /query and MCP search_hpo_terms
        {"query_text_received": "seizures", "results": QUERY_HITS},
        {"success": True, "query_assertion_status": "negated", "results": QUERY_HITS},
    ],
)
@pytest.mark.parametrize("name", ["a.json", "a.jsonl"])
def test_search_output_is_no_patient_profile(tmp_path, payload, name):
    with pytest.raises(ValueError, match="output of a term search"):
        _iter_input_cases(_write(tmp_path / name, payload))


FAMILY_ONLY = {
    "aggregated_hpo_terms": [],
    "family_history_findings": [_term(ATAXIA, experiencer="family_history")],
    "other_person_findings": [],
}


def test_only_findings_of_other_people_is_an_error_not_an_empty_ranking(tmp_path):
    for name, records in {
        "rest.json": [FAMILY_ONLY],
        "lines.jsonl": [
            {"chunk_results": []},
            {"family_history_findings": FAMILY_ONLY["family_history_findings"]},
        ],
    }.items():
        with pytest.raises(ValueError, match="no findings of the patient"):
            _iter_input_cases(_write(tmp_path / name, *records))


def test_other_cases_of_a_batch_are_still_ranked(tmp_path, capsys):
    path = _write(tmp_path / "b.jsonl", FAMILY_ONLY, {"terms": [FEVER]})
    assert _iter_input_cases(path) == [("b:1", []), ("b:2", [(FEVER, "affirmed")])]
    assert ATAXIA in capsys.readouterr().err


def test_an_extraction_without_any_finding_is_an_empty_profile(tmp_path):
    empty = {**FAMILY_ONLY, "family_history_findings": []}
    assert _iter_input_cases(_write(tmp_path / "a.json", empty)) == [("a", [])]


def test_a_truncated_tool_result_is_pointed_out(tmp_path, capsys):
    envelope = {
        "success": True,
        "result": {"aggregated_hpo_terms": [_term(SEIZURE)]},
        "_meta": {"truncated": {"returned": 1, "total": 9}},
    }
    path = _write(tmp_path / "a.json", envelope)
    assert _iter_input_cases(path) == [("a", [(SEIZURE, "affirmed")])]
    assert "only part of the findings" in capsys.readouterr().err
