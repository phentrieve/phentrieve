"""``text interactive`` shows the polarity and the person of every match."""

from __future__ import annotations

from typing import Any

import pytest

from phentrieve.cli.text_interactive import _display_interactive_text_results

pytestmark = pytest.mark.unit


def _shown(capsys, chunk: dict[str, Any], **match: Any) -> str:
    match = {"id": "HP:0001250", "name": "Seizure", "score": 0.9, **match}
    _display_interactive_text_results(
        raw_text="text",
        processed_chunks=[{"text": "text", **chunk}],
        chunk_results=[{"chunk_idx": 0, "chunk_text": "text", "matches": [match]}],
        aggregated_results=[],
    )
    return " ".join(capsys.readouterr().out.replace("\u2502", " ").split())


def test_relatives_absent_finding(capsys):
    chunk = {
        "status": "negated",
        "assertion_details": {"experiencer": "family_history"},
    }
    shown = _shown(capsys, chunk)
    assert "Seizure (0.90) ABSENT RELATIVE, not the patient" in shown


@pytest.mark.parametrize(
    ("chunk", "match", "note"),
    [
        ({"status": "negated"}, {}, "ABSENT"),
        ({"status": "normal"}, {}, "ABSENT"),
        ({"status": "affirmed"}, {"assertion_status": "uncertain"}, "UNCERTAIN"),
        ({"status": "affirmed"}, {"experiencer": "other"}, "OTHER PERSON, not the"),
        # The match knows better than its chunk
        ({"status": "affirmed"}, {"assertion_status": "negated"}, "ABSENT"),
    ],
)
def test_deviation_is_spelled_out(capsys, chunk, match, note):
    assert f"(0.90) {note}" in _shown(capsys, chunk, **match)


@pytest.mark.parametrize(
    ("chunk", "match"),
    [
        ({"status": "affirmed", "assertion_details": None}, {}),
        ({"status": "negated"}, {"assertion_status": "present"}),
        ({"status": "affirmed"}, {"experiencer": "proband"}),
    ],
)
def test_present_finding_of_the_patient_has_no_note(capsys, chunk, match):
    shown = _shown(capsys, chunk, **match)
    assert "Seizure (0.90)" in shown
    for note in ("ABSENT", "UNCERTAIN", "RELATIVE", "PERSON"):
        assert note not in shown
