"""Tests for ``phentrieve query``: Phenopacket export, session end, options."""

from __future__ import annotations

import json
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

pytestmark = pytest.mark.unit


def _result_set(status: str | None, *matches: tuple[str, str]) -> dict[str, Any]:
    return {
        "query_text_processed": "text",
        "header_info": "Results",
        "original_query_assertion_status": status,
        "results": [
            {"rank": i, "hpo_id": hpo_id, "label": label, "similarity": 0.9 - i / 10}
            for i, (hpo_id, label) in enumerate(matches, start=1)
        ],
    }


SEIZURE = ("HP:0001250", "Seizure")
ABSENCE = ("HP:0002121", "Generalized non-motor (absence) seizure")
FEVER = ("HP:0001945", "Fever")


@pytest.fixture
def query(monkeypatch, tmp_path):
    """Run the root ``query`` command with a fake orchestrator."""
    from phentrieve.cli import app
    from phentrieve.config import _load_yaml_config
    from phentrieve.utils import load_user_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHENTRIEVE_DATA_ROOT_DIR", str(tmp_path))
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()
    calls: list[dict[str, Any]] = []

    def run(result_sets: Any, *args: str, stdin: str | None = None):
        def orchestrate(**kwargs: Any) -> Any:
            calls.append(kwargs)
            return True if kwargs.get("interactive_setup") else result_sets

        monkeypatch.setattr(
            "phentrieve.retrieval.query_orchestrator.orchestrate_query", orchestrate
        )
        return CliRunner().invoke(app, ["query", *args], input=stdin)

    run.calls = calls  # type: ignore[attr-defined]
    yield run
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()


def _features(output: str) -> dict[str, bool]:
    packet = json.loads(output[output.index("{") : output.rindex("}") + 1])
    return {
        feature["type"]["id"]: feature.get("excluded", False)
        for feature in packet.get("phenotypicFeatures", [])
    }


class TestPhenopacketExport:
    def test_all_sentences_are_exported_with_their_assertion(self, query):
        result = query(
            [
                _result_set("affirmed", FEVER, ABSENCE),
                _result_set("negated", SEIZURE, ABSENCE),
            ],
            "Fever. No seizures.",
            "--sentence-mode",
            "-F",
            "phenopacket_v2_json",
        )

        assert result.exit_code == 0, result.output
        assert _features(result.stdout) == {FEVER[0]: False, SEIZURE[0]: True}

    def test_negation_is_detected_without_the_flag(self, query):
        query([_result_set("negated", SEIZURE)], "No seizures", "-F", "json")
        assert query.calls[-1]["detect_query_assertion"] is False

        query(
            [_result_set("negated", SEIZURE)],
            "No seizures",
            "-F",
            "phenopacket_v2_json",
        )
        assert query.calls[-1]["detect_query_assertion"] is True

    @pytest.mark.parametrize("status", ["affirmed", "negated"])
    def test_a_relatives_finding_is_left_out_and_named(self, query, status):
        about_brother = _result_set(status, SEIZURE)
        about_brother["query_text_processed"] = "Her brother has seizures."
        about_patient = _result_set("affirmed", FEVER)
        about_patient["query_text_processed"] = "She has a fever."

        result = query(
            [about_brother, about_patient],
            "text",
            "--sentence-mode",
            "-F",
            "phenopacket_v2_json",
        )

        assert result.exit_code == 0, result.output
        assert _features(result.stdout) == {FEVER[0]: False}
        assert f"{SEIZURE[0]} (family_history)" in result.stderr

    def test_query_about_two_people_is_left_out(self, query):
        both = _result_set("affirmed", SEIZURE)
        both["query_text_processed"] = "She has ataxia. Her mother has seizures."
        result = query([both], "text", "-F", "phenopacket_v2_json")
        assert _features(result.stdout) == {}
        assert f"{SEIZURE[0]} (unknown_experiencer)" in result.stderr
        assert "--sentence-mode" in result.stderr

    @pytest.mark.parametrize("output_format", ["json", "json_lines", "text"])
    def test_other_formats_name_the_person(self, query, output_format):
        about_brother = _result_set("negated", SEIZURE)
        about_brother["query_text_processed"] = "Her brother has no seizures."
        args = ("text", "--detect-query-assertion", "-F", output_format)
        result = query([about_brother], *args)
        assert "family_history" in result.stdout.lower()

        result = query([_result_set("negated", SEIZURE)], *args)
        assert "family_history" not in result.stdout.lower()
        assert "Warning" not in result.stderr

    def test_unknown_assertion_is_never_exported_as_present(self, query):
        result = query(
            [_result_set(None, SEIZURE), _result_set("affirmed", FEVER)],
            "text",
            "-F",
            "phenopacket_v2_json",
        )

        assert _features(result.stdout) == {FEVER[0]: False}
        assert "left out 1 result(s)" in result.stderr

    @pytest.mark.parametrize("dropped", [None, []])
    def test_no_warning_when_nothing_was_dropped(self, query, monkeypatch, dropped):
        self._export_bundle(monkeypatch, dropped)
        result = query(
            [_result_set("affirmed", FEVER)], "x", "-F", "phenopacket_v2_json"
        )
        assert result.exit_code == 0, result.output
        assert "Warning" not in result.stderr

    def test_findings_the_exporter_drops_are_listed(self, query, monkeypatch):
        self._export_bundle(
            monkeypatch, [{"hpo_id": "HP:0001945", "reason": "uncertain"}]
        )
        result = query(
            [_result_set("uncertain", FEVER)], "x", "-F", "phenopacket_v2_json"
        )
        assert "HP:0001945 (uncertain)" in result.stderr
        assert "HP:0001945" not in result.stdout

    @staticmethod
    def _export_bundle(monkeypatch, dropped: list[dict[str, str]] | None) -> None:
        bundle: dict[str, Any] = {"phenopacket_json": "{}", "annotation_sidecar": None}
        if dropped is not None:
            bundle["dropped_phenotypes"] = dropped
        monkeypatch.setattr(
            "phentrieve.phenopackets.utils.export_phenopacket_bundle",
            lambda **kwargs: bundle,
        )

    def test_segment_without_matches(self, query):
        result = query(
            [_result_set("affirmed")], "nothing", "-F", "phenopacket_v2_json"
        )
        assert result.exit_code == 0, result.output
        assert _features(result.stdout) == {}

    def test_interactive_toggle_enables_detection(self, query):
        result = query(
            [_result_set("negated", SEIZURE)],
            "--interactive",
            stdin="!t\nno seizures\nq\n",
        )

        assert result.exit_code == 0, result.output
        setups = [c for c in query.calls if c.get("interactive_setup")]
        assert [c["detect_query_assertion"] for c in setups] == [False, True]
        assert query.calls[-1]["detect_query_assertion"] is True
        assert '"excluded": true' in result.stdout


class TestInteractiveSessionEnd:
    def test_end_of_input_ends_the_session(self, query):
        result = query([_result_set(None, FEVER)], "--interactive", stdin="fever\n")

        assert result.exit_code == 0, result.output
        assert result.stdout.count("Exiting.") == 1
        assert "Error" not in result.output

    def test_ctrl_c_ends_the_session(self, query, monkeypatch):
        answers = iter([typer.Abort(), "q"])  # what click raises for Ctrl-C

        def prompt(text: str) -> str:
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr("typer.prompt", prompt)
        result = query([], "--interactive")

        assert result.exit_code == 0, result.output
        assert next(answers) == "q"  # not asked again

    def test_failing_query_keeps_the_session_open(self, query, monkeypatch):
        """Only the end of the session stops the loop, not a failed query."""
        monkeypatch.setattr(
            "phentrieve.cli.query_commands._format_query_results",
            lambda *args, **kwargs: 1 / 0,
        )
        result = query([_result_set(None, FEVER)], "--interactive", stdin="a\nb\nq\n")

        assert result.exit_code == 0, result.output
        assert result.stderr.count("division by zero") == 2


class TestOptions:
    def test_multi_vector_can_be_switched_off(self, query):
        query([_result_set(None, FEVER)], "fever", "--no-multi-vector")
        assert query.calls[-1]["multi_vector"] is False
        query([_result_set(None, FEVER)], "fever", "--multi-vector")
        assert query.calls[-1]["multi_vector"] is True

    def test_unknown_output_format_fails_before_the_query(self, query):
        result = query([], "fever", "-F", "xml")
        assert result.exit_code == 2
        assert query.calls == []

    def test_output_format_ignores_case(self, query):
        result = query([_result_set(None, FEVER)], "fever", "-F", "JSON")
        assert result.exit_code == 0, result.output
        json.loads(result.stdout)

    def test_unknown_assertion_preference_is_rejected(self, query):
        result = query([], "fever", "--query-assertion-preference", "any-negative")
        assert result.exit_code == 2
        assert query.calls == []

    def test_no_results_names_the_file_that_was_not_written(self, query, tmp_path):
        result = query([], "fever", "-O", str(tmp_path / "out.json"))
        assert result.exit_code == 0
        assert "No results found." in result.stderr
        assert "out.json was not written" in result.stderr
