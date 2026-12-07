"""CLI tests for research-use notices and text privacy."""

import json

from typer.testing import CliRunner

from phentrieve.cli import app


def test_query_command_shows_research_notice_without_echoing_raw_text(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(
        "phentrieve.retrieval.query_orchestrator.orchestrate_query",
        lambda **_kwargs: [],
    )

    result = runner.invoke(
        app,
        ["query", "Research note mentions recurrent seizures."],
    )

    assert result.exit_code == 0
    assert "Research use only" in result.stderr
    assert "Research note mentions recurrent seizures" not in result.stdout


def test_text_process_command_shows_research_notice(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(
        "phentrieve.cli.text_commands.run_full_text_service",
        lambda **_kwargs: {
            "meta": {"extraction_backend": "llm"},
            "processed_chunks": [],
            "aggregated_hpo_terms": [],
        },
    )

    result = runner.invoke(
        app,
        [
            "text",
            "process",
            "Research note mentions recurrent seizures.",
            "--extraction-backend",
            "llm",
            "--llm-model",
            "gpt-5.4-mini",
        ],
    )

    assert result.exit_code == 0
    assert "Research use only" in result.stderr


def test_text_interactive_command_shows_research_notice(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.interactive_text_mode",
        lambda **_kwargs: None,
    )

    result = runner.invoke(app, ["text", "interactive"])

    assert result.exit_code == 0
    assert "Research use only" in result.stderr


def test_text_group_interactive_option_shows_research_notice(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.interactive_text_mode",
        lambda **_kwargs: None,
    )

    result = runner.invoke(app, ["text", "--interactive"])

    assert result.exit_code == 0
    assert "Research use only" in result.stderr


def test_query_json_stdout_is_pure_json(monkeypatch):
    runner = CliRunner()

    def fake_orchestrate_query(**kwargs):
        output_func = kwargs["output_func"]
        output_func("Model: FremyCompany/BioLORD-2023-M")
        output_func("Collection: phentrieve_biolord_multi")
        output_func("Index entries: 100")
        output_func("Similarity threshold: 0.3")
        return [
            {
                "query_text_processed": "recurrent seizures",
                "header_info": "Found 1 matching HPO terms:",
                "results": [
                    {
                        "rank": 1,
                        "hpo_id": "HP:0001250",
                        "label": "Seizure",
                        "similarity": 0.92,
                    }
                ],
            }
        ]

    monkeypatch.setattr(
        "phentrieve.retrieval.query_orchestrator.orchestrate_query",
        fake_orchestrate_query,
    )

    result = runner.invoke(
        app,
        ["query", "recurrent seizures", "-F", "json"],
    )

    assert result.exit_code == 0, result.stderr
    parsed = json.loads(result.stdout)
    assert parsed["hpo_terms"][0]["hpo_id"] == "HP:0001250"
    assert "Model: FremyCompany/BioLORD-2023-M" in result.stderr
    assert "Collection: phentrieve_biolord_multi" in result.stderr
    assert "completed successfully" in result.stderr
    assert "completed successfully" not in result.stdout
