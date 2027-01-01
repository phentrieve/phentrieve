from __future__ import annotations

import json
from typing import Any

import click
import pytest

from phentrieve.cli.text_interactive import interactive_text_mode


def test_interactive_text_mode_passes_assertion_preference(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    prompt_inputs = iter(["Patient has seizures.", "q"])

    class FakePipeline:
        def __init__(self, *, assertion_config: dict[str, Any], **kwargs: Any) -> None:
            captured["assertion_config"] = assertion_config

        def process(self, raw_text: str) -> list[dict[str, str]]:
            return [{"text": raw_text, "status": "present"}]

    class FakeRetriever:
        pass

    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.resolve_chunking_pipeline_config",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.TextProcessingPipeline",
        FakePipeline,
    )
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.DenseRetriever.from_model_name",
        lambda **kwargs: FakeRetriever(),
    )
    monkeypatch.setattr(
        "phentrieve.embeddings.load_embedding_model",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive.run_full_text_service",
        lambda **kwargs: {
            "meta": {},
            "processed_chunks": [],
            "aggregated_hpo_terms": [],
            "family_history_findings": [],
            "other_person_findings": [],
        },
    )
    monkeypatch.setattr(
        "phentrieve.cli.text_interactive._display_interactive_text_results",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        "rich.prompt.Prompt.ask",
        lambda *args, **kwargs: next(prompt_inputs),
    )
    monkeypatch.setattr(
        "torch.cuda.is_available",
        lambda: False,
    )

    interactive_text_mode(assertion_preference="keyword")

    assert captured["assertion_config"]["preference"] == "keyword"


class TestSession:
    """Drive a session with fakes for the models and the text service."""

    @pytest.fixture
    def session(self, monkeypatch, capsys):
        captured: dict[str, Any] = {"service": [], "pipelines": [], "retriever": {}}
        answers: list[Any] = []

        class FakePipeline:
            def __init__(self, *, language: str, **kwargs: Any) -> None:
                self.language = language
                captured["pipelines"].append(language)

        def ask(*args: Any, **kwargs: Any) -> str:
            answer = answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        def from_model_name(**kwargs: Any) -> object:
            captured["retriever"] = kwargs
            return object()

        def service(**kwargs: Any) -> dict[str, Any]:
            captured["service"].append(kwargs)
            return {
                "meta": {},
                "processed_chunks": [
                    {
                        "chunk_id": 1,
                        "text": "Mother has seizures",
                        "hpo_matches": [
                            {"id": "HP:0001250", "name": "Seizure", "score": 0.9}
                        ],
                    }
                ],
                "aggregated_hpo_terms": [
                    {
                        "id": "HP:0001945",
                        "name": "Fever",
                        "confidence": 0.8,
                        "status": "negated",
                        "rank": 1,
                    }
                ],
                "family_history_findings": [
                    {
                        "id": "HP:0001250",
                        "name": "Seizure",
                        "confidence": 0.9,
                        "status": "affirmed",
                        "experiencer": "family_history",
                    }
                ],
                "other_person_findings": [],
            }

        module = "phentrieve.cli.text_interactive"
        monkeypatch.setattr(f"{module}.TextProcessingPipeline", FakePipeline)
        monkeypatch.setattr(f"{module}.DenseRetriever.from_model_name", from_model_name)
        monkeypatch.setattr(f"{module}.run_full_text_service", service)
        monkeypatch.setattr(
            f"{module}._display_interactive_text_results", lambda **kwargs: None
        )
        monkeypatch.setattr(
            "phentrieve.embeddings.load_embedding_model", lambda **kwargs: object()
        )
        monkeypatch.setattr("rich.prompt.Prompt.ask", ask)
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)

        def run(*inputs: Any, **options: Any) -> dict[str, Any]:
            answers[:] = inputs
            interactive_text_mode(strategy="simple", **options)
            captured["output"] = capsys.readouterr().out
            captured["unread"] = list(answers)
            return captured

        return run

    @pytest.mark.parametrize("end", [EOFError(), KeyboardInterrupt(), click.Abort()])
    def test_end_of_input_ends_the_session(self, session, end):
        assert session(end, "q")["unread"] == ["q"]

    def test_end_of_input_in_multi_line_mode_analyzes_the_text(self, session):
        result = session("!multi", "line one", "line two", EOFError(), EOFError())

        assert [call["text"] for call in result["service"]] == ["line one\nline two"]

    def test_phenopacket_holds_only_the_patients_findings(self, session):
        result = session("Mother has seizures. No fever.", "!p", "q")

        output = result["output"]
        packet = json.loads(output[output.index("{") : output.rindex("}") + 1])
        features = packet["phenotypicFeatures"]
        assert [f["type"]["id"] for f in features] == ["HP:0001945"]
        assert features[0]["excluded"] is True

    def test_phenopacket_names_the_default_model(self, session):
        from phentrieve.config import DEFAULT_MODEL

        assert DEFAULT_MODEL in session("Fever.", "!p", "q")["output"]

    def test_language_is_detected_per_input(self, session):
        german = "Der Patient hat seit drei Jahren starke Kopfschmerzen und Fieber."
        english = "The patient has had severe headaches and fever for three years."

        result = session(german, english, german, "q")

        assert [call["language"] for call in result["service"]] == ["de", "en", "de"]
        assert [call["text_pipeline"].language for call in result["service"]] == [
            "de",
            "en",
            "de",
        ]
        assert sorted(result["pipelines"]) == ["de", "en"]  # one per language

    def test_explicit_language_wins_over_detection(self, session):
        english = "The patient has had severe headaches and fever for three years."
        result = session(english, "q", language="fr")
        assert result["service"][0]["language"] == "fr"

    def test_retriever_reads_the_configured_index_type(self, session):
        from phentrieve.config import DEFAULT_MULTI_VECTOR

        result = session("q")
        assert result["retriever"]["multi_vector"] is DEFAULT_MULTI_VECTOR
