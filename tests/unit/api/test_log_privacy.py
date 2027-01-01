"""Submitted text and model output must not reach the logs at INFO or above."""

import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from api.services import text_processing_execution
from phentrieve.llm import types as llm_types
from phentrieve.llm.finding_guard import apply_ontology_guard
from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.providers.base import LLMProvider
from phentrieve.llm.providers.ollama import OllamaStructuredOutputProvider
from phentrieve.retrieval import text_attribution
from phentrieve.text_processing import chunkers

pytestmark = pytest.mark.unit

CANARY = "Zebrafeber"
SWEDISH_TEXT = f"Patienten har {CANARY} sedan 2019. Ingen hosta\nTredje {CANARY} raden!"


@pytest.fixture(autouse=True)
def capture_info(caplog):
    caplog.set_level(logging.INFO)
    chunkers._has_sentence_rules.cache_clear()
    yield
    chunkers._has_sentence_rules.cache_clear()


def _post_llm(monkeypatch, reply) -> httpx.Response:
    """Run the REST LLM path; ``reply(request_json)`` is the provider's answer."""

    def post(url, json):  # noqa: A002 - httpx signature
        return reply(json)

    monkeypatch.setattr(
        OllamaStructuredOutputProvider,
        "_get_client",
        lambda _self: SimpleNamespace(post=post),
    )
    monkeypatch.setattr(LLMProvider, "_next_retry_delay", lambda *_: 0.0)
    monkeypatch.setattr(
        text_processing_execution,
        "resolve_public_llm_target",
        lambda: SimpleNamespace(
            provider="ollama", model="fake-model", base_url="http://llm.invalid"
        ),
    )
    monkeypatch.setattr(
        text_processing_execution,
        "get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    # The default client raises whatever escapes the app, as uvicorn logs it.
    with TestClient(create_app()) as client:
        return client.post(
            "/api/v1/text/process",
            json={
                "text": SWEDISH_TEXT,
                "language": "sv",
                "extraction_backend": "llm",
                "chunking_strategy": "simple",
            },
        )


def _chat(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"message": {"content": content}},
        request=httpx.Request("POST", "http://llm.invalid"),
    )


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"phenotypes": [{"phrase": CANARY, "category": CANARY}]}),
        f'{{"phenotypes": [{{"phrase": "{CANARY}',
        f"{CANARY} is not JSON",
    ],
    ids=["schema", "truncated_json", "prose"],
)
def test_invalid_llm_answer_is_logged_without_its_content(monkeypatch, caplog, content):
    response = _post_llm(monkeypatch, lambda _request: _chat(content))
    assert response.status_code == 503
    assert CANARY not in caplog.text
    assert CANARY not in response.text
    # Still diagnosable, and reported once instead of as repeated tracebacks.
    assert "Phase 1 structured extraction failed: error=" in caplog.text
    unhandled = [r for r in caplog.records if "LLM extraction failed" in r.message]
    assert len(unhandled) == 1
    assert "LLMPipelinePhaseError at [" in unhandled[0].getMessage()
    assert "Traceback" not in caplog.text


def test_provider_error_that_quotes_the_prompt_is_not_logged(monkeypatch, caplog):
    def reject(request_json):
        raise httpx.ConnectError(f"cannot send {request_json}")

    assert _post_llm(monkeypatch, reject).status_code == 503
    assert "error=ConnectError status=None" in caplog.text
    assert CANARY not in caplog.text


def test_rejected_request_is_logged_with_its_status_only(monkeypatch, caplog):
    rejection = httpx.Response(
        400, json={"error": CANARY}, request=httpx.Request("POST", "http://llm.invalid")
    )
    assert _post_llm(monkeypatch, lambda _request: rejection).status_code == 503
    assert "error=HTTPStatusError status=400" in caplog.text
    assert CANARY not in caplog.text


def test_unhandled_error_is_logged_once_with_its_location_only(caplog):
    app = create_app()

    @app.get("/api/v1/_boom")
    def _boom():
        try:
            raise KeyError(CANARY)
        except KeyError as exc:
            raise RuntimeError(f"cannot process {CANARY}") from exc

    # Raises here if the error would reach uvicorn, which logs its message.
    response = TestClient(app).get("/api/v1/_boom")
    assert response.status_code == 500
    assert response.json()["error"] == "internal_server_error"
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert re.search(
        r"RuntimeError at \[.*test_log_privacy\.py:\d+:_boom\] caused by "
        r"KeyError at \[.*:_boom\]",
        errors[0].getMessage(),
    )
    assert CANARY not in caplog.text


# --------------------------------------------------------------------------- #
# Sentence splitting for languages pysbd does not cover
# --------------------------------------------------------------------------- #
def test_unsupported_sentence_language_warns_once_without_the_text(caplog):
    chunker = chunkers.SentenceChunker(language="sv")
    expected = [
        f"Patienten har {CANARY} sedan 2019.",
        "Ingen hosta.",
        f"Tredje {CANARY} raden!",
    ]
    assert chunker.chunk([SWEDISH_TEXT, SWEDISH_TEXT]) == expected * 2
    chunkers.SentenceChunker(language="pt").chunk([SWEDISH_TEXT])
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert "'sv'" in warnings[0] and "'pt'" in warnings[1]
    assert CANARY not in caplog.text


def test_supported_sentence_language_still_uses_its_rules(caplog):
    text = "Seen by Dr. Smith today. No fever."
    assert chunkers.SentenceChunker(language="en").chunk([text]) == [
        "Seen by Dr. Smith today.",
        "No fever.",
    ]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_failing_sentence_splitter_is_logged_without_the_text(monkeypatch, caplog):
    import pysbd

    def fail(self, text):
        raise ValueError(f"cannot split {text}")

    monkeypatch.setattr(pysbd.Segmenter, "segment", fail)
    text = f"{CANARY} a. {CANARY} b."
    assert chunkers.SentenceChunker(language="en").chunk([text]) == [
        f"{CANARY} a.",
        f"{CANARY} b.",
    ]
    assert f"on a text of {len(text)} chars: ValueError" in caplog.text
    assert CANARY not in caplog.text


# --------------------------------------------------------------------------- #
# LLM pipeline and retrieval
# --------------------------------------------------------------------------- #
def test_unusable_mappings_are_logged_without_phrase_or_answer(caplog):
    pipeline = TwoPhaseLLMPipeline(provider=MagicMock(), tool_executor=MagicMock())
    item = {"phrase": CANARY, "category": "Abnormal", "candidates": []}
    _resolved, unresolved, counts = pipeline._route_phase2_candidates(
        phrase_candidates=[item], language="en"
    )
    assert (unresolved, counts["phase2b_no_candidate_skip_count"]) == ([], 1)
    phenotypes, _fallbacks, trace = pipeline._resolve_mapping_selection(
        item=item, selected_id=f"{CANARY} syndrome"
    )
    assert phenotypes == []
    assert trace["phrase"] == CANARY  # the trace returned to the caller keeps it
    assert "has no candidates" in caplog.text
    assert "ID is not a candidate" in caplog.text
    assert CANARY not in caplog.text


def test_dropped_finding_is_not_named_at_info(caplog):
    term = llm_types.LLMPhenotype(term_id="HP:0012823", label=CANARY)
    _kept, dropped, *_rest = apply_ontology_guard(
        [term], guard_map={"HP:0012823": frozenset({"HP:0012823", "HP:0000001"})}
    )
    assert dropped == 1
    assert CANARY not in caplog.text


def test_attribution_regex_error_is_logged_without_the_phrase(monkeypatch, caplog):
    def fail(phrase):
        raise re.error(f"bad pattern {phrase}")

    monkeypatch.setattr(text_attribution, "_compile_phrase_pattern", fail)
    text_attribution.get_text_attributions(
        source_chunk_text=f"has {CANARY}",
        hpo_term_label=CANARY,
        hpo_term_synonyms=None,
        hpo_term_id="HP:0001250",
    )
    assert "Regex error" in caplog.text
    assert CANARY not in caplog.text


def _response_models() -> list[type]:
    return [
        value
        for value in vars(llm_types).values()
        if isinstance(value, type)
        and issubclass(value, llm_types.LLMResponseModel)
        and value is not llm_types.LLMResponseModel
    ]


@pytest.mark.parametrize("model", _response_models(), ids=lambda model: model.__name__)
def test_validation_errors_of_response_models_hide_the_answer(model):
    list_field = next(
        (name for name in ("phenotypes", "mappings") if name in model.model_fields),
        None,
    )
    bad_item = {"phrase": {"text": CANARY}, "item_id": {"text": CANARY}}
    payload = {list_field: [bad_item]} if list_field else bad_item
    for call, value in (
        (model.model_validate, payload),
        (model.model_validate_json, json.dumps(payload)),
        (model.model_validate_json, json.dumps(payload)[:-3]),
    ):
        with pytest.raises(ValidationError) as caught:
            call(value)
        assert CANARY not in str(caught.value)
        assert CANARY not in repr(caught.value)


def test_every_model_sent_to_a_provider_hides_its_input():
    """The extraction and mapping models are the ones used as ``response_model``."""
    assert {model.__name__ for model in _response_models()} >= {
        "LLMExtractedPhenotypes",
        "LLMExtractedPhenotypesWithModifiers",
        "LLMGroundedExtractedPhenotypes",
        "LLMGroundedExtractedPhenotypesWithModifiers",
        "LLMMappingSelection",
        "LLMBatchMappingSelections",
    }
