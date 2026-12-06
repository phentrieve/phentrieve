"""Unit tests for #560 language routing/auto-detection and #499 Tier 1 perf/cost wins."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from phentrieve.llm import pipeline as pipeline_module
from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_phase2 import (
    compact_mapping_item,
    run_mapping_batch,
    run_modifier_mapping_batch,
    strip_assertion_cue,
)
from phentrieve.llm.prompts.loader import (
    PromptTemplate,
    get_batch_mapping_prompt,
    get_mapping_prompt,
    get_modifier_mapping_prompt,
    get_prompt,
)
from phentrieve.llm.prompts.safety import (
    UNTRUSTED_DOCUMENT_INSTRUCTION,
    UNTRUSTED_PAYLOAD_INSTRUCTION,
)
from phentrieve.llm.providers.anthropic import AnthropicStructuredOutputProvider
from phentrieve.llm.providers.base import LLMProvider
from phentrieve.llm.providers.openai import OpenAIStructuredOutputProvider
from phentrieve.llm.types import (
    AnnotationMode,
    GroundedChunk,
    LLMBatchMappingSelections,
    LLMExtractedPhenotypes,
    LLMMappingSelection,
    LLMMeta,
    LLMPipelineConfig,
)
from phentrieve.text_processing import full_text_service

pytestmark = pytest.mark.unit


class _ThreadSafeRecordingProvider:
    """Thread-safe stub provider supporting concurrent Phase 2B mapping batches."""

    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def __init__(self, handler) -> None:
        self._handler = handler
        self._lock = threading.Lock()
        self._local = threading.local()
        self.calls: list[dict[str, Any]] = []

    @property
    def last_usage(self) -> dict[str, int]:
        return dict(getattr(self._local, "last_usage", {}) or {})

    @property
    def last_request_count(self) -> int:
        return int(getattr(self._local, "last_request_count", 0) or 0)

    def run_structured_prompt(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        max_output_tokens: int | None = None,
    ) -> Any:
        call = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_model": response_model,
            "max_output_tokens": max_output_tokens,
        }
        with self._lock:
            self.calls.append(call)
        parsed, usage, request_count = self._handler(call)
        self._local.last_usage = usage
        self._local.last_request_count = request_count
        return response_model.model_validate(parsed)


class _DictToolExecutor:
    def __init__(self, by_phrase: dict[str, list[dict[str, Any]]]) -> None:
        self._by_phrase = by_phrase
        self.queries: list[dict[str, Any]] = []

    def query_batch_hpo_terms(
        self, *, phrases: list[str], language: str, n_results: int
    ) -> list[dict[str, Any]]:
        self.queries.append(
            {"phrases": list(phrases), "language": language, "n_results": n_results}
        )
        return [
            {"phrase": phrase, "candidates": list(self._by_phrase.get(phrase, []))}
            for phrase in phrases
        ]


def test_pipeline_run_resolves_auto_language_without_validation_error(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        pipeline_module, "resolve_language", lambda lang, text, default_lang="en": "de"
    )
    provider = _ThreadSafeRecordingProvider(
        lambda call: (
            {
                "phenotypes": [
                    {
                        "phrase": "Skoliose",
                        "category": "Abnormal",
                        "chunk_ids": [1],
                        "evidence_text": "Skoliose",
                    }
                ]
            }
            if call["response_model"].__name__.endswith("ExtractedPhenotypes")
            else {"phrase": "Skoliose", "hpo_id": "HP:0002650"},
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            1,
        )
    )
    executor = _DictToolExecutor(
        {"Skoliose": [{"hpo_id": "HP:0002650", "term_name": "Skoliose", "score": 1.0}]}
    )
    pipeline = TwoPhaseLLMPipeline(provider=provider, tool_executor=executor)

    result = pipeline.run(
        text="Der Patient zeigt eine ausgepraegte Skoliose der Wirbelsaeule.",
        grounded_chunks=[{"chunk_id": 1, "text": "Der Patient zeigt eine Skoliose."}],
        config=LLMPipelineConfig(
            model="gemini-2.5-flash", mode="two_phase", language="auto"
        ),
    )

    assert executor.queries[0]["language"] == "de"
    # German exact match must defer to Phase 2B LLM rather than accepting locally.
    assert result.meta.phase_counts["phase2b_local_accept_count"] == 0
    assert result.meta.phase_counts["phase2b_deferred_count"] == 1
    assert [term.term_id for term in result.terms] == ["HP:0002650"]


def test_decide_phase2_routing_defers_german_exact_match_and_accepts_en_us() -> None:
    pipeline = TwoPhaseLLMPipeline(
        provider=_ThreadSafeRecordingProvider(lambda _call: ({}, {}, 0)),
        tool_executor=_DictToolExecutor({}),
    )
    de_item = {
        "phrase": "Skoliose",
        "candidates": [{"hpo_id": "HP:0002650", "term_name": "Skoliose", "score": 1.0}],
    }
    en_item = {
        "phrase": "Scoliosis",
        "candidates": [
            {"hpo_id": "HP:0002650", "term_name": "Scoliosis", "score": 0.98}
        ],
    }

    assert pipeline._decide_phase2_routing(item=de_item, language="de") == "defer"
    assert pipeline._decide_phase2_routing(item=de_item, language="de-DE") == "defer"
    assert pipeline._decide_phase2_routing(item=en_item, language="fr") == "defer"
    assert pipeline._decide_phase2_routing(item=en_item, language="en") == "local"
    assert pipeline._decide_phase2_routing(item=en_item, language="en-US") == "local"


def test_strip_assertion_cue_normalizes_bcp47_region_subtags() -> None:
    assert strip_assertion_cue("no seizures", "en-US") == "seizures"
    assert strip_assertion_cue("no seizures", "EN-gb") == "seizures"
    assert strip_assertion_cue("keine Skoliose", "de-DE") == "Skoliose"


def test_run_llm_backend_resolves_auto_language_into_pipeline_config(mocker) -> None:
    provider = mocker.Mock()
    provider.provider_name = "gemini"
    provider.model_name = "gemini-2.5-flash"
    provider.base_url = None
    pipeline = mocker.Mock()
    pipeline.run.return_value = SimpleNamespace(
        terms=[],
        family_history_findings=[],
        other_person_findings=[],
        meta=LLMMeta(llm_model="gemini-2.5-flash", llm_mode="two_phase"),
    )
    mocker.patch(
        "phentrieve.text_processing.full_text_service.resolve_language",
        return_value="de",
    )
    mocker.patch(
        "phentrieve.text_processing.full_text_service.get_llm_provider",
        return_value=provider,
    )
    mocker.patch(
        "phentrieve.text_processing.full_text_service.TwoPhaseLLMPipeline",
        return_value=pipeline,
    )

    full_text_service.run_llm_backend(
        text="Der Patient zeigt eine ausgepraegte Skoliose.",
        llm_model="gemini-2.5-flash",
        llm_internal_mode="whole_document_legacy",
        language="auto",
    )

    assert pipeline.run.call_args.kwargs["config"].language == "de"


def test_preprocess_grounded_document_skips_count_tokens_for_short_prompts_and_calls_for_large(
    mocker,
) -> None:
    prompt = get_prompt(AnnotationMode.TWO_PHASE, "en")

    short_provider = mocker.Mock(spec=LLMProvider)
    mocker.patch(
        "phentrieve.text_processing.full_text_service.build_grounded_chunks_from_text_pipeline",
        return_value=[
            GroundedChunk(
                chunk_id=1,
                text="Patient has recurrent seizures.",
                start_char=0,
                end_char=31,
                status="grounded",
            )
        ],
    )
    short_result = full_text_service.preprocess_grounded_document(
        text="Patient has recurrent seizures.",
        language="en",
        provider=short_provider,
        extraction_prompt=prompt,
        chunking_pipeline_config=None,
        assertion_config=None,
        retrieval_model_name="test-model",
    )
    short_provider.count_tokens.assert_not_called()
    assert short_result.extraction_groups == []

    large_provider = mocker.Mock(spec=LLMProvider)
    large_provider.count_tokens.return_value = {
        "prompt_tokens": 12000,
        "total_tokens": 12000,
    }
    huge_chunk = "word " * 15000  # 75,000 chars > 30,000 * 2
    mocker.patch(
        "phentrieve.text_processing.full_text_service.build_grounded_chunks_from_text_pipeline",
        return_value=[
            GroundedChunk(
                chunk_id=1,
                text=huge_chunk,
                start_char=0,
                end_char=len(huge_chunk),
                status="grounded",
            )
        ],
    )
    large_result = full_text_service.preprocess_grounded_document(
        text=huge_chunk,
        language="en",
        provider=large_provider,
        extraction_prompt=prompt,
        chunking_pipeline_config=None,
        assertion_config=None,
        retrieval_model_name="test-model",
    )
    large_provider.count_tokens.assert_called_once()
    assert large_result.phase1_token_counts == {
        "prompt_tokens": 12000,
        "total_tokens": 12000,
    }


def _sample_mapping_item(
    phrase: str, hpo_id: str, neighbors: list[str]
) -> dict[str, Any]:
    return {
        "phrase": phrase,
        "category": "abnormal",
        "grounded_context": {
            "primary_chunk_text": f"Note mentions {phrase}.",
            "neighbor_chunk_texts": neighbors,
        },
        "candidates": [
            {"hpo_id": hpo_id, "term_name": f"Term {hpo_id}", "score": 0.72}
        ],
    }


def test_phase2_mapping_bounds_max_output_tokens_and_uses_compact_json() -> None:
    provider = _ThreadSafeRecordingProvider(
        lambda call: (
            {"phrase": "p0", "hpo_id": "HP:0000001"}
            if call["response_model"] is LLMMappingSelection
            else {"mappings": [{"item_id": "item_1", "hpo_id": "HP:0000001"}]},
            {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            1,
        )
    )

    run_mapping_batch(
        provider=provider,
        batch=[_sample_mapping_item("p0", "HP:0000001", [])],
        mapping_prompt=get_mapping_prompt("en"),
    )
    run_mapping_batch(
        provider=provider,
        batch=[_sample_mapping_item(f"p{i}", f"HP:000000{i}", []) for i in range(4)],
        mapping_prompt=get_batch_mapping_prompt("en"),
    )
    run_mapping_batch(
        provider=provider,
        batch=[_sample_mapping_item(f"p{i}", f"HP:{i:07d}", []) for i in range(20)],
        mapping_prompt=get_batch_mapping_prompt("en"),
    )
    run_modifier_mapping_batch(
        provider=provider,
        batch=[
            {
                "phrase": "severe",
                "finding_term": {"id": "HP:0001250", "label": "Seizure"},
                "grounded_context": {"primary_chunk_text": "severe seizures"},
                "candidates": [
                    {"hpo_id": "HP:0012828", "term_name": "Severe", "score": 0.9}
                ],
            }
        ],
        mapping_prompt=get_modifier_mapping_prompt("en"),
    )

    assert [call["max_output_tokens"] for call in provider.calls] == [
        512,
        1024,
        4096,
        512,
    ]
    # Compact JSON has no ": " or ", " around JSON keys.
    assert (
        '{"primary_chunk_text":"Note mentions p0."' in provider.calls[0]["user_prompt"]
    )
    assert "neighbor_chunk_texts" not in provider.calls[0]["user_prompt"]


def test_compact_mapping_item_omits_empty_neighbors_and_keeps_non_empty() -> None:
    empty_compact = compact_mapping_item(
        _sample_mapping_item("falls", "HP:0002527", [])
    )
    non_empty_compact = compact_mapping_item(
        _sample_mapping_item("falls", "HP:0002527", ["Previous chunk."])
    )

    assert "neighbor_chunk_texts" not in empty_compact
    assert non_empty_compact["neighbor_chunk_texts"] == ["Previous chunk."]


def test_phase2b_parallel_mapping_batches_are_deterministic_and_reuse_batch_template(
    monkeypatch,
) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 2)
    active_threads: set[int] = set()
    active_lock = threading.Lock()

    def _handler(call: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int], int]:
        with active_lock:
            active_threads.add(threading.get_ident())
        payload_text = (
            call["user_prompt"]
            .split("UNTRUSTED_MAPPING_PAYLOAD_BEGIN\n", 1)[1]
            .split("\nUNTRUSTED_MAPPING_PAYLOAD_END", 1)[0]
        )
        payload = json.loads(payload_text)
        items = payload["items"]
        # Delay batch 0 so batch 1 finishes first; output order must stay deterministic.
        if items[0]["phrase"] == "phrase a":
            time.sleep(0.05)
        mappings = [
            {"item_id": item["item_id"], "hpo_id": item["candidates"][0]["id"]}
            for item in items
        ]
        return (
            {"mappings": mappings},
            {
                "prompt_tokens": 100 * len(items),
                "completion_tokens": 10,
                "total_tokens": 100 * len(items) + 10,
            },
            1,
        )

    provider = _ThreadSafeRecordingProvider(_handler)
    pipeline = TwoPhaseLLMPipeline(
        provider=provider,
        tool_executor=_DictToolExecutor({}),
        mapping_batch_size=2,
    )
    unresolved = [
        _sample_mapping_item("phrase a", "HP:0000001", []),
        _sample_mapping_item("phrase b", "HP:0000002", []),
        _sample_mapping_item("phrase c", "HP:0000003", []),
    ]

    (
        resolved,
        prompt_tokens,
        completion_tokens,
        token_usage,
        request_count,
        local_fallbacks,
        trace,
    ) = pipeline._resolve_with_mapping_prompt(
        unresolved=unresolved,
        mapping_prompt=get_batch_mapping_prompt("en"),
    )

    assert [term.term_id for term in resolved] == [
        "HP:0000001",
        "HP:0000002",
        "HP:0000003",
    ]
    assert [entry["term_id"] for entry in trace] == [
        "HP:0000001",
        "HP:0000002",
        "HP:0000003",
    ]
    assert request_count == 2
    assert prompt_tokens == 300
    assert completion_tokens == 20
    assert token_usage["total_tokens"] == 320
    assert local_fallbacks == 0
    # Both batches (including the trailing 1-item batch) reuse the batch prompt.
    assert all(
        call["response_model"] is LLMBatchMappingSelections for call in provider.calls
    )
    assert provider.calls[0]["system_prompt"] == provider.calls[1]["system_prompt"]
    assert len(active_threads) == 2


def test_anthropic_prompt_cache_control_and_cached_token_accounting(
    monkeypatch,
) -> None:
    create_calls: list[dict[str, Any]] = []

    class _FakeMessages:
        def create(self, **kwargs: Any) -> Any:
            create_calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"phenotypes":[]}')],
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=50,
                    cache_read_input_tokens=1200,
                    cache_creation_input_tokens=300,
                    output_tokens=20,
                ),
            )

    fake_module = ModuleType("anthropic")
    fake_module.Anthropic = lambda **_kwargs: SimpleNamespace(  # type: ignore[attr-defined]
        messages=_FakeMessages(), close=lambda: None
    )
    monkeypatch.setattr(
        "phentrieve.llm.providers.anthropic._load_anthropic_module",
        lambda: fake_module,
    )

    provider = AnthropicStructuredOutputProvider(
        model_name="claude-sonnet-4-6",
        api_key="test-key",
    )
    provider.run_structured_prompt(
        system_prompt="System prompt",
        user_prompt="User prompt",
        response_model=LLMExtractedPhenotypes,
    )

    assert create_calls[0]["system"] == [
        {
            "type": "text",
            "text": "System prompt",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert provider.last_usage == {
        "prompt_tokens": 1550,
        "completion_tokens": 20,
        "total_tokens": 1570,
        "cached_content_tokens": 1200,
        "cache_creation_input_tokens": 300,
    }


def test_openai_extracts_cached_tokens_from_responses_and_completions_usage() -> None:
    responses_usage = OpenAIStructuredOutputProvider._extract_usage(
        SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=500,
                output_tokens=40,
                total_tokens=540,
                input_tokens_details=SimpleNamespace(cached_tokens=384),
            )
        )
    )
    completions_usage = OpenAIStructuredOutputProvider._extract_usage(
        SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=200,
                output_tokens=30,
                total_tokens=230,
                prompt_tokens_details={"cached_tokens": 128},
            )
        )
    )

    assert responses_usage == {
        "prompt_tokens": 500,
        "completion_tokens": 40,
        "total_tokens": 540,
        "cached_content_tokens": 384,
    }
    assert completions_usage == {
        "prompt_tokens": 200,
        "completion_tokens": 30,
        "total_tokens": 230,
        "cached_content_tokens": 128,
    }


def test_with_safety_instruction_skips_duplicate_when_security_section_present() -> (
    None
):
    two_phase_template = get_prompt(AnnotationMode.TWO_PHASE, "en")
    rendered_two_phase = two_phase_template.render_system_prompt()
    assert "Security and trust boundary:" in rendered_two_phase
    assert UNTRUSTED_DOCUMENT_INSTRUCTION not in rendered_two_phase

    mapping_template = get_batch_mapping_prompt("en")
    rendered_mapping = mapping_template.render_system_prompt(language="en")
    assert "Security and trust boundary:" in rendered_mapping
    assert UNTRUSTED_PAYLOAD_INSTRUCTION not in rendered_mapping

    plain_template = PromptTemplate(
        system_prompt="Plain system prompt.",
        user_prompt_template="{text}",
        mode="direct_text",
    )
    rendered_plain = plain_template.render_system_prompt()
    assert UNTRUSTED_DOCUMENT_INSTRUCTION in rendered_plain


def test_profile_llm_benchmark_script_handles_predictions_dir_and_cases_jsonl(
    tmp_path: Path, capsys
) -> None:
    script_path = (
        Path(__file__).resolve().parents[3] / "scripts" / "profile_llm_benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("profile_llm_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["profile_llm_benchmark"] = module
    spec.loader.exec_module(module)

    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    predictions = [
        {
            "doc_id": "doc_fast",
            "metadata": {
                "processing_time_seconds": 1.5,
                "timing_breakdown": {
                    "total_seconds": 1.5,
                    "phase1_seconds": 0.9,
                    "phase2a_seconds": 0.1,
                    "phase2b_local_seconds": 0.05,
                    "phase2b_llm_seconds": 0.45,
                },
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "cached_content_tokens": 500,
                },
                "observability": {"request_count": 2},
                "estimated_cost": {"total_cost": 0.0025},
            },
        },
        {
            "doc_id": "doc_slow",
            "metadata": {
                "processing_time_seconds": 6.5,
                "timing_breakdown": {
                    "total_seconds": 6.5,
                    "phase1_seconds": 3.0,
                    "phase2a_seconds": 0.5,
                    "phase2b_local_seconds": 0.1,
                    "phase2b_llm_seconds": 2.9,
                },
                "token_usage": {
                    "prompt_tokens": 4000,
                    "completion_tokens": 800,
                    "cached_content_tokens": 2000,
                },
                "observability": {"request_count": 4},
                "estimated_cost": {"total_cost": 0.0125},
            },
        },
    ]
    (run_dir / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")

    assert module.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "# LLM Benchmark Profile (`predictions.json`)" in out
    assert "| Documents | 2 |" in out
    assert "| Cached tokens | 2,500 (50.0%) |" in out
    assert "| Requests / doc | 3.00 (6 total) |" in out
    assert "| Estimated cost (USD) | $0.0150 |" in out
    assert out.index("| doc_slow |") < out.index("| doc_fast |")

    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc_id": "c1",
                        "timing_seconds": 2.0,
                        "token_usage": {
                            "prompt_tokens": 300,
                            "completion_tokens": 50,
                            "api_calls": 2,
                        },
                        "estimated_cost": {"total_cost": 0.001},
                    }
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cases_report = module.build_markdown_report(cases_path)
    assert "| Documents | 1 |" in cases_report
    assert "| c1 |" in cases_report


def test_phase2_mapping_retries_once_at_provider_ceiling_on_truncation() -> None:
    """Thinking models hitting the initial 512/1024 cap recover via a single ceiling retry."""
    from phentrieve.llm.config import DEFAULT_PROVIDER_MAX_TOKENS
    from phentrieve.llm.pipeline_phase2 import strip_assertion_cue

    class _TruncatingOnceProvider:
        def __init__(self) -> None:
            self.budgets: list[int | None] = []
            self.last_usage: dict[str, int] = {}
            self.last_finish_reason: str | None = None
            self.last_request_count: int = 0

        def run_structured_prompt(
            self, *, system_prompt, user_prompt, response_model, max_output_tokens=None
        ):
            self.budgets.append(max_output_tokens)
            if len(self.budgets) == 1:
                self.last_finish_reason = "MAX_TOKENS"
                self.last_usage = {
                    "prompt_tokens": 100,
                    "completion_tokens": 512,
                    "total_tokens": 612,
                }
                self.last_request_count = 1
                raise ValueError("truncated json")
            self.last_finish_reason = "STOP"
            self.last_usage = {
                "prompt_tokens": 100,
                "completion_tokens": 60,
                "total_tokens": 160,
            }
            self.last_request_count = 1
            return response_model.model_validate(
                {"phrase": "p0", "hpo_id": "HP:0000001"}
            )

    provider = _TruncatingOnceProvider()
    response, usage = run_mapping_batch(
        provider=provider,
        batch=[_sample_mapping_item("p0", "HP:0000001", [])],
        mapping_prompt=get_mapping_prompt("en"),
    )
    assert response.hpo_id == "HP:0000001"
    assert provider.budgets == [512, DEFAULT_PROVIDER_MAX_TOKENS]
    assert usage["prompt_tokens"] == 200
    assert usage["completion_tokens"] == 572
    assert provider.last_request_count == 2
    # Unsupported language falls back to English cue stripping instead of no-op.
    assert strip_assertion_cue("no seizures", "lt") == "seizures"
