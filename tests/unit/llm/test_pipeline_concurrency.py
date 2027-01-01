"""Unit tests for LLM pipeline concurrency configuration and modifier batching."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

import pytest

from phentrieve.llm import batching
from phentrieve.llm import pipeline as pipeline_module
from phentrieve.llm.config import (
    DEFAULT_PHASE1_GROUP_MAX_WORKERS,
    LLM_MAX_WORKERS_ENV_VAR,
    resolve_llm_max_workers,
)
from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_retry import (
    LLMPipelinePhaseError,
    LLMRequestCancelledError,
)
from phentrieve.llm.types import LLMPhenotype, LLMPhenotypeEvidence
from phentrieve.ontology_profiles import (
    HPO_CLINICAL_MODIFIER_ROOT,
    HPO_DEFAULT_PROFILE,
    HPO_PHENOTYPIC_ABNORMALITY_ROOT,
    HPO_SEVERITY_ROOT,
)

pytestmark = pytest.mark.unit


_GUARD_MAP: dict[str, frozenset[str]] = {
    "HP:0000365": frozenset({"HP:0000001", HPO_PHENOTYPIC_ABNORMALITY_ROOT}),
    "HP:0003676": frozenset({"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT}),
    "HP:0012833": frozenset({"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT}),
    "HP:0012828": frozenset(
        {"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT, HPO_SEVERITY_ROOT}
    ),
    "HP:0003621": frozenset({"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT}),
    "HP:0012825": frozenset(
        {"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT, HPO_SEVERITY_ROOT}
    ),
    "HP:0012832": frozenset({"HP:0000001", HPO_CLINICAL_MODIFIER_ROOT}),
}


class _ThreadSafeModifierProvider:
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
        self._local.last_request_count = 1
        parsed, usage, request_count = self._handler(call)
        self._local.last_usage = usage
        self._local.last_request_count = request_count
        return response_model.model_validate(parsed)


class _ModifierToolExecutor:
    def __init__(self, by_phrase: dict[str, list[dict[str, Any]]]) -> None:
        self._by_phrase = by_phrase

    def query_batch_hpo_terms(
        self,
        *,
        phrases: list[str],
        language: str,
        n_results: int,
        allowed_term_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {"phrase": phrase, "candidates": list(self._by_phrase.get(phrase, []))}
            for phrase in phrases
        ]


def _extract_payload_items(user_prompt: str) -> list[dict[str, Any]]:
    payload_text = user_prompt.split("UNTRUSTED_MAPPING_PAYLOAD_BEGIN\n", 1)[1].split(
        "\nUNTRUSTED_MAPPING_PAYLOAD_END", 1
    )[0]
    payload = json.loads(payload_text)
    return list(payload["items"]) if "items" in payload else [payload]


def _make_modifier_fixture() -> tuple[
    list[LLMPhenotype],
    dict[int, list[str]],
    str,
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    text = "worsening left-sided severe juvenile mild bilateral hearing loss."
    finding = LLMPhenotype(
        term_id="HP:0000365",
        label="Hearing impairment",
        evidence=text,
        evidence_records=[
            LLMPhenotypeEvidence(
                phrase="hearing impairment",
                evidence_text=text,
                chunk_ids=[1],
                start_char=0,
                end_char=len(text),
                offset_basis="exact_quote",
            )
        ],
    )
    raw_modifiers = {
        id(finding): ["worsening", "left-sided", "intense", "childhood-onset"],
    }
    # Scores sit below local match threshold so all four phrases go to Phase 2B-llm.
    candidates = {
        "worsening": [
            {"hpo_id": "HP:0003676", "term_name": "Progressive", "score": 0.72}
        ],
        "left-sided": [
            {"hpo_id": "HP:0012833", "term_name": "Unilateral", "score": 0.74}
        ],
        "intense": [{"hpo_id": "HP:0012828", "term_name": "Severe", "score": 0.71}],
        "childhood-onset": [
            {"hpo_id": "HP:0003621", "term_name": "Juvenile onset", "score": 0.73}
        ],
    }
    chunks = [{"chunk_id": 1, "text": text, "start_char": 0, "end_char": len(text)}]
    return [finding], raw_modifiers, text, chunks, candidates


def test_resolve_llm_max_workers_clamping_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(LLM_MAX_WORKERS_ENV_VAR, raising=False)
    assert resolve_llm_max_workers() == DEFAULT_PHASE1_GROUP_MAX_WORKERS
    assert resolve_llm_max_workers(default=1) == 1

    monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "   ")
    assert resolve_llm_max_workers() == DEFAULT_PHASE1_GROUP_MAX_WORKERS

    monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "0")
    assert resolve_llm_max_workers() == 1

    monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "-5")
    assert resolve_llm_max_workers() == 1

    monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "99")
    assert resolve_llm_max_workers() == 8

    monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "4")
    assert resolve_llm_max_workers(default=1) == 4

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        monkeypatch.setenv(LLM_MAX_WORKERS_ENV_VAR, "not-an-int")
        assert resolve_llm_max_workers() == DEFAULT_PHASE1_GROUP_MAX_WORKERS
    assert "PHENTRIEVE_LLM_MAX_WORKERS" in caplog.text


def test_modifier_mapping_batches_run_concurrently_and_match_sequential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LLM_MAX_WORKERS_ENV_VAR, raising=False)

    # Sequential baseline (max_workers = 1).
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 1)
    seq_findings, seq_mods, text, chunks, candidates = _make_modifier_fixture()

    def _seq_handler(
        call: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, int], int]:
        items = _extract_payload_items(call["user_prompt"])
        mappings = [
            {"item_id": item["item_id"], "hpo_id": item["candidates"][0]["id"]}
            for item in items
        ]
        prompt_tokens = 100 * len(items)
        completion_tokens = 15 * len(items)
        return (
            {"mappings": mappings},
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            1,
        )

    seq_pipeline = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_seq_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=2,
    )
    seq_outcome = seq_pipeline._resolve_modifiers(
        findings=seq_findings,
        raw_modifiers_by_phenotype=seq_mods,
        text=text,
        grounded_chunks=chunks,
        language="en",
        profile=HPO_DEFAULT_PROFILE,
        guard_map=_GUARD_MAP,
    )

    # Parallel run (max_workers = 2) with barrier proving overlap and reversed completion.
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 2)
    par_findings, par_mods, _, _, _ = _make_modifier_fixture()
    both_started = threading.Barrier(2, timeout=2.0)
    batch1_finished = threading.Event()
    active_threads: set[int] = set()
    thread_lock = threading.Lock()

    def _par_handler(
        call: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, int], int]:
        with thread_lock:
            active_threads.add(threading.get_ident())
        items = _extract_payload_items(call["user_prompt"])
        both_started.wait()
        # Force batch 0 to finish AFTER batch 1 to verify deterministic reassembly.
        if items[0]["phrase"] == "worsening":
            batch1_finished.wait(timeout=2.0)
        mappings = [
            {"item_id": item["item_id"], "hpo_id": item["candidates"][0]["id"]}
            for item in items
        ]
        if items[0]["phrase"] != "worsening":
            batch1_finished.set()
        prompt_tokens = 100 * len(items)
        completion_tokens = 15 * len(items)
        return (
            {"mappings": mappings},
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            1,
        )

    par_pipeline = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_par_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=2,
    )
    par_outcome = par_pipeline._resolve_modifiers(
        findings=par_findings,
        raw_modifiers_by_phenotype=par_mods,
        text=text,
        grounded_chunks=chunks,
        language="en",
        profile=HPO_DEFAULT_PROFILE,
        guard_map=_GUARD_MAP,
    )

    assert len(active_threads) == 2
    assert (
        [m.term_id for m in par_findings[0].modifiers]
        == [m.term_id for m in seq_findings[0].modifiers]
        == ["HP:0003676", "HP:0012833", "HP:0012828", "HP:0003621"]
    )
    assert par_outcome.trace["llm"] == seq_outcome.trace["llm"]
    assert (
        par_outcome.token_usage
        == seq_outcome.token_usage
        == {
            "prompt_tokens": 400,
            "completion_tokens": 60,
            "total_tokens": 460,
        }
    )
    assert (
        par_outcome.token_usage["prompt_tokens"]
        == seq_outcome.token_usage["prompt_tokens"]
        == 400
    )
    assert (
        par_outcome.token_usage["completion_tokens"]
        == seq_outcome.token_usage["completion_tokens"]
        == 60
    )
    assert par_outcome.request_count == seq_outcome.request_count == 2
    assert par_outcome.phase2b_llm_requests == seq_outcome.phase2b_llm_requests == 2
    assert par_outcome.llm_mapped == seq_outcome.llm_mapped == 4


def test_modifier_mapping_single_batch_and_single_worker_avoid_thread_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LLM_MAX_WORKERS_ENV_VAR, raising=False)

    def _forbid_pool(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ThreadPoolExecutor should not be created")

    monkeypatch.setattr(batching, "ThreadPoolExecutor", _forbid_pool)

    def _ok_handler(call: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int], int]:
        items = _extract_payload_items(call["user_prompt"])
        mappings = [
            {"item_id": item["item_id"], "hpo_id": item["candidates"][0]["id"]}
            for item in items
        ]
        return (
            {"mappings": mappings},
            {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            1,
        )

    # Case 1: single batch even with max_workers=2.
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 2)
    findings1, mods1, text, chunks, candidates = _make_modifier_fixture()
    pipeline1 = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_ok_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=16,
    )
    outcome1 = pipeline1._resolve_modifiers(
        findings=findings1,
        raw_modifiers_by_phenotype=mods1,
        text=text,
        grounded_chunks=chunks,
        language="en",
        profile=HPO_DEFAULT_PROFILE,
        guard_map=_GUARD_MAP,
    )
    assert outcome1.llm_mapped == 4

    # Case 2: multiple batches with max_workers=1.
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 1)
    findings2, mods2, _, _, _ = _make_modifier_fixture()
    pipeline2 = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_ok_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=2,
    )
    outcome2 = pipeline2._resolve_modifiers(
        findings=findings2,
        raw_modifiers_by_phenotype=mods2,
        text=text,
        grounded_chunks=chunks,
        language="en",
        profile=HPO_DEFAULT_PROFILE,
        guard_map=_GUARD_MAP,
    )
    assert outcome2.llm_mapped == 4


def test_modifier_mapping_parallel_batch_exception_degrades_gracefully_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LLM_MAX_WORKERS_ENV_VAR, raising=False)
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 2)
    findings, mods, text, chunks, candidates = _make_modifier_fixture()

    def _handler(call: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int], int]:
        items = _extract_payload_items(call["user_prompt"])
        if items[0]["phrase"] == "worsening":
            raise RuntimeError("transient 503")
        mappings = [
            {"item_id": item["item_id"], "hpo_id": item["candidates"][0]["id"]}
            for item in items
        ]
        return (
            {"mappings": mappings},
            {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
            1,
        )

    pipeline = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=2,
    )
    outcome = pipeline._resolve_modifiers(
        findings=findings,
        raw_modifiers_by_phenotype=mods,
        text=text,
        grounded_chunks=chunks,
        language="en",
        profile=HPO_DEFAULT_PROFILE,
        guard_map=_GUARD_MAP,
    )

    assert [m.term_id for m in findings[0].modifiers] == ["HP:0012828", "HP:0003621"]
    assert outcome.request_count == 2
    assert outcome.phase2b_llm_requests == 2
    assert outcome.llm_mapped == 2
    assert outcome.trace["llm"][0]["error"] == "RuntimeError"
    assert outcome.trace["llm"][1]["error"] == "RuntimeError"
    assert outcome.trace["llm"][2]["term_id"] == "HP:0012828"
    assert outcome.trace["llm"][3]["term_id"] == "HP:0003621"


def test_modifier_mapping_parallel_cancellation_cleans_up_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LLM_MAX_WORKERS_ENV_VAR, raising=False)
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 2)
    findings, mods, text, chunks, candidates = _make_modifier_fixture()

    started_phrases: list[str] = []
    started_lock = threading.Lock()
    batch0_started = threading.Event()
    batch1_cancelled = threading.Event()
    batch0_finished = threading.Event()
    waits: list[bool] = []

    def _cancelling_handler(
        call: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, int], int]:
        items = _extract_payload_items(call["user_prompt"])
        phrase = items[0]["phrase"]
        with started_lock:
            started_phrases.append(phrase)
        if phrase == "worsening":
            batch0_started.set()
            # Wait until sibling cancels, then finish briefly later so
            # shutdown(wait=True, cancel_futures=True) must join this thread.
            waits.append(batch1_cancelled.wait(timeout=10.0))
            time.sleep(0.05)
            batch0_finished.set()
            return (
                {"mappings": [{"item_id": "item_1", "hpo_id": "HP:0003676"}]},
                {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                1,
            )
        if phrase == "left-sided":
            waits.append(batch0_started.wait(timeout=10.0))
            batch1_cancelled.set()
            raise LLMRequestCancelledError("cancelled by caller")
        raise AssertionError(f"Queued batch {phrase!r} should have been cancelled")

    pipeline = TwoPhaseLLMPipeline(
        provider=_ThreadSafeModifierProvider(_cancelling_handler),
        tool_executor=_ModifierToolExecutor(candidates),
        modifier_mapping_batch_size=1,
    )

    with pytest.raises(LLMRequestCancelledError, match="cancelled by caller"):
        pipeline._resolve_modifiers(
            findings=findings,
            raw_modifiers_by_phenotype=mods,
            text=text,
            grounded_chunks=chunks,
            language="en",
            profile=HPO_DEFAULT_PROFILE,
            guard_map=_GUARD_MAP,
        )

    # shutdown(wait=True, cancel_futures=True) joins in-flight work cleanly
    # and cancels queued batches without hanging or leaking threads.
    assert batch0_finished.is_set()
    assert waits == [True, True]  # both batches ran at the same time, no timeout
    assert set(started_phrases) == {"worsening", "left-sided"}


def test_a_failed_batch_reports_the_cost_of_every_batch_under_way() -> None:
    all_started = threading.Barrier(3, timeout=10)

    def _worker(cost: int) -> int:
        all_started.wait()
        if cost == 1:
            return cost
        raise LLMPipelinePhaseError(
            "phase2b", "failed", usage={"total_tokens": cost}, request_count=cost
        )

    with pytest.raises(LLMPipelinePhaseError) as raised:
        batching.run_indexed_batches(
            [1, 10, 100],
            _worker,
            max_workers=3,
            extract_usage=lambda cost: ({"total_tokens": cost}, cost),
        )

    assert raised.value.request_count == 111
    assert raised.value.usage == {"total_tokens": 111}
