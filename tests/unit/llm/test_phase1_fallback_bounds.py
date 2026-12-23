"""Phase-1 fallback: failed requests are bisected within a fixed request bound."""

from __future__ import annotations

import re
import threading

import pytest

from phentrieve.llm import pipeline as pipeline_module
from phentrieve.llm.config import (
    DEFAULT_GROUNDED_PHASE1_MAX_TRUNCATION_RETRIES,
    DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS,
    DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS,
)
from phentrieve.llm.pipeline import LLMPipelinePhaseError, TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_trace import incomplete_extraction_signal
from phentrieve.llm.types import LLMPipelineConfig

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _one_worker(monkeypatch):
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", 1)


class _Provider:
    """Answers with one finding per chunk; ``fail`` may raise for a request."""

    last_usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    last_request_count = 1

    def __init__(self, fail) -> None:
        self.fail = fail
        self.last_finish_reason = None
        self.requests: list[list[int]] = []
        self._lock = threading.Lock()

    def count_tokens(self, **_kwargs):
        return {"prompt_tokens": 1}

    def run_structured_prompt(self, *, user_prompt, response_model, **_kwargs):
        chunk_ids = [int(value) for value in re.findall(r"finding(\d+)", user_prompt)]
        with self._lock:
            index = len(self.requests)
            self.requests.append(chunk_ids)
        self.last_finish_reason = None
        self.fail(self, index, chunk_ids)
        return response_model.model_validate(
            {
                "phenotypes": [
                    {
                        "phrase": f"finding{chunk_id}",
                        "evidence_text": f"finding{chunk_id}",
                        "chunk_ids": [chunk_id],
                        # Not actionable, so phase 2 stays out of the counts.
                        "category": "Other",
                    }
                    for chunk_id in chunk_ids
                ]
            }
        )


def _chunks(count: int) -> list[dict]:
    return [
        {"chunk_id": index, "text": f"finding{index}"} for index in range(1, count + 1)
    ]


def _run(provider, *, chunk_count: int, group_size: int | None = None):
    chunks = _chunks(chunk_count)
    groups = []
    if group_size:
        groups = [
            {
                "group_id": number + 1,
                "chunk_ids": [chunk["chunk_id"] for chunk in part],
                "text": " ".join(chunk["text"] for chunk in part),
            }
            for number, part in enumerate(
                chunks[start : start + group_size]
                for start in range(0, chunk_count, group_size)
            )
        ]
    return TwoPhaseLLMPipeline(provider).run(
        text=" ".join(chunk["text"] for chunk in chunks),
        grounded_chunks=chunks,
        extraction_groups=groups,
        config=LLMPipelineConfig(model="m"),
    )


def _found(result) -> set[int]:
    return {
        int(item["phrase"].removeprefix("finding"))
        for item in result.meta.trace["phase1"]["extracted"]
    }


def _invalid_json() -> None:
    raise RuntimeError("Invalid JSON: EOF while parsing a string")


def _fail_first(_provider, index, _chunk_ids) -> None:
    if index == 0:
        _invalid_json()


def test_one_malformed_response_costs_two_more_requests() -> None:
    provider = _Provider(_fail_first)

    result = _run(provider, chunk_count=322)

    assert len(provider.requests) == 3
    assert _found(result) == set(range(1, 323))
    counts = result.meta.phase_counts
    assert counts["phase1_unrecovered_groups"] == 0
    assert incomplete_extraction_signal(counts) == {}


def test_halves_share_a_chunk_so_context_is_not_cut() -> None:
    provider = _Provider(_fail_first)

    _run(provider, chunk_count=5)

    assert provider.requests == [[1, 2, 3, 4, 5], [1, 2, 3], [3, 4, 5]]


@pytest.mark.parametrize("bad_chunk", [1, 161, 162, 322])
def test_one_bad_chunk_loses_only_its_smallest_group(bad_chunk) -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if bad_chunk in chunk_ids:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=322)

    assert len(provider.requests) <= 1 + DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS
    missing = set(range(1, 323)) - _found(result)
    assert bad_chunk in missing
    assert len(missing) <= 3
    counts = result.meta.phase_counts
    # Only the smallest groups count, not the groups that were split further.
    assert 1 <= counts["phase1_unrecovered_groups"] <= 2
    assert counts["phase1_failed_groups"] > counts["phase1_unrecovered_groups"]
    assert incomplete_extraction_signal(counts)["incomplete"] is True


def test_requests_stay_bounded_when_every_response_is_malformed() -> None:
    provider = _Provider(lambda *_args: _invalid_json())

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=322)

    assert raised.value.failure_class == "structured_json_invalid"
    assert len(provider.requests) == 1 + DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS
    assert raised.value.request_count == len(provider.requests)


def test_the_bound_includes_the_truncation_retries() -> None:
    def _truncate(provider, _index, _chunk_ids) -> None:
        provider.last_finish_reason = "max_tokens"
        _invalid_json()

    provider = _Provider(_truncate)

    with pytest.raises(LLMPipelinePhaseError):
        _run(provider, chunk_count=16)

    assert len(provider.requests) <= (
        1
        + DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS
        + DEFAULT_GROUNDED_PHASE1_MAX_TRUNCATION_RETRIES
    )


def test_unsent_groups_make_the_result_incomplete(monkeypatch) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS", 3)

    def _fail(_provider, _index, chunk_ids) -> None:
        if 8 in chunk_ids:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=8)

    assert len(provider.requests) == 4
    skipped = [
        group
        for group in result.meta.trace["phase1"]["groups"]
        if group.get("skipped") == "request_budget"
    ]
    assert [group["chunk_ids"] for group in skipped] == [[7, 8]]
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 1


def test_a_timed_out_document_is_not_split() -> None:
    def _time_out(*_args) -> None:
        raise TimeoutError("timed out")

    provider = _Provider(_time_out)

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=20)

    assert raised.value.failure_class == "provider_timeout"
    assert len(provider.requests) == 1


def test_one_timed_out_group_keeps_the_others_and_flags_the_result() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 3 in chunk_ids:
            raise TimeoutError("timed out")

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=8, group_size=2)

    assert len(provider.requests) == 4
    assert _found(result) == {1, 2, 5, 6, 7, 8}
    counts = result.meta.phase_counts
    assert counts["phase1_unrecovered_groups"] == 1
    assert incomplete_extraction_signal(counts)["incomplete"] is True


def test_consecutive_timeouts_stop_the_remaining_groups() -> None:
    def _fail(_provider, index, _chunk_ids) -> None:
        if index > 0:
            raise TimeoutError("timed out")

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=20, group_size=2)

    assert len(provider.requests) == 1 + DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS
    assert _found(result) == {1, 2}
    groups = result.meta.trace["phase1"]["groups"]
    assert [group.get("skipped") for group in groups].count("provider_timeouts") == 7
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 9


def test_isolated_timeouts_do_not_stop_the_remaining_groups() -> None:
    def _fail(_provider, index, _chunk_ids) -> None:
        if index % 2:
            raise TimeoutError("timed out")

    provider = _Provider(_fail)

    _run(provider, chunk_count=20, group_size=2)

    assert len(provider.requests) == 10


def test_timeouts_and_malformed_groups_are_handled_side_by_side() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 1 in chunk_ids:
            raise TimeoutError("timed out")
        if len(chunk_ids) == 4:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=8, group_size=4)

    # The first group timed out, only the second one is bisected.
    assert provider.requests == [[1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7], [7, 8]]
    assert _found(result) == {5, 6, 7, 8}
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 1


def test_answered_groups_survive_a_fallback_that_recovers_nothing() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if set(chunk_ids) & {3, 4}:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=4, group_size=2)

    assert _found(result) == {1, 2}
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 1


def test_a_refused_group_still_fails_the_document() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 3 in chunk_ids:
            raise RuntimeError("provider refusal")

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(_Provider(_fail), chunk_count=4, group_size=2)

    assert raised.value.failure_class == "structured_refusal"
