"""Phase-1 fallback: what fails is resent smaller, within a request bound.

The replaced fallback sent every pair of neighbouring chunks, so it cost one
request per chunk and lost only the chunks that failed in both of their pairs.
``_pairwise_coverage`` is what it recovered.
"""

from __future__ import annotations

import random
import re
import threading

import pytest

from phentrieve.llm import pipeline as pipeline_module
from phentrieve.llm.config import (
    DEFAULT_GROUNDED_PHASE1_MAX_TRUNCATION_RETRIES,
    DEFAULT_PHASE1_MAX_CONSECUTIVE_FALLBACK_FAILURES,
    DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS,
)
from phentrieve.llm.pipeline import LLMPipelinePhaseError, TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_trace import incomplete_extraction_signal
from phentrieve.llm.types import LLMPipelineConfig

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _one_worker(monkeypatch):
    monkeypatch.delenv("PHENTRIEVE_LLM_MAX_WORKERS", raising=False)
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


def _bad_chunks(bad: set[int]):
    def _fail(_provider, _index, chunk_ids) -> None:
        if bad & set(chunk_ids):
            _invalid_json()

    return _fail


def _at_most(capacity: int, *, slow: bool = False):
    """Requests with more chunks are cut off at the output limit or time out."""

    def _fail(provider, _index, chunk_ids) -> None:
        if len(set(chunk_ids)) <= capacity:
            return
        if slow:
            raise TimeoutError("timed out")
        provider.last_finish_reason = "max_tokens"
        _invalid_json()

    return _fail


def _pairwise_coverage(chunk_count: int, fail) -> set[int]:
    covered: set[int] = set()
    for first in range(1, chunk_count):
        try:
            fail(_Provider(fail), 1, [first, first + 1])
        except (RuntimeError, TimeoutError):
            continue
        covered |= {first, first + 1}
    return covered


@pytest.mark.parametrize("bad_chunk", [1, 161, 162, 322])
def test_one_bad_chunk_loses_only_itself(bad_chunk) -> None:
    provider = _Provider(_bad_chunks({bad_chunk}))

    result = _run(provider, chunk_count=322)

    assert len(provider.requests) <= 25
    assert set(range(1, 323)) - _found(result) == {bad_chunk}
    counts = result.meta.phase_counts
    # Only the chunk itself counts, not the groups that were split further.
    assert counts["phase1_unrecovered_groups"] == 1
    assert counts["phase1_failed_groups"] > 1
    assert incomplete_extraction_signal(counts)["incomplete"] is True


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("chunk_count", [5, 64, 322])
def test_scattered_bad_chunks_lose_only_themselves(
    monkeypatch, chunk_count, workers
) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", workers)
    rng = random.Random(chunk_count)  # noqa: S311 - not for cryptography
    for _ in range(8):
        bad = set(rng.sample(range(1, chunk_count + 1), rng.randint(2, 5)))
        if len(bad) == chunk_count:
            continue
        provider = _Provider(_bad_chunks(bad))

        result = _run(provider, chunk_count=chunk_count)

        assert set(range(1, chunk_count + 1)) - _found(result) == bad
        assert result.meta.phase_counts["phase1_unrecovered_groups"] == len(bad)
        assert len(provider.requests) <= (110 if chunk_count == 322 else 64)


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("chunk_count", [9, 64, 200, 322])
@pytest.mark.parametrize("capacity", [1, 2, 3, 4, 8, 20, 41])
def test_a_document_is_covered_at_any_working_group_size(
    monkeypatch, capacity, chunk_count, workers
) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", workers)
    fail = _at_most(capacity)
    provider = _Provider(fail)

    result = _run(provider, chunk_count=chunk_count)

    everything = set(range(1, chunk_count + 1))
    assert _pairwise_coverage(chunk_count, fail) <= _found(result) == everything
    assert incomplete_extraction_signal(result.meta.phase_counts) == {}
    # Neighbouring groups share a chunk; the rest is the search for the size.
    assert len(provider.requests) <= 45 + chunk_count // max(1, capacity // 2)


def test_neighbours_are_still_seen_together_at_the_smallest_size() -> None:
    provider = _Provider(_at_most(2))

    _run(provider, chunk_count=40)

    answered = [set(ids) for ids in provider.requests if len(ids) == 2]
    assert all({first, first + 1} in answered for first in range(1, 40))


def test_a_long_unreadable_passage_does_not_cost_the_rest() -> None:
    bad = set(range(100, 140))
    provider = _Provider(_bad_chunks(bad))

    result = _run(provider, chunk_count=322)

    assert set(range(1, 323)) - _found(result) == bad


@pytest.mark.parametrize("workers", [1, 8])
def test_a_provider_that_only_fails_is_given_up(monkeypatch, workers) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", workers)
    provider = _Provider(lambda *_args: _invalid_json())

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=322)

    assert raised.value.failure_class == "structured_json_invalid"
    assert (
        len(provider.requests) == 1 + DEFAULT_PHASE1_MAX_CONSECUTIVE_FALLBACK_FAILURES
    )
    assert raised.value.request_count == len(provider.requests)
    assert raised.value.usage["total_tokens"] == 2 * len(provider.requests)
    groups = raised.value.phase1_trace["groups"]
    assert {group.get("skipped") for group in groups} == {None, "consecutive_failures"}


def test_the_bound_includes_the_truncation_retries() -> None:
    provider = _Provider(_at_most(0))

    with pytest.raises(LLMPipelinePhaseError):
        _run(provider, chunk_count=16)

    assert len(provider.requests) <= (
        1
        + DEFAULT_PHASE1_MAX_CONSECUTIVE_FALLBACK_FAILURES
        + DEFAULT_GROUNDED_PHASE1_MAX_TRUNCATION_RETRIES
    )


def test_a_provider_that_breaks_midway_keeps_the_answers_and_flags_the_rest() -> None:
    def _fail(_provider, index, _chunk_ids) -> None:
        if index == 0 or index > 1:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=322)

    assert _found(result) == set(range(1, 163))
    assert (
        len(provider.requests) == 2 + DEFAULT_PHASE1_MAX_CONSECUTIVE_FALLBACK_FAILURES
    )
    skipped = [
        group
        for group in result.meta.trace["phase1"]["groups"]
        if group.get("skipped") == "consecutive_failures"
    ]
    assert skipped
    assert incomplete_extraction_signal(result.meta.phase_counts)["incomplete"] is True


def test_a_rejected_key_is_not_split_further() -> None:
    def _fail(_provider, index, _chunk_ids) -> None:
        if index == 0:
            _invalid_json()
        raise RuntimeError("401 unauthorized")

    provider = _Provider(_fail)

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=322)

    assert raised.value.failure_class == "provider_auth_error"
    assert len(provider.requests) == 3


def test_a_rate_limit_that_mentions_a_quota_is_split_like_any_other() -> None:
    """Gemini words its per-minute limit as an exceeded quota."""

    def _fail(_provider, index, _chunk_ids) -> None:
        if index == 0:
            _invalid_json()
        if index == 1:
            error = RuntimeError("RESOURCE_EXHAUSTED: You exceeded your current quota")
            error.code = 429
            raise error

    result = _run(_Provider(_fail), chunk_count=40)

    assert _found(result) == set(range(1, 41))


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("chunk_count", [9, 64, 322])
@pytest.mark.parametrize("capacity", [2, 4, 40, 321])
def test_a_document_too_slow_as_a_whole_is_sent_in_groups(
    monkeypatch, capacity, chunk_count, workers
) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", workers)
    capacity = min(capacity, chunk_count - 1)
    provider = _Provider(_at_most(capacity, slow=True))

    result = _run(provider, chunk_count=chunk_count)

    assert _found(result) == set(range(1, chunk_count + 1))
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 0
    too_large = [ids for ids in provider.requests if len(ids) > capacity]
    # The document itself and at most one attempt to grow past what works.
    assert len(too_large) <= 2
    assert len(provider.requests) <= 45 + chunk_count // max(1, capacity // 2)


@pytest.mark.parametrize("workers", [1, 8])
def test_a_provider_that_only_times_out_is_given_up(monkeypatch, workers) -> None:
    monkeypatch.setattr(pipeline_module, "DEFAULT_PHASE1_GROUP_MAX_WORKERS", workers)
    provider = _Provider(_at_most(0, slow=True))

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=322)

    assert raised.value.failure_class == "provider_timeout"
    assert [len(ids) for ids in provider.requests] == [322, 2]
    assert raised.value.request_count == 2


def test_a_timed_out_large_group_is_retried_smaller() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 1 in chunk_ids and len(chunk_ids) > 4:
            raise TimeoutError("timed out")

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=30, group_size=10)

    assert _found(result) == set(range(1, 31))
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 0
    assert result.meta.phase_counts["phase1_fallbacks"] == 1


def test_timeouts_that_end_the_fallback_are_the_reported_cause() -> None:
    def _fail(_provider, index, _chunk_ids) -> None:
        if index == 0:
            _invalid_json()
        raise TimeoutError("timed out")

    provider = _Provider(_fail)

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(provider, chunk_count=12, group_size=4)

    assert raised.value.failure_class == "provider_timeout"
    assert len(provider.requests) == 3


def test_one_timed_out_group_keeps_the_others_and_flags_the_result() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 3 in chunk_ids:
            raise TimeoutError("timed out")

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=8, group_size=2)

    # The pair is tried once more; a second timeout in a row ends that.
    assert provider.requests[4:] == [[3, 4], [3]]
    assert _found(result) == {1, 2, 5, 6, 7, 8}
    counts = result.meta.phase_counts
    assert counts["phase1_unrecovered_groups"] == 2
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

    originals = [[first, first + 1] for first in range(1, 20, 2)]
    assert provider.requests[:10] == originals


def test_timeouts_and_malformed_groups_are_handled_side_by_side() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 1 in chunk_ids:
            raise TimeoutError("timed out")
        if len(chunk_ids) == 4:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=8, group_size=4)

    assert _found(result) == {2, 3, 4, 5, 6, 7, 8}
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 1


def test_answered_groups_survive_a_fallback_that_recovers_nothing() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if set(chunk_ids) & {3, 4}:
            _invalid_json()

    provider = _Provider(_fail)

    result = _run(provider, chunk_count=4, group_size=2)

    assert _found(result) == {1, 2}
    assert result.meta.phase_counts["phase1_unrecovered_groups"] == 2


def test_a_refused_group_still_fails_the_document() -> None:
    def _fail(_provider, _index, chunk_ids) -> None:
        if 3 in chunk_ids:
            raise RuntimeError("provider refusal")

    with pytest.raises(LLMPipelinePhaseError) as raised:
        _run(_Provider(_fail), chunk_count=4, group_size=2)

    assert raised.value.failure_class == "structured_refusal"
