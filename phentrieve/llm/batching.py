"""Bounded parallel execution of LLM request batches."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import TypeVar

from phentrieve.llm.pipeline_retry import (
    LLMPipelinePhaseError,
    LLMRequestCancelledError,
)
from phentrieve.llm.pipeline_trace import sum_usage_dicts

_TItem = TypeVar("_TItem")
_TResult = TypeVar("_TResult")


class _SiblingAborted(LLMRequestCancelledError):
    """Internal sentinel raised when a queued batch is skipped after sibling abort."""


def run_indexed_batches(
    items: Sequence[_TItem],
    worker: Callable[[_TItem], _TResult],
    *,
    max_workers: int,
    extract_usage: Callable[[_TResult], tuple[dict[str, int], int]] | None = None,
) -> list[_TResult]:
    """Run work items sequentially or in a bounded thread pool in input order.

    On any unhandled exception, signals sibling workers to abort, cancels
    queued futures, and waits for in-flight workers to finish cleanly before
    re-raising. When ``extract_usage`` is given and an ``LLMPipelinePhaseError``
    is raised, usage and request counts from completed siblings are merged into
    the exception.
    """
    if not items:
        return []
    if len(items) == 1 or max_workers <= 1:
        results: list[_TResult] = []
        for item in items:
            try:
                results.append(worker(item))
            except LLMPipelinePhaseError as exc:
                if extract_usage is not None:
                    usage: dict[str, int] = {}
                    requests = 0
                    for done in results:
                        done_usage, done_reqs = extract_usage(done)
                        usage = sum_usage_dicts(usage, done_usage)
                        requests += done_reqs
                    exc.usage = sum_usage_dicts(usage, exc.usage)
                    exc.request_count = requests + exc.request_count
                raise
        return results

    abort = threading.Event()

    def _run_one(item: _TItem) -> _TResult:
        if abort.is_set():
            raise _SiblingAborted("Batch cancelled after sibling abort")
        try:
            return worker(item)
        except BaseException:
            abort.set()
            raise

    indexed_results: list[tuple[int, _TResult]] = []
    executor = ThreadPoolExecutor(max_workers=max_workers)
    futures: dict[Future[_TResult], int] = {}
    failed_future: Future[_TResult] | None = None
    try:
        futures = {
            executor.submit(_run_one, item): index for index, item in enumerate(items)
        }
        for future in as_completed(futures):
            failed_future = future
            try:
                indexed_results.append((futures[future], future.result()))
            except _SiblingAborted:
                continue
    except BaseException as exc:
        abort.set()
        for pending in futures:
            pending.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        if extract_usage is not None and isinstance(exc, LLMPipelinePhaseError):
            usage = {}
            requests = 0
            for other in futures:
                if other is failed_future or not other.done() or other.cancelled():
                    continue
                try:
                    other_res = other.result()
                except LLMPipelinePhaseError as other_exc:
                    usage = sum_usage_dicts(usage, other_exc.usage)
                    requests += other_exc.request_count
                    continue
                except BaseException:
                    continue
                other_usage, other_reqs = extract_usage(other_res)
                usage = sum_usage_dicts(usage, other_usage)
                requests += other_reqs
            exc.usage = sum_usage_dicts(usage, exc.usage)
            exc.request_count = requests + exc.request_count
        raise
    else:
        executor.shutdown(wait=True)

    indexed_results.sort(key=lambda pair: pair[0])
    return [result for _index, result in indexed_results]
