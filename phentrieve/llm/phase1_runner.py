"""Phase 1: structured phenotype extraction with bounded fallbacks.

A document is sent as one request, or as large groups when it is too long. What
fails is sent again in smaller groups (``FallbackPlanner``) until only the text
that fails on its own is lost, or the provider fails too often in a row.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

from phentrieve.llm.batching import run_indexed_batches
from phentrieve.llm.config import (
    DEFAULT_GROUNDED_PHASE1_BASE_OUTPUT_TOKENS,
    DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS,
    DEFAULT_GROUNDED_PHASE1_MIN_OUTPUT_TOKENS,
    DEFAULT_GROUNDED_PHASE1_OUTPUT_TOKENS_PER_CHUNK,
    DEFAULT_GROUNDED_PHASE1_TRUNCATION_RETRY_OUTPUT_TOKENS,
    DEFAULT_PHASE1_FALLBACK_ENABLED,
    DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS,
    DEFAULT_PHASE1_MAX_OUTPUT_TOKENS,
)
from phentrieve.llm.phase1_dedup import deduplicate_phase1_extractions
from phentrieve.llm.phase1_fallback import FallbackPlanner
from phentrieve.llm.pipeline_phase1 import (
    normalize_category,
    normalize_modifiers,
    render_chunk_index,
    render_group_chunk_index_text,
    render_phase1_user_prompt,
)
from phentrieve.llm.pipeline_retry import (
    LLMPipelinePhaseError,
    LLMRequestCancelledError,
    classify_phase1_failure,
    group_source_chunk_ids,
)
from phentrieve.llm.pipeline_trace import (
    attach_phase1_failure_context,
    build_phase1_attempt_trace,
    phase1_extracted_trace_items,
    phase1_failure_class_from_groups,
    sum_usage_dicts,
)
from phentrieve.llm.preprocessing import build_extraction_groups
from phentrieve.llm.prompts.loader import PromptTemplate
from phentrieve.llm.providers.base import is_output_truncation_finish_reason
from phentrieve.llm.types import (
    GroundedChunk,
    LLMExtractedPhenotypes,
    LLMExtractedPhenotypesWithModifiers,
    LLMGroundedExtractedPhenotypes,
    LLMGroundedExtractedPhenotypesWithModifiers,
    Phase1FailureClass,
    Phase1Mode,
)

logger = logging.getLogger(__name__)


def _grounded_phase1_output_token_budget(chunk_count: int) -> int:
    """Output-token budget for one grounded phase-1 request with ``chunk_count`` chunks."""
    proportional = (
        DEFAULT_GROUNDED_PHASE1_BASE_OUTPUT_TOKENS
        + DEFAULT_GROUNDED_PHASE1_OUTPUT_TOKENS_PER_CHUNK * max(int(chunk_count), 0)
    )
    return min(
        DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS,
        max(DEFAULT_GROUNDED_PHASE1_MIN_OUTPUT_TOKENS, proportional),
    )


class _TimeoutBreaker:
    """Opens for good after consecutive phase-1 group timeouts of one document.

    Every timed-out group already used up all transport retries, so a provider
    that stopped answering would otherwise cost minutes per remaining group.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consecutive_timeouts = 0
        self.is_open = False

    def record(self, *, timed_out: bool) -> None:
        with self._lock:
            self._consecutive_timeouts = (
                self._consecutive_timeouts + 1 if timed_out else 0
            )
            if self._consecutive_timeouts >= DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS:
                self.is_open = True


@dataclass(frozen=True)
class Phase1Outcome:
    """Extractions and accounting of all phase-1 attempts of one document."""

    extracted: list[dict[str, Any]]
    usage: dict[str, int]
    request_count: int
    elapsed_seconds: float
    groups_trace: list[dict[str, Any]]
    attempts_trace: list[dict[str, Any]]
    initial_mode: Phase1Mode
    final_mode: Phase1Mode
    fallback_count: int
    failure_class: Phase1FailureClass

    def group_counts(self) -> dict[str, int]:
        groups = [
            group
            for attempt in self.attempts_trace
            for group in attempt.get("groups", [])
        ]
        if not groups:
            return {}
        completed = sum(1 for group in groups if group.get("status") == "completed")
        failed = sum(1 for group in groups if group.get("status") == "failed")
        return {
            "phase1_completed_groups": completed,
            "phase1_failed_groups": failed,
            "phase1_partial_failures": int(failed > 0 and completed > 0),
            "phase1_truncation_retries": sum(
                1 for group in groups if group.get("truncation_retry")
            ),
            # Groups whose failure no later fallback recovered: their findings
            # are missing from this (still successful) result (#395).
            "phase1_unrecovered_groups": sum(
                1
                for group in self.groups_trace
                if group.get("status") == "failed" and "split_into" not in group
            ),
        }


def _http_status(exc: Exception) -> int | None:
    """HTTP status of a provider error, whatever attribute its SDK uses."""
    for status in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(status, int):
            return status
    return None


@dataclass
class Phase1Runner:
    provider: Any
    min_group_chunks: int
    large_group_max_prompt_tokens: int
    max_fallback_failures: int
    max_truncation_retries: int
    max_workers: int

    def run(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_groups: list[dict[str, Any]],
        extraction_prompt: PromptTemplate,
        capture_debug: bool = False,
        extract_modifiers: bool = False,
    ) -> Phase1Outcome:
        """Extract from the document; raise when no part of it succeeded."""
        phase1_initial_mode: Phase1Mode = (
            "grouped_large" if extraction_groups else "ungrouped"
        )
        phase1_fallback_count = 0
        phase1_failure_class: Phase1FailureClass = None
        phase1_attempts_trace: list[dict[str, Any]] = []
        phase1_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        phase1_request_count = 0
        phase1_elapsed = 0.0
        phase1_carried_groups_trace: list[dict[str, Any]] = []
        phase1_carried_extracted: list[dict[str, Any]] = []
        extracted: list[dict[str, Any]] = []
        current_phase1_mode = phase1_initial_mode
        current_extraction_groups = list(extraction_groups)
        timeout_breaker = _TimeoutBreaker()

        while True:
            try:
                (
                    extracted,
                    attempt_phase1_usage,
                    attempt_phase1_request_count,
                    attempt_phase1_elapsed,
                    attempt_phase1_groups_trace,
                ) = self._run_mode(
                    mode=current_phase1_mode,
                    text=text,
                    grounded_chunks=grounded_chunks,
                    extraction_groups=current_extraction_groups,
                    extraction_prompt=extraction_prompt,
                    capture_phase1_debug=capture_debug,
                    extract_modifiers=extract_modifiers,
                    timeout_breaker=timeout_breaker,
                )
                (
                    retry_groups,
                    retry_failure_class,
                    retained_groups_trace,
                    terminal_failure_class,
                ) = self._retry_groups(
                    mode=current_phase1_mode,
                    groups_trace=attempt_phase1_groups_trace,
                    timeout_breaker=timeout_breaker,
                )
                if terminal_failure_class is not None:
                    terminal_exc = LLMPipelinePhaseError(
                        "phase1",
                        "Structured extraction failed for one or more extraction groups",
                        usage=attempt_phase1_usage,
                        request_count=attempt_phase1_request_count,
                        elapsed_seconds=attempt_phase1_elapsed,
                        groups_trace=attempt_phase1_groups_trace,
                    )
                    terminal_exc.failure_class = terminal_failure_class
                    raise terminal_exc
                phase1_usage = sum_usage_dicts(phase1_usage, attempt_phase1_usage)
                phase1_request_count += attempt_phase1_request_count
                phase1_elapsed = round(phase1_elapsed + attempt_phase1_elapsed, 6)
                phase1_final_mode = current_phase1_mode
                if retry_groups:
                    if phase1_failure_class is None:
                        phase1_failure_class = retry_failure_class
                    phase1_carried_extracted.extend(extracted)
                    phase1_carried_groups_trace.extend(retained_groups_trace)
                    phase1_attempts_trace.append(
                        build_phase1_attempt_trace(
                            mode=current_phase1_mode,
                            status="partial",
                            groups_trace=attempt_phase1_groups_trace,
                            request_count=attempt_phase1_request_count,
                            elapsed_seconds=attempt_phase1_elapsed,
                            failure_class=retry_failure_class,
                        )
                    )
                    phase1_fallback_count += 1
                    current_phase1_mode = "grouped_small"
                    current_extraction_groups = retry_groups
                    continue
                extracted = deduplicate_phase1_extractions(
                    phase1_carried_extracted + extracted
                )
                phase1_groups_trace = (
                    list(phase1_carried_groups_trace) + attempt_phase1_groups_trace
                )
                phase1_attempts_trace.append(
                    build_phase1_attempt_trace(
                        mode=current_phase1_mode,
                        status="completed",
                        groups_trace=attempt_phase1_groups_trace,
                        request_count=attempt_phase1_request_count,
                        elapsed_seconds=attempt_phase1_elapsed,
                    )
                )
                break
            except LLMPipelinePhaseError as exc:
                failure_class = classify_phase1_failure(exc)
                phase1_failure_class = failure_class
                phase1_usage = sum_usage_dicts(phase1_usage, exc.usage)
                phase1_request_count += exc.request_count
                phase1_elapsed = round(
                    phase1_elapsed + float(exc.elapsed_seconds or 0.0), 6
                )
                phase1_groups_trace = list(phase1_carried_groups_trace) + list(
                    exc.groups_trace
                )
                phase1_attempts_trace.append(
                    build_phase1_attempt_trace(
                        mode=current_phase1_mode,
                        status="failed",
                        groups_trace=exc.groups_trace,
                        request_count=exc.request_count,
                        elapsed_seconds=float(exc.elapsed_seconds or 0.0),
                        failure_class=failure_class,
                    )
                )
                if current_phase1_mode == "ungrouped" and grounded_chunks:
                    timeout_breaker.record(
                        timed_out=failure_class == "provider_timeout"
                    )
                    if self._can_split(failure_class):
                        current_phase1_mode, current_extraction_groups = (
                            self._plan_fallback(
                                text=text,
                                grounded_chunks=grounded_chunks,
                                extraction_prompt=extraction_prompt,
                                failure_class=failure_class,
                            )
                        )
                        phase1_fallback_count += 1
                        continue
                elif current_phase1_mode == "grouped_large":
                    (
                        retry_groups,
                        _,
                        retained_groups_trace,
                        terminal_failure_class,
                    ) = self._retry_groups(
                        mode=current_phase1_mode,
                        groups_trace=exc.groups_trace,
                        timeout_breaker=timeout_breaker,
                    )
                    if retry_groups and terminal_failure_class is None:
                        phase1_carried_groups_trace.extend(retained_groups_trace)
                        current_phase1_mode = "grouped_small"
                        current_extraction_groups = retry_groups
                        phase1_fallback_count += 1
                        continue
                elif any(
                    group.get("status") == "completed"
                    for group in phase1_carried_groups_trace
                ):
                    # The groups that answered before the fallback are kept; the
                    # lost ones count as unrecovered below.
                    phase1_final_mode = current_phase1_mode
                    extracted = deduplicate_phase1_extractions(phase1_carried_extracted)
                    break
                attach_phase1_failure_context(
                    exc=exc,
                    initial_mode=phase1_initial_mode,
                    final_mode=current_phase1_mode,
                    fallback_count=phase1_fallback_count,
                    failure_class=failure_class,
                    final_groups_trace=phase1_groups_trace,
                    attempts_trace=phase1_attempts_trace,
                )
                # Of all attempts, not only the last one.
                exc.usage = phase1_usage
                exc.request_count = phase1_request_count
                raise
        if phase1_failure_class is None:
            phase1_failure_class = phase1_failure_class_from_groups(phase1_groups_trace)
        return Phase1Outcome(
            extracted=extracted,
            usage=phase1_usage,
            request_count=phase1_request_count,
            elapsed_seconds=phase1_elapsed,
            groups_trace=phase1_groups_trace,
            attempts_trace=phase1_attempts_trace,
            initial_mode=phase1_initial_mode,
            final_mode=phase1_final_mode,
            fallback_count=phase1_fallback_count,
            failure_class=phase1_failure_class,
        )

    def _plan_fallback(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_prompt: PromptTemplate,
        failure_class: Phase1FailureClass,
    ) -> tuple[Phase1Mode, list[dict[str, Any]]]:
        """Choose the fallback after a failed ungrouped request.

        A single large group holding every chunk re-sends essentially the same
        request (only the list rendering differs), so it would repeat the
        failure, whether that was a truncation or an invalid response. In that
        case, and after a timeout, go straight to smaller groups.
        """
        whole_document = [
            {
                "chunk_ids": [int(chunk["chunk_id"]) for chunk in grounded_chunks],
                "failure_class": failure_class,
            }
        ]
        if failure_class == "provider_timeout":
            return "grouped_small", whole_document
        try:
            large_groups = self.build_large_groups(
                text=text,
                grounded_chunks=grounded_chunks,
                extraction_prompt=extraction_prompt,
            )
        except Exception:
            # Let the regular grouped_large path build and report the failure.
            return "grouped_large", []
        if len(large_groups) <= 1:
            logger.warning(
                "Phase 1 request failed; skipping grouped_large because it "
                "would resend all %d chunks as one group",
                len(grounded_chunks),
            )
            return "grouped_small", whole_document
        return "grouped_large", large_groups

    def _retry_groups(
        self,
        *,
        mode: Phase1Mode,
        groups_trace: list[dict[str, Any]],
        timeout_breaker: _TimeoutBreaker,
    ) -> tuple[
        list[dict[str, Any]],
        Phase1FailureClass,
        list[dict[str, Any]],
        Phase1FailureClass,
    ]:
        """Failed groups to split, their class, the other groups, terminal class.

        Once consecutive timeouts opened the breaker nothing is resent: the other
        groups' findings are kept and the failed groups count as unrecovered.
        """
        if mode != "grouped_large":
            return [], None, list(groups_trace), None
        retry_groups: list[dict[str, Any]] = []
        retained_groups_trace: list[dict[str, Any]] = []
        for group in groups_trace:
            if group.get("status") != "failed":
                retained_groups_trace.append(group)
                continue
            failure_class = group.get("failure_class")
            if not self._can_split(failure_class):
                return [], None, list(groups_trace), failure_class
            if timeout_breaker.is_open:
                retained_groups_trace.append(group)
            else:
                retry_groups.append(group)
        return (
            retry_groups,
            retry_groups[0]["failure_class"] if retry_groups else None,
            retained_groups_trace,
            None,
        )

    @staticmethod
    def _can_split(failure_class: Phase1FailureClass) -> bool:
        return DEFAULT_PHASE1_FALLBACK_ENABLED and failure_class in {
            "structured_json_invalid",
            "structured_schema_validation_failed",
            "provider_timeout",
        }

    def _run_mode(
        self,
        *,
        mode: Phase1Mode,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_groups: list[dict[str, Any]],
        extraction_prompt: PromptTemplate,
        capture_phase1_debug: bool = False,
        extract_modifiers: bool = False,
        timeout_breaker: _TimeoutBreaker | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, list[dict[str, Any]]]:
        phase1_started = time.perf_counter()
        try:
            if mode == "ungrouped":
                extracted, phase1_usage, phase1_request_count, phase1_debug = (
                    self.extract(
                        text=text,
                        grounded_chunks=grounded_chunks,
                        extraction_prompt=extraction_prompt,
                        capture_debug=capture_phase1_debug,
                        extract_modifiers=extract_modifiers,
                    )
                )
                groups_trace: list[dict[str, Any]] = []
                if capture_phase1_debug and phase1_debug is not None:
                    groups_trace = [
                        {
                            "group_id": 1,
                            "chunk_ids": [
                                int(chunk["chunk_id"])
                                for chunk in grounded_chunks
                                if "chunk_id" in chunk
                            ],
                            "source_chunk_ids": [
                                int(chunk["chunk_id"])
                                for chunk in grounded_chunks
                                if "chunk_id" in chunk
                            ],
                            "status": "completed",
                            "extracted_count": len(extracted),
                            "prompt_tokens": int(
                                phase1_usage.get("prompt_tokens", 0) or 0
                            ),
                            "completion_tokens": int(
                                phase1_usage.get("completion_tokens", 0) or 0
                            ),
                            "request_count": phase1_request_count,
                            "elapsed_seconds": round(
                                time.perf_counter() - phase1_started, 6
                            ),
                            "extracted": phase1_extracted_trace_items(extracted),
                            "debug": phase1_debug,
                        }
                    ]
                return (
                    extracted,
                    phase1_usage,
                    phase1_request_count,
                    round(time.perf_counter() - phase1_started, 6),
                    groups_trace,
                )

            if mode == "grouped_large" and not extraction_groups:
                extraction_groups = self.build_large_groups(
                    text=text,
                    grounded_chunks=grounded_chunks,
                    extraction_prompt=extraction_prompt,
                )
            run_groups = (
                self._run_fallback if mode == "grouped_small" else self.extract_groups
            )
            return run_groups(
                text=text,
                grounded_chunks=grounded_chunks,
                extraction_groups=extraction_groups,
                extraction_prompt=extraction_prompt,
                capture_debug=capture_phase1_debug,
                extract_modifiers=extract_modifiers,
                timeout_breaker=timeout_breaker,
            )
        except LLMPipelinePhaseError as exc:
            if exc.elapsed_seconds is None:
                exc.elapsed_seconds = round(time.perf_counter() - phase1_started, 6)
            raise
        except LLMRequestCancelledError:
            raise
        except Exception as exc:
            raise LLMPipelinePhaseError(
                "phase1",
                f"Phase 1 grouped setup failed: {exc}",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                request_count=0,
                elapsed_seconds=round(time.perf_counter() - phase1_started, 6),
                groups_trace=[],
            ) from exc

    def extract_groups(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_groups: list[dict[str, Any]],
        extraction_prompt,
        capture_debug: bool = False,
        extract_modifiers: bool = False,
        timeout_breaker: _TimeoutBreaker | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, list[dict[str, Any]]]:
        """Extract from every group; raise only when all of them fail."""
        phase1_started = time.perf_counter()
        breaker = timeout_breaker or _TimeoutBreaker()
        extracted, usage, request_count, groups_trace, first_error = self._run_groups(
            extraction_groups,
            text=text,
            grounded_chunks=grounded_chunks,
            extraction_prompt=extraction_prompt,
            capture_debug=capture_debug,
            extract_modifiers=extract_modifiers,
            retry_budget=None,
            breaker=breaker,
        )
        return self._groups_result(
            extracted=extracted,
            usage=usage,
            request_count=request_count,
            elapsed_seconds=round(time.perf_counter() - phase1_started, 6),
            groups_trace=groups_trace,
            first_error=first_error,
            breaker=breaker,
        )

    @staticmethod
    def _groups_result(
        *,
        extracted: list[dict[str, Any]],
        usage: dict[str, int],
        request_count: int,
        elapsed_seconds: float,
        groups_trace: list[dict[str, Any]],
        first_error: LLMPipelinePhaseError | None,
        breaker: _TimeoutBreaker,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, list[dict[str, Any]]]:
        if groups_trace and not any(
            group["status"] == "completed" for group in groups_trace
        ):
            error = LLMPipelinePhaseError(
                "phase1",
                "Structured extraction failed for all extraction groups",
                usage=usage,
                request_count=request_count,
                elapsed_seconds=elapsed_seconds,
                groups_trace=groups_trace,
            )
            if breaker.is_open:
                # What ended the extraction, whatever the first group failed on.
                error.failure_class = "provider_timeout"
            raise error from first_error
        return (
            deduplicate_phase1_extractions(extracted),
            usage,
            request_count,
            elapsed_seconds,
            groups_trace,
        )

    def _run_fallback(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_groups: list[dict[str, Any]],
        extraction_prompt,
        capture_debug: bool = False,
        extract_modifiers: bool = False,
        timeout_breaker: _TimeoutBreaker | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, list[dict[str, Any]]]:
        """Resend the chunks of failed groups in the groups ``FallbackPlanner`` picks.

        Consecutive failures or timeouts end it early, so a provider that is down
        does not cost a request per chunk; ``max_groups`` is a backstop. What was
        not sent is recorded as failed.
        """
        phase1_started = time.perf_counter()
        breaker = timeout_breaker or _TimeoutBreaker()
        chunk_lookup = {int(chunk["chunk_id"]): chunk for chunk in grounded_chunks}
        # Copies: ``split_into`` belongs to this attempt, not to the failed one.
        failed_groups = [dict(group) for group in extraction_groups]
        planner = FallbackPlanner(
            [(group_source_chunk_ids(group), group) for group in failed_groups],
            min_chunks=self.min_group_chunks,
            max_failures=self.max_fallback_failures,
            after_timeout=any(
                group.get("failure_class") == "provider_timeout"
                for group in failed_groups
            ),
        )
        max_groups = self.max_fallback_failures + 2 * sum(
            len(group_source_chunk_ids(group)) for group in failed_groups
        )
        retry_budget = threading.Semaphore(self.max_truncation_retries)
        extracted: list[dict[str, Any]] = []
        usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        request_count = 0
        groups_trace: list[dict[str, Any]] = []
        first_error: LLMPipelinePhaseError | None = None

        while not breaker.is_open and (
            planned := planner.next_groups(
                min(self.max_workers, max_groups - len(groups_trace))
            )
        ):
            to_send: list[dict[str, Any]] = []
            for planned_group in planned:
                group_id = len(groups_trace) + len(to_send) + 1
                planned_group.parent["split_into"].append(group_id)
                to_send.append(
                    {
                        "group_id": group_id,
                        "chunk_ids": planned_group.chunk_ids,
                        "text": render_chunk_index(
                            [
                                chunk_lookup[chunk_id]
                                for chunk_id in planned_group.chunk_ids
                                if chunk_id in chunk_lookup
                            ]
                        ),
                    }
                )
            sent_extracted, sent_usage, sent_requests, sent_trace, sent_error = (
                self._run_groups(
                    to_send,
                    text=text,
                    grounded_chunks=grounded_chunks,
                    extraction_prompt=extraction_prompt,
                    capture_debug=capture_debug,
                    extract_modifiers=extract_modifiers,
                    retry_budget=retry_budget,
                    breaker=breaker,
                )
            )
            extracted.extend(sent_extracted)
            usage = sum_usage_dicts(usage, sent_usage)
            request_count += sent_requests
            groups_trace.extend(sent_trace)
            first_error = first_error or sent_error
            for planned_group, trace in zip(planned, sent_trace, strict=True):
                if trace["status"] == "completed":
                    planner.record_answered(planned_group)
                    continue
                failure_class = trace["failure_class"]
                planner.record_failed(
                    planned_group,
                    trace,
                    timed_out=failure_class == "provider_timeout",
                    # Smaller requests do not cure a rejected key or model.
                    split=failure_class
                    not in {"provider_auth_error", "provider_config_error"},
                )

        if breaker.is_open:
            reason = "provider_timeouts"
        elif planner.gave_up:
            reason = "consecutive_failures"
        else:
            reason = "request_budget"
        for unsent in planner.remaining():
            group_id = len(groups_trace) + 1
            unsent.parent["split_into"].append(group_id)
            groups_trace.append(
                self._skipped_group_trace(
                    {"group_id": group_id, "chunk_ids": unsent.chunk_ids},
                    reason=reason,
                    failure_class=(
                        "provider_timeout"
                        if breaker.is_open
                        else unsent.parent.get("failure_class")
                    ),
                )
            )
        return self._groups_result(
            extracted=extracted,
            usage=usage,
            request_count=request_count,
            elapsed_seconds=round(time.perf_counter() - phase1_started, 6),
            groups_trace=groups_trace,
            first_error=first_error,
            breaker=breaker,
        )

    @staticmethod
    def _skipped_group_trace(
        group: dict[str, Any], *, reason: str, failure_class: Phase1FailureClass
    ) -> dict[str, Any]:
        chunk_ids = [int(chunk_id) for chunk_id in group.get("chunk_ids", [])]
        return {
            "group_id": group.get("group_id"),
            "chunk_ids": chunk_ids,
            "source_chunk_ids": chunk_ids,
            "status": "failed",
            "error_code": "phase1_group_skipped",
            "error": "Grouped phase 1 extraction not attempted",
            "skipped": reason,
            "failure_class": failure_class,
            "extracted_count": 0,
            "extracted": [],
            "elapsed_seconds": 0.0,
        }

    def _run_groups(
        self,
        extraction_groups: list[dict[str, Any]],
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_prompt,
        capture_debug: bool,
        extract_modifiers: bool,
        retry_budget: threading.Semaphore | None,
        breaker: _TimeoutBreaker,
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, int],
        int,
        list[dict[str, Any]],
        LLMPipelinePhaseError | None,
    ]:
        """Run the groups in parallel; failures are traced, not raised."""
        extracted: list[dict[str, Any]] = []
        grouped_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        total_request_count = 0
        phase1_groups_trace: list[dict[str, Any]] = []
        chunk_lookup = {chunk["chunk_id"]: chunk for chunk in grounded_chunks}
        indexed_groups = [
            {"group_index": index, **dict(group)}
            for index, group in enumerate(extraction_groups)
        ]
        max_workers = (
            min(
                len(indexed_groups),
                self.max_workers,
            )
            or 1
        )

        def _run_one(
            group: dict[str, Any],
        ) -> tuple[
            dict[str, Any],
            list[dict[str, Any]] | None,
            dict[str, int] | None,
            int,
            float,
            dict[str, Any] | None,
            LLMPipelinePhaseError | None,
            bool,
        ]:
            if breaker.is_open:
                skipped = LLMPipelinePhaseError(
                    "phase1", "Skipped after consecutive provider timeouts"
                )
                skipped.failure_class = "provider_timeout"
                return (group, None, None, 0, 0.0, None, skipped, False)
            try:
                (
                    group_extracted,
                    group_usage,
                    group_request_count,
                    group_elapsed,
                    phase1_debug,
                    truncation_retried,
                ) = self._run_group_with_truncation_retry(
                    # A larger group is halved instead of resent at the ceiling.
                    retry_budget=(
                        retry_budget
                        if len(group.get("chunk_ids", [])) <= self.min_group_chunks
                        else None
                    ),
                    extraction_group=group,
                    text=text,
                    extraction_prompt=extraction_prompt,
                    chunk_lookup=chunk_lookup,
                    capture_debug=capture_debug,
                    extract_modifiers=extract_modifiers,
                )
            except LLMPipelinePhaseError as exc:
                breaker.record(
                    timed_out=classify_phase1_failure(exc) == "provider_timeout"
                )
                return (
                    group,
                    None,
                    exc.usage,
                    exc.request_count,
                    float(exc.elapsed_seconds or 0.0),
                    None,
                    exc,
                    exc.truncation_retried,
                )
            breaker.record(timed_out=False)
            return (
                group,
                group_extracted,
                group_usage,
                group_request_count,
                group_elapsed,
                phase1_debug,
                None,
                truncation_retried,
            )

        group_results = run_indexed_batches(
            indexed_groups,
            _run_one,
            max_workers=max_workers,
        )
        first_group_error: LLMPipelinePhaseError | None = None

        for (
            group,
            group_extracted_opt,
            group_usage_opt,
            group_request_count,
            group_elapsed,
            phase1_debug,
            group_error,
            truncation_retried,
        ) in group_results:
            group_chunk_ids = [int(chunk_id) for chunk_id in group.get("chunk_ids", [])]
            retry_trace = {"truncation_retry": True} if truncation_retried else {}
            if group_error is not None and group_usage_opt is None:
                phase1_groups_trace.append(
                    self._skipped_group_trace(
                        group,
                        reason="provider_timeouts",
                        failure_class="provider_timeout",
                    )
                )
                continue
            if group_error is not None:
                if first_group_error is None:
                    first_group_error = group_error
                grouped_usage = sum_usage_dicts(grouped_usage, group_usage_opt or {})
                total_request_count += group_request_count
                logger.warning(
                    "Continuing after grouped phase 1 failure: group_id=%s chunk_ids=%s error=%s",
                    group.get("group_id"),
                    group_chunk_ids,
                    str(group_error),
                )
                phase1_groups_trace.append(
                    {
                        "group_id": group.get("group_id"),
                        "chunk_ids": group_chunk_ids,
                        "source_chunk_ids": group_chunk_ids,
                        "status": "failed",
                        "error_code": "phase1_group_error",
                        "error": "Grouped phase 1 extraction failed",
                        "error_type": type(
                            group_error.__cause__ or group_error
                        ).__name__,
                        "failure_class": classify_phase1_failure(group_error),
                        "extracted_count": 0,
                        "extracted": [],
                        "elapsed_seconds": group_elapsed,
                        **retry_trace,
                        **({"debug": phase1_debug} if phase1_debug else {}),
                    }
                )
                continue

            assert group_extracted_opt is not None
            assert group_usage_opt is not None
            group_extracted = group_extracted_opt
            group_usage = group_usage_opt
            grouped_usage = sum_usage_dicts(grouped_usage, group_usage)
            total_request_count += group_request_count
            extracted.extend(group_extracted)
            group_trace_extracted = phase1_extracted_trace_items(group_extracted)
            phase1_groups_trace.append(
                {
                    "group_id": group.get("group_id"),
                    "chunk_ids": group_chunk_ids,
                    "source_chunk_ids": group_chunk_ids,
                    "status": "completed",
                    "extracted_count": len(group_trace_extracted),
                    "prompt_tokens": int(group_usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(
                        group_usage.get("completion_tokens", 0) or 0
                    ),
                    "request_count": group_request_count,
                    "elapsed_seconds": group_elapsed,
                    "extracted": group_trace_extracted,
                    **retry_trace,
                    **({"debug": phase1_debug} if phase1_debug else {}),
                }
            )

        return (
            extracted,
            grouped_usage,
            total_request_count,
            phase1_groups_trace,
            first_group_error,
        )

    def _run_group_with_truncation_retry(
        self,
        *,
        retry_budget: threading.Semaphore | None,
        **group_kwargs: Any,
    ) -> tuple[
        list[dict[str, Any]], dict[str, int], int, float, dict[str, Any] | None, bool
    ]:
        """Run one phase-1 group; retry it ONCE at a fixed ceiling if truncated.

        Only groups of the minimum size retry: there is no
        smaller group left to fall back to, so without the retry a group whose
        findings legitimately exceed the scaled budget would be dropped (#395).
        The first request keeps the scaled budget, so a runaway generation is
        still cut early, and the retry is bounded by the fixed ceiling.
        ``retry_budget`` is shared by all groups of one request and caps the
        number of ceiling retries; ``None`` disables retries.
        """
        try:
            return (*self._run_group(**group_kwargs), False)
        except LLMPipelinePhaseError as exc:
            if not (
                retry_budget is not None
                and exc.output_truncated
                and retry_budget.acquire(blocking=False)
            ):
                raise
            first_error = exc
        extraction_group = group_kwargs["extraction_group"]
        logger.warning(
            "Phase 1 group truncated at its output budget; retrying once with "
            "max_output_tokens=%d: group_id=%s chunk_ids=%s",
            DEFAULT_GROUNDED_PHASE1_TRUNCATION_RETRY_OUTPUT_TOKENS,
            extraction_group.get("group_id"),
            list(extraction_group.get("chunk_ids", [])),
        )
        first_elapsed = float(first_error.elapsed_seconds or 0.0)
        try:
            extracted, usage, request_count, elapsed, debug = self._run_group(
                **group_kwargs,
                max_output_tokens=DEFAULT_GROUNDED_PHASE1_TRUNCATION_RETRY_OUTPUT_TOKENS,
            )
        except LLMPipelinePhaseError as retry_error:
            retry_error.usage = sum_usage_dicts(first_error.usage, retry_error.usage)
            retry_error.request_count += first_error.request_count
            retry_error.elapsed_seconds = round(
                first_elapsed + float(retry_error.elapsed_seconds or 0.0), 6
            )
            retry_error.truncation_retried = True
            raise
        return (
            extracted,
            sum_usage_dicts(first_error.usage, usage),
            request_count + first_error.request_count,
            round(first_elapsed + elapsed, 6),
            debug,
            True,
        )

    def _run_group(
        self,
        *,
        extraction_group: dict[str, Any],
        text: str,
        extraction_prompt: PromptTemplate,
        chunk_lookup: dict[int, dict[str, Any]],
        capture_debug: bool = False,
        max_output_tokens: int | None = None,
        extract_modifiers: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, dict[str, Any] | None]:
        group_chunk_ids = [
            int(chunk_id) for chunk_id in extraction_group.get("chunk_ids", [])
        ]
        group_grounded_chunks = [
            chunk_lookup[chunk_id]
            for chunk_id in group_chunk_ids
            if chunk_id in chunk_lookup
        ]
        group_started = time.perf_counter()
        try:
            group_extracted, group_usage, group_request_count, phase1_debug = (
                self.extract(
                    text=text,
                    grounded_chunks=group_grounded_chunks,
                    chunk_index_text=render_group_chunk_index_text(
                        group=extraction_group,
                        grounded_chunks=group_grounded_chunks,
                    ),
                    extraction_prompt=extraction_prompt,
                    capture_debug=capture_debug,
                    max_output_tokens=max_output_tokens,
                    extract_modifiers=extract_modifiers,
                )
            )
        except LLMPipelinePhaseError as exc:
            exc.elapsed_seconds = round(time.perf_counter() - group_started, 6)
            raise
        return (
            group_extracted,
            group_usage,
            group_request_count,
            round(time.perf_counter() - group_started, 6),
            phase1_debug if capture_debug else None,
        )

    def extract(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_prompt,
        chunk_index_text: str | None = None,
        capture_debug: bool = False,
        max_output_tokens: int | None = None,
        extract_modifiers: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, dict[str, Any] | None]:
        user_prompt = render_phase1_user_prompt(
            extraction_prompt=extraction_prompt,
            text=text,
            grounded_chunks=grounded_chunks,
            chunk_index_text=chunk_index_text,
        )
        if max_output_tokens is None:
            max_output_tokens = (
                _grounded_phase1_output_token_budget(len(grounded_chunks))
                if grounded_chunks or chunk_index_text is not None
                else DEFAULT_PHASE1_MAX_OUTPUT_TOKENS
            )
        logger.debug(
            "Phase 1 request shape: grounded=%s chunk_count=%d user_prompt_chars=%d max_output_tokens=%d",
            bool(grounded_chunks),
            len(grounded_chunks),
            len(user_prompt),
            max_output_tokens,
        )
        is_grounded = bool(grounded_chunks or chunk_index_text is not None)
        response_model: type[Any]
        if extract_modifiers:
            response_model = (
                LLMGroundedExtractedPhenotypesWithModifiers
                if is_grounded
                else LLMExtractedPhenotypesWithModifiers
            )
        else:
            response_model = (
                LLMGroundedExtractedPhenotypes
                if is_grounded
                else LLMExtractedPhenotypes
            )
        try:
            response = self.provider.run_structured_prompt(
                system_prompt=extraction_prompt.render_system_prompt(),
                user_prompt=user_prompt,
                response_model=response_model,
                max_output_tokens=max_output_tokens,
            )
        except LLMRequestCancelledError:
            raise
        except Exception as exc:
            # No traceback or message: provider errors can quote the document.
            logger.error(
                "Phase 1 structured extraction failed: error=%s status=%s class=%s",
                type(exc).__name__,
                _http_status(exc),
                classify_phase1_failure(exc),
            )
            phase_error = LLMPipelinePhaseError(
                "phase1",
                "Structured extraction failed",
                usage=dict(getattr(self.provider, "last_usage", {}) or {}),
                request_count=int(getattr(self.provider, "last_request_count", 0) or 0),
            )
            phase_error.output_truncated = is_output_truncation_finish_reason(
                getattr(self.provider, "last_finish_reason", None)
            )
            raise phase_error from exc

        usage = dict(getattr(self.provider, "last_usage", {}) or {})
        request_count = int(getattr(self.provider, "last_request_count", 0) or 0)
        parsed: list[dict[str, Any]] = []
        for phenotype in response.phenotypes:
            parsed_item: dict[str, Any] = {
                "phrase": phenotype.phrase.strip(),
                "category": normalize_category(phenotype.category),
                "negated_qualifier": getattr(phenotype, "negated_qualifier", None),
                "chunk_ids": list(getattr(phenotype, "chunk_ids", [])),
                "evidence_text": getattr(phenotype, "evidence_text", None),
                "start_char": getattr(phenotype, "start_char", None),
                "end_char": getattr(phenotype, "end_char", None),
                "experiencer": getattr(phenotype, "experiencer", None),
                "temporality": (
                    phenotype.temporality
                    if "temporality" in phenotype.model_fields_set
                    else None
                ),
                # Thread the model's assertion ONLY when the model actually
                # emitted it. The wire schema declares assertion with a
                # default of "present", so a category-only finding (e.g.
                # Normal/Suspected) always has a non-None attribute; keying
                # on ``model_fields_set`` distinguishes a model-emitted
                # assertion from the schema default. When unset we thread
                # None so the downstream category fallback re-engages and a
                # ruled-out/uncertain finding does not silently flip to
                # present (B1).
                "assertion": (
                    phenotype.assertion
                    if "assertion" in phenotype.model_fields_set
                    else None
                ),
            }
            if extract_modifiers:
                parsed_item["modifiers"] = normalize_modifiers(
                    getattr(phenotype, "modifiers", [])
                )
            parsed.append(parsed_item)
        debug_payload: dict[str, Any] | None = None
        if capture_debug:
            structured_payload = (
                dict(getattr(self.provider, "last_structured_payload", {}) or {})
                or None
            )
            debug_payload = {
                "source_text": chunk_index_text
                if chunk_index_text is not None
                else text,
                "user_prompt": user_prompt,
                "structured_response": structured_payload,
                "parsed_extracted": list(parsed),
            }
        return (
            parsed,
            usage,
            request_count,
            debug_payload,
        )

    def build_large_groups(
        self,
        *,
        text: str,
        grounded_chunks: list[dict[str, Any]],
        extraction_prompt: PromptTemplate,
    ) -> list[dict[str, Any]]:
        if not grounded_chunks:
            return []
        grounded_chunk_models = [
            GroundedChunk(
                chunk_id=int(chunk["chunk_id"]),
                text=str(chunk.get("text", "")),
                start_char=chunk.get("start_char"),
                end_char=chunk.get("end_char"),
                status=str(chunk.get("status", "unknown")),
                prompt_text=chunk.get("prompt_text"),
            )
            for chunk in grounded_chunks
        ]
        try:
            return [
                asdict(group)
                for group in build_extraction_groups(
                    grounded_chunks=grounded_chunk_models,
                    provider=self.provider,
                    system_prompt=extraction_prompt.render_system_prompt(),
                    max_prompt_tokens=self.large_group_max_prompt_tokens,
                )
            ]
        except (NotImplementedError, TypeError):
            pass

        return [
            {
                "group_id": 1,
                "chunk_ids": [int(chunk["chunk_id"]) for chunk in grounded_chunks],
                "text": render_chunk_index(grounded_chunks),
                "estimated_prompt_tokens": 0,
            }
        ]
