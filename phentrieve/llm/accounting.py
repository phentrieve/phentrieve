"""Token and request totals of one pipeline run."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from phentrieve.llm.pipeline_retry import LLMPipelinePhaseError
from phentrieve.llm.pipeline_trace import sum_usage_dicts


@dataclass
class RunAccounting:
    token_usage: dict[str, int] = field(default_factory=dict)
    request_count: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.token_usage.get("prompt_tokens", 0)

    @property
    def completion_tokens(self) -> int:
        return self.token_usage.get("completion_tokens", 0)

    def add(self, usage: dict[str, int], request_count: int) -> None:
        self.token_usage = sum_usage_dicts(self.token_usage, usage)
        self.request_count += request_count

    @contextmanager
    def include_in_failure(self) -> Iterator[None]:
        """Report the whole run's cost on a phase error, not only its own."""
        try:
            yield
        except LLMPipelinePhaseError as exc:
            exc.usage = sum_usage_dicts(self.token_usage, exc.usage)
            exc.request_count += self.request_count
            raise
