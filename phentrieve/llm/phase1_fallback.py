"""Decide which chunks to send next after a phase-1 request failed.

Two causes need opposite reactions. A passage the model cannot answer fails in
every group that holds it: halving isolates it in about ``2 * log2(n)`` requests
and everything else can go out in large groups. A request that is too large for
the model (output limit, timeout) fails wherever it is cut: then the document has
to be sent in groups of a size that works. The planner halves first and switches
to the largest size that worked once larger groups keep failing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# Failures of groups larger than any answered one before the planner takes the
# group size, not single passages, as the cause.
_OVERSIZE_FAILURES = 2
_SPREAD = 0.618033988749895


@dataclass(frozen=True)
class FallbackGroup:
    """Consecutive chunks to send, cut from the failed group ``parent``."""

    chunk_ids: list[int]
    parent: dict[str, Any]
    is_probe: bool = False


class FallbackPlanner:
    """Yields groups until every chunk was answered or failed on its own.

    Neighbouring groups share one chunk for context. ``max_failures`` failures in
    a row stop it. From half of that on it sends single chunks from all over the
    rest of the document, so a long unreadable passage does not end the search.
    """

    def __init__(
        self,
        failed_groups: Iterable[tuple[list[int], dict[str, Any]]],
        *,
        min_chunks: int,
        max_failures: int,
        after_timeout: bool = False,
    ) -> None:
        self._min_chunks = min_chunks
        self._max_failures = max_failures
        # A stack: the next group is cut from the last entry.
        self._pending: list[FallbackGroup] = []
        self._answered: set[int] = set()
        # Chunks that failed on their own; they are not sent again.
        self._lost: set[int] = set()
        for chunk_ids, parent in failed_groups:
            parent["split_into"] = []
            # A group of the smallest size is sent whole once more: the first
            # request may have failed on its output budget.
            parts = (
                self._halves(chunk_ids) if len(chunk_ids) > min_chunks else [chunk_ids]
            )
            self._pending += [FallbackGroup(part, parent) for part in parts if part]
        self._pending.reverse()
        self._largest_answered = 0
        self._oversize_failures = 0
        # Largest group to send; ``None`` while halving.
        self._window: int | None = min_chunks if after_timeout else None
        self._successes = 0
        # Successes needed before a larger group is tried; ``None``: never again.
        self._patience: int | None = 1
        self._failures = 0
        self._probes = 0

    @property
    def gave_up(self) -> bool:
        if self._failures < self._max_failures:
            return False
        # Once the provider answered, a short rest is worth trying to the end.
        return not self._answered or len(self._unanswered()) > self._max_failures

    def remaining(self) -> list[FallbackGroup]:
        """Unsent groups with text that no other group answered, in order."""
        return [
            span
            for span in reversed(self._pending)
            if not self._answered.issuperset(span.chunk_ids)
        ]

    def next_groups(self, max_groups: int) -> list[FallbackGroup]:
        """The next groups to send in parallel; empty when done or given up."""
        if self.gave_up or max_groups <= 0:
            return []
        if self._failures >= self._max_failures // 2 and (probe := self._probe()):
            return [probe]
        if self._failures or not self._largest_answered:
            # Look before sending more of what may fail for the same reason.
            # After a timeout a second one ends the document, so go one by one.
            max_groups = min(max_groups, 2 if self._window is None else 1)
        groups: list[FallbackGroup] = []
        sent_alone: set[int] = set()
        while self._pending and len(groups) < max_groups:
            span = self._pending.pop()
            chunk_ids = span.chunk_ids
            if len(chunk_ids) == 1:
                if chunk_ids[0] in self._answered | sent_alone:
                    continue
                sent_alone.add(chunk_ids[0])
            limit = self._window
            if limit is not None and groups and self._largest_answered:
                # One group at a time tests a larger size.
                limit = min(limit, self._largest_answered)
            if limit is not None and len(chunk_ids) > limit:
                rest = chunk_ids[limit - 1 if limit > 1 else limit :]
                self._pending.append(FallbackGroup(rest, span.parent))
                chunk_ids = chunk_ids[:limit]
            groups.append(FallbackGroup(chunk_ids, span.parent))
        return groups

    def record_answered(self, group: FallbackGroup) -> None:
        size = len(group.chunk_ids)
        self._failures = 0
        self._answered.update(group.chunk_ids)
        if group.is_probe:
            # Shows that the provider is alive, nothing about larger groups.
            return
        self._successes += 1
        if size > self._largest_answered:
            self._largest_answered = size
            self._oversize_failures = 0
        if self._window is not None:
            grow = self._patience is not None and self._successes >= self._patience
            self._window = self._largest_answered * (2 if grow else 1)

    def record_failed(
        self,
        group: FallbackGroup,
        trace: dict[str, Any],
        *,
        timed_out: bool = False,
        split: bool = True,
    ) -> None:
        """Queue the parts of a failed group; ``trace`` becomes their parent."""
        size = len(group.chunk_ids)
        self._failures += 1
        if size == 1:
            self._lost.add(group.chunk_ids[0])
            self._pending = [
                part for span in self._pending for part in self._without_lost(span)
            ]
        elif split:
            trace["split_into"] = []
            parts = [
                part
                for half in reversed(self._halves(group.chunk_ids))
                for part in self._without_lost(FallbackGroup(half, trace))
            ]
            if timed_out:
                # Go on with other text, not with the rest of the same span: only
                # a provider that is down fails there too.
                self._pending = parts + self._pending[-1:] + self._pending[:-1]
            else:
                self._pending += parts
        else:
            return
        if timed_out:
            # Each timeout costs minutes: use a size that is known to work.
            if self._largest_answered and size > self._largest_answered:
                self._patience = None
            self._window = self._largest_answered or self._min_chunks
        elif self._largest_answered and size > self._largest_answered:
            self._oversize_failures += 1
            if self._window is not None:
                self._window = self._largest_answered
                if self._patience is not None:
                    self._patience *= 2
                self._successes = 0
            elif self._oversize_failures >= _OVERSIZE_FAILURES:
                self._window = self._largest_answered
                self._patience = 4
                self._successes = 0

    @staticmethod
    def _halves(chunk_ids: list[int]) -> list[list[int]]:
        middle = len(chunk_ids) // 2
        overlap = 1 if len(chunk_ids) > 2 else 0
        return [chunk_ids[: middle + overlap], chunk_ids[middle:]]

    def _without_lost(self, span: FallbackGroup) -> list[FallbackGroup]:
        """The parts of ``span`` between lost chunks, in stack order."""
        if self._lost.isdisjoint(span.chunk_ids):
            return [span]
        parts: list[list[int]] = [[]]
        for chunk_id in span.chunk_ids:
            if chunk_id in self._lost:
                parts.append([])
            else:
                parts[-1].append(chunk_id)
        return [FallbackGroup(part, span.parent) for part in reversed(parts) if part]

    def _unanswered(self) -> list[tuple[int, dict[str, Any]]]:
        return [
            (chunk_id, span.parent)
            for span in reversed(self._pending)
            for chunk_id in span.chunk_ids
            if chunk_id not in self._answered
        ]

    def _probe(self) -> FallbackGroup | None:
        """A single unanswered chunk, from a different region each time."""
        candidates = self._unanswered()
        if not candidates:
            return None
        self._probes += 1
        chunk_id, parent = candidates[int(self._probes * _SPREAD % 1 * len(candidates))]
        return FallbackGroup([chunk_id], parent, is_probe=True)
