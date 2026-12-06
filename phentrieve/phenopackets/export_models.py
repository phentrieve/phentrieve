"""Normalized export models shared by Phenopacket and sidecar exports."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from phentrieve.assertion_vocab import UNCERTAIN, canonicalize_assertion, is_excluded
from phentrieve.modifier_models import Modifier, ModifierSegment

AssertionValue = Literal[
    "affirmed",
    "negated",
    "uncertain",
    "family_history",
    "unknown",
]

_ASSERTION_ALIASES: dict[str, AssertionValue] = {
    "present": "affirmed",
    "affirmed": "affirmed",
    "negated": "negated",
    "absent": "negated",
    # A normalcy verdict is a ruled-out abnormality -> excluded in the packet.
    "normal": "negated",
    "uncertain": "uncertain",
    "suspected": "uncertain",
    "family_history": "family_history",
    "family history": "family_history",
    "unknown": "unknown",
}


def _normalize_assertion(value: str | None) -> AssertionValue:
    normalized = (value or "affirmed").strip().lower()
    if normalized in _ASSERTION_ALIASES:
        return _ASSERTION_ALIASES[normalized]
    # Defer negation to the shared export vocabulary so every ruled-out
    # synonym (denied / no / negative / excluded ...) exports as negated
    # rather than falling through to "unknown" (present) (#407).
    if is_excluded(normalized):
        return "negated"
    # Hedged synonyms (possible / probable ...) must never export as present (#399).
    if canonicalize_assertion(normalized) == UNCERTAIN:
        return "uncertain"
    return "unknown"


def _resolve_legacy_assertion(legacy: Mapping[str, Any]) -> str:
    """Pick the assertion source from a legacy dict (B0 export contract).

    The canonical export fields (``assertion`` / ``assertion_status``) win when
    present, but the shared full-text service emits aggregated terms keyed on the
    raw pipeline ``status`` (present | negated | normal | ...) plus a derived
    ``excluded`` bool, and carries NEITHER canonical field. Reading ``status``
    and then the ``excluded`` flag here ensures a ruled-out finding routed
    through the aggregated phenopacket/sidecar path exports as ``negated`` rather
    than silently defaulting to ``affirmed`` (present).

    An explicit ``excluded: True`` wins over every string field: it is the
    extractor's authoritative ruled-out flag, so ``{status: "unknown",
    excluded: True}`` must not export as present (#407)."""
    if legacy.get("excluded") is True:
        return "negated"
    explicit = (
        legacy.get("assertion")
        or legacy.get("assertion_status")
        or legacy.get("status")
    )
    if explicit:
        return str(explicit)
    if legacy.get("excluded"):
        return "negated"
    return "affirmed"


def _normalize_chunk_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, tuple):
        return [int(chunk_id) for chunk_id in value]
    if isinstance(value, list):
        return [int(chunk_id) for chunk_id in value]
    return [int(value)]


@dataclass(frozen=True, slots=True, init=False)
class NormalizedSpan:
    """Normalized span for a mapped phenotype mention."""

    evidence_text: str
    start_char: int
    end_char: int
    chunk_ids: list[int] = field(default_factory=list)

    def __init__(
        self,
        *,
        text: str | None = None,
        evidence_text: str | None = None,
        start_char: int,
        end_char: int,
        chunk_ids: Sequence[int] | int | None = None,
        chunk_refs: Sequence[int] | int | None = None,
    ) -> None:
        resolved_text = evidence_text if evidence_text is not None else text
        if not isinstance(resolved_text, str) or not resolved_text:
            raise ValueError("NormalizedSpan requires text or evidence_text")
        if start_char < 0:
            raise ValueError("start_char must be non-negative")
        if end_char < start_char:
            raise ValueError("end_char must be greater than or equal to start_char")

        resolved_chunk_ids = _normalize_chunk_ids(
            chunk_ids if chunk_ids is not None else chunk_refs
        )
        object.__setattr__(self, "evidence_text", resolved_text)
        object.__setattr__(self, "start_char", int(start_char))
        object.__setattr__(self, "end_char", int(end_char))
        object.__setattr__(self, "chunk_ids", resolved_chunk_ids)

    @property
    def text(self) -> str:
        return self.evidence_text

    @classmethod
    def from_legacy_dict(cls, legacy: Mapping[str, Any]) -> Self:
        evidence_text = (
            legacy.get("evidence_text")
            or legacy.get("text")
            or legacy.get("chunk_text")
        )
        if not isinstance(evidence_text, str) or not evidence_text:
            raise ValueError("legacy span input must include evidence_text")

        start_char = legacy.get("start_char")
        if start_char is None:
            start_char = legacy.get("start")
        end_char = legacy.get("end_char")
        if end_char is None:
            end_char = legacy.get("end")
        if start_char is None or end_char is None:
            raise ValueError("legacy span input must include start_char and end_char")

        chunk_ids = legacy.get("chunk_ids")
        if chunk_ids is None and "chunk_refs" in legacy:
            chunk_ids = legacy["chunk_refs"]
        if chunk_ids is None and "chunk_idx" in legacy:
            chunk_ids = legacy["chunk_idx"]
        if chunk_ids is None and "chunk_id" in legacy:
            chunk_ids = legacy["chunk_id"]

        return cls(
            text=evidence_text,
            start_char=int(start_char),
            end_char=int(end_char),
            chunk_ids=_normalize_chunk_ids(chunk_ids),
        )


def _normalize_modifier_segment(
    raw: NormalizedSpan | ModifierSegment | Mapping[str, Any],
) -> NormalizedSpan:
    if isinstance(raw, NormalizedSpan):
        return raw
    if isinstance(raw, ModifierSegment):
        return NormalizedSpan(
            text=raw.text,
            start_char=raw.start,
            end_char=raw.end,
        )
    if isinstance(raw, Mapping):
        return NormalizedSpan.from_legacy_dict(raw)
    raise TypeError(f"Unsupported modifier segment input: {type(raw).__name__}")


@dataclass(frozen=True, slots=True)
class NormalizedModifier:
    """Normalized clinical modifier attached to an exported phenotype record."""

    term_id: str
    label: str
    segments: list[NormalizedSpan] = field(default_factory=list)
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.term_id.strip() or not self.label.strip():
            raise ValueError("NormalizedModifier requires term_id and label")

    @classmethod
    def from_legacy_dict(
        cls,
        legacy: NormalizedModifier | Modifier | Mapping[str, Any],
    ) -> Self:
        if isinstance(legacy, cls):
            return legacy
        if isinstance(legacy, Modifier):
            return cls(
                term_id=legacy.term_id.strip(),
                label=legacy.label.strip(),
                segments=[_normalize_modifier_segment(seg) for seg in legacy.segments],
                source=legacy.source,
            )
        if not isinstance(legacy, Mapping):
            raise TypeError(f"Unsupported modifier input: {type(legacy).__name__}")

        raw_term_id = legacy.get("term_id") or legacy.get("id")
        raw_label = legacy.get("label") or legacy.get("name") or legacy.get("term_name")
        term_id = str(raw_term_id).strip() if raw_term_id is not None else ""
        label = str(raw_label).strip() if raw_label is not None else ""
        if not term_id or not label:
            raise ValueError("legacy modifier input must include term_id and label")

        raw_segments = legacy.get("segments") or ()
        segments = [_normalize_modifier_segment(seg) for seg in raw_segments]
        source = legacy.get("source")
        return cls(
            term_id=term_id,
            label=label,
            segments=segments,
            source=str(source) if source is not None else None,
        )


@dataclass(frozen=True, slots=True, init=False)
class NormalizedPhenotypeExportRecord:
    """Normalized phenotype record for export and sidecar linkage."""

    hpo_id: str
    label: str
    assertion: AssertionValue
    certainty: str | None = None
    confidence: float | None = None
    evidence_text: str | None = None
    spans: list[NormalizedSpan] = field(default_factory=list)
    chunk_refs: list[int] = field(default_factory=list)
    source_mode: str | None = None
    match_method: str | None = None
    temporality: str | None = None
    experiencer: str | None = None
    modifiers: list[NormalizedModifier] = field(default_factory=list)

    def __init__(
        self,
        *,
        hpo_id: str,
        label: str,
        assertion: AssertionValue | str,
        certainty: str | None = None,
        confidence: float | None = None,
        evidence_text: str | None = None,
        spans: Iterable[NormalizedSpan | Mapping[str, Any]] | None = None,
        chunk_refs: Sequence[int] | int | None = None,
        chunk_ids: Sequence[int] | int | None = None,
        source_mode: str | None = None,
        match_method: str | None = None,
        temporality: str | None = None,
        experiencer: str | None = None,
        modifiers: Iterable[NormalizedModifier | Modifier | Mapping[str, Any]]
        | None = None,
    ) -> None:
        if not hpo_id or not label:
            raise ValueError(
                "NormalizedPhenotypeExportRecord requires hpo_id and label"
            )

        normalized_spans = [
            span
            if isinstance(span, NormalizedSpan)
            else NormalizedSpan.from_legacy_dict(span)
            for span in (spans or ())
        ]
        normalized_modifiers = [
            NormalizedModifier.from_legacy_dict(modifier)
            for modifier in (modifiers or ())
        ]
        resolved_chunk_refs = _normalize_chunk_ids(
            chunk_refs if chunk_refs is not None else chunk_ids
        )
        if not resolved_chunk_refs and normalized_spans:
            span_chunk_refs: list[int] = []
            for span in normalized_spans:
                for chunk_ref in span.chunk_ids:
                    if chunk_ref not in span_chunk_refs:
                        span_chunk_refs.append(chunk_ref)
            resolved_chunk_refs = span_chunk_refs

        resolved_evidence_text = evidence_text
        if resolved_evidence_text is None and normalized_spans:
            resolved_evidence_text = normalized_spans[0].evidence_text

        normalized_confidence: float | None = None
        if confidence is not None:
            raw_confidence = float(confidence)
            if math.isfinite(raw_confidence):
                normalized_confidence = min(1.0, max(0.0, raw_confidence))

        normalized_experiencer = (
            str(experiencer).strip().lower() if experiencer is not None else None
        )
        if normalized_experiencer == "":
            normalized_experiencer = None

        object.__setattr__(self, "hpo_id", str(hpo_id))
        object.__setattr__(self, "label", str(label))
        object.__setattr__(self, "assertion", _normalize_assertion(str(assertion)))
        object.__setattr__(self, "certainty", certainty)
        object.__setattr__(self, "confidence", normalized_confidence)
        object.__setattr__(self, "evidence_text", resolved_evidence_text)
        object.__setattr__(self, "spans", normalized_spans)
        object.__setattr__(self, "chunk_refs", resolved_chunk_refs)
        object.__setattr__(self, "source_mode", source_mode)
        object.__setattr__(self, "match_method", match_method)
        object.__setattr__(self, "temporality", temporality)
        object.__setattr__(self, "experiencer", normalized_experiencer)
        object.__setattr__(self, "modifiers", normalized_modifiers)

    @property
    def chunk_ids(self) -> list[int]:
        return list(self.chunk_refs)

    @classmethod
    def from_legacy_dict(cls, legacy: Mapping[str, Any]) -> Self:
        hpo_id = legacy.get("hpo_id") or legacy.get("id")
        label = legacy.get("label") or legacy.get("name") or legacy.get("term_name")
        if not hpo_id or not label:
            raise ValueError("legacy phenotype input must include hpo_id and label")

        confidence = legacy.get("confidence")
        if confidence is None:
            confidence = legacy.get("score")
        certainty = legacy.get("certainty")

        evidence_text = (
            legacy.get("evidence_text")
            or legacy.get("text")
            or legacy.get("chunk_text")
        )

        raw_spans = legacy.get("spans") or ()
        spans = [
            span
            if isinstance(span, NormalizedSpan)
            else NormalizedSpan.from_legacy_dict(span)
            for span in raw_spans
        ]

        chunk_refs = legacy.get("chunk_refs")
        if chunk_refs is None and "chunk_ids" in legacy:
            chunk_refs = legacy["chunk_ids"]
        if chunk_refs is None and "chunk_idx" in legacy:
            chunk_refs = legacy["chunk_idx"]
        if chunk_refs is None and "chunk_id" in legacy:
            chunk_refs = legacy["chunk_id"]
        if chunk_refs is None and "source_chunk_ids" in legacy:
            chunk_refs = legacy["source_chunk_ids"]

        source_mode = legacy.get("source_mode")
        if source_mode is None:
            source_mode = (
                "chunk"
                if (
                    "chunk_idx" in legacy
                    or "chunk_id" in legacy
                    or "chunk_refs" in legacy
                    or "chunk_ids" in legacy
                    or "chunk_text" in legacy
                )
                else "aggregated"
            )

        match_method = legacy.get("match_method") or "legacy_dict"
        temporality = legacy.get("temporality")
        experiencer = legacy.get("experiencer")
        raw_modifiers = legacy.get("modifiers") or ()

        return cls(
            hpo_id=str(hpo_id),
            label=str(label),
            assertion=_normalize_assertion(_resolve_legacy_assertion(legacy)),
            certainty=str(certainty) if certainty is not None else None,
            confidence=float(confidence) if confidence is not None else None,
            evidence_text=str(evidence_text) if evidence_text is not None else None,
            spans=spans,
            chunk_refs=_normalize_chunk_ids(chunk_refs),
            source_mode=str(source_mode) if source_mode is not None else None,
            match_method=str(match_method) if match_method is not None else None,
            temporality=str(temporality) if temporality else None,
            experiencer=str(experiencer) if experiencer is not None else None,
            modifiers=raw_modifiers,
        )


_HPO_VERSION_CACHE: dict[tuple[str, int, int], str] = {}


def _resolve_hpo_db_file(db_path: Path | str | None = None) -> Path | None:
    from phentrieve.config import DEFAULT_HPO_DB_FILENAME
    from phentrieve.utils import get_default_data_dir

    candidates: list[Path] = []
    if db_path is not None:
        candidates.append(Path(db_path))
    candidates.append(get_default_data_dir() / DEFAULT_HPO_DB_FILENAME)
    candidates.append(Path.cwd() / "data" / DEFAULT_HPO_DB_FILENAME)
    package_root = Path(__file__).resolve().parents[2]
    candidates.append(package_root / "data" / DEFAULT_HPO_DB_FILENAME)

    for candidate in candidates:
        try:
            if candidate and candidate.exists():
                return candidate
        except OSError:
            continue
    return None


def get_cached_hpo_version_from_db(db_path: Path | str | None = None) -> str:
    """Read and cache HPO version from local SQLite DB without protobuf deps.

    Cache entries are keyed by ``(resolved_path, st_mtime_ns, st_size)`` and
    only non-``"unknown"`` versions are cached so transient errors or missing
    metadata never poison subsequent lookups.
    """
    try:
        db_file = _resolve_hpo_db_file(db_path)
        if db_file is None:
            return "unknown"

        stat_result = db_file.stat()
        cache_key = (
            str(db_file.resolve()),
            stat_result.st_mtime_ns,
            stat_result.st_size,
        )
        cached = _HPO_VERSION_CACHE.get(cache_key)
        if cached is not None:
            return cached

        from phentrieve.data_processing.hpo_database import HPODatabase

        with HPODatabase(db_file) as db:
            version = db.get_metadata("hpo_version")

        if version and version != "unknown":
            version_str = str(version)
            _HPO_VERSION_CACHE[cache_key] = version_str
            return version_str
        return "unknown"
    except Exception:
        return "unknown"


__all__ = [
    "AssertionValue",
    "NormalizedModifier",
    "NormalizedPhenotypeExportRecord",
    "NormalizedSpan",
    "get_cached_hpo_version_from_db",
]
