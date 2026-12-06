"""This module provides utilities for creating and handling Phenopackets."""

import datetime
import logging
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from google.protobuf.json_format import MessageToJson
from google.protobuf.timestamp_pb2 import Timestamp
from phenopackets import (
    Evidence,
    ExternalReference,
    Individual,
    MetaData,
    OntologyClass,
    Phenopacket,
    PhenotypicFeature,
    Resource,
    Sex,
    TimeElement,
)

from phentrieve.phenopackets.export_models import (
    NormalizedModifier,
    NormalizedPhenotypeExportRecord,
    get_cached_hpo_version_from_db,
)
from phentrieve.phenopackets.sidecar import (
    build_annotation_sidecar,
    validate_annotation_sidecar,
)

logger = logging.getLogger(__name__)

# Maximum length for input text in metadata (prevent excessive payload size)
_MAX_INPUT_TEXT_LENGTH = 1000
VERIFIED_PHENOPACKET_SCHEMA_VERSION = "2.0"
_SIDECAR_EXTERNAL_REFERENCE_ID = "phentrieve:annotation_sidecar"
_SEVERITY_ROOT = "HP:0012824"
_ONSET_ROOT = "HP:0003674"
_DEFAULT_MODIFIER_SLOT_ROOTS: dict[str, str] = {
    "severity": _SEVERITY_ROOT,
    "onset": _ONSET_ROOT,
}
_NON_PROBAND_EXPERIENCERS = frozenset(
    {"family_history", "family history", "family_member", "other"}
)


def _coerce_rank(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _select_export_records(
    records: list[NormalizedPhenotypeExportRecord],
) -> list[tuple[int, list[NormalizedPhenotypeExportRecord]]]:
    """Pick the records that become phenotypic features (#399).

    Uncertain findings are dropped: a packet feature can only be observed or
    excluded, and a hedged finding is neither. Records of the same HPO term
    collapse into one feature (no per-chunk duplicates, no observed/excluded
    twins): an observed record wins over an excluded one, a non-historical
    over a historical one. Returns ``(index, other_records)`` per feature, in
    first-seen order.
    """
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        if (
            record.assertion not in {"uncertain", "family_history"}
            and record.experiencer not in _NON_PROBAND_EXPERIENCERS
        ):
            groups.setdefault(record.hpo_id, []).append(index)
    selected: list[tuple[int, list[NormalizedPhenotypeExportRecord]]] = []
    for indices in groups.values():
        best = min(
            indices,
            key=lambda i: (
                records[i].assertion == "negated",
                records[i].temporality == "historical",
            ),
        )
        selected.append((best, [records[i] for i in indices if i != best]))
    return selected


def _temporal_note_parts(
    record: NormalizedPhenotypeExportRecord,
    others: list[NormalizedPhenotypeExportRecord],
) -> list[str]:
    """Evidence notes for temporality and collapsed twins of another polarity.

    Phenopacket ``onset``/``resolution`` need an age or date that the
    extraction does not provide, so temporality is carried as a note instead.
    """
    parts = []
    if record.temporality:
        parts.append(f"Temporality: {record.temporality}")
    also = []
    for other in others:
        note: str = other.assertion
        if other.temporality:
            note += f" ({other.temporality})"
        if (other.assertion, other.temporality) != (
            record.assertion,
            record.temporality,
        ) and note not in also:
            also.append(note)
    if also:
        parts.append(f"Also reported: {', '.join(also)}")
    return parts


def _load_ancestors_map_safe() -> Mapping[str, frozenset[str]]:
    """Load the ontology ancestry map lazily, failing safe to an empty map."""
    try:
        from phentrieve.llm.ontology_guard import load_guard_map

        return load_guard_map()
    except Exception as exc:
        logger.debug("Failed to load ontology ancestry map for modifiers: %s", exc)
        return {}


def _classify_modifier_slot(
    term_id: str,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
) -> str:
    """Classify a modifier into a Phenopacket slot ('severity', 'onset', or 'modifier')."""
    resolved_roots = (
        slot_roots if slot_roots is not None else _DEFAULT_MODIFIER_SLOT_ROOTS
    )
    resolved_ancestors = (
        ancestors_map if ancestors_map is not None else _load_ancestors_map_safe()
    )
    term_ancestors = resolved_ancestors.get(term_id, frozenset())
    for slot in ("severity", "onset"):
        root = resolved_roots.get(slot)
        if root and (term_id == root or root in term_ancestors):
            return slot
    return "modifier"


def _merge_collapsed_modifiers(
    record: NormalizedPhenotypeExportRecord,
    others: list[NormalizedPhenotypeExportRecord],
) -> list[NormalizedModifier]:
    """Merge modifiers from collapsed same-polarity records in first-seen order."""
    merged: list[NormalizedModifier] = []
    seen_ids: set[str] = set()
    for candidate in (record, *others):
        if candidate.assertion != record.assertion:
            continue
        for modifier in candidate.modifiers:
            if modifier.term_id not in seen_ids:
                seen_ids.add(modifier.term_id)
                merged.append(modifier)
    return merged


def _build_phenotypic_feature(
    record: NormalizedPhenotypeExportRecord,
    *,
    description_parts: list[str] | None = None,
    modifiers: Sequence[NormalizedModifier] | None = None,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
) -> PhenotypicFeature:
    feature_type = OntologyClass(id=record.hpo_id, label=record.label)
    external_reference = None
    if description_parts:
        external_reference = ExternalReference(
            id="phentrieve",
            description=" | ".join(description_parts),
        )
    evidence = [
        Evidence(
            evidence_code=OntologyClass(
                id="ECO:0007636",
                label="computational evidence used in automatic assertion",
            ),
            reference=external_reference,
        )
    ]
    excluded = record.assertion == "negated"
    feature_kwargs: dict[str, Any] = {
        "type": feature_type,
        "excluded": excluded,
        "evidence": evidence,
    }

    active_modifiers = record.modifiers if modifiers is None else modifiers
    if active_modifiers:
        resolved_ancestors = (
            ancestors_map if ancestors_map is not None else _load_ancestors_map_safe()
        )
        severity: OntologyClass | None = None
        onset: TimeElement | None = None
        other_modifiers: list[OntologyClass] = []
        seen_ids: set[str] = set()
        for modifier in active_modifiers:
            if modifier.term_id in seen_ids:
                continue
            seen_ids.add(modifier.term_id)
            slot = _classify_modifier_slot(
                modifier.term_id,
                resolved_ancestors,
                slot_roots,
            )
            ontology_class = OntologyClass(id=modifier.term_id, label=modifier.label)
            if slot == "severity" and severity is None:
                severity = ontology_class
            elif slot == "onset" and onset is None:
                onset = TimeElement(ontology_class=ontology_class)
            else:
                other_modifiers.append(ontology_class)
        if severity is not None:
            feature_kwargs["severity"] = severity
        if onset is not None:
            feature_kwargs["onset"] = onset
        if other_modifiers:
            feature_kwargs["modifiers"] = other_modifiers

    return PhenotypicFeature(**feature_kwargs)


def _get_hpo_version_from_db(db_path: Path | str | None = None) -> str:
    """Get HPO version from database metadata (cached by path/mtime/size)."""
    return get_cached_hpo_version_from_db(db_path)


def format_as_phenopacket_v2(
    aggregated_results: list[dict[str, Any]] | None = None,
    chunk_results: list[dict[str, Any]] | None = None,
    phentrieve_version: str | None = None,
    embedding_model: str | None = None,
    hpo_version: str | None = None,
    input_text: str | None = None,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
    phenopacket_id: str | None = None,
    subject_id: str | None = None,
    subject_sex: str | None = None,
    created: datetime.datetime | None = None,
) -> str:
    """Format HPO extraction results as a Phenopacket v2 JSON string.

    This function can work with either chunk_results (preferred) or aggregated_results.
    When chunk_results are provided, each chunk's HPO matches are preserved with their
    source text as evidence. When only aggregated_results are provided, the function
    falls back to the simpler format without chunk text evidence.

    Args:
        aggregated_results: A list of dictionaries representing aggregated HPO term
            results. Used as fallback when chunk_results is not provided.
        chunk_results: A list of dictionaries containing chunk-level results with
            matches. Each dict should have 'chunk_idx', 'chunk_text', and 'matches'.
            When provided, this is the preferred data source.
        phentrieve_version: Version of Phentrieve used (e.g., "0.3.0"). If None, retrieved from package.
        embedding_model: Name of embedding model used (e.g., "BAAI/bge-m3").
        hpo_version: Version of HPO used (e.g., "v2025-03-03"). If None, retrieved from database.
        input_text: Original input text/query for provenance tracking in metadata.
        ancestors_map: Optional ontology ancestry map for routing modifier slots.
        slot_roots: Optional mapping of Phenopacket slot names ('severity', 'onset')
            to ontology root IDs.

    Returns:
        A JSON string representing the Phenopacket.
    """
    # Retrieve missing metadata from sources
    if phentrieve_version is None:
        try:
            from phentrieve import __version__

            phentrieve_version = __version__
        except ImportError:
            phentrieve_version = "unknown"

    if hpo_version is None:
        hpo_version = _get_hpo_version_from_db()

    # Use chunk_results if provided, otherwise fall back to aggregated_results
    # Note: Explicit length checks prevent empty lists from taking wrong branch
    if chunk_results is not None and len(chunk_results) > 0:
        return _format_from_chunk_results(
            chunk_results,
            phentrieve_version=phentrieve_version,
            embedding_model=embedding_model,
            hpo_version=hpo_version,
            input_text=input_text,
            ancestors_map=ancestors_map,
            slot_roots=slot_roots,
            phenopacket_id=phenopacket_id,
            subject_id=subject_id,
            subject_sex=subject_sex,
            created=created,
        )
    elif aggregated_results is not None and len(aggregated_results) > 0:
        return _format_from_aggregated_results(
            aggregated_results,
            phentrieve_version=phentrieve_version,
            embedding_model=embedding_model,
            hpo_version=hpo_version,
            input_text=input_text,
            ancestors_map=ancestors_map,
            slot_roots=slot_roots,
            phenopacket_id=phenopacket_id,
            subject_id=subject_id,
            subject_sex=subject_sex,
            created=created,
        )
    else:
        # Return valid empty Phenopacket instead of raw "{}" string
        resolved_id = phenopacket_id or f"phentrieve-phenopacket-{uuid.uuid4()}"
        return _create_phenopacket_json(
            resolved_id,
            [],
            phentrieve_version=phentrieve_version,
            embedding_model=embedding_model,
            hpo_version=hpo_version,
            input_text=input_text,
            subject_id=subject_id,
            subject_sex=subject_sex,
            created=created,
        )


def _build_chunk_phenotypic_features(
    normalized_records: list[NormalizedPhenotypeExportRecord],
    selected_records: list[tuple[int, list[NormalizedPhenotypeExportRecord]]],
    *,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
) -> list[PhenotypicFeature]:
    merged_modifiers_list = [
        _merge_collapsed_modifiers(normalized_records[index], others)
        for index, others in selected_records
    ]
    resolved_ancestors = ancestors_map
    if resolved_ancestors is None and any(merged_modifiers_list):
        resolved_ancestors = _load_ancestors_map_safe()

    phenotypic_features: list[PhenotypicFeature] = []
    for (index, others), merged_modifiers in zip(
        selected_records, merged_modifiers_list, strict=True
    ):
        record = normalized_records[index]
        description_parts = [
            f"Phentrieve retrieval confidence: {(record.confidence or 0.0):.4f}",
        ]
        if record.chunk_refs:
            description_parts.append(f"Chunk: {record.chunk_refs[0] + 1}")
        if record.spans:
            description_parts.append(f"Start: {record.spans[0].start_char}")
            description_parts.append(f"End: {record.spans[0].end_char}")
        if record.assertion:
            description_parts.append(f"Assertion: {record.assertion}")
        description_parts.extend(_temporal_note_parts(record, others))
        if record.evidence_text:
            description_parts.append(f"Source text: {record.evidence_text}")
        phenotypic_features.append(
            _build_phenotypic_feature(
                record,
                description_parts=description_parts,
                modifiers=merged_modifiers,
                ancestors_map=resolved_ancestors,
                slot_roots=slot_roots,
            )
        )
    return phenotypic_features


def _build_aggregated_phenotypic_features(
    sorted_results: list[dict[str, Any]],
    normalized_results: list[NormalizedPhenotypeExportRecord],
    selected_records: list[tuple[int, list[NormalizedPhenotypeExportRecord]]],
    *,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
) -> list[PhenotypicFeature]:
    merged_modifiers_list = [
        _merge_collapsed_modifiers(normalized_results[index], others)
        for index, others in selected_records
    ]
    resolved_ancestors = ancestors_map
    if resolved_ancestors is None and any(merged_modifiers_list):
        resolved_ancestors = _load_ancestors_map_safe()

    phenotypic_features: list[PhenotypicFeature] = []
    for (index, others), merged_modifiers in zip(
        selected_records, merged_modifiers_list, strict=True
    ):
        result = normalized_results[index]
        confidence = result.confidence or 0.0
        rank = sorted_results[index].get("rank", index + 1)

        phenotypic_features.append(
            _build_phenotypic_feature(
                result,
                description_parts=[
                    f"Phentrieve retrieval confidence: {confidence:.4f}, Rank: {rank}",
                    *_temporal_note_parts(result, others),
                ],
                modifiers=merged_modifiers,
                ancestors_map=resolved_ancestors,
                slot_roots=slot_roots,
            )
        )
    return phenotypic_features


def export_phenopacket_bundle(
    *,
    aggregated_results: list[dict[str, Any]] | None = None,
    chunk_results: list[dict[str, Any]] | None = None,
    phentrieve_version: str | None = None,
    embedding_model: str | None = None,
    hpo_version: str | None = None,
    input_text: str | None = None,
    include_annotation_sidecar: bool = False,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
    phenopacket_id: str | None = None,
    subject_id: str | None = None,
    subject_sex: str | None = None,
    created: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Export a strict Phenopacket JSON string and optional annotation sidecar."""
    resolved_phentrieve_version = phentrieve_version
    if resolved_phentrieve_version is None:
        try:
            from phentrieve import __version__

            resolved_phentrieve_version = __version__
        except ImportError:
            resolved_phentrieve_version = "unknown"

    resolved_hpo_version = hpo_version
    if resolved_hpo_version is None:
        resolved_hpo_version = _get_hpo_version_from_db()

    resolved_id = phenopacket_id or f"phentrieve-phenopacket-{uuid.uuid4()}"

    use_chunks = chunk_results is not None and len(chunk_results) > 0
    use_aggregated = (
        not use_chunks
        and aggregated_results is not None
        and len(aggregated_results) > 0
    )

    sorted_aggregated: list[dict[str, Any]] = []
    if use_chunks:
        normalized_records = _normalize_export_records(chunk_results=chunk_results)
    elif use_aggregated:
        sorted_aggregated = sorted(
            aggregated_results or [], key=lambda x: _coerce_rank(x.get("rank", 0))
        )
        normalized_records = _normalize_aggregated_results(sorted_aggregated)
    else:
        normalized_records = []

    selected_records = _select_export_records(normalized_records)

    annotation_sidecar = None
    extra_external_references: list[ExternalReference] | None = None
    if include_annotation_sidecar:
        annotation_sidecar = build_annotation_sidecar(
            phenopacket_id=resolved_id,
            records=[normalized_records[index] for index, _ in selected_records],
            generated_by_version=resolved_phentrieve_version,
        )
        validate_annotation_sidecar(annotation_sidecar)
        extra_external_references = [
            ExternalReference(
                id=_SIDECAR_EXTERNAL_REFERENCE_ID,
                reference=(
                    f"urn:phentrieve:phenotype-annotation-bundle:"
                    f"{annotation_sidecar['schema_version']}:{resolved_id}"
                ),
                description="Linked phenotype annotation sidecar emitted with this Phenopacket bundle.",
            )
        ]

    if use_chunks:
        phenotypic_features = _build_chunk_phenotypic_features(
            normalized_records,
            selected_records,
            ancestors_map=ancestors_map,
            slot_roots=slot_roots,
        )
    elif use_aggregated:
        phenotypic_features = _build_aggregated_phenotypic_features(
            sorted_aggregated,
            normalized_records,
            selected_records,
            ancestors_map=ancestors_map,
            slot_roots=slot_roots,
        )
    else:
        phenotypic_features = []

    phenopacket_json = _create_phenopacket_json(
        resolved_id,
        phenotypic_features,
        phentrieve_version=resolved_phentrieve_version,
        embedding_model=embedding_model,
        hpo_version=resolved_hpo_version,
        input_text=input_text,
        subject_id=subject_id,
        subject_sex=subject_sex,
        created=created,
        extra_external_references=extra_external_references,
    )

    return {
        "phenopacket_json": phenopacket_json,
        "annotation_sidecar": annotation_sidecar,
    }


def _format_from_chunk_results(
    chunk_results: list[dict[str, Any]],
    phentrieve_version: str = "unknown",
    embedding_model: str | None = None,
    hpo_version: str = "unknown",
    input_text: str | None = None,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
    phenopacket_id: str | None = None,
    subject_id: str | None = None,
    subject_sex: str | None = None,
    created: datetime.datetime | None = None,
) -> str:
    """Format phenopacket from chunk-level results with text evidence."""
    resolved_id = phenopacket_id or f"phentrieve-phenopacket-{uuid.uuid4()}"
    normalized_records = _normalize_export_records(chunk_results=chunk_results)
    selected_records = _select_export_records(normalized_records)
    phenotypic_features = _build_chunk_phenotypic_features(
        normalized_records,
        selected_records,
        ancestors_map=ancestors_map,
        slot_roots=slot_roots,
    )

    return _create_phenopacket_json(
        resolved_id,
        phenotypic_features,
        phentrieve_version=phentrieve_version,
        embedding_model=embedding_model,
        hpo_version=hpo_version,
        input_text=input_text,
        subject_id=subject_id,
        subject_sex=subject_sex,
        created=created,
    )


def _format_from_aggregated_results(
    aggregated_results: list[dict[str, Any]],
    phentrieve_version: str = "unknown",
    embedding_model: str | None = None,
    hpo_version: str = "unknown",
    input_text: str | None = None,
    ancestors_map: Mapping[str, frozenset[str]] | None = None,
    slot_roots: Mapping[str, str] | None = None,
    phenopacket_id: str | None = None,
    subject_id: str | None = None,
    subject_sex: str | None = None,
    created: datetime.datetime | None = None,
) -> str:
    """Format phenopacket from aggregated results (legacy/fallback format)."""
    resolved_id = phenopacket_id or f"phentrieve-phenopacket-{uuid.uuid4()}"
    sorted_results = sorted(
        aggregated_results, key=lambda x: _coerce_rank(x.get("rank", 0))
    )
    normalized_results = _normalize_aggregated_results(sorted_results)
    selected_records = _select_export_records(normalized_results)
    phenotypic_features = _build_aggregated_phenotypic_features(
        sorted_results,
        normalized_results,
        selected_records,
        ancestors_map=ancestors_map,
        slot_roots=slot_roots,
    )

    return _create_phenopacket_json(
        resolved_id,
        phenotypic_features,
        phentrieve_version=phentrieve_version,
        embedding_model=embedding_model,
        hpo_version=hpo_version,
        input_text=input_text,
        subject_id=subject_id,
        subject_sex=subject_sex,
        created=created,
    )


def _normalize_aggregated_results(
    aggregated_results: list[dict[str, Any]],
) -> list[NormalizedPhenotypeExportRecord]:
    return [
        NormalizedPhenotypeExportRecord.from_legacy_dict(result)
        for result in aggregated_results
    ]


def _normalize_export_records(
    *,
    aggregated_results: list[dict[str, Any]] | None = None,
    chunk_results: list[dict[str, Any]] | None = None,
) -> list[NormalizedPhenotypeExportRecord]:
    if chunk_results is not None and len(chunk_results) > 0:
        normalized_records: list[NormalizedPhenotypeExportRecord] = []
        for chunk_result in chunk_results:
            chunk_idx = chunk_result.get("chunk_idx", 0)
            chunk_text = chunk_result.get("chunk_text")
            start_char = chunk_result.get("start_char")
            end_char = chunk_result.get("end_char")
            chunk_experiencer = chunk_result.get("experiencer")
            matches = chunk_result.get("matches", [])

            for match in matches:
                normalized_match = dict(match)
                normalized_match.setdefault("hpo_id", normalized_match.get("id"))
                normalized_match.setdefault(
                    "label",
                    normalized_match.get("name") or normalized_match.get("term_name"),
                )
                normalized_match["evidence_text"] = chunk_text
                normalized_match["chunk_refs"] = [chunk_idx]
                if (
                    chunk_experiencer is not None
                    and normalized_match.get("experiencer") is None
                ):
                    normalized_match["experiencer"] = chunk_experiencer
                valid_span = (
                    isinstance(start_char, int)
                    and isinstance(end_char, int)
                    and start_char >= 0
                    and end_char >= start_char
                    and isinstance(chunk_text, str)
                    and bool(chunk_text)
                )
                if valid_span:
                    normalized_match["spans"] = [
                        {
                            "text": chunk_text,
                            "start_char": start_char,
                            "end_char": end_char,
                            "chunk_refs": [chunk_idx],
                        }
                    ]
                normalized_records.append(
                    NormalizedPhenotypeExportRecord.from_legacy_dict(normalized_match)
                )

        return normalized_records

    if aggregated_results is not None and len(aggregated_results) > 0:
        sorted_results = sorted(
            aggregated_results, key=lambda x: _coerce_rank(x.get("rank", 0))
        )
        return _normalize_aggregated_results(sorted_results)

    return []


def _create_phenopacket_json(
    phenopacket_id: str,
    phenotypic_features: list[PhenotypicFeature],
    phentrieve_version: str = "unknown",
    embedding_model: str | None = None,
    hpo_version: str = "unknown",
    input_text: str | None = None,
    subject_id: str | None = None,
    subject_sex: str | None = None,
    created: datetime.datetime | None = None,
    extra_external_references: Sequence[ExternalReference] | None = None,
) -> str:
    """Create the final Phenopacket JSON from components."""
    created_timestamp = Timestamp()
    created_timestamp.FromDatetime(created or datetime.datetime.now(datetime.UTC))

    # Build external references for tool provenance
    external_references = []
    if embedding_model:
        external_references.append(
            ExternalReference(
                id="phentrieve:embedding_model",
                description=embedding_model,
            )
        )
    if input_text:
        # Truncate long input text to prevent excessive payload size
        truncated = (
            input_text
            if len(input_text) <= _MAX_INPUT_TEXT_LENGTH
            else input_text[:_MAX_INPUT_TEXT_LENGTH] + "..."
        )
        external_references.append(
            ExternalReference(
                id="phentrieve:input_text",
                description=truncated,
            )
        )
    if extra_external_references:
        external_references.extend(extra_external_references)

    meta_data = MetaData(
        created=created_timestamp,
        # "phentrieve-core" disambiguates the extraction-library version from the
        # MCP server version (a separate component), which previously looked like a
        # contradictory provenance value (defect L6).
        created_by=f"phentrieve-core {phentrieve_version}",
        external_references=external_references if external_references else None,
        resources=[
            Resource(
                id="hp",
                name="human phenotype ontology",
                url="http://purl.obolibrary.org/obo/hp.owl",
                version=hpo_version,
                namespace_prefix="HP",
                iri_prefix="http://purl.obolibrary.org/obo/HP_",
            ),
            Resource(
                id="eco",
                name="Evidence & Conclusion Ontology",
                url="http://purl.obolibrary.org/obo/eco.owl",
                version="2024-03-28",
                namespace_prefix="ECO",
                iri_prefix="http://purl.obolibrary.org/obo/ECO_",
            ),
        ],
        phenopacket_schema_version=VERIFIED_PHENOPACKET_SCHEMA_VERSION,
    )

    subject: Individual | None = None
    if subject_id and subject_id.strip():
        sex_enum = Sex.UNKNOWN_SEX
        if subject_sex and subject_sex.strip():
            normalized_sex = subject_sex.strip().upper()
            valid_sexes = Sex.keys()
            if normalized_sex not in valid_sexes:
                raise ValueError(
                    f"Invalid subject_sex {subject_sex!r}; expected one of {valid_sexes}"
                )
            sex_enum = Sex.Value(normalized_sex)
        subject = Individual(id=subject_id.strip(), sex=sex_enum)

    # Create Phenopacket
    phenopacket = Phenopacket(
        id=phenopacket_id,
        subject=subject,
        phenotypic_features=phenotypic_features,
        meta_data=meta_data,
    )

    return str(MessageToJson(phenopacket, indent=2))
