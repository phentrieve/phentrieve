"""Shared dataset loading helpers for benchmark workflows."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CANONICAL_ASSERTION_MAP: dict[str, str] = {
    "present": "PRESENT",
    "affirmed": "PRESENT",
    "absent": "ABSENT",
    "negated": "ABSENT",
    "uncertain": "UNCERTAIN",
    # A normalcy verdict says the abnormality is not there, so it scores as
    # absent, as in export (assertion_vocab.is_excluded) and the LLM pipeline.
    "normal": "ABSENT",
    "family_history": "FAMILY_HISTORY",
}

ASSERTION_STATUS_MAP = CANONICAL_ASSERTION_MAP
LLM_ASSERTION_TO_BENCHMARK = CANONICAL_ASSERTION_MAP

PHENOBERT_DATASETS: tuple[str, ...] = ("GSC_plus", "ID_68", "GeneReviews")
RAG_HPO_PAPER_DATASETS: tuple[str, ...] = ("CSC", "GSC")
DIRECTORY_BENCHMARK_DATASETS: tuple[str, ...] = (
    "GSC_plus",
    "ID_68",
    "GeneReviews",
    "CSC",
    "GSC",
)
DEFAULT_PHENOBERT_DATASET = "all"
INCOMPLETE_BUNDLED_DATASET = "ID_68"
INCOMPLETE_BUNDLED_DATASET_WARNING = (
    "The ID-68 copy shipped in tests/data/en/phenobert is incomplete (#520): "
    "the converter dropped part of the upstream annotation rows. Do not use it "
    "for reported results."
)
DEFAULT_SIMPLE_ASSERTION = "PRESENT"
BENCHMARK_TEXT_KEYS: tuple[str, ...] = ("text", "input_text")

DATASET_GOLD_ASSERTION_PROJECTION: dict[str, dict[str, str | None]] = {
    "CSC": {
        "PRESENT": "PRESENT",
        "ABSENT": None,
        "UNCERTAIN": None,
        "FAMILY_HISTORY": None,
    },
    "GSC": {
        "PRESENT": "PRESENT",
        "ABSENT": None,
        "UNCERTAIN": None,
        "FAMILY_HISTORY": None,
    },
}


def normalize_benchmark_assertion(value: object | None, *, reject_unknown: bool) -> str:
    """Normalize assertions shared by dataset loading and runtime scoring."""
    if value is None or not str(value).strip():
        return DEFAULT_SIMPLE_ASSERTION
    normalized = str(value).strip().casefold()
    if normalized in CANONICAL_ASSERTION_MAP:
        return CANONICAL_ASSERTION_MAP[normalized]
    if reject_unknown:
        raise ValueError(f"Unknown benchmark assertion: {value!r}")
    # An unrecognized status is not evidence that the finding is present.
    return "UNCERTAIN"


def load_benchmark_data(
    test_path: Path,
    dataset: str = DEFAULT_PHENOBERT_DATASET,
) -> dict[str, Any]:
    """Load benchmark data from a PhenoBERT directory or simple JSON list file.

    Every document has an ``id`` that is unique within the payload; results are
    joined on it.
    """
    if test_path.is_dir():
        payload = load_phenobert_data(test_path, dataset=dataset)
    else:
        payload = load_json_benchmark_data(test_path)
    _require_unique_document_ids(payload["documents"], source=str(test_path))
    return payload


def _require_unique_document_ids(
    documents: list[dict[str, Any]], *, source: str
) -> None:
    ids = [document.get("id") for document in documents]
    if any(document_id is None for document_id in ids):
        raise ValueError(f"Benchmark document without an 'id' in {source}.")
    repeated = sorted(
        document_id
        for document_id, count in Counter(map(str, ids)).items()
        if count > 1
    )
    if repeated:
        raise ValueError(
            f"Duplicate loaded document IDs: {', '.join(repeated)} (in {source})"
        )


def load_phenobert_data(
    base_dir: Path,
    dataset: str = DEFAULT_PHENOBERT_DATASET,
) -> dict[str, Any]:
    """Load converted PhenoBERT benchmark documents from a directory."""
    dataset_dirs = {
        name: base_dir / name / "annotations" for name in DIRECTORY_BENCHMARK_DATASETS
    }

    if dataset != DEFAULT_PHENOBERT_DATASET:
        if dataset not in dataset_dirs:
            raise ValueError(
                "Unknown dataset: "
                f"{dataset}. Available: {list(DIRECTORY_BENCHMARK_DATASETS)}"
            )
        dataset_dirs = {dataset: dataset_dirs[dataset]}

    documents: list[dict[str, Any]] = []
    total_annotations = 0

    for dataset_name, annotations_dir in dataset_dirs.items():
        if not annotations_dir.exists():
            logger.warning("Dataset directory not found: %s", annotations_dir)
            continue

        if dataset_name == INCOMPLETE_BUNDLED_DATASET:
            logger.warning(INCOMPLETE_BUNDLED_DATASET_WARNING)

        for json_file in sorted(annotations_dir.glob("*.json")):
            doc_data = json.loads(json_file.read_text(encoding="utf-8"))
            gold_hpo_terms = _convert_phenobert_annotations(
                doc_data.get("annotations", []),
                dataset_name=dataset_name,
            )
            documents.append(
                {
                    "id": doc_data.get("doc_id", json_file.stem),
                    "text": doc_data.get("full_text", ""),
                    "gold_hpo_terms": gold_hpo_terms,
                    "source_dataset": dataset_name,
                }
            )
            total_annotations += len(gold_hpo_terms)

    if not documents:
        raise ValueError(
            "No benchmark documents found in PhenoBERT directory "
            f"{base_dir} for dataset {dataset!r}."
        )

    return {
        "metadata": {
            "dataset_name": _directory_dataset_name(dataset),
            "source": _directory_dataset_source(dataset),
            "dataset_namespace": _directory_dataset_source(dataset),
            "total_documents": len(documents),
            "total_annotations": total_annotations,
        },
        "documents": documents,
    }


def load_json_benchmark_data(test_file: Path) -> dict[str, Any]:
    """Load benchmark data from a JSON file."""
    data = json.loads(test_file.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return _validate_document_benchmark_payload(data, source_name=test_file.stem)
    if not isinstance(data, list):
        raise ValueError("LLM benchmark datasets must be JSON lists of test cases.")

    documents: list[dict[str, Any]] = []
    total_annotations = 0
    document_ids = _json_list_document_ids(data)

    for index, raw_case in enumerate(data, start=1):
        if not isinstance(raw_case, dict):
            raise ValueError(f"Invalid benchmark case at index {index - 1}.")
        text = _get_case_text(raw_case)
        gold_hpo_terms = _convert_simple_case_annotations(raw_case)
        documents.append(
            {
                "id": document_ids[index - 1],
                "text": text,
                "gold_hpo_terms": gold_hpo_terms,
                "source_dataset": "json_list",
            }
        )
        total_annotations += len(gold_hpo_terms)

    return {
        "metadata": {
            "dataset_name": test_file.stem,
            "source": "json_list",
            "total_documents": len(documents),
            "total_annotations": total_annotations,
        },
        "documents": documents,
    }


def _json_list_document_ids(cases: list[Any]) -> list[str]:
    """Return one unique, reproducible document ID per JSON-list case.

    The free-text ``description`` stays the ID when it is unique. Every case that
    shares its description with another one gets its 1-based position appended, so
    no shared ID silently refers to just one of them.
    """
    names = [
        str((case.get("description") if isinstance(case, dict) else None) or "")
        or f"case_{index}"
        for index, case in enumerate(cases, start=1)
    ]
    counts = Counter(names)
    taken = {name for name, count in counts.items() if count == 1}
    document_ids: list[str] = []
    for index, name in enumerate(names, start=1):
        if counts[name] > 1:
            name = f"{name} [{index}]"
            while name in taken:
                name = f"{name} [{index}]"
            taken.add(name)
        document_ids.append(name)
    return document_ids


def gold_carries_assertions(payload: Any) -> bool:
    """Tell whether the gold of a benchmark file states any assertion.

    Lists of cases with ``expected_hpo_ids``, and documents whose gold terms are
    bare IDs, can only say that a phenotype is present.
    """
    documents = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(documents, list):
        return False
    return any(
        bool(str(term.get("assertion") or "").strip())
        if isinstance(term, dict)
        else isinstance(term, (list, tuple)) and len(term) >= 2
        for document in documents
        if isinstance(document, dict)
        for term in document.get("gold_hpo_terms") or []
    )


def _validate_document_benchmark_payload(
    payload: dict[str, Any],
    *,
    source_name: str,
) -> dict[str, Any]:
    metadata = payload.get("metadata", {})
    documents = payload.get("documents")
    if not isinstance(documents, list):
        raise ValueError("Benchmark JSON objects must contain a 'documents' list.")
    if not documents:
        raise ValueError(
            f"No benchmark documents found in JSON dataset {source_name!r}."
        )

    return {
        "metadata": {
            "dataset_name": metadata.get("dataset_name", source_name),
            "source": metadata.get("source", "json_documents"),
            "total_documents": metadata.get("total_documents", len(documents)),
            "total_annotations": metadata.get("total_annotations", 0),
        },
        "documents": documents,
    }


def canonicalize_gold_ids(
    ids: list[str],
    alias_map: Mapping[str, str],
    active_ids: Collection[str] | None = None,
    root_ids: Collection[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Canonicalize gold HPO IDs using a preloaded alias map (pure, no DB I/O).

    Remaps aliases to their canonical active IDs, deduplicates in order, drops
    explicit ``root_ids`` when provided, and counts IDs missing from ``active_ids``
    without silently discarding them.
    """
    stats = {"remapped": 0, "dropped_root": 0, "missing": 0, "deduped": 0}
    canonical: list[str] = []
    seen: set[str] = set()
    for raw_id in ids:
        term_id = raw_id.strip() if isinstance(raw_id, str) else str(raw_id)
        if not term_id:
            continue
        if term_id in alias_map:
            resolved = alias_map[term_id]
            if resolved != term_id:
                stats["remapped"] += 1
            term_id = resolved
        if root_ids is not None and term_id in root_ids:
            stats["dropped_root"] += 1
            continue
        if active_ids is not None and term_id not in active_ids:
            stats["missing"] += 1
        if term_id in seen:
            stats["deduped"] += 1
            continue
        seen.add(term_id)
        canonical.append(term_id)
    return canonical, stats


@dataclass(frozen=True)
class HPOIdentifierMap:
    """Obsolete/alternative HPO IDs and active terms of the prepared HPO database.

    Empty when no database is available; gold IDs are then scored as written.
    """

    aliases: Mapping[str, str] = field(default_factory=dict)
    active_ids: frozenset[str] | None = None
    hpo_version: str | None = None

    def canonical(self, hpo_id: str) -> str:
        """Return the active ID for ``hpo_id``, or ``hpo_id`` itself if unmapped."""
        return self.aliases.get(hpo_id, hpo_id)


def load_hpo_identifier_map(data_dir: Path | None = None) -> HPOIdentifierMap:
    """Read the identifier map from ``data_dir``, by default the configured one."""
    from phentrieve.config import DEFAULT_HPO_DB_FILENAME
    from phentrieve.data_processing.hpo_database import HPODatabase
    from phentrieve.utils import get_default_data_dir

    db_path = (data_dir or get_default_data_dir()) / DEFAULT_HPO_DB_FILENAME
    if not db_path.is_file():
        logger.warning(
            "No HPO database at %s; obsolete gold HPO IDs are scored as written.",
            db_path,
        )
        return HPOIdentifierMap()
    try:
        with HPODatabase(db_path) as hpo_db:
            identifiers = HPOIdentifierMap(
                aliases=hpo_db.load_alias_map(),
                active_ids=frozenset(hpo_db.get_label_map()) or None,
                hpo_version=hpo_db.get_metadata("hpo_version"),
            )
    except Exception as exc:
        logger.warning(
            "Cannot read HPO IDs from %s; obsolete gold HPO IDs are scored as "
            "written: %s",
            db_path,
            exc,
        )
        return HPOIdentifierMap()
    if not identifiers.aliases:
        logger.warning(
            "The HPO database at %s has no obsolete/alternative HPO IDs, so such gold "
            "IDs are scored as written and cannot be matched. Rebuild it with "
            "'phentrieve data prepare --force%s' or install a data bundle that "
            "contains them.",
            db_path,
            f" --hpo-version {identifiers.hpo_version}"
            if identifiers.hpo_version
            else "",
        )
    return identifiers


def canonicalize_document_gold(
    documents: list[dict[str, Any]],
    identifiers: HPOIdentifierMap,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map obsolete/alternative gold IDs of full-text documents to active IDs.

    Returns new documents, whose remapped terms keep the ID from the dataset under
    ``original_id``, and a summary of what was changed.
    """
    remapped = 0
    missing = 0
    converted: list[dict[str, Any]] = []
    for document in documents:
        terms: list[dict[str, Any]] = []
        raw_terms = document.get("gold_hpo_terms", [])
        for raw_term, (hpo_id, assertion) in zip(
            raw_terms, parse_gold_terms(raw_terms), strict=True
        ):
            term = dict(raw_term) if isinstance(raw_term, dict) else {}
            term["id"] = identifiers.canonical(hpo_id)
            term["assertion"] = assertion
            if term["id"] != hpo_id:
                term["original_id"] = hpo_id
                remapped += 1
            if (
                identifiers.active_ids is not None
                and term["id"] not in identifiers.active_ids
            ):
                missing += 1
            terms.append(term)
        converted.append({**document, "gold_hpo_terms": terms})
    if remapped or missing:
        logger.info(
            "Gold HPO ID canonicalization: remapped=%d, missing_from_active_db=%d",
            remapped,
            missing,
        )
    return converted, {
        # Without aliases nothing can be mapped, even if there is a database.
        "applied": bool(identifiers.aliases),
        "hpo_version": identifiers.hpo_version,
        "remapped": remapped,
        "missing": missing,
    }


def parse_gold_terms(gold_hpo_terms: list[Any]) -> list[tuple[str, str]]:
    """Parse gold HPO terms into ``(hpo_id, assertion)`` tuples."""
    result: list[tuple[str, str]] = []
    for term in gold_hpo_terms:
        if isinstance(term, dict):
            hpo_id = str(term.get("id") or term.get("hpo_id") or "")
            assertion = normalize_benchmark_assertion(
                term.get("assertion"), reject_unknown=True
            )
        elif isinstance(term, (list, tuple)) and len(term) >= 2:
            hpo_id = str(term[0])
            assertion = normalize_benchmark_assertion(term[1], reject_unknown=True)
        else:
            hpo_id = str(term)
            assertion = DEFAULT_SIMPLE_ASSERTION
        result.append((hpo_id, assertion))
    return result


def _convert_phenobert_annotations(
    annotations: list[dict[str, Any]],
    *,
    dataset_name: str | None = None,
) -> list[dict[str, Any]]:
    gold_terms: list[dict[str, Any]] = []
    projection = None
    if dataset_name is not None:
        projection = DATASET_GOLD_ASSERTION_PROJECTION.get(dataset_name)
    for annotation in annotations:
        assertion = normalize_benchmark_assertion(
            annotation.get("assertion_status", "affirmed"), reject_unknown=True
        )
        if projection is not None:
            projected_assertion = projection.get(assertion)
            if projected_assertion is None:
                continue
            assertion = projected_assertion
        gold_terms.append(
            {
                "id": annotation.get("hpo_id", ""),
                "label": annotation.get("label", ""),
                "assertion": assertion,
                "evidence_spans": annotation.get("evidence_spans", []),
            }
        )
    return gold_terms


def _convert_simple_case_annotations(case: dict[str, Any]) -> list[dict[str, Any]]:
    expected_ids = case.get("expected_hpo_ids")
    if not isinstance(expected_ids, list):
        return []
    return [
        {"id": item.strip(), "assertion": DEFAULT_SIMPLE_ASSERTION}
        for item in expected_ids
        if isinstance(item, str) and item.strip()
    ]


def _get_case_text(case: dict[str, Any]) -> str:
    for key in BENCHMARK_TEXT_KEYS:
        value = case.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("Each benchmark case must provide non-empty text.")


def _directory_dataset_source(dataset: str) -> str:
    if dataset in RAG_HPO_PAPER_DATASETS:
        return "rag_hpo_paper"
    return "phenobert"


def _directory_dataset_name(dataset: str) -> str:
    if dataset in RAG_HPO_PAPER_DATASETS:
        return f"rag_hpo_{dataset}"
    return f"phenobert_{dataset}"
