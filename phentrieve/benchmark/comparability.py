"""What makes two extraction benchmark results comparable.

Scores may only be compared when they were computed with the same rules, on the
same documents, against the same gold. Every run stores the fields below in its
summary; ``compare`` and the regression gate refuse a pair that differs in one of
them, or whose files do not record them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from phentrieve.benchmark.data_loader import parse_gold_terms

# Version of the scoring rules. Bump it with every change to how a prediction or
# gold term counts, or to how documents are averaged.
#
# v3: obsolete/alternative gold HPO IDs are mapped to active IDs; a fully processed
#     document without gold terms and predictions scores 1.0 instead of 0.0 in
#     per-document metrics. Predictions with an unrecognized assertion count as
#     UNCERTAIN instead of PRESENT, ``other`` is never scored, relatives' findings
#     count as FAMILY_HISTORY unless they are ruled out. LLM benchmark: plain JSON
#     files are scored as annotated unless ``--dataset`` names a corpus; gold that
#     carries no assertions (also GSC_plus and ID_68) is scored present-only.
# v2: gold IDs scored as written; empty documents score 0.0; the GeneReviews
#     projection applied to every LLM benchmark file by default. Extraction runs of
#     this version did not record a contract.
SCORING_CONTRACT = "phentrieve-scoring-contract/v3"

# summary key -> description used in messages.
_COMPARED_FIELDS: dict[str, str] = {
    "scoring_contract": "scoring contract",
    "scoring_mode": "scoring mode",
    "include_assertions": "assertion scoring (include_assertions)",
    "dataset_sha256": "dataset",
    "num_documents": "document count",
    "gold_sha256": "gold terms after mapping obsolete HPO IDs",
}


def _sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def documents_sha256(documents: Sequence[Mapping[str, Any]]) -> str:
    """Hash document IDs, texts and gold pairs, independent of order and layout."""
    return _sha256(
        sorted(
            [
                str(document["id"]),
                str(document.get("text", "")),
                sorted(set(parse_gold_terms(document.get("gold_hpo_terms", [])))),
            ]
            for document in documents
        )
    )


def gold_sha256(documents: Sequence[Mapping[str, Any]]) -> str:
    """Hash the gold pairs per document that predictions are scored against."""
    return _sha256(
        sorted(
            [
                str(document["id"]),
                sorted(set(parse_gold_terms(document.get("gold_hpo_terms", [])))),
            ]
            for document in documents
        )
    )


def comparability_problems(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    names: tuple[str, str],
) -> list[str]:
    """List why the scores of two runs must not be compared; empty if they may be."""
    problems: list[str] = []
    for key, description in _COMPARED_FIELDS.items():
        missing = [
            name
            for name, fields in zip(names, (first, second), strict=True)
            if fields.get(key) is None
        ]
        if missing:
            problems.append(f"{description}: not recorded in {' and '.join(missing)}")
        elif first[key] != second[key]:
            values = [
                str(value)[:12] if key.endswith("_sha256") else value
                for value in (first[key], second[key])
            ]
            problems.append(
                f"{description}: {names[0]}={values[0]}, {names[1]}={values[1]}"
            )
    for name, fields in zip(names, (first, second), strict=True):
        failed = fields.get("failed_documents")
        if failed:
            problems.append(
                f"failed documents: {failed} in {name}, scored as if nothing was found"
            )
    return problems
