"""Run the labelled assertion corpus through chunking, assertion and evidence."""

from __future__ import annotations

import functools

import numpy as np

from phentrieve.config import (
    DEFAULT_ASSERTION_CONFIG,
    get_default_chunk_pipeline_config,
)
from phentrieve.text_processing._hpo_extraction_helpers import build_evidence_map
from phentrieve.text_processing.config_resolver import resolve_chunking_config
from phentrieve.text_processing.pipeline import TextProcessingPipeline
from tests.unit.text_processing.assertion_corpus import (
    EXCLUDED,
    FAMILY,
    FAMILY_EXCLUDED,
    PRESENT,
    Case,
)

MISSING = "missing"


class _NeverSplits:
    """Constant embeddings: the semantic splitter keeps every segment whole."""

    def encode(self, texts, **_kwargs):
        return np.ones((len(texts), 4))


@functools.cache
def corpus_pipeline(language: str, chunking: str = "default") -> TextProcessingPipeline:
    config = (
        get_default_chunk_pipeline_config()
        if chunking == "default"
        else resolve_chunking_config(strategy_name=chunking)
    )
    return TextProcessingPipeline(
        language=language,
        chunking_pipeline_config=config,
        assertion_config=dict(DEFAULT_ASSERTION_CONFIG),
        sbert_model_for_semantic_chunking=_NeverSplits(),  # type: ignore[arg-type]
    )


def finding_statuses(case: Case, chunking: str = "default") -> dict[str, str]:
    """What the pipeline reports for each labelled finding of ``case``."""
    chunks = corpus_pipeline(case.language, chunking).process(
        case.text, include_positions=True
    )
    statuses = {}
    for finding in case.findings:
        label, synonyms = case.terms.get(finding, (finding, ()))
        hits = [
            (idx, chunk)
            for idx, chunk in enumerate(chunks)
            if finding in chunk["text"].lower()
        ]
        if not hits:
            statuses[finding] = MISSING
            continue
        idx, chunk = hits[0]
        details = chunk["assertion_details"]
        evidence = build_evidence_map(
            [
                {
                    "chunk_idx": idx,
                    "chunk_text": chunk["text"],
                    "matches": [
                        {
                            "id": "HP:0000001",
                            "name": label,
                            "score": 0.9,
                            "assertion_status": chunk["status"].value,
                        }
                    ],
                    "negated_scope_texts": details.get("negated_scope_texts") or [],
                }
            ],
            {"HP:0000001": list(synonyms)},
        )
        excluded = evidence["HP:0000001"][0]["status"] in ("negated", "normal")
        if details.get("experiencer"):
            statuses[finding] = FAMILY_EXCLUDED if excluded else FAMILY
        else:
            statuses[finding] = EXCLUDED if excluded else PRESENT
    return statuses
