"""Which findings share a phase-2 decision, and which matches skip the LLM."""

from __future__ import annotations

import json
from typing import Any

import pytest

from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.types import LLMExtractionResult, LLMPipelineConfig

pytestmark = pytest.mark.unit


class _Provider:
    """Returns fixed phase-1 findings; ``choose`` answers each mapping item."""

    def __init__(self, phenotypes, choose):
        self.phenotypes = phenotypes
        self.choose = choose
        self.mapping_items: list[dict[str, Any]] = []
        self.mapping_requests = 0
        self.last_usage: dict[str, int] = {}
        self.last_request_count = 1
        self.last_finish_reason = None

    def run_structured_prompt(
        self, *, system_prompt, user_prompt, response_model, max_output_tokens=None
    ):
        if "Phenotypes" in response_model.__name__:
            return response_model.model_validate({"phenotypes": self.phenotypes})
        self.mapping_requests += 1
        payload, _ = json.JSONDecoder().raw_decode(
            user_prompt[user_prompt.index('{"') :]
        )
        items = payload.get("items", [payload])
        self.mapping_items.extend(items)
        if "items" not in payload:
            return response_model.model_validate(
                {"phrase": payload["phrase"], "hpo_id": self.choose(payload)}
            )
        return response_model.model_validate(
            {
                "mappings": [
                    {"item_id": item["item_id"], "hpo_id": self.choose(item)}
                    for item in items
                ]
            }
        )


class _Retriever:
    def __init__(self, candidates_for):
        self.candidates_for = candidates_for
        self.queries: list[str] = []

    def query_batch_hpo_terms(self, *, phrases, language, n_results):
        self.queries.extend(phrases)
        return [
            {
                "candidates": [
                    {
                        "hpo_id": hpo_id,
                        "term_name": label,
                        "score": score,
                        "matched_text": matched_text,
                    }
                    for hpo_id, label, score, matched_text in self.candidates_for(
                        phrase
                    )
                ]
            }
            for phrase in phrases
        ]


def _finding(phrase: str, chunk_id: int, evidence: str, **extra) -> dict[str, Any]:
    return {
        "phrase": phrase,
        "evidence_text": evidence,
        "chunk_ids": [chunk_id],
        "category": "Abnormal",
        "assertion": "present",
        **extra,
    }


def _run(
    *,
    chunks: list[str],
    findings: list[dict[str, Any]],
    choose,
    candidates_for,
    language: str = "en",
) -> tuple[LLMExtractionResult, _Provider, _Retriever]:
    provider = _Provider(findings, choose)
    retriever = _Retriever(candidates_for)
    result = TwoPhaseLLMPipeline(provider, tool_executor=retriever).run(
        text=" ".join(chunks),
        grounded_chunks=[
            {"chunk_id": index, "text": chunk, "start_char": None, "end_char": None}
            for index, chunk in enumerate(chunks, start=1)
        ],
        config=LLMPipelineConfig(model="m", language=language),
    )
    return result, provider, retriever


def _evidence_chunks(result: LLMExtractionResult) -> dict[str, list[int]]:
    return {
        term.term_id: sorted(
            chunk_id
            for record in term.evidence_records
            for chunk_id in record.chunk_ids
        )
        for term in result.terms
    }


def test_parenthesized_site_keeps_two_findings_apart() -> None:
    result, _, retriever = _run(
        chunks=["Cysts (kidney) in 2010.", "Cysts (liver) in 2015."],
        findings=[
            _finding("Cysts (kidney)", 1, "Cysts (kidney)"),
            _finding("Cysts (liver)", 2, "Cysts (liver)"),
        ],
        choose=lambda item: item["candidates"][0]["id"],
        candidates_for=lambda phrase: (
            [("HP:0000107", "Renal cyst", 0.8, None)]
            if "kidney" in phrase
            else [("HP:0001407", "Hepatic cysts", 0.8, None)]
        ),
    )

    assert retriever.queries == ["Cysts (kidney)", "Cysts (liver)"]
    assert _evidence_chunks(result) == {"HP:0000107": [1], "HP:0001407": [2]}


@pytest.mark.parametrize(
    ("chunks", "chunk_ids"),
    [
        # The chunk itself names the domain.
        (["Speech: marked delay", "Gross motor skills: marked delay"], (1, 2)),
        # Only the preceding chunk names it.
        (["Speech", "marked delay", "Gross motor", "marked delay"], (2, 4)),
    ],
)
def test_same_words_in_different_context_are_mapped_separately(
    chunks: list[str], chunk_ids: tuple[int, int]
) -> None:
    def _choose(item: dict[str, Any]) -> str:
        context = item["primary_chunk_text"]
        if ":" not in context:
            context = item["neighbor_chunk_texts"][0]
        return "HP:0000750" if "Speech" in context else "HP:0001270"

    result, provider, retriever = _run(
        chunks=chunks,
        findings=[
            _finding("marked delay", chunk_id, chunks[chunk_id - 1])
            for chunk_id in chunk_ids
        ],
        choose=_choose,
        candidates_for=lambda _phrase: [
            ("HP:0000750", "Delayed speech and language development", 0.8, None),
            ("HP:0001270", "Motor delay", 0.8, None),
        ],
    )

    assert _evidence_chunks(result) == {
        "HP:0000750": [chunk_ids[0]],
        "HP:0001270": [chunk_ids[1]],
    }
    # The extra item costs no extra request, and retrieval is still shared.
    assert provider.mapping_requests == 1
    assert retriever.queries == ["marked delay"]


def test_same_phrase_and_context_still_share_one_mapping_item() -> None:
    chunk = "Frequent falls at home, frequent  Falls at school."
    result, provider, retriever = _run(
        chunks=[chunk],
        findings=[
            _finding("Frequent falls", 1, "Frequent falls at home"),
            _finding("frequent  Falls", 1, "frequent  Falls at school"),
        ],
        choose=lambda _item: "HP:0002359",
        candidates_for=lambda _phrase: [("HP:0002359", "Recurrent falls", 0.8, None)],
    )

    assert retriever.queries == ["Frequent falls"]
    assert len(provider.mapping_items) == 1
    assert _evidence_chunks(result) == {"HP:0002359": [1, 1]}
