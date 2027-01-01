"""Full-text service: who a finding belongs to, which encoder is used, cancelling."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from phentrieve.llm.pipeline_retry import LLMRequestCancelledError
from phentrieve.llm.types import LLMExtractionResult, LLMMeta
from phentrieve.retrieval.adaptive_rechunker import AdaptiveRechunkingConfig
from phentrieve.text_processing import full_text_service
from phentrieve.text_processing.full_text_service import (
    LLMCancelToken,
    run_llm_backend,
    run_standard_backend,
)
from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

pytestmark = pytest.mark.unit

FINDINGS = {
    "seizures": ("HP:0001250", "Seizure"),
    "short stature": ("HP:0004322", "Short stature"),
    "diabetes": ("HP:0000819", "Diabetes mellitus"),
}


def _raw(text: str) -> dict[str, Any]:
    """Good scores for one sentence, poor ones for several findings at once."""
    hits = [term for word, term in FINDINGS.items() if word in text.lower()]
    score = 0.9 if text.count(".") <= 1 else 0.5
    scores = [score - 0.01 * i for i in range(len(hits))]
    return {
        "ids": [[hpo_id for hpo_id, _ in hits]],
        "metadatas": [[{"hpo_id": hpo_id, "label": label} for hpo_id, label in hits]],
        "documents": [[label for _, label in hits]],
        "similarities": [scores],
        "distances": [[1 - s for s in scores]],
    }


class _Retriever:
    def __init__(self, on_batch: Any = None) -> None:
        self.batches: list[list[str]] = []
        self._on_batch = on_batch

    def detect_index_type(self) -> str:
        return "single_vector"

    def query_batch(self, texts: list[str], **_: Any) -> list[dict[str, Any]]:
        self.batches.append(list(texts))
        if self._on_batch is not None:
            self._on_batch(len(self.batches))
        return [_raw(text) for text in texts]


class _Pipeline:
    def __init__(self, chunks: list[dict[str, Any]], on_process: Any = None) -> None:
        self._chunks = chunks
        self._on_process = on_process

    def process(self, text: str, **_: Any) -> list[dict[str, Any]]:
        if self._on_process is not None:
            self._on_process()
        return self._chunks


def _chunk(text: str, experiencer: str | None = None) -> dict[str, Any]:
    return {
        "text": text,
        "status": "affirmed",
        "assertion_details": {"experiencer": experiencer} if experiencer else {},
        "source_indices": {"processing_stages": []},
        "start_char": 0,
        "end_char": len(text),
    }


def _run(
    chunks: list[dict[str, Any]],
    *,
    adaptive: bool = False,
    retriever: _Retriever | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return run_standard_backend(
        text=" ".join(chunk["text"] for chunk in chunks),
        language="en",
        text_pipeline=kwargs.pop("text_pipeline", None) or _Pipeline(chunks),
        retriever=retriever or _Retriever(),
        chunk_retrieval_threshold=0.4,
        min_confidence_for_aggregated=0.4,
        adaptive_rechunking=AdaptiveRechunkingConfig(enabled=adaptive),
        **kwargs,
    )


def _ids(terms: list[dict[str, Any]]) -> set[str]:
    return {term["id"] for term in terms}


PATIENT = "Recurrent seizures since early childhood. Severe short stature was noted."
MOTHER = "Mother had recurrent seizures in childhood. Her sister developed diabetes."


# --- adaptive rechunking ---------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_findings_of_relatives_stay_out_of_the_patients_terms(adaptive: bool) -> None:
    chunks = [_chunk("Short stature was noted."), _chunk(MOTHER, FAMILY_EXPERIENCER)]
    result = _run(chunks, adaptive=adaptive)

    assert _ids(result["aggregated_hpo_terms"]) == {"HP:0004322"}
    family = result["family_history_findings"]
    assert _ids(family) == {"HP:0001250", "HP:0000819"}
    assert {term["experiencer"] for term in family} == {FAMILY_EXPERIENCER}
    if adaptive:  # the mother's chunk really was split
        assert result["meta"]["adaptive_rechunking"]["subdivided_count"] == 1
        assert len(result["processed_chunks"]) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Recurrent seizures since early childhood. Short stature.",
        "Short stature. Recurrent seizures since early childhood.",
        PATIENT,
    ],
)
def test_adaptive_rechunking_keeps_findings_of_short_sentences(text: str) -> None:
    plain = _run([_chunk(text)])
    adaptive = _run([_chunk(text)], adaptive=True)
    assert _ids(plain["aggregated_hpo_terms"]) == {"HP:0001250", "HP:0004322"}
    assert _ids(adaptive["aggregated_hpo_terms"]) == _ids(plain["aggregated_hpo_terms"])


def test_adaptive_rechunking_without_poor_chunks_changes_no_term() -> None:
    chunks = [_chunk("Recurrent seizures."), _chunk("Short stature.")]
    assert (
        _run(chunks, adaptive=True)["aggregated_hpo_terms"]
        == _run(chunks)["aggregated_hpo_terms"]
    )


# --- experiencer on chunk matches ------------------------------------------


def test_standard_chunk_matches_name_a_known_experiencer() -> None:
    result = _run(
        [
            _chunk("Recurrent seizures."),
            _chunk("Mother has diabetes.", FAMILY_EXPERIENCER),
            _chunk("Short stature.", "proband"),
        ]
    )
    unmarked, family, patient = (c["hpo_matches"] for c in result["processed_chunks"])
    assert [match["experiencer"] for match in family] == [FAMILY_EXPERIENCER]
    assert [match["experiencer"] for match in patient] == ["proband"]
    # Nothing was detected here, so nothing is claimed.
    assert unmarked and all("experiencer" not in match for match in unmarked)


def test_llm_chunk_matches_name_the_experiencer() -> None:
    chunks = [{"chunk_id": 1, "text": "Seizures."}]
    terms = [
        {"id": "HP:1", "source_chunk_ids": [1], "experiencer": experiencer}
        for experiencer in ("proband", "family_history", "other", None)
    ]
    adapted = full_text_service._adapt_llm_processed_chunks(chunks, terms)
    assert [match.get("experiencer") for match in adapted[0]["hpo_matches"]] == [
        "proband",
        "family_history",
        "other",
        None,
    ]
    assert "experiencer" not in adapted[0]["hpo_matches"][-1]


# --- encoder choice --------------------------------------------------------


@pytest.mark.parametrize("own_pipeline", [False, True])
def test_queries_use_the_retrieval_model_not_the_chunking_model(
    mocker, own_pipeline: bool
) -> None:
    chunking_model, retrieval_model = object(), object()
    load = mocker.patch(
        "phentrieve.embeddings.load_embedding_model", return_value=retrieval_model
    )
    mocker.patch(
        "phentrieve.text_processing.pipeline.TextProcessingPipeline",
        return_value=_Pipeline([]),
    )
    from_model_name = mocker.patch(
        "phentrieve.retrieval.dense_retriever.DenseRetriever.from_model_name",
        return_value=_Retriever(),
    )
    run_standard_backend(
        text="Seizures.",
        text_pipeline=_Pipeline([]) if own_pipeline else None,
        sbert_model_for_semantic_chunking=chunking_model,
        retrieval_model_name="some/model",
    )
    load.assert_called_once_with("some/model")
    assert from_model_name.call_args.kwargs["model"] is retrieval_model
    assert from_model_name.call_args.kwargs["model_name"] == "some/model"


# --- cancellation ----------------------------------------------------------


def _many_chunks(n: int) -> list[dict[str, Any]]:
    return [_chunk(f"Patient {i} has seizures.") for i in range(n)]


def test_cancelled_before_start_does_nothing(mocker) -> None:
    event = threading.Event()
    event.set()
    load = mocker.patch("phentrieve.embeddings.load_embedding_model")
    with pytest.raises(LLMRequestCancelledError):
        run_standard_backend(text="Seizures.", cancel_event=event)
    load.assert_not_called()


def test_cancelled_while_chunking_queries_nothing() -> None:
    event = threading.Event()
    chunks, retriever = _many_chunks(2), _Retriever()
    with pytest.raises(LLMRequestCancelledError):
        _run(
            chunks,
            retriever=retriever,
            text_pipeline=_Pipeline(chunks, on_process=event.set),
            cancel_event=event,
        )
    assert retriever.batches == []


def test_cancelled_between_chunk_batches_stops_querying() -> None:
    event = threading.Event()
    retriever = _Retriever(on_batch=lambda n: event.set() if n == 2 else None)
    with pytest.raises(LLMRequestCancelledError):
        _run(
            _many_chunks(full_text_service.CANCEL_CHECK_CHUNKS * 4),
            retriever=retriever,
            cancel_event=event,
        )
    assert len(retriever.batches) == 2


def test_cancelled_during_last_batch_raises_instead_of_returning() -> None:
    event = threading.Event()
    with pytest.raises(LLMRequestCancelledError):
        _run(
            _many_chunks(2),
            retriever=_Retriever(on_batch=lambda _: event.set()),
            cancel_event=event,
        )


def test_cancelled_inside_adaptive_rechunking_stops_querying_children() -> None:
    event = threading.Event()
    # Batch 1 is the first pass, batch 2 the first children.
    chunks = [_chunk(PATIENT) for _ in range(full_text_service.CANCEL_CHECK_CHUNKS)]
    retriever = _Retriever(on_batch=lambda n: event.set() if n == 2 else None)
    with pytest.raises(LLMRequestCancelledError):
        _run(chunks, adaptive=True, retriever=retriever, cancel_event=event)
    assert len(retriever.batches) == 2


@pytest.mark.parametrize("adaptive", [False, True])
def test_unset_cancel_event_does_not_change_the_result(adaptive: bool) -> None:
    chunks = [
        *_many_chunks(full_text_service.CANCEL_CHECK_CHUNKS + 5),
        _chunk(PATIENT),
        _chunk(MOTHER, FAMILY_EXPERIENCER),
    ]
    retriever = _Retriever()
    expected = _run(chunks, adaptive=adaptive)
    assert _run(chunks, adaptive=adaptive, cancel_event=None) == expected
    assert (
        _run(
            chunks,
            adaptive=adaptive,
            retriever=retriever,
            cancel_event=threading.Event(),
        )
        == expected
    )
    assert max(map(len, retriever.batches)) <= full_text_service.CANCEL_CHECK_CHUNKS


def _llm_run(mocker, provider: Any, **kwargs: Any) -> Any:
    pipeline = mocker.Mock()
    pipeline.run.return_value = LLMExtractionResult(
        terms=[], meta=LLMMeta(llm_model="m", llm_mode="two_phase")
    )
    return run_llm_backend(
        text="Seizures.",
        llm_model="m",
        llm_internal_mode="whole_document_legacy",
        provider_factory=lambda **_: provider,
        pipeline_factory=mocker.Mock(return_value=pipeline),
        **kwargs,
    )


def test_llm_provider_receives_the_cancel_event(mocker) -> None:
    provider = mocker.Mock()
    token = LLMCancelToken()
    _llm_run(mocker, provider, cancel_event=token)
    assert provider.cancel_event is token


def test_llm_provider_without_settable_cancel_event_still_runs(mocker) -> None:
    class _Provider:
        def run_structured_prompt(self) -> None:
            pass

        @property
        def cancel_event(self) -> None:
            return None

    assert _llm_run(mocker, _Provider(), cancel_event=LLMCancelToken())
