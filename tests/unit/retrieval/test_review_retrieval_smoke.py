"""Smoke tests for technical review fixes across retrieval, embeddings, indexing, and export."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from phentrieve.config import (
    DEFAULT_COMPONENT_WEIGHTS as CONFIG_WEIGHTS,
)
from phentrieve.config import (
    MULTI_VECTOR_RESULT_MULTIPLIER,
)
from phentrieve.embeddings import clear_model_registry, load_embedding_model
from phentrieve.indexing.chromadb_indexer import _resolve_model_dimension
from phentrieve.phenopackets.ontospan_export import _declared_matches_slice
from phentrieve.retrieval import aggregation, query_orchestrator
from phentrieve.retrieval.adaptive_rechunker import (
    AdaptiveRechunkingConfig,
    run_adaptive_rechunking,
    subdivide_parent_chunk,
)
from phentrieve.retrieval.aggregation import (
    AggregationStrategy,
    aggregate_multi_vector_results,
    validate_custom_formula,
)
from phentrieve.retrieval.dense_retriever import MAX_EXACT_SUBTREE_IDS, DenseRetriever
from phentrieve.retrieval.model_policy import lookup_release_model_spec
from phentrieve.retrieval.text_attribution import (
    _compile_phrase_pattern,
    get_text_attributions,
)
from phentrieve.text_processing._hpo_extraction_helpers import (
    _find_negated_scope_spans,
    aggregate_and_rank,
    load_term_details,
)
from phentrieve.text_processing.assertion_detection import (
    AssertionStatus,
    KeywordAssertionDetector,
)
from phentrieve.text_processing.hpo_extraction_orchestrator import (
    _NON_PHENOTYPE_OVERFETCH,
    _merge_query_results,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 1. F-08 + F-23: text_attribution.py
# ---------------------------------------------------------------------------


def test_text_attribution_word_boundaries_and_cache() -> None:
    assert (
        get_text_attributions("Patient has heart murmur and hearing loss", "ear") == []
    )
    spans = get_text_attributions(
        "Patient has ear pain and (+) sign", "ear", ["(+) sign"]
    )
    matched = [s["matched_text_in_chunk"] for s in spans]
    assert matched == ["(+) sign", "ear"]
    assert _compile_phrase_pattern("ear") is _compile_phrase_pattern("ear")


def test_text_attribution_multispace_and_greek_micro_casefold() -> None:
    spans = get_text_attributions(
        "Dose was 5 \u039cg with chronic   kidney\tdisease",
        "  chronic   kidney\tdisease  ",
        ["\u00b5g"],
    )
    matched = [s["matched_text_in_chunk"] for s in spans]
    assert "chronic   kidney\tdisease" in matched
    assert "\u039cg" in matched


# ---------------------------------------------------------------------------
# 2. F-11(a,b) + F-31(a): _hpo_extraction_helpers.py
# ---------------------------------------------------------------------------


def test_find_negated_scope_spans_turkish_i_boundaries_and_fallback() -> None:
    # Turkish capital I with dot expands under .lower() from len 1 to len 2.
    chunk = "\u0130stanbul heart check: no ear infection, no ear pain"
    spans = _find_negated_scope_spans(chunk, ["ear"])
    assert [chunk[s:e] for s, e in spans] == ["ear", "ear"]

    # Punctuation-mismatched phrase falls back to longest content word (> 1 char).
    fallback_spans = _find_negated_scope_spans(
        "No severe a regression observed", ["a, regression!"]
    )
    assert ["No severe a regression observed"[s:e] for s, e in fallback_spans] == [
        "regression"
    ]


def test_aggregate_and_rank_deterministic_status_tiebreak() -> None:
    # Reversed insertion orders must yield identical winning status ("affirmed").
    ev_a = [
        {"score": 0.9, "chunk_idx": 0, "text": "a", "status": "negated", "name": "T"},
        {"score": 0.8, "chunk_idx": 1, "text": "b", "status": "affirmed", "name": "T"},
    ]
    ev_b = list(reversed(ev_a))
    res_a = aggregate_and_rank({"HP:0001": ev_a}, 0.0, {}, {}, False)
    res_b = aggregate_and_rank({"HP:0001": ev_b}, 0.0, {}, {}, False)
    assert res_a[0]["assertion_status"] == "affirmed"
    assert res_b[0]["assertion_status"] == "affirmed"

    # uncertain beats negated on tie
    ev_unc = [
        {"score": 0.9, "chunk_idx": 0, "text": "a", "status": "negated", "name": "T"},
        {"score": 0.8, "chunk_idx": 1, "text": "b", "status": "uncertain", "name": "T"},
    ]
    res_unc = aggregate_and_rank({"HP:0002": ev_unc}, 0.0, {}, {}, False)
    assert res_unc[0]["assertion_status"] == "uncertain"


def test_load_term_details_uses_shared_database(tmp_path: Path) -> None:
    db_file = tmp_path / "hpo_data.db"
    db_file.write_bytes(b"")
    fake_db = MagicMock()
    fake_db.get_terms_by_ids.return_value = {
        "HP:0001": {"synonyms": ["S1"], "definition": "Def"}
    }
    fake_shared = MagicMock()
    fake_shared.acquire.return_value.__enter__.return_value = fake_db
    with (
        patch(
            "phentrieve.text_processing._hpo_extraction_helpers.resolve_data_path",
            return_value=tmp_path,
        ),
        patch(
            "phentrieve.text_processing._hpo_extraction_helpers.get_shared_database",
            fake_shared,
        ),
    ):
        syns, defs = load_term_details({"HP:0001"}, include_details=True)

    fake_shared.acquire.assert_called_once_with(str(db_file))
    assert syns == {"HP:0001": ["S1"]}
    assert defs == {"HP:0001": "Def"}


# ---------------------------------------------------------------------------
# 3. F-30(a): hpo_extraction_orchestrator.py
# ---------------------------------------------------------------------------


def test_merge_query_results_keeps_keys_present_only_in_second() -> None:
    first = {"metadatas": [[]], "similarities": [[]]}
    second = {
        "ids": [["HP:0001"]],
        "documents": [["Seizure"]],
        "metadatas": [[{"id": "HP:0001", "label": "Seizure"}]],
        "distances": [[0.1]],
        "similarities": [[0.9]],
    }
    merged = _merge_query_results(first, second, n_results=5)
    assert merged["ids"] == [["HP:0001"]]
    assert merged["documents"] == [["Seizure"]]
    assert merged["distances"] == [[0.1]]


# ---------------------------------------------------------------------------
# 4. F-03 + F-20(a) + F-30(b2): adaptive_rechunker.py
# ---------------------------------------------------------------------------


def test_subdivide_parent_chunk_monotonic_and_unlocated_spans() -> None:
    cfg = AdaptiveRechunkingConfig(
        enabled=True,
        max_sentences_per_subchunk=1,
        overlap_sentences=0,
        min_chunk_chars=3,
    )
    # Repeated sentence: second window gets distinct forward span, not index 0.
    parent = {
        "text": "Repeat one. Middle two. Repeat one.",
        "start_char": 10,
        "end_char": 45,
        "status": "affirmed",
    }
    children = subdivide_parent_chunk(parent, "en", cfg, depth=1)
    assert (
        len(children) == 2
    )  # "Repeat one." deduplicated by seen_texts; check forward span
    assert children[0]["start_char"] == 10
    assert children[1]["start_char"] == 10 + parent["text"].index("Middle two.")

    # None start_char must not raise TypeError.
    none_parent = {
        "text": "First sentence here. Second sentence here.",
        "start_char": None,
        "end_char": None,
    }
    none_children = subdivide_parent_chunk(none_parent, "en", cfg, depth=1)
    assert len(none_children) == 2
    assert all(c["start_char"] is None and c["end_char"] is None for c in none_children)

    # Unlocated (-1) must remain -1 instead of shifting to fake positive offsets.
    unloc_parent = {
        "text": "First sentence here. Second sentence here.",
        "start_char": -1,
        "end_char": -1,
    }
    unloc_children = subdivide_parent_chunk(unloc_parent, "en", cfg, depth=1)
    assert len(unloc_children) == 2
    assert all(c["start_char"] == -1 and c["end_char"] == -1 for c in unloc_children)


def test_run_adaptive_rechunking_enum_status_overfetch_and_top_term_per_chunk() -> None:
    parent = {
        "text": "No seizures noted. No ataxia noted.",
        "status": AssertionStatus.NEGATED,
        "start_char": 0,
        "end_char": 35,
        "source_indices": {"processing_stages": ["sentence"]},
    }
    raw_parent = {
        "ids": [["HP:0001"]],
        "metadatas": [[{"id": "HP:0001", "label": "Seizure"}]],
        "similarities": [[0.4]],
        "distances": [[0.6]],
        "documents": [["Seizure"]],
    }
    raw_child = {
        "ids": [["HP:0001250", "HP:0001251"]],
        "metadatas": [
            [
                {"id": "HP:0001250", "label": "Seizure"},
                {"id": "HP:0001251", "label": "Ataxia"},
            ]
        ],
        "similarities": [[0.92, 0.85]],
        "distances": [[0.08, 0.15]],
        "documents": [["Seizure", "Ataxia"]],
    }
    retriever = MagicMock()
    retriever.detect_index_type.return_value = "single_vector"
    retriever.query_batch.return_value = [raw_child, raw_child]

    cfg = AdaptiveRechunkingConfig(
        enabled=True,
        max_depth=1,
        max_sentences_per_subchunk=1,
        overlap_sentences=0,
        min_chunk_chars=5,
    )
    out = run_adaptive_rechunking(
        processed_chunks=[parent],
        chunk_results=[{"chunk_idx": 0, "chunk_text": parent["text"], "matches": []}],
        raw_query_results=[raw_parent],
        retriever=retriever,
        language="en",
        config=cfg,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        min_confidence_for_aggregated=0.0,
        include_details=False,
        top_term_per_chunk=True,
    )

    assert (
        retriever.query_batch.call_args.kwargs["n_results"]
        == 5 + _NON_PHENOTYPE_OVERFETCH
    )
    assert all(len(c["matches"]) == 1 for c in out.chunk_results)
    assert out.aggregated_results[0]["assertion_status"] == "negated"


# ---------------------------------------------------------------------------
# 5. F-12(b,c,d) + F-32(e): aggregation.py
# ---------------------------------------------------------------------------


def test_aggregation_shared_weights_allowed_components_and_formula_validation() -> None:
    assert aggregation.DEFAULT_COMPONENT_WEIGHTS is CONFIG_WEIGHTS

    results = {
        "ids": [["HP:0001__label__0", "HP:0001__definition__0"]],
        "metadatas": [
            [
                {"hpo_id": "HP:0001", "component": "label", "label": "Seizure"},
                {"hpo_id": "HP:0001", "component": "definition", "label": "Seizure"},
            ]
        ],
        "similarities": [[0.75, 0.99]],
    }
    res_label = aggregate_multi_vector_results(
        results, strategy=AggregationStrategy.LABEL_ONLY
    )
    assert res_label[0]["matched_component"] == "label"
    assert res_label[0]["similarity"] == pytest.approx(0.75)

    res_ls = aggregate_multi_vector_results(
        results, strategy=AggregationStrategy.LABEL_SYNONYMS_MAX
    )
    assert res_ls[0]["matched_component"] == "label"

    validate_custom_formula("0.5 * label + 0.3 * max(synonyms) + 0.2 * definition")
    for bad in (
        "label / 0",
        "label / definition",
        "1 / label",
        "1e308 * 1e308",
        "1e400",
    ):
        with pytest.raises(ValueError):
            validate_custom_formula(bad)


# ---------------------------------------------------------------------------
# 6. F-12(a,d) + F-18(a,b) + F-24 + F-31(b): dense_retriever.py
# ---------------------------------------------------------------------------


def test_dense_retriever_space_warning_max_seq_warning_and_label_only_filter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_model = MagicMock()
    fake_model.max_seq_length = 4
    fake_model.parameters.side_effect = lambda: iter(
        [SimpleNamespace(device=SimpleNamespace(type="cpu", index=None))]
    )
    fake_model.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)

    fake_collection = MagicMock()
    fake_collection.metadata = {"hnsw:space": "l2", "index_type": "multi_vector"}
    fake_collection.query.return_value = {
        "ids": [["HP:0001__label__0"]],
        "documents": [["Seizure"]],
        "metadatas": [
            [{"hpo_id": "HP:0001", "component": "label", "label": "Seizure"}]
        ],
        "distances": [[0.1]],
    }

    with caplog.at_level(logging.WARNING):
        retriever = DenseRetriever(fake_model, fake_collection)
        assert any(
            "hnsw:space" in r.message or "distance space" in r.message
            for r in caplog.records
        )

        caplog.clear()
        retriever.query_multi_vector(
            "one two three four five six",
            n_results=3,
            aggregation_strategy=AggregationStrategy.LABEL_ONLY,
        )
        assert any("max_seq_length" in r.message for r in caplog.records)

    label_call = fake_collection.query.call_args.kwargs
    # Avoid pushing `where={"component": "label"}` to ChromaDB 1.5.x (13-32x slower).
    assert "where" not in label_call
    assert label_call["n_results"] == 3 * MULTI_VECTOR_RESULT_MULTIPLIER * 3
    assert label_call["include"] == ["metadatas", "distances"]

    fake_collection.query.reset_mock()
    retriever.query_multi_vector(
        "short",
        n_results=3,
        aggregation_strategy=AggregationStrategy.LABEL_SYNONYMS_MAX,
    )
    ls_call = fake_collection.query.call_args.kwargs
    assert "where" not in ls_call
    assert ls_call["n_results"] == 3 * MULTI_VECTOR_RESULT_MULTIPLIER * 3
    assert ls_call["include"] == ["metadatas", "distances"]


def test_dense_retriever_connect_collection_and_large_subtree_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_collection = MagicMock()
    fake_collection.metadata = {"hnsw:space": "cosine"}
    with patch(
        "phentrieve.retrieval.dense_retriever.connect_to_chroma",
        return_value=fake_collection,
    ):
        connected = DenseRetriever.connect_collection("test-model", index_dir=tmp_path)
        assert connected == (fake_collection, tmp_path)

    fake_model = MagicMock()
    fake_model.max_seq_length = 256
    fake_model.parameters.side_effect = lambda: iter(
        [SimpleNamespace(device=SimpleNamespace(type="cpu", index=None))]
    )
    fake_model.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
    fake_collection.query.return_value = {
        "ids": [["HP:0000001", "HP:9999999"]],
        "documents": [["Kept", "Dropped"]],
        "metadatas": [
            [
                {"hpo_id": "HP:0000001", "label": "Kept"},
                {"hpo_id": "HP:9999999", "label": "Dropped"},
            ]
        ],
        "distances": [[0.1, 0.05]],
    }
    retriever = DenseRetriever(fake_model, fake_collection)
    large_allowed = {f"HP:{i:07d}" for i in range(MAX_EXACT_SUBTREE_IDS + 5)}

    with caplog.at_level(logging.WARNING):
        res = retriever.query_batch(
            ["seizure"], n_results=2, allowed_term_ids=large_allowed
        )

    fake_collection.get.assert_not_called()
    assert res[0]["ids"] == [["HP:0000001"]]
    assert any("MAX_EXACT_SUBTREE_IDS" in r.message for r in caplog.records)

    # Multi-vector large-subtree fallback scales overfetch with n_results and forwards where.
    fake_collection.metadata = {"hnsw:space": "cosine", "index_type": "multi_vector"}
    fake_collection.query.reset_mock()
    fake_collection.query.return_value = {
        "ids": [["HP:0000001__label__0"]],
        "documents": [["Kept"]],
        "metadatas": [
            [{"hpo_id": "HP:0000001", "component": "label", "label": "Kept"}]
        ],
        "distances": [[0.1]],
    }
    mv_res = retriever.query_multi_vector(
        "seizure",
        n_results=25,
        aggregation_strategy=AggregationStrategy.LABEL_ONLY,
        allowed_term_ids=large_allowed,
    )
    assert mv_res[0]["hpo_id"] == "HP:0000001"
    mv_call = fake_collection.query.call_args.kwargs
    assert "where" not in mv_call
    assert mv_call["n_results"] >= 25 * 3


# ---------------------------------------------------------------------------
# 7 & 8. F-18(d) + F-20(c) + F-31(c): model_policy.py & query_orchestrator.py
# ---------------------------------------------------------------------------


def test_lookup_release_model_spec_and_sentence_mode_per_sentence_assertion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = lookup_release_model_spec("FremyCompany/BioLORD-2023-M")
    assert spec is not None and len(spec.revision) == 40
    assert lookup_release_model_spec("custom/unlisted-model") is None

    captured_load: dict[str, object] = {}
    fake_retriever = MagicMock()
    fake_retriever.collection.count.return_value = 10
    fake_retriever.query_batch.return_value = [
        {
            "ids": [["HP:0001250"]],
            "metadatas": [[{"hpo_id": "HP:0001250", "label": "Seizure"}]],
            "distances": [[0.1]],
            "documents": [["Seizure"]],
        },
        {
            "ids": [["HP:0001251"]],
            "metadatas": [[{"hpo_id": "HP:0001251", "label": "Ataxia"}]],
            "distances": [[0.1]],
            "documents": [["Ataxia"]],
        },
    ]

    monkeypatch.setattr(
        query_orchestrator,
        "load_embedding_model",
        lambda **kwargs: captured_load.update(kwargs) or object(),
    )
    monkeypatch.setattr(
        query_orchestrator.DenseRetriever,
        "from_model_name",
        lambda **_kwargs: fake_retriever,
    )

    results = query_orchestrator.orchestrate_query(
        query_text="Patient has seizures. No ataxia.",
        model_name="FremyCompany/BioLORD-2023-M",
        sentence_mode=True,
        similarity_threshold=0.1,
        device_override="cpu",
        output_func=lambda _msg: None,
        detect_query_assertion=True,
        query_assertion_language="en",
        query_assertion_preference="keyword",
    )

    assert captured_load["revision"] == spec.revision
    assert isinstance(results, list) and len(results) == 2
    assert results[0]["original_query_assertion_status"] == "affirmed"
    assert results[1]["original_query_assertion_status"] == "negated"
    fake_retriever.query_batch.assert_called_once()
    sent_texts = fake_retriever.query_batch.call_args.args[0]
    assert sent_texts[1].lower().strip(".") == "ataxia"
    assert "no" not in sent_texts[1].lower()


# ---------------------------------------------------------------------------
# 9. F-21: embeddings.py
# ---------------------------------------------------------------------------


def test_load_embedding_model_passes_device_to_constructor() -> None:
    clear_model_registry()
    try:
        with patch("phentrieve.embeddings.SentenceTransformer") as mock_st:
            mock_st.return_value = MagicMock()
            load_embedding_model("example/model", device="cpu", force_reload=True)
            mock_st.assert_called_once_with("example/model", device="cpu")
    finally:
        clear_model_registry()


# ---------------------------------------------------------------------------
# 10. F-18(c): chromadb_indexer.py
# ---------------------------------------------------------------------------


def test_resolve_model_dimension_prefers_runtime_model_methods() -> None:
    m1 = SimpleNamespace(get_embedding_dimension=lambda: 1024)
    assert _resolve_model_dimension(m1, "unknown/model") == 1024

    m2 = SimpleNamespace(get_sentence_embedding_dimension=lambda: 512)
    assert _resolve_model_dimension(m2, "unknown/model") == 512

    m3 = MagicMock()  # returns MagicMock, not int -> falls back to name lookup
    assert _resolve_model_dimension(m3, "BAAI/bge-m3") == 1024


# ---------------------------------------------------------------------------
# 11. F-31(d): document_creator.py & multi_vector_document_creator.py
# ---------------------------------------------------------------------------


def test_document_creators_do_not_import_chromadb_at_runtime() -> None:
    code = (
        "import sys; "
        "import phentrieve.data_processing.document_creator; "
        "import phentrieve.data_processing.multi_vector_document_creator; "
        "assert 'chromadb' not in sys.modules"
    )
    proc = subprocess.run(  # noqa: S603 - fixed interpreter and test-only script
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 12. F-20(b): ontospan_export.py
# ---------------------------------------------------------------------------


def test_ontospan_declared_matches_slice_accepts_quoted_line_break_hyphen() -> None:
    assert _declared_matches_slice(
        "electro- encephalography",
        "electro-\nencephalography",
    )
    assert not _declared_matches_slice("unrelated text", "electro-\nencephalography")


def test_sentence_mode_detector_direct_smoke() -> None:
    retriever = MagicMock()
    retriever.query_batch.return_value = [
        {
            "ids": [["HP:0001250"]],
            "metadatas": [[{"hpo_id": "HP:0001250", "label": "Seizure"}]],
            "distances": [[0.1]],
            "documents": [["Seizure"]],
        },
        {
            "ids": [["HP:0001251"]],
            "metadatas": [[{"hpo_id": "HP:0001251", "label": "Ataxia"}]],
            "distances": [[0.1]],
            "documents": [["Ataxia"]],
        },
    ]
    res = query_orchestrator.process_query(
        text="No seizures. Patient has ataxia.",
        retriever=retriever,
        num_results=3,
        sentence_mode=True,
        similarity_threshold=0.1,
        query_assertion_detector=KeywordAssertionDetector(language="en"),
    )
    assert [r["original_query_assertion_status"] for r in res] == [
        "negated",
        "affirmed",
    ]
