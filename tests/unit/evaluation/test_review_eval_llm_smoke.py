"""Smoke and zero-coverage regression tests for HPO DB, evaluation, benchmark, and LLM fixes."""

from __future__ import annotations

import gc
import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from phentrieve.benchmark.data_loader import canonicalize_gold_ids
from phentrieve.benchmark.extraction_benchmark import (
    ExtractionBenchmark,
    ExtractionConfig,
    HPOExtractor,
)
from phentrieve.benchmark.extraction_cli import _test_significance
from phentrieve.benchmark.result_store import create_run_layout
from phentrieve.config import (
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    DEFAULT_MODEL,
)
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.data_processing.hpo_parser import _extract_term_aliases
from phentrieve.data_processing.release_contract import DATA_RELEASE_MODELS
from phentrieve.data_processing.test_data_loader import create_sample_test_data
from phentrieve.evaluation import metrics as eval_metrics
from phentrieve.evaluation.extraction_metrics import (
    CorpusExtractionMetrics,
    ExtractionResult,
)
from phentrieve.evaluation.ontology_credit import MatchKind, calculate_pair_credit
from phentrieve.evaluation.runner import run_evaluation
from phentrieve.evaluation.statistics import (
    bootstrap_confidence_interval,
    calculate_bootstrap_ci_for_metrics,
)
from phentrieve.llm.ontology_guard import _load_ancestors_map
from phentrieve.llm.pipeline import TwoPhaseLLMPipeline
from phentrieve.llm.pipeline_phase2 import (
    _merge_modifier_segments_unique,
    _merge_term_evidence,
)
from phentrieve.llm.pipeline_retry import LLMRequestCancelledError
from phentrieve.llm.preprocessing import _status_with_left_context
from phentrieve.llm.tools import ToolExecutor
from phentrieve.llm.types import LLMPhenotype, LLMPipelineConfig
from phentrieve.modifier_models import Modifier, ModifierSegment, OntologyWarning
from phentrieve.text_processing.assertion_detection import AssertionStatus
from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

pytestmark = pytest.mark.unit


# --- F-06 & F-34(a, a-db): HPO DB aliases, interning, worker-thread cleanup ---


def test_hpo_database_aliases_interning_and_legacy_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "hpo.db"
    with HPODatabase(db_path) as db:
        db.initialize_schema()
        assert db.get_schema_version() == 1
        assert db.bulk_insert_aliases([]) == 0
        count = db.bulk_insert_aliases(
            [
                ("HP:0000099", "HP:0001250", "alt_id"),
                ("HP:0000098", "HP:0001250", "replaced_by"),
            ]
        )
        assert count == 2
        alias_map = db.load_alias_map()
        assert alias_map == {"HP:0000099": "HP:0001250", "HP:0000098": "HP:0001250"}

        db.bulk_insert_terms(
            [
                {
                    "id": "HP:0000001",
                    "label": "All",
                    "definition": "",
                    "synonyms": "[]",
                    "comments": "[]",
                },
                {
                    "id": "HP:0001250",
                    "label": "Seizure",
                    "definition": "",
                    "synonyms": "[]",
                    "comments": "[]",
                },
            ]
        )
        db.bulk_insert_graph_metadata(
            [
                {
                    "term_id": "HP:0000001",
                    "depth": 0,
                    "ancestors": json.dumps(["HP:0000001"]),
                },
                {
                    "term_id": "HP:0001250",
                    "depth": 2,
                    "ancestors": json.dumps(["HP:0000001", "HP:0001250"]),
                },
            ]
        )
        ancestors, depths = db.load_graph_data()
        assert isinstance(ancestors["HP:0001250"], set)
        assert depths == {"HP:0000001": 0, "HP:0001250": 2}
        root_key = next(k for k in ancestors if k == "HP:0000001")
        root_in_child = next(a for a in ancestors["HP:0001250"] if a == "HP:0000001")
        assert root_key is root_in_child

    # ontology_guard._load_ancestors_map preserves interned strings
    guard_map = _load_ancestors_map(db_path)
    assert "HP:0000001" in guard_map["HP:0001250"]

    # Legacy v1 DB without hpo_term_aliases table returns {} cleanly
    legacy_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(legacy_path)
    conn.execute("CREATE TABLE hpo_terms (id TEXT PRIMARY KEY, label TEXT NOT NULL)")
    conn.commit()
    conn.close()
    with HPODatabase(legacy_path) as legacy_db:
        assert legacy_db.load_alias_map() == {}


def test_hpo_database_retired_worker_thread_connections_cleaned_up(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "threads.db"
    db = HPODatabase(db_path)
    db.initialize_schema()

    def _spawn_workers() -> None:
        def _work() -> None:
            _ = db.get_term_count()

        threads = [threading.Thread(target=_work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    _spawn_workers()
    gc.collect()
    gc.collect()
    # Only the main thread's connection should remain open
    assert len(db._connections) == 1
    assert not db.is_closed
    db.close()
    assert db.is_closed
    assert not db._connections
    assert not db._finalizers


def test_extract_term_aliases_transitive_and_cycle_safe() -> None:
    hpo_data = {
        "graphs": [
            {
                "nodes": [
                    {
                        "id": "http://purl.obolibrary.org/obo/HP_0001250",
                        "lbl": "Seizure",
                        "meta": {
                            "basicPropertyValues": [
                                {
                                    "pred": "http://www.geneontology.org/formats/oboInOwl#hasAlternativeId",
                                    "val": "HP:0000099",
                                }
                            ]
                        },
                    },
                    {
                        "id": "HP:0000098",
                        "lbl": "obsolete Old Seizure",
                        "meta": {
                            "deprecated": True,
                            "basicPropertyValues": [
                                {
                                    "pred": "http://purl.obolibrary.org/obo/IAO_0100001",
                                    "val": "HP:0000099",
                                }
                            ],
                        },
                    },
                    {
                        "id": "HP:0000091",
                        "lbl": "obsolete Cycle A",
                        "meta": {
                            "deprecated": True,
                            "basicPropertyValues": [
                                {
                                    "pred": "http://purl.obolibrary.org/obo/IAO_0100001",
                                    "val": "HP:0000092",
                                }
                            ],
                        },
                    },
                    {
                        "id": "HP:0000092",
                        "lbl": "obsolete Cycle B",
                        "meta": {
                            "deprecated": True,
                            "basicPropertyValues": [
                                {
                                    "pred": "http://purl.obolibrary.org/obo/IAO_0100001",
                                    "val": "HP:0000091",
                                }
                            ],
                        },
                    },
                ]
            }
        ]
    }
    aliases = _extract_term_aliases(hpo_data, {"HP:0001250"})
    assert aliases == [
        ("HP:0000098", "HP:0001250", "replaced_by"),
        ("HP:0000099", "HP:0001250", "alt_id"),
    ]


def test_canonicalize_gold_ids_pure_remapping_dedup_and_stats() -> None:
    canonical, stats = canonicalize_gold_ids(
        ["HP:0000099", "HP:0001250", "HP:0000118", "HP:9999999"],
        alias_map={"HP:0000099": "HP:0001250"},
        active_ids={"HP:0001250"},
        root_ids={"HP:0000001", "HP:0000118"},
    )
    assert canonical == ["HP:0001250", "HP:9999999"]
    assert stats == {"remapped": 1, "dropped_root": 1, "missing": 1, "deduped": 1}


# --- F-19(a): Uninformative roots in ontology_credit ---


def test_ontology_credit_rejects_uninformative_roots(monkeypatch) -> None:
    ancestors = {
        "HP:0000001": {"HP:0000001"},
        "HP:0000118": {"HP:0000001", "HP:0000118"},
        "HP:0000707": {"HP:0000001", "HP:0000118", "HP:0000707"},
        "HP:0001626": {"HP:0000001", "HP:0000118", "HP:0001626"},
        "HP:0001250": {"HP:0000001", "HP:0000118", "HP:0000707", "HP:0001250"},
        "HP:0001627": {"HP:0000001", "HP:0000118", "HP:0001626", "HP:0001627"},
    }
    depths = {
        "HP:0000001": 0,
        "HP:0000118": 1,
        "HP:0000707": 2,
        "HP:0001626": 2,
        "HP:0001250": 3,
        "HP:0001627": 3,
    }
    monkeypatch.setattr(
        "phentrieve.evaluation.ontology_credit.load_hpo_graph_data",
        lambda: (ancestors, depths),
    )
    monkeypatch.setattr(
        "phentrieve.evaluation.ontology_credit.calculate_semantic_similarity",
        lambda *_a, **_kw: 0.05,
    )

    # Predicting root HP:0000001 or HP:0000118 gets 0.0 UNRELATED
    for root in ("HP:0000001", "HP:0000118"):
        res = calculate_pair_credit(root, "HP:0001250")
        assert res.match_kind == MatchKind.UNRELATED
        assert res.credit == 0.0

    # Two top-level organ systems sharing only HP:0000118 are NOT siblings
    organ_res = calculate_pair_credit("HP:0000707", "HP:0001626")
    assert organ_res.match_kind == MatchKind.UNRELATED
    assert organ_res.credit == 0.0

    # Their children sharing only HP:0000118 as grandparent are NOT cousins
    cousin_res = calculate_pair_credit("HP:0001250", "HP:0001627")
    assert cousin_res.match_kind == MatchKind.UNRELATED
    assert cousin_res.credit == 0.0


# --- F-19(b): German benchmark gold labels cleaned ---


def test_german_benchmark_gold_cases_4_and_5_cleaned(tmp_path: Path) -> None:
    for rel in (
        "tests/data/benchmarks/german/tiny_v1.json",
        "tests/data/benchmarks/german/small_v1.json",
    ):
        cases = json.loads(Path(rel).read_text(encoding="utf-8"))
        assert cases[3]["expected_hpo_ids"] == ["HP:0001627"]
        assert cases[4]["expected_hpo_ids"] == ["HP:0001250"]

    sample = create_sample_test_data(str(tmp_path / "sample.json"))
    assert sample[3]["expected_hpo_ids"] == ["HP:0001627"]
    assert sample[4]["expected_hpo_ids"] == ["HP:0001250"]


# --- F-19(c): runner.py evaluable_count, filter_results, release spec ---


def test_runner_evaluable_count_filter_and_release_spec(
    tmp_path: Path, monkeypatch
) -> None:
    test_file = tmp_path / "cases.json"
    test_file.write_text(
        json.dumps(
            [
                {"description": "empty", "text": "none", "expected_hpo_ids": []},
                {
                    "description": "filtered",
                    "text": "seizures",
                    "expected_hpo_ids": ["HP:0001250"],
                },
                {
                    "description": "boom",
                    "text": "boom",
                    "expected_hpo_ids": ["HP:0001250"],
                },
            ]
        ),
        encoding="utf-8",
    )

    loaded_kwargs: list[dict] = []

    def fake_load(**kwargs):
        loaded_kwargs.append(kwargs)
        return object()

    class _Retriever:
        def query(self, text: str, n_results: int) -> dict:
            if text == "boom":
                raise RuntimeError("retriever failed")
            return {
                "ids": [["r1", "r2"]],
                "metadatas": [
                    [
                        {"hpo_id": "HP:0001250", "label": "Seizure"},
                        {"hpo_id": "HP:0004322", "label": "Low sim"},
                    ]
                ],
                "documents": [["Seizure", "Low sim"]],
                "distances": [[0.1, 0.8]],
            }

        def filter_results(
            self, results: dict, min_similarity: float | None = None, **_kw
        ) -> dict:
            thresh = min_similarity or 0.0
            sims = [1.0 - d for d in results["distances"][0]]
            keep = [i for i, s in enumerate(sims) if s >= thresh]
            return {
                "ids": [[results["ids"][0][i] for i in keep]],
                "metadatas": [[results["metadatas"][0][i] for i in keep]],
                "documents": [[results["documents"][0][i] for i in keep]],
                "distances": [[results["distances"][0][i] for i in keep]],
                "similarities": [[sims[i] for i in keep]],
            }

    monkeypatch.setattr("phentrieve.evaluation.runner.load_embedding_model", fake_load)
    monkeypatch.setattr(
        "phentrieve.evaluation.runner.DenseRetriever.from_model_name",
        lambda **kwargs: _Retriever(),
    )
    monkeypatch.setattr(
        "phentrieve.evaluation.runner.load_hpo_graph_data", lambda: None
    )
    monkeypatch.setattr(
        "phentrieve.evaluation.runner.calculate_test_case_max_ont_sim",
        lambda expected, retrieved, formula: 1.0,
    )
    monkeypatch.setattr(
        "phentrieve.evaluation.runner.resolve_data_path",
        lambda *a, **k: tmp_path,
    )

    known_model = DATA_RELEASE_MODELS[0]
    res = run_evaluation(
        model_name=known_model.name,
        test_file=str(test_file),
        k_values=(1, 3),
        similarity_threshold=0.5,
        save_results=False,
        index_dir=tmp_path,
    )
    assert res is not None
    assert loaded_kwargs[0]["revision"] == known_model.revision
    # 2 evaluable cases (1 succeeded, 1 failed); empty case did not skew length
    assert len(res["mrr_dense"]) == 2
    assert res["mrr_dense"] == [1.0, 0.0]
    # Second candidate (sim 0.2 < 0.5) was filtered out
    assert res["detailed_results"][0]["hit_rate_dense@3"] == 1.0


# --- F-19(d,e): Extraction benchmark, metrics averaging, paired test, seed ---


def test_extraction_config_defaults_and_no_relaxed_matching() -> None:
    cfg = ExtractionConfig()
    assert cfg.model_name == DEFAULT_MODEL
    assert cfg.chunk_retrieval_threshold == DEFAULT_CHUNK_RETRIEVAL_THRESHOLD
    assert cfg.min_confidence_for_aggregated == DEFAULT_MIN_CONFIDENCE_AGGREGATED
    assert not hasattr(cfg, "relaxed_matching")


def test_hpo_extractor_splits_family_history(monkeypatch) -> None:
    extractor = HPOExtractor(ExtractionConfig())
    extractor._pipeline = SimpleNamespace(
        process=lambda text: [
            {
                "text": "Seizures",
                "status": AssertionStatus.AFFIRMED,
                "assertion_details": {},
                "start_char": 0,
                "end_char": 8,
            },
            {
                "text": "Mother has ataxia",
                "status": AssertionStatus.AFFIRMED,
                "assertion_details": {"experiencer": FAMILY_EXPERIENCER},
                "start_char": 10,
                "end_char": 27,
            },
        ]
    )
    extractor._retriever = object()

    def fake_orchestrate(**kwargs):
        pre = kwargs.get("precomputed_query_results")
        if pre is None:
            return SimpleNamespace(
                aggregated_results=[{"id": "HP:0001250", "status": "affirmed"}],
                chunk_results=[],
                raw_query_results=[{"chunk": 0}, {"chunk": 1}],
            )
        if pre[0]:
            return SimpleNamespace(
                aggregated_results=[{"id": "HP:0001250", "status": "affirmed"}],
                chunk_results=[],
                raw_query_results=pre,
            )
        return SimpleNamespace(
            aggregated_results=[{"id": "HP:0001251", "status": "affirmed"}],
            chunk_results=[],
            raw_query_results=pre,
        )

    monkeypatch.setattr(
        "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
        fake_orchestrate,
    )
    extracted, details = extractor.extract_with_details("Seizures. Mother has ataxia.")
    assert extracted == [("HP:0001250", "PRESENT"), ("HP:0001251", "FAMILY_HISTORY")]
    assert len(details["aggregated_results"]) == 2


def test_extraction_benchmark_include_assertions_false_and_detailed_tuples(
    tmp_path: Path, monkeypatch
) -> None:
    ds_file = tmp_path / "ds.json"
    ds_file.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "id": "d1",
                        "text": "no fever",
                        "gold_hpo_terms": [
                            {
                                "id": "HP:0001945",
                                "label": "Fever",
                                "assertion": "ABSENT",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1) include_assertions=True + strict: wrong assertion -> 0 TP in both corpus and detailed
    cfg_strict = ExtractionConfig(
        scoring_mode="strict",
        include_assertions=True,
        detailed_output=True,
        bootstrap_ci=False,
    )
    bench_strict = ExtractionBenchmark("Org/M", config=cfg_strict)
    monkeypatch.setattr(
        bench_strict.extractor,
        "extract_with_details",
        lambda text: (
            [("HP:0001945", "PRESENT")],
            {"processed_chunks": [], "chunk_results": [], "aggregated_results": []},
        ),
    )
    out_strict = tmp_path / "strict"
    m_strict = bench_strict.run_benchmark(ds_file, out_strict)
    assert m_strict.micro["f1"] == 0.0
    detailed = json.loads(
        (out_strict / "extraction_detailed_analysis.json").read_text(encoding="utf-8")
    )
    assert detailed["documents"][0]["metrics"]["true_positives"] == 0

    # 2) include_assertions=False: collapses both sides to PRESENT across metrics, detailed, cases.jsonl
    cfg_no_assert = ExtractionConfig(
        scoring_mode="strict",
        include_assertions=False,
        detailed_output=True,
        bootstrap_ci=False,
    )
    bench_no_assert = ExtractionBenchmark("Org/M", config=cfg_no_assert)
    monkeypatch.setattr(
        bench_no_assert.extractor,
        "extract_with_details",
        lambda text: (
            [("HP:0001945", "PRESENT")],
            {"processed_chunks": [], "chunk_results": [], "aggregated_results": []},
        ),
    )
    layout = create_run_layout(
        tmp_path / "runs", "extraction", "ds", "Org/M", run_id="r1"
    )
    m_no_assert = bench_no_assert.run_benchmark(
        ds_file, layout.legacy_dir, run_layout=layout
    )
    assert m_no_assert.micro["f1"] == 1.0
    detailed2 = json.loads(
        (layout.legacy_dir / "extraction_detailed_analysis.json").read_text(
            encoding="utf-8"
        )
    )
    assert detailed2["documents"][0]["metrics"]["true_positives"] == 1
    case_row = json.loads(layout.cases_path.read_text(encoding="utf-8").splitlines()[0])
    assert case_row["metrics"] == {"tp": 1, "fp": 0, "fn": 0}


def test_bootstrap_averaging_dispatch_paired_cli_and_statistics_seed() -> None:
    results = [
        ExtractionResult(
            doc_id=f"d1_{i}",
            predicted=[("HP:1", "PRESENT")],
            gold=[("HP:1", "PRESENT")],
        )
        for i in range(6)
    ] + [
        ExtractionResult(
            doc_id=f"d2_{i}",
            predicted=[],
            gold=[
                ("HP:2", "PRESENT"),
                ("HP:3", "PRESENT"),
                ("HP:4", "PRESENT"),
                ("HP:5", "PRESENT"),
            ],
        )
        for i in range(6)
    ]
    ci_micro = CorpusExtractionMetrics("micro").bootstrap_confidence_intervals(
        results, n_bootstrap=200, seed=7
    )
    ci_macro = CorpusExtractionMetrics("macro").bootstrap_confidence_intervals(
        results, n_bootstrap=200, seed=7
    )
    ci_weighted = CorpusExtractionMetrics("weighted").bootstrap_confidence_intervals(
        results, n_bootstrap=200, seed=7
    )
    assert ci_micro["f1"] != ci_macro["f1"]
    assert ci_weighted["f1"][0] <= ci_weighted["f1"][1]

    # Paired bootstrap test in extraction_cli._test_significance
    r1 = {
        "results": [
            {
                "doc_id": f"d{i}",
                "predicted": [["HP:1", "PRESENT"]],
                "gold": [["HP:1", "PRESENT"]],
            }
            for i in range(12)
        ]
    }
    r2 = {
        "results": [
            {
                "doc_id": f"d{i}",
                "predicted": [],
                "gold": [["HP:1", "PRESENT"]],
            }
            for i in range(12)
        ]
    }
    sig = _test_significance(r1, r2)
    assert sig["f1"]["significant"] is True
    assert sig["f1"]["p_value"] < 0.05

    # Seeded statistics bootstrap CI is reproducible
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    assert bootstrap_confidence_interval(vals, n_bootstrap=200, seed=99) == (
        bootstrap_confidence_interval(vals, n_bootstrap=200, seed=99)
    )
    ci_map_1 = calculate_bootstrap_ci_for_metrics(
        {"mrr_dense": vals}, k_values=(), n_bootstrap=200, seed=99
    )
    ci_map_2 = calculate_bootstrap_ci_for_metrics(
        {"mrr_dense": vals}, k_values=(), n_bootstrap=200, seed=99
    )
    assert ci_map_1 == ci_map_2


# --- F-30(a,c): preprocessing offset guard & cancellation propagation ---


def test_status_with_left_context_guards_bad_offsets() -> None:
    detector = MagicMock()
    for start, end in [
        (True, 5),
        (0, True),
        (-1, 5),
        (5, 5),
        (6, 5),
        (0, 100),
    ]:
        status = _status_with_left_context(
            text="no seizures",
            chunk={
                "status": "affirmed",
                "text": "seizures",
                "start_char": start,
                "end_char": end,
            },
            assertion_detector=detector,
        )
        assert status == "affirmed"
    detector.detect.assert_not_called()


def test_pipeline_propagates_llm_request_cancelled_error() -> None:
    class _CancellingProvider:
        last_usage: dict[str, int] = {}
        last_request_count = 0
        last_finish_reason = None

        def run_structured_prompt(self, **_kwargs):
            raise LLMRequestCancelledError("cancelled")

    pipeline = TwoPhaseLLMPipeline(provider=_CancellingProvider())
    with pytest.raises(LLMRequestCancelledError):
        pipeline.run(
            text="Patient has seizures.",
            config=LLMPipelineConfig(model="gemini-2.5-flash", language="en"),
        )


# --- Zero-coverage clinical tests (tools.py, pipeline_phase2.py, metrics.py) ---


def test_tool_executor_query_batch_hpo_terms_multi_vector_modes() -> None:
    def _raw(hpo_ids: list[str]) -> dict:
        return {
            "ids": [hpo_ids],
            "metadatas": [
                [
                    {
                        "hpo_id": hid,
                        "label": f"Label {hid}",
                        "matched_text": f"text {hid}",
                        "matched_component": "label",
                    }
                    for hid in hpo_ids
                ]
            ],
            "similarities": [[0.9 - 0.1 * i for i in range(len(hpo_ids))]],
        }

    # 1) Retriever supporting allowed_term_ids + batching
    seen_batches: list[tuple[list[str], object]] = []

    class _AllowedRetriever:
        def query_batch_multi_vector(
            self, phrases, *, n_results, aggregation_strategy, allowed_term_ids=None
        ):
            seen_batches.append((list(phrases), allowed_term_ids))
            return [_raw(["HP:0001250"]) for _ in phrases]

    ex = ToolExecutor(
        retriever=_AllowedRetriever(),
        multi_vector=True,
        retrieval_batch_size=2,
    )
    out_all = ex.query_batch_hpo_terms(
        phrases=["p1", "p2", "p3"], language="en", n_results=5
    )
    assert len(out_all) == 3
    assert [len(b[0]) for b in seen_batches] == [2, 1]
    assert out_all[0]["candidates"][0]["hpo_id"] == "HP:0001250"
    assert out_all[0]["candidates"][0]["matched_component"] == "label"

    seen_batches.clear()
    out_allowed = ex.query_batch_hpo_terms(
        phrases=["p1"],
        language="en",
        n_results=5,
        allowed_term_ids={"HP:0001250"},
    )
    assert seen_batches[0][1] == {"HP:0001250"}
    assert len(out_allowed[0]["candidates"]) == 1

    # 2) Retriever NOT accepting allowed_term_ids -> post-filter fallback
    class _NoAllowedRetriever:
        def query_batch_multi_vector(self, phrases, *, n_results, aggregation_strategy):
            return [_raw(["HP:0001250", "HP:0001251"]) for _ in phrases]

    ex2 = ToolExecutor(retriever=_NoAllowedRetriever(), multi_vector=True)
    out_filtered = ex2.query_batch_hpo_terms(
        phrases=["p1"],
        language="en",
        n_results=5,
        allowed_term_ids={"HP:0001250"},
    )
    assert [c["hpo_id"] for c in out_filtered[0]["candidates"]] == ["HP:0001250"]


def test_merge_modifier_segments_and_term_evidence() -> None:
    seg1 = ModifierSegment(start=0, end=6, text="severe")
    seg2 = ModifierSegment(start=20, end=26, text="severe")
    merged_segs = _merge_modifier_segments_unique([seg1], [seg1, seg2])
    assert [(s.start, s.end, s.text) for s in merged_segs] == [
        (0, 6, "severe"),
        (20, 26, "severe"),
    ]

    w1 = OntologyWarning(code="c1", message="m1", term_id="HP:0012828")
    w2 = OntologyWarning(code="c2", message="m2", term_id="HP:0003593")
    target = LLMPhenotype(
        term_id="HP:0001250",
        label="Seizure",
        evidence="",
        modifiers=[
            Modifier(
                term_id="HP:0012828",
                label="Severe",
                segments=[seg1],
                source=None,
            )
        ],
        warnings=[w1],
    )
    incoming = LLMPhenotype(
        term_id="HP:0001250",
        label="Seizure",
        evidence="severe seizures",
        modifiers=[
            Modifier(
                term_id="HP:0012828",
                label="Severe",
                segments=[seg1, seg2],
                source="rule",
            ),
            Modifier(
                term_id="HP:0003593",
                label="Infantile onset",
                segments=[],
                source="llm",
            ),
        ],
        warnings=[w1, w2],
    )
    _merge_term_evidence(target, incoming)
    assert target.evidence == "severe seizures"
    assert len(target.modifiers) == 2
    assert len(target.modifiers[0].segments) == 2
    assert target.modifiers[0].source == "rule"
    assert target.modifiers[1].term_id == "HP:0003593"
    assert [w.code for w in target.warnings] == ["c1", "c2"]


def test_metrics_max_similarity_and_test_case_max_ont_sim(monkeypatch) -> None:
    monkeypatch.setattr(eval_metrics, "load_hpo_graph_data", lambda: ({}, {}))

    def fake_sim(a: str, b: str, formula=None) -> float:
        if a == b:
            return 1.0
        if {a, b} == {"HP:1", "HP:2"}:
            return 0.75
        return 0.2

    monkeypatch.setattr(eval_metrics, "calculate_semantic_similarity", fake_sim)

    assert eval_metrics.calculate_max_similarity(["HP:1"], []) == [0.0]
    assert eval_metrics.calculate_max_similarity(
        ["HP:1", "HP:3"],
        [{"hpo_id": "HP:2"}, {"hpo_id": "HP:3"}],
        top_k=1,
    ) == [0.75, 0.2]
    assert eval_metrics.calculate_max_similarity(["HP:1"], ["", "HP:2"]) == [0.75]
    assert eval_metrics.average_max_similarity(["HP:1"], ["HP:2"]) == pytest.approx(
        0.75
    )
    assert eval_metrics.average_max_similarity([], ["HP:1"]) == 0.0

    # calculate_test_case_max_ont_sim
    assert eval_metrics.calculate_test_case_max_ont_sim([], ["HP:1"]) == 0.0
    assert eval_metrics.calculate_test_case_max_ont_sim(["HP:1"], ["HP:1"]) == 1.0
    assert eval_metrics.calculate_test_case_max_ont_sim(
        ["HP:1"], ["HP:2", "HP:9"]
    ) == pytest.approx(0.75)

    def boom(*_a, **_kw):
        raise RuntimeError("sim error")

    monkeypatch.setattr(eval_metrics, "calculate_semantic_similarity", boom)
    assert eval_metrics.calculate_test_case_max_ont_sim(["HP:1"], ["HP:2"]) == 0.0
