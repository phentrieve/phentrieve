"""Focused regression tests for Wave 2A review remediation fixes (CLI, API, MCP, Auth)."""

from __future__ import annotations

import asyncio
import json
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from phentrieve.config import DEFAULT_MODEL

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# Gate 1 #3 & #4 + F-16(d) + F-18(d) + F-31(a): full_text_service & pipeline
# --------------------------------------------------------------------------- #
def test_llm_request_cancelled_error_is_single_shared_class() -> None:
    from phentrieve.llm import pipeline, pipeline_retry
    from phentrieve.text_processing import full_text_service

    assert (
        full_text_service.LLMRequestCancelledError
        is pipeline_retry.LLMRequestCancelledError
    )
    assert not hasattr(pipeline, "_is_cancelled_error")


def test_run_standard_backend_forwards_top_term_per_chunk_to_adaptive_rechunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phentrieve.retrieval import adaptive_rechunker
    from phentrieve.text_processing.full_text_service import run_standard_backend
    from phentrieve.text_processing.orchestration_result import OrchestrationResult

    captured: dict[str, object] = {}

    class FakePipeline:
        def process(self, text: str, include_positions: bool = False):
            return [{"text": text, "status": "affirmed", "assertion_details": {}}]

    monkeypatch.setattr(
        "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
        lambda **_kw: OrchestrationResult(
            aggregated_results=[],
            chunk_results=[{"chunk_idx": 0, "chunk_text": "x", "matches": []}],
            raw_query_results=[{}],
        ),
    )

    def fake_rechunk(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            processed_chunks=kwargs["processed_chunks"],
            aggregated_results=[],
            chunk_results=kwargs["chunk_results"],
            meta={"triggered": False},
        )

    monkeypatch.setattr(adaptive_rechunker, "run_adaptive_rechunking", fake_rechunk)

    run_standard_backend(
        text="Patient has ataxia.",
        text_pipeline=FakePipeline(),
        retriever=MagicMock(),
        top_term_per_chunk=True,
        adaptive_rechunking=SimpleNamespace(enabled=True),
    )
    assert captured["top_term_per_chunk"] is True


def test_run_standard_backend_uses_release_model_policy_and_single_pass_family_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phentrieve.text_processing.full_text_service import run_standard_backend
    from phentrieve.text_processing.orchestration_result import OrchestrationResult
    from phentrieve.text_processing.pipeline import FAMILY_EXPERIENCER

    load_calls: list[dict[str, object]] = []
    orch_calls = 0

    def fake_load_embedding_model(model_name: str, **kwargs):
        load_calls.append({"model_name": model_name, **kwargs})
        return object()

    def fake_orchestrate(**_kwargs):
        nonlocal orch_calls
        orch_calls += 1
        return OrchestrationResult(
            aggregated_results=[],
            chunk_results=[
                {
                    "chunk_idx": 0,
                    "chunk_text": "His brother has scoliosis.",
                    "matches": [
                        {
                            "id": "HP:0002650",
                            "name": "Scoliosis",
                            "score": 0.9,
                            "assertion_status": "affirmed",
                        }
                    ],
                },
                {
                    "chunk_idx": 1,
                    "chunk_text": "The patient has ataxia.",
                    "matches": [
                        {
                            "id": "HP:0001251",
                            "name": "Ataxia",
                            "score": 0.92,
                            "assertion_status": "affirmed",
                        }
                    ],
                },
            ],
            raw_query_results=[{}, {}],
        )

    class FakePipeline:
        def __init__(self, **_kwargs) -> None:
            pass

        def process(self, text: str, include_positions: bool = False):
            return [
                {
                    "text": "His brother has scoliosis.",
                    "status": "affirmed",
                    "assertion_details": {"experiencer": FAMILY_EXPERIENCER},
                },
                {
                    "text": "The patient has ataxia.",
                    "status": "affirmed",
                    "assertion_details": {"experiencer": "proband"},
                },
            ]

    monkeypatch.setattr(
        "phentrieve.embeddings.load_embedding_model", fake_load_embedding_model
    )
    monkeypatch.setattr(
        "phentrieve.text_processing.pipeline.TextProcessingPipeline", FakePipeline
    )
    monkeypatch.setattr(
        "phentrieve.retrieval.dense_retriever.DenseRetriever.from_model_name",
        lambda **_kw: MagicMock(),
    )
    monkeypatch.setattr(
        "phentrieve.text_processing.hpo_extraction_orchestrator.orchestrate_hpo_extraction",
        fake_orchestrate,
    )
    monkeypatch.setattr(
        "phentrieve.text_processing._hpo_extraction_helpers.load_term_details",
        lambda **_kw: ({}, {}),
    )

    result = run_standard_backend(
        text="His brother has scoliosis. The patient has ataxia.",
        retrieval_model_name=DEFAULT_MODEL,
    )

    # F-18(d): pinned revision kwargs forwarded to load_embedding_model
    assert len(load_calls) == 1
    assert "trust_remote_code" in load_calls[0]
    assert "revision" in load_calls[0]
    # F-31(a): single orchestrate_hpo_extraction call instead of 3
    assert orch_calls == 1
    assert [t["id"] for t in result["aggregated_hpo_terms"]] == ["HP:0001251"]
    assert [t["id"] for t in result["family_history_findings"]] == ["HP:0002650"]
    assert result["family_history_findings"][0]["experiencer"] == FAMILY_EXPERIENCER


def test_run_llm_backend_attaches_details_when_include_details_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phentrieve.text_processing.full_text_service import run_llm_backend

    def _term(tid: str, label: str, experiencer: str = "proband"):
        return SimpleNamespace(
            term_id=tid,
            label=label,
            evidence="ev",
            assertion="present",
            experiencer=experiencer,
            temporality=None,
            evidence_records=[],
            confidence=0.9,
            score=0.9,
        )

    fake_result = SimpleNamespace(
        terms=[_term("HP:0001250", "Seizure")],
        family_history_findings=[_term("HP:0002650", "Scoliosis", "family_history")],
        other_person_findings=[_term("HP:0012115", "Hepatitis", "other")],
        meta=SimpleNamespace(
            llm_provider="gemini",
            llm_model="test-model",
            llm_mode="two_phase",
            prompt_version="v1",
            token_input=10,
            token_output=5,
            token_count_source="provider",
            token_usage={},
            request_count=1,
            phase_counts={},
            phase_request_counts={},
            phase_timings={},
            trace={},
        ),
    )

    class FakePipeline:
        def __init__(self, **_kw):
            pass

        def run(self, **_kw):
            return fake_result

    monkeypatch.setattr(
        "phentrieve.text_processing._hpo_extraction_helpers.load_term_details",
        lambda all_hpo_ids, include_details: (
            {tid: [f"syn-{tid}"] for tid in all_hpo_ids},
            {tid: f"def-{tid}" for tid in all_hpo_ids},
        ),
    )

    out = run_llm_backend(
        text="Patient has seizures.",
        llm_internal_mode="whole_document_legacy",
        include_details=True,
        provider_factory=lambda **_kw: SimpleNamespace(
            provider_name="gemini", model_name="test-model", base_url=None
        ),
        pipeline_factory=FakePipeline,
    )

    assert out["aggregated_hpo_terms"][0]["definition"] == "def-HP:0001250"
    assert out["aggregated_hpo_terms"][0]["synonyms"] == ["syn-HP:0001250"]
    assert out["family_history_findings"][0]["definition"] == "def-HP:0002650"
    assert out["other_person_findings"][0]["synonyms"] == ["syn-HP:0012115"]


# --------------------------------------------------------------------------- #
# F-13 & F-14: sliding window None defaults & auto language
# --------------------------------------------------------------------------- #
def test_text_processing_request_preserves_strategy_defaults_and_auto_language() -> (
    None
):
    from api.schemas.text_processing_schemas import TextProcessingRequest
    from api.services.text_processing_context import get_chunking_config_for_api

    req = TextProcessingRequest(
        text="Patient has seizures.", chunking_strategy="semantic"
    )
    assert req.language is None
    assert req.window_size is None
    assert req.step_size is None
    assert req.split_threshold is None
    assert req.min_segment_length is None

    # semantic strategy defines window_size=2, threshold=0.6 (not overridden by 3 / 0.5)
    cfg = get_chunking_config_for_api(req)
    sw = next(stage for stage in cfg if stage.get("type") == "sliding_window")
    assert sw["config"]["window_size_tokens"] == 2
    assert sw["config"]["splitting_threshold"] == 0.6


# --------------------------------------------------------------------------- #
# F-15: resolve_data_path env-var precedence & ensure_exists=False
# --------------------------------------------------------------------------- #
def test_resolve_data_path_env_beats_yaml_and_respects_ensure_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from phentrieve.utils import get_default_data_dir, resolve_data_path

    yaml_dir = tmp_path / "yaml_data"
    env_dir = tmp_path / "env_data"
    monkeypatch.setattr(
        "phentrieve.utils.load_user_config", lambda: {"data_dir": str(yaml_dir)}
    )
    monkeypatch.setenv("PHENTRIEVE_DATA_DIR", str(env_dir))

    resolved = resolve_data_path(
        None, "data_dir", get_default_data_dir, ensure_exists=False
    )
    assert resolved == env_dir.resolve()
    assert not env_dir.exists()


# --------------------------------------------------------------------------- #
# F-16(a,c): query -i forwarding & CLI family/other findings formatting
# --------------------------------------------------------------------------- #
def test_cli_format_emits_family_and_other_findings_when_non_empty(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from phentrieve.cli.text_commands import _format_and_output_results

    proband = [{"id": "HP:0001251", "name": "Ataxia", "score": 0.9, "chunks": [0]}]
    family = [
        {
            "id": "HP:0002650",
            "name": "Scoliosis",
            "score": 0.85,
            "chunks": [1],
            "experiencer": "family_history",
        }
    ]
    other = [
        {
            "id": "HP:0012115",
            "name": "Hepatitis",
            "score": 0.8,
            "chunks": [2],
            "experiencer": "other",
        }
    ]

    _format_and_output_results(
        [],
        proband,
        [{"text": "a"}],
        "en",
        "rich_json_summary",
        family_history_findings=family,
        other_person_findings=other,
    )
    rich_out = json.loads(capsys.readouterr().out)
    assert rich_out["document"]["family_history_findings"][0]["hpo_id"] == "HP:0002650"
    assert rich_out["document"]["other_person_findings"][0]["hpo_id"] == "HP:0012115"

    # Empty findings keep exact legacy schema (no extra keys)
    _format_and_output_results([], proband, [{"text": "a"}], "en", "rich_json_summary")
    empty_out = json.loads(capsys.readouterr().out)
    assert "family_history_findings" not in empty_out["document"]
    assert "other_person_findings" not in empty_out["document"]

    # json_lines emits non-empty secondary findings as separate JSON objects
    _format_and_output_results(
        [],
        proband,
        [{"text": "a"}],
        "en",
        "json_lines",
        family_history_findings=family,
        other_person_findings=other,
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert any("family_history_findings" in obj for obj in lines)
    assert any("other_person_findings" in obj for obj in lines)


# --------------------------------------------------------------------------- #
# F-33: single YAML cache, live MCP HTTP env, version metadata fallback
# --------------------------------------------------------------------------- #
def test_f33_config_and_version_cleanups(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from api.mcp.config import is_mcp_http_enabled
    from api.version import get_api_version, get_cli_version
    from phentrieve import config as phentrieve_config
    from phentrieve.utils import load_user_config

    # Single cache: clearing load_user_config immediately invalidates _load_yaml_config
    monkeypatch.chdir(tmp_path)
    (tmp_path / "phentrieve.yaml").write_text("default_top_k: 7\n")
    load_user_config.cache_clear()
    assert phentrieve_config._load_yaml_config()["default_top_k"] == 7
    (tmp_path / "phentrieve.yaml").write_text("default_top_k: 9\n")
    load_user_config.cache_clear()
    assert phentrieve_config._load_yaml_config()["default_top_k"] == 9
    phentrieve_config._load_yaml_config.cache_clear()

    # Live MCP HTTP env read
    monkeypatch.delenv("ENABLE_MCP_HTTP", raising=False)
    monkeypatch.setenv("PHENTRIEVE_MCP_ENABLE_HTTP", "true")
    assert is_mcp_http_enabled() is True
    monkeypatch.setenv("PHENTRIEVE_MCP_ENABLE_HTTP", "false")
    assert is_mcp_http_enabled() is False

    # Version metadata fallback when pyproject.toml missing
    get_cli_version.cache_clear()
    get_api_version.cache_clear()
    monkeypatch.setattr("api.version._read_version_from_toml", lambda _p, _c: "unknown")
    monkeypatch.setattr("importlib.metadata.version", lambda pkg: f"meta-{pkg}")
    assert get_cli_version() == "meta-phentrieve"
    assert get_api_version() == "meta-phentrieve-api"
    get_cli_version.cache_clear()
    get_api_version.cache_clear()


# --------------------------------------------------------------------------- #
# F-22: MCP default retriever shares api.dependencies caches & pinned model load
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_mcp_cached_default_retriever_populates_dependency_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from api import dependencies
    from api.mcp.service_adapters import DEFAULT_MODEL, DEFAULT_MULTI_VECTOR

    dependencies.LOADED_RETRIEVERS.clear()
    dependencies.LOADED_SBERT_MODELS.clear()
    dependencies.MODEL_LOADING_STATUS.clear()
    dependencies._CONNECTED_COLLECTIONS.clear()

    fake_model = object()
    fake_collection = SimpleNamespace(metadata={"index_type": "multi_vector"})
    load_kwargs: dict[str, object] = {}

    def fake_load(model_name, **kwargs):
        load_kwargs["model_name"] = model_name
        load_kwargs.update(kwargs)
        return fake_model

    monkeypatch.setattr(dependencies, "load_embedding_model", fake_load)
    monkeypatch.setattr(
        "phentrieve.retrieval.dense_retriever.DenseRetriever.connect_collection",
        lambda **_kw: (fake_collection, tmp_path / "fake-index"),
    )

    r1 = await dependencies.get_dense_retriever_dependency(
        sbert_model_name_for_retriever=DEFAULT_MODEL, multi_vector=DEFAULT_MULTI_VECTOR
    )
    r2 = await dependencies.get_dense_retriever_dependency(
        sbert_model_name_for_retriever=DEFAULT_MODEL, multi_vector=DEFAULT_MULTI_VECTOR
    )
    assert r1 is r2
    assert r1.model is fake_model
    assert r1.collection is fake_collection
    assert "revision" in load_kwargs
    assert dependencies.LOADED_SBERT_MODELS[DEFAULT_MODEL] is fake_model
    assert dependencies.MODEL_LOADING_STATUS[DEFAULT_MODEL] == "loaded"
    assert dependencies.default_retriever_loaded() is True

    dependencies.LOADED_RETRIEVERS.clear()
    dependencies.LOADED_SBERT_MODELS.clear()
    dependencies.MODEL_LOADING_STATUS.clear()
    dependencies._CONNECTED_COLLECTIONS.clear()


# --------------------------------------------------------------------------- #
# F-24 & F-25 + F-32(c): collection check before weights, lock release, cancel reset
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_missing_collection_returns_503_before_sbert_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.dependencies as dependencies

    dependencies.LOADED_RETRIEVERS.clear()
    dependencies.LOADED_SBERT_MODELS.clear()
    sbert_called = False

    async def fail_sbert(**_kwargs):
        nonlocal sbert_called
        sbert_called = True
        raise AssertionError("SBERT must not load when Chroma collection is missing")

    monkeypatch.setattr(dependencies, "get_sbert_model_dependency", fail_sbert)
    monkeypatch.setattr(
        dependencies.DenseRetriever,
        "connect_collection",
        staticmethod(lambda **_kw: None),
    )

    with pytest.raises(HTTPException) as exc_info:
        await dependencies.get_dense_retriever_dependency(DEFAULT_MODEL)

    assert exc_info.value.status_code == 503
    assert sbert_called is False


@pytest.mark.asyncio
async def test_background_load_cancellation_resets_status_and_failure_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.dependencies as dependencies

    dependencies.LOADED_SBERT_MODELS.clear()
    dependencies.MODEL_LOADING_STATUS.clear()
    dependencies.MODEL_LOADING_TASKS.clear()
    dependencies.MODEL_LOAD_FAILED_AT.clear()
    dependencies.MODEL_LOAD_LOCKS.clear()

    started = asyncio.Event()

    async def slow_threadpool(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(dependencies, "run_in_threadpool", slow_threadpool)
    dependencies.MODEL_LOADING_STATUS["cancel-model"] = "loading"
    task = asyncio.create_task(
        dependencies._load_model_in_background("cancel-model", False, "cpu")
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert dependencies.MODEL_LOADING_STATUS["cancel-model"] == "not_loaded"

    # Load failure returns 503 with Retry-After (not 500)
    monkeypatch.setattr(
        dependencies,
        "run_in_threadpool",
        AsyncMock(side_effect=RuntimeError("boom")),
    )
    with pytest.raises(HTTPException) as exc_info:
        await dependencies.get_sbert_model_dependency("fail-model")
    assert exc_info.value.status_code == 503
    assert exc_info.value.headers is not None
    assert "Retry-After" in exc_info.value.headers


# --------------------------------------------------------------------------- #
# F-26 + F-32(a,b,d,e): inference slot hold on timeout, quota pepper, validation
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_inference_slot_held_until_worker_exits_and_use_slot_false() -> None:
    from api.services import text_processing_execution as tpe

    worker_entered = threading.Event()
    allow_worker_exit = threading.Event()
    initial_slots = tpe.inference_slots.value

    def slow_work() -> str:
        worker_entered.set()
        allow_worker_exit.wait(timeout=5.0)
        return "done"

    with pytest.raises(TimeoutError):
        await tpe.run_inference_in_thread(slow_work, timeout_seconds=0.05)

    assert worker_entered.wait(timeout=2.0)
    # Slot must still be held while the abandoned worker thread is running
    assert tpe.inference_slots.value == initial_slots - 1

    allow_worker_exit.set()
    deadline = time.monotonic() + 2.0
    while tpe.inference_slots.value != initial_slots and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert tpe.inference_slots.value == initial_slots

    # use_slot=False does not touch inference_slots
    out = await tpe.run_inference_in_thread(lambda: "ok", use_slot=False)
    assert out == "ok"
    assert tpe.inference_slots.value == initial_slots


def test_mcp_llm_does_not_fallback_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.config as api_config
    from api.mcp.service_adapters import extract_hpo_terms_llm_service
    from phentrieve.text_processing.full_text_service import (
        LLMCancelToken,
        LLMRequestCancelledError,
    )

    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development", raising=False)
    token = LLMCancelToken()
    token.set()

    def cancelled_service(**kwargs):
        if kwargs.get("extraction_backend") == "llm":
            raise LLMRequestCancelledError("cancelled")
        raise AssertionError("standard fallback must not run after cancellation")

    with pytest.raises(LLMRequestCancelledError):
        extract_hpo_terms_llm_service(
            text="Seizures.",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=True,
            cancel_event=token,
            service=cancelled_service,
        )


def test_persisted_quota_pepper_created_with_0600_when_enforced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import api.config as api_config
    import api.llm_quota as llm_quota

    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_PEPPER", "")
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_JWT_SECRET", "")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(
        api_config,
        "PHENTRIEVE_LLM_QUOTA_DB_PATH",
        str(tmp_path / "quota.db"),
    )
    llm_quota._PERSISTED_PEPPER_CACHE.clear()

    h1 = llm_quota.hash_subject_key("198.51.100.10")
    pepper_file = tmp_path / ".quota_pepper"
    assert pepper_file.exists()
    assert stat.S_IMODE(pepper_file.stat().st_mode) == 0o600

    # Clearing in-memory cache re-reads the persisted pepper and produces identical hashes
    llm_quota._PERSISTED_PEPPER_CACHE.clear()
    h2 = llm_quota.hash_subject_key("198.51.100.10")
    assert h1 == h2


def test_schema_validation_hardening() -> None:
    from api.mcp.tools._common import QueryTextArg
    from api.schemas.query_schemas import MAX_QUERY_CHARS, QueryRequest
    from api.schemas.text_processing_schemas import TextProcessingRequest

    with pytest.raises(ValidationError):
        QueryRequest(text="ataxia", component_weights={"bogus": 1.0})
    with pytest.raises(ValidationError):
        QueryRequest(text="ataxia", component_weights={"label": -0.5})
    with pytest.raises(ValidationError):
        QueryRequest(text="ataxia", component_weights={"label": 0.0, "synonyms": 0.0})
    assert QueryRequest(
        text="ataxia", component_weights={"label": 0.7, "synonyms": 0.3}
    )

    with pytest.raises(ValidationError):
        TextProcessingRequest(text="ataxia", assertion_preference="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TextProcessingRequest(text="ataxia", window_size=101)
    with pytest.raises(ValidationError):
        TextProcessingRequest(text="ataxia", min_segment_length=501)
    assert (
        TextProcessingRequest(
            text="ataxia", chunking_strategy=" Simple "
        ).chunking_strategy
        == "simple"
    )

    adapter = TypeAdapter(QueryTextArg)
    assert adapter.validate_python("seizure") == "seizure"
    with pytest.raises(ValidationError):
        adapter.validate_python("a" * (MAX_QUERY_CHARS + 1))


# --------------------------------------------------------------------------- #
# F-34(b): atomic unverified user reclaim
# --------------------------------------------------------------------------- #
def test_reclaim_unverified_user_is_atomic_and_protects_verified_users(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime, timedelta

    from api.auth.store import UserStore

    store = UserStore(tmp_path / "auth.db")
    user = store.create_user(email="alice@example.com", password_hash="hash-v1")
    store.put_token(
        "tok1",
        purpose="verify",
        user_id=user.id,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    expires_at = datetime.now(UTC) + timedelta(hours=1)
    assert store.complete_login_if_password_matches(
        user.id, "hash-v1", token_hash="sess1", expires_at=expires_at
    )

    assert store.reclaim_unverified_user(user.id, "hash-v2") is True
    updated = store.get_by_id(user.id)
    assert updated is not None and updated.password_hash == "hash-v2"
    assert store.verify_user_with_token("tok1") is False
    assert (
        store.rotate_refresh_session(
            "sess1",
            new_token_hash="sess2",
            new_expires_at=expires_at,
            reuse_grace_seconds=0,
        )
        is None
    )

    # Once verified, reclaim must refuse and leave password untouched
    store.mark_verified(user.id)
    assert store.reclaim_unverified_user(user.id, "hash-attacker") is False
    verified = store.get_by_id(user.id)
    assert verified is not None and verified.password_hash == "hash-v2"
