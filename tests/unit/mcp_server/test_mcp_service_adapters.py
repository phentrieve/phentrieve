"""Unit tests for api.mcp.service_adapters domain logic."""

from __future__ import annotations

import json

import pytest

from api.mcp import service_adapters
from api.mcp.envelope import McpToolError
from api.mcp.service_adapters import (
    _coerce_export_phenotype,
    chunk_text_service,
    export_phenopacket_service,
    extract_hpo_terms_llm_service,
    extract_hpo_terms_service,
)
from api.schemas.phenopacket_schemas import ExportPhenotypeRequest
from phentrieve.config import DEFAULT_MODEL


def test_chunk_text_service_simple_strategy():
    out = chunk_text_service(
        text="First sentence. Second sentence.", language="en", strategy="simple"
    )
    assert out["chunk_count"] >= 1
    assert out["chunks"][0]["chunk_id"] == 1
    assert "text" in out["chunks"][0]


def test_chunk_text_service_unknown_strategy_raises_validation_failed():
    with pytest.raises(McpToolError) as ei:
        chunk_text_service(text="x", language="en", strategy="does-not-exist")
    # Unknown strategies are now rejected explicitly with the valid list (L4)
    # instead of silently falling back to the default config.
    assert ei.value.error_code == "invalid_input"
    assert "simple" in str(ei.value)


def _stub_pipeline(monkeypatch, captured):
    """Replace TextProcessingPipeline with a recording fake that yields chunks."""

    class _FakePipeline:
        def __init__(self, **kwargs):
            captured["sbert"] = kwargs.get("sbert_model_for_semantic_chunking")

        def process(self, text, include_positions=False):
            captured["processed"] = True
            return [{"text": "chunk one", "start_char": 0, "end_char": 9}]

    monkeypatch.setattr(service_adapters, "TextProcessingPipeline", _FakePipeline)


def test_chunk_text_model_dependent_strategy_lazy_loads_model(monkeypatch):
    """B2: a strategy whose resolved config contains a sliding_window stage must
    lazy-load the cached embedding singleton and thread it into the pipeline
    instead of hard-failing with invalid_input."""
    calls: list[str] = []
    captured: dict[str, object] = {}

    def fake_load(model_name, **_kwargs):
        calls.append(model_name)
        return "FAKE_MODEL"

    monkeypatch.setattr("phentrieve.embeddings.load_embedding_model", fake_load)
    _stub_pipeline(monkeypatch, captured)

    out = chunk_text_service(
        text="some clinical text", language="en", strategy="sliding_window"
    )

    assert calls == [DEFAULT_MODEL]
    assert captured["sbert"] == "FAKE_MODEL"
    assert out["chunk_count"] == 1
    assert out["chunks"][0]["chunk_id"] == 1


def test_chunk_text_simple_strategy_does_not_load_model(monkeypatch):
    """B2: the model-free 'simple' strategy must not trigger a model load."""
    calls: list[str] = []
    captured: dict[str, object] = {}

    def fake_load(model_name, **_kwargs):
        calls.append(model_name)
        return "FAKE_MODEL"

    monkeypatch.setattr("phentrieve.embeddings.load_embedding_model", fake_load)
    _stub_pipeline(monkeypatch, captured)

    chunk_text_service(text="some clinical text", language="en", strategy="simple")

    assert calls == []
    assert captured["sbert"] is None


def test_chunk_text_model_load_failure_is_temporarily_unavailable(monkeypatch):
    """B2: a genuine model-load failure must surface as temporarily_unavailable
    (retryable), not invalid_input (which blames the caller's strategy)."""

    def boom(model_name, **_kwargs):
        raise RuntimeError("model weights unavailable")

    monkeypatch.setattr("phentrieve.embeddings.load_embedding_model", boom)

    with pytest.raises(McpToolError) as ei:
        chunk_text_service(text="x", language="en", strategy="sliding_window")
    assert ei.value.error_code == "upstream_unavailable"


def test_diagnostics_reports_cold_then_loaded_subsystems(monkeypatch):
    """D3: diagnostics probes the live caches -- embedding_model/vector_index
    read 'cold' before any load and 'loaded' after a search has warmed them,
    instead of a constant 'lazy'."""
    from api import dependencies
    from phentrieve.config import DEFAULT_MODEL

    # Keep the ontology probe deterministic and fast.
    monkeypatch.setattr(service_adapters, "_probe_ontology_data", lambda: "ok")

    # Cold: empty caches.
    monkeypatch.setattr(dependencies, "LOADED_SBERT_MODELS", {}, raising=False)
    monkeypatch.setattr(dependencies, "LOADED_RETRIEVERS", {}, raising=False)
    monkeypatch.setattr(dependencies, "MODEL_LOADING_STATUS", {}, raising=False)
    monkeypatch.setattr("phentrieve.embeddings._MODEL_REGISTRY", {}, raising=False)

    cold = service_adapters.diagnostics_service()
    assert cold["subsystems"]["embedding_model"] == "cold"
    assert cold["subsystems"]["vector_index"] == "cold"
    assert cold["status"] == "ok"  # cold is not an error

    # Warm: a search has populated the dependency caches.
    from phentrieve.config import DEFAULT_MULTI_VECTOR
    from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy

    default_key = dependencies.retriever_cache_key_for(
        resolve_retrieval_model_policy(DEFAULT_MODEL).model_name,
        DEFAULT_MULTI_VECTOR,
    )
    monkeypatch.setattr(
        dependencies, "LOADED_SBERT_MODELS", {DEFAULT_MODEL: object()}, raising=False
    )
    monkeypatch.setattr(
        dependencies, "LOADED_RETRIEVERS", {default_key: object()}, raising=False
    )

    warm = service_adapters.diagnostics_service()
    assert warm["subsystems"]["embedding_model"] == "loaded"
    assert warm["subsystems"]["vector_index"] == "loaded"


def test_diagnostics_probes_default_retriever_and_llm_api_keys(monkeypatch):
    """M9: vector_index uses default_retriever_loaded(); llm_backend probes API keys."""
    from api import dependencies

    monkeypatch.setattr(service_adapters, "_probe_ontology_data", lambda: "ok")
    monkeypatch.setattr(dependencies, "LOADED_SBERT_MODELS", {}, raising=False)
    monkeypatch.setattr(dependencies, "MODEL_LOADING_STATUS", {}, raising=False)
    monkeypatch.setattr("phentrieve.embeddings._MODEL_REGISTRY", {}, raising=False)
    # Non-default retriever key must still report cold.
    monkeypatch.setattr(
        dependencies, "LOADED_RETRIEVERS", {"retriever_for_other_multi=True": object()}
    )
    for var in ("PHENTRIEVE_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    unconfigured = service_adapters.diagnostics_service()
    assert unconfigured["subsystems"]["vector_index"] == "cold"
    assert unconfigured["subsystems"]["llm_backend"] == "unconfigured"
    assert unconfigured["status"] == "ok"  # unconfigured is not an error

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    configured = service_adapters.diagnostics_service()
    assert configured["subsystems"]["llm_backend"] == "configured"


def test_diagnostics_reports_loading_state(monkeypatch):
    """D3: a model mid-load reports 'loading', not 'cold' or 'loaded'."""
    from api import dependencies
    from phentrieve.config import DEFAULT_MODEL

    monkeypatch.setattr(service_adapters, "_probe_ontology_data", lambda: "ok")
    monkeypatch.setattr(dependencies, "LOADED_SBERT_MODELS", {}, raising=False)
    monkeypatch.setattr(dependencies, "LOADED_RETRIEVERS", {}, raising=False)
    monkeypatch.setattr(
        dependencies, "MODEL_LOADING_STATUS", {DEFAULT_MODEL: "loading"}, raising=False
    )
    monkeypatch.setattr("phentrieve.embeddings._MODEL_REGISTRY", {}, raising=False)

    out = service_adapters.diagnostics_service()
    assert out["subsystems"]["embedding_model"] == "loading"


def test_export_phenopacket_service_round_trips_case_id():
    out = export_phenopacket_service(
        case_id="CASE-1",
        case_label="demo",
        input_text=None,
        subject=None,
        phenotypes=[
            {"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "affirmed"},
            {
                "hpo_id": "HP:0001263",
                "label": "Global developmental delay",
                "assertion": "negated",
            },
        ],
        include_annotation_sidecar=True,
    )
    assert "phenopacket_json" in out
    packet = json.loads(out["phenopacket_json"])
    assert packet["id"] == "CASE-1"


def test_export_excludes_family_history_phenotypes():
    """LLM-1: a family-history mention is not a proband phenotypic feature and
    must not be folded into an affirmed feature on the subject."""
    out = export_phenopacket_service(
        case_id="CASE-2",
        case_label="demo",
        input_text=None,
        subject=None,
        phenotypes=[
            {"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "affirmed"},
            {
                "hpo_id": "HP:0000365",
                "label": "Hearing loss",
                "assertion": "family_history",
            },
        ],
        include_annotation_sidecar=False,
    )
    packet = json.loads(out["phenopacket_json"])
    feature_ids = {feat["type"]["id"] for feat in packet.get("phenotypicFeatures", [])}
    assert "HP:0001250" in feature_ids
    assert "HP:0000365" not in feature_ids


def test_coerce_drops_family_history_experiencer_even_with_present_assertion():
    """B2: experiencer, not assertion, now carries family-ness (B1 split them
    into separate axes). A family-history mention must be dropped even when
    its assertion is a normal, non-family value like 'present'."""
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest,
        {
            "hpo_id": "HP:0000365",
            "label": "Hearing loss",
            "assertion": "present",
            "experiencer": "family_history",
        },
        0,
    )
    assert out is None


def test_coerce_keeps_proband_experiencer():
    """Regression: a proband term (explicit or absent experiencer) is not
    dropped by the experiencer-based guard."""
    for experiencer in ("proband", None):
        p = {"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "present"}
        if experiencer is not None:
            p["experiencer"] = experiencer
        out = _coerce_export_phenotype(ExportPhenotypeRequest, p, 0)
        assert out is not None
        assert out.hpo_id == "HP:0001250"


def test_export_excludes_family_history_via_experiencer_mixed_proband():
    """Integration-style: export_phenopacket_service over a mixed
    proband+family input must yield zero family terms in the subject's
    PhenotypicFeatures, keyed off experiencer rather than assertion."""
    out = export_phenopacket_service(
        case_id="CASE-3",
        case_label="demo",
        input_text=None,
        subject=None,
        phenotypes=[
            {
                "hpo_id": "HP:0001250",
                "label": "Seizure",
                "assertion": "present",
                "experiencer": "proband",
            },
            {
                "hpo_id": "HP:0000365",
                "label": "Hearing loss",
                "assertion": "present",
                "experiencer": "family_history",
            },
        ],
        include_annotation_sidecar=False,
    )
    packet = json.loads(out["phenopacket_json"])
    feature_ids = {feat["type"]["id"] for feat in packet.get("phenotypicFeatures", [])}
    assert "HP:0001250" in feature_ids
    assert "HP:0000365" not in feature_ids


def test_other_person_finding_is_not_exported_onto_the_subject():
    # other_person_findings (e.g. a donor's hepatitis) are resolved like family
    # findings and must never become a phenotypic feature of the subject.
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest,
        {"hpo_id": "HP:0012115", "assertion": "present", "experiencer": "other"},
        0,
    )
    assert out is None


def test_absent_assertion_exports_as_negated_not_affirmed():
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest, {"hpo_id": "HP:0001250", "assertion": "absent"}, 0
    )
    assert out is not None and out.assertion_status == "negated"


def test_normal_assertion_exports_as_negated_excluded():
    # A normalcy verdict is a ruled-out abnormality -> excluded (negated).
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest, {"hpo_id": "HP:0001250", "assertion": "normal"}, 0
    )
    assert out is not None and out.assertion_status == "negated"


def test_uncertain_stays_uncertain_not_affirmed():
    # #399: uncertain must not be coerced to affirmed (observed).
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest, {"hpo_id": "HP:0001250", "assertion": "uncertain"}, 0
    )
    assert out.assertion_status == "uncertain"


def test_export_leaves_uncertain_out_of_the_packet():
    out = export_phenopacket_service(
        case_id="CASE-U",
        case_label=None,
        input_text=None,
        subject=None,
        phenotypes=[
            {"id": "HP:0001252", "name": "Hypotonia", "status": "uncertain"},
            {"id": "HP:0001250", "name": "Seizure", "status": "present"},
        ],
        include_annotation_sidecar=False,
    )
    feature_ids = [f["type"]["id"] for f in out["phenopacket"]["phenotypicFeatures"]]
    assert feature_ids == ["HP:0001250"]


@pytest.mark.parametrize(
    "phenotype",
    [
        {"hpo_id": "HP:0001250", "status": "unknown", "excluded": True},
        {"hpo_id": "HP:0001250", "assertion": "present", "excluded": True},
        {"hpo_id": "HP:0001250", "excluded": True},
    ],
)
def test_excluded_flag_exports_as_negated(phenotype):
    # #407: the extractor's ``excluded`` flag is authoritative.
    out = _coerce_export_phenotype(ExportPhenotypeRequest, phenotype, 0)
    assert out is not None and out.assertion_status == "negated"


@pytest.mark.parametrize("value", ["denied", "no", "negative", "excluded"])
def test_negation_synonyms_export_as_negated(value):
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest, {"hpo_id": "HP:0001250", "assertion": value}, 0
    )
    assert out is not None and out.assertion_status == "negated"


def test_present_assertion_affirmed():
    out = _coerce_export_phenotype(
        ExportPhenotypeRequest, {"hpo_id": "HP:0001250", "assertion": "present"}, 0
    )
    assert out.assertion_status == "affirmed"


def test_extract_service_resolves_none_language():
    # language=None must be resolved to a concrete code before the chunking
    # pipeline runs (the conjunction chunker calls language.lower()).
    captured = {}

    def fake_service(**kwargs):
        captured.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    extract_hpo_terms_service(
        text="The patient has seizures.",
        language=None,
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        service=fake_service,
    )
    assert captured["language"] is not None
    assert isinstance(captured["language"], str) and captured["language"]


def test_extract_llm_fallback_passes_resolved_language(monkeypatch):
    import api.config as api_config

    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development", raising=False)
    seen = {}

    def flaky_service(**kwargs):
        if kwargs.get("extraction_backend") == "llm":
            raise RuntimeError("backend down")
        seen.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    extract_hpo_terms_llm_service(
        text="Seizures and ataxia.",
        language=None,
        include_details=True,
        include_chunk_positions=True,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        llm_mode="two_phase",
        llm_internal_mode="whole_document_grounded",
        allow_standard_fallback=True,
        service=flaky_service,
    )
    assert seen.get("language")  # resolved, non-None, non-empty


def test_extract_service_uses_injected_service():
    captured = {}

    def fake_service(**kwargs):
        captured.update(kwargs)
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    out = extract_hpo_terms_service(
        text="hi",
        language="en",
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        service=fake_service,
    )
    assert out["aggregated_hpo_terms"] == []
    assert captured["extraction_backend"] == "standard"
    assert captured["num_results_per_chunk"] == 5


def test_extract_llm_falls_back_on_backend_error_when_allowed(monkeypatch):
    import api.config as api_config

    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development", raising=False)

    def flaky_service(**kwargs):
        if kwargs.get("extraction_backend") == "llm":
            raise RuntimeError("backend down")
        return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}

    out = extract_hpo_terms_llm_service(
        text="hi",
        language="en",
        include_details=True,
        include_chunk_positions=True,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        llm_mode="two_phase",
        llm_internal_mode="whole_document_grounded",
        allow_standard_fallback=True,
        service=flaky_service,
    )
    assert out["meta"]["fallback_reason"] == "llm_backend_error"


def test_extract_llm_reraises_backend_error_without_fallback(monkeypatch):
    import api.config as api_config

    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development", raising=False)

    def flaky_service(**kwargs):
        raise RuntimeError("backend down")

    with pytest.raises(RuntimeError):
        extract_hpo_terms_llm_service(
            text="hi",
            language="en",
            include_details=True,
            include_chunk_positions=True,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=False,
            service=flaky_service,
        )


def _llm_ok_service(**_kwargs):
    return {"meta": {}, "processed_chunks": [], "aggregated_hpo_terms": []}


def _call_llm_service(service):
    return extract_hpo_terms_llm_service(
        text="hi",
        language="en",
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        llm_mode="two_phase",
        llm_internal_mode="whole_document_grounded",
        allow_standard_fallback=False,
        service=service,
    )


def _http_request(client_ip: str):
    from starlette.requests import Request

    return Request({"type": "http", "headers": [], "client": (client_ip, 1234)})


def test_extract_llm_quota_is_per_client_ip_and_honors_enforce_flag(
    monkeypatch, tmp_path
):
    import api.config as api_config

    monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "development")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 1)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "q.db")
    )
    current = {"ip": "203.0.113.5"}
    monkeypatch.setattr(
        service_adapters, "get_http_request", lambda: _http_request(current["ip"])
    )

    out = _call_llm_service(_llm_ok_service)
    assert out["meta"]["quota_remaining"] == 0

    from api.llm_quota import QuotaExceededError

    with pytest.raises(QuotaExceededError):
        _call_llm_service(_llm_ok_service)

    # A different caller has its own bucket.
    current["ip"] = "198.51.100.7"
    assert _call_llm_service(_llm_ok_service)["meta"]["quota_remaining"] == 0


def test_extract_llm_backend_error_releases_quota(monkeypatch, tmp_path):
    import api.config as api_config

    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 1)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "q.db")
    )
    monkeypatch.setattr(
        service_adapters, "get_http_request", lambda: _http_request("203.0.113.5")
    )

    def failing(**_kwargs):
        raise RuntimeError("backend down")

    with pytest.raises(RuntimeError):
        _call_llm_service(failing)
    # The refunded unit is still usable.
    assert _call_llm_service(_llm_ok_service)["meta"]["quota_remaining"] == 0


def test_extract_llm_store_failure_is_temporarily_unavailable(monkeypatch):
    import api.config as api_config
    from api.llm_quota import QuotaStoreUnavailableError

    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(
        service_adapters, "get_http_request", lambda: _http_request("203.0.113.5")
    )

    def broken(**_kwargs):
        raise QuotaStoreUnavailableError("db down")

    monkeypatch.setattr(service_adapters, "reserve_llm_quota", broken)
    with pytest.raises(McpToolError) as excinfo:
        _call_llm_service(_llm_ok_service)
    assert excinfo.value.error_code == "upstream_unavailable"


def test_mcp_quota_subject_fails_closed_without_http_request(monkeypatch):
    """M8: missing HTTP request context fails closed instead of using mcp:stdio."""

    def no_request():
        raise RuntimeError("No active HTTP request")

    monkeypatch.setattr(service_adapters, "get_http_request", no_request)
    with pytest.raises(McpToolError) as excinfo:
        service_adapters._mcp_quota_subject_key()
    assert excinfo.value.error_code == "upstream_unavailable"


def test_duplicate_sync_retriever_loader_deleted():
    """M3: duplicate sync retriever/model loader helpers removed."""
    for name in (
        "_DEFAULT_RETRIEVER_LOCK",
        "_load_default_embedding_model",
        "_cached_default_retriever",
        "_cached_retriever_kwargs",
    ):
        assert not hasattr(service_adapters, name)


def test_extract_llm_checks_quota_before_loading_retriever_and_refunds_on_load_fail(
    monkeypatch, tmp_path
):
    """M3: LLM quota is checked before retriever load, and load failure refunds quota."""
    import anyio.from_thread

    import api.config as api_config
    from api.llm_quota import QuotaExceededError

    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 1)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "q.db")
    )
    monkeypatch.setattr(
        service_adapters, "get_http_request", lambda: _http_request("203.0.113.5")
    )
    monkeypatch.setattr(service_adapters, "_probe_llm_backend", lambda: "configured")

    events: list[str] = []

    def fail_retriever(fn, *_args, **_kwargs):
        events.append("load_retriever")
        raise RuntimeError("retriever unavailable")

    monkeypatch.setattr(anyio.from_thread, "run", fail_retriever)

    # First call: quota reserved, retriever load fails -> quota refunded!
    with pytest.raises(RuntimeError, match="retriever unavailable"):
        extract_hpo_terms_llm_service(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=False,
        )
    assert events == ["load_retriever"]

    # Refunded unit is still available to spend.
    assert _call_llm_service(_llm_ok_service)["meta"]["quota_remaining"] == 0

    # Now quota is exhausted -> retriever load must NOT be attempted!
    events.clear()
    with pytest.raises(QuotaExceededError):
        extract_hpo_terms_llm_service(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=False,
        )
    assert events == []


def test_standard_fallback_resolves_retriever_before_acquiring_slot(monkeypatch):
    """M3: _standard_fallback_result resolves retriever before acquiring inference_slots."""
    import anyio.from_thread

    from api import dependencies
    from api.services import text_processing_execution

    order: list[str] = []
    fake_retriever = type("R", (), {"model": object()})()

    def fake_from_thread_run(fn, *_args, **_kwargs):
        if fn is dependencies.get_dense_retriever_dependency:
            order.append("retriever")
            return fake_retriever
        if fn == text_processing_execution.inference_slots.acquire:
            order.append("acquire_slot")
            return None
        return None

    monkeypatch.setattr(anyio.from_thread, "run", fake_from_thread_run)
    monkeypatch.setattr(
        anyio.from_thread,
        "run_sync",
        lambda fn, *_a, **_kw: order.append("release_slot"),
    )
    monkeypatch.setattr(
        service_adapters,
        "run_full_text_service",
        lambda **_kwargs: {
            "meta": {},
            "processed_chunks": [],
            "aggregated_hpo_terms": [],
        },
    )

    service_adapters._standard_fallback_result(
        text="hi",
        language="en",
        include_details=False,
        include_chunk_positions=False,
        num_results_per_chunk=5,
        chunk_retrieval_threshold=0.5,
        fallback_meta={"fallback_reason": "test"},
        service=service_adapters.run_full_text_service,
    )
    assert order == ["retriever", "acquire_slot", "release_slot"]


def test_coerce_export_phenotype_preserves_evidence_and_validates_chunk_ids():
    """M6: forwards certainty/evidence_text/text_attributions and validates chunk_ids."""
    coerced = _coerce_export_phenotype(
        ExportPhenotypeRequest,
        {
            "hpo_id": "HP:0001250",
            "label": "Seizure",
            "assertion": "affirmed",
            "certainty": "confirmed",
            "evidence_text": "generalized tonic-clonic seizure",
            "chunk_ids": [True, 1, False, 3],
            "text_attributions": [
                {
                    "chunk_idx": 0,
                    "start_char": 0,
                    "end_char": 7,
                    "matched_text_in_chunk": "Seizure",
                }
            ],
        },
        0,
    )
    assert coerced.certainty == "confirmed"
    assert coerced.evidence_text == "generalized tonic-clonic seizure"
    assert coerced.source_chunk_ids == [1, 3]
    assert len(coerced.text_attributions) == 1
    assert coerced.text_attributions[0].chunk_id == 1

    with pytest.raises(McpToolError) as ei:
        _coerce_export_phenotype(
            ExportPhenotypeRequest,
            {"hpo_id": "HP:0001250", "chunk_ids": "1,2"},
            0,
        )
    assert ei.value.error_code == "invalid_input"

    with pytest.raises(McpToolError) as ei2:
        _coerce_export_phenotype(
            ExportPhenotypeRequest,
            {"hpo_id": "HP:0001250", "text_attributions": "bad"},
            0,
        )
    assert ei2.value.error_code == "invalid_input"


@pytest.mark.asyncio
async def test_search_hpo_terms_service_passes_timeout(monkeypatch):
    """M7: search_hpo_terms_service enforces 30.0s timeout on run_inference_in_thread."""
    from api import dependencies
    from api.services import text_processing_execution

    captured: dict[str, object] = {}

    async def fake_retriever(**_kwargs):
        return object()

    async def fake_run(fn, **kwargs):
        captured.update(kwargs)
        return {"results": []}

    monkeypatch.setattr(dependencies, "get_dense_retriever_dependency", fake_retriever)
    monkeypatch.setattr(text_processing_execution, "run_inference_in_thread", fake_run)

    await service_adapters.search_hpo_terms_service(
        text="seizures",
        language="en",
        num_results=5,
        similarity_threshold=0.3,
        include_details=False,
    )
    assert captured["timeout_seconds"] == 30.0


def test_extract_llm_retriever_503_reraises_and_refunds_without_fallback(
    monkeypatch, tmp_path
):
    """Retriever 503 must refund quota and propagate as upstream_unavailable, not fallback."""
    import asyncio

    import anyio.from_thread
    from starlette.exceptions import HTTPException as StarletteHTTPException

    import api.config as api_config
    from api.mcp.envelope import run_mcp_tool

    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 1)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "q.db")
    )
    monkeypatch.setattr(
        service_adapters, "get_http_request", lambda: _http_request("203.0.113.5")
    )

    fallback_called = False

    def fail_fallback(**_kwargs):
        nonlocal fallback_called
        fallback_called = True
        raise AssertionError("fallback must not run on retriever 503")

    monkeypatch.setattr(service_adapters, "_standard_fallback_result", fail_fallback)

    def raise_503(_fn, *_args, **_kwargs):
        raise StarletteHTTPException(status_code=503, detail="Vector index unavailable")

    monkeypatch.setattr(anyio.from_thread, "run", raise_503)

    with pytest.raises(StarletteHTTPException) as excinfo:
        extract_hpo_terms_llm_service(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=True,
        )
    assert excinfo.value.status_code == 503
    assert fallback_called is False

    # Verify run_mcp_tool maps the re-raised 503 to retryable upstream_unavailable.
    async def _call_through_envelope():
        return extract_hpo_terms_llm_service(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=True,
        )

    tool_result = asyncio.run(
        run_mcp_tool("extract_hpo_terms_llm", _call_through_envelope)
    )
    envelope = tool_result.structured_content
    assert envelope["success"] is False
    assert envelope["error_code"] == "upstream_unavailable"
    assert envelope["retryable"] is True

    # Quota was refunded on both 503s, so the unit is still available.
    assert _call_llm_service(_llm_ok_service)["meta"]["quota_remaining"] == 0


def test_standard_fallback_aborts_when_cancelled_after_retriever_or_slot(monkeypatch):
    """Abandoned fallback threads stop before inference and release any acquired slot."""
    import anyio.from_thread

    from api import dependencies
    from api.services import text_processing_execution
    from phentrieve.text_processing.full_text_service import LLMCancelToken

    # Case 1: cancelled while resolving retriever -> raises before acquiring slot.
    token1 = LLMCancelToken()
    events1: list[str] = []

    def run_cancel_on_retriever(fn, *_args, **_kwargs):
        if fn is dependencies.get_dense_retriever_dependency:
            events1.append("retriever")
            token1.set()
            return type("R", (), {"model": object()})()
        events1.append("unexpected_acquire")
        return None

    monkeypatch.setattr(anyio.from_thread, "run", run_cancel_on_retriever)
    monkeypatch.setattr(
        service_adapters,
        "run_full_text_service",
        lambda **_kwargs: events1.append("service") or {},
    )

    with pytest.raises(TimeoutError):
        service_adapters._standard_fallback_result(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            fallback_meta={"fallback_reason": "test"},
            service=service_adapters.run_full_text_service,
            cancel_event=token1,
        )
    assert events1 == ["retriever"]

    # Case 2: cancelled while waiting for inference slot -> raises and releases slot.
    token2 = LLMCancelToken()
    events2: list[str] = []

    def run_cancel_on_slot(fn, *_args, **_kwargs):
        if fn is dependencies.get_dense_retriever_dependency:
            events2.append("retriever")
            return type("R", (), {"model": object()})()
        if fn == text_processing_execution.inference_slots.acquire:
            events2.append("acquire_slot")
            token2.set()
            return None
        return None

    monkeypatch.setattr(anyio.from_thread, "run", run_cancel_on_slot)
    monkeypatch.setattr(
        anyio.from_thread,
        "run_sync",
        lambda fn, *_a, **_kw: events2.append("release_slot"),
    )
    monkeypatch.setattr(
        service_adapters,
        "run_full_text_service",
        lambda **_kwargs: events2.append("service") or {},
    )

    with pytest.raises(TimeoutError):
        service_adapters._standard_fallback_result(
            text="hi",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            fallback_meta={"fallback_reason": "test"},
            service=service_adapters.run_full_text_service,
            cancel_event=token2,
        )
    assert events2 == ["retriever", "acquire_slot", "release_slot"]


def test_extract_llm_unconfigured_backend_is_typed_and_not_retryable(monkeypatch):
    import asyncio

    from api.mcp.envelope import run_mcp_tool

    monkeypatch.setattr(service_adapters, "_probe_llm_backend", lambda: "unconfigured")

    async def _call():
        return extract_hpo_terms_llm_service(
            text="Patient has seizures.",
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=False,
        )

    tool_result = asyncio.run(run_mcp_tool("extract_hpo_terms_llm", _call))
    envelope = tool_result.structured_content
    assert envelope["success"] is False
    assert envelope["error_code"] == "upstream_unavailable"
    assert envelope["retryable"] is False
    assert envelope["recovery_action"] == "reformulate_input"
    assert envelope["llm_backend"] == "unconfigured"
