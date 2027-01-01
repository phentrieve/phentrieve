"""The quota rule against a real provider: only a returned response is charged."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

import api.config as api_config
from api.llm_quota import hash_subject_key, read_llm_quota
from api.main import app
from api.services import text_processing_execution
from phentrieve.llm.providers.base import LLMProvider
from phentrieve.llm.providers.ollama import OllamaStructuredOutputProvider
from phentrieve.text_processing.full_text_service import (
    LLMCancelToken,
    _stop_when_cancelled,
)

pytest.importorskip("mcp")

from api.mcp import service_adapters  # noqa: E402

pytestmark = pytest.mark.unit

CLIENT_IP = "203.0.113.7"
TEXT = "The patient has seizures."


def _chat_body(content: str, done_reason: str = "stop") -> dict:
    return {
        "message": {"content": content},
        "done_reason": done_reason,
        "prompt_eval_count": 10,
        "eval_count": 5,
    }


@pytest.fixture
def ollama_server(monkeypatch):
    """A local Ollama endpoint that answers every chat with ``reply``."""
    state: dict = {"replies": [(200, _chat_body('{"phenotypes": []}'))], "calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            replies = state["replies"]
            status, body = replies[min(state["calls"], len(replies) - 1)]
            state["calls"] += 1
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    target = SimpleNamespace(
        provider="ollama", model="fake-model", base_url=state["url"]
    )
    for module in (text_processing_execution, service_adapters):
        monkeypatch.setattr(module, "resolve_public_llm_target", lambda: target)
    monkeypatch.setattr(LLMProvider, "_next_retry_delay", lambda *_: 0.0)
    yield state
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture(autouse=True)
def quota_env(monkeypatch, tmp_path):
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 5)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "quota.db")
    )
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_PEPPER", "pepper")
    monkeypatch.setattr(api_config, "PHENTRIEVE_TRUSTED_PROXY_CIDRS", "")


def _used() -> int:
    return read_llm_quota(
        subject_key=hash_subject_key(CLIENT_IP), daily_limit=5
    ).quota_used


def _run_rest(monkeypatch) -> bool:
    """POST one LLM request; return whether it succeeded."""
    monkeypatch.setattr(
        text_processing_execution,
        "get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    with TestClient(
        app, raise_server_exceptions=False, client=(CLIENT_IP, 50000)
    ) as client:
        response = client.post(
            "/api/v1/text/process",
            json={
                "text": TEXT,
                "language": "en",
                "extraction_backend": "llm",
                "chunking_strategy": "simple",
            },
        )
    # 503 makes the frontend suggest the standard backend; 500 would not.
    assert response.status_code in {200, 503}, response.text
    return response.status_code == 200


def _run_mcp(monkeypatch) -> bool:
    """Call the MCP LLM tool's service once; return whether it succeeded."""
    monkeypatch.setattr(service_adapters, "_mcp_quota_subject_key", _subject_key)
    monkeypatch.setattr(service_adapters, "_probe_llm_backend", lambda: "configured")
    monkeypatch.setattr(
        service_adapters,
        "_resolve_retriever_from_thread",
        lambda: {
            "retriever": MagicMock(),
            "sbert_model_for_semantic_chunking": MagicMock(),
        },
    )
    monkeypatch.setattr(
        service_adapters,
        "get_default_chunk_pipeline_config",
        lambda: [{"type": "sentence"}],
    )
    try:
        service_adapters.extract_hpo_terms_llm_service(
            text=TEXT,
            language="en",
            include_details=False,
            include_chunk_positions=False,
            num_results_per_chunk=5,
            chunk_retrieval_threshold=0.5,
            llm_mode="two_phase",
            llm_internal_mode="whole_document_grounded",
            allow_standard_fallback=False,
        )
    except Exception:
        return False
    return True


def _subject_key() -> str:
    return hash_subject_key(CLIENT_IP)


both_paths = pytest.mark.parametrize("run", [_run_rest, _run_mcp])


@both_paths
@pytest.mark.parametrize("status_code", [401, 429, 503])
def test_request_the_provider_rejects_is_not_charged(
    monkeypatch, ollama_server, run, status_code
):
    ollama_server["replies"] = [(status_code, {"error": "rejected"})]
    assert not run(monkeypatch)
    assert ollama_server["calls"] >= 1
    assert _used() == 0


@both_paths
def test_unreachable_provider_is_not_charged(monkeypatch, ollama_server, run):
    def refuse(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    provider_client = SimpleNamespace(post=refuse)
    monkeypatch.setattr(
        OllamaStructuredOutputProvider, "_get_client", lambda _self: provider_client
    )
    assert not run(monkeypatch)
    assert _used() == 0


@both_paths
@pytest.mark.parametrize(
    "body",
    [
        _chat_body('{"unexpected": 1}'),
        _chat_body('{"phenotypes": [{"phrase": "sei', done_reason="length"),
    ],
    ids=["fails_validation", "truncated"],
)
def test_unusable_response_is_charged(monkeypatch, ollama_server, run, body):
    ollama_server["replies"] = [(200, body)]
    assert not run(monkeypatch)
    assert _used() == 1


@both_paths
def test_rejection_after_a_returned_response_is_charged(
    monkeypatch, ollama_server, run
):
    ollama_server["replies"] = [
        (200, _chat_body('{"unexpected": 1}')),
        (503, {"error": "overloaded"}),
    ]
    assert not run(monkeypatch)
    assert _used() == 1


@both_paths
def test_successful_request_is_charged_once(monkeypatch, ollama_server, run):
    assert run(monkeypatch)
    assert _used() == 1


# --------------------------------------------------------------------------- #
# The counter itself
# --------------------------------------------------------------------------- #
class _Provider(LLMProvider):
    """Provider whose request outcomes are scripted per attempt."""

    def __init__(self, *outcomes, parse=lambda response: response):
        super().__init__()
        self.outcomes = list(outcomes)
        self.parse = parse
        self.transient_retries = 1
        self.retry_max_backoff_seconds = 0.0

    def complete(self, messages):
        raise NotImplementedError

    def run_structured_prompt(self, **_kwargs):
        def call():
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return self._run_structured_with_recovery(
            invoke=lambda _tokens: self._run_with_transient_retry(
                call=call, is_retryable=lambda _exc: True, provider_label="Fake"
            ),
            parse=self.parse,
            initial_output_tokens=1,
            max_output_tokens=1,
            structured_retries=0,
            structured_retry_token_multiplier=1,
        )


def _paid_calls(provider) -> int:
    token = LLMCancelToken()
    guarded = _stop_when_cancelled(provider.run_structured_prompt, token, provider)
    with pytest.raises(Exception):  # noqa: B017 - only the count matters here
        guarded()
    return token.llm_calls_started


def _http_error(status_code: int) -> httpx.HTTPStatusError:
    exc = httpx.HTTPStatusError(
        "rejected",
        request=httpx.Request("POST", "http://llm"),
        response=httpx.Response(status_code),
    )
    exc.status_code = status_code
    return exc


@pytest.mark.parametrize(
    ("outcomes", "paid"),
    [
        ([_http_error(503), _http_error(503)], 0),
        ([httpx.ConnectError("x"), httpx.ConnectError("x")], 0),
        ([httpx.ConnectTimeout("x"), httpx.ConnectTimeout("x")], 0),
        ([httpx.ReadTimeout("x"), httpx.ReadTimeout("x")], 1),
        # The provider may have finished the first attempt.
        ([httpx.ReadTimeout("x"), _http_error(503)], 1),
    ],
)
def test_only_attempts_that_can_have_generated_are_paid(outcomes, paid):
    assert _paid_calls(_Provider(*outcomes)) == paid


def test_a_paid_call_does_not_make_the_next_rejection_paid():
    token = LLMCancelToken()
    provider = _Provider(
        MagicMock(), _http_error(503), _http_error(503), parse=lambda r: r
    )
    guarded = _stop_when_cancelled(provider.run_structured_prompt, token, provider)
    guarded()
    assert token.llm_calls_started == 1
    with pytest.raises(httpx.HTTPStatusError):
        guarded()
    assert token.llm_calls_started == 1


def test_a_running_call_counts_until_it_is_rejected():
    token = LLMCancelToken()
    seen: list[int] = []
    provider = SimpleNamespace(last_call_billable=False)

    def rejected():
        seen.append(token.llm_calls_started)
        raise ConnectionError

    with pytest.raises(ConnectionError):
        _stop_when_cancelled(rejected, token, provider)()
    assert seen == [1]
    assert token.llm_calls_started == 0


def test_failure_of_a_provider_without_accounting_stays_charged():
    token = LLMCancelToken()

    def failing():
        raise RuntimeError

    with pytest.raises(RuntimeError):
        _stop_when_cancelled(failing, token, object())()
    assert token.llm_calls_started == 1
