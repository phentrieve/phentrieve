"""The installed google-genai SDK against a local server: fakes hide SDK changes."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from phentrieve.llm.providers.gemini import GeminiStructuredOutputProvider

pytest.importorskip("google.genai")
pytestmark = pytest.mark.unit


def _provider(monkeypatch, port: int, **kwargs) -> GeminiStructuredOutputProvider:
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{port}")
    return GeminiStructuredOutputProvider(
        model_name="gemini-test-preview", api_key="test-key", **kwargs
    )


def test_requests_go_to_the_beta_api(monkeypatch) -> None:
    """Preview models exist only on v1beta; google-genai 3 defaults to v1."""
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            paths.append(self.path)
            body = json.dumps({"totalTokens": 7}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = _provider(monkeypatch, server.server_port)
        usage = provider.count_tokens(system_prompt="", user_prompt="ataxia")
    finally:
        server.shutdown()
        server.server_close()

    assert usage["total_tokens"] == 7
    assert paths == ["/v1beta/models/gemini-test-preview:countTokens"]


def test_connection_errors_are_retried(monkeypatch) -> None:
    """The SDK raises them unwrapped, as errors of the HTTP library it uses."""
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        port = server.server_port
    delays: list[float] = []
    monkeypatch.setattr("phentrieve.llm.providers.gemini.time.sleep", delays.append)
    provider = _provider(monkeypatch, port, transient_retries=2)

    with pytest.raises(Exception) as info:
        provider.count_tokens(system_prompt="", user_prompt="ataxia")

    assert type(info.value).__name__ == "ConnectError"
    assert len(delays) == 2
