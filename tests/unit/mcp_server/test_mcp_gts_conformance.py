"""GTS Core rules that the tool surface and the HTTP transport must meet."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tomllib
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from api.mcp.envelope import MAX_RESPONSE_BYTES, run_mcp_tool
from api.mcp.facade import create_phentrieve_mcp
from api.mcp.server import build_mcp_asgi, mount_phentrieve_mcp_facade
from api.version import get_api_version

_REPO_ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.unit

_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1.0.0"},
    },
}
_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def _tools():
    return asyncio.run(create_phentrieve_mcp().list_tools())


def test_no_tool_name_carries_the_server_prefix():
    """GTS-CORE-NAM-02: the gateway adds the namespace, the server does not."""
    assert not [t.name for t in _tools() if t.name.startswith("phentrieve_")]


def test_every_input_property_is_documented_with_examples():
    """GTS-CORE-SCH-01/-02: descriptions everywhere, examples on required/array."""
    for tool in _tools():
        schema = tool.parameters
        required = set(schema.get("required") or [])
        for name, prop in schema["properties"].items():
            assert prop.get("description"), f"{tool.name}.{name}"
            is_array = prop.get("type") == "array" or any(
                b.get("type") == "array" for b in prop.get("anyOf") or []
            )
            if name in required or is_array:
                assert prop.get("examples"), f"{tool.name}.{name}"


def test_output_schemas_describe_the_envelope():
    """GTS-CORE-SCH-04: a published outputSchema names success, result(s), _meta."""
    for tool in _tools():
        props = tool.output_schema["properties"]
        assert {"success", "_meta"} <= props.keys(), tool.name
        assert {"result", "results"} & props.keys(), tool.name


@pytest.fixture
def client():
    app = build_mcp_asgi(create_phentrieve_mcp())
    with TestClient(app, base_url="http://127.0.0.1:8734") as c:
        yield c


def test_mcp_is_stateless_json(client):
    """GTS-CORE-TRN-01/-02: /mcp answers JSON, without redirect or session id."""
    resp = client.post("/mcp", json=_INIT, headers=_HEADERS, follow_redirects=False)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert "mcp-session-id" not in resp.headers


def test_foreign_origin_is_rejected(client):
    """GTS-CORE-TRN-04: DNS-rebinding protection."""
    headers = {**_HEADERS, "Origin": "https://gts-check.invalid"}
    assert client.post("/mcp", json=_INIT, headers=headers).status_code == 403


def test_health_reports_status_version_transport(client):
    """GTS-OPS-HLT-01 and GTS-CORE-VER-02: /health matches serverInfo.version."""
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["version"] == get_api_version()
    assert body["transport"] == "streamable-http-stateless"


def test_mounted_facade_serves_mcp_without_redirect():
    """GTS-CORE-TRN-01 on the API: /mcp itself, not a 307 to /mcp/."""
    app = FastAPI()
    mount_phentrieve_mcp_facade(app)
    mcp_app = app.state.phentrieve_mcp_http_app

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with mcp_app.router.lifespan_context(_app):
            yield

    app.router.lifespan_context = lifespan
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        resp = c.post("/mcp", json=_INIT, headers=_HEADERS, follow_redirects=False)
    assert resp.status_code == 200
    assert resp.json()["result"]["serverInfo"]["name"] == "phentrieve"


def test_every_tool_description_fits_genefoundry_budget():
    """GeneFoundry community admission requires len(description) <= 300."""
    for tool in _tools():
        assert tool.description, tool.name
        assert len(tool.description) <= 300, (
            f"{tool.name} description is {len(tool.description)} chars (> 300)"
        )


def test_server_json_registry_manifest():
    """Root server.json stays synced with api/pyproject.toml and registered tools."""
    manifest = json.loads((_REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    api_pyproject = tomllib.loads(
        (_REPO_ROOT / "api" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert manifest["version"] == api_pyproject["project"]["version"]
    assert manifest["remotes"][0]["url"] == "https://phentrieve.org/mcp"

    gf = manifest["_meta"]["io.modelcontextprotocol.registry/publisher-provided"][
        "genefoundry"
    ]
    registered_names = {t.name for t in _tools()}
    free_text_tools = gf["data_egress"]["tools_sending_free_text"]
    assert free_text_tools
    assert set(free_text_tools) <= registered_names


def test_well_known_genefoundry_metadata():
    """frontend/public/.well-known/genefoundry.json declares namespace and consent."""
    path = _REPO_ROOT / "frontend" / "public" / ".well-known" / "genefoundry.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["namespace"] == "phentrieve"
    assert isinstance(data["github_login"], str) and data["github_login"].strip()
    assert data["probe_consent"] is True


def test_response_size_guard_rejects_oversized_payload():
    """Responses exceeding the 256 KiB ceiling fail with a structured error envelope."""

    async def oversized_call():
        return {"result": {"blob": "x" * (MAX_RESPONSE_BYTES + 1024)}}

    res = asyncio.run(
        run_mcp_tool("export_phenopacket", oversized_call, response_mode="full")
    )
    assert res.is_error is True
    envelope = res.structured_content
    assert envelope["success"] is False
    assert envelope["error_code"] == "invalid_input"
    assert envelope["recovery_action"] == "reformulate_input"
    assert envelope["_meta"]["tool"] == "export_phenopacket"
    assert len(json.dumps(envelope).encode("utf-8")) <= MAX_RESPONSE_BYTES
