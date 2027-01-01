"""Quota accounting: when a request is charged, to whom, and whether at all."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import api.config as api_config
from api.llm_quota import anonymous_subject_key, hash_subject_key, read_llm_quota
from api.main import app
from api.routers import text_processing_router

pytestmark = pytest.mark.unit

CLIENT_IP = "203.0.113.7"


@pytest.fixture(autouse=True)
def quota_env(monkeypatch, tmp_path):
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_ENFORCE", "true")
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_DAILY_LIMIT", 2)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_LLM_QUOTA_DB_PATH", str(tmp_path / "quota.db")
    )
    monkeypatch.setattr(api_config, "PHENTRIEVE_LLM_QUOTA_PEPPER", "pepper")
    monkeypatch.setattr(api_config, "PHENTRIEVE_TRUSTED_PROXY_CIDRS", "")


def _used() -> int:
    return read_llm_quota(
        subject_key=hash_subject_key(CLIENT_IP), daily_limit=2
    ).quota_used


def _post_llm(monkeypatch, service):
    monkeypatch.setattr(
        "api.services.text_processing_execution.get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        "api.services.text_processing_execution.run_full_text_service", service
    )
    with TestClient(
        app, raise_server_exceptions=False, client=(CLIENT_IP, 50000)
    ) as client:
        return client.post(
            "/api/v1/text/process",
            json={"text": "Seizures.", "language": "en", "extraction_backend": "llm"},
        )


@pytest.mark.parametrize(("calls_started", "charged"), [(0, 0), (3, 1)])
def test_failure_is_charged_only_after_a_paid_call(monkeypatch, calls_started, charged):
    def failing(**kwargs):
        kwargs["cancel_event"].llm_calls_started = calls_started
        raise RuntimeError("provider exploded")

    assert _post_llm(monkeypatch, failing).status_code == 500
    assert _used() == charged


def test_repeated_failures_after_spend_exhaust_the_quota(monkeypatch):
    def failing(**kwargs):
        kwargs["cancel_event"].llm_calls_started = 1
        raise RuntimeError("provider exploded in phase 2")

    codes = [_post_llm(monkeypatch, failing).status_code for _ in range(4)]
    assert codes == [500, 500, 429, 429]


@pytest.mark.parametrize(("calls_started", "charged"), [(0, 0), (1, 1)])
def test_timeout_is_charged_only_after_a_paid_call(monkeypatch, calls_started, charged):
    monkeypatch.setattr(text_processing_router, "_timeout_seconds", lambda *_: 0.1)

    async def slow(_request, cancel_event):
        cancel_event.llm_calls_started = calls_started
        await asyncio.sleep(5)

    monkeypatch.setattr(
        "api.services.text_processing_execution.process_text_via_shared_service", slow
    )
    assert _post_llm(monkeypatch, MagicMock()).status_code == 504
    assert _used() == charged


# --------------------------------------------------------------------------- #
# Anonymous subject
# --------------------------------------------------------------------------- #
def _key(client_ip: str) -> str | None:
    return anonymous_subject_key(
        Request({"type": "http", "headers": [], "client": (client_ip, 1)})
    )


def test_ipv6_clients_are_keyed_by_their_64_prefix():
    assert _key("2001:db8:1:2::1") == _key("2001:db8:1:2:ffff:abcd:1:9")
    assert _key("2001:db8:1:2::1") != _key("2001:db8:1:3::1")


def test_forged_first_forwarded_header_does_not_change_the_key(monkeypatch):
    """A proxy may append its own X-Forwarded-For line after the client's."""
    monkeypatch.setattr(api_config, "PHENTRIEVE_TRUSTED_PROXY_CIDRS", "10.0.0.0/8")
    headers = [
        (b"x-forwarded-for", b"192.0.2.99"),
        (b"x-forwarded-for", b"198.51.100.1"),
    ]
    request = Request({"type": "http", "headers": headers, "client": ("10.0.0.2", 1)})
    assert anonymous_subject_key(request) == hash_subject_key("198.51.100.1")


def test_ipv4_clients_keep_their_own_key():
    assert _key("198.51.100.1") == hash_subject_key("198.51.100.1")
    assert _key("198.51.100.1") != _key("198.51.100.2")
    # Mapped addresses all lie in one /64 but are different IPv4 clients.
    assert _key("::ffff:198.51.100.1") == _key("198.51.100.1")
    assert _key("::ffff:198.51.100.1") != _key("::ffff:198.51.100.2")


# --------------------------------------------------------------------------- #
# PHENTRIEVE_LLM_QUOTA_ENFORCE
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "parsed", "warns"),
    [
        ("true", "true", False),
        (" True ", "true", False),
        ("1", "true", False),
        ("yes", "true", False),
        ("on", "true", False),
        ("false", "false", False),
        ("0", "false", False),
        ("off", "false", False),
        ("", "", False),
        ("ture", "", True),
    ],
)
def test_enforce_flag_accepts_the_usual_boolean_words(
    monkeypatch, caplog, raw, parsed, warns
):
    monkeypatch.setenv("PHENTRIEVE_LLM_QUOTA_ENFORCE", raw)
    assert api_config._env_tristate("PHENTRIEVE_LLM_QUOTA_ENFORCE") == parsed
    assert ("PHENTRIEVE_LLM_QUOTA_ENFORCE" in caplog.text) is warns
