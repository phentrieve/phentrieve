"""Integration tests for the auth router (register/verify/login/refresh/reset)."""

import logging
import re
import smtplib

import pytest
from fastapi.testclient import TestClient

import api.config as api_config
from api.main import create_app

pytestmark = pytest.mark.unit

_PASSWORD = "Sup3rSecret9"


@pytest.fixture
def auth_client(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_ENABLED", True)
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_JWT_SECRET", "t" * 48)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_AUTH_DB_PATH", str(tmp_path / "users.db")
    )
    monkeypatch.setattr(api_config, "PHENTRIEVE_EMAIL_BACKEND", "console")
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_COOKIE_SECURE", False)
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_COOKIE_SAMESITE", "lax")
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_MAX_FAILED_ATTEMPTS", 3)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_BASE_URL", "http://localhost:5734"
    )
    caplog.set_level(logging.INFO, logger="api.auth.email")
    return TestClient(create_app())


def _link_token(caplog, kind: str) -> str:
    match = re.search(rf"/{kind}\?token=(\S+)", caplog.text)
    assert match is not None, f"no {kind} link logged"
    return match.group(1)


def _register(client, caplog, email="a@ex.com"):
    r = client.post(
        "/api/v1/auth/register", json={"email": email, "password": _PASSWORD}
    )
    assert r.status_code == 201
    return _link_token(caplog, "verify")


def test_register_verify_login_me_flow(auth_client, caplog):
    token = _register(auth_client, caplog)

    assert (
        auth_client.post("/api/v1/auth/verify", json={"token": token}).status_code
        == 200
    )

    r = auth_client.post(
        "/api/v1/auth/login", json={"email": "a@ex.com", "password": _PASSWORD}
    )
    assert r.status_code == 200
    access = r.json()["access_token"]
    assert r.json()["user"]["is_verified"] is True
    assert auth_client.cookies.get("refresh_token")

    me = auth_client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {access}"}
    )
    assert me.status_code == 200
    assert me.json() == {"email": "a@ex.com", "is_verified": True}


def test_me_requires_token(auth_client):
    assert auth_client.get("/api/v1/auth/me").status_code == 401


def test_verify_invalid_token(auth_client):
    assert (
        auth_client.post("/api/v1/auth/verify", json={"token": "bogus"}).status_code
        == 400
    )


def test_login_wrong_password_then_lockout(auth_client, caplog):
    _register(auth_client, caplog)
    for _ in range(3):
        r = auth_client.post(
            "/api/v1/auth/login", json={"email": "a@ex.com", "password": "wrongpass1"}
        )
        assert r.status_code == 401
    # Account now locked: even the correct password is rejected, with the same
    # 401 as a wrong password so lock state does not reveal the account.
    r = auth_client.post(
        "/api/v1/auth/login", json={"email": "a@ex.com", "password": _PASSWORD}
    )
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid email or password."


def test_no_user_enumeration_on_register_existing(auth_client, caplog):
    _register(auth_client, caplog)
    r = auth_client.post(
        "/api/v1/auth/register", json={"email": "a@ex.com", "password": _PASSWORD}
    )
    assert r.status_code == 201  # same generic response


def test_refresh_rotates_and_logout_revokes(auth_client, caplog):
    token = _register(auth_client, caplog)
    auth_client.post("/api/v1/auth/verify", json={"token": token})
    auth_client.post(
        "/api/v1/auth/login", json={"email": "a@ex.com", "password": _PASSWORD}
    )
    csrf = auth_client.cookies.get("csrf_token")

    # Refresh without CSRF header -> 403
    assert auth_client.post("/api/v1/auth/refresh").status_code == 403

    # Refresh with CSRF header -> new access token
    r = auth_client.post("/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf})
    assert r.status_code == 200
    assert r.json()["access_token"]

    # Logout revokes; subsequent refresh fails
    csrf2 = auth_client.cookies.get("csrf_token")
    assert (
        auth_client.post(
            "/api/v1/auth/logout", headers={"X-CSRF-Token": csrf2}
        ).status_code
        == 200
    )
    csrf3 = auth_client.cookies.get("csrf_token")
    r = auth_client.post("/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf3 or "x"})
    assert r.status_code in (401, 403)


def test_password_reset_flow(auth_client, caplog):
    token = _register(auth_client, caplog)
    auth_client.post("/api/v1/auth/verify", json={"token": token})

    r = auth_client.post(
        "/api/v1/auth/password-reset/request", json={"email": "a@ex.com"}
    )
    assert r.status_code == 200
    reset_token = _link_token(caplog, "reset-password")

    new_password = "Br4ndNewPass"
    r = auth_client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_token, "new_password": new_password},
    )
    assert r.status_code == 200

    # Old password fails, new password works.
    assert (
        auth_client.post(
            "/api/v1/auth/login", json={"email": "a@ex.com", "password": _PASSWORD}
        ).status_code
        == 401
    )
    assert (
        auth_client.post(
            "/api/v1/auth/login",
            json={"email": "a@ex.com", "password": new_password},
        ).status_code
        == 200
    )


def test_weak_password_rejected(auth_client):
    r = auth_client.post(
        "/api/v1/auth/register", json={"email": "b@ex.com", "password": "short"}
    )
    assert r.status_code == 422


def test_register_survives_email_send_failure(auth_client, monkeypatch, caplog):
    """A delivery failure must not turn registration into a 500.

    Account endpoints are non-enumerating: a refused recipient / SMTP outage
    must be logged for operators but still return the generic 201, otherwise the
    SPA shows a hard error and the verification email is never (re)sendable.
    """
    import api.auth.router as auth_router

    class _BoomSender:
        async def send(self, *, to, subject, text):
            raise smtplib.SMTPRecipientsRefused({to: (550, b"blocked (MBL-R)")})

    monkeypatch.setattr(auth_router, "get_email_sender", lambda: _BoomSender())
    caplog.set_level(logging.ERROR, logger="api.auth.router")

    r = auth_client.post(
        "/api/v1/auth/register",
        json={"email": "boom@ex.com", "password": _PASSWORD},
    )
    assert r.status_code == 201
    # Operators still get a signal in the logs, without the personal address.
    assert "Failed to send account email (smtp_code=550)" in caplog.text
    assert "SMTPRecipientsRefused" in caplog.text
    assert "boom@ex.com" not in caplog.text


def test_password_reset_survives_email_send_failure(auth_client, monkeypatch, caplog):
    """Password-reset request must also tolerate a delivery failure."""
    import api.auth.router as auth_router

    _register(auth_client, caplog)

    class _BoomSender:
        async def send(self, *, to, subject, text):
            raise smtplib.SMTPException("smtp down")

    monkeypatch.setattr(auth_router, "get_email_sender", lambda: _BoomSender())
    caplog.set_level(logging.ERROR, logger="api.auth.router")
    caplog.clear()

    r = auth_client.post(
        "/api/v1/auth/password-reset/request", json={"email": "a@ex.com"}
    )
    assert r.status_code == 200
    assert "SMTPException" in caplog.text
    assert "a@ex.com" not in caplog.text


def _login(client, email="a@ex.com", password=_PASSWORD):
    return client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )


def _refresh(client):
    return client.post(
        "/api/v1/auth/refresh",
        headers={"X-CSRF-Token": client.cookies.get("csrf_token") or "x"},
    )


def _use_refresh_cookie(client, raw):
    client.cookies.clear()
    client.cookies.set("csrf_token", "c")
    client.cookies.set("refresh_token", raw)


def test_reregister_unverified_replaces_password_and_revokes_sessions(
    auth_client, caplog
):
    # Squatter registers the victim's address and opens a session.
    _register(auth_client, caplog)
    assert _login(auth_client).status_code == 200

    other = "Victim0wnsIt"
    r = auth_client.post(
        "/api/v1/auth/register", json={"email": "a@ex.com", "password": other}
    )
    assert r.status_code == 201
    assert r.json()["message"].startswith("If the address is valid")

    assert _refresh(auth_client).status_code == 401  # squatter session revoked
    assert _login(auth_client).status_code == 401
    assert _login(auth_client, password=other).status_code == 200


def test_verify_revokes_existing_sessions(auth_client, caplog):
    token = _register(auth_client, caplog)
    assert _login(auth_client).status_code == 200
    assert auth_client.post("/api/v1/auth/verify", json={"token": token}).is_success
    assert _refresh(auth_client).status_code == 401


def test_login_unknown_email_still_runs_bcrypt(auth_client, monkeypatch):
    import api.auth.router as auth_router

    calls = []
    real = auth_router.verify_password
    monkeypatch.setattr(
        auth_router, "verify_password", lambda p, h: calls.append(h) or real(p, h)
    )
    r = _login(auth_client, email="nobody@ex.com")
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid email or password."
    assert calls == [auth_router._DUMMY_PASSWORD_HASH]


def test_refresh_token_reuse_within_grace_is_benign_race(auth_client, caplog):
    _register(auth_client, caplog)
    _login(auth_client)
    first = auth_client.cookies.get("refresh_token")
    assert _refresh(auth_client).status_code == 200
    second = auth_client.cookies.get("refresh_token")

    # Another tab sends the same (just rotated) cookie: no revoke-all, and not 401,
    # on which the SPA drops the CSRF cookie shared with the tab that won.
    _use_refresh_cookie(auth_client, first)
    assert _refresh(auth_client).status_code == 409
    _use_refresh_cookie(auth_client, second)
    assert _refresh(auth_client).status_code == 200


def test_refresh_token_reuse_revokes_rotated_session(auth_client, caplog, monkeypatch):
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_REFRESH_REUSE_GRACE_SECONDS", 0)
    _register(auth_client, caplog)
    _login(auth_client)
    first = auth_client.cookies.get("refresh_token")
    assert _refresh(auth_client).status_code == 200
    second = auth_client.cookies.get("refresh_token")
    assert second and second != first

    # Replay the rotated-out token: rejected and the newer session is revoked.
    _use_refresh_cookie(auth_client, first)
    assert _refresh(auth_client).status_code == 401
    _use_refresh_cookie(auth_client, second)
    assert _refresh(auth_client).status_code == 401


def test_access_token_rejected_after_password_change(auth_client, caplog):
    import sqlite3
    from datetime import UTC, datetime, timedelta

    _register(auth_client, caplog)
    access = _login(auth_client).json()["access_token"]
    headers = {"Authorization": f"Bearer {access}"}
    assert auth_client.get("/api/v1/auth/me", headers=headers).status_code == 200

    # Simulate a password change one second after the token was issued.
    changed = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
    with sqlite3.connect(api_config.PHENTRIEVE_AUTH_DB_PATH) as conn:
        conn.execute("UPDATE users SET password_changed_at = ?", (changed,))
    assert auth_client.get("/api/v1/auth/me", headers=headers).status_code == 401


def test_password_over_72_bytes_rejected_without_burning_reset_token(
    auth_client, caplog
):
    long_pw = "é" * 40 + "1"  # 41 chars, 81 bytes
    r = auth_client.post(
        "/api/v1/auth/register", json={"email": "b@ex.com", "password": long_pw}
    )
    assert r.status_code == 422
    assert _login(auth_client, password=long_pw).status_code == 422

    _register(auth_client, caplog)
    auth_client.post("/api/v1/auth/password-reset/request", json={"email": "a@ex.com"})
    reset_token = _link_token(caplog, "reset-password")
    r = auth_client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_token, "new_password": long_pw},
    )
    assert r.status_code == 422
    r = auth_client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_token, "new_password": "Br4ndNewPass"},
    )
    assert r.status_code == 200


def test_locked_user_password_reset_allows_immediate_login(auth_client, caplog):
    token = _register(auth_client, caplog)
    auth_client.post("/api/v1/auth/verify", json={"token": token})

    for _ in range(3):
        assert _login(auth_client, password="wrongpass1").status_code == 401
    assert _login(auth_client, password=_PASSWORD).status_code == 401

    auth_client.post("/api/v1/auth/password-reset/request", json={"email": "a@ex.com"})
    reset_token = _link_token(caplog, "reset-password")
    new_password = "Br4ndNewPass"
    r = auth_client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_token, "new_password": new_password},
    )
    assert r.status_code == 200

    assert _login(auth_client, password=new_password).status_code == 200


def test_reclaimed_unverified_locked_user_allows_immediate_login(auth_client, caplog):
    _register(auth_client, caplog)
    for _ in range(3):
        assert _login(auth_client, password="wrongpass1").status_code == 401
    assert _login(auth_client, password=_PASSWORD).status_code == 401

    reclaimed_password = "Recl4imedPass"
    r = auth_client.post(
        "/api/v1/auth/register",
        json={"email": "a@ex.com", "password": reclaimed_password},
    )
    assert r.status_code == 201
    assert _login(auth_client, password=reclaimed_password).status_code == 200


def test_concurrent_login_cannot_bypass_lockout(auth_client, caplog, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import api.auth.router as auth_router

    _register(auth_client, caplog)
    checked_hashes: list[str] = []
    real_verify = auth_router.verify_password

    def _tracking_verify(password: str, password_hash: str) -> bool:
        checked_hashes.append(password_hash)
        return real_verify(password, password_hash)

    monkeypatch.setattr(auth_router, "verify_password", _tracking_verify)

    def _attempt(_: int) -> int:
        return auth_client.post(
            "/api/v1/auth/login",
            json={"email": "a@ex.com", "password": "wrongpass1"},
        ).status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_attempt, range(6)))

    assert all(code == 401 for code in statuses)
    real_hash_checks = [
        h for h in checked_hashes if h != auth_router._DUMMY_PASSWORD_HASH
    ]
    assert len(real_hash_checks) == 3


def test_public_base_url_trailing_slash_stripped_in_email_links(
    auth_client, caplog, monkeypatch
):
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_PUBLIC_BASE_URL", "https://phentrieve.org///"
    )
    caplog.clear()
    _register(auth_client, caplog, email="slash@ex.com")
    assert "https://phentrieve.org/verify?token=" in caplog.text
    assert "//verify" not in caplog.text

    caplog.clear()
    auth_client.post(
        "/api/v1/auth/password-reset/request", json={"email": "slash@ex.com"}
    )
    assert "https://phentrieve.org/reset-password?token=" in caplog.text
    assert "//reset-password" not in caplog.text


def test_logout_delete_cookie_preserves_security_attributes(
    auth_client, caplog, monkeypatch
):
    _register(auth_client, caplog)
    assert _login(auth_client).status_code == 200
    csrf = auth_client.cookies.get("csrf_token")

    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_COOKIE_SECURE", True)
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_COOKIE_SAMESITE", "strict")

    r = auth_client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert r.status_code == 200
    set_cookies = r.headers.get_list("set-cookie")
    refresh_hdr = next(h for h in set_cookies if h.startswith("refresh_token="))
    csrf_hdr = next(h for h in set_cookies if h.startswith("csrf_token="))

    assert "httponly" in refresh_hdr.lower()
    assert "secure" in refresh_hdr.lower()
    assert "samesite=strict" in refresh_hdr.lower()
    assert "httponly" not in csrf_hdr.lower()
    assert "secure" in csrf_hdr.lower()
    assert "samesite=strict" in csrf_hdr.lower()


def test_login_succeeds_on_final_attempt_and_leaves_account_unlocked(
    auth_client, caplog
):
    _register(auth_client, caplog)
    max_attempts = api_config.PHENTRIEVE_AUTH_MAX_FAILED_ATTEMPTS
    for _ in range(max_attempts - 1):
        assert _login(auth_client, password="wrongpass1").status_code == 401

    # Final allowed attempt with the right password succeeds and resets lockout state.
    r = _login(auth_client, password=_PASSWORD)
    assert r.status_code == 200
    assert r.json()["access_token"]
    assert auth_client.cookies.get("refresh_token")

    # Account remains unlocked with a fresh attempt budget.
    assert _login(auth_client, password="wrongpass1").status_code == 401
    assert _login(auth_client, password=_PASSWORD).status_code == 200


def _request_reset(client, caplog, email="a@ex.com") -> str:
    caplog.clear()
    client.post("/api/v1/auth/password-reset/request", json={"email": email})
    return _link_token(caplog, "reset-password")


_NEW_PASSWORD = "Br4ndNewPass"


def _confirm_reset(client, token):
    return client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": token, "new_password": _NEW_PASSWORD},
    )


def test_stale_device_after_password_reset_does_not_sign_out_the_new_session(
    auth_client, caplog, monkeypatch
):
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_REFRESH_REUSE_GRACE_SECONDS", 0)
    _register(auth_client, caplog)
    _login(auth_client)
    stale_device = auth_client.cookies.get("refresh_token")
    assert _confirm_reset(auth_client, _request_reset(auth_client, caplog)).is_success

    r = auth_client.post(
        "/api/v1/auth/login", json={"email": "a@ex.com", "password": _NEW_PASSWORD}
    )
    assert r.status_code == 200
    new_session = auth_client.cookies.get("refresh_token")

    _use_refresh_cookie(auth_client, stale_device)
    assert _refresh(auth_client).status_code == 401
    _use_refresh_cookie(auth_client, new_session)
    assert _refresh(auth_client).status_code == 200


def test_password_reset_during_refresh_leaves_no_live_session(
    auth_client, caplog, monkeypatch
):
    """A session must not survive a reset that commits while it is refreshing."""
    from api.auth import tokens
    from api.auth.store import UserStore

    _register(auth_client, caplog)
    _login(auth_client)
    reset_token = _request_reset(auth_client, caplog)
    real_generate = tokens.generate_refresh_token

    def generate_after_reset():
        assert UserStore(api_config.PHENTRIEVE_AUTH_DB_PATH).reset_password_with_token(
            tokens.hash_token(reset_token), "new-hash"
        )
        return real_generate()

    monkeypatch.setattr(tokens, "generate_refresh_token", generate_after_reset)
    _refresh(auth_client)
    monkeypatch.setattr(tokens, "generate_refresh_token", real_generate)

    assert _refresh(auth_client).status_code == 401


def test_non_ascii_csrf_token_is_a_403_not_a_500(auth_client):
    client = TestClient(auth_client.app, raise_server_exceptions=False)
    mismatch = client.post(
        "/api/v1/auth/logout",
        headers={"Cookie": "csrf_token=\u00e9".encode(), "X-CSRF-Token": b"x"},
    )
    assert mismatch.status_code == 403
    match = client.post(
        "/api/v1/auth/logout",
        headers={
            "Cookie": "csrf_token=\u00e9".encode("latin-1"),
            "X-CSRF-Token": "\u00e9".encode("latin-1"),
        },
    )
    assert match.status_code == 200
