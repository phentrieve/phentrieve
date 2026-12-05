"""Auth endpoints: register, verify, login, refresh, logout, me, password reset.

Token strategy: a short-lived access JWT (returned in the body, held in memory
by the SPA) plus a rotating opaque refresh token in an HttpOnly cookie. The
cookie-bearing endpoints (``/refresh``, ``/logout``) require a double-submit
CSRF token. Register and password-reset responses are intentionally generic to
avoid account enumeration.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool

import api.config as api_config
from api.auth import tokens
from api.auth.deps import get_current_user, get_user_store
from api.auth.email import build_reset_email, build_verify_email, get_email_sender
from api.auth.passwords import hash_password, verify_password
from api.auth.schemas import (
    EmailRequest,
    LoginRequest,
    LoginResponse,
    MessageResponse,
    PasswordResetConfirm,
    RegisterRequest,
    TokenRequest,
    UserOut,
)
from api.auth.store import EmailExistsError, User, UserStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])

REFRESH_COOKIE = "refresh_token"
CSRF_COOKIE = "csrf_token"
CSRF_HEADER = "x-csrf-token"
AUTH_COOKIE_PATH = "/api/v1/auth"

_VERIFY_TTL = timedelta(hours=24)
_RESET_TTL = timedelta(hours=1)

# Generic, non-enumerating messages.
_REGISTER_MSG = "If the address is valid, a verification email has been sent."
_RESET_MSG = "If the address is valid, a password reset email has been sent."
_VERIFY_OK = "Email verified. You now have the higher daily quota."
_RESET_OK = "Password updated. Please sign in with your new password."
_LOGIN_FAILED = "Invalid email or password."

# Verified against unknown emails so login timing does not reveal accounts.
_DUMMY_PASSWORD_HASH = hash_password("phentrieve-dummy-password-0")


def _samesite() -> Literal["lax", "strict", "none"]:
    value = api_config.PHENTRIEVE_AUTH_COOKIE_SAMESITE
    if value in {"lax", "strict", "none"}:
        return value  # type: ignore[return-value]
    return "lax"


def _set_session_cookies(
    response: Response, *, refresh_raw: str, csrf_raw: str
) -> None:
    secure = api_config.PHENTRIEVE_AUTH_COOKIE_SECURE
    samesite = _samesite()
    max_age = api_config.PHENTRIEVE_AUTH_REFRESH_TTL_SECONDS
    response.set_cookie(
        REFRESH_COOKIE,
        refresh_raw,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite=samesite,
        path=AUTH_COOKIE_PATH,
    )
    # CSRF cookie is readable by JS (double-submit pattern), not HttpOnly.
    # Path "/" so the SPA (served at the site root) can read it via
    # document.cookie and echo it back in the X-CSRF-Token header.
    response.set_cookie(
        CSRF_COOKIE,
        csrf_raw,
        max_age=max_age,
        httponly=False,
        secure=secure,
        samesite=samesite,
        path="/",
    )


def _clear_session_cookies(response: Response) -> None:
    response.delete_cookie(REFRESH_COOKIE, path=AUTH_COOKIE_PATH)
    response.delete_cookie(CSRF_COOKIE, path="/")


def _require_csrf(request: Request) -> None:
    cookie = request.cookies.get(CSRF_COOKIE)
    header = request.headers.get(CSRF_HEADER)
    if not cookie or not header or cookie != header:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="CSRF validation failed."
        )


def _issue_session(response: Response, store: UserStore, user: User) -> str:
    """Create a refresh session + CSRF token, set cookies, return access JWT."""
    refresh_raw = tokens.generate_refresh_token()
    csrf_raw = tokens.generate_csrf_token()
    expires_at = datetime.now(UTC) + timedelta(
        seconds=api_config.PHENTRIEVE_AUTH_REFRESH_TTL_SECONDS
    )
    store.create_refresh_session(
        tokens.hash_token(refresh_raw), user_id=user.id, expires_at=expires_at
    )
    _set_session_cookies(response, refresh_raw=refresh_raw, csrf_raw=csrf_raw)
    return tokens.create_access_token(
        user_id=user.id,
        secret=api_config.PHENTRIEVE_AUTH_JWT_SECRET,
        ttl_seconds=api_config.PHENTRIEVE_AUTH_ACCESS_TTL_SECONDS,
    )


async def _safe_send(*, to: str, subject: str, text: str) -> None:
    """Send an account email without letting delivery failures break the flow.

    Register / password-reset return generic, non-enumerating responses, so a
    delivery problem (refused recipient, SMTP/TLS/connection error) must not
    surface to the client as a 500 — that both breaks the contract and strands
    the user on a hard error. Log it at ERROR for operators and carry on; the
    user can re-trigger delivery later via resend-verification / password-reset.
    """
    try:
        await get_email_sender().send(to=to, subject=subject, text=text)
    except Exception:  # noqa: BLE001 - delivery must never break account flows
        logger.exception("Failed to send account email to %s", to)


def _prepare_verify_email(store: UserStore, user: User) -> tuple[str, str, str]:
    raw = tokens.generate_refresh_token()
    store.put_token(
        tokens.hash_token(raw),
        purpose="verify",
        user_id=user.id,
        expires_at=datetime.now(UTC) + _VERIFY_TTL,
    )
    link = f"{api_config.PHENTRIEVE_PUBLIC_BASE_URL}/verify?token={raw}"
    subject, text = build_verify_email(link)
    return user.email, subject, text


@router.post("/register", response_model=MessageResponse, status_code=201)
async def register(
    body: RegisterRequest,
    background_tasks: BackgroundTasks,
) -> MessageResponse:
    def _register_sync() -> tuple[str, str, str] | None:
        store = get_user_store()
        # Hash on every path so timing does not reveal whether the email exists.
        password_hash = hash_password(body.password)
        existing = store.get_by_email(body.email)
        if existing is not None:
            # No enumeration: behave identically. A pending (unverified) account is
            # re-claimed by the latest registrant so nobody can squat an address.
            # Revoke all prior auth tokens too so an earlier verify link cannot
            # verify the account under the new password (pre-verification takeover).
            if not existing.is_verified:
                store.revoke_tokens_for_user(existing.id)
                store.update_password(existing.id, password_hash)
                store.revoke_all_for_user(existing.id)
                return _prepare_verify_email(store, existing)
            return None
        try:
            user = store.create_user(email=body.email, password_hash=password_hash)
        except EmailExistsError:
            return None
        return _prepare_verify_email(store, user)

    email_payload = await run_in_threadpool(_register_sync)
    if email_payload is not None:
        to_addr, subject, text = email_payload
        background_tasks.add_task(_safe_send, to=to_addr, subject=subject, text=text)
    return MessageResponse(message=_REGISTER_MSG)


@router.post("/verify", response_model=MessageResponse)
async def verify(body: TokenRequest) -> MessageResponse:
    def _verify_sync() -> bool:
        store = get_user_store()
        user_id = store.consume_token(tokens.hash_token(body.token), purpose="verify")
        if user_id is None:
            return False
        store.mark_verified(user_id)
        store.revoke_tokens_for_user(user_id, purpose="verify")
        # Drop sessions opened before the mailbox owner proved control.
        store.revoke_all_for_user(user_id)
        return True

    if not await run_in_threadpool(_verify_sync):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired verification token.",
        )
    return MessageResponse(message=_VERIFY_OK)


@router.post("/resend-verification", response_model=MessageResponse)
async def resend_verification(
    body: EmailRequest,
    background_tasks: BackgroundTasks,
) -> MessageResponse:
    def _resend_sync() -> tuple[str, str, str] | None:
        store = get_user_store()
        user = store.get_by_email(body.email)
        if user is not None and not user.is_verified:
            return _prepare_verify_email(store, user)
        return None

    email_payload = await run_in_threadpool(_resend_sync)
    if email_payload is not None:
        to_addr, subject, text = email_payload
        background_tasks.add_task(_safe_send, to=to_addr, subject=subject, text=text)
    return MessageResponse(message=_REGISTER_MSG)


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest, response: Response) -> LoginResponse:
    def _login_sync() -> tuple[User, str, str, str] | None:
        store = get_user_store()
        user = store.get_by_email(body.email)
        if user is None:
            verify_password(body.password, _DUMMY_PASSWORD_HASH)
            return None
        # Always run bcrypt and answer locked accounts with the same 401, so neither
        # timing nor status code distinguishes locked/unknown/wrong-password.
        locked = store.is_locked(user)
        if not verify_password(body.password, user.password_hash) or locked:
            if not locked:
                store.record_failed_login(
                    user.id,
                    max_attempts=api_config.PHENTRIEVE_AUTH_MAX_FAILED_ATTEMPTS,
                    lockout_seconds=api_config.PHENTRIEVE_AUTH_LOCKOUT_SECONDS,
                )
            return None
        store.reset_failed_login(user.id)
        refresh_raw = tokens.generate_refresh_token()
        csrf_raw = tokens.generate_csrf_token()
        expires_at = datetime.now(UTC) + timedelta(
            seconds=api_config.PHENTRIEVE_AUTH_REFRESH_TTL_SECONDS
        )
        store.create_refresh_session(
            tokens.hash_token(refresh_raw), user_id=user.id, expires_at=expires_at
        )
        access_token = tokens.create_access_token(
            user_id=user.id,
            secret=api_config.PHENTRIEVE_AUTH_JWT_SECRET,
            ttl_seconds=api_config.PHENTRIEVE_AUTH_ACCESS_TTL_SECONDS,
        )
        return user, refresh_raw, csrf_raw, access_token

    result = await run_in_threadpool(_login_sync)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_LOGIN_FAILED
        )
    user, refresh_raw, csrf_raw, access_token = result
    _set_session_cookies(response, refresh_raw=refresh_raw, csrf_raw=csrf_raw)
    return LoginResponse(
        access_token=access_token,
        user=UserOut(email=user.email, is_verified=user.is_verified),
    )


@router.post("/refresh", response_model=LoginResponse)
async def refresh(request: Request, response: Response) -> LoginResponse:
    _require_csrf(request)
    raw = request.cookies.get(REFRESH_COOKIE)

    def _refresh_sync() -> tuple[str, User | None, str, str, str]:
        store = get_user_store()
        # Claims (revokes) the presented token atomically; reuse revokes all sessions.
        user_id = (
            store.rotate_refresh_session(
                tokens.hash_token(raw),
                reuse_grace_seconds=api_config.PHENTRIEVE_AUTH_REFRESH_REUSE_GRACE_SECONDS,
            )
            if raw
            else None
        )
        if user_id is None:
            return "invalid_session", None, "", "", ""
        user = store.get_by_id(user_id)
        if user is None:
            return "unknown_user", None, "", "", ""
        refresh_raw = tokens.generate_refresh_token()
        csrf_raw = tokens.generate_csrf_token()
        expires_at = datetime.now(UTC) + timedelta(
            seconds=api_config.PHENTRIEVE_AUTH_REFRESH_TTL_SECONDS
        )
        store.create_refresh_session(
            tokens.hash_token(refresh_raw), user_id=user.id, expires_at=expires_at
        )
        access_token = tokens.create_access_token(
            user_id=user.id,
            secret=api_config.PHENTRIEVE_AUTH_JWT_SECRET,
            ttl_seconds=api_config.PHENTRIEVE_AUTH_ACCESS_TTL_SECONDS,
        )
        return "ok", user, refresh_raw, csrf_raw, access_token

    outcome, user, refresh_raw, csrf_raw, access_token = await run_in_threadpool(
        _refresh_sync
    )
    if outcome == "invalid_session":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session.",
        )
    if outcome == "unknown_user" or user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown user."
        )
    _set_session_cookies(response, refresh_raw=refresh_raw, csrf_raw=csrf_raw)
    return LoginResponse(
        access_token=access_token,
        user=UserOut(email=user.email, is_verified=user.is_verified),
    )


@router.post("/logout", response_model=MessageResponse)
async def logout(request: Request, response: Response) -> MessageResponse:
    _require_csrf(request)
    raw = request.cookies.get(REFRESH_COOKIE)
    if raw:
        await run_in_threadpool(
            lambda: get_user_store().revoke_refresh_session(tokens.hash_token(raw))
        )
    _clear_session_cookies(response)
    return MessageResponse(message="Signed out.")


@router.get("/me", response_model=UserOut)
async def me(request: Request) -> UserOut:
    user = await run_in_threadpool(get_current_user, request)
    return UserOut(email=user.email, is_verified=user.is_verified)


@router.post("/password-reset/request", response_model=MessageResponse)
async def password_reset_request(
    body: EmailRequest,
    background_tasks: BackgroundTasks,
) -> MessageResponse:
    def _reset_request_sync() -> tuple[str, str, str] | None:
        store = get_user_store()
        user = store.get_by_email(body.email)
        if user is None:
            return None
        raw = tokens.generate_refresh_token()
        store.put_token(
            tokens.hash_token(raw),
            purpose="reset",
            user_id=user.id,
            expires_at=datetime.now(UTC) + _RESET_TTL,
        )
        link = f"{api_config.PHENTRIEVE_PUBLIC_BASE_URL}/reset-password?token={raw}"
        subject, text = build_reset_email(link)
        return user.email, subject, text

    email_payload = await run_in_threadpool(_reset_request_sync)
    if email_payload is not None:
        to_addr, subject, text = email_payload
        background_tasks.add_task(_safe_send, to=to_addr, subject=subject, text=text)
    return MessageResponse(message=_RESET_MSG)


@router.post("/password-reset/confirm", response_model=MessageResponse)
async def password_reset_confirm(body: PasswordResetConfirm) -> MessageResponse:
    def _reset_confirm_sync() -> bool:
        store = get_user_store()
        # Hash first: a hashing failure must not burn the single-use token.
        password_hash = hash_password(body.new_password)
        user_id = store.consume_token(tokens.hash_token(body.token), purpose="reset")
        if user_id is None:
            return False
        store.update_password(user_id, password_hash)
        store.revoke_tokens_for_user(user_id, purpose="reset")
        store.revoke_all_for_user(user_id)
        return True

    if not await run_in_threadpool(_reset_confirm_sync):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired reset token.",
        )
    return MessageResponse(message=_RESET_OK)
