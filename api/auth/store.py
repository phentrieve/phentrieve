"""SQLite-backed user store.

Mirrors the raw-``sqlite3`` style of :mod:`api.llm_quota` (WAL, per-call
connections, idempotent schema) rather than introducing an ORM. Holds three
tables: ``users``, single-use ``auth_tokens`` (email verification + password
reset), and rotating ``refresh_sessions``.

All timestamps are stored as ISO-8601 UTC strings, which compare correctly
lexicographically for expiry checks.

``refresh_sessions.revoked_reason`` says why a session ended. Only a replayed
``rotated`` token means the token was copied: a client drops a token when it
rotates it, but keeps one that was revoked from elsewhere (password reset,
verification, logout). Rows revoked before the column existed have a NULL
reason and are treated as ``rotated``, which is how they were handled then;
they disappear when the refresh TTL expires.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from api.sqlite_wal import enable_wal

RevokedReason = Literal["rotated", "logout", "reset", "verify", "reclaim", "reuse"]

_INITIALIZED_DB_PATHS: set[Path] = set()
_INIT_LOCK = threading.Lock()

CREATE_USERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email_lower TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_verified INTEGER NOT NULL DEFAULT 0,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    password_changed_at TEXT
)
"""

CREATE_AUTH_TOKENS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    purpose TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    created_at TEXT NOT NULL
)
"""

CREATE_REFRESH_SESSIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS refresh_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL,
    revoked_reason TEXT
)
"""

__all__ = [
    "User",
    "UserStore",
    "EmailExistsError",
    "RefreshRaceError",
]


class EmailExistsError(Exception):
    """Raised when registering an email that already exists."""


class RefreshRaceError(Exception):
    """Raised when another tab rotated the same refresh token moments ago."""


@dataclass(frozen=True, slots=True)
class User:
    id: int
    email: str
    password_hash: str
    is_verified: bool
    failed_attempts: int
    locked_until: str | None
    created_at: str
    updated_at: str
    password_changed_at: str | None = None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def normalize_email(email: str) -> str:
    """Return the canonical (trimmed, lower-cased) form used as the unique key."""
    return email.strip().lower()


class UserStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        resolved = self.db_path.resolve()
        if resolved in _INITIALIZED_DB_PATHS and self.db_path.exists():
            return
        with _INIT_LOCK:
            if resolved in _INITIALIZED_DB_PATHS and self.db_path.exists():
                return
            self._migrate()
            _INITIALIZED_DB_PATHS.add(resolved)

    def _migrate(self) -> None:
        """Create missing tables, indexes and columns in place."""
        with closing(self._connect()) as connection:
            enable_wal(connection)
            # One write transaction, so two workers starting together cannot
            # both see a missing column and both try to add it.
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(CREATE_USERS_TABLE_SQL)
            connection.execute(CREATE_AUTH_TOKENS_TABLE_SQL)
            connection.execute(CREATE_REFRESH_SESSIONS_TABLE_SQL)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_refresh_sessions_user_id "
                "ON refresh_sessions(user_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_refresh_sessions_expires_at "
                "ON refresh_sessions(expires_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_tokens_user_id "
                "ON auth_tokens(user_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_tokens_expires_at "
                "ON auth_tokens(expires_at)"
            )
            # Columns added after a table first shipped (pre-existing DBs).
            for table, column in (
                ("users", "password_changed_at"),
                ("refresh_sessions", "revoked_reason"),
            ):
                columns = {
                    row["name"]
                    for row in connection.execute(f"PRAGMA table_info({table})")
                }
                if column not in columns:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
            connection.commit()

    @staticmethod
    def _revoke_user_sessions(
        connection: sqlite3.Connection,
        user_id: int,
        *,
        reason: RevokedReason,
        now: str,
    ) -> None:
        """Revoke all active sessions of a user inside the caller's transaction."""
        connection.execute(
            """
            UPDATE refresh_sessions
            SET revoked_at = ?, revoked_reason = ?
            WHERE user_id = ? AND revoked_at IS NULL
            """,
            (now, reason, user_id),
        )

    @staticmethod
    def _insert_refresh_session(
        connection: sqlite3.Connection,
        token_hash: str,
        *,
        user_id: int,
        expires_at: datetime,
        now: str,
    ) -> None:
        """Prune expired sessions and add one inside the caller's transaction."""
        connection.execute("DELETE FROM refresh_sessions WHERE expires_at <= ?", (now,))
        connection.execute(
            """
            INSERT OR REPLACE INTO refresh_sessions (
                token_hash, user_id, expires_at, revoked_at, created_at
            ) VALUES (?, ?, ?, NULL, ?)
            """,
            (token_hash, user_id, expires_at.isoformat(), now),
        )

    # ------------------------------------------------------------------ users
    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> User:
        return User(
            id=int(row["id"]),
            email=row["email_lower"],
            password_hash=row["password_hash"],
            is_verified=bool(row["is_verified"]),
            failed_attempts=int(row["failed_attempts"]),
            locked_until=row["locked_until"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            password_changed_at=row["password_changed_at"],
        )

    def create_user(self, *, email: str, password_hash: str) -> User:
        email_lower = normalize_email(email)
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO users (
                        email_lower, password_hash, is_verified,
                        failed_attempts, locked_until, created_at, updated_at
                    ) VALUES (?, ?, 0, 0, NULL, ?, ?)
                    """,
                    (email_lower, password_hash, now, now),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                raise EmailExistsError(email_lower) from exc
            user_id = int(cursor.lastrowid or 0)
        created = self.get_by_id(user_id)
        assert created is not None  # noqa: S101 - just inserted
        return created

    def get_by_email(self, email: str) -> User | None:
        email_lower = normalize_email(email)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE email_lower = ?", (email_lower,)
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_by_id(self, user_id: int) -> User | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def mark_verified(self, user_id: int) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "UPDATE users SET is_verified = 1, updated_at = ? WHERE id = ?",
                (_now_iso(), user_id),
            )
            connection.commit()

    def update_password(self, user_id: int, password_hash: str) -> None:
        now = _now_iso()
        with closing(self._connect()) as connection:
            connection.execute(
                """
                UPDATE users
                SET password_hash = ?, password_changed_at = ?,
                    failed_attempts = 0, locked_until = NULL, updated_at = ?
                WHERE id = ?
                """,
                (password_hash, now, now, user_id),
            )
            connection.commit()

    def reclaim_unverified_user(self, user_id: int, password_hash: str) -> bool:
        """Atomically reclaim an unverified user and revoke prior tokens/sessions."""
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, password_changed_at = ?,
                        failed_attempts = 0, locked_until = NULL, updated_at = ?
                    WHERE id = ? AND is_verified = 0
                    """,
                    (password_hash, now, now, user_id),
                )
                if cursor.rowcount == 0:
                    connection.rollback()
                    return False
                connection.execute(
                    """
                    UPDATE auth_tokens
                    SET consumed_at = ?
                    WHERE user_id = ? AND consumed_at IS NULL
                    """,
                    (now, user_id),
                )
                self._revoke_user_sessions(
                    connection, user_id, reason="reclaim", now=now
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def verify_user_with_token(self, token_hash: str) -> bool:
        """Atomically verify a user, consume verify tokens, and revoke sessions."""
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT user_id, expires_at, consumed_at
                    FROM auth_tokens
                    WHERE token_hash = ? AND purpose = 'verify'
                    """,
                    (token_hash,),
                ).fetchone()
                if (
                    row is None
                    or row["consumed_at"] is not None
                    or row["expires_at"] <= now
                ):
                    connection.rollback()
                    return False
                user_id = int(row["user_id"])
                cursor = connection.execute(
                    "UPDATE users SET is_verified = 1, updated_at = ? WHERE id = ?",
                    (now, user_id),
                )
                if cursor.rowcount == 0:
                    connection.rollback()
                    return False
                connection.execute(
                    """
                    UPDATE auth_tokens
                    SET consumed_at = ?
                    WHERE user_id = ? AND purpose = 'verify' AND consumed_at IS NULL
                    """,
                    (now, user_id),
                )
                self._revoke_user_sessions(
                    connection, user_id, reason="verify", now=now
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def reset_password_with_token(self, token_hash: str, password_hash: str) -> bool:
        """Atomically reset password, clear lockout, consume reset tokens, and revoke sessions."""
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT user_id, expires_at, consumed_at
                    FROM auth_tokens
                    WHERE token_hash = ? AND purpose = 'reset'
                    """,
                    (token_hash,),
                ).fetchone()
                if (
                    row is None
                    or row["consumed_at"] is not None
                    or row["expires_at"] <= now
                ):
                    connection.rollback()
                    return False
                user_id = int(row["user_id"])
                cursor = connection.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, password_changed_at = ?,
                        failed_attempts = 0, locked_until = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (password_hash, now, now, user_id),
                )
                if cursor.rowcount == 0:
                    connection.rollback()
                    return False
                connection.execute(
                    """
                    UPDATE auth_tokens
                    SET consumed_at = ?
                    WHERE user_id = ? AND purpose = 'reset' AND consumed_at IS NULL
                    """,
                    (now, user_id),
                )
                self._revoke_user_sessions(connection, user_id, reason="reset", now=now)
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    # --------------------------------------------------------------- lockout
    def reserve_login_attempt(
        self, user_id: int, *, max_attempts: int, lockout_seconds: int
    ) -> bool:
        """Atomically reserve one login attempt before password verification.

        Returns False if the user is missing or currently locked. Otherwise
        increments ``failed_attempts`` (locking at ``max_attempts``) and returns
        True; a successful password check clears the counter afterwards.
        """
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT failed_attempts, locked_until FROM users WHERE id = ?",
                    (user_id,),
                ).fetchone()
                if row is None:
                    connection.rollback()
                    return False
                if row["locked_until"] and row["locked_until"] > now_iso:
                    connection.rollback()
                    return False
                attempts = int(row["failed_attempts"])
                # A served lockout starts a fresh window instead of re-locking on 1 typo.
                if row["locked_until"] and row["locked_until"] <= now_iso:
                    attempts = 0
                attempts += 1
                locked_until: str | None = None
                if attempts >= max_attempts:
                    locked_until = (
                        now + timedelta(seconds=lockout_seconds)
                    ).isoformat()
                connection.execute(
                    """
                    UPDATE users
                    SET failed_attempts = ?, locked_until = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (attempts, locked_until, now_iso, user_id),
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def complete_login_if_password_matches(
        self,
        user_id: int,
        password_hash: str,
        *,
        token_hash: str,
        expires_at: datetime,
    ) -> bool:
        """Atomically clear lockout and create a refresh session iff password_hash matches."""
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute(
                    """
                    UPDATE users
                    SET failed_attempts = 0, locked_until = NULL, updated_at = ?
                    WHERE id = ? AND password_hash = ?
                    """,
                    (now, user_id, password_hash),
                )
                if cursor.rowcount == 0:
                    connection.rollback()
                    return False
                self._insert_refresh_session(
                    connection,
                    token_hash,
                    user_id=user_id,
                    expires_at=expires_at,
                    now=now,
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    # ---------------------------------------------------------- single-use tokens
    def put_token(
        self,
        token_hash: str,
        *,
        purpose: str,
        user_id: int,
        expires_at: datetime,
    ) -> None:
        now = _now_iso()
        with closing(self._connect()) as connection:
            connection.execute(
                "DELETE FROM auth_tokens WHERE expires_at <= ?",
                (now,),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO auth_tokens (
                    token_hash, purpose, user_id, expires_at, consumed_at, created_at
                ) VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (
                    token_hash,
                    purpose,
                    user_id,
                    expires_at.isoformat(),
                    now,
                ),
            )
            connection.commit()

    # ------------------------------------------------------- refresh sessions
    def rotate_refresh_session(
        self,
        token_hash: str,
        *,
        new_token_hash: str,
        new_expires_at: datetime,
        reuse_grace_seconds: int,
    ) -> User | None:
        """Atomically replace an active refresh session, returning its user.

        Revoking the presented token and creating its successor is one
        transaction, so a password reset that lands at the same time either
        rejects the old token or revokes the new one.

        Presenting a token that was already rotated is treated as reuse of a
        stolen token: every session of that user is revoked and ``None`` is
        returned. Within ``reuse_grace_seconds`` of the rotation it is treated
        as a benign multi-tab race instead: other sessions survive and
        ``RefreshRaceError`` is raised. A token revoked for any other reason is
        only rejected.
        """
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        grace_start = (now_dt - timedelta(seconds=reuse_grace_seconds)).isoformat()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                session = connection.execute(
                    """
                    SELECT user_id, expires_at, revoked_at, revoked_reason
                    FROM refresh_sessions WHERE token_hash = ?
                    """,
                    (token_hash,),
                ).fetchone()
                if session is None:
                    connection.rollback()
                    return None
                user_id = int(session["user_id"])
                if session["revoked_at"] is not None:
                    # NULL: revoked before reasons were stored, see the module docstring.
                    if session["revoked_reason"] not in (None, "rotated"):
                        connection.rollback()
                        return None
                    if session["revoked_at"] > grace_start:
                        raise RefreshRaceError
                    self._revoke_user_sessions(
                        connection, user_id, reason="reuse", now=now
                    )
                    connection.commit()
                    return None
                user = connection.execute(
                    "SELECT * FROM users WHERE id = ?", (user_id,)
                ).fetchone()
                if user is None or session["expires_at"] <= now:
                    connection.rollback()
                    return None
                connection.execute(
                    """
                    UPDATE refresh_sessions
                    SET revoked_at = ?, revoked_reason = 'rotated'
                    WHERE token_hash = ?
                    """,
                    (now, token_hash),
                )
                self._insert_refresh_session(
                    connection,
                    new_token_hash,
                    user_id=user_id,
                    expires_at=new_expires_at,
                    now=now,
                )
                connection.commit()
                return self._row_to_user(user)
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def revoke_refresh_session(self, token_hash: str) -> None:
        """Sign out one session. An already revoked one keeps its time and reason."""
        with closing(self._connect()) as connection:
            connection.execute(
                """
                UPDATE refresh_sessions
                SET revoked_at = ?, revoked_reason = 'logout'
                WHERE token_hash = ? AND revoked_at IS NULL
                """,
                (_now_iso(), token_hash),
            )
            connection.commit()
