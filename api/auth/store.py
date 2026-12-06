"""SQLite-backed user store.

Mirrors the raw-``sqlite3`` style of :mod:`api.llm_quota` (WAL, per-call
connections, idempotent schema) rather than introducing an ORM. Holds three
tables: ``users``, single-use ``auth_tokens`` (email verification + password
reset), and rotating ``refresh_sessions``.

All timestamps are stored as ISO-8601 UTC strings, which compare correctly
lexicographically for expiry checks.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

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
    created_at TEXT NOT NULL
)
"""

__all__ = [
    "User",
    "UserStore",
    "EmailExistsError",
]


class EmailExistsError(Exception):
    """Raised when registering an email that already exists."""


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
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA journal_mode = WAL")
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
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(users)")
                }
                if "password_changed_at" not in columns:  # pre-existing DBs
                    connection.execute(
                        "ALTER TABLE users ADD COLUMN password_changed_at TEXT"
                    )
                connection.commit()
            _INITIALIZED_DB_PATHS.add(resolved)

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
                connection.execute(
                    """
                    UPDATE refresh_sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND revoked_at IS NULL
                    """,
                    (now, user_id),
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
                connection.execute(
                    """
                    UPDATE refresh_sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND revoked_at IS NULL
                    """,
                    (now, user_id),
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
                connection.execute(
                    """
                    UPDATE refresh_sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND revoked_at IS NULL
                    """,
                    (now, user_id),
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    # --------------------------------------------------------------- lockout
    def record_failed_login(
        self, user_id: int, *, max_attempts: int, lockout_seconds: int
    ) -> None:
        now = datetime.now(UTC)
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT failed_attempts, locked_until FROM users WHERE id = ?",
                    (user_id,),
                ).fetchone()
                if row is None:
                    connection.rollback()
                    return
                attempts = int(row["failed_attempts"])
                # A served lockout starts a fresh window instead of re-locking on 1 typo.
                if row["locked_until"] and row["locked_until"] <= now.isoformat():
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
                    (attempts, locked_until, now.isoformat(), user_id),
                )
                connection.commit()
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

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
                connection.execute(
                    "DELETE FROM refresh_sessions WHERE expires_at <= ?",
                    (now,),
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO refresh_sessions (
                        token_hash, user_id, expires_at, revoked_at, created_at
                    ) VALUES (?, ?, ?, NULL, ?)
                    """,
                    (token_hash, user_id, expires_at.isoformat(), now),
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def reset_failed_login(self, user_id: int) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                UPDATE users
                SET failed_attempts = 0, locked_until = NULL, updated_at = ?
                WHERE id = ?
                """,
                (_now_iso(), user_id),
            )
            connection.commit()

    @staticmethod
    def is_locked(user: User | None) -> bool:
        if user is None or not user.locked_until:
            return False
        return user.locked_until > datetime.now(UTC).isoformat()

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

    def revoke_tokens_for_user(
        self, user_id: int, *, purpose: str | None = None
    ) -> None:
        """Invalidate all unconsumed auth tokens belonging to ``user_id``."""
        now = _now_iso()
        with closing(self._connect()) as connection:
            if purpose is None:
                connection.execute(
                    """
                    UPDATE auth_tokens
                    SET consumed_at = ?
                    WHERE user_id = ? AND consumed_at IS NULL
                    """,
                    (now, user_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE auth_tokens
                    SET consumed_at = ?
                    WHERE user_id = ? AND purpose = ? AND consumed_at IS NULL
                    """,
                    (now, user_id, purpose),
                )
            connection.commit()

    def consume_token(self, token_hash: str, *, purpose: str) -> int | None:
        """Atomically consume a valid, unexpired, single-use token.

        Returns the owning ``user_id`` or ``None`` if the token is missing,
        wrong-purpose, already consumed, or expired.
        """
        now = _now_iso()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT user_id, expires_at, consumed_at
                    FROM auth_tokens
                    WHERE token_hash = ? AND purpose = ?
                    """,
                    (token_hash, purpose),
                ).fetchone()
                if (
                    row is None
                    or row["consumed_at"] is not None
                    or row["expires_at"] <= now
                ):
                    connection.rollback()
                    return None
                connection.execute(
                    "UPDATE auth_tokens SET consumed_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
                connection.commit()
                return int(row["user_id"])
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    # ------------------------------------------------------- refresh sessions
    def create_refresh_session(
        self, token_hash: str, *, user_id: int, expires_at: datetime
    ) -> None:
        now = _now_iso()
        with closing(self._connect()) as connection:
            connection.execute(
                "DELETE FROM refresh_sessions WHERE expires_at <= ?",
                (now,),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO refresh_sessions (
                    token_hash, user_id, expires_at, revoked_at, created_at
                ) VALUES (?, ?, ?, NULL, ?)
                """,
                (token_hash, user_id, expires_at.isoformat(), now),
            )
            connection.commit()

    def get_active_refresh_user(self, token_hash: str) -> int | None:
        now = _now_iso()
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT user_id FROM refresh_sessions
                WHERE token_hash = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
        return int(row["user_id"]) if row is not None else None

    def rotate_refresh_session(
        self, token_hash: str, *, reuse_grace_seconds: int
    ) -> int | None:
        """Atomically claim (revoke) an active refresh session, returning its user.

        Presenting an already-revoked token is treated as reuse of a stolen
        token: every session of that user is revoked and ``None`` is returned.
        Within ``reuse_grace_seconds`` of the revocation it is treated as a
        benign multi-tab race instead: ``None``, but other sessions survive.
        """
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        grace_start = (now_dt - timedelta(seconds=reuse_grace_seconds)).isoformat()
        with closing(self._connect()) as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT user_id, expires_at, revoked_at
                    FROM refresh_sessions WHERE token_hash = ?
                    """,
                    (token_hash,),
                ).fetchone()
                # shortcut: single revoked_at column gives 30s reuse grace to logout/reset revocations too, add revoked_reason column if security policy requires immediate kill-switch on post-logout replay.
                if (
                    row is None
                    or (row["revoked_at"] is None and row["expires_at"] <= now)
                    or (
                        row["revoked_at"] is not None
                        and row["revoked_at"] > grace_start
                    )
                ):
                    connection.rollback()
                    return None
                if row["revoked_at"] is not None:
                    connection.execute(
                        """
                        UPDATE refresh_sessions SET revoked_at = ?
                        WHERE user_id = ? AND revoked_at IS NULL
                        """,
                        (now, row["user_id"]),
                    )
                    connection.commit()
                    return None
                connection.execute(
                    "UPDATE refresh_sessions SET revoked_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
                connection.commit()
                return int(row["user_id"])
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def revoke_refresh_session(self, token_hash: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "UPDATE refresh_sessions SET revoked_at = ? WHERE token_hash = ?",
                (_now_iso(), token_hash),
            )
            connection.commit()

    def revoke_all_for_user(self, user_id: int) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                UPDATE refresh_sessions SET revoked_at = ?
                WHERE user_id = ? AND revoked_at IS NULL
                """,
                (_now_iso(), user_id),
            )
            connection.commit()
