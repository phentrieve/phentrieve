"""Tests for the SQLite-backed UserStore."""

from datetime import UTC, datetime, timedelta

import pytest

from api.auth.store import EmailExistsError, RefreshRaceError, UserStore


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "users.db")


def _in(**delta) -> datetime:
    return datetime.now(UTC) + timedelta(**delta)


def _sign_in(store, user, token_hash, expires_at=None) -> None:
    """Open a refresh session the way login does."""
    current = store.get_by_id(user.id)
    assert store.complete_login_if_password_matches(
        user.id,
        current.password_hash,
        token_hash=token_hash,
        expires_at=expires_at or _in(days=1),
    )


def _refresh(store, old, new, *, grace=0):
    """Rotate ``old`` into ``new``; returns the user or None."""
    return store.rotate_refresh_session(
        old,
        new_token_hash=new,
        new_expires_at=_in(days=1),
        reuse_grace_seconds=grace,
    )


def _session(store, token_hash):
    with store._connect() as conn:
        return conn.execute(
            "SELECT * FROM refresh_sessions WHERE token_hash = ?", (token_hash,)
        ).fetchone()


def _is_active(store, token_hash) -> bool:
    row = _session(store, token_hash)
    return row is not None and row["revoked_at"] is None


def _is_locked(store, user) -> bool:
    locked_until = store.get_by_id(user.id).locked_until
    return locked_until is not None and locked_until > datetime.now(UTC).isoformat()


def _fail_logins(store, user, times, *, lockout_seconds=900) -> None:
    for _ in range(times):
        assert store.reserve_login_attempt(
            user.id, max_attempts=times, lockout_seconds=lockout_seconds
        )


def test_create_and_get_normalizes_email(store):
    u = store.create_user(email="A@Ex.com", password_hash="h")
    assert u.id > 0
    assert u.email == "a@ex.com"
    assert u.is_verified is False
    got = store.get_by_email("  a@ex.com ")
    assert got is not None and got.id == u.id
    assert store.get_by_id(u.id).email == "a@ex.com"


def test_duplicate_email_rejected(store):
    store.create_user(email="a@ex.com", password_hash="h")
    with pytest.raises(EmailExistsError):
        store.create_user(email="A@EX.COM", password_hash="h2")


def test_get_missing_returns_none(store):
    assert store.get_by_email("nobody@ex.com") is None
    assert store.get_by_id(999) is None


def test_mark_verified_and_update_password(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    store.mark_verified(u.id)
    assert store.get_by_id(u.id).is_verified is True
    store.update_password(u.id, "h2")
    assert store.get_by_id(u.id).password_hash == "h2"


def test_token_single_use_and_purpose(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    store.put_token("tokhash", purpose="verify", user_id=u.id, expires_at=_in(hours=1))
    # wrong purpose is rejected and does not burn the token
    assert store.reset_password_with_token("tokhash", "h2") is False
    assert store.get_by_id(u.id).password_hash == "h"
    # correct purpose works once
    assert store.verify_user_with_token("tokhash") is True
    assert store.verify_user_with_token("tokhash") is False


def test_expired_token_not_consumable(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    past = _in(seconds=-1)
    store.put_token("old-v", purpose="verify", user_id=u.id, expires_at=past)
    assert store.verify_user_with_token("old-v") is False
    store.put_token("old-r", purpose="reset", user_id=u.id, expires_at=past)
    assert store.reset_password_with_token("old-r", "h2") is False
    assert store.get_by_id(u.id).password_hash == "h"


def test_lockout_then_successful_login_clears_it(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _fail_logins(store, u, 5)
    assert _is_locked(store, u) is True
    assert not store.reserve_login_attempt(u.id, max_attempts=5, lockout_seconds=900)
    # The attempt that reached the limit may still have had the right password.
    _sign_in(store, u, "s1")
    assert _is_locked(store, u) is False
    assert store.get_by_id(u.id).failed_attempts == 0


def test_logged_out_session_cannot_refresh(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "rh1")
    assert _is_active(store, "rh1")
    store.revoke_refresh_session("rh1")
    assert _is_active(store, "rh1") is False
    assert _refresh(store, "rh1", "rh2") is None
    assert _session(store, "rh2") is None


def test_password_reset_revokes_every_session(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "r1")
    _sign_in(store, u, "r2")
    store.put_token("rst", purpose="reset", user_id=u.id, expires_at=_in(hours=1))
    assert store.reset_password_with_token("rst", "h2") is True
    assert _is_active(store, "r1") is False
    assert _is_active(store, "r2") is False


def test_expired_refresh_session_cannot_refresh(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "old", expires_at=_in(seconds=-1))
    assert _refresh(store, "old", "new") is None
    assert _session(store, "new") is None


def test_expired_lockout_resets_counter(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _fail_logins(store, u, 5, lockout_seconds=-1)
    # Lockout already served (negative duration): one more typo must not re-lock.
    assert store.reserve_login_attempt(u.id, max_attempts=5, lockout_seconds=900)
    assert store.get_by_id(u.id).failed_attempts == 1
    assert _is_locked(store, u) is False


def test_rotate_refresh_session_single_use_and_reuse_revokes_all(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "old")
    _sign_in(store, u, "other-device")
    rotated = _refresh(store, "old", "new")
    assert rotated is not None and rotated.id == u.id
    assert _is_active(store, "new")
    # Replay after the grace window is theft: rejected, and every session dies.
    assert _refresh(store, "old", "thief") is None
    assert _session(store, "thief") is None
    assert _is_active(store, "new") is False
    assert _is_active(store, "other-device") is False
    assert _refresh(store, "missing", "x") is None


def test_rotate_refresh_session_reuse_within_grace_keeps_newer_session(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "old")
    assert _refresh(store, "old", "new", grace=30) is not None
    # A second tab racing with the same cookie: rejected, newer session survives.
    with pytest.raises(RefreshRaceError):
        _refresh(store, "old", "new2", grace=30)
    assert _is_active(store, "new")
    assert _session(store, "new2") is None


@pytest.mark.parametrize("reason", ["logout", "reset", "verify", "reclaim", "reuse"])
def test_replaying_a_token_revoked_from_elsewhere_keeps_other_sessions(store, reason):
    """Only a rotated token proves theft; a stale device must not sign others out."""
    u = store.create_user(email="a@ex.com", password_hash="h")
    if reason == "reuse":
        _sign_in(store, u, "stolen")
        assert _refresh(store, "stolen", "stolen-next") is not None
    _sign_in(store, u, "stale")
    if reason == "logout":
        store.revoke_refresh_session("stale")
    elif reason == "reclaim":
        assert store.reclaim_unverified_user(u.id, "h2")
    elif reason == "reuse":
        assert _refresh(store, "stolen", "x") is None
    else:
        store.put_token("t", purpose=reason, user_id=u.id, expires_at=_in(hours=1))
        if reason == "reset":
            assert store.reset_password_with_token("t", "h2")
        else:
            assert store.verify_user_with_token("t")
    assert _session(store, "stale")["revoked_reason"] == reason

    _sign_in(store, u, "fresh")
    assert _refresh(store, "stale", "y") is None
    assert _session(store, "y") is None
    assert _is_active(store, "fresh")


def test_logout_and_reset_do_not_hide_an_earlier_rotation(store):
    """Theft detection survives a logout or reset that follows the rotation."""
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "old")
    assert _refresh(store, "old", "new") is not None
    store.revoke_refresh_session("old")
    store.put_token("t", purpose="reset", user_id=u.id, expires_at=_in(hours=1))
    assert store.reset_password_with_token("t", "h2")
    assert _session(store, "old")["revoked_reason"] == "rotated"

    _sign_in(store, u, "fresh")
    assert _refresh(store, "old", "thief") is None
    assert _is_active(store, "fresh") is False


def test_rotation_rolls_back_when_the_new_session_cannot_be_stored(store):
    """A failed insert must not leave the user signed out."""
    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "old")
    with store._connect() as conn:
        conn.execute(
            "CREATE TRIGGER fail_insert BEFORE INSERT ON refresh_sessions "
            "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
        conn.commit()
    with pytest.raises(Exception, match="simulated failure"):
        _refresh(store, "old", "new")
    assert _is_active(store, "old")


def test_password_reset_racing_with_rotation_leaves_no_live_session(store):
    from concurrent.futures import ThreadPoolExecutor

    u = store.create_user(email="a@ex.com", password_hash="h")
    for i in range(20):
        _sign_in(store, u, f"s{i}")
        store.put_token(f"t{i}", purpose="reset", user_id=u.id, expires_at=_in(hours=1))
        with ThreadPoolExecutor(max_workers=2) as pool:
            rotation = pool.submit(_refresh, store, f"s{i}", f"n{i}", grace=30)
            reset = pool.submit(store.reset_password_with_token, f"t{i}", f"h{i}")
            rotation.result()
            assert reset.result() is True
        assert _is_active(store, f"s{i}") is False
        assert _is_active(store, f"n{i}") is False


def test_rotate_refresh_session_concurrent_claims_once(store):
    from concurrent.futures import ThreadPoolExecutor

    u = store.create_user(email="a@ex.com", password_hash="h")
    _sign_in(store, u, "tok")

    def refresh(i):
        try:
            return _refresh(store, "tok", f"next{i}", grace=30)
        except RefreshRaceError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(refresh, range(8)))
    assert sum(user is not None for user in results) == 1
    assert sum(_is_active(store, f"next{i}") for i in range(8)) == 1


def test_update_password_sets_changed_at_and_migrates_old_db(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:  # schema as shipped before password_changed_at
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "email_lower TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, "
            "is_verified INTEGER NOT NULL DEFAULT 0, failed_attempts INTEGER NOT "
            "NULL DEFAULT 0, locked_until TEXT, created_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL)"
        )
    store = UserStore(db)
    u = store.create_user(email="a@ex.com", password_hash="h")
    assert u.password_changed_at is None
    store.mark_verified(u.id)
    assert store.get_by_id(u.id).password_changed_at is None
    store.update_password(u.id, "h2")
    assert store.get_by_id(u.id).password_changed_at is not None


def _create_pre_reason_db(path) -> None:
    """The auth DB exactly as shipped before ``revoked_reason`` existed."""
    import sqlite3

    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email_lower TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                is_verified INTEGER NOT NULL DEFAULT 0,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                password_changed_at TEXT
            );
            CREATE TABLE auth_tokens (
                token_hash TEXT PRIMARY KEY,
                purpose TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                consumed_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE refresh_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX idx_refresh_sessions_user_id ON refresh_sessions(user_id);
            CREATE INDEX idx_refresh_sessions_expires_at ON refresh_sessions(expires_at);
            """
        )
        old = _in(days=-1).isoformat()
        exp = _in(days=7).isoformat()
        conn.execute(
            "INSERT INTO users VALUES (1, 'a@ex.com', 'h', 1, 0, NULL, ?, ?, NULL)",
            (old, old),
        )
        conn.executemany(
            "INSERT INTO refresh_sessions VALUES (?, 1, ?, ?, ?)",
            [("live", exp, None, old), ("revoked", exp, old, old)],
        )
    conn.close()


def test_existing_db_gains_revoked_reason_and_keeps_its_sessions(tmp_path):
    db = tmp_path / "users.db"
    _create_pre_reason_db(db)
    store = UserStore(db)

    # Active sessions keep working and record a reason from now on.
    rotated = _refresh(store, "live", "live2")
    assert rotated is not None and rotated.email == "a@ex.com"
    assert _session(store, "live")["revoked_reason"] == "rotated"
    assert _is_active(store, "live2")

    # The reason of an old revocation is unknown: it still counts as reuse.
    assert _session(store, "revoked")["revoked_reason"] is None
    assert _refresh(store, "revoked", "x") is None
    assert _is_active(store, "live2") is False


def test_concurrent_workers_migrate_an_existing_db_once(tmp_path):
    """Processes that start together must not both add the column."""
    from concurrent.futures import ThreadPoolExecutor

    for i in range(10):
        db = tmp_path / f"users{i}.db"
        _create_pre_reason_db(db)

        def migrate(_):
            store = UserStore.__new__(UserStore)
            store.db_path = db  # noqa: B023 - used within the iteration
            store._migrate()  # skips the per-process "already initialized" guard

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(migrate, range(6)))
        assert _session(UserStore(db), "live")["revoked_reason"] is None


def test_update_password_and_reclaim_clear_lockout(store):
    u1 = store.create_user(email="u1@ex.com", password_hash="h1")
    _fail_logins(store, u1, 3)
    assert _is_locked(store, u1) is True

    store.update_password(u1.id, "h1-new")
    refreshed1 = store.get_by_id(u1.id)
    assert refreshed1.failed_attempts == 0
    assert refreshed1.locked_until is None
    assert _is_locked(store, u1) is False

    u2 = store.create_user(email="u2@ex.com", password_hash="h2")
    _fail_logins(store, u2, 3)
    assert _is_locked(store, u2) is True

    assert store.reclaim_unverified_user(u2.id, "h2-new") is True
    refreshed2 = store.get_by_id(u2.id)
    assert refreshed2.failed_attempts == 0
    assert refreshed2.locked_until is None
    assert _is_locked(store, u2) is False


def test_verify_user_with_token_is_atomic_and_rolls_back_on_error(store):
    u = store.create_user(email="v@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(hours=1)
    store.put_token("v1", purpose="verify", user_id=u.id, expires_at=exp)
    store.put_token("v2", purpose="verify", user_id=u.id, expires_at=exp)
    _sign_in(store, u, "s1")

    # Trigger an error mid-transaction when revoking refresh_sessions -> token must remain unconsumed.
    with store._connect() as conn:
        conn.execute(
            "CREATE TRIGGER fail_revoke BEFORE UPDATE ON refresh_sessions "
            "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
        conn.commit()

    with pytest.raises(Exception, match="simulated failure"):
        store.verify_user_with_token("v1")

    assert store.get_by_id(u.id).is_verified is False
    assert _is_active(store, "s1")

    with store._connect() as conn:
        conn.execute("DROP TRIGGER fail_revoke")
        conn.commit()

    # Token v1 was rolled back and is still usable.
    assert store.verify_user_with_token("v1") is True
    assert store.get_by_id(u.id).is_verified is True
    assert _is_active(store, "s1") is False
    assert store.verify_user_with_token("v2") is False
    assert store.verify_user_with_token("v1") is False


def test_reset_password_with_token_is_atomic_clears_lockout_and_rolls_back_on_error(
    store,
):
    u = store.create_user(email="r@ex.com", password_hash="old")
    _sign_in(store, u, "s1")
    _fail_logins(store, u, 3)
    exp = datetime.now(UTC) + timedelta(hours=1)
    store.put_token("r1", purpose="reset", user_id=u.id, expires_at=exp)
    store.put_token("r2", purpose="reset", user_id=u.id, expires_at=exp)

    with store._connect() as conn:
        conn.execute(
            "CREATE TRIGGER fail_revoke_reset BEFORE UPDATE ON refresh_sessions "
            "BEGIN SELECT RAISE(ABORT, 'simulated reset failure'); END"
        )
        conn.commit()

    with pytest.raises(Exception, match="simulated reset failure"):
        store.reset_password_with_token("r1", "new")

    # Everything rolled back: old password, still locked, session active, token still valid.
    after_fail = store.get_by_id(u.id)
    assert after_fail.password_hash == "old"
    assert _is_locked(store, u) is True
    assert _is_active(store, "s1")

    with store._connect() as conn:
        conn.execute("DROP TRIGGER fail_revoke_reset")
        conn.commit()

    assert store.reset_password_with_token("r1", "new") is True
    after_ok = store.get_by_id(u.id)
    assert after_ok.password_hash == "new"
    assert after_ok.failed_attempts == 0
    assert after_ok.locked_until is None
    assert _is_active(store, "s1") is False
    assert store.reset_password_with_token("r2", "newer") is False


def test_reserve_login_attempt_atomic_under_concurrency(store):
    from concurrent.futures import ThreadPoolExecutor

    u = store.create_user(email="c@ex.com", password_hash="h")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: store.reserve_login_attempt(
                    u.id, max_attempts=3, lockout_seconds=900
                ),
                range(8),
            )
        )

    assert results.count(True) == 3
    assert results.count(False) == 5
    refreshed = store.get_by_id(u.id)
    assert refreshed.failed_attempts == 3
    assert _is_locked(store, u) is True


def test_complete_login_if_password_matches_is_atomic(store):
    u = store.create_user(email="atomic-login@ex.com", password_hash="h1")
    assert store.reserve_login_attempt(u.id, max_attempts=3, lockout_seconds=900)
    exp = datetime.now(UTC) + timedelta(days=1)

    # Stale hash -> returns False, leaves lockout untouched, creates no refresh session.
    assert (
        store.complete_login_if_password_matches(
            u.id, "stale-hash", token_hash="tok-stale", expires_at=exp
        )
        is False
    )
    assert store.get_by_id(u.id).failed_attempts == 1
    assert _session(store, "tok-stale") is None

    # Matching hash -> clears lockout and inserts refresh session in one transaction.
    assert (
        store.complete_login_if_password_matches(
            u.id, "h1", token_hash="tok-ok", expires_at=exp
        )
        is True
    )
    refreshed = store.get_by_id(u.id)
    assert refreshed.failed_attempts == 0
    assert refreshed.locked_until is None
    assert _is_active(store, "tok-ok")


def test_schema_creates_expires_at_indexes(store):
    with store._connect() as conn:
        refresh_indexes = {
            row["name"]
            for row in conn.execute("PRAGMA index_list(refresh_sessions)").fetchall()
        }
        token_indexes = {
            row["name"]
            for row in conn.execute("PRAGMA index_list(auth_tokens)").fetchall()
        }

    assert "idx_refresh_sessions_expires_at" in refresh_indexes
    assert "idx_auth_tokens_expires_at" in token_indexes
