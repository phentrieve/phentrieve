"""Tests for the SQLite-backed UserStore."""

from datetime import UTC, datetime, timedelta

import pytest

from api.auth.store import EmailExistsError, UserStore


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "users.db")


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
    exp = datetime.now(UTC) + timedelta(hours=1)
    store.put_token("tokhash", purpose="verify", user_id=u.id, expires_at=exp)
    # wrong purpose -> None
    assert store.consume_token("tokhash", purpose="reset") is None
    # correct purpose -> user id, then single-use
    assert store.consume_token("tokhash", purpose="verify") == u.id
    assert store.consume_token("tokhash", purpose="verify") is None


def test_expired_token_not_consumable(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    past = datetime.now(UTC) - timedelta(seconds=1)
    store.put_token("old", purpose="verify", user_id=u.id, expires_at=past)
    assert store.consume_token("old", purpose="verify") is None


def test_lockout_then_reset(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    for _ in range(5):
        store.record_failed_login(u.id, max_attempts=5, lockout_seconds=900)
    assert store.is_locked(store.get_by_id(u.id)) is True
    store.reset_failed_login(u.id)
    refreshed = store.get_by_id(u.id)
    assert store.is_locked(refreshed) is False
    assert refreshed.failed_attempts == 0


def test_refresh_session_rotation_and_revoke(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(days=1)
    store.create_refresh_session("rh1", user_id=u.id, expires_at=exp)
    assert store.get_active_refresh_user("rh1") == u.id
    store.revoke_refresh_session("rh1")
    assert store.get_active_refresh_user("rh1") is None


def test_revoke_all_for_user(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(days=1)
    store.create_refresh_session("r1", user_id=u.id, expires_at=exp)
    store.create_refresh_session("r2", user_id=u.id, expires_at=exp)
    store.revoke_all_for_user(u.id)
    assert store.get_active_refresh_user("r1") is None
    assert store.get_active_refresh_user("r2") is None


def test_expired_refresh_session_inactive(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    past = datetime.now(UTC) - timedelta(seconds=1)
    store.create_refresh_session("old", user_id=u.id, expires_at=past)
    assert store.get_active_refresh_user("old") is None


def test_expired_lockout_resets_counter(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    for _ in range(5):
        store.record_failed_login(u.id, max_attempts=5, lockout_seconds=-1)
    # Lockout already served (negative duration): one more typo must not re-lock.
    store.record_failed_login(u.id, max_attempts=5, lockout_seconds=900)
    refreshed = store.get_by_id(u.id)
    assert refreshed.failed_attempts == 1
    assert store.is_locked(refreshed) is False


def test_rotate_refresh_session_single_use_and_reuse_revokes_all(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(days=1)
    store.create_refresh_session("old", user_id=u.id, expires_at=exp)
    assert store.rotate_refresh_session("old", reuse_grace_seconds=0) == u.id
    store.create_refresh_session("new", user_id=u.id, expires_at=exp)
    # Replay after the grace window is theft: rejected, and the newer session dies.
    assert store.rotate_refresh_session("old", reuse_grace_seconds=0) is None
    assert store.get_active_refresh_user("new") is None
    assert store.rotate_refresh_session("missing", reuse_grace_seconds=0) is None


def test_rotate_refresh_session_reuse_within_grace_keeps_newer_session(store):
    u = store.create_user(email="a@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(days=1)
    store.create_refresh_session("old", user_id=u.id, expires_at=exp)
    assert store.rotate_refresh_session("old", reuse_grace_seconds=30) == u.id
    store.create_refresh_session("new", user_id=u.id, expires_at=exp)
    # A second tab racing with the same cookie: rejected, newer session survives.
    assert store.rotate_refresh_session("old", reuse_grace_seconds=30) is None
    assert store.get_active_refresh_user("new") == u.id


def test_rotate_refresh_session_concurrent_claims_once(store):
    from concurrent.futures import ThreadPoolExecutor

    u = store.create_user(email="a@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(days=1)
    store.create_refresh_session("tok", user_id=u.id, expires_at=exp)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: store.rotate_refresh_session("tok", reuse_grace_seconds=30),
                range(8),
            )
        )
    assert results.count(u.id) == 1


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


def test_update_password_and_reclaim_clear_lockout(store):
    u1 = store.create_user(email="u1@ex.com", password_hash="h1")
    for _ in range(3):
        store.record_failed_login(u1.id, max_attempts=3, lockout_seconds=900)
    assert store.is_locked(store.get_by_id(u1.id)) is True

    store.update_password(u1.id, "h1-new")
    refreshed1 = store.get_by_id(u1.id)
    assert refreshed1.failed_attempts == 0
    assert refreshed1.locked_until is None
    assert store.is_locked(refreshed1) is False

    u2 = store.create_user(email="u2@ex.com", password_hash="h2")
    for _ in range(3):
        store.record_failed_login(u2.id, max_attempts=3, lockout_seconds=900)
    assert store.is_locked(store.get_by_id(u2.id)) is True

    assert store.reclaim_unverified_user(u2.id, "h2-new") is True
    refreshed2 = store.get_by_id(u2.id)
    assert refreshed2.failed_attempts == 0
    assert refreshed2.locked_until is None
    assert store.is_locked(refreshed2) is False


def test_verify_user_with_token_is_atomic_and_rolls_back_on_error(store):
    u = store.create_user(email="v@ex.com", password_hash="h")
    exp = datetime.now(UTC) + timedelta(hours=1)
    store.put_token("v1", purpose="verify", user_id=u.id, expires_at=exp)
    store.put_token("v2", purpose="verify", user_id=u.id, expires_at=exp)
    store.create_refresh_session("s1", user_id=u.id, expires_at=exp)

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
    assert store.get_active_refresh_user("s1") == u.id

    with store._connect() as conn:
        conn.execute("DROP TRIGGER fail_revoke")
        conn.commit()

    # Token v1 was rolled back and is still usable.
    assert store.verify_user_with_token("v1") is True
    assert store.get_by_id(u.id).is_verified is True
    assert store.get_active_refresh_user("s1") is None
    assert store.verify_user_with_token("v2") is False
    assert store.verify_user_with_token("v1") is False


def test_reset_password_with_token_is_atomic_clears_lockout_and_rolls_back_on_error(
    store,
):
    u = store.create_user(email="r@ex.com", password_hash="old")
    for _ in range(3):
        store.record_failed_login(u.id, max_attempts=3, lockout_seconds=900)
    exp = datetime.now(UTC) + timedelta(hours=1)
    store.put_token("r1", purpose="reset", user_id=u.id, expires_at=exp)
    store.put_token("r2", purpose="reset", user_id=u.id, expires_at=exp)
    store.create_refresh_session("s1", user_id=u.id, expires_at=exp)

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
    assert store.is_locked(after_fail) is True
    assert store.get_active_refresh_user("s1") == u.id

    with store._connect() as conn:
        conn.execute("DROP TRIGGER fail_revoke_reset")
        conn.commit()

    assert store.reset_password_with_token("r1", "new") is True
    after_ok = store.get_by_id(u.id)
    assert after_ok.password_hash == "new"
    assert after_ok.failed_attempts == 0
    assert after_ok.locked_until is None
    assert store.get_active_refresh_user("s1") is None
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
    assert store.is_locked(refreshed) is True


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
    assert store.get_active_refresh_user("tok-stale") is None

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
    assert store.get_active_refresh_user("tok-ok") == u.id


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
