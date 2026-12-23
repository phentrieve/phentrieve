"""Switching to WAL while other workers start."""

import sqlite3
import threading
from contextlib import closing

import pytest

from api.sqlite_wal import enable_wal

pytestmark = pytest.mark.unit


@pytest.fixture
def locked_db(tmp_path):
    """A rollback-journal database that another connection is writing to."""
    path = tmp_path / "app.db"
    holder = sqlite3.connect(path, check_same_thread=False)
    holder.execute("CREATE TABLE t (x)")
    holder.commit()
    holder.execute("BEGIN IMMEDIATE")
    yield path, holder
    holder.close()


def _connect(path):
    # No busy timeout: SQLite may ignore it for this switch
    return closing(sqlite3.connect(path, timeout=0))


def test_waits_until_the_other_worker_is_done(locked_db):
    path, holder = locked_db
    release = threading.Timer(0.2, holder.commit)
    release.start()
    with _connect(path) as connection:
        enable_wal(connection)
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    release.join()


def test_gives_up_after_the_timeout(locked_db):
    path, _ = locked_db
    with (
        _connect(path) as connection,
        pytest.raises(sqlite3.OperationalError, match="locked"),
    ):
        enable_wal(connection, timeout_s=0.1)


def test_other_errors_are_not_retried(tmp_path):
    path = tmp_path / "broken.db"
    path.write_bytes(b"not a database, but long enough to be read as one" * 40)
    with _connect(path) as connection, pytest.raises(sqlite3.DatabaseError):
        enable_wal(connection, timeout_s=60)
