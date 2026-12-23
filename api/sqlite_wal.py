"""Switch a SQLite database to write-ahead logging, also at a concurrent start."""

import sqlite3
import time


def enable_wal(connection: sqlite3.Connection, timeout_s: float = 5.0) -> None:
    """Set ``journal_mode = WAL``, waiting while another process holds a lock.

    SQLite can report "database is locked" for this switch without honouring
    ``busy_timeout``, e.g. when several workers open a new database together.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            busy = exc.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
            if not busy or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
