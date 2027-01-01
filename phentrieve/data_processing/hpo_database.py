"""
Simple database helper for HPO data storage.

This module provides a lightweight wrapper around SQLite for HPO term storage.
Following KISS principle: minimal abstraction, maximum clarity.

NOT a Repository pattern or ORM - just utility functions for common operations.
"""

import json
import logging
import sqlite3
import sys
import threading
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
TERM_LOOKUP_BATCH_SIZE = 400

# Schema SQL with performance optimizations
SCHEMA_SQL = """
-- Schema version tracking
PRAGMA user_version = 1;

-- Performance optimizations for read-heavy workload
PRAGMA journal_mode = WAL;        -- Write-Ahead Logging for concurrent reads
PRAGMA synchronous = NORMAL;      -- Balance safety and performance
PRAGMA cache_size = -64000;       -- 64 MB cache (negative = KB)
PRAGMA temp_store = MEMORY;       -- Store temp tables in RAM
PRAGMA mmap_size = 30000000000;   -- Memory-mapped I/O (30 GB limit)

-- Core terms table
CREATE TABLE IF NOT EXISTS hpo_terms (
    id TEXT PRIMARY KEY,              -- HP:0000123
    label TEXT NOT NULL,
    definition TEXT,
    synonyms TEXT,                    -- JSON array: ["syn1", "syn2"]
    comments TEXT,                    -- JSON array: ["comment1"]
    created_at TEXT DEFAULT (datetime('now'))
) WITHOUT ROWID;  -- Optimization: use TEXT PK directly, saves ~20% storage

-- Graph metadata (ancestors, depth)
CREATE TABLE IF NOT EXISTS hpo_graph_metadata (
    term_id TEXT PRIMARY KEY,
    depth INTEGER NOT NULL,          -- Distance from root HP:0000001
    ancestors TEXT NOT NULL,         -- JSON array: ["HP:0000001", "HP:0000118"]
    FOREIGN KEY (term_id) REFERENCES hpo_terms(id) ON DELETE CASCADE
) WITHOUT ROWID;

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_hpo_terms_label ON hpo_terms(label);
CREATE INDEX IF NOT EXISTS idx_hpo_graph_depth ON hpo_graph_metadata(depth);

-- Term alias mapping (alt_id and obsolete replaced_by -> canonical active ID)
CREATE TABLE IF NOT EXISTS hpo_term_aliases (
    alias_id TEXT PRIMARY KEY,
    canonical_id TEXT NOT NULL,
    relation TEXT NOT NULL
) WITHOUT ROWID;

-- Metadata table for tracking data source
CREATE TABLE IF NOT EXISTS generation_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now'))
);
"""


def _close_thread_connection(
    conn: sqlite3.Connection,
    connections: set[sqlite3.Connection],
    finalizers: dict[sqlite3.Connection, weakref.finalize],
    lock: threading.RLock,
) -> None:
    """Close a per-thread SQLite connection when its owning thread is finalized."""
    with lock:
        connections.discard(conn)
        finalizers.pop(conn, None)
    with suppress(sqlite3.Error):
        conn.close()


class HPODatabase:
    """
    Lightweight database helper for HPO data.

    This is NOT a Repository pattern! Just a thin wrapper for common operations.
    Keeps things simple and explicit.

    Usage:
        db = HPODatabase(Path("hpo_data.db"))
        db.initialize_schema()

        # Insert data
        terms = [{"id": "HP:0000001", "label": "All", ...}]
        db.bulk_insert_terms(terms)

        # Query data
        all_terms = db.load_all_terms()
        ancestors, depths = db.load_graph_data()

        db.close()
    """

    def __init__(self, db_path: Path | str):
        """
        Initialize database helper.

        Args:
            db_path: Path to SQLite database file (or ":memory:" for in-memory)
        """
        self.db_path = Path(db_path) if db_path != ":memory:" else db_path
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._thread_local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._finalizers: dict[sqlite3.Connection, weakref.finalize] = {}
        self._active_readers = 0
        self._closing = False

    def _open_connection(self) -> sqlite3.Connection:
        db_path_str = (
            str(self.db_path) if isinstance(self.db_path, Path) else self.db_path
        )
        conn = sqlite3.connect(
            db_path_str,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA cache_size = -16000")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA busy_timeout = 5000")
        if self.db_path != ":memory:":
            conn.execute("PRAGMA mmap_size = 268435456")
        return conn

    def get_connection(self) -> sqlite3.Connection:
        """
        Get or create database connection (lazy initialization).

        File-backed databases use one connection per thread so concurrent
        readers never share a single SQLite handle. In-memory databases share
        one connection guarded by ``self._lock``.

        Returns:
            Active SQLite connection with Row factory enabled
        """
        if self.db_path == ":memory:":
            with self._lock:
                if self._conn is None:
                    self._conn = self._open_connection()
                    self._connections.add(self._conn)
                return self._conn

        conn: sqlite3.Connection | None = getattr(self._thread_local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            with self._lock:
                self._thread_local.conn = conn
                self._connections.add(conn)
                self._finalizers[conn] = weakref.finalize(
                    threading.current_thread(),
                    _close_thread_connection,
                    conn,
                    self._connections,
                    self._finalizers,
                    self._lock,
                )
        return conn

    def _acquire_reader(self) -> None:
        with self._lock:
            self._active_readers += 1

    def _release_reader(self) -> None:
        with self._lock:
            self._active_readers -= 1
            if self._closing and self._active_readers == 0:
                self._close_connections_locked()

    @contextmanager
    def _connection_scope(self):
        """Yield a SQLite connection while deferring concurrent close().

        Serializes shared ``:memory:`` access and tracks active operations so a
        concurrent ``close()`` (for example on shared-cache eviction) waits
        until the last active reader finishes instead of closing handles
        mid-query.
        """
        if self.db_path == ":memory:":
            with self._lock:
                self._active_readers += 1
                try:
                    yield self.get_connection()
                finally:
                    self._active_readers -= 1
                    if self._closing and self._active_readers == 0:
                        self._close_connections_locked()
            return

        self._acquire_reader()
        try:
            yield self.get_connection()
        finally:
            self._release_reader()

    @contextmanager
    def transaction(self):
        """
        Context manager for database transactions.

        Automatically commits on success, rolls back on exception.
        """
        with self._connection_scope() as conn:
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def initialize_schema(self) -> None:
        """
        Create database schema if it doesn't exist.

        Idempotent: Safe to call multiple times.
        """
        with self._connection_scope() as conn:
            conn.executescript(SCHEMA_SQL)

            # Insert initial metadata (if not exists)
            try:
                conn.execute("""
                    INSERT OR IGNORE INTO generation_metadata (key, value)
                    VALUES ('schema_version', '1')
                """)
                conn.commit()
            except sqlite3.Error as e:
                logger.warning(f"Could not initialize metadata: {e}")

        logger.info(f"Initialized database schema at: {self.db_path}")

    def bulk_insert_terms(self, terms: list[dict[str, Any]]) -> int:
        """
        Bulk insert HPO terms with transaction.

        Args:
            terms: List of term dicts with keys: id, label, definition, synonyms, comments
                  Note: synonyms and comments should be JSON strings

        Returns:
            Number of terms inserted

        Raises:
            sqlite3.Error: On database errors
        """
        if not terms:
            return 0

        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO hpo_terms (id, label, definition, synonyms, comments)
                VALUES (:id, :label, :definition, :synonyms, :comments)
                """,
                terms,
            )

        logger.debug(f"Inserted {len(terms)} HPO terms")
        return len(terms)

    def bulk_insert_graph_metadata(self, metadata: list[dict[str, Any]]) -> int:
        """
        Bulk insert graph metadata with transaction.

        Args:
            metadata: List of metadata dicts with keys: term_id, depth, ancestors
                     Note: ancestors should be a JSON string

        Returns:
            Number of metadata records inserted

        Raises:
            sqlite3.Error: On database errors
        """
        if not metadata:
            return 0

        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO hpo_graph_metadata (term_id, depth, ancestors)
                VALUES (:term_id, :depth, :ancestors)
                """,
                metadata,
            )

        logger.debug(f"Inserted {len(metadata)} graph metadata records")
        return len(metadata)

    def bulk_insert_aliases(self, aliases: list[tuple[str, str, str]]) -> int:
        """Bulk insert HPO term aliases ``(alias_id, canonical_id, relation)``."""
        if not aliases:
            return 0

        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO hpo_term_aliases (alias_id, canonical_id, relation)
                VALUES (?, ?, ?)
                """,
                aliases,
            )

        logger.debug(f"Inserted {len(aliases)} HPO term aliases")
        return len(aliases)

    def load_alias_map(self) -> dict[str, str]:
        """Return ``{alias_id: canonical_id}``.

        Databases built before the alias table existed give ``{}``. Any other
        error is raised, because missing aliases would silently lose terms.
        """
        try:
            with self._connection_scope() as conn:
                cursor = conn.execute(
                    "SELECT alias_id, canonical_id FROM hpo_term_aliases"
                )
                return {
                    sys.intern(row["alias_id"]): sys.intern(row["canonical_id"])
                    for row in cursor
                }
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error):
                raise
            return {}

    def _deserialize_term_row(self, row: sqlite3.Row) -> dict[str, Any]:
        """
        Deserialize database row into term dictionary.

        Single source of truth for JSON field deserialization.
        Reused by load_all_terms() and get_terms_by_ids().

        Args:
            row: SQLite Row object with term data

        Returns:
            Dictionary with deserialized JSON fields

        Note:
            Following DRY principle - JSON deserialization logic in one place.
        """
        term = dict(row)
        # Deserialize JSON fields (handle None/empty gracefully)
        term["synonyms"] = json.loads(term.get("synonyms") or "[]")
        term["comments"] = json.loads(term.get("comments") or "[]")
        return term

    def load_all_terms(self) -> list[dict[str, Any]]:
        """
        Load all HPO terms from database.

        Returns:
            List of term dicts with deserialized synonyms and comments
        """
        with self._connection_scope() as conn:
            cursor = conn.execute(
                """
                SELECT id, label, definition, synonyms, comments
                FROM hpo_terms
                ORDER BY id
                """
            )

            # Use shared helper (DRY)
            terms = [self._deserialize_term_row(row) for row in cursor]

        logger.debug(f"Loaded {len(terms)} HPO terms from database")
        return terms

    def load_graph_data(self) -> tuple[dict[str, set[str]], dict[str, int]]:
        """
        Load graph metadata (ancestors and depths).

        Returns:
            Tuple of (ancestors_map, depths_map)
            - ancestors_map: {term_id: set of ancestor IDs}
            - depths_map: {term_id: depth from root}
        """
        ancestors_map: dict[str, set[str]] = {}
        depths_map: dict[str, int] = {}

        with self._connection_scope() as conn:
            cursor = conn.execute(
                """
                SELECT term_id, depth, ancestors
                FROM hpo_graph_metadata
                """
            )

            for row in cursor:
                term_id = sys.intern(row["term_id"])
                depths_map[term_id] = row["depth"]
                # Deserialize JSON array to set with interned term IDs
                ancestors_map[term_id] = {
                    sys.intern(ancestor_id)
                    for ancestor_id in json.loads(row["ancestors"])
                }

        logger.debug(f"Loaded graph data for {len(ancestors_map)} terms")
        return ancestors_map, depths_map

    def get_label_map(self) -> dict[str, str]:
        """
        Get efficient ID -> label mapping.

        Optimized for CLI label lookup (avoids loading full term data).

        Returns:
            Dictionary mapping {term_id: label}
        """
        with self._connection_scope() as conn:
            cursor = conn.execute("SELECT id, label FROM hpo_terms")
            label_map = {row["id"]: row["label"] for row in cursor}

        logger.debug(f"Loaded {len(label_map)} labels")
        return label_map

    def get_terms_by_ids(self, term_ids: list[str]) -> dict[str, dict[str, Any]]:
        """
        Efficiently fetch multiple HPO terms by IDs in a single query.

        Uses parameterized SQL query with IN clause for batch retrieval.
        Provides O(n) performance where n = len(term_ids).

        Args:
            term_ids: List of HPO term IDs (e.g., ["HP:0001250", "HP:0002119"])

        Returns:
            Dictionary mapping {term_id: term_data} where term_data includes:
            - id: str
            - label: str
            - definition: str (empty string if missing)
            - synonyms: list[str] (deserialized from JSON)
            - comments: list[str] (deserialized from JSON)

        Performance:
            - Single SQL query using IN clause (O(n))
            - Returns empty dict if term_ids is empty (short-circuit)
            - Handles missing terms gracefully (logs warning, skips)

        Example:
            >>> db = HPODatabase(Path("hpo_data.db"))
            >>> terms = db.get_terms_by_ids(["HP:0001250", "HP:0002119"])
            >>> terms["HP:0001250"]["definition"]
            "A seizure is an intermittent abnormality..."
            >>> terms["HP:0001250"]["synonyms"]
            ["Seizures", "Epileptic seizure"]

        Note:
            Uses _deserialize_term_row() for DRY consistency with load_all_terms().
        """
        if not term_ids:
            logger.debug("Empty term_ids list provided to get_terms_by_ids")
            return {}

        unique_ids = list(dict.fromkeys(term_ids))
        terms_map: dict[str, dict[str, Any]] = {}
        with self._connection_scope() as conn:
            for start in range(0, len(unique_ids), TERM_LOOKUP_BATCH_SIZE):
                batch_ids = unique_ids[start : start + TERM_LOOKUP_BATCH_SIZE]
                placeholders = ",".join("?" * len(batch_ids))
                query = f"""
                    SELECT id, label, definition, synonyms, comments
                    FROM hpo_terms
                    WHERE id IN ({placeholders})
                """  # noqa: S608 - False positive: using parameterized query with placeholders
                cursor = conn.execute(query, batch_ids)
                terms_map.update(
                    {row["id"]: self._deserialize_term_row(row) for row in cursor}
                )

        # Log warning for any missing terms
        if len(terms_map) < len(unique_ids):
            found_ids = set(terms_map.keys())
            missing_ids = set(unique_ids) - found_ids
            # Show first 5 missing IDs (avoid log spam)
            sample = sorted(missing_ids)[:5]
            suffix = "..." if len(missing_ids) > 5 else ""
            logger.warning(f"Terms not found in database: {sample}{suffix}")

        logger.debug(f"Fetched {len(terms_map)}/{len(unique_ids)} terms from database")
        return terms_map

    def optimize(self) -> None:
        """
        Optimize database: run ANALYZE for query planner statistics.

        Should be called after bulk inserts to update query planner stats.
        Can improve query performance by 10-30%.
        """
        with self._connection_scope() as conn:
            conn.execute("ANALYZE")
            conn.commit()
        logger.info("Database optimized with ANALYZE")

    def get_schema_version(self) -> int:
        """
        Get current schema version.

        Returns:
            Schema version number (from PRAGMA user_version)
        """
        with self._connection_scope() as conn:
            result = conn.execute("PRAGMA user_version").fetchone()
            return result[0] if result else 0

    def get_term_count(self) -> int:
        """
        Get total number of HPO terms in database.

        Returns:
            Count of terms
        """
        with self._connection_scope() as conn:
            result = conn.execute("SELECT COUNT(*) FROM hpo_terms").fetchone()
            return result[0] if result else 0

    def set_metadata(self, key: str, value: str) -> None:
        """
        Store metadata key-value pair in database.

        Args:
            key: Metadata key (e.g., "hpo_version", "hpo_download_date")
            value: Metadata value

        Raises:
            sqlite3.Error: On database errors
        """
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO generation_metadata (key, value, updated_at)
                VALUES (?, ?, datetime('now'))
                """,
                (key, value),
            )
        logger.debug("Set metadata: %s = %s", key, value)

    def get_metadata(self, key: str) -> str | None:
        """
        Retrieve metadata value by key.

        Args:
            key: Metadata key to retrieve

        Returns:
            Metadata value if found, None otherwise
        """
        with self._connection_scope() as conn:
            result = conn.execute(
                "SELECT value FROM generation_metadata WHERE key = ?", (key,)
            ).fetchone()
        if result:
            value: str = result[0]
            logger.debug("Retrieved metadata: %s = %s", key, value)
            return value
        logger.debug("Metadata not found: %s", key)
        return None

    def _close_connections_locked(self) -> None:
        """Close all tracked SQLite handles (caller must hold ``self._lock``)."""
        for finalizer in self._finalizers.values():
            finalizer.detach()
        self._finalizers.clear()
        for conn in list(self._connections):
            with suppress(sqlite3.Error):
                conn.close()
        self._connections.clear()
        self._conn = None
        self._thread_local = threading.local()
        self._closing = False
        logger.debug("Database connection closed")

    def close(self) -> None:
        """Close all database connections opened by this helper.

        If another thread is actively running a query, closing is deferred until
        the last active reader finishes so concurrent readers never hit
        ``sqlite3.ProgrammingError`` mid-query.
        """
        with self._lock:
            self._closing = True
            if self._active_readers == 0:
                self._close_connections_locked()

    @property
    def is_closed(self) -> bool:
        """
        Check if database connection is closed.

        Returns:
            True if no connections are open, False if any connection is open
        """
        with self._lock:
            return self._conn is None and not self._connections

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit: always close connection."""
        self.close()
        return False  # Don't suppress exceptions
