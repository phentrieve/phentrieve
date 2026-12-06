"""
HPO term details enrichment utilities.

Provides pure functions for adding definitions and synonyms to query results.
Following functional programming principles: no side effects, returns new objects.
"""

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from phentrieve.config import DEFAULT_HPO_DB_FILENAME
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.utils import get_default_data_dir, resolve_data_path
from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)


def _db_cache_key(db_path_str: str) -> tuple[str, int, int, int, int]:
    try:
        st = os.stat(db_path_str)
        return (db_path_str, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return (db_path_str, -1, -1, -1, -1)


class _SharedDatabaseCache:
    """Thread-safe single-entry HPODatabase cache invalidated on file stat changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, int, int, int, int] | None = None
        self._instance: HPODatabase | None = None

    def __call__(self, db_path_str: str) -> HPODatabase:
        """Get shared HPODatabase instance, refreshing if the backing file changed."""
        key = _db_cache_key(db_path_str)
        old_db: HPODatabase | None = None
        with self._lock:
            if self._instance is not None and self._key == key:
                return self._instance
            new_db = HPODatabase(db_path_str)
            old_db = self._instance
            self._key = key
            self._instance = new_db
        if old_db is not None:
            old_db.close()
        return new_db

    @contextmanager
    def acquire(self, db_path_str: str) -> Iterator[HPODatabase]:
        """Borrow the shared HPODatabase, deferring eviction close until exit."""
        key = _db_cache_key(db_path_str)
        old_db: HPODatabase | None = None
        with self._lock:
            if self._instance is not None and self._key == key:
                db = self._instance
            else:
                db = HPODatabase(db_path_str)
                old_db = self._instance
                self._key = key
                self._instance = db
            db._acquire_reader()
        try:
            if old_db is not None:
                old_db.close()
            yield db
        finally:
            db._release_reader()

    def cache_clear(self) -> None:
        """Evict and close the cached HPODatabase instance."""
        with self._lock:
            old_db = self._instance
            self._key = None
            self._instance = None
        if old_db is not None:
            old_db.close()


get_shared_database = _SharedDatabaseCache()


def enrich_results_with_details(
    results: list[dict],
    data_dir_override: str | None = None,
) -> list[dict]:
    """
    Enrich HPO query results with definitions and synonyms.

    Returns NEW dictionaries with added detail fields. Input is NOT modified.
    Following pure function principles: no side effects.

    Args:
        results: List of result dicts containing at minimum:
                 - hpo_id: str
                 - label: str
                 Additional fields (similarity, scores) are preserved.
        data_dir_override: Optional data directory path override

    Returns:
        NEW list with enriched result dictionaries containing:
        - All original fields (preserved via spread operator)
        - definition: str | None (None if missing in database)
        - synonyms: list[str] | None (None if missing in database)

    Raises:
        sqlite3.Error: On database connection/query failures (fail fast)

    Performance:
        - Single database query for all terms (batch lookup)
        - O(n) where n = len(results)
        - Typical: < 50ms for 10-50 terms

    Error Handling:
        - Missing database: Handled gracefully, returns results with None details
        - Missing terms: Handled gracefully, adds None for those terms
        - Database errors: Propagate (fail fast, don't mask problems)

    Example:
        >>> results = [
        ...     {"hpo_id": "HP:0001250", "label": "Seizure", "similarity": 0.95}
        ... ]
        >>> enriched = enrich_results_with_details(results)
        >>> enriched[0]["definition"]  # New field added
        "A seizure is an intermittent abnormality..."
        >>> enriched[0]["similarity"]  # Original field preserved
        0.95
        >>> results[0].get("definition")  # Original NOT modified
        None

    Note:
        Uses get_shared_database() for connection reuse (performance).
        Follows DRY principle: reuses HPODatabase.get_terms_by_ids().
    """
    if not results:
        logger.debug("Empty results list, returning empty list")
        return []

    # Resolve database path
    data_dir = resolve_data_path(data_dir_override, "data_dir", get_default_data_dir)
    db_path = data_dir / DEFAULT_HPO_DB_FILENAME

    # Check database exists (expected error at startup - handle gracefully)
    if not db_path.exists():
        logger.warning(
            "Database not found: %s. Returning results without details. Run 'phentrieve data prepare' to generate database.",
            _sanitize(db_path),
        )
        # Return NEW dicts with None details (preserve original)
        return [{**result, "definition": None, "synonyms": None} for result in results]

    # Fetch term details (let database errors propagate - unexpected failures)
    hpo_ids = [result["hpo_id"] for result in results]

    # Use shared connection (cached, thread-safe); hold reader ref across query
    # so concurrent cache eviction defers closing handles until query exits.
    # Let any database errors propagate (fail fast).
    with get_shared_database.acquire(str(db_path)) as db:
        terms_map = db.get_terms_by_ids(hpo_ids)

    # Create NEW enriched dictionaries (pure function - no mutation)
    enriched_results = []
    for result in results:
        hpo_id = result["hpo_id"]
        term_data = terms_map.get(hpo_id, {})

        # Extract details (convert empty strings to None for API clarity)
        definition = term_data.get("definition", "")
        synonyms = term_data.get("synonyms", [])

        # Create NEW dict with all original fields + details
        enriched = {
            **result,  # Spread all original fields
            "definition": definition if definition else None,
            "synonyms": synonyms if synonyms else None,
        }
        enriched_results.append(enriched)

    logger.debug(
        "Enriched %s results with details (%s found in database)",
        _sanitize(len(enriched_results)),
        _sanitize(len(terms_map)),
    )

    return enriched_results
