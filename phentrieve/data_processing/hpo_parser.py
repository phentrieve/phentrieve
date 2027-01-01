#!/usr/bin/env python3
"""
HPO data processing and preparation module.

This module provides functions for downloading, parsing, and processing
Human Phenotype Ontology (HPO) data including:
- Downloading the HPO JSON file
- Extracting ALL individual HPO terms
- Building the HPO graph structure
- Precomputing graph properties (ancestor sets, term depths) for ALL terms
"""

import hashlib
import json
import logging
import os
import re
import sys
from collections import defaultdict, deque
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

# Assuming config and utils are in the phentrieve package and accessible
from phentrieve.config import (
    DEFAULT_HPO_DB_FILENAME,
    DEFAULT_HPO_FILENAME,
    HPO_BASE_URL,
    HPO_CHUNK_SIZE,
    HPO_DOWNLOAD_TIMEOUT,
    HPO_VERSION,
)
from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.utils import (
    get_default_data_dir,
    normalize_id,
    resolve_data_path,
)

# HPO GitHub API for fetching latest version
HPO_GITHUB_API_URL = (
    "https://api.github.com/repos/obophenotype/human-phenotype-ontology/releases/latest"
)

TRUE_ONTOLOGY_ROOT = "HP:0000001"  # All of HPO

logger = logging.getLogger(__name__)


# --- HPO Version Resolution ---
#
# Functions for resolving HPO version (fetch latest from GitHub or use specified)
# ---


def get_latest_hpo_version() -> str:
    """
    Fetch the latest HPO release version from GitHub API.

    Returns:
        Latest version tag (e.g., "v2025-11-24")

    Raises:
        RuntimeError: If unable to fetch latest version from GitHub
    """
    logger.info("Fetching latest HPO version from GitHub...")
    try:
        response = requests.get(
            HPO_GITHUB_API_URL,
            headers={"Accept": "application/vnd.github.v3+json"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        tag_name = data.get("tag_name")
        if not tag_name or not isinstance(tag_name, str):
            raise RuntimeError("GitHub API response missing 'tag_name'")
        logger.info(f"Latest HPO version: {tag_name}")
        # Type is narrowed to str by isinstance check above
        result: str = tag_name
        return result
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to fetch latest HPO version from GitHub: {e}")


def resolve_hpo_version(version: str | None = None) -> str:
    """
    Resolve HPO version string to an actual version tag.

    Args:
        version: Version string. If None or "latest", fetches from GitHub.
                 Otherwise, returns the provided version.

    Returns:
        Resolved version tag (e.g., "v2025-11-24")

    Raises:
        RuntimeError: If version is "latest" and unable to fetch from GitHub
    """
    if version is None or version.lower() == "latest":
        return get_latest_hpo_version()
    return version


def get_hpo_json_url(version: str) -> str:
    """
    Construct the HPO JSON download URL for a specific version.

    Args:
        version: HPO version tag (e.g., "v2025-11-24")

    Returns:
        Full URL to download hp.json for the specified version
    """
    return f"{HPO_BASE_URL}/{version}/hp.json"


# --- Safe Dictionary Access Helpers (Issue #23) ---
#
# These helpers provide defensive access to nested dictionary structures
# in the HPO JSON data. They prevent KeyError crashes when the HPO
# Consortium modifies the JSON schema format.
#
# Design: Simple utility functions (not classes) following KISS principle
# See: https://github.com/phentrieve/phentrieve/issues/23
# ---


def safe_get_nested(data: dict, *keys: str, default: Any = None) -> Any:
    """
    Safely access nested dictionary keys without raising KeyError.

    This helper traverses a nested dictionary structure safely, returning
    a default value if any key in the path is missing or if an intermediate
    value is not a dictionary.

    Args:
        data: Dictionary to access
        *keys: Sequence of keys to traverse (e.g., "meta", "definition", "val")
        default: Value to return if any key is missing (default: None)

    Returns:
        Value at the nested path, or default if path cannot be traversed

    Examples:
        >>> node = {"meta": {"definition": {"val": "A seizure"}}}
        >>> safe_get_nested(node, "meta", "definition", "val", default="")
        'A seizure'

        >>> safe_get_nested(node, "meta", "missing", "val", default="")
        ''

        >>> safe_get_nested({}, "meta", "definition", "val", default="N/A")
        'N/A'

    Note:
        Returns None if the final value is explicitly None in the dict,
        unless a different default is provided.
    """
    result: Any = data
    for key in keys:
        if isinstance(result, dict):
            result = result.get(key)
            if result is None:
                return default
        else:
            return default
    return result if result is not None else default


def safe_get_list(data: dict, *keys: str, default: list | None = None) -> list:
    """
    Safely access a nested list field, ensuring correct type.

    Similar to safe_get_nested, but specifically for list fields. Validates
    that the retrieved value is actually a list, returning the default if
    the field is missing, None, or not a list type.

    Args:
        data: Dictionary to access
        *keys: Sequence of keys to traverse (e.g., "meta", "synonyms")
        default: List to return if field missing or wrong type (default: empty list)

    Returns:
        List at the nested path, or default if missing/wrong type

    Examples:
        >>> node = {"meta": {"synonyms": [{"val": "syn1"}, {"val": "syn2"}]}}
        >>> safe_get_list(node, "meta", "synonyms", default=[])
        [{'val': 'syn1'}, {'val': 'syn2'}]

        >>> safe_get_list(node, "meta", "missing", default=[])
        []

        >>> bad_node = {"meta": {"synonyms": "not_a_list"}}
        >>> safe_get_list(bad_node, "meta", "synonyms", default=[])
        []

    Note:
        Always returns a list (never None), defaulting to empty list if
        no explicit default provided.
    """
    if default is None:
        default = []

    result = safe_get_nested(data, *keys, default=default)
    if isinstance(result, list):
        return result
    return default


def log_missing_field(term_id: str, field_path: str, level: str = "debug") -> None:
    """
    Log missing optional field in structured, consistent format.

    Provides consistent logging for missing optional fields during HPO
    parsing, making it easy to track data quality and schema deviations.

    Args:
        term_id: HPO term ID (e.g., "HP:0001250")
        field_path: Dot-separated path to missing field (e.g., "meta.definition.val")
        level: Logging level - one of "debug", "info", "warning", "error"

    Examples:
        >>> log_missing_field("HP:0001250", "meta.definition.val", level="debug")
        # Logs: "Term HP:0001250 missing optional field: meta.definition.val"

        >>> log_missing_field("HP:0000001", "meta.synonyms", level="info")
        # Logs at INFO level

    Note:
        Validates level parameter to prevent AttributeError. Defaults to
        debug if invalid level provided.
    """
    valid_levels = {"debug", "info", "warning", "error"}
    if level not in valid_levels:
        level = "debug"

    msg = f"Term {term_id} missing optional field: {field_path}"
    log_func = getattr(logger, level)
    log_func(msg)


def log_parsing_summary(stats: dict[str, int], total_terms: int) -> None:
    """
    Log summary statistics of HPO parsing results.

    Provides a clear overview of data quality metrics, showing how many
    terms are missing optional fields. Useful for monitoring schema
    changes and data completeness.

    Args:
        stats: Dictionary mapping field names to counts of missing occurrences
               (e.g., {"definitions": 150, "synonyms": 45})
        total_terms: Total number of HPO terms parsed

    Examples:
        >>> stats = {"definitions": 150, "synonyms": 45, "comments": 1200}
        >>> log_parsing_summary(stats, total_terms=19534)
        # Logs:
        # === HPO Parsing Summary ===
        # Total terms parsed: 19534
        #   Missing definitions: 150 (0.8%)
        #   Missing synonyms: 45 (0.2%)
        #   Missing comments: 1200 (6.1%)

    Note:
        Only logs fields with non-zero counts to reduce noise in logs.
    """
    logger.info("=== HPO Parsing Summary ===")
    logger.info(f"Total terms parsed: {total_terms}")

    if total_terms == 0:
        logger.warning("No terms parsed - cannot calculate percentages")
        return

    for field_name, count in sorted(stats.items()):
        if count > 0:
            percentage = (count / total_terms) * 100
            logger.info(f"  Missing {field_name}: {count} ({percentage:.1f}%)")


# --- End Safe Dictionary Access Helpers ---


# --- Obsolete Term Detection (Issue #133) ---
#
# These helpers detect obsolete HPO terms using OBO Graphs conventions.
# Obsolete terms should be filtered from the index to prevent retrieval errors.
#
# Detection criteria (per HPO Obsoletion Wiki):
# 1. meta.deprecated == true (OWL:deprecated annotation)
# 2. Label starts with "obsolete " (case-insensitive)
#
# See: https://github.com/obophenotype/human-phenotype-ontology/wiki/Obsoletion
# See: https://github.com/phentrieve/phentrieve/issues/133
# ---


def is_obsolete_term(node_data: dict) -> bool:
    """
    Check if an HPO term is obsolete using OBO Graphs conventions.

    Detection criteria (per HPO Obsoletion Wiki):
    1. meta.deprecated == true (OWL:deprecated annotation)
    2. Label starts with "obsolete " (case-insensitive)

    Args:
        node_data: Raw node dictionary from HPO JSON (OBO Graphs format)

    Returns:
        True if term is obsolete, False otherwise

    Examples:
        >>> node = {"lbl": "obsolete Clitoromegaly", "meta": {"deprecated": True}}
        >>> is_obsolete_term(node)
        True

        >>> node = {"lbl": "Seizure", "meta": {"definition": {"val": "..."}}}
        >>> is_obsolete_term(node)
        False

    Note:
        Both criteria are typically present together in HPO data, but we check
        both for robustness against schema variations.
    """
    # Check deprecated flag in meta (primary criterion)
    deprecated = safe_get_nested(node_data, "meta", "deprecated", default=False)
    if deprecated is True:
        return True

    # Check label prefix (secondary criterion, case-insensitive)
    label = node_data.get("lbl", "")
    if isinstance(label, str) and label.lower().startswith("obsolete "):
        return True

    return False


def get_replacement_term(node_data: dict) -> str | None:
    """
    Get the replacement term ID for an obsolete term.

    Uses IAO_0100001 ("term replaced by") annotation from OBO Graphs format.
    This is useful for tracking term migrations and providing user guidance.

    Args:
        node_data: Raw node dictionary from HPO JSON

    Returns:
        Replacement term ID (e.g., "HP:0000510") or None if not specified

    Examples:
        >>> node = {
        ...     "meta": {
        ...         "deprecated": True,
        ...         "basicPropertyValues": [
        ...             {"pred": "http://purl.obolibrary.org/obo/IAO_0100001",
        ...              "val": "HP:0008665"}
        ...         ]
        ...     }
        ... }
        >>> get_replacement_term(node)
        'HP:0008665'

    Note:
        The IAO_0100001 predicate is the standard OBO annotation for
        "term replaced by". The value may be a full URI or HP ID.
    """
    basic_props = safe_get_list(node_data, "meta", "basicPropertyValues", default=[])
    for prop in basic_props:
        if not isinstance(prop, dict):
            continue
        pred = prop.get("pred", "")
        # IAO_0100001 is "term replaced by"
        if "IAO_0100001" in pred:
            val = prop.get("val", "")
            if val:
                return normalize_id(val)
    return None


# --- End Obsolete Term Detection ---


def compute_file_sha256(file_path: Path) -> str:
    """Return the SHA-256 digest for a file without loading it into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(HPO_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hpo_json_sha256(hpo_file_path: Path, expected_sha256: str) -> str:
    """Verify an HPO JSON file against a pinned SHA-256 digest."""
    normalized_expected = expected_sha256.lower()
    if len(normalized_expected) != 64 or any(
        character not in "0123456789abcdef" for character in normalized_expected
    ):
        raise ValueError(
            "Expected HPO SHA-256 must be a 64-character hexadecimal digest"
        )

    actual_sha256 = compute_file_sha256(hpo_file_path)
    if actual_sha256 != normalized_expected:
        raise ValueError(
            "HPO JSON SHA-256 mismatch: "
            f"expected {normalized_expected}, got {actual_sha256}"
        )
    return actual_sha256


def get_hpo_release_date(version: str) -> str:
    """Extract and validate the ISO release date embedded in an HPO release tag."""
    try:
        return date.fromisoformat(version.removeprefix("v")).isoformat()
    except ValueError as error:
        raise ValueError(
            f"HPO release tag must use vYYYY-MM-DD format, got {version!r}"
        ) from error


def download_hpo_json(
    hpo_file_path: Path,
    version: str | None = None,
    expected_sha256: str | None = None,
) -> bool:
    """
    Download a specific version of the HPO JSON file.

    Args:
        hpo_file_path: Path to save the downloaded file
        version: HPO version tag (e.g., "v2025-11-24"). If None or "latest",
                 fetches the latest version from GitHub.
        expected_sha256: Optional pinned digest required for a reproducible input.

    Returns:
        True if download succeeded, False otherwise
    """
    # Resolve version (fetch latest if needed)
    resolved_version = resolve_hpo_version(version)
    download_url = get_hpo_json_url(resolved_version)

    hpo_file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file_path = hpo_file_path.with_name(f".{hpo_file_path.name}.part")
    logger.info(
        f"Attempting to download HPO JSON ({resolved_version}) from {download_url} to {hpo_file_path}"
    )
    try:
        response = requests.get(download_url, stream=True, timeout=HPO_DOWNLOAD_TIMEOUT)
        response.raise_for_status()
        with temporary_file_path.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=HPO_CHUNK_SIZE):
                if chunk:
                    file_handle.write(chunk)
        if expected_sha256 is not None:
            verify_hpo_json_sha256(temporary_file_path, expected_sha256)
        temporary_file_path.replace(hpo_file_path)
        logger.info(f"HPO JSON file ({resolved_version}) downloaded successfully.")
        return True
    except requests.exceptions.RequestException as e:
        temporary_file_path.unlink(missing_ok=True)
        logger.error(f"Error downloading HPO JSON file: {e}")
        return False
    except ValueError:
        temporary_file_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        temporary_file_path.unlink(missing_ok=True)
        logger.error(f"An unexpected error occurred during HPO JSON download: {e}")
        return False


def load_hpo_json(hpo_file_path: Path) -> dict[str, Any] | None:
    """Load the HPO JSON file, or return None if it cannot be read."""
    try:
        logger.info(f"Loading HPO JSON from {hpo_file_path}")
        with open(hpo_file_path, encoding="utf-8") as f:
            data = json.load(f)
        logger.info("HPO JSON file loaded successfully.")
        # Cast to dict to match return type annotation
        return dict(data) if isinstance(data, dict) else {}
    except ValueError as e:  # malformed JSON or not UTF-8
        logger.error(f"Error decoding HPO JSON file {hpo_file_path}: {e}")
        return None
    except OSError as e:
        logger.error(f"Error loading HPO JSON file {hpo_file_path}: {e}")
        return None


def _parse_hpo_json_to_graphs(
    hpo_data: dict,
    include_obsolete: bool = False,
) -> tuple[
    dict[str, dict] | None,
    dict[str, list[str]] | None,
    dict[str, list[str]] | None,
    set[str] | None,
    int,  # obsolete_count - number of obsolete terms filtered
]:
    """
    Parses raw HPO JSON data into term data, parent->child, and child->parent relationships.

    Uses safe dictionary access patterns to handle schema variations gracefully (Issue #23).
    Filters obsolete terms by default to prevent retrieval errors (Issue #133).

    Args:
        hpo_data: Raw HPO JSON data (OBOGraph format)
        include_obsolete: If True, include obsolete terms (for analysis). Default False.

    Returns:
        Tuple of (nodes_data, parent_to_children, child_to_parents, term_ids, obsolete_count)
        Returns (None, None, None, None, 0) if critical structure missing

    Resilience (Issue #23):
        - Validates graphs array exists and has content
        - Handles missing 'nodes' or 'edges' arrays gracefully
        - Supports both 'sub' and 'subj' edge field variants
        - Logs detailed error messages for debugging

    Obsolete Filtering (Issue #133):
        - Filters terms with meta.deprecated == true
        - Filters terms with label prefix "obsolete "
        - Logs statistics on filtered terms
    """
    all_nodes_data: dict[str, dict] = {}
    parent_to_children_map: dict[str, list[str]] = defaultdict(list)
    child_to_parents_map: dict[str, list[str]] = defaultdict(list)
    all_term_ids: set[str] = set()
    obsolete_count = 0  # Track filtered obsolete terms (Issue #133)

    logger.debug("Parsing nodes and edges from HPO JSON...")

    # SAFE: Validate graphs array structure (Issue #23)
    graphs_data = hpo_data.get("graphs")
    if not graphs_data:
        logger.error(
            f"Invalid HPO JSON structure: 'graphs' field is missing. "
            f"Available top-level keys: {list(hpo_data.keys())}"
        )
        return None, None, None, None, 0

    if not isinstance(graphs_data, list):
        logger.error(
            f"Invalid HPO JSON structure: 'graphs' must be a list, "
            f"but got {type(graphs_data).__name__}"
        )
        return None, None, None, None, 0

    if len(graphs_data) == 0:
        logger.error("Invalid HPO JSON structure: 'graphs' array is empty")
        return None, None, None, None, 0

    graph = graphs_data[0]  # Assume single graph structure

    # SAFE: Get nodes with fallback (Issue #23)
    raw_nodes = graph.get("nodes", [])
    if not raw_nodes:
        logger.warning("No nodes found in HPO graph data")

    # Process nodes
    for node_obj in raw_nodes:
        # SAFE: Get node ID safely (Issue #23)
        original_id = node_obj.get("id")
        if not original_id:
            # SAFE: Get label for better error message (Issue #23)
            node_label = node_obj.get("lbl", "N/A")
            logger.warning(
                f"Node found without required 'id' field. Label: {node_label}"
            )
            continue

        node_id_norm = normalize_id(original_id)
        if node_id_norm and node_id_norm.startswith("HP:"):
            # FILTER: Skip obsolete terms unless explicitly included (Issue #133)
            if not include_obsolete and is_obsolete_term(node_obj):
                obsolete_count += 1
                # Log first few obsolete terms at debug level
                if obsolete_count <= 5:
                    replacement = get_replacement_term(node_obj)
                    label = node_obj.get("lbl", "N/A")
                    logger.debug(
                        f"Filtering obsolete term: {node_id_norm} ({label})"
                        + (f" -> replaced by {replacement}" if replacement else "")
                    )
                continue

            all_nodes_data[node_id_norm] = node_obj
            all_term_ids.add(node_id_norm)
        # else: # Optionally log non-HP terms or terms that don't normalize
        # logger.debug(f"Skipping node with non-HP or unnormalizable ID: {original_id} -> {node_id_norm}")

    if (
        TRUE_ONTOLOGY_ROOT not in all_term_ids and TRUE_ONTOLOGY_ROOT in all_nodes_data
    ):  # double check if normalize_id was the issue
        all_term_ids.add(TRUE_ONTOLOGY_ROOT)  # ensure root is there
        logger.info(
            f"Manually added {TRUE_ONTOLOGY_ROOT} to all_term_ids as it was in all_nodes_data but not initially in set"
        )

    # SAFE: Get edges with fallback (Issue #23)
    raw_edges = graph.get("edges", [])
    if not raw_edges:
        logger.warning("No edges found in HPO graph data")

    # Process edges for parent->child and child->parent mappings (is_a)
    for edge_obj in raw_edges:
        pred = edge_obj.get("pred")

        # Standard 'is_a' or common URI for 'is_a'
        if (
            pred == "is_a"
            or pred == "http://www.w3.org/2000/01/rdf-schema#subClassOf"
            or pred == "http://purl.obolibrary.org/obo/BFO_0000050"
        ):
            # SAFE: Handle both 'sub' and 'subj' variants (Issue #23)
            subj_orig = edge_obj.get("sub") or edge_obj.get("subj")  # child
            obj_orig = edge_obj.get("obj")  # parent

            if not subj_orig or not obj_orig:
                # SAFE: More detailed error message (Issue #23)
                logger.warning(
                    f"Edge found with missing subject or object. "
                    f"subj/sub: {subj_orig}, obj: {obj_orig}, pred: {pred}"
                )
                continue

            subj_norm = normalize_id(subj_orig)
            obj_norm = normalize_id(obj_orig)

            if (
                subj_norm
                and obj_norm
                and subj_norm.startswith("HP:")
                and obj_norm.startswith("HP:")
            ):
                # Ensure both terms are known (were parsed as nodes)
                if subj_norm in all_term_ids and obj_norm in all_term_ids:
                    parent_to_children_map[obj_norm].append(subj_norm)
                    child_to_parents_map[subj_norm].append(obj_norm)
                # else: # Optionally log edges connecting to unknown terms
                # logger.debug(f"Edge connects unknown terms: {subj_norm} is_a {obj_norm}")

    num_parent_child_edges = sum(len(v) for v in parent_to_children_map.values())
    num_child_parent_edges = sum(len(v) for v in child_to_parents_map.values())

    # Log parsing statistics including obsolete filtering (Issue #133)
    total_hp_nodes = len(all_nodes_data) + obsolete_count
    logger.info(
        f"Parsed {len(all_nodes_data)} active HPO terms "
        f"(filtered {obsolete_count} obsolete out of {total_hp_nodes} total). "
        f"Found {num_parent_child_edges} parent->child and "
        f"{num_child_parent_edges} child->parent 'is_a' relationships"
    )

    if obsolete_count > 0:
        obsolete_pct = (
            (obsolete_count / total_hp_nodes) * 100 if total_hp_nodes > 0 else 0
        )
        logger.info(
            f"Obsolete term filtering (Issue #133): {obsolete_count} terms "
            f"({obsolete_pct:.1f}%) excluded from index"
        )

    # Ensure the true ontology root is present if defined
    if TRUE_ONTOLOGY_ROOT not in all_term_ids:
        logger.warning(
            f"True ontology root {TRUE_ONTOLOGY_ROOT} not found among parsed term IDs. "
            f"This may affect depth/ancestor calculations"
        )
        # If it was in the original nodes but got filtered by normalize_id or other logic, this is an issue.
        # For now, we proceed, but this is a critical warning.
        # One might consider adding it manually if it's absolutely essential and known to be the root.
        # e.g. if TRUE_ONTOLOGY_ROOT in all_nodes_data: all_term_ids.add(TRUE_ONTOLOGY_ROOT)

    return (
        all_nodes_data,
        parent_to_children_map,
        child_to_parents_map,
        all_term_ids,
        obsolete_count,
    )


def compute_ancestors_iterative(
    child_to_parents_map: dict[str, list[str]], all_term_ids: set[str]
) -> dict[str, set[str]]:
    """
    Compute all ancestors (including self) for each HPO term using iterative BFS.
    Args:
        child_to_parents_map: Dictionary mapping child term IDs to lists of direct parent IDs.
        all_term_ids: A set containing all known HPO term IDs in the ontology.
    Returns:
        Dictionary mapping term IDs to sets of all ancestor IDs (including self).
    """
    logger.info("Computing ancestors for all HPO terms (iterative BFS approach)...")
    ancestors_map: dict[str, set[str]] = {}

    for term_id in tqdm(all_term_ids, desc="Computing ancestors", unit="term"):
        current_term_ancestors = {term_id}  # Always include self

        queue: deque[str] = deque()
        # Add direct parents to the queue and to ancestors
        direct_parents = child_to_parents_map.get(term_id, [])
        for parent_id in direct_parents:
            if parent_id in all_term_ids:  # Ensure parent is a known term
                if parent_id not in current_term_ancestors:
                    queue.append(parent_id)
                    current_term_ancestors.add(parent_id)

        # BFS to find all further ancestors
        visited_bfs_for_term = set(
            current_term_ancestors
        )  # Keep track of visited nodes for this term's BFS

        while queue:
            current_ancestor_candidate = queue.popleft()
            # Get parents of this candidate (i.e., grandparents of the original term_id, or higher)
            parents_of_candidate = child_to_parents_map.get(
                current_ancestor_candidate, []
            )
            for p_of_c_id in parents_of_candidate:
                if p_of_c_id in all_term_ids and p_of_c_id not in visited_bfs_for_term:
                    current_term_ancestors.add(p_of_c_id)
                    visited_bfs_for_term.add(p_of_c_id)
                    queue.append(p_of_c_id)

        ancestors_map[term_id] = current_term_ancestors

    # Verification Step
    root_check_count = 0
    if TRUE_ONTOLOGY_ROOT in all_term_ids:
        root_check_count = sum(
            1
            for ancestors_set in ancestors_map.values()
            if TRUE_ONTOLOGY_ROOT in ancestors_set
        )
        logger.info(
            f"Number of terms tracing back to true root {TRUE_ONTOLOGY_ROOT}: {root_check_count} / {len(ancestors_map)}"
        )
        if (
            ancestors_map and root_check_count < len(ancestors_map) * 0.98
        ):  # Expect most to reach root
            logger.warning(
                f"Significantly fewer terms than expected trace back to the true ontology root {TRUE_ONTOLOGY_ROOT}. "
                "This might indicate issues with graph connectivity or parsing."
            )
    else:
        logger.warning(
            f"True ontology root {TRUE_ONTOLOGY_ROOT} not found in parsed terms. Ancestry check against it is incomplete."
        )

    avg_ancestor_count = (
        sum(len(s) for s in ancestors_map.values()) / len(ancestors_map)
        if ancestors_map
        else 0
    )
    logger.info(
        f"Computed ancestor sets for {len(ancestors_map)} HPO terms (avg {avg_ancestor_count:.2f} ancestors per term)."
    )
    return ancestors_map


def compute_term_depths(
    parent_to_children_map: dict[str, list[str]], all_term_ids: set[str]
) -> dict[str, int]:
    """
    Compute the depth of each term from the true ontology root (HP:0000001) using BFS.
    Args:
        parent_to_children_map: Dictionary mapping parent term IDs to lists of direct child IDs.
        all_term_ids: A set containing all known HPO term IDs.
    Returns:
        Dictionary mapping term IDs to their depths (shortest path from true root).
        Returns empty dict if true root is not found or no terms are reachable.
    """
    logger.info(f"Calculating term depths from true HPO root: {TRUE_ONTOLOGY_ROOT}")

    depths: dict[str, int] = dict.fromkeys(all_term_ids, -1)  # Initialize depths

    if TRUE_ONTOLOGY_ROOT not in all_term_ids:
        logger.error(
            f"True HPO root ({TRUE_ONTOLOGY_ROOT}) not found in the set of all parsed HPO terms. "
            "Cannot calculate depths accurately. Ensure HPO JSON is complete and parsing is correct."
        )
        return {}

    depths[TRUE_ONTOLOGY_ROOT] = 0
    queue = deque([(TRUE_ONTOLOGY_ROOT, 0)])
    visited_bfs = {TRUE_ONTOLOGY_ROOT}

    max_depth_found = 0
    processed_count = 0

    while queue:
        current_term_id, current_depth = queue.popleft()
        depths[current_term_id] = current_depth  # Set/update depth
        max_depth_found = max(max_depth_found, current_depth)
        processed_count += 1

        for child_id in parent_to_children_map.get(current_term_id, []):
            if child_id in all_term_ids and child_id not in visited_bfs:
                visited_bfs.add(child_id)
                queue.append((child_id, current_depth + 1))
            # elif child_id not in all_term_ids:
            # logger.debug(f"Child term {child_id} (of parent {current_term_id}) found in edges but not in all_term_ids set.")

    reachable_count = sum(1 for d_val in depths.values() if d_val >= 0)
    unreachable_count = len(all_term_ids) - reachable_count

    logger.info(
        f"Calculated depths for {reachable_count} HPO terms (out of {len(all_term_ids)} total) starting from root {TRUE_ONTOLOGY_ROOT}."
    )
    logger.info(f"Maximum depth found in the HPO graph: {max_depth_found}.")

    if unreachable_count > 0:
        logger.warning(
            f"{unreachable_count} HPO terms were unreachable from the root {TRUE_ONTOLOGY_ROOT}. "
            "These terms will have a depth of -1."
        )
        unreachable_sample = [tid for tid, d_val in depths.items() if d_val < 0][:5]
        if unreachable_sample:
            logger.debug(f"Sample unreachable terms: {unreachable_sample}")

    return depths


def _extract_term_data_for_db(all_nodes_data: dict[str, dict]) -> list[dict[str, Any]]:
    """
    Extract term data from raw HPO nodes for database storage.

    Converts raw node objects into structured term dictionaries suitable
    for bulk insert into the HPO database. Uses safe dictionary access
    patterns to handle schema variations gracefully (Issue #23).

    Args:
        all_nodes_data: Dictionary mapping term IDs to raw node data

    Returns:
        List of term dictionaries with keys: id, label, definition, synonyms, comments
        Note: synonyms and comments are JSON-serialized strings for storage

    Resilience (Issue #23):
        - Missing optional fields (definition, synonyms, comments) are handled
          gracefully with empty defaults and debug logging
        - Malformed metadata is detected and logged without crashing
        - Statistics summary logged showing data quality metrics

    See Also:
        safe_get_nested() - Helper for nested dict access
        safe_get_list() - Helper for list field access
        log_missing_field() - Structured logging for missing fields
        log_parsing_summary() - Statistics summary logging
    """
    terms_data = []

    # Track missing field statistics (Issue #23)
    stats = {
        "definitions": 0,
        "synonyms": 0,
        "comments": 0,
        "empty_labels": 0,
    }

    for term_id, node_data in tqdm(
        all_nodes_data.items(), desc="Preparing HPO terms for database"
    ):
        # Skip non-HP terms (should already be filtered, but double-check)
        if not term_id.startswith("HP:"):
            continue

        # SAFE: Extract label with fallback (Issue #23)
        label = node_data.get("lbl", "")
        if not label:
            logger.warning(f"Term {term_id} has empty label - using ID as fallback")
            label = term_id
            stats["empty_labels"] += 1

        # SAFE: Extract definition using safe helper (Issue #23)
        definition = safe_get_nested(node_data, "meta", "definition", "val", default="")
        if not definition:
            stats["definitions"] += 1
            log_missing_field(term_id, "meta.definition.val", level="debug")

        # SAFE: Extract synonyms using safe helpers (Issue #23)
        synonyms = []
        synonym_list = safe_get_list(node_data, "meta", "synonyms", default=[])

        if not synonym_list:
            stats["synonyms"] += 1
            log_missing_field(term_id, "meta.synonyms", level="debug")
        else:
            # Extract synonym values safely
            for syn_obj in synonym_list:
                if isinstance(syn_obj, dict):
                    syn_val = syn_obj.get("val", "")
                    if syn_val:
                        synonyms.append(syn_val)

        # SAFE: Extract comments using safe helpers (Issue #23)
        comments = []
        comment_list = safe_get_list(node_data, "meta", "comments", default=[])

        if not comment_list:
            stats["comments"] += 1
            log_missing_field(term_id, "meta.comments", level="debug")
        else:
            # Filter out empty/None comments
            comments = [c for c in comment_list if c and isinstance(c, str)]

        # Prepare term data for database (serialize JSON fields)
        terms_data.append(
            {
                "id": term_id,
                "label": label,
                "definition": definition,
                "synonyms": json.dumps(synonyms, ensure_ascii=False),
                "comments": json.dumps(comments, ensure_ascii=False),
            }
        )

    # Log summary statistics (Issue #23)
    log_parsing_summary(stats, len(all_nodes_data))

    return terms_data


def _extract_term_aliases(
    hpo_data: dict, active_term_ids: set[str]
) -> list[tuple[str, str, str]]:
    """Extract transitive ``(alias_id, canonical_id, relation)`` pairs for active terms.

    Resolves ``oboInOwl#hasAlternativeId`` (``alt_id``) on active nodes and
    ``IAO_0100001`` (``replaced_by``) on deprecated nodes with cycle detection.
    """
    graphs_data = hpo_data.get("graphs")
    if not isinstance(graphs_data, list) or not graphs_data:
        return []
    raw_nodes = graphs_data[0].get("nodes") or []

    raw_alias: dict[str, tuple[str, str]] = {}
    for node_obj in raw_nodes:
        if not isinstance(node_obj, dict):
            continue
        original_id = node_obj.get("id")
        if not original_id:
            continue
        tid = normalize_id(original_id)
        if not tid or not tid.startswith("HP:"):
            continue
        obsolete = is_obsolete_term(node_obj)
        basic_props = safe_get_list(node_obj, "meta", "basicPropertyValues", default=[])
        for prop in basic_props:
            if not isinstance(prop, dict):
                continue
            pred = prop.get("pred", "")
            val = prop.get("val", "")
            if not pred or not val:
                continue
            other = normalize_id(val)
            if not other or not other.startswith("HP:"):
                continue
            if not obsolete and "hasAlternativeId" in pred:
                raw_alias[other] = (tid, "alt_id")
            elif obsolete and "IAO_0100001" in pred:
                raw_alias.setdefault(tid, (other, "replaced_by"))

    resolved: list[tuple[str, str, str]] = []
    for alias, (target, relation) in sorted(raw_alias.items()):
        if alias in active_term_ids:
            continue
        seen: set[str] = {alias}
        term: str | None = target
        while term is not None and term not in active_term_ids and term not in seen:
            seen.add(term)
            nxt = raw_alias.get(term)
            term = nxt[0] if nxt is not None else None
        if term is not None and term in active_term_ids:
            resolved.append((alias, term, relation))
    return resolved


def read_hpo_json_version(hpo_data: dict[str, Any]) -> str | None:
    """Return the release tag recorded inside an hp.json, or None if absent.

    Releases carry it as the graph's version IRI, e.g.
    ``http://purl.obolibrary.org/obo/hp/releases/2025-11-24/hp.json``.
    """
    graphs = safe_get_list(hpo_data, "graphs")
    if not graphs or not isinstance(graphs[0], dict):
        return None
    candidates = [safe_get_nested(graphs[0], "meta", "version", default="")]
    candidates += [
        prop.get("val", "")
        for prop in safe_get_list(graphs[0], "meta", "basicPropertyValues")
        if isinstance(prop, dict) and str(prop.get("pred", "")).endswith("versionInfo")
    ]
    for candidate in candidates:
        match = re.search(r"\d{4}-\d{2}-\d{2}", str(candidate))
        if match:
            return f"v{match.group()}"
    return None


def _obtain_hpo_json(
    hpo_file_path: Path,
    requested_version: str | None,
    force_download: bool,
    expected_sha256: str | None,
) -> tuple[dict[str, Any], str]:
    """Return the HPO JSON content and the release it really is.

    An installed file is used without network access unless another release is
    requested explicitly. It is replaced only by a complete download.

    Raises:
        RuntimeError: If the wanted release cannot be determined or downloaded.
        ValueError: If a file does not match ``expected_sha256``.
    """
    installed_version: str | None = None
    if not force_download and hpo_file_path.exists():
        hpo_data = load_hpo_json(hpo_file_path)
        if not hpo_data:
            raise RuntimeError(
                f"{hpo_file_path} is not a readable HPO JSON file. "
                "Use --force to download it again."
            )
        installed_version = read_hpo_json_version(hpo_data)
        wants_latest = (requested_version or "").lower() == "latest"
        if installed_version is None and (requested_version is None or wants_latest):
            raise RuntimeError(
                f"{hpo_file_path} does not say which HPO release it is. Pass "
                "--hpo-version to name it, or --force to download a release."
            )
        if installed_version is None:
            assert requested_version is not None
            logger.warning(
                "%s does not say which HPO release it is; recording it as %s.",
                hpo_file_path,
                requested_version,
            )
            wanted = version = requested_version
        else:
            version = installed_version
            wanted = (
                version
                if requested_version is None
                else resolve_hpo_version(requested_version)
            )
        if wanted.removeprefix("v") == version.removeprefix("v"):
            if requested_version is None and HPO_VERSION.lower() not in (
                "latest",
                version,
            ):
                logger.warning(
                    "Using the installed HPO release %s, but the configuration "
                    "names %s. Use --force to download that one.",
                    version,
                    HPO_VERSION,
                )
            if expected_sha256 is not None:
                verify_hpo_json_sha256(hpo_file_path, expected_sha256)
            logger.info("Using existing HPO JSON: %s (%s)", hpo_file_path, version)
            return hpo_data, version
        logger.info("Replacing HPO %s with %s", version, wanted)
    else:
        wanted = resolve_hpo_version(requested_version or HPO_VERSION)

    if not download_hpo_json(
        hpo_file_path, version=wanted, expected_sha256=expected_sha256
    ):
        hint = (
            f" The installed release {installed_version} was kept; leave out "
            "--hpo-version to use it."
            if installed_version
            else ""
        )
        raise RuntimeError(f"Failed to download HPO {wanted}.{hint}")
    downloaded = load_hpo_json(hpo_file_path)
    if not downloaded:
        raise RuntimeError(f"Failed to load HPO JSON from {hpo_file_path}")
    return downloaded, wanted


def prepare_hpo_data(
    force_update: bool = False,
    hpo_file_path: Path | None = None,
    db_path: Path | None = None,
    include_obsolete: bool = False,
    hpo_version: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[bool, str | None, str | None]:
    """
    Core HPO data preparation: download, parse, save ALL terms to SQLite, compute graph data.

    Args:
        force_update: Force re-download of HPO JSON file
        hpo_file_path: Path to HPO JSON file
        db_path: Path to SQLite database file
        include_obsolete: If True, include obsolete terms (for analysis). Default False.
                         See Issue #133 for details on obsolete term filtering.
        hpo_version: HPO release to prepare (e.g., "v2025-11-24"), or "latest" for the
                    newest one on GitHub. If None, an existing hp.json is used as it
                    is, and a missing one is downloaded in the configured version.
        expected_sha256: Optional SHA-256 digest for the source hp.json. When set,
                         preparation rejects a file that differs from the release input.

    Returns:
        Tuple of (success: bool, error_message: Optional[str], resolved_version: str | None)
    """
    # Validate required paths
    if hpo_file_path is None:
        return False, "hpo_file_path is required but was not provided", None
    if db_path is None:
        return False, "db_path is required but was not provided", None

    # 1. Load the HPO JSON and find out which release it is
    try:
        hpo_data, resolved_version = _obtain_hpo_json(
            hpo_file_path,
            requested_version=hpo_version,
            force_download=force_update,
            expected_sha256=expected_sha256,
        )
        hpo_source_sha256 = compute_file_sha256(hpo_file_path)
        hpo_release_date = get_hpo_release_date(resolved_version)
    except (RuntimeError, ValueError) as error:
        return False, str(error), None
    logger.info(f"Using HPO version: {resolved_version}")

    # 2. Parse HPO JSON into structured graphs and node data
    # Filter obsolete terms by default (Issue #133)
    logger.info("Parsing HPO JSON into node data and graph structures...")
    (
        all_nodes_data,
        parent_to_children_map,
        child_to_parents_map,
        all_term_ids,
        obsolete_count,
    ) = _parse_hpo_json_to_graphs(hpo_data, include_obsolete=include_obsolete)

    if (
        not all_nodes_data
        or not parent_to_children_map
        or not child_to_parents_map
        or not all_term_ids
    ):
        return (
            False,
            "Failed to parse HPO data into necessary graph structures or node data.",
            None,
        )
    logger.info(
        f"Successfully parsed data for {len(all_term_ids)} active HPO terms"
        + (f" (filtered {obsolete_count} obsolete)" if obsolete_count > 0 else "")
        + "."
    )

    # 3. Initialize SQLite database in a sibling staging file for atomic replacement
    logger.info(f"Initializing HPO database at {db_path}...")
    tmp_db_path = Path(f"{db_path}.tmp.{os.getpid()}")

    def _cleanup_sqlite_files(base: Path) -> None:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{base}{suffix}").unlink(missing_ok=True)

    _cleanup_sqlite_files(tmp_db_path)
    db: HPODatabase | None = None
    try:
        db = HPODatabase(tmp_db_path)
        db.initialize_schema()
    except Exception as e:
        if db is not None:
            db.close()
        _cleanup_sqlite_files(tmp_db_path)
        return False, f"Failed to initialize database: {e}", None

    # 4. Extract and insert HPO terms into database
    logger.info("Extracting HPO term data for database storage...")
    terms_data = _extract_term_data_for_db(all_nodes_data)

    if not terms_data:
        logger.warning("No terms extracted for database storage")
        db.close()
        _cleanup_sqlite_files(tmp_db_path)
        return False, "No HPO terms could be extracted for storage", None

    logger.info(f"Inserting {len(terms_data)} HPO terms into database...")
    try:
        num_inserted = db.bulk_insert_terms(terms_data)
        logger.info(f"Successfully inserted {num_inserted} HPO terms")
        term_aliases = _extract_term_aliases(hpo_data, all_term_ids)
        if term_aliases:
            num_aliases = db.bulk_insert_aliases(term_aliases)
            logger.info(f"Successfully inserted {num_aliases} HPO term aliases")
    except Exception as e:
        db.close()
        _cleanup_sqlite_files(tmp_db_path)
        return False, f"Failed to insert HPO terms: {e}", None

    # 5. Compute Ancestors for ALL terms
    logger.info("Computing ancestor sets for all HPO terms...")
    ancestors_map = compute_ancestors_iterative(child_to_parents_map, all_term_ids)
    if not ancestors_map:
        logger.warning(
            "Ancestor computation resulted in an empty map. Semantic similarity might be affected."
        )

    # 6. Compute Depths for ALL terms from the true ontology root
    logger.info("Computing term depths for all HPO terms...")
    term_depths_map = compute_term_depths(parent_to_children_map, all_term_ids)
    if not term_depths_map:
        logger.warning(
            "Term depth computation resulted in an empty map. Semantic similarity might be affected."
        )

    # 7. Prepare and insert graph metadata
    logger.info("Preparing graph metadata for database storage...")
    graph_metadata = []
    for term_id in tqdm(all_term_ids, desc="Preparing graph metadata"):
        # Get ancestors and depth for this term
        ancestors = ancestors_map.get(term_id, set())
        depth = term_depths_map.get(term_id, 0)

        graph_metadata.append(
            {
                "term_id": term_id,
                "depth": depth,
                "ancestors": json.dumps(list(ancestors), ensure_ascii=False),
            }
        )

    logger.info(f"Inserting {len(graph_metadata)} graph metadata records...")
    try:
        num_graph_inserted = db.bulk_insert_graph_metadata(graph_metadata)
        logger.info(
            f"Successfully inserted {num_graph_inserted} graph metadata records"
        )
    except Exception as e:
        db.close()
        _cleanup_sqlite_files(tmp_db_path)
        return False, f"Failed to insert graph metadata: {e}", None

    # 8. Optimize database
    logger.info("Optimizing database with ANALYZE...")
    try:
        db.optimize()
    except Exception as e:
        logger.warning(f"Database optimization failed: {e}")

    # 9. Store metadata (HPO version, download date, obsolete stats, etc.)
    logger.info("Storing HPO metadata in database...")
    try:
        # Use the resolved version (actual version tag, not "latest")
        hpo_source_url = get_hpo_json_url(resolved_version)
        db.set_metadata("hpo_version", resolved_version)
        db.set_metadata("hpo_download_date", datetime.now(UTC).isoformat())
        db.set_metadata("hpo_release_date", hpo_release_date)
        db.set_metadata("hpo_source_url", hpo_source_url)
        db.set_metadata("hpo_source_sha256", hpo_source_sha256)
        # Store obsolete term statistics (Issue #133)
        db.set_metadata("active_terms_count", str(len(terms_data)))
        db.set_metadata("obsolete_terms_filtered", str(obsolete_count))
        db.set_metadata("include_obsolete", str(include_obsolete).lower())
        logger.info("Stored HPO version metadata: %s", resolved_version)
    except Exception as e:
        db.close()
        _cleanup_sqlite_files(tmp_db_path)
        return False, f"Failed to store HPO metadata: {e}", None

    # Checkpoint WAL, close database connection, remove stale sidecars, and atomically swap in
    with db._connection_scope() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{tmp_db_path}{suffix}").unlink(missing_ok=True)
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    os.replace(tmp_db_path, db_path)

    logger.info("HPO data preparation completed successfully.")
    logger.info("  Active terms: %d", len(terms_data))
    logger.info("  Obsolete filtered: %d", obsolete_count)
    logger.info("  HPO Version: %s", resolved_version)
    logger.info("  Database: %s", db_path)
    return True, None, resolved_version


def orchestrate_hpo_preparation(
    debug: bool = False,  # Logging level handled by CLI caller
    force_update: bool = False,
    data_dir_override: str | None = None,
    include_obsolete: bool = False,
    hpo_version: str | None = None,
    expected_sha256: str | None = None,
) -> bool:
    """
    Orchestrates HPO data download, extraction of ALL terms to SQLite, and precomputation of graph properties.

    Args:
        debug: Enable debug logging (handled by CLI caller)
        force_update: Force re-download and regeneration of all data
        data_dir_override: Override default data directory
        include_obsolete: If True, include obsolete terms (for analysis). Default False.
                         See Issue #133 for details on obsolete term filtering.
        hpo_version: HPO release to prepare (e.g., "v2025-11-24"), or "latest" for the
                    newest one on GitHub. If None, an existing hp.json is used as it
                    is, and a missing one is downloaded in the configured version.
        expected_sha256: Optional SHA-256 digest for a pinned source hp.json.

    Returns:
        True if preparation succeeded, False otherwise
    """
    logger.info("Starting HPO ontology data preparation orchestration...")

    try:
        data_dir = resolve_data_path(
            data_dir_override, "data_dir", get_default_data_dir
        )
        logger.info(f"Using data directory: {data_dir}")

        hpo_file_path = data_dir / DEFAULT_HPO_FILENAME
        db_path = data_dir / DEFAULT_HPO_DB_FILENAME

        os.makedirs(data_dir, exist_ok=True)  # Ensure base data_dir exists

        success, error_message, resolved_version = prepare_hpo_data(
            force_update=force_update,
            hpo_file_path=hpo_file_path,
            db_path=db_path,
            include_obsolete=include_obsolete,
            hpo_version=hpo_version,
            expected_sha256=expected_sha256,
        )

        if not success:
            logger.error(f"HPO data preparation failed: {error_message}")
            return False

        logger.info("HPO data preparation orchestration completed successfully!")
        logger.info(f"  HPO JSON file: {hpo_file_path}")
        logger.info(f"  HPO database: {db_path}")
        logger.info(f"  HPO version: {resolved_version}")
        return True

    except Exception as e:
        logger.error(
            f"Critical error during HPO data preparation orchestration: {e}",
            exc_info=True,
        )
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download, parse, and precompute HPO data."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force update/re-download of HPO data and re-computation.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    parser.add_argument(
        "--data-dir",
        type=str,
        help="Override the default data directory for HPO files.",
    )
    parser.add_argument(
        "--include-obsolete",
        action="store_true",
        help="Include obsolete HPO terms (for analysis). Default: filter out obsolete terms.",
    )
    parser.add_argument(
        "--hpo-version",
        type=str,
        default=None,
        help="HPO version to prepare (e.g., 'v2025-11-24'). Default: use an existing hp.json, else download the configured version.",
    )
    args = parser.parse_args()

    # Setup logging (basic for direct script run, CLI in phentrieve.cli will handle richer setup)
    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - [%(module)s.%(funcName)s:%(lineno)d] - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,  # Override any existing root logger configuration
    )

    # Set higher level for noisy libraries if necessary
    # logging.getLogger("requests").setLevel(logging.WARNING)
    # logging.getLogger("urllib3").setLevel(logging.WARNING)

    if not orchestrate_hpo_preparation(
        debug=args.debug,
        force_update=args.force,
        data_dir_override=args.data_dir,
        include_obsolete=args.include_obsolete,
        hpo_version=args.hpo_version,
    ):
        sys.exit(1)
    sys.exit(0)
