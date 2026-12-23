#!/bin/bash
# =============================================================================
# Docker Entrypoint Script for Phentrieve API
# =============================================================================
# This script handles runtime permission management and data synchronization
# for non-root containers following Docker best practices:
# - https://www.docker.com/blog/understanding-the-docker-user-instruction/
# - https://denibertovic.com/posts/handling-permissions-with-docker-volumes/
#
# The script starts as root, syncs embedded data if needed, fixes volume
# permissions, then drops to non-root user (phentrieve:10001) using gosu.
#
# Data Sync Feature (Issue #142):
# When deployed with volume mounts, the embedded data bundle may be newer than
# mounted data. This script detects version mismatches via manifest.json and
# automatically syncs embedded data to the mounted volume. The data it replaces is
# moved to $DATA_DIR/sync_backups/, never deleted: it may hold indexes the operator
# built for other models. Remove old backups by hand once they are not needed.
# =============================================================================

set -e

# Configuration
PHENTRIEVE_UID="${PHENTRIEVE_UID:-10001}"
PHENTRIEVE_GID="${PHENTRIEVE_GID:-10001}"
DATA_DIR="${PHENTRIEVE_DATA_ROOT_DIR:-/phentrieve_data_mount}"
CACHE_DIR="${HF_HOME:-/app/.cache/huggingface}"
EMBEDDED_DATA_DIR="${PHENTRIEVE_EMBEDDED_DATA_DIR:-/app/embedded_data}"

# Data sync state on the volume. The manifest comes last: new data must be complete
# before the manifest that describes it appears.
SYNC_ITEMS=(hpo_data.db hpo_data.db-wal hpo_data.db-shm hpo_data.db-journal hp.json indexes manifest.json)
SYNC_STAGING_DIR="$DATA_DIR/.sync_staging"
SYNC_BACKUP_ROOT="$DATA_DIR/sync_backups"
# Exists while files are being swapped; left behind by an interruption. First line: name of
# the backup directory. Other lines: items the volume did not have before.
SYNC_JOURNAL="$DATA_DIR/.sync_in_progress"
# Identity of the embedded bundle that was last applied to this volume
SYNC_MARKER="$DATA_DIR/.embedded_bundle_id"

# Data sync behavior configuration
# Set PHENTRIEVE_DATA_SYNC=false to disable automatic data sync
DATA_SYNC_ENABLED="${PHENTRIEVE_DATA_SYNC:-true}"
# Set PHENTRIEVE_DATA_FORCE_SYNC=true to always sync (useful for debugging)
DATA_FORCE_SYNC="${PHENTRIEVE_DATA_FORCE_SYNC:-false}"

# Color codes for logging
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[entrypoint]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[entrypoint]${NC} $1"
}

log_error() {
    echo -e "${RED}[entrypoint]${NC} $1"
}

log_debug() {
    echo -e "${BLUE}[entrypoint]${NC} $1"
}

# Print an identity for the data a manifest describes: HPO version, model and checksums.
# hpo_version alone is not enough: a bundle can be re-released for the same HPO version
# (the -rN tag suffix) or hold another model. Build metadata (created_at, ...) is left out.
# Uses Python's json module for reliable parsing (no jq dependency)
get_bundle_id() {
    local manifest_path="$1"
    if [ -f "$manifest_path" ]; then
        python3 - "$manifest_path" <<'PY' 2>/dev/null || echo "unknown"
import hashlib
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
identity = {key: data.get(key) for key in ("hpo_version", "model", "checksums")}
canonical = json.dumps(identity, sort_keys=True).encode("utf-8")
print(hashlib.sha256(canonical).hexdigest())
PY
    else
        echo "missing"
    fi
}

# True if the operator put this index on the volume and it fits the HPO version of the image.
# Either `phentrieve index build` made it here (it names itself in the manifest), or it is a
# bundle for another model, which the API may be configured to use. A manifest equal to the
# last applied bundle came from an image, whatever it says.
is_current_operator_data() {
    [ "$2" != "$(cat "$SYNC_MARKER" 2>/dev/null)" ] || return 1
    python3 - "$1" "$EMBEDDED_DATA_DIR/manifest.json" <<'PY' 2>/dev/null
import json
import sys

mounted, embedded = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
local = mounted.get("created_by") == "phentrieve index build"
model, embedded_model = ((m.get("model") or {}).get("name") for m in (mounted, embedded))
other_model = bool(model) and model != embedded_model
same_hpo = mounted["hpo_version"] == embedded["hpo_version"]
sys.exit(0 if same_hpo and (local or other_model) else 1)
PY
}

# Function to get full manifest info for logging
get_manifest_info() {
    local manifest_path="$1"
    if [ -f "$manifest_path" ]; then
        python3 - "$manifest_path" <<'PY' 2>/dev/null || echo "Unable to read manifest"
import json
import sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)
    hpo_ver = data.get("hpo_version", "unknown")
    phentrieve_ver = data.get("phentrieve_version", "unknown")
    created = data.get("created_at", "unknown")
    model = (data.get("model") or {}).get("name", "none")
    print(f"HPO: {hpo_ver}, Model: {model}, Phentrieve: {phentrieve_ver}, Created: {created}")
except Exception:
    print("Unable to parse manifest")
PY
    else
        echo "Manifest not found"
    fi
}

# Also true for a symlink whose target is missing: a relative one dangles in the backup
path_exists() {
    [ -e "$1" ] || [ -L "$1" ]
}

# Rename atomically or fail. `mv` would copy between filesystems and between bind mounts,
# and an interrupted copy looks like valid data.
rename_path() {
    python3 -c '
import os, sys
try:
    os.rename(*sys.argv[1:])
except OSError as error:
    sys.exit(f"[entrypoint] {error}")
' "$1" "$2"
}

# Put the volume back into the state before a failed or interrupted swap.
# While the journal exists the API has not started, so a live item that has a backup, or
# that the volume did not have before, can only be a copy of the embedded data; it is moved
# aside to the staging directory, which holds nothing but such copies.
restore_interrupted_sync() {
    [ -f "$SYNC_JOURNAL" ] || return 0
    local backup_name backup_dir item
    backup_name="$(head -n 1 "$SYNC_JOURNAL")" || return 1
    backup_dir="$SYNC_BACKUP_ROOT/$backup_name"

    if [ -n "$backup_name" ]; then
        log_warn "Data sync was interrupted - restoring previous data from $backup_dir"
        rm -rf "$SYNC_STAGING_DIR" || return 1
        mkdir -p "$SYNC_STAGING_DIR" || return 1
        for item in "${SYNC_ITEMS[@]}"; do
            if path_exists "$DATA_DIR/$item" && {
                path_exists "$backup_dir/$item" || grep -qxF "$item" "$SYNC_JOURNAL"
            }; then
                rename_path "$DATA_DIR/$item" "$SYNC_STAGING_DIR/$item" || return 1
            fi
            if path_exists "$backup_dir/$item"; then
                rename_path "$backup_dir/$item" "$DATA_DIR/$item" || return 1
            fi
        done
        rmdir "$backup_dir" 2>/dev/null || true
    fi
    rm -rf "$SYNC_STAGING_DIR" || return 1
    rm -f "$SYNC_JOURNAL" || return 1
}

# True if a forced sync replaced nothing but an earlier copy of the same bundle. Without
# this, PHENTRIEVE_DATA_FORCE_SYNC=true would add a full backup on every restart.
# Anything unexpected (unreadable index, extra collection) means the backup is kept.
backup_is_redundant() {
    local backup_dir="$1" embedded_id
    [ "$DATA_FORCE_SYNC" = "true" ] || return 1
    embedded_id="$(get_bundle_id "$EMBEDDED_DATA_DIR/manifest.json")"
    [ "$embedded_id" != "unknown" ] || return 1
    [ "$(get_bundle_id "$backup_dir/manifest.json")" = "$embedded_id" ] || return 1
    # A bundle without indexes leaves the live ones in place, so none were moved here
    path_exists "$backup_dir/indexes" || return 0
    python3 - "$backup_dir/indexes/chroma.sqlite3" "$EMBEDDED_DATA_DIR/indexes/chroma.sqlite3" <<'PY' 2>/dev/null
import sqlite3
import sys


def collections(path):
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    return {row[0] for row in connection.execute("SELECT name FROM collections")}


sys.exit(0 if collections(sys.argv[1]) <= collections(sys.argv[2]) else 1)
PY
}

# True if existing data can be renamed into the backup directory. It cannot if that is
# a mount of its own. Checked first, so that the embedded data is not copied in vain.
can_back_up() {
    local item probe="$DATA_DIR/.sync_probe"
    for item in "${SYNC_ITEMS[@]}"; do
        path_exists "$DATA_DIR/$item" || continue
        mkdir -p "$SYNC_BACKUP_ROOT" && : > "$probe" || return 1
        if rename_path "$probe" "$SYNC_BACKUP_ROOT/.sync_probe"; then
            rm -f "$SYNC_BACKUP_ROOT/.sync_probe"
            return 0
        fi
        rm -f "$probe"
        return 1
    done
}

# Replace the live data with the staged copy, moving the live data to a backup directory.
# Only renames, so it is quick and needs no extra space.
swap_in_staged_data() {
    local backup_name backup_dir item
    backup_name="$(date -u +%Y%m%dT%H%M%SZ)-$$"
    backup_dir="$SYNC_BACKUP_ROOT/$backup_name"
    mkdir -p "$backup_dir" || return 1
    {
        echo "$backup_name"
        for item in "${SYNC_ITEMS[@]}"; do
            path_exists "$DATA_DIR/$item" || echo "$item"
        done
    } > "$SYNC_JOURNAL" || return 1

    for item in "${SYNC_ITEMS[@]}"; do
        # A bundle without this item (e.g. a minimal one without indexes) must not
        # take the operator's copy away. SQLite sidecars belong to the old database.
        case "$item" in
            hpo_data.db-*) [ -e "$SYNC_STAGING_DIR/hpo_data.db" ] || continue ;;
            *) [ -e "$SYNC_STAGING_DIR/$item" ] || continue ;;
        esac
        if path_exists "$DATA_DIR/$item"; then
            rename_path "$DATA_DIR/$item" "$backup_dir/$item" || return 1
        fi
    done
    for item in "${SYNC_ITEMS[@]}"; do
        if [ -e "$SYNC_STAGING_DIR/$item" ]; then
            rename_path "$SYNC_STAGING_DIR/$item" "$DATA_DIR/$item" || return 1
        fi
    done
    rm -f "$SYNC_JOURNAL" || return 1

    if backup_is_redundant "$backup_dir"; then
        rm -rf "$backup_dir" || return 1
    elif ! rmdir "$backup_dir" 2>/dev/null; then
        log_warn "Previous data moved to $backup_dir"
        log_warn "It may contain indexes built for other models. Delete it when no longer needed:"
        log_warn "  $(find "$SYNC_BACKUP_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l) backup(s) use $(du -sh "$SYNC_BACKUP_ROOT" 2>/dev/null | cut -f1)"
    fi
}

# Function to sync embedded data to mounted volume.
# Explicit `|| return 1` checks are required because callers invoke this inside
# `if ! sync_embedded_data; then`, which disables bash `set -e` inside the function.
sync_embedded_data() {
    log_info "Syncing embedded data to mounted volume..."

    # Ensure embedded data exists
    if [ ! -d "$EMBEDDED_DATA_DIR" ] || [ ! -f "$EMBEDDED_DATA_DIR/manifest.json" ]; then
        log_warn "No embedded data found at $EMBEDDED_DATA_DIR - skipping sync"
        return 1
    fi

    # Create target directory if needed
    mkdir -p "$DATA_DIR" || return 1

    if ! can_back_up; then
        log_error "Cannot move data to $SYNC_BACKUP_ROOT: it must be a writable directory"
        log_error "on the same mount as $DATA_DIR"
        return 1
    fi

    # Copy everything first: a full disk or a kill here leaves the live data untouched.
    log_info "Copying data files..."
    rm -rf "$SYNC_STAGING_DIR" || return 1
    mkdir -p "$SYNC_STAGING_DIR" || return 1
    local item
    for item in manifest.json hpo_data.db hp.json indexes; do
        if [ -e "$EMBEDDED_DATA_DIR/$item" ]; then
            log_info "  - Copying $item..."
            if ! cp -r --no-preserve=ownership "$EMBEDDED_DATA_DIR/$item" "$SYNC_STAGING_DIR/$item"; then
                rm -rf "$SYNC_STAGING_DIR"
                return 1
            fi
        fi
    done

    if ! swap_in_staged_data; then
        log_error "Could not replace the mounted data"
        restore_interrupted_sync || log_error "Could not restore the previous data"
        return 1
    fi
    rm -rf "$SYNC_STAGING_DIR" || return 1

    # Last step: an interruption before this only causes another comparison next boot.
    get_bundle_id "$EMBEDDED_DATA_DIR/manifest.json" > "$SYNC_MARKER" || return 1
    if [ "$(id -u)" = "0" ]; then
        chown -R "${PHENTRIEVE_UID}:${PHENTRIEVE_GID}" "$DATA_DIR/hpo_data.db" \
            "$DATA_DIR/manifest.json" "$SYNC_MARKER" "$SYNC_BACKUP_ROOT" 2>/dev/null || true
    fi

    log_info "Data sync completed successfully!"
    return 0
}

# Function to check if data sync is needed
check_data_sync() {
    # Skip if sync is disabled
    if [ "$DATA_SYNC_ENABLED" != "true" ]; then
        log_info "Data sync disabled (PHENTRIEVE_DATA_SYNC=false)"
        return 1
    fi

    # Force sync if requested
    if [ "$DATA_FORCE_SYNC" = "true" ]; then
        log_info "Force sync enabled (PHENTRIEVE_DATA_FORCE_SYNC=true)"
        return 0
    fi

    # Check for embedded data
    local embedded_manifest="$EMBEDDED_DATA_DIR/manifest.json"
    local mounted_manifest="$DATA_DIR/manifest.json"

    if [ ! -f "$embedded_manifest" ]; then
        log_debug "No embedded data manifest found - sync not needed"
        return 1
    fi

    local embedded_id mounted_id
    embedded_id=$(get_bundle_id "$embedded_manifest")
    mounted_id=$(get_bundle_id "$mounted_manifest")

    log_info "Checking data versions:"
    log_info "  Embedded: $(get_manifest_info "$embedded_manifest")"
    log_info "  Mounted:  $(get_manifest_info "$mounted_manifest")"

    if [ "$embedded_id" = "unknown" ]; then
        log_warn "Embedded data manifest is unreadable - not syncing"
        return 1
    fi

    # Sync needed if:
    # 1. Mounted data is missing (no manifest)
    # 2. Mounted data has no HPO database
    # 3. The embedded bundle differs from the mounted data and was not applied before

    if [ "$mounted_id" = "missing" ]; then
        log_info "Mounted data not found - sync needed"
        return 0
    fi

    if [ ! -f "$DATA_DIR/hpo_data.db" ]; then
        log_info "HPO database missing in mounted volume - sync needed"
        return 0
    fi

    if [ "$embedded_id" = "$mounted_id" ]; then
        log_info "Data versions match - no sync needed"
        # Volumes synced by an older image have no marker yet
        { echo "$embedded_id" > "$SYNC_MARKER"; } 2>/dev/null || true
        return 1
    fi

    # Already applied once: the operator changed the data afterwards (own index, another
    # bundle, a restored backup), so leave it alone until the image brings a new bundle.
    if [ -f "$SYNC_MARKER" ] && [ "$(cat "$SYNC_MARKER")" = "$embedded_id" ]; then
        log_info "Mounted data was changed after the last sync - keeping it"
        log_info "Set PHENTRIEVE_DATA_FORCE_SYNC=true to replace it with the embedded data"
        return 1
    fi

    if is_current_operator_data "$mounted_manifest" "$mounted_id"; then
        log_warn "Mounted index was built here or is for another model than the embedded one;"
        log_warn "it has the same HPO version - keeping it"
        log_warn "Set PHENTRIEVE_DATA_FORCE_SYNC=true to replace it with the embedded data"
        return 1
    fi

    log_info "Embedded data differs from mounted data - sync needed"
    return 0
}

# Function to fix permissions on a directory
fix_permissions() {
    local dir="$1"
    local desc="$2"

    if [ -d "$dir" ]; then
        # Check if directory is writable by the phentrieve user
        if ! gosu phentrieve test -w "$dir" 2>/dev/null; then
            log_info "Fixing permissions on $desc ($dir)..."
            chown -R "${PHENTRIEVE_UID}:${PHENTRIEVE_GID}" "$dir" 2>/dev/null || \
                log_warn "Could not chown $dir - may need host-side permission fix"
            chmod -R u+rwX "$dir" 2>/dev/null || true
        else
            log_info "$desc permissions OK"
        fi
    else
        log_info "Creating $desc directory..."
        mkdir -p "$dir"
        chown "${PHENTRIEVE_UID}:${PHENTRIEVE_GID}" "$dir"
        chmod 755 "$dir"
    fi
}

# Function to verify required data files exist
verify_data() {
    local hpo_db="$DATA_DIR/hpo_data.db"
    local indexes="$DATA_DIR/indexes"

    if [ ! -f "$hpo_db" ]; then
        log_error "HPO database not found: $hpo_db"
        log_error "Please ensure HPO data is available via:"
        log_error "  - Pre-built bundle (embedded in image)"
        log_error "  - Volume mount with prepared data"
        log_error "  - Running 'phentrieve data prepare' first"
        return 1
    fi

    if [ ! -d "$indexes" ]; then
        log_warn "Index directory not found: $indexes"
        log_warn "Vector search may not work without indexes"
    fi

    log_info "HPO database found: $hpo_db"
    return 0
}

# Stop if the command cannot work without data. The CLI may be about to create it:
# `docker compose run --rm phentrieve_api phentrieve data prepare`.
verify_data_for() {
    verify_data && return 0
    if [ "${1:-}" = "phentrieve" ]; then
        log_warn "Running 'phentrieve' without prepared data"
        return 0
    fi
    log_error "Data verification failed - exiting"
    exit 1
}

# Build the disease index when disease ranking is enabled and the index is missing.
# Non-fatal: without an index the API starts and the ranking endpoint returns 503.
# Pin the inputs with PHENTRIEVE_DISEASE_HPO_VERSION / PHENTRIEVE_DISEASE_MONDO_VERSION.
prepare_disease_index() {
    local run_as=("$@")
    local enabled_raw
    enabled_raw="$(printf '%s' "${PHENTRIEVE_DISEASE_RANKING_ENABLED:-false}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    # Same truthy values as _env_bool in api/config.py (1/true/yes/on, any case)
    case "$enabled_raw" in
        1|true|yes|on) ;;
        *) return 0 ;;
    esac
    if [ -n "${PHENTRIEVE_DISEASE_INDEX_DIR:-}" ]; then
        log_info "Disease ranking uses PHENTRIEVE_DISEASE_INDEX_DIR - skipping index build"
        return 0
    fi
    local disease_data_dir="${PHENTRIEVE_DATA_DIR:-$DATA_DIR}"
    # Delegate directly to the CLI: it validates format_version, builder_version,
    # checksums, and pinned versions, returning immediately when the index is current
    # and rebuilding automatically across format upgrades (e.g. v1 -> v2).
    log_info "Disease ranking enabled - checking disease index in $disease_data_dir/disease_index..."
    local args=(-m phentrieve data prepare-diseases --data-dir="$disease_data_dir")
    if [ -n "${PHENTRIEVE_DISEASE_HPO_VERSION:-}" ]; then
        args+=(--hpo-version="$PHENTRIEVE_DISEASE_HPO_VERSION")
    fi
    if [ -n "${PHENTRIEVE_DISEASE_MONDO_VERSION:-}" ]; then
        args+=(--mondo-version="$PHENTRIEVE_DISEASE_MONDO_VERSION")
    fi
    if ! "${run_as[@]}" python "${args[@]}"; then
        log_warn "Disease index build failed - disease ranking will return 503"
    fi
}

# Continue with the existing data after a failed sync, unless it could not be restored
sync_failed() {
    if [ -f "$SYNC_JOURNAL" ]; then
        log_error "Data sync failed and the previous data is still in $SYNC_BACKUP_ROOT - exiting"
        exit 1
    fi
    log_warn "Data sync failed - continuing with existing data"
}

# Main entrypoint logic
main() {
    log_info "Starting Phentrieve API entrypoint..."
    log_info "Running as: $(id)"

    # One sync at a time: `docker compose run` may start next to a booting API, and must
    # not take that container's running swap for an interrupted one.
    if command -v flock >/dev/null && { exec 9> "$DATA_DIR/.sync.lock"; } 2>/dev/null; then
        local lock_status=0
        flock -E 75 -w 600 9 || lock_status=$?
        if [ "$lock_status" -eq 75 ]; then
            log_error "Another container is still syncing $DATA_DIR"
            exit 1
        elif [ "$lock_status" -ne 0 ]; then
            log_warn "$DATA_DIR does not support file locks - continuing without one"
        fi
    fi

    # Must come first: half-swapped data must never be compared, verified or served
    if ! restore_interrupted_sync; then
        log_error "Could not restore the data of an interrupted sync - see $SYNC_BACKUP_ROOT"
        exit 1
    fi

    # If running as root, handle data sync, fix permissions, and switch to phentrieve user
    if [ "$(id -u)" = "0" ]; then
        log_info "Running as root - handling data sync and permissions..."

        # Check if data sync is needed and perform sync
        if check_data_sync; then
            if ! sync_embedded_data; then
                sync_failed
            fi
        fi

        # Fix permissions on data directory
        fix_permissions "$DATA_DIR" "data directory"

        # Fix permissions on index directory if it exists
        if [ -d "$DATA_DIR/indexes" ]; then
            fix_permissions "$DATA_DIR/indexes" "indexes directory"
        fi

        # Fix permissions on cache directory
        fix_permissions "$CACHE_DIR" "HuggingFace cache"

        # Fix permissions on MCP module if mounted (for dev mode)
        # MCP needs to be readable by phentrieve user at runtime
        if [ -d "/app/api/mcp" ]; then
            chmod -R a+rX /app/api/mcp 2>/dev/null || \
                log_warn "Could not fix MCP permissions - may affect MCP HTTP endpoint"
        fi

        exec 9>&- # release the sync lock
        verify_data_for "$@"

        prepare_disease_index gosu phentrieve

        log_info "Dropping to phentrieve user (UID ${PHENTRIEVE_UID})..."

        # Execute the command as the phentrieve user using gosu
        # Use exec to replace this process
        exec gosu phentrieve "$@"
    else
        log_info "Already running as non-root user"

        if check_data_sync; then
            if [ -w "$DATA_DIR" ]; then
                if ! sync_embedded_data; then
                    sync_failed
                fi
            else
                log_warn "Data sync needed, but $DATA_DIR is not writable by the current user"
            fi
        fi

        exec 9>&- # release the sync lock
        verify_data_for "$@"

        prepare_disease_index

        # Execute the command directly
        exec "$@"
    fi
}

# Run main with all arguments
main "$@"
