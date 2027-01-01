# syntax=docker/dockerfile:1.12
# Pin to specific Dockerfile syntax version for reproducibility
# Updated to 1.12 for latest BuildKit features (2025 best practice)

# ============================================================================
# ARGUMENTS - Define all build arguments upfront
# ============================================================================
# Python 3.12 offers ~5% performance improvement and is the latest stable LTS
# Keep at 3.11 for now due to dependency compatibility (spaCy, torch, etc.)
ARG PYTHON_VERSION=3.11.18
ARG DEBIAN_VERSION=trixie
# Base image digest for python:${PYTHON_VERSION}-slim-${DEBIAN_VERSION}. Pinned so a rebuild
# is reproducible; bump PYTHON_VERSION and this digest together (runtime apt-get upgrade
# still pulls Debian security fixes between bumps).
ARG PYTHON_DIGEST=sha256:82209229d3fda30d71e603ec95bb4bea0476635ba6df3df2e32284e036654f51
# SQLite 3.51.1 fixes CVE-2025-7458 and CVE-2025-6965 (critical integer overflow vulnerabilities)
ARG SQLITE_VERSION=3510100
ARG SQLITE_YEAR=2025
# Note: SQLite 3.51+ uses SHA3-256 checksums (not SHA256)
ARG SQLITE_SHA3_256=9b2b1e73f577def1d5b75c5541555a7f42e6e073ad19f7a9118478389c9bbd9b

# =============================================================================
# DATA PREPARATION MODE CONFIGURATION (Issue #117)
# =============================================================================
# Three modes for HPO data preparation:
#
# MODE 1: Download pre-built bundle (DEFAULT - fastest, ~1-2 min)
#   - Set BUNDLE_URL to the bundle download URL
#   - Default: BioLORD bundle (recommended model with MRR@10: 0.823)
#   docker build --build-arg BUNDLE_URL="https://..." --build-arg BUNDLE_SHA256="..." .
#
# MODE 2: Build indexes from scratch (~10-20 min)
#   - Set BUNDLE_URL="" and BUILD_INDEXES="true"
#   - Optionally set BUILD_MODEL for specific model
#   docker build --build-arg BUNDLE_URL="" --build-arg BUILD_INDEXES="true" .
#
# MODE 3: External volume mount (no embedded data)
#   - Set BUNDLE_URL="" and BUILD_INDEXES="false"
#   - Mount data volume at runtime: -v /path/to/data:/phentrieve_data_mount
#   docker build --build-arg BUNDLE_URL="" .
# =============================================================================

# Pre-built data bundle URL (Mode 1)
# Default: BioLORD multivector bundle - recommended model/index.
ARG BUNDLE_URL="https://github.com/phentrieve/phentrieve-data/releases/download/hpo-v2026-09-01-r1/phentrieve-data-v2026-09-01-biolord-multivec.tar.gz"
# SHA-256 of that archive, from the SHA256SUMS file of the same data release. A mismatch
# fails the build. When overriding BUNDLE_URL, pass the matching BUNDLE_SHA256 as well
# (an explicitly empty value skips the check).
ARG BUNDLE_SHA256="3cb5d60a4726337cbfe91a5803822047ab31b1caee0a24248a3057a00f5fabe8"

# Build indexes from scratch (Mode 2) - requires BUNDLE_URL=""
ARG BUILD_INDEXES="false"

# Model to use when building indexes (only used if BUILD_INDEXES="true")
ARG BUILD_MODEL="FremyCompany/BioLORD-2023-M"

# ============================================================================
# STAGE 1: SQLite Builder - Build custom SQLite with required extensions
# ============================================================================
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_VERSION}@${PYTHON_DIGEST} AS sqlite-builder

ARG SQLITE_VERSION
ARG SQLITE_YEAR
ARG SQLITE_SHA3_256

# Install only necessary build tools
# Note: openssl is required for SHA3-256 checksum verification (SQLite 3.51+ uses SHA3)
# hadolint ignore=DL3008
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        wget \
        ca-certificates \
        openssl \
    && rm -rf /var/lib/apt/lists/*

# Download, verify, and build SQLite with checksum validation
WORKDIR /build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Note: cd is used within RUN because SQLITE_VERSION is a build arg that can't be
# interpolated in WORKDIR, and we need atomic download-verify-build for security
# hadolint ignore=DL3003
RUN set -euxo pipefail && \
    # Download SQLite source (HTTPS for security) \
    wget -q https://www.sqlite.org/${SQLITE_YEAR}/sqlite-autoconf-${SQLITE_VERSION}.tar.gz && \
    # Verify SHA3-256 checksum (CRITICAL SECURITY - prevents MITM attacks) \
    # SQLite 3.51+ uses SHA3-256 instead of SHA256 \
    COMPUTED_HASH=$(openssl dgst -sha3-256 sqlite-autoconf-${SQLITE_VERSION}.tar.gz | awk '{print $2}') && \
    [ "$COMPUTED_HASH" = "${SQLITE_SHA3_256}" ] || { echo "SHA3-256 checksum mismatch!"; exit 1; } && \
    # Extract and build with optimizations \
    tar -xzf sqlite-autoconf-${SQLITE_VERSION}.tar.gz && \
    cd sqlite-autoconf-${SQLITE_VERSION} && \
    # Note: SQLite 3.51+ has JSON1 built-in (--enable-json1 removed)
    ./configure --prefix=/usr/local \
        --enable-fts5 \
        --enable-rtree && \
    make -j"$(nproc)" && \
    make install && \
    # Cleanup \
    cd /build && \
    rm -rf sqlite-autoconf-${SQLITE_VERSION}*
SHELL ["/bin/sh", "-c"]

# ============================================================================
# STAGE 2: Python Dependencies Builder - Install all Python packages
# ============================================================================
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_VERSION}@${PYTHON_DIGEST} AS python-builder

# Copy SQLite from builder using --link for independent layer rebasing (2025 best practice)
# --link creates layers that can be rebased onto new base images without rebuilding
COPY --link --from=sqlite-builder /usr/local/lib/libsqlite3.* /usr/local/lib/
COPY --link --from=sqlite-builder /usr/local/bin/sqlite3 /usr/local/bin/
COPY --link --from=sqlite-builder /usr/local/include/sqlite3*.h /usr/local/include/

# Set SQLite library path (base image has no custom LD_LIBRARY_PATH to preserve)
ENV LD_LIBRARY_PATH=/usr/local/lib

# Install build dependencies for Python packages
# hadolint ignore=DL3008
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libffi-dev \
        libssl-dev \
        git \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment for isolation
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Upgrade pip, setuptools, wheel to patched versions
# - setuptools >= 84.1.0 fixes GHSA-xmj3-9gf7-h52w (namespace_packages.txt path escape)
# - setuptools >= 83.0.0 fixes CVE-2026-59890 / PYSEC-2026-3447 (MANIFEST.in exclusion
#   bypass in sdist via Unicode normalization collision)
# - setuptools >= 78.1.1 fixes CVE-2025-47273 (path traversal/arbitrary file write)
# - setuptools >= 70.0.0 fixes CVE-2024-6345 (path traversal) and CVE-2022-40897 (RCE)
# - pip >= 26.2 fixes symbolic link extraction and archive security vulnerabilities
#
# The floor MUST name the patched release rather than an older one. `--upgrade` against
# a low floor resolves to whatever is newest when BuildKit first materialises this layer,
# and the registry build cache (`cache-from: type=registry,...:buildcache` in
# docker-publish.yml) then replays that same layer verbatim on every later build. The
# published API image rebuilt on 2026-09-02 still shipped setuptools 82.0.1 (released
# 2026-03-09) for exactly this reason, while a fresh layer resolves 84.0.0. Naming the
# patched floor makes the constraint binding, and editing this line busts the cached
# layer. Keep it identical to the build-system and dev-group floors in pyproject.toml
# (enforced by tests/unit/test_dependency_security_policy.py).
# hadolint ignore=DL3042,DL3013
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade "pip>=26.2" "setuptools>=84.1.0" wheel

WORKDIR /build

# Install the exact dependency set from uv.lock (hash-verified, same versions CI tests).
# Only the manifests are copied, so source edits never invalidate this layer.
COPY --from=ghcr.io/astral-sh/uv:0.11.28@sha256:0f36cb9361a3346885ca3677e3767016687b5a170c1a6b88465ec14aefec90aa /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
ENV UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
# --inexact keeps the venv's pip, which the data-bundle stage still uses.
# The deployment is CPU-only: skip the locked CUDA torch, triton and nvidia-* wheels
# (~4.6 GB) and install the CPU build of the same locked torch version instead.
# shortcut: CPU torch wheel pinned by exact version over HTTPS (not hash) to skip 4.6 GB CUDA wheels, upgrade to uv hash-pinned CPU index if compliance requires full wheel hashes.
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    EXTRAS="--extra api --extra mcp --extra llm --extra phenopackets"; \
    REQS="$(uv export --frozen --no-dev --no-hashes --no-emit-project $EXTRAS)"; \
    TORCH="$(printf '%s\n' "$REQS" | sed -nE 's/^torch==([^ ;]+).*/\1/p')"; \
    SKIP="$(printf '%s\n' "$REQS" | sed -nE 's/^(torch|triton|(nvidia|cuda)-[a-z0-9-]+)==.*/--no-install-package \1/p')"; \
    test -n "$TORCH"; \
    uv sync --frozen --inexact --no-dev --no-install-project $SKIP $EXTRAS; \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH}+cpu"

# ============================================================================
# STAGE 3: Data Bundle - Download pre-built data OR build indexes from scratch
# ============================================================================
# Mode 1 (BUNDLE_URL set, BUILD_INDEXES=false) and Mode 3 (neither set) run in
# a minimal base stage with zero dependency on python-builder or phentrieve/, so
# code and uv.lock edits never bust the multi-hundred-MB bundle download cache.
# Mode 2 (BUILD_INDEXES=true) only materializes data-bundle-true when selected.
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_VERSION}@${PYTHON_DIGEST} AS data-bundle-false

ARG BUNDLE_URL
ARG BUNDLE_SHA256

# hadolint ignore=DL3008
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /data

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN set -euxo pipefail && \
    if [ -n "$BUNDLE_URL" ]; then \
        echo "MODE 1: Download pre-built bundle ($BUNDLE_URL)" && \
        wget --progress=dot:giga -O bundle.tar.gz "$BUNDLE_URL" && \
        if [ -n "${BUNDLE_SHA256}" ]; then \
            echo "${BUNDLE_SHA256}  bundle.tar.gz" | sha256sum -c - || { \
                echo "Bundle checksum mismatch: BUNDLE_SHA256 must match BUNDLE_URL" >&2; exit 1; }; \
        fi && \
        tar -xzf bundle.tar.gz && \
        rm bundle.tar.gz && \
        ls -la /data/; \
    else \
        echo "MODE 3: External volume mount (no embedded data)" && \
        mkdir -p /data/placeholder && \
        touch /data/placeholder/.external_mount; \
    fi
SHELL ["/bin/sh", "-c"]

FROM python-builder AS data-bundle-true

ARG BUNDLE_URL
ARG BUNDLE_SHA256
ARG BUILD_MODEL

# hadolint ignore=DL3008
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN --mount=type=bind,target=/src,rw \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --no-cache \
        --no-build-isolation /src

ENV PHENTRIEVE_DATA_ROOT_DIR=/data
WORKDIR /data

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN set -euxo pipefail && \
    if [ -n "$BUNDLE_URL" ]; then \
        echo "MODE 1: Download pre-built bundle ($BUNDLE_URL)" && \
        wget --progress=dot:giga -O bundle.tar.gz "$BUNDLE_URL" && \
        if [ -n "${BUNDLE_SHA256}" ]; then \
            echo "${BUNDLE_SHA256}  bundle.tar.gz" | sha256sum -c - || { \
                echo "Bundle checksum mismatch: BUNDLE_SHA256 must match BUNDLE_URL" >&2; exit 1; }; \
        fi && \
        tar -xzf bundle.tar.gz && \
        rm bundle.tar.gz && \
        ls -la /data/; \
    else \
        # The entrypoint only syncs embedded data that has a manifest.json, so an
        # image without one could never start on an empty volume.
        echo "MODE 2: Build indexes from scratch (Model: $BUILD_MODEL)" && \
        phentrieve data prepare && \
        phentrieve index build --model-name "$BUILD_MODEL" && \
        ls -la /data/ && \
        for f in manifest.json hpo_data.db indexes/chroma.sqlite3; do \
            test -s "/data/$f" || { echo "MODE 2 did not produce /data/$f" >&2; exit 1; }; \
        done; \
    fi
SHELL ["/bin/sh", "-c"]

# hadolint ignore=DL3006
FROM data-bundle-${BUILD_INDEXES} AS data-bundle

# ============================================================================
# STAGE 4: Runtime - Minimal production image
# ============================================================================
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_VERSION}@${PYTHON_DIGEST} AS runtime

# Metadata labels (OCI standard)
LABEL org.opencontainers.image.title="Phentrieve API" \
      org.opencontainers.image.description="AI-powered HPO term mapping API" \
      org.opencontainers.image.vendor="Phentrieve" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/phentrieve/phentrieve" \
      org.opencontainers.image.documentation="https://github.com/phentrieve/phentrieve/blob/main/README.md" \
      org.opencontainers.image.authors="Bernt Popp <bernt.popp@gmail.com>"

# CI sets this to a new value on every run, so the package layer below is rebuilt instead
# of being replayed from the registry build cache. Without it, a CVE fixed in Debian after
# the layer was cached fails the image scan on every later build. Local builds keep the
# default and the cached layer.
ARG SECURITY_REFRESH=local

# Install runtime dependencies and apply security updates.
# gosu remains available for explicit root-run overrides; the default image
# runs as the non-root phentrieve user below.
# Separate statements under `set -e`: in an `a && b || true && c` chain, one `|| true`
# hides the failure of everything before it, including the OpenSSL version guard.
# hadolint ignore=DL3005,DL3008,DL3009
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    set -eux; \
    echo "Package refresh: ${SECURITY_REFRESH}"; \
    apt-get update; \
    # Apply security updates to base image packages (addresses gpgv/GnuPG, libgnutls, openssl CVEs)
    apt-get upgrade -y; \
    # Name the packages whose fixes we rely on, so a package held back by `upgrade` still
    # lands (openssl 3.5.10-1~deb13u1: CVE-2026-107494, CVE-2026-124709;
    # 3.5.7-1~deb13u3: CVE-2026-75804, CVE-2026-84782 and friends;
    # pcre2 10.46-1~deb13u3: CVE-2026-103111; apt 3.0.4: CVE-2026-109518;
    # zlib1g 1.3.1-1+deb13u1: CVE-2026-76844, CVE-2026-85091;
    # libzstd1 1.5.7+dfsg-1+deb13u1: CVE-2026-124851;
    # libc6 2.41-12+deb13u6: CVE-2026-136270).
    apt-get install -y --no-install-recommends --only-upgrade \
        openssl \
        libssl3t64 \
        openssl-provider-legacy \
        libpcre2-8-0 \
        apt \
        libapt-pkg7.0 \
        zlib1g \
        libzstd1 \
        libc6 \
        libc-bin; \
    # Fail the build if the patched OpenSSL did not arrive (e.g. from a stale mirror)
    dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libssl3t64)" ge "3.5.10-1~deb13u1"; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        gosu; \
    rm -rf /var/lib/apt/lists/*; \
    # Security hardening: Remove system SQLite to prevent Trivy false positives (CVE-2025-6965, CVE-2025-7458)
    # We compile SQLite 3.51.1 from source which includes all security fixes
    # The system libsqlite3 is unused since we set LD_LIBRARY_PATH=/usr/local/lib
    rm -f /usr/lib/*/libsqlite3.so*; \
    # Security hardening: Remove unnecessary setuid/setgid bits (CIS-DI-0008)
    # These are not needed for the API container runtime
    find /usr/bin /usr/sbin /bin /sbin -perm /6000 -type f -exec chmod a-s {} +; \
    # Remove vulnerable setuptools from base image system packages (CVE-2025-47273, CVE-2024-6345)
    # The base python image ships with an old setuptools which has security vulnerabilities
    # We use a clean virtual environment with upgraded setuptools, so system setuptools is not needed
    { pip uninstall -y setuptools || true; }; \
    rm -rf /usr/local/lib/python*/site-packages/setuptools* \
           /usr/local/lib/python*/site-packages/_distutils_hack* \
           /usr/local/lib/python*/site-packages/pkg_resources*

# Copy SQLite runtime libraries using --link for independent layer rebasing
COPY --link --from=sqlite-builder /usr/local/lib/libsqlite3.* /usr/local/lib/
COPY --link --from=sqlite-builder /usr/local/bin/sqlite3 /usr/local/bin/
# Set SQLite library path (base image has no custom LD_LIBRARY_PATH to preserve)
ENV LD_LIBRARY_PATH=/usr/local/lib

# Copy virtual environment from builder using --link for independent layer rebasing
COPY --link --from=python-builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    VIRTUAL_ENV=/opt/venv

# Remove package-management tools from the runtime image. They are only needed
# in builder stages and otherwise create unnecessary scanner findings.
RUN rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.* \
          /opt/venv/bin/pip /opt/venv/bin/pip3 /opt/venv/bin/pip3.* \
          /opt/venv/bin/wheel && \
    rm -rf /usr/local/lib/python*/site-packages/pip* \
           /usr/local/lib/python*/site-packages/wheel* \
           /opt/venv/lib/python*/site-packages/pip* \
           /opt/venv/lib/python*/site-packages/wheel*

# Create non-root user (SECURITY: CRITICAL)
# Using UID 10001 to avoid conflicts with host users
RUN groupadd -r -g 10001 phentrieve && \
    useradd -r -u 10001 -g phentrieve -m -d /app -s /sbin/nologin phentrieve

# Set working directory
WORKDIR /app

# Create mount/cache directories and copy static data bundle BEFORE frequently
# changing application source layers for optimal BuildKit layer caching.
RUN mkdir -p /phentrieve_data_mount /app/.cache && \
    chown -R phentrieve:phentrieve /phentrieve_data_mount /app/.cache

# Copy pre-built data bundle once to /app/embedded_data/ (Issue #117, Issue #142).
# The entrypoint script syncs embedded data to /phentrieve_data_mount when missing
# or when manifest.json versions differ, avoiding duplicate multi-hundred-MB layers.
#
# Using --link for independent layer rebasing (2025 best practice)
# NOTE: Must use numeric UID:GID (10001:10001) instead of names (phentrieve:phentrieve)
# because --link creates independent layers that can't resolve named users.
# See: https://github.com/docker/buildx/issues/1526
COPY --link --from=data-bundle --chown=10001:10001 /data/ /app/embedded_data/

# Copy application code with correct ownership
COPY --chown=phentrieve:phentrieve phentrieve/ ./phentrieve/
COPY --chown=phentrieve:phentrieve api/ ./api/
# Copy root pyproject.toml for CLI version detection at runtime
# Note: api/pyproject.toml is already copied with api/ directory above
COPY --chown=phentrieve:phentrieve pyproject.toml ./

# Install the project itself (no deps) so the `phentrieve` console script and its
# dist-info exist. Done here, not in python-builder, so source edits never invalidate
# the cached dependency venv. The bind mount is rw because setuptools writes egg-info
# into the source tree; those writes are discarded. Uses the venv's pinned setuptools.
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.28@sha256:0f36cb9361a3346885ca3677e3767016687b5a170c1a6b88465ec14aefec90aa,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,target=/src,rw \
    uv pip install --python /opt/venv/bin/python --no-deps --no-cache \
        --no-build-isolation /src

# Copy entrypoint script (must be executable)
COPY --chmod=755 api/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Environment variables
# Note: PHENTRIEVE_DATA_DIR defaults to PHENTRIEVE_DATA_ROOT_DIR when not set
# The pre-built bundle puts hpo_data.db directly in the data root (not in a subdirectory)
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PHENTRIEVE_DATA_ROOT_DIR=/phentrieve_data_mount \
    PHENTRIEVE_INDEX_DIR=/phentrieve_data_mount/indexes \
    PHENTRIEVE_RESULTS_DIR=/phentrieve_data_mount/results \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface/hub

USER phentrieve

# Health check (using Python instead of curl to reduce attack surface)
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=5); r.read(); r.close()" || exit 1

# Expose port
EXPOSE 8000

# Use entrypoint script for runtime permission handling
# The script fixes volume permissions, then drops to non-root user
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
