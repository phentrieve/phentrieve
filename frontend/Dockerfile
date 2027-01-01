# syntax=docker/dockerfile:1.11

# ============================================================================
# ARGUMENTS
# ============================================================================
# Tags pinned to digests for reproducible builds; bump tag and digest together.
# Node 20 and Alpine 3.20 are end-of-life; Node 24 is the active LTS.
ARG NODE_VERSION=24.22.1-alpine3.24@sha256:06d7adf3e0ef61a13f1d28682726366f97a15aa1888c934d3ecec86c33918b53
ARG NGINX_VERSION=1.30.6-alpine3.24-slim@sha256:5d8bb9437d74a600ec5dbf90c035451c724dc33eac8d3a71078f6f8612c345f6
ARG VITE_API_URL

# ============================================================================
# STAGE 1: Dependencies - Install node_modules with cache
# ============================================================================
FROM node:${NODE_VERSION} AS deps

WORKDIR /app

# Copy package files
COPY package.json package-lock.json* ./

# Install ALL dependencies including devDependencies (needed for build)
RUN --mount=type=cache,target=/root/.npm \
    npm ci --ignore-scripts

# ============================================================================
# STAGE 2: Builder - Build application
# ============================================================================
FROM node:${NODE_VERSION} AS builder

ARG VITE_API_URL
ENV VITE_API_URL=${VITE_API_URL}

WORKDIR /app

# Copy dependencies from deps stage
COPY --from=deps /app/node_modules ./node_modules

# Copy application source
COPY . .

# Build application
RUN npm run build && \
    # Verify dist directory was created
    ls -la dist/

# ============================================================================
# STAGE 3: Runtime - Nginx unprivileged serving static files
# ============================================================================
FROM nginxinc/nginx-unprivileged:${NGINX_VERSION} AS runtime

# nginx.org package source for the nginx security upgrade below (Alpine 3.24, stable)
ARG NGINX_APK_REPOSITORY=https://nginx.org/packages/alpine/v3.24/main
ARG NGINX_SIGNING_KEY_URL=https://nginx.org/keys/nginx_signing.rsa.pub
ARG NGINX_SIGNING_KEY_SHA256=ff7cf138acc09f2a5029300ab713fe6a1440605fca72e2bab76a4da9206fec87
ARG NGINX_MIN_PATCHED=1.30.9

# Metadata labels (OCI standard)
LABEL org.opencontainers.image.title="Phentrieve Frontend" \
      org.opencontainers.image.description="Vue.js frontend for Phentrieve HPO term mapping" \
      org.opencontainers.image.vendor="Phentrieve" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/phentrieve/phentrieve" \
      org.opencontainers.image.documentation="https://github.com/phentrieve/phentrieve/blob/main/README.md" \
      org.opencontainers.image.authors="Bernt Popp <bernt.popp@gmail.com>"

# CI sets this to a new value on every run, so the package layer below is rebuilt instead
# of being replayed from the registry build cache. Without it, a CVE fixed in Alpine after
# the layer was cached fails the image scan on every later build. Local builds keep the
# default and the cached layer.
ARG SECURITY_REFRESH=local

# Remove default configs and apply security updates (need root temporarily)
USER root
RUN echo "Package refresh: ${SECURITY_REFRESH}" && \
    rm -f /etc/nginx/conf.d/*.conf.default && \
    # Apply security updates to base image packages (addresses openssl CVE-2026-107494,
    # CVE-2026-124709 fixed in 3.5.10-r0 and busybox CVE-2026-140044 fixed in 1.37.0-r32).
    # Pin minimum patched versions so stale mirrors fail fast.
    apk update && apk upgrade --no-cache && \
    apk add --no-cache --upgrade \
        "busybox>=1.37.0-r32" \
        "busybox-binsh>=1.37.0-r32" \
        "ssl_client>=1.37.0-r32" \
        "libcrypto3>=3.5.10-r0" \
        "libssl3>=3.5.10-r0" && \
    # nginx comes from the nginx.org repo, which `apk upgrade` does not track, so the
    # base image's nginx stayed at 1.30.6 (CVE-2026-113425, -118899, -121810, -123007,
    # -123633, fixed in 1.30.7; CVE-2026-137663, -141128, -141132, -141133, -141135,
    # -141138, fixed in 1.30.9). Upgrade it from nginx.org with its pinned signing key.
    # The unprivileged nginx.conf is kept; apk writes the stock one as .apk-new.
    wget -qO /etc/apk/keys/nginx_signing.rsa.pub "${NGINX_SIGNING_KEY_URL}" && \
    echo "${NGINX_SIGNING_KEY_SHA256}  /etc/apk/keys/nginx_signing.rsa.pub" | sha256sum -c - && \
    apk add --no-cache -X "${NGINX_APK_REPOSITORY}" "nginx>=${NGINX_MIN_PATCHED}" && \
    rm -f /etc/nginx/*.apk-new /etc/nginx/conf.d/*.apk-new && \
    nginx -v
USER nginx

# Copy nginx configuration after package upgrades so config edits don't bust the apk layer
COPY --chown=nginx:nginx nginx.conf /etc/nginx/conf.d/default.conf
COPY --chown=nginx:nginx nginx-security-headers.conf /etc/nginx/snippets/security-headers.conf

# Copy built application (as nginx user). This must come AFTER the nginx package
# upgrade above: reinstalling nginx from nginx.org rewrites the stock
# /usr/share/nginx/html/index.html ("Welcome to nginx!") over our app's index.html.
COPY --chown=nginx:nginx --from=builder /app/dist /usr/share/nginx/html
# Verify built files were copied and fail if the stock nginx page is ever served again
RUN ls -la /usr/share/nginx/html/ && ! grep -q "Welcome to nginx" /usr/share/nginx/html/index.html

# Health check (nginx-unprivileged runs on 8080)
# Using wget instead of curl - wget is pre-installed in Alpine, curl is not
# Use 127.0.0.1 instead of localhost - Alpine images lack proper localhost DNS resolution
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q --spider http://127.0.0.1:8080/health || exit 1

# Expose non-privileged port
EXPOSE 8080

# Start nginx (runs as non-root user 'nginx' UID 101)
ENTRYPOINT ["nginx"]
CMD ["-g", "daemon off;"]
