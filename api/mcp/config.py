"""MCP server configuration using Pydantic settings.

This module provides configuration for the MCP server with sensible defaults
and environment variable overrides. All settings use the PHENTRIEVE_MCP_ prefix.

MCP Transport (Streamable HTTP only; stdio has been removed):
    1. HTTP (same-domain): Mounts the /mcp endpoint on the existing API
       - Enable via: ENABLE_MCP_HTTP=true (or PHENTRIEVE_MCP_ENABLE_HTTP=true)
       - URL: https://your-domain.com/mcp (same port as the API)
       - Best for production Docker deployments

    2. HTTP (standalone): Separate HTTP server for MCP only
       - Command: phentrieve mcp serve --port 8734
       - URL: http://localhost:8734/mcp
"""

import os

from pydantic import Field
from pydantic_settings import BaseSettings


class MCPSettings(BaseSettings):
    """MCP server configuration.

    All settings can be overridden via environment variables
    with the prefix PHENTRIEVE_MCP_.

    Example:
        PHENTRIEVE_MCP_NAME=my-server phentrieve mcp serve
    """

    name: str = Field(
        default="phentrieve",
        description="MCP server name shown to clients",
    )
    description: str = Field(
        default=(
            "Research use only: map research text to Human Phenotype "
            "Ontology (HPO) terms. Not for diagnosis, treatment, triage, "
            "or other clinical decision-making."
        ),
        description="MCP server description shown to clients",
    )

    # HTTP transport settings (for --http mode or same-domain mounting)
    host: str = Field(
        default="127.0.0.1",
        description="Host to bind for standalone HTTP transport",
    )
    port: int = Field(
        default=8734,
        description="Port to bind for standalone HTTP transport",
    )

    # Browser Origins accepted on /mcp; any other Origin is rejected with 403
    # (DNS-rebinding protection). Requests without an Origin header are unaffected.
    allowed_origins: list[str] = Field(
        default=[],
        description="Browser Origin values accepted on /mcp (JSON list)",
    )

    # Same-domain mounting: enable via ENABLE_MCP_HTTP=true
    # When enabled, /mcp endpoint is mounted on the main API at startup
    enable_http: bool = Field(
        default=False,
        description="Mount MCP at /mcp on the main API (for Docker/production)",
    )

    model_config = {"env_prefix": "PHENTRIEVE_MCP_"}


def _parse_env_bool(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in ("true", "1", "yes")


def is_mcp_http_enabled() -> bool:
    """Check if MCP HTTP mounting is enabled.

    Reads both PHENTRIEVE_MCP_ENABLE_HTTP and ENABLE_MCP_HTTP live at call time
    for flexibility in Docker configuration and runtime tests.

    Returns:
        True if MCP should be mounted at /mcp on the main API.
    """
    mcp_env = _parse_env_bool("PHENTRIEVE_MCP_ENABLE_HTTP")
    legacy_env = _parse_env_bool("ENABLE_MCP_HTTP")
    if mcp_env is True or legacy_env is True:
        return True
    if mcp_env is False or legacy_env is False:
        return False
    return settings.enable_http


# Singleton instance - import this to use settings
settings = MCPSettings()
