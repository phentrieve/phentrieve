"""MCP envelope boundary: Family B success/_meta injection and structured errors.

Tool bodies return a plain dict and may raise :class:`McpToolError`;
:func:`run_mcp_tool` injects ``success`` and a complete ``_meta`` block on
success, and converts any exception into a structured error dict (returned,
never raised) so the LLM client sees a typed, recoverable failure rather than an
opaque masked message.

Per-call ``_meta`` carries: ``tool``, ``request_id``, ``elapsed_ms``,
``response_mode`` (when applicable), ``capabilities_version``,
``unsafe_for_clinical_use``, and ``next_commands``. ``recommended_citation`` is
added by tool bodies at standard/full verbosity.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.llm_quota import QuotaExceededError, quota_reset_at_iso

logger = logging.getLogger("phentrieve.mcp")

# Hard 256 KiB ceiling on serialized UTF-8 MCP tool responses (GeneFoundry gateway).
MAX_RESPONSE_BYTES = 262_144

# The closed error_code enum of the GeneFoundry response envelope v1.2. Anything
# else is a violation, so codes entering the envelope are clamped to this set.
ERROR_CODES: set[str] = {
    "invalid_input",
    "not_found",
    "ambiguous_query",
    "upstream_unavailable",
    "rate_limited",
    "internal",
}

_RETRYABLE = {"rate_limited", "upstream_unavailable"}
_RECOVERY = {
    "invalid_input": "reformulate_input",
    # D4: a bogus-but-well-formed id should be resolved (via search), not
    # reformulated -- a compare/export call carries no free text to reformulate.
    "not_found": "resolve_identifier",
    "ambiguous_query": "resolve_identifier",
    "rate_limited": "retry_backoff",
    "upstream_unavailable": "retry_backoff",
    # An unclassified fault is not retryable, so do not advise a retry.
    "internal": "switch_tool",
}

_RECENT_ERRORS: deque[dict[str, Any]] = deque(maxlen=50)
_SAFE_INTERNAL_MESSAGE = "An internal error occurred. The request was not completed."
_SAFE_TIMEOUT_MESSAGE = "The request timed out before completion."
_SAFE_DIAGNOSTIC_MESSAGES: dict[str, str] = {
    "invalid_input": "Request failed input validation.",
    "not_found": "Requested resource was not found.",
    "ambiguous_query": "Query was ambiguous.",
    "rate_limited": "Request was rate limited.",
    "upstream_unavailable": "Upstream service unavailable or timed out.",
    "internal": _SAFE_INTERNAL_MESSAGE,
}


class McpToolError(Exception):
    """Raised inside a tool body to emit a specific error code/message."""

    def __init__(
        self, error_code: str, message: str, *, details: dict[str, Any] | None = None
    ) -> None:
        if error_code not in ERROR_CODES:
            error_code = "internal"
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.details = details or {}


def recovery_action_for(error_code: str) -> str:
    return _RECOVERY.get(error_code, _RECOVERY["internal"])


def retryable_for(error_code: str) -> bool:
    return error_code in _RETRYABLE


def error_code_for_exception(exc: BaseException) -> str:
    """Map an exception to a stable error_code (used by run_mcp_tool).

    Only a typed :class:`McpToolError` (or an HTTP 4xx) blames the input. A bare
    ``ValueError``/``KeyError``/Pydantic error here comes from inside the server
    (a tensor shape, a missing key, a malformed LLM answer): argument binding is
    reported by ArgValidationMiddleware, and the adapters convert the request
    models' errors themselves.
    """
    if isinstance(exc, McpToolError):
        return exc.error_code
    if isinstance(exc, StarletteHTTPException):
        if exc.status_code in (502, 503, 504):
            return "upstream_unavailable"
        if exc.status_code == 429:
            return "rate_limited"
        if exc.status_code == 404:
            return "not_found"
        if exc.status_code in (400, 422):
            return "invalid_input"
        return "internal"
    if isinstance(exc, QuotaExceededError):
        return "rate_limited"
    if isinstance(exc, TimeoutError):
        return "upstream_unavailable"
    return "internal"


def _safe_message(exc: BaseException) -> str:
    return (str(exc) or exc.__class__.__name__)[:280]


def _classify(exc: BaseException) -> tuple[str, str, dict[str, Any]]:
    """Return ``(error_code, client_safe_message, extra_fields)``."""
    code = error_code_for_exception(exc)
    if isinstance(exc, McpToolError):
        return code, exc.message, dict(exc.details)
    if isinstance(exc, StarletteHTTPException):
        if code == "internal":
            return code, _SAFE_INTERNAL_MESSAGE, {}
        detail = exc.detail
        msg = (
            detail
            if isinstance(detail, str) and detail.strip()
            else _SAFE_DIAGNOSTIC_MESSAGES.get(code, _SAFE_INTERNAL_MESSAGE)
        )
        return code, msg[:280], {}
    if isinstance(exc, QuotaExceededError):
        return (
            code,
            _safe_message(exc),
            {
                "details": {
                    "quota_limit": exc.quota_limit,
                    "quota_remaining": exc.quota_remaining,
                    "quota_reset_at": quota_reset_at_iso(exc.usage_date_utc),
                }
            },
        )
    if isinstance(exc, TimeoutError):
        return code, _SAFE_TIMEOUT_MESSAGE, {}
    return code, _SAFE_INTERNAL_MESSAGE, {}


def describe_exception(exc: BaseException) -> str:
    """Exception types and code locations of ``exc`` and its causes, for logs.

    Never the message: it can carry clinical text (a chunk, an LLM answer), so
    ``logger.exception`` / ``exc_info`` must not be used in its place.
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(parts) < 5:
        seen.add(id(current))
        frames = traceback.extract_tb(current.__traceback__)[-6:]
        where = " > ".join(
            f"{'/'.join(Path(f.filename).parts[-2:])}:{f.lineno}:{f.name}"
            for f in frames
        )
        parts.append(f"{type(current).__name__} at [{where}]")
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return " caused by ".join(parts)


def record_error(
    tool: str, error_code: str, raw_message: str, error_type: str | None = None
) -> None:
    """Append a sanitized error record to the in-process ring (diagnostics)."""
    record = {"tool": tool, "error_code": error_code, "message": raw_message[:280]}
    if error_type:
        record["error_type"] = error_type
    _RECENT_ERRORS.append(record)


def get_recent_errors() -> list[dict[str, Any]]:
    return list(_RECENT_ERRORS)


_PROVENANCE_LOCK = threading.Lock()
_PROVENANCE: dict[str, str] = {}


def provenance() -> dict[str, str]:
    """Envelope v1.2 provenance of the loaded HPO data: source, data_version, retrieved_at.

    Read once from the HPO database metadata (the release and its download time) and
    cached; empty while no HPO database is present (only discovery tools work then).
    """
    global _PROVENANCE
    cached = _PROVENANCE
    if cached:
        return cached
    with _PROVENANCE_LOCK:
        cached = _PROVENANCE
        if cached:
            return cached
        try:
            from phentrieve.config import DEFAULT_HPO_DB_FILENAME
            from phentrieve.data_processing.hpo_database import HPODatabase
            from phentrieve.utils import get_default_data_dir

            db_file = get_default_data_dir() / DEFAULT_HPO_DB_FILENAME
            if not db_file.exists():
                return {}
            with HPODatabase(db_file) as db:
                version = db.get_metadata("hpo_version")
                fetched = db.get_metadata("hpo_download_date")
            if not version or not fetched:
                return {}
            retrieved = datetime.fromisoformat(fetched).astimezone(UTC)
        except Exception:  # noqa: BLE001 - provenance must never fail a tool call
            logger.debug("Could not read HPO provenance", exc_info=True)
            return {}
        loaded = {
            "source": "hpo",
            "data_version": version,
            "retrieved_at": retrieved.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _PROVENANCE = loaded
        return loaded


_DEFAULT_PROVENANCE = provenance


def error_tool_result(envelope: dict[str, Any]) -> ToolResult:
    """Wrap an error envelope so the MCP ``isError`` flag is set, with a JSON mirror."""
    return ToolResult(
        structured_content=envelope,
        content=[TextContent(type="text", text=json.dumps(envelope))],
        is_error=True,
    )


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


def _base_meta(
    tool: str, request_id: str, elapsed_ms: float, response_mode: str | None
) -> dict[str, Any]:
    from api.mcp.capabilities import capabilities_version

    meta: dict[str, Any] = {
        "tool": tool,
        "request_id": request_id,
        "elapsed_ms": round(elapsed_ms, 2),
        "unsafe_for_clinical_use": True,
        "capabilities_version": capabilities_version(),
    }
    if response_mode is not None:
        meta["response_mode"] = response_mode
    return meta


async def run_mcp_tool(
    tool_name: str,
    call: Callable[[], Awaitable[dict[str, Any]]],
    *,
    response_mode: str | None = None,
) -> dict[str, Any] | ToolResult:
    """Execute a tool body, returning the success envelope or an ``isError`` result.

    A payload without a ``result``/``results`` key is framed under ``result``
    (envelope v1.2); ``_meta`` gains the HPO provenance.
    """
    request_id = _request_id()
    start = time.perf_counter()
    logger.info("mcp_tool_started", extra={"tool": tool_name, "request_id": request_id})
    try:
        result = await call()
        elapsed = (time.perf_counter() - start) * 1000.0
        if not isinstance(result, dict):
            raise McpToolError("internal", "Tool returned a non-dict result.")
        body_meta: dict[str, Any] = result.pop("_meta", None) or {}
        success = result.pop("success", True)
        if not {"result", "results"} & result.keys():
            result = {"result": result}
        prov = (
            _PROVENANCE
            if provenance is _DEFAULT_PROVENANCE and _PROVENANCE
            else await anyio.to_thread.run_sync(provenance)
        )
        result = {
            "success": success,
            **result,
            "_meta": {
                **_base_meta(tool_name, request_id, elapsed, response_mode),
                **prov,
                **body_meta,
            },
        }
        encoded_bytes = len(json.dumps(result, default=str).encode("utf-8"))
        if encoded_bytes > MAX_RESPONSE_BYTES:
            raise McpToolError(
                "invalid_input",
                (
                    f"Response payload ({encoded_bytes} bytes) exceeds the "
                    f"{MAX_RESPONSE_BYTES}-byte limit. Retry with "
                    "response_mode='compact' or smaller input."
                ),
            )
        logger.info(
            "mcp_tool_completed",
            extra={"tool": tool_name, "request_id": request_id, "elapsed_ms": elapsed},
        )
        return result
    except Exception as exc:  # broad catch is the error-boundary contract
        from api.mcp.next_commands import default_error_next_commands

        elapsed = (time.perf_counter() - start) * 1000.0
        code, message, extra = _classify(exc)
        diagnostic_message = _SAFE_DIAGNOSTIC_MESSAGES.get(code, _SAFE_INTERNAL_MESSAGE)
        record_error(tool_name, code, diagnostic_message, type(exc).__name__)
        # In the message, not only in ``extra``: the default formatter drops extras.
        logger.log(
            logging.ERROR if code == "internal" else logging.WARNING,
            "mcp_tool_failed tool=%s request_id=%s error_code=%s cause=%s",
            tool_name,
            request_id,
            code,
            describe_exception(exc),
            extra={
                "tool": tool_name,
                "request_id": request_id,
                "error_code": code,
                "elapsed_ms": elapsed,
            },
        )
        envelope: dict[str, Any] = {
            "success": False,
            "error_code": code,
            "message": message,
            "retryable": retryable_for(code),
            "recovery_action": recovery_action_for(code),
            "_meta": {
                **_base_meta(tool_name, request_id, elapsed, response_mode),
                "next_commands": default_error_next_commands(tool_name, code),
            },
        }
        if extra:
            envelope.update(extra)
        return error_tool_result(envelope)


def _clean_value_message(msg: str | None) -> str | None:
    """Strip pydantic's ``Value error, `` prefix from an AfterValidator message."""
    if not msg:
        return None
    cleaned = msg.strip()
    prefix = "value error, "
    if cleaned.lower().startswith(prefix):
        cleaned = cleaned[len(prefix) :]
    return cleaned or None


def build_arg_error_envelope(
    *,
    tool_name: str,
    loc: str,
    error_type: str,
    valid_params: list[str],
    signature: str,
    suggestion: str | None,
    constraints: tuple[list[str], str] | None = None,
    value_message: str | None = None,
) -> dict[str, Any]:
    """Standard invalid-input envelope for an argument-binding failure."""
    from api.mcp.capabilities import capabilities_version

    base_meta = {
        "tool": tool_name,
        "request_id": _request_id(),
        "elapsed_ms": 0,  # rejected before dispatch
        "unsafe_for_clinical_use": True,
        "capabilities_version": capabilities_version(),
        "next_commands": [{"tool": "get_capabilities", "arguments": {}}],
    }
    if constraints is not None:
        allowed, human = constraints
        message = f"Invalid value for argument `{loc}` of {tool_name}: {human}."
        return {
            "success": False,
            "error_code": "invalid_input",
            "message": message[:280],
            "retryable": False,
            "recovery_action": "reformulate_input",
            "field": loc,
            "allowed_values": allowed,
            "hint": signature,
            "_meta": base_meta,
        }
    # B3: a value-level error on a *valid* argument name (e.g. blank text) is not
    # an unknown-argument error -- surface the validator's actual reason with the
    # signature hint, and do NOT emit allowed_values=parameter-names.
    name_error_types = ("missing", "missing_argument", "unexpected_keyword_argument")
    if error_type not in name_error_types and loc in valid_params:
        reason = _clean_value_message(value_message)
        message = f"Invalid value for argument `{loc}` of {tool_name}"
        message = f"{message}: {reason}" if reason else f"{message}."
        return {
            "success": False,
            "error_code": "invalid_input",
            "message": message[:280],
            "retryable": False,
            "recovery_action": "reformulate_input",
            "field": loc,
            "hint": signature,
            "_meta": base_meta,
        }
    if error_type in ("missing", "missing_argument"):
        head = f"Missing required argument `{loc}` for {tool_name}."
    elif error_type == "unexpected_keyword_argument":
        head = f"Unknown argument `{loc}` for {tool_name}."
    else:
        head = f"Invalid value for argument `{loc}` of {tool_name}."
    dym = f" Did you mean `{suggestion}`?" if suggestion else ""
    message = f"{head}{dym} Valid argument names are listed in allowed_values."
    return {
        "success": False,
        "error_code": "invalid_input",
        "message": message[:280],
        "retryable": False,
        "recovery_action": "reformulate_input",
        "field": loc,
        "allowed_values": valid_params,
        "hint": signature,
        "_meta": base_meta,
    }
