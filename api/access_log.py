"""Keep query strings out of the uvicorn access log.

``GET /api/v1/query/?text=...`` carries clinical text in the URL, and uvicorn
logs the full request target.
"""

import logging

_ACCESS_LOGGER = "uvicorn.access"
_REDACTED = "?[redacted]"


class RedactQueryStringFilter(logging.Filter):
    """Replace the query string of the logged request target."""

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn logs (client_addr, method, full_path, http_version, status_code).
        if isinstance(record.args, tuple):
            record.args = tuple(
                arg.partition("?")[0] + _REDACTED
                if isinstance(arg, str) and "?" in arg
                else arg
                for arg in record.args
            )
        return True


def redact_access_log_query_strings() -> None:
    """Install the filter once on uvicorn's access logger."""
    access_logger = logging.getLogger(_ACCESS_LOGGER)
    if not any(isinstance(f, RedactQueryStringFilter) for f in access_logger.filters):
        access_logger.addFilter(RedactQueryStringFilter())
