"""Clinical text in a query string must not reach the access log."""

import io
import logging

import pytest

from api.access_log import RedactQueryStringFilter, redact_access_log_query_strings
from api.main import create_app

pytestmark = pytest.mark.unit


@pytest.fixture
def access_log(monkeypatch):
    """uvicorn's access logger with its own formatter, writing to a buffer."""
    from uvicorn.logging import AccessFormatter

    access_logger = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access_logger, "filters", [])
    monkeypatch.setattr(access_logger, "propagate", False)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(
        AccessFormatter(
            '%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False
        )
    )
    monkeypatch.setattr(access_logger, "handlers", [handler])
    monkeypatch.setattr(access_logger, "level", logging.INFO)
    access_logger.manager._clear_cache()  # type: ignore[attr-defined]
    yield buffer
    access_logger.manager._clear_cache()  # type: ignore[attr-defined]


def _log(path: str) -> None:
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "10.0.0.1:5000", "GET", path, "1.1", 200
    )


def test_app_redacts_query_strings_in_the_access_log(access_log):
    create_app()
    _log("/api/v1/query/?text=Jane%20Doe%20has%20seizures&x=a?b")
    _log("/api/v1/health")

    lines = access_log.getvalue().splitlines()
    assert lines == [
        '10.0.0.1:5000 - "GET /api/v1/query/?[redacted] HTTP/1.1" 200 OK',
        '10.0.0.1:5000 - "GET /api/v1/health HTTP/1.1" 200 OK',
    ]


def test_filter_is_installed_once(access_log):
    redact_access_log_query_strings()
    redact_access_log_query_strings()
    filters = logging.getLogger("uvicorn.access").filters
    assert sum(isinstance(f, RedactQueryStringFilter) for f in filters) == 1


def test_get_query_is_deprecated_but_still_served():
    operations = create_app().openapi()["paths"]["/api/v1/query/"]
    assert operations["get"]["deprecated"] is True
    assert "deprecated" not in operations["post"]
