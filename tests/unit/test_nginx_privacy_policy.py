"""The frontend proxy must not log clinical text sent as GET /api/v1/query/?text=...

ci.yml checks the same against the running container; this guards the configuration.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

NGINX_CONF = Path(__file__).resolve().parents[2] / "frontend" / "nginx.conf"
# Every variable that contains the query string of the request or of the referring page
QUERY_VARIABLES = re.compile(
    r"\$(request|request_uri|args|query_string|arg_\w+|http_referer)\b"
)


def _config() -> str:
    lines = NGINX_CONF.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_access_logs_use_a_format_without_query_strings() -> None:
    config = _config()
    formats = dict(re.findall(r"log_format\s+(\w+)\s+(.*?);\n", config, re.DOTALL))
    used = re.findall(r"access_log\s+(?!off)\S+\s+(\w+);", config)

    assert used, "no access_log set: the image default logs $request"
    for name in used:
        assert not QUERY_VARIABLES.search(formats[name]), name
    # Set at server level; a location-level access_log without a format would undo it.
    assert len(re.findall(r"access_log\s+(?!off)", config)) == len(used)


def test_upstream_errors_of_the_query_endpoint_are_not_logged() -> None:
    """nginx always adds the request line to error log entries below `crit`."""
    match = re.search(
        r"location ~ (\S+) \{\n\s+error_log \S+ crit;(.*?)\n    \}",
        _config(),
        re.DOTALL,
    )
    assert match is not None
    pattern = re.compile(match.group(1))
    assert pattern.search("/api/v1/query/")
    assert pattern.search("/api/v1/query")
    assert not pattern.search("/api/v1/text/process")
    assert "proxy_pass http://phentrieve_api:8000;" in match.group(2)
