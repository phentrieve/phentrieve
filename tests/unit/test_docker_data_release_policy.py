"""Policy checks for the Docker image's embedded HPO data release."""

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_URL = (
    "https://github.com/phentrieve/phentrieve-data/releases/download/"
    "hpo-v2026-09-01-r1/"
    "phentrieve-data-v2026-09-01-biolord-multivec.tar.gz"
)

DEFAULT_BUNDLE_SHA256 = (
    "3cb5d60a4726337cbfe91a5803822047ab31b1caee0a24248a3057a00f5fabe8"
)


def _interpolate(value: str, env: dict[str, str]) -> str:
    """Resolve one `${VAR-default}` / `${VAR:-default}` the way Docker Compose does."""
    match = re.fullmatch(r"\$\{(\w+)(:?-)(.*)\}", value)
    assert match is not None, value
    name, operator, default = match.groups()
    if name not in env or (operator == ":-" and not env[name]):
        return default
    return env[name]


def _api_build_args(env: dict[str, str]) -> dict[str, str]:
    compose = yaml.safe_load(
        (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    args = compose["services"]["phentrieve_api"]["build"]["args"]
    return {
        name: _interpolate(args[name], env)
        for name in ("BUNDLE_URL", "BUNDLE_SHA256", "BUILD_INDEXES")
    }


def test_compose_defaults_to_the_verified_bundle() -> None:
    assert _api_build_args({}) == {
        "BUNDLE_URL": DEFAULT_BUNDLE_URL,
        "BUNDLE_SHA256": DEFAULT_BUNDLE_SHA256,
        "BUILD_INDEXES": "false",
    }


def test_compose_can_select_the_build_modes_without_a_bundle() -> None:
    """`${VAR:-default}` replaced an explicitly empty URL with the default bundle."""
    args = _api_build_args(
        {"PHENTRIEVE_BUNDLE_URL": "", "PHENTRIEVE_BUILD_INDEXES": "true"}
    )

    assert args["BUNDLE_URL"] == ""
    assert args["BUILD_INDEXES"] == "true"


def test_docker_builds_default_to_the_current_verified_data_release() -> None:
    """Standalone and published API images must embed the same verified bundle."""
    api_dockerfile = (REPO_ROOT / "api" / "Dockerfile").read_text(encoding="utf-8")
    publish_workflow = (
        REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
    ).read_text(encoding="utf-8")

    assert f'ARG BUNDLE_URL="{DEFAULT_BUNDLE_URL}"' in api_dockerfile
    assert f'ARG BUNDLE_SHA256="{DEFAULT_BUNDLE_SHA256}"' in api_dockerfile
    urls = publish_workflow.count(f"BUNDLE_URL={DEFAULT_BUNDLE_URL}\n")
    assert urls > 0
    assert publish_workflow.count(f"BUNDLE_SHA256={DEFAULT_BUNDLE_SHA256}\n") == urls


def test_docker_compose_and_template_align_proxy_cidrs_and_runtime_env_vars() -> None:
    """docker-compose.yml and .env.docker.template stay aligned with runtime config."""
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    template = (REPO_ROOT / ".env.docker.template").read_text(encoding="utf-8")

    expected_cidrs = "172.16.0.0/12,127.0.0.1/32"
    assert (
        f"PHENTRIEVE_TRUSTED_PROXY_CIDRS=${{PHENTRIEVE_TRUSTED_PROXY_CIDRS:-{expected_cidrs}}}"
        in compose
    )
    assert f"PHENTRIEVE_TRUSTED_PROXY_CIDRS={expected_cidrs}" in template
    assert "proxy_redirect http:// $forwarded_proto://" in compose

    for var in (
        "PHENTRIEVE_PUBLIC_HOSTED_MODE",
        "PHENTRIEVE_REQUIRE_RESEARCH_ACK",
        "PHENTRIEVE_MAX_CONCURRENT_INFERENCE",
        "PHENTRIEVE_AUTH_REFRESH_REUSE_GRACE_SECONDS",
    ):
        assert f"{var}=" in compose, f"{var} missing from docker-compose.yml"
        assert f"{var}=" in template, f"{var} missing from .env.docker.template"


def test_weekly_data_tests_use_the_deployed_bundle() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "data-tests.yml").read_text(
        encoding="utf-8"
    )
    base_url, _, archive = DEFAULT_BUNDLE_URL.rpartition("/")
    assert f"BUNDLE_URL: {base_url}\n" in workflow
    assert f'"$BUNDLE_URL/{archive}" multivec.tar.gz' in workflow
    assert f"{DEFAULT_BUNDLE_SHA256}  multivec.tar.gz\n" in workflow


def test_dev_frontend_uses_an_api_url_that_its_csp_allows() -> None:
    """`connect-src 'self' https:` blocks http://localhost:8001, so the UI had no API."""
    dev = yaml.safe_load((REPO_ROOT / "docker-compose.dev.yml").read_text())
    build_args = dev["services"]["phentrieve_frontend"]["build"]["args"]

    assert build_args["VITE_API_URL"] == "/api/v1"
