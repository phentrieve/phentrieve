"""Policy checks for the Docker image's embedded HPO data release."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_URL = (
    "https://github.com/phentrieve/phentrieve-data/releases/download/"
    "hpo-v2026-09-01-r1/"
    "phentrieve-data-v2026-09-01-biolord-multivec.tar.gz"
)


def test_docker_builds_default_to_the_current_verified_data_release() -> None:
    """Standalone and published API images must embed the same verified bundle."""
    api_dockerfile = (REPO_ROOT / "api" / "Dockerfile").read_text(encoding="utf-8")
    publish_workflow = (
        REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
    ).read_text(encoding="utf-8")

    assert f'ARG BUNDLE_URL="{DEFAULT_BUNDLE_URL}"' in api_dockerfile
    assert f"BUNDLE_URL={DEFAULT_BUNDLE_URL}" in publish_workflow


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
