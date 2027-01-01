"""Supply-chain policy checks for GitHub Actions workflows and Dockerfiles."""

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
DOCKERFILES = [REPO_ROOT / "api" / "Dockerfile", REPO_ROOT / "frontend" / "Dockerfile"]

_USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)", re.MULTILINE)
_SHA_PIN = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_actions_are_pinned_to_commit_shas(workflow: Path) -> None:
    """Mutable tags (v4, main) let an upstream retag run new code in CI."""
    text = workflow.read_text(encoding="utf-8")
    unpinned = [
        ref
        for ref in _USES.findall(text)
        if not ref.startswith("./") and not _SHA_PIN.match(ref)
    ]
    assert not unpinned, f"{workflow.name}: unpinned actions {unpinned}"


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda p: p.name)
def test_workflows_default_to_read_only_token(workflow: Path) -> None:
    text = workflow.read_text(encoding="utf-8")
    assert re.search(r"^permissions:\n  contents: read$", text, re.MULTILINE), (
        f"{workflow.name} must set top-level `permissions: contents: read`"
    )


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_dockerfile_base_images_are_digest_pinned(dockerfile: Path) -> None:
    text = dockerfile.read_text(encoding="utf-8")
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", text, re.MULTILINE))
    for image in re.findall(r"^FROM (\S+)", text, re.MULTILINE):
        resolved = re.sub(r"\$\{(\w+)\}", lambda m: args.get(m.group(1), ""), image)
        # Internal stage references (FROM python-builder AS ...) carry no registry.
        if ":" not in resolved:
            continue
        assert "@sha256:" in resolved, f"{dockerfile}: unpinned base image {image}"


def test_api_image_installs_dependencies_from_uv_lock() -> None:
    """The API image must ship the exact versions CI tested, not a fresh resolve."""
    text = (REPO_ROOT / "api" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY pyproject.toml uv.lock ./" in text
    assert "uv sync --frozen" in text


def test_api_image_ships_cpu_torch_of_the_locked_version() -> None:
    """The CPU-only deployment must not carry the ~4.6 GB CUDA wheels."""
    text = (REPO_ROOT / "api" / "Dockerfile").read_text(encoding="utf-8")
    assert "--no-install-package" in text
    assert "(nvidia|cuda)-[a-z0-9-]+" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert '"torch==${TORCH}+cpu"' in text


def test_dependabot_updates_the_uv_lock() -> None:
    """The "pip" ecosystem leaves uv.lock alone, so locked packages went stale."""
    config = yaml.safe_load(
        (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    root = {u["package-ecosystem"] for u in config["updates"] if u["directory"] == "/"}
    assert "uv" in root
    assert "pip" not in root


@pytest.mark.parametrize("name", ["ci.yml", "docker-publish.yml"])
def test_image_builds_do_not_replay_cached_package_layers(name: str) -> None:
    """A registry-cached `apt-get upgrade` layer kept failing the scan before the push
    that would have refreshed the cache, so no image was published for weeks."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )
    refresh = "${{ github.run_id }}-${{ github.run_attempt }}"
    env = workflow.get("env", {})
    builds = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "docker/build-push-action" in step.get("uses", "")
    ]

    assert builds
    for step in builds:
        args = step["with"]["build-args"].replace(
            "${{ env.SECURITY_REFRESH }}", env.get("SECURITY_REFRESH", "")
        )
        assert f"SECURITY_REFRESH={refresh}" in args, step["name"]


def test_published_images_are_rebuilt_on_a_schedule() -> None:
    text = (REPO_ROOT / ".github" / "workflows" / "docker-publish.yml").read_text(
        encoding="utf-8"
    )
    assert re.search(r"^  schedule:\n    - cron: ", text, re.MULTILINE)
    # The rebuild has new OS packages, so it must not replace the tag of a commit.
    sha_tags = re.findall(r"^ +(type=sha.*)$", text, re.MULTILINE)
    assert len(sha_tags) == 2
    assert set(sha_tags) == {"type=sha,enable=${{ github.event_name != 'schedule' }}"}


# Repository paths that the python filter in ci.yml does not cover (or not completely).
_NON_PYTHON_FILES = re.compile(
    r'(?:ROOT|parents\[\d\])\s*/\s*"'
    r'(frontend|docs|README\.md|AGENTS\.md|setup_phentrieve\.sh|\.env[\w.]*|\.planning)"'
)


def test_policy_tests_run_when_no_python_file_changed() -> None:
    """Otherwise a frontend or docs PR merges green and breaks main."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["policy-test"]
    assert job["if"] == "needs.changes.outputs.python != 'true'"
    assert "make test-policy" in [step.get("run") for step in job["steps"]]
    assert "policy-test" in workflow["jobs"]["ci-summary"]["needs"]

    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    block = re.search(r"^POLICY_TESTS := ((?:.*\\\n)+.*)$", makefile, re.MULTILINE)
    assert block is not None
    listed = set(re.findall(r"tests/\S+\.py", block.group(1)))
    assert all(list(REPO_ROOT.glob(path)) for path in listed)

    readers = {
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "tests").rglob("test_*.py")
        if _NON_PYTHON_FILES.search(path.read_text(encoding="utf-8"))
    }
    assert readers
    assert readers <= listed, "add these to POLICY_TESTS in the Makefile"


def test_pull_requests_test_the_oldest_supported_python() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    floor = re.search(r'^requires-python = ">=(3\.\d+)', pyproject, re.MULTILINE)
    assert floor is not None

    match = re.search(r"python-versions: .*\|\| '(\[.*?\])' \}\}", ci)
    assert match is not None
    assert floor.group(1) in yaml.safe_load(match.group(1))


@pytest.mark.parametrize("name", ["ci.yml", "docker-publish.yml"])
def test_image_scan_gates_print_and_filter_their_findings(name: str) -> None:
    """trivy-action ignores `severity` for SARIF, so a gate on it blocked publishing for
    medium findings without naming them in the log."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )
    scans = [
        step["with"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "trivy-action" in step.get("uses", "")
    ]
    gates = [scan for scan in scans if scan.get("exit-code") == "1"]

    assert gates
    for gate in gates:
        assert gate.get("format", "table") == "table"
        assert gate["severity"] == "CRITICAL,HIGH"
