"""Run the shell of Dockerfile RUN steps against stub commands.

The images cannot be built in unit tests, but their shell logic can: every external
command is replaced by a stub, and PATH holds nothing else, so no real tool can run.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DOCKERFILE = REPO_ROOT / "api" / "Dockerfile"
FRONTEND_DOCKERFILE = REPO_ROOT / "frontend" / "Dockerfile"


def _run_steps(dockerfile: Path) -> list[str]:
    """Shell text of each RUN step, joined the way BuildKit joins it."""
    lines = [
        line
        for line in dockerfile.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    steps: list[str] = []
    index = 0
    while index < len(lines):
        if not lines[index].startswith("RUN "):
            index += 1
            continue
        parts = [lines[index]]
        while parts[-1].endswith("\\"):
            index += 1
            parts.append(lines[index])
        index += 1
        text = " ".join(part.removesuffix("\\") for part in parts)
        steps.append(re.sub(r"^RUN\s+(--\S+\s+)*", "", text))
    return steps


def _step(dockerfile: Path, marker: str) -> str:
    matches = [step for step in _run_steps(dockerfile) if marker in step]
    assert len(matches) == 1, f"{marker!r} matches {len(matches)} RUN steps"
    return matches[0]


def _execute(
    script: str,
    tmp_path: Path,
    *,
    fail: str | None = None,
    env: dict[str, str] | None = None,
    interpreter: str = "sh",
) -> tuple[int, str]:
    """Run *script* with every command stubbed; the *fail* command exits 1."""
    stubs = tmp_path / "bin"
    stubs.mkdir(exist_ok=True)
    shell_path = shutil.which(interpreter)
    assert shell_path is not None
    for name in (
        "apk apt-get dpkg dpkg-query find grep ls mkdir nginx phentrieve pip rm "
        "sha256sum tar touch wget"
    ).split():
        stub = stubs / name
        # Reading stdin keeps `echo ... | sha256sum` from dying of SIGPIPE.
        drain = "while read -r _; do :; done\n" if name == "sha256sum" else ""
        stub.write_text(
            f'#!{shell_path}\necho "{name} $*" >> "{tmp_path}/calls"\n{drain}'
            f"exit {1 if name == fail else 0}\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
    (tmp_path / "calls").write_text("", encoding="utf-8")
    result = subprocess.run(  # noqa: S603
        [shell_path, "-c", script],
        env={"PATH": str(stubs), "SECURITY_REFRESH": "test", **(env or {})},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, (tmp_path / "calls").read_text(encoding="utf-8")


def test_api_package_step_succeeds_when_every_command_does(tmp_path: Path) -> None:
    status, calls = _execute(_step(API_DOCKERFILE, "apt-get upgrade"), tmp_path)

    assert status == 0
    assert "gosu" in calls
    assert "chmod a-s" in calls


@pytest.mark.parametrize("command", ["apt-get", "dpkg", "rm", "find"])
def test_api_package_step_fails_when_a_command_fails(
    command: str, tmp_path: Path
) -> None:
    """`dpkg` is the OpenSSL version guard, whose only purpose is to fail the build."""
    status, calls = _execute(
        _step(API_DOCKERFILE, "apt-get upgrade"), tmp_path, fail=command
    )

    assert status != 0
    assert "pip uninstall" not in calls


def test_api_package_step_tolerates_a_missing_system_setuptools(tmp_path: Path) -> None:
    status, calls = _execute(
        _step(API_DOCKERFILE, "apt-get upgrade"), tmp_path, fail="pip"
    )

    assert status == 0
    assert "site-packages/setuptools" in calls


@pytest.mark.parametrize(
    ("dockerfile", "marker"),
    [(API_DOCKERFILE, "apt-get upgrade"), (FRONTEND_DOCKERFILE, "apk upgrade")],
    ids=["api", "frontend"],
)
def test_package_layers_can_be_refreshed_past_the_build_cache(
    dockerfile: Path, marker: str
) -> None:
    """CI changes SECURITY_REFRESH per run; the step must depend on it."""
    text = dockerfile.read_text(encoding="utf-8")
    runtime = text[text.index(" AS runtime") :]

    assert "${SECURITY_REFRESH}" in _step(dockerfile, marker)
    assert runtime.index("ARG SECURITY_REFRESH=") < runtime.index(marker)


def test_mode_2_builds_the_index_and_requires_a_manifest(tmp_path: Path) -> None:
    """The entrypoint ignores embedded data without a manifest.json."""
    status, calls = _execute(
        _step(API_DOCKERFILE, "phentrieve index build"),
        tmp_path,
        env={"BUNDLE_URL": "", "BUNDLE_SHA256": "", "BUILD_MODEL": "org/model"},
        interpreter="bash",
    )

    assert "phentrieve data prepare" in calls
    assert "phentrieve index build --model-name org/model" in calls
    # The stubs write no files, so the step must report the missing output.
    assert status != 0


@pytest.mark.parametrize(
    "marker", ["MODE 3: External", "phentrieve index build"], ids=["mode-1", "mode-2"]
)
def test_bundle_download_fails_on_a_checksum_mismatch(
    marker: str, tmp_path: Path
) -> None:
    step = _step(API_DOCKERFILE, marker)
    env = {"BUNDLE_URL": "https://example.org/b.tar.gz", "BUNDLE_SHA256": "0" * 64}

    assert _execute(step, tmp_path, env=env, interpreter="bash")[0] == 0
    status, calls = _execute(
        step, tmp_path, env=env, interpreter="bash", fail="sha256sum"
    )
    assert status != 0
    assert "tar " not in calls


def test_mode_3_needs_neither_a_bundle_nor_a_checksum(tmp_path: Path) -> None:
    status, calls = _execute(
        _step(API_DOCKERFILE, "MODE 3: External"),
        tmp_path,
        env={"BUNDLE_URL": "", "BUNDLE_SHA256": "0" * 64},
        interpreter="bash",
    )

    assert status == 0
    assert "wget" not in calls
    assert "sha256sum" not in calls
