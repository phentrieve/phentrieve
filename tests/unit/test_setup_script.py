"""setup_phentrieve.sh and scripts/setup-docker-volumes.sh, run with a stubbed docker."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE = "compose -f docker-compose.yml --env-file .env.docker"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    for name in (
        "setup_phentrieve.sh",
        "docker-compose.yml",
        "pyproject.toml",
        ".env.docker.template",
    ):
        shutil.copy(REPO_ROOT / name, path / name)
    return path


def _run(
    project: Path, *, docker: str = "", answers: str = "\n"
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the script; *docker* is a `case` arm that can change the stub's result."""
    bash = shutil.which("bash")
    assert bash is not None
    bin_dir = project.parent / "bin"
    shutil.rmtree(bin_dir, ignore_errors=True)
    bin_dir.mkdir()
    log = project.parent / "docker.log"
    log.unlink(missing_ok=True)
    stubs = {
        "docker": f'echo "$*" >> "{log}"\ncase "$*" in\n{docker}\nesac\nexit 0',
        "nano": "exit 0",
        "sleep": "exit 0",
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!{bash}\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    result = subprocess.run(  # noqa: S603
        [bash, "setup_phentrieve.sh"],
        cwd=project,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        input=answers,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, log.read_text(encoding="utf-8").splitlines()


def test_first_run_with_the_unedited_template(project: Path) -> None:
    result, calls = _run(project)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (project / ".env.docker").read_text() == (
        project / ".env.docker.template"
    ).read_text()
    assert f"{COMPOSE} build phentrieve_api" in calls
    # The template's ./data must reach `docker run -v` as an absolute path.
    mounts = [call for call in calls if call.startswith("run ")]
    assert mounts
    assert all(f"-v {project}/data:/data" in call for call in mounts)
    # The stub reports existing data: nothing is downloaded or built.
    assert not any("data prepare" in call or "index build" in call for call in calls)
    assert "Forward Port: 8080" in result.stdout


def test_missing_data_is_prepared_by_the_cli(project: Path) -> None:
    result, calls = _run(project, docker="*--entrypoint\\ test*) exit 1 ;;")

    assert result.returncode == 0, result.stdout + result.stderr
    prefix = f"{COMPOSE} run --rm --no-deps phentrieve_api phentrieve "
    commands = [call.removeprefix(prefix) for call in calls if call.startswith(prefix)]
    assert commands == [
        "--version",
        "data prepare",
        "index build --model-name FremyCompany/BioLORD-2023-M",
    ]


@pytest.mark.parametrize(("answer", "changed"), [("y\n", True), ("n\n", False)])
def test_ownership_is_changed_only_after_confirmation(
    answer: str, changed: bool, project: Path
) -> None:
    result, calls = _run(project, docker="*\\ find\\ *) echo /data ;;", answers=answer)
    chowns = [call for call in calls if "--entrypoint chown" in call]
    assert bool(chowns) is changed
    assert all(call.endswith("-R 10001:10001 /data /cache") for call in chowns)
    assert (result.returncode == 0) is changed


def test_missing_proxy_network_stops_before_building(project: Path) -> None:
    result, calls = _run(project, docker="network\\ inspect*) exit 1 ;;")

    assert result.returncode == 1
    assert "docker network create npm_default" in result.stdout
    assert not any("build" in call for call in calls)


def test_image_and_user_match_the_compose_file() -> None:
    script = (REPO_ROOT / "setup_phentrieve.sh").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    image = re.search(r'^API_IMAGE="([^"]+)"', script, re.MULTILINE)
    uid = re.search(r"^CONTAINER_UID=(\d+)$", script, re.MULTILINE)
    assert image is not None
    assert uid is not None
    assert f"image: {image.group(1)}\n" in compose
    assert f'user: "{uid.group(1)}:{uid.group(1)}"' in compose


VOLUMES_SCRIPT = REPO_ROOT / "scripts" / "setup-docker-volumes.sh"


def _run_volumes_script(
    tmp_path: Path, stubs: dict[str, str], **env: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the volume script as a stubbed user; the stubs log their arguments."""
    bash = shutil.which("bash")
    assert bash is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    log.touch()
    for name, body in stubs.items():
        record = "" if name == "id" else f'echo "{name} $*" >> "{log}"'
        (bin_dir / name).write_text(f"#!{bash}\n{record}\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    result = subprocess.run(  # noqa: S603
        [bash, "-c", f'OSTYPE=linux-gnu; . "{VOLUMES_SCRIPT}"'],
        cwd=tmp_path,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", **env},
        capture_output=True,
        text=True,
        check=False,
    )
    return result, log.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("relative", [True, False])
def test_volume_script_makes_the_data_directory_itself_writable(
    relative: bool, tmp_path: Path
) -> None:
    data = tmp_path / "my data"
    (data / "app").mkdir(parents=True)
    (data / "app").chmod(0o700)  # user database: not part of the shared directories
    data.chmod(0o755)
    result, _ = _run_volumes_script(
        tmp_path,
        {"id": "echo 1000"},
        PHENTRIEVE_HOST_DATA_DIR="my data" if relative else str(data),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (data / "app").stat().st_mode & 0o777 == 0o700
    for path in (data, data / "indexes", data / "hf_cache"):
        assert path.stat().st_mode & 0o777 == 0o777
    assert f"PHENTRIEVE_HOST_DATA_DIR={data}\n" in result.stdout


def test_volume_script_with_sudo_gives_the_directory_to_the_container(
    tmp_path: Path,
) -> None:
    result, calls = _run_volumes_script(
        tmp_path, {"id": "echo 0", "chown": "exit 0"}, SUDO_GID="1000"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"chown 10001:1000 {tmp_path}/data" in calls
    assert (tmp_path / "data").stat().st_mode & 0o777 == 0o775


def test_volume_script_falls_back_to_docker_with_absolute_paths(tmp_path: Path) -> None:
    cache = tmp_path / "elsewhere"
    result, calls = _run_volumes_script(
        tmp_path,
        {"id": "echo 1000", "chmod": "exit 1", "docker": "exit 0"},
        PHENTRIEVE_HOST_DATA_DIR=str(tmp_path / "data"),
        PHENTRIEVE_HOST_HF_CACHE_DIR=str(cache),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    (docker,) = [call for call in calls if call.startswith("docker run")]
    assert f"-v {tmp_path}/data:/data -v {cache}:/cache" in docker
