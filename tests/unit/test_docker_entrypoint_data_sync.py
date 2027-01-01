"""Data sync of api/docker-entrypoint.sh, run against directories in tmp_path."""

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ENTRYPOINT = Path(__file__).resolve().parents[2] / "api" / "docker-entrypoint.sh"


def _write_data(
    root: Path,
    label: str,
    *,
    hpo_version: str = "v1",
    model: str = "org/a",
    collections: tuple[str, ...] = ("phentrieve_a",),
    created_by: str = "phentrieve",
) -> None:
    """A minimal bundle layout whose files name their origin (*label*)."""
    indexes = root / "indexes"
    indexes.mkdir(parents=True)
    with sqlite3.connect(indexes / "chroma.sqlite3") as connection:
        connection.execute("CREATE TABLE collections (name TEXT)")
        connection.executemany(
            "INSERT INTO collections VALUES (?)", [(name,) for name in collections]
        )
    connection.close()
    (indexes / "origin").write_text(label, encoding="utf-8")
    (root / "hpo_data.db").write_text(label, encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "hpo_version": hpo_version,
                "model": {"name": model},
                "created_at": label,
                "created_by": created_by,
                "checksums": {"indexes/": label},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def volume(tmp_path: Path) -> Path:
    path = tmp_path / "volume"
    path.mkdir()
    return path


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "embedded"
    _write_data(path, "image")
    return path


def _boot(
    tmp_path: Path,
    stubs: dict[str, str] | None = None,
    command: tuple[str, ...] = ("echo", "API-STARTED"),
    **env: str,
) -> subprocess.CompletedProcess[str]:
    """Start the entrypoint as the image's non-root user (`id` is stubbed)."""
    bash = shutil.which("bash")
    assert bash is not None
    bin_dir = tmp_path / "bin"
    shutil.rmtree(bin_dir, ignore_errors=True)
    bin_dir.mkdir()
    for name, body in {"id": "echo 10001", **(stubs or {})}.items():
        (bin_dir / name).write_text(f"#!{bash}\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    return subprocess.run(  # noqa: S603
        [bash, str(ENTRYPOINT), *command],
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PHENTRIEVE_DATA_ROOT_DIR": str(tmp_path / "volume"),
            "PHENTRIEVE_EMBEDDED_DATA_DIR": str(tmp_path / "embedded"),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _origin(root: Path) -> set[str]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return {
        manifest["created_at"],
        (root / "hpo_data.db").read_text(encoding="utf-8"),
        (root / "indexes" / "origin").read_text(encoding="utf-8"),
    }


def _backups(volume: Path) -> list[Path]:
    root = volume / "sync_backups"
    return sorted(root.iterdir()) if root.exists() else []


def test_empty_volume_gets_the_embedded_data(tmp_path, volume, image) -> None:
    result = _boot(tmp_path)

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"image"}
    assert _backups(volume) == []


def test_restart_with_the_same_bundle_changes_nothing(tmp_path, volume, image) -> None:
    _boot(tmp_path)
    (volume / "indexes" / "origin").write_text("in use", encoding="utf-8")
    result = _boot(tmp_path)

    assert "no sync needed" in result.stdout
    assert (volume / "indexes" / "origin").read_text() == "in use"


@pytest.mark.parametrize(
    "mounted",
    [{"hpo_version": "v0"}, {}, {"hpo_version": "v0", "model": "org/other"}],
    ids=["new-hpo-version", "same-version-re-release", "other-model-and-version"],
)
def test_a_different_bundle_is_applied_and_the_old_data_kept(
    mounted: dict[str, str], tmp_path, volume, image
) -> None:
    shutil.rmtree(volume)
    _write_data(volume, "old", collections=("phentrieve_a", "mine"), **mounted)
    (volume / "hpo_data.db-wal").write_text("old wal", encoding="utf-8")
    result = _boot(tmp_path)

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"image"}
    assert not (volume / "hpo_data.db-wal").exists()
    (backup,) = _backups(volume)
    assert _origin(backup) == {"old"}
    assert (backup / "hpo_data.db-wal").read_text() == "old wal"
    assert str(backup) in result.stdout


@pytest.mark.parametrize("synced_by", ["this-image", "older-image"])
def test_data_changed_after_a_sync_is_not_replaced_again(
    synced_by: str, tmp_path, volume, image
) -> None:
    """An operator who restores a backup or installs another bundle keeps it."""
    if synced_by == "older-image":  # wrote no marker file
        shutil.copytree(image, volume, dirs_exist_ok=True)
    _boot(tmp_path)
    for name in ("manifest.json", "hpo_data.db"):
        (volume / name).unlink()
    shutil.rmtree(volume / "indexes")
    _write_data(volume / "mine", "mine", model="org/mine")
    for path in (volume / "mine").iterdir():
        path.rename(volume / path.name)
    result = _boot(tmp_path)

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"mine"}

    shutil.rmtree(image)
    _write_data(image, "newer image", hpo_version="v2")
    _boot(tmp_path)
    assert _origin(volume) == {"newer image"}
    assert _origin(_backups(volume)[0]) == {"mine"}


@pytest.mark.parametrize("created_by", ["phentrieve index build", "phentrieve"])
@pytest.mark.parametrize(("hpo_version", "expected"), [("v1", "mine"), ("v0", "image")])
def test_operators_index_is_kept_for_the_same_hpo_version(
    hpo_version: str, expected: str, created_by: str, tmp_path, volume, image
) -> None:
    """Built here, or a published bundle for the model the API is configured to use."""
    shutil.rmtree(volume)
    _write_data(
        volume,
        "mine",
        hpo_version=hpo_version,
        model="org/mine",
        created_by=created_by,
    )
    result = _boot(tmp_path)
    assert _origin(volume) == {expected}
    assert ("keeping it" in result.stdout) == (expected == "mine")


def test_image_with_self_built_index_is_applied(tmp_path, volume, image) -> None:
    """An image built with BUILD_INDEXES=true also says `phentrieve index build`."""
    builder = "phentrieve index build"
    shutil.rmtree(image)
    _write_data(image, "image 1", model="org/a", created_by=builder)
    _boot(tmp_path)
    shutil.rmtree(image)
    _write_data(image, "image 2", model="org/b", created_by=builder)
    _boot(tmp_path)
    assert _origin(volume) == {"image 2"}


def test_second_container_waits_for_a_running_sync(tmp_path, volume, image) -> None:
    flock = shutil.which("flock")
    if flock is None:
        pytest.skip("flock is part of the image (util-linux) but missing here")
    log = tmp_path / "flock-args"
    # -E names the exit code of a timeout, to tell it from other errors
    stub = f'echo "$@" > "{log}"; [ "$1" = -E ] && exit "$2"'
    result = _boot(tmp_path, stubs={"flock": stub})
    assert result.returncode == 1
    assert "Another container is still syncing" in result.stdout
    assert not (volume / "hpo_data.db").exists()

    (tmp_path / "bin" / "flock").unlink()
    # The lock must be released before the server replaces the entrypoint.
    probe = ("bash", "-c", f'{flock} -n "{volume}/.sync.lock" echo LOCK-FREE')
    assert "LOCK-FREE" in _boot(tmp_path, command=probe).stdout


def test_volume_without_lock_support_still_starts(tmp_path, volume, image) -> None:
    """Some network volumes answer flock with "No locks available"."""
    result = _boot(tmp_path, stubs={"flock": "exit 71"})

    assert "API-STARTED" in result.stdout
    assert "continuing without" in result.stdout
    assert _origin(volume) == {"image"}


def test_only_the_cli_starts_without_data(tmp_path, volume) -> None:
    stubs = {"phentrieve": 'echo "CLI $*"'}
    prepare = ("phentrieve", "data", "prepare")
    assert "CLI data prepare" in _boot(tmp_path, stubs, prepare).stdout

    result = _boot(tmp_path)
    assert result.returncode == 1
    assert "API-STARTED" not in result.stdout


def test_bundle_without_indexes_leaves_existing_indexes(
    tmp_path, volume, image
) -> None:
    shutil.rmtree(volume)
    _write_data(volume, "old")
    shutil.rmtree(image / "indexes")
    _boot(tmp_path)

    assert (volume / "hpo_data.db").read_text() == "image"
    assert (volume / "indexes" / "origin").read_text() == "old"


def test_disabled_sync_keeps_the_mounted_data(tmp_path, volume, image) -> None:
    shutil.rmtree(volume)
    _write_data(volume, "old", hpo_version="v0")
    result = _boot(tmp_path, PHENTRIEVE_DATA_SYNC="false")

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"old"}


def test_forced_sync_does_not_pile_up_backups(tmp_path, volume, image) -> None:
    for _ in range(3):
        _boot(tmp_path, PHENTRIEVE_DATA_FORCE_SYNC="true")
    assert _origin(volume) == {"image"}
    assert _backups(volume) == []

    with sqlite3.connect(volume / "indexes" / "chroma.sqlite3") as connection:
        connection.execute("INSERT INTO collections VALUES ('mine')")
    connection.close()
    _boot(tmp_path, PHENTRIEVE_DATA_FORCE_SYNC="true")
    assert len(_backups(volume)) == 1


def test_forced_sync_without_indexes_does_not_pile_up_backups(
    tmp_path, volume, image
) -> None:
    shutil.rmtree(image / "indexes")
    for _ in range(3):
        _boot(tmp_path, PHENTRIEVE_DATA_FORCE_SYNC="true")
    assert _backups(volume) == []

    # The first forced sync replaces other data, and that must be kept.
    (volume / "manifest.json").write_text("{}", encoding="utf-8")
    _boot(tmp_path, PHENTRIEVE_DATA_FORCE_SYNC="true")
    assert len(_backups(volume)) == 1


def test_failed_copy_leaves_the_mounted_data_in_place(tmp_path, volume, image) -> None:
    shutil.rmtree(volume)
    _write_data(volume, "old", hpo_version="v0")
    result = _boot(tmp_path, stubs={"cp": "exit 1"})

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"old"}
    assert _backups(volume) == []


def _break_rename(tmp_path: Path, call: int, fault: str) -> dict[str, str]:
    """Stub python3 so that the *call*th rename of the entrypoint goes wrong."""
    real = shutil.which("python3")
    assert real is not None
    count = tmp_path / "count"
    action = {
        "fails": "exit 1",
        "killed-after": f'{real} "$@"; kill -9 $PPID; exit 1',
    }[fault]
    return {
        "python3": f'case "$*" in *os.rename*) echo x >> "{count}"\n'
        f'  if [ "$(wc -l < "{count}")" -eq {call} ]; then {action}; fi ;;\n'
        f'esac\nexec {real} "$@"'
    }


_PREVIOUS_DATA: dict[str, list[str]] = {
    "empty": [],
    "without-manifest": ["hpo_data.db", "indexes"],
    "with-manifest": ["hpo_data.db", "indexes", "manifest.json"],
}


# At most one probe, three renames into the backup and three into place
@pytest.mark.parametrize("call", range(1, 8))
@pytest.mark.parametrize("fault", ["fails", "killed-after"])
@pytest.mark.parametrize("previous", _PREVIOUS_DATA)
def test_interrupted_swap_never_loses_or_mixes_data(
    previous: str, fault: str, call: int, tmp_path, volume, image
) -> None:
    """Break the Nth rename of the swap, then restart normally."""
    shutil.rmtree(volume)
    _write_data(volume, "old", hpo_version="v0", collections=("mine",))
    old_items = _PREVIOUS_DATA[previous]
    for name in {"hpo_data.db", "indexes", "manifest.json"} - set(old_items):
        path = volume / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()

    first = _boot(tmp_path, stubs=_break_rename(tmp_path, call, fault))
    if "API-STARTED" in first.stdout:
        origins = {
            (volume / "hpo_data.db").read_text(encoding="utf-8"),
            (volume / "indexes" / "origin").read_text(encoding="utf-8"),
        }
        assert origins in ({"old"}, {"image"})
        assert (volume / "manifest.json").exists() == (
            origins == {"image"} or "manifest.json" in old_items
        )
    second = _boot(tmp_path)

    assert "API-STARTED" in second.stdout
    assert _origin(volume) == {"image"}
    if old_items:
        (backup,) = _backups(volume)
        assert sorted(path.name for path in backup.iterdir()) == old_items
        assert (backup / "indexes" / "origin").read_text(encoding="utf-8") == "old"
    else:
        assert _backups(volume) == []
    assert not (volume / ".sync_in_progress").exists()
    assert not (volume / ".sync_staging").exists()


def test_interrupted_sync_is_rolled_back_even_when_sync_is_disabled(
    tmp_path, volume, image
) -> None:
    shutil.rmtree(volume)
    _write_data(volume, "old", hpo_version="v0")
    (volume / "indexes").rename(volume / "store")
    (volume / "indexes").symlink_to("store")  # dangles inside the backup directory
    _boot(tmp_path, stubs=_break_rename(tmp_path, 5, "killed-after"))
    assert not (volume / "indexes").exists()
    result = _boot(tmp_path, PHENTRIEVE_DATA_SYNC="false")

    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"old"}


def test_backup_directory_on_another_filesystem_is_refused(
    tmp_path, volume, image
) -> None:
    """A copy instead of a rename could be cut off and later restored as if complete."""
    other = Path("/dev/shm")  # noqa: S108
    if not other.is_dir() or other.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("no second filesystem")
    shutil.rmtree(volume)
    _write_data(volume, "old", hpo_version="v0")
    with tempfile.TemporaryDirectory(dir=other) as backups:
        (volume / "sync_backups").symlink_to(backups)
        result = _boot(tmp_path)
        assert list(Path(backups).iterdir()) == []

    assert "on the same mount" in result.stdout
    assert "API-STARTED" in result.stdout
    assert _origin(volume) == {"old"}
    assert not (volume / ".sync_probe").exists()
