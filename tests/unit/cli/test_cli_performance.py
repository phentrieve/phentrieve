"""CLI commands that need no ML model must not load the heavy dependencies.

Importing torch, sentence-transformers and the like takes many seconds. The tests look at
the imported modules and not at the clock, so they do not depend on the machine's load.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

HEAVY_MODULES = {"chromadb", "sentence_transformers", "spacy", "torch", "transformers"}

_RUN_CLI = f"""
import sys
from phentrieve.cli import app

sys.argv = ["phentrieve", *sys.argv[1:]]
try:
    app()
except SystemExit as exc:
    print("EXIT", exc.code)
imported = {{name.partition(".")[0] for name in sys.modules}}
print("HEAVY", sorted(imported & {HEAVY_MODULES!r}))
"""


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (("--version",), "Phentrieve CLI version"),
        (("--help",), "Commands"),
        (("data", "--help"), "Manage HPO data"),
        (("query", "--help"), "--num-results"),
        (("text", "--help"), "process"),
        (("index", "--help"), "phentrieve index"),
        (("benchmark", "--help"), "run"),
        (("similarity", "--help"), "similarity"),
        (("disease", "--help"), "rank"),
        (("mcp", "--help"), "serve"),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, tuple) else "",
)
def test_command_loads_no_heavy_modules(
    arguments: tuple[str, ...], expected: str
) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _RUN_CLI, *arguments],
        capture_output=True,
        text=True,
        timeout=120.0,  # only against hanging
    )

    assert "EXIT 0" in result.stdout, result.stderr
    assert expected in result.stdout
    assert result.stdout.splitlines()[-1] == "HEAVY []"


def test_installed_command_runs() -> None:
    result = subprocess.run(  # noqa: S603
        [str(Path(sys.executable).with_name("phentrieve")), "--version"],
        capture_output=True,
        text=True,
        timeout=120.0,  # only against hanging
    )
    assert result.returncode == 0, result.stderr
    assert "Phentrieve CLI version" in result.stdout
