"""Every `phentrieve` command line in the documentation must exist in the CLI."""

import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import typer

from phentrieve.cli import app

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "AGENTS.md",
    REPO_ROOT / "api" / "README.md",
    REPO_ROOT / "tests" / "data" / "benchmarks" / "README.md",
    *sorted((REPO_ROOT / "docs").rglob("*.md")),
]
COMMAND = re.compile(
    r"^(?:uv run (?:--env-file \S+ )?|docker compose run --rm phentrieve_api |\S+ \S+ \| )?"
    r"phentrieve (?!<)(.+)$"
)


_GLOBAL_FLAGS = {"--show-resolved-config"}


def _documented_commands() -> list[tuple[str, str]]:
    commands = []
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"```(?:bash|sh|shell)\n(.*?)```", text, re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                match = COMMAND.match(line.strip())
                if match:
                    commands.append(
                        (str(path.relative_to(REPO_ROOT)), match.group(1).strip())
                    )
    return commands


def _options(command: Any) -> set[str]:
    known = {"--help"}
    for parameter in command.params:
        known.update(parameter.opts, parameter.secondary_opts)
    return known


def _problem(command_line: str) -> str | None:
    """Say what is wrong with the arguments after `phentrieve`, if anything."""
    words = shlex.split(command_line, comments=True)
    for end in ("|", ">", "&&"):
        if end in words:
            words = words[: words.index(end)]
    command = typer.main.get_command(app)
    context = typer.Context(command)
    while hasattr(command, "get_command") and words:
        if words[0] in _GLOBAL_FLAGS:
            words = words[1:]
            continue
        if words[0].startswith("-"):  # `benchmark llm` is a group that runs itself
            break
        subcommand = command.get_command(context, words[0])
        if subcommand is None:
            return f"no command {words[0]!r}"
        command = subcommand
        words = words[1:]
    for word in words:
        if re.match(r"--?[a-zA-Z]", word) and word.split("=")[0] not in _options(
            command
        ):
            return f"no option {word!r}"
    return None


def test_the_checker_finds_commands_and_mistakes() -> None:
    assert len(_documented_commands()) > 40
    assert _problem("query --num-results 3 'some text'  # comment") is None
    assert _problem("query --no-such-option") == "no option '--no-such-option'"
    assert _problem("--show-resolved-config query 'some text'") is None
    assert _problem("data no-such-command") == "no command 'no-such-command'"
    assert _problem("query --show-resolved-config") is not None


def test_documented_commands_exist() -> None:
    problems = [
        f"{path}: phentrieve {line}: {problem}"
        for path, line in _documented_commands()
        if (problem := _problem(line)) is not None
    ]
    assert problems == []
