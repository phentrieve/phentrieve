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


def _shell_lines(pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """First group of *pattern* for the matching lines of all shell code blocks."""
    lines = []
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"```(?:bash|sh|shell)\n(.*?)```", text, re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                match = pattern.match(line.strip())
                if match:
                    lines.append(
                        (str(path.relative_to(REPO_ROOT)), match.group(1).strip())
                    )
    return lines


def _documented_commands() -> list[tuple[str, str]]:
    return _shell_lines(COMMAND)


# Checking other types would need the files and profiles that the examples name.
_CHECKED_TYPES = {"choice", "integer", "integer range", "float", "float range"}


def _argument_problem(command: Any, words: list[str]) -> str | None:
    """Parse *words* without running option callbacks, then check fixed value types."""
    context = command.context_class(command, info_name="phentrieve")
    try:
        values, _, _ = command.make_parser(context).parse_args(list(words))
        for parameter in command.params:
            given = values.get(parameter.name)
            for value in given if isinstance(given, list | tuple) else [given]:
                if (
                    isinstance(value, str)
                    and not value.startswith("$")  # shell variable
                    and parameter.type.name in _CHECKED_TYPES
                ):
                    parameter.type.convert(value, parameter, context)
    except Exception as error:
        if not hasattr(error, "format_message"):  # not a usage error
            raise
        return str(error.format_message())
    return None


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
    return _argument_problem(command, words)


def test_the_checker_finds_commands_and_mistakes() -> None:
    assert len(_documented_commands()) > 40
    assert _problem("query --num-results 3 'some text'  # comment") is None
    assert "No such option" in (_problem("query --no-such-option") or "")
    assert "json_lines" in (_problem("text process --output-format csv x") or "")
    assert "integer" in (_problem("query --num-results many x") or "")
    assert "argument" in (_problem("query x --num-results") or "")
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


def test_documented_make_targets_exist() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([\w-]+):", makefile, re.MULTILINE))
    documented = _shell_lines(re.compile(r"make ([a-z][\w-]*)"))
    assert len(documented) > 20
    assert [entry for entry in documented if entry[1] not in targets] == []


def test_api_documentation_urls_include_the_api_prefix() -> None:
    wrong = re.compile(r":\d{4}/(?:docs|redoc)\b")
    sources = [*DOCS, REPO_ROOT / "Makefile", REPO_ROOT / "setup_phentrieve.sh"]
    sources.append(REPO_ROOT / "scripts" / "setup-docker-volumes.sh")
    assert [
        path.name for path in sources if wrong.search(path.read_text(encoding="utf-8"))
    ] == []
