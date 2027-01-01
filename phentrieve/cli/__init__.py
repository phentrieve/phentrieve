"""Main CLI entry point for Phentrieve.

This module defines the main Typer application and imports lightweight
subcommands eagerly while lazily loading heavy command groups.
"""

import importlib
import logging
from pathlib import Path
from typing import Annotated

import click
import typer
from typer.core import TyperGroup
from typer.main import get_command

# Set before the imports below read phentrieve.yaml: _check_config_file() and
# 'config validate' report its problems, once.
logging.getLogger("phentrieve.config_file").disabled = True

# ruff: noqa: E402
# Falls back to pyproject.toml when the package metadata is not installed.
from phentrieve import __version__

# Import lightweight command groups eagerly; heavy groups load lazily via _LazyRootGroup
from phentrieve.cli import (
    config_commands,
    query_commands,
)
from phentrieve.cli._profile import apply_profile_callback


class _LazyTyperProxy(click.Group):
    """Proxy command group that loads a Typer app on first real use."""

    def __init__(self, *, import_path: str, help_text: str):
        name = import_path.rsplit(":", 1)[0].rsplit(".", 1)[-1].replace("_commands", "")
        super().__init__(name=name, help=help_text)
        self._import_path = import_path
        self._loaded_command: click.Command | None = None

    def _load(self) -> click.Command:
        if self._loaded_command is None:
            module_path, attr_name = self._import_path.split(":", 1)
            module = importlib.import_module(module_path)
            target = getattr(module, attr_name)
            self._loaded_command = get_command(target)
            if not self._loaded_command.help and self.help:
                self._loaded_command.help = self.help
            self.params = list(self._loaded_command.params)
            self.callback = self._loaded_command.callback
            self.help = self._loaded_command.help or self.help
            self.short_help = self._loaded_command.short_help or self.short_help
            self.epilog = self._loaded_command.epilog or self.epilog
        return self._loaded_command

    def get_params(self, ctx: click.Context) -> list[click.Parameter]:
        self._load()
        return super().get_params(ctx)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        loaded = self._load()
        if isinstance(loaded, click.Group):
            return loaded.get_command(ctx, cmd_name)
        return None

    def list_commands(self, ctx: click.Context) -> list[str]:
        loaded = self._load()
        if isinstance(loaded, click.Group):
            return loaded.list_commands(ctx)
        return []

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: object,
    ) -> click.Context:
        # Delegate to the real Typer group so its own parsing rules apply. Every
        # lazy app must be a group: Typer collapses an app with a single command
        # and no callback into a bare command, which cannot parse its sub-name.
        loaded = self._load()
        return loaded.make_context(info_name, args, parent=parent, **extra)

    def invoke(self, ctx: click.Context) -> object:
        loaded = self._load()
        return loaded.invoke(ctx)


def _check_config_file() -> None:
    """Report problems in phentrieve.yaml and stop if a setting is invalid."""
    from phentrieve.utils import get_config_check, get_config_file_path

    check = get_config_check()
    for message in check.warnings:
        typer.secho(
            f"Warning: {get_config_file_path()}: {message}",
            fg=typer.colors.YELLOW,
            err=True,
        )
    errors = check.errors
    if not errors:
        return
    typer.secho(
        f"Error: invalid configuration in {get_config_file_path()}:",
        fg=typer.colors.RED,
        err=True,
    )
    for message in errors:
        typer.echo(f"  {message}", err=True)
    typer.echo("Check the file with 'phentrieve config validate'.", err=True)
    raise typer.Exit(code=1)


class _LazyRootGroup(TyperGroup):
    """Root Typer group that exposes selected lazy subcommands."""

    _lazy_commands: list[tuple[str, _LazyTyperProxy]] = [
        (
            "data",
            _LazyTyperProxy(
                import_path="phentrieve.cli.data_commands:app",
                help_text="Manage HPO data.",
            ),
        ),
        (
            "disease",
            _LazyTyperProxy(
                import_path="phentrieve.cli.disease_commands:app",
                help_text="Rank rare diseases or genes from HPO profiles or Phenopackets.",
            ),
        ),
        (
            "text",
            _LazyTyperProxy(
                import_path="phentrieve.cli.text_commands:app",
                help_text="Process and analyze research phenotype text.",
            ),
        ),
        (
            "similarity",
            _LazyTyperProxy(
                import_path="phentrieve.cli.similarity_commands:app",
                help_text="Calculate HPO term similarities and related metrics.",
            ),
        ),
        (
            "index",
            _LazyTyperProxy(
                import_path="phentrieve.cli.index_commands:app",
                help_text="Manage vector indexes.",
            ),
        ),
        (
            "benchmark",
            _LazyTyperProxy(
                import_path="phentrieve.cli.benchmark_commands:app",
                help_text="Run and manage benchmarks.",
            ),
        ),
        (
            "mcp",
            _LazyTyperProxy(
                import_path="phentrieve.cli.mcp_commands:app",
                help_text="Model Context Protocol (MCP) server commands.",
            ),
        ),
    ]

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        name, command, rest = super().resolve_command(ctx, args)
        # Help and the `config` group must work with a broken phentrieve.yaml.
        asks_for_help = not set(rest).isdisjoint(ctx.help_option_names)
        if not (ctx.resilient_parsing or asks_for_help or name == "config"):
            _check_config_file()
        return name, command, rest

    def list_commands(self, ctx: click.Context) -> list[str]:
        names = super().list_commands(ctx)
        for name, _command in self._lazy_commands:
            if name not in names:
                names.append(name)
        return names

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        for name, lazy_command in self._lazy_commands:
            if name == cmd_name:
                return lazy_command
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        return None


# Create the main Typer app
app = typer.Typer(
    name="phentrieve",
    cls=_LazyRootGroup,
    help="Phentrieve - AI-powered HPO term mapping using Retrieval-Augmented Generation (RAG)",
    no_args_is_help=True,
    rich_markup_mode="rich",
    add_completion=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _get_hpo_info() -> dict[str, str | int | None]:
    """Load HPO metadata from database for version display.

    Returns:
        Dictionary with version and term_count, or None values if unavailable.
    """
    result: dict[str, str | int | None] = {"version": None, "term_count": None}

    try:
        from phentrieve.config import DEFAULT_HPO_DB_FILENAME
        from phentrieve.data_processing.hpo_database import HPODatabase
        from phentrieve.utils import get_default_data_dir, resolve_data_path

        # Try configured/default data directory first without creating directories
        db_path = (
            resolve_data_path(
                None, "data_dir", get_default_data_dir, ensure_exists=False
            )
            / DEFAULT_HPO_DB_FILENAME
        )
        if not db_path.exists():
            # Fallback to relative path
            db_path = Path.cwd() / "data" / DEFAULT_HPO_DB_FILENAME

        if not db_path.exists():
            return result

        with HPODatabase(db_path) as db:
            result["version"] = db.get_metadata("hpo_version")
            result["term_count"] = db.get_term_count()
    except Exception:  # noqa: S110 - intentional silent fail for version display
        pass

    return result


def version_callback(value: bool):
    """Display version information and exit."""
    if value:
        typer.echo(f"Phentrieve CLI version: {__version__}")

        # Show HPO data info if available
        hpo_info = _get_hpo_info()
        if hpo_info["version"]:
            term_info = (
                f" ({hpo_info['term_count']:,} terms)" if hpo_info["term_count"] else ""
            )
            typer.echo(f"HPO Data: {hpo_info['version']}{term_info}")
        else:
            typer.echo("HPO Data: not loaded (run 'phentrieve data prepare')")

        raise typer.Exit()


@app.callback()
def main_callback(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=version_callback,
            is_eager=True,
            help="Show the application version and exit.",
        ),
    ] = False,
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            "-P",
            envvar="PHENTRIEVE_PROFILE",
            callback=apply_profile_callback,
            is_eager=True,
            help=(
                "Apply a named profile globally. A subcommand-level "
                "--profile wins on conflict."
            ),
        ),
    ] = None,
    show_resolved_config: Annotated[
        bool,
        typer.Option(
            "--show-resolved-config",
            help=(
                "Print the resolved option values (with source labels) to "
                "stderr before running the command. Useful for diagnosing "
                "why a profile or YAML default did not take effect."
            ),
        ),
    ] = False,
):
    """Main callback for Phentrieve CLI - handles global options like --version."""
    ctx.ensure_object(dict)
    if isinstance(ctx.obj, dict):
        ctx.obj["show_resolved_config"] = show_resolved_config


# Register command groups (lazy groups are placeholders swapped by _LazyRootGroup)
app.add_typer(typer.Typer(), name="data", help="Manage HPO data.")
app.add_typer(
    typer.Typer(),
    name="disease",
    help="Rank rare diseases or genes from HPO profiles or Phenopackets.",
)
app.add_typer(typer.Typer(), name="index", help="Manage vector indexes.")
app.add_typer(
    typer.Typer(), name="text", help="Process and analyze research phenotype text."
)
app.add_typer(typer.Typer(), name="benchmark", help="Run and manage benchmarks.")
app.add_typer(
    typer.Typer(),
    name="similarity",
    help="Calculate HPO term similarities and related metrics.",
)
app.add_typer(
    typer.Typer(),
    name="mcp",
    help="Model Context Protocol (MCP) server commands.",
)
app.add_typer(
    config_commands.config_app,
    name="config",
    help="Inspect and validate phentrieve.yaml configuration.",
)

# Main command for query
app.command(name="query")(query_commands.query_hpo)
