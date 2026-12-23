"""Utility functions for the Phentrieve CLI.

This module contains shared utility functions used by the CLI commands.
"""

import sys
from pathlib import Path
from typing import Any

import click
import typer
from typer.core import TyperGroup

RESEARCH_USE_NOTICE = (
    "Research use only: Phentrieve maps text to HPO terms for research, "
    "education, and knowledge discovery. Do not use results for diagnosis, "
    "treatment, triage, or other clinical decision-making."
)


class DefaultCommandGroup(TyperGroup):
    """Group with one command that may still be called without its name.

    ``phentrieve index`` and ``phentrieve similarity`` used to accept only the
    form without the command name (``phentrieve index --model-name M``), so
    scripts rely on it. An option or an HPO ID in the place of the command name
    selects the group's only command.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if (
            args
            and args[0] not in ctx.help_option_names
            and args[0].startswith(("-", "HP:", "HP_", "http://", "https://"))
        ):
            (command_name,) = self.list_commands(ctx)
            typer.secho(
                f"Warning: '{ctx.command_path}' without a command name is "
                f"deprecated; use '{ctx.command_path} {command_name}'.",
                fg=typer.colors.YELLOW,
                err=True,
            )
            args = [command_name, *args]
        return super().parse_args(ctx, args)


def emit_research_use_notice() -> None:
    """Print the research-use limitation to stderr for text-bearing commands."""
    typer.secho(RESEARCH_USE_NOTICE, fg=typer.colors.YELLOW, err=True)


def active_index_dir(collection_name: str) -> Path:
    """Directory in which commands look for a collection by default."""
    from phentrieve.utils import get_default_index_dir, resolve_data_path

    return resolve_data_path(
        None,
        "index_dir",
        lambda: get_default_index_dir(collection_name),
        ensure_exists=False,
    )


def warn_if_index_unused(index_dir: Path, collection_name: str) -> None:
    """Tell the user when a new index is not where commands will look for it."""
    active = active_index_dir(collection_name)
    if active != index_dir.resolve():
        typer.secho(
            f"Warning: this index is in {index_dir}, but commands read indexes from "
            f"{active}. Set PHENTRIEVE_INDEX_DIR or 'index_dir' in phentrieve.yaml "
            f"to {index_dir} to use it.",
            fg=typer.colors.YELLOW,
            err=True,
        )


def resolve_multi_vector(model_name: str, requested: bool | None = None) -> bool:
    """Decide whether to read the multi-vector or the single-vector index.

    An explicit request always wins. Otherwise the configured default applies,
    unless only the other index type is installed for this model: then that one
    is used, with a warning on stderr.
    """
    import sqlite3

    from phentrieve.config import DEFAULT_MULTI_VECTOR
    from phentrieve.utils import generate_collection_name, list_index_collections

    if requested is not None:
        return requested
    single = generate_collection_name(model_name)
    names = {False: single, True: f"{single}_multi"}
    preferred = names[DEFAULT_MULTI_VECTOR]
    try:
        installed = list_index_collections(active_index_dir(preferred))
    except sqlite3.OperationalError:  # locked: let the retriever report it
        return DEFAULT_MULTI_VECTOR
    if preferred in installed or names[not DEFAULT_MULTI_VECTOR] not in installed:
        return DEFAULT_MULTI_VECTOR
    kinds = {False: "single-vector", True: "multi-vector"}
    typer.secho(
        f"Warning: no {kinds[DEFAULT_MULTI_VECTOR]} index for {model_name}; using "
        f"its {kinds[not DEFAULT_MULTI_VECTOR]} index.",
        fg=typer.colors.YELLOW,
        err=True,
    )
    return not DEFAULT_MULTI_VECTOR


def export_phenopacket(
    aggregated_results: list[dict[str, Any]],
    *,
    embedding_model: str | None,
    input_text: str | None,
    include_annotation_sidecar: bool = False,
) -> dict[str, Any]:
    """Build a Phenopacket bundle and list left-out findings on stderr.

    A Phenopacket only holds findings that the patient has or does not have, so
    the exporter leaves out relatives' and unclear findings.
    """
    from phentrieve.phenopackets.utils import export_phenopacket_bundle

    bundle = export_phenopacket_bundle(
        aggregated_results=aggregated_results,
        embedding_model=embedding_model,
        input_text=input_text,
        include_annotation_sidecar=include_annotation_sidecar,
    )
    dropped = bundle.get("dropped_phenotypes") or []
    if dropped:
        listed = ", ".join(f"{item['hpo_id']} ({item['reason']})" for item in dropped)
        typer.secho(
            f"Warning: {len(dropped)} finding(s) are not in the Phenopacket: {listed}",
            fg=typer.colors.YELLOW,
            err=True,
        )
    return bundle


def load_text_from_input(text_arg: str | None, file_arg: Path | None) -> str:
    """Load text from command line argument, file, or stdin.

    Args:
        text_arg: Text provided as a command line argument
        file_arg: Path to a file to read text from

    Returns:
        The loaded text content

    Raises:
        typer.Exit: If no text is provided or if the file does not exist
    """
    raw_text = None

    if text_arg is not None:
        raw_text = text_arg
        if _names_existing_file(text_arg):
            typer.secho(
                f"Warning: analyzing the literal text {text_arg!r}, not the file of "
                "that name. Use --input-file to read the file.",
                fg=typer.colors.YELLOW,
                err=True,
            )
    elif file_arg is not None:
        if not file_arg.exists():
            typer.secho(f"Error: File {file_arg} does not exist.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        with open(file_arg, encoding="utf-8") as f:
            raw_text = f.read()
    else:
        # Read from stdin if available
        if not sys.stdin.isatty():
            raw_text = sys.stdin.read()
        else:
            typer.secho(
                "Error: No text provided. Please provide text as an argument, "
                "via --input-file, or through stdin.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    if not raw_text or not raw_text.strip():
        typer.secho("Error: Empty text provided.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    return raw_text


def _names_existing_file(text: str) -> bool:
    """True if TEXT was probably meant as a file path."""
    if any(char.isspace() for char in text):
        return False
    try:
        return Path(text).is_file()
    except (OSError, ValueError):  # e.g. longer than the file system allows
        return False


def resolve_chunking_pipeline_config(
    chunking_pipeline_config_file: Path | None,
    strategy_arg: str,
    window_size: int | None = None,
    step_size: int | None = None,
    threshold: float | None = None,
    min_segment_length: int | None = None,
) -> list[dict]:
    """
    Resolve the chunking pipeline configuration from a file or a strategy name.

    This is a CLI-specific wrapper around the shared config resolver that converts
    ChunkingConfigError exceptions to typer.Exit for CLI error handling.

    Args:
        chunking_pipeline_config_file: Optional path to a config file
        strategy_arg: Strategy name to use if no config file is provided
        window_size: Window size for sliding window chunker (tokens)
        step_size: Step size for sliding window chunker (tokens)
        threshold: Similarity threshold for sliding window chunker
        min_segment_length: Minimum segment length for sliding window chunker (words)

    Returns:
        List of chunker configurations

    Raises:
        typer.Exit: If the config file does not exist or has an invalid format
    """
    from phentrieve.text_processing.config_resolver import (
        ChunkingConfigError,
        resolve_chunking_config,
    )

    try:
        return resolve_chunking_config(
            strategy_name=strategy_arg,
            config_file=chunking_pipeline_config_file,
            window_size=window_size,
            step_size=step_size,
            threshold=threshold,
            min_segment_length=min_segment_length,
        )
    except ChunkingConfigError as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
