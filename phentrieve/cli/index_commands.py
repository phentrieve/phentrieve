"""Index-related commands for Phentrieve CLI.

This module contains commands for managing vector indexes.
"""

import sqlite3
from typing import Annotated

import typer

from phentrieve.cli.utils import DefaultCommandGroup, warn_if_index_unused
from phentrieve.config import BENCHMARK_MODELS, DEFAULT_MODEL, DEFAULT_MULTI_VECTOR

# Create the Typer app for this command group
app = typer.Typer(cls=DefaultCommandGroup, no_args_is_help=True)


@app.callback()
def _index_callback() -> None:
    """Manage vector indexes."""


def _normalize_index_roots(raw_roots: list[str] | None) -> list[str] | None:
    """Normalize and validate repeatable or comma-separated --index-roots CLI values."""
    if not raw_roots:
        return None
    from phentrieve.ontology_profiles import _normalize_roots

    parts = [
        part.strip() for entry in raw_roots for part in entry.split(",") if part.strip()
    ]
    if not parts:
        return None
    try:
        return sorted(_normalize_roots(parts))
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="'--index-roots'") from exc


def _record_index(
    model_names: list[str],
    multi_vector: bool,
    index_dir_option: str | None,
    data_dir_option: str | None,
) -> None:
    """Write manifest.json for a new index and warn if commands will not find it."""
    from phentrieve.data_processing.bundle_packager import write_local_manifest
    from phentrieve.utils import (
        generate_collection_name,
        get_default_data_dir,
        get_default_index_dir,
        resolve_data_path,
    )

    data_dir = resolve_data_path(
        data_dir_option, "data_dir", get_default_data_dir, ensure_exists=False
    )
    index_dir = resolve_data_path(
        index_dir_option, "index_dir", get_default_index_dir, ensure_exists=False
    )
    suffix = "_multi" if multi_vector else ""
    collections = [f"{generate_collection_name(name)}{suffix}" for name in model_names]
    warn_if_index_unused(index_dir, collections[0])
    try:
        for collection in collections:
            if write_local_manifest(data_dir, index_dir, collection) is not None:
                break
    except (OSError, ValueError, sqlite3.Error) as error:
        # The index itself is complete and usable
        typer.secho(
            f"Warning: could not write {data_dir / 'manifest.json'}: {error}",
            fg=typer.colors.YELLOW,
            err=True,
        )


@app.command("build")
def build_index(
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", help="Model name to use for embeddings"),
    ] = None,
    all_models: Annotated[
        bool, typer.Option("--all-models", help="Run for all benchmark models")
    ] = False,
    recreate: Annotated[
        bool, typer.Option("--recreate", help="Recreate index even if it exists")
    ] = False,
    batch_size: Annotated[
        int, typer.Option("--batch-size", help="Batch size for indexing")
    ] = 100,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code", help="Trust remote code when loading models"
        ),
    ] = False,
    cpu: Annotated[
        bool, typer.Option("--cpu", help="Force CPU usage even if GPU is available")
    ] = False,
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
    multi_vector: Annotated[
        bool,
        typer.Option(
            "--multi-vector/--no-multi-vector",
            help=(
                "Build a multi-vector index (separate vectors for label, synonyms, "
                "definition) or a single-vector index. The default is the index "
                "type that 'query' and 'text' read (multi_vector.enabled in "
                "phentrieve.yaml)."
            ),
        ),
    ] = DEFAULT_MULTI_VECTOR,
    index_dir: Annotated[
        str | None,
        typer.Option(
            "--index-dir",
            help="Custom directory for storing the vector index (overrides config)",
        ),
    ] = None,
    data_dir: Annotated[
        str | None,
        typer.Option(
            "--data-dir",
            help="Custom directory containing HPO data (overrides config)",
        ),
    ] = None,
    index_roots: Annotated[
        list[str] | None,
        typer.Option(
            "--index-roots",
            help=(
                "Optional HPO root CURIE(s) to restrict indexing (repeatable or "
                "comma-separated, e.g. --index-roots HP:0000118,HP:0012823). "
                "Omit to index all active HPO terms."
            ),
        ),
    ] = None,
):
    """Build vector index for HPO terms.

    This command creates a ChromaDB vector index from HPO term data
    using the specified embedding model. The index can be later used
    for semantic search of HPO terms.

    By default this is a multi-vector index, with separate embeddings for each
    component (label, synonyms, definition) enabling fine-grained retrieval
    with configurable aggregation strategies. Use --no-multi-vector for a
    smaller single-vector index.
    """
    from phentrieve.indexing.chromadb_orchestrator import orchestrate_index_building
    from phentrieve.utils import setup_logging_cli

    setup_logging_cli(debug=debug)

    # Determine device based on CPU flag
    device_override = "cpu" if cpu else None
    normalized_index_roots = _normalize_index_roots(index_roots)

    index_type_str = "multi-vector" if multi_vector else "single-vector"
    typer.echo(f"Starting {index_type_str} index building process")

    if normalized_index_roots is not None:
        success = orchestrate_index_building(
            model_name_arg=model_name,
            all_models=all_models,
            batch_size=batch_size,
            trust_remote_code=trust_remote_code,
            device_override=device_override,
            recreate=recreate,
            debug=debug,
            multi_vector=multi_vector,
            index_dir_override=index_dir,
            data_dir_override=data_dir,
            index_roots=normalized_index_roots,
        )
    else:
        success = orchestrate_index_building(
            model_name_arg=model_name,
            all_models=all_models,
            batch_size=batch_size,
            trust_remote_code=trust_remote_code,
            device_override=device_override,
            recreate=recreate,
            debug=debug,
            multi_vector=multi_vector,
            index_dir_override=index_dir,
            data_dir_override=data_dir,
        )

    if success:
        _record_index(
            BENCHMARK_MODELS if all_models else [model_name or DEFAULT_MODEL],
            multi_vector,
            index_dir,
            data_dir,
        )
        typer.secho("Index building completed successfully!", fg=typer.colors.GREEN)
    else:
        typer.secho(
            "Index building failed for one or more models.", fg=typer.colors.RED
        )
        raise typer.Exit(code=1)
