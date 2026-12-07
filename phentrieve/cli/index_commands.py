"""Index-related commands for Phentrieve CLI.

This module contains commands for managing vector indexes.
"""

from typing import Annotated, Any

import typer

# Create the Typer app for this command group
app = typer.Typer()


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


def _normalize_translation_languages(raw_languages: str | None) -> list[str] | None:
    """Normalize and validate comma-separated --translation-languages CLI values."""
    if not raw_languages:
        return None
    parts = [part.strip().lower() for part in raw_languages.split(",") if part.strip()]
    if not parts:
        return None
    from phentrieve.data_processing.babelon_loader import _validate_language

    try:
        validated: list[str] = []
        seen: set[str] = set()
        for lang in parts:
            valid = _validate_language(lang)
            if valid not in seen:
                seen.add(valid)
                validated.append(valid)
        return validated
    except ValueError as exc:
        raise typer.BadParameter(
            str(exc), param_hint="'--translation-languages'"
        ) from exc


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
            "--multi-vector",
            help="Build multi-vector index (separate vectors for label, synonyms, definition)",
        ),
    ] = False,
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
    translations_dir: Annotated[
        str | None,
        typer.Option(
            "--translations-dir",
            help=(
                "Optional directory containing HPO Babelon translation TSVs to "
                "index as localized synonyms (used with --multi-vector)"
            ),
        ),
    ] = None,
    translation_languages: Annotated[
        str | None,
        typer.Option(
            "--translation-languages",
            help=(
                "Optional comma-separated ISO 639 language codes to load from "
                "--translations-dir (e.g. 'de,fr,es,nl')"
            ),
        ),
    ] = None,
):
    """Build vector index for HPO terms.

    This command creates a ChromaDB vector index from HPO term data
    using the specified embedding model. The index can be later used
    for semantic search of HPO terms.

    Use --multi-vector to create an index with separate embeddings for each
    component (label, synonyms, definition) enabling fine-grained retrieval
    with configurable aggregation strategies.
    """
    from phentrieve.indexing.chromadb_orchestrator import orchestrate_index_building
    from phentrieve.utils import setup_logging_cli

    setup_logging_cli(debug=debug)

    # Determine device based on CPU flag
    device_override = "cpu" if cpu else None
    normalized_index_roots = _normalize_index_roots(index_roots)
    normalized_translation_languages = _normalize_translation_languages(
        translation_languages
    )
    if normalized_translation_languages is not None and not translations_dir:
        raise typer.BadParameter(
            "--translation-languages requires --translations-dir",
            param_hint="'--translation-languages'",
        )

    index_type_str = "multi-vector" if multi_vector else "single-vector"
    typer.echo(f"Starting {index_type_str} index building process")

    orchestrate_kwargs: dict[str, Any] = {
        "model_name_arg": model_name,
        "all_models": all_models,
        "batch_size": batch_size,
        "trust_remote_code": trust_remote_code,
        "device_override": device_override,
        "recreate": recreate,
        "debug": debug,
        "multi_vector": multi_vector,
        "index_dir_override": index_dir,
        "data_dir_override": data_dir,
    }
    if normalized_index_roots is not None:
        orchestrate_kwargs["index_roots"] = normalized_index_roots
    if translations_dir is not None:
        orchestrate_kwargs["translations_dir"] = translations_dir
    if normalized_translation_languages is not None:
        orchestrate_kwargs["translation_languages"] = normalized_translation_languages

    success = orchestrate_index_building(**orchestrate_kwargs)

    if success:
        typer.secho("Index building completed successfully!", fg=typer.colors.GREEN)
    else:
        typer.secho(
            "Index building failed for one or more models.", fg=typer.colors.RED
        )
        raise typer.Exit(code=1)
