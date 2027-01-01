"""Data-related commands for Phentrieve CLI.

This module contains commands for managing HPO data:
- prepare: Download and prepare HPO data locally
- download: Download pre-built data bundles from GitHub Releases
- bundle: Create and manage data bundles
- status: Show current data installation status
"""

from pathlib import Path
from typing import Annotated

import typer

from phentrieve.cli.utils import warn_if_index_unused
from phentrieve.config import DEFAULT_MULTI_VECTOR

# Create the Typer app for this command group
app = typer.Typer()


@app.command("prepare")
def prepare_hpo_data(
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Force update even if files exist")
    ] = False,
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Custom directory for HPO data storage"),
    ] = None,
    include_obsolete: Annotated[
        bool,
        typer.Option(
            "--include-obsolete",
            help="Include obsolete HPO terms (for analysis). Default: filter out.",
        ),
    ] = False,
    hpo_version: Annotated[
        str | None,
        typer.Option(
            "--hpo-version",
            help=(
                "HPO version to prepare (e.g., 'v2025-11-24' or 'latest'). Default: "
                "use an existing hp.json, else download the version configured in "
                "phentrieve.yaml (latest if none)."
            ),
        ),
    ] = None,
    hpo_sha256: Annotated[
        str | None,
        typer.Option(
            "--hpo-sha256",
            help="Expected SHA-256 for hp.json. Required for a reproducible source pin.",
        ),
    ] = None,
):
    """Prepare HPO data for indexing.

    Downloads the HPO ontology data, extracts terms, and precomputes
    graph properties needed for similarity calculations.

    An hp.json that is already in the data directory is used without network
    access. Use --hpo-version to switch to another version (e.g., --hpo-version
    v2025-11-24 or latest), or --force to download again.
    Use --hpo-sha256 with a pinned version to verify the source artifact.

    By default, obsolete HPO terms are filtered out to prevent retrieval
    errors (Issue #133). Use --include-obsolete for analysis purposes.
    """
    from phentrieve.data_processing.hpo_parser import orchestrate_hpo_preparation
    from phentrieve.utils import setup_logging_cli

    setup_logging_cli(debug=debug)

    version_msg = f" (version: {hpo_version})" if hpo_version else ""
    typer.echo(f"Starting HPO data preparation{version_msg}...")
    if include_obsolete:
        typer.echo("Note: Including obsolete terms (--include-obsolete flag set)")

    success = orchestrate_hpo_preparation(
        debug=debug,
        force_update=force,
        data_dir_override=data_dir,
        include_obsolete=include_obsolete,
        hpo_version=hpo_version,
        expected_sha256=hpo_sha256,
    )

    if success:
        typer.secho(
            "HPO data preparation completed successfully!", fg=typer.colors.GREEN
        )
        _refresh_manifest(data_dir)
    else:
        typer.secho("HPO data preparation failed.", fg=typer.colors.RED)
        raise typer.Exit(code=1)


def _refresh_manifest(data_dir: str | None) -> None:
    """Keep an existing manifest.json true after the database was rebuilt."""
    from phentrieve.data_processing.bundle_packager import refresh_manifest_database
    from phentrieve.utils import get_default_data_dir, resolve_data_path

    target_dir = resolve_data_path(data_dir, "data_dir", get_default_data_dir)
    try:
        index_is_current = refresh_manifest_database(target_dir)
    except (OSError, ValueError) as error:
        typer.secho(
            f"Warning: could not update manifest.json: {error}",
            fg=typer.colors.YELLOW,
            err=True,
        )
        return
    if not index_is_current:
        typer.secho(
            "Warning: the vector index was built for another HPO release. Rebuild it "
            "with 'phentrieve index build --recreate'.",
            fg=typer.colors.YELLOW,
            err=True,
        )


@app.command("prepare-diseases")
def prepare_disease_index(
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download the sources and rebuild the index"),
    ] = False,
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Custom directory for HPO data storage"),
    ] = None,
    hpo_version: Annotated[
        str | None,
        typer.Option(
            "--hpo-version",
            help="HPO release for the annotation files (e.g. 'v2026-09-01'). Default: latest.",
        ),
    ] = None,
    mondo_version: Annotated[
        str | None,
        typer.Option(
            "--mondo-version",
            help="MONDO release for OMIM-ORPHA equivalence (e.g. 'v2026-09-01'). Default: latest.",
        ),
    ] = None,
    no_orpha_merge: Annotated[
        bool,
        typer.Option(
            "--no-orpha-merge",
            help="Do not merge ORPHA annotations into OMIM diseases (reference scoring only).",
        ),
    ] = False,
):
    """Build the local disease index used for disease and gene ranking.

    Downloads phenotype.hpoa, genes_to_phenotype.txt and hp.json from an HPO
    release plus mondo.obo from a MONDO release, records their SHA-256, and
    writes <data-dir>/disease_index/. Research use only.
    """
    from phentrieve.config import HPO_BASE_URL
    from phentrieve.data_processing.hpo_parser import resolve_hpo_version
    from phentrieve.disease_matching.index import (
        default_index_dir,
        index_is_valid,
        read_index_info,
    )
    from phentrieve.disease_matching.index_builder import (
        BUILDER_VERSION,
        build_index,
        fetch_sources,
        resolve_mondo_version,
    )
    from phentrieve.utils import setup_logging_cli

    setup_logging_cli(debug=debug)
    index_dir = default_index_dir(data_dir)
    want_merge = not no_orpha_merge
    # An incomplete or damaged index (interrupted save) is rebuilt without --force.
    if index_is_valid(index_dir) and not force:
        built = read_index_info(index_dir) or {}
        stale = [
            f"{name} {built.get(key)} -> {wanted}"
            for name, key, wanted in (
                ("HPO", "hpo_version", hpo_version),
                ("MONDO", "mondo_version", mondo_version),
            )
            # "latest" is not a pin: keep the existing index
            if wanted and wanted.lower() != "latest" and built.get(key) != wanted
        ]
        if built.get("builder_version") != BUILDER_VERSION:
            stale.append(f"builder {built.get('builder_version')} -> {BUILDER_VERSION}")
        if built.get("merge_orpha") != want_merge:
            stale.append(f"merge_orpha {built.get('merge_orpha')} -> {want_merge}")
        if not stale:
            typer.echo(
                f"Disease index already present in {index_dir} (use --force to rebuild)."
            )
            return
        typer.echo(f"Disease index settings differ ({', '.join(stale)}); rebuilding.")
    try:
        hpo_tag = resolve_hpo_version(hpo_version)
        mondo_tag = resolve_mondo_version(mondo_version)
        typer.echo(f"Fetching sources: HPO {hpo_tag}, MONDO {mondo_tag}...")
        sources = fetch_sources(
            index_dir / "sources", hpo_tag, mondo_tag, HPO_BASE_URL, force=force
        )
        files = sources["files"]
        typer.echo("Building disease index...")
        index = build_index(
            Path(files["hp.json"]["path"]),
            Path(files["phenotype.hpoa"]["path"]),
            Path(files["genes_to_phenotype.txt"]["path"]),
            Path(files["mondo.obo"]["path"]),
            merge_orpha=not no_orpha_merge,
            meta={
                "hpo_version": hpo_tag,
                "mondo_version": mondo_tag,
                "sources": {
                    name: {"url": f["url"], "sha256": f["sha256"]}
                    for name, f in files.items()
                },
            },
        )
        index.save(index_dir)
    except Exception as error:  # noqa: BLE001 - report any failure as a CLI error
        typer.secho(f"Disease index preparation failed: {error}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from error
    meta = index.meta
    typer.secho(
        f"Disease index ready in {index_dir}: {meta['n_diseases']} diseases, "
        f"{meta['n_genes']} genes, {meta['n_omim_enriched']} OMIM diseases enriched from ORPHA.",
        fg=typer.colors.GREEN,
    )


@app.command("download")
def download_bundle(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model name or slug (e.g., 'biolord', 'FremyCompany/BioLORD-2023-M')",
        ),
    ] = "biolord",
    hpo_version: Annotated[
        str | None,
        typer.Option("--hpo-version", help="Specific HPO version (default: latest)"),
    ] = None,
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Custom directory for data installation"),
    ] = None,
    skip_verify: Annotated[
        bool,
        typer.Option("--skip-verify", help="Skip checksum verification"),
    ] = False,
    multi_vector: Annotated[
        bool | None,
        typer.Option(
            "--multi-vector/--no-multi-vector",
            help=(
                "Download a multi-vector or a single-vector bundle. Default: the "
                "index type that 'query' and 'text' read, or whichever is published."
            ),
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Install even if other vector indexes in the data directory are deleted",
        ),
    ] = False,
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
):
    """Download pre-built HPO data bundle from GitHub Releases.

    Pre-built bundles contain the HPO database and pre-computed vector indexes
    for faster setup (Issue #117). A bundle replaces the whole indexes directory;
    if that would delete the index of another model, --force is required.

    Available models: biolord (default), bge-m3, labse, and others.

    Examples:
        phentrieve data download --model biolord
        phentrieve data download --model bge-m3 --hpo-version v2025-11-24
    """
    from phentrieve.data_processing.bundle_downloader import (
        download_and_extract_bundle,
        find_bundle,
    )
    from phentrieve.data_processing.bundle_manifest import BundleInstallError
    from phentrieve.utils import (
        generate_collection_name,
        get_default_data_dir,
        setup_logging_cli,
    )

    setup_logging_cli(debug=debug)

    typer.echo(
        f"Searching for bundle: model={model}, hpo_version={hpo_version or 'latest'}..."
    )

    # Find bundle first to show info
    bundle = None
    for candidate in (
        (DEFAULT_MULTI_VECTOR, not DEFAULT_MULTI_VECTOR)
        if multi_vector is None
        else (multi_vector,)
    ):
        bundle = find_bundle(
            model_name=model,
            hpo_version=hpo_version,
            multi_vector=candidate,
        )
        if bundle:
            multi_vector = candidate
            break
    if not bundle:
        typer.secho(
            "No matching bundle found. Try 'phentrieve data list-bundles' to see available bundles.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Found: {bundle.name} ({bundle.size / 1024 / 1024:.1f} MB)")

    # Progress callback for download
    def progress_callback(downloaded: int, total: int) -> None:
        percent = (downloaded / total) * 100 if total > 0 else 0
        typer.echo(f"\rDownloading: {percent:.1f}%", nl=False)

    target_dir = Path(data_dir) if data_dir else None

    typer.echo("Starting download...")
    try:
        manifest = download_and_extract_bundle(
            model_name=model,
            hpo_version=hpo_version,
            target_data_dir=target_dir,
            verify_checksums=not skip_verify,
            progress_callback=progress_callback,
            multi_vector=bool(multi_vector),
            force=force,
        )
    except BundleInstallError as error:
        typer.secho(f"\nError: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("")  # Newline after progress

    if manifest:
        typer.secho(
            f"✓ Successfully installed HPO {manifest.hpo_version} "
            f"({manifest.active_terms} active terms)",
            fg=typer.colors.GREEN,
        )
        if manifest.model:
            typer.echo(f"  Model: {manifest.model.name}")
            collection = generate_collection_name(manifest.model.name)
            warn_if_index_unused(
                (target_dir or get_default_data_dir()) / "indexes",
                f"{collection}_multi" if manifest.model.multi_vector else collection,
            )
    else:
        typer.secho("Download failed.", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@app.command("list-bundles")
def list_bundles(
    include_prereleases: Annotated[
        bool,
        typer.Option("--prereleases", help="Include pre-release versions"),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum releases to list"),
    ] = 5,
):
    """List available pre-built data bundles from GitHub Releases.

    Shows available bundles with their HPO versions and model types.
    """
    from phentrieve.data_processing.bundle_downloader import list_available_releases

    typer.echo("Fetching available bundles from GitHub Releases...\n")

    releases = list_available_releases(
        include_prereleases=include_prereleases,
        limit=limit,
    )

    if not releases:
        typer.secho("No releases found with data bundles.", fg=typer.colors.YELLOW)
        typer.echo("\nTo build bundles locally:")
        typer.echo("  phentrieve data prepare")
        typer.echo(
            "  phentrieve index build --model-name 'FremyCompany/BioLORD-2023-M'"
        )
        typer.echo(
            "  phentrieve data bundle create --model 'FremyCompany/BioLORD-2023-M'"
        )
        return

    for release in releases:
        typer.secho(f"\n{release.tag_name}", fg=typer.colors.CYAN, bold=True)
        typer.echo(f"  Published: {release.published_at[:10]}")

        for bundle in release.bundles:
            size_mb = bundle.size / 1024 / 1024
            typer.echo(
                f"  • {bundle.model_slug or 'unknown'}: "
                f"{bundle.name} ({size_mb:.1f} MB)"
            )


@app.command("status")
def data_status(
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Data directory to check"),
    ] = None,
):
    """Show current data installation status.

    Displays information about installed HPO data and bundles.
    """
    import sqlite3

    from phentrieve.config import DEFAULT_HPO_DB_FILENAME, DEFAULT_MODEL
    from phentrieve.data_processing.bundle_downloader import (
        check_for_updates,
        get_installed_bundle_info,
    )
    from phentrieve.utils import (
        generate_collection_name,
        get_active_index_dir,
        get_default_data_dir,
        list_index_collections,
        select_installed_index_type,
    )

    target_dir = Path(data_dir) if data_dir else get_default_data_dir()

    typer.secho("Data Status", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Data directory: {target_dir}")
    typer.echo("")

    # Check for database
    db_path = target_dir / DEFAULT_HPO_DB_FILENAME
    if db_path.exists():
        db_size = db_path.stat().st_size / 1024 / 1024
        typer.secho(
            f"✓ Database: {db_path.name} ({db_size:.1f} MB)", fg=typer.colors.GREEN
        )
    else:
        typer.secho("✗ Database: Not found", fg=typer.colors.RED)

    # Check for indexes
    collection_name = generate_collection_name(DEFAULT_MODEL)
    if select_installed_index_type(DEFAULT_MODEL, DEFAULT_MULTI_VECTOR):
        collection_name = f"{collection_name}_multi"
    index_dir = (
        target_dir / "indexes" if data_dir else get_active_index_dir(collection_name)
    )
    typer.echo(f"Index directory: {index_dir}")
    try:
        indexes = sorted(list_index_collections(index_dir))
    except sqlite3.OperationalError as error:
        typer.secho(f"✗ Indexes: {error}", fg=typer.colors.RED)
        indexes = []
    if indexes:
        typer.secho(f"✓ Indexes: {len(indexes)} found", fg=typer.colors.GREEN)
        for name in indexes:
            typer.echo(f"    • {name}")
    else:
        typer.secho("○ Indexes: None built", fg=typer.colors.YELLOW)

    # Check manifest
    manifest = get_installed_bundle_info(target_dir)
    if manifest:
        typer.echo("")
        typer.secho("Bundle Info:", fg=typer.colors.CYAN)
        typer.echo(f"  HPO Version: {manifest.hpo_version}")
        typer.echo(f"  Active Terms: {manifest.active_terms}")
        typer.echo(f"  Created: {manifest.created_at[:10]}")
        if manifest.model:
            typer.echo(f"  Model: {manifest.model.name}")

        # Check for updates
        update_available, message = check_for_updates(target_dir)
        if update_available:
            typer.secho(f"\n↑ {message}", fg=typer.colors.YELLOW)


# Bundle subcommand group
bundle_app = typer.Typer(help="Create and manage data bundles")
app.add_typer(bundle_app, name="bundle")


@bundle_app.command("create")
def create_bundle_cmd(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model name for index bundle (e.g., 'FremyCompany/BioLORD-2023-M')",
        ),
    ],
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", "-o", help="Output directory for bundle"),
    ] = "./dist",
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Source data directory"),
    ] = None,
    include_hp_json: Annotated[
        bool,
        typer.Option("--include-hp-json", help="Include original hp.json file"),
    ] = False,
    multi_vector: Annotated[
        bool,
        typer.Option(
            "--multi-vector/--no-multi-vector",
            help=(
                "Bundle the multi-vector index (separate vectors for label, "
                "synonyms, definition) or the single-vector index"
            ),
        ),
    ] = DEFAULT_MULTI_VECTOR,
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
):
    """Create a data bundle for distribution.

    Creates a tar.gz bundle containing the HPO database and pre-computed
    vector index of a specific embedding model. Indexes of other models are
    left out.

    Examples:
        phentrieve data bundle create --model 'FremyCompany/BioLORD-2023-M'
        phentrieve data bundle create -m 'BAAI/bge-m3' --no-multi-vector
        phentrieve data bundle create -m 'BAAI/bge-m3' -o ./my-bundles
    """
    from chromadb.errors import NotFoundError

    from phentrieve.data_processing.bundle_packager import create_bundle
    from phentrieve.utils import setup_logging_cli

    setup_logging_cli(debug=debug)

    output_path = Path(output_dir)
    source_dir = Path(data_dir) if data_dir else None

    index_type = "multi-vector" if multi_vector else "single-vector"
    typer.echo(f"Creating {index_type} bundle for model {model}...")

    try:
        bundle_path = create_bundle(
            output_dir=output_path,
            model_name=model,
            data_dir=source_dir,
            include_hpo_json=include_hp_json,
            multi_vector=multi_vector,
        )

        bundle_size = bundle_path.stat().st_size / 1024 / 1024
        typer.secho(
            f"✓ Created bundle: {bundle_path} ({bundle_size:.1f} MB)",
            fg=typer.colors.GREEN,
        )

    except FileNotFoundError as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED)
        typer.echo("\nMake sure to run 'phentrieve data prepare' first.")
        raise typer.Exit(code=1)
    except NotFoundError as e:
        typer.secho(
            f"Error: no {index_type} index for {model}. Build it with 'phentrieve "
            f"index build --model-name {model}"
            f"{'' if multi_vector else ' --no-multi-vector'}'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from e
    except ValueError as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@bundle_app.command("list")
def list_local_bundles(
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Data directory to check"),
    ] = None,
):
    """List bundles that can be created from local data.

    Shows which embedding models have indexes ready for bundling.
    """
    from phentrieve.data_processing.bundle_packager import list_available_bundles

    source_dir = Path(data_dir) if data_dir else None

    typer.secho("Available Bundles", fg=typer.colors.CYAN, bold=True)
    typer.echo("")

    bundles = list_available_bundles(data_dir=source_dir)

    for bundle in bundles:
        status = bundle["status"]
        model_slug = bundle["model_slug"]
        model_name = bundle["model_name"]
        index_type = "multi-vector" if bundle["multi_vector"] else "single-vector"

        if status == "ready":
            typer.secho(f"✓ {model_slug} ({index_type})", fg=typer.colors.GREEN)
            typer.echo(f"    {model_name}")
        elif status == "missing_db":
            typer.secho(f"✗ {model_slug}", fg=typer.colors.RED)
            typer.echo(f"    {model_name}")
            typer.echo("    Missing: Run 'phentrieve data prepare'")
        else:
            typer.secho(f"○ {model_slug}", fg=typer.colors.YELLOW)
            typer.echo(f"    {model_name}")
            typer.echo(
                f"    Missing: Run 'phentrieve index build --model-name \"{model_name}\"'"
            )
