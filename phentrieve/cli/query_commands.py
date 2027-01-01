"""Query-related commands for Phentrieve CLI.

This module contains commands for querying HPO terms.
"""

import traceback
from pathlib import Path
from typing import Annotated, Any, cast

import click
import typer

from phentrieve.assertion_vocab import UNKNOWN, is_proband_experiencer
from phentrieve.cli._profile import apply_profile_callback
from phentrieve.cli.utils import (
    emit_research_use_notice,
    export_phenopacket,
    resolve_multi_vector,
)
from phentrieve.config import (
    DEFAULT_AGGREGATION_STRATEGY,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_FORMAT_QUERY,
    DEFAULT_TOP_K,
    MIN_SIMILARITY_THRESHOLD,
    AssertionPreference,
)
from phentrieve.config_schema import QueryOutputFormat
from phentrieve.retrieval.aggregation import AggregationStrategy
from phentrieve.retrieval.output_formatters import (
    format_results_as_json,
    format_results_as_jsonl,
    format_results_as_text,
)


def enrich_query_results_with_details(
    structured_query_results: list[dict[str, Any]],
    data_dir_override: str | None = None,
) -> list[dict[str, Any]]:
    """
    Enrich structured query results with HPO term details (definitions, synonyms).

    Takes structured results from orchestrate_query() and enriches each
    result set's HPO terms with details from the database.

    Args:
        structured_query_results: List of result sets from orchestrate_query()
        data_dir_override: Optional data directory override

    Returns:
        Enriched structured results with definition and synonyms added to each HPO term
    """
    from phentrieve.retrieval.details_enrichment import enrich_results_with_details

    # Enrich each result set's HPO terms
    for result_set in structured_query_results:
        if "results" in result_set and result_set["results"]:
            # Enrich returns new list - replace the old one
            result_set["results"] = enrich_results_with_details(
                result_set["results"], data_dir_override
            )

    return structured_query_results


def _mark_experiencer(
    query_results: list[dict[str, Any]], language: str | None
) -> None:
    """Record whose finding each query segment describes, and warn if not the patient's.

    "Her brother has no seizures" is no statement about the patient, whatever the
    output format.
    """
    from phentrieve.retrieval.api_helpers import detect_query_experiencer

    for result_set in query_results:
        result_set["original_query_experiencer"] = detect_query_experiencer(
            result_set.get("query_text_processed") or "", language
        )
    owners = [result_set["original_query_experiencer"] for result_set in query_results]
    others = [owner for owner in owners if not is_proband_experiencer(owner)]
    if others:
        typer.secho(
            f"Warning: {len(others)} of {len(owners)} query segment(s) are about a "
            "relative, not (only) the patient. Their results are not findings of the "
            "patient."
            + (
                " Query each sentence or person on its own, e.g. with --sentence-mode."
                if UNKNOWN in others
                else ""
            ),
            fg=typer.colors.YELLOW,
            err=True,
        )


def _format_phenopacket(
    query_results: list[dict[str, Any]],
    embedding_model: str | None,
    input_text: str | None,
) -> str:
    """Export the best match of every query segment as a Phenopacket.

    A Phenopacket states what the patient has or does not have, so only the top
    match is exported: the lower ranks are alternative readings of the same
    phrase. Segments whose assertion could not be determined are left out
    instead of being reported as present, and so are segments about a relative.
    """
    aggregated_results: list[dict[str, Any]] = []
    unknown_assertion = 0
    for result_set in query_results:
        matches = result_set.get("results") or []
        if not matches:
            continue
        status = result_set.get("original_query_assertion_status")
        if not status:
            unknown_assertion += 1
            continue
        best = matches[0]
        aggregated_results.append(
            {
                "id": best["hpo_id"],
                "name": best.get("label") or best.get("name"),
                "confidence": best["similarity"],
                "rank": len(aggregated_results) + 1,
                "assertion_status": status,
                "experiencer": result_set.get("original_query_experiencer"),
            }
        )
    if unknown_assertion:
        typer.secho(
            f"Warning: left out {unknown_assertion} result(s) because it could not "
            "be determined whether the finding is present or absent.",
            fg=typer.colors.YELLOW,
            err=True,
        )
    bundle = export_phenopacket(
        aggregated_results, embedding_model=embedding_model, input_text=input_text
    )
    return str(bundle["phenopacket_json"])


def _format_query_results(
    query_results: list[dict[str, Any]],
    output_format: str,
    sentence_mode: bool = False,
    embedding_model: str | None = None,
    input_text: str | None = None,
) -> str:
    """Format query results for display in various output formats.

    This is a general formatting function used in both interactive and
    non-interactive contexts. Supports text, JSON, JSON Lines, and
    Phenopacket v2 JSON output formats.

    Args:
        query_results: Query results to format
        output_format: Output format (text, json, json_lines, phenopacket_v2_json)
        sentence_mode: Whether sentence mode was used
        embedding_model: Name of embedding model used for retrieval
        input_text: Original query text for phenopacket metadata

    Returns:
        Formatted output string
    """
    if not query_results:
        return ""

    if output_format.lower() == "text":
        return format_results_as_text(query_results, sentence_mode=sentence_mode)
    elif output_format.lower() == "json":
        return format_results_as_json(query_results, sentence_mode=sentence_mode)
    elif output_format.lower() == "json_lines":
        return format_results_as_jsonl(query_results)
    elif output_format.lower() == "phenopacket_v2_json":
        return _format_phenopacket(query_results, embedding_model, input_text)
    else:
        return format_results_as_text(query_results, sentence_mode=sentence_mode)


def query_hpo(
    text: Annotated[
        str | None, typer.Argument(help="Clinical text to query for HPO terms")
    ] = None,
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            "-P",
            envvar="PHENTRIEVE_PROFILE",
            help=(
                "Apply a named profile from phentrieve.yaml. "
                "See `phentrieve config list-profiles`."
            ),
            callback=apply_profile_callback,
            is_eager=True,
        ),
    ] = "default",
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            "-i",
            help="Enable interactive mode for continuous querying",
        ),
    ] = False,
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", "-m", help="Model name to use for embeddings"),
    ] = None,
    num_results: Annotated[
        int | None,
        typer.Option(
            "--num-results",
            "-n",
            min=1,
            help="Number of results to display for each query",
        ),
    ] = None,
    similarity_threshold: Annotated[
        float | None,
        typer.Option(
            "--similarity-threshold",
            "-t",
            min=0.0,
            max=1.0,
            help="Minimum similarity threshold for results",
        ),
    ] = None,
    sentence_mode: Annotated[
        bool,
        typer.Option(
            "--sentence-mode",
            "-s",
            help="Process text sentence by sentence (helps with longer texts)",
        ),
    ] = False,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code", help="Trust remote code when loading models"
        ),
    ] = False,
    output_file: Annotated[
        Path | None,
        typer.Option(
            "--output-file",
            "-O",
            help="Path to save query results. If not specified, results are printed to the console.",
            show_default=False,
            writable=True,
            resolve_path=True,
            dir_okay=False,
            file_okay=True,
        ),
    ] = None,
    output_format: Annotated[
        QueryOutputFormat | None,
        typer.Option(
            "--output-format",
            "-F",
            help=(
                "Format for the output. Default is 'text'. phenopacket_v2_json "
                "exports the best match per query (per sentence with "
                "--sentence-mode) and always detects negation."
            ),
            case_sensitive=False,
        ),
    ] = None,
    cpu: Annotated[
        bool, typer.Option("--cpu", help="Force CPU usage even if GPU is available")
    ] = False,
    debug: Annotated[
        bool, typer.Option("--debug", help="Enable debug logging")
    ] = False,
    detect_query_assertion: Annotated[
        bool,
        typer.Option(
            "--detect-query-assertion",
            help=(
                "Detect negation in the query text, and whether it is about a "
                "relative instead of the patient."
            ),
        ),
    ] = False,
    query_assertion_language: Annotated[
        str | None,
        typer.Option(
            "--query-assertion-language",
            help="Language for query assertion detection (e.g., 'en', 'de'). Defaults to auto-detect or 'en'.",
        ),
    ] = None,
    query_assertion_preference: Annotated[
        AssertionPreference,
        typer.Option(
            "--query-assertion-preference",
            help="Assertion detection strategy for the query (dependency, keyword, any_negative).",
        ),
    ] = "dependency",
    include_details: Annotated[
        bool,
        typer.Option(
            "--include-details",
            "-d",
            help="Include HPO term definitions and synonyms in output",
        ),
    ] = False,
    multi_vector: Annotated[
        bool | None,
        typer.Option(
            "--multi-vector/--no-multi-vector",
            help=(
                "Use the multi-vector index with component-level aggregation, or "
                "the single-vector index. Default: multi_vector.enabled in "
                "phentrieve.yaml, or whichever index is installed."
            ),
        ),
    ] = None,
    aggregation_strategy: Annotated[
        str | None,
        typer.Option(
            "--aggregation-strategy",
            "-A",
            help=(
                "Multi-vector aggregation strategy: "
                + ", ".join(
                    s.value
                    for s in AggregationStrategy
                    if s is not AggregationStrategy.CUSTOM
                )
            ),
        ),
    ] = None,
):
    """Query HPO terms with natural language research phenotype descriptions.

    This command allows querying the HPO term index with research phenotype text
    descriptions to find matching HPO terms. It supports various embedding models.

    Results can be printed to the console or saved to a file in various formats:
    - text: Human-readable text output (default)
    - json: Structured JSON output
    - json_lines: JSON Lines format (one JSON object per line)
    """
    from phentrieve.retrieval.query_orchestrator import orchestrate_query
    from phentrieve.utils import setup_logging_cli

    # Set up logging
    setup_logging_cli(debug=debug)
    emit_research_use_notice()

    # Optional: print resolved configuration to stderr for debugging.
    _ctx = click.get_current_context(silent=True)
    if (
        _ctx is not None
        and isinstance(_ctx.obj, dict)
        and _ctx.obj.get("show_resolved_config")
    ):
        from phentrieve.cli._profile import render_resolved_config

        typer.echo(render_resolved_config(_ctx), err=True)

    # Resolve None defaults to fallback constants. Click's eager --profile
    # callback has already populated ctx.default_map (and Click has resolved
    # commandline overrides on top), so a None at this point means no flag,
    # no profile entry, and no YAML supplied a value.
    model_name = model_name if model_name is not None else DEFAULT_MODEL
    num_results = num_results if num_results is not None else DEFAULT_TOP_K
    similarity_threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else MIN_SIMILARITY_THRESHOLD
    )
    multi_vector = resolve_multi_vector(model_name, multi_vector)
    aggregation_strategy = (
        aggregation_strategy
        if aggregation_strategy is not None
        else DEFAULT_AGGREGATION_STRATEGY
    )
    if output_format is None:
        output_format = cast(QueryOutputFormat, DEFAULT_OUTPUT_FORMAT_QUERY)
    if output_format == "phenopacket_v2_json":
        # A Phenopacket marks findings as present or excluded, so "no seizures"
        # must not be exported without looking at the negation.
        detect_query_assertion = True

    # Determine device based on CPU flag
    device_override = "cpu" if cpu else None

    # Custom output function that writes status banners to stderr
    def typer_echo(message):
        typer.echo(message, err=True)

    # Check for interactive mode
    if interactive:
        # Display welcome message for interactive mode
        typer.echo("\n===== Phentrieve HPO RAG Query Tool =====")
        typer.echo("Enter research text to find matching HPO terms.")
        typer.echo("Type 'exit', 'quit', or 'q' to exit the program.\n")

        def set_up_session(*, detect_assertion: bool) -> Any:
            return orchestrate_query(
                interactive_setup=True,
                model_name=model_name,
                trust_remote_code=trust_remote_code,
                device_override=device_override,
                debug=debug,
                output_func=typer_echo,
                detect_query_assertion=detect_assertion,
                query_assertion_language=query_assertion_language,
                query_assertion_preference=query_assertion_preference,
                multi_vector=multi_vector,
                aggregation_strategy=aggregation_strategy,
            )

        # Initialize the retriever once for all queries
        try:
            success = set_up_session(detect_assertion=detect_query_assertion)
        except Exception as e:
            typer.secho(
                f"Error initializing retriever: {e}",
                fg=typer.colors.RED,
                err=True,
            )
            if debug:
                traceback.print_exc()
            raise typer.Exit(code=1) from e

        if not success:
            typer.secho(
                "Failed to initialize retriever or models. Exiting.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)

        # Interactive query loop
        # Track output format for toggling in interactive mode
        interactive_output_format = output_format

        typer.echo("\nCommands:")
        typer.echo("  Type your query and press Enter to search")
        typer.echo("  Type '!t' to toggle between list and phenopacket output")
        typer.echo("  Type 'q' to quit")

        while True:
            try:
                user_input = typer.prompt("\nEnter text (or 'q' to quit)")

                # Handle toggle command
                if user_input.lower() in ["!t", "toggle"]:
                    if interactive_output_format.lower() == "text":
                        if not detect_query_assertion:
                            if not set_up_session(detect_assertion=True):
                                raise RuntimeError(
                                    "could not enable negation detection, which "
                                    "phenopacket output needs"
                                )
                            detect_query_assertion = True
                        interactive_output_format = "phenopacket_v2_json"
                        typer.secho(
                            "Switched to phenopacket output format",
                            fg=typer.colors.CYAN,
                        )
                    elif interactive_output_format.lower() == "phenopacket_v2_json":
                        interactive_output_format = "text"
                        typer.secho(
                            "Switched to list output format", fg=typer.colors.CYAN
                        )
                    else:
                        # If format is json or json_lines, switch to text
                        old_format = interactive_output_format
                        interactive_output_format = "text"
                        typer.secho(
                            f"Switched from {old_format} to list output format",
                            fg=typer.colors.CYAN,
                        )
                    continue

                if user_input.lower() in ["exit", "quit", "q"]:
                    typer.echo("Exiting.")
                    break

                if not user_input.strip():
                    continue

                # For JSON/phenopacket output, we need to be careful not to mix debug output
                # so we'll use a no-op output function
                output_func_to_use = typer_echo
                if interactive_output_format.lower() in [
                    "json",
                    "json_lines",
                    "phenopacket_v2_json",
                ]:

                    def output_func_to_use(x):
                        return None  # No-op function to suppress output during query

                # Process the query
                query_results = orchestrate_query(
                    query_text=user_input,
                    interactive_mode=True,
                    sentence_mode=sentence_mode,
                    num_results=num_results,
                    similarity_threshold=similarity_threshold,
                    debug=debug,
                    output_func=output_func_to_use,
                    detect_query_assertion=detect_query_assertion,
                    query_assertion_language=query_assertion_language,
                    query_assertion_preference=query_assertion_preference,
                )

                # Enrich with details if requested
                if (
                    include_details
                    and query_results
                    and isinstance(query_results, list)
                ):
                    query_results = enrich_query_results_with_details(query_results)

                # Format and display the results
                if query_results and isinstance(query_results, list):
                    if detect_query_assertion:
                        _mark_experiencer(query_results, query_assertion_language)
                    formatted_output = _format_query_results(
                        query_results,
                        interactive_output_format,
                        sentence_mode,
                        embedding_model=model_name,
                        input_text=user_input,
                    )
                    # Print to console
                    typer.echo(formatted_output)
                    typer.secho(
                        f"\nOutput format: {interactive_output_format} - Type '!t' to toggle",
                        fg=typer.colors.CYAN,
                        dim=True,
                    )

            except (EOFError, KeyboardInterrupt, click.Abort):
                # click turns end of input and Ctrl-C at the prompt into Abort
                typer.echo("\nExiting.")
                break
            except Exception as e:
                typer.secho(f"Error: {str(e)}", fg=typer.colors.RED, err=True)
                if debug:
                    traceback.print_exc()

    # Single query mode
    else:
        if text is None or not text.strip():
            typer.secho(
                "Error: Query text is required and must not be empty when not in interactive mode.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)

        # Log multi-vector mode
        if multi_vector:
            typer.secho(
                f"Multi-vector mode enabled (strategy: {aggregation_strategy})",
                fg=typer.colors.CYAN,
                err=True,
            )

        typer.echo(
            f"Querying for HPO terms with input length: {len(text)} characters",
            err=True,
        )

        # Call the orchestrator for a single query
        try:
            all_query_results = orchestrate_query(
                query_text=text,
                model_name=model_name,
                num_results=num_results,
                similarity_threshold=similarity_threshold,
                sentence_mode=sentence_mode,
                trust_remote_code=trust_remote_code,
                device_override=device_override,
                debug=debug,
                output_func=typer_echo,
                detect_query_assertion=detect_query_assertion,
                query_assertion_language=query_assertion_language,
                query_assertion_preference=query_assertion_preference,
                # Multi-vector parameters (Issue #136)
                multi_vector=multi_vector,
                aggregation_strategy=aggregation_strategy,
            )
        except Exception as e:
            typer.secho(
                f"Error processing query: {e}",
                fg=typer.colors.RED,
                err=True,
            )
            if debug:
                traceback.print_exc()
            raise typer.Exit(code=1) from e

        # Check if we have results
        if not all_query_results:
            typer.secho(
                "No results found."
                + (f" {output_file} was not written." if output_file else ""),
                fg=typer.colors.YELLOW,
                err=True,
            )
            return

        # Enrich with details if requested
        if include_details and isinstance(all_query_results, list):
            all_query_results = enrich_query_results_with_details(all_query_results)

        # Format the results based on the selected output format
        formatted_output = ""
        if all_query_results and isinstance(all_query_results, list):
            if detect_query_assertion:
                _mark_experiencer(all_query_results, query_assertion_language)
            formatted_output = _format_query_results(
                all_query_results,
                output_format,
                sentence_mode,
                embedding_model=model_name,
            )

        # Output the results (to file or console)
        if output_file:
            try:
                # Ensure parent directory exists
                output_file.parent.mkdir(parents=True, exist_ok=True)

                # Write the formatted output to the file
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(formatted_output)

                typer.secho(
                    f"Results saved to {output_file}",
                    fg=typer.colors.GREEN,
                    err=True,
                )
            except Exception as e:
                typer.secho(
                    f"Error writing to file: {str(e)}",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(code=1)
        else:
            # Print to console
            typer.echo(formatted_output)

        # Display summary
        if all_query_results:
            typer.secho(
                "\nQuery processing completed successfully!",
                fg=typer.colors.GREEN,
                err=True,
            )
