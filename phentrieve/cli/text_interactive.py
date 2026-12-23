"""Interactive text processing mode for Phentrieve CLI.

This module contains the interactive text mode command for real-time
HPO term extraction with rich formatting and visualization.
"""

import logging
import time
import traceback
from typing import Annotated, Any

import click
import typer

from phentrieve.assertion_vocab import (
    AFFIRMED,
    FAMILY_HISTORY,
    OTHER_PERSON,
    PROBAND,
    UNKNOWN,
    canonicalize_assertion,
    is_excluded,
    parse_experiencer,
)
from phentrieve.cli._profile import apply_profile_callback
from phentrieve.cli.utils import (
    export_phenopacket,
    resolve_chunking_pipeline_config,
    resolve_multi_vector,
)
from phentrieve.config import (
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_LANGUAGE,
    DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
)
from phentrieve.phenopackets.utils import findings_for_export
from phentrieve.retrieval.dense_retriever import DenseRetriever
from phentrieve.text_processing.config_resolver import needs_semantic_model
from phentrieve.text_processing.full_text_service import run_full_text_service
from phentrieve.text_processing.pipeline import TextProcessingPipeline
from phentrieve.utils import resolve_language, setup_logging_cli

logger = logging.getLogger(__name__)


def _finding_note(chunk: dict[str, Any], match: dict[str, Any]) -> str:
    """Rich markup that says how a match differs from "present in the patient"."""
    status = canonicalize_assertion(
        match.get("assertion_status") or chunk.get("status")
    )
    details = chunk.get("assertion_details") or {}
    person = parse_experiencer(match.get("experiencer") or details.get("experiencer"))
    notes = []
    if is_excluded(status):
        notes.append("[bold red]ABSENT[/bold red]")
    elif status != AFFIRMED:
        notes.append(f"[bold yellow]{status.upper()}[/bold yellow]")
    if person != PROBAND:
        label = {FAMILY_HISTORY: "RELATIVE", OTHER_PERSON: "OTHER PERSON"}.get(
            person or UNKNOWN, "PERSON UNCLEAR"
        )
        notes.append(f"[bold magenta]{label}, not the patient[/bold magenta]")
    return " ".join(notes)


def _display_interactive_text_results(
    raw_text: str,
    processed_chunks: list[dict],
    chunk_results: list[dict[str, Any]],
    aggregated_results: list[dict[str, Any]],
    show_annotations_above: bool = True,
) -> None:
    """Display text processing results with rich formatting.

    Shows chunks in a grid layout (2-3 per row depending on console width)
    with HPO annotations above or below each chunk, styled like annotated text.

    Args:
        raw_text: The original input text
        processed_chunks: List of processed text chunks with text and metadata
        chunk_results: List of chunk-level results with HPO matches per chunk
        aggregated_results: List of aggregated HPO terms across all chunks
        show_annotations_above: If True, show annotations above the chunk, else below
    """
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = Console()
    console_width = console.width

    # Determine how many chunks per row based on console width
    if console_width >= 160:
        chunks_per_row = 3
    elif console_width >= 100:
        chunks_per_row = 2
    else:
        chunks_per_row = 1

    # Calculate width for each chunk panel
    panel_width = (console_width - (chunks_per_row + 1) * 2) // chunks_per_row

    # Create a mapping from chunk_idx to matches for easy lookup
    chunk_matches_map: dict[int, list[dict[str, Any]]] = {}
    for result in chunk_results:
        chunk_idx = result.get("chunk_idx")
        if chunk_idx is not None:
            chunk_matches_map[chunk_idx] = result.get("matches", [])

    # Display header
    console.print()

    # Build chunk panels
    chunk_panels = []
    for i, chunk_data in enumerate(processed_chunks):
        chunk_text = chunk_data.get("text", str(chunk_data))
        matches = chunk_matches_map.get(i, [])

        # Build annotation text (compact format)
        annotation_lines = []
        has_patient_finding = False
        if matches:
            for match in matches[:5]:  # Limit to top 5 matches per chunk
                hpo_id = match.get("id", "")
                name = match.get("name", "")
                score = match.get("score", 0.0)
                note = _finding_note(chunk_data, match)
                has_patient_finding = has_patient_finding or not note
                name_markup = name if note else f"[green]{name}[/green]"
                # Format: "HP:0001234 Term Name (0.85) ABSENT"
                annotation_lines.append(
                    f"[cyan]{hpo_id}[/cyan] {name_markup} [dim]({score:.2f})[/dim]"
                    + (f" {note}" if note else "")
                )

        # Create annotation text
        if annotation_lines:
            annotation_text = Text.from_markup("\n".join(annotation_lines))
        else:
            annotation_text = Text("—", style="dim italic")

        # Create chunk text
        styled_chunk = Text(chunk_text)

        # Green only for what is present in the patient
        if has_patient_finding:
            border_style = "green"
        else:
            border_style = "dim"

        # Build the panel content based on annotation position
        if show_annotations_above:
            # Annotation box above, then chunk text
            content = Group(
                Panel(
                    annotation_text,
                    border_style="blue",
                    padding=(0, 1),
                    title="[dim]annotations[/dim]" if matches else None,
                ),
                Panel(
                    styled_chunk,
                    border_style=border_style,
                    padding=(0, 1),
                ),
            )
        else:
            # Chunk text first, then annotation box below
            content = Group(
                Panel(
                    styled_chunk,
                    border_style=border_style,
                    padding=(0, 1),
                ),
                Panel(
                    annotation_text,
                    border_style="blue",
                    padding=(0, 1),
                    title="[bold blue]HPO Terms[/bold blue]"
                    if matches
                    else "[dim]no matches[/dim]",
                    title_align="left",
                ),
            )

        chunk_panels.append(content)

    # Display chunks in a grid layout
    for row_start in range(0, len(chunk_panels), chunks_per_row):
        row_end = min(row_start + chunks_per_row, len(chunk_panels))
        row_panels = chunk_panels[row_start:row_end]

        # Create a table for this row
        row_table = Table.grid(padding=(0, 1), expand=True)
        for _ in range(len(row_panels)):
            row_table.add_column(width=panel_width)

        row_table.add_row(*row_panels)
        console.print(row_table)
        console.print()  # Spacing between rows


def interactive_text_mode(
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
    ] = "interactive",
    language: Annotated[
        str | None,
        typer.Option(
            "--language",
            "-l",
            help="Language of the text (en, de, etc.). Default: detected per input.",
        ),
    ] = None,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            "-s",
            help="Predefined chunking strategy (simple, semantic, detailed, sliding_window, sliding_window_cleaned, sliding_window_punct_cleaned, sliding_window_punct_conj_cleaned)",
        ),
    ] = "sliding_window_punct_conj_cleaned",
    window_size: Annotated[
        int | None,
        typer.Option(
            "--window-size",
            "-ws",
            help="Sliding window size in tokens (only for sliding_window strategy)",
        ),
    ] = None,
    step_size: Annotated[
        int | None,
        typer.Option(
            "--step-size",
            "-ss",
            help="Sliding window step size in tokens (only for sliding_window strategy)",
        ),
    ] = None,
    split_threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            "-t",
            help="Similarity threshold for splitting (0-1, only for sliding_window strategy)",
        ),
    ] = None,
    min_segment_length: Annotated[
        int | None,
        typer.Option(
            "--min-segment",
            "-ms",
            help="Minimum segment length in words (only for sliding_window strategy)",
        ),
    ] = None,
    semantic_chunker_model: Annotated[
        str | None,
        typer.Option(
            "--semantic-model",
            "--s-model",
            help=f"Model name for semantic chunking (default: {DEFAULT_MODEL})",
        ),
    ] = DEFAULT_MODEL,
    retrieval_model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model name for HPO term retrieval"),
    ] = None,
    chunk_retrieval_threshold: Annotated[
        float | None,
        typer.Option(
            "--chunk-retrieval-threshold",
            "-crt",
            help="Minimum similarity score for HPO term matches per chunk (0.0-1.0)",
        ),
    ] = None,
    num_results: Annotated[
        int | None,
        typer.Option(
            "--num-results",
            "-n",
            help="Maximum number of HPO terms to return per chunk",
        ),
    ] = None,
    no_assertion_detection: Annotated[
        bool,
        typer.Option(
            "--no-assertion",
            help="Disable assertion detection (treat all chunks as affirmed)",
        ),
    ] = False,
    assertion_preference: Annotated[
        str,
        typer.Option(
            "--assertion-preference",
            help="Assertion detection strategy preference (dependency, keyword, any_negative)",
        ),
    ] = "dependency",
    annotations_above: Annotated[
        bool,
        typer.Option(
            "--annotations-above",
            "-aa",
            help="Show annotations above chunks instead of below",
        ),
    ] = False,
    aggregated_term_confidence: Annotated[
        float | None,
        typer.Option(
            "--aggregated-term-confidence",
            "-atc",
            help="Minimum score that the best match of an aggregated HPO term must reach",
        ),
    ] = None,
    top_term_per_chunk: Annotated[
        bool,
        typer.Option(
            "--top-term-per-chunk",
            help="Keep only the top term per chunk",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable debug logging"),
    ] = False,
) -> None:
    """Interactive text processing mode for HPO term extraction.

    This command enables an interactive session where you can enter research phenotype text
    and see the chunking, annotations, and HPO term matches displayed with rich
    formatting. Each chunk is highlighted with its annotations shown in a box
    below the chunk text.

    Example usage:
        phentrieve text interactive
        phentrieve text interactive -l de --annotations-above
        phentrieve text interactive -s semantic
    """
    # Optional: print resolved configuration to stderr for debugging.
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt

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
    chunk_retrieval_threshold = (
        chunk_retrieval_threshold
        if chunk_retrieval_threshold is not None
        else DEFAULT_CHUNK_RETRIEVAL_THRESHOLD
    )
    aggregated_term_confidence = (
        aggregated_term_confidence
        if aggregated_term_confidence is not None
        else DEFAULT_MIN_CONFIDENCE_AGGREGATED
    )
    num_results = num_results if num_results is not None else DEFAULT_TOP_K

    console = Console()
    setup_logging_cli(debug=debug)

    # Display welcome message
    console.print()
    console.print(
        Panel.fit(
            "[bold cyan]Phentrieve Interactive Text Analysis[/bold cyan]\n\n"
            "Enter research phenotype text to analyze for HPO terms.\n"
            "Each chunk will be displayed with its HPO annotations.\n\n"
            "[dim]Commands:[/dim]\n"
            "  • Type your text and press Enter to analyze\n"
            "  • Type 'q' or 'quit' to exit\n"
            "  • Type '!multi' to enter multi-line mode (end with empty line)\n"
            "  • Type '!toggle' to toggle annotation position (below/above)\n"
            "  • Type '!p' to print results as JSON phenopacket",
            border_style="cyan",
        )
    )
    console.print()

    # Get chunking pipeline configuration
    chunking_pipeline_config = resolve_chunking_pipeline_config(
        chunking_pipeline_config_file=None,
        strategy_arg=strategy,
        window_size=window_size,
        step_size=step_size,
        threshold=split_threshold,
        min_segment_length=min_segment_length,
    )

    # Assertion detection configuration
    assertion_config = {
        "disable": no_assertion_detection,
        "preference": assertion_preference,
    }

    # Determine if we need a semantic model for chunking
    uses_semantic_model = needs_semantic_model(chunking_pipeline_config)

    # Determine model names
    semantic_model_name = semantic_chunker_model or DEFAULT_MODEL
    retrieval_model_name = retrieval_model or DEFAULT_MODEL

    # Check for GPU availability
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Optimization: If same model is needed for both chunking and retrieval,
    # load it once and share the instance
    use_same_model = uses_semantic_model and semantic_model_name == retrieval_model_name

    # Initialize models once at startup
    console.print("[dim]Loading models...[/dim]")

    # Load the SBERT model for chunking if needed
    sbert_model_for_chunking = None
    if uses_semantic_model:
        from phentrieve.embeddings import load_embedding_model

        try:
            if use_same_model:
                console.print(
                    f"[dim]Loading model (shared): {semantic_model_name}[/dim]"
                )
            else:
                console.print(
                    f"[dim]Loading chunking model: {semantic_model_name}[/dim]"
                )

            sbert_model_for_chunking = load_embedding_model(
                model_name=semantic_model_name,
                device=device if use_same_model else None,
            )
        except Exception as e:
            console.print(f"[red]Error loading chunking model: {e}[/red]")
            raise typer.Exit(code=1)

    # Load the retrieval model
    try:
        from phentrieve.embeddings import load_embedding_model

        if use_same_model and sbert_model_for_chunking is not None:
            st_model = sbert_model_for_chunking
        else:
            console.print(f"[dim]Loading retrieval model: {retrieval_model_name}[/dim]")
            st_model = load_embedding_model(
                model_name=retrieval_model_name,
                device=device,
            )

        retriever = DenseRetriever.from_model_name(
            model=st_model,
            model_name=retrieval_model_name,
            multi_vector=resolve_multi_vector(retrieval_model_name),
        )

        if not retriever:
            console.print("[red]Failed to initialize retriever[/red]")
            raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]Error initializing retriever: {e}[/red]")
        raise typer.Exit(code=1)

    console.print("[green]Models loaded successfully![/green]")
    console.print()

    # Segmentation and negation rules are per language, so keep one pipeline for
    # every language seen and reuse it across prompts.
    pipelines: dict[str, TextProcessingPipeline] = {}

    def pipeline_for(text_language: str) -> TextProcessingPipeline:
        if text_language not in pipelines:
            pipelines[text_language] = TextProcessingPipeline(
                language=text_language,
                chunking_pipeline_config=chunking_pipeline_config,
                assertion_config=assertion_config,
                sbert_model_for_semantic_chunking=sbert_model_for_chunking,
            )
        return pipelines[text_language]

    try:
        # Report configuration problems before the first prompt
        pipeline_for(resolve_language(language, "", default_lang=DEFAULT_LANGUAGE))
    except Exception as e:
        console.print(f"[red]Error creating pipeline: {e}[/red]")
        if debug:
            traceback.print_exc()
        raise typer.Exit(code=1)

    # Track annotation position
    show_annotations_above = annotations_above

    # Store last results for export
    last_aggregated_results: list[dict[str, Any]] | None = None
    last_input_text: str | None = None

    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = Prompt.ask("\n[bold cyan]Enter text[/bold cyan]")

            # Handle commands
            if user_input.lower() in ["q", "quit", "exit"]:
                console.print("[dim]Exiting...[/dim]")
                break

            if user_input.lower() == "!toggle":
                show_annotations_above = not show_annotations_above
                position = "above" if show_annotations_above else "below"
                console.print(
                    f"[cyan]Annotations will now appear {position} chunks[/cyan]"
                )
                continue

            if user_input.lower() == "!p":
                if last_aggregated_results is None:
                    console.print(
                        "[yellow]No results to export. Process some text first.[/yellow]"
                    )
                    continue

                # Export as phenopacket JSON
                try:
                    # The aggregated lists, not the per-chunk matches, which also
                    # hold rejected candidates. Other people's findings are only
                    # named as left out.
                    phenopacket_json = export_phenopacket(
                        last_aggregated_results,
                        embedding_model=retrieval_model_name,
                        input_text=last_input_text,
                    )["phenopacket_json"]
                    console.print("[green]Phenopacket JSON:[/green]")
                    # Plain output: rich would wrap lines and read [..] as markup
                    typer.echo(phenopacket_json)
                except Exception as e:
                    console.print(f"[red]Error exporting phenopacket: {e}[/red]")
                    if debug:
                        traceback.print_exc()
                continue

            if user_input.lower() == "!multi":
                console.print(
                    "[dim]Enter your text (press Enter twice to finish):[/dim]"
                )
                lines = []
                while True:
                    try:
                        line = Prompt.ask("", default="")
                    except EOFError:  # analyze what was entered so far
                        break
                    if line == "":
                        break
                    lines.append(line)
                user_input = "\n".join(lines)

            if not user_input.strip():
                continue

            # Process the text
            start_time = time.time()
            text_language = resolve_language(
                language, user_input, default_lang=DEFAULT_LANGUAGE
            )

            # Process the text and extract HPO terms via the shared service
            try:
                service_result = run_full_text_service(
                    text=user_input,
                    extraction_backend="standard",
                    text_pipeline=pipeline_for(text_language),
                    retriever=retriever,
                    language=text_language,
                    num_results_per_chunk=num_results,
                    chunk_retrieval_threshold=chunk_retrieval_threshold,
                    top_term_per_chunk=top_term_per_chunk,
                    min_confidence_for_aggregated=aggregated_term_confidence,
                )
                processed_chunks = service_result["processed_chunks"]
                aggregated_results = service_result["aggregated_hpo_terms"]
                chunk_results = [
                    {
                        "chunk_idx": (
                            chunk["chunk_id"] - 1
                            if isinstance(chunk.get("chunk_id"), int)
                            and chunk["chunk_id"] > 0
                            else idx
                        ),
                        "chunk_text": chunk.get("text", ""),
                        "matches": chunk.get("hpo_matches", []),
                    }
                    for idx, chunk in enumerate(processed_chunks)
                ]
            except Exception as e:
                console.print(f"[red]Error extracting HPO terms: {e}[/red]")
                if debug:
                    traceback.print_exc()
                continue

            elapsed_time = time.time() - start_time

            # Store results for export
            last_aggregated_results = findings_for_export(
                aggregated_results,
                service_result.get("family_history_findings"),
                service_result.get("other_person_findings"),
            )
            last_input_text = user_input

            # Display the results with rich formatting
            _display_interactive_text_results(
                raw_text=user_input,
                processed_chunks=processed_chunks,
                chunk_results=chunk_results,
                aggregated_results=aggregated_results,
                show_annotations_above=show_annotations_above,
            )

            console.print(
                f"[dim]Processed {len(processed_chunks)} chunks "
                f"(language: {text_language}) in {elapsed_time:.2f}s[/dim]"
            )

        except (EOFError, KeyboardInterrupt, click.Abort):
            console.print("\n[dim]Exiting...[/dim]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            if debug:
                traceback.print_exc()
