"""Text processing commands for Phentrieve CLI.

This module contains commands for text processing and HPO term extraction.
"""

import csv
import json
import logging
import os
from io import StringIO
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import click
import typer

# NOTE: SentenceTransformer is NOT imported at module level to avoid slow startup.
# Importing sentence_transformers loads PyTorch/CUDA (18+ seconds), which should
# only happen when commands actually need ML models, not for --help or --version.
# The import is done inside command functions where the model is actually used.
from phentrieve.cli._profile import apply_profile_callback
from phentrieve.cli.utils import (
    emit_research_use_notice,
    export_phenopacket,
    load_text_from_input,
    resolve_chunking_pipeline_config,
    resolve_multi_vector,
)
from phentrieve.config import (
    DEFAULT_ASSERTION_PREFERENCE,
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_LANGUAGE,
    DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
    DEFAULT_TOP_K,
    AssertionPreference,
    _load_yaml_config,
)
from phentrieve.config_schema import ProcessOutputFormat
from phentrieve.llm import config as llm_config
from phentrieve.retrieval.adaptive_rechunker import (
    adaptive_config_from_profile_block,
)
from phentrieve.text_processing.config_resolver import needs_semantic_model

logger = logging.getLogger(__name__)


def get_llm_provider(**kwargs: Any) -> Any:
    """Lazy wrapper around the shared LLM provider factory."""
    from phentrieve.llm.provider import get_llm_provider as _get_llm_provider

    return _get_llm_provider(**kwargs)


class TwoPhaseLLMPipeline:
    """Lazy wrapper that preserves the module-level patch point for tests."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        from phentrieve.llm.pipeline import TwoPhaseLLMPipeline as _TwoPhaseLLMPipeline

        return _TwoPhaseLLMPipeline(*args, **kwargs)


def run_full_text_service(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazy wrapper around the shared full-text service."""
    from phentrieve.text_processing.full_text_service import (
        run_full_text_service as _run_full_text_service,
    )

    return _run_full_text_service(*args, **kwargs)


def _run_llm_backend(*, text: str, **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible CLI wrapper around the shared LLM backend."""
    from phentrieve.text_processing.full_text_service import run_llm_backend

    kwargs.setdefault("provider_factory", get_llm_provider)
    kwargs.setdefault("pipeline_factory", TwoPhaseLLMPipeline)
    return dict(run_llm_backend(text=text, **kwargs))


def _open_retriever(model_name: str, multi_vector: bool) -> Any:
    """Connect to a model's index with that same model as the query encoder."""
    from phentrieve.embeddings import load_embedding_model
    from phentrieve.retrieval.dense_retriever import DenseRetriever

    typer.echo(f"Loading retrieval model: {model_name}...", err=True)
    retriever = DenseRetriever.from_model_name(
        model=load_embedding_model(model_name=model_name),
        model_name=model_name,
        multi_vector=multi_vector,
    )
    if retriever is None:
        raise RuntimeError(
            f"no index found for {model_name}. Build one with "
            f"'phentrieve index build --model-name {model_name}'."
        )
    return retriever


def _stable_chunks_to_chunk_level_results(
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert stable processed chunks into the legacy chunk-result shape."""
    chunk_level_results: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        chunk_id = chunk.get("chunk_id")
        if isinstance(chunk_id, int) and chunk_id > 0:
            chunk_idx = chunk_id - 1
        else:
            chunk_idx = idx

        chunk_level_results.append(
            {
                "chunk_idx": chunk_idx,
                "chunk_text": chunk.get("text", ""),
                "matches": chunk.get("hpo_matches", []),
                "start_char": chunk.get("start_char"),
                "end_char": chunk.get("end_char"),
            }
        )

    return chunk_level_results


def _warn_deprecated_noop_options(options: dict[str, Any]) -> None:
    """Warn on stderr for each deprecated no-op option that was passed."""
    for flag, value in options.items():
        if value is not None:
            typer.secho(
                f"Warning: {flag} is deprecated and has no effect; "
                "it will be removed in a future release.",
                fg=typer.colors.YELLOW,
                err=True,
            )


# Create the Typer app for this command group
app = typer.Typer()


@app.command()
def interactive(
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
        typer.Option("--language", "-l", help="Language of the text (en, de, etc.)"),
    ] = None,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            "-s",
            help="Predefined chunking strategy (simple, semantic, detailed, sliding_window, sliding_window_cleaned, sliding_window_punct_cleaned, sliding_window_punct_conj_cleaned)",
        ),
    ] = DEFAULT_CHUNKING_STRATEGY,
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
        float,
        typer.Option(
            "--chunk-retrieval-threshold",
            "-crt",
            min=0.0,
            max=1.0,
            help="Minimum similarity score for HPO term matches per chunk (0.0-1.0)",
        ),
    ] = DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    num_results: Annotated[
        int,
        typer.Option(
            "--num-results",
            "-n",
            min=1,
            help="Maximum number of HPO terms to return per chunk",
        ),
    ] = 5,
    no_assertion_detection: Annotated[
        bool,
        typer.Option(
            "--no-assertion",
            help="Disable assertion detection (treat all chunks as affirmed)",
        ),
    ] = False,
    assertion_preference: Annotated[
        AssertionPreference,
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
        float,
        typer.Option(
            "--aggregated-term-confidence",
            "-atc",
            help="Minimum score that the best match of an aggregated HPO term must reach",
        ),
    ] = DEFAULT_MIN_CONFIDENCE_AGGREGATED,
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
    from phentrieve.cli.text_interactive import interactive_text_mode

    emit_research_use_notice()
    interactive_text_mode(
        language=language,
        strategy=strategy,
        window_size=window_size,
        step_size=step_size,
        split_threshold=split_threshold,
        min_segment_length=min_segment_length,
        semantic_chunker_model=semantic_chunker_model,
        retrieval_model=retrieval_model,
        chunk_retrieval_threshold=chunk_retrieval_threshold,
        num_results=num_results,
        no_assertion_detection=no_assertion_detection,
        assertion_preference=assertion_preference,
        annotations_above=annotations_above,
        aggregated_term_confidence=aggregated_term_confidence,
        top_term_per_chunk=top_term_per_chunk,
        debug=debug,
    )


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            "-i",
            help="Enable interactive mode for continuous text processing",
        ),
    ] = False,
):
    """Text processing commands for research phenotype text analysis."""
    if ctx.invoked_subcommand is None:
        if interactive:
            # Same as `text interactive`, including its profile defaults
            command = cast(click.Group, ctx.command).commands["interactive"]
            with command.make_context("interactive", [], parent=ctx) as sub_ctx:
                command.invoke(sub_ctx)
        else:
            # Show help if no subcommand and not interactive
            typer.echo(ctx.get_help())
            raise typer.Exit()


@app.command("process")
def process_text_for_hpo_command(
    text: str = typer.Argument(
        None,
        help="Text to process for HPO term extraction. Use --input-file to read a file.",
    ),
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
    input_file: Annotated[
        Path | None,
        typer.Option(
            "--input-file", "-i", help="File to read text from instead of command line"
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option("--language", "-l", help="Language of the text (en, de, etc.)"),
    ] = None,
    chunking_pipeline_config_file: Annotated[
        Path | None,
        typer.Option(
            "--config-file",
            "-c",
            help="Path to YAML or JSON file with chunking pipeline configuration",
        ),
    ] = None,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            "-s",
            help="Predefined chunking strategy. 'simple': paragraph then sentence. 'semantic': paragraph, sentence, then semantic splitting of sentences. 'detailed': paragraph, sentence, punctuation splitting, then semantic splitting of fragments. 'sliding_window': customizable semantic sliding window. 'sliding_window_cleaned': sliding window with final chunk cleaning. 'sliding_window_punct_cleaned': sliding window with punctuation splitting and final cleaning. 'sliding_window_punct_conj_cleaned': sliding window with punctuation, conjunction splitting, and final cleaning (choices: simple, semantic, detailed, sliding_window, sliding_window_cleaned, sliding_window_punct_cleaned, sliding_window_punct_conj_cleaned)",
        ),
    ] = DEFAULT_CHUNKING_STRATEGY,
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
            help=f"Model name for semantic chunking (for sliding_window strategy, default: {DEFAULT_MODEL})",
        ),
    ] = DEFAULT_MODEL,
    retrieval_model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model name for HPO term retrieval"),
    ] = None,
    extraction_backend: Annotated[
        Literal["standard", "llm"],
        typer.Option(
            "--extraction-backend",
            help="Choose full-text extraction backend: standard or llm.",
        ),
    ] = "standard",
    llm_model: Annotated[
        str | None,
        typer.Option(
            "--llm-model",
            help="LLM model for full-text extraction.",
        ),
    ] = None,
    llm_provider: Annotated[
        str | None,
        typer.Option(
            "--llm-provider",
            help="LLM provider for full-text extraction.",
        ),
    ] = None,
    llm_base_url: Annotated[
        str | None,
        typer.Option(
            "--llm-base-url",
            help="Optional LLM provider base URL.",
        ),
    ] = None,
    llm_mode: Annotated[
        Literal["two_phase"],
        typer.Option(
            "--llm-mode",
            help="LLM extraction mode.",
        ),
    ] = "two_phase",
    llm_internal_mode: Annotated[
        Literal["whole_document_legacy", "whole_document_grounded"],
        typer.Option(
            "--llm-internal-mode",
            help="Internal grounding mode for the LLM backend.",
        ),
    ] = "whole_document_grounded",
    extract_modifiers: Annotated[
        bool,
        typer.Option(
            "--extract-modifiers/--no-extract-modifiers",
            help="Extract clinical modifiers for findings (LLM backend only; opt-in).",
        ),
    ] = False,
    chunk_retrieval_threshold: Annotated[
        float,
        typer.Option(
            "--chunk-retrieval-threshold",
            "-crt",
            min=0.0,
            max=1.0,
            help="Minimum similarity score for an HPO term to be considered a match for an individual text chunk (0.0-1.0)",
        ),
    ] = DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    num_results: Annotated[
        int | None,
        typer.Option(
            "--num-results",
            "-n",
            min=1,
            help="Maximum number of HPO terms to return per query",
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
        AssertionPreference | None,
        typer.Option(
            "--assertion-preference",
            help="Assertion detection strategy preference (dependency, keyword, any_negative)",
        ),
    ] = None,
    output_format: Annotated[
        ProcessOutputFormat,
        typer.Option(
            "--output-format",
            "-o",
            help="Output format for results",
        ),
    ] = "json_lines",
    phenopacket_sidecar: Annotated[
        bool,
        typer.Option(
            "--phenopacket-sidecar/--no-phenopacket-sidecar",
            help="Emit an additional linked annotation sidecar when using phenopacket output.",
        ),
    ] = False,
    phenopacket_sidecar_output_file: Annotated[
        Path | None,
        typer.Option(
            "--phenopacket-sidecar-output-file",
            help="Write the annotation sidecar to this file when using phenopacket output.",
        ),
    ] = None,
    # Deprecated no-op options (#414): hidden, kept so existing scripts don't
    # break; passing any of them only emits a deprecation warning.
    cross_language_hpo_retrieval: Annotated[
        bool | None,
        typer.Option(
            "--cross-language-hpo-retrieval",
            "--xlhpo",
            hidden=True,
            help="Deprecated; has no effect.",
        ),
    ] = None,
    use_cached_index: Annotated[
        bool | None,
        typer.Option(
            "--use-cached-index",
            hidden=True,
            help="Deprecated; has no effect.",
        ),
    ] = None,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable debug logging"),
    ] = False,
    chunk_confidence: Annotated[
        float | None,
        typer.Option(
            "--chunk-confidence",
            "-cc",
            hidden=True,
            help="Deprecated; has no effect.",
        ),
    ] = None,
    aggregated_term_confidence: Annotated[
        float,
        typer.Option(
            "--aggregated-term-confidence",
            "-atc",
            help="Minimum score that the best match of an aggregated HPO term must reach for the term to be included in the final results",
        ),
    ] = DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    top_term_per_chunk: Annotated[
        bool,
        typer.Option(
            "--top-term-per-chunk",
            help="Keep only the top term per chunk",
        ),
    ] = False,
    include_details: Annotated[
        bool,
        typer.Option(
            "--include-details",
            "-d",
            help="Include HPO term definitions and synonyms in output",
        ),
    ] = False,
    adaptive_rechunking: Annotated[
        bool,
        typer.Option(
            "--adaptive-rechunking/--no-adaptive-rechunking",
            help="Enable adaptive re-chunking (opt-in feature, see issue #148).",
        ),
    ] = False,
    adaptive_rechunking_quality_threshold: Annotated[
        float | None,
        typer.Option(
            "--adaptive-rechunking-quality-threshold",
            help="top-1 similarity below which a chunk flags as poor.",
        ),
    ] = None,
    adaptive_rechunking_margin_threshold: Annotated[
        float | None,
        typer.Option(
            "--adaptive-rechunking-margin-threshold",
            help="top_1 - top_2 below which a chunk flags as poor (with low score).",
        ),
    ] = None,
    adaptive_rechunking_max_depth: Annotated[
        int | None,
        typer.Option(
            "--adaptive-rechunking-max-depth",
            help="Recursion depth cap (default 2).",
        ),
    ] = None,
) -> None:
    """Process research phenotype text to extract HPO terms.

    This command processes research phenotype texts through a chunking pipeline and
    assertion detection, then extracts HPO terms from each chunk. Results are
    aggregated to provide a comprehensive set of terms with evidence.

    Example usage:
    - Process direct text input: phentrieve text process "Patient has severe headaches"
    - Process from file with semantic chunking: phentrieve text process -s semantic -i clinical_note.txt
    - Process German text with a cross-lingual model: phentrieve text process -l de -m "T-Systems-onsite/cross-en-de-roberta-sentence-transformer" -i german_note.txt
    """
    import time

    from phentrieve.config import DEFAULT_MODEL
    from phentrieve.utils import resolve_language, setup_logging_cli

    logger = logging.getLogger(__name__)
    start_time = time.time()
    setup_logging_cli(debug=debug)
    emit_research_use_notice()
    _warn_deprecated_noop_options(
        {
            "--cross-language-hpo-retrieval": cross_language_hpo_retrieval,
            "--use-cached-index": use_cached_index,
            "--chunk-confidence": chunk_confidence,
        }
    )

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
    num_results = num_results if num_results is not None else DEFAULT_TOP_K
    assertion_preference = (
        assertion_preference
        if assertion_preference is not None
        else DEFAULT_ASSERTION_PREFERENCE
    )

    # Reject unusable output options before the model or paid LLM run.
    if (
        output_format == "phenopacket_v2_json"
        and phenopacket_sidecar
        and phenopacket_sidecar_output_file is None
    ):
        typer.secho(
            "Error: --phenopacket-sidecar requires --phenopacket-sidecar-output-file.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    raw_text = load_text_from_input(text, input_file)

    was_auto_language = not language or language.strip().lower() == "auto"
    language = resolve_language(language, raw_text, default_lang=DEFAULT_LANGUAGE)
    if was_auto_language:
        typer.echo(f"Auto-detected language: {language}", err=True)

    chunking_pipeline_config = resolve_chunking_pipeline_config(
        chunking_pipeline_config_file=chunking_pipeline_config_file,
        strategy_arg=strategy,
        window_size=window_size,
        step_size=step_size,
        threshold=split_threshold,
        min_segment_length=min_segment_length,
    )

    assertion_config = {
        "disable": no_assertion_detection,
        "preference": assertion_preference,
    }
    logger.debug(f"Chunking pipeline config: {chunking_pipeline_config}")
    logger.debug(f"Assertion config: {assertion_config}")

    logger.info("Using full-text extraction backend: %s", extraction_backend)
    if extraction_backend == "llm":
        resolved_llm_model = (
            llm_model
            or os.getenv("PHENTRIEVE_LLM_MODEL")
            or llm_config.DEFAULT_LLM_MODEL
        )
        logger.debug(
            "LLM backend configuration: model=%s, mode=%s, internal_mode=%s, language=%s",
            resolved_llm_model,
            llm_mode,
            llm_internal_mode,
            language,
        )

    model_name = retrieval_model or DEFAULT_MODEL
    logger.info("Using model: %s", model_name)

    # Encoder the service would use for queries unless it gets a retriever
    query_encoder_name = DEFAULT_MODEL if extraction_backend == "llm" else model_name
    sbert_model_for_chunking = None
    if extraction_backend == "standard":
        if needs_semantic_model(chunking_pipeline_config):
            from phentrieve.embeddings import load_embedding_model

            semantic_model_name = semantic_chunker_model or DEFAULT_MODEL
            typer.echo(
                f"Loading sentence transformer model for chunking: {semantic_model_name}...",
                err=True,
            )
            try:
                sbert_model_for_chunking = load_embedding_model(
                    model_name=semantic_model_name,
                )
                logger.debug(
                    "Successfully loaded model for chunking: %s",
                    semantic_model_name,
                )
                query_encoder_name = semantic_model_name
            except Exception as e:
                typer.secho(
                    f"Error loading semantic chunker model '{semantic_model_name}': {e!s}",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(code=1)

    # Queries must be encoded with the model that built the index. Left alone, the
    # service would reuse the chunking model and the default index type.
    retriever_kwargs: dict[str, Any] = {}
    multi_vector = resolve_multi_vector(model_name)
    if query_encoder_name != model_name or multi_vector != DEFAULT_MULTI_VECTOR:
        try:
            retriever_kwargs["retriever"] = _open_retriever(model_name, multi_vector)
        except Exception as e:
            typer.secho(
                f"Error initializing retriever: {e!s}", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(code=1) from e

    # Resolve adaptive_rechunking config: CLI > profile > YAML > defaults.
    # The eager --profile callback (Plan A) intentionally skips the
    # `adaptive_rechunking` Profile field, so we resolve the block here in
    # the command body. The boolean --adaptive-rechunking flag has a default
    # of False; treat it as a CLI override only when explicitly supplied so
    # profile/YAML enabled=True can pass through when the user didn't pass
    # the flag.
    adaptive_yaml = (
        _load_yaml_config().get("extraction", {}).get("adaptive_rechunking", {})
    )
    adaptive_profile_block = None
    try:
        _profile_ctx = click.get_current_context(silent=True)
    except Exception:  # noqa: BLE001 - defensive: keep CLI working without click ctx
        _profile_ctx = None

    if _profile_ctx is not None:
        try:
            _adaptive_enabled_source = _profile_ctx.get_parameter_source(
                "adaptive_rechunking"
            )
        except Exception:  # noqa: BLE001 - older click variants
            _adaptive_enabled_source = None
        # Resolve the active profile (if any) so its adaptive_rechunking block
        # can layer between CLI and YAML.
        try:
            from phentrieve.profiles import (
                merged_profiles,
                resolve_profile_for_command,
            )

            _profile_name = _profile_ctx.params.get("profile") or None
            if _profile_name == "":
                _profile_name = None
            _profile_obj, _ = resolve_profile_for_command(
                _profile_name,
                ("text", "process"),
                set(),
                all_profiles=merged_profiles(),
            )
            adaptive_profile_block = getattr(_profile_obj, "adaptive_rechunking", None)
        except Exception:  # noqa: BLE001 - defensive: profile lookup is best-effort
            adaptive_profile_block = None
    else:
        _adaptive_enabled_source = None

    cli_overrides: dict[str, Any] = {}
    try:
        from click.core import ParameterSource as _PS  # noqa: WPS433

        if (
            _adaptive_enabled_source is not None
            and _adaptive_enabled_source != _PS.DEFAULT
        ):
            cli_overrides["enabled"] = adaptive_rechunking
    except Exception:  # noqa: BLE001
        # Without ParameterSource we cannot distinguish default from explicit;
        # fall back to passing the value through so --adaptive-rechunking
        # still has an effect.
        cli_overrides["enabled"] = adaptive_rechunking
    if adaptive_rechunking_quality_threshold is not None:
        cli_overrides["quality_threshold"] = adaptive_rechunking_quality_threshold
    if adaptive_rechunking_margin_threshold is not None:
        cli_overrides["margin_threshold"] = adaptive_rechunking_margin_threshold
    if adaptive_rechunking_max_depth is not None:
        cli_overrides["max_depth"] = adaptive_rechunking_max_depth

    adaptive_config = adaptive_config_from_profile_block(
        block=adaptive_profile_block,
        yaml_block=adaptive_yaml,
        cli_overrides=cli_overrides,
    )

    if extract_modifiers and extraction_backend != "llm":
        typer.secho(
            "Warning: --extract-modifiers is only supported with "
            "--extraction-backend llm and will be ignored.",
            fg=typer.colors.YELLOW,
            err=True,
        )

    try:
        service_result = run_full_text_service(
            text=raw_text,
            extraction_backend=extraction_backend,
            language=language,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            llm_mode=llm_mode,
            llm_internal_mode=llm_internal_mode,
            extract_modifiers=extract_modifiers,
            chunking_pipeline_config=chunking_pipeline_config,
            assertion_config=assertion_config,
            include_positions=True,
            model_name=model_name,
            retrieval_model_name=model_name,
            sbert_model_for_semantic_chunking=sbert_model_for_chunking,
            num_results_per_chunk=num_results,
            chunk_retrieval_threshold=chunk_retrieval_threshold,
            top_term_per_chunk=top_term_per_chunk,
            min_confidence_for_aggregated=aggregated_term_confidence,
            include_details=include_details,
            adaptive_rechunking=adaptive_config,
            **retriever_kwargs,
        )
    except Exception as e:
        typer.secho(f"Error processing text: {e!s}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    meta = service_result["meta"]
    terms = service_result["aggregated_hpo_terms"]
    chunks = service_result["processed_chunks"]
    family_history_findings = service_result.get("family_history_findings") or []
    other_person_findings = service_result.get("other_person_findings") or []

    if meta.get("extraction_backend") == "llm":
        llm_model = meta.get("llm_model")
        llm_mode = meta.get("llm_mode")
        token_input = meta.get("token_input")
        token_output = meta.get("token_output")
        if llm_model or llm_mode:
            note_parts: list[str] = []
            if llm_model:
                note_parts.append(f"model={llm_model}")
            if llm_mode:
                note_parts.append(f"mode={llm_mode}")
            if token_input is not None or token_output is not None:
                note_parts.append(
                    f"tokens_in={token_input if token_input is not None else 'unknown'}"
                )
                note_parts.append(
                    f"tokens_out={token_output if token_output is not None else 'unknown'}"
                )
            logger.info("LLM metadata: %s", ", ".join(note_parts))
        if token_input is not None or token_output is not None:
            logger.info(
                "LLM token usage: input=%s output=%s",
                token_input if token_input is not None else "unknown",
                token_output if token_output is not None else "unknown",
            )

    logger.info(
        "Full-text extraction completed: backend=%s, terms=%d, chunks=%d",
        meta.get("extraction_backend", extraction_backend),
        len(terms),
        len(chunks),
    )

    chunk_level_results = _stable_chunks_to_chunk_level_results(chunks)

    logger.debug("Aggregated results count: %s", len(terms))
    if chunk_level_results:
        logger.debug("First chunk result keys: %s", list(chunk_level_results[0].keys()))
        logger.debug("First chunk result sample: %s", chunk_level_results[0])

    _format_and_output_results(
        chunk_level_results,
        terms,
        chunks,
        language,
        output_format,
        embedding_model=model_name,
        input_text=raw_text,
        phenopacket_sidecar=phenopacket_sidecar,
        phenopacket_sidecar_output_file=phenopacket_sidecar_output_file,
        family_history_findings=family_history_findings,
        other_person_findings=other_person_findings,
    )

    elapsed_time = time.time() - start_time
    logger.info("Total processing time: %.2f seconds", elapsed_time)


@app.command("chunk")
def chunk_text_command(
    text: Annotated[
        str | None,
        typer.Argument(
            help="Text to chunk (optional, will read from stdin if not provided)"
        ),
    ] = None,
    input_file: Annotated[
        Path | None,
        typer.Option(
            "--input-file", "-i", help="File to read text from instead of command line"
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option("--language", "-l", help="Language of the text (en, de, etc.)"),
    ] = None,
    chunking_pipeline_config_file: Annotated[
        Path | None,
        typer.Option(
            "--config-file",
            "-c",
            help="Path to YAML or JSON file with chunking pipeline configuration",
        ),
    ] = None,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            "-s",
            help="Predefined chunking strategy. 'simple': paragraph then sentence. 'semantic': paragraph, sentence, then semantic splitting of sentences. 'detailed': paragraph, sentence, punctuation splitting, then semantic splitting of fragments. 'sliding_window': customizable semantic sliding window. 'sliding_window_cleaned': sliding window with final chunk cleaning. 'sliding_window_punct_cleaned': sliding window with punctuation splitting and final cleaning. 'sliding_window_punct_conj_cleaned': sliding window with punctuation, conjunction splitting, and final cleaning (choices: simple, semantic, detailed, sliding_window, sliding_window_cleaned, sliding_window_punct_cleaned, sliding_window_punct_conj_cleaned)",
        ),
    ] = DEFAULT_CHUNKING_STRATEGY,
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
            "--model",
            "-m",
            help=f"Model name for semantic chunker (if using semantic or sliding_window strategy, default: {DEFAULT_MODEL})",
        ),
    ] = DEFAULT_MODEL,
    output_format: Annotated[
        Literal["lines", "json_lines"],
        typer.Option("--output-format", "-o", help="Output format for chunks"),
    ] = "lines",
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable debug logging"),
    ] = False,
):
    """Chunk text using configurable chunking strategies.

    This command processes text through a chunking pipeline, which can include
    paragraph splitting, sentence segmentation, semantic chunking, and fine-grained
    punctuation-based splitting. The output is the resulting text chunks.

    Example usage:
    - Simple paragraph+sentence chunking: phentrieve text chunk "My text here"
    - Semantic chunking: phentrieve text chunk -s semantic -m "FremyCompany/BioLORD-2023-M" -i clinical_note.txt
    """

    from phentrieve.config import (
        DEFAULT_LANGUAGE,
        DEFAULT_MODEL,
    )
    from phentrieve.text_processing.pipeline import TextProcessingPipeline
    from phentrieve.utils import resolve_language, setup_logging_cli

    setup_logging_cli(debug=debug)

    # Load the raw text using helper function
    raw_text = load_text_from_input(text, input_file)

    # Detect or set the language
    was_auto_language = not language or language.strip().lower() == "auto"
    language = resolve_language(language, raw_text, default_lang=DEFAULT_LANGUAGE)
    if was_auto_language:
        typer.echo(f"Auto-detected language: {language}", err=True)

    # Get chunking pipeline configuration using helper function
    chunking_pipeline_config = resolve_chunking_pipeline_config(
        chunking_pipeline_config_file=chunking_pipeline_config_file,
        strategy_arg=strategy,
        window_size=window_size,
        step_size=step_size,
        threshold=split_threshold,
        min_segment_length=min_segment_length,
    )

    # Load the SBERT model if the chunking pipeline needs one
    sbert_model = None
    if needs_semantic_model(chunking_pipeline_config):
        # Lazy import - only load heavy ML dependencies when actually needed
        from phentrieve.embeddings import load_embedding_model

        model_name = semantic_chunker_model or DEFAULT_MODEL
        typer.echo(f"Loading sentence transformer model: {model_name}...", err=True)
        try:
            # Use cached model loading (reuses model if already loaded in this process)
            sbert_model = load_embedding_model(
                model_name=model_name,
            )
            logger.debug(f"Successfully loaded SentenceTransformer model: {model_name}")
            logger.debug(f"Model type: {type(sbert_model)}")
        except Exception as e:
            typer.secho(
                f"Error loading model '{model_name}': {e!s}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)

    # Empty assertion config to disable assertion detection for this command
    assertion_config = {"disable": True}

    # Create the pipeline
    try:
        logger.debug(f"Creating pipeline with model: {sbert_model is not None}")
        logger.debug(f"Chunking config: {chunking_pipeline_config}")
        logger.debug(f"Language: {language}")
        logger.debug(f"Assertion config: {assertion_config}")

        pipeline = TextProcessingPipeline(
            language=language,
            chunking_pipeline_config=chunking_pipeline_config,
            assertion_config=assertion_config,
            sbert_model_for_semantic_chunking=sbert_model,
        )
        logger.debug("Successfully created TextProcessingPipeline")
    except Exception as e:
        typer.secho(f"Error creating pipeline: {e!s}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Process the text
    try:
        processed_chunks = pipeline.process(raw_text)
    except Exception as e:
        typer.secho(f"Error processing text: {e!s}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Output the chunks in the requested format
    if output_format == "lines":
        for i, chunk_data in enumerate(processed_chunks):
            typer.echo(f"[{i + 1}] {chunk_data['text']}")
    else:
        for chunk_data in processed_chunks:
            # Ensure Enum values are serialized properly
            chunk_json = {
                "text": chunk_data["text"],
                "source_indices": chunk_data["source_indices"],
            }
            typer.echo(json.dumps(chunk_json))

    # Summary
    typer.secho(
        f"\nText chunking completed. {len(processed_chunks)} chunks generated.",
        fg=typer.colors.GREEN,
        err=True,
    )


def _normalize_term_assertion_status(term_result: dict[str, Any]) -> None:
    if (
        "assertion_status" in term_result
        and term_result["assertion_status"] is not None
    ):
        status = term_result["assertion_status"]
        term_result["assertion_status"] = (
            status.value if hasattr(status, "value") else str(status)
        )


def _format_rich_summary_term(
    result: dict[str, Any], *, include_experiencer: bool = False
) -> dict[str, Any]:
    _normalize_term_assertion_status(result)
    item: dict[str, Any] = {
        "hpo_id": result["id"],
        "name": result["name"],
        "confidence": (
            float(result["score"])
            if isinstance(result.get("score"), (int, float))
            else 0.0
        ),
        "status": result.get("assertion_status", result.get("status")),
        "evidence_count": (
            len(result["chunks"])
            if isinstance(result.get("chunks"), list)
            else int(bool(result.get("evidence")))
        ),
        "top_evidence_chunk": (
            result["chunks"][0]
            if isinstance(result.get("chunks"), list) and result["chunks"]
            else -1
        ),
        **({"modifiers": result["modifiers"]} if "modifiers" in result else {}),
        **({"warnings": result["warnings"]} if result.get("warnings") else {}),
    }
    if include_experiencer and result.get("experiencer"):
        item["experiencer"] = result["experiencer"]
    return item


def _format_and_output_results(
    chunk_level_results: list[dict],
    term_level_results: list[dict],
    processed_chunks: list[dict],
    language: str,
    output_format: ProcessOutputFormat,
    embedding_model: str | None = None,
    input_text: str | None = None,
    phenopacket_sidecar: bool = False,
    phenopacket_sidecar_output_file: Path | None = None,
    family_history_findings: list[dict] | None = None,
    other_person_findings: list[dict] | None = None,
) -> None:
    """Format and output the HPO extraction results according to the specified format.

    Args:
        chunk_level_results: Per-chunk results with chunk_idx, chunk_text, matches,
            start_char, end_char (from orchestrator's second return value)
        term_level_results: Per-term aggregated results with id, name, score, chunks
            (from orchestrator's first return value)
        processed_chunks: The processed text chunks from pipeline
        language: The language of the text
        output_format: The output format (json_lines, rich_json_summary, csv_hpo_list)
        embedding_model: Name of embedding model used for retrieval
        input_text: Original input text for phenopacket metadata
    """
    if output_format == "phenopacket_v2_json":
        # One feature per term: chunk results would repeat a term once per
        # cited chunk (#399). Findings of other people are passed on too, so that
        # the exporter can name what it leaves out.
        from phentrieve.phenopackets.utils import findings_for_export

        bundle = export_phenopacket(
            findings_for_export(
                term_level_results, family_history_findings, other_person_findings
            ),
            embedding_model=embedding_model,
            input_text=input_text,
            include_annotation_sidecar=phenopacket_sidecar,
        )
        typer.echo(bundle["phenopacket_json"])
        if phenopacket_sidecar and bundle["annotation_sidecar"] is not None:
            sidecar_output_file = phenopacket_sidecar_output_file
            assert sidecar_output_file is not None
            sidecar_output_file.write_text(
                json.dumps(bundle["annotation_sidecar"], indent=2) + "\n",
                encoding="utf-8",
            )
        return  # early exit

    typer.echo(f"Formatting results in {output_format} format...", err=True)

    if output_format == "json_lines":
        # Output each term and its info as a JSON object per line
        for term_result in term_level_results:
            _normalize_term_assertion_status(term_result)
            typer.echo(json.dumps(term_result))

        # Output chunk-level results with positions as final JSON object when present.
        # LLM mode can legitimately return no chunks, so skip the preview in that case.
        if chunk_level_results:
            typer.echo(json.dumps({"chunk_results": chunk_level_results}))

        if family_history_findings:
            for finding in family_history_findings:
                _normalize_term_assertion_status(finding)
            typer.echo(json.dumps({"family_history_findings": family_history_findings}))
        if other_person_findings:
            for finding in other_person_findings:
                _normalize_term_assertion_status(finding)
            typer.echo(json.dumps({"other_person_findings": other_person_findings}))

    elif output_format == "rich_json_summary":
        # Build chunks info with positions from chunk_level_results
        chunks_info = [
            {
                "chunk_idx": chunk_data.get("chunk_idx", 0),
                "text": chunk_data.get("chunk_text", ""),
                "start_char": chunk_data.get("start_char", -1),
                "end_char": chunk_data.get("end_char", -1),
            }
            for chunk_data in chunk_level_results
        ]

        document_summary: dict[str, Any] = {
            "language": language,
            "total_chunks": len(processed_chunks),
            "total_hpo_terms": len(term_level_results),
            "chunks": chunks_info,
            "hpo_terms": [
                _format_rich_summary_term(result) for result in term_level_results
            ],
        }
        if family_history_findings:
            document_summary["family_history_findings"] = [
                _format_rich_summary_term(result, include_experiencer=True)
                for result in family_history_findings
            ]
        if other_person_findings:
            document_summary["other_person_findings"] = [
                _format_rich_summary_term(result, include_experiencer=True)
                for result in other_person_findings
            ]
        summary = {"document": document_summary}
        # Format the JSON nicely
        formatted_json = json.dumps(summary, indent=2, ensure_ascii=False)
        typer.echo(formatted_json)

    else:  # csv_hpo_list
        # Create a CSV with HPO terms and chunk positions
        output = StringIO()
        fieldnames = [
            "hpo_id",
            "name",
            "confidence",
            "status",
            "chunk_idx",
            "chunk_text",
            "start_char",
            "end_char",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        # Build a lookup from chunk_idx to positions
        chunk_positions = {
            chunk_data.get("chunk_idx", -1): {
                "chunk_text": chunk_data.get("chunk_text", ""),
                "start_char": chunk_data.get("start_char", -1),
                "end_char": chunk_data.get("end_char", -1),
            }
            for chunk_data in chunk_level_results
        }

        for term in term_level_results:
            hpo_id = term.get("hpo_id") or term.get("id", "")
            confidence = term.get("confidence") or term.get("score", 0.0)
            status = term.get("status") or term.get("assertion_status", "")
            # Get chunk index from the term's evidence
            chunk_idx = term.get("chunks", [-1])[0] if term.get("chunks") else -1
            chunk_info = chunk_positions.get(chunk_idx, {})

            writer.writerow(
                {
                    "hpo_id": hpo_id,
                    "name": term.get("name", ""),
                    "confidence": confidence,
                    "status": status,
                    "chunk_idx": chunk_idx,
                    "chunk_text": chunk_info.get("chunk_text", ""),
                    "start_char": chunk_info.get("start_char", -1),
                    "end_char": chunk_info.get("end_char", -1),
                }
            )

        typer.echo(output.getvalue())

        # The columns have no place for the person, so the rows are the patient's.
        omitted = [
            f"{finding.get('hpo_id') or finding.get('id')} ({person})"
            for findings, person in (
                (family_history_findings, "family_history"),
                (other_person_findings, "other_person"),
            )
            for finding in findings or []
        ]
        if omitted:
            typer.secho(
                f"Warning: {len(omitted)} finding(s) about other people are not in "
                f"the CSV: {', '.join(omitted)}. Use --output-format json_lines to "
                "get them.",
                fg=typer.colors.YELLOW,
                err=True,
            )

    # Summary
    typer.secho(
        f"\nText processing completed. Found {len(term_level_results)} HPO terms "
        f"across {len(processed_chunks)} text chunks.",
        fg=typer.colors.GREEN,
        err=True,
    )
