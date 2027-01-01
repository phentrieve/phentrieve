"""
Benchmark orchestration module for running HPO retrieval evaluations from the CLI.

This module provides a high-level interface for running benchmark evaluations
for HPO term retrieval, supporting both single-model and multi-model evaluations.
"""

import functools
import logging
import os
from pathlib import Path
from typing import Any

from phentrieve.config import (
    BENCHMARK_DATA_DIR,
    BENCHMARK_MODELS,
    DEFAULT_AGGREGATION_STRATEGY,
    DEFAULT_BENCHMARK_FILE,
    DEFAULT_DETAILED_SUBDIR,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
    DEFAULT_SUMMARIES_SUBDIR,
)
from phentrieve.data_processing.test_data_loader import create_sample_test_data
from phentrieve.evaluation.runner import compare_models, run_evaluation
from phentrieve.utils import (
    generate_collection_name,
    get_default_data_dir,
    get_default_index_dir,
    get_default_results_dir,
    resolve_data_path,
    select_installed_index_type,
)

# Set up logging
logger = logging.getLogger(__name__)


def ensure_directories_exist(results_dir: Path | None = None) -> None:
    """Create necessary output directories if they don't exist."""
    if results_dir is None:
        data_dir = get_default_data_dir()
        results_dir = data_dir / "results"
    summaries_dir = results_dir / DEFAULT_SUMMARIES_SUBDIR
    detailed_dir = results_dir / DEFAULT_DETAILED_SUBDIR
    for directory in [results_dir, summaries_dir, detailed_dir]:
        if not directory.exists():
            logger.info(f"Creating directory: {directory}")
            directory.mkdir(parents=True, exist_ok=True)


def orchestrate_benchmark(
    test_file: str | None = None,
    model_name: str = DEFAULT_MODEL,
    model_list: str | None = None,
    all_models: bool = False,
    similarity_threshold: float = 0.1,
    cpu: bool = False,
    detailed: bool = False,
    output: str | None = None,
    debug: bool = False,
    create_sample: bool = False,
    trust_remote_code: bool = False,
    similarity_formula: str = "hybrid",
    index_dir_override: str | None = None,
    results_dir_override: str | None = None,
    # Multi-vector parameters (Issue #136)
    multi_vector: bool | None = False,
    aggregation_strategy: str = DEFAULT_AGGREGATION_STRATEGY,
    overwrite: bool = False,
    run_id: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """
    Run benchmark evaluations for HPO term retrieval.

    Args:
        test_file: Path to test cases JSON file
        model_name: Name of the embedding model to evaluate
        model_list: Comma-separated list of models to benchmark
        all_models: Run benchmarks for all models defined in BENCHMARK_MODELS
        similarity_threshold: Minimum similarity threshold for results filtering
        cpu: Force CPU usage even if GPU is available
        detailed: Show detailed per-test-case results
        output: Output CSV file for detailed results
        debug: Whether to enable debug logging
        create_sample: Create a sample test dataset if ``test_file`` does not exist;
            an existing file is used unchanged
        trust_remote_code: Whether to trust remote code when loading the model
        similarity_formula: Formula to use for ontology semantic similarity calculation ('hybrid' or 'simple_resnik_like')
        multi_vector: Use the multi-vector index with component-level aggregation, or
            the single-vector index. None selects, for each model, the configured type
            if it is installed and otherwise the other one.
        aggregation_strategy: Strategy for aggregating component scores in multi-vector mode

    Returns:
        The benchmark result, or a list with one result per model if several models
        were requested. A model that could not be evaluated is represented by
        ``{"model_name", "status": "failed", "error"}``. None if there is no test file.
    """
    # Set up logging
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )

    # Resolve paths
    results_dir = resolve_data_path(
        results_dir_override, "results_dir", get_default_results_dir
    )

    # Ensure output directories exist
    ensure_directories_exist(results_dir)

    # Set default test file if not provided
    searched_paths: list[Path] = []
    if not test_file:
        from pathlib import Path

        project_root = Path(__file__).parent.parent.parent
        test_file = str(project_root / BENCHMARK_DATA_DIR / DEFAULT_BENCHMARK_FILE)
    else:
        # If test_file is a relative path (doesn't start with /), resolve it relative to BENCHMARK_DATA_DIR
        from pathlib import Path

        test_file_path = Path(test_file)
        if not test_file_path.is_absolute():
            project_root = Path(__file__).parent.parent.parent
            resolved_path = project_root / BENCHMARK_DATA_DIR / test_file
            searched_paths.append(resolved_path)
            if resolved_path.exists():
                test_file = str(resolved_path)
                logger.debug(f"Resolved relative test file path to: {test_file}")
        searched_paths.append(test_file_path.absolute())

    if os.path.exists(test_file):
        if create_sample:
            logger.warning(
                "Not creating sample test data: %s already exists and is used as is",
                test_file,
            )
    elif create_sample:
        logger.info(f"Creating sample test data: {test_file}")
        create_sample_test_data(test_file)
    else:
        logger.error(
            "Test file not found: %s. Use --create-sample to create a small sample "
            "dataset there.",
            " or ".join(str(path) for path in searched_paths) or test_file,
        )
        return None

    # Determine device
    device = "cpu" if cpu else None

    # Determine which models to run
    models_to_run: list[str] = []
    if all_models:
        models_to_run = BENCHMARK_MODELS
        logger.info(f"Running benchmarks for all {len(models_to_run)} models")
    elif model_list:
        models_to_run = [model.strip() for model in model_list.split(",")]
        logger.info(
            f"Running benchmark on {len(models_to_run)} models: {', '.join(models_to_run)}"
        )
    else:
        models_to_run = [model_name]
        logger.info(f"Running benchmark on single model: {model_name}")

    # Run benchmark for each model
    results_list = []
    for model_name in models_to_run:
        logger.info(f"Benchmarking model: {model_name}")

        try:
            use_multi_vector = (
                select_installed_index_type(model_name, DEFAULT_MULTI_VECTOR)
                if multi_vector is None
                else multi_vector
            )
            logger.info(
                f"Using the {'multi' if use_multi_vector else 'single'}-vector index"
            )
            collection_name = generate_collection_name(model_name)
            if use_multi_vector:
                collection_name = f"{collection_name}_multi"
            index_dir = resolve_data_path(
                index_dir_override,
                "index_dir",
                functools.partial(get_default_index_dir, collection_name),
            )
            results = run_evaluation(
                model_name=model_name,
                test_file=test_file,
                similarity_threshold=similarity_threshold,
                debug=debug,
                device=device,
                trust_remote_code=trust_remote_code,
                save_results=True,
                results_dir=results_dir,
                index_dir=index_dir,
                similarity_formula=similarity_formula,
                multi_vector=use_multi_vector,
                aggregation_strategy=aggregation_strategy,
                overwrite=overwrite,
                run_id=run_id,
            )

        except Exception as e:
            logger.error(f"Error running benchmark for model {model_name}: {e}")
            results = None
            error = str(e) or type(e).__name__
        else:
            error = "no results, see the log"

        if results:
            results_list.append(results)
            logger.info(f"Finished benchmark for model: {model_name}")
        else:
            # Reported to the caller: a missing model must not look like a success.
            results_list.append(
                {"model_name": model_name, "status": "failed", "error": error}
            )

    # Generate comparison if we have multiple results
    scored_results = [result for result in results_list if "error" not in result]
    if len(scored_results) > 1:
        comparison_df = compare_models(scored_results)

        # Display and save comparison results
        logger.info("\n===== Benchmark Comparison =====")
        logger.info(f"Models evaluated: {len(scored_results)}")
        logger.info(f"Test file: {test_file}")
        logger.info(f"Similarity threshold: {similarity_threshold}")
        logger.info("\nModel Comparison:")
        logger.info(f"\n{comparison_df}")

        # Save comparison to CSV if file path provided
        if output:
            output_path = output
        else:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(results_dir / f"benchmark_comparison_{timestamp}.csv")

        # Save comparison to CSV
        comparison_df.to_csv(output_path)
        logger.info(f"\nComparison table saved to {output_path}")

    return results_list if len(results_list) > 1 else results_list[0]
