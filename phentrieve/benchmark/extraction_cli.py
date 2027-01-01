"""CLI for HPO extraction benchmarking."""

import json
import logging
import math
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from phentrieve.benchmark.comparability import comparability_problems
from phentrieve.benchmark.extraction_benchmark import (
    ExtractionBenchmark,
    ExtractionConfig,
)
from phentrieve.benchmark.extraction_reporter import ExtractionReporter
from phentrieve.benchmark.result_store import create_run_layout
from phentrieve.config import (
    DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE_AGGREGATED,
    DEFAULT_MODEL,
    DEFAULT_MULTI_VECTOR,
)
from phentrieve.evaluation.extraction_metrics import ExtractionResult, _doc_metrics
from phentrieve.evaluation.statistics import (
    MIN_PAIRED_OBSERVATIONS,
    paired_permutation_test,
)

app = typer.Typer(
    help="Document-level HPO extraction benchmarking against gold annotations."
)
console = Console()
logger = logging.getLogger(__name__)


@app.command()
def run(
    test_path: Path = typer.Argument(
        ..., help="Path to test dataset JSON file or PhenoBERT directory"
    ),
    model: str = typer.Option(DEFAULT_MODEL, help="Embedding model to use"),
    language: str = typer.Option("en", help="Language code (en, de, es, fr, nl)"),
    output_dir: Path = typer.Option(
        Path("results"), help="Root directory for unique benchmark runs"
    ),
    dataset: str = typer.Option(
        "all",
        help="Dataset: all, GSC_plus, ID_68, GeneReviews, GSC, or CSC "
        "(only for directory input)",
    ),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Explicit run identifier; existing runs require --overwrite",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow reuse of an existing explicit run directory",
    ),
    averaging: str = typer.Option(
        "micro", help="Averaging strategy: micro, macro, or weighted"
    ),
    scoring_mode: str = typer.Option(
        "strict",
        "--scoring-mode",
        help="Scoring mode: strict (assertion-aware, default) or present-only "
        "(proband-present id-level; for legacy polarity-blind corpora).",
    ),
    multi_vector: bool = typer.Option(
        DEFAULT_MULTI_VECTOR,
        "--multi-vector/--no-multi-vector",
        help="Connect to the multi-vector index (default follows the project "
        "config). Use --no-multi-vector for a single-vector index.",
    ),
    include_assertions: bool = typer.Option(
        True, help="Include assertion detection in evaluation"
    ),
    bootstrap_ci: bool = typer.Option(
        True, help="Calculate bootstrap confidence intervals"
    ),
    bootstrap_samples: int = typer.Option(
        1000, help="Number of bootstrap samples for CI"
    ),
    chunk_threshold: float = typer.Option(
        DEFAULT_CHUNK_RETRIEVAL_THRESHOLD,
        help="Minimum similarity threshold for chunk retrieval",
    ),
    min_confidence: float = typer.Option(
        DEFAULT_MIN_CONFIDENCE_AGGREGATED,
        help="Minimum confidence for aggregated results",
    ),
    num_results: int = typer.Option(3, help="Number of HPO term candidates per chunk"),
    top_term_only: bool = typer.Option(
        False, help="Only keep top term per chunk (more precise, less recall)"
    ),
    detailed_output: bool = typer.Option(
        False,
        "--detailed-output",
        help="Generate detailed chunk-level analysis JSON (extraction_detailed_analysis.json)",
    ),
    ontology_aware_metrics: bool = typer.Option(
        False,
        "--ontology-aware-metrics/--no-ontology-aware-metrics",
        help="Calculate ontology-aware soft and partial benchmark metrics.",
    ),
    ontology_semantic_floor: float = typer.Option(
        0.30,
        "--ontology-semantic-floor",
        help="Minimum fallback semantic similarity for ontology-aware credit.",
    ),
    ontology_similarity_formula: str = typer.Option(
        "hybrid",
        "--ontology-similarity-formula",
        help="Ontology fallback similarity formula: hybrid or simple_resnik_like.",
    ),
    verbose: bool = typer.Option(
        False, "-v", "--verbose", help="Enable verbose output"
    ),
):
    """Run extraction benchmark on test dataset.

    Evaluates document-level HPO extraction against gold-standard annotations.
    Supports PhenoBERT directory format or single JSON files.

    Examples:
        phentrieve benchmark extraction run tests/data/en/phenobert/ --dataset GeneReviews
        phentrieve benchmark extraction run tests/data/en/phenobert/ --top-term-only
        phentrieve benchmark extraction run my_dataset.json --num-results 5

    The data bundled under tests/data/en/ only illustrates the format and is
    not suitable for reported results.
    """
    # Setup logging
    if verbose:
        logging.basicConfig(level=logging.INFO)
    else:
        logging.basicConfig(level=logging.WARNING)

    console.print("[bold cyan]Running extraction benchmark[/bold cyan]")
    console.print(f"Test path: {test_path}")
    console.print(f"Model: {model}")
    console.print(f"Language: {language}")
    if test_path.is_dir():
        console.print(f"Dataset: {dataset}")

    if not test_path.exists():
        console.print(f"[red]Error: Test path not found: {test_path}[/red]")
        raise typer.Exit(1)

    # Create config
    config = ExtractionConfig(
        model_name=model,
        language=language,
        averaging=averaging,
        scoring_mode=scoring_mode,
        multi_vector=multi_vector,
        include_assertions=include_assertions,
        bootstrap_ci=bootstrap_ci,
        bootstrap_samples=bootstrap_samples,
        chunk_retrieval_threshold=chunk_threshold,
        min_confidence_for_aggregated=min_confidence,
        num_results_per_chunk=num_results,
        top_term_per_chunk=top_term_only,
        dataset=dataset,
        detailed_output=detailed_output,
        ontology_aware_metrics=ontology_aware_metrics,
        ontology_semantic_floor=ontology_semantic_floor,
        ontology_similarity_formula=ontology_similarity_formula,
    )
    try:
        config.validate()
    except ValueError as e:
        console.print(f"[red]Error: {escape(str(e))}[/red]")
        raise typer.Exit(1) from e

    dataset_name = dataset if test_path.is_dir() else test_path.stem
    run_layout = create_run_layout(
        output_dir,
        "extraction",
        dataset_name,
        model,
        run_id=run_id,
        exact_run_id=run_id is not None,
        overwrite=overwrite,
        reset_existing=False,
    )

    # Initialize benchmark
    benchmark = ExtractionBenchmark(model, config=config)

    # Run benchmark
    with console.status("Processing documents..."):
        try:
            metrics = benchmark.run_benchmark(
                test_path,
                run_layout.legacy_dir,
                run_layout=run_layout,
            )
        except Exception as e:
            console.print(f"[red]Error running benchmark: {escape(str(e))}[/red]")
            if verbose:
                import traceback

                console.print(traceback.format_exc())
            raise typer.Exit(1)

    # Display results
    _display_results(metrics, averaging=config.averaging)
    summary = json.loads(run_layout.summary_path.read_text(encoding="utf-8"))
    if summary["failed_documents"]:
        console.print(
            f"[yellow]Extraction failed for {summary['failed_documents']} of "
            f"{summary['num_documents']} documents. They are scored as if nothing "
            "was found; see 'error' in cases.jsonl.[/yellow]"
        )
    console.print(f"\n[green]Results saved to {run_layout.run_dir}[/green]")


_GATED_METRICS = ("micro_f1", "micro_precision", "micro_recall")


def _regressions(
    baseline: dict[str, Any], candidate: dict[str, Any], tolerance: float
) -> list[str]:
    """Return a human-readable line per metric that dropped beyond tolerance."""
    out: list[str] = []
    for key in _GATED_METRICS:
        # Fail closed on a MISSING gated key on either side. Defaulting a missing
        # baseline metric to 0.0 would wave any non-negative candidate through
        # (0.0 - tol is never exceeded), silently passing a total regression when
        # the gate is pointed at a wrong-shape/legacy summary (e.g. the nested
        # extraction_results.json instead of the flat extraction_summary.json).
        if key not in baseline or key not in candidate:
            out.append(
                f"{key}: MISSING "
                f"(baseline={'present' if key in baseline else 'absent'}, "
                f"candidate={'present' if key in candidate else 'absent'})"
            )
            continue
        base = float(baseline[key])
        cand = float(candidate[key])
        # Fail closed: a NaN on either side makes the comparison meaningless, so
        # treat it as a regression rather than let it slip through (NaN < x is False).
        if math.isnan(base) or math.isnan(cand) or cand < base - tolerance:
            out.append(f"{key}: {cand:.4f} < baseline {base:.4f} (tol {tolerance})")
    return out


def _require_comparable(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    names: tuple[str, str],
    allow_incomparable: bool,
) -> list[str]:
    """Exit with code 2 unless both runs are comparable or the user overrides it."""
    problems = comparability_problems(first, second, names=names)
    if not problems:
        return problems
    color = "yellow" if allow_incomparable else "red"
    console.print(f"[{color}]NOT COMPARABLE[/{color}]")
    for problem in problems:
        console.print(f"  {problem}", markup=False)
    if not allow_incomparable:
        console.print(
            "Regenerate the results with the same version, dataset and settings, or "
            "pass --allow-incomparable to compare them anyway."
        )
        raise typer.Exit(2)
    console.print(
        "[yellow]Continuing because of --allow-incomparable; differences below may "
        "not reflect quality.[/yellow]"
    )
    return problems


@app.command(name="assert-no-regression")
def assert_no_regression(
    baseline: Path = typer.Option(..., help="Baseline extraction_summary.json"),
    candidate: Path = typer.Option(..., help="Candidate extraction_summary.json"),
    tolerance: float = typer.Option(0.0, help="Allowed absolute drop per metric"),
    allow_incomparable: bool = typer.Option(
        False,
        "--allow-incomparable",
        help="Gate even if the summaries differ in scoring contract, dataset or "
        "assertion scoring, or predate these fields. A scoring mode mismatch is "
        "always refused.",
    ),
):
    """Exit non-zero if the candidate regresses any gated metric vs the baseline.

    Exit code 1 means a regression, 2 that the summaries are not comparable.
    """
    base = json.loads(baseline.read_text())
    cand = json.loads(candidate.read_text())
    # Refuse to gate across scoring modes (e.g. present-only candidate vs strict
    # baseline): the metrics are not comparable and the gate would be meaningless.
    # Fail closed when EITHER file omits ``scoring_mode`` -- a missing mode makes
    # comparability unverifiable, and present-only metrics are systematically
    # higher than strict, so a mode-stripped present-only candidate would
    # otherwise pass a strict baseline. The golden path writes scoring_mode
    # unconditionally, so requiring it only rejects legacy/hand-edited summaries.
    base_mode = base.get("scoring_mode")
    cand_mode = cand.get("scoring_mode")
    if base_mode is None or cand_mode is None:
        console.print(
            f"[red]SCORING MODE MISSING[/red] baseline={base_mode!r} "
            f"candidate={cand_mode!r} -- both summaries must declare scoring_mode; "
            "regenerate them."
        )
        raise typer.Exit(2)
    if base_mode != cand_mode:
        console.print(
            f"[red]SCORING MODE MISMATCH[/red] baseline={base_mode!r} "
            f"candidate={cand_mode!r} -- regenerate one in the other's mode."
        )
        raise typer.Exit(2)
    _require_comparable(
        base,
        cand,
        names=("baseline", "candidate"),
        allow_incomparable=allow_incomparable,
    )
    regressions = _regressions(base, cand, tolerance)
    if regressions:
        console.print("[red]REGRESSION[/red]")
        for line in regressions:
            console.print(f"  {line}")
        raise typer.Exit(1)
    console.print("[green]No regression[/green]")


@app.command()
def compare(
    result1: Path = typer.Argument(..., help="First extraction_results.json file"),
    result2: Path = typer.Argument(..., help="Second extraction_results.json file"),
    output_file: Path | None = typer.Option(None, help="Save comparison to JSON"),
    allow_incomparable: bool = typer.Option(
        False,
        "--allow-incomparable",
        help="Compare even if the results differ in scoring contract, scoring mode, "
        "dataset or assertion scoring, or predate these fields.",
    ),
):
    """Compare two extraction benchmark results.

    Shows side-by-side metrics comparison and a paired permutation test on
    per-document metrics. Results with different scoring rules or datasets are
    refused with exit code 2.
    """
    console.print("[bold cyan]Comparing benchmark results[/bold cyan]")

    if not result1.exists():
        console.print(f"[red]Error: Result file not found: {result1}[/red]")
        raise typer.Exit(1)
    if not result2.exists():
        console.print(f"[red]Error: Result file not found: {result2}[/red]")
        raise typer.Exit(1)

    # Load results
    r1 = _load_results(result1)
    r2 = _load_results(result2)
    problems = _require_comparable(
        _scoring_fields(r1),
        _scoring_fields(r2),
        names=("result 1", "result 2"),
        allow_incomparable=allow_incomparable,
    )

    # Create comparison table
    table = Table(title="Extraction Benchmark Comparison")
    table.add_column("Metric", style="cyan")
    table.add_column("Result 1", style="magenta")
    table.add_column("Result 2", style="magenta")
    table.add_column("Difference", style="yellow")

    # Add metrics
    for metric in ["precision", "recall", "f1"]:
        val1 = r1.get("corpus_metrics", {}).get("micro", {}).get(metric, 0)
        val2 = r2.get("corpus_metrics", {}).get("micro", {}).get(metric, 0)
        diff = val2 - val1

        table.add_row(
            f"Micro {metric.capitalize()}",
            f"{val1:.3f}",
            f"{val2:.3f}",
            f"{diff:+.3f}" if diff != 0 else "=",
        )

    console.print(table)

    # Statistical significance test on per-document metrics
    significance: dict[str, dict[str, Any]] = {}
    if r1.get("results") and r2.get("results"):
        significance = _test_significance(r1, r2)

    # Save if requested
    if output_file:
        _save_comparison(r1, r2, output_file, significance, problems)
        console.print(f"[green]Comparison saved to {output_file}[/green]")


@app.command()
def report(
    results_dir: Path = typer.Argument(
        ..., help="Directory containing extraction_results.json files"
    ),
    output_format: str = typer.Option(
        "markdown", help="Output format: markdown, html, or latex"
    ),
    output_file: Path | None = typer.Option(None, help="Save report to file"),
):
    """Generate benchmark report from multiple runs.

    Aggregates results from all extraction_results.json files in the directory.
    """
    console.print("[bold cyan]Generating extraction benchmark report[/bold cyan]")

    if not results_dir.exists():
        console.print(f"[red]Error: Results directory not found: {results_dir}[/red]")
        raise typer.Exit(1)

    # Load all results in directory
    results = _load_all_results(results_dir)

    if not results:
        console.print("[yellow]No results found in directory[/yellow]")
        raise typer.Exit(1)

    # Generate report
    reporter = ExtractionReporter(output_format)
    report_content = reporter.generate_report(results)

    # Display or save
    if output_file:
        output_file.write_text(report_content)
        console.print(f"[green]Report saved to {output_file}[/green]")
    else:
        # Not console.print: it would wrap lines and interpret [brackets].
        typer.echo(report_content)


def _display_results(metrics, averaging: str = "micro"):
    """Display benchmark results in a table."""
    table = Table(title="Extraction Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Micro", style="magenta")
    table.add_column("Macro", style="green")
    table.add_column("Weighted", style="yellow")

    metric_names = ["precision", "recall", "f1"]
    for metric in metric_names:
        micro_val = metrics.micro.get(metric, 0)
        macro_val = metrics.macro.get(metric, 0)
        weighted_val = metrics.weighted.get(metric, 0)

        table.add_row(
            metric.capitalize(),
            f"{micro_val:.3f}",
            f"{macro_val:.3f}",
            f"{weighted_val:.3f}",
        )

    console.print(table)

    ontology_metrics = metrics.ontology_metrics
    if ontology_metrics is not None:
        ontology_table = Table(title="Ontology-Aware Benchmark Results")
        ontology_table.add_column("Metric", style="cyan")
        ontology_table.add_column("Micro F1", style="magenta")

        ontology_table.add_row(
            "Strict", f"{ontology_metrics.strict.micro.get('f1', 0):.3f}"
        )
        ontology_table.add_row(
            "Soft", f"{ontology_metrics.soft.micro.get('f1', 0):.3f}"
        )
        ontology_table.add_row(
            "Partial", f"{ontology_metrics.partial.micro.get('f1', 0):.3f}"
        )

        console.print(ontology_table)

    # Display confidence intervals if available
    if metrics.confidence_intervals:
        ci_table = Table(title=f"95% Confidence Intervals ({averaging.capitalize()})")
        ci_table.add_column("Metric", style="cyan")
        ci_table.add_column("Lower", style="green")
        ci_table.add_column("Upper", style="green")

        for metric in metric_names:
            if metric in metrics.confidence_intervals:
                lower, upper = metrics.confidence_intervals[metric]
                ci_table.add_row(metric.capitalize(), f"{lower:.3f}", f"{upper:.3f}")

        console.print(ci_table)


def _load_results(result_file: Path) -> dict[str, Any]:
    """Load results from JSON file."""
    with open(result_file) as f:
        return json.load(f)  # type: ignore[no-any-return]


def _scoring_fields(results: dict[str, Any]) -> dict[str, Any]:
    """Return the comparability fields of an ``extraction_results.json`` payload."""
    metadata = results.get("metadata", {})
    config = metadata.get("config", {})
    return {
        # Files from before the scoring block only record these two.
        "scoring_mode": config.get("scoring_mode"),
        "include_assertions": config.get("include_assertions"),
        **metadata.get("scoring", {}),
    }


def _load_all_results(results_dir: Path) -> list:
    """Load all result files from directory."""
    results = []
    for file_path in sorted(results_dir.glob("**/extraction_results.json")):
        with open(file_path) as f:
            results.append(json.load(f))
    return results


def _paired_documents(
    r1: dict[str, Any], r2: dict[str, Any]
) -> tuple[list[tuple[ExtractionResult, ExtractionResult]], str | None]:
    """Pair both runs' documents, or say why the per-document scores do not pair."""
    runs: list[dict[str, ExtractionResult]] = []
    for name, run_results in (("result 1", r1), ("result 2", r2)):
        items = run_results.get("results", [])
        documents = {
            str(item["doc_id"]): ExtractionResult(
                doc_id=str(item["doc_id"]),
                predicted=[(str(h), str(a)) for h, a in item.get("predicted", [])],
                gold=[(str(h), str(a)) for h, a in item.get("gold", [])],
                complete=item.get("complete", True),
            )
            for item in items
        }
        if len(documents) != len(items):
            return [], f"document IDs repeat in {name}"
        runs.append(documents)
    docs1, docs2 = runs
    if docs1.keys() != docs2.keys():
        shared = len(docs1.keys() & docs2.keys())
        return [], (
            f"the runs cover different documents ({len(docs1)} and {len(docs2)}, "
            f"{shared} shared)"
        )
    pairs = [(docs1[doc_id], docs2[doc_id]) for doc_id in docs1]
    if any(set(first.gold) != set(second.gold) for first, second in pairs):
        return [], "the runs were scored against different gold terms"
    return pairs, None


def _test_significance(
    r1: dict[str, Any], r2: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Run a paired permutation test on the per-document scores of two runs."""
    console.print("\n[bold]Statistical Significance (Paired Permutation Test)[/bold]")

    pairs, reason = _paired_documents(r1, r2)
    if reason is not None:
        console.print(f"  Not tested: {reason}.")
        return {}

    scores1 = [_doc_metrics(first) for first, _ in pairs]
    scores2 = [_doc_metrics(second) for _, second in pairs]
    significance_results: dict[str, dict[str, Any]] = {}
    for column, metric in enumerate(["precision", "recall", "f1"]):
        outcome = paired_permutation_test(
            [score[column] for score in scores1],
            [score[column] for score in scores2],
        )
        significance_results[metric] = {
            "p_value": outcome.p_value,
            "significant": outcome.significant,
            "num_documents": outcome.n_pairs,
        }
        if outcome.p_value is None:
            console.print(
                f"  {metric}: insufficient data ({outcome.n_pairs} documents, "
                f"at least {MIN_PAIRED_OBSERVATIONS} needed)"
            )
            continue
        status = "significant (p < 0.05)" if outcome.significant else "NOT significant"
        console.print(f"  {metric}: p={outcome.p_value:.4f} - {status}")
    return significance_results


def _save_comparison(
    r1: dict,
    r2: dict,
    output_file: Path,
    significance: dict[str, dict[str, Any]],
    comparability_problems: list[str],
) -> None:
    """Save comparison results to file."""
    comparison: dict[str, Any] = {
        "result1": {
            "model": r1.get("metadata", {}).get("model", "unknown"),
            "metrics": r1.get("corpus_metrics", {}),
        },
        "result2": {
            "model": r2.get("metadata", {}).get("model", "unknown"),
            "metrics": r2.get("corpus_metrics", {}),
        },
        "differences": {},
        "significance": significance,
        "comparability_problems": comparability_problems,
    }

    # Calculate differences
    for metric in ["precision", "recall", "f1"]:
        val1 = r1.get("corpus_metrics", {}).get("micro", {}).get(metric, 0)
        val2 = r2.get("corpus_metrics", {}).get("micro", {}).get(metric, 0)
        comparison["differences"][metric] = val2 - val1

    with open(output_file, "w") as f:
        json.dump(comparison, f, indent=2)
