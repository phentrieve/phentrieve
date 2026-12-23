# CLI Usage Guide

Phentrieve provides a comprehensive command-line interface (CLI) built with Typer for accessing all its functionality. This guide covers the main commands and their options.

## Command Structure

Phentrieve commands follow this general structure:

```bash
phentrieve <command> <subcommand> [options]
```

## Global Options

Placed directly after `phentrieve`, before the command:

*   `--version`: Show version information and exit
*   `--show-resolved-config`: Print the option values of `query` and `text` commands with their sources to stderr before running

Available for all commands:

*   `--help`: Show help message for any command

## Profiles

Most commands accept `--profile NAME` to apply a preset bundle of options
defined in `phentrieve.yaml`. See [Configuration Profiles](./configuration-profiles.md)
for the full guide.

## Available Commands

### Data Management

```bash
# Download and process HPO data
phentrieve data prepare

# Or install published data with a vector index
phentrieve data list-bundles
phentrieve data download

# Show what is installed
phentrieve data status
```

### Index Management

```bash
# Build index for a specific model
phentrieve index build --model-name "FremyCompany/BioLORD-2023-M"

# Build indexes for all supported models
phentrieve index build --all-models

# Build a single-vector index instead of the default multi-vector index
phentrieve index build --no-multi-vector

# Replace an existing index
phentrieve index build --recreate
```

Indexes are stored in `<data directory>/indexes` unless `PHENTRIEVE_INDEX_DIR` or
`index_dir` in `phentrieve.yaml` names another directory. Earlier versions used
`~/.phentrieve/hpo_chroma_index`; indexes there are still found, with a warning.

`phentrieve data download` installs a multi-vector bundle if one is published for the
model. It stops if that would delete the index of another model in the data directory; pass
`--force` to replace it. If only the other index type of the same model is replaced, the
previous indexes are moved to `indexes.previous-<time>` in the data directory.

### Interactive Querying

The query command allows you to find HPO terms that match a given text:

```bash
# Launch interactive query mode
phentrieve query --interactive

# Query with specific text
phentrieve query "The patient shows microcephaly and seizures"
```

#### Query Options

- `--similarity-threshold`: Minimum similarity score (0-1) to show results (default: 0.3)
- `--num-results`: Maximum number of results to display (default: 10)
- `--model-name`: Embedding model to use (default: "FremyCompany/BioLORD-2023-M")
- `--profile`, `-P`: Apply a named profile from `phentrieve.yaml`. See [Configuration Profiles](./configuration-profiles.md).

For interactive mode (`phentrieve query --interactive`), the same `--profile`
option applies. The built-in `interactive` profile
is auto-selected by `phentrieve text interactive` when no `--profile` is
given; pass `--profile default` to swap to strict thresholds.

### Text Processing

Process research phenotype text to extract HPO terms with advanced pipeline:

```bash
# Basic processing with default strategy
phentrieve text process "The research note mentions arachnodactyly but no scoliosis"

# Process with specific chunking strategy
phentrieve text process "..." --strategy sliding_window_punct_conj_cleaned

# Output as JSON Lines for machine parsing (useful for pipelines)
phentrieve text process "..." --output-format json_lines

# Process from file and save to file
phentrieve text process --input-file notes.txt --output-format json_lines > results.jsonl

# Override sliding window parameters for fine-tuning
phentrieve text process "..." \
  --strategy sliding_window_punct_conj_cleaned \
  --window-size 10 \
  --step-size 2 \
  --threshold 0.4 \
  --min-segment 5
```

#### Available Chunking Strategies

*   **`simple`**: Paragraph → Sentence splitting (fastest, least granular)
*   **`sliding_window`**: Semantic sliding window only
*   **`sliding_window_punct_conj_cleaned`** (Default): Full pipeline with:
    - Paragraph splitting
    - Sentence splitting
    - Fine-grained punctuation splitting
    - Conjunction splitting
    - Semantic sliding window
    - Final chunk cleaning

#### Output Formats

*   **`json_lines`** (Default): JSON Lines format - one JSON object per line (machine-readable)
*   **`rich_json_summary`**: Rich JSON with complete metadata (human + machine readable)
*   **`csv_hpo_list`**: CSV format with HPO IDs and labels (spreadsheet-friendly)

Example JSON Lines output:
```json
{"id":"HP:0002650","name":"Scoliosis","score":0.99,"confidence":0.99,"assertion_status":"negated","chunks":[1],"rank":1}
{"id":"HP:0001166","name":"Arachnodactyly","score":0.94,"confidence":0.94,"assertion_status":"affirmed","chunks":[0],"rank":2}
{"chunk_results":[{"chunk_idx":0,"chunk_text":"Patient has arachnodactyly","matches":[{"id":"HP:0001166","name":"Arachnodactyly","score":0.94,"assertion_status":"affirmed"}]}]}
```

There is one line per HPO term found in the text (shortened here), then a line with the
matches of each chunk under `chunk_results`. Earlier versions named that key
`aggregated_hpo_terms`. Findings about other people follow on lines of their own under
`family_history_findings` and `other_person_findings`.

#### Text Processing Options

- `--min-confidence`: Minimum similarity score threshold (0.0-1.0, default: 0.3)
- `--top-term-per-chunk`: Return only the highest-scoring HPO term per chunk (boolean)
- `--strategy`: Chunking strategy (see above)
- `--language`: Text language (en, de, es, fr, nl). Default: detected, see [Precedence](./configuration-profiles.md#precedence)
- `--output-format`: Output format (json_lines, rich_json_summary, csv_hpo_list)
- `--profile`, `-P`: Apply a named profile from `phentrieve.yaml`. See [Configuration Profiles](./configuration-profiles.md).

**Adaptive Re-Chunking Flags** (opt-in; see [Adaptive Re-Chunking](./adaptive-rechunking.md)):

- `--adaptive-rechunking` / `--no-adaptive-rechunking`: Enable adaptive re-chunking for poor-quality chunks (default: disabled).
- `--adaptive-rechunking-quality-threshold FLOAT`: Override the top-1 quality floor (default: 0.55).
- `--adaptive-rechunking-margin-threshold FLOAT`: Override the minimum top-1 minus top-2 margin (default: 0.03).
- `--adaptive-rechunking-max-depth INT`: Override the recursion cap (default: 2).

When enabled, chunks whose retrieval is poor (low top-1 AND low margin) are
subdivided into sentence-bounded sub-chunks and re-queried. The full set of
knobs (e.g. `min_chunk_chars`, `score_improvement_gate`) is reachable via
`phentrieve.yaml` or a profile. See
[Adaptive Re-Chunking](./adaptive-rechunking.md) for the trigger semantics,
encoder-calibration warning, cost envelope, and worked examples.

**Sliding Window Parameters** (override config for all strategies using sliding window):
- `--window-size`: Window size in tokens (default: 7)
- `--step-size`: Step size in tokens (default: 1)
- `--threshold`: Semantic similarity threshold for splitting (default: 0.5)
- `--min-segment`: Minimum segment length in words (default: 3)

**Advanced Options**:
- `--input-file`, `-i`: Read text from file instead of argument

### HPO Term Similarity

Calculate semantic similarity between two specific HPO terms:

```bash
# Calculate similarity between two HPO terms
phentrieve similarity calculate HP:0001250 HP:0001251 --formula hybrid
```

#### Similarity Options

- `--formula`: Similarity formula to use (`hybrid` or `simple_resnik_like`)

### Benchmarking

Run benchmarks to evaluate model performance:

```bash
# Run a benchmark with default settings
phentrieve benchmark run

# Run a benchmark with a specific model
phentrieve benchmark run --model-name "FremyCompany/BioLORD-2023-M"
```

#### Benchmarking Options

- `--model-name`: Model to benchmark
- `--test-file`: Path to test cases file
- `--results-dir`: Directory to save benchmark results
- `--no-multi-vector`: Benchmark the single-vector index
- `--cpu`: Do not use the GPU, which is used automatically if available

## Getting Help

For any command, you can add `--help` to see available options:

```bash
phentrieve --help
phentrieve query --help
phentrieve text process --help
```

## Environment Variables

Phentrieve's behavior can be configured through environment variables:

- `PHENTRIEVE_DATA_ROOT_DIR`: Base directory for all Phentrieve data
- `PHENTRIEVE_DATA_DIR`: Directory of the HPO database
- `PHENTRIEVE_INDEX_DIR`: Directory for vector indexes
- `PHENTRIEVE_RESULTS_DIR`: Directory for benchmark results
