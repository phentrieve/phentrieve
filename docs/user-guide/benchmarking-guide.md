# Benchmarking Guide

This page shows the concrete benchmark commands for retrieval, document
extraction, and LLM full-text validation.

## Retrieval Benchmark

Use the canonical German single-term datasets for official retrieval
comparisons:

```bash
phentrieve benchmark run \
  --test-file tests/data/benchmarks/german/570terms_german.json \
  --model-name "FremyCompany/BioLORD-2023-M" \
  --results-dir results
```

```bash
phentrieve benchmark run \
  --test-file tests/data/benchmarks/german/200cases_o3_v1.json \
  --model-name "FremyCompany/BioLORD-2023-M" \
  --results-dir results
```

The default benchmark remains the small smoke dataset for fast local checks:

```bash
phentrieve benchmark run \
  --test-file tests/data/benchmarks/german/tiny_v1.json \
  --model-name "sentence-transformers/LaBSE" \
  --results-dir results
```

The command names every model that could not be evaluated and then exits with code 1,
also if other models succeeded. `benchmark compare-vectors` does the same for its
modes. If only some queries failed, the run is reported as `partial`.

Each model run receives its own directory. Use `--run-id baseline` for a stable
name. Reusing that name requires the explicit `--overwrite` option.

## GSC And CSC Extraction Benchmarks

!!! warning "Bundled corpus copies are deprecated"
    The converted copies under `tests/data/en/raghpo_paper/` and
    `tests/data/en/phenobert/` are deprecated and no longer maintained. They
    stay only as format fixtures for the tests, and removal is planned for a
    later release. The PhenoBERT copy is known to be incomplete (#520): `ID_68`
    has 678 of 866 upstream annotation rows. Known data-quality findings for
    the RAG-HPO copy are tracked in #130. Do not use the bundled copies for
    reported results; bring your own data in the same format. The commands
    below only illustrate the workflow.

The canonical text-fragment corpora are the converted RAG-HPO `GSC` and `CSC`
sets under `tests/data/en/raghpo_paper/`. They are legacy polarity-blind
corpora, so use `present-only` scoring while leaving assertion detection
enabled:

```bash
phentrieve benchmark extraction run tests/data/en/raghpo_paper \
  --dataset GSC \
  --model "FremyCompany/BioLORD-2023-M" \
  --language en \
  --scoring-mode present-only \
  --output-dir results
```

```bash
phentrieve benchmark extraction run tests/data/en/raghpo_paper \
  --dataset CSC \
  --model "FremyCompany/BioLORD-2023-M" \
  --language en \
  --scoring-mode present-only \
  --output-dir results
```

Use `GSC_plus`, `ID_68`, and `GeneReviews` under
`tests/data/en/phenobert/` for regression and diagnostic runs.

### Comparing Extraction Runs

`benchmark extraction compare` shows two runs side by side, and
`benchmark extraction assert-no-regression` gates a candidate against a baseline
(exit code 1: regression, 2: not comparable). Both refuse summaries that differ in
scoring contract, scoring mode, assertion scoring, dataset or gold terms, that do
not record these fields, or that contain failed documents. Pass
`--allow-incomparable` to look at the numbers anyway; `assert-no-regression` still
refuses a different scoring mode.

`compare` tests significance with a paired permutation test on per-document
metrics. It gives no verdict for fewer than six documents.

### Scoring Contract

Summaries record the version of the scoring rules as `scoring_contract`. Version 3
(`phentrieve-scoring-contract/v3`) changed the following, so scores are not
comparable with those of earlier versions:

- Obsolete and alternative gold HPO IDs are mapped to active IDs. This needs an HPO
  database that contains the alternative IDs. Bundles published before this version
  do not: the run then warns and records `gold_canonicalization.applied: false`.
  `phentrieve data prepare --force` builds a database that has them.
- A completely processed document without gold terms and without predictions
  scores 1.0 instead of 0.0 in per-document (macro and weighted) metrics.
- A prediction with an unrecognized assertion counts as `UNCERTAIN`, not as
  `PRESENT`.
- A prediction with the assertion `other` is never scored.
- Findings of relatives are scored as `FAMILY_HISTORY`. A phenotype that is ruled out
  in a relative ("Family history is negative for epilepsy.") is not scored.
- `benchmark llm` scores a JSON file whose gold states assertions as annotated,
  without the assertion projection of a corpus, unless `--dataset` names one.
- `benchmark llm` scores gold that can only say "present" as present-only: only
  `PRESENT` predictions count, so a correctly reported exclusion or relative's
  finding is no false positive. This applies to `expected_hpo_ids` lists, documents
  whose gold terms have no `assertion`, `GSC_plus`, and `ID_68` (`GSC` and `CSC` were
  scored this way before). `scoring_identity.assertion_projection` records the rule.

## Run Artifacts

Retrieval, extraction, and LLM full-text runs use this hierarchy:

```text
results/
  retrieval/<dataset>/<model>/<run-id>/
  extraction/<dataset>/<model>/<run-id>/
  llm/<dataset>/<model>/<run-id>/
```

The important files are:

- `manifest.json`: run identity, dataset checksum, model, configuration, status,
  and machine-readable artifact locations.
- `summary.json`: aggregate metrics and per-case arrays used by comparisons and
  the standard benchmark graphics.
- `terms.jsonl`: ranked or extracted HPO terms, scores, gold membership, and
  TP/FP/FN outcomes. Extraction records distinguish pipeline predictions from
  evaluated predictions and identify whether a term was removed by the chunk
  threshold, chunk selection, aggregation confidence, or scoring mode, or not
  scored because it is ruled out in a relative (`excluded_in_relative`). Use
  this for term-level analysis.
- `cases.jsonl`: query/document inputs, predictions, per-case metrics, timings,
  and errors. Use this for statistical analysis.
- `diagnostics/chunks.jsonl`: extraction chunks and every returned top-N
  candidate before thresholding. This is diagnostic material rather than the
  primary result. Extraction only; absent for retrieval and LLM runs.
- `legacy/`: the previous summary JSON, CSV, and extraction result formats.
  Retrieval and extraction only.
- `predictions/<llm-mode>/`, `traces/<llm-mode>/`, and `metrics/`: per-document
  LLM predictions, per-document pipeline traces, and an aggregate metrics JSON.
  LLM runs only. Traces are always written; `--capture-phase1-debug` adds the
  phase-1 retrieval detail to them rather than enabling them.

Retrieval and extraction currently publish manifest schema v1. LLM runs publish
schema v2, whose canonical inventory contains the SHA-256 digest of every
artifact in the active generation. Authoritative LLM artifacts live in immutable
`.generations/<generation-id>/` directories. A generation becomes current only
when the root `manifest.json` is atomically replaced; interrupted publication
therefore leaves the previous manifest and generation usable. Fixed-root files
and the direct `summary`, `checkpoint`, `metrics`, `term_results`,
`case_results`, `llm_predictions`, and `llm_traces` keys are compatibility
working copies or aliases. Consumers must follow the paths in `manifest.json`
and verify their hashes rather than treating fixed-root files as authoritative.
Code that iterates every v2 artifact entry must deduplicate by `path`; aliases
are lookup entries, not additional files.

LLM manifests separate identities according to what they describe:

- `source_sha256` hashes the selected source files exactly as stored.
- `input_sha256` hashes the model-visible document identifiers and text after
  loading and selection.
- the gold hashes identify positive-only, assertion-aware, and ID-only scoring
  labels independently of model input.
- `projection_sha256` identifies the effective mapped assertion projection or
  the normalized-passthrough fallback used by `all` and custom dataset names.
- `execution_fingerprint` identifies inputs that can change inference, including
  document order, prompts, resolved provider/model settings, seed, and retrieval
  assets. Provider endpoint credentials are redacted and excluded; URL path and
  query behavior remain identity-bearing through opaque hashes rather than raw
  persisted values. Known environment-provided secrets are also removed before
  hashing.
- `scoring_fingerprint` identifies gold labels, selected documents, and scoring
  projection. Both fingerprints include the normalized runtime-package source
  digest, while package version and Git provenance remain descriptive metadata.

Gold assertions are normalized once to the canonical `PRESENT`, `ABSENT`,
`UNCERTAIN`, and `FAMILY_HISTORY` vocabulary. Known aliases such as `affirmed`
and `negated` are accepted, and `normal` counts as `ABSENT`; an unknown explicit gold assertion is rejected
instead of silently becoming present. Aggregate `all` runs preserve each
document's source-dataset projection.

Comparison and visualization commands discover structured runs recursively and
still accept old flat summary directories. Both compare dense retrieval metrics,
so they only ever load `retrieval` runs; pointing them at a results root that
also holds extraction and LLM runs is safe:

```bash
phentrieve benchmark compare --summaries-dir results
phentrieve benchmark visualize --summaries-dir results
```

When `--results-dir` is omitted for retrieval, `PHENTRIEVE_RESULTS_DIR` or the
configured user results directory is used. Extraction defaults to the local
`results/` root.

## LLM Full-Text Benchmark

The primary LLM benchmark workflow uses the converted PhenoBERT full-text
corpus under `tests/data/en/phenobert/`. The benchmark instantiates the LLM
pipeline directly and does not go through the FastAPI quota layer.

An LLM benchmark requires an installed retrieval bundle with a valid
`manifest.json`, embedding-model identity, HPO version, and checksum entries for
`hpo_data.db` and `indexes/`. Every declared bundle path and checksum is verified
before execution. The benchmark then loads the exact model name, model revision,
remote-code trust policy, code revision, vector mode, and index directory from
that verified bundle; changing bundle bytes or runtime metadata changes the
execution identity. Install a published bundle and inspect it before starting a
run:

```bash
phentrieve data download --model bge-m3 --hpo-version v2026-06-23
phentrieve data status
```

Use the bundle appropriate for the experiment. To assert the expected ontology
explicitly, pass `--evaluation-hpo-version`; the command rejects a value that
does not match the installed retrieval bundle:

```bash
phentrieve benchmark llm \
  --test-file tests/data/en/phenobert \
  --dataset GeneReviews \
  --llm-model gemini-2.5-flash \
  --evaluation-hpo-version v2026-06-23
```

The converted corpus contains these dataset subsets:

- `GSC_plus`
- `ID_68`
- `GeneReviews`
- `all`

The RAG-HPO `GSC` and `CSC` sets under `tests/data/en/raghpo_paper/` are also
supported (see [GSC And CSC Extraction Benchmarks](#gsc-and-csc-extraction-benchmarks)
for background on the corpora).

For a corpus directory, `--dataset` selects the subset and defaults to
`GeneReviews`. For a single JSON file it has no default: the file is scored as
annotated, or present-only if its gold carries no assertions (see
[Scoring Contract](#scoring-contract)). Naming a corpus applies the assertion rules
of that corpus.

Like retrieval and extraction runs, each invocation writes to its own
`results/llm/<dataset>/<model>/<run-id>/` directory (see
[Run Artifacts](#run-artifacts)): `manifest.json`, `summary.json`,
`terms.jsonl`, `cases.jsonl`, plus the LLM-specific `predictions/`, `traces/`,
and `metrics/` artifacts. Use `--run-id` for a stable name; reusing that name
requires the explicit `--overwrite` option. For LLM runs, `--overwrite` means
resume only when the preserved checkpoint has matching fingerprints and full
configuration. Validation happens before existing artifacts are cleared. A
pre-v2 or otherwise incompatible checkpoint is rejected without modifying the
run; choose a new `--run-id` or deliberately remove the old run directory to
start fresh. Missing and non-object checkpoints are also rejected for an
existing run. Resume additionally requires the same normalized runtime-package
source digest; package version, Git commit, and dirty state are descriptive
provenance. While a run is unfinished, its checkpoint is an append-only
`checkpoint.jsonl` with one line per document; the published generation contains
`checkpoint.json`. `--output-dir` (default `results`) sets the result root.
Only one process may publish a given explicit `--run-id` at a time; concurrent
writers must use distinct run IDs.

Provider base URLs must be absolute HTTP(S) endpoints. Fragments are rejected;
userinfo, raw paths, and raw query values are never persisted. Sensitive query
keys are explicitly redacted, while other path/query behavior is represented by
opaque SHA-256 values. Provider failures are stored as stable public error
codes/messages, while raw exception details remain log-only.

Provider seeds are best-effort because support depends on the selected provider
and model. When supplied through `--llm-seed`, the resolved seed is included in
the execution fingerprint and passed to the runtime provider.

## Corpus Acquisition And Conversion

!!! warning "Converters are deprecated"
    `scripts/convert_phenobert_data.py` and
    `scripts/convert_raghpo_paper_data.py` are deprecated and no longer
    maintained. The PhenoBERT converter drops annotation rows whose fifth
    column holds a text label (#520) and will not be repaired, so a rebuilt
    corpus is incomplete in the same way as the bundled copy.

If you need to rebuild the corpus, use the reproducible PhenoBERT download and
conversion workflow already documented in this repo:

- `scripts/PHENOBERT-DOWNLOAD-GUIDE.md`
- `scripts/README.md`
- `scripts/convert_phenobert_data.py`

Typical conversion flow:

```bash
python scripts/convert_phenobert_data.py \
  --phenobert-data /path/to/PhenoBERT/phenobert/data \
  --output tests/data/en/phenobert \
  --hpo-data data/hpo_core_data
```

Use a specific upstream PhenoBERT commit for reproducibility and keep the
generated `conversion_report.json`.

## Legacy Smoke Datasets

The small JSON files under `tests/data/benchmarks/` remain useful for quick
smoke validation, but they are not the primary full-text benchmark workflow.

```bash
phentrieve benchmark llm \
  --test-file tests/data/benchmarks/german/tiny_v1.json \
  --llm-model gemini-2.5-flash
```

Provider and model selection are CLI parameters. Use `.env` for keys, not for
per-run model switching:

```bash
uv run --env-file .env phentrieve benchmark llm \
  --test-file tests/data/benchmarks/german/tiny_v1.json \
  --llm-provider openrouter \
  --llm-model meta-llama/llama-3.1-70b-instruct
```

For multi-model smoke runs, keep one model id per line and let the helper call
the same benchmark command for each model:

```text
# models.txt
meta-llama/llama-3.1-70b-instruct
google/gemini-3.1-flash-lite
```

```bash
uv run python scripts/run_llm_model_benchmarks.py \
  --test-file tests/data/benchmarks/german/tiny_v1.json \
  --models-file models.txt \
  --output-dir data/results/openrouter-smoke \
  -- --language en
```

Token cost estimates are already integrated into the LLM benchmark. For
`--llm-provider openrouter`, Phentrieve fetches current model pricing from
OpenRouter's Models API when no manual pricing is supplied. The fetched
per-token `prompt`, `completion`, and `input_cache_read` prices are converted to
Phentrieve's per-1M-token accounting fields.

You can override pricing directly:

```bash
uv run --env-file .env phentrieve benchmark llm \
  --test-file tests/data/benchmarks/german/tiny_v1.json \
  --llm-provider openrouter \
  --llm-model meta-llama/llama-3.1-70b-instruct \
  --input-cost-per-1m-tokens "$INPUT_PRICE_PER_1M" \
  --output-cost-per-1m-tokens "$OUTPUT_PRICE_PER_1M"
```

or with `--pricing-config path/to/pricing.json`. Manual pricing and pricing
config files take precedence over the OpenRouter fetch. If the fetch fails, the
benchmark still runs and cost estimates remain `null`.

## Example CLI LLM Run

```bash
phentrieve text process --input-file clinical_note.txt \
  --extraction-backend llm \
  --llm-model gemini-3.1-flash-lite-preview
```

## API Quota Environment

These variables matter for API and frontend validation. They do not gate the
direct benchmark command above.

```bash
export PHENTRIEVE_ENV=production
export PHENTRIEVE_TRUSTED_PROXY_CIDRS="127.0.0.1/32,10.0.0.0/8"
export PHENTRIEVE_LLM_DAILY_LIMIT=3
export PHENTRIEVE_LLM_QUOTA_DB_PATH="../data/app/llm_quota.db"
```
