#!/usr/bin/env python3
"""Summarize per-phase timing, token usage, and outliers for an LLM benchmark run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PHASES = (
    ("phase1_seconds", "Phase 1 (extraction)"),
    ("phase2a_seconds", "Phase 2A (retrieval)"),
    ("phase2b_local_seconds", "Phase 2B-local (routing)"),
    ("phase2b_llm_seconds", "Phase 2B-llm (mapping)"),
)


def _resolve_input_files(target: Path) -> tuple[str, list[Path]]:
    """Return a name for the report and the files that hold the records."""
    if target.is_file():
        return target.name, [target]
    if target.is_dir():
        for rel in ("predictions.json", "legacy/predictions.json"):
            candidate = target / rel
            if candidate.is_file():
                return candidate.name, [candidate]
        # Current runs write one file per document: predictions/<mode>/<doc>.json.
        # cases.jsonl exists there too, but has no phase timings.
        documents = sorted(target.glob("predictions/*/*.json"))
        if documents:
            return "predictions", documents
        candidate = target / "cases.jsonl"
        if candidate.is_file():
            return candidate.name, [candidate]
    raise FileNotFoundError(
        f"No predictions.json, predictions/<mode>/*.json or cases.jsonl at {target}"
    )


def _load_records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("prediction_records", "results", "cases"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if "doc_id" in data:
            return [data]
    raise ValueError(f"Unsupported benchmark artifact shape in {path}")


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _extract_doc_metrics(record: dict[str, Any]) -> dict[str, Any]:
    meta = _as_dict(record.get("metadata"))
    timing = _as_dict(meta.get("timing_breakdown")) or _as_dict(
        record.get("timing_breakdown")
    )
    usage = _as_dict(meta.get("token_usage")) or _as_dict(record.get("token_usage"))
    obs = _as_dict(meta.get("observability"))
    cost = _as_dict(meta.get("estimated_cost")) or _as_dict(
        record.get("estimated_cost")
    )
    total_seconds = float(
        timing.get("total_seconds")
        or meta.get("processing_time_seconds")
        or record.get("timing_seconds")
        or 0.0
    )
    requests = int(obs.get("request_count") or usage.get("api_calls") or 0)
    return {
        "doc_id": str(record.get("doc_id") or record.get("id") or "unknown"),
        "total_seconds": total_seconds,
        "phases": {key: float(timing.get(key, 0.0) or 0.0) for key, _ in PHASES},
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "cached_tokens": int(usage.get("cached_content_tokens", 0) or 0),
        "requests": requests,
        "cost": float(cost.get("total_cost", 0.0) or 0.0),
    }


def build_markdown_report(target: Path) -> str:
    source_name, files = _resolve_input_files(target)
    docs = [_extract_doc_metrics(rec) for file in files for rec in _load_records(file)]
    n = len(docs)
    if n == 0:
        return (
            f"# LLM Benchmark Profile ({source_name})\n\nNo document records found.\n"
        )

    total_time = sum(d["total_seconds"] for d in docs)
    total_in = sum(d["prompt_tokens"] for d in docs)
    total_out = sum(d["completion_tokens"] for d in docs)
    total_cached = sum(d["cached_tokens"] for d in docs)
    total_reqs = sum(d["requests"] for d in docs)
    total_cost = sum(d["cost"] for d in docs)
    cache_pct = (100.0 * total_cached / total_in) if total_in else 0.0

    lines = [
        f"# LLM Benchmark Profile (`{source_name}`)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Documents | {n} |",
        f"| Total wall time (s) | {total_time:.2f} |",
        f"| Avg wall time / doc (s) | {total_time / n:.2f} |",
        f"| Input tokens | {total_in:,} |",
        f"| Output tokens | {total_out:,} |",
        f"| Cached tokens | {total_cached:,} ({cache_pct:.1f}%) |",
        f"| Requests / doc | {total_reqs / n:.2f} ({total_reqs} total) |",
        f"| Estimated cost (USD) | ${total_cost:.4f} |",
        "",
        "## Per-Phase Wall Time",
        "",
        "| Phase | Total (s) | Avg / doc (s) | Share |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in PHASES:
        phase_total = sum(d["phases"][key] for d in docs)
        share = (100.0 * phase_total / total_time) if total_time else 0.0
        lines.append(
            f"| {label} | {phase_total:.2f} | {phase_total / n:.2f} | {share:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Top 5 Slowest Documents",
            "",
            "| Doc ID | Total (s) | Phase 1 (s) | Phase 2B-llm (s) | Requests |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for doc in sorted(docs, key=lambda d: d["total_seconds"], reverse=True)[:5]:
        lines.append(
            f"| {doc['doc_id']} | {doc['total_seconds']:.2f} | "
            f"{doc['phases']['phase1_seconds']:.2f} | "
            f"{doc['phases']['phase2b_llm_seconds']:.2f} | {doc['requests']} |"
        )

    use_cost = total_cost > 0
    cost_key = (
        (lambda d: (d["cost"], d["prompt_tokens"] + d["completion_tokens"]))
        if use_cost
        else (
            lambda d: (d["prompt_tokens"] + d["completion_tokens"], d["total_seconds"])
        )
    )
    lines.extend(
        [
            "",
            "## Top 5 Costliest Documents",
            "",
            "| Doc ID | Cost (USD) | Input tokens | Output tokens | Cached tokens |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for doc in sorted(docs, key=cost_key, reverse=True)[:5]:
        lines.append(
            f"| {doc['doc_id']} | ${doc['cost']:.4f} | "
            f"{doc['prompt_tokens']:,} | {doc['completion_tokens']:,} | "
            f"{doc['cached_tokens']:,} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile per-phase timings, tokens, and costs from an LLM benchmark run."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Benchmark output directory, predictions.json, or cases.jsonl file.",
    )
    args = parser.parse_args(argv)
    sys.stdout.write(build_markdown_report(args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
