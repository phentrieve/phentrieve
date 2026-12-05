"""Disease and gene ranking CLI commands (`phentrieve disease rank`)."""

from __future__ import annotations

import csv
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal, TextIO

import typer

app = typer.Typer(
    no_args_is_help=True,
    help="Rank rare diseases or genes from HPO profiles or GA4GH Phenopackets (research use).",
)


@app.callback()
def _disease_callback() -> None:
    """Rank rare diseases or genes from HPO profiles or GA4GH Phenopackets."""


def _parse_terms_from_payload(
    payload: Any, default_case_id: str
) -> tuple[str, list[tuple[str, str | None]]]:
    """Parse GA4GH Phenopacket v2 JSON or HPO profile JSON into (case_id, [(hpo_id, assertion)])."""
    if isinstance(payload, list):
        items: Any = payload
        case_id = default_case_id
    elif isinstance(payload, dict):
        case_id = str(payload.get("id") or payload.get("case_id") or default_case_id)
        if "phenotypicFeatures" in payload:
            raw_pfs = payload.get("phenotypicFeatures")
            if raw_pfs is None:
                return case_id, []
            if not isinstance(raw_pfs, list):
                raise ValueError("phenotypicFeatures must be a JSON list")
            out: list[tuple[str, str | None]] = []
            for pf in raw_pfs:
                if not isinstance(pf, dict):
                    raise ValueError("Each phenotypicFeature must be a JSON object")
                pf_type = pf.get("type")
                if not isinstance(pf_type, dict):
                    raise ValueError("phenotypicFeature.type must be a JSON object")
                tid = pf_type.get("id")
                if isinstance(tid, str) and tid.strip():
                    assertion = "excluded" if pf.get("excluded") else "affirmed"
                    out.append((tid.strip(), assertion))
            return case_id, out
        items = (
            payload.get("terms")
            if "terms" in payload
            else payload.get("aggregated_hpo_terms")
            if "aggregated_hpo_terms" in payload
            else payload.get("hpo_terms")
            if "hpo_terms" in payload
            else payload.get("hpo_ids", [])
        )
        if items is None:
            items = []
        if not isinstance(items, list):
            raise ValueError("Profile terms field must be a JSON list")
    else:
        raise ValueError(f"Unsupported input JSON type: {type(payload).__name__}")

    terms: list[tuple[str, str | None]] = []
    for entry in items:
        if isinstance(entry, str):
            if entry.strip():
                terms.append((entry.strip(), "affirmed"))
        elif isinstance(entry, dict):
            tid = entry.get("hpo_id") or entry.get("id") or entry.get("term_id")
            if not isinstance(tid, str) or not tid.strip():
                continue
            if entry.get("excluded") is True:
                assertion = "excluded"
            else:
                raw = (
                    entry.get("assertion")
                    or entry.get("assertion_status")
                    or entry.get("status")
                )
                assertion = str(raw) if raw is not None else "affirmed"
            terms.append((tid.strip(), assertion))
        else:
            raise ValueError(f"Unsupported term entry type: {type(entry).__name__}")
    return case_id, terms


def _iter_input_cases(
    inputs: list[Path],
) -> list[tuple[str, list[tuple[str, str | None]]]]:
    """Expand files, directories of *.json, JSONL files, or '-' (stdin) into cases."""
    cases: list[tuple[str, list[tuple[str, str | None]]]] = []
    for item in inputs:
        if str(item) == "-":
            raw = sys.stdin.read().strip()
            if not raw:
                continue
            try:
                cases.append(_parse_terms_from_payload(json.loads(raw), "stdin"))
            except json.JSONDecodeError:
                if "\n" not in raw:
                    raise
                for line_no, line in enumerate(raw.splitlines(), start=1):
                    stripped = line.strip()
                    if stripped:
                        cases.append(
                            _parse_terms_from_payload(
                                json.loads(stripped), f"stdin:{line_no}"
                            )
                        )
            continue
        if item.is_dir():
            for child in sorted(item.glob("*.json")):
                data = json.loads(child.read_text(encoding="utf-8"))
                cases.append(_parse_terms_from_payload(data, child.stem))
            continue
        if not item.is_file():
            raise FileNotFoundError(f"Input path not found: {item}")
        if item.suffix.lower() == ".jsonl":
            for line_no, line in enumerate(
                item.read_text(encoding="utf-8").splitlines(), start=1
            ):
                stripped = line.strip()
                if not stripped:
                    continue
                data = json.loads(stripped)
                cases.append(_parse_terms_from_payload(data, f"{item.stem}:{line_no}"))
        else:
            data = json.loads(item.read_text(encoding="utf-8"))
            cases.append(_parse_terms_from_payload(data, item.stem))
    return cases


def _parse_top_k(raw: str) -> int | None:
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return None
    val = int(cleaned)
    if val < 1:
        raise ValueError("--top-k must be >= 1 or 'all'")
    return val


@app.command("rank")
def rank_cmd(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            help="Phenopacket v2 JSON, HPO profile JSON, JSONL batch, directory of *.json, or '-' for stdin.",
        ),
    ],
    level: Annotated[
        Literal["disease", "gene"],
        typer.Option("--level", "-l", help="Rank diseases or genes."),
    ] = "disease",
    top_k: Annotated[
        str,
        typer.Option(
            "--top-k",
            "-k",
            help="Number of results to return, or 'all' for full universe.",
        ),
    ] = "20",
    include_uncertain: Annotated[
        bool,
        typer.Option("--include-uncertain", help="Score uncertain terms as present."),
    ] = False,
    explanations: Annotated[
        bool,
        typer.Option(
            "--explanations/--no-explanations",
            help="Include per-row term-match explanations (disable for fast --top-k all batch runs).",
        ),
    ] = True,
    data_dir: Annotated[
        str | None,
        typer.Option("--data-dir", help="Custom Phentrieve data directory."),
    ] = None,
    index_dir: Annotated[
        Path | None,
        typer.Option("--index-dir", help="Explicit disease index directory."),
    ] = None,
    fmt: Annotated[
        Literal["json", "jsonl", "tsv"],
        typer.Option(
            "--output-format", "-f", help="Output format: json, jsonl, or tsv."
        ),
    ] = "json",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write output to file instead of stdout."),
    ] = None,
) -> None:
    """Rank diseases or genes for one or more HPO profiles / GA4GH Phenopackets."""
    from phentrieve.cli.utils import emit_research_use_notice
    from phentrieve.disease_matching import (
        IndexNotAvailableError,
        ProfileTerm,
        load_index,
        rank,
    )
    from phentrieve.disease_matching.index import default_index_dir

    emit_research_use_notice()
    try:
        parsed_top_k = _parse_top_k(top_k)
        cases = _iter_input_cases(inputs)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        typer.secho(f"Invalid input: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    resolved_index_dir = index_dir or default_index_dir(data_dir)
    try:
        index = load_index(resolved_index_dir)
    except IndexNotAvailableError as error:
        typer.secho(str(error), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_cm: Any = output.open("w", encoding="utf-8", newline="")
    else:
        out_cm = nullcontext(sys.stdout)

    with out_cm as stream:
        out_fh: TextIO = stream
        tsv_writer: csv.DictWriter[str] | None = None
        if fmt == "tsv":
            cols = (
                ["case_id", "rank", "disease_id", "label", "score", "p_value", "genes"]
                if level == "disease"
                else [
                    "case_id",
                    "rank",
                    "gene",
                    "ncbi_gene_id",
                    "score",
                    "p_value",
                    "best_disease_id",
                    "best_disease_label",
                ]
            )
            tsv_writer = csv.DictWriter(
                out_fh, fieldnames=cols, delimiter="\t", lineterminator="\n"
            )
            tsv_writer.writeheader()

        json_records: list[dict[str, Any]] = []
        for case_id, raw_terms in cases:
            terms = [ProfileTerm(hpo_id, assertion) for hpo_id, assertion in raw_terms]
            res = rank(
                index,
                terms,
                level=level,
                top_k=parsed_top_k,
                include_uncertain=include_uncertain,
                include_explanations=explanations,
                score_decimals=None,
            )
            if fmt == "tsv" and tsv_writer is not None:
                if level == "disease":
                    for d_row in res.diseases:
                        tsv_writer.writerow(
                            {
                                "case_id": case_id,
                                "rank": d_row.rank,
                                "disease_id": d_row.disease_id,
                                "label": d_row.label,
                                "score": d_row.score,
                                "p_value": ""
                                if d_row.p_value is None
                                else d_row.p_value,
                                "genes": ",".join(d_row.genes),
                            }
                        )
                else:
                    for g_row in res.genes:
                        tsv_writer.writerow(
                            {
                                "case_id": case_id,
                                "rank": g_row.rank,
                                "gene": g_row.gene,
                                "ncbi_gene_id": g_row.ncbi_gene_id or "",
                                "score": g_row.score,
                                "p_value": ""
                                if g_row.p_value is None
                                else g_row.p_value,
                                "best_disease_id": g_row.best_disease_id,
                                "best_disease_label": g_row.best_disease_label,
                            }
                        )
            elif fmt == "jsonl":
                payload = asdict(res)
                payload["case_id"] = case_id
                out_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            else:
                payload = asdict(res)
                payload["case_id"] = case_id
                json_records.append(payload)

        if fmt == "json":
            body: Any = json_records[0] if len(json_records) == 1 else json_records
            out_fh.write(json.dumps(body, ensure_ascii=False, indent=2) + "\n")
