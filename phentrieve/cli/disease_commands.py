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


Case = tuple[str, list[tuple[str, str | None]]]

_TERM_KEYS = ("terms", "aggregated_hpo_terms", "hpo_terms", "hpo_ids")
# Records of `text process --output-format json_lines` besides the terms.
_TEXT_PROCESS_EXTRAS = (
    "chunk_results",
    "family_history_findings",
    "other_person_findings",
)


def _is_excluded(entry: dict[str, Any]) -> bool:
    """Read an ``excluded`` flag strictly: neither polarity may be guessed."""
    flag = entry.get("excluded")
    if flag is None or isinstance(flag, bool):
        return bool(flag)
    if str(flag).strip().lower() in ("true", "false"):
        return str(flag).strip().lower() == "true"
    raise ValueError(f"excluded must be true or false, got {flag!r}")


def _is_patient_finding(entry: dict[str, Any]) -> bool:
    """False for findings about relatives, other people or an unclear person."""
    experiencer = entry.get("experiencer")
    return not experiencer or str(experiencer).strip().lower() in (
        "proband",
        "patient",
    )


def _parse_term_entry(entry: Any) -> tuple[str, str | None] | None:
    """Read one profile term; None if it is empty or not about the patient."""
    if isinstance(entry, str):
        return (entry.strip(), "affirmed") if entry.strip() else None
    if not isinstance(entry, dict):
        raise ValueError(f"Unsupported term entry type: {type(entry).__name__}")
    if not _is_patient_finding(entry):
        return None
    tid = entry.get("hpo_id") or entry.get("id") or entry.get("term_id")
    if not isinstance(tid, str) or not tid.strip():
        raise ValueError(f"Term entry has no HPO ID: {json.dumps(entry)[:80]}")
    if _is_excluded(entry):
        return tid.strip(), "excluded"
    status_keys = [
        key for key in ("assertion", "assertion_status", "status") if key in entry
    ]
    if not status_keys:
        return tid.strip(), "affirmed"
    # A status that is there but empty means "not determined", not "present"
    raw = next((entry[key] for key in status_keys if entry[key]), "uncertain")
    return tid.strip(), str(raw)


def _parse_terms_from_payload(payload: Any, default_case_id: str) -> Case:
    """Parse one case: a GA4GH Phenopacket v2, an HPO profile or a list of terms."""
    case_id = default_case_id
    if isinstance(payload, list):
        items: Any = payload
    elif isinstance(payload, dict):
        case_id = str(payload.get("id") or payload.get("case_id") or default_case_id)
        # `text process --output-format rich_json_summary` nests its terms
        document = payload.get("document")
        if isinstance(document, dict) and "hpo_terms" in document:
            payload = document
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
                    assertion = "excluded" if _is_excluded(pf) else "affirmed"
                    out.append((tid.strip(), assertion))
            return case_id, out
        key = next((name for name in _TERM_KEYS if name in payload), None)
        if key is None:
            raise ValueError(
                f"{default_case_id}: no HPO terms found. Expected a Phenopacket "
                f"(phenotypicFeatures) or one of these keys: {', '.join(_TERM_KEYS)}."
            )
        items = payload[key]
        if items is None:
            items = []
        if not isinstance(items, list):
            raise ValueError("Profile terms field must be a JSON list")
    else:
        raise ValueError(f"Unsupported input JSON type: {type(payload).__name__}")

    others = [
        str(entry.get("hpo_id") or entry.get("id"))
        for entry in items
        if isinstance(entry, dict) and not _is_patient_finding(entry)
    ]
    if others:
        typer.echo(
            f"Warning: {case_id}: ignoring findings not attributed to the patient: "
            f"{', '.join(others)}",
            err=True,
        )
    parsed = (_parse_term_entry(entry) for entry in items)
    return case_id, [term for term in parsed if term is not None]


def _is_text_process_record(record: Any) -> bool:
    """True for a line of `text process --output-format json_lines` output.

    Such output describes one text: a line per term, then the chunks and the
    findings about other people.
    """
    if not isinstance(record, dict) or "phenotypicFeatures" in record:
        return False
    if any(key in record for key in _TEXT_PROCESS_EXTRAS):
        return True
    chunks = record.get("aggregated_hpo_terms")  # former key of the chunks
    if isinstance(chunks, list) and any(
        isinstance(chunk, dict) and "matches" in chunk and "chunk_idx" in chunk
        for chunk in chunks
    ):
        return True
    term_id = record.get("hpo_id") or record.get("id")
    return (
        isinstance(term_id, str)
        and term_id.upper().startswith("HP:")
        and not any(key in record for key in _TERM_KEYS)
    )


def _parse_input_text(text: str, name: str, *, is_jsonl: bool = False) -> list[Case]:
    """Parse one JSON document, or JSON Lines with one case per line."""
    if not is_jsonl:
        try:
            records = [json.loads(text)]
        except json.JSONDecodeError:
            if "\n" not in text.strip():
                raise
            is_jsonl = True
    if is_jsonl:
        numbered = [
            (line_no, json.loads(line))
            for line_no, line in enumerate(text.splitlines(), start=1)
            if line.strip()
        ]
        records = [record for _, record in numbered]

    from_text_process = [_is_text_process_record(record) for record in records]
    if records and all(from_text_process):
        terms = [
            record
            for record in records
            if not any(
                key in record for key in (*_TEXT_PROCESS_EXTRAS, "aggregated_hpo_terms")
            )
        ]
        return [_parse_terms_from_payload(terms, name)]
    if any(from_text_process):
        raise ValueError(
            f"{name}: mixes 'text process' output with other records. "
            "Use one file per text."
        )
    if is_jsonl:
        return [
            _parse_terms_from_payload(record, f"{name}:{line_no}")
            for line_no, record in numbered
        ]
    return [_parse_terms_from_payload(records[0], name)]


def _iter_input_cases(inputs: list[Path]) -> list[Case]:
    """Expand files, directories of *.json, JSONL files, or '-' (stdin) into cases."""
    cases: list[Case] = []
    for item in inputs:
        if str(item) == "-":
            raw = sys.stdin.read()
            if raw.strip():
                cases.extend(_parse_input_text(raw, "stdin"))
            continue
        if not item.is_dir() and not item.is_file():
            raise FileNotFoundError(f"Input path not found: {item}")
        for path in sorted(item.glob("*.json")) if item.is_dir() else [item]:
            cases.extend(
                _parse_input_text(
                    path.read_text(encoding="utf-8"),
                    path.stem,
                    is_jsonl=path.suffix.lower() == ".jsonl",
                )
            )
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
            help=(
                "Phenopacket v2 JSON, HPO profile JSON, JSONL batch, 'text process' "
                "output (json_lines, rich_json_summary or phenopacket_v2_json), "
                "directory of *.json, or '-' for stdin."
            ),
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
