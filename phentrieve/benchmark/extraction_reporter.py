"""Tabular reports over several extraction benchmark runs."""

from html import escape as escape_html
from typing import Any

_LATEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


class ExtractionReporter:
    """Generate reports for extraction benchmarks."""

    def __init__(self, output_format: str = "markdown"):
        self.output_format = output_format

    def generate_report(self, results: list[dict]) -> str:
        """Generate comprehensive benchmark report."""
        if self.output_format == "markdown":
            return self._markdown_report(results)
        elif self.output_format == "html":
            return self._html_report(results)
        elif self.output_format == "latex":
            return self._latex_report(results)
        else:
            raise ValueError(f"Unsupported output format: {self.output_format}")

    def _summary_table(self, results: list[dict]) -> tuple[list[str], list[list[str]]]:
        """Return the header and one row per run, shared by all output formats."""
        header = ["Model", "Micro F1", "Macro F1", "Precision", "Recall"]
        has_ontology_metrics = any(
            result.get("corpus_metrics", {}).get("ontology_metrics")
            for result in results
        )
        if has_ontology_metrics:
            header += ["Soft Micro F1", "Partial Micro F1"]
        header += ["Dataset", "Documents", "Scoring"]

        rows = []
        for result in results:
            metadata = result.get("metadata", {})
            corpus_metrics = result.get("corpus_metrics", {})
            micro = corpus_metrics.get("micro", {})
            macro = corpus_metrics.get("macro", {})
            row = [
                str(metadata.get("model", "Unknown")),
                f"{micro.get('f1', 0):.3f}",
                f"{macro.get('f1', 0):.3f}",
                f"{micro.get('precision', 0):.3f}",
                f"{micro.get('recall', 0):.3f}",
            ]
            if has_ontology_metrics:
                ontology_metrics = corpus_metrics.get("ontology_metrics") or {}
                for kind in ("soft", "partial"):
                    value = ontology_metrics.get(kind, {}).get("micro", {}).get("f1", 0)
                    row.append(f"{value:.3f}")
            row += [
                str(metadata.get("dataset", {}).get("dataset_name", "unknown")),
                self._documents(result),
                self._scoring(metadata),
            ]
            rows.append(row)
        return header, rows

    @staticmethod
    def _documents(result: dict[str, Any]) -> str:
        failed = result.get("metadata", {}).get("scoring", {}).get("failed_documents")
        count = str(len(result.get("results", [])))
        return f"{count} ({failed} failed)" if failed else count

    @staticmethod
    def _scoring(metadata: dict[str, Any]) -> str:
        """Describe the scoring rules; rows with different text are not comparable."""
        config = metadata.get("config", {})
        parts = [str(config.get("scoring_mode", "unknown mode"))]
        if config.get("include_assertions") is False:
            parts.append("IDs only")
        contract = metadata.get("scoring", {}).get("scoring_contract")
        parts.append(contract.rsplit("/", 1)[-1] if contract else "contract unknown")
        return ", ".join(parts)

    def _markdown_report(self, results: list[dict]) -> str:
        """Generate markdown report."""
        header, rows = self._summary_table(results)
        lines = ["# HPO Extraction Benchmark Report\n", "## Summary\n"]
        lines.append(f"| {' | '.join(header)} |")
        lines.append(f"|{'|'.join('-' * (len(name) + 2) for name in header)}|")
        lines += [
            f"| {' | '.join(cell.replace('|', chr(92) + '|') for cell in row)} |"
            for row in rows
        ]
        return "\n".join(lines) + "\n"

    def _html_report(self, results: list[dict]) -> str:
        """Generate HTML report."""
        header, rows = self._summary_table(results)

        def table_row(cells: list[str], tag: str) -> str:
            body = "".join(f"<{tag}>{escape_html(cell)}</{tag}>" for cell in cells)
            return f"<tr>{body}</tr>"

        return "\n".join(
            [
                "<!DOCTYPE html>",
                '<html lang="en">',
                '<head><meta charset="utf-8"><title>Extraction Report</title></head>',
                "<body>",
                "<h1>HPO Extraction Benchmark Report</h1>",
                "<table>",
                f"<thead>{table_row(header, 'th')}</thead>",
                "<tbody>",
                *(table_row(row, "td") for row in rows),
                "</tbody>",
                "</table>",
                "</body>",
                "</html>",
            ]
        )

    def _latex_report(self, results: list[dict]) -> str:
        """Generate LaTeX report."""
        header, rows = self._summary_table(results)

        def table_row(cells: list[str]) -> str:
            return " & ".join(cell.translate(_LATEX_ESCAPES) for cell in cells) + r" \\"

        return "\n".join(
            [
                r"\documentclass{article}",
                r"\title{HPO Extraction Benchmark Report}",
                r"\begin{document}",
                r"\maketitle",
                rf"\begin{{tabular}}{{{'l' * len(header)}}}",
                r"\hline",
                table_row(header),
                r"\hline",
                *(table_row(row) for row in rows),
                r"\hline",
                r"\end{tabular}",
                r"\end{document}",
            ]
        )
