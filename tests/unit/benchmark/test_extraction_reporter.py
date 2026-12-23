import pytest

from phentrieve.benchmark.extraction_reporter import ExtractionReporter

pytestmark = pytest.mark.unit


def test_markdown_report_includes_ontology_metric_columns():
    reporter = ExtractionReporter(output_format="markdown")

    report = reporter.generate_report(
        [
            {
                "metadata": {"model": "demo-model"},
                "corpus_metrics": {
                    "micro": {"precision": 0.5, "recall": 0.6, "f1": 0.55},
                    "macro": {"f1": 0.45},
                    "ontology_metrics": {
                        "soft": {"micro": {"f1": 0.75}},
                        "partial": {"micro": {"f1": 0.80}},
                    },
                },
            }
        ]
    )

    assert "Soft Micro F1" in report
    assert "Partial Micro F1" in report
    assert "| demo-model | 0.550 | 0.450 | 0.500 | 0.600 | 0.750 | 0.800 |" in report


def _run(model: str, **scoring) -> dict:
    return {
        "metadata": {
            "model": model,
            "dataset": {"dataset_name": "my_set"},
            "config": {"scoring_mode": "strict", "include_assertions": False},
            "scoring": {
                "scoring_contract": "phentrieve-scoring-contract/v3",
                **scoring,
            },
        },
        "corpus_metrics": {"micro": {"f1": 0.123}, "macro": {"f1": 0.456}},
        "results": [{}, {}],
    }


def test_reports_name_dataset_scoring_rules_and_failed_documents():
    report = ExtractionReporter().generate_report([_run("a", failed_documents=1)])

    assert "| my_set | 2 (1 failed) | strict, IDs only, v3 |" in report


def test_html_report_contains_escaped_results():
    report = ExtractionReporter("html").generate_report([_run("a<b>&c"), _run("d")])

    assert "<td>a&lt;b&gt;&amp;c</td>" in report
    assert "<td>0.123</td>" in report
    assert report.count("<tr>") == 3


def test_latex_report_contains_escaped_results():
    report = ExtractionReporter("latex").generate_report([_run("50%_a&b")])

    assert r"50\%\_a\&b & 0.123 & 0.456" in report
    columns = report.split(r"\begin{tabular}{", 1)[1].split("}", 1)[0]
    row = next(line for line in report.splitlines() if "0.123" in line)
    assert len(columns) == row.replace(r"\&", "").count("&") + 1
