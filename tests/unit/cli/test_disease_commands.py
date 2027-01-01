"""Unit tests for `phentrieve disease rank` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phentrieve.cli import app
from tests.unit.disease_matching.conftest import build_mini

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def mini_index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("disease_index")
    build_mini().save(path)
    return path


def test_disease_rank_phenopacket_json_and_tsv(
    tmp_path: Path, mini_index_dir: Path
) -> None:
    pp = tmp_path / "case1.json"
    pp.write_text(
        json.dumps(
            {
                "id": "case-001",
                "phenotypicFeatures": [
                    {"type": {"id": "HP:0000003"}, "excluded": False},
                    {"type": {"id": "HP:0000020"}, "excluded": False},
                    {"type": {"id": "HP:0000011"}, "excluded": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    out_json = tmp_path / "out.json"
    res = runner.invoke(
        app,
        [
            "disease",
            "rank",
            str(pp),
            "--index-dir",
            str(mini_index_dir),
            "--level",
            "gene",
            "--top-k",
            "all",
            "--no-explanations",
            "--output",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["case_id"] == "case-001"
    assert data["level"] == "gene"
    assert data["excluded"] == ["HP:0000011"]
    assert len(data["genes"]) == 3
    assert data["genes"][0]["gene"] == "GENEA"
    assert data["genes"][0]["explanation"] is None
    assert 0.0 < data["genes"][0]["p_value"] <= 1.0

    # TSV output on batch directory
    out_tsv = tmp_path / "out.tsv"
    res_tsv = runner.invoke(
        app,
        [
            "disease",
            "rank",
            str(pp),
            "--index-dir",
            str(mini_index_dir),
            "--level",
            "disease",
            "--top-k",
            "all",
            "--no-explanations",
            "--output-format",
            "tsv",
            "--output",
            str(out_tsv),
        ],
    )
    assert res_tsv.exit_code == 0, res_tsv.output
    lines = out_tsv.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("case_id\trank\tdisease_id\t")
    assert len(lines) == 4  # header + 3 folded diseases


def test_disease_rank_batch_jsonl_and_missing_index(
    tmp_path: Path, mini_index_dir: Path
) -> None:
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        json.dumps({"case_id": "c1", "terms": [{"hpo_id": "HP:0000003"}]})
        + "\n"
        + json.dumps({"case_id": "c2", "terms": ["HP:0000012"]})
        + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "ranks.jsonl"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "disease",
            "rank",
            str(batch),
            "--index-dir",
            str(mini_index_dir),
            "--output-format",
            "jsonl",
            "--no-explanations",
            "--output",
            str(out_jsonl),
        ],
    )
    assert res.exit_code == 0, res.output
    rows = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["case_id"] for r in rows] == ["c1", "c2"]

    bad = runner.invoke(
        app,
        ["disease", "rank", str(batch), "--index-dir", str(tmp_path / "missing")],
    )
    assert bad.exit_code == 1


def test_disease_rank_directory_stdin_and_malformed_json(
    tmp_path: Path, mini_index_dir: Path
) -> None:
    batch_dir = tmp_path / "cases"
    batch_dir.mkdir()
    (batch_dir / "a.json").write_text(
        json.dumps({"id": "dir-a", "terms": ["HP:0000003"]}), encoding="utf-8"
    )
    (batch_dir / "b.json").write_text(
        json.dumps({"id": "dir-b", "terms": ["HP:0000012"]}), encoding="utf-8"
    )
    runner = CliRunner()
    out_tsv = tmp_path / "dir.tsv"
    res_dir = runner.invoke(
        app,
        [
            "disease",
            "rank",
            str(batch_dir),
            "--index-dir",
            str(mini_index_dir),
            "--level",
            "gene",
            "--top-k",
            "all",
            "--no-explanations",
            "--output-format",
            "tsv",
            "--output",
            str(out_tsv),
        ],
    )
    assert res_dir.exit_code == 0, res_dir.output
    tsv_lines = out_tsv.read_text(encoding="utf-8").splitlines()
    assert len(tsv_lines) == 1 + 2 * 3  # header + 2 cases * 3 genes

    # Stdin ('-') support: single JSON and multi-line JSONL
    res_stdin = runner.invoke(
        app,
        [
            "disease",
            "rank",
            "-",
            "--index-dir",
            str(mini_index_dir),
            "--no-explanations",
        ],
        input=json.dumps({"id": "from-stdin", "hpo_ids": ["HP:0000003"]}),
    )
    assert res_stdin.exit_code == 0, res_stdin.output
    assert '"case_id": "from-stdin"' in res_stdin.stdout

    jsonl_stdin = (
        json.dumps({"case_id": "s1", "terms": ["HP:0000003"]})
        + "\n"
        + json.dumps({"case_id": "s2", "terms": ["HP:0000012"]})
        + "\n"
    )
    res_stdin_jsonl = runner.invoke(
        app,
        [
            "disease",
            "rank",
            "-",
            "--index-dir",
            str(mini_index_dir),
            "--no-explanations",
            "--output-format",
            "jsonl",
        ],
        input=jsonl_stdin,
    )
    assert res_stdin_jsonl.exit_code == 0, res_stdin_jsonl.output
    rows = [json.loads(line) for line in res_stdin_jsonl.stdout.strip().splitlines()]
    assert [r["case_id"] for r in rows] == ["s1", "s2"]

    # Malformed shapes exit cleanly with code 1 (no raw traceback)
    for bad_payload in (
        {"terms": 123},
        {"phenotypicFeatures": [{"type": "HP:0000003"}]},
    ):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
        res_bad = runner.invoke(
            app,
            ["disease", "rank", str(bad_file), "--index-dir", str(mini_index_dir)],
        )
        assert res_bad.exit_code == 1
        assert res_bad.exception is None or isinstance(res_bad.exception, SystemExit)


def test_disease_rank_names_what_it_leaves_out(mini_index_dir: Path) -> None:
    args = ["disease", "rank", "-", "--index-dir", str(mini_index_dir), "-f", "tsv"]
    runner = CliRunner()

    empty = runner.invoke(app, args, input="")
    assert empty.exit_code == 1
    assert empty.stdout == ""
    assert "the input is empty" in empty.stderr

    packet = {
        "id": "p",
        "phenotypicFeatures": [
            {"type": {"id": "HP:0000003"}},
            {"type": {"label": "Seizure"}},
        ],
    }
    unnamed = runner.invoke(app, args, input=json.dumps(packet))
    assert unnamed.exit_code == 0, unnamed.output
    assert "without an HPO ID: Seizure" in unnamed.stderr

    terms = [
        {"hpo_id": "HP:0000003"},
        {"hpo_id": "HP:0000012", "assertion": "uncertain"},
    ]
    hedged = runner.invoke(app, args, input=json.dumps(terms))
    assert hedged.exit_code == 0, hedged.output
    assert "not scored: HP:0000012 (uncertain)" in hedged.stderr
