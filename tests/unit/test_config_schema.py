"""phentrieve.yaml is validated by one schema, for the loader and the CLI alike."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from phentrieve.config_schema import PhentrieveConfig, check_config

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCheckConfig:
    def test_valid_settings_pass_through(self):
        raw = {
            "default_model": "BAAI/bge-m3",
            "benchmark": {"k_values": [1, 5], "similarity_threshold": 0.2},
            "multi_vector": {"component_weights": {"label": 1}},
            "profiles": {"p": {"num_results": 3}},
        }

        check = check_config(raw)

        assert check.data == raw
        assert check.errors == []
        assert check.warnings == []

    def test_several_errors_in_one_list_keep_the_rest_of_the_section(self):
        check = check_config(
            {
                "benchmark": {
                    "k_values": [0, -1],
                    "models": [1, 2],
                    "similarity_threshold": 0.4,
                }
            }
        )
        assert check.data == {"benchmark": {"similarity_threshold": 0.4}}
        assert [error.split(":")[0] for error in check.errors] == [
            "'benchmark.k_values'",
            "'benchmark.models'",
        ]

    @pytest.mark.parametrize("raw", [None, {}])
    def test_empty_file(self, raw):
        check = check_config(raw)
        assert (check.data, check.errors, check.warnings) == ({}, [], [])

    def test_section_without_value_is_not_set(self):
        check = check_config({"extraction": None, "output": {"format_query": None}})
        assert check.errors == []
        assert check.data.get("extraction", {}) == {}

    @pytest.mark.parametrize("raw", [["a"], "text", 3])
    def test_top_level_must_be_a_mapping(self, raw):
        check = check_config(raw)
        assert check.data == {}
        assert "mapping" in check.errors[0]

    @pytest.mark.parametrize(
        ("raw", "path"),
        [
            ({"default_top_k": "many"}, "default_top_k"),
            ({"default_top_k": True}, "default_top_k"),
            ({"min_similarity_threshold": 1.5}, "min_similarity_threshold"),
            ({"benchmark": {"k_values": []}}, "benchmark.k_values"),
            ({"benchmark": {"k_values": [1, "x"]}}, "benchmark.k_values"),
            ({"benchmark": {"models": "BAAI/bge-m3"}}, "benchmark.models"),
            ({"benchmark": 5}, "benchmark"),
            ({"ontology": {"finding_roots": ["seizure"]}}, "ontology.finding_roots"),
            ({"similarity_formula": "resnik"}, "similarity_formula"),
            ({"output": {"format_process": "xml"}}, "output.format_process"),
        ],
    )
    def test_invalid_value_is_reported_and_left_out(self, raw, path):
        check = check_config({**raw, "default_language": "de"})

        assert len(check.errors) == 1
        assert check.errors[0].startswith(f"'{path}': ")
        assert check.data["default_language"] == "de"
        node = check.data
        for part in path.split("."):
            node = node.get(part, {})
        assert node == {}

    def test_every_error_is_reported(self):
        check = check_config({"default_top_k": 0, "benchmark": {"k_values": [0]}})
        assert len(check.errors) == 2

    def test_unknown_key_warns_with_suggestion(self):
        check = check_config({"defualt_model": "x", "extraction": {"min_conf": 0.1}})

        assert check.errors == []
        assert "Did you mean 'default_model'?" in check.warnings[0]
        assert "'extraction.min_conf'" in check.warnings[1]

    def test_removed_settings_are_tolerated(self):
        check = check_config(
            {
                "use_fp16": True,
                "similarity_formula": "cosine",
                "benchmark": {"save_summaries": True},
                "extraction": {"chunk_confidence": 0.2},
                "multi_vector": {
                    "custom_formula": "max(label)",
                    "aggregation_strategy": "custom",
                },
            }
        )

        assert check.errors == []
        assert len(check.warnings) == 6
        assert "similarity_formula" not in check.data
        assert check.data["multi_vector"] == {}

    @pytest.mark.parametrize(
        ("text", "path", "expected"),
        [
            ("device: 0", ("device",), "cuda:0"),
            ('device: "1"', ("device",), "cuda:1"),
            ("device: mps", ("device",), "mps"),
            ("hpo_data: {version: 2025-03-03}", ("hpo_data", "version"), "2025-03-03"),
            (
                "output: {format_process: JSON_LINES}",
                ("output", "format_process"),
                "json_lines",
            ),
        ],
    )
    def test_other_spellings_are_accepted(self, text, path, expected):
        check = check_config(yaml.safe_load(text))
        assert (check.errors, check.warnings) == ([], [])
        value = check.data
        for key in path:
            value = value[key]
        assert value == expected

    @pytest.mark.parametrize(
        "text",
        [
            "device: true",
            "hpo_data: {version: 2025}",
            "output: {format_process: xml}",
        ],
    )
    def test_other_types_are_still_errors(self, text):
        assert len(check_config(yaml.safe_load(text)).errors) == 1

    def test_input_is_not_modified(self):
        raw = {"use_fp16": True, "benchmark": {"k_values": ["x"], "save_summaries": 1}}
        before = yaml.safe_dump(raw)
        check_config(raw)
        assert yaml.safe_dump(raw) == before


class TestShippedFiles:
    def test_repository_config_is_valid(self):
        raw = yaml.safe_load((REPO_ROOT / "phentrieve.yaml").read_text("utf-8"))
        check = check_config(raw)
        assert (check.errors, check.warnings) == ([], [])

    def test_every_template_key_is_known(self):
        """Uncomment every setting line of the template and check the keys."""
        template = (REPO_ROOT / "phentrieve.yaml.template").read_text("utf-8")
        known = set(PhentrieveConfig.model_fields)
        listed = set(re.findall(r"^(?:# ?)?([a-z_0-9]+):(?: |$)", template, re.M))
        assert listed - known == set()


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "HOME": str(cwd),
        "NO_COLOR": "1",
    }
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "from phentrieve.cli import app; app(prog_name='phentrieve')",
            *args,
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestBrokenConfigFile:
    """Values are read while phentrieve.config is imported, hence subprocesses."""

    INVALID = "benchmark:\n  k_values: 5\nontology:\n  finding_roots: [nope]\n"

    def test_command_fails_with_readable_message(self, tmp_path):
        (tmp_path / "phentrieve.yaml").write_text(self.INVALID)

        result = _run_cli("data", "status", cwd=tmp_path)

        assert result.returncode == 1
        assert "benchmark.k_values" in result.stderr
        assert "ontology.finding_roots" in result.stderr
        assert "Traceback" not in result.stderr

    @pytest.mark.parametrize("args", [("--help",), ("index", "build", "--help")])
    def test_help_always_works(self, tmp_path, args):
        (tmp_path / "phentrieve.yaml").write_text(self.INVALID)

        result = _run_cli(*args, cwd=tmp_path)

        assert result.returncode == 0, result.stderr
        assert "Usage: phentrieve" in result.stdout

    @pytest.mark.parametrize("content", [INVALID, "a: [1\n", "- just\n- a list\n"])
    def test_validate_reports_it(self, tmp_path, content):
        (tmp_path / "phentrieve.yaml").write_text(content)

        result = _run_cli("config", "validate", cwd=tmp_path)

        assert result.returncode == 1
        assert "Traceback" not in result.stderr
        assert "OK" not in result.stdout

    def test_unknown_key_only_warns(self, tmp_path):
        (tmp_path / "phentrieve.yaml").write_text("defualt_model: x\n")

        validated = _run_cli("config", "validate", cwd=tmp_path)
        assert validated.returncode == 0
        assert validated.stderr.count("defualt_model") == 1
        status = _run_cli("data", "status", cwd=tmp_path)
        assert status.returncode == 0
        assert status.stderr.count("defualt_model") == 1
        assert _run_cli("config", "validate", "--strict", cwd=tmp_path).returncode == 1
        assert _run_cli("config", "path", cwd=tmp_path).returncode == 0


def test_problems_are_logged_outside_the_cli(tmp_path):
    """Scripts and the API do not pass the check of the command line."""
    (tmp_path / "phentrieve.yaml").write_text("defualt_model: x\ndefault_top_k: x\n")
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", "import phentrieve.config"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0
    assert "defualt_model" in result.stderr
    assert "default_top_k" in result.stderr


def test_empty_extraction_section_does_not_crash_text_process(monkeypatch, tmp_path):
    from phentrieve.cli import app
    from phentrieve.config import _load_yaml_config
    from phentrieve.utils import load_user_config

    (tmp_path / "phentrieve.yaml").write_text("extraction:\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "phentrieve.cli.text_commands.run_full_text_service",
        lambda **kwargs: {
            "meta": {},
            "processed_chunks": [],
            "aggregated_hpo_terms": [],
        },
    )
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()
    try:
        result = CliRunner().invoke(
            app, ["text", "process", "Seizures.", "--extraction-backend", "llm"]
        )
    finally:
        _load_yaml_config.cache_clear()
        load_user_config.cache_clear()
    assert result.exit_code == 0, result.output


def test_auto_device_means_detect(tmp_path):
    (tmp_path / "phentrieve.yaml").write_text("device: auto\n")
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "from phentrieve.config import *; print(DEFAULT_DEVICE)",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.stdout.strip() == "None", result.stderr


def test_importing_the_library_leaves_root_logging_alone(tmp_path):
    """``logging.info()`` on the root logger installs a handler as a side effect."""
    (tmp_path / "phentrieve.yaml").write_text("defualt_model: x\n")
    script = (
        "import logging\n"
        "import phentrieve.config, phentrieve.utils, phentrieve.profiles\n"
        "import phentrieve.retrieval.output_formatters\n"
        "phentrieve.utils.get_embedding_dimension('unknown/model')\n"
        "phentrieve.utils.get_default_index_dir()\n"
        "phentrieve.utils.resolve_data_path(None, 'data_dir', "
        "phentrieve.utils.get_default_data_dir, ensure_exists=False)\n"
        "print(logging.getLogger().handlers, logging.getLogger().level)\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.stdout.strip() == "[] 30", result.stderr
