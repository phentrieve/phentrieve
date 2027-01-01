"""Every documented command must be reachable through the root ``phentrieve`` app.

Testing a sub-app on its own hides registration problems: Typer collapses an app
with one command into that command, so ``index build`` worked in isolation but
not as ``phentrieve index build``.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

pytestmark = pytest.mark.unit

DOCUMENTED_COMMANDS = [
    "query",
    "data prepare",
    "data prepare-diseases",
    "data download",
    "data list-bundles",
    "data status",
    "data bundle create",
    "data bundle list",
    "disease rank",
    "index build",
    "text process",
    "text chunk",
    "text interactive",
    "benchmark run",
    "benchmark compare",
    "benchmark visualize",
    "benchmark compare-vectors",
    "benchmark llm",
    "benchmark extraction",
    "similarity calculate",
    "mcp serve",
    "mcp info",
    "config list-profiles",
    "config show",
    "config validate",
    "config path",
]


@pytest.fixture(autouse=True)
def _no_config_file(tmp_path, monkeypatch):
    from phentrieve.config import _load_yaml_config
    from phentrieve.utils import load_user_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("phentrieve.utils.get_user_config_dir", lambda: tmp_path)
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()
    yield
    _load_yaml_config.cache_clear()
    load_user_config.cache_clear()


@pytest.fixture
def invoke():
    from phentrieve.cli import app

    return lambda *args: CliRunner().invoke(app, list(args), prog_name="phentrieve")


@pytest.mark.parametrize("command", DOCUMENTED_COMMANDS)
def test_help_reaches_the_command(invoke, command):
    result = invoke(*command.split(), "--help")

    assert result.exit_code == 0, result.output
    # A command that is not registered prints the help of its parent instead
    assert f"Usage: phentrieve {command} " in " ".join(result.stdout.split())


def test_the_list_above_is_complete():
    import click
    import typer

    from phentrieve.cli import app

    def walk(command: click.Command, path: tuple[str, ...], ctx: click.Context):
        if not isinstance(command, click.Group):
            yield " ".join(path)
            return
        for name in command.list_commands(ctx):
            child = command.get_command(ctx, name)
            yield from walk(child, (*path, name), click.Context(child, parent=ctx))

    root = typer.main.get_command(app)
    found = set(walk(root, (), click.Context(root)))
    groups = {"benchmark extraction", "benchmark llm"}  # tested as a whole
    leaves = {name for name in found if name.rpartition(" ")[0] not in groups}
    assert leaves | groups == set(DOCUMENTED_COMMANDS)


class TestIndexBuild:
    @pytest.fixture
    def orchestrate(self, mocker):
        return mocker.patch(
            "phentrieve.indexing.chromadb_orchestrator.orchestrate_index_building",
            return_value=True,
        )

    def test_documented_form(self, invoke, orchestrate):
        result = invoke("index", "build", "--model-name", "BAAI/bge-m3")

        assert result.exit_code == 0, result.output
        assert orchestrate.call_args.kwargs["model_name_arg"] == "BAAI/bge-m3"
        assert "deprecated" not in result.stderr

    @pytest.mark.parametrize("flag", ["--model-name", "--model-name="])
    def test_form_without_command_name_still_works(self, invoke, orchestrate, flag):
        args = [f"{flag}M"] if flag.endswith("=") else [flag, "M"]

        result = invoke("index", *args)

        assert result.exit_code == 0, result.output
        assert orchestrate.call_args.kwargs["model_name_arg"] == "M"
        assert "use 'phentrieve index build'" in result.stderr

    def test_unknown_command_is_rejected(self, invoke, orchestrate):
        result = invoke("index", "clean")

        assert result.exit_code == 2
        orchestrate.assert_not_called()

    def test_bare_group_shows_help_and_builds_nothing(self, invoke, orchestrate):
        result = invoke("index")

        assert "build" in result.output
        orchestrate.assert_not_called()

    def test_default_index_type_is_the_one_queries_read(self, invoke, orchestrate):
        from phentrieve.config import DEFAULT_MULTI_VECTOR

        invoke("index", "build")
        assert orchestrate.call_args.kwargs["multi_vector"] is DEFAULT_MULTI_VECTOR

        invoke("index", "build", "--no-multi-vector")
        assert orchestrate.call_args.kwargs["multi_vector"] is False


class TestSimilarityCalculate:
    @pytest.fixture(autouse=True)
    def _graph(self, mocker):
        module = "phentrieve.cli.similarity_commands"
        root, a, b = "HP:0000118", "HP:0001250", "HP:0002069"
        mocker.patch(
            f"{module}.load_hpo_graph_data",
            return_value=(
                {root: {root}, a: {root, a}, b: {root, a, b}},
                {root: 0, a: 1, b: 2},
            ),
        )
        mocker.patch(
            f"{module}._ensure_cli_hpo_label_cache",
            return_value={a: "Seizure", b: "Bilateral tonic-clonic seizure"},
        )

    @pytest.mark.parametrize("prefix", [("similarity", "calculate"), ("similarity",)])
    def test_with_and_without_command_name(self, invoke, prefix):
        result = invoke(*prefix, "HP:0001250", "HP:0002069", "--formula", "hybrid")

        assert result.exit_code == 0, result.output
        assert "Seizure" in result.stdout
        assert ("deprecated" in result.stderr) is (len(prefix) == 1)
