"""Tests for provenance propagation during index orchestration."""

import pytest

from phentrieve.data_processing.hpo_database import HPODatabase
from phentrieve.indexing.chromadb_orchestrator import orchestrate_index_building

pytestmark = pytest.mark.unit


def test_orchestrator_passes_database_provenance_to_index_build(mocker, tmp_path):
    db_path = tmp_path / "hpo_data.db"
    db = HPODatabase(db_path)
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()

    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_hpo_terms",
        return_value=[{"id": "HP:0000001"}],
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.create_hpo_documents",
        return_value=(["All"], [{"hpo_id": "HP:0000001"}], ["HP:0000001"]),
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_embedding_model",
        return_value=object(),
    )
    build_index = mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.build_chromadb_index",
        return_value=True,
    )

    success = orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
        model_revision="b" * 40,
    )

    assert success
    assert build_index.call_args.kwargs["hpo_version"] == "v2026-06-23"
    assert build_index.call_args.kwargs["hpo_source_sha256"] == "a" * 64
    assert build_index.call_args.kwargs["model_revision"] == "b" * 40


def test_orchestrator_clears_model_registry_between_models_for_all_models(
    mocker, tmp_path
):
    db_path = tmp_path / "hpo_data.db"
    db = HPODatabase(db_path)
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()

    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.BENCHMARK_MODELS",
        ["model/a", "model/b"],
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_hpo_terms",
        return_value=[{"id": "HP:0000001"}],
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.create_hpo_documents",
        return_value=(["All"], [{"hpo_id": "HP:0000001"}], ["HP:0000001"]),
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_embedding_model",
        return_value=object(),
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.build_chromadb_index",
        side_effect=[True, RuntimeError("oom")],
    )
    clear_spy = mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.clear_model_registry"
    )

    success = orchestrate_index_building(
        all_models=True,
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
    )

    assert not success
    assert clear_spy.call_count == 2


def test_orchestrator_records_the_revision_that_was_loaded(mocker, tmp_path):
    """The loader pins release models, so the index must not say "unpinned"."""
    db = HPODatabase(tmp_path / "hpo_data.db")
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()
    module = "phentrieve.indexing.chromadb_orchestrator"
    mocker.patch(f"{module}.load_hpo_terms", return_value=[{"id": "HP:0000001"}])
    mocker.patch(
        f"{module}.create_hpo_documents",
        return_value=(["All"], [{"hpo_id": "HP:0000001"}], ["HP:0000001"]),
    )
    model = mocker.Mock(_phentrieve_model_identity=("unit/model", "c" * 40))
    mocker.patch(f"{module}.load_embedding_model", return_value=model)
    build_index = mocker.patch(f"{module}.build_chromadb_index", return_value=True)

    assert orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
    )
    assert build_index.call_args.kwargs["model_revision"] == "c" * 40
