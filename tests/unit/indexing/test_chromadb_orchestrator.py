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


def test_orchestrator_passes_babelon_localized_synonyms_to_multi_vector_docs(
    mocker, tmp_path
):
    db_path = tmp_path / "hpo_data.db"
    db = HPODatabase(db_path)
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()

    translations_dir = tmp_path / "babelon"
    translations_dir.mkdir()
    (translations_dir / "hp-es.babelon.tsv").write_text(
        "subject_id\tpredicate_id\ttranslation_status\ttranslation_value\n"
        "HP:0001508\trdfs:label\tOFFICIAL\tFallo de medro\n",
        encoding="utf-8",
    )

    terms = [
        {
            "id": "HP:0001508",
            "label": "Failure to thrive",
            "synonyms": ["Poor weight gain"],
            "definition": "",
        }
    ]
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_hpo_terms",
        return_value=terms,
    )
    create_mv_spy = mocker.spy(
        __import__(
            "phentrieve.indexing.chromadb_orchestrator",
            fromlist=["create_multi_vector_documents"],
        ),
        "create_multi_vector_documents",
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
        multi_vector=True,
        translations_dir=str(translations_dir),
        translation_languages=["es"],
    )

    assert success
    assert create_mv_spy.call_args.kwargs["localized_synonyms"] == {
        "HP:0001508": [("es", "Fallo de medro")]
    }
    assert "Fallo de medro" in build_index.call_args.kwargs["documents"]
    assert "HP:0001508__synonym_es__0" in build_index.call_args.kwargs["ids"]
    assert build_index.call_args.kwargs["translation_languages"] == ("es",)


def test_orchestrator_fails_fast_when_translation_languages_without_dir(tmp_path):
    success = orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
        multi_vector=True,
        translation_languages=["de"],
    )
    assert success is False


def test_orchestrator_fails_fast_when_translations_dir_missing(tmp_path):
    success = orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
        multi_vector=True,
        translations_dir=str(tmp_path / "does_not_exist"),
    )
    assert success is False


def test_orchestrator_fails_fast_when_translations_dir_yields_zero_translations(
    mocker, tmp_path
):
    db_path = tmp_path / "hpo_data.db"
    db = HPODatabase(db_path)
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()

    empty_translations_dir = tmp_path / "empty_babelon"
    empty_translations_dir.mkdir()

    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_hpo_terms",
        return_value=[{"id": "HP:0001508", "label": "Failure to thrive"}],
    )
    build_index = mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.build_chromadb_index",
        return_value=True,
    )

    success = orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
        multi_vector=True,
        translations_dir=str(empty_translations_dir),
    )

    assert success is False
    build_index.assert_not_called()


def test_orchestrator_without_translations_keeps_legacy_multi_vector_call(
    mocker, tmp_path
):
    db_path = tmp_path / "hpo_data.db"
    db = HPODatabase(db_path)
    db.initialize_schema()
    db.set_metadata("hpo_version", "v2026-06-23")
    db.set_metadata("hpo_source_sha256", "a" * 64)
    db.close()

    terms = [{"id": "HP:0001508", "label": "Failure to thrive", "synonyms": []}]
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_hpo_terms",
        return_value=terms,
    )
    mock_mv = mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.create_multi_vector_documents",
        return_value=(
            ["Failure to thrive"],
            [
                {
                    "hpo_id": "HP:0001508",
                    "component": "label",
                    "label": "Failure to thrive",
                }
            ],
            ["HP:0001508__label__0"],
        ),
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.load_embedding_model",
        return_value=object(),
    )
    mocker.patch(
        "phentrieve.indexing.chromadb_orchestrator.build_chromadb_index",
        return_value=True,
    )

    success = orchestrate_index_building(
        model_name_arg="unit/model",
        data_dir_override=str(tmp_path),
        index_dir_override=str(tmp_path / "indexes"),
        multi_vector=True,
    )

    assert success
    mock_mv.assert_called_once_with(terms)
