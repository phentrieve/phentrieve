"""Unit tests for HPO Babelon loader and localized multi-vector documents."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from phentrieve.data_processing.babelon_loader import (
    download_babelon_translations,
    load_babelon_translations,
)
from phentrieve.data_processing.multi_vector_document_creator import (
    create_multi_vector_documents,
)

pytestmark = pytest.mark.unit


def _write_tsv(path: Path, rows: list[list[str]]) -> None:
    path.write_text(
        "\n".join("\t".join(row) for row in rows) + "\n",
        encoding="utf-8",
    )


class TestLoadBabelonTranslations:
    """Tests for parsing official HPO Babelon TSVs."""

    def test_parses_babelon_labels_filters_definitions_and_statuses(
        self, tmp_path: Path
    ) -> None:
        _write_tsv(
            tmp_path / "hp-de.babelon.tsv",
            [
                [
                    "subject_id",
                    "predicate_id",
                    "translation_language",
                    "translation_value",
                    "translation_status",
                ],
                ["HP:0001250", "rdfs:label", "de", "Krampfanfall", "OFFICIAL"],
                [
                    "HP:0001250",
                    "IAO:0000115",
                    "de",
                    "Eine voruebergehende Stoerung.",
                    "OFFICIAL",
                ],
                ["HP:0001252", "rdfs:label", "de", "Muskelhypotonie", "CANDIDATE"],
                ["HP:0001253", "rdfs:label", "de", "Ignoriert", "NOT_TRANSLATED"],
                ["HP:0001255", "rdfs:label", "de", "Veraltet", "OBSOLETE"],
                ["BAD_ID", "rdfs:label", "de", "Ungueltig", "OFFICIAL"],
                ["HP:0001254", "rdfs:label", "de", "   ", "OFFICIAL"],
            ],
        )

        with_candidates = load_babelon_translations(
            tmp_path, languages=["de"], include_candidates=True
        )
        assert with_candidates == {
            "HP:0001250": [("de", "Krampfanfall")],
            "HP:0001252": [("de", "Muskelhypotonie")],
        }

        official_only = load_babelon_translations(
            tmp_path, languages=["de"], include_candidates=False
        )
        assert official_only == {
            "HP:0001250": [("de", "Krampfanfall")],
        }

    def test_parses_robot_synonyms_skips_template_row_and_splits_pipes(
        self, tmp_path: Path
    ) -> None:
        _write_tsv(
            tmp_path / "hp-es.synonyms.tsv",
            [
                ["subject_id", "translation_value"],
                ["ID", "AL oboInOwl:hasExactSynonym@es"],
                ["HP:0001508", "Fallo de medro | Retraso ponderal |  "],
                ["HP:0001250", "Convulsiones|Crisis epilépticas"],
            ],
        )

        # Default include_synonyms=False ignores .synonyms.tsv
        assert load_babelon_translations(tmp_path, languages=["es"]) == {}

        loaded = load_babelon_translations(
            tmp_path, languages=["es"], include_synonyms=True
        )
        assert loaded == {
            "HP:0001508": [("es", "Fallo de medro"), ("es", "Retraso ponderal")],
            "HP:0001250": [("es", "Convulsiones"), ("es", "Crisis epilépticas")],
        }

    def test_synonyms_filter_capitalized_status_and_comment_columns(
        self, tmp_path: Path
    ) -> None:
        # Real upstream hp-fr.synonyms.tsv uses capitalized "Status" column
        _write_tsv(
            tmp_path / "hp-fr.synonyms.tsv",
            [
                ["subject_id", "translation_value", "Status"],
                ["ID", "AL oboInOwl:hasExactSynonym@fr", ""],
                ["HP:0001250", "Crise officielle", "OFFICIAL"],
                ["HP:0001251", "Ataxie candidate", "CANDIDATE"],
                ["HP:0001252", "Hypotonie non traduite", "NOT_TRANSLATED"],
                ["HP:0001253", "Terme obsolet", "OBSOLETE"],
                ["HP:0001254", "Sans statut", ""],
            ],
        )
        # Real upstream hp-nl.synonyms.tsv carries NOT_TRANSLATED in "comment"
        _write_tsv(
            tmp_path / "hp-nl.synonyms.tsv",
            [
                ["subject_id", "translation_value", "comment", "synonym_type"],
                ["ID", "AL oboInOwl:hasExactSynonym@nl", "", ""],
                ["HP:0001250", "Aanval", "", "EXACT"],
                ["HP:0001251", "Niet vertaald", "NOT_TRANSLATED", "EXACT"],
                ["HP:0001252", "Verouderd", "", "OBSOLETE"],
                ["HP:0001253", "Kandidaat synoniem", "CANDIDATE", "EXACT"],
            ],
        )

        fr_with_cand = load_babelon_translations(
            tmp_path,
            languages=["fr"],
            include_candidates=True,
            include_synonyms=True,
        )
        assert fr_with_cand == {
            "HP:0001250": [("fr", "Crise officielle")],
            "HP:0001251": [("fr", "Ataxie candidate")],
            "HP:0001254": [("fr", "Sans statut")],
        }

        fr_official_only = load_babelon_translations(
            tmp_path,
            languages=["fr"],
            include_candidates=False,
            include_synonyms=True,
        )
        assert fr_official_only == {
            "HP:0001250": [("fr", "Crise officielle")],
        }

        nl_with_cand = load_babelon_translations(
            tmp_path,
            languages=["nl"],
            include_candidates=True,
            include_synonyms=True,
        )
        assert nl_with_cand == {
            "HP:0001250": [("nl", "Aanval")],
            "HP:0001253": [("nl", "Kandidaat synoniem")],
        }

        nl_official_only = load_babelon_translations(
            tmp_path,
            languages=["nl"],
            include_candidates=False,
            include_synonyms=True,
        )
        assert nl_official_only == {
            "HP:0001250": [("nl", "Aanval")],
        }

    def test_deduplicates_across_files_and_skips_english_label(
        self, tmp_path: Path
    ) -> None:
        _write_tsv(
            tmp_path / "hp-de.babelon.tsv",
            [
                [
                    "subject_id",
                    "predicate_id",
                    "translation_language",
                    "translation_value",
                    "translation_status",
                ],
                ["HP:0001250", "rdfs:label", "de", "Seizure", "OFFICIAL"],
                ["HP:0001250", "rdfs:label", "de", "Krampfanfall", "OFFICIAL"],
            ],
        )
        _write_tsv(
            tmp_path / "hp-de.synonyms.tsv",
            [
                ["subject_id", "translation_value"],
                ["ID", "AL oboInOwl:hasExactSynonym@de"],
                ["HP:0001250", "krampfanfall | Anfall"],
            ],
        )

        # Default loads rdfs:label only
        labels_only = load_babelon_translations(
            tmp_path,
            languages=["de"],
            english_labels={"HP:0001250": "seizure"},
        )
        assert labels_only == {
            "HP:0001250": [("de", "Krampfanfall")],
        }

        loaded = load_babelon_translations(
            tmp_path,
            languages=["de"],
            include_synonyms=True,
            english_labels={"HP:0001250": "seizure"},
        )
        assert loaded == {
            "HP:0001250": [("de", "Krampfanfall"), ("de", "Anfall")],
        }

    def test_auto_discovers_languages_when_none(self, tmp_path: Path) -> None:
        _write_tsv(
            tmp_path / "hp-fr.babelon.tsv",
            [
                [
                    "subject_id",
                    "predicate_id",
                    "translation_language",
                    "translation_value",
                    "translation_status",
                ],
                ["HP:0001250", "rdfs:label", "fr", "Crise convulsive", "OFFICIAL"],
            ],
        )
        loaded = load_babelon_translations(tmp_path)
        assert loaded == {"HP:0001250": [("fr", "Crise convulsive")]}

    @pytest.mark.parametrize(
        "bad_lang",
        ["../de", "de/fr", "..", "DE", "en-US", "a", "abcd", "de;rm", ""],
    )
    def test_rejects_invalid_or_path_traversal_language_codes(
        self, tmp_path: Path, bad_lang: str
    ) -> None:
        with pytest.raises(ValueError, match="Invalid language code"):
            load_babelon_translations(tmp_path, languages=[bad_lang])


class TestDownloadBabelonTranslations:
    """Tests for allowlisted atomic Babelon downloader."""

    def test_downloads_atomically_and_skips_missing_synonyms(
        self, tmp_path: Path
    ) -> None:
        babelon_resp = MagicMock()
        babelon_resp.status_code = 200
        babelon_resp.iter_content.return_value = [b"subject_id\tpredicate_id\n"]

        syn_resp = MagicMock()
        syn_resp.status_code = 404

        with patch(
            "phentrieve.data_processing.babelon_loader.requests.get",
            side_effect=[babelon_resp, syn_resp],
        ) as mock_get:
            paths = download_babelon_translations(
                tmp_path, languages=["de"], revision="main", timeout=10.0
            )

        assert paths == [tmp_path / "hp-de.babelon.tsv"]
        assert paths[0].read_text(encoding="utf-8") == "subject_id\tpredicate_id\n"
        assert not (tmp_path / "hp-de.babelon.tsv.part").exists()
        assert mock_get.call_count == 2
        first_url = mock_get.call_args_list[0].args[0]
        assert first_url == (
            "https://raw.githubusercontent.com/obophenotype/hpo-translations/"
            "main/babelon/hp-de.babelon.tsv"
        )
        assert mock_get.call_args_list[0].kwargs["allow_redirects"] is False

    def test_rejects_unsafe_revision_and_language(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Invalid revision"):
            download_babelon_translations(tmp_path, ["de"], revision="../evil")
        with pytest.raises(ValueError, match="Invalid language code"):
            download_babelon_translations(tmp_path, ["../de"])

    def test_rejects_unexpected_http_redirect_302(self, tmp_path: Path) -> None:
        import requests

        redirect_resp = MagicMock()
        redirect_resp.status_code = 302
        redirect_resp.raise_for_status.return_value = None

        with patch(
            "phentrieve.data_processing.babelon_loader.requests.get",
            return_value=redirect_resp,
        ):
            with pytest.raises(requests.HTTPError, match="Unexpected HTTP 302"):
                download_babelon_translations(
                    tmp_path, languages=["de"], revision="main", timeout=10.0
                )

        assert not (tmp_path / "hp-de.babelon.tsv").exists()
        assert not (tmp_path / "hp-de.babelon.tsv.part").exists()
        redirect_resp.close.assert_called_once()


class TestMultiVectorLocalizedSynonyms:
    """Tests for localized Babelon synonym emission in multi-vector documents."""

    def test_emits_localized_synonyms_with_lang_metadata_and_deduplicates(
        self,
    ) -> None:
        terms = [
            {
                "id": "HP:0001250",
                "label": "Seizure",
                "synonyms": ["Fits"],
                "definition": "A seizure.",
            }
        ]
        localized = {
            "HP:0001250": [
                ("de", "Seizure"),  # Duplicate of English label -> skipped
                ("de", "fits"),  # Duplicate of English synonym -> skipped
                ("de", "Krampfanfall"),
                ("de", "Anfall"),
                ("es", "Convulsiones"),
            ]
        }

        documents, metadatas, ids = create_multi_vector_documents(
            terms, localized_synonyms=localized
        )

        assert "HP:0001250__synonym_de__0" in ids
        assert "HP:0001250__synonym_de__1" in ids
        assert "HP:0001250__synonym_es__0" in ids
        # Label + 1 EN synonym + 3 localized synonyms + 1 definition = 6
        assert len(documents) == 6

        de0 = ids.index("HP:0001250__synonym_de__0")
        assert documents[de0] == "Krampfanfall"
        assert metadatas[de0] == {
            "hpo_id": "HP:0001250",
            "component": "synonym",
            "component_index": 1,
            "label": "Seizure",
            "synonym_text": "Krampfanfall",
            "lang": "de",
        }

        es0 = ids.index("HP:0001250__synonym_es__0")
        assert documents[es0] == "Convulsiones"
        assert metadatas[es0]["lang"] == "es"
        assert metadatas[es0]["component_index"] == 3
