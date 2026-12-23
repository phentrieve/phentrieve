"""Safety: recommended_citation is emitted in all response modes and embeds the
HPO release version so a pasted citation is reproducible."""

import pytest

from api.mcp.resources import hpo_release_version, recommended_citation
from api.mcp.tools.retrieval import _maybe_citation

pytestmark = pytest.mark.unit


def _expected_citation() -> str:
    version = hpo_release_version()
    release = f" {version}" if version and version != "unknown" else ""
    return (
        f"Human Phenotype Ontology (HPO{release}), https://hpo.jax.org/ "
        "(consulted via Phentrieve; research use only)."
    )


def test_citation_is_verbatim_contract():
    # Exact equality, not a hostname substring check: the citation is a verbatim
    # contract, and `"host" in url`-style checks trip CodeQL
    # py/incomplete-url-substring-sanitization (a false positive here).
    assert recommended_citation() == _expected_citation()


def test_citation_embeds_known_hpo_version():
    version = hpo_release_version()
    if version != "unknown":
        assert version in recommended_citation()


@pytest.mark.parametrize("mode", ["minimal", "compact", "standard", "full"])
def test_citation_emitted_in_all_modes(mode):
    meta: dict = {}
    _maybe_citation(meta, mode)
    assert meta["recommended_citation"]
    assert "Human Phenotype Ontology" in meta["recommended_citation"]


def test_citation_names_the_release_of_the_loaded_database(tmp_path, monkeypatch):
    """A locally prepared install has a database but no bundle manifest; with both,
    the citation must agree with _meta.data_version."""
    from api.mcp import envelope
    from phentrieve.data_processing.hpo_database import HPODatabase

    monkeypatch.setattr("phentrieve.utils.get_default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(envelope, "_PROVENANCE", {})
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"hpo_version": "v2025-01-01"}', encoding="utf-8")
    assert hpo_release_version() == "v2025-01-01"  # no database: the manifest

    with HPODatabase(tmp_path / "hpo_data.db") as db:
        db.initialize_schema()
        db.set_metadata("hpo_version", "v2026-02-16")
        db.set_metadata("hpo_download_date", "2026-05-22T20:24:44+00:00")
    assert hpo_release_version() == "v2026-02-16"
    assert envelope.provenance()["data_version"] in recommended_citation()
