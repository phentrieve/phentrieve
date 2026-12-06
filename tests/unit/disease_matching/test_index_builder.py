"""Disease index construction on an invented mini ontology."""

from __future__ import annotations

from pathlib import Path

import pytest

from phentrieve.disease_matching.index import SOURCE_ORPHA, SOURCE_OWN, DiseaseIndex
from phentrieve.disease_matching.index_builder import parse_mondo_equivalences
from tests.unit.disease_matching.conftest import MINI

pytestmark = pytest.mark.unit


def _annotations(ix: DiseaseIndex, disease: str) -> dict[str, tuple[float, int]]:
    terms, freqs, sources = ix.annotations(ix.disease_index[disease])
    return {
        ix.term_ids[int(t)]: (float(f), int(s))
        for t, f, s in zip(terms, freqs, sources, strict=True)
    }


def test_universe_is_gene_linked_diseases_with_phenotypes(
    mini_index: DiseaseIndex,
) -> None:
    assert mini_index.disease_ids == [
        "OMIM:100001",
        "OMIM:100002",
        "ORPHA:900001",
        "ORPHA:900002",
    ]
    assert sorted(mini_index.gene_diseases) == ["GENEA", "GENEB", "GENEC"]
    assert mini_index.disease_genes[mini_index.disease_index["ORPHA:900001"]] == [
        "GENEA"
    ]


def test_phenotype_subtree_and_aliases(mini_index: DiseaseIndex) -> None:
    assert "HP:0000118" in mini_index.term_index
    assert "HP:0000006" not in mini_index.term_index
    assert {"HP:0000001", "HP:0000005", "HP:0000006"} <= set(mini_index.other_terms)
    a1 = mini_index.term_index["HP:0000003"]
    assert mini_index.resolve_term("HP:0000097") == a1  # alt_id
    assert (
        mini_index.resolve_term("HP:0000099") == a1
    )  # replaced_by of a deprecated term


def test_frequencies_and_not_rows(mini_index_plain: DiseaseIndex) -> None:
    one = _annotations(mini_index_plain, "OMIM:100001")
    assert one["HP:0000003"][0] == pytest.approx(0.895, abs=1e-6)  # Very frequent
    assert one["HP:0000011"][0] == pytest.approx((1 + 0.8) / (2 + 2), abs=1e-6)  # 1/2
    assert "HP:0000006" not in one  # inheritance row, aspect I
    two = _annotations(mini_index_plain, "OMIM:100002")
    assert two["HP:0000012"][0] == pytest.approx(0.5, abs=1e-6)  # 50%
    assert "HP:0000020" not in two  # NOT qualifier


def test_orpha_merge_adds_terms_and_keeps_higher_frequency(
    mini_index: DiseaseIndex, mini_index_plain: DiseaseIndex
) -> None:
    plain = _annotations(mini_index_plain, "OMIM:100001")
    merged = _annotations(mini_index, "OMIM:100001")
    assert "HP:0000020" not in plain
    assert merged["HP:0000020"] == (pytest.approx(0.545, abs=1e-6), SOURCE_ORPHA)
    # ORPHA has HP:0000003 at 0.17 (via the replaced_by alias); the higher OMIM value wins.
    assert merged["HP:0000003"][0] == pytest.approx(0.895, abs=1e-6)
    assert merged["HP:0000003"][1] == SOURCE_OWN | SOURCE_ORPHA
    assert merged["HP:0000011"][1] == SOURCE_OWN
    assert mini_index.meta["n_omim_enriched"] == 1


def test_obsolete_and_non_equivalent_mondo_terms_do_not_merge(
    mini_index: DiseaseIndex,
) -> None:
    two = _annotations(mini_index, "OMIM:100002")
    assert "HP:0000011" not in two
    assert mini_index.disease_index["OMIM:100002"] not in mini_index.twins


def test_twins_link_omim_to_orpha_in_universe(mini_index: DiseaseIndex) -> None:
    omim = mini_index.disease_index["OMIM:100001"]
    orpha = mini_index.disease_index["ORPHA:900001"]
    assert mini_index.twins == {omim: [orpha]}
    assert mini_index.twin_of == {orpha: [omim]}


def test_parse_mondo_equivalences() -> None:
    assert parse_mondo_equivalences(MINI / "mondo.obo") == {
        "OMIM:100001": {"ORPHA:900001"}
    }


def test_merge_needs_mondo() -> None:
    from phentrieve.disease_matching.index_builder import build_index

    with pytest.raises(ValueError, match="MONDO"):
        build_index(
            MINI / "hp.json",
            MINI / "phenotype.hpoa",
            MINI / "genes_to_phenotype.txt",
            None,
            merge_orpha=True,
        )


def test_meta_records_counts_and_licences(mini_index: DiseaseIndex) -> None:
    meta = mini_index.meta
    assert meta["n_diseases"] == 4
    assert meta["n_genes"] == 3
    assert meta["merge_orpha"] is True
    assert set(meta["licences"]) == {"hpo", "orphanet", "mondo"}


def test_fetch_sources_downloads_missing_files_and_checksums(tmp_path, mocker) -> None:
    import shutil

    from phentrieve.disease_matching import index_builder

    calls: list[str] = []

    def fake_download(url: str, path) -> None:
        calls.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(MINI / path.name, path)

    mocker.patch.object(index_builder, "_download", side_effect=fake_download)
    out = index_builder.fetch_sources(
        tmp_path, "v2026-09-01", "v2026-09-01", "https://hpo.example/releases"
    )
    assert calls[0] == "https://hpo.example/releases/v2026-09-01/hp.json"
    assert calls[-1].endswith("/v2026-09-01/mondo.obo")
    assert out["files"]["mondo.obo"]["sha256"] == index_builder.sha256_file(
        MINI / "mondo.obo"
    )
    calls.clear()
    index_builder.fetch_sources(
        tmp_path, "v2026-09-01", "v2026-09-01", "https://hpo.example/releases"
    )
    assert calls == []  # present files are reused


def test_parse_hpoa_zero_over_n_pooling_edge_cases(tmp_path: Path) -> None:
    from phentrieve.disease_matching.index_builder import parse_hpoa

    hpoa = tmp_path / "phenotype.hpoa"
    hpoa.write_text(
        "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\tmodifier\taspect\tbiocuration\n"
        "OMIM:1\tDis1\t\tHP:0000001\tPMID:1\tPCS\t\t0/10\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000002\tPMID:1\tPCS\t\t0/10\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000002\tPMID:2\tIEA\t\t\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000003\tPMID:1\tPCS\t\t0/10\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000003\tPMID:2\tPCS\t\t2/10\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000004\tPMID:1\tPCS\t\t0/10\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000004\tPMID:2\tPCS\t\t 50% \t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000005\tPMID:1\tPCS\t\t0/0\t\t\tP\t\n"
        "OMIM:1\tDis1\t\tHP:0000006\tPMID:1\tIEA\t\t\t\t\tP\t\n",
        encoding="utf-8",
    )
    terms, _ = parse_hpoa(hpoa, {})
    d = terms["OMIM:1"]
    assert "HP:0000001" not in d  # pure 0/10 stays absent
    assert "HP:0000002" not in d  # 0/10 + unquantified does not fall back to 0.35
    assert d["HP:0000003"] == pytest.approx((2 + 0.8) / (20 + 2.0))  # pooled 2/20
    assert d["HP:0000004"] == pytest.approx(0.5)  # explicit 50% preserved
    assert "HP:0000005" not in d  # malformed 0/0 ignored
    assert d["HP:0000006"] == pytest.approx(0.35)  # unquantified alone -> MISSING_F


def test_many_to_many_mondo_twins_and_post_merge_ic(
    tmp_path: Path, mini_index: DiseaseIndex
) -> None:
    import math
    import shutil

    from phentrieve.disease_matching.index_builder import build_index, sha256_file

    for name in ("hp.json", "phenotype.hpoa", "genes_to_phenotype.txt"):
        shutil.copy(MINI / name, tmp_path / name)
    # Map ORPHA:900001 to BOTH OMIM:100001 and OMIM:100002 via MONDO:equivalentTo
    (tmp_path / "mondo.obo").write_text(
        "[Term]\n"
        "id: MONDO:0000001\n"
        'xref: OMIM:100001 {source="MONDO:equivalentTo"}\n'
        'xref: OMIM:100002 {source="MONDO:equivalentTo"}\n'
        'xref: Orphanet:900001 {source="MONDO:equivalentTo"}\n',
        encoding="utf-8",
    )
    merged = build_index(
        tmp_path / "hp.json",
        tmp_path / "phenotype.hpoa",
        tmp_path / "genes_to_phenotype.txt",
        tmp_path / "mondo.obo",
        merge_orpha=True,
        null_draws=64,
    )
    plain = build_index(
        tmp_path / "hp.json",
        tmp_path / "phenotype.hpoa",
        tmp_path / "genes_to_phenotype.txt",
        tmp_path / "mondo.obo",
        merge_orpha=False,
        null_draws=0,
    )
    omim1 = merged.disease_index["OMIM:100001"]
    omim2 = merged.disease_index["OMIM:100002"]
    orpha1 = merged.disease_index["ORPHA:900001"]
    assert merged.twin_of[orpha1] == [omim1, omim2]
    # Unmerged plain: HP:0000003 on OMIM:100001, ORPHA:900001, OMIM:100003 -> 3/5.
    # 1:1 mini_index: ORPHA:900001 folded into OMIM:100001 -> 2/4.
    # Many-to-many merged: ORPHA:900001 folded into OMIM:100001 & OMIM:100002 -> 3/4.
    t_a1 = merged.term_index["HP:0000003"]
    assert float(plain.ic[t_a1]) == pytest.approx(-math.log(3 / 5), abs=1e-5)
    assert float(mini_index.ic[t_a1]) == pytest.approx(-math.log(2 / 4), abs=1e-5)
    assert float(merged.ic[t_a1]) == pytest.approx(-math.log(3 / 4), abs=1e-5)
    # Direct build_index records real input SHA-256 provenance and empirical null metadata
    assert merged.meta["sources"]["hp.json"]["sha256"] == sha256_file(
        tmp_path / "hp.json"
    )
    assert merged.meta["sources"]["mondo.obo"]["sha256"] == sha256_file(
        tmp_path / "mondo.obo"
    )
    assert merged.null_disease_scores is not None
    assert merged.null_disease_scores.shape[1] == 64
    assert merged.gene_ncbi_ids  # captured from genes_to_phenotype.txt


def test_csr_order_is_independent_of_hpoa_row_order(tmp_path: Path) -> None:
    import shutil

    import numpy as np

    from phentrieve.disease_matching.index_builder import build_index

    for name in ("hp.json", "genes_to_phenotype.txt", "mondo.obo"):
        shutil.copy(MINI / name, tmp_path / name)
    lines = (MINI / "phenotype.hpoa").read_text(encoding="utf-8").splitlines()
    header = [ln for ln in lines if ln.startswith("#") or ln.startswith("database_id")]
    body = [ln for ln in lines if ln not in header]
    (tmp_path / "phenotype_rev.hpoa").write_text(
        "\n".join([*header, *reversed(body)]) + "\n", encoding="utf-8"
    )
    fwd = build_index(
        MINI / "hp.json",
        MINI / "phenotype.hpoa",
        MINI / "genes_to_phenotype.txt",
        MINI / "mondo.obo",
        null_draws=0,
    )
    rev = build_index(
        tmp_path / "hp.json",
        tmp_path / "phenotype_rev.hpoa",
        tmp_path / "genes_to_phenotype.txt",
        tmp_path / "mondo.obo",
        null_draws=0,
    )
    np.testing.assert_array_equal(fwd.ann_term, rev.ann_term)
    np.testing.assert_array_equal(fwd.ann_f, rev.ann_f)
    np.testing.assert_array_equal(fwd.ann_source, rev.ann_source)


def test_phenotype_closure_detects_cycles() -> None:
    from phentrieve.disease_matching.index_builder import phenotype_closure

    labels = {"HP:0000118": "Root", "HP:0000001": "A", "HP:0000002": "B"}
    with pytest.raises(ValueError, match="Cycle"):
        phenotype_closure(
            labels,
            {"HP:0000001": ["HP:0000002"], "HP:0000002": ["HP:0000001"]},
            {},
        )
    with pytest.raises(ValueError, match="Cycle"):
        phenotype_closure(labels, {"HP:0000001": ["HP:0000001"]}, {})


def test_phenotype_closure_handles_deep_chain_without_recursion_error() -> None:
    from phentrieve.disease_matching.index_builder import ROOT, phenotype_closure

    depth = 1500
    nodes = [ROOT] + [f"HP:{i:07d}" for i in range(1000, 1000 + depth)]
    labels = {n: n for n in nodes}
    parents = {nodes[i]: [nodes[i - 1]] for i in range(1, len(nodes))}

    closure = phenotype_closure(labels, parents, {})
    assert len(closure) == len(nodes)
    assert ROOT in closure[nodes[-1]]
    assert len(closure[nodes[-1]]) == len(nodes)
