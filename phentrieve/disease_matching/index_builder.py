"""Build the disease index from HPO release files and MONDO.

Parsing produces Phentrieve's Resnik phenotype scoring v2 tables: the conformance
tests check that an index built without the ORPHA merge matches the frozen reference
output.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests

from phentrieve.disease_matching.index import (
    SOURCE_ORPHA,
    SOURCE_OWN,
    DiseaseIndex,
    f32,
)
from phentrieve.disease_matching.scorer import build_empirical_null

logger = logging.getLogger(__name__)

BUILDER_VERSION = 2
DEFAULT_NULL_DRAWS = 2000
DEFAULT_NULL_MAX_K = 20
DEFAULT_NULL_SEED = 20261205
ROOT = "HP:0000118"  # Phenotypic abnormality
FRACTION_PRIOR = (0.8, 1.2)  # Beta prior for n/m frequencies
FREQUENCY_TERMS = {
    "HP:0040280": 1.0,  # Obligate
    "HP:0040281": 0.895,  # Very frequent
    "HP:0040282": 0.545,  # Frequent
    "HP:0040283": 0.17,  # Occasional
    "HP:0040284": 0.025,  # Very rare
}
MISSING_F = 0.35
EXCLUDED_FREQUENCY = "HP:0040285"

HPO_FILES = ("hp.json", "phenotype.hpoa", "genes_to_phenotype.txt")
MONDO_FILE = "mondo.obo"
MONDO_BASE_URL = "https://github.com/monarch-initiative/mondo/releases/download"
MONDO_LATEST_API_URL = (
    "https://api.github.com/repos/monarch-initiative/mondo/releases/latest"
)
DOWNLOAD_TIMEOUT = 120

LICENCE_NOTES = {
    "hpo": "Human Phenotype Ontology and HPO annotations; see https://hpo.jax.org. "
    "The HPO docs ask for OMIM's permission to reuse OMIM-derived annotations in other "
    "software products.",
    "orphanet": "Orphanet annotations (Orphadata Science, CC BY 4.0). Modified: merged "
    "into the annotations of MONDO-equivalent OMIM diseases. Disclose AI-assisted or "
    "automated reuse per Orphanet's CC BY 4.0 AI-use statement.",
    "mondo": "MONDO Disease Ontology (CC BY 4.0), used for OMIM-ORPHA equivalence only.",
}

_HP = re.compile(r"^(?:http://purl\.obolibrary\.org/obo/HP_|HP:)(\d{7})$")
_ALT_ID = "http://www.geneontology.org/formats/oboInOwl#hasAlternativeId"
_REPLACED_BY = "http://purl.obolibrary.org/obo/IAO_0100001"


def _hp(iri: str) -> str | None:
    m = _HP.match(iri)
    return f"HP:{m.group(1)}" if m else None


# --- Parsing ------------------------------------------------------------------


def parse_hp_json(
    path: Path,
) -> tuple[dict[str, str], dict[str, list[str]], dict[str, str]]:
    """Labels of current terms, is_a parents, and alias -> current term."""
    with path.open(encoding="utf-8") as fh:
        graph = json.load(fh)["graphs"][0]
    labels: dict[str, str] = {}
    raw_alias: dict[str, str] = {}
    for node in graph["nodes"]:
        tid = _hp(node["id"])
        if tid is None or node.get("type") != "CLASS":
            continue
        meta = node.get("meta") or {}
        deprecated = meta.get("deprecated") is True
        for pv in meta.get("basicPropertyValues") or []:
            other = _hp(pv.get("val", ""))
            if other is None:
                continue
            if not deprecated and pv["pred"] == _ALT_ID:
                raw_alias[other] = tid
            if deprecated and pv["pred"] == _REPLACED_BY:
                raw_alias[tid] = other
        if not deprecated:
            labels[tid] = node.get("lbl") or tid
    aliases: dict[str, str] = {}
    for alias in raw_alias:
        seen: set[str] = set()
        term: str | None = alias
        while term is not None and term not in labels and term not in seen:
            seen.add(term)
            term = raw_alias.get(term)
        if term is not None and term in labels and alias not in labels:
            aliases[alias] = term
    parents: dict[str, list[str]] = defaultdict(list)
    for e in graph.get("edges") or []:
        if e["pred"] != "is_a":
            continue
        sub, obj = _hp(e["sub"]), _hp(e["obj"])
        if sub is not None and obj is not None and sub in labels and obj in labels:
            parents[sub].append(obj)
    return labels, dict(parents), aliases


def phenotype_closure(
    labels: dict[str, str], parents: dict[str, list[str]], aliases: dict[str, str]
) -> dict[str, set[str]]:
    """Term (or alias) -> ancestors-or-self, restricted to the phenotype subtree."""
    closure: dict[str, set[str]] = {}

    for start in labels:
        if start in closure:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        visiting: set[str] = set()
        while stack:
            term, expanded = stack.pop()
            if expanded:
                visiting.discard(term)
                own = {term}
                for p in parents.get(term, []):
                    own |= closure[p]
                closure[term] = own
                continue
            if term in closure:
                continue
            if term in visiting:
                raise ValueError(f"Cycle detected in HPO ontology involving {term}")
            visiting.add(term)
            stack.append((term, True))
            for p in parents.get(term, []):
                if p in visiting:
                    raise ValueError(
                        f"Cycle detected in HPO ontology involving {term} -> {p}"
                    )
                if p not in closure:
                    stack.append((p, False))

    for alias, term in aliases.items():
        closure[alias] = closure.get(term, {term})
    inside = {t for t, anc in closure.items() if ROOT in anc}
    return {t: anc & inside for t, anc in closure.items() if t in inside}


def parse_hpoa(
    path: Path, aliases: dict[str, str]
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Disease -> {term: frequency} for positive phenotype rows, and disease labels."""
    labels: dict[str, str] = {}
    # per (disease, term): [n_obs, n_total, quantified_other | None, has_unquantified, absent]
    pairs: dict[str, dict[str, list[Any]]] = defaultdict(dict)
    seen: set[tuple[str, ...]] = set()
    cols: list[str] | None = None
    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if cols is None:
                cols = fields
                continue
            row = dict(
                zip(cols, fields + [""] * (len(cols) - len(fields)), strict=False)
            )
            if row["aspect"] != "P":
                continue
            term = aliases.get(row["hpo_id"], row["hpo_id"])
            freq = row["frequency"].strip()
            key = (
                row["database_id"],
                row["qualifier"],
                term,
                row["reference"],
                row["evidence"],
                row["onset"],
                freq,
                row["sex"],
                row["modifier"],
            )
            if key in seen:
                continue
            seen.add(key)
            if row["disease_name"] and not labels.get(row["database_id"]):
                labels[row["database_id"]] = row["disease_name"]
            else:
                labels.setdefault(row["database_id"], row["disease_name"])
            ev = pairs[row["database_id"]].setdefault(term, [0, 0, None, False])
            frac = re.fullmatch(r"(\d+)/(\d+)", freq)
            if row["qualifier"] == "NOT" or freq == EXCLUDED_FREQUENCY:
                continue
            if frac:
                denom = int(frac.group(2))
                if denom > 0:
                    ev[0] += min(int(frac.group(1)), denom)
                    ev[1] += denom
            elif freq in ("", "-"):
                ev[3] = True
            elif freq in FREQUENCY_TERMS:
                f = FREQUENCY_TERMS[freq]
                if ev[2] is None or f > ev[2]:
                    ev[2] = f
            elif pct := re.fullmatch(r"(\d+(?:\.\d+)?)%", freq):
                f = min(1.0, float(pct.group(1)) / 100)
                if f > 0 and (ev[2] is None or f > ev[2]):
                    ev[2] = f
            else:
                ev[3] = True
    a, b = FRACTION_PRIOR
    terms: dict[str, dict[str, float]] = {}
    for disease, by_term in pairs.items():
        for term, (
            m,
            n,
            quantified_other,
            has_unquantified,
        ) in by_term.items():
            value: float | None
            if n > 0:
                if m > 0:
                    value = (m + a) / (n + a + b)
                elif quantified_other is not None:
                    # 0/n combined with explicit positive categorical/% frequency
                    value = float(quantified_other)
                else:
                    # Pure 0/n or 0/n + unquantified row: do not fall back to MISSING_F
                    value = None
            elif quantified_other is not None:
                value = float(quantified_other)
            elif has_unquantified:
                value = MISSING_F
            else:
                value = None
            if value is not None:
                terms.setdefault(disease, {})[term] = value
    return terms, labels


def _parse_genes_to_phenotype_with_ids(
    path: Path, hpoa: dict[str, Any]
) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Gene symbol -> diseases with a positive HPOA annotation, plus gene -> NCBI ID."""
    gene_dis: dict[str, set[str]] = defaultdict(set)
    gene_ncbi: dict[str, str] = {}
    cols: list[str] | None = None
    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if cols is None:
                cols = fields
                continue
            row = dict(
                zip(cols, fields + [""] * (len(cols) - len(fields)), strict=False)
            )
            sym = row.get("gene_symbol", "").strip()
            dis = row.get("disease_id", "").strip()
            if sym and dis in hpoa:
                gene_dis[sym].add(dis)
                ncbi = row.get("ncbi_gene_id", "").strip()
                if ncbi and ncbi != "-" and sym not in gene_ncbi:
                    gene_ncbi[sym] = ncbi
    return gene_dis, gene_ncbi


def parse_genes_to_phenotype(path: Path, hpoa: dict[str, Any]) -> dict[str, set[str]]:
    """Gene symbol -> diseases with a positive HPOA annotation."""
    gene_dis, _ = _parse_genes_to_phenotype_with_ids(path, hpoa)
    return gene_dis


_MONDO_EQUIV_RE = re.compile(r"\bMONDO:equivalentTo\b")


def parse_mondo_equivalences(path: Path) -> dict[str, set[str]]:
    """OMIM:x -> {ORPHA:y} for `MONDO:equivalentTo` xref pairs on one non-obsolete term."""
    out: dict[str, set[str]] = defaultdict(set)
    omim: list[str] = []
    orpha: list[str] = []
    obsolete = False

    def flush() -> None:
        if not obsolete:
            for o in omim:
                out[o].update(orpha)

    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if line.startswith("["):
                flush()
                omim, orpha, obsolete = [], [], False
            elif line.startswith("is_obsolete: true"):
                obsolete = True
            elif line.startswith("xref: ") and _MONDO_EQUIV_RE.search(line):
                ref = line[6:].split(None, 1)[0]
                if ref.startswith("OMIM:") and ref[5:].isdigit():
                    omim.append(ref)
                elif ref.startswith("Orphanet:") and ref[9:].isdigit():
                    orpha.append("ORPHA:" + ref[9:])
    flush()
    return {k: v for k, v in out.items() if v}


# --- Building -----------------------------------------------------------------


def build_index(
    hp_json: Path,
    hpoa_path: Path,
    genes_to_phenotype: Path,
    mondo_obo: Path | None = None,
    *,
    merge_orpha: bool = True,
    null_draws: int = DEFAULT_NULL_DRAWS,
    null_max_k: int = DEFAULT_NULL_MAX_K,
    null_seed: int = DEFAULT_NULL_SEED,
    meta: dict[str, Any] | None = None,
) -> DiseaseIndex:
    """Build the index; with ``merge_orpha`` OMIM diseases also get their ORPHA twins' rows."""
    if merge_orpha and mondo_obo is None:
        raise ValueError("merge_orpha needs a MONDO file")
    labels, parents, aliases = parse_hp_json(hp_json)
    closure = phenotype_closure(labels, parents, aliases)
    hpoa, hpoa_labels = parse_hpoa(hpoa_path, aliases)
    equivalents = parse_mondo_equivalences(mondo_obo) if mondo_obo is not None else {}

    # IC(t) = -ln(n(t)/N) over diseases with >= 1 positive phenotype-subtree term.
    # When merge_orpha is enabled, deduplicate ORPHA twins that fold into an OMIM entry in hpoa.
    folded_orphas: set[str] = set()
    if merge_orpha:
        for omim_id, orpha_ids in equivalents.items():
            if omim_id in hpoa:
                folded_orphas.update(orpha_ids)

    counts: dict[str, int] = defaultdict(int)
    total = 0
    for dis_id, terms in hpoa.items():
        if merge_orpha and dis_id in folded_orphas:
            continue
        reached: set[str] = set()
        for t in terms:
            reached |= closure.get(t, set())
        if merge_orpha and dis_id in equivalents:
            for orpha_id in equivalents[dis_id]:
                for t in hpoa.get(orpha_id, ()):
                    reached |= closure.get(t, set())
        if reached:
            total += 1
            for anc in reached:
                counts[anc] += 1
    ic_of = {t: -math.log(n / total) for t, n in counts.items()}

    gene_dis, gene_ncbi_ids = _parse_genes_to_phenotype_with_ids(
        genes_to_phenotype, hpoa
    )
    linked: dict[str, dict[str, float]] = {}
    for diseases in gene_dis.values():
        for d in diseases:
            if d in linked:
                continue
            merged: dict[str, float] = {}
            for raw, f in hpoa[d].items():
                term = aliases.get(raw, raw)
                if term in closure and f > merged.get(term, -1.0):
                    merged[term] = f
            if merged:
                linked[d] = merged

    ids = sorted(t for t in labels if t in closure)
    index = {t: i for i, t in enumerate(ids)}
    ic = f32([ic_of.get(t, 0.0) for t in ids])
    order: list[int] = []
    done: set[str] = set()
    for term_id in ids:
        if term_id in done:
            continue
        stack: list[tuple[str, bool]] = [(term_id, False)]
        visiting: set[str] = set()
        while stack:
            t, expanded = stack.pop()
            if expanded:
                visiting.discard(t)
                if t not in done:
                    done.add(t)
                    order.append(index[t])
                continue
            if t in done:
                continue
            if t in visiting:
                raise ValueError(f"Cycle detected in HPO ontology involving {t}")
            visiting.add(t)
            stack.append((t, True))
            for p in reversed(parents.get(t, [])):
                if p not in index:
                    continue
                if p in visiting:
                    raise ValueError(
                        f"Cycle detected in HPO ontology involving {t} -> {p}"
                    )
                if p not in done:
                    stack.append((p, False))
    self_ic = np.zeros(len(ids))
    for ti in order:
        ps = [index[p] for p in parents.get(ids[ti], []) if p in index]
        self_ic[ti] = max([ic[ti], *(self_ic[p] for p in ps)])
    anc_rows = [sorted(index[a] for a in closure[term_id]) for term_id in ids]
    anc_ptr = np.cumsum([0, *map(len, anc_rows)])
    anc_idx = np.fromiter((a for row in anc_rows for a in row), dtype=np.int64)

    disease_ids = sorted(linked)
    d_index = {d: i for i, d in enumerate(disease_ids)}

    def to_rows(terms: dict[str, float]) -> dict[int, float]:
        rows: dict[int, float] = {}
        for raw, f in terms.items():
            ti = index.get(aliases.get(raw, raw))
            if ti is not None and self_ic[ti] > 0 and f > rows.get(ti, -1.0):
                rows[ti] = f
        return rows

    twins: dict[int, list[int]] = {}
    ann_term: list[int] = []
    ann_f: list[float] = []
    ann_source: list[int] = []
    ptr = [0]
    n_enriched = 0
    for d in disease_ids:
        own = {
            index[term]: f for term, f in linked[d].items() if self_ic[index[term]] > 0
        }
        rows: dict[int, tuple[float, int]] = {
            ti: (f, SOURCE_OWN) for ti, f in own.items()
        }
        orphas = sorted(equivalents.get(d, ()))
        in_universe = [d_index[o] for o in orphas if o in d_index]
        if in_universe:
            twins[d_index[d]] = in_universe
        if merge_orpha:
            gained = False
            for o in orphas:
                if o not in hpoa:
                    continue
                for ti, f in to_rows(hpoa[o]).items():
                    if ti in rows:
                        old_f, src = rows[ti]
                        rows[ti] = (max(old_f, f), src | SOURCE_ORPHA)
                    else:
                        rows[ti] = (f, SOURCE_ORPHA)
                        gained = True
            n_enriched += gained
        for ti, (f, src) in sorted(rows.items()):
            ann_term.append(ti)
            ann_f.append(f)
            ann_source.append(src)
        ptr.append(len(ann_term))

    gene_diseases = {
        g: sorted(d_index[d] for d in ds if d in d_index)
        for g, ds in sorted(gene_dis.items())
        if any(d in d_index for d in ds)
    }
    info = dict(meta or {})
    sources_info: dict[str, dict[str, str]] = {
        k: dict(v)
        for k, v in (info.get("sources") or {}).items()
        if isinstance(v, dict)
    }
    input_files: list[tuple[str, Path]] = [
        ("hp.json", hp_json),
        ("phenotype.hpoa", hpoa_path),
        ("genes_to_phenotype.txt", genes_to_phenotype),
    ]
    if mondo_obo is not None:
        input_files.append(("mondo.obo", mondo_obo))
    for name, fpath in input_files:
        entry = sources_info.setdefault(name, {})
        entry["sha256"] = sha256_file(fpath)

    info.update(
        {
            "builder_version": BUILDER_VERSION,
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "merge_orpha": merge_orpha,
            "n_terms": len(ids),
            "n_diseases": len(disease_ids),
            "n_genes": len(gene_diseases),
            "n_omim_enriched": n_enriched,
            "n_twin_groups": len(twins),
            "sources": sources_info,
            "licences": LICENCE_NOTES,
        }
    )
    built = DiseaseIndex(
        term_ids=ids,
        term_labels=[labels[t] for t in ids],
        aliases={a: t for a, t in aliases.items() if t in index},
        ic=ic,
        self_ic=self_ic,
        anc_ptr=anc_ptr,
        anc_idx=anc_idx,
        disease_ids=disease_ids,
        disease_labels=[hpoa_labels.get(d, d) for d in disease_ids],
        dis_ptr=np.asarray(ptr, dtype=np.int64),
        ann_term=np.asarray(ann_term, dtype=np.int64),
        ann_f=f32(ann_f),
        ann_source=np.asarray(ann_source, dtype=np.int8),
        gene_diseases=gene_diseases,
        gene_ncbi_ids={
            g: gene_ncbi_ids[g] for g in gene_diseases if g in gene_ncbi_ids
        },
        twins=twins,
        other_terms=sorted(
            {t for t in labels if t not in index}
            | {a for a, t in aliases.items() if t in labels and t not in index}
        ),
        meta=info,
    )
    if null_draws > 0:
        null_pair = build_empirical_null(
            built, max_k=null_max_k, n_draws=null_draws, seed=null_seed
        )
        if null_pair is not None:
            built.null_disease_scores, built.null_gene_scores = null_pair
            built.meta["null_model"] = {
                "method": "pooled_antichain_empirical",
                "seed": null_seed,
                "n_draws": int(built.null_disease_scores.shape[1]),
                "max_k": int(built.null_disease_scores.shape[0]),
            }
    return built


# --- Sources ------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    logger.info("Downloading %s", url)
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_RELEASE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_release_tag(tag: str, label: str) -> str:
    cleaned = tag.strip()
    if not _RELEASE_TAG_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid {label} release tag: {tag!r}")
    return cleaned


def latest_mondo_version() -> str:
    response = requests.get(
        MONDO_LATEST_API_URL,
        headers={"Accept": "application/vnd.github.v3+json"},
        timeout=30,
    )
    response.raise_for_status()
    tag = response.json().get("tag_name")
    if not isinstance(tag, str) or not tag:
        raise RuntimeError("GitHub API response for MONDO is missing 'tag_name'")
    return _validate_release_tag(tag, "MONDO")


def resolve_mondo_version(version: str | None) -> str:
    """Resolve ``None`` or ``'latest'`` to the latest published MONDO tag."""
    if version is None or version.strip().lower() == "latest":
        return latest_mondo_version()
    return _validate_release_tag(version, "MONDO")


def fetch_sources(
    sources_dir: Path,
    hpo_version: str,
    mondo_version: str,
    hpo_base_url: str,
    force: bool = False,
) -> dict[str, Any]:
    """Download the pinned inputs (skipping present files unless ``force``) and checksum them."""
    safe_hpo = _validate_release_tag(hpo_version, "HPO")
    safe_mondo = _validate_release_tag(mondo_version, "MONDO")
    resolved_root = sources_dir.resolve()

    files: dict[str, dict[str, str]] = {}
    targets = [
        (name, f"{hpo_base_url}/{safe_hpo}/{name}", sources_dir / safe_hpo / name)
        for name in HPO_FILES
    ]
    targets.append(
        (
            MONDO_FILE,
            f"{MONDO_BASE_URL}/{safe_mondo}/{MONDO_FILE}",
            sources_dir / f"mondo-{safe_mondo}" / MONDO_FILE,
        )
    )
    for name, url, path in targets:
        if not path.resolve().is_relative_to(resolved_root):
            raise ValueError(f"Source path escapes sources_dir: {path}")
        if force or not path.is_file():
            _download(url, path)
        files[name] = {"url": url, "path": str(path), "sha256": sha256_file(path)}
    return {"hpo_version": safe_hpo, "mondo_version": safe_mondo, "files": files}
