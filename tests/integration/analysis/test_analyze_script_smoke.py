"""End-to-end smoke test for scripts/analyze_embedding_ontology.py.

Runs the orchestrator against the real HPO SQLite DB and a temporary ChromaDB index
with tiny synthetic vectors, so no embedding model is needed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "analyze_embedding_ontology.py"


pytestmark = [pytest.mark.slow, pytest.mark.integration]


def _write_stub_index(index_dir: Path, term_ids: list[str]) -> None:
    """Build a real ChromaDB collection with deterministic synthetic vectors."""
    import chromadb

    from phentrieve.config import VectorStoreConfig
    from phentrieve.utils import generate_collection_name

    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((len(term_ids), 16)).astype(np.float32)
    name = generate_collection_name("FremyCompany/BioLORD-2023-M")
    client = chromadb.PersistentClient(
        path=str(index_dir),
        settings=VectorStoreConfig(
            path=str(index_dir), collection_name=name
        ).to_chromadb_settings(),
    )
    collection = client.create_collection(name)
    for start in range(0, len(term_ids), 5000):
        batch = slice(start, start + 5000)
        collection.add(ids=term_ids[batch], embeddings=vecs[batch])


def test_analyze_script_smoke(tmp_path, monkeypatch):
    """Run the script against a real HPO DB with synthetic embeddings."""
    from phentrieve.data_processing.hpo_database import HPODatabase
    from phentrieve.utils import get_default_data_dir, resolve_data_path

    data_dir = resolve_data_path(None, "data_dir", get_default_data_dir)
    db_path = data_dir / "hpo_data.db"
    if not db_path.exists():
        pytest.skip(f"HPO SQLite DB not present at {db_path}")

    with HPODatabase(db_path) as db:
        all_terms = db.load_all_terms()
    # Use all terms so the divergence check passes; --sample 150 limits computation.
    term_ids = [t["id"] for t in all_terms]

    # Point PHENTRIEVE_INDEX_DIR at a temp tree and build a small index there.
    _write_stub_index(tmp_path / "indexes", term_ids)
    monkeypatch.setenv("PHENTRIEVE_INDEX_DIR", str(tmp_path / "indexes"))

    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--sample",
        "150",
        "--n-pairs",
        "300",
        "--k",
        "5",
        "--umap-neighbors",
        "10",
        "--output-dir",
        str(out_dir),
        "--log-level",
        "INFO",
        "--skip-interactive",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)  # noqa: S603
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"

    # Exactly one run subdir.
    run_dirs = list(out_dir.iterdir())
    assert len(run_dirs) == 1
    run = run_dirs[0]

    expected = [
        "summary.json",
        "per_term_fidelity.csv",
        "umap_coords.csv",
        "umap_by_branch.png",
        "umap_by_fidelity.png",
        "distance_correlation.png",
        "branch_fidelity.png",
    ]
    for name in expected:
        assert (run / name).exists(), f"missing {name}; dir has {list(run.iterdir())}"

    summary = json.loads((run / "summary.json").read_text())
    assert "metrics" in summary
    assert "config" in summary
    assert summary["config"]["model_name"] == "FremyCompany/BioLORD-2023-M"
