"""Strategies that combine components must see every vector of a candidate term.

The vector search returns a truncated list. A component that did not make it is a
weak match and has to be scored as one, not treated as if the term lacked it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from phentrieve.retrieval.dense_retriever import DenseRetriever, RetrievalError
from phentrieve.retrieval.flat_index import FlatVectorCollection

pytestmark = pytest.mark.unit

DIM = 16
CUSTOM = {"custom_formula": "0.5 * label + 0.5 * max(synonyms)"}
COMBINING = [
    ("label_synonyms_min", {}),
    ("label_synonyms_consensus", {}),
    ("all_min", {}),
    ("all_weighted", {}),
    ("custom", CUSTOM),
]


def _vector(rng: np.random.Generator, similarity: float) -> np.ndarray:
    """A unit vector with the given cosine similarity to the first axis."""
    rest = rng.normal(size=DIM)
    rest[0] = 0.0
    rest *= np.sqrt(1 - similarity**2) / np.linalg.norm(rest)
    rest[0] = similarity
    return rest.astype(np.float32)


def _rows() -> tuple[list[np.ndarray], list[str], list[dict[str, Any]]]:
    rng = np.random.default_rng(3)
    vectors: list[np.ndarray] = []
    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []

    def add(hpo_id: str, component: str, similarity: float) -> None:
        vectors.append(_vector(rng, similarity))
        ids.append(f"{hpo_id}__{component}__0")
        metadatas.append({"hpo_id": hpo_id, "component": component, "label": hpo_id})

    # One strong synonym but an unrelated label, against a term that fits overall.
    add("HP:0000001", "label", 0.20)
    add("HP:0000001", "synonym", 0.95)
    add("HP:0000002", "label", 0.90)
    add("HP:0000002", "synonym", 0.88)
    for i in range(3, 400):
        add(f"HP:{i:07d}", "label", float(rng.uniform(0.3, 0.8)))
        add(f"HP:{i:07d}", "synonym", float(rng.uniform(0.3, 0.8)))
    return vectors, ids, metadatas


class _Encoder:
    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def encode(
        self,
        texts: list[str],
        device: str | None = None,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        # At INFO, SentenceTransformer shows a progress bar unless told not to.
        assert not show_progress_bar
        self.calls += 1
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        out[:, 0] = 2.0  # not normalized on purpose
        return out


class _ChromaStub:
    """Exact cosine search with the parts of the Chroma API the retriever uses."""

    metadata = {"index_type": "multi_vector"}
    name = "stub"

    def __init__(self) -> None:
        vectors, self._ids, self._metadatas = _rows()
        self._vectors = np.stack(vectors)
        self.fail_get = False

    def count(self) -> int:
        return len(self._ids)

    def query(self, *, query_embeddings, n_results, include, where=None):
        q = np.asarray(query_embeddings, dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        distances = 1.0 - q @ self._vectors.T
        order = np.argsort(distances, axis=1)[:, :n_results]
        return {
            "ids": [[self._ids[i] for i in row] for row in order],
            "metadatas": [[self._metadatas[i] for i in row] for row in order],
            "documents": [["" for _ in row] for row in order],
            "distances": np.take_along_axis(distances, order, axis=1).tolist(),
        }

    def get(self, *, where, include):
        if self.fail_get:
            raise RuntimeError("database is locked")
        wanted = set(where["hpo_id"]["$in"])
        rows = [i for i, m in enumerate(self._metadatas) if m["hpo_id"] in wanted]
        return {
            "ids": [self._ids[i] for i in rows],
            "metadatas": [self._metadatas[i] for i in rows],
            "documents": ["" for _ in rows],
            "embeddings": self._vectors[rows],
        }


def _retriever(backend: str) -> DenseRetriever:
    if backend == "chroma":
        return DenseRetriever(_Encoder(), _ChromaStub())  # type: ignore[arg-type]
    vectors, ids, metadatas = _rows()
    collection = FlatVectorCollection(
        name="flat",
        vectors=np.stack(vectors),
        ids=ids,
        metadatas=metadatas,
        documents=[""] * len(ids),
        metadata={"index_type": "multi_vector"},
    )
    return DenseRetriever(_Encoder(), collection)  # type: ignore[arg-type]


ALL_TERMS = frozenset(m["hpo_id"] for m in _rows()[2])


def _scores(results: list[dict[str, Any]]) -> list[tuple[str, float]]:
    return [(r["hpo_id"], round(r["similarity"], 5)) for r in results]


def _batch_scores(entry: dict[str, Any]) -> list[tuple[str, float]]:
    return [
        (hpo_id, round(similarity, 5))
        for hpo_id, similarity in zip(
            entry["ids"][0], entry["similarities"][0], strict=True
        )
    ]


@pytest.mark.parametrize("backend", ["flat", "chroma"])
@pytest.mark.parametrize(("strategy", "kwargs"), COMBINING)
def test_small_result_count_gives_the_scores_of_a_full_scan(
    backend: str, strategy: str, kwargs: dict[str, Any]
) -> None:
    retriever = _retriever(backend)
    exact = retriever.query_multi_vector(
        "x", len(ALL_TERMS), strategy, allowed_term_ids=ALL_TERMS, **kwargs
    )
    assert exact
    single = retriever.query_multi_vector("x", 2, strategy, **kwargs)
    batch = retriever.query_batch_multi_vector(["x", "y"], 2, strategy, **kwargs)
    by_term = dict(_scores(exact))
    for scores in (_scores(single), *(_batch_scores(entry) for entry in batch)):
        assert scores[0][0] == exact[0]["hpo_id"]
        for hpo_id, score in scores:
            assert score == pytest.approx(by_term[hpo_id], abs=1e-4)


@pytest.mark.parametrize("backend", ["flat", "chroma"])
def test_min_strategy_penalizes_an_unretrieved_weak_label(backend: str) -> None:
    results = _retriever(backend).query_multi_vector("x", 2, "label_synonyms_min")
    assert results[0]["hpo_id"] == "HP:0000002"
    assert results[0]["similarity"] == pytest.approx(0.88, abs=1e-4)
    assert "HP:0000001" not in {r["hpo_id"] for r in results if r["similarity"] > 0.3}


@pytest.mark.parametrize("backend", ["flat", "chroma"])
def test_texts_are_encoded_once(backend: str) -> None:
    retriever = _retriever(backend)
    retriever.query_batch_multi_vector(["x", "y"], 2, "all_weighted")
    assert retriever.model.calls == 1  # type: ignore[attr-defined]


@pytest.mark.parametrize("backend", ["flat", "chroma"])
@pytest.mark.parametrize("strategy", ["label_only", "label_synonyms_max", "all_max"])
def test_best_vector_strategies_do_not_rescore(
    backend: str, strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = _retriever(backend)

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("rescoring is not needed for this strategy")

    monkeypatch.setattr(retriever, "_rescore_candidate_terms", fail)
    assert retriever.query_multi_vector("x", 2, strategy)
    assert retriever.query_batch_multi_vector(["x"], 2, strategy)[0]["ids"][0]


def test_chroma_failure_is_reported_instead_of_partial_scores() -> None:
    retriever = _retriever("chroma")
    retriever.collection.fail_get = True  # type: ignore[attr-defined]
    with pytest.raises(RetrievalError, match="database is locked"):
        retriever.query_multi_vector("x", 2, "all_min")


def test_batch_and_single_queries_agree() -> None:
    retriever = _retriever("flat")
    single = retriever.query_multi_vector("x", 5, "all_weighted")
    batch = retriever.query_batch_multi_vector(["x"] * 70, 5, "all_weighted")
    assert all(_batch_scores(entry) == _scores(single) for entry in batch)


@pytest.mark.parametrize("backend", ["flat", "chroma"])
@pytest.mark.parametrize("restricted", [False, True])
def test_bare_synonyms_in_a_formula_mean_the_best_synonym(
    backend: str, restricted: bool
) -> None:
    rng = np.random.default_rng(5)
    rows = [("label", 0.5), ("synonym", 0.4), ("synonym", 0.9), ("synonym", 0.6)]
    vectors = np.stack([_vector(rng, similarity) for _, similarity in rows])
    ids = [f"HP:0000001__{i}" for i in range(len(rows))]
    metadatas = [
        {"hpo_id": "HP:0000001", "component": component, "label": "Term"}
        for component, _ in rows
    ]
    retriever = _retriever(backend)
    if backend == "chroma":
        stub: Any = retriever.collection
        stub._vectors, stub._ids, stub._metadatas = vectors, ids, metadatas
    else:
        retriever.collection = FlatVectorCollection(  # type: ignore[assignment]
            name="flat",
            vectors=vectors,
            ids=ids,
            metadatas=metadatas,
            documents=[""] * len(ids),
            metadata={"index_type": "multi_vector"},
        )
    (result,) = retriever.query_multi_vector(
        "x",
        2,
        "custom",
        custom_formula="synonyms",
        allowed_term_ids={"HP:0000001"} if restricted else None,
    )
    assert result["similarity"] == pytest.approx(0.9, abs=1e-4)
    assert result["component_scores"]["synonyms"] == pytest.approx(
        [0.9, 0.6, 0.4], abs=1e-4
    )
