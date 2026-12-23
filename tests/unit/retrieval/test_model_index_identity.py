"""The query encoder has to be the model that built the index."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from phentrieve.config import DEFAULT_BIOLORD_MODEL
from phentrieve.embeddings import (
    clear_model_registry,
    get_model_identity,
    load_embedding_model,
)
from phentrieve.retrieval.dense_retriever import (
    DenseRetriever,
    ModelIndexMismatchError,
)
from phentrieve.retrieval.flat_index import write_flat_index
from phentrieve.retrieval.model_policy import lookup_release_model_spec
from phentrieve.utils import generate_collection_name

pytestmark = pytest.mark.unit

GTE = "Alibaba-NLP/gte-multilingual-base"
SHA_A, SHA_B = "a" * 40, "b" * 40


class _SentenceTransformerStub:
    """Records how it was constructed; accepts attributes like the real class."""

    calls: list[tuple[str, dict[str, Any]]] = []

    # Revisions that are in the simulated offline cache; None allows all.
    cached: set[str | None] | None = None

    def __init__(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))
        if self.cached is not None and kwargs.get("revision") not in self.cached:
            raise OSError("couldn't find them in the cached files")
        self.device = kwargs.get("device", "cpu")

    def to(self, device: str) -> _SentenceTransformerStub:
        return self


@pytest.fixture(autouse=True)
def _stub_loader(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PHENTRIEVE_EMBEDDING_BACKEND", raising=False)
    monkeypatch.setattr(
        "phentrieve.embeddings.SentenceTransformer",
        _SentenceTransformerStub,
        raising=False,
    )
    monkeypatch.setattr(
        "phentrieve.embeddings._repair_gte_multilingual_position_ids",
        lambda *_: None,
    )
    _SentenceTransformerStub.calls = []
    _SentenceTransformerStub.cached = None
    clear_model_registry()
    yield
    clear_model_registry()


def test_release_model_is_loaded_at_its_pinned_revision() -> None:
    spec = lookup_release_model_spec(GTE)
    assert spec is not None
    model = load_embedding_model(GTE, device="cpu")
    _, kwargs = _SentenceTransformerStub.calls[0]
    assert kwargs["revision"] == spec.revision
    assert kwargs["trust_remote_code"] is spec.trust_remote_code is True
    assert kwargs["model_kwargs"]["code_revision"] == spec.code_revision
    assert get_model_identity(model) == (GTE, spec.revision)


def test_implicit_and_explicit_pin_share_one_instance() -> None:
    spec = lookup_release_model_spec(DEFAULT_BIOLORD_MODEL)
    assert spec is not None
    implicit = load_embedding_model(DEFAULT_BIOLORD_MODEL, device="cpu")
    explicit = load_embedding_model(
        DEFAULT_BIOLORD_MODEL,
        device="cpu",
        revision=spec.revision,
        code_revision=spec.code_revision,
        trust_remote_code=spec.trust_remote_code,
    )
    assert implicit is explicit


def test_explicit_revision_is_not_replaced_and_gets_no_trust() -> None:
    model = load_embedding_model(GTE, device="cpu", revision=SHA_A)
    _, kwargs = _SentenceTransformerStub.calls[0]
    assert kwargs["revision"] == SHA_A
    assert "trust_remote_code" not in kwargs
    assert get_model_identity(model) == (GTE, SHA_A)


def test_unlisted_model_stays_unpinned_and_untrusted() -> None:
    model = load_embedding_model("example/model", device="cpu")
    assert _SentenceTransformerStub.calls == [("example/model", {"device": "cpu"})]
    assert get_model_identity(model) == ("example/model", None)


def test_offline_with_another_snapshot_falls_back_unpinned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _SentenceTransformerStub.cached = {None}
    with caplog.at_level(logging.WARNING):
        model = load_embedding_model(DEFAULT_BIOLORD_MODEL, device="cpu")
    assert "pinned revision" in caplog.text
    assert get_model_identity(model) == (DEFAULT_BIOLORD_MODEL, None)
    n_attempts = len(_SentenceTransformerStub.calls)
    assert load_embedding_model(DEFAULT_BIOLORD_MODEL, device="cpu") is model
    assert len(_SentenceTransformerStub.calls) == n_attempts


def test_explicit_pin_never_gets_the_fallback_model() -> None:
    spec = lookup_release_model_spec(DEFAULT_BIOLORD_MODEL)
    assert spec is not None
    _SentenceTransformerStub.cached = {None}
    load_embedding_model(DEFAULT_BIOLORD_MODEL, device="cpu")
    with pytest.raises(ValueError, match="cached files"):
        load_embedding_model(
            DEFAULT_BIOLORD_MODEL, device="cpu", revision=spec.revision
        )


def test_implied_trust_does_not_reach_another_snapshot() -> None:
    spec = lookup_release_model_spec(GTE)
    assert spec is not None
    _SentenceTransformerStub.cached = {None}
    with pytest.raises(ValueError, match=spec.revision):
        load_embedding_model(GTE, device="cpu")
    assert [c[1].get("revision") for c in _SentenceTransformerStub.calls] == [
        spec.revision
    ]


def test_trust_given_by_the_caller_allows_another_snapshot() -> None:
    _SentenceTransformerStub.cached = {None}
    model = load_embedding_model(GTE, device="cpu", trust_remote_code=True)
    _, kwargs = _SentenceTransformerStub.calls[-1]
    assert kwargs["trust_remote_code"] is True
    assert "code_revision" not in kwargs["model_kwargs"]
    assert get_model_identity(model) == (GTE, None)


def test_other_load_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str, **kwargs: Any) -> None:
        _SentenceTransformerStub.calls.append((name, kwargs))
        raise RuntimeError("out of memory")

    monkeypatch.setattr("phentrieve.embeddings.SentenceTransformer", fail)
    with pytest.raises(ValueError, match="out of memory"):
        load_embedding_model(DEFAULT_BIOLORD_MODEL, device="cpu")
    assert len(_SentenceTransformerStub.calls) == 1


def _write_index(index_dir: Path, model_name: str, **metadata: Any) -> None:
    write_flat_index(
        index_dir,
        generate_collection_name(model_name),
        embeddings=np.eye(3, dtype=np.float32),
        ids=["a", "b", "c"],
        metadatas=[{"hpo_id": f"HP:000000{i}", "label": str(i)} for i in range(3)],
        documents=["a", "b", "c"],
        collection_metadata=metadata,
    )


def _encoder(name: str, revision: str | None = None) -> Any:
    return SimpleNamespace(device="cpu", _phentrieve_model_identity=(name, revision))


def test_encoder_of_another_model_is_rejected(tmp_path: Path) -> None:
    _write_index(tmp_path, "org/model-a", model="org/model-a")
    with pytest.raises(ModelIndexMismatchError, match="org/model-b"):
        DenseRetriever.from_model_name(
            _encoder("org/model-b"), "org/model-a", index_dir=tmp_path
        )


def test_index_without_model_metadata_still_opens_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_index(tmp_path, "org/model-a")
    with caplog.at_level(logging.WARNING):
        retriever = DenseRetriever.from_model_name(
            _encoder("org/model-a"), "org/model-a", index_dir=tmp_path
        )
    assert retriever is not None
    assert "does not record its embedding model" in caplog.text


@pytest.mark.parametrize(
    "encoder",
    [
        _encoder("org/model-a", SHA_A),
        _encoder("/models/Model-A", None),  # local copy
        SimpleNamespace(device="cpu"),  # identity unknown
    ],
)
def test_same_or_unknown_encoder_is_accepted(tmp_path: Path, encoder: Any) -> None:
    _write_index(
        tmp_path, "org/model-a", model="org/model-a", model_revision="unpinned"
    )
    assert (
        DenseRetriever.from_model_name(encoder, "org/model-a", index_dir=tmp_path)
        is not None
    )


def test_other_revision_of_the_same_model_only_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_index(tmp_path, "org/model-a", model="org/model-a", model_revision=SHA_A)
    with caplog.at_level(logging.WARNING):
        retriever = DenseRetriever.from_model_name(
            _encoder("org/model-a", SHA_B), "org/model-a", index_dir=tmp_path
        )
    assert retriever is not None
    assert SHA_A in caplog.text and SHA_B in caplog.text


def test_standalone_onnx_export_reports_its_source_model(tmp_path: Path) -> None:
    from phentrieve.onnx_embeddings import META_FILENAME

    (tmp_path / META_FILENAME).write_text(
        json.dumps({"model_name": "org/model-a"}), encoding="utf-8"
    )
    onnx_model = SimpleNamespace(_is_standalone_onnx=True, model_dir=tmp_path)
    assert get_model_identity(onnx_model) == ("org/model-a", None)
