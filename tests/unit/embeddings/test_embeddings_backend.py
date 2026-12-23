"""Unit tests for embedding backend selection (torch, onnx, openvino)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from phentrieve.embeddings import (
    _MODEL_REGISTRY,
    clear_model_registry,
    load_embedding_model,
)
from phentrieve.retrieval.model_policy import lookup_release_model_spec

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_model_registry()
    yield
    clear_model_registry()


def test_default_torch_backend_omits_backend_kwarg_and_calls_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PHENTRIEVE_EMBEDDING_BACKEND", raising=False)
    mock_model = MagicMock()
    mock_model.device = "cpu"

    with patch(
        "phentrieve.embeddings.SentenceTransformer", return_value=mock_model
    ) as st:
        loaded = load_embedding_model("example/model", device="cpu")

    assert loaded is mock_model
    st.assert_called_once_with("example/model", device="cpu")
    mock_model.to.assert_called_once_with("cpu")


@pytest.mark.parametrize("backend_name", ["onnx", "openvino"])
def test_non_torch_backend_passes_backend_and_skips_torch_only_steps(
    backend_name: str,
) -> None:
    mock_model = MagicMock()
    mock_model.device = "cpu"

    with (
        patch(
            "phentrieve.embeddings.SentenceTransformer", return_value=mock_model
        ) as st,
        patch("phentrieve.embeddings._repair_gte_multilingual_position_ids") as repair,
    ):
        loaded = load_embedding_model(
            "Alibaba-NLP/gte-multilingual-base",
            trust_remote_code=True,
            device="cpu",
            backend=backend_name,  # type: ignore[arg-type]
        )

    assert loaded is mock_model
    spec = lookup_release_model_spec("Alibaba-NLP/gte-multilingual-base")
    assert spec is not None
    inner_kwargs = {"code_revision": spec.code_revision}
    if backend_name == "onnx":
        inner_kwargs["provider"] = "CPUExecutionProvider"
    expected_kwargs: dict[str, object] = {
        "trust_remote_code": True,
        "device": "cpu",
        "backend": backend_name,
        "revision": spec.revision,
        "model_kwargs": inner_kwargs,
    }
    st.assert_called_once_with(
        "Alibaba-NLP/gte-multilingual-base",
        **expected_kwargs,
    )
    mock_model.to.assert_not_called()
    repair.assert_not_called()


def test_env_var_controls_backend_and_explicit_arg_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHENTRIEVE_EMBEDDING_BACKEND", "onnx")
    mock_onnx = MagicMock(device="cpu")
    mock_torch = MagicMock(device="cpu")

    with patch(
        "phentrieve.embeddings.SentenceTransformer",
        side_effect=[mock_onnx, mock_torch],
    ) as st:
        m_env = load_embedding_model("example/model", device="cpu")
        m_explicit = load_embedding_model(
            "example/model", device="cpu", backend="torch"
        )

    assert m_env is mock_onnx
    assert m_explicit is mock_torch
    assert st.call_args_list[0].kwargs == {
        "device": "cpu",
        "backend": "onnx",
        "model_kwargs": {"provider": "CPUExecutionProvider"},
    }
    assert st.call_args_list[1].kwargs == {"device": "cpu"}
    mock_onnx.to.assert_not_called()
    mock_torch.to.assert_called_once_with("cpu")
    # Distinct registry entries for torch vs onnx
    assert len(_MODEL_REGISTRY) == 2


def test_onnx_cpu_sets_cpu_execution_provider_and_cuda_does_not() -> None:
    mock_cpu = MagicMock(device="cpu")
    mock_cuda = MagicMock(device="cuda:0")

    with patch(
        "phentrieve.embeddings.SentenceTransformer",
        side_effect=[mock_cpu, mock_cuda],
    ) as st:
        load_embedding_model("example/model", device="cpu", backend="onnx")
        load_embedding_model("example/model", device="cuda:0", backend="onnx")

    assert st.call_args_list[0].kwargs == {
        "device": "cpu",
        "backend": "onnx",
        "model_kwargs": {"provider": "CPUExecutionProvider"},
    }
    assert st.call_args_list[1].kwargs == {
        "device": "cuda:0",
        "backend": "onnx",
    }


def test_invalid_backend_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Unsupported embedding backend"):
        load_embedding_model("example/model", device="cpu", backend="invalid")  # type: ignore[arg-type]

    monkeypatch.setenv("PHENTRIEVE_EMBEDDING_BACKEND", "tensorrt")
    with pytest.raises(ValueError, match="Unsupported embedding backend"):
        load_embedding_model("example/model", device="cpu")
