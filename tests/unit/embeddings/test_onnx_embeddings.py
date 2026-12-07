"""Unit tests for the standalone ONNX Runtime embedding encoder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import phentrieve.onnx_embeddings as onnx_embeddings
from phentrieve.embeddings import (
    _MODEL_REGISTRY,
    clear_model_registry,
    load_embedding_model,
)
from phentrieve.onnx_embeddings import (
    META_FILENAME,
    OnnxEmbeddingModel,
    is_standalone_onnx_dir,
    load_onnx_embedding_model,
)

pytestmark = pytest.mark.unit


def _write_tiny_tokenizer(path: Path) -> None:
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "seizure": 2,
        "fever": 3,
        "ataxia": 4,
        "cardiac": 5,
        "defect": 6,
        "mild": 7,
        "severe": 8,
        "chronic": 9,
        "patient": 10,
        "with": 11,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))


def _create_onnx_dir(
    model_dir: Path,
    *,
    meta: dict[str, Any] | None = None,
    hf_config: dict[str, Any] | None = None,
    sbert_config: dict[str, Any] | None = None,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.onnx").write_bytes(b"fake-onnx-model")
    _write_tiny_tokenizer(model_dir / "tokenizer.json")
    if meta is not None:
        (model_dir / META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
    if hf_config is not None:
        (model_dir / "config.json").write_text(json.dumps(hf_config), encoding="utf-8")
    if sbert_config is not None:
        (model_dir / "sentence_bert_config.json").write_text(
            json.dumps(sbert_config), encoding="utf-8"
        )
    return model_dir


class _FakeSession:
    """Deterministic fake ORT InferenceSession for unit tests."""

    def __init__(
        self,
        model_path: str,
        *,
        sess_options: Any = None,
        providers: list[str] | None = None,
        dim: int = 4,
        include_token_type_ids: bool = False,
        output_3d: bool = False,
        calls: list[dict[str, np.ndarray]] | None = None,
        created_options: list[Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.sess_options = sess_options
        self.providers = providers
        self.dim = dim
        self.include_token_type_ids = include_token_type_ids
        self.output_3d = output_3d
        self.calls = calls if calls is not None else []
        if created_options is not None:
            created_options.append(sess_options)

    def get_inputs(self) -> list[SimpleNamespace]:
        names = ["input_ids", "attention_mask"]
        if self.include_token_type_ids:
            names.append("token_type_ids")
        return [SimpleNamespace(name=name) for name in names]

    def get_outputs(self) -> list[SimpleNamespace]:
        shape: list[Any] = (
            ["batch", "seq", self.dim] if self.output_3d else ["batch", self.dim]
        )
        return [SimpleNamespace(name="embeddings", shape=shape)]

    def run(
        self,
        output_names: list[str],
        feeds: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        del output_names
        self.calls.append({k: v.copy() for k, v in feeds.items()})
        input_ids = feeds["input_ids"]
        attention_mask = feeds["attention_mask"]
        batch_size, seq_len = input_ids.shape
        if self.output_3d:
            out = np.zeros((batch_size, seq_len, self.dim), dtype=np.float32)
            for row in range(batch_size):
                for col in range(seq_len):
                    tok_id = float(input_ids[row, col])
                    out[row, col] = np.array(
                        [tok_id + 1.0, tok_id * 0.5 + 0.25, 1.0, float(col + 1)],
                        dtype=np.float32,
                    )[: self.dim]
            return [out]

        # Produce a deterministic vector per sentence independent of trailing padding
        out_2d = np.zeros((batch_size, self.dim), dtype=np.float32)
        for row in range(batch_size):
            valid_ids = input_ids[row][attention_mask[row] == 1]
            token_sum = float(valid_ids.sum()) if len(valid_ids) else 0.0
            first_tok = float(valid_ids[0]) if len(valid_ids) else 0.0
            count = float(len(valid_ids))
            vec = np.array(
                [token_sum + 1.0, first_tok + 0.5, count, token_sum * 0.1 + 2.0],
                dtype=np.float32,
            )[: self.dim]
            out_2d[row] = vec
        return [out_2d]


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    clear_model_registry()
    yield
    clear_model_registry()


def test_single_string_list_and_empty_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_model",
        meta={
            "model_name": "test/biolord",
            "max_seq_length": 32,
            "pad_token_id": 1,
            "embedding_dimension": 4,
            "normalized": True,
        },
    )
    calls: list[dict[str, np.ndarray]] = []
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(path, calls=calls, **kw),
    )

    model = load_onnx_embedding_model(model_dir)
    assert model.device == "cpu"
    assert model.max_seq_length == 32
    assert model.get_embedding_dimension() == 4
    assert model.get_sentence_embedding_dimension() == 4
    assert list(model.parameters()) == []

    empty = model.encode([])
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float32
    assert len(calls) == 0

    single = model.encode("seizure fever")
    assert single.shape == (4,)
    assert single.dtype == np.float32

    batch = model.encode(["seizure fever", "cardiac defect"])
    assert batch.shape == (2, 4)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(single, batch[0])


def test_length_sorted_batching_restores_original_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_sorted",
        meta={"embedding_dimension": 4, "max_seq_length": 32, "normalized": True},
    )
    calls: list[dict[str, np.ndarray]] = []
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(path, calls=calls, **kw),
    )

    model = OnnxEmbeddingModel(model_dir)
    phrases = [
        "patient with severe chronic cardiac defect and seizure",
        "fever",
        "mild ataxia with seizure",
        "seizure",
        "chronic cardiac defect",
        "ataxia",
    ]
    expected = np.stack([model.encode(p) for p in phrases], axis=0)
    calls.clear()

    batched = model.encode(phrases, batch_size=2)
    assert batched.shape == (len(phrases), 4)
    np.testing.assert_allclose(batched, expected)
    # 6 items with batch_size=2 => 3 batches, sorted short-to-long
    assert len(calls) == 3
    seq_lens = [call["input_ids"].shape[1] for call in calls]
    assert seq_lens == sorted(seq_lens)
    assert seq_lens[0] < seq_lens[-1]


@pytest.mark.parametrize("include_token_type_ids", [False, True])
def test_optional_token_type_ids_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_token_type_ids: bool,
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / f"onnx_tti_{include_token_type_ids}",
        meta={"embedding_dimension": 4, "max_seq_length": 16, "normalized": True},
    )
    calls: list[dict[str, np.ndarray]] = []
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(
            path,
            include_token_type_ids=include_token_type_ids,
            calls=calls,
            **kw,
        ),
    )

    model = OnnxEmbeddingModel(model_dir)
    model.encode(["seizure", "cardiac defect"])
    assert len(calls) == 1
    feeds = calls[0]
    if include_token_type_ids:
        assert "token_type_ids" in feeds
        assert feeds["token_type_ids"].dtype == np.int64
        assert feeds["token_type_ids"].shape == feeds["input_ids"].shape
        assert np.all(feeds["token_type_ids"] == 0)
    else:
        assert "token_type_ids" not in feeds


def test_3d_output_mean_pooling_and_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_3d",
        meta={"embedding_dimension": 4, "max_seq_length": 16, "normalized": False},
    )
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(path, output_3d=True, **kw),
    )

    model = OnnxEmbeddingModel(model_dir)
    vecs = model.encode(["seizure", "mild cardiac defect"], normalize_embeddings=True)
    assert vecs.shape == (2, 4)
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-6)


def test_metadata_fallback_and_thread_env_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_fallback",
        hf_config={"pad_token_id": 0, "hidden_size": 4},
        sbert_config={"max_seq_length": 24},
    )
    monkeypatch.setenv("PHENTRIEVE_ONNX_INTRA_THREADS", "3")
    created_options: list[Any] = []
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(path, created_options=created_options, **kw),
    )

    assert is_standalone_onnx_dir(model_dir) is True
    assert is_standalone_onnx_dir(tmp_path / "missing") is False

    model = OnnxEmbeddingModel(model_dir)
    assert model.max_seq_length == 24
    assert model.pad_token_id == 0
    assert model.get_embedding_dimension() == 4
    assert created_options[0].intra_op_num_threads == 3


def test_load_embedding_model_uses_standalone_onnx_caches_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_wired",
        meta={"embedding_dimension": 4, "max_seq_length": 32, "normalized": True},
    )
    session_creations = 0

    def _make_session(path: str, **kw: Any) -> _FakeSession:
        nonlocal session_creations
        session_creations += 1
        return _FakeSession(path, **kw)

    monkeypatch.setattr(onnx_embeddings.ort, "InferenceSession", _make_session)

    m1 = load_embedding_model(
        "FremyCompany/BioLORD-2023-M",
        backend="onnx",
        onnx_model_dir=model_dir,
    )
    m2 = load_embedding_model(
        "FremyCompany/BioLORD-2023-M",
        backend="onnx",
        onnx_model_dir=model_dir,
    )

    assert isinstance(m1, OnnxEmbeddingModel)
    assert m1 is m2
    assert session_creations == 1
    assert len(_MODEL_REGISTRY) == 1

    clear_model_registry()
    assert len(_MODEL_REGISTRY) == 0
    with pytest.raises(RuntimeError, match="closed"):
        m1.encode("seizure")


def test_load_embedding_model_env_var_and_fallback_when_dir_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_env",
        meta={"embedding_dimension": 4, "max_seq_length": 32, "normalized": True},
    )
    monkeypatch.setattr(
        onnx_embeddings.ort,
        "InferenceSession",
        lambda path, **kw: _FakeSession(path, **kw),
    )

    monkeypatch.setenv("PHENTRIEVE_ONNX_MODEL_DIR", str(model_dir))
    loaded = load_embedding_model("example/model", backend="onnx")
    assert isinstance(loaded, OnnxEmbeddingModel)

    # Invalid / non-existent dir falls back to SentenceTransformer(..., backend="onnx")
    clear_model_registry()
    monkeypatch.setenv("PHENTRIEVE_ONNX_MODEL_DIR", str(tmp_path / "does_not_exist"))
    mock_st_model = MagicMock(device="cpu")
    with patch(
        "phentrieve.embeddings.SentenceTransformer", return_value=mock_st_model
    ) as st:
        fallback = load_embedding_model("example/model", device="cpu", backend="onnx")

    assert fallback is mock_st_model
    st.assert_called_once()


def test_subprocess_standalone_onnx_never_imports_torch_or_transformers(
    tmp_path: Path,
) -> None:
    model_dir = _create_onnx_dir(
        tmp_path / "onnx_zero_torch",
        meta={"embedding_dimension": 4, "max_seq_length": 32, "normalized": True},
    )
    code = f"""
import sys
from types import SimpleNamespace
import numpy as np
import phentrieve.onnx_embeddings as oe
from phentrieve.embeddings import clear_model_registry, load_embedding_model

class _StubSession:
    def __init__(self, *args, **kwargs):
        pass
    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]
    def get_outputs(self):
        return [SimpleNamespace(name="embeddings", shape=["batch", 4])]
    def run(self, output_names, feeds):
        b = feeds["input_ids"].shape[0]
        return [np.ones((b, 4), dtype=np.float32)]

oe.ort.InferenceSession = _StubSession
model = load_embedding_model("example/model", backend="onnx", onnx_model_dir={str(model_dir)!r})
vec = model.encode("seizure")
assert vec.shape == (4,)
clear_model_registry()
for forbidden in ("torch", "transformers", "sentence_transformers"):
    assert forbidden not in sys.modules, f"{{forbidden}} was unexpectedly imported"
"""
    proc = subprocess.run(  # noqa: S603 - fixed interpreter and inline test snippet
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_export_script_cli_args_and_cosine_parity(tmp_path: Path) -> None:
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "export_onnx_embedding_model.py"
    )
    spec = importlib.util.spec_from_file_location("export_onnx_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args(
        [
            "--model",
            "FremyCompany/BioLORD-2023-M",
            "--output-dir",
            str(tmp_path / "out"),
            "--variant",
            "int8_per_channel",
            "--device",
            "cpu",
            "--max-seq-length",
            "64",
            "--no-verify",
        ]
    )
    assert args.variant == "int8_per_channel"
    assert args.device == "cpu"
    assert args.max_seq_length == 64
    assert args.verify is False

    ref = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    cand = np.array([[2.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    min_cos, mean_cos = mod.compute_cosine_parity(ref, cand)
    assert min_cos == pytest.approx(1.0, abs=1e-6)
    assert mean_cos == pytest.approx(1.0, abs=1e-6)
