"""Standalone ONNX Runtime embedding encoder with zero PyTorch dependency.

Uses only ``numpy``, ``onnxruntime``, and Rust ``tokenizers`` so inference
containers and CPU deployments can encode clinical text without importing
``torch``, ``transformers``, or ``sentence_transformers``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

META_FILENAME = "phentrieve_onnx_meta.json"
DEFAULT_ONNX_FILE = "model.onnx"
DEFAULT_TOKENIZER_FILE = "tokenizer.json"
DEFAULT_MAX_SEQ_LENGTH = 64
DEFAULT_PAD_TOKEN_ID = 1
_ROBERTA_FAMILY_MODEL_TYPES = frozenset({"roberta", "xlm-roberta", "camembert"})


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _resolve_contained_file(
    root: Path,
    meta: dict[str, Any],
    *,
    field_name: str,
    default: str,
) -> Path:
    """Resolve a metadata filename strictly inside *root*, rejecting traversal."""
    if field_name in meta and meta[field_name] is not None:
        raw = meta[field_name]
        if not isinstance(raw, str):
            raise ValueError(
                f"Metadata field '{field_name}' must be a filename string, got {type(raw).__name__}."
            )
        filename = raw.strip()
        if (
            not filename
            or filename in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or ".." in filename
        ):
            raise ValueError(
                f"Invalid filename in metadata field '{field_name}': {raw!r}"
            )
    else:
        filename = default

    root_resolved = root.resolve()
    resolved = (root_resolved / filename).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(
            f"Metadata field '{field_name}' resolves outside model directory: {filename!r}"
        )
    return resolved


def read_onnx_model_name(model_dir: str | Path) -> str | None:
    """Return ``model_name`` from ``phentrieve_onnx_meta.json`` if present."""
    root = Path(model_dir).expanduser()
    meta = _read_json(root / META_FILENAME)
    raw_name = meta.get("model_name")
    if isinstance(raw_name, str):
        cleaned = raw_name.strip()
        return cleaned or None
    return None


def _resolve_positive_int(*values: Any, default: int) -> int:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return default


def _resolve_non_negative_int(*values: Any, default: int) -> int:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return default


def _resolve_intra_threads() -> int | None:
    for env_var in ("PHENTRIEVE_ONNX_INTRA_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(env_var)
        if not raw:
            continue
        try:
            threads = int(raw.strip())
        except ValueError:
            logger.warning("Ignoring invalid %s=%r", env_var, raw)
            continue
        if threads > 0:
            return threads
    return None


def is_standalone_onnx_dir(model_dir: str | Path | None) -> bool:
    """Return True if *model_dir* contains a standalone ONNX model and tokenizer."""
    if not model_dir:
        return False
    root = Path(model_dir).expanduser()
    if not root.is_dir():
        return False
    meta = _read_json(root / META_FILENAME)
    try:
        onnx_path = _resolve_contained_file(
            root, meta, field_name="onnx_file", default=DEFAULT_ONNX_FILE
        )
        tok_path = _resolve_contained_file(
            root, meta, field_name="tokenizer_file", default=DEFAULT_TOKENIZER_FILE
        )
    except ValueError:
        return False
    return onnx_path.is_file() and tok_path.is_file()


class OnnxEmbeddingModel:
    """Drop-in CPU embedding encoder backed by ONNX Runtime and Rust tokenizers."""

    _is_standalone_onnx: bool = True

    def __init__(
        self,
        model_dir: str | Path,
        *,
        providers: Sequence[str] | None = None,
        max_seq_length: int | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Standalone ONNX model directory does not exist: {self.model_dir}"
            )

        meta = _read_json(self.model_dir / META_FILENAME)
        sbert_cfg = _read_json(self.model_dir / "sentence_bert_config.json")
        hf_cfg = _read_json(self.model_dir / "config.json")

        onnx_path = _resolve_contained_file(
            self.model_dir, meta, field_name="onnx_file", default=DEFAULT_ONNX_FILE
        )
        tokenizer_path = _resolve_contained_file(
            self.model_dir,
            meta,
            field_name="tokenizer_file",
            default=DEFAULT_TOKENIZER_FILE,
        )
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

        self.model_name = str(meta.get("model_name") or self.model_dir.name)
        self.device = "cpu"
        self.normalized = bool(meta.get("normalized", False))

        self._tok_lock = threading.Lock()
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))

        tok_padding = self._tokenizer.padding
        tok_padding_pad_id = (
            tok_padding.get("pad_id") if isinstance(tok_padding, dict) else None
        )
        self.pad_token_id = _resolve_non_negative_int(
            pad_token_id,
            meta.get("pad_token_id"),
            hf_cfg.get("pad_token_id"),
            tok_padding_pad_id,
            self._tokenizer.token_to_id("[PAD]"),
            self._tokenizer.token_to_id("<pad>"),
            default=DEFAULT_PAD_TOKEN_ID,
        )

        hf_max_pos = hf_cfg.get("max_position_embeddings")
        if (
            isinstance(hf_max_pos, int)
            and not isinstance(hf_max_pos, bool)
            and hf_cfg.get("model_type") in _ROBERTA_FAMILY_MODEL_TYPES
            and hf_max_pos > self.pad_token_id + 1
        ):
            hf_max_pos = hf_max_pos - (self.pad_token_id + 1)

        self.max_seq_length = _resolve_positive_int(
            max_seq_length,
            meta.get("max_seq_length"),
            sbert_cfg.get("max_seq_length"),
            hf_max_pos,
            default=DEFAULT_MAX_SEQ_LENGTH,
        )

        self._tokenizer.enable_truncation(max_length=self.max_seq_length)
        pad_token = self._tokenizer.id_to_token(self.pad_token_id) or "<pad>"
        self._tokenizer.enable_padding(pad_id=self.pad_token_id, pad_token=pad_token)

        sess_options = ort.SessionOptions()
        intra_threads = _resolve_intra_threads()
        if intra_threads is not None:
            sess_options.intra_op_num_threads = intra_threads

        resolved_providers = (
            list(providers) if providers is not None else ["CPUExecutionProvider"]
        )
        self._session: ort.InferenceSession | None = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=resolved_providers,
        )

        input_names = {inp.name for inp in self._session.get_inputs()}
        self._needs_token_type_ids = "token_type_ids" in input_names
        outputs = self._session.get_outputs()
        if not outputs:
            raise ValueError(f"ONNX model '{onnx_path}' exposes no outputs.")
        self._output_name = outputs[0].name

        output_shape = getattr(outputs[0], "shape", None) or ()
        shape_dim = output_shape[-1] if output_shape else None
        dim = _resolve_positive_int(
            meta.get("embedding_dimension"),
            shape_dim,
            hf_cfg.get("hidden_size"),
            default=0,
        )
        if dim <= 0:
            raise ValueError(
                f"Unable to determine embedding dimension for ONNX model in {self.model_dir}"
            )
        self._embedding_dimension = dim

    def get_embedding_dimension(self) -> int:
        return self._embedding_dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self._embedding_dimension

    def parameters(self) -> Iterator[Any]:
        return iter(())

    def close(self) -> None:
        self._session = None

    def _encode_batch(self, batch_texts: list[str]) -> np.ndarray:
        session = self._session
        if session is None:
            raise RuntimeError("OnnxEmbeddingModel session is closed.")

        with self._tok_lock:
            encodings = self._tokenizer.encode_batch(batch_texts)

        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            return np.zeros(
                (len(batch_texts), self._embedding_dimension), dtype=np.float32
            )
        attention_mask = np.asarray(
            [enc.attention_mask for enc in encodings], dtype=np.int64
        )
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        raw_output = session.run([self._output_name], feeds)[0]
        embeddings = np.asarray(raw_output, dtype=np.float32)
        if embeddings.ndim == 3:
            mask = attention_mask[:, :, None].astype(np.float32)
            denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            embeddings = (embeddings * mask).sum(axis=1) / denom
        return embeddings

    def encode(
        self,
        sentences: str | Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
        device: str | None = None,
    ) -> np.ndarray:
        del show_progress_bar, convert_to_numpy, device
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        if isinstance(sentences, str):
            single_input = True
            texts: list[str] = [sentences]
        else:
            single_input = False
            texts = list(sentences)
        if not texts:
            return np.empty((0, self._embedding_dimension), dtype=np.float32)

        if len(texts) <= batch_size:
            result = self._encode_batch(texts)
        else:
            order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
            ordered_texts = [texts[idx] for idx in order]
            result = np.empty((len(texts), self._embedding_dimension), dtype=np.float32)
            for start in range(0, len(ordered_texts), batch_size):
                batch_emb = self._encode_batch(
                    ordered_texts[start : start + batch_size]
                )
                result[order[start : start + batch_size]] = batch_emb

        if normalize_embeddings and not self.normalized:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = np.divide(
                result, norms, out=np.zeros_like(result), where=norms > 0.0
            )

        if single_input:
            return np.asarray(result[0], dtype=np.float32)
        return result


def load_onnx_embedding_model(
    model_dir: str | Path,
    *,
    providers: Sequence[str] | None = None,
) -> OnnxEmbeddingModel:
    """Load a standalone ONNX Runtime embedding model from *model_dir*."""
    return OnnxEmbeddingModel(model_dir, providers=providers)
