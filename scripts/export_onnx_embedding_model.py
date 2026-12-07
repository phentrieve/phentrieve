#!/usr/bin/env python3
"""Build-time exporter and quantizer for standalone ONNX embedding models.

Exports a SentenceTransformer encoder (backbone + pooling + optional dense +
L2 normalization) into External Data ONNX format (``model.onnx`` +
``model.onnx.data``), saves the Rust ``tokenizer.json``, writes
``phentrieve_onnx_meta.json``, and optionally verifies cosine parity against
PyTorch FP32 across multilingual clinical phrases.

Supported variants:
    - ``fp32``: Full FP32 weights in external data format.
    - ``fp32_fp16emb``: FP32 transformer weights with FP16 ``word_embeddings``
      and an explicit ``Cast(to=FLOAT)`` right after ``Gather``.
    - ``int8_per_channel``: Per-channel dynamic ``QUInt8`` quantization on
      ``MatMul`` / ``Gemm`` ops plus FP16 ``word_embeddings``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

# Ensure repository root is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phentrieve.config import DEFAULT_BIOLORD_MODEL  # noqa: E402
from phentrieve.embeddings import load_embedding_model  # noqa: E402
from phentrieve.onnx_embeddings import (  # noqa: E402
    DEFAULT_ONNX_FILE,
    DEFAULT_TOKENIZER_FILE,
    META_FILENAME,
    OnnxEmbeddingModel,
)

logger = logging.getLogger(__name__)

Variant = Literal["fp32", "fp32_fp16emb", "int8_per_channel"]
EXTERNAL_DATA_FILE = "model.onnx.data"
LARGE_EMBEDDING_MIN_PARAMS = 10_000_000
PARITY_THRESHOLDS: dict[Variant, float] = {
    "fp32": 0.9999,
    "fp32_fp16emb": 0.9999,
    "int8_per_channel": 0.97,
}
VERIFY_PHRASES: tuple[str, ...] = (
    "Generalized tonic-clonic seizure",
    "Atrial septal defect with mild pulmonary hypertension",
    "Patient presents with progressive sensorineural hearing loss and retinal dystrophy",
    "Schwere geistige Behinderung und Mikrozephalie",
    "Hypotonie musculaire congenitale et retard de developpement",
    "Hipoplasia cerebelosa con ataxia progresiva",
    "Aangeboren hartafwijking met groeiachterstand",
    "No evidence of hepatosplenomegaly or skeletal dysplasia",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch_mod.cuda.is_available() else "cpu"


_SUPPORTED_POOLING_MODES = frozenset({"cls", "mean", "max", "mean_sqrt_len_tokens"})


def _resolve_pooling_flags(pooling_module: Any) -> tuple[bool, bool, bool, bool]:
    """Return ``(pool_cls, pool_mean, pool_max, pool_mean_sqrt)`` for ST v3-v6."""
    if pooling_module is None:
        return (False, True, False, False)

    raw_mode = getattr(pooling_module, "pooling_mode", None)
    if raw_mode is not None:
        if isinstance(raw_mode, str):
            modes: tuple[str, ...] = (raw_mode,)
        elif isinstance(raw_mode, (tuple, list)):
            modes = tuple(str(m) for m in raw_mode)
        else:
            raise ValueError(f"Unsupported Pooling.pooling_mode value: {raw_mode!r}")
        unsupported = [m for m in modes if m not in _SUPPORTED_POOLING_MODES]
        if unsupported:
            raise ValueError(
                f"Unsupported pooling mode(s) for ONNX export: {unsupported}"
            )
        return (
            "cls" in modes,
            "mean" in modes,
            "max" in modes,
            "mean_sqrt_len_tokens" in modes,
        )

    return (
        bool(getattr(pooling_module, "pooling_mode_cls_token", False)),
        bool(getattr(pooling_module, "pooling_mode_mean_tokens", False)),
        bool(getattr(pooling_module, "pooling_mode_max_tokens", False)),
        bool(getattr(pooling_module, "pooling_mode_mean_sqrt_len_tokens", False)),
    )


def _load_st_modules() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    """Return ``(Dense, Normalize, Pooling, Transformer)`` across ST v3-v6."""
    import importlib

    for module_name in (
        "sentence_transformers.sentence_transformer.modules",
        "sentence_transformers.models",
    ):
        try:
            st_mod = importlib.import_module(module_name)
        except ImportError:
            continue
        return (
            st_mod.Dense,
            st_mod.Normalize,
            st_mod.Pooling,
            st_mod.Transformer,
        )
    raise ImportError("Unable to import SentenceTransformer module classes.")


def _build_encoder_wrapper(st_model: Any, torch_mod: Any) -> Any:
    """Wrap SentenceTransformer modules into a traceable nn.Module with L2 norm."""
    dense_cls, normalize_cls, pooling_cls, transformer_cls = _load_st_modules()

    modules = list(st_model)
    if not modules or not isinstance(modules[0], transformer_cls):
        raise ValueError(
            "Expected SentenceTransformer starting with a Transformer module."
        )

    auto_model = modules[0].auto_model
    pooling_module: Any = None
    dense_modules: list[Any] = []
    for mod in modules[1:]:
        if isinstance(mod, pooling_cls):
            pooling_module = mod
        elif isinstance(mod, dense_cls):
            dense_modules.append(mod)
        elif isinstance(mod, normalize_cls):
            continue
        else:
            raise ValueError(
                f"Unsupported SentenceTransformer module for ONNX export: {type(mod).__name__}"
            )

    pool_cls, pool_mean, pool_max, pool_mean_sqrt = _resolve_pooling_flags(
        pooling_module
    )
    if not any((pool_cls, pool_mean, pool_max, pool_mean_sqrt)):
        raise ValueError("No supported pooling mode enabled on model.")

    class _SentenceEncoderWrapper(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.auto_model = auto_model
            self.dense_layers = torch_mod.nn.ModuleList(dense_modules)
            self.pool_cls = pool_cls
            self.pool_mean = pool_mean
            self.pool_max = pool_max
            self.pool_mean_sqrt = pool_mean_sqrt

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            outputs = self.auto_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            token_embeddings = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
            pooled_parts: list[Any] = []

            if self.pool_cls:
                pooled_parts.append(token_embeddings[:, 0])
            if self.pool_max:
                masked = token_embeddings.masked_fill(mask == 0, -1e9)
                pooled_parts.append(torch_mod.max(masked, dim=1)[0])
            if self.pool_mean or self.pool_mean_sqrt:
                summed = (token_embeddings * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp(min=1e-9)
                if self.pool_mean:
                    pooled_parts.append(summed / denom)
                if self.pool_mean_sqrt:
                    pooled_parts.append(summed / torch_mod.sqrt(denom))

            if not pooled_parts:
                raise ValueError("No supported pooling mode enabled on model.")
            embeddings = (
                pooled_parts[0]
                if len(pooled_parts) == 1
                else torch_mod.cat(pooled_parts, dim=1)
            )
            for dense in self.dense_layers:
                embeddings = dense.activation_function(dense.linear(embeddings))
            return torch_mod.nn.functional.normalize(embeddings, p=2, dim=1)

    wrapper = _SentenceEncoderWrapper()
    wrapper.eval()
    return wrapper


def convert_word_embeddings_to_fp16(
    model_proto: Any,
    *,
    min_params: int = LARGE_EMBEDDING_MIN_PARAMS,
) -> int:
    """Convert large FP32 word embedding tables to FP16 + Cast(to=FLOAT) after Gather.

    Returns the number of converted embedding initializers.
    """
    from onnx import TensorProto, helper, numpy_helper

    gather_inputs = {
        node.input[0]
        for node in model_proto.graph.node
        if node.op_type == "Gather" and len(node.input) >= 1
    }

    converted_names: set[str] = set()
    for idx, init in enumerate(model_proto.graph.initializer):
        if init.data_type != TensorProto.FLOAT or init.name not in gather_inputs:
            continue
        dims = list(init.dims)
        if len(dims) != 2 or int(dims[0]) * int(dims[1]) <= min_params:
            continue
        arr = numpy_helper.to_array(init).astype(np.float16)
        model_proto.graph.initializer[idx].CopyFrom(
            numpy_helper.from_array(arr, name=init.name)
        )
        converted_names.add(init.name)

    if not converted_names:
        logger.warning(
            "No FP32 2D embedding initializer with >%d params found; skipping FP16 conversion.",
            min_params,
        )
        return 0

    new_nodes: list[Any] = []
    for node_idx, node in enumerate(model_proto.graph.node):
        if (
            node.op_type == "Gather"
            and len(node.input) >= 1
            and node.input[0] in converted_names
        ):
            orig_out = node.output[0]
            fp16_out = f"{orig_out}_fp16"
            node.output[0] = fp16_out
            new_nodes.append(node)
            cast_node = helper.make_node(
                "Cast",
                inputs=[fp16_out],
                outputs=[orig_out],
                name=f"{node.name or f'gather_{node_idx}'}_cast_fp32",
                to=TensorProto.FLOAT,
            )
            new_nodes.append(cast_node)
        else:
            new_nodes.append(node)

    del model_proto.graph.node[:]
    model_proto.graph.node.extend(new_nodes)

    kept_vi = [
        vi for vi in model_proto.graph.value_info if vi.name not in converted_names
    ]
    del model_proto.graph.value_info[:]
    model_proto.graph.value_info.extend(kept_vi)
    return len(converted_names)


def _save_external_data(model_proto: Any, output_dir: Path) -> Path:
    import onnx

    final_onnx = output_dir / DEFAULT_ONNX_FILE
    final_data = output_dir / EXTERNAL_DATA_FILE
    # Remove any stale data blob first so onnx.save_model never appends to old weights.
    if final_data.exists():
        final_data.unlink()
    if final_onnx.exists():
        final_onnx.unlink()

    onnx.save_model(
        model_proto,
        str(final_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=EXTERNAL_DATA_FILE,
        size_threshold=1024,
    )
    for artifact_path in (final_onnx, final_data):
        if artifact_path.is_file():
            os.chmod(artifact_path, 0o644)
    return final_onnx


def _save_tokenizer_json(st_model: Any, output_dir: Path) -> Path:
    tokenizer_path = output_dir / DEFAULT_TOKENIZER_FILE
    hf_tokenizer = st_model.tokenizer
    backend_tok = getattr(hf_tokenizer, "backend_tokenizer", None)
    if backend_tok is not None and callable(getattr(backend_tok, "save", None)):
        backend_tok.save(str(tokenizer_path))
    else:
        hf_tokenizer.save_pretrained(str(output_dir))
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Failed to export Rust tokenizer.json into {output_dir}"
        )
    os.chmod(tokenizer_path, 0o644)
    return tokenizer_path


def compute_cosine_parity(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[float, float]:
    """Return ``(min_cos, mean_cos)`` between paired embedding matrices."""
    ref = np.asarray(reference, dtype=np.float32)
    cand = np.asarray(candidate, dtype=np.float32)
    ref_norms = np.linalg.norm(ref, axis=1, keepdims=True)
    cand_norms = np.linalg.norm(cand, axis=1, keepdims=True)
    ref_unit = np.divide(ref, ref_norms, out=np.zeros_like(ref), where=ref_norms > 0.0)
    cand_unit = np.divide(
        cand, cand_norms, out=np.zeros_like(cand), where=cand_norms > 0.0
    )
    cosines = np.sum(ref_unit * cand_unit, axis=1)
    return float(np.min(cosines)), float(np.mean(cosines))


def export_onnx_model(
    *,
    model_name: str,
    output_dir: Path,
    variant: Variant = "fp32_fp16emb",
    device: str = "auto",
    max_seq_length: int | None = None,
    verify: bool = True,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Export, optionally quantize, package, and verify a standalone ONNX encoder."""
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "The 'onnx' package is required for ONNX export. "
            "Install build-time export dependencies with: uv pip install onnx"
        ) from exc

    import torch

    resolved_device = _resolve_device(device, torch)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / META_FILENAME

    logger.info("Loading SentenceTransformer '%s' on %s", model_name, resolved_device)
    st_model = load_embedding_model(
        model_name=model_name,
        trust_remote_code=trust_remote_code,
        device=resolved_device,
        force_reload=True,
        backend="torch",
    )
    resolved_max_seq = int(
        max_seq_length
        if max_seq_length is not None
        else getattr(st_model, "max_seq_length", 64) or 64
    )
    st_model.max_seq_length = resolved_max_seq

    auto_config = getattr(st_model[0].auto_model, "config", None)
    pad_token_id = getattr(auto_config, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(st_model.tokenizer, "pad_token_id", 1)
    pad_token_id = int(pad_token_id if pad_token_id is not None else 1)

    dim_getter = getattr(st_model, "get_embedding_dimension", None)
    if not callable(dim_getter):
        dim_getter = getattr(st_model, "get_sentence_embedding_dimension", None)
    embedding_dim = int(dim_getter()) if callable(dim_getter) else 0

    reference_embeddings: np.ndarray | None = None
    if verify:
        reference_embeddings = np.asarray(
            st_model.encode(
                list(VERIFY_PHRASES),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    wrapper = _build_encoder_wrapper(st_model, torch)
    wrapper.to(resolved_device)

    sample_inputs = st_model.tokenizer(
        ["Generalized tonic-clonic seizure", "Atrial septal defect"],
        padding=True,
        truncation=True,
        max_length=resolved_max_seq,
        return_tensors="pt",
    )
    dummy_input_ids = sample_inputs["input_ids"].to(resolved_device)
    dummy_attention_mask = sample_inputs["attention_mask"].to(resolved_device)

    with tempfile.TemporaryDirectory(prefix="phentrieve_onnx_export_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        raw_onnx = tmp_dir / "raw_fp32.onnx"

        logger.info("Tracing ONNX graph (%s) to %s", variant, raw_onnx)
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_input_ids, dummy_attention_mask),
                str(raw_onnx),
                dynamo=False,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["input_ids", "attention_mask"],
                output_names=["embeddings"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "sequence"},
                    "attention_mask": {0: "batch", 1: "sequence"},
                    "embeddings": {0: "batch"},
                },
            )

        if variant == "fp32":
            model_proto = onnx.load(str(raw_onnx), load_external_data=True)
        elif variant == "fp32_fp16emb":
            model_proto = onnx.load(str(raw_onnx), load_external_data=True)
            converted = convert_word_embeddings_to_fp16(model_proto)
            logger.info("Converted %d embedding table(s) to FP16", converted)
        elif variant == "int8_per_channel":
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quant_onnx = tmp_dir / "quantized.onnx"
            logger.info("Quantizing MatMul/Gemm weights (QUInt8 per-channel)")
            quantize_dynamic(
                model_input=str(raw_onnx),
                model_output=str(quant_onnx),
                op_types_to_quantize=["MatMul", "Gemm"],
                per_channel=True,
                weight_type=QuantType.QUInt8,
                use_external_data_format=True,
            )
            model_proto = onnx.load(str(quant_onnx), load_external_data=True)
            converted = convert_word_embeddings_to_fp16(model_proto)
            logger.info("Converted %d embedding table(s) to FP16", converted)
        else:
            raise ValueError(f"Unsupported variant: {variant!r}")

        if meta_path.exists():
            meta_path.unlink()
        final_onnx = _save_external_data(model_proto, output_dir)

    tokenizer_path = _save_tokenizer_json(st_model, output_dir)
    external_data_path = output_dir / EXTERNAL_DATA_FILE

    checksums: dict[str, str] = {
        DEFAULT_ONNX_FILE: _sha256_file(final_onnx),
        DEFAULT_TOKENIZER_FILE: _sha256_file(tokenizer_path),
    }
    if external_data_path.is_file():
        checksums[EXTERNAL_DATA_FILE] = _sha256_file(external_data_path)

    meta: dict[str, Any] = {
        "model_name": model_name,
        "variant": variant,
        "max_seq_length": resolved_max_seq,
        "pad_token_id": pad_token_id,
        "embedding_dimension": embedding_dim,
        "normalized": True,
        "onnx_file": DEFAULT_ONNX_FILE,
        "tokenizer_file": DEFAULT_TOKENIZER_FILE,
        "external_data_file": EXTERNAL_DATA_FILE
        if external_data_path.is_file()
        else None,
        "sha256": checksums,
    }

    if verify and reference_embeddings is not None:
        try:
            onnx_model = OnnxEmbeddingModel(
                output_dir,
                max_seq_length=resolved_max_seq,
                pad_token_id=pad_token_id,
            )
            try:
                onnx_embeddings = onnx_model.encode(
                    list(VERIFY_PHRASES),
                    normalize_embeddings=True,
                )
            finally:
                onnx_model.close()

            min_cos, mean_cos = compute_cosine_parity(
                reference_embeddings, onnx_embeddings
            )
            threshold = PARITY_THRESHOLDS[variant]
            logger.info(
                "Parity check (%s): min_cos=%.6f mean_cos=%.6f threshold=%.4f",
                variant,
                min_cos,
                mean_cos,
                threshold,
            )
            if min_cos < threshold:
                raise RuntimeError(
                    f"ONNX export parity check failed for variant '{variant}': "
                    f"min_cos={min_cos:.6f} < required {threshold:.4f} "
                    f"(mean_cos={mean_cos:.6f})."
                )
            meta["verification"] = {
                "min_cosine": min_cos,
                "mean_cosine": mean_cos,
                "threshold": threshold,
                "num_phrases": len(VERIFY_PHRASES),
            }
        except Exception:
            for artifact in (
                final_onnx,
                external_data_path,
                tokenizer_path,
                meta_path,
            ):
                artifact.unlink(missing_ok=True)
            raise

    tmp_meta = output_dir / f".{META_FILENAME}.tmp"
    tmp_meta.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(tmp_meta, 0o644)
    os.replace(tmp_meta, meta_path)
    logger.info("Wrote standalone ONNX artifact metadata to %s", meta_path)

    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a SentenceTransformer model to standalone External Data ONNX format."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_BIOLORD_MODEL,
        help=f"Hugging Face model name or local path (default: {DEFAULT_BIOLORD_MODEL}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for model.onnx, model.onnx.data, tokenizer.json, and metadata.",
    )
    parser.add_argument(
        "--variant",
        choices=("fp32", "fp32_fp16emb", "int8_per_channel"),
        default="fp32_fp16emb",
        help="Export precision/quantization variant (default: fp32_fp16emb).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device used for PyTorch tracing and reference parity check (default: auto).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Override model max_seq_length for export and metadata.",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run post-export cosine parity self-check against PyTorch FP32 (default: enabled).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading the SentenceTransformer model.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    meta = export_onnx_model(
        model_name=args.model,
        output_dir=args.output_dir,
        variant=args.variant,
        device=args.device,
        max_seq_length=args.max_seq_length,
        verify=args.verify,
        trust_remote_code=args.trust_remote_code,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
