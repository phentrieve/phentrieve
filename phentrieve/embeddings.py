"""
Embedding model handling for the Phentrieve package.

This module provides functionality for loading and managing embedding models
used for encoding text into vector representations. It implements a thread-safe
singleton registry to prevent loading the same model into VRAM multiple times.

Thread Safety:
    All functions in this module are thread-safe. Concurrent calls to
    load_embedding_model() with the same model name will return the same
    instance without loading the model multiple times.

Memory Management:
    Models are cached globally within the Python process. Use
    clear_model_registry() to free memory when models are no longer needed.

Examples:
    >>> from phentrieve.embeddings import load_embedding_model
    >>>
    >>> # Load model (cached for reuse)
    >>> model = load_embedding_model("all-MiniLM-L6-v2")
    >>>
    >>> # Second call returns cached instance (fast!)
    >>> same_model = load_embedding_model("all-MiniLM-L6-v2")
    >>> assert model is same_model  # Same object in memory
    >>>
    >>> # Force reload if needed
    >>> fresh_model = load_embedding_model("all-MiniLM-L6-v2", force_reload=True)
    >>>
    >>> # Clear cache to free memory
    >>> from phentrieve.embeddings import clear_model_registry
    >>> clear_model_registry()
"""

import logging
import os
import sys
import threading
import warnings
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from phentrieve.config import DEFAULT_BIOLORD_MODEL

if TYPE_CHECKING:
    import torch
    from sentence_transformers import SentenceTransformer

# Configure logger
logger = logging.getLogger(__name__)

# Models whose config.json declares a reduced dtype that must not be honoured.
# Index building and querying have to agree numerically, and every published index
# was built in float32.
_FORCE_FLOAT32_MODELS = frozenset({"Alibaba-NLP/gte-multilingual-base"})
_VALID_EMBEDDING_BACKENDS = frozenset({"torch", "onnx", "openvino"})

# Thread-safe model registry
# Key: registry_key (str), Value: SentenceTransformer or OnnxEmbeddingModel instance
_MODEL_REGISTRY: dict[str, Any] = {}
_MODEL_KEY_NAMES: dict[str, str] = {}
# Release models whose pinned revision could not be loaded; not tried again.
_UNAVAILABLE_PINS: set[str] = set()
_REGISTRY_LOCK = threading.RLock()
_NVML_CHECK_DONE = threading.Event()


def __getattr__(name: str) -> Any:
    """Lazy-load torch and SentenceTransformer so standalone ONNX skips them."""
    if name == "torch":
        import torch as _torch

        with _REGISTRY_LOCK:
            if not _NVML_CHECK_DONE.is_set():
                _NVML_CHECK_DONE.set()
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    _ = _torch.cuda.is_available() if hasattr(_torch, "cuda") else False
                    for warning in caught_warnings:
                        if "NVML" in str(warning.message):
                            logger.debug(
                                "PyTorch CUDA/NVML initialization: GPU monitoring "
                                "unavailable. Using CPU device."
                            )
            globals()["torch"] = _torch
        return _torch
    if name == "SentenceTransformer":
        from sentence_transformers import SentenceTransformer as _st

        globals()["SentenceTransformer"] = _st
        return _st
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_torch() -> Any:
    mod = globals().get("torch")
    return mod if mod is not None else __getattr__("torch")


def _get_sentence_transformer() -> Any:
    cls = globals().get("SentenceTransformer")
    return cls if cls is not None else __getattr__("SentenceTransformer")


def _tag_model_identity(model: Any, model_name: str, revision: str | None) -> None:
    """Record which model an encoder is, so indexes can check who queries them."""
    with suppress(AttributeError, TypeError):  # e.g. slotted encoder objects
        model._phentrieve_model_identity = (model_name, revision)


def get_model_identity(model: Any) -> tuple[str, str | None] | None:
    """Return ``(model_name, revision)`` of an encoder, or ``None`` if unknown.

    Known for models from ``load_embedding_model`` and for standalone ONNX
    exports whose metadata names the source model.
    """
    identity = getattr(model, "_phentrieve_model_identity", None)
    if isinstance(identity, tuple) and len(identity) == 2:
        return identity
    if getattr(model, "_is_standalone_onnx", False) is True:
        from phentrieve.onnx_embeddings import read_onnx_model_name

        onnx_name = read_onnx_model_name(model.model_dir)
        if onnx_name is not None:
            return onnx_name, None
    return None


def load_embedding_model(
    model_name: str | None = None,
    trust_remote_code: bool = False,
    device: str | None = None,
    force_reload: bool = False,
    revision: str | None = None,
    code_revision: str | None = None,
    backend: Literal["torch", "onnx", "openvino"] | None = None,
    onnx_model_dir: str | Path | None = None,
) -> Any:
    """
    Load a sentence transformer embedding model with caching and GPU support.

    This function implements a thread-safe singleton pattern to avoid loading
    the same model into memory multiple times. The first call loads the model,
    subsequent calls with the same model_name return the cached instance.

    Args:
        model_name: Name or path of the sentence transformer model to load.
            If None, uses DEFAULT_BIOLORD_MODEL.
        trust_remote_code: Whether to trust remote code. This must be provided by
            the caller's explicit trust policy, except that a release model loaded
            at its pinned revision also gets the trust flag of its release spec.
        device: Device to load the model on ('cuda', 'cpu', 'mps'). If None, auto-detects
            best available device (CUDA > MPS > CPU).
        force_reload: If True, forces a fresh load even if model is cached.
            Useful for testing or when model files have been updated.
        revision: Optional immutable Hugging Face revision to load. If None, models
            of the data release use their pinned revision, so every caller gets
            the encoder that the published indexes were built with. If that
            revision cannot be loaded (e.g. offline with another cached snapshot),
            the default snapshot is used with a warning, but never with remote
            code that only the release spec trusts.
        code_revision: Optional immutable revision for the model's custom code.

    Returns:
        Loaded SentenceTransformer model instance. Multiple calls with the same
        model_name return the same cached instance (unless force_reload=True).

    Raises:
        ValueError: If the model couldn't be loaded

    Examples:
        >>> # First call loads model (~2-5 seconds)
        >>> model1 = load_embedding_model("all-MiniLM-L6-v2")
        >>>
        >>> # Second call returns cached instance (~instant)
        >>> model2 = load_embedding_model("all-MiniLM-L6-v2")
        >>> assert model1 is model2  # Same object
        >>>
        >>> # Force reload if needed
        >>> fresh = load_embedding_model("all-MiniLM-L6-v2", force_reload=True)

    Thread Safety:
        This function is thread-safe. Concurrent calls will properly synchronize
        to ensure only one instance is loaded per model name.
    """
    # Use default model if None is provided
    if model_name is None:
        model_name = DEFAULT_BIOLORD_MODEL
        logging.info(f"No model specified, using default model: {model_name}")

    options: dict[str, Any] = {
        "device": device,
        "force_reload": force_reload,
        "backend": backend,
        "onnx_model_dir": onnx_model_dir,
    }
    if revision is None:
        from phentrieve.retrieval.model_policy import lookup_release_model_spec

        release_spec = lookup_release_model_spec(model_name)
        if release_spec is not None and (
            force_reload or model_name not in _UNAVAILABLE_PINS
        ):
            try:
                return _load_model(
                    model_name,
                    trust_remote_code or release_spec.trust_remote_code,
                    release_spec.revision,
                    code_revision or release_spec.code_revision,
                    **options,
                )
            except ValueError as error:
                # Hugging Face reports a missing file, revision or network this way.
                if not isinstance(error.__cause__, OSError):
                    raise
                if release_spec.trust_remote_code and not trust_remote_code:
                    raise ValueError(
                        f"Could not load '{model_name}' at its pinned revision "
                        f"{release_spec.revision}. Its remote code is only trusted "
                        "at that revision, so no other cached snapshot is used. "
                        "Load the model once while online to download it (code "
                        f"revision {release_spec.code_revision}). Cause: {error}"
                    ) from error
                logging.warning(
                    "Could not load '%s' at its pinned revision %s; using the "
                    "default snapshot instead. Scores may differ if the index was "
                    "built with the pinned one.",
                    model_name,
                    release_spec.revision,
                )
                model = _load_model(
                    model_name, trust_remote_code, None, code_revision, **options
                )
                _UNAVAILABLE_PINS.add(model_name)
                return model

    return _load_model(
        model_name, trust_remote_code, revision, code_revision, **options
    )


def _load_model(
    model_name: str,
    trust_remote_code: bool,
    revision: str | None,
    code_revision: str | None,
    *,
    device: str | None,
    force_reload: bool,
    backend: str | None,
    onnx_model_dir: str | Path | None,
) -> Any:
    """Load or reuse exactly the requested model revision."""
    raw_backend = (
        backend
        if backend is not None
        else os.environ.get("PHENTRIEVE_EMBEDDING_BACKEND", "torch")
    )
    resolved_backend = str(raw_backend).strip().lower() or "torch"
    if resolved_backend not in _VALID_EMBEDDING_BACKENDS:
        raise ValueError(
            f"Unsupported embedding backend '{resolved_backend}'. "
            f"Expected one of: {', '.join(sorted(_VALID_EMBEDDING_BACKENDS))}."
        )

    explicit_onnx_dir = onnx_model_dir is not None
    raw_onnx_dir = (
        onnx_model_dir
        if explicit_onnx_dir
        else os.environ.get("PHENTRIEVE_ONNX_MODEL_DIR")
    )
    resolved_onnx_dir = Path(raw_onnx_dir).expanduser() if raw_onnx_dir else None
    use_standalone_onnx = False
    if resolved_backend == "onnx" and resolved_onnx_dir is not None:
        from phentrieve.onnx_embeddings import (
            is_standalone_onnx_dir,
            read_onnx_model_name,
        )

        if is_standalone_onnx_dir(resolved_onnx_dir):
            onnx_meta_model_name = read_onnx_model_name(resolved_onnx_dir)
            if onnx_meta_model_name is not None and onnx_meta_model_name != model_name:
                if explicit_onnx_dir:
                    raise ValueError(
                        f"Standalone ONNX directory '{resolved_onnx_dir}' contains "
                        f"model '{onnx_meta_model_name}', which does not match "
                        f"requested model '{model_name}'."
                    )
                logger.info(
                    "Ignoring PHENTRIEVE_ONNX_MODEL_DIR '%s' (model '%s') for "
                    "requested model '%s'; falling back to standard ONNX backend.",
                    resolved_onnx_dir,
                    onnx_meta_model_name,
                    model_name,
                )
            else:
                use_standalone_onnx = True

    # Determine device - auto-detect if not specified (standalone ONNX skips torch)
    if device is None:
        if use_standalone_onnx:
            device = "cpu"
        else:
            torch_mod = _get_torch()
            if torch_mod.cuda.is_available():
                device = "cuda"
            elif (
                torch_mod.backends.mps.is_built()
                and torch_mod.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"

    normalized_device = str(device).strip().lower()
    if normalized_device == "cuda" and not use_standalone_onnx:
        torch_mod = _get_torch()
        try:
            canonical_device = (
                f"cuda:{torch_mod.cuda.current_device()}"
                if torch_mod.cuda.is_available()
                else "cuda:0"
            )
        except (RuntimeError, AssertionError):
            canonical_device = "cuda:0"
    else:
        canonical_device = normalized_device
    backend_key = resolved_backend if resolved_backend != "torch" else None
    onnx_dir_key = (
        f"onnx_dir={resolved_onnx_dir.resolve()}"
        if use_standalone_onnx and resolved_onnx_dir is not None
        else None
    )
    registry_key = "@".join(
        value
        for value in (
            model_name,
            revision,
            code_revision,
            canonical_device,
            backend_key,
            onnx_dir_key,
        )
        if value
    )

    with _REGISTRY_LOCK:
        if not force_reload:
            cached_model = _MODEL_REGISTRY.get(registry_key)
            if cached_model is not None:
                logging.debug(
                    f"Returning cached embedding model: {model_name} "
                    f"(current device: {getattr(cached_model, 'device', canonical_device)})"
                )
                return cached_model

        if use_standalone_onnx and resolved_onnx_dir is not None:
            logging.info(
                f"Loading standalone ONNX embedding model from {resolved_onnx_dir}"
            )
            try:
                from phentrieve.onnx_embeddings import OnnxEmbeddingModel

                onnx_model = OnnxEmbeddingModel(resolved_onnx_dir)
                # The export does not record its source revision.
                _tag_model_identity(onnx_model, model_name, None)
                _MODEL_REGISTRY[registry_key] = onnx_model
                _MODEL_KEY_NAMES[registry_key] = model_name
                logging.info(
                    f"Successfully loaded and cached standalone ONNX model {model_name}"
                )
                return onnx_model
            except Exception as e:
                error_msg = f"Error loading standalone ONNX model from '{resolved_onnx_dir}': {e}"
                logging.error(error_msg)
                raise ValueError(error_msg) from e

        # No cached version available - load fresh
        logging.info(
            f"Loading embedding model: {model_name} on {device} (backend={resolved_backend})"
        )

        try:
            sentence_transformer_cls = _get_sentence_transformer()
            model_kwargs: dict[str, Any] = {"device": device}
            if resolved_backend != "torch":
                model_kwargs["backend"] = resolved_backend
            if revision:
                model_kwargs["revision"] = revision
            inner_kwargs: dict[str, Any] = {}
            if code_revision:
                inner_kwargs["code_revision"] = code_revision
            if resolved_backend == "onnx" and canonical_device == "cpu":
                inner_kwargs["provider"] = "CPUExecutionProvider"
            if resolved_backend == "torch" and model_name in _FORCE_FLOAT32_MODELS:
                # Transformers 5 defaults dtype="auto", which honours the dtype declared
                # in config.json. GTE declares float16, so it would silently load at half
                # precision -- unlike the Transformers 4.x stack that built the published
                # indexes, which always loaded float32. Pin float32 so query vectors stay
                # numerically comparable with the vectors already in those indexes.
                inner_kwargs["dtype"] = _get_torch().float32
            if inner_kwargs:
                model_kwargs["model_kwargs"] = inner_kwargs
            if trust_remote_code:
                logging.info(
                    f"Loading model '{model_name}' with trust_remote_code=True on {device}"
                )
                model = sentence_transformer_cls(
                    model_name,
                    trust_remote_code=True,
                    **model_kwargs,
                )
            else:
                logging.info(f"Loading model '{model_name}' on {device}")
                model = sentence_transformer_cls(model_name, **model_kwargs)

            # Move model to specified device and repair PyTorch-only non-persistent buffers
            if resolved_backend == "torch":
                model.to(device)
                _repair_gte_multilingual_position_ids(model_name, model)

            _tag_model_identity(model, model_name, revision)

            # Store in registry for future reuse
            _MODEL_REGISTRY[registry_key] = model
            _MODEL_KEY_NAMES[registry_key] = model_name
            logging.info(
                f"Successfully loaded and cached model {model_name} on {device}"
            )

            return model

        except Exception as e:
            error_msg = f"Error loading SentenceTransformer model '{model_name}': {e}"
            logging.error(error_msg)
            logging.error("Make sure you have run: pip install -r requirements.txt")
            raise ValueError(error_msg) from e


def _repair_gte_multilingual_position_ids(
    model_name: str, model: "SentenceTransformer"
) -> None:
    """Re-initialize the non-persistent buffers in GTE's pinned custom code.

    GTE's remote implementation registers ``position_ids`` and its rotary
    ``inv_freq`` / ``cos_cached`` / ``sin_cached`` with ``persistent=False``, so none
    of them appear in the checkpoint. Transformers materializes the model without
    re-running the module ``__init__`` that computes them, which leaves every one of
    those buffers pointing at uninitialized memory.

    The symptom is silent and allocation-dependent: whatever the process happened to
    leave on those pages becomes the rotary tables. Loading GTE first tends to yield
    zeroed pages, which produces an all-zero cosine table (finite, but a no-op
    rotation and therefore wrong embeddings); loading it after any other model tends
    to yield reused pages, which produces NaN embeddings and fails indexing outright.

    Rebuilding the rotary module from the config re-runs the real ``__init__`` and
    restores all three rotary buffers, including the NTK scaling applied on top.
    """
    if model_name != "Alibaba-NLP/gte-multilingual-base":
        return
    transformer = cast(Any, model[0])
    auto_model = transformer.auto_model
    embeddings = auto_model.embeddings

    torch_mod = _get_torch()
    position_ids = cast("torch.Tensor", embeddings.position_ids)
    embeddings.position_ids = torch_mod.arange(
        position_ids.numel(),
        dtype=position_ids.dtype,
        device=position_ids.device,
    )

    if getattr(embeddings, "position_embedding_type", None) != "rope":
        return
    init_rope = getattr(embeddings, "_init_rope", None)
    if init_rope is None:  # pragma: no cover - defensive, pinned code defines it
        logging.warning(
            "GTE embeddings expose no _init_rope; rotary buffers unrepaired"
        )
        return

    device = next(auto_model.parameters()).device
    init_rope(auto_model.config)
    embeddings.rotary_emb.to(device)
    _verify_gte_rotary_buffers(embeddings.rotary_emb)


def _verify_gte_rotary_buffers(rotary: Any) -> None:
    """Fail loudly if the rebuilt rotary tables are still not usable.

    An all-zero or non-finite cosine table silently corrupts every embedding this
    model produces, so it must never reach an index build.
    """
    torch_mod = _get_torch()
    cos = cast("torch.Tensor", rotary.cos_cached).float()
    sin = cast("torch.Tensor", rotary.sin_cached).float()
    if not (torch_mod.isfinite(cos).all() and torch_mod.isfinite(sin).all()):
        raise ValueError(
            "GTE rotary cache contains non-finite values after re-initialization"
        )
    # cos over a full rotary table must reach ~1.0; an all-zero table means the
    # buffer was never computed.
    if cos.abs().max() < 0.5:
        raise ValueError(
            "GTE rotary cosine cache is degenerate after re-initialization "
            f"(max |cos| = {cos.abs().max().item():.4g}); embeddings would be invalid"
        )


def clear_model_registry() -> None:
    """
    Clear the model registry to free up VRAM/RAM.

    This function removes all cached models from memory and attempts to
    free GPU memory if CUDA is available. Useful for:
    - Testing: Ensuring fresh model loads
    - Long-running processes: Freeing memory when models are no longer needed
    - Model switching: Clearing old models before loading different ones

    Thread Safety:
        This function is thread-safe and will properly synchronize with
        concurrent load_embedding_model() calls.

    Examples:
        >>> from phentrieve.embeddings import load_embedding_model, clear_model_registry
        >>>
        >>> # Load and cache a model
        >>> model = load_embedding_model("all-MiniLM-L6-v2")
        >>>
        >>> # Clear cache to free memory
        >>> clear_model_registry()
        >>>
        >>> # Next load will be fresh (not from cache)
        >>> fresh_model = load_embedding_model("all-MiniLM-L6-v2")

    Note:
        After calling this function, subsequent calls to load_embedding_model()
        will need to reload models from disk, which takes longer.
    """
    with _REGISTRY_LOCK:
        removed_models = list(_MODEL_REGISTRY.values())
        num_models = len(removed_models)
        _MODEL_REGISTRY.clear()
        _MODEL_KEY_NAMES.clear()
        _UNAVAILABLE_PINS.clear()
        logging.info(f"Model registry cleared ({num_models} model(s) removed)")

    for model in removed_models:
        if getattr(model, "_is_standalone_onnx", False) is True and callable(
            getattr(model, "close", None)
        ):
            try:
                model.close()
            except Exception:
                logger.warning(
                    "Failed to close standalone ONNX model cleanly", exc_info=True
                )

    # Attempt to free CUDA memory only if torch is already loaded
    torch_mod = globals().get("torch") or sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        logging.debug("GPU memory cache emptied")


def get_cached_models() -> list[str]:
    """
    Get a list of currently cached model names.

    Returns:
        List of model names that are currently cached in memory.

    Examples:
        >>> from phentrieve.embeddings import load_embedding_model, get_cached_models
        >>>
        >>> load_embedding_model("model-a")
        >>> load_embedding_model("model-b")
        >>>
        >>> cached = get_cached_models()
        >>> print(cached)  # ['model-a', 'model-b']
    """
    with _REGISTRY_LOCK:
        return list(
            dict.fromkeys(
                _MODEL_KEY_NAMES.get(key, key.split("@", 1)[0])
                for key in _MODEL_REGISTRY
            )
        )
