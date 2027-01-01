import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer

from api import config as api_config
from api.config import SBERT_LOAD_TIMEOUT
from phentrieve.config import DEFAULT_DEVICE, DEFAULT_MODEL, DEFAULT_MULTI_VECTOR

# Core loader functions
from phentrieve.embeddings import clear_model_registry, load_embedding_model
from phentrieve.retrieval.dense_retriever import DenseRetriever
from phentrieve.retrieval.model_policy import (
    RetrievalModelPolicy,
    resolve_retrieval_model_policy,
)
from phentrieve.utils import sanitize_log_value

logger = logging.getLogger(__name__)


# Alias for brevity in this module
_sanitize = sanitize_log_value

# Plain dicts: keys are bounded by the retrieval model allowlist (every model
# name is policy-resolved before it reaches these caches). A time-based expiry
# would not free memory anyway, because load_embedding_model also keeps every
# model in phentrieve.embeddings._MODEL_REGISTRY.
_cache_lock = threading.Lock()
LOADED_SBERT_MODELS: dict[str, SentenceTransformer] = {}
LOADED_RETRIEVERS: dict[str, DenseRetriever] = {}
_CONNECTED_COLLECTIONS: dict[str, tuple[Any, Path]] = {}

# Model loading status tracking
ModelLoadStatus = Literal["not_loaded", "loading", "loaded", "failed"]
MODEL_LOADING_STATUS: dict[str, ModelLoadStatus] = {}
MODEL_LOAD_LOCKS: dict[str, asyncio.Lock] = {}
RETRIEVER_LOAD_LOCKS: dict[str, asyncio.Lock] = {}
# Monotonic time of the last failed load per model. A failure blocks new load
# attempts only for MODEL_LOAD_RETRY_COOLDOWN_SECONDS, so one transient error
# (e.g. a download hiccup) does not disable the model until restart.
MODEL_LOAD_FAILED_AT: dict[str, float] = {}
MODEL_LOAD_RETRY_COOLDOWN_SECONDS = 30.0
# Track active loading tasks to enable awaiting
MODEL_LOADING_TASKS: dict[str, asyncio.Task] = {}


def is_serving_model(model_name: str) -> bool:
    """Whether the operator lets this server load ``model_name`` at all."""
    serving = api_config.PHENTRIEVE_SERVING_MODELS
    return not serving or model_name == DEFAULT_MODEL or model_name in serving


def resolve_serving_model_policy(model_name: str | None) -> RetrievalModelPolicy:
    """Resolve a requested model, limited to ``PHENTRIEVE_SERVING_MODELS`` if set.

    Raises:
        ValueError: If the model is not allowlisted or not served here.
    """
    policy = resolve_retrieval_model_policy(model_name)
    if not is_serving_model(policy.model_name):
        raise ValueError(
            f"Model {policy.model_name} is not served by this server "
            "(PHENTRIEVE_SERVING_MODELS)."
        )
    return policy


def _get_lock_for_model(model_name: str) -> asyncio.Lock:
    """Get or create a lock for a given model name."""
    existing = MODEL_LOAD_LOCKS.get(model_name)
    if existing is not None:
        return existing
    with _cache_lock:
        existing = MODEL_LOAD_LOCKS.get(model_name)
        if existing is not None:
            return existing
        new_lock = asyncio.Lock()
        MODEL_LOAD_LOCKS[model_name] = new_lock
        return new_lock


def _get_lock_for_retriever(cache_key: str) -> asyncio.Lock:
    """Get or create a lock for a given retriever cache key."""
    existing = RETRIEVER_LOAD_LOCKS.get(cache_key)
    if existing is not None:
        return existing
    with _cache_lock:
        existing = RETRIEVER_LOAD_LOCKS.get(cache_key)
        if existing is not None:
            return existing
        new_lock = asyncio.Lock()
        RETRIEVER_LOAD_LOCKS[cache_key] = new_lock
        return new_lock


async def _load_model_in_background(
    model_name: str,
    trust_remote_code: bool,
    device: str | None,
    revision: str | None = None,
    code_revision: str | None = None,
):
    """Load the specified SBERT model in background using run_in_threadpool.

    Updates global cache and loading status. Handles exceptions.
    """
    logger.info(
        "Background task started: Loading SBERT model '%s' on device '%s'.",
        _sanitize(model_name),
        _sanitize(device),
    )
    actual_device = device or DEFAULT_DEVICE
    try:
        model_instance = await run_in_threadpool(
            load_embedding_model,
            model_name=model_name,
            trust_remote_code=trust_remote_code,
            device=actual_device,
            revision=revision,
            code_revision=code_revision,
        )
        with _cache_lock:
            LOADED_SBERT_MODELS[model_name] = model_instance
            MODEL_LOADING_STATUS[model_name] = "loaded"
            MODEL_LOAD_FAILED_AT.pop(model_name, None)
        logger.info(
            "Background task success: Model '%s' loaded and cached.",
            _sanitize(model_name),
        )
    except asyncio.CancelledError:
        with _cache_lock:
            if MODEL_LOADING_STATUS.get(model_name) == "loading":
                MODEL_LOADING_STATUS[model_name] = "not_loaded"
        raise
    except Exception as e:
        with _cache_lock:
            MODEL_LOADING_STATUS[model_name] = "failed"
            MODEL_LOAD_FAILED_AT[model_name] = time.monotonic()
        logger.error(
            "Background task error: Failed to load model '%s': %s",
            _sanitize(model_name),
            _sanitize(e),
            exc_info=True,
        )
        # Clear from cache if partially added
        with _cache_lock:
            LOADED_SBERT_MODELS.pop(model_name, None)
    finally:
        # Clean up the task from tracking dict
        MODEL_LOADING_TASKS.pop(model_name, None)


async def get_sbert_model_dependency(
    model_name_requested: str | None = None,
    trust_remote_code: bool = False,  # From API config
    device_override: str | None = None,  # From config/request
) -> SentenceTransformer:
    model_name = model_name_requested or DEFAULT_MODEL
    device = device_override or DEFAULT_DEVICE

    cached_model = LOADED_SBERT_MODELS.get(model_name)
    if cached_model is not None:
        logger.debug("API: Returning cached SBERT model: %s", _sanitize(model_name))
        return cached_model

    task_to_wait: asyncio.Task | None = None
    lock = _get_lock_for_model(model_name)
    async with lock:
        # Re-check after acquiring lock
        cached_model = LOADED_SBERT_MODELS.get(model_name)
        if cached_model is not None:
            logger.debug(
                "API: Returning cached SBERT model (post-lock): %s",
                _sanitize(model_name),
            )
            return cached_model

        current_status = MODEL_LOADING_STATUS.get(model_name, "not_loaded")

        if current_status == "loading":
            loading_task = MODEL_LOADING_TASKS.get(model_name)
            if loading_task is None:
                # Task not found but status is loading - advise retry
                logger.warning(
                    "API: Model '%s' status is 'loading' but no task found. Advise retry.",
                    _sanitize(model_name),
                )
                raise HTTPException(
                    status_code=503,
                    detail=f"Model '{model_name}' is currently being prepared. Please try again in 30 seconds.",
                    headers={"Retry-After": "30"},
                )
            logger.info(
                "API: Model '%s' is loading. Waiting up to %ss...",
                _sanitize(model_name),
                SBERT_LOAD_TIMEOUT,
            )
            task_to_wait = loading_task
        else:
            if current_status == "failed":
                failed_at = MODEL_LOAD_FAILED_AT.get(model_name)
                retry_in = (
                    MODEL_LOAD_RETRY_COOLDOWN_SECONDS - (time.monotonic() - failed_at)
                    if failed_at is not None
                    else 0.0
                )
                if retry_in > 0:
                    logger.error(
                        "API: Model '%s' failed to load recently; retry allowed in %.0fs.",
                        _sanitize(model_name),
                        retry_in,
                    )
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            f"Model '{model_name}' failed to load and is unavailable. "
                            "Please try again later."
                        ),
                        headers={"Retry-After": str(max(1, int(retry_in) + 1))},
                    )
                logger.info(
                    "API: Retrying load of previously failed model '%s'.",
                    _sanitize(model_name),
                )

            # If 'not_loaded' (or cooldown elapsed), initiate loading
            logger.info(
                "API: Initiating background load for SBERT model: %s",
                _sanitize(model_name),
            )
            with _cache_lock:
                MODEL_LOADING_STATUS[model_name] = "loading"

            # Resolve pinned HF revisions from release policy when model is allowlisted.
            try:
                resolved_policy = resolve_retrieval_model_policy(model_name)
                model_revision = resolved_policy.revision
                model_code_revision = resolved_policy.code_revision
            except ValueError:
                model_revision = None
                model_code_revision = None

            task_to_wait = asyncio.create_task(
                _load_model_in_background(
                    model_name,
                    trust_remote_code,
                    device,
                    revision=model_revision,
                    code_revision=model_code_revision,
                )
            )
            MODEL_LOADING_TASKS[model_name] = task_to_wait

    # Await outside the lock so concurrent callers do not serialize behind the first waiter.
    try:
        await asyncio.wait_for(
            asyncio.shield(task_to_wait),
            timeout=SBERT_LOAD_TIMEOUT,
        )
    except asyncio.exceptions.TimeoutError:
        logger.warning(
            "API: Model '%s' loading timeout (%ss). Loading continues in background.",
            _sanitize(model_name),
            SBERT_LOAD_TIMEOUT,
        )
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is taking longer than expected to load. Please try again in 30 seconds.",
            headers={"Retry-After": "30"},
        )

    cached_model = LOADED_SBERT_MODELS.get(model_name)
    if cached_model is not None:
        logger.info(
            "API: Model '%s' finished loading, returning it.",
            _sanitize(model_name),
        )
        return cached_model

    logger.error(
        "API: Model '%s' loading task completed but model not found in cache.",
        _sanitize(model_name),
    )
    raise HTTPException(
        status_code=503,
        detail=(
            f"Model '{model_name}' failed to load and is unavailable. "
            "Please try again later."
        ),
        headers={"Retry-After": str(int(MODEL_LOAD_RETRY_COOLDOWN_SECONDS))},
    )


async def get_dense_retriever_dependency(
    sbert_model_name_for_retriever: str,  # SBERT model name for retriever
    multi_vector: bool = DEFAULT_MULTI_VECTOR,  # Use multi-vector index by default
) -> DenseRetriever:
    try:
        model_policy = resolve_serving_model_policy(sbert_model_name_for_retriever)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sbert_model_name_for_retriever = model_policy.model_name

    retriever_cache_key = retriever_cache_key_for(
        sbert_model_name_for_retriever, multi_vector
    )

    cached_retriever = LOADED_RETRIEVERS.get(retriever_cache_key)
    if cached_retriever is not None:
        logger.debug(
            "API: Using cached DenseRetriever for %s",
            _sanitize(sbert_model_name_for_retriever),
        )
        return cached_retriever

    retriever_lock = _get_lock_for_retriever(retriever_cache_key)
    async with retriever_lock:
        cached_retriever = LOADED_RETRIEVERS.get(retriever_cache_key)
        if cached_retriever is not None:
            logger.debug(
                "API: Using cached DenseRetriever (post-lock) for %s",
                _sanitize(sbert_model_name_for_retriever),
            )
            return cached_retriever

        connected = _CONNECTED_COLLECTIONS.get(retriever_cache_key)
        if connected is None:
            logger.info(
                "API: Initializing DenseRetriever for model: %s (multi_vector=%s)",
                _sanitize(sbert_model_name_for_retriever),
                _sanitize(multi_vector),
            )
            # Verify the Chroma collection exists before paying the cost of loading SBERT weights.
            connected = await run_in_threadpool(
                DenseRetriever.connect_collection,
                model_name=sbert_model_name_for_retriever,
                multi_vector=multi_vector,
            )
            if connected is None:
                logger.error(
                    "API: Failed to init DenseRetriever for %s. "
                    "Ensure index is built and env vars are set correctly.",
                    _sanitize(sbert_model_name_for_retriever),
                )
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Retriever for model '{sbert_model_name_for_retriever}' "
                        "is unavailable. Check environment variables and indexes."
                    ),
                )
            _CONNECTED_COLLECTIONS[retriever_cache_key] = connected
        collection, final_index_dir = connected

    # Await SBERT load outside retriever_lock so concurrent cold callers share
    # one wait window instead of serializing N * SBERT_LOAD_TIMEOUT behind it.
    sbert_instance = await get_sbert_model_dependency(
        model_name_requested=sbert_model_name_for_retriever,
        trust_remote_code=model_policy.trust_remote_code,
    )

    retriever = DenseRetriever(sbert_instance, collection)
    retriever.model_name = sbert_model_name_for_retriever
    retriever.index_base_path = final_index_dir

    index_path = getattr(retriever, "index_base_path", "Path not set")
    logger.info(
        "API: DenseRetriever initialized for %s. Index: %s",
        _sanitize(sbert_model_name_for_retriever),
        _sanitize(index_path),
    )
    with _cache_lock:
        _CONNECTED_COLLECTIONS.pop(retriever_cache_key, None)
        return LOADED_RETRIEVERS.setdefault(retriever_cache_key, retriever)


def retriever_cache_key_for(model_name: str, multi_vector: bool) -> str:
    """Cache key of a retriever; multi_vector is part of it to keep both index types."""
    return f"retriever_for_{model_name}_multi={multi_vector}"


def default_retriever_loaded() -> bool:
    """Whether the retriever of the default model and index type is loaded."""
    model_name = resolve_retrieval_model_policy(DEFAULT_MODEL).model_name
    return (
        retriever_cache_key_for(model_name, DEFAULT_MULTI_VECTOR) in LOADED_RETRIEVERS
    )


async def cleanup_model_caches() -> None:
    """Clear cached models and cancel any in-flight background loading tasks."""
    pending_tasks = []
    for task in MODEL_LOADING_TASKS.values():
        if not task.done():
            task.cancel()
            pending_tasks.append(task)
    if pending_tasks:
        await asyncio.gather(*pending_tasks, return_exceptions=True)

    MODEL_LOADING_TASKS.clear()
    MODEL_LOADING_STATUS.clear()
    MODEL_LOAD_FAILED_AT.clear()
    MODEL_LOAD_LOCKS.clear()
    RETRIEVER_LOAD_LOCKS.clear()
    LOADED_SBERT_MODELS.clear()
    LOADED_RETRIEVERS.clear()
    _CONNECTED_COLLECTIONS.clear()
    # load_embedding_model keeps its own registry; without this the models
    # stay referenced and are never freed.
    clear_model_registry()
