import logging
from typing import Any

from fastapi import HTTPException, status
from fastapi.concurrency import run_in_threadpool

import api.config as api_config
from api.dependencies import (
    get_dense_retriever_dependency,
    get_sbert_model_dependency,
    resolve_serving_model_policy,
)
from api.schemas.text_processing_schemas import TextProcessingRequest
from phentrieve.config import (
    DEFAULT_ASSERTION_CONFIG,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
)
from phentrieve.retrieval.model_policy import resolve_retrieval_model_policy
from phentrieve.text_processing.config_resolver import needs_semantic_model
from phentrieve.text_processing.pipeline import TextProcessingPipeline
from phentrieve.utils import detect_language
from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)


def validate_model_name(field_name: str, model_name: str | None) -> str:
    """Validate a caller-supplied model name against the server allowlist."""
    try:
        return resolve_serving_model_policy(model_name).model_name
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {field_name}: {model_name}. {exc}",
        ) from exc


def get_trust_remote_code_for_model(model_name: str) -> bool:
    """Return the server-owned trust policy for an allowed text-processing model."""
    return resolve_retrieval_model_policy(model_name).trust_remote_code


def get_chunking_config_for_api(
    request: TextProcessingRequest,
) -> list[dict[str, Any]]:
    """
    Get chunking configuration based on request strategy and parameters.

    This is an API-specific wrapper around the shared config resolver.
    """
    from phentrieve.text_processing.config_resolver import resolve_chunking_config

    strategy_name = request.chunking_strategy.lower()

    logger.debug(
        "API: Building config for '%s': ws=%s, ss=%s, th=%s, msl=%s",
        _sanitize(strategy_name),
        _sanitize(request.window_size),
        _sanitize(request.step_size),
        _sanitize(request.split_threshold),
        _sanitize(request.min_segment_length),
    )

    return resolve_chunking_config(
        strategy_name=strategy_name,
        config_file=None,
        window_size=request.window_size,
        step_size=request.step_size,
        threshold=request.split_threshold,
        min_segment_length=request.min_segment_length,
    )


async def resolve_text_language(request: TextProcessingRequest) -> str:
    """Return the requested language, auto-detecting it when absent or 'auto'."""
    if request.language and request.language.lower() != "auto":
        return request.language
    try:
        detected = await run_in_threadpool(
            detect_language, request.text, default_lang=DEFAULT_LANGUAGE
        )
        logger.info("API: Auto-detected language: %s", _sanitize(detected))
        return str(detected)
    except Exception as lang_e:  # noqa: BLE001
        logger.warning(
            "API: Language detection failed: %s. Defaulting to %s.",
            _sanitize(lang_e),
            DEFAULT_LANGUAGE,
        )
        return str(DEFAULT_LANGUAGE)


async def prepare_standard_text_processing_context(
    request: TextProcessingRequest,
) -> dict[str, Any]:
    """Prepare standard-backend dependencies and config for text processing."""
    actual_language = await resolve_text_language(request)

    retrieval_model_name_to_load = validate_model_name(
        "retrieval_model_name", request.retrieval_model_name
    )
    sbert_for_chunking_name_to_load = validate_model_name(
        "semantic_model_name",
        request.semantic_model_name
        if request.semantic_model_name is not None
        else retrieval_model_name_to_load,
    )

    logger.info(
        "API: Effective retrieval model: %s",
        _sanitize(retrieval_model_name_to_load),
    )
    logger.info(
        "API: Effective semantic model for chunking: %s",
        _sanitize(sbert_for_chunking_name_to_load),
    )

    chunking_pipeline_cfg = get_chunking_config_for_api(request)

    use_separate_semantic_model = (
        sbert_for_chunking_name_to_load != retrieval_model_name_to_load
        and needs_semantic_model(chunking_pipeline_cfg)
    )
    # A retrieval model is only loaded if the operator built its index. Nothing
    # else bounds semantic models, and loaded models are never evicted.
    if use_separate_semantic_model and sbert_for_chunking_name_to_load not in (
        DEFAULT_MODEL,
        *api_config.PHENTRIEVE_SERVING_MODELS,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported semantic_model_name: {sbert_for_chunking_name_to_load}. "
                "Omit it to use the retrieval model, or add it to "
                "PHENTRIEVE_SERVING_MODELS on the server."
            ),
        )

    retriever = await get_dense_retriever_dependency(
        sbert_model_name_for_retriever=retrieval_model_name_to_load
    )

    retrieval_sbert_model = await get_sbert_model_dependency(
        model_name_requested=retrieval_model_name_to_load,
        trust_remote_code=get_trust_remote_code_for_model(retrieval_model_name_to_load),
    )

    if use_separate_semantic_model:
        logger.info(
            "API: Using separate semantic model for chunking: %s",
            _sanitize(sbert_for_chunking_name_to_load),
        )
        sbert_for_chunking = await get_sbert_model_dependency(
            model_name_requested=sbert_for_chunking_name_to_load,
            trust_remote_code=get_trust_remote_code_for_model(
                sbert_for_chunking_name_to_load
            ),
        )
    else:
        sbert_for_chunking = retrieval_sbert_model

    assertion_cfg = dict(DEFAULT_ASSERTION_CONFIG)
    assertion_cfg["disable"] = request.no_assertion_detection
    assertion_cfg["preference"] = request.assertion_preference
    assertion_cfg["language"] = actual_language

    # Log the request-derived values directly rather than reading them back out of
    # assertion_cfg: the dict carries user-controlled entries, so every subscript of
    # it is treated as tainted regardless of which key is read.
    logger.info(
        "API: Using assertion configuration: disable=%s preference=%s language=%s",
        bool(request.no_assertion_detection),
        _sanitize(request.assertion_preference),
        _sanitize(actual_language),
    )

    text_pipeline = await run_in_threadpool(
        TextProcessingPipeline,
        language=actual_language,
        chunking_pipeline_config=chunking_pipeline_cfg,
        assertion_config=assertion_cfg,
        sbert_model_for_semantic_chunking=sbert_for_chunking,
    )

    return {
        "actual_language": actual_language,
        "retrieval_model_name": retrieval_model_name_to_load,
        "chunking_pipeline_config": chunking_pipeline_cfg,
        "retriever": retriever,
        "text_pipeline": text_pipeline,
    }
