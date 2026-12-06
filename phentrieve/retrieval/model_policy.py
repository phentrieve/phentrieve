"""Shared retrieval model allowlist and trust policy."""

from dataclasses import dataclass

from phentrieve.config import BENCHMARK_MODELS, DEFAULT_MODEL
from phentrieve.data_processing.release_contract import (
    DATA_RELEASE_MODELS,
    ModelReleaseSpec,
)


@dataclass(frozen=True)
class RetrievalModelPolicy:
    """Resolved retrieval model settings owned by the server."""

    model_name: str
    trust_remote_code: bool
    revision: str | None = None
    code_revision: str | None = None


def allowed_retrieval_model_names() -> tuple[str, ...]:
    """Return retrieval models accepted by public API request fields."""
    return tuple(dict.fromkeys([DEFAULT_MODEL, *BENCHMARK_MODELS]))


def lookup_release_model_spec(model_name: str) -> ModelReleaseSpec | None:
    """Look up a pinned release model spec by name without rejecting unlisted models."""
    return next(
        (model for model in DATA_RELEASE_MODELS if model.name == model_name),
        None,
    )


def resolve_retrieval_model_policy(model_name: str | None) -> RetrievalModelPolicy:
    """Resolve a request model name to a server-owned retrieval model policy."""
    resolved_model_name = model_name or DEFAULT_MODEL
    allowed_models = allowed_retrieval_model_names()
    if resolved_model_name not in allowed_models:
        allowed = ", ".join(allowed_models)
        raise ValueError(
            f"Unsupported retrieval model: {resolved_model_name}. "
            f"Allowed values: {allowed}."
        )

    release_spec = lookup_release_model_spec(resolved_model_name)
    return RetrievalModelPolicy(
        model_name=resolved_model_name,
        trust_remote_code=(
            release_spec.trust_remote_code if release_spec is not None else False
        ),
        revision=release_spec.revision if release_spec is not None else None,
        code_revision=(
            release_spec.code_revision if release_spec is not None else None
        ),
    )
