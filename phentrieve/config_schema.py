"""Schema for ``phentrieve.yaml``, shared by the loader and ``config validate``.

:func:`check_config` turns the raw YAML mapping into settings that are safe to
read at import time. It never raises: unknown keys become warnings, invalid
values become errors and are left out of the returned settings, so callers fall
back to built-in defaults and the CLI can report every problem at once.
"""

from __future__ import annotations

import datetime
import difflib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from phentrieve.modifier_models import CURIE_PATTERN


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Input should be a number, not true/false")
    return value


def _lowercase(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _device_name(value: Any) -> Any:
    """``device: 0`` means the first GPU, as it does for torch."""
    if isinstance(value, bool):
        return value
    return f"cuda:{value}" if str(value).strip().isdecimal() else value


def _version_text(value: Any) -> Any:
    """YAML reads an unquoted ``2025-03-03`` as a date."""
    return value.isoformat() if type(value) is datetime.date else value


_Fraction = Annotated[float, BeforeValidator(_reject_bool), Field(ge=0, le=1)]
_PositiveInt = Annotated[int, BeforeValidator(_reject_bool), Field(ge=1)]
_Text = Annotated[str, Field(min_length=1)]
_OntologyRoots = list[Annotated[str, Field(pattern=CURIE_PATTERN)]]

QueryOutputFormat = Literal["text", "json", "json_lines", "phenopacket_v2_json"]
ProcessOutputFormat = Literal[
    "json_lines", "rich_json_summary", "csv_hpo_list", "phenopacket_v2_json"
]


class _Section(BaseModel):
    """Every key is optional; unknown keys are kept and reported as warnings."""

    model_config = ConfigDict(extra="allow")


class _BenchmarkSection(_Section):
    similarity_threshold: _Fraction | None = None
    k_values: Annotated[list[_PositiveInt], Field(min_length=1)] | None = None
    models: Annotated[list[_Text], Field(min_length=1)] | None = None


class _HpoDataSection(_Section):
    version: Annotated[_Text | None, BeforeValidator(_version_text)] = None
    base_url: _Text | None = None
    download_timeout: _PositiveInt | None = None
    chunk_size: _PositiveInt | None = None


class _MultiVectorSection(_Section):
    enabled: bool | None = None
    aggregation_strategy: (
        Literal[
            "label_only",
            "label_synonyms_min",
            "label_synonyms_max",
            "label_synonyms_consensus",
            "all_weighted",
            "all_max",
            "all_min",
        ]
        | None
    ) = None
    result_multiplier: _PositiveInt | None = None
    component_weights: dict[str, float] | None = None


class _AdaptiveRechunkingSection(_Section):
    enabled: bool | None = None
    quality_threshold: float | None = None
    margin_threshold: float | None = None
    use_ontology_coherence: bool | None = None
    max_depth: int | None = None
    min_chunk_chars: int | None = None
    max_sentences_per_subchunk: int | None = None
    overlap_sentences: int | None = None
    score_improvement_gate: float | None = None


class _ExtractionSection(_Section):
    chunk_threshold: _Fraction | None = None
    min_confidence: _Fraction | None = None
    assertion_preference: Literal["dependency", "keyword", "any_negative"] | None = None
    adaptive_rechunking: _AdaptiveRechunkingSection | None = None


class _OutputSection(_Section):
    format_query: Annotated[QueryOutputFormat | None, BeforeValidator(_lowercase)] = (
        None
    )
    format_process: Annotated[
        ProcessOutputFormat | None, BeforeValidator(_lowercase)
    ] = None


class _OntologySection(_Section):
    finding_roots: _OntologyRoots | None = None
    modifier_roots: _OntologyRoots | None = None
    index_roots: _OntologyRoots | None = None


class PhentrieveConfig(_Section):
    """All settings Phentrieve reads from ``phentrieve.yaml``."""

    data_dir: _Text | None = None
    index_dir: _Text | None = None
    results_dir: _Text | None = None
    device: Annotated[_Text | None, BeforeValidator(_device_name)] = None
    default_model: _Text | None = None
    min_similarity_threshold: _Fraction | None = None
    default_top_k: _PositiveInt | None = None
    similarity_formula: Annotated[
        Literal["hybrid", "complex", "simple_resnik_like", "simple_resnik", "simple"]
        | None,
        BeforeValidator(_lowercase),
    ] = None
    default_language: _Text | None = None
    default_chunking_strategy: _Text | None = None
    benchmark: _BenchmarkSection | None = None
    hpo_data: _HpoDataSection | None = None
    multi_vector: _MultiVectorSection | None = None
    extraction: _ExtractionSection | None = None
    output: _OutputSection | None = None
    ontology: _OntologySection | None = None
    # Free-form mappings. Each profile is validated on its own by
    # phentrieve.profiles, so one bad profile does not disable the others.
    language_resources: dict[str, Any] | None = None
    profiles: dict[str, Any] | None = None


# Settings that older templates listed but that never had an effect.
_REMOVED_KEYS: tuple[tuple[str, ...], ...] = (
    ("use_fp16",),
    ("extraction_benchmark",),
    ("benchmark", "save_summaries"),
    ("benchmark", "save_detailed_results"),
    ("benchmark", "create_visualizations"),
    ("extraction", "chunk_confidence"),
    ("multi_vector", "custom_formula"),
)

# Values that older templates listed as options but that no command accepts.
_REMOVED_VALUES: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (("similarity_formula",), frozenset({"cosine", "dot_product"})),
    (("multi_vector", "aggregation_strategy"), frozenset({"custom"})),
)


@dataclass
class ConfigCheck:
    """Usable settings plus everything that was wrong with the file."""

    data: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _drop_empty(value: dict[Any, Any]) -> dict[Any, Any]:
    """Drop keys without a value; ``key:`` in YAML means "not set"."""
    return {
        key: _drop_empty(item) if isinstance(item, dict) else item
        for key, item in value.items()
        if item is not None
    }


def _parent_of(data: dict[Any, Any], path: tuple[Any, ...]) -> dict[Any, Any] | None:
    """Return the mapping that directly holds ``path``, or None if absent."""
    parent: Any = data
    for key in path[:-1]:
        parent = parent.get(key) if isinstance(parent, dict) else None
    return parent if isinstance(parent, dict) and path[-1] in parent else None


def _existing_key_path(data: dict[Any, Any], loc: tuple[Any, ...]) -> tuple[Any, ...]:
    """Longest prefix of a pydantic error location that names a mapping key."""
    path: tuple[Any, ...] = ()
    current: Any = data
    for part in loc:
        if not isinstance(current, dict) or part not in current:
            break
        path = (*path, part)
        current = current[part]
    return path


def _unknown_keys(
    section: BaseModel, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], list[str]]]:
    """Yield ``(path, known_siblings)`` for every key the schema does not name."""
    known = list(type(section).model_fields)
    for key in section.model_extra or {}:
        yield (*prefix, str(key)), known
    for name in known:
        child = getattr(section, name)
        if isinstance(child, _Section):
            yield from _unknown_keys(child, (*prefix, name))


def check_config(raw: Any) -> ConfigCheck:
    """Validate a parsed ``phentrieve.yaml`` document without raising."""
    check = ConfigCheck()
    if raw is None:
        return check
    if not isinstance(raw, dict):
        check.errors.append(
            f"The file must contain a mapping of settings, not a {type(raw).__name__}."
        )
        return check

    data = _drop_empty(raw)
    # Non-string keys (`5: x`) cannot name a setting.
    for key in [key for key in data if not isinstance(key, str)]:
        del data[key]
        check.warnings.append(f"Unknown setting {key!r} is ignored.")

    for path in _REMOVED_KEYS:
        parent = _parent_of(data, path)
        if parent is not None:
            del parent[path[-1]]
            check.warnings.append(
                f"'{'.'.join(path)}' has no effect and can be removed."
            )
    for path, values in _REMOVED_VALUES:
        parent = _parent_of(data, path)
        if parent is not None and str(parent[path[-1]]).strip().lower() in values:
            value = parent.pop(path[-1])
            check.warnings.append(
                f"'{'.'.join(path)}: {value}' is not supported; using the default."
            )

    while True:
        try:
            config = PhentrieveConfig.model_validate(data)
            break
        except ValidationError as error:
            # One value can have several errors, e.g. one per list item. Find all
            # paths first: once a key is dropped, its path would name its section.
            details = {
                _existing_key_path(data, detail["loc"]): detail
                for detail in reversed(error.errors())
            }
            for path, detail in reversed(details.items()):
                parent = _parent_of(data, path)
                if parent is None:
                    continue  # dropped together with its section
                value = parent.pop(path[-1])
                check.errors.append(
                    f"'{'.'.join(str(part) for part in path)}': "
                    f"{detail['msg']} (got {value!r})"
                )

    for path, known in _unknown_keys(config):
        close = difflib.get_close_matches(path[-1], known, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        check.warnings.append(f"Unknown setting '{'.'.join(path)}' is ignored.{hint}")

    check.data = config.model_dump(exclude_unset=True)
    return check
