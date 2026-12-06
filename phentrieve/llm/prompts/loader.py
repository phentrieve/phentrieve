from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from phentrieve.llm.config import (
    DEFAULT_LLM_LANGUAGE,
    DEFAULT_TOOL_QUERY_RESULTS,
    PROMPT_VARIANT_MAPPING,
)
from phentrieve.llm.prompts.safety import (
    DOCUMENT_BOUNDARY_END,
    DOCUMENT_BOUNDARY_START,
    UNTRUSTED_DOCUMENT_INSTRUCTION,
    UNTRUSTED_PAYLOAD_INSTRUCTION,
    sanitize_untrusted_prompt_text,
)
from phentrieve.llm.types import AnnotationMode, PostProcessingStep

logger = logging.getLogger(__name__)

PACKAGE_TEMPLATES_DIR = Path(__file__).parent / "templates"
USER_TEMPLATES_DIR = Path.home() / ".phentrieve" / "prompts"

TOOL_TERM_VARIANT = "term_search"
TOOL_TEXT_VARIANT = "text_process"
MAPPING_BATCH_VARIANT = "mapping_batch"
MODIFIERS_EXTRACTION_VARIANT = "modifiers"
MODIFIER_MAPPING_VARIANT = "modifier_mapping"
MODIFIER_MAPPING_BATCH_VARIANT = "modifier_mapping_batch"
PLACEHOLDER_PATTERN = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})?$")
PATH_SEGMENT_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
DOCUMENT_BOUNDARY_MODES = {"direct_text", "tool_guided", "postprocess"}
SAFETY_INSTRUCTION_MODES = DOCUMENT_BOUNDARY_MODES | {"two_phase"}


def validate_prompt_language(language: str) -> str:
    """Validate and normalize a prompt language code against traversal/injection."""
    if not isinstance(language, str):
        raise ValueError(f"Invalid prompt language: {language!r}")
    normalized = language.strip().lower()
    if not LANGUAGE_CODE_PATTERN.fullmatch(normalized):
        raise ValueError(f"Invalid prompt language: {language!r}")
    return normalized


def _validate_path_segment(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not PATH_SEGMENT_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid prompt {field_name}: {value!r}")
    return value


@dataclass(slots=True)
class PromptTemplate:
    system_prompt: str
    user_prompt_template: str
    grounded_user_prompt_template: str = ""
    version: str = "v1"
    mode: str = ""
    language: str = DEFAULT_LLM_LANGUAGE
    source_path: str = ""

    def _safety_instruction(self) -> str:
        if self.mode not in SAFETY_INSTRUCTION_MODES:
            return ""
        if self.mode == "two_phase" and (
            "mapping" in Path(self.source_path).stem if self.source_path else False
        ):
            return UNTRUSTED_PAYLOAD_INSTRUCTION
        return UNTRUSTED_DOCUMENT_INSTRUCTION

    def _with_safety_instruction(self, prompt: str) -> str:
        if "security and trust boundary" in prompt.lower():
            return prompt
        instruction = self._safety_instruction()
        if not instruction or instruction.lower() in prompt.lower():
            return prompt
        return f"{prompt.rstrip()}\n\n{instruction}"

    def _wrap_untrusted_document_text(self, text: str) -> str:
        sanitized = sanitize_untrusted_prompt_text(text)
        if self.mode not in DOCUMENT_BOUNDARY_MODES:
            return sanitized
        return f"{DOCUMENT_BOUNDARY_START}\n{sanitized}\n{DOCUMENT_BOUNDARY_END}"

    def _render_prompt_text(self, template: str, **kwargs: Any) -> str:
        prompt_kwargs = {"tool_query_results": DEFAULT_TOOL_QUERY_RESULTS, **kwargs}
        return PLACEHOLDER_PATTERN.sub(
            lambda match: str(prompt_kwargs.get(match.group(1), match.group(0))),
            template,
        )

    def render_system_prompt(self, **kwargs: Any) -> str:
        if "language" in kwargs and kwargs["language"] is not None:
            kwargs = {
                **kwargs,
                "language": validate_prompt_language(str(kwargs["language"])),
            }
        rendered = self._render_prompt_text(self.system_prompt, **kwargs)
        return self._with_safety_instruction(rendered)

    def render_user_prompt(self, text: str, **kwargs: Any) -> str:
        if "chunk_index" in kwargs and isinstance(kwargs["chunk_index"], str):
            kwargs = {
                **kwargs,
                "chunk_index": sanitize_untrusted_prompt_text(kwargs["chunk_index"]),
            }
        if "language" in kwargs and kwargs["language"] is not None:
            kwargs = {
                **kwargs,
                "language": validate_prompt_language(str(kwargs["language"])),
            }
        return self._render_prompt_text(
            self.user_prompt_template,
            text=self._wrap_untrusted_document_text(text),
            **kwargs,
        )

    def render_grounded_user_prompt(self, *, chunk_index: str, **kwargs: Any) -> str:
        """Render a user prompt whose only document payload is the chunk index.

        Templates without a dedicated grounded template keep the legacy shape:
        the regular user template with an empty document text.
        """
        sanitized_chunk_index = sanitize_untrusted_prompt_text(chunk_index)
        if "language" in kwargs and kwargs["language"] is not None:
            kwargs = {
                **kwargs,
                "language": validate_prompt_language(str(kwargs["language"])),
            }
        if not self.grounded_user_prompt_template:
            return self.render_user_prompt(
                "", chunk_index=sanitized_chunk_index, **kwargs
            )
        return self._render_prompt_text(
            self.grounded_user_prompt_template,
            chunk_index=sanitized_chunk_index,
            **kwargs,
        )


def _mode_to_dir(mode: AnnotationMode | PostProcessingStep | str) -> str:
    if isinstance(mode, AnnotationMode):
        if mode == AnnotationMode.DIRECT:
            return "direct_text"
        if mode in {AnnotationMode.TOOL_TERM, AnnotationMode.TOOL_TEXT}:
            return "tool_guided"
        if mode == AnnotationMode.TWO_PHASE:
            return "two_phase"
    if isinstance(mode, PostProcessingStep):
        return "postprocess"
    return str(mode)


def _build_search_paths(
    *,
    mode_dir: str,
    language: str,
    variant: str | None,
    prompt_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    safe_mode_dir = _validate_path_segment(mode_dir, field_name="mode")
    safe_language = validate_prompt_language(language)
    safe_variant = (
        _validate_path_segment(variant, field_name="variant")
        if variant is not None
        else None
    )
    filename = (
        f"{safe_language}_{safe_variant}.yaml"
        if safe_variant
        else f"{safe_language}.yaml"
    )
    user_templates_dir = prompt_dir if prompt_dir is not None else USER_TEMPLATES_DIR
    candidate_entries: list[tuple[Path, Path, str]] = [
        (
            user_templates_dir,
            user_templates_dir / safe_mode_dir / filename,
            safe_language,
        ),
        (
            PACKAGE_TEMPLATES_DIR,
            PACKAGE_TEMPLATES_DIR / safe_mode_dir / filename,
            safe_language,
        ),
    ]

    if safe_language != DEFAULT_LLM_LANGUAGE:
        fallback_filename = (
            f"{DEFAULT_LLM_LANGUAGE}_{safe_variant}.yaml"
            if safe_variant
            else f"{DEFAULT_LLM_LANGUAGE}.yaml"
        )
        candidate_entries.extend(
            [
                (
                    user_templates_dir,
                    user_templates_dir / safe_mode_dir / fallback_filename,
                    DEFAULT_LLM_LANGUAGE,
                ),
                (
                    PACKAGE_TEMPLATES_DIR,
                    PACKAGE_TEMPLATES_DIR / safe_mode_dir / fallback_filename,
                    DEFAULT_LLM_LANGUAGE,
                ),
            ]
        )

    paths: list[tuple[Path, str]] = []
    for base_dir, candidate_path, resolved_lang in candidate_entries:
        resolved_base = base_dir.resolve()
        resolved_candidate = candidate_path.resolve()
        if not resolved_candidate.is_relative_to(resolved_base):
            raise ValueError(
                f"Prompt template path escapes base directory: {candidate_path}"
            )
        paths.append((candidate_path, resolved_lang))
    return paths


@lru_cache(maxsize=64)
def load_prompt_template(
    mode: AnnotationMode | PostProcessingStep | str,
    language: str = DEFAULT_LLM_LANGUAGE,
    variant: str | None = None,
    prompt_dir: Path | None = None,
) -> PromptTemplate:
    return resolve_prompt_template(mode, language, variant, prompt_dir)


def resolve_prompt_template(
    mode: AnnotationMode | PostProcessingStep | str,
    language: str = DEFAULT_LLM_LANGUAGE,
    variant: str | None = None,
    prompt_dir: Path | None = None,
) -> PromptTemplate:
    if variant is None and isinstance(mode, PostProcessingStep):
        variant = mode.value

    mode_dir = _mode_to_dir(mode)
    search_paths = _build_search_paths(
        mode_dir=mode_dir,
        language=language,
        variant=variant,
        prompt_dir=prompt_dir,
    )

    for path, resolved_language in search_paths:
        if path.exists():
            logger.debug("Loading prompt template from %s", path)
            return _load_yaml_template(
                path=path,
                mode=mode_dir,
                requested_language=language,
                resolved_language=resolved_language,
            )

    searched = ", ".join(str(path) for path, _language in search_paths)
    raise FileNotFoundError(
        f"No prompt template found for mode={mode_dir!r}, language={language!r}. "
        f"Searched: {searched}"
    )


def _load_yaml_template(
    *,
    path: Path,
    mode: str,
    requested_language: str,
    resolved_language: str,
) -> PromptTemplate:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    return PromptTemplate(
        system_prompt=str(data.get("system_prompt", "")),
        user_prompt_template=str(data.get("user_prompt_template", "{text}")),
        grounded_user_prompt_template=str(
            data.get("grounded_user_prompt_template", "") or ""
        ),
        version=str(data.get("version", "v1")),
        mode=mode,
        language=resolved_language,
        source_path=str(path.resolve()),
    )


def get_prompt(
    mode: AnnotationMode | str,
    language: str = DEFAULT_LLM_LANGUAGE,
) -> PromptTemplate:
    if isinstance(mode, str):
        mode = AnnotationMode(mode)

    if mode == AnnotationMode.TOOL_TERM:
        return load_prompt_template(mode, language, variant=TOOL_TERM_VARIANT)
    if mode == AnnotationMode.TOOL_TEXT:
        return load_prompt_template(mode, language, variant=TOOL_TEXT_VARIANT)
    return load_prompt_template(mode, language)


def get_mapping_prompt(language: str = DEFAULT_LLM_LANGUAGE) -> PromptTemplate:
    safe_language = validate_prompt_language(language)
    template = load_prompt_template(
        AnnotationMode.TWO_PHASE,
        DEFAULT_LLM_LANGUAGE,
        variant=PROMPT_VARIANT_MAPPING,
    )
    return replace(template, language=safe_language)


def get_batch_mapping_prompt(language: str = DEFAULT_LLM_LANGUAGE) -> PromptTemplate:
    safe_language = validate_prompt_language(language)
    template = load_prompt_template(
        AnnotationMode.TWO_PHASE,
        DEFAULT_LLM_LANGUAGE,
        variant=MAPPING_BATCH_VARIANT,
    )
    return replace(template, language=safe_language)


def get_modifier_extraction_prompt(
    language: str = DEFAULT_LLM_LANGUAGE,
) -> PromptTemplate:
    return load_prompt_template(
        AnnotationMode.TWO_PHASE,
        validate_prompt_language(language),
        variant=MODIFIERS_EXTRACTION_VARIANT,
    )


def get_modifier_mapping_prompt(
    language: str = DEFAULT_LLM_LANGUAGE,
) -> PromptTemplate:
    safe_language = validate_prompt_language(language)
    template = load_prompt_template(
        AnnotationMode.TWO_PHASE,
        DEFAULT_LLM_LANGUAGE,
        variant=MODIFIER_MAPPING_VARIANT,
    )
    return replace(template, language=safe_language)


def get_batch_modifier_mapping_prompt(
    language: str = DEFAULT_LLM_LANGUAGE,
) -> PromptTemplate:
    safe_language = validate_prompt_language(language)
    template = load_prompt_template(
        AnnotationMode.TWO_PHASE,
        DEFAULT_LLM_LANGUAGE,
        variant=MODIFIER_MAPPING_BATCH_VARIANT,
    )
    return replace(template, language=safe_language)


def list_available_prompts() -> dict[str, list[str]]:
    available: dict[str, list[str]] = {}
    active_mode_dirs = {"direct_text", "tool_guided", "two_phase", "postprocess"}

    for templates_dir in [PACKAGE_TEMPLATES_DIR, USER_TEMPLATES_DIR]:
        if not templates_dir.exists():
            continue

        for mode_dir in templates_dir.iterdir():
            if not mode_dir.is_dir() or mode_dir.name not in active_mode_dirs:
                continue

            mode_name = mode_dir.name
            if mode_name not in available:
                available[mode_name] = []

            for yaml_file in mode_dir.glob("*.yaml"):
                language = yaml_file.stem.split("_")[0]
                if language not in available[mode_name]:
                    available[mode_name].append(language)

    return available
