"""Loader and downloader for official HPO Babelon translation TSVs.

Parses ``hp-<lang>.babelon.tsv`` (translated labels) and
``hp-<lang>.synonyms.tsv`` (ROBOT-templated localized synonyms) from
``obophenotype/hpo-translations``.
"""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlparse

import requests

from phentrieve.retrieval.lexical_rescore import normalize_alias_text

logger = logging.getLogger(__name__)

BABELON_RAW_HOST = "raw.githubusercontent.com"
BABELON_RAW_BASE_URL = f"https://{BABELON_RAW_HOST}/obophenotype/hpo-translations/"

_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_HPO_ID_RE = re.compile(r"^HP:\d{7}$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_BABELON_FILE_RE = re.compile(r"^hp-([a-z]{2,3})\.(?:babelon|synonyms)\.tsv$")
_LABEL_PREDICATE = "rdfs:label"
_DOWNLOAD_CHUNK_SIZE = 16384
_STATUS_COLUMN_NAMES = frozenset({"translation_status", "status"})
_NOTE_COLUMN_NAMES = frozenset({"comment", "synonym_type"})
_EXCLUDED_STATUS_MARKERS = ("NOT_TRANSLATED", "OBSOLETE")


def _find_columns(
    fieldnames: Sequence[str] | None, target_names: frozenset[str]
) -> list[str]:
    """Return fieldnames whose lowercased stripped names match ``target_names``."""
    if not fieldnames:
        return []
    return [col for col in fieldnames if col and col.strip().lower() in target_names]


def _is_row_status_allowed(
    row: Mapping[str | None, str | None],
    *,
    status_cols: Sequence[str],
    note_cols: Sequence[str],
    allowed_statuses: frozenset[str],
    require_explicit_status: bool,
) -> bool:
    """Validate row status across ``translation_status``/``Status`` and notes."""
    status_values = [
        (row.get(col) or "").strip().upper()
        for col in status_cols
        if (row.get(col) or "").strip()
    ]
    note_values = [
        (row.get(col) or "").strip().upper()
        for col in note_cols
        if (row.get(col) or "").strip()
    ]
    all_markers = (*status_values, *note_values)

    if any(
        marker in value for value in all_markers for marker in _EXCLUDED_STATUS_MARKERS
    ):
        return False

    include_candidates = "CANDIDATE" in allowed_statuses
    if not include_candidates and any("CANDIDATE" in value for value in all_markers):
        return False

    if status_values:
        return all(val in allowed_statuses for val in status_values)

    if require_explicit_status:
        return False
    return not (status_cols and not include_candidates)


def _validate_language(lang: str) -> str:
    """Validate a lowercase ISO 639 language code (path-safe)."""
    if not isinstance(lang, str) or not _LANG_CODE_RE.match(lang):
        raise ValueError(
            f"Invalid language code {lang!r}: expected 2-3 lowercase ASCII letters"
        )
    return lang


def _validate_revision(revision: str) -> str:
    """Validate a git revision/branch/tag/SHA segment for safe URL assembly."""
    if (
        not isinstance(revision, str)
        or not _REVISION_RE.match(revision)
        or ".." in revision
    ):
        raise ValueError(f"Invalid revision {revision!r}")
    return revision


def _discover_languages(translations_dir: Path) -> list[str]:
    """Discover sorted language codes present in a Babelon translations directory."""
    if not translations_dir.is_dir():
        return []
    langs: set[str] = set()
    for entry in translations_dir.iterdir():
        if not entry.is_file():
            continue
        match = _BABELON_FILE_RE.match(entry.name)
        if match:
            langs.add(match.group(1))
    return sorted(langs)


def _iter_babelon_labels(
    path: Path,
    allowed_statuses: frozenset[str],
) -> list[tuple[str, str]]:
    """Read (hpo_id, label) pairs from a ``hp-<lang>.babelon.tsv`` file."""
    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        status_cols = _find_columns(reader.fieldnames, _STATUS_COLUMN_NAMES)
        note_cols = _find_columns(reader.fieldnames, _NOTE_COLUMN_NAMES)
        for row in reader:
            predicate = (row.get("predicate_id") or "").strip()
            if predicate != _LABEL_PREDICATE:
                continue
            if not _is_row_status_allowed(
                row,
                status_cols=status_cols,
                note_cols=note_cols,
                allowed_statuses=allowed_statuses,
                require_explicit_status=True,
            ):
                continue
            subject_id = (row.get("subject_id") or "").strip()
            if not _HPO_ID_RE.match(subject_id):
                continue
            value = (row.get("translation_value") or "").strip()
            if value:
                rows.append((subject_id, value))
    return rows


def _iter_babelon_synonyms(
    path: Path,
    allowed_statuses: frozenset[str],
) -> list[tuple[str, str]]:
    """Read (hpo_id, synonym) pairs from a ROBOT-templated ``hp-<lang>.synonyms.tsv``."""
    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        status_cols = _find_columns(reader.fieldnames, _STATUS_COLUMN_NAMES)
        note_cols = _find_columns(reader.fieldnames, _NOTE_COLUMN_NAMES)
        for row in reader:
            subject_id = (row.get("subject_id") or "").strip()
            raw_value = (row.get("translation_value") or "").strip()
            # Skip ROBOT template directive row (ID / AL ...) and invalid IDs
            if (
                subject_id == "ID"
                or raw_value.startswith("AL ")
                or not _HPO_ID_RE.match(subject_id)
            ):
                continue
            if not _is_row_status_allowed(
                row,
                status_cols=status_cols,
                note_cols=note_cols,
                allowed_statuses=allowed_statuses,
                require_explicit_status=False,
            ):
                continue
            for part in raw_value.split("|"):
                cleaned = part.strip()
                if cleaned:
                    rows.append((subject_id, cleaned))
    return rows


def load_babelon_translations(
    translations_dir: Path,
    languages: Sequence[str] | None = None,
    *,
    include_candidates: bool = True,
    include_synonyms: bool = False,
    english_labels: Mapping[str, str] | None = None,
) -> dict[str, list[tuple[str, str]]]:
    """Load localized HPO labels (and optionally synonyms) from Babelon TSV files.

    Returns ``{hpo_id: [(lang, translated_text), ...]}`` deduplicated per
    ``(hpo_id, normalize_alias_text(text))``, optionally skipping strings that
    match the English label case-insensitively. By default only ``rdfs:label``
    translations from ``hp-<lang>.babelon.tsv`` are loaded; pass
    ``include_synonyms=True`` to also include ``hp-<lang>.synonyms.tsv``.
    """
    target_dir = Path(translations_dir)
    if languages is None:
        resolved_languages = _discover_languages(target_dir)
    else:
        resolved_languages = [_validate_language(lang) for lang in languages]

    if not resolved_languages or not target_dir.is_dir():
        return {}

    allowed_statuses = (
        frozenset({"OFFICIAL", "CANDIDATE"})
        if include_candidates
        else frozenset({"OFFICIAL"})
    )

    english_norm: dict[str, str] = {}
    if english_labels is not None:
        for hpo_id, en_label in english_labels.items():
            norm = normalize_alias_text(en_label)
            if norm:
                english_norm[hpo_id] = norm

    translations: dict[str, list[tuple[str, str]]] = {}
    seen_by_hpo: dict[str, set[str]] = {}

    def _add(hpo_id: str, lang: str, text: str) -> None:
        norm = normalize_alias_text(text)
        if not norm:
            return
        if english_norm.get(hpo_id) == norm:
            return
        seen = seen_by_hpo.setdefault(hpo_id, set())
        if norm in seen:
            return
        seen.add(norm)
        translations.setdefault(hpo_id, []).append((lang, text))

    for lang in resolved_languages:
        babelon_path = target_dir / f"hp-{lang}.babelon.tsv"
        if babelon_path.is_file():
            for hpo_id, text in _iter_babelon_labels(babelon_path, allowed_statuses):
                _add(hpo_id, lang, text)

        if include_synonyms:
            synonyms_path = target_dir / f"hp-{lang}.synonyms.tsv"
            if synonyms_path.is_file():
                for hpo_id, text in _iter_babelon_synonyms(
                    synonyms_path, allowed_statuses
                ):
                    _add(hpo_id, lang, text)

    return translations


def _assert_allowed_url(url: str) -> None:
    """Enforce strict HTTPS allowlist for Babelon downloads."""
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != BABELON_RAW_HOST
        or not url.startswith(BABELON_RAW_BASE_URL)
    ):
        raise ValueError(f"URL is outside the allowed Babelon source: {url!r}")


def _download_file_atomic(
    url: str,
    dest_path: Path,
    *,
    timeout: float,
    optional: bool = False,
) -> Path | None:
    """Download a single allowlisted file atomically via a ``.part`` staging file."""
    _assert_allowed_url(url)
    response = requests.get(
        url,
        timeout=timeout,
        stream=True,
        allow_redirects=False,
    )
    try:
        if optional and response.status_code == 404:
            logger.debug("Optional Babelon file not found (404): %s", url)
            return None
        if response.status_code != 200:
            response.raise_for_status()
            raise requests.HTTPError(
                f"Unexpected HTTP {response.status_code} for {url}",
                response=response,
            )

        part_path = dest_path.with_name(f"{dest_path.name}.part")
        try:
            with part_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_SIZE):
                    if chunk:
                        handle.write(chunk)
            part_path.replace(dest_path)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise
    finally:
        response.close()
    return dest_path


def download_babelon_translations(
    output_dir: Path,
    languages: Sequence[str],
    *,
    revision: str = "main",
    timeout: float = 30.0,
) -> list[Path]:
    """Download official HPO Babelon TSVs for the requested languages.

    Downloads ``babelon/hp-<lang>.babelon.tsv`` (required) and
    ``babelon/hp-<lang>.synonyms.tsv`` (optional, skipped on 404) from
    ``raw.githubusercontent.com/obophenotype/hpo-translations/`` using atomic
    ``.part`` -> ``replace()`` writes.
    """
    safe_revision = _validate_revision(revision)
    validated_langs = [_validate_language(lang) for lang in languages]
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout!r}")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[Path] = []
    for lang in validated_langs:
        babelon_name = f"hp-{lang}.babelon.tsv"
        babelon_url = f"{BABELON_RAW_BASE_URL}{safe_revision}/babelon/{babelon_name}"
        saved = _download_file_atomic(
            babelon_url,
            target_dir / babelon_name,
            timeout=timeout,
            optional=False,
        )
        if saved is not None:
            downloaded.append(saved)

        synonyms_name = f"hp-{lang}.synonyms.tsv"
        synonyms_url = f"{BABELON_RAW_BASE_URL}{safe_revision}/babelon/{synonyms_name}"
        saved_syn = _download_file_atomic(
            synonyms_url,
            target_dir / synonyms_name,
            timeout=timeout,
            optional=True,
        )
        if saved_syn is not None:
            downloaded.append(saved_syn)

    return downloaded
