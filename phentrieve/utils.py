"""
Utility functions for the Phentrieve package.

This module contains utility functions used throughout the phentrieve
package for tasks like file handling, string processing, and configuration.
"""

import functools
import json
import logging
import os
import re
import stat
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

try:
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

logger = logging.getLogger(__name__)

# A hyphen that splits a word across a line break ("Haemo-\nglobin"), as in
# text pasted from PDFs; it is dropped together with the line break. Shared by
# the standard text pipeline and the LLM evidence locator.
LINE_BREAK_HYPHEN = re.compile(r"[-\u2010\u2011\u00ad][^\S\r\n]*[\r\n]\s*")
SOFT_HYPHEN = "\u00ad"

# Reparse tags that redirect path traversal and must be treated as links.
# Other reparse points (OneDrive Files-On-Demand cloud placeholders, Windows
# Data Deduplication stubs, etc.) also set FILE_ATTRIBUTE_REPARSE_POINT but are
# ordinary files and must NOT be rejected as links.
_LINK_REPARSE_TAGS = frozenset(
    tag
    for tag in (
        getattr(stat, "IO_REPARSE_TAG_SYMLINK", None),
        getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None),
    )
    if tag is not None
)


def path_is_link(path: Path) -> bool:
    """Return True if *path* is a symlink, junction, or mount-point reparse point.

    Only symlinks and mount points (junctions/volume mounts) redirect traversal
    outside a directory tree, so those are what path-safety checks reject. Benign
    Windows reparse points such as OneDrive Files-On-Demand placeholders and Data
    Deduplication stubs set the reparse attribute without redirecting and are not
    treated as links.
    """
    is_junction = getattr(path, "is_junction", None)
    if path.is_symlink() or bool(is_junction and is_junction()):
        return True
    try:
        lstat_result = os.lstat(path)
    except OSError:
        return False
    attributes = getattr(lstat_result, "st_file_attributes", 0)
    if not attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return False
    reparse_tag = getattr(lstat_result, "st_reparse_tag", 0)
    return bool(reparse_tag) and reparse_tag in _LINK_REPARSE_TAGS


def sanitize_log_value(value: object, max_length: int = 500) -> str:
    """Sanitize a value for safe logging to prevent log injection attacks.

    Removes newlines, carriage returns, and other control characters that could
    be used for log forging attacks. Also truncates to max_length to prevent
    log flooding.

    According to OWASP and CodeQL guidelines, user-provided inputs must be
    sanitized before logging by removing CRLF characters:
    - Carriage return (\\r)
    - Line feed (\\n)
    - Other control characters

    References:
    - https://owasp.org/www-community/attacks/Log_Injection
    - https://codeql.github.com/codeql-query-help/python/py-log-injection/

    Args:
        value: The value to sanitize (will be converted to string)
        max_length: Maximum length of the output string (default 500)

    Returns:
        Sanitized string safe for logging
    """
    if value is None:
        return "None"

    # Convert to string
    text = str(value)

    # Remove CRLF and control characters following CodeQL recommendation:
    # name.replace('\r\n','').replace('\n','')
    sanitized = (
        text.replace("\r\n", "")
        .replace("\r", "")
        .replace("\n", "")
        .replace("\t", " ")  # Replace tabs with spaces for readability
    )

    # Remove remaining non-printable control characters
    sanitized = "".join(char for char in sanitized if ord(char) >= 32)

    # Truncate if too long to prevent log flooding
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length] + "...[truncated]"

    return sanitized


def setup_logging_cli(debug: bool = False):
    """Configure logging for CLI commands."""
    level = logging.DEBUG if debug else logging.INFO
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    # Configure root logger
    logging.basicConfig(
        level=level,
        format=log_format,
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )
    # Optional: Silence overly verbose libraries if needed
    # logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.info(f"Logging level set to {'DEBUG' if debug else 'INFO'}")


def get_embedding_dimension(model_name: str) -> int:
    """
    Get the embedding dimension for a given model.

    Different models produce embeddings with different dimensions.

    Args:
        model_name: String representing the sentence-transformer model name

    Returns:
        The embedding dimension as an integer
    """
    # Models with non-standard dimensions
    dimension_map: dict[str, int] = {
        "sentence-transformers/distiluse-base-multilingual-cased-v2": 512,
        "BAAI/bge-m3": 1024,  # BGE-M3 uses 1024-dimensional embeddings
        "sentence-transformers/LaBSE": 768,  # LaBSE uses 768-dimensional embeddings
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
        # "Alibaba-NLP/gte-multilingual-base": 768,  # Standard dimensions
    }

    # Default dimension for most sentence transformer models
    return dimension_map.get(model_name, 768)


def get_model_slug(model_name: str | None) -> str:
    """
    Create a simple, filesystem-safe string (slug) from the model name.

    Args:
        model_name: String representing the sentence-transformer model name
            (e.g., 'sentence-transformers/model-name')

    Returns:
        Filesystem-safe string
    """
    # Handle None case
    if model_name is None:
        return "biolord_2023_m"

    # Extract the last part of the model path if it contains slashes
    if "/" in model_name:
        slug = model_name.split("/")[-1]
    else:
        slug = model_name

    # Replace any non-alphanumeric characters with underscores
    slug = re.sub(r"[^a-zA-Z0-9]", "_", slug).lower()

    # Remove any duplicate underscores
    slug = re.sub(r"_+", "_", slug)

    # Remove leading/trailing underscores
    slug = slug.strip("_")

    return slug


def get_user_config_dir() -> Path:
    """Gets the path to the user-specific config/data directory."""
    return Path.home() / ".phentrieve"


def get_config_paths() -> list[Path]:
    """Gets all potential configuration file paths in priority order."""
    # Local project directory - highest priority
    local_config = Path.cwd() / "phentrieve.yaml"
    local_config_alt = Path.cwd() / "phentrieve.yml"  # Alternative extension

    # User home directory - secondary priority
    user_config = get_user_config_dir() / "phentrieve.yaml"
    user_config_alt = (
        get_user_config_dir() / "config.yaml"
    )  # For backward compatibility

    # Return in priority order
    return [local_config, local_config_alt, user_config, user_config_alt]


def get_config_file_path() -> Path | None:
    """Gets the first existing config file path from the priority list.

    Returns:
        Path to existing config file, or None if no config file exists
    """
    for path in get_config_paths():
        if path.exists():
            return path
    return None


def get_default_data_dir() -> Path:
    """Gets the default path for storing HPO data.

    Prioritizes sources in this order:
    1. PHENTRIEVE_DATA_DIR - specific data directory
    2. PHENTRIEVE_DATA_ROOT_DIR - root data directory
    3. data_dir in phentrieve.yaml config file
    4. User home directory fallback (~/.phentrieve/data)
    """
    # Check for specific data directory environment variable
    env_specific = os.getenv("PHENTRIEVE_DATA_DIR")
    if env_specific:
        return Path(env_specific)

    # Check for root data directory (no longer appending hpo_core_data subdirectory)
    env_root = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
    if env_root:
        return Path(env_root)

    # Check config file data_dir setting
    configured = load_user_config().get("data_dir")
    if isinstance(configured, str) and configured:
        return Path(configured).expanduser().resolve()

    # Fallback to user config directory
    return get_user_config_dir() / "data"


def get_default_index_dir() -> Path:
    """Gets the default path for storing ChromaDB indexes.

    Prioritizes environment variables in this order:
    1. PHENTRIEVE_INDEX_DIR - specific index directory
    2. PHENTRIEVE_DATA_ROOT_DIR/indexes - subfolder of root data directory
    3. User home directory fallback (~/.phentrieve/hpo_chroma_index)
    """
    # Check for specific index directory environment variable
    env_specific = os.getenv("PHENTRIEVE_INDEX_DIR")
    if env_specific:
        return Path(env_specific)

    # Check for root data directory and add subfolder
    env_root = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
    if env_root:
        return Path(env_root) / "indexes"

    # Fallback to user config directory
    return get_user_config_dir() / "hpo_chroma_index"


def get_default_results_dir() -> Path:
    """Gets the default path for storing benchmark results.

    Prioritizes environment variables in this order:
    1. PHENTRIEVE_RESULTS_DIR - specific results directory
    2. PHENTRIEVE_DATA_ROOT_DIR/results - subfolder of root data directory
    3. User home directory fallback (~/.phentrieve/benchmark_results)
    """
    # Check for specific results directory environment variable
    env_specific = os.getenv("PHENTRIEVE_RESULTS_DIR")
    if env_specific:
        return Path(env_specific)

    # Check for root data directory and add subfolder
    env_root = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
    if env_root:
        return Path(env_root) / "results"

    # Fallback to user config directory
    return get_user_config_dir() / "benchmark_results"


@functools.lru_cache(maxsize=1)  # Cache the config for a single run
def load_user_config() -> dict:
    """Loads the user configuration from the YAML file."""
    config_path = get_config_file_path()
    config = {}
    if config_path and config_path.exists():
        try:
            with open(config_path) as f:
                config = yaml.safe_load(f)
            if not isinstance(config, dict):
                logging.warning(
                    f"Config file {config_path} is not a valid dictionary. "
                    f"Using defaults."
                )
                config = {}
            logging.info(f"Loaded user configuration from {config_path}")
        except Exception as e:
            logging.warning(
                f"Could not load user config file {config_path}: {e}. Using defaults."
            )
            config = {}
    else:
        logging.debug(f"User config file not found at {config_path}. Using defaults.")
    return config if config else {}  # Ensure returning dict


_CONFIG_KEY_ENV_MAP: dict[str, tuple[str, str | None]] = {
    "data_dir": ("PHENTRIEVE_DATA_DIR", None),
    "index_dir": ("PHENTRIEVE_INDEX_DIR", "indexes"),
    "results_dir": ("PHENTRIEVE_RESULTS_DIR", "results"),
}


def resolve_data_path(
    cli_path: str | None = None,
    config_key: str | None = None,
    default_func: Callable | None = None,
    ensure_exists: bool = True,
) -> Path:
    """Resolves data paths based on priority: CLI > Env Var > User Config > Default."""
    # 1. CLI Argument
    if cli_path:
        path = Path(cli_path).expanduser().resolve()
        logging.debug(f"Using path from CLI arg '{cli_path}': {path}")
        if ensure_exists:
            os.makedirs(path, exist_ok=True)
        return path

    # 2. Explicit Environment Variables for known config keys
    if config_key and config_key in _CONFIG_KEY_ENV_MAP:
        specific_env, root_subdir = _CONFIG_KEY_ENV_MAP[config_key]
        env_specific = os.getenv(specific_env)
        env_root = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
        env_path: Path | None = None
        if env_specific:
            env_path = Path(env_specific)
        elif env_root:
            env_path = Path(env_root) / root_subdir if root_subdir else Path(env_root)
        if env_path is not None:
            path = env_path.expanduser().resolve()
            logging.debug(f"Using path from environment for '{config_key}': {path}")
            if ensure_exists:
                os.makedirs(path, exist_ok=True)
            return path

    # 3. User Config File
    user_config = load_user_config()
    if config_key and config_key in user_config:
        path_str = user_config[config_key]
        if isinstance(path_str, str):
            path = Path(path_str).expanduser().resolve()
            logging.debug(f"Using path from config file key '{config_key}': {path}")
            if ensure_exists:
                os.makedirs(path, exist_ok=True)
            return path
        else:
            logging.warning(
                f"Invalid path value '{path_str}' for key '{config_key}' "
                f"in config file. Using default."
            )

    # 4. Default Function
    if default_func:
        result = default_func()
        path = (
            Path(result).resolve() if result else Path.cwd()
        )  # Call function to get Path object
        logging.debug(
            f"Using default path from function {default_func.__name__}: {path}"
        )
        if ensure_exists:
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as e:
                logging.error(f"Could not create default directory {path}: {e}")
                raise OSError(
                    f"Failed to establish default data directory: {path}"
                ) from e
        return path

    # Fallback
    logging.error(
        "Could not resolve data path: No CLI arg, config key, "
        "or default function provided."
    )
    raise ValueError("Unable to resolve data path")


def generate_collection_name(model_name: str) -> str:
    """
    Generate a unique collection name based on the model slug.

    Args:
        model_name: Model name string

    Returns:
        Collection name string
    """
    return f"phentrieve_{get_model_slug(model_name)}"


def format_index_roots_metadata(index_roots: Sequence[str] | None) -> str:
    """Format index root CURIEs as a canonical ChromaDB metadata string.

    Empty or ``None`` returns ``""``, representing an unrestricted index over
    all active HPO terms. Non-empty sequences return comma-separated,
    deduplicated, sorted CURIE strings (e.g. ``"HP:0000118,HP:0012823"``).
    """
    if isinstance(index_roots, (str, bytes)):
        raise TypeError(
            "index_roots must be a sequence of CURIE strings, not a bare string."
        )
    if not index_roots:
        return ""
    cleaned = sorted({root.strip() for root in index_roots if root and root.strip()})
    return ",".join(cleaned)


def parse_index_roots_metadata(raw: str | None) -> tuple[str, ...]:
    """Parse ChromaDB ``index_roots`` metadata into a canonical sorted tuple.

    Missing or empty metadata returns ``()``, representing an unrestricted index.
    """
    if not raw:
        return ()
    cleaned = sorted({part.strip() for part in raw.split(",") if part.strip()})
    return tuple(cleaned)


def calculate_similarity(distance: float) -> float:
    """
    Convert cosine distance to similarity score.

    Args:
        distance: Cosine distance (0 to 2) from ChromaDB

    Returns:
        Similarity score (0 to 1)
    """
    # Cosine distance = 1 - Cosine Similarity
    # Similarity = 1 - Cosine Distance
    similarity = 1.0 - distance
    # Clamp the result between 0.0 and 1.0 as similarity scores typically range from 0 to 1
    # (though cosine similarity ranges from -1 to 1, negative values are unlikely here)
    return max(0.0, min(1.0, similarity))


@functools.lru_cache(maxsize=512)
def normalize_id(term_id: str) -> str:
    """
    Normalize HPO term ID to the standard format (HP:NNNNNNN).

    This handles different ID formats found in HPO data:
    - URIs like http://purl.obolibrary.org/obo/HP_0000001
    - Already normalized HP:0000001 format

    Args:
        term_id: An HPO term ID in any format

    Returns:
        Normalized ID in HP:NNNNNNN format
    """
    # Handle URI format (HP_0000001)
    if "obo/HP_" in term_id:
        hp_number = term_id.split("HP_")[1]
        return f"HP:{hp_number}"
    # Handle colon format (already normalized)
    elif term_id.startswith("HP:"):
        return term_id
    # Return as-is for other formats (which may not be valid HPO IDs)
    return term_id


def load_translation_text(hpo_id: str, translation_dir: str) -> str | None:
    """
    Load translation text for a given HPO ID from a JSON file.

    The function extracts the translated label and synonyms in the target language
    (not the original English terms).

    Args:
        hpo_id: HPO ID (e.g., "HP:0004241")
        translation_dir: Path to directory containing translation JSON files

    Returns:
        Formatted translation text or None if not found/error
        Format: "[Translated Label]. Synonyms: [Synonym 1]; [Synonym 2]; ..."
    """
    # Convert HPO ID format from HP:NNNNNNN to HP_NNNNNNN for filename
    file_id = hpo_id.replace(":", "_")
    json_path = os.path.join(translation_dir, f"{file_id}.json")

    if not os.path.exists(json_path):
        logger.warning(f"Translation file not found for {hpo_id} at {json_path}")
        return None

    try:
        with open(json_path, encoding="utf-8") as f:
            translation_data = json.load(f)

        # Extract translated label (required field)
        translated_label = str(translation_data.get("lbl", ""))
        if not translated_label:
            logger.warning(f"Missing label in translation for {hpo_id}")
            return None

        # Get translated synonyms if available (optional field)
        translated_synonyms: list[str] = []
        if "meta" in translation_data and "synonyms" in translation_data["meta"]:
            # Extract ONLY the translated synonym values ("val" field)
            for syn in translation_data["meta"]["synonyms"]:
                if "val" in syn:
                    translated_synonyms.append(str(syn["val"]))

        # Construct the combined translation text
        result: str = translated_label
        if translated_synonyms:
            # Add synonyms separated by semicolons
            synonyms_text = "; ".join(translated_synonyms)
            result += f". Synonyms: {synonyms_text}"

        return result

    except (OSError, json.JSONDecodeError) as e:
        logger.error(f"Error loading translation for {hpo_id}: {str(e)}")
        return None


SUPPORTED_DETECTION_LANGUAGES: frozenset[str] = frozenset(
    {"en", "de", "fr", "es", "nl"}
)


def detect_language(text: str, default_lang: str = "en") -> str:
    """
    Detect the language of a given text string.

    Args:
        text: The text to analyze for language detection
        default_lang: Fallback language code if detection fails or is unavailable

    Returns:
        ISO 639-1 language code from Phentrieve's supported language set, or ``default_lang``

    Note:
        Requires langdetect package to be installed. If not available, returns default_lang.
        For very short texts or ambiguous content (e.g. Latinate medical term lists
        mis-classified as an unsupported language), falls back to default_lang.
    """
    # Check if langdetect is available
    if not LANGDETECT_AVAILABLE:
        logger.warning(
            "langdetect package not installed. Defaulting to '" + default_lang + "'. "
            "Install with 'pip install langdetect' for automatic language detection."
        )
        return default_lang

    # Text must be long enough for reliable detection
    if not text or len(text.strip()) < 20:
        logger.info(
            f"Text too short for reliable language detection, using default language: {default_lang}"
        )
        return default_lang

    try:
        # Detect language
        detected = normalize_language_code(str(detect(text)), default=default_lang)
        if detected not in SUPPORTED_DETECTION_LANGUAGES:
            logger.info(
                "Detected unsupported language '%s'; falling back to default '%s'",
                detected,
                default_lang,
            )
            return default_lang
        logger.info(f"Detected language: {detected}")
        return detected
    except LangDetectException as e:
        logger.warning(
            f"Language detection failed: {str(e)}. Using default: {default_lang}"
        )
        return default_lang


def normalize_language_code(lang: str | None, default: str = "en") -> str:
    """Normalize a language tag (e.g., 'en-US', 'de_DE', ' FR ') to its base ISO code."""
    if not isinstance(lang, str):
        return default
    cleaned = lang.strip().lower()
    if not cleaned:
        return default
    return cleaned.replace("_", "-").split("-", 1)[0] or default


def resolve_language(
    language: str | None,
    text: str,
    default_lang: str = "en",
) -> str:
    """Resolve an optional language code, auto-detecting on None, empty, or 'auto'."""
    normalized_default = normalize_language_code(default_lang, default="en")
    normalized = normalize_language_code(language, default="")
    if not normalized or normalized == "auto":
        detected = detect_language(text, default_lang=normalized_default)
        return normalize_language_code(detected, default=normalized_default)
    return normalized
