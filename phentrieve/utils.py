"""
Utility functions for the Phentrieve package.

This module contains utility functions used throughout the phentrieve
package for tasks like file handling, string processing, and configuration.
"""

import functools
import logging
import os
import re
import sqlite3
import stat
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from phentrieve.config_schema import ConfigCheck, check_config

try:
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

logger = logging.getLogger(__name__)
# Problems in phentrieve.yaml. The CLI switches it off and prints them itself.
config_file_logger = logging.getLogger("phentrieve.config_file")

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


def list_index_collections(index_dir: Path) -> set[str]:
    """Return the names of the vector collections stored in an index directory.

    Reads ``chroma.sqlite3`` directly and read-only, because opening the
    directory with a Chroma client writes to it. Returns an empty set when there
    is no readable index.

    Raises:
        sqlite3.OperationalError: If the database is locked, since "no
            collections" would then be a wrong answer.
    """
    names = {
        path.name.removesuffix(".vectors.npy")
        for path in index_dir.glob("*.vectors.npy")
    }
    database = index_dir / "chroma.sqlite3"
    if not database.is_file():
        return names
    try:
        connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = connection.execute("SELECT name FROM collections").fetchall()
        finally:
            connection.close()
    except sqlite3.DatabaseError as error:
        if "locked" in str(error) or "busy" in str(error):
            raise
        logger.warning("Could not read collections from %s: %s", database, error)
        return names
    return names | {str(name) for (name,) in rows}


@functools.lru_cache(maxsize=8)
def _warn_legacy_index_dir(legacy_dir: Path, current_dir: Path) -> None:
    """Warn once per process that indexes are read from the old default path."""
    logger.warning(
        "Using vector indexes in the old default location %s. The default is now "
        "%s: move the indexes there, or set 'index_dir' in phentrieve.yaml.",
        legacy_dir,
        current_dir,
    )


def get_build_index_dir() -> Path:
    """Gets the default path in which new indexes are built.

    Prioritizes sources in this order:
    1. PHENTRIEVE_INDEX_DIR - specific index directory
    2. PHENTRIEVE_DATA_ROOT_DIR/indexes - subfolder of root data directory
    3. <data directory>/indexes, where 'data download' installs bundles
    """
    # Check for specific index directory environment variable
    env_specific = os.getenv("PHENTRIEVE_INDEX_DIR")
    if env_specific:
        return Path(env_specific)

    # Check for root data directory and add subfolder
    env_root = os.getenv("PHENTRIEVE_DATA_ROOT_DIR")
    if env_root:
        return Path(env_root) / "indexes"

    return get_default_data_dir() / "indexes"


def get_default_index_dir(collection_name: str | None = None) -> Path:
    """Gets the default path from which vector indexes are read.

    This is :func:`get_build_index_dir`, except for collections that exist only
    in ~/.phentrieve/hpo_chroma_index, the default of earlier versions. Those keep
    working, with a warning.

    Args:
        collection_name: Collection about to be opened. Without it, any
            collection counts, so pass it whenever it is known.
    """
    current_dir = get_build_index_dir()
    if os.getenv("PHENTRIEVE_INDEX_DIR") or os.getenv("PHENTRIEVE_DATA_ROOT_DIR"):
        return current_dir

    def is_installed(index_dir: Path) -> bool:
        try:
            collections = list_index_collections(index_dir)
        except sqlite3.OperationalError:  # locked, so it is in use
            return True
        return collection_name in collections if collection_name else bool(collections)

    legacy_dir = get_user_config_dir() / "hpo_chroma_index"
    if is_installed(current_dir) or not is_installed(legacy_dir):
        return current_dir
    _warn_legacy_index_dir(legacy_dir, current_dir)
    return legacy_dir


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
def load_user_config() -> dict[str, Any]:
    """Load the user configuration from the YAML file.

    Never raises, because it runs while ``phentrieve.config`` is imported.
    Invalid settings are logged and left out, so their defaults apply; see
    :func:`get_config_check` for the list of problems.
    """
    global _last_config_check
    _last_config_check = ConfigCheck()
    config_path = get_config_file_path()
    if config_path is None:
        logger.debug("No user config file found. Using defaults.")
        return {}
    try:
        with open(config_path, encoding="utf-8") as f:
            _last_config_check = check_config(yaml.safe_load(f))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        _last_config_check.errors.append(f"The file could not be read: {e}")
    for message in _last_config_check.warnings:
        config_file_logger.warning("%s: %s", config_path, message)
    if _last_config_check.errors:
        config_file_logger.error(
            "Ignoring invalid settings in %s: %s",
            config_path,
            "; ".join(_last_config_check.errors),
        )
    logger.debug("Loaded user configuration from %s", config_path)
    return _last_config_check.data


# Result of the most recent load_user_config() run.
_last_config_check = ConfigCheck()


def get_config_check() -> ConfigCheck:
    """Return the settings, errors and warnings of the active config file."""
    load_user_config()
    return _last_config_check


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
        logger.debug(f"Using path from CLI arg '{cli_path}': {path}")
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
            logger.debug(f"Using path from environment for '{config_key}': {path}")
            if ensure_exists:
                os.makedirs(path, exist_ok=True)
            return path

    # 3. User Config File
    user_config = load_user_config()
    if config_key and config_key in user_config:
        path_str = user_config[config_key]
        if isinstance(path_str, str):
            path = Path(path_str).expanduser().resolve()
            logger.debug(f"Using path from config file key '{config_key}': {path}")
            if ensure_exists:
                os.makedirs(path, exist_ok=True)
            return path
        else:
            logger.warning(
                f"Invalid path value '{path_str}' for key '{config_key}' "
                f"in config file. Using default."
            )

    # 4. Default Function
    if default_func:
        result = default_func()
        path = (
            Path(result).resolve() if result else Path.cwd()
        )  # Call function to get Path object
        logger.debug(f"Using default path from function {default_func!r}: {path}")
        if ensure_exists:
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as e:
                logger.error(f"Could not create default directory {path}: {e}")
                raise OSError(
                    f"Failed to establish default data directory: {path}"
                ) from e
        return path

    # Fallback
    logger.error(
        "Could not resolve data path: No CLI arg, config key, "
        "or default function provided."
    )
    raise ValueError("Unable to resolve data path")


def get_active_index_dir(collection_name: str) -> Path:
    """Directory in which commands look for a collection by default."""
    return resolve_data_path(
        None,
        "index_dir",
        lambda: get_default_index_dir(collection_name),
        ensure_exists=False,
    )


def select_installed_index_type(model_name: str, default_multi_vector: bool) -> bool:
    """Return whether to use the multi-vector index of a model.

    That is the default, unless only the other index type is installed.
    """

    def is_installed(multi_vector: bool) -> bool:
        collection_name = generate_collection_name(model_name)
        if multi_vector:
            collection_name = f"{collection_name}_multi"
        index_dir = get_active_index_dir(collection_name)
        return collection_name in list_index_collections(index_dir)

    try:
        only_other = not is_installed(default_multi_vector) and is_installed(
            not default_multi_vector
        )
    except sqlite3.OperationalError:  # locked: let the retriever report it
        return default_multi_vector
    return default_multi_vector is not only_other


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


SUPPORTED_DETECTION_LANGUAGES: frozenset[str] = frozenset(
    {"en", "de", "fr", "es", "nl"}
)


# Common words that belong to one supported language only. langdetect is certain
# but wrong on short notes ("Patient mit Epilepsie, Ataxie" is French to it), and
# such a word tells more there. Left out: words shared by two of the languages
# ("is", "ja", "no") and those found in terms and names of the others ("von
# Willebrand", "cafe au lait", "et al.", "para 2", "bundle of His").
_LANGUAGE_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "and are by denied denies excluded from had has have not she since the there this "
        "were which with without yes".split()
    ),
    "de": frozenset(
        "auch auf aus ausgeschlossen bei beim dem durch ein eine einem einen einer hat im ist "
        "jedoch kein keine keinem keinen keiner mit nach nein nicht ohne seine "
        "seit sie sind sowie trotz und verneint wegen weder wird wurde wurden "
        "zum zur".split()
    ),
    "fr": frozenset(
        "aucun aucune aux avec chez dans depuis elle exclu exclue malgré ont ou oui pas "
        "qui sans sont sur une était été".split()
    ),
    "es": frozenset(
        "con descartada descartado desde el fue hay los muy niega ningún ninguna pero por presenta "
        "sin su sus sí tiene una".split()
    ),
    "nl": frozenset(
        "bij een geen heeft het maar naar nee niet nog ondanks ontkent ook sinds "
        "uit uitgesloten voor werd wordt zijn zonder".split()
    ),
}
_MIN_DETECTION_LENGTH = 40
_MIN_DETECTION_PROBABILITY = 0.99


def _language_from_words(text: str) -> tuple[str | None, bool]:
    """The language most of the typical words in ``text`` belong to.

    Returns ``(language, any words found)``; the language is None on a tie.
    """
    words = {
        word.lower()
        for word in re.findall(r"[^\W\d_]+", text)
        # PAS, HER, MET, LES: acronyms, unless everything is in capitals
        if not (len(word) > 1 and word.isupper()) or text.isupper()
    }
    counts = {lang: len(words & typical) for lang, typical in _LANGUAGE_WORDS.items()}
    most = max(counts.values())
    leading = [lang for lang, count in counts.items() if count == most]
    return (leading[0] if most and len(leading) == 1 else None), most > 0


def detect_language(text: str, default_lang: str = "en") -> str:
    """
    Detect the language of a text, or return the configured one when in doubt.

    A wrong language loses negations, so ``default_lang`` is overridden only by
    clear evidence: typical words of one supported language, or, if there are
    none, a certain langdetect result for a text of at least 40 characters.

    Args:
        text: The text to analyze for language detection
        default_lang: The configured language, used for short or ambiguous texts

    Returns:
        ISO 639-1 language code from Phentrieve's supported language set, or ``default_lang``
    """
    stripped = (text or "").strip()
    from_words, words_found = _language_from_words(stripped)
    if from_words is not None:
        logger.info("Detected language: %s", from_words)
        return from_words
    if words_found or len(stripped) < _MIN_DETECTION_LENGTH:
        logger.info("Text language is not clear, using default: %s", default_lang)
        return default_lang

    if not LANGDETECT_AVAILABLE:
        logger.warning(
            "langdetect package not installed. Defaulting to '%s'.", default_lang
        )
        return default_lang
    try:
        best = detect_langs(stripped)[0]
    except LangDetectException as e:
        logger.warning(
            "Language detection failed: %s. Using default: %s", e, default_lang
        )
        return default_lang
    detected = normalize_language_code(str(best.lang), default=default_lang)
    if (
        detected not in SUPPORTED_DETECTION_LANGUAGES
        or best.prob < _MIN_DETECTION_PROBABILITY
    ):
        logger.info(
            "Detected language '%s' (%.2f) is unsupported or uncertain, "
            "using default: %s",
            detected,
            best.prob,
            default_lang,
        )
        return default_lang
    logger.info("Detected language: %s", detected)
    return detected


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
