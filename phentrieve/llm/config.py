from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_LLM_LANGUAGE = "en"
DEFAULT_LLM_MODE = "two_phase"
DEFAULT_LLM_MODEL = "gemini-3.1-flash-lite"

DEFAULT_PROVIDER_NAME = "gemini"
SUPPORTED_PROVIDER_NAMES = ("gemini", "ollama", "openai", "anthropic", "openrouter")
DEFAULT_PROVIDER_TEMPERATURE = 0.0
DEFAULT_PROVIDER_MAX_TOKENS = 8192
DEFAULT_PROVIDER_TRANSIENT_RETRIES = 3
DEFAULT_PROVIDER_RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504, 529)
DEFAULT_PROVIDER_RETRY_INITIAL_BACKOFF_SECONDS = 1.0
DEFAULT_PROVIDER_RETRY_BACKOFF_MULTIPLIER = 2.0
DEFAULT_PROVIDER_RETRY_MAX_BACKOFF_SECONDS = 8.0
DEFAULT_PROVIDER_RETRY_JITTER_SECONDS = 0.25
DEFAULT_PROVIDER_STRUCTURED_RETRIES = 1
DEFAULT_PROVIDER_STRUCTURED_RETRY_TOKEN_MULTIPLIER = 2
DEFAULT_PHASE1_FALLBACK_ENABLED = True
DEFAULT_PHASE1_LARGE_GROUP_MAX_PROMPT_TOKENS = 30000
DEFAULT_PHASE1_SMALL_GROUP_MAX_CHUNKS = 2
# Group requests one document may send while bisecting failed phase-1 requests.
# Isolating one bad chunk among N takes 2 to 4 * log2(N) of them, so this covers
# one bad chunk among about 300. When every request fails, bisecting stops here.
DEFAULT_PHASE1_MAX_FALLBACK_REQUESTS = 32
# Consecutive group timeouts after which the remaining groups are not sent.
DEFAULT_PHASE1_MAX_CONSECUTIVE_TIMEOUTS = 2
# Max concurrent provider calls when extracting phase-1 groups. The real provider
# is stateless so concurrency is safe; tests with a sequential fake provider can
# pin this to 1 for deterministic response consumption.
DEFAULT_PHASE1_GROUP_MAX_WORKERS = 2
MIN_LLM_MAX_WORKERS = 1
MAX_LLM_MAX_WORKERS = 8
LLM_MAX_WORKERS_ENV_VAR = "PHENTRIEVE_LLM_MAX_WORKERS"


def resolve_llm_max_workers(
    default: int = DEFAULT_PHASE1_GROUP_MAX_WORKERS,
) -> int:
    """Resolve concurrent LLM worker limit from env, clamped to [1, 8]."""
    fallback = max(MIN_LLM_MAX_WORKERS, min(MAX_LLM_MAX_WORKERS, int(default)))
    raw = os.environ.get(LLM_MAX_WORKERS_ENV_VAR)
    if raw is None or not raw.strip():
        return fallback
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %d",
            LLM_MAX_WORKERS_ENV_VAR,
            raw,
            fallback,
        )
        return fallback
    return max(MIN_LLM_MAX_WORKERS, min(MAX_LLM_MAX_WORKERS, parsed))


DEFAULT_PROVIDER_TIMEOUT_SECONDS = 120
DEFAULT_OPENAI_TIMEOUT_SECONDS = DEFAULT_PROVIDER_TIMEOUT_SECONDS
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 300
DEFAULT_TOOL_QUERY_RESULTS = 10
DEFAULT_PROCESS_CLINICAL_TEXT_NUM_RESULTS_PER_CHUNK = 15
DEFAULT_PROCESS_CLINICAL_TEXT_CHUNK_RETRIEVAL_THRESHOLD = 0.25

DEFAULT_QUERY_RESULTS_PER_PHRASE = 50
DEFAULT_LLM_RETRIEVAL_BATCH_SIZE = 25
DEFAULT_PHASE1_MAX_OUTPUT_TOKENS = DEFAULT_PROVIDER_MAX_TOKENS
DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS = 65536
# Grounded phase-1 output budget scales with the number of chunks in a request:
# max(MIN, BASE + PER_CHUNK * chunks), capped at the MAX above. Completed
# grounded phase-1 responses used at most ~112 output tokens per chunk and
# ~5.3k tokens in total, so this leaves ample headroom while bounding the cost
# of degenerate (runaway) generations that would otherwise run to the ceiling.
# The floor is low so small fallback groups (2 chunks, ~100-300 tokens) cut a
# runaway after 2k tokens instead of 8k. Reasoning models spend hidden tokens
# from the same budget; raise the floor if they truncate small groups.
DEFAULT_GROUNDED_PHASE1_MIN_OUTPUT_TOKENS = 2048
DEFAULT_GROUNDED_PHASE1_BASE_OUTPUT_TOKENS = 1024
DEFAULT_GROUNDED_PHASE1_OUTPUT_TOKENS_PER_CHUNK = 256
# A grouped_small group (the last fallback level) that still truncates at the
# scaled budget is retried ONCE at the old fixed ceiling before it is given up,
# so a legitimately dense group survives while runaways stay bounded.
DEFAULT_GROUNDED_PHASE1_TRUNCATION_RETRY_OUTPUT_TOKENS = (
    DEFAULT_GROUNDED_PHASE1_MAX_OUTPUT_TOKENS
)
# At most this many ceiling retries per phase-1 request, so a model that runs
# away in every group of a long note cannot cost N x 65,536 output tokens.
DEFAULT_GROUNDED_PHASE1_MAX_TRUNCATION_RETRIES = 2
DEFAULT_SIMILARITY_THRESHOLD = 0.35
DEFAULT_MIN_UNIQUE_CANDIDATES = 5
DEFAULT_MAX_UNIQUE_CANDIDATES = 10
DEFAULT_LLM_MAPPING_BATCH_SIZE = 4
DEFAULT_LLM_MODIFIER_MAPPING_BATCH_SIZE = 16
DEFAULT_LLM_MULTI_VECTOR_AGGREGATION_STRATEGY = "label_synonyms_max"

PROMPT_VARIANT_MAPPING = "mapping"

PRESENT_ASSERTION = "present"
NEGATED_ASSERTION = "negated"
UNCERTAIN_ASSERTION = "uncertain"
