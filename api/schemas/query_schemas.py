import math
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from phentrieve.config import (
    DEFAULT_AGGREGATION_STRATEGY,
    DEFAULT_ASSERTION_PREFERENCE,
    DEFAULT_MULTI_VECTOR,
    DEFAULT_NUM_RESULTS,
    MIN_SIMILARITY_THRESHOLD,
    AssertionPreference,
)
from phentrieve.retrieval.aggregation import AggregationStrategy

# Queries are phrases/sentences; longer input belongs on /text/process.
MAX_QUERY_CHARS = 10_000
_VALID_COMPONENT_WEIGHT_KEYS = frozenset({"label", "synonyms", "definition"})

# Validate against the AggregationStrategy enum but keep the inline string-enum
# JSON schema the API has always published (no separate $ref component).
AggregationStrategyField = Annotated[
    AggregationStrategy,
    WithJsonSchema(
        {"type": "string", "enum": [strategy.value for strategy in AggregationStrategy]}
    ),
]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        description="Research phenotype text to query for HPO terms.",
    )
    model_name: str | None = Field(
        None,
        description="Embedding model for HPO retrieval (e.g., 'FremyCompany/BioLORD-2023-M'). If None, uses default from Phentrieve config.",
    )
    language: str | None = Field(
        None,
        pattern=r"^(?:auto|[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?)$",
        description="ISO 639-1 language code (e.g., 'en', 'de'). If None, language will be auto-detected.",
    )
    num_results: int = Field(
        DEFAULT_NUM_RESULTS,
        gt=0,
        le=50,
        description="Number of HPO terms to return.",
    )
    similarity_threshold: float = Field(
        MIN_SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for dense retrieval results.",
    )
    include_details: bool = Field(
        False,
        description="Include HPO term definitions and synonyms in results. When enabled, num_results is capped at 20 for performance.",
    )

    # Multi-vector parameters (Issue #136)
    multi_vector: bool = Field(
        default=DEFAULT_MULTI_VECTOR,
        description="Use multi-vector index with component-level aggregation.",
    )
    aggregation_strategy: AggregationStrategyField | None = Field(
        default=AggregationStrategy(DEFAULT_AGGREGATION_STRATEGY),
        title="Aggregation Strategy",
        description="Aggregation strategy for multi-vector results.",
    )
    component_weights: dict[str, float] | None = Field(
        None,
        description="Component weights for 'all_weighted' strategy. Example: {'label': 0.5, 'synonyms': 0.3, 'definition': 0.2}",
    )
    custom_formula: str | None = Field(
        None,
        max_length=256,
        description="Custom aggregation formula for 'custom' strategy. Example: '0.5 * max(label, max(synonyms)) + 0.5 * definition'",
    )

    # Assertion detection parameters
    detect_query_assertion: bool = Field(
        True, description="Whether to detect assertions (negations) in the query text."
    )
    query_assertion_language: str | None = Field(
        None,
        pattern=r"^(?:auto|[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?)$",
        description="Language for assertion detection (e.g., 'en', 'de'). If None, uses the query language.",
    )
    query_assertion_preference: AssertionPreference = Field(
        DEFAULT_ASSERTION_PREFERENCE,
        description="Assertion detection strategy (dependency-based, keyword-based, or any negative detection).",
    )

    # Add sentence_mode if you want to expose it directly, default to False for whole text processing by the API
    # sentence_mode: bool = Field(False, description="Process text sentence by sentence. If false, whole input text is processed as one query.")

    @field_validator("text")
    @classmethod
    def validate_text_not_blank(cls, value: str) -> str:
        # Reject whitespace-only input without stripping (same rule as /text/process).
        if not value.strip():
            raise ValueError("Text must contain non-whitespace characters.")
        return value

    @field_validator("component_weights")
    @classmethod
    def validate_component_weights(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        if value is None:
            return None
        unknown_keys = set(value) - _VALID_COMPONENT_WEIGHT_KEYS
        if unknown_keys:
            allowed = ", ".join(sorted(_VALID_COMPONENT_WEIGHT_KEYS))
            raise ValueError(
                f"Unknown component_weights keys. Allowed keys: {allowed}."
            )
        total = 0.0
        for key, weight in value.items():
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"Weight for '{key}' must be a finite number >= 0.0.")
            total += weight
        if total <= 0.0:
            raise ValueError("Sum of component_weights must be > 0.")
        return value

    @model_validator(mode="after")
    def validate_num_results_with_details(self) -> "QueryRequest":
        """Validate that num_results doesn't exceed limit when include_details is enabled."""
        if self.include_details and self.num_results > 20:
            raise ValueError(
                "Maximum 20 results allowed when include_details=true. "
                "Reduce num_results or disable include_details."
            )
        if self.custom_formula is not None:
            from phentrieve.retrieval.aggregation import validate_custom_formula

            try:
                validate_custom_formula(self.custom_formula)
            except ValueError:
                # The original message quotes the submitted formula.
                raise ValueError(
                    "custom_formula is not valid. Use the variables label, synonyms and "
                    "definition, the functions min, max and avg, numbers and the "
                    "operators + - * /; the result must be finite for every score."
                ) from None
        return self


class ComponentScores(BaseModel):
    """Component scores for multi-vector results."""

    label: float | None = None
    synonyms: list[float] | None = None
    definition: float | None = None


class HPOResultItem(BaseModel):
    hpo_id: str
    label: str
    similarity: float | None = None  # Score from dense retriever
    definition: str | None = None  # HPO term definition (when include_details=True)
    synonyms: list[str] | None = None  # HPO term synonyms (when include_details=True)
    # Multi-vector component scores (Issue #136)
    component_scores: ComponentScores | None = (
        None  # Component scores (when multi_vector=True)
    )


class QueryResponse(BaseModel):
    query_text_received: str  # The original full text query from the user
    language_detected: str | None = None
    model_used_for_retrieval: str
    # Assertion status from query text
    query_assertion_status: str | None = None
    query_experiencer: str | None = Field(
        default=None,
        description=(
            "Whose finding the query describes: 'proband', 'family_history' or "
            "'unknown' (it names both). Null when assertion detection is off. Only "
            "for 'proband' are the results about the patient."
        ),
    )
    results: list[HPOResultItem]
