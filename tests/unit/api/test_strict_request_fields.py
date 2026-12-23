"""Requests with unknown fields are rejected instead of silently reinterpreted."""

import pytest
from pydantic import ValidationError

from api.schemas.disease_ranking_schemas import DiseaseRankingRequestAPI, ProfileTermAPI
from api.schemas.query_schemas import QueryRequest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("field", ["assertion", "assertion_status"])
def test_profile_term_accepts_both_assertion_names(field):
    term = ProfileTermAPI.model_validate({"hpo_id": "HP:0001249", field: "negated"})
    assert term.assertion == "negated"


def test_profile_term_defaults_to_affirmed_only_without_any_assertion():
    assert ProfileTermAPI(hpo_id="HP:0001249").assertion == "affirmed"


@pytest.mark.parametrize(
    "extra",
    [
        {"status": "negated"},
        {"excluded": True},
        {"assertion": "affirmed", "assertion_status": "negated"},
    ],
)
def test_profile_term_rejects_unknown_or_contradicting_assertion_fields(extra):
    with pytest.raises(ValidationError, match="Extra inputs"):
        ProfileTermAPI.model_validate({"hpo_id": "HP:0001249", **extra})


def test_ranking_and_query_requests_reject_misspelled_fields():
    with pytest.raises(ValidationError, match="Extra inputs"):
        DiseaseRankingRequestAPI.model_validate(
            {"terms": [{"hpo_id": "HP:0001249"}], "topk": 5}
        )
    with pytest.raises(ValidationError, match="Extra inputs"):
        QueryRequest.model_validate({"text": "ataxia", "num_result": 3})


def test_frontend_payloads_are_accepted():
    """The fields sent by QueryInterface, the note curator and the ranking panel."""
    QueryRequest.model_validate(
        {
            "text": "ataxia",
            "model_name": None,
            "language": None,
            "num_results": 8,
            "similarity_threshold": 0.1,
            "query_assertion_language": None,
            "detect_query_assertion": True,
            "include_details": True,
        }
    )
    DiseaseRankingRequestAPI.model_validate(
        {
            "terms": [{"hpo_id": "HP:0001249", "assertion": "negated"}],
            "level": "gene",
            "top_k": 20,
            "include_uncertain": False,
        }
    )
