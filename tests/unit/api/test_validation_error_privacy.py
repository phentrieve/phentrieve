"""Validation errors neither echo submitted values nor crash while rendering."""

import json

import pytest
from fastapi.testclient import TestClient

import api.config as api_config
from api.main import create_app
from api.schemas.errors import public_validation_errors

pytestmark = pytest.mark.unit

SECRET = "short1"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_ENABLED", True)
    monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_JWT_SECRET", "t" * 48)
    monkeypatch.setattr(
        api_config, "PHENTRIEVE_AUTH_DB_PATH", str(tmp_path / "users.db")
    )
    return TestClient(create_app(), raise_server_exceptions=False)


def _assert_422(response) -> list[dict]:
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["error"] == "unprocessable_entity"
    for error in body["detail"]:
        assert set(error) == {"type", "loc", "msg"}
        assert error["msg"]
    return body["detail"]


@pytest.mark.parametrize(
    ("path", "field"),
    [
        ("/api/v1/query/", "text"),
        ("/api/v1/text/process", "text"),
        ("/api/v1/auth/login", "password"),
    ],
)
def test_lone_surrogate_is_a_422(client, path, field):
    response = client.post(
        path,
        content=f'{{"email": "a@ex.com", "{field}": "\\ud800 seizures"}}',
        headers={"Content-Type": "application/json"},
    )
    errors = _assert_422(response)
    assert ["body", field] in [error["loc"] for error in errors]
    assert "seizures" not in response.text


def test_lone_surrogate_in_a_field_name_is_a_422(client):
    response = client.post(
        "/api/v1/query/",
        content='{"text": "ataxia", "\\ud800": 1}',
        headers={"Content-Type": "application/json"},
    )
    _assert_422(response)


def test_undecodable_body_with_a_text_content_type_is_a_422(client):
    response = client.post(
        "/api/v1/query/",
        content=b"\xff\xfe\x80 seizures",
        headers={"Content-Type": "text/plain"},
    )
    _assert_422(response)
    assert "seizures" not in response.text


@pytest.mark.parametrize(
    ("path", "body", "secret"),
    [
        ("auth/register", {"email": "a@ex.com", "password": SECRET}, SECRET),
        ("auth/register", {"email": "Jane Doe <x", "password": "Abcdefgh123"}, "Jane"),
        ("auth/register", {"email": "a@b!.com", "password": "Abcdefgh123"}, "!"),
        ("query/", {"text": "Jane Doe has ataxia", "num_results": 999}, "Jane"),
        ("query/", {"text": "x", "custom_formula": "Jane(label)"}, "Jane"),
        ("query/", {"text": "x", "component_weights": {"Jane": 1.0}}, "Jane"),
        ("text/process", {"text": "x", "chunking_strategy": "Jane Doe"}, "Jane"),
        ("text/process", {"text": 5, "extraction_backend": "Jane"}, "Jane"),
        (
            "phenopackets/export",
            {"case_id": "c", "subject": {"dateOfBirth": "Jane Doe"}},
            "Jane",
        ),
    ],
)
def test_submitted_values_are_not_echoed(client, path, body, secret):
    response = client.post(f"/api/v1/{path}", json=body)
    if response.status_code == 404:
        pytest.fail(f"unknown route {path}")
    _assert_422(response)
    assert secret not in response.text


def test_errors_still_name_the_field_and_the_constraint(client):
    errors = _assert_422(
        client.post("/api/v1/query/", json={"text": "x", "num_results": 999})
    )
    assert errors[0]["loc"] == ["body", "num_results"]
    assert "less than or equal to 50" in errors[0]["msg"]
    errors = _assert_422(
        client.post(
            "/api/v1/text/process", json={"text": "x", "chunking_strategy": "nope"}
        )
    )
    assert "Allowed values: " in errors[0]["msg"]


def test_a_custom_validator_that_quotes_its_input_is_redacted():
    [error] = public_validation_errors(
        [
            {
                "type": "value_error",
                "loc": ("body", 3, "k" * 500),
                "msg": "Value error, bad value 'Jane Doe'",
                "input": "Jane Doe",
                "ctx": {"error": ValueError("Jane Doe")},
            }
        ]
    )
    assert "Jane" not in json.dumps(error)
    assert error["loc"][:2] == ["body", 3]
    assert len(error["loc"][2]) == 100


@pytest.mark.parametrize(
    "date_of_birth", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-05:00"]
)
def test_date_of_birth_outside_the_utc_range_is_rejected(date_of_birth):
    from pydantic import ValidationError

    from api.schemas.phenopacket_schemas import ExportSubjectRequest

    with pytest.raises(ValidationError, match="valid ISO 8601"):
        ExportSubjectRequest(date_of_birth=date_of_birth)
    # The same instants without an overflowing offset stay valid.
    assert ExportSubjectRequest(date_of_birth=date_of_birth[:19]).date_of_birth


def test_value_error_from_retrieval_does_not_quote_the_query(client, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    monkeypatch.setattr(
        "api.routers.query_router.get_dense_retriever_dependency",
        AsyncMock(return_value=MagicMock(model_name="m")),
    )

    def quoting(**kwargs):
        raise ValueError(f"cannot handle {kwargs['text']!r}")

    monkeypatch.setattr(
        "api.routers.query_router.execute_hpo_retrieval_for_api", quoting
    )
    response = client.post(
        "/api/v1/query/", json={"text": "Jane Doe", "language": "en"}
    )
    assert response.status_code == 422
    assert "Jane" not in response.text
