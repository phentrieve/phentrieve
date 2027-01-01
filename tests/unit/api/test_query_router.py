"""Unit tests for query router helper functions."""

import pytest

from api.routers.query_router import (
    _resolve_query_language,
)

pytestmark = pytest.mark.unit


class TestResolveQueryLanguage:
    """Test _resolve_query_language helper function."""

    def test_returns_provided_language_when_specified(self, mocker):
        """Test returns provided language without detection."""
        # Arrange
        mock_detect = mocker.patch("api.routers.query_router.detect_language")

        # Act
        result = _resolve_query_language(
            text="Patient has seizures",
            language="de",
            default_language="en",
        )

        # Assert
        assert result == "de"
        mock_detect.assert_not_called()  # Should not detect if provided

    def test_auto_detects_language_when_not_provided(self, mocker):
        """Test auto-detects language when not specified."""
        # Arrange
        mock_detect = mocker.patch(
            "api.routers.query_router.detect_language",
            return_value="fr",
        )

        # Act
        result = _resolve_query_language(
            text="Le patient a des crises",
            language=None,
            default_language="en",
        )

        # Assert
        assert result == "fr"
        mock_detect.assert_called_once_with(
            "Le patient a des crises", default_lang="en"
        )

    def test_falls_back_to_default_on_detection_error(self, mocker):
        """Test falls back to default language if detection fails."""
        # Arrange
        mock_detect = mocker.patch(
            "api.routers.query_router.detect_language",
            side_effect=Exception("Detection failed"),
        )

        # Act
        result = _resolve_query_language(
            text="Some text",
            language=None,
            default_language="en",
        )

        # Assert
        assert result == "en"
        mock_detect.assert_called_once()

    def test_uses_custom_default_language(self, mocker):
        """Test uses custom default language on detection failure."""
        # Arrange
        mocker.patch(
            "api.routers.query_router.detect_language",
            side_effect=Exception("Failed"),
        )

        # Act
        result = _resolve_query_language(
            text="Text",
            language=None,
            default_language="de",
        )

        # Assert
        assert result == "de"


class TestQueryRequestValidation:
    """Test QueryRequest schema validation."""

    def test_allows_num_results_below_limit_with_details(self):
        """Test that num_results <= 20 is allowed when include_details=True."""
        from api.schemas.query_schemas import QueryRequest

        # Should not raise
        request = QueryRequest(
            text="test query",
            num_results=20,
            include_details=True,
        )
        assert request.num_results == 20
        assert request.include_details is True

    def test_allows_high_num_results_without_details(self):
        """Test that num_results > 20 is allowed when include_details=False."""
        from api.schemas.query_schemas import QueryRequest

        # Should not raise (within le=50 constraint)
        request = QueryRequest(
            text="test query",
            num_results=50,
            include_details=False,
        )
        assert request.num_results == 50
        assert request.include_details is False

    def test_rejects_high_num_results_with_details(self):
        """Test that num_results > 20 raises error when include_details=True."""
        from pydantic import ValidationError

        from api.schemas.query_schemas import QueryRequest

        # Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(
                text="test query",
                num_results=50,
                include_details=True,
            )

        # Verify error message is clear
        error = str(exc_info.value)
        assert "Maximum 20 results allowed when include_details=true" in error
        assert "50" not in error  # submitted values are not echoed

    def test_error_message_provides_guidance(self):
        """Test that error message provides actionable guidance."""
        from pydantic import ValidationError

        from api.schemas.query_schemas import QueryRequest

        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(
                text="test query",
                num_results=25,
                include_details=True,
            )

        error = str(exc_info.value)
        assert "Reduce num_results or disable include_details" in error


def test_query_router_passes_timeout_and_maps_timeout_to_504(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from fastapi.testclient import TestClient

    from api.main import create_app

    captured_timeout: dict[str, float | None] = {}
    fake_retriever = MagicMock()
    fake_retriever.model_name = "FremyCompany/BioLORD-2023-M"

    async def fake_run_inference(fn, *, timeout_seconds=None, **_kwargs):
        captured_timeout["value"] = timeout_seconds
        raise TimeoutError("inference timed out")

    monkeypatch.setattr(
        "api.routers.query_router.get_retriever_for_request",
        AsyncMock(return_value=fake_retriever),
    )
    monkeypatch.setattr(
        "api.routers.query_router.run_inference_in_thread",
        fake_run_inference,
    )

    with TestClient(create_app(), raise_server_exceptions=False) as client:
        short_resp = client.post(
            "/api/v1/query/",
            json={"text": "patient has seizures", "language": "en"},
        )
        assert short_resp.status_code == 504
        assert captured_timeout["value"] == 30.0

        long_resp = client.post(
            "/api/v1/query/",
            json={"text": "a" * 600, "language": "en"},
        )
        assert long_resp.status_code == 504
        assert captured_timeout["value"] == 60.0
