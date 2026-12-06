"""Characterization tests for api/main.py.

Tests app creation, router mounting, CORS config, and root endpoint.
Must pass before AND after factory/lifespan refactoring.
"""

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit


@pytest.fixture
def client():
    """Create test client with lifespan context manager.

    Uses create_app() rather than the module-level singleton so this
    actually exercises the factory pattern. Using the context manager
    ensures lifespan startup/shutdown events fire, per FastAPI testing
    docs: https://fastapi.tiangolo.com/advanced/testing-events/
    """
    from api.main import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestAppStructure:
    def test_app_has_title(self, client):
        assert client.app.title == "Phentrieve API"

    def test_app_has_lifespan(self, client):
        assert client.app.router.lifespan_context is not None


class TestRootEndpoint:
    def test_root_returns_api_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["api"] == "Phentrieve API"
        assert "version" in data
        assert "endpoints" in data

    def test_root_lists_expected_endpoint_categories(self, client):
        response = client.get("/")
        data = response.json()
        endpoints = data["endpoints"]
        assert "HPO Term Query" in endpoints
        assert "Text Processing" in endpoints
        assert "HPO Term Similarity" in endpoints
        assert "Health Check" in endpoints

    def test_root_documentation_links_point_to_v1_prefix(self, client):
        response = client.get("/")
        doc_paths = [
            ep["path"]
            for ep in response.json()["endpoints"]["Documentation"]["endpoints"]
        ]
        assert doc_paths == ["/api/v1/docs", "/api/v1/redoc"]


class TestRouterMounting:
    def test_health_endpoint_exists(self, client):
        response = client.get("/api/v1/health/")
        # Should return 200 (health check doesn't depend on models)
        assert response.status_code == 200

    def test_docs_endpoint_exists(self, client):
        # Docs are served under the API prefix (behind the reverse proxy), not at
        # the app root — assert against the app's configured docs_url, not a path.
        response = client.get(client.app.docs_url)
        assert response.status_code == 200


class TestAppVersion:
    """Tests for version information in the API."""

    def test_root_version_is_string(self, client):
        """Version field should be a non-empty string."""
        response = client.get("/")
        data = response.json()
        assert isinstance(data["version"], str)
        assert len(data["version"]) > 0

    def test_root_has_description(self, client):
        """Root endpoint should include a description."""
        response = client.get("/")
        data = response.json()
        assert "description" in data
        assert "HPO" in data["description"]


class TestProductionAuthStartupChecks:
    @pytest.fixture
    def prod_auth(self, monkeypatch, tmp_path):
        import api.config as api_config

        monkeypatch.setattr(api_config, "PHENTRIEVE_ENV", "production")
        monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_ENABLED", True)
        monkeypatch.setattr(api_config, "PHENTRIEVE_AUTH_JWT_SECRET", "s" * 32)
        monkeypatch.setattr(api_config, "PHENTRIEVE_EMAIL_BACKEND", "smtp")
        monkeypatch.setattr(api_config, "PHENTRIEVE_SMTP_HOST", "smtp.example.com")
        monkeypatch.setattr(
            api_config, "PHENTRIEVE_AUTH_DB_PATH", str(tmp_path / "users.db")
        )
        return api_config

    @pytest.mark.parametrize("secret", ["", "s" * 31])
    def test_refuses_short_jwt_secret(self, prod_auth, monkeypatch, secret):
        from api.main import create_app

        monkeypatch.setattr(prod_auth, "PHENTRIEVE_AUTH_JWT_SECRET", secret)
        with pytest.raises(RuntimeError, match="PHENTRIEVE_AUTH_JWT_SECRET"):
            create_app()

    def test_refuses_console_email_backend(self, prod_auth, monkeypatch):
        from api.main import create_app

        monkeypatch.setattr(prod_auth, "PHENTRIEVE_EMAIL_BACKEND", "console")
        with pytest.raises(RuntimeError, match="PHENTRIEVE_EMAIL_BACKEND=smtp"):
            create_app()

    def test_starts_with_strong_secret_and_smtp(self, prod_auth):
        from api.main import create_app

        create_app()

    def test_auth_disabled_production_starts_with_defaults(
        self, prod_auth, monkeypatch
    ):
        from api.main import create_app

        monkeypatch.setattr(prod_auth, "PHENTRIEVE_AUTH_ENABLED", False)
        monkeypatch.setattr(prod_auth, "PHENTRIEVE_AUTH_JWT_SECRET", "")
        monkeypatch.setattr(prod_auth, "PHENTRIEVE_EMAIL_BACKEND", "console")
        create_app()

    @pytest.mark.parametrize("smtp_host", ["", "   "])
    def test_refuses_empty_smtp_host(self, prod_auth, monkeypatch, smtp_host):
        from api.main import create_app

        monkeypatch.setattr(prod_auth, "PHENTRIEVE_SMTP_HOST", smtp_host)
        with pytest.raises(RuntimeError, match="PHENTRIEVE_SMTP_HOST"):
            create_app()


def test_resolve_allowed_origins_production_drops_localhost_and_preserves_cache(
    monkeypatch,
):
    import api.config as api_config

    cached_yaml_list = ["http://localhost:5734", "http://127.0.0.1:8734"]
    monkeypatch.setattr(
        api_config,
        "get_api_config_value",
        lambda key, default, nested_key=None: cached_yaml_list,
    )
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("CORS_EXTRA_ORIGINS", raising=False)
    monkeypatch.setenv("PHENTRIEVE_ENV", "production")

    assert api_config._resolve_allowed_origins() == []

    monkeypatch.setenv("CORS_EXTRA_ORIGINS", "https://phentrieve.org")
    assert api_config._resolve_allowed_origins() == ["https://phentrieve.org"]

    # Cached YAML list must never be mutated in place across calls.
    monkeypatch.setenv("PHENTRIEVE_ENV", "development")
    assert api_config._resolve_allowed_origins() == [
        "http://localhost:5734",
        "http://127.0.0.1:8734",
        "https://phentrieve.org",
    ]
    assert cached_yaml_list == ["http://localhost:5734", "http://127.0.0.1:8734"]
