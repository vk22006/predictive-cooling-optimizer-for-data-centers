# SPDX-License-Identifier: MIT
"""Browser access policy for the FastAPI backend."""

import pytest
from starlette.testclient import TestClient

from backend.main import create_app


def preflight(origin, method="GET", headers="Content-Type"):
    return TestClient(create_app()).options("/api/health", headers={
        "Origin": origin,
        "Access-Control-Request-Method": method,
        "Access-Control-Request-Headers": headers,
    })


def test_production_origins(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    origin = "https://predictive-cooling-optimizer.vercel.app"
    assert preflight(origin).status_code == 400
    monkeypatch.setenv("CORS_ORIGINS", f"{origin}/, 'https://example.com/'")
    for allowed in (origin, "https://example.com"):
        for method in ("GET", "POST"):
            response = preflight(allowed, method)
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == allowed
            assert "access-control-allow-credentials" not in response.headers
    assert preflight("http://localhost:5173").status_code == 400
    assert preflight(origin, "DELETE").status_code == 400
    assert preflight(origin, headers="X-Custom").status_code == 400


@pytest.mark.parametrize("origin", [
    "*", "http://example.com", "https://*.example.com", "https://example.com/path",
])
def test_reject_invalid_production_configuration(monkeypatch, origin):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("CORS_ORIGINS", origin)
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        create_app()


def test_development_defaults(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    for origin in ("http://localhost:5173", "http://127.0.0.1:3000"):
        assert preflight(origin).status_code == 200
    assert preflight("https://example.com").status_code == 400
