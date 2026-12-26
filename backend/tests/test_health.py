# SPDX-License-Identifier: MIT
"""Tests for GET /api/health."""

import pytest
from fastapi.testclient import TestClient

from core import model_loader


def test_health_success(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"
    assert data["core_available"] is True
    assert data["models_loaded"] is True
    assert data["models"]["energy_model"] is True
    assert data["models"]["temperature_model"] is True


@pytest.mark.parametrize("artifact", ["ENERGY_MODEL_PKL", "TEMP_MODEL_PKL", "FEATURE_LIST_PKL"])
def test_missing_artifact_returns_unavailable(client, monkeypatch, tmp_path, artifact):
    # Simulate a cold start without disturbing the session's cached models.
    monkeypatch.setattr(model_loader.ModelStore, "_instance", None)
    monkeypatch.setattr(model_loader, artifact, tmp_path / "missing.pkl")

    response = client.get("/api/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["models_loaded"] is False
    assert data["models"] == {"energy_model": False, "temperature_model": False}
