import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import MODEL_PATH, RAW_FEATURES
from src.serving import app as app_module


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app) as c:
        yield c


def test_health(client, record):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_contract(client, record):
    r = client.post("/predict", json=record)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["dropout_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"} and body["source"] == "model"
    assert "X-Request-ID" in r.headers


def test_training_serving_parity(client, record):
    """API output must equal the serialized pipeline applied directly (no skew)."""
    direct = joblib.load(MODEL_PATH).predict_proba(pd.DataFrame([record])[RAW_FEATURES])[0, 1]
    api = client.post("/predict", json=record).json()["dropout_probability"]
    assert abs(api - round(direct, 4)) < 1e-9


def test_malformed_payload_structured_422(client, record):
    r = client.post("/predict", json={**record, "age_at_enrollment": "x"})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error" and r.json()["request_id"]


def test_fallback_when_model_fails(client, record):
    svc = app_module.STATE["service"]
    real = svc.model

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    svc.model = Broken()
    try:
        r = client.post("/predict", json=record)
        assert r.status_code == 200 and r.json()["source"] == "fallback_heuristic"
    finally:
        svc.model = real
