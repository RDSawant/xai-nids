from pathlib import Path
import time
import pandas as pd
from fastapi.testclient import TestClient
from src.api.main import app, feature_cols

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"
    assert res.json()["model_features"] == len(feature_cols)

def test_zeroday_detection_and_latency():
    zeroday_sample = pd.read_parquet(Path("data/processed/test_zeroday.parquet") if Path("data/processed/test_zeroday.parquet").exists() else Path("data/sample/test_zeroday_sample.parquet")).iloc[0]
    payload = {"features": zeroday_sample[feature_cols].to_dict(), "threshold": 0.5}

    start = time.perf_counter()
    res = client.post("/predict", json=payload)
    latency_ms = (time.perf_counter() - start) * 1000

    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "MALICIOUS"
    assert body["risk_score_pct"] > 90.0
    assert len(body["top_drivers"]) > 0
    assert latency_ms < 50.0

def test_predict_rejects_missing_features():
    response = client.post("/predict", json={"features": {}})
    assert response.status_code == 422
    assert "Missing" in response.json()["detail"]
