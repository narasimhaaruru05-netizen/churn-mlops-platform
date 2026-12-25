import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.drift import detect_drift
from src.train import build_pipeline, load_and_clean_data


def test_detect_drift_flags_shifted_charges():
    ref = pd.DataFrame({"tenure": [10, 20, 30, 40, 50], "MonthlyCharges": [50.0] * 5, "TotalCharges": [500.0] * 5})
    cur = pd.DataFrame({"tenure": [10, 20, 30, 40, 50], "MonthlyCharges": [120.0] * 5, "TotalCharges": [1200.0] * 5})
    report = detect_drift(ref, cur)
    assert report["drift_detected"] is True
    assert "MonthlyCharges" in report["drifted_features"]


def test_load_and_build_pipeline_shapes():
    df = load_and_clean_data()
    assert len(df) > 5000
    pipe = build_pipeline(df)
    features = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]
    X = df[features].head(10)
    y = df["target"].head(10)
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)
    assert probs.shape == (10, 2)


def test_api_health_and_metrics_endpoints():
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert b"churn_predict_requests_total" in metrics_resp.content