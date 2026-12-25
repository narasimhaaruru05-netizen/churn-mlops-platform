from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from src.drift import detect_drift
from src.train import DATA_PATH, MODEL_NAME, load_and_clean_data, train_model

API_RELOAD_URL = os.getenv("API_RELOAD_URL", "http://127.0.0.1:8000/reload")


def promote_if_better(candidate_f1: float, min_f1: float = 0.50) -> dict[str, object]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    client = MlflowClient(tracking_uri=tracking_uri)

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        return {"promoted": False, "reason": "no_registered_versions"}

    latest = max(versions, key=lambda v: int(v.version))
    champion_f1: float | None = None

    try:
        champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champ_run = client.get_run(champ.run_id)
        champion_f1 = float(champ_run.data.metrics.get("f1", 0.0))
    except Exception:
        champion_f1 = None

    should_promote = candidate_f1 >= min_f1 and (
        champion_f1 is None or candidate_f1 >= champion_f1
    )

    if should_promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", latest.version)
        return {
            "promoted": True,
            "version": latest.version,
            "candidate_f1": candidate_f1,
            "previous_champion_f1": champion_f1,
        }

    return {
        "promoted": False,
        "version": latest.version,
        "candidate_f1": candidate_f1,
        "champion_f1": champion_f1,
    }


def notify_api_reload() -> bool:
    try:
        resp = requests.post(API_RELOAD_URL, timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def run_pipeline(simulate_drift: bool = True) -> dict[str, object]:
    df = load_and_clean_data(Path(DATA_PATH))
    reference_df = df.sample(frac=0.5, random_state=42)
    current_df = df.drop(reference_df.index).copy()

    if simulate_drift and "MonthlyCharges" in current_df.columns:
        current_df["MonthlyCharges"] = current_df["MonthlyCharges"] * 1.35

    drift_report = detect_drift(reference_df, current_df)
    metrics = train_model(run_name="challenger_run" if simulate_drift else "baseline_run")
    promotion = promote_if_better(candidate_f1=metrics["f1"])
    reloaded = notify_api_reload() if promotion.get("promoted") else False

    return {
        "drift_report": drift_report,
        "metrics": metrics,
        "promotion": promotion,
        "api_reloaded": reloaded,
    }


if __name__ == "__main__":
    summary = run_pipeline(simulate_drift=True)
    print("Pipeline summary:", summary)