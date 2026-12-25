from __future__ import annotations

import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/telco_churn.csv")
ARTIFACTS_DIR = Path("artifacts")
MODEL_NAME = "telco-churn-classifier"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
]


def load_and_clean_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Churn"]).copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["target"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    return df


def build_pipeline(df: pd.DataFrame) -> Pipeline:
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    return Pipeline([("prep", preprocessor), ("model", clf)])


def train_model(run_name: str = "baseline_run") -> dict[str, float]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("churn-mlops-platform")

    df = load_and_clean_data()
    feature_cols = [
        c for c in (NUMERIC_FEATURES + CATEGORICAL_FEATURES) if c in df.columns
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    pipeline = build_pipeline(df)

    with mlflow.start_run(run_name=run_name) as run:
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "f1": float(f1_score(y_test, preds)),
            "accuracy": float(accuracy_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }

        mlflow.log_params({"n_estimators": 200, "max_depth": 10})
        mlflow.log_metrics(metrics)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        local_model_path = ARTIFACTS_DIR / "model.joblib"
        joblib.dump(pipeline, local_model_path)

        mlflow.log_artifact(str(local_model_path), artifact_path="model")
        mlflow.log_artifact(str(local_model_path), artifact_path="sklearn_model")

        client = MlflowClient(tracking_uri=tracking_uri)
        try:
            client.get_registered_model(MODEL_NAME)
        except Exception:
            client.create_registered_model(MODEL_NAME)

        source_uri = f"{run.info.artifact_uri}/sklearn_model/model.joblib"
        client.create_model_version(
            name=MODEL_NAME,
            source=source_uri,
            run_id=run.info.run_id,
        )

    return metrics


if __name__ == "__main__":
    results = train_model()
    print("Training complete:", results)