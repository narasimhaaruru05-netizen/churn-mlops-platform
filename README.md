\# End-to-End Closed-Loop Churn MLOps Platform



Production-grade customer churn MLOps system built on the IBM Telco Customer Churn dataset (7,043 records), combining KS-test drift detection, MLflow model registry tracking, champion/challenger promotion, hot-reloadable FastAPI inference, Prometheus metrics, `pytest` tests, Docker/Compose, and GitHub Actions CI.



\## Architecture



\- \*\*Drift Detection (`src/drift.py`)\*\*: Two-sample Kolmogorov-Smirnov test across numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`).

\- \*\*Training \& Registry (`src/train.py`)\*\*: `scikit-learn` preprocessing + `RandomForestClassifier` pipeline, logging metrics/artifacts and registering versions in MLflow.

\- \*\*Closed-Loop Pipeline (`src/pipeline.py`)\*\*: Simulates/evaluates drift, runs challenger training, promotes `champion` alias on F1 improvement, and triggers `/reload`.

\- \*\*Serving \& Observability (`src/api.py`)\*\*: FastAPI endpoints (`/health`, `/predict`, `/reload`, `/metrics`) with Prometheus counters/histograms and zero-downtime artifact reload.



\## Verified Metrics (Latest Run)



\- \*\*F1\*\*: `0.6235`

\- \*\*Accuracy\*\*: `0.7566`

\- \*\*ROC-AUC\*\*: `0.8364`

\- \*\*Drift Check\*\*: `MonthlyCharges` flagged (`p\_value = 4.92e-193`); `tenure` and `TotalCharges` stable.



\## Quickstart



```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

set MLFLOW\_TRACKING\_URI=sqlite:///mlflow.db \&\& set PYTHONPATH=. \&\& python src\\pipeline.py

python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

