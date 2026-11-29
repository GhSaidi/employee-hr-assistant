"""Evaluation settings. App parameters are read from the app, never copied."""

from pathlib import Path

from employee_hr_assistant.rag import direct

EVALS_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = EVALS_DIR / "datasets"

# Local MLflow store, kept inside evals/ (git-ignored) whatever the working directory.
MLFLOW_TRACKING_URI = f"sqlite:///{EVALS_DIR / 'mlflow.db'}"
MLFLOW_ARTIFACTS_DIR = EVALS_DIR / "mlartifacts"

# The answer step retrieves exactly what the app retrieves.
APP_TOP_K = direct.TOP_K
# Metrics are reported at these K
K_VALUES = tuple(sorted({1, 3, 10, APP_TOP_K}))
METRIC_DEPTH = max(K_VALUES)  # retrieve as deep as the largest reported K
