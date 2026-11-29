"""Offline RAG evaluation for the employee HR assistant.

Vendor telemetry is switched off here, before any submodule imports Ragas,
MLflow or Chroma: Python runs this file first whenever the package is used.
"""

import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["ANONYMIZED_TELEMETRY"] = "False"  # Chroma
