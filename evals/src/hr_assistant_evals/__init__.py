"""Offline RAG evaluation for the employee HR assistant.

Environment switches are set here, before any submodule imports Ragas, MLflow or
Chroma: Python runs this file first whenever the package is used. Child processes
(the local MLflow server) inherit them.
"""

import os
from pathlib import Path

# Vendor telemetry off.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["ANONYMIZED_TELEMETRY"] = "False"  # Chroma

# Write each trace before the traced call returns. MLflow's default sends traces
# later from a background queue, so traces of the last calls are lost if the run
# ends or the server stops first (seen 2026-12-04).
os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
# MLflow 3.18 logs a hint pointing to a skill file shipped inside its package.
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

# tiktoken's encoding files (Ragas counts tokens with o200k_base) are cached in the
# project instead of the system temp folder, which cleanups empty. tiktoken itself
# uses a cached file only if it matches the SHA-256 pinned in its code, and
# otherwise downloads it once and checks it. Git-ignored.
EVALS_DIR = Path(__file__).resolve().parents[2]
TIKTOKEN_CACHE_DIR = EVALS_DIR / ".tiktoken_cache"
os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_CACHE_DIR)
