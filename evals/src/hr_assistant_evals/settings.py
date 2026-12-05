"""Evaluation settings. App parameters are read from the app, never copied."""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from employee_hr_assistant.rag import direct

EVALS_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = EVALS_DIR / "datasets"

# The evals' own OpenAI key (git-ignored file; see evals/.env.example). It is not the
# app's OPENAI_API_KEY: the app's key lacks Chat Completions, which the judge and the
# generator need, and the deployed app's key must not be used for evals.
EVALS_ENV_FILE = EVALS_DIR / ".env"
EVALS_API_KEY_VARIABLE = "EVALS_OPENAI_API_KEY"

# Local MLflow store inside evals/ (git-ignored), served by a local MLflow server
# started from MLFLOW_STORE_DIR. The names are relative to that folder, and in server
# mode MLflow stores only server-relative addresses (mlflow-artifacts:/...), so the
# store keeps working when the project moves (checked 2026-12-04).
MLFLOW_STORE_DIR = EVALS_DIR
MLFLOW_DB_NAME = "mlflow.db"
MLFLOW_ARTIFACTS_NAME = "mlartifacts"
MLFLOW_HOST = "127.0.0.1"  # local only, never all interfaces
MLFLOW_UI_PORT = 5050  # for the `ui` command; runs pick a free port
MLFLOW_EXPERIMENT = "hr-assistant-evals"

# Ragas' cache of model responses (git-ignored). Its cache key covers only the prompt
# and the call's arguments, so clients.cache_for picks a folder per model and per
# fingerprint of everything else that shapes the answers (request settings, library
# versions): a response can't leak across models or settings.
RAGAS_CACHE_DIR = EVALS_DIR / ".ragas_cache"

# Models. The app's models are read from the app. Generator and judge differ from
# the app and from each other; the judge is the stronger one.
APP_MODEL = direct.ANSWER_MODEL
EMBEDDING_MODEL = direct.EMBEDDING_MODEL
GENERATOR_MODEL = "gpt-6.1-terra"
JUDGE_MODEL = "gpt-6.2-sol"
# Output cap per generator or judge call, hidden reasoning tokens included. It also
# bounds what a single call can cost.
MAX_COMPLETION_TOKENS = 4096
# Ragas runs requests in parallel (default 16) and retries failures (default 10).
# Fewer parallel requests bound how far a run can overshoot its budget; fewer
# retries avoid paying again and again for an answer that can't be parsed.
RAGAS_MAX_WORKERS = 4
RAGAS_MAX_RETRIES = 2


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens, as exact decimals.

    Money is never a float: floats are binary, so values like 0.05 carry rounding
    noise (3 tokens at $0.05 per 1M gave 1.5000000000000002e-07). Prices are written
    as text, Decimal("0.05"), because Decimal(0.05) would copy the float's noise.
    """

    input: Decimal
    cached_input: Decimal
    output: Decimal


def _usd(input: str, cached_input: str, output: str) -> Price:
    return Price(Decimal(input), Decimal(cached_input), Decimal(output))


# Standard-tier prices from https://developers.openai.com/api/docs/pricing.md,
# read on 2026-11-29. A model missing here stops the run instead of costing $0.
PRICES = {
    "gpt-6.1-terra": _usd(input="1.00", cached_input="0.05", output="5.00"),
    "gpt-6.2-sol": _usd(input="2.00", cached_input="0.10", output="10.00"),
    "gpt-4.1-mini": _usd(input="0.40", cached_input="0.10", output="1.60"),
    "text-embedding-3-small": _usd(input="0.02", cached_input="0.02", output="0"),
}

# The answer step retrieves exactly what the app retrieves.
APP_TOP_K = direct.TOP_K
# Metrics are reported at these K
K_VALUES = tuple(sorted({1, 3, 10, APP_TOP_K}))
METRIC_DEPTH = max(K_VALUES)  # retrieve as deep as the largest reported K
