"""Evaluation settings. App parameters are read from the app, never copied."""

from dataclasses import dataclass
from decimal import Decimal

from employee_hr_assistant.rag import direct

from . import EVALS_DIR  # set in __init__.py, which needs it before any import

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
# Reasoning effort, sent with every generator and judge request and recorded in
# MLflow and in generated questions' provenance. Set, never left to OpenAI's
# default: the default is model-dependent, and on 2026-12-25 the documentation
# didn't settle it for Chat Completions (the gpt-6.1-terra page says "medium", the
# Chat Completions reference contradicts itself, the gpt-6.2-sol page states none).
# Runs before 2026-12-26 sent no effort, so their candidates carry none.
GENERATOR_REASONING_EFFORT = "medium"
JUDGE_REASONING_EFFORT = "medium"
# The app's answer step sends no effort (the app's own request, unchanged).
APP_REASONING_EFFORT = "not sent"
# Output cap per generator or judge call, hidden reasoning tokens included. It also
# bounds what a single call can cost.
MAX_COMPLETION_TOKENS = 4096
# Ragas runs requests in parallel (default 16) and repeats failed calls (default 10
# attempts, waits of up to 60 s). Fewer parallel requests bound how far a run can
# overshoot its budget; fewer attempts avoid waiting and paying again and again.
# Ragas' setting is called max_retries but counts attempts: 2 = one retry.
RAGAS_MAX_WORKERS = 4
RAGAS_MAX_ATTEMPTS = 2
RAGAS_MAX_WAIT_S = 20
# The judge (instructor) sends a call again when it can't parse the answer into the
# expected structure, appending the bad answer; each attempt is paid. Instructor's
# default is 3 retries (4 attempts); 1 retry matches RAGAS_MAX_ATTEMPTS = 2.
JUDGE_PARSE_RETRIES = 1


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
    # Input written to OpenAI's prompt cache, billed at this rate instead of the
    # input rate. None: no write price known for the model (see usage.py).
    cache_write: Decimal | None = None


def _usd(
    input: str, cached_input: str, output: str, cache_write: str | None = None
) -> Price:
    return Price(
        Decimal(input),
        Decimal(cached_input),
        Decimal(output),
        None if cache_write is None else Decimal(cache_write),
    )


# Standard-tier prices from https://developers.openai.com/api/docs/pricing.md,
# read on 2026-11-29; cache-write prices (the default "30m write" column) read on
# 2026-12-19. A model missing here stops the run instead of costing $0.
PRICES = {
    "gpt-6.1-terra": _usd(
        input="1.00", cached_input="0.05", output="5.00", cache_write="1.25"
    ),
    "gpt-6.2-sol": _usd(
        input="2.00", cached_input="0.10", output="10.00", cache_write="2.50"
    ),
    "gpt-4.1-mini": _usd(input="0.40", cached_input="0.10", output="1.60"),
    "text-embedding-3-small": _usd(input="0.02", cached_input="0.02", output="0"),
}

# OpenAI's prompt cache keeps written input for 30 minutes unless a request asks
# for longer; only that default is priced above. Longer retention costs more
# ("12h": 2.5x the input rate), so requests asking for it are refused.
PRICED_CACHE_TTLS = frozenset({"30m"})
# Writes reported for a model without a write price are counted at this multiple of
# its input rate: the highest write rate OpenAI lists, so the estimate errs high.
UNPRICED_CACHE_WRITE_MULTIPLIER = Decimal("2.5")

# Question generation. Candidates are written here for review before they become a
# dataset. The pilot builds its knowledge graph from two short policies in full, to
# measure the cost per chunk (each run logs its chunk count as the MLflow param
# "chunks"; it depends on the current index).
CANDIDATES_DIR = DATASETS_DIR / "candidates"
PILOT_SOURCES = ("paid-holidays-policy.pdf", "staff-leave-of-absence-policy.pdf")
PILOT_TESTSET_SIZE = 10

# Questions written by hand (not generated), e.g. out-of-scope and adversarial ones.
HANDWRITTEN_DIR = DATASETS_DIR / "handwritten"

# Each judged run's full results, one JSON line per question (git-ignored). Written
# before anything is logged to MLflow, so a logging failure can't lose paid results.
RESULTS_DIR = EVALS_DIR / "results"

# The answer step retrieves exactly what the app retrieves.
APP_TOP_K = direct.TOP_K
# Metrics are reported at these K
K_VALUES = tuple(sorted({1, 3, 10, APP_TOP_K}))
METRIC_DEPTH = max(K_VALUES)  # retrieve as deep as the largest reported K

# Shown with every latency figure, so it can't be read as the deployed app's latency.
LATENCY_LABEL = "measured locally (this machine -> OpenAI), not production"
