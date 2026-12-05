"""Pilot runs, to measure real token usage and cost before full runs.

Run from the repository root (the app reads its paths from there):
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv \
        uv run --locked --project evals python -m hr_assistant_evals.pilot check
(`env -u VIRTUAL_ENV` keeps an activated backend venv from confusing uv.)

Commands:
    check   one small call per model: confirms the model settings are accepted
            and records what each call costs (well under $0.05 in total).
    ui      runs the local MLflow server to browse results, until Ctrl+C.

Each run starts its own local MLflow server (127.0.0.1 only) and stops it at the end.
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation

import mlflow
from langchain_core.prompt_values import StringPromptValue
from openai import AuthenticationError
from pydantic import BaseModel

from .clients import (
    MissingApiKeyError,
    evals_api_key,
    generator_llm,
    judge_embeddings,
    judge_llm,
)
from .settings import (
    EMBEDDING_MODEL,
    EVALS_API_KEY_VARIABLE,
    GENERATOR_MODEL,
    JUDGE_MODEL,
    MAX_COMPLETION_TOKENS,
    MLFLOW_UI_PORT,
    PRICES,
)
from .tracking import mlflow_server, start_tracking
from .usage import BudgetExceededError, UsageTracker, find_cause

AUTHENTICATION_FAILED = f"failed: authentication failed (check {EVALS_API_KEY_VARIABLE} and its permissions)"


class _Ping(BaseModel):
    ok: bool


def _failure(error: Exception) -> str:
    if find_cause(error, AuthenticationError) is not None:
        # Generic on purpose: OpenAI's message may quote part of the key.
        return AUTHENTICATION_FAILED
    return f"failed: {type(error).__name__}: {error}"[:500]


async def run_check(tracker: UsageTracker, api_key: str) -> dict[str, str]:
    """One call per model; returns 'ok' or the error per model. Never cached."""
    checks: dict[str, Callable[[], Awaitable[object]]] = {
        JUDGE_MODEL: lambda: judge_llm(
            tracker, use_cache=False, api_key=api_key
        ).agenerate('Reply with the JSON object {"ok": true}.', _Ping),
        GENERATOR_MODEL: lambda: generator_llm(
            tracker, use_cache=False, api_key=api_key
        ).agenerate_text(StringPromptValue(text="Reply with the single word: ok")),
        EMBEDDING_MODEL: lambda: judge_embeddings(tracker, api_key=api_key).aembed_text(
            "ok"
        ),
    }
    results: dict[str, str] = {}
    for model, check in checks.items():
        try:
            await check()
            results[model] = "ok"
        except Exception as error:
            budget = find_cause(error, BudgetExceededError)
            if budget is error:
                raise  # fail closed: the budget stops the whole check
            if budget is not None:
                # Wrapped by a library: raise our error, with the wrapper as cause.
                raise BudgetExceededError(str(budget)) from error
            results[model] = _failure(error)  # report every model, even if one fails
    return results


def budget_usd(text: str) -> Decimal:
    """`--budget` as an exact decimal; refuses text, NaN, infinity and negatives."""
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError(f"must be a dollar amount >= 0: {text!r}")
    return value


def serve_ui(port: int) -> int:
    with mlflow_server(port=port) as server:
        print(f"MLflow UI: {server.uri}  (Ctrl+C to stop)")
        try:
            server.process.wait()
        except KeyboardInterrupt:
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hr_assistant_evals.pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="one small call per model")
    check.add_argument(
        "--budget", type=budget_usd, default=Decimal("0.05"), help="USD, default 0.05"
    )
    ui = commands.add_parser("ui", help="browse results in the MLflow UI")
    ui.add_argument("--port", type=int, default=MLFLOW_UI_PORT)
    args = parser.parse_args(argv)

    if args.command == "ui":
        return serve_ui(args.port)

    try:
        api_key = evals_api_key()  # before anything starts: no key, no run
    except MissingApiKeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    tracker = UsageTracker(PRICES, budget_usd=args.budget)
    with mlflow_server() as server:
        start_tracking(server.uri)  # before any client exists, so calls are traced
        with mlflow.start_run(run_name="pilot-check"):
            mlflow.log_params(
                {
                    "judge_model": JUDGE_MODEL,
                    "generator_model": GENERATOR_MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "budget_usd": str(args.budget),
                }
            )
            results = asyncio.run(run_check(tracker, api_key))
            mlflow.log_dict(results, "check_results.json")
            mlflow.log_metrics(tracker.summary())

    for model, result in results.items():
        print(f"{model}: {result}")
    print("Usage (exact; also logged in MLflow):")
    for line in tracker.report_lines():
        print(f"  {line}")
    return 0 if all(result == "ok" for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
