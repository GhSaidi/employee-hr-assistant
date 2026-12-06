"""Pilot runs, to measure real token usage and cost before full runs.

Run from the repository root (the app reads its paths from there):
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv \
        uv run --locked --project evals python -m hr_assistant_evals.pilot check
(`env -u VIRTUAL_ENV` keeps an activated backend venv from confusing uv.)

Commands:
    check     one small call per model: confirms the model settings are accepted
              and records what each call costs (well under $0.05 in total).
    generate  candidate questions from a few PDFs (--budget required), to measure
              the cost per chunk and per question; writes evals/datasets/candidates/.
    ui        runs the local MLflow server to browse results, until Ctrl+C.

Each run starts its own local MLflow server (127.0.0.1 only) and stops it at the end.
"""

import argparse
import asyncio
import json
import sys
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import mlflow
from langchain_core.prompt_values import StringPromptValue
from openai import AuthenticationError
from pydantic import BaseModel

from .clients import (
    MissingApiKeyError,
    evals_api_key,
    generator_embeddings,
    generator_llm,
    judge_embeddings,
    judge_llm,
)
from .generation import (
    Chunk,
    GenerationResult,
    prepare_tokenizer,
    read_index_chunks,
    run_generation,
    select_chunks,
)
from .run_context import IdentityError, require_identity
from .settings import (
    CANDIDATES_DIR,
    EMBEDDING_MODEL,
    EVALS_API_KEY_VARIABLE,
    GENERATOR_MODEL,
    JUDGE_MODEL,
    MAX_COMPLETION_TOKENS,
    MLFLOW_UI_PORT,
    PILOT_SOURCES,
    PILOT_TESTSET_SIZE,
    PRICES,
    RAGAS_MAX_ATTEMPTS,
    RAGAS_MAX_WORKERS,
)
from .tracking import mlflow_server, start_tracking
from .usage import BudgetExceededError, PhaseUsage, UsageTracker, find_cause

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


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {text!r}")
    return value


def phase_metrics(name: str, phase: PhaseUsage, count: int) -> dict[str, float]:
    """A phase's requests, cost, cost per item (chunk or question), tokens per model.

    Tokens per model show which models a phase really called: on a rerun with the
    same chunks, a graph phase without generator tokens means the cache served them.
    """
    metrics = {
        f"{name}.requests": float(phase.requests),
        f"{name}.cost_usd": float(phase.cost_usd),
    }
    if count:
        metrics[f"{name}.cost_per_item_usd"] = float(phase.cost_usd / count)
    for model, usage in phase.usage_by_model.items():
        metrics[f"{name}.{model}.input_tokens"] = usage.input_tokens
        metrics[f"{name}.{model}.cached_input_tokens"] = usage.cached_input_tokens
        metrics[f"{name}.{model}.output_tokens"] = usage.output_tokens
    return metrics


def write_jsonl(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:  # "x": never overwrite a file
        file.writelines(f"{line}\n" for line in lines)


def save_generation(
    result: GenerationResult, output_dir: Path, label: str
) -> list[Path]:
    """Candidates (and rejected samples, if any) as JSONL files; returns their paths."""
    paths = [output_dir / f"{label}.jsonl"]
    write_jsonl(paths[0], (sample.model_dump_json() for sample in result.candidates))
    if result.rejected:
        paths.append(output_dir / f"{label}.rejected.jsonl")
        write_jsonl(paths[1], (json.dumps(row) for row in result.rejected))
    return paths


def generation_report(result: GenerationResult, chunk_count: int) -> list[str]:
    """Exact costs per phase for the terminal, with each model a phase called."""
    lines: list[str] = []
    phases = [("knowledge graph", result.graph_usage, chunk_count, "chunk")]
    if result.question_usage is not None:
        phases.append(
            ("questions", result.question_usage, result.generated, "question")
        )
    for name, phase, count, unit in phases:
        per_item = f", ${phase.cost_usd / count:f} per {unit}" if count else ""
        lines.append(
            f"{name}: {count} {unit}s, {phase.requests} requests, "
            f"${phase.cost_usd:f}{per_item}"
        )
        lines.extend(
            f"  {model}: {usage.input_tokens} input ({usage.cached_input_tokens} "
            f"cached), {usage.output_tokens} output tokens"
            for model, usage in phase.usage_by_model.items()
        )
    if result.question_usage is None:
        lines.append("questions: skipped (--graph-only)")
        return lines
    lines.append(
        f"candidates: {len(result.candidates)} accepted, "
        f"{len(result.rejected)} rejected"
    )
    lines.extend(generator_lines(result))
    return lines


def generator_lines(result: GenerationResult) -> list[str]:
    """Planned, generated and accepted questions per Ragas generator."""
    planned_total = sum(result.planned.values())
    generated, accepted = result.generated_by(), result.accepted_by()
    lines = [
        f"questions by generator: {result.requested} requested, Ragas planned "
        f"{planned_total} (rounded up per generator), {result.generated} generated"
    ]
    for name in sorted(result.planned.keys() | generated.keys()):
        lines.append(
            f"  {name}: planned {result.planned.get(name, 0)}, generated "
            f"{generated.get(name, 0)}, accepted {accepted.get(name, 0)}"
        )
    return lines


def generator_summary(result: GenerationResult) -> dict[str, object]:
    """Per-generator counts and which generator made each sample (MLflow artifact)."""
    return {
        "requested": result.requested,
        "planned": dict(result.planned),
        "generated": result.generated_by(),
        "accepted": result.accepted_by(),
        "generator_of": dict(result.generator_of),
    }


def generator_metrics(result: GenerationResult) -> dict[str, float]:
    metrics: dict[str, float] = {
        "questions.requested": result.requested,
        "questions.planned": sum(result.planned.values()),
        "questions.generated": result.generated,
    }
    for kind, counts in (
        ("planned", result.planned),
        ("generated", result.generated_by()),
        ("accepted", result.accepted_by()),
    ):
        for name, count in counts.items():
            metrics[f"questions.{name}.{kind}"] = count
    return metrics


def run_generate(
    tracker: UsageTracker,
    api_key: str,
    chunks: Sequence[Chunk],
    size: int,
    graph_only: bool,
) -> GenerationResult:
    llm = generator_llm(tracker, api_key=api_key)
    embeddings = generator_embeddings(tracker, api_key=api_key)
    return run_generation(chunks, llm, embeddings, tracker, size, graph_only)


def generate(args: argparse.Namespace, api_key: str) -> int:
    # Free steps that can fail come first, before any paid request.
    prepare_tokenizer()
    chunks = select_chunks(read_index_chunks(), args.source)
    label = f"pilot-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    tracker = UsageTracker(PRICES, budget_usd=args.budget)
    with mlflow_server() as server:
        start_tracking(server.uri)  # before any client exists, so calls are traced
        run_name = "pilot-graph-only" if args.graph_only else "pilot-generate"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "generator_model": GENERATOR_MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "ragas_max_workers": RAGAS_MAX_WORKERS,
                    "ragas_max_attempts": RAGAS_MAX_ATTEMPTS,
                    "budget_usd": str(args.budget),
                    "sources": ", ".join(sorted(args.source)),
                    "chunks": len(chunks),
                    "testset_size": args.size,
                    "graph_only": args.graph_only,
                    "output_label": label,
                }
            )
            try:
                result = run_generate(
                    tracker, api_key, chunks, args.size, args.graph_only
                )
            except Exception as error:
                mlflow.log_metrics(tracker.summary())  # what was spent before stopping
                budget = find_cause(error, BudgetExceededError)
                if budget is None:
                    raise
                print(f"stopped: {budget}", file=sys.stderr)
                for line in tracker.report_lines():
                    print(f"  {line}")
                return 1
            mlflow.log_metrics(tracker.summary())
            mlflow.log_metrics(phase_metrics("graph", result.graph_usage, len(chunks)))
            paths: list[Path] = []
            if result.question_usage is not None:
                mlflow.log_metrics(
                    phase_metrics("questions", result.question_usage, result.generated)
                )
                mlflow.log_metrics(
                    {
                        "candidates.accepted": len(result.candidates),
                        "candidates.rejected": len(result.rejected),
                    }
                )
                mlflow.log_metrics(generator_metrics(result))
                mlflow.log_dict(generator_summary(result), "question_generators.json")
                paths = save_generation(result, CANDIDATES_DIR, label)
                for path in paths:
                    mlflow.log_artifact(str(path))
            with tempfile.TemporaryDirectory() as folder:
                graph_path = Path(folder) / "knowledge_graph.json"
                result.graph.save(graph_path)
                mlflow.log_artifact(str(graph_path))

    for line in generation_report(result, len(chunks)):
        print(line)
    for path in paths:
        print(f"written: {path}")
    print("Usage (exact; also logged in MLflow):")
    for line in tracker.report_lines():
        print(f"  {line}")
    return 0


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
    gen = commands.add_parser("generate", help="candidate questions from a few PDFs")
    gen.add_argument("--budget", type=budget_usd, required=True, help="USD")
    gen.add_argument("--size", type=positive_int, default=PILOT_TESTSET_SIZE)
    gen.add_argument(
        "--graph-only",
        action="store_true",
        help="stop after the knowledge graph (e.g. to check that the cache is used)",
    )
    gen.add_argument(
        "--source",
        action="append",
        help=f"PDF file name, repeatable (default: {', '.join(PILOT_SOURCES)})",
    )
    ui = commands.add_parser("ui", help="browse results in the MLflow UI")
    ui.add_argument("--port", type=int, default=MLFLOW_UI_PORT)
    args = parser.parse_args(argv)

    if args.command == "ui":
        return serve_ui(args.port)

    try:
        api_key = evals_api_key()  # before anything starts: no key, no run
        require_identity()  # runs and traces must record the git user, not the OS account
    except (MissingApiKeyError, IdentityError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.command == "generate":
        args.source = args.source or list(PILOT_SOURCES)
        return generate(args, api_key)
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
