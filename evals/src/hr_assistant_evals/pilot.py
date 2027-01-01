"""Pilot runs, to measure real token usage and cost before full runs, and the full
question generation (generate --all-sources).

Run from the repository root (the app reads its paths from there):
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv \
        uv run --locked --project evals python -m hr_assistant_evals.pilot check
(`env -u VIRTUAL_ENV` keeps an activated backend venv from confusing uv.)

Commands:
    check     one small call per model: confirms the model settings are accepted
              and records what each call costs (well under $0.05 in total).
    generate  candidate questions from a few PDFs (--budget required), to measure
              the cost per chunk and per question; with --all-sources, from every
              PDF in the index (the full set); writes evals/datasets/candidates/.
    judge     the app answers the questions of --dataset files, then the judge
              scores them (--budget required); --name names the run in MLflow.
    ui        runs the local MLflow server to browse results, until Ctrl+C.

Each run starts its own local MLflow server (127.0.0.1 only) and stops it at the end.
"""

import argparse
import asyncio
import json
import sys
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import chromadb
import mlflow
from employee_hr_assistant.rag import direct
from langchain_core.prompt_values import StringPromptValue
from mlflow.entities import AssessmentError, AssessmentSource
from pydantic import BaseModel

from .clients import (
    AUTHENTICATION_FAILED,
    MissingApiKeyError,
    app_client,
    evals_api_key,
    failure_text,
    generator_embeddings,
    generator_llm,
    judge_embeddings,
    judge_llm,
)
from .curate import kind_of
from .dataset import EvalSample, load_datasets
from .generation import (
    Chunk,
    GenerationResult,
    prepare_tokenizer,
    read_index_chunks,
    run_generation,
    select_chunks,
)
from .judging import (
    ANSWER_CORRECTNESS,
    APP_RECALL,
    CONTEXT_RECALL,
    FAITHFULNESS,
    AppAnswer,
    MetricCost,
    Outcome,
    QuestionResult,
    answer_sample,
    judge_jobs,
    judge_metrics,
    metric_costs,
    question_rows,
    result_record,
    run_jobs,
    summarize,
)
from .run_context import IdentityError, require_identity
from .settings import (
    APP_MODEL,
    APP_REASONING_EFFORT,
    APP_TOP_K,
    CANDIDATES_DIR,
    EMBEDDING_MODEL,
    GENERATOR_MODEL,
    GENERATOR_REASONING_EFFORT,
    JUDGE_MODEL,
    JUDGE_PARSE_RETRIES,
    JUDGE_REASONING_EFFORT,
    LATENCY_LABEL,
    MAX_COMPLETION_TOKENS,
    METRIC_DEPTH,
    MLFLOW_UI_PORT,
    PILOT_SOURCES,
    PILOT_TESTSET_SIZE,
    PRICES,
    RAGAS_MAX_ATTEMPTS,
    RAGAS_MAX_WORKERS,
    RESULTS_DIR,
)
from .tracking import mlflow_server, start_tracking
from .usage import (
    BudgetExceededError,
    PhaseUsage,
    UsageTracker,
    find_cause,
    reasoning_text,
    token_metrics,
)

__all__ = ["AUTHENTICATION_FAILED"]  # re-exported: what a failed authentication prints

# Smallest output cap the Responses API accepts; the app check needs a word.
APP_CHECK_MAX_OUTPUT_TOKENS = 16


class _Ping(BaseModel):
    ok: bool


async def run_check(tracker: UsageTracker, api_key: str) -> dict[str, str]:
    """One call per model; returns 'ok' or the error per model. Never cached.

    The app model is called like the app calls it (Responses API, sync client), so
    the check also confirms the evals' key may use the Responses API.
    """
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
        APP_MODEL: lambda: asyncio.to_thread(
            app_client(tracker, api_key=api_key).responses.create,
            model=APP_MODEL,
            input="Reply with the single word: ok",
            max_output_tokens=APP_CHECK_MAX_OUTPUT_TOKENS,
            store=False,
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
                # Wrapped by a library: raise BudgetExceededError, with the wrapper as cause.
                raise BudgetExceededError(str(budget)) from error
            results[model] = failure_text(
                error
            )  # report every model, even if one fails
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
        metrics.update(token_metrics(f"{name}.{model}", usage))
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
            f"cached, {usage.cache_write_tokens} written to cache), "
            f"{usage.output_tokens} output tokens{reasoning_text(usage)}"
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
    relabelled = result.relabelled()
    if relabelled:
        lines.append(
            f"  relabelled single-hop (multi-hop from one passage): {len(relabelled)}"
            f" ({', '.join(relabelled)})"
        )
    return lines


def generator_summary(result: GenerationResult) -> dict[str, object]:
    """Per-generator counts and which generator made each sample (MLflow artifact)."""
    return {
        "requested": result.requested,
        "planned": dict(result.planned),
        "generated": result.generated_by(),
        "accepted": result.accepted_by(),
        "relabelled_single_hop": result.relabelled(),
        "generator_of": dict(result.generator_of),
    }


def generator_metrics(result: GenerationResult) -> dict[str, float]:
    metrics: dict[str, float] = {
        "questions.requested": result.requested,
        "questions.planned": sum(result.planned.values()),
        "questions.generated": result.generated,
        "questions.relabelled_single_hop": len(result.relabelled()),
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


def generation_sources(
    index_chunks: Sequence[Chunk], requested: Sequence[str] | None, all_sources: bool
) -> list[str]:
    """The PDFs to generate from: every source in the index (--all-sources), the
    requested ones, or the pilot's."""
    if all_sources:
        return sorted({chunk.source for chunk in index_chunks})
    return list(requested or PILOT_SOURCES)


def generation_names(
    all_sources: bool, graph_only: bool, now: datetime
) -> tuple[str, str]:
    """Output label and MLflow run name: "full-..." for every source, else "pilot-..."."""
    scope = "full" if all_sources else "pilot"
    run_name = f"{scope}-graph-only" if graph_only else f"{scope}-generate"
    return f"{scope}-{now:%Y%m%dT%H%M%SZ}", run_name


def generate(args: argparse.Namespace, api_key: str) -> int:
    # Free steps that can fail come first, before any paid request.
    prepare_tokenizer()
    index_chunks = read_index_chunks()
    sources = generation_sources(index_chunks, args.source, args.all_sources)
    chunks = select_chunks(index_chunks, sources)
    label, run_name = generation_names(
        args.all_sources, args.graph_only, datetime.now(UTC)
    )
    tracker = UsageTracker(PRICES, budget_usd=args.budget)
    with mlflow_server() as server:
        start_tracking(server.uri)  # before any client exists, so calls are traced
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "generator_model": GENERATOR_MODEL,
                    "generator_reasoning_effort": GENERATOR_REASONING_EFFORT,
                    "embedding_model": EMBEDDING_MODEL,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "ragas_max_workers": RAGAS_MAX_WORKERS,
                    "ragas_max_attempts": RAGAS_MAX_ATTEMPTS,
                    "budget_usd": str(args.budget),
                    "sources": ", ".join(sorted(sources)),
                    "all_sources": args.all_sources,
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


@dataclass(frozen=True)
class JudgedRun:
    results: list[QuestionResult]
    trace_ids: dict[str, str]  # each question's MLflow trace (the app's answer step)
    answer_usage: PhaseUsage
    judge_usage: PhaseUsage
    # Why the run stopped early (budget, or something that can't be priced); None if
    # it finished. A stopped run keeps everything finished before the stop.
    stopped: str | None = None


def run_judged(
    tracker: UsageTracker,
    api_key: str,
    samples: Sequence[EvalSample],
    collection: chromadb.Collection,
) -> JudgedRun:
    """Phase 1, the app answers every question; phase 2, the judge scores them.

    Each question's answer step runs inside its own trace, so the app's OpenAI calls
    appear under it and its scores can be attached to it afterwards.

    A refusal by the usage tracker (budget spent, or something that can't be priced)
    doesn't raise: the run stops there and returns what was finished before, since
    it is paid for. A stop during the answers skips the judge phase.
    """
    client = app_client(tracker, api_key=api_key)
    llm = judge_llm(tracker, api_key=api_key)
    metrics = judge_metrics(llm, judge_embeddings(tracker, api_key=api_key))
    stopped: str | None = None

    start = tracker.snapshot()
    answers: list[AppAnswer] = []
    trace_ids: dict[str, str] = {}
    try:
        for sample in samples:
            with mlflow.start_span(name=f"question {sample.id}") as span:
                span.set_inputs({"id": sample.id, "question": sample.question})
                answer = answer_sample(sample, collection, client, tracker)
                span.set_outputs({"answer": answer.raw_answer})
            trace_ids[sample.id] = span.trace_id
            answers.append(answer)
    except Exception as error:
        stopped = stop_reason(error)
    answer_usage = tracker.since(start)

    start = tracker.snapshot()
    outcomes: dict[str, dict[str, Outcome]] = {}
    if stopped is None:
        jobs = judge_jobs(answers, metrics, llm)
        try:
            asyncio.run(run_jobs(jobs, RAGAS_MAX_WORKERS, outcomes))
        except Exception as error:
            stopped = stop_reason(error)
    judge_usage = tracker.since(start)

    results = [QuestionResult(a, outcomes.get(a.sample.id, {})) for a in answers]
    return JudgedRun(results, trace_ids, answer_usage, judge_usage, stopped)


def stop_reason(error: Exception) -> str:
    """The tracker's refusal behind `error`; any other error is raised again."""
    refusal = find_cause(error, BudgetExceededError)
    if refusal is None:
        raise error
    return str(refusal)


JUDGE_SOURCE = AssessmentSource(source_type="LLM_JUDGE", source_id=JUDGE_MODEL)
CODE_SOURCE = AssessmentSource(source_type="CODE", source_id="hr_assistant_evals")


def log_question_feedback(trace_id: str, result: QuestionResult) -> None:
    """Attach a question's scores (and its reference answer) to its trace."""
    for name, outcome in result.outcomes.items():
        if outcome.error is not None:
            mlflow.log_feedback(
                trace_id=trace_id,
                name=name,
                error=AssessmentError(
                    error_code="METRIC_ERROR", error_message=outcome.error
                ),
                source=JUDGE_SOURCE,
            )
        elif outcome.value is not None:  # undefined (NaN) values are left out
            mlflow.log_feedback(
                trace_id=trace_id,
                name=name,
                value=outcome.value,
                rationale=outcome.reason,
                source=JUDGE_SOURCE,
            )
    deterministic = {
        APP_RECALL: result.retrieval().get(APP_RECALL),
        "citation_validity": result.citation_validity(),
    }
    for name, value in deterministic.items():
        if value is not None:
            mlflow.log_feedback(
                trace_id=trace_id, name=name, value=value, source=CODE_SOURCE
            )
    reference = result.answer.sample.reference_answer
    if reference is not None:
        mlflow.log_expectation(
            trace_id=trace_id, name="expected_response", value=reference
        )


def metric_cost_metrics(costs: Mapping[str, MetricCost]) -> dict[str, float]:
    """Per metric: requests, cost, cost per question it ran on, tokens per model."""
    metrics: dict[str, float] = {}
    for name, cost in costs.items():
        prefix = f"judge.{name}"
        metrics[f"{prefix}.questions"] = cost.questions
        metrics[f"{prefix}.requests"] = cost.requests
        metrics[f"{prefix}.cost_usd"] = float(cost.cost_usd)
        if (per_question := cost.cost_per_question_usd) is not None:
            metrics[f"{prefix}.cost_per_question_usd"] = float(per_question)
        for model, usage in cost.usage_by_model.items():
            metrics.update(token_metrics(f"{prefix}.{model}", usage))
    return metrics


# The group table's columns: header -> key in summarize(). Two scores say whether the
# search found the right text, three what the app did with it.
GROUP_COLUMNS = {
    APP_RECALL: f"retrieval.{APP_RECALL}",
    CONTEXT_RECALL: f"{CONTEXT_RECALL}.mean",
    FAITHFULNESS: f"{FAITHFULNESS}.mean",
    ANSWER_CORRECTNESS: f"{ANSWER_CORRECTNESS}.mean",
    "false_refusal_rate": "false_refusal_rate",
}


def group_table(results: Sequence[QuestionResult]) -> list[str]:
    """The main scores per kind of answerable question (kind_of, as in the dataset's
    targets), in addition to the overall ones. "-" means no question had a value."""
    groups: dict[str, list[QuestionResult]] = {}
    for result in results:
        if result.answer.sample.answerable:
            groups.setdefault(kind_of(result.answer.sample), []).append(result)

    rows = [["group", "questions", *GROUP_COLUMNS]]
    for kind, group in sorted(groups.items()):
        summary = summarize(group)  # the same averages as for the whole run
        scores = [summary.get(key) for key in GROUP_COLUMNS.values()]
        rows.append(
            [
                kind.removesuffix("_query_synthesizer"),
                str(len(group)),
                *("-" if score is None else f"{score:.2f}" for score in scores),
            ]
        )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return [
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    ]


def judge_report(
    run: JudgedRun, summary: Mapping[str, float], costs: Mapping[str, MetricCost]
) -> list[str]:
    """The run's results for the terminal (exact costs; scores rounded for reading)."""
    questions = len(run.results)
    lines = [f"questions: {questions}"]
    for name, phase in (("answer", run.answer_usage), ("judge", run.judge_usage)):
        per_question = (
            f", ${phase.cost_usd / questions:f} per question" if questions else ""
        )
        lines.append(
            f"{name} phase: {phase.requests} requests, ${phase.cost_usd:f}{per_question}"
        )
    for name, cost in costs.items():
        per_question = cost.cost_per_question_usd
        lines.append(
            f"  {name}: {cost.questions} questions, {cost.requests} requests, "
            f"${cost.cost_usd:f}"
            + (f", ${per_question:f} per question" if per_question is not None else "")
        )
    for key in sorted(summary):
        if key.startswith("latency."):
            continue
        lines.append(f"  {key}: {summary[key]:.4g}")
    lines.append("answerable questions by group:")
    lines += [f"  {line}" for line in group_table(run.results)]
    lines.append(f"latency ({LATENCY_LABEL}):")
    for step in ("embed", "search", "generate", "total"):
        median, p95 = (summary.get(f"latency.{step}.{q}_s") for q in ("median", "p95"))
        if median is not None and p95 is not None:
            lines.append(f"  {step}: median {median:.3f} s, p95 {p95:.3f} s")
    return lines


def save_results(
    results: Sequence[QuestionResult], output_dir: Path, label: str
) -> Path:
    """The run's full results as JSONL, one line per question; never overwrites."""
    path = output_dir / f"{label}.jsonl"
    write_jsonl(path, (json.dumps(result_record(r)) for r in results))
    return path


def log_judged_run(
    run: JudgedRun,
    summary: Mapping[str, float],
    costs: Mapping[str, MetricCost],
    tracker: UsageTracker,
    results_path: Path,
) -> None:
    """Everything a judged run logs to the active MLflow run (after the paid work)."""
    questions = len(run.results)
    mlflow.log_metrics(tracker.summary())
    mlflow.log_metrics(phase_metrics("answer", run.answer_usage, questions))
    mlflow.log_metrics(phase_metrics("judge", run.judge_usage, questions))
    mlflow.log_metrics(metric_cost_metrics(costs))
    mlflow.log_metrics(dict(summary))
    mlflow.log_artifact(str(results_path))
    mlflow.log_table(question_rows(run.results), artifact_file="questions.json")
    for result in run.results:
        log_question_feedback(run.trace_ids[result.answer.sample.id], result)


def judge(args: argparse.Namespace, api_key: str) -> int:
    # Free steps that can fail come first, before any paid request.
    samples = load_datasets(args.dataset)
    collection = direct.get_indexed_collection()  # refuses a missing or stale index
    label = f"judge-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    if (RESULTS_DIR / f"{label}.jsonl").exists():
        raise FileExistsError(f"Results for {label} already exist.")
    tracker = UsageTracker(PRICES, budget_usd=args.budget)
    with mlflow_server() as server:
        start_tracking(server.uri)  # before any client exists, so calls are traced
        with mlflow.start_run(run_name=args.name):
            mlflow.log_params(
                {
                    "app_model": APP_MODEL,
                    "app_reasoning_effort": APP_REASONING_EFFORT,
                    "judge_model": JUDGE_MODEL,
                    "judge_reasoning_effort": JUDGE_REASONING_EFFORT,
                    "embedding_model": EMBEDDING_MODEL,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "judge_parse_retries": JUDGE_PARSE_RETRIES,
                    "ragas_max_workers": RAGAS_MAX_WORKERS,
                    "app_top_k": APP_TOP_K,
                    "metric_depth": METRIC_DEPTH,
                    "budget_usd": str(args.budget),
                    "datasets": ", ".join(path.name for path in args.dataset),
                    "questions": len(samples),
                    "latency_note": LATENCY_LABEL,
                    "output_label": label,
                }
            )
            try:
                run = run_judged(tracker, api_key, samples, collection)
            except Exception:
                mlflow.log_metrics(tracker.summary())  # what was spent before failing
                raise
            summary = summarize(run.results)
            costs = metric_costs(tracker, run.results)
            # The paid results go to disk first: whatever happens while logging,
            # they're kept. A stopped run's file is marked as partial.
            name = f"{label}.partial" if run.stopped else label
            results_path = save_results(run.results, RESULTS_DIR, name)
            print(f"results written: {results_path}")
            if run.stopped:
                mlflow.set_tag("stopped", run.stopped[:500])
            try:
                log_judged_run(run, summary, costs, tracker, results_path)
            except Exception:
                print(
                    f"MLflow logging failed; the results are kept in {results_path}",
                    file=sys.stderr,
                )
                raise

    for line in judge_report(run, summary, costs):
        print(line)
    print("Usage (exact; also logged in MLflow):")
    for line in tracker.report_lines():
        print(f"  {line}")
    failed = sum(
        outcome.error is not None
        for result in run.results
        for outcome in result.outcomes.values()
    )
    if failed:
        print(f"{failed} metric calls failed; see the errors column in questions.json")
    if run.stopped:
        print(
            f"stopped early: {run.stopped} Results cover only the work finished "
            "before the stop.",
            file=sys.stderr,
        )
    return 1 if failed or run.stopped else 0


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
    gen = commands.add_parser("generate", help="candidate questions from the PDFs")
    gen.add_argument("--budget", type=budget_usd, required=True, help="USD")
    gen.add_argument("--size", type=positive_int, default=PILOT_TESTSET_SIZE)
    gen.add_argument(
        "--graph-only",
        action="store_true",
        help="stop after the knowledge graph (e.g. to check that the cache is used)",
    )
    scope = gen.add_mutually_exclusive_group()
    scope.add_argument(
        "--source",
        action="append",
        help=f"PDF file name, repeatable (default: {', '.join(PILOT_SOURCES)})",
    )
    scope.add_argument(
        "--all-sources",
        action="store_true",
        help='every PDF in the index; output and run named "full-..."',
    )
    jud = commands.add_parser("judge", help="the app answers, the judge scores")
    jud.add_argument("--budget", type=budget_usd, required=True, help="USD")
    jud.add_argument(
        "--name",
        required=True,
        help='the run\'s name in MLflow, to tell runs apart, e.g. "baseline"',
    )
    jud.add_argument(
        "--dataset",
        type=Path,
        action="append",
        required=True,
        help="JSONL dataset file, repeatable (ids must be unique across files)",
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
        return generate(args, api_key)
    if args.command == "judge":
        return judge(args, api_key)
    tracker = UsageTracker(PRICES, budget_usd=args.budget)
    with mlflow_server() as server:
        start_tracking(server.uri)  # before any client exists, so calls are traced
        with mlflow.start_run(run_name="pilot-check"):
            mlflow.log_params(
                {
                    "app_model": APP_MODEL,
                    "app_reasoning_effort": APP_REASONING_EFFORT,
                    "judge_model": JUDGE_MODEL,
                    "judge_reasoning_effort": JUDGE_REASONING_EFFORT,
                    "generator_model": GENERATOR_MODEL,
                    "generator_reasoning_effort": GENERATOR_REASONING_EFFORT,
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
