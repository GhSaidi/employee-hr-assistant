"""The judged run's logging, against a real local MLflow server.

The server checks names and values (on 2026-12-19 it refused the metric name
"retrieval.hit@1" after the paid work was done); a mock would not.
"""

import json
from collections.abc import Generator
from decimal import Decimal
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from test_judging import results

from hr_assistant_evals import judging, pilot, tracking
from hr_assistant_evals.judging import APP_RECALL, FAITHFULNESS, REFUSAL
from hr_assistant_evals.settings import PRICES
from hr_assistant_evals.usage import PhaseUsage, UsageTracker


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    with tracking.mlflow_server(tmp_path_factory.mktemp("store")) as running:
        yield running.uri


def test_everything_a_judged_run_logs_is_accepted(server: str, tmp_path: Path) -> None:
    mlflow.set_tracking_uri(server)
    mlflow.set_experiment("judge-logging")
    question_results = results()
    trace_ids: dict[str, str] = {}
    for result in question_results:  # one trace per question, as run_judged makes
        with mlflow.start_span(name=f"question {result.answer.sample.id}") as span:
            span.set_inputs({"question": result.answer.sample.question})
        trace_ids[result.answer.sample.id] = span.trace_id
    no_usage = PhaseUsage(usage_by_model={}, requests=0, cost_usd=Decimal(0))
    run = pilot.JudgedRun(question_results, trace_ids, no_usage, no_usage)
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    summary = judging.summarize(question_results)
    results_path = pilot.save_results(question_results, tmp_path, "judge-test")

    with mlflow.start_run() as active:
        pilot.log_judged_run(
            run,
            summary,
            judging.metric_costs(tracker, question_results),
            tracker,
            results_path,
        )

    client = MlflowClient(server)
    logged = client.get_run(active.info.run_id).data.metrics
    assert f"retrieval.{APP_RECALL}" in logged
    assert logged["correct_refusal_rate"] == summary["correct_refusal_rate"]
    listing = client.list_artifacts(active.info.run_id)  # pyright: ignore[reportUnknownMemberType]  # MLflow leaves `path`'s type open
    artifacts = {item.path for item in listing}
    assert {"judge-test.jsonl", "questions.json"} <= artifacts
    first = client.get_trace(trace_ids["ragas-001"])
    names = {assessment.name for assessment in first.info.assessments}
    assert {REFUSAL, FAITHFULNESS, APP_RECALL, "expected_response"} <= names


def test_results_file_has_one_complete_line_per_question(tmp_path: Path) -> None:
    question_results = results()

    path = pilot.save_results(question_results, tmp_path, "judge-test")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == [r.answer.sample.id for r in question_results]
    assert rows[0]["outcomes"][FAITHFULNESS] == {
        "value": 1.0,
        "reason": None,
        "error": None,
    }
    assert rows[0]["passages"][0]["text"] == "chunk 0"
    assert rows[0]["latency_s"]["total"] == 3.0
    with pytest.raises(FileExistsError):  # a run's results are never overwritten
        pilot.save_results(question_results, tmp_path, "judge-test")
