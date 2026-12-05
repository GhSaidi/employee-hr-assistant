import os
from pathlib import Path

from employee_hr_assistant.rag import direct

# Importing a submodule runs the package's __init__.py (telemetry opt-outs) first.
from hr_assistant_evals import settings


def test_telemetry_is_switched_off_on_import() -> None:
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert os.environ["ANONYMIZED_TELEMETRY"] == "False"


def test_traces_are_written_before_calls_return() -> None:
    # Background sending loses the last traces when a run or the server stops.
    assert os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] == "false"
    assert os.environ["MLFLOW_DISABLE_AGENT_HINT"] == "1"


def test_answer_step_uses_the_app_top_k() -> None:
    assert settings.APP_TOP_K == direct.TOP_K


def test_metric_depth_covers_the_app_top_k() -> None:
    assert settings.METRIC_DEPTH >= max(10, direct.TOP_K)
    assert direct.TOP_K in settings.K_VALUES
    assert max(settings.K_VALUES) == settings.METRIC_DEPTH


def test_mlflow_store_stays_inside_evals_and_local() -> None:
    assert settings.MLFLOW_STORE_DIR == settings.EVALS_DIR
    assert (settings.EVALS_DIR / "pyproject.toml").is_file()
    # Plain names, resolved by the server against the store folder (portable).
    assert Path(settings.MLFLOW_DB_NAME).name == settings.MLFLOW_DB_NAME
    assert Path(settings.MLFLOW_ARTIFACTS_NAME).name == settings.MLFLOW_ARTIFACTS_NAME
    assert settings.MLFLOW_HOST == "127.0.0.1"
