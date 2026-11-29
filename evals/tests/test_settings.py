import os

from employee_hr_assistant.rag import direct

# Importing a submodule runs the package's __init__.py (telemetry opt-outs) first.
from hr_assistant_evals import settings


def test_telemetry_is_switched_off_on_import() -> None:
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert os.environ["ANONYMIZED_TELEMETRY"] == "False"


def test_answer_step_uses_the_app_top_k() -> None:
    assert settings.APP_TOP_K == direct.TOP_K


def test_metric_depth_covers_the_app_top_k() -> None:
    assert settings.METRIC_DEPTH >= max(10, direct.TOP_K)
    assert direct.TOP_K in settings.K_VALUES
    assert max(settings.K_VALUES) == settings.METRIC_DEPTH


def test_mlflow_store_stays_inside_evals() -> None:
    assert (
        settings.MLFLOW_TRACKING_URI == f"sqlite:///{settings.EVALS_DIR / 'mlflow.db'}"
    )
    assert settings.MLFLOW_ARTIFACTS_DIR.parent == settings.EVALS_DIR
    assert (settings.EVALS_DIR / "pyproject.toml").is_file()
