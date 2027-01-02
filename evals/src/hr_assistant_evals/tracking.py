"""MLflow setup: a local MLflow server for the evals store, and OpenAI calls traced.

Why a server: without one, MLflow writes absolute file paths into its database, so
the store breaks when the project moves. In server mode it stores server-relative
addresses (mlflow-artifacts:/...) that the server resolves against the folder it
was started from (checked 2026-12-04 by moving a store and reading it back).
"""

import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.openai as mlflow_openai

from .settings import (
    MLFLOW_ARTIFACTS_NAME,
    MLFLOW_DB_NAME,
    MLFLOW_EXPERIMENT,
    MLFLOW_HOST,
    MLFLOW_STORE_DIR,
)

PORTABLE_PREFIX = "mlflow-artifacts:/"
SERVER_LOG_NAME = "mlflow-server.log"  # in the store folder, git-ignored


@dataclass(frozen=True)
class MlflowServer:
    uri: str
    process: subprocess.Popen[bytes]


def free_port() -> int:
    """A port nobody is listening on right now (the system picks it)."""
    with socket.socket() as probe:
        probe.bind((MLFLOW_HOST, 0))
        return probe.getsockname()[1]


def _answers(uri: str) -> bool:
    try:
        with urllib.request.urlopen(f"{uri}/health", timeout=1):
            return True
    except OSError:
        return False


def _stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def mlflow_server(
    store_dir: Path = MLFLOW_STORE_DIR,
    port: int | None = None,
    startup_timeout_s: float = 60.0,
    command: Sequence[str] | None = None,
) -> Generator[MlflowServer]:
    """Run a local MLflow server on the store for the duration of the block.

    It listens on 127.0.0.1 only and is always stopped at the end, also after an
    error. If it doesn't answer within the timeout, nothing runs (fail closed).
    `command` replaces the MLflow server; tests use it to check the start and stop
    logic with a tiny stand-in that starts in a fraction of a second.
    """
    port = free_port() if port is None else port
    uri = f"http://{MLFLOW_HOST}:{port}"
    if command is None:
        command = [
            sys.executable, "-m", "mlflow", "server",
            "--backend-store-uri", f"sqlite:///{MLFLOW_DB_NAME}",  # relative to cwd
            "--artifacts-destination", f"./{MLFLOW_ARTIFACTS_NAME}",  # relative to cwd
            "--host", MLFLOW_HOST,
            "--port", str(port),
            "--workers", "1",
        ]  # fmt: skip
    with open(store_dir / SERVER_LOG_NAME, "ab") as log:
        process = subprocess.Popen(
            command, cwd=store_dir, stdout=log, stderr=subprocess.STDOUT
        )
    try:
        deadline = time.monotonic() + startup_timeout_s
        while not _answers(uri):
            if process.poll() is not None:
                raise RuntimeError(
                    f"MLflow server exited (code {process.returncode}); "
                    f"see {store_dir / SERVER_LOG_NAME}."
                )
            if time.monotonic() > deadline:
                raise RuntimeError(f"MLflow server didn't answer at {uri}.")
            time.sleep(0.25)
        yield MlflowServer(uri, process)
    finally:
        _stop(process)


def start_tracking(tracking_uri: str, experiment_name: str = MLFLOW_EXPERIMENT) -> str:
    """Point MLflow at the server and switch on OpenAI tracing.

    Call this before creating any model client: MLflow only traces the calls of
    clients that Ragas creates after tracing is switched on (checked 2026-11-30).
    Returns the experiment ID.
    """
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        # No artifact location: the server assigns a portable mlflow-artifacts:/ one.
        experiment_id = mlflow.create_experiment(experiment_name)
    elif not experiment.artifact_location.startswith(PORTABLE_PREFIX):
        # Fail closed: created outside server mode, its files sit at a fixed path.
        raise RuntimeError(
            f"Experiment {experiment_name!r} stores artifacts at "
            f"{experiment.artifact_location}, not at a {PORTABLE_PREFIX} address."
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    mlflow_openai.autolog()
    return experiment_id
