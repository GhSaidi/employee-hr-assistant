"""Tracking tests with a real local MLflow server (127.0.0.1) on temporary folders."""

import shutil
import sys
from collections.abc import Generator
from pathlib import Path
from unittest.mock import Mock

import mlflow
import mlflow.artifacts as mlflow_artifacts
import mlflow.openai as mlflow_openai
import pytest

from hr_assistant_evals import tracking


@pytest.fixture
def no_autolog(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Switching tracing on would patch the OpenAI client for every later test.
    autolog = Mock()
    monkeypatch.setattr(mlflow_openai, "autolog", autolog)
    return autolog


def test_store_still_works_after_the_project_moves(
    tmp_path: Path, no_autolog: Mock
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    with tracking.mlflow_server(before) as server:
        tracking.start_tracking(server.uri, "test-experiment")
        with mlflow.start_run() as run:
            mlflow.log_dict({"ok": True}, "result.json")
        experiment = mlflow.get_experiment_by_name("test-experiment")
        assert experiment is not None
        assert experiment.artifact_location.startswith(tracking.PORTABLE_PREFIX)

    shutil.move(before, after)

    with tracking.mlflow_server(after) as server:
        mlflow.set_tracking_uri(server.uri)
        uri = f"runs:/{run.info.run_id}/result.json"
        assert mlflow_artifacts.load_dict(uri) == {"ok": True}
    assert list(after.glob("mlartifacts/**/result.json"))
    no_autolog.assert_called_once()


@pytest.fixture(scope="module")
def shared_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[tuple[tracking.MlflowServer, Path]]:
    """One real server for the tests that only need "a server" (each start ≈ 5 s)."""
    store = tmp_path_factory.mktemp("shared-store")
    with tracking.mlflow_server(store) as server:
        yield server, store


def test_reuses_the_experiment(
    shared_server: tuple[tracking.MlflowServer, Path], no_autolog: Mock
) -> None:
    server, _ = shared_server

    first = tracking.start_tracking(server.uri, "reused-experiment")
    second = tracking.start_tracking(server.uri, "reused-experiment")

    assert first == second


def test_refuses_an_experiment_created_outside_server_mode(
    shared_server: tuple[tracking.MlflowServer, Path], no_autolog: Mock
) -> None:
    server, store = shared_server
    # Created directly on the database file: MLflow stores an absolute file path.
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.create_experiment("outside-server-mode", artifact_location=str(store))

    with pytest.raises(RuntimeError, match="not at a mlflow-artifacts:/ address"):
        tracking.start_tracking(server.uri, "outside-server-mode")


# Stand-ins for the start/stop logic: the code under test there is tracking.py, not MLflow.
# socketserver.TCPServer, not http.server.HTTPServer: HTTPServer looks up the host's
# full name at start (socket.getfqdn), which took 35 s on macOS (2026-12-04).
HEALTH_SERVER = """\
import http.server, socketserver, sys

class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass

socketserver.TCPServer(("127.0.0.1", int(sys.argv[1])), Health).serve_forever()
"""


def test_server_is_stopped_after_an_error(tmp_path: Path) -> None:
    script = tmp_path / "health_server.py"
    script.write_text(HEALTH_SERVER)
    port = tracking.free_port()
    command = [sys.executable, str(script), str(port)]
    started: list[tracking.MlflowServer] = []

    with pytest.raises(ValueError, match="boom"):
        with tracking.mlflow_server(tmp_path, port=port, command=command) as server:
            started.append(server)
            raise ValueError("boom")

    assert started[0].process.poll() is not None  # the process has ended


def test_refuses_to_run_when_the_server_cannot_start(tmp_path: Path) -> None:
    exits_at_once = [sys.executable, "-c", "raise SystemExit(3)"]

    with pytest.raises(RuntimeError, match=r"exited \(code 3\)"):
        with tracking.mlflow_server(tmp_path, command=exits_at_once):
            pytest.fail("the block must not run")
