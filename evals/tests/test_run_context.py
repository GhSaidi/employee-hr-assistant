import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import mlflow.tracking.context.registry as registry
import pytest
from mlflow.tracing.utils.environment import (
    resolve_env_metadata,  # pyright: ignore[reportUnknownVariableType]  # untyped in MLflow
)

from hr_assistant_evals import pilot, run_context
from hr_assistant_evals.run_context import GIT_DIRTY_TAG, REPO_ROOT, ProjectRunContext
from hr_assistant_evals.settings import EVALS_API_KEY_VARIABLE


def fake_git(outputs: dict[str, str]) -> run_context.GitRunner:
    def git(args: Sequence[str]) -> str:
        return outputs.get(args[0], "")

    return git


def test_source_is_relative_to_the_repository() -> None:
    started = str(REPO_ROOT / "evals" / "src" / "hr_assistant_evals" / "pilot.py")

    assert run_context.source_name(started) == "evals/src/hr_assistant_evals/pilot.py"


def test_source_outside_the_repository_keeps_only_the_file_name(tmp_path: Path) -> None:
    assert run_context.source_name(str(tmp_path / "script.py")) == "script.py"


def test_user_and_dirty_state_come_from_git() -> None:
    git = fake_git({"config": "Test User", "status": " M evals/x.py"})

    assert run_context.git_user_name(git) == "Test User"
    assert run_context.git_dirty(git) is True
    assert run_context.git_dirty(fake_git({})) is False


def test_untracked_files_dont_make_the_tree_dirty(tmp_path: Path) -> None:
    def git(args: Sequence[str]) -> str:  # real git, in a throwaway repository
        result = subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    git(["init", "-q"])
    git(
        [
            "-c",
            "user.name=T",
            "-c",
            "user.email=t@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "x",
        ]
    )
    (tmp_path / "candidates.jsonl").write_text("{}\n")  # untracked, like generated data

    assert run_context.git_dirty(git) is False


def test_provider_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_context, "git_user_name", lambda: "Test User")
    monkeypatch.setattr(run_context, "git_dirty", lambda: False)

    tags = ProjectRunContext().tags()

    assert tags["mlflow.user"] == "Test User"
    assert tags[GIT_DIRTY_TAG] == "false"


def test_provider_never_sets_an_empty_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_context, "git_user_name", lambda: "")

    assert "mlflow.user" not in ProjectRunContext().tags()


def test_mlflow_uses_the_plugin_for_runs_and_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Registered through the entry point in pyproject.toml, applied after MLflow's own.
    monkeypatch.setattr(run_context, "git_user_name", lambda: "Test User")
    resolve_env_metadata.cache_clear()  # trace metadata is resolved once per process
    try:
        tags = cast(dict[str, str], registry.resolve_tags())  # pyright: ignore[reportUnknownMemberType]  # untyped in MLflow
        assert tags["mlflow.user"] == "Test User"
        assert resolve_env_metadata()["mlflow.user"] == "Test User"
    finally:
        resolve_env_metadata.cache_clear()


def test_identity_is_required_before_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_context, "git_user_name", lambda: "")

    with pytest.raises(run_context.IdentityError, match="user.name"):
        run_context.require_identity()


def test_identity_check_fails_if_mlflow_ignores_the_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_context, "git_user_name", lambda: "Test User")
    monkeypatch.setattr(registry, "resolve_tags", lambda: {"mlflow.user": "os-account"})

    with pytest.raises(run_context.IdentityError, match="reinstall-package"):
        run_context.require_identity()


def test_commands_start_nothing_without_an_identity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(EVALS_API_KEY_VARIABLE, "test-key-not-real")

    def no_identity() -> str:
        raise run_context.IdentityError("git user.name is not set")

    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("nothing may start without an identity")

    monkeypatch.setattr(pilot, "require_identity", no_identity)
    monkeypatch.setattr(pilot, "mlflow_server", must_not_run)
    monkeypatch.setattr(pilot, "prepare_tokenizer", must_not_run)

    assert pilot.main(["check"]) == 2
    assert pilot.main(["generate", "--budget", "1"]) == 2
    assert "user.name" in capsys.readouterr().err
