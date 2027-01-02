"""Who ran an MLflow run, from which file, and whether the code was committed.

MLflow fills these in itself: the user from the OS account name and the source from
the absolute path of the started file (tracking/context/default_context.py), for runs
and, separately, for traces (tracing/utils/environment.py). This provider replaces
them with the git user name and a repository-relative path, and adds `git.dirty`.

It's an MLflow plugin, registered in evals/pyproject.toml under the entry point group
"mlflow.run_context_provider". MLflow applies plugins after its own providers, so
these values win for runs and traces. A plugin that fails only logs a warning and
MLflow falls back to its defaults, so commands call `require_identity()` first.
"""

import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

# Only modules MLflow has finished importing when it loads plugins: it loads them in
# the middle of importing its registry (registry.py), so importing the registry here
# would be circular. require_identity() imports it when it runs.
from mlflow.tracking.context.abstract_context import RunContextProvider
from mlflow.utils.mlflow_tags import MLFLOW_SOURCE_NAME, MLFLOW_USER

from . import EVALS_DIR

REPO_ROOT = EVALS_DIR.parent
GIT_DIRTY_TAG = "git.dirty"

type GitRunner = Callable[[Sequence[str]], str]


class IdentityError(RuntimeError):
    """The git user name is missing or MLflow doesn't use it; nothing is started."""


def run_git(args: Sequence[str]) -> str:
    """Output of a git command in the repository (stripped); "" if it fails."""
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def git_user_name(git: GitRunner = run_git) -> str:
    return git(["config", "user.name"])


def git_dirty(git: GitRunner = run_git) -> bool:
    """True if tracked files have uncommitted changes.

    Untracked files (e.g. generated candidates) don't count: they aren't code that
    the recorded commit would misdescribe.
    """
    return bool(git(["status", "--porcelain", "--untracked-files=no"]))


def source_name(main_file: str | None = None, root: Path = REPO_ROOT) -> str:
    """The started file relative to the repository (no absolute, machine-specific path)."""
    main = main_file if main_file is not None else (sys.argv[0] if sys.argv else "")
    if not main:
        return "<console>"
    path = Path(main).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


class ProjectRunContext(RunContextProvider):
    def in_context(self) -> bool:  # pyright: ignore[reportIncompatibleMethodOverride]  # MLflow's abstract methods are untyped
        return True

    def tags(self) -> dict[str, str]:  # pyright: ignore[reportIncompatibleMethodOverride]  # MLflow's abstract methods are untyped
        tags = {
            MLFLOW_SOURCE_NAME: source_name(),
            GIT_DIRTY_TAG: str(git_dirty()).lower(),
        }
        user = git_user_name()
        if user:  # never an empty user; require_identity() refuses to start without one
            tags[MLFLOW_USER] = user
        return tags


def require_identity() -> str:
    """Fail closed before a run: the git user name must be set and MLflow must use it."""
    from mlflow.tracking.context.registry import (  # see the imports above
        resolve_tags,  # pyright: ignore[reportUnknownVariableType]  # untyped in MLflow
    )

    user = git_user_name()
    if not user:
        raise IdentityError(
            "git user.name is not set; MLflow would record the OS account name. "
            'Set it with: git config user.name "Your Name"'
        )
    resolved = cast(dict[str, str], resolve_tags())
    if resolved.get(MLFLOW_USER) != user:
        raise IdentityError(
            "MLflow doesn't use the project's run context provider. Reinstall the "
            "evals package so its entry point is registered: uv sync --project evals "
            "--reinstall-package employee-hr-assistant-evals"
        )
    return user
