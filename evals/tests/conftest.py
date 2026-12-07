from collections.abc import Generator
from unittest.mock import Mock

import dotenv
import pytest

# Importing the app (via settings) would load the local secrets file. Tests must
# never read it, so this runs before any test module is imported.
dotenv.load_dotenv = Mock(return_value=False)


@pytest.fixture(autouse=True, scope="session")
def mlflow_store_outside_the_project(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[None]:
    """Any MLflow store a test opens without its own server lives in a temp folder.

    Without a tracking URI, MLflow opens sqlite:///mlflow.db in the current folder,
    e.g. when tracing is switched back on (mlflow.tracing.enable(), checked
    2026-12-07): a test run from the repository root created one there.
    """
    store = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{store}")
        yield
