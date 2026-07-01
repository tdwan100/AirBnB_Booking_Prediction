"""Shared pytest configuration."""

from pathlib import Path

import pytest

from airbnb_country.artifacts import save_training_result
from airbnb_country.modeling import TrainingConfig, run_training

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    result = run_training(
        FIXTURES / "users.csv",
        FIXTURES / "sessions.csv",
        TrainingConfig(
            top_k_categories=2,
            max_iterations=5,
            early_stopping_rounds=2,
            trial_limit=1,
            rolling_folds=1,
            bootstrap_samples=20,
            sensitivity_seeds=(42,),
            include_linear=False,
            include_ablations=False,
            task_type="CPU",
        ),
    )
    output = tmp_path_factory.mktemp("artifact") / "model"
    save_training_result(
        result,
        output,
        users_path=FIXTURES / "users.csv",
        sessions_path=FIXTURES / "sessions.csv",
        total_runtime_seconds=1.5,
    )
    return output
