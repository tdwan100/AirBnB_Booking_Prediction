from pathlib import Path

import pandas as pd
import pytest

from airbnb_country.artifacts import load_artifact, save_training_result
from airbnb_country.modeling import TrainingConfig, run_training
from airbnb_country.predict import ArtifactPredictor

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    result = run_training(
        FIXTURES / "users.csv",
        FIXTURES / "sessions.csv",
        TrainingConfig(
            top_k_categories=2,
            max_iterations=5,
            early_stopping_rounds=2,
            trial_limit=1,
            include_linear=False,
            include_ablations=False,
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


def test_artifact_is_target_free_and_reloadable(artifact_dir: Path) -> None:
    artifact = load_artifact(artifact_dir)

    assert artifact.metadata["schema_version"] == 1
    assert artifact.metadata["feature_store_users"] == 8
    assert "country_destination" not in artifact.feature_store
    assert "date_first_booking" not in artifact.feature_store
    assert (artifact_dir / "metrics.json").is_file()
    assert (artifact_dir / "run_config.json").is_file()


def test_predictor_returns_ranked_records(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    record = predictor.predict_records([" test_1 "])[0]

    assert record["user_id"] == "test_1"
    assert record["predicted_country"] == record["ranking"][0]["country"]
    assert len(record["ranking"]) == 3
    probabilities = [item["probability"] for item in record["ranking"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert record["model_version"] == predictor.model_version


def test_predictor_rejects_unknown_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)

    with pytest.raises(KeyError, match="Unknown user_id"):
        predictor.predict_records(["not_known"])


def test_persisted_lookup_preserves_all_ids(artifact_dir: Path) -> None:
    lookup = pd.read_parquet(artifact_dir / "feature_store.parquet")

    assert lookup["id"].is_unique
    assert set(lookup["id"]) == {
        "train_1",
        "train_2",
        "train_3",
        "tune_1",
        "tune_2",
        "test_1",
        "test_2",
        "test_3",
    }
