import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airbnb_country.artifacts import load_artifact
from airbnb_country.data import DataValidationError
from airbnb_country.modeling import apply_temperature
from airbnb_country.predict import ArtifactPredictor


def test_artifact_is_target_free_and_reloadable(artifact_dir: Path) -> None:
    artifact = load_artifact(artifact_dir)

    assert artifact.metadata["schema_version"] == 3
    assert artifact.metadata["feature_store_users"] == 8
    assert set(artifact.metadata["target_labels"]) == {"FR", "NDF", "US"}
    assert set(artifact.metadata["country_target_labels"]) == {"FR", "US"}
    assert artifact.metadata["feature_scope"] == "account_at_signup"
    assert artifact.metadata["training_backend"] == "CPU"
    assert artifact.metadata["serving_output"] == "named_country_conditional_on_booking"
    assert artifact.metadata["session_features_used"] is False
    assert artifact.metrics["booking_holdout"]["catboost"]["roc_auc"] >= 0
    assert "country_destination" not in artifact.feature_store
    assert "date_first_booking" not in artifact.feature_store
    assert not any(column.startswith("session_") for column in artifact.feature_store)
    assert (artifact_dir / "booking_model.cbm").is_file()
    assert (artifact_dir / "conditional_country_model.cbm").is_file()
    assert (artifact_dir / "metrics.json").is_file()
    assert (artifact_dir / "run_config.json").is_file()


def test_predictor_returns_ranked_records(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    record = predictor.predict_records([" test_1 "])[0]

    assert record["user_id"] == "test_1"
    assert record["input_language"] == "en"
    assert record["predicted_country"] == record["country_ranking"][0]["country"]
    assert record["predicted_country"] not in {"NDF", "other"}
    assert "predicted_outcome" not in record
    assert "outcome_ranking" not in record
    assert 0 <= record["booking_probability"] <= 1
    assert len(record["country_ranking"]) == 2
    probabilities = [item["probability"] for item in record["country_ranking"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert record["model_version"] == predictor.model_version


def test_predictor_rejects_unknown_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)

    with pytest.raises(KeyError, match="Unknown user_id"):
        predictor.predict_records(["not_known"])


def test_booking_probability_is_calibrated_model_output(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    record = predictor.predict_records(["test_1"])[0]
    artifact = predictor.artifact
    features = artifact.feature_store.loc[
        ["test_1"],
        artifact.metadata["booking_feature_columns"],
    ]
    raw = np.asarray(artifact.booking_model.predict_proba(features), dtype=float)
    classes = np.asarray(artifact.booking_model.classes_)
    positive = int(np.flatnonzero(classes == 1)[0])
    expected = apply_temperature(
        np.column_stack([1 - raw[:, positive], raw[:, positive]]),
        float(artifact.metadata["temperatures"]["booking"]),
    )[0, 1]

    assert record["booking_probability"] == pytest.approx(expected, abs=1e-15)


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


def test_artifact_rejects_incompatible_schema(artifact_dir: Path, tmp_path: Path) -> None:
    incompatible = tmp_path / "incompatible"
    shutil.copytree(artifact_dir, incompatible)
    metadata_path = incompatible / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["schema_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DataValidationError, match="Unsupported artifact schema version"):
        load_artifact(incompatible)


def test_predictor_uses_preferred_sample_when_available(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    predictor.artifact.metadata["sample_user_id"] = "test_2"

    assert predictor.sample_user_id() == "test_2"
