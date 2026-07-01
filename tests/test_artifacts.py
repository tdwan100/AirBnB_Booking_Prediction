import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airbnb_country.artifacts import LoadedArtifact, load_artifact
from airbnb_country.data import DataValidationError
from airbnb_country.predict import ArtifactPredictor


def test_artifact_is_target_free_and_reloadable(artifact_dir: Path) -> None:
    artifact = load_artifact(artifact_dir)

    assert artifact.metadata["schema_version"] == 2
    assert artifact.metadata["feature_store_users"] == 8
    assert set(artifact.metadata["target_labels"]) == {"FR", "US"}
    assert "country_destination" not in artifact.feature_store
    assert "date_first_booking" not in artifact.feature_store
    assert (artifact_dir / "booking_model.cbm").is_file()
    assert (artifact_dir / "metrics.json").is_file()
    assert (artifact_dir / "run_config.json").is_file()


def test_predictor_returns_ranked_records(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    record = predictor.predict_records([" test_1 "])[0]

    assert record["user_id"] == "test_1"
    assert record["predicted_country"] == record["country_ranking"][0]["country"]
    assert record["predicted_country"] not in {"NDF", "other"}
    assert 0 <= record["booking_probability"] <= 1
    assert len(record["country_ranking"]) == 2
    probabilities = [item["probability"] for item in record["country_ranking"]]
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


def test_artifact_rejects_incompatible_schema(artifact_dir: Path, tmp_path: Path) -> None:
    incompatible = tmp_path / "incompatible"
    shutil.copytree(artifact_dir, incompatible)
    metadata_path = incompatible / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["schema_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DataValidationError, match="Unsupported artifact schema version"):
        load_artifact(incompatible)


def test_predictor_supports_hierarchical_country_artifacts(tmp_path: Path) -> None:
    class FakeModel:
        def __init__(self, classes: list[object], probabilities: list[list[float]]) -> None:
            self.classes_ = np.asarray(classes)
            self._probabilities = np.asarray(probabilities)

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return self._probabilities[: len(features)]

    metadata = {
        "model_version": "hierarchy-test",
        "model_family": "hierarchical_catboost",
        "feature_columns": ["booking_feature", "country_feature"],
        "booking_feature_columns": ["booking_feature"],
        "country_feature_columns": ["country_feature"],
        "country_gate_logit_bias": -2.0,
        "target_labels": ["FR", "IT", "US"],
    }
    artifact = LoadedArtifact(
        tmp_path,
        metadata,
        FakeModel([0, 1], [[0.2, 0.8]]),
        FakeModel([0, 1], [[0.7, 0.3]]),
        pd.DataFrame(
            {"booking_feature": [1.0], "country_feature": [2.0]},
            index=["user_1"],
        ),
        FakeModel(["FR", "IT"], [[0.75, 0.25]]),
    )

    record = ArtifactPredictor(artifact).predict_records(["user_1"])[0]
    probabilities = {
        item["country"]: item["probability"]
        for item in record["country_ranking"]
    }

    assert record["booking_probability"] == pytest.approx(0.3)
    assert record["predicted_country"] == "FR"
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert probabilities["FR"] > probabilities["US"] > probabilities["IT"]


def test_predictor_uses_preferred_sample_when_available(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    predictor.artifact.metadata["sample_user_id"] = "test_2"

    assert predictor.sample_user_id() == "test_2"
