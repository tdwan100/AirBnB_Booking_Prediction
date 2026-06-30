from pathlib import Path

from fastapi.testclient import TestClient

from airbnb_country.api import create_app
from airbnb_country.predict import ArtifactPredictor


def test_health_and_sample_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        health = client.get("/api/health")
        sample = client.get("/api/sample-user")

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_version": predictor.model_version,
        "feature_store_users": 8,
    }
    assert sample.status_code == 200
    assert sample.json()["user_id"] == "train_1"


def test_prediction_contract(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        response = client.post("/api/predict", json={"user_id": " test_1 "})

    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "test_1"
    assert payload["predicted_country"] == payload["ranking"][0]["country"]
    assert len(payload["ranking"]) == 3
    assert payload["model_version"] == predictor.model_version


def test_prediction_returns_404_for_unknown_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        response = client.post("/api/predict", json={"user_id": "not_known"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Unknown user_id: not_known"


def test_prediction_returns_422_for_blank_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        response = client.post("/api/predict", json={"user_id": "   "})

    assert response.status_code == 422
