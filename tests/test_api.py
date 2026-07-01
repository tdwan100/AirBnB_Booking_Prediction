from pathlib import Path

from fastapi.testclient import TestClient

from airbnb_country.api import create_app
from airbnb_country.predict import ArtifactPredictor


def test_health_and_sample_user(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        health = client.get("/api/health")
        sample = client.get("/api/sample-user")
        evidence = client.get("/api/model-evidence")

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_version": predictor.model_version,
        "feature_store_users": 8,
    }
    assert sample.status_code == 200
    assert sample.json()["user_id"] == "train_1"
    assert evidence.status_code == 200
    assert evidence.json() == predictor.model_evidence()


def test_prediction_contract(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        response = client.post("/api/predict", json={"user_id": " test_1 "})

    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "test_1"
    assert payload["prediction_time"] == "account signup"
    assert payload["outcome_horizon_days"] == 365
    assert payload["input_language"] == "en"
    assert payload["predicted_country"] == payload["country_ranking"][0]["country"]
    assert payload["predicted_country"] not in {"NDF", "other"}
    assert "predicted_outcome" not in payload
    assert "outcome_ranking" not in payload
    assert len(payload["country_ranking"]) == 2
    assert 0 <= payload["booking_probability"] <= 1
    assert payload["model_version"] == predictor.model_version
    assert payload == predictor.predict_records(["test_1"])[0]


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


def test_frontend_and_static_assets_are_served(artifact_dir: Path) -> None:
    predictor = ArtifactPredictor.from_directory(artifact_dir)
    with TestClient(create_app(predictor=predictor)) as client:
        page = client.get("/")
        styles = client.get("/static/styles.css")
        script = client.get("/static/app.js")

    assert page.status_code == 200
    assert "A clearer first guess at where guests will go." in page.text
    assert 'id="prediction-form"' in page.text
    assert 'id="booking-gauge"' in page.text
    assert 'id="ranking-list"' in page.text
    assert 'id="evidence-booking-auc"' in page.text
    assert "demo user" not in page.text.lower()
    assert styles.status_code == 200
    assert "--accent: #ff385c" in styles.text
    assert "@media (max-width: 520px)" in styles.text
    assert script.status_code == 200
    assert 'fetch("/api/predict"' in script.text
    assert "payload.country_ranking" in script.text
    assert "COUNTRY_NAMES" in script.text
    assert 'fetch("/api/model-evidence"' in script.text
    assert "Higher signup-time propensity" not in script.text
