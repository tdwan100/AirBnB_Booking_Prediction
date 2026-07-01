"""FastAPI application serving artifact-backed country predictions."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from airbnb_country.predict import ArtifactPredictor

DEFAULT_ARTIFACT_DIR = Path("artifacts/final")
STATIC_DIR = Path(__file__).parent / "static"


class PredictionRequest(BaseModel):
    user_id: Annotated[str, Field(min_length=1, max_length=128)]

    @field_validator("user_id")
    @classmethod
    def normalize_user_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("user_id cannot be blank")
        return normalized


class RankedCountry(BaseModel):
    country: str
    probability: float


class PredictionResponse(BaseModel):
    user_id: str
    prediction_time: str
    outcome_horizon_days: int
    input_language: str
    booking_probability: float
    predicted_country: str
    country_ranking: list[RankedCountry]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    feature_store_users: int


class SampleUserResponse(BaseModel):
    user_id: str


class ModelEvidenceResponse(BaseModel):
    model_version: str
    final_holdout: str
    rolling_fold_count: int
    primary_ndcg_at_5: float
    booking_roc_auc: float
    booking_brier_score: float
    booking_log_loss: float
    booking_expected_calibration_error: float


def _predictor_from_request(request: Request) -> ArtifactPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Prediction artifact is not loaded")
    return predictor


def create_app(
    *,
    artifact_dir: str | Path | None = None,
    predictor: ArtifactPredictor | None = None,
) -> FastAPI:
    configured_directory = Path(
        artifact_dir or os.environ.get("AIRBNB_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR)
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.predictor = predictor or ArtifactPredictor.from_directory(
            configured_directory
        )
        yield
        application.state.predictor = None

    application = FastAPI(
        title="Airbnb First-Booking Country",
        version="0.1.0",
        description=(
            "At signup, returns a named first-booking country conditional on "
            "booking, plus booking propensity. NDF is evaluated offline but is "
            "not a country response."
        ),
        lifespan=lifespan,
    )
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/api/health", response_model=HealthResponse)
    def health(
        service: Annotated[ArtifactPredictor, Depends(_predictor_from_request)],
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_version=service.model_version,
            feature_store_users=service.user_count,
        )

    @application.get("/api/sample-user", response_model=SampleUserResponse)
    def sample_user(
        service: Annotated[ArtifactPredictor, Depends(_predictor_from_request)],
    ) -> SampleUserResponse:
        return SampleUserResponse(user_id=service.sample_user_id())

    @application.get("/api/model-evidence", response_model=ModelEvidenceResponse)
    def model_evidence(
        service: Annotated[ArtifactPredictor, Depends(_predictor_from_request)],
    ) -> ModelEvidenceResponse:
        return ModelEvidenceResponse.model_validate(service.model_evidence())

    @application.post("/api/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest,
        service: Annotated[ArtifactPredictor, Depends(_predictor_from_request)],
    ) -> PredictionResponse:
        try:
            record = service.predict_records([payload.user_id], top_k=5)[0]
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown user_id: {payload.user_id}",
            ) from error
        return PredictionResponse.model_validate(record)

    @application.get("/", response_class=FileResponse)
    def service_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()


def main() -> None:
    uvicorn.run(
        "airbnb_country.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
