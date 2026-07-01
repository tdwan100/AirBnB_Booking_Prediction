"""Shared signup-artifact inference service and batch prediction CLI."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

from airbnb_country.artifacts import LoadedArtifact, load_artifact
from airbnb_country.data import DataValidationError
from airbnb_country.modeling import apply_temperature


def _aligned_probabilities(
    model: Any,
    features: pd.DataFrame,
    labels: list[str],
    temperature: float,
) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=float)
    model_classes = np.asarray(model.classes_).astype(str)
    classes = np.asarray(labels, dtype=str)
    aligned = np.full((len(features), len(classes)), 1e-12, dtype=float)
    for source, label in enumerate(model_classes):
        positions = np.flatnonzero(classes == label)
        if len(positions) != 1:
            raise DataValidationError(f"Model exposed an unknown class: {label}")
        aligned[:, positions[0]] = raw[:, source]
    aligned /= aligned.sum(axis=1, keepdims=True)
    return apply_temperature(aligned, temperature)


class ArtifactPredictor:
    """Serve business-facing named-country predictions from a validated bundle."""

    def __init__(self, artifact: LoadedArtifact) -> None:
        self.artifact = artifact
        self._known_users = set(artifact.feature_store.index)
        self._prediction_lock = Lock()

    @classmethod
    def from_directory(cls, directory: str | Path) -> ArtifactPredictor:
        return cls(load_artifact(directory))

    @property
    def model_version(self) -> str:
        return str(self.artifact.metadata["model_version"])

    @property
    def user_count(self) -> int:
        return len(self.artifact.feature_store)

    def model_evidence(self) -> dict[str, Any]:
        """Return evaluation evidence loaded from the persisted model bundle."""

        metrics = self.artifact.metrics
        booking = metrics["booking_holdout"]["catboost"]
        primary = metrics["selected_holdout_metrics"]
        return {
            "model_version": self.model_version,
            "final_holdout": str(metrics["final_holdout_split"]),
            "rolling_fold_count": len(metrics["rolling_folds"]),
            "primary_ndcg_at_5": float(primary["ndcg_at_5"]),
            "booking_roc_auc": float(booking["roc_auc"]),
            "booking_brier_score": float(booking["brier_score"]),
            "booking_log_loss": float(booking["log_loss"]),
            "booking_expected_calibration_error": float(
                booking["expected_calibration_error"]
            ),
        }

    def sample_user_id(self) -> str:
        if self.artifact.feature_store.empty:
            raise DataValidationError("Feature lookup contains no users")
        preferred = self.artifact.metadata.get("sample_user_id")
        if preferred in self._known_users:
            return str(preferred)
        return str(self.artifact.feature_store.index[0])

    def _probabilities(
        self,
        user_ids: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        unknown = sorted(set(user_ids) - self._known_users)
        if unknown:
            raise KeyError(f"Unknown user_id values: {unknown[:3]}")
        features = self.artifact.feature_store.loc[
            user_ids,
            self.artifact.metadata["feature_columns"],
        ]
        temperatures = self.artifact.metadata["temperatures"]
        with self._prediction_lock:
            country_probabilities = _aligned_probabilities(
                self.artifact.country_model,
                features,
                self.artifact.metadata["country_target_labels"],
                float(temperatures["conditional_country"]),
            )
            booking_matrix = np.asarray(
                self.artifact.booking_model.predict_proba(features),
                dtype=float,
            )
        booking_classes = np.asarray(self.artifact.booking_model.classes_)
        positive = np.flatnonzero(booking_classes == 1)
        if len(positive) != 1:
            raise DataValidationError("Booking model does not expose the booked class")
        booking_stacked = np.column_stack(
            [1 - booking_matrix[:, positive[0]], booking_matrix[:, positive[0]]]
        )
        booking_probabilities = apply_temperature(
            booking_stacked,
            float(temperatures["booking"]),
        )[:, 1]
        return (
            country_probabilities,
            np.asarray(self.artifact.metadata["country_target_labels"], dtype=str),
            booking_probabilities,
        )

    def predict_records(
        self,
        user_ids: Iterable[str],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        cleaned = [str(user_id).strip() for user_id in user_ids]
        if not cleaned or any(not user_id for user_id in cleaned):
            raise DataValidationError("At least one non-blank user_id is required")
        country_probabilities, country_classes, booking_probabilities = (
            self._probabilities(cleaned)
        )
        country_k = min(top_k, len(country_classes))
        country_order = np.argsort(
            -country_probabilities,
            axis=1,
            kind="stable",
        )[:, :country_k]

        records = []
        for row, user_id in enumerate(cleaned):
            country_ranking = [
                {
                    "country": str(country_classes[position]),
                    "probability": float(country_probabilities[row, position]),
                }
                for position in country_order[row]
            ]
            records.append(
                {
                    "user_id": user_id,
                    "prediction_time": self.artifact.metadata["prediction_time"],
                    "outcome_horizon_days": int(
                        self.artifact.metadata["outcome_horizon_days"]
                    ),
                    "input_language": str(
                        self.artifact.feature_store.loc[user_id, "language"]
                    ),
                    "booking_probability": float(booking_probabilities[row]),
                    "predicted_country": country_ranking[0]["country"],
                    "country_ranking": country_ranking,
                    "model_version": self.model_version,
                }
            )
        return records


def _read_user_ids(users_path: Path | None, direct_ids: list[str] | None) -> list[str]:
    ids = list(direct_ids or [])
    if users_path is not None:
        frame = pd.read_csv(users_path, usecols=["id"], dtype={"id": "string"})
        ids.extend(frame["id"].dropna().tolist())
    if not ids:
        raise DataValidationError("Provide --user-id or --users")
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Artifact directory")
    parser.add_argument("--users", type=Path, help="CSV containing an id column")
    parser.add_argument("--user-id", action="append", help="Known user ID; repeat as needed")
    parser.add_argument("--output", type=Path, required=True, help="Ranked countries CSV")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    predictor = ArtifactPredictor.from_directory(args.model)
    records = predictor.predict_records(_read_user_ids(args.users, args.user_id))
    rows = [
        {
            "user_id": record["user_id"],
            "rank": rank,
            "country": prediction["country"],
            "probability": prediction["probability"],
            "input_language": record["input_language"],
            "booking_probability": record["booking_probability"],
            "model_version": record["model_version"],
        }
        for record in records
        for rank, prediction in enumerate(record["country_ranking"], start=1)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} ranked countries to {args.output}")


if __name__ == "__main__":
    main()
