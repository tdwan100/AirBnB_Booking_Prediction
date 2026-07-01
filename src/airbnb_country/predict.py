"""Shared artifact-backed inference service and batch prediction CLI."""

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


class ArtifactPredictor:
    """Serve ranked predictions from a validated artifact bundle."""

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
            examples = unknown[:3]
            raise KeyError(f"Unknown user_id values: {examples}")
        all_features = self.artifact.feature_store.loc[
            user_ids,
            self.artifact.metadata["feature_columns"],
        ]
        country_features = all_features.loc[
            :,
            self.artifact.metadata["country_feature_columns"],
        ]
        booking_features = all_features.loc[
            :,
            self.artifact.metadata.get(
                "booking_feature_columns",
                self.artifact.metadata["feature_columns"],
            ),
        ]
        family = self.artifact.metadata["model_family"]
        with self._prediction_lock:
            if family == "frequency":
                probabilities = self.artifact.model.predict_proba(len(country_features))
            elif family == "hierarchical_catboost":
                if self.artifact.country_expert is None:
                    raise DataValidationError("Hierarchical artifact is missing its expert")
                gate_matrix = np.asarray(
                    self.artifact.model.predict_proba(country_features),
                    dtype=float,
                )
                gate_classes = np.asarray(self.artifact.model.classes_).astype(str)
                booked_positions = np.flatnonzero(gate_classes == "1")
                if len(booked_positions) != 1:
                    raise DataValidationError("Country gate does not expose the US class")
                us_probability = np.clip(
                    gate_matrix[:, booked_positions[0]],
                    1e-6,
                    1 - 1e-6,
                )
                gate_bias = float(self.artifact.metadata["country_gate_logit_bias"])
                adjusted_us = 1 / (
                    1
                    + np.exp(
                        -np.clip(
                            np.log(us_probability / (1 - us_probability)) + gate_bias,
                            -40,
                            40,
                        )
                    )
                )
                classes = np.asarray(self.artifact.metadata["target_labels"], dtype=str)
                probabilities = np.zeros((len(country_features), len(classes)), dtype=float)
                us_position = np.flatnonzero(classes == "US")
                if len(us_position) != 1:
                    raise DataValidationError("Hierarchical target labels must include US")
                probabilities[:, us_position[0]] = adjusted_us
                expert_matrix = np.asarray(
                    self.artifact.country_expert.predict_proba(country_features),
                    dtype=float,
                )
                expert_classes = np.asarray(
                    self.artifact.country_expert.classes_,
                ).astype(str)
                for expert_index, country in enumerate(expert_classes):
                    positions = np.flatnonzero(classes == country)
                    if len(positions) != 1:
                        raise DataValidationError(
                            f"Non-US expert exposes an unknown country: {country}"
                        )
                    probabilities[:, positions[0]] = (
                        1 - adjusted_us
                    ) * expert_matrix[:, expert_index]
                probabilities /= probabilities.sum(axis=1, keepdims=True)
            else:
                probabilities = self.artifact.model.predict_proba(country_features)
            booking_matrix = np.asarray(
                self.artifact.booking_model.predict_proba(booking_features),
                dtype=float,
            )
        classes = np.asarray(self.artifact.metadata["target_labels"], dtype=str)
        matrix = np.asarray(probabilities, dtype=float)
        if matrix.shape != (len(user_ids), len(classes)):
            raise DataValidationError("Model output shape does not match artifact classes")
        booking_classes = np.asarray(self.artifact.booking_model.classes_)
        booked_positions = np.flatnonzero(booking_classes == 1)
        if len(booked_positions) != 1:
            raise DataValidationError("Booking model does not expose the booked class")
        booking_probabilities = booking_matrix[:, booked_positions[0]]
        return matrix, classes, booking_probabilities

    def predict_records(self, user_ids: Iterable[str], *, top_k: int = 5) -> list[dict[str, Any]]:
        cleaned = [str(user_id).strip() for user_id in user_ids]
        if not cleaned or any(not user_id for user_id in cleaned):
            raise DataValidationError("At least one non-blank user_id is required")
        probabilities, classes, booking_probabilities = self._probabilities(cleaned)
        effective_k = min(top_k, len(classes))
        order = np.argsort(-probabilities, axis=1, kind="stable")[:, :effective_k]

        records: list[dict[str, Any]] = []
        for row_index, user_id in enumerate(cleaned):
            country_ranking = [
                {
                    "country": str(classes[class_index]),
                    "probability": float(probabilities[row_index, class_index]),
                }
                for class_index in order[row_index]
            ]
            records.append(
                {
                    "user_id": user_id,
                    "booking_probability": float(booking_probabilities[row_index]),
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
    parser.add_argument("--output", type=Path, required=True, help="Long-form predictions CSV")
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
            "booking_probability": record["booking_probability"],
            "model_version": record["model_version"],
        }
        for record in records
        for rank, prediction in enumerate(record["country_ranking"], start=1)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} ranked predictions to {args.output}")


if __name__ == "__main__":
    main()
