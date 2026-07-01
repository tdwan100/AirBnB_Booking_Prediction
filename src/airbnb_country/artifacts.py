"""Versioned persistence and loading of signup-time model artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import catboost
import duckdb
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier

from airbnb_country.data import (
    ID_COLUMN,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    DataValidationError,
)
from airbnb_country.modeling import (
    OUTCOME_HORIZON_DAYS,
    PREDICTION_TIME,
    TrainingResult,
)

SCHEMA_VERSION = 3


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _version_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def save_training_result(
    result: TrainingResult,
    output_dir: str | Path,
    *,
    users_path: str | Path,
    sessions_path: str | Path,
    total_runtime_seconds: float,
) -> dict[str, Any]:
    """Write a target-free signup inference bundle."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"Artifact output directory must be empty: {destination}")

    forbidden = {ID_COLUMN, TARGET_COLUMN, *LEAKAGE_COLUMNS}
    feature_columns = list(result.final_features.frame.columns)
    leaked = sorted(forbidden.intersection(feature_columns))
    if leaked:
        raise AssertionError(f"Forbidden columns cannot be persisted as features: {leaked}")

    users_hash = file_sha256(users_path)
    sessions_hash = file_sha256(sessions_path)
    model_files = {
        "primary": "model.cbm",
        "booking": "booking_model.cbm",
        "conditional_country": "conditional_country_model.cbm",
    }
    result.final_model.save_model(destination / model_files["primary"])
    result.final_booking_model.save_model(destination / model_files["booking"])
    result.final_country_model.save_model(destination / model_files["conditional_country"])

    feature_store = result.final_features.frame.reset_index(drop=True).copy()
    feature_store.insert(0, ID_COLUMN, result.user_ids.reset_index(drop=True))
    if feature_store[ID_COLUMN].duplicated().any():
        raise AssertionError("Feature lookup cannot contain duplicate user IDs")
    feature_store.to_parquet(
        destination / "feature_store.parquet",
        index=False,
        compression="zstd",
    )

    identity = {
        "primary_model": result.selected_name,
        "primary_best_iteration": result.selected_best_iteration,
        "booking_best_iteration": result.booking_best_iteration,
        "conditional_best_iteration": result.conditional_best_iteration,
        "feature_columns": feature_columns,
        "target_labels": list(result.target_labels),
        "country_target_labels": list(result.country_target_labels),
        "temperatures": {
            "primary": result.primary_temperature,
            "booking": result.booking_temperature,
            "conditional_country": result.country_temperature,
        },
        "config": asdict(result.config),
        "users_sha256": users_hash,
        "sessions_sha256": sessions_hash,
    }
    model_version = _version_id(identity)

    metrics = {
        "primary_task": "direct_12_class_first_booking_outcome",
        "prediction_time": PREDICTION_TIME,
        "outcome_horizon_days": OUTCOME_HORIZON_DAYS,
        "selection_metric": "mean_rolling_log_loss",
        "selection_tie_breaker": "mean_rolling_ndcg_at_5",
        "final_holdout_split": "June 2014",
        "split_counts": result.split_counts,
        "specific_country_split_counts": result.destination_split_counts,
        "excluded_invalid_outcomes": result.excluded_invalid_outcomes,
        "rolling_folds": result.rolling_folds,
        "selected_model": result.selected_name,
        "selected_best_iteration": result.selected_best_iteration,
        "selected_tuning_metrics": result.selected_tune_metrics,
        "selected_holdout_metrics": result.selected_holdout_metrics,
        "selected_holdout_intervals": result.selected_holdout_intervals,
        "experiments": result.experiments,
        "holdout_comparisons": result.holdout_comparisons,
        "seed_sensitivity": result.seed_sensitivity,
        "booking_tuning": result.booking_tuning_metrics,
        "booking_holdout": {
            "baseline": result.booking_baseline_holdout_metrics,
            "catboost": result.booking_holdout_metrics,
        },
        "booking_holdout_intervals": result.booking_holdout_intervals,
        "conditional_country": {
            "tuning": result.conditional_tuning_metrics,
            "holdout": {
                "frequency": result.conditional_baseline_holdout_metrics,
                "catboost": result.conditional_holdout_metrics,
            },
            "holdout_intervals": result.conditional_holdout_intervals,
        },
        "calibration": result.calibration,
        "subgroup_metrics": result.subgroup_metrics,
        "lift": result.lift,
    }
    _json_write(destination / "metrics.json", metrics)

    run_config = {
        "training": asdict(result.config),
        "total_runtime_seconds": round(total_runtime_seconds, 3),
        "prediction_contract": {
            "prediction_time": PREDICTION_TIME,
            "outcome_horizon_days": OUTCOME_HORIZON_DAYS,
            "serving_features": "account fields available at signup",
            "session_policy": (
                "sessions excluded because the supplied file has no event timestamp"
                if not result.session_timestamp_available
                else "only timestamped pre-booking session snapshots may be used"
            ),
            "minority_class_decision_policy": None,
        },
        "inputs": {
            "users": {
                "path": str(users_path),
                "sha256": users_hash,
            },
            "sessions": {
                "path": str(sessions_path),
                "sha256": sessions_hash,
                "timestamp_available": result.session_timestamp_available,
                "used_for_serving_features": False,
                "used_for_post_hoc_subgroups": True,
            },
        },
    }
    _json_write(destination / "run_config.json", run_config)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_file": model_files["primary"],
        "model_family": "catboost",
        "model_name": result.selected_name,
        "feature_scope": "account_at_signup",
        "prediction_time": PREDICTION_TIME,
        "outcome_horizon_days": OUTCOME_HORIZON_DAYS,
        "decision_policy": (
            "argmax calibrated conditional-country probabilities; "
            "NDF is retained for offline evaluation only"
        ),
        "serving_output": "named_country_conditional_on_booking",
        "training_backend": result.config.task_type,
        "class_specific_costs": None,
        "feature_columns": feature_columns,
        "booking_feature_columns": feature_columns,
        "country_feature_columns": feature_columns,
        "categorical_columns": list(result.final_features.categorical_columns),
        "numeric_columns": list(result.final_features.numeric_columns),
        "target_labels": list(result.target_labels),
        "country_target_labels": list(result.country_target_labels),
        "selected_best_iteration": result.selected_best_iteration,
        "booking_model_file": model_files["booking"],
        "booking_model_family": "catboost",
        "booking_best_iteration": result.booking_best_iteration,
        "conditional_country_model_file": model_files["conditional_country"],
        "conditional_country_model_family": "catboost",
        "conditional_country_best_iteration": result.conditional_best_iteration,
        "temperatures": {
            "primary": result.primary_temperature,
            "booking": result.booking_temperature,
            "conditional_country": result.country_temperature,
        },
        "feature_store_file": "feature_store.parquet",
        "feature_store_users": int(len(feature_store)),
        "sample_user_id": str(result.user_ids.iloc[0]),
        "session_features_used": False,
        "session_timestamp_available": result.session_timestamp_available,
        "data_fingerprints": {
            "users_sha256": users_hash,
            "sessions_sha256": sessions_hash,
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "catboost": catboost.__version__,
            "duckdb": duckdb.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    _json_write(destination / "metadata.json", metadata)
    return metadata


@dataclass
class LoadedArtifact:
    directory: Path
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    model: CatBoostClassifier
    booking_model: CatBoostClassifier
    country_model: CatBoostClassifier
    feature_store: pd.DataFrame


def _load_catboost(path: Path, label: str) -> CatBoostClassifier:
    if not path.is_file():
        raise DataValidationError(f"Missing {label} artifact: {path}")
    model = CatBoostClassifier()
    model.load_model(path)
    return model


def load_artifact(directory: str | Path) -> LoadedArtifact:
    """Load and validate a persisted signup-time inference bundle."""

    source = Path(directory)
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise DataValidationError(f"Missing artifact metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise DataValidationError(
            f"Unsupported artifact schema version: {metadata.get('schema_version')}"
        )
    if metadata.get("feature_scope") != "account_at_signup":
        raise DataValidationError("Serving artifact is not a signup-time model")
    if metadata.get("session_features_used"):
        raise DataValidationError("Signup artifact cannot depend on session features")

    metrics_path = source / "metrics.json"
    if not metrics_path.is_file():
        raise DataValidationError(f"Missing artifact metrics: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    model = _load_catboost(source / metadata["model_file"], "primary model")
    booking_model = _load_catboost(
        source / metadata["booking_model_file"],
        "booking model",
    )
    country_model = _load_catboost(
        source / metadata["conditional_country_model_file"],
        "conditional country model",
    )

    feature_path = source / metadata["feature_store_file"]
    if not feature_path.is_file():
        raise DataValidationError(f"Missing feature lookup: {feature_path}")
    store = pd.read_parquet(feature_path)
    required_columns = [ID_COLUMN, *metadata["feature_columns"]]
    if list(store.columns) != required_columns:
        raise DataValidationError("Feature lookup columns do not match artifact metadata")
    if (
        store[ID_COLUMN].isna().any()
        or store[ID_COLUMN].astype(str).str.strip().eq("").any()
        or store[ID_COLUMN].duplicated().any()
    ):
        raise DataValidationError("Feature lookup has blank or duplicate user IDs")
    store[ID_COLUMN] = store[ID_COLUMN].astype(str)
    store = store.set_index(ID_COLUMN, drop=True)

    primary_classes = set(np.asarray(model.classes_).astype(str))
    if primary_classes != set(metadata["target_labels"]):
        raise DataValidationError("Primary model classes do not match artifact metadata")
    country_classes = set(np.asarray(country_model.classes_).astype(str))
    if country_classes != set(metadata["country_target_labels"]):
        raise DataValidationError(
            "Conditional country model classes do not match artifact metadata"
        )
    return LoadedArtifact(
        source,
        metadata,
        metrics,
        model,
        booking_model,
        country_model,
        store,
    )
