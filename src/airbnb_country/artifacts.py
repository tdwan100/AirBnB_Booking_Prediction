"""Versioned persistence and loading of model-serving artifacts."""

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
import joblib
import pandas as pd
import sklearn
from catboost import CatBoostClassifier

from airbnb_country.data import ID_COLUMN, LEAKAGE_COLUMNS, TARGET_COLUMN, DataValidationError
from airbnb_country.modeling import TrainingResult

SCHEMA_VERSION = 2


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _model_filename(family: str) -> str:
    return "model.cbm" if family == "catboost" else "model.joblib"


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
    """Write a self-contained, target-free inference bundle."""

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
    identity = {
        "selected_name": result.selected_name,
        "selected_family": result.selected_family,
        "selected_feature_scope": result.selected_feature_scope,
        "selected_best_iteration": result.selected_best_iteration,
        "booking_best_iteration": result.booking_best_iteration,
        "feature_columns": feature_columns,
        "destination_feature_columns": list(result.destination_feature_columns),
        "target_labels": list(result.target_labels),
        "config": asdict(result.config),
        "users_sha256": users_hash,
        "sessions_sha256": sessions_hash,
    }
    model_version = _version_id(identity)
    model_file = _model_filename(result.selected_family)
    model_path = destination / model_file
    if result.selected_family == "catboost":
        result.final_model.save_model(model_path)
    else:
        joblib.dump(result.final_model, model_path)
    booking_model_file = "booking_model.cbm"
    result.final_booking_model.save_model(destination / booking_model_file)

    feature_store = result.final_features.frame.reset_index(drop=True).copy()
    feature_store.insert(0, ID_COLUMN, result.user_ids.reset_index(drop=True))
    if feature_store[ID_COLUMN].duplicated().any():
        raise AssertionError("Feature lookup cannot contain duplicate user IDs")
    feature_store.to_parquet(
        destination / "feature_store.parquet",
        index=False,
        compression="zstd",
    )

    metrics = {
        "selection_metric": "ndcg_at_5",
        "selection_tie_breaker": "log_loss",
        "selection_split": "May 2014",
        "holdout_split": "June 2014",
        "split_counts": result.split_counts,
        "specific_country_split_counts": result.destination_split_counts,
        "country_labels": list(result.target_labels),
        "excluded_country_labels": ["NDF", "other"],
        "selected_model": result.selected_name,
        "selected_tuning_metrics": result.selected_tune_metrics,
        "selected_holdout_metrics": result.selected_holdout_metrics,
        "experiments": result.experiments,
        "holdout_comparisons": result.holdout_comparisons,
        "booking_tuning": result.booking_tuning_metrics,
        "booking_holdout": {
            "baseline": result.booking_baseline_holdout_metrics,
            "catboost": result.booking_holdout_metrics,
        },
    }
    _json_write(destination / "metrics.json", metrics)

    run_config = {
        "training": asdict(result.config),
        "total_runtime_seconds": round(total_runtime_seconds, 3),
        "inputs": {
            "users": {
                "path": str(users_path),
                "sha256": users_hash,
            },
            "sessions": {
                "path": str(sessions_path),
                "sha256": sessions_hash,
            },
        },
    }
    _json_write(destination / "run_config.json", run_config)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_file": model_file,
        "model_family": result.selected_family,
        "model_name": result.selected_name,
        "feature_scope": result.selected_feature_scope,
        "feature_columns": feature_columns,
        "booking_feature_columns": feature_columns,
        "country_feature_columns": list(result.destination_feature_columns),
        "categorical_columns": list(result.final_features.categorical_columns),
        "numeric_columns": list(result.final_features.numeric_columns),
        "target_labels": list(result.target_labels),
        "excluded_country_labels": ["NDF", "other"],
        "selected_best_iteration": result.selected_best_iteration,
        "booking_model_file": booking_model_file,
        "booking_model_family": "catboost",
        "booking_best_iteration": result.booking_best_iteration,
        "feature_store_file": "feature_store.parquet",
        "feature_store_users": int(len(feature_store)),
        "session_vocabulary": (
            result.final_vocabulary.to_dict() if result.final_vocabulary is not None else None
        ),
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
    model: Any
    booking_model: CatBoostClassifier
    feature_store: pd.DataFrame
    country_expert: CatBoostClassifier | None = None


def load_artifact(directory: str | Path) -> LoadedArtifact:
    """Load and validate a previously persisted inference bundle."""

    source = Path(directory)
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise DataValidationError(f"Missing artifact metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise DataValidationError(
            f"Unsupported artifact schema version: {metadata.get('schema_version')}"
        )

    model_path = source / metadata["model_file"]
    if not model_path.is_file():
        raise DataValidationError(f"Missing model artifact: {model_path}")
    country_expert = None
    if metadata["model_family"] in {"catboost", "hierarchical_catboost"}:
        model = CatBoostClassifier()
        model.load_model(model_path)
        if metadata["model_family"] == "hierarchical_catboost":
            expert_path = source / metadata["non_us_model_file"]
            if not expert_path.is_file():
                raise DataValidationError(f"Missing non-US expert artifact: {expert_path}")
            country_expert = CatBoostClassifier()
            country_expert.load_model(expert_path)
    else:
        model = joblib.load(model_path)
    booking_model_path = source / metadata["booking_model_file"]
    if not booking_model_path.is_file():
        raise DataValidationError(f"Missing booking model artifact: {booking_model_path}")
    booking_model = CatBoostClassifier()
    booking_model.load_model(booking_model_path)

    feature_path = source / metadata["feature_store_file"]
    if not feature_path.is_file():
        raise DataValidationError(f"Missing feature lookup: {feature_path}")
    store = pd.read_parquet(feature_path)
    required_columns = [ID_COLUMN, *metadata["feature_columns"]]
    if list(store.columns) != required_columns:
        raise DataValidationError("Feature lookup columns do not match artifact metadata")
    if store[ID_COLUMN].isna().any() or store[ID_COLUMN].duplicated().any():
        raise DataValidationError("Feature lookup has blank or duplicate user IDs")
    store[ID_COLUMN] = store[ID_COLUMN].astype(str)
    store = store.set_index(ID_COLUMN, drop=True)
    if {"NDF", "other"}.intersection(metadata["target_labels"]):
        raise DataValidationError("Country artifact cannot expose NDF or other as target labels")
    return LoadedArtifact(
        source,
        metadata,
        model,
        booking_model,
        store,
        country_expert,
    )
