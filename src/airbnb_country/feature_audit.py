"""Run pre-holdout feature ablations and export CatBoost feature importance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from airbnb_country.artifacts import load_artifact
from airbnb_country.data import TARGET_COLUMN, TARGET_LABELS, load_users
from airbnb_country.evaluation import rolling_month_folds
from airbnb_country.features import FeatureSet, build_account_features
from airbnb_country.modeling import (
    BOOKING_TRIAL,
    CATBOOST_TRIALS,
    CONDITIONAL_COUNTRY_TRIAL,
    SPECIFIC_COUNTRIES,
    TrainingConfig,
    _aggregate_rolling,
    _booking_targets,
    _filter_folds,
    _outcome_eligible,
    _resolve_task_type,
    _rolling_catboost,
)

FEATURE_SCOPES: dict[str, tuple[str, ...]] = {
    "full": (),
    "no_language": ("language",),
    "no_browser": ("first_browser",),
    "no_language_or_browser": ("language", "first_browser"),
}


def _subset(features: FeatureSet, dropped: tuple[str, ...]) -> FeatureSet:
    columns = [column for column in features.frame if column not in dropped]
    categorical = tuple(
        column for column in features.categorical_columns if column in columns
    )
    return FeatureSet(features.frame.loc[:, columns], categorical)


def run_feature_ablation(
    users_path: str | Path,
    output_dir: str | Path,
    *,
    task_type: str = "auto",
    gpu_devices: str = "0",
    max_iterations: int = 75,
) -> pd.DataFrame:
    """Compare predefined feature removals on rolling pre-June folds."""

    users = load_users(users_path)
    features = build_account_features(users)
    eligible = users.index[_outcome_eligible(users)]
    folds = _filter_folds(rolling_month_folds(users, max_folds=4), eligible)
    development = folds[-1].train.append(folds[-1].validation)
    targets = users[TARGET_COLUMN]
    outcome_classes = np.asarray(
        [label for label in TARGET_LABELS if label in set(targets.loc[development])],
        dtype=str,
    )
    named = eligible[targets.loc[eligible].isin(SPECIFIC_COUNTRIES)]
    country_folds = _filter_folds(folds, named)
    country_classes = np.asarray(
        [label for label in SPECIFIC_COUNTRIES if label in set(targets.loc[named])],
        dtype=str,
    )
    config = TrainingConfig(
        max_iterations=max_iterations,
        early_stopping_rounds=20,
        trial_limit=1,
        rolling_folds=4,
        bootstrap_samples=20,
        sensitivity_seeds=(42,),
        include_linear=False,
        include_ablations=False,
        task_type=_resolve_task_type(task_type),
        gpu_devices=gpu_devices,
    )
    tasks = (
        (
            "primary_outcome",
            CATBOOST_TRIALS[0],
            targets,
            folds,
            outcome_classes,
            False,
        ),
        (
            "booking",
            BOOKING_TRIAL,
            _booking_targets(users),
            folds,
            np.asarray(["0", "1"]),
            True,
        ),
        (
            "conditional_country",
            CONDITIONAL_COUNTRY_TRIAL,
            targets,
            country_folds,
            country_classes,
            False,
        ),
    )
    rows: list[dict[str, object]] = []
    for scope, dropped in FEATURE_SCOPES.items():
        scoped = _subset(features, dropped)
        for task, trial, task_targets, task_folds, classes, binary in tasks:
            evaluation = _rolling_catboost(
                trial,
                scoped,
                task_targets,
                task_folds,
                classes,
                config,
                random_seed=42,
                binary=binary,
            )
            aggregate = _aggregate_rolling(evaluation)
            rows.append(
                {
                    "task": task,
                    "feature_scope": scope,
                    "dropped_columns": ",".join(dropped),
                    "feature_count": len(scoped.frame.columns),
                    "task_type": config.task_type,
                    "mean_log_loss": aggregate["mean"]["log_loss"],
                    "std_log_loss": aggregate["std"]["log_loss"],
                    "fold_log_losses": ",".join(
                        f"{record['metrics']['log_loss']:.9f}"
                        for record in evaluation.records
                    ),
                }
            )
    results = pd.DataFrame(rows)
    full_loss = results.loc[
        results["feature_scope"].eq("full"),
        ["task", "mean_log_loss"],
    ].set_index("task")["mean_log_loss"]
    results["log_loss_change_vs_full"] = (
        results["mean_log_loss"] - results["task"].map(full_loss)
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "feature_ablation.csv", index=False)
    return results


def export_feature_importance(
    artifact_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Export model-specific CatBoost importances as a diagnostic."""

    artifact = load_artifact(artifact_dir)
    rows = []
    for task, model, columns_key in (
        ("primary_outcome", artifact.model, "feature_columns"),
        ("booking", artifact.booking_model, "booking_feature_columns"),
        (
            "conditional_country",
            artifact.country_model,
            "country_feature_columns",
        ),
    ):
        columns = artifact.metadata[columns_key]
        rows.extend(
            {
                "task": task,
                "feature": feature,
                "importance": float(importance),
            }
            for feature, importance in zip(
                columns,
                model.get_feature_importance(),
                strict=True,
            )
        )
    results = pd.DataFrame(rows).sort_values(
        ["task", "importance"],
        ascending=[True, False],
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "feature_importance.csv", index=False)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-type", choices=("auto", "CPU", "GPU"), default="auto")
    parser.add_argument("--gpu-devices", default="0")
    parser.add_argument("--max-iterations", type=int, default=75)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ablation = run_feature_ablation(
        args.users,
        args.output,
        task_type=args.task_type,
        gpu_devices=args.gpu_devices,
        max_iterations=args.max_iterations,
    )
    export_feature_importance(args.artifact, args.output)
    print(ablation.to_string(index=False))


if __name__ == "__main__":
    main()
