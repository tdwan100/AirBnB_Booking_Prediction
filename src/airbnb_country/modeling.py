"""Signup-time modeling for complete outcomes, booking, and conditional country."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from airbnb_country.baselines import FrequencyBaseline, make_sgd_pipeline
from airbnb_country.data import TARGET_COLUMN, TARGET_LABELS, load_users
from airbnb_country.evaluation import (
    RollingFold,
    SplitIndices,
    bootstrap_booking_intervals,
    bootstrap_multiclass_intervals,
    calibration_bins,
    chronological_split,
    compact_metrics,
    evaluate_booking_probabilities,
    evaluate_probabilities,
    rolling_month_folds,
)
from airbnb_country.features import FeatureSet, build_account_features
from airbnb_country.sessions import session_event_counts, session_timestamp_column

LOGGER = logging.getLogger(__name__)

PREDICTION_TIME = "account signup"
OUTCOME_HORIZON_DAYS = 365
NON_COUNTRY_LABELS = frozenset({"NDF", "other"})
SPECIFIC_COUNTRIES = tuple(label for label in TARGET_LABELS if label not in NON_COUNTRY_LABELS)


@dataclass(frozen=True)
class CatBoostTrial:
    name: str
    depth: int
    learning_rate: float
    l2_leaf_reg: float


CATBOOST_TRIALS = (
    CatBoostTrial("direct_catboost_d6_lr08_l2_3", 6, 0.08, 3),
    CatBoostTrial("direct_catboost_d8_lr05_l2_3", 8, 0.05, 3),
    CatBoostTrial("direct_catboost_d8_lr08_l2_8", 8, 0.08, 8),
    CatBoostTrial("direct_catboost_d10_lr03_l2_8", 10, 0.03, 8),
)
BOOKING_TRIAL = CatBoostTrial("booking_catboost_d6_lr08_l2_3", 6, 0.08, 3)
CONDITIONAL_COUNTRY_TRIAL = CatBoostTrial(
    "conditional_country_catboost_d6_lr08_l2_3",
    6,
    0.08,
    3,
)


@dataclass(frozen=True)
class TrainingConfig:
    random_seed: int = 42
    sensitivity_seeds: tuple[int, ...] = (17, 42, 97)
    max_iterations: int = 75
    early_stopping_rounds: int = 20
    trial_limit: int = 2
    rolling_folds: int = 4
    bootstrap_samples: int = 300
    include_linear: bool = True
    include_ablations: bool = True
    task_type: str = "auto"
    gpu_devices: str = "0"
    top_k_categories: int = 25  # Retained for CLI compatibility; unused at signup.

    def __post_init__(self) -> None:
        if not 1 <= self.trial_limit <= len(CATBOOST_TRIALS):
            raise ValueError(f"trial_limit must be between 1 and {len(CATBOOST_TRIALS)}")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.early_stopping_rounds < 1:
            raise ValueError("early_stopping_rounds must be positive")
        if self.rolling_folds < 1:
            raise ValueError("rolling_folds must be positive")
        if self.bootstrap_samples < 20:
            raise ValueError("bootstrap_samples must be at least 20")
        if not self.sensitivity_seeds:
            raise ValueError("sensitivity_seeds cannot be empty")
        if self.task_type.upper() not in {"AUTO", "CPU", "GPU"}:
            raise ValueError("task_type must be one of: auto, CPU, GPU")
        if not self.gpu_devices.strip():
            raise ValueError("gpu_devices cannot be blank")


@dataclass
class RollingEvaluation:
    records: list[dict[str, Any]]
    probabilities: np.ndarray
    truth: np.ndarray
    classes: np.ndarray
    best_iterations: list[int]


@dataclass
class TrainingResult:
    config: TrainingConfig
    split_counts: dict[str, int]
    destination_split_counts: dict[str, int]
    excluded_invalid_outcomes: int
    rolling_folds: list[dict[str, Any]]
    experiments: list[dict[str, Any]]
    selected_name: str
    selected_family: str
    selected_feature_scope: str
    selected_best_iteration: int
    selected_tune_metrics: dict[str, Any]
    holdout_comparisons: list[dict[str, Any]]
    selected_holdout_metrics: dict[str, Any]
    selected_holdout_intervals: dict[str, Any]
    seed_sensitivity: dict[str, Any]
    booking_tuning_metrics: dict[str, Any]
    booking_holdout_metrics: dict[str, Any]
    booking_holdout_intervals: dict[str, Any]
    booking_baseline_holdout_metrics: dict[str, Any]
    booking_best_iteration: int
    conditional_tuning_metrics: dict[str, Any]
    conditional_holdout_metrics: dict[str, Any]
    conditional_holdout_intervals: dict[str, Any]
    conditional_baseline_holdout_metrics: dict[str, Any]
    conditional_best_iteration: int
    calibration: dict[str, Any]
    subgroup_metrics: dict[str, Any]
    lift: dict[str, Any]
    final_model: CatBoostClassifier
    final_booking_model: CatBoostClassifier
    final_country_model: CatBoostClassifier
    final_features: FeatureSet
    destination_feature_columns: tuple[str, ...]
    final_vocabulary: None
    user_ids: pd.Series
    target_labels: tuple[str, ...]
    country_target_labels: tuple[str, ...]
    primary_temperature: float
    booking_temperature: float
    country_temperature: float
    session_timestamp_available: bool


def _filter_split(split: SplitIndices, eligible: pd.Index) -> SplitIndices:
    return SplitIndices(
        train=split.train[split.train.isin(eligible)],
        tune=split.tune[split.tune.isin(eligible)],
        holdout=split.holdout[split.holdout.isin(eligible)],
    )


def _filter_folds(folds: list[RollingFold], eligible: pd.Index) -> list[RollingFold]:
    return [
        RollingFold(
            name=fold.name,
            train=fold.train[fold.train.isin(eligible)],
            validation=fold.validation[fold.validation.isin(eligible)],
        )
        for fold in folds
    ]


def _outcome_eligible(users: pd.DataFrame) -> pd.Series:
    """Keep labels compatible with a signup-time 365-day outcome horizon."""

    booking_lag = (
        users["date_first_booking"] - users["date_account_created"]
    ).dt.days
    ndf_valid = users[TARGET_COLUMN].eq("NDF") & users["date_first_booking"].isna()
    booking_valid = (
        users[TARGET_COLUMN].ne("NDF")
        & booking_lag.between(0, OUTCOME_HORIZON_DAYS)
    )
    return ndf_valid | booking_valid


def _booking_targets(users: pd.DataFrame) -> pd.Series:
    return users[TARGET_COLUMN].ne("NDF").astype("int8")


def _catboost_model(
    trial: CatBoostTrial,
    *,
    iterations: int,
    random_seed: int,
    binary: bool = False,
    task_type: str = "CPU",
    gpu_devices: str = "0",
) -> CatBoostClassifier:
    parameters: dict[str, Any] = {
        "iterations": iterations,
        "depth": trial.depth,
        "learning_rate": trial.learning_rate,
        "l2_leaf_reg": trial.l2_leaf_reg,
        "loss_function": "Logloss" if binary else "MultiClass",
        "eval_metric": "Logloss" if binary else "MultiClass",
        "random_seed": random_seed,
        "allow_writing_files": False,
        "thread_count": -1,
        "verbose": False,
        "task_type": task_type,
    }
    if task_type == "GPU":
        parameters["devices"] = gpu_devices
    return CatBoostClassifier(**parameters)


def _resolve_task_type(requested: str) -> str:
    normalized = requested.upper()
    if normalized != "AUTO":
        return normalized
    try:
        return "GPU" if get_gpu_device_count() > 0 else "CPU"
    except Exception as error:  # pragma: no cover - hardware/runtime dependent
        LOGGER.warning("GPU detection failed; falling back to CPU: %s", error)
        return "CPU"


def _reported_iteration(model: CatBoostClassifier, fallback: int) -> int:
    value = model.get_best_iteration()
    return int(value + 1) if value is not None and value >= 0 else fallback


def _align_probabilities(
    probabilities: np.ndarray,
    model_classes: np.ndarray | list[str],
    classes: np.ndarray,
) -> np.ndarray:
    aligned = np.full((len(probabilities), len(classes)), 1e-12, dtype=float)
    for source, label in enumerate(np.asarray(model_classes, dtype=str)):
        position = np.flatnonzero(classes == label)
        if len(position) != 1:
            raise ValueError(f"Model exposed an unexpected class: {label}")
        aligned[:, position[0]] = probabilities[:, source]
    aligned /= aligned.sum(axis=1, keepdims=True)
    return aligned


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling without changing class ordering."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0))
    logits /= temperature
    logits -= logits.max(axis=1, keepdims=True)
    calibrated = np.exp(logits)
    return calibrated / calibrated.sum(axis=1, keepdims=True)


def _fit_temperature(
    truth: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> float:
    result = minimize_scalar(
        lambda value: log_loss(
            truth,
            apply_temperature(probabilities, float(value)),
            labels=classes,
        ),
        bounds=(0.5, 3.0),
        method="bounded",
        options={"xatol": 1e-3},
    )
    return float(result.x)


def _valid_multiclass_folds(
    folds: list[RollingFold],
    targets: pd.Series,
) -> list[RollingFold]:
    valid = []
    for fold in folds:
        fit_classes = set(targets.loc[fold.train].astype(str))
        validation_classes = set(targets.loc[fold.validation].astype(str))
        if len(fit_classes) >= 2 and validation_classes <= fit_classes:
            valid.append(fold)
    if not valid:
        raise ValueError("No rolling fold contains compatible multiclass labels")
    return valid


def _rolling_frequency(
    targets: pd.Series,
    folds: list[RollingFold],
    classes: np.ndarray,
) -> RollingEvaluation:
    records = []
    all_probabilities = []
    all_truth = []
    for fold in _valid_multiclass_folds(folds, targets):
        model = FrequencyBaseline().fit(targets.loc[fold.train])
        raw = model.predict_proba(len(fold.validation))
        probabilities = _align_probabilities(raw, model.classes_, classes)
        truth = targets.loc[fold.validation].astype(str).to_numpy()
        metrics = evaluate_probabilities(truth, probabilities, classes)
        records.append({"fold": fold.name, "metrics": compact_metrics(metrics)})
        all_probabilities.append(probabilities)
        all_truth.append(truth)
    return RollingEvaluation(
        records,
        np.concatenate(all_probabilities),
        np.concatenate(all_truth),
        classes,
        [],
    )


def _rolling_catboost(
    trial: CatBoostTrial,
    features: FeatureSet,
    targets: pd.Series,
    folds: list[RollingFold],
    classes: np.ndarray,
    config: TrainingConfig,
    *,
    random_seed: int,
    binary: bool = False,
) -> RollingEvaluation:
    records = []
    all_probabilities = []
    all_truth = []
    best_iterations = []
    valid_folds = (
        [
            fold
            for fold in folds
            if targets.loc[fold.train].nunique() == 2
            and targets.loc[fold.validation].nunique() >= 1
        ]
        if binary
        else _valid_multiclass_folds(folds, targets)
    )
    if not valid_folds:
        raise ValueError("No rolling fold can train the requested model")

    for fold in valid_folds:
        model = _catboost_model(
            trial,
            iterations=config.max_iterations,
            random_seed=random_seed,
            binary=binary,
            task_type=config.task_type,
            gpu_devices=config.gpu_devices,
        )
        model.fit(
            features.frame.loc[fold.train],
            targets.loc[fold.train],
            cat_features=list(features.categorical_columns),
            eval_set=(
                features.frame.loc[fold.validation],
                targets.loc[fold.validation],
            ),
            early_stopping_rounds=config.early_stopping_rounds,
            use_best_model=True,
            verbose=False,
        )
        best_iterations.append(_reported_iteration(model, config.max_iterations))
        raw = np.asarray(
            model.predict_proba(features.frame.loc[fold.validation]),
            dtype=float,
        )
        if binary:
            model_classes = np.asarray(model.classes_)
            positive = np.flatnonzero(model_classes == 1)
            if len(positive) != 1:
                raise AssertionError("Booking model must expose the positive class")
            probabilities = raw[:, positive[0]]
            truth = targets.loc[fold.validation].to_numpy(dtype=int)
            metrics = evaluate_booking_probabilities(truth, probabilities)
        else:
            probabilities = _align_probabilities(raw, model.classes_, classes)
            truth = targets.loc[fold.validation].astype(str).to_numpy()
            metrics = evaluate_probabilities(truth, probabilities, classes)
        records.append(
            {
                "fold": fold.name,
                "best_iteration": best_iterations[-1],
                "metrics": (
                    compact_metrics(metrics)
                    if not binary
                    else {key: float(value) for key, value in metrics.items()}
                ),
            }
        )
        all_probabilities.append(probabilities)
        all_truth.append(truth)

    return RollingEvaluation(
        records,
        np.concatenate(all_probabilities),
        np.concatenate(all_truth),
        classes,
        best_iterations,
    )


def _rolling_sgd(
    features: FeatureSet,
    targets: pd.Series,
    folds: list[RollingFold],
    classes: np.ndarray,
    random_seed: int,
) -> RollingEvaluation:
    records = []
    all_probabilities = []
    all_truth = []
    for fold in _valid_multiclass_folds(folds, targets):
        model = make_sgd_pipeline(features, random_seed=random_seed)
        model.fit(features.frame.loc[fold.train], targets.loc[fold.train])
        raw = model.predict_proba(features.frame.loc[fold.validation])
        model_classes = model.named_steps["classifier"].classes_
        probabilities = _align_probabilities(raw, model_classes, classes)
        truth = targets.loc[fold.validation].astype(str).to_numpy()
        metrics = evaluate_probabilities(truth, probabilities, classes)
        records.append({"fold": fold.name, "metrics": compact_metrics(metrics)})
        all_probabilities.append(probabilities)
        all_truth.append(truth)
    return RollingEvaluation(
        records,
        np.concatenate(all_probabilities),
        np.concatenate(all_truth),
        classes,
        [],
    )


def _aggregate_rolling(
    evaluation: RollingEvaluation,
) -> dict[str, Any]:
    metric_names = list(evaluation.records[0]["metrics"])
    return {
        "folds": evaluation.records,
        "mean": {
            metric: float(
                np.mean([record["metrics"][metric] for record in evaluation.records])
            )
            for metric in metric_names
        },
        "std": {
            metric: float(
                np.std(
                    [record["metrics"][metric] for record in evaluation.records],
                    ddof=0,
                )
            )
            for metric in metric_names
        },
    }


def _median_iteration(values: list[int], fallback: int) -> int:
    return max(1, int(round(float(np.median(values))))) if values else fallback


def _fit_final_catboost(
    trial: CatBoostTrial,
    features: FeatureSet,
    targets: pd.Series,
    fit_index: pd.Index,
    *,
    iterations: int,
    random_seed: int,
    binary: bool = False,
    task_type: str = "CPU",
    gpu_devices: str = "0",
) -> CatBoostClassifier:
    model = _catboost_model(
        trial,
        iterations=iterations,
        random_seed=random_seed,
        binary=binary,
        task_type=task_type,
        gpu_devices=gpu_devices,
    )
    model.fit(
        features.frame.loc[fit_index],
        targets.loc[fit_index],
        cat_features=list(features.categorical_columns),
        verbose=False,
    )
    return model


def _multiclass_probabilities(
    model: CatBoostClassifier,
    features: pd.DataFrame,
    classes: np.ndarray,
    temperature: float,
) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=float)
    aligned = _align_probabilities(raw, model.classes_, classes)
    return apply_temperature(aligned, temperature)


def _booking_probabilities(
    model: CatBoostClassifier,
    features: pd.DataFrame,
    temperature: float,
) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=float)
    model_classes = np.asarray(model.classes_)
    positive = np.flatnonzero(model_classes == 1)
    if len(positive) != 1:
        raise AssertionError("Booking model must expose the positive class")
    stacked = np.column_stack([1 - raw[:, positive[0]], raw[:, positive[0]]])
    return apply_temperature(stacked, temperature)[:, 1]


def _safe_booking_metrics(truth: pd.Series, probabilities: np.ndarray) -> dict[str, Any]:
    if truth.nunique() < 2:
        return {
            "support": int(len(truth)),
            "booking_rate": float(truth.mean()),
            "roc_auc": None,
            "average_precision": None,
        }
    return {
        "support": int(len(truth)),
        **evaluate_booking_probabilities(truth, probabilities),
    }


def _subgroup_metrics(
    users: pd.DataFrame,
    split: SplitIndices,
    event_counts: pd.Series,
    outcome_probabilities: np.ndarray,
    outcome_classes: np.ndarray,
    booking_probabilities: np.ndarray,
) -> dict[str, Any]:
    holdout = split.holdout
    position = pd.Series(np.arange(len(holdout)), index=holdout)
    session_group = pd.Series("established_session_6_plus", index=users.index)
    session_group.loc[event_counts.eq(0)] = "no_session"
    session_group.loc[event_counts.between(1, 5)] = "early_session_proxy_1_to_5_events"
    age_group = pd.Series(
        np.where(users["age"].isna(), "age_missing", "age_present"),
        index=users.index,
    )
    gender_group = users["gender"].astype("string").fillna("__MISSING__").astype(str)

    output: dict[str, Any] = {
        "note": (
            "Session groups are post-hoc audit strata only. The source has no event "
            "timestamps, so early_session is a total-event-count proxy and never a feature."
        )
    }
    for dimension, groups in (
        ("session_availability", session_group),
        ("age_availability", age_group),
        ("gender", gender_group),
    ):
        dimension_metrics: dict[str, Any] = {}
        for value in sorted(groups.loc[holdout].unique()):
            index = holdout[groups.loc[holdout].eq(value)]
            positions = position.loc[index].to_numpy(dtype=int)
            if not len(index):
                continue
            outcome = evaluate_probabilities(
                users.loc[index, TARGET_COLUMN],
                outcome_probabilities[positions],
                outcome_classes,
            )
            booking_truth = _booking_targets(users).loc[index]
            dimension_metrics[str(value)] = {
                "support": int(len(index)),
                "outcome": compact_metrics(outcome),
                "booking": _safe_booking_metrics(
                    booking_truth,
                    booking_probabilities[positions],
                ),
            }
        output[dimension] = dimension_metrics
    return output


def run_training(
    users_path: str | Path,
    sessions_path: str | Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Develop, evaluate, and refit account-only signup models."""

    requested = config or TrainingConfig()
    resolved_task_type = _resolve_task_type(requested.task_type)
    resolved = replace(requested, task_type=resolved_task_type)
    LOGGER.info(
        "CatBoost compute backend: %s%s",
        resolved.task_type,
        f" (devices={resolved.gpu_devices})" if resolved.task_type == "GPU" else "",
    )
    users = load_users(users_path)
    features = build_account_features(users)
    eligible_mask = _outcome_eligible(users)
    eligible = users.index[eligible_mask]
    excluded = int((~eligible_mask).sum())
    raw_split = chronological_split(users)
    split = _filter_split(raw_split, eligible)
    development = split.train.append(split.tune)
    folds = _filter_folds(
        rolling_month_folds(users, max_folds=resolved.rolling_folds),
        eligible,
    )
    fold_metadata = [
        {
            "name": fold.name,
            "train": int(len(fold.train)),
            "validation": int(len(fold.validation)),
        }
        for fold in folds
    ]
    outcome_targets = users[TARGET_COLUMN]
    outcome_classes = np.asarray(
        [
            label
            for label in TARGET_LABELS
            if label in set(outcome_targets.loc[development])
        ],
        dtype=str,
    )
    named = eligible[users.loc[eligible, TARGET_COLUMN].isin(SPECIFIC_COUNTRIES)]
    country_split = _filter_split(split, named)
    country_development = country_split.train.append(country_split.tune)
    country_folds = _filter_folds(folds, named)
    country_classes = np.asarray(
        [
            label
            for label in SPECIFIC_COUNTRIES
            if label in set(users.loc[country_development, TARGET_COLUMN])
        ],
        dtype=str,
    )

    LOGGER.info(
        "Signup contract: %s, horizon=%s days, excluded invalid labels=%s",
        PREDICTION_TIME,
        OUTCOME_HORIZON_DAYS,
        excluded,
    )

    experiments: list[dict[str, Any]] = []
    frequency = _rolling_frequency(outcome_targets, folds, outcome_classes)
    experiments.append(
        {
            "name": "outcome_frequency",
            "family": "frequency",
            "feature_scope": "none",
            "duration_seconds": 0.0,
            "selected": False,
            "rolling": _aggregate_rolling(frequency),
        }
    )
    if resolved.include_linear:
        started = perf_counter()
        linear = _rolling_sgd(
            features,
            outcome_targets,
            folds,
            outcome_classes,
            resolved.random_seed,
        )
        experiments.append(
            {
                "name": "outcome_sgd_logistic",
                "family": "sgd",
                "feature_scope": "account_at_signup",
                "duration_seconds": round(perf_counter() - started, 3),
                "selected": False,
                "rolling": _aggregate_rolling(linear),
            }
        )

    trial_evaluations: dict[str, RollingEvaluation] = {}
    trial_records = []
    trials = (
        CATBOOST_TRIALS[: resolved.trial_limit]
        if resolved.include_ablations
        else CATBOOST_TRIALS[:1]
    )
    for trial in trials:
        LOGGER.info("Rolling primary trial %s", trial.name)
        started = perf_counter()
        evaluation = _rolling_catboost(
            trial,
            features,
            outcome_targets,
            folds,
            outcome_classes,
            resolved,
            random_seed=resolved.random_seed,
        )
        trial_evaluations[trial.name] = evaluation
        record = {
            "name": trial.name,
            "family": "catboost",
            "feature_scope": "account_at_signup",
            "duration_seconds": round(perf_counter() - started, 3),
            "parameters": asdict(trial),
            "selected": False,
            "rolling": _aggregate_rolling(evaluation),
        }
        experiments.append(record)
        trial_records.append((trial, record))
        LOGGER.info(
            "Completed %s in %.1fs: mean log loss %.6f",
            trial.name,
            record["duration_seconds"],
            record["rolling"]["mean"]["log_loss"],
        )

    selected_trial, selected_record = min(
        trial_records,
        key=lambda item: (
            item[1]["rolling"]["mean"]["log_loss"],
            -item[1]["rolling"]["mean"]["ndcg_at_5"],
        ),
    )
    selected_record["selected"] = True
    selected_rolling = trial_evaluations[selected_trial.name]
    primary_temperature = _fit_temperature(
        selected_rolling.truth,
        selected_rolling.probabilities,
        outcome_classes,
    )
    selected_best_iteration = _median_iteration(
        selected_rolling.best_iterations,
        resolved.max_iterations,
    )

    seed_records = []
    for seed in resolved.sensitivity_seeds:
        LOGGER.info("Primary seed sensitivity %s", seed)
        evaluation = (
            selected_rolling
            if seed == resolved.random_seed
            else _rolling_catboost(
                selected_trial,
                features,
                outcome_targets,
                folds,
                outcome_classes,
                resolved,
                random_seed=seed,
            )
        )
        seed_records.append(
            {
                "seed": seed,
                "rolling": _aggregate_rolling(evaluation),
            }
        )
    seed_sensitivity = {
        "records": seed_records,
        "mean_log_loss_by_seed": {
            str(record["seed"]): record["rolling"]["mean"]["log_loss"]
            for record in seed_records
        },
        "log_loss_std_across_seeds": float(
            np.std(
                [record["rolling"]["mean"]["log_loss"] for record in seed_records],
                ddof=0,
            )
        ),
        "accuracy_std_across_seeds": float(
            np.std(
                [
                    record["rolling"]["mean"]["top_1_accuracy"]
                    for record in seed_records
                ],
                ddof=0,
            )
        ),
    }

    booking_targets = _booking_targets(users)
    LOGGER.info("Rolling secondary booking model")
    booking_rolling = _rolling_catboost(
        BOOKING_TRIAL,
        features,
        booking_targets,
        folds,
        np.asarray(["0", "1"]),
        resolved,
        random_seed=resolved.random_seed,
        binary=True,
    )
    booking_matrix = np.column_stack(
        [1 - booking_rolling.probabilities, booking_rolling.probabilities]
    )
    booking_temperature = _fit_temperature(
        booking_rolling.truth.astype(str),
        booking_matrix,
        np.asarray(["0", "1"]),
    )
    booking_best_iteration = _median_iteration(
        booking_rolling.best_iterations,
        resolved.max_iterations,
    )
    booking_tuning = _aggregate_rolling(booking_rolling)

    conditional_rolling = _rolling_catboost(
        CONDITIONAL_COUNTRY_TRIAL,
        features,
        outcome_targets,
        country_folds,
        country_classes,
        resolved,
        random_seed=resolved.random_seed,
    )
    country_temperature = _fit_temperature(
        conditional_rolling.truth,
        conditional_rolling.probabilities,
        country_classes,
    )
    conditional_best_iteration = _median_iteration(
        conditional_rolling.best_iterations,
        resolved.max_iterations,
    )
    conditional_tuning = _aggregate_rolling(conditional_rolling)
    LOGGER.info("Completed rolling secondary models")

    # All model and calibration choices are frozen above before this final cohort.
    LOGGER.info("Opening frozen June final cohort")
    primary_model = _fit_final_catboost(
        selected_trial,
        features,
        outcome_targets,
        development,
        iterations=selected_best_iteration,
        random_seed=resolved.random_seed,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )
    outcome_probabilities = _multiclass_probabilities(
        primary_model,
        features.frame.loc[split.holdout],
        outcome_classes,
        primary_temperature,
    )
    holdout_metrics = evaluate_probabilities(
        outcome_targets.loc[split.holdout],
        outcome_probabilities,
        outcome_classes,
    )
    holdout_intervals = bootstrap_multiclass_intervals(
        outcome_targets.loc[split.holdout],
        outcome_probabilities,
        outcome_classes,
        samples=resolved.bootstrap_samples,
        random_seed=resolved.random_seed,
    )

    frequency_model = FrequencyBaseline().fit(outcome_targets.loc[development])
    frequency_probabilities = _align_probabilities(
        frequency_model.predict_proba(len(split.holdout)),
        frequency_model.classes_,
        outcome_classes,
    )
    frequency_holdout = evaluate_probabilities(
        outcome_targets.loc[split.holdout],
        frequency_probabilities,
        outcome_classes,
    )

    booking_model = _fit_final_catboost(
        BOOKING_TRIAL,
        features,
        booking_targets,
        development,
        iterations=booking_best_iteration,
        random_seed=resolved.random_seed,
        binary=True,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )
    booking_probabilities = _booking_probabilities(
        booking_model,
        features.frame.loc[split.holdout],
        booking_temperature,
    )
    booking_holdout = evaluate_booking_probabilities(
        booking_targets.loc[split.holdout],
        booking_probabilities,
    )
    booking_intervals = bootstrap_booking_intervals(
        booking_targets.loc[split.holdout],
        booking_probabilities,
        samples=resolved.bootstrap_samples,
        random_seed=resolved.random_seed,
    )
    development_rate = float(booking_targets.loc[development].mean())
    booking_baseline = evaluate_booking_probabilities(
        booking_targets.loc[split.holdout],
        np.full(len(split.holdout), development_rate),
    )

    country_model = _fit_final_catboost(
        CONDITIONAL_COUNTRY_TRIAL,
        features,
        outcome_targets,
        country_development,
        iterations=conditional_best_iteration,
        random_seed=resolved.random_seed,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )
    country_probabilities = _multiclass_probabilities(
        country_model,
        features.frame.loc[country_split.holdout],
        country_classes,
        country_temperature,
    )
    conditional_holdout = evaluate_probabilities(
        outcome_targets.loc[country_split.holdout],
        country_probabilities,
        country_classes,
    )
    conditional_intervals = bootstrap_multiclass_intervals(
        outcome_targets.loc[country_split.holdout],
        country_probabilities,
        country_classes,
        samples=resolved.bootstrap_samples,
        random_seed=resolved.random_seed,
    )
    country_frequency = FrequencyBaseline().fit(
        outcome_targets.loc[country_development]
    )
    country_frequency_probabilities = _align_probabilities(
        country_frequency.predict_proba(len(country_split.holdout)),
        country_frequency.classes_,
        country_classes,
    )
    conditional_baseline = evaluate_probabilities(
        outcome_targets.loc[country_split.holdout],
        country_frequency_probabilities,
        country_classes,
    )

    event_counts = session_event_counts(sessions_path, users["id"])
    subgroup_metrics = _subgroup_metrics(
        users,
        split,
        event_counts,
        outcome_probabilities,
        outcome_classes,
        booking_probabilities,
    )
    outcome_predictions = outcome_classes[np.argmax(outcome_probabilities, axis=1)]
    calibration = {
        "primary_top_label": calibration_bins(
            (
                outcome_predictions
                == outcome_targets.loc[split.holdout].astype(str).to_numpy()
            ).astype(int),
            outcome_probabilities.max(axis=1),
        ),
        "booking": calibration_bins(
            booking_targets.loc[split.holdout],
            booking_probabilities,
        ),
        "temperatures": {
            "primary_outcome": primary_temperature,
            "booking": booking_temperature,
            "conditional_country": country_temperature,
        },
    }
    lift = {
        "primary_vs_frequency": {
            key: float(holdout_metrics[key] - frequency_holdout[key])
            for key in (
                "ndcg_at_5",
                "top_5_recall",
                "top_1_accuracy",
                "macro_f1",
            )
        }
        | {
            "log_loss_reduction": float(
                frequency_holdout["log_loss"] - holdout_metrics["log_loss"]
            )
        },
        "booking_top_decile_lift": booking_holdout["top_decile_lift"],
        "conditional_vs_frequency": {
            key: float(conditional_holdout[key] - conditional_baseline[key])
            for key in (
                "ndcg_at_5",
                "top_5_recall",
                "top_1_accuracy",
                "macro_f1",
            )
        }
        | {
            "log_loss_reduction": float(
                conditional_baseline["log_loss"]
                - conditional_holdout["log_loss"]
            )
        },
    }

    final_primary = _fit_final_catboost(
        selected_trial,
        features,
        outcome_targets,
        eligible,
        iterations=selected_best_iteration,
        random_seed=resolved.random_seed,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )
    final_booking = _fit_final_catboost(
        BOOKING_TRIAL,
        features,
        booking_targets,
        eligible,
        iterations=booking_best_iteration,
        random_seed=resolved.random_seed,
        binary=True,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )
    final_country = _fit_final_catboost(
        CONDITIONAL_COUNTRY_TRIAL,
        features,
        outcome_targets,
        named,
        iterations=conditional_best_iteration,
        random_seed=resolved.random_seed,
        task_type=resolved.task_type,
        gpu_devices=resolved.gpu_devices,
    )

    selected_tune = {
        **selected_record["rolling"]["mean"],
        "rolling_std": selected_record["rolling"]["std"],
        "temperature": primary_temperature,
    }
    holdout_comparisons = [
        {
            "name": "outcome_frequency",
            "family": "frequency",
            "feature_scope": "none",
            "evaluation_split": "june_2014_final_outcome_holdout",
            "duration_seconds": 0.0,
            "best_iteration": None,
            "selected_on_tuning": False,
            "metrics": compact_metrics(frequency_holdout),
            "detailed_metrics": frequency_holdout,
        },
        {
            "name": selected_trial.name,
            "family": "catboost",
            "feature_scope": "account_at_signup",
            "evaluation_split": "june_2014_final_outcome_holdout",
            "duration_seconds": 0.0,
            "best_iteration": selected_best_iteration,
            "selected_on_tuning": True,
            "metrics": compact_metrics(holdout_metrics),
            "detailed_metrics": holdout_metrics,
        },
    ]

    return TrainingResult(
        config=resolved,
        split_counts=split.counts(),
        destination_split_counts=country_split.counts(),
        excluded_invalid_outcomes=excluded,
        rolling_folds=fold_metadata,
        experiments=experiments,
        selected_name=selected_trial.name,
        selected_family="catboost",
        selected_feature_scope="account_at_signup",
        selected_best_iteration=selected_best_iteration,
        selected_tune_metrics=selected_tune,
        holdout_comparisons=holdout_comparisons,
        selected_holdout_metrics=holdout_metrics,
        selected_holdout_intervals=holdout_intervals,
        seed_sensitivity=seed_sensitivity,
        booking_tuning_metrics=booking_tuning,
        booking_holdout_metrics=booking_holdout,
        booking_holdout_intervals=booking_intervals,
        booking_baseline_holdout_metrics=booking_baseline,
        booking_best_iteration=booking_best_iteration,
        conditional_tuning_metrics=conditional_tuning,
        conditional_holdout_metrics=conditional_holdout,
        conditional_holdout_intervals=conditional_intervals,
        conditional_baseline_holdout_metrics=conditional_baseline,
        conditional_best_iteration=conditional_best_iteration,
        calibration=calibration,
        subgroup_metrics=subgroup_metrics,
        lift=lift,
        final_model=final_primary,
        final_booking_model=final_booking,
        final_country_model=final_country,
        final_features=features,
        destination_feature_columns=tuple(features.frame.columns),
        final_vocabulary=None,
        user_ids=users["id"].copy(),
        target_labels=tuple(outcome_classes.tolist()),
        country_target_labels=tuple(country_classes.tolist()),
        primary_temperature=primary_temperature,
        booking_temperature=booking_temperature,
        country_temperature=country_temperature,
        session_timestamp_available=session_timestamp_column(sessions_path) is not None,
    )
