"""Two-stage booking propensity and conditional-country model development."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from airbnb_country.baselines import FrequencyBaseline, make_sgd_pipeline
from airbnb_country.data import TARGET_COLUMN, TARGET_LABELS, load_users
from airbnb_country.evaluation import (
    SplitIndices,
    chronological_split,
    compact_metrics,
    evaluate_booking_probabilities,
    evaluate_probabilities,
)
from airbnb_country.features import FeatureSet, build_account_features
from airbnb_country.sessions import (
    SessionVocabulary,
    aggregate_sessions,
    combine_account_and_sessions,
    learn_session_vocabulary,
)

LOGGER = logging.getLogger(__name__)

NON_COUNTRY_LABELS = frozenset({"NDF", "other"})
SPECIFIC_COUNTRIES = tuple(label for label in TARGET_LABELS if label not in NON_COUNTRY_LABELS)


@dataclass(frozen=True)
class CatBoostTrial:
    name: str
    depth: int
    learning_rate: float
    l2_leaf_reg: float
    auto_class_weights: str | None = None


CATBOOST_TRIALS = (
    CatBoostTrial("country_catboost_d6_lr08_l2_3", 6, 0.08, 3),
    CatBoostTrial("country_catboost_d8_lr05_l2_3", 8, 0.05, 3),
    CatBoostTrial("country_catboost_d8_lr08_l2_8", 8, 0.08, 8),
    CatBoostTrial("country_catboost_d10_lr03_l2_8", 10, 0.03, 8),
    CatBoostTrial("country_catboost_balanced_d6", 6, 0.08, 3, "Balanced"),
    CatBoostTrial("country_catboost_balanced_d8", 8, 0.05, 8, "Balanced"),
)
BOOKING_TRIAL = CatBoostTrial("booking_catboost_d6_lr08_l2_3", 6, 0.08, 3)


@dataclass(frozen=True)
class TrainingConfig:
    random_seed: int = 42
    top_k_categories: int = 25
    max_iterations: int = 100
    early_stopping_rounds: int = 50
    trial_limit: int = 6
    include_linear: bool = True
    include_ablations: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.trial_limit <= len(CATBOOST_TRIALS):
            raise ValueError(f"trial_limit must be between 1 and {len(CATBOOST_TRIALS)}")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.early_stopping_rounds < 1:
            raise ValueError("early_stopping_rounds must be positive")


@dataclass
class Candidate:
    name: str
    family: str
    feature_scope: str
    tune_metrics: dict[str, Any]
    duration_seconds: float
    best_iteration: int | None
    trial: CatBoostTrial | None = None

    def experiment_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "feature_scope": self.feature_scope,
            "evaluation_split": "may_2014_specific_country_tuning",
            "duration_seconds": round(self.duration_seconds, 3),
            "best_iteration": self.best_iteration,
            "parameters": asdict(self.trial) if self.trial else {},
            "metrics": compact_metrics(self.tune_metrics),
        }


@dataclass
class TrainingResult:
    config: TrainingConfig
    split_counts: dict[str, int]
    destination_split_counts: dict[str, int]
    experiments: list[dict[str, Any]]
    selected_name: str
    selected_family: str
    selected_feature_scope: str
    selected_best_iteration: int | None
    selected_tune_metrics: dict[str, Any]
    holdout_comparisons: list[dict[str, Any]]
    selected_holdout_metrics: dict[str, Any]
    booking_tuning_metrics: dict[str, Any]
    booking_holdout_metrics: dict[str, Any]
    booking_baseline_holdout_metrics: dict[str, Any]
    booking_best_iteration: int
    final_model: Any
    final_booking_model: CatBoostClassifier
    final_features: FeatureSet
    destination_feature_columns: tuple[str, ...]
    final_vocabulary: SessionVocabulary
    user_ids: pd.Series
    target_labels: tuple[str, ...]


def _country_catboost_model(
    trial: CatBoostTrial,
    *,
    iterations: int,
    random_seed: int,
) -> CatBoostClassifier:
    parameters: dict[str, Any] = {
        "iterations": iterations,
        "depth": trial.depth,
        "learning_rate": trial.learning_rate,
        "l2_leaf_reg": trial.l2_leaf_reg,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "random_seed": random_seed,
        "allow_writing_files": False,
        "thread_count": -1,
        "verbose": False,
    }
    if trial.auto_class_weights is not None:
        parameters["auto_class_weights"] = trial.auto_class_weights
    return CatBoostClassifier(**parameters)


def _booking_catboost_model(
    *,
    iterations: int,
    random_seed: int,
) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=iterations,
        depth=BOOKING_TRIAL.depth,
        learning_rate=BOOKING_TRIAL.learning_rate,
        l2_leaf_reg=BOOKING_TRIAL.l2_leaf_reg,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=random_seed,
        allow_writing_files=False,
        thread_count=-1,
        verbose=False,
    )


def _model_classes(model: Any, family: str) -> np.ndarray:
    if family == "sgd":
        return np.asarray(model.named_steps["classifier"].classes_, dtype=str)
    return np.asarray(model.classes_, dtype=str)


def _filter_split(split: SplitIndices, eligible: pd.Index) -> SplitIndices:
    return SplitIndices(
        train=split.train[split.train.isin(eligible)],
        tune=split.tune[split.tune.isin(eligible)],
        holdout=split.holdout[split.holdout.isin(eligible)],
    )


def _booking_targets(users: pd.DataFrame) -> pd.Series:
    return users[TARGET_COLUMN].ne("NDF").astype("int8")


def _booking_probability(model: CatBoostClassifier, features: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    booked_positions = np.flatnonzero(classes == 1)
    if len(booked_positions) != 1:
        raise AssertionError("Booking model must expose binary classes zero and one")
    return np.asarray(model.predict_proba(features), dtype=float)[:, booked_positions[0]]


def _fit_tuned_country_catboost(
    trial: CatBoostTrial,
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    config: TrainingConfig,
    *,
    name: str | None = None,
    feature_scope: str = "account+sessions",
) -> Candidate:
    model = _country_catboost_model(
        trial,
        iterations=config.max_iterations,
        random_seed=config.random_seed,
    )
    started = perf_counter()
    model.fit(
        features.frame.loc[split.train],
        users.loc[split.train, TARGET_COLUMN],
        cat_features=list(features.categorical_columns),
        eval_set=(
            features.frame.loc[split.tune],
            users.loc[split.tune, TARGET_COLUMN],
        ),
        early_stopping_rounds=config.early_stopping_rounds,
        use_best_model=True,
        verbose=False,
    )
    duration = perf_counter() - started
    probabilities = model.predict_proba(features.frame.loc[split.tune])
    metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        probabilities,
        model.classes_,
    )
    reported_iteration = model.get_best_iteration()
    best_iteration = (
        int(reported_iteration + 1)
        if reported_iteration is not None and reported_iteration >= 0
        else config.max_iterations
    )
    return Candidate(
        name=name or trial.name,
        family="catboost",
        feature_scope=feature_scope,
        tune_metrics=metrics,
        duration_seconds=duration,
        best_iteration=best_iteration,
        trial=trial,
    )


def _fit_country_candidate_without_eval(
    candidate: Candidate,
    features: FeatureSet,
    users: pd.DataFrame,
    fit_index: pd.Index,
    config: TrainingConfig,
) -> Any:
    if candidate.family == "frequency":
        return FrequencyBaseline().fit(users.loc[fit_index, TARGET_COLUMN])
    if candidate.family == "sgd":
        model = make_sgd_pipeline(features, random_seed=config.random_seed)
        model.fit(features.frame.loc[fit_index], users.loc[fit_index, TARGET_COLUMN])
        return model
    if candidate.trial is None or candidate.best_iteration is None:
        raise AssertionError("CatBoost candidates require a trial and selected iteration")
    model = _country_catboost_model(
        candidate.trial,
        iterations=candidate.best_iteration,
        random_seed=config.random_seed,
    )
    model.fit(
        features.frame.loc[fit_index],
        users.loc[fit_index, TARGET_COLUMN],
        cat_features=list(features.categorical_columns),
        verbose=False,
    )
    return model


def _predict_country_candidate(
    model: Any,
    family: str,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = (
        model.predict_proba(len(features))
        if family == "frequency"
        else model.predict_proba(features)
    )
    return probabilities, _model_classes(model, family)


def _select_candidate(candidates: list[Candidate]) -> Candidate:
    return max(
        candidates,
        key=lambda candidate: (
            candidate.tune_metrics["ndcg_at_5"],
            -candidate.tune_metrics["log_loss"],
        ),
    )


def _session_features_for_fit_scope(
    sessions_path: str | Path,
    users: pd.DataFrame,
    account_features: FeatureSet,
    fit_index: pd.Index,
    top_k: int,
) -> tuple[FeatureSet, SessionVocabulary]:
    LOGGER.info("Learning session vocabulary from %s fit users", len(fit_index))
    vocabulary = learn_session_vocabulary(
        sessions_path,
        users.loc[fit_index, "id"],
        top_k=top_k,
    )
    LOGGER.info("Aggregating session features for %s users", len(users))
    sessions = aggregate_sessions(sessions_path, users["id"], vocabulary)
    return (
        combine_account_and_sessions(users["id"], account_features, sessions),
        vocabulary,
    )


def _fit_booking_tuning_model(
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    config: TrainingConfig,
) -> tuple[dict[str, Any], int]:
    targets = _booking_targets(users)
    baseline_probability = float(targets.loc[split.train].mean())
    baseline_metrics = evaluate_booking_probabilities(
        targets.loc[split.tune],
        np.full(len(split.tune), baseline_probability),
    )

    model = _booking_catboost_model(
        iterations=config.max_iterations,
        random_seed=config.random_seed,
    )
    started = perf_counter()
    model.fit(
        features.frame.loc[split.train],
        targets.loc[split.train],
        cat_features=list(features.categorical_columns),
        eval_set=(features.frame.loc[split.tune], targets.loc[split.tune]),
        early_stopping_rounds=config.early_stopping_rounds,
        use_best_model=True,
        verbose=False,
    )
    probabilities = _booking_probability(model, features.frame.loc[split.tune])
    model_metrics = evaluate_booking_probabilities(targets.loc[split.tune], probabilities)
    reported_iteration = model.get_best_iteration()
    best_iteration = (
        int(reported_iteration + 1)
        if reported_iteration is not None and reported_iteration >= 0
        else config.max_iterations
    )
    return (
        {
            "selection_metric": "log_loss",
            "baseline": baseline_metrics,
            "catboost": model_metrics,
            "duration_seconds": round(perf_counter() - started, 3),
            "best_iteration": best_iteration,
            "parameters": asdict(BOOKING_TRIAL),
        },
        best_iteration,
    )


def _fit_booking_without_eval(
    features: FeatureSet,
    users: pd.DataFrame,
    fit_index: pd.Index,
    *,
    iterations: int,
    random_seed: int,
) -> CatBoostClassifier:
    model = _booking_catboost_model(iterations=iterations, random_seed=random_seed)
    model.fit(
        features.frame.loc[fit_index],
        _booking_targets(users).loc[fit_index],
        cat_features=list(features.categorical_columns),
        verbose=False,
    )
    return model


def run_training(
    users_path: str | Path,
    sessions_path: str | Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Develop and refit booking and conditional-country models."""

    resolved_config = config or TrainingConfig()
    users = load_users(users_path)
    split = chronological_split(users)
    country_index = users.index[users[TARGET_COLUMN].isin(SPECIFIC_COUNTRIES)]
    destination_split = _filter_split(split, country_index)
    if min(destination_split.counts().values()) == 0:
        raise ValueError(
            "Specific-country filtering produced an empty chronological partition: "
            f"{destination_split.counts()}"
        )
    LOGGER.info(
        "Loaded all-user split %s and specific-country split %s",
        split.counts(),
        destination_split.counts(),
    )

    account_features = build_account_features(users)
    full_features, _ = _session_features_for_fit_scope(
        sessions_path,
        users,
        account_features,
        split.train,
        resolved_config.top_k_categories,
    )

    LOGGER.info("Fitting booking propensity model")
    booking_tuning_metrics, booking_best_iteration = _fit_booking_tuning_model(
        full_features,
        users,
        split,
        resolved_config,
    )

    candidates: list[Candidate] = []
    LOGGER.info("Evaluating specific-country frequency baseline")
    frequency_started = perf_counter()
    frequency = FrequencyBaseline().fit(
        users.loc[destination_split.train, TARGET_COLUMN]
    )
    frequency_metrics = evaluate_probabilities(
        users.loc[destination_split.tune, TARGET_COLUMN],
        frequency.predict_proba(len(destination_split.tune)),
        frequency.classes_,
    )
    candidates.append(
        Candidate(
            name="country_frequency",
            family="frequency",
            feature_scope="none",
            tune_metrics=frequency_metrics,
            duration_seconds=perf_counter() - frequency_started,
            best_iteration=None,
        )
    )

    if resolved_config.include_linear:
        LOGGER.info("Fitting specific-country SGD logistic baseline")
        linear_started = perf_counter()
        linear = make_sgd_pipeline(full_features, random_seed=resolved_config.random_seed)
        linear.fit(
            full_features.frame.loc[destination_split.train],
            users.loc[destination_split.train, TARGET_COLUMN],
        )
        linear_metrics = evaluate_probabilities(
            users.loc[destination_split.tune, TARGET_COLUMN],
            linear.predict_proba(full_features.frame.loc[destination_split.tune]),
            _model_classes(linear, "sgd"),
        )
        candidates.append(
            Candidate(
                name="country_sgd_logistic",
                family="sgd",
                feature_scope="account+sessions",
                tune_metrics=linear_metrics,
                duration_seconds=perf_counter() - linear_started,
                best_iteration=None,
            )
        )

    account_candidate: Candidate | None = None
    if resolved_config.include_ablations:
        LOGGER.info("Fitting specific-country account-only CatBoost ablation")
        account_candidate = _fit_tuned_country_catboost(
            CATBOOST_TRIALS[0],
            account_features,
            users,
            destination_split,
            resolved_config,
            name="country_catboost_account_only",
            feature_scope="account",
        )
        candidates.append(account_candidate)

    full_candidates: list[Candidate] = []
    for trial in CATBOOST_TRIALS[: resolved_config.trial_limit]:
        LOGGER.info("Fitting country trial %s", trial.name)
        candidate = _fit_tuned_country_catboost(
            trial,
            full_features,
            users,
            destination_split,
            resolved_config,
        )
        candidates.append(candidate)
        full_candidates.append(candidate)
        LOGGER.info(
            "Completed %s: NDCG@5=%.6f, log loss=%.6f, iteration=%s",
            candidate.name,
            candidate.tune_metrics["ndcg_at_5"],
            candidate.tune_metrics["log_loss"],
            candidate.best_iteration,
        )

    selected = _select_candidate(candidates)
    best_full = _select_candidate(full_candidates)
    LOGGER.info("Selected conditional-country model %s", selected.name)

    temporal_refit_index = split.train.append(split.tune)
    country_refit_index = destination_split.train.append(destination_split.tune)
    refit_full_features, _ = _session_features_for_fit_scope(
        sessions_path,
        users,
        account_features,
        temporal_refit_index,
        resolved_config.top_k_categories,
    )
    feature_options = {
        "none": account_features,
        "account": account_features,
        "account+sessions": refit_full_features,
    }

    comparison_candidates = [candidates[0], best_full]
    if account_candidate is not None:
        comparison_candidates.append(account_candidate)
    if selected.name not in {candidate.name for candidate in comparison_candidates}:
        comparison_candidates.append(selected)

    holdout_comparisons: list[dict[str, Any]] = []
    selected_holdout_metrics: dict[str, Any] | None = None
    for candidate in comparison_candidates:
        LOGGER.info("Refitting %s through May for country holdout", candidate.name)
        features = feature_options[candidate.feature_scope]
        started = perf_counter()
        refit_model = _fit_country_candidate_without_eval(
            candidate,
            features,
            users,
            country_refit_index,
            resolved_config,
        )
        probabilities, classes = _predict_country_candidate(
            refit_model,
            candidate.family,
            features.frame.loc[destination_split.holdout],
        )
        metrics = evaluate_probabilities(
            users.loc[destination_split.holdout, TARGET_COLUMN],
            probabilities,
            classes,
        )
        holdout_comparisons.append(
            {
                "name": candidate.name,
                "family": candidate.family,
                "feature_scope": candidate.feature_scope,
                "evaluation_split": "june_2014_specific_country_holdout",
                "duration_seconds": round(perf_counter() - started, 3),
                "best_iteration": candidate.best_iteration,
                "selected_on_tuning": candidate.name == selected.name,
                "metrics": compact_metrics(metrics),
                "detailed_metrics": metrics,
            }
        )
        if candidate.name == selected.name:
            selected_holdout_metrics = metrics

    if selected_holdout_metrics is None:
        raise AssertionError("Selected country candidate was not evaluated on holdout")

    LOGGER.info("Refitting booking model through May for all-user holdout")
    booking_refit_model = _fit_booking_without_eval(
        refit_full_features,
        users,
        temporal_refit_index,
        iterations=booking_best_iteration,
        random_seed=resolved_config.random_seed,
    )
    booking_targets = _booking_targets(users)
    booking_holdout_metrics = evaluate_booking_probabilities(
        booking_targets.loc[split.holdout],
        _booking_probability(
            booking_refit_model,
            refit_full_features.frame.loc[split.holdout],
        ),
    )
    refit_booking_rate = float(booking_targets.loc[temporal_refit_index].mean())
    booking_baseline_holdout_metrics = evaluate_booking_probabilities(
        booking_targets.loc[split.holdout],
        np.full(len(split.holdout), refit_booking_rate),
    )

    LOGGER.info("Building all-data session features")
    final_features, final_vocabulary = _session_features_for_fit_scope(
        sessions_path,
        users,
        account_features,
        users.index,
        resolved_config.top_k_categories,
    )
    final_feature_options = {
        "none": account_features,
        "account": account_features,
        "account+sessions": final_features,
    }
    destination_final_features = final_feature_options[selected.feature_scope]
    LOGGER.info("Refitting selected country and booking models on all eligible data")
    final_model = _fit_country_candidate_without_eval(
        selected,
        destination_final_features,
        users,
        country_index,
        resolved_config,
    )
    final_booking_model = _fit_booking_without_eval(
        final_features,
        users,
        users.index,
        iterations=booking_best_iteration,
        random_seed=resolved_config.random_seed,
    )
    final_classes = tuple(_model_classes(final_model, selected.family).tolist())
    if NON_COUNTRY_LABELS.intersection(final_classes):
        raise AssertionError("Country model cannot expose NDF or other as a class")

    experiments = [candidate.experiment_record() for candidate in candidates]
    for experiment in experiments:
        experiment["selected"] = experiment["name"] == selected.name

    return TrainingResult(
        config=resolved_config,
        split_counts=split.counts(),
        destination_split_counts=destination_split.counts(),
        experiments=experiments,
        selected_name=selected.name,
        selected_family=selected.family,
        selected_feature_scope=selected.feature_scope,
        selected_best_iteration=selected.best_iteration,
        selected_tune_metrics=selected.tune_metrics,
        holdout_comparisons=holdout_comparisons,
        selected_holdout_metrics=selected_holdout_metrics,
        booking_tuning_metrics=booking_tuning_metrics,
        booking_holdout_metrics=booking_holdout_metrics,
        booking_baseline_holdout_metrics=booking_baseline_holdout_metrics,
        booking_best_iteration=booking_best_iteration,
        final_model=final_model,
        final_booking_model=final_booking_model,
        final_features=final_features,
        destination_feature_columns=tuple(destination_final_features.frame.columns),
        final_vocabulary=final_vocabulary,
        user_ids=users["id"].copy(),
        target_labels=final_classes,
    )
