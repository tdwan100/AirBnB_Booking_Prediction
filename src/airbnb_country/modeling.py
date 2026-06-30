"""Model iteration, chronological selection, holdout evaluation, and final refit."""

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
from airbnb_country.data import TARGET_COLUMN, load_users
from airbnb_country.evaluation import (
    SplitIndices,
    chronological_split,
    compact_metrics,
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


@dataclass(frozen=True)
class CatBoostTrial:
    name: str
    depth: int
    learning_rate: float
    l2_leaf_reg: float
    auto_class_weights: str | None = None


CATBOOST_TRIALS = (
    CatBoostTrial("catboost_full_d6_lr08_l2_3", 6, 0.08, 3),
    CatBoostTrial("catboost_full_d8_lr05_l2_3", 8, 0.05, 3),
    CatBoostTrial("catboost_full_d8_lr08_l2_8", 8, 0.08, 8),
    CatBoostTrial("catboost_full_d10_lr03_l2_8", 10, 0.03, 8),
    CatBoostTrial("catboost_full_balanced_d6", 6, 0.08, 3, "Balanced"),
    CatBoostTrial("catboost_full_balanced_d8", 8, 0.05, 8, "Balanced"),
)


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
            "evaluation_split": "may_2014_tuning",
            "duration_seconds": round(self.duration_seconds, 3),
            "best_iteration": self.best_iteration,
            "parameters": asdict(self.trial) if self.trial else {},
            "metrics": compact_metrics(self.tune_metrics),
        }


@dataclass
class TrainingResult:
    config: TrainingConfig
    split_counts: dict[str, int]
    experiments: list[dict[str, Any]]
    selected_name: str
    selected_family: str
    selected_feature_scope: str
    selected_best_iteration: int | None
    selected_tune_metrics: dict[str, Any]
    holdout_comparisons: list[dict[str, Any]]
    selected_holdout_metrics: dict[str, Any]
    final_model: Any
    final_features: FeatureSet
    final_vocabulary: SessionVocabulary | None
    user_ids: pd.Series
    target_labels: tuple[str, ...]


def _catboost_model(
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


def _model_classes(model: Any, family: str) -> np.ndarray:
    if family == "sgd":
        return np.asarray(model.named_steps["classifier"].classes_, dtype=str)
    return np.asarray(model.classes_, dtype=str)


def _fit_tuned_catboost(
    trial: CatBoostTrial,
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    config: TrainingConfig,
    *,
    name: str | None = None,
    feature_scope: str = "account+sessions",
) -> tuple[Candidate, CatBoostClassifier]:
    model = _catboost_model(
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
        int(reported_iteration + 1) if reported_iteration is not None and reported_iteration >= 0
        else config.max_iterations
    )
    candidate = Candidate(
        name=name or trial.name,
        family="catboost",
        feature_scope=feature_scope,
        tune_metrics=metrics,
        duration_seconds=duration,
        best_iteration=best_iteration,
        trial=trial,
    )
    return candidate, model


def _fit_candidate_without_eval(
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
    model = _catboost_model(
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


def _predict_candidate(
    model: Any,
    family: str,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    if family == "frequency":
        probabilities = model.predict_proba(len(features))
    else:
        probabilities = model.predict_proba(features)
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


def run_training(
    users_path: str | Path,
    sessions_path: str | Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Run model development without serializing output artifacts."""

    resolved_config = config or TrainingConfig()
    users = load_users(users_path)
    split = chronological_split(users)
    LOGGER.info("Loaded users with chronological split %s", split.counts())
    account_features = build_account_features(users)
    full_features, _ = _session_features_for_fit_scope(
        sessions_path,
        users,
        account_features,
        split.train,
        resolved_config.top_k_categories,
    )

    candidates: list[Candidate] = []
    LOGGER.info("Evaluating destination-frequency baseline")
    frequency_started = perf_counter()
    frequency = FrequencyBaseline().fit(users.loc[split.train, TARGET_COLUMN])
    frequency_probabilities = frequency.predict_proba(len(split.tune))
    frequency_metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        frequency_probabilities,
        frequency.classes_,
    )
    candidates.append(
        Candidate(
            name="destination_frequency",
            family="frequency",
            feature_scope="none",
            tune_metrics=frequency_metrics,
            duration_seconds=perf_counter() - frequency_started,
            best_iteration=None,
        )
    )

    if resolved_config.include_linear:
        LOGGER.info("Fitting one-hot SGD logistic baseline")
        linear_started = perf_counter()
        linear = make_sgd_pipeline(full_features, random_seed=resolved_config.random_seed)
        linear.fit(
            full_features.frame.loc[split.train],
            users.loc[split.train, TARGET_COLUMN],
        )
        linear_probabilities = linear.predict_proba(full_features.frame.loc[split.tune])
        linear_metrics = evaluate_probabilities(
            users.loc[split.tune, TARGET_COLUMN],
            linear_probabilities,
            _model_classes(linear, "sgd"),
        )
        candidates.append(
            Candidate(
                name="sgd_logistic_full",
                family="sgd",
                feature_scope="account+sessions",
                tune_metrics=linear_metrics,
                duration_seconds=perf_counter() - linear_started,
                best_iteration=None,
            )
        )

    account_candidate: Candidate | None = None
    if resolved_config.include_ablations:
        LOGGER.info("Fitting account-only CatBoost ablation")
        account_candidate, _ = _fit_tuned_catboost(
            CATBOOST_TRIALS[0],
            account_features,
            users,
            split,
            resolved_config,
            name="catboost_account_only",
            feature_scope="account",
        )
        candidates.append(account_candidate)

    full_candidates: list[Candidate] = []
    for trial in CATBOOST_TRIALS[: resolved_config.trial_limit]:
        LOGGER.info("Fitting trial %s", trial.name)
        candidate, _ = _fit_tuned_catboost(
            trial,
            full_features,
            users,
            split,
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
    LOGGER.info("Selected %s on May NDCG@5", selected.name)
    best_full = _select_candidate(full_candidates)
    refit_index = split.train.append(split.tune)
    refit_full_features, _ = _session_features_for_fit_scope(
        sessions_path,
        users,
        account_features,
        refit_index,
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
        LOGGER.info("Refitting %s through May for June evaluation", candidate.name)
        features = feature_options[candidate.feature_scope]
        started = perf_counter()
        refit_model = _fit_candidate_without_eval(
            candidate,
            features,
            users,
            refit_index,
            resolved_config,
        )
        probabilities, classes = _predict_candidate(
            refit_model,
            candidate.family,
            features.frame.loc[split.holdout],
        )
        metrics = evaluate_probabilities(
            users.loc[split.holdout, TARGET_COLUMN],
            probabilities,
            classes,
        )
        holdout_comparisons.append(
            {
                "name": candidate.name,
                "family": candidate.family,
                "feature_scope": candidate.feature_scope,
                "evaluation_split": "june_2014_holdout",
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
        raise AssertionError("Selected candidate was not evaluated on the holdout")

    all_index = users.index
    final_vocabulary: SessionVocabulary | None
    if selected.feature_scope == "account+sessions":
        final_features, final_vocabulary = _session_features_for_fit_scope(
            sessions_path,
            users,
            account_features,
            all_index,
            resolved_config.top_k_categories,
        )
    else:
        final_features = account_features
        final_vocabulary = None
    LOGGER.info("Refitting selected model on all labeled users")
    final_model = _fit_candidate_without_eval(
        selected,
        final_features,
        users,
        all_index,
        resolved_config,
    )
    final_classes = tuple(_model_classes(final_model, selected.family).tolist())

    experiments = [candidate.experiment_record() for candidate in candidates]
    for experiment in experiments:
        experiment["selected"] = experiment["name"] == selected.name

    return TrainingResult(
        config=resolved_config,
        split_counts=split.counts(),
        experiments=experiments,
        selected_name=selected.name,
        selected_family=selected.family,
        selected_feature_scope=selected.feature_scope,
        selected_best_iteration=selected.best_iteration,
        selected_tune_metrics=selected.tune_metrics,
        holdout_comparisons=holdout_comparisons,
        selected_holdout_metrics=selected_holdout_metrics,
        final_model=final_model,
        final_features=final_features,
        final_vocabulary=final_vocabulary,
        user_ids=users["id"].copy(),
        target_labels=final_classes,
    )
