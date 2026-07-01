"""Archived session-based experiments; not part of signup training or serving."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(min(os.cpu_count() or 1, 8)))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMRanker
from scipy.special import expit, logit, softmax
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from airbnb_country.artifacts import _version_id, load_artifact
from airbnb_country.baselines import FrequencyBaseline
from airbnb_country.creative_features import (
    AFFINITY_COLUMNS,
    CountryAffinityEncoder,
    SequenceRepresentation,
    build_affinity_groups,
    fit_sequence_representation,
    language_country_match,
    load_ordered_session_text,
    sequence_metadata,
)
from airbnb_country.data import TARGET_COLUMN, load_users
from airbnb_country.evaluation import (
    SplitIndices,
    chronological_split,
    compact_metrics,
    evaluate_probabilities,
)
from airbnb_country.features import ACCOUNT_NUMERIC_COLUMNS, FeatureSet, build_account_features
from airbnb_country.modeling import SPECIFIC_COUNTRIES
from airbnb_country.sessions import (
    aggregate_sessions,
    combine_account_and_sessions,
    learn_session_vocabulary,
)

LOGGER = logging.getLogger(__name__)

SESSION_SUMMARY_COLUMNS = (
    "session_present",
    "session_event_count",
    "session_elapsed_observed_count",
    "session_elapsed_missing_count",
    "session_elapsed_missing_share",
    "session_elapsed_sum",
    "session_elapsed_mean",
    "session_elapsed_median",
    "session_elapsed_std",
    "session_elapsed_max",
    "session_elapsed_p95",
    "session_unique_actions",
    "session_unique_action_details",
    "session_unique_devices",
)


@dataclass(frozen=True)
class ExperimentConfig:
    random_seed: int = 42
    top_k_categories: int = 25
    max_session_events: int = 500
    sequence_features: int = 4000
    sequence_components: int = 32
    sequence_clusters: int = 24
    ranker_estimators: int = 300
    catboost_iterations: int = 75
    torch_epochs: int = 4
    torch_max_tokens: int = 120
    torch_vocabulary: int = 1000

    def __post_init__(self) -> None:
        positive_fields = (
            "top_k_categories",
            "max_session_events",
            "sequence_features",
            "sequence_components",
            "sequence_clusters",
            "ranker_estimators",
            "catboost_iterations",
            "torch_epochs",
            "torch_max_tokens",
            "torch_vocabulary",
        )
        invalid = [field for field in positive_fields if getattr(self, field) < 1]
        if invalid:
            raise ValueError(f"Experiment settings must be positive: {invalid}")


@dataclass
class _PreparedExperiments:
    users: pd.DataFrame
    temporal_split: SplitIndices
    country_split: SplitIndices
    creative_features: FeatureSet
    texts: pd.Series
    sequence: SequenceRepresentation


def _filter_split(split: SplitIndices, eligible: pd.Index) -> SplitIndices:
    return SplitIndices(
        train=split.train[split.train.isin(eligible)],
        tune=split.tune[split.tune.isin(eligible)],
        holdout=split.holdout[split.holdout.isin(eligible)],
    )


def _diagnostics(
    metrics: dict[str, Any],
    probabilities: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    predictions = classes[np.argmax(probabilities, axis=1)]
    counts = {
        str(label): int(count)
        for label, count in zip(*np.unique(predictions, return_counts=True), strict=True)
    }
    return {
        "metrics": compact_metrics(metrics),
        "per_class": metrics["per_class"],
        "classes": metrics["classes"],
        "confusion_matrix": metrics["confusion_matrix"],
        "top_1_class_count": len(counts),
        "top_1_prediction_counts": counts,
    }


def _select_for_holdout(
    experiments: list[dict[str, Any]],
    baseline_metrics: dict[str, float],
) -> str | None:
    eligible = [
        experiment
        for experiment in experiments
        if "metrics" in experiment
        and experiment["metrics"]["ndcg_at_5"] >= baseline_metrics["ndcg_at_5"] - 0.01
        and experiment["metrics"]["top_1_accuracy"]
        >= baseline_metrics["top_1_accuracy"] - 0.05
    ]
    if not eligible:
        return None
    selected = max(
        eligible,
        key=lambda experiment: (
            experiment["metrics"]["macro_f1"],
            experiment["metrics"]["ndcg_at_5"],
        ),
    )
    if selected["metrics"]["macro_f1"] < baseline_metrics["macro_f1"] + 0.01:
        return None
    return str(selected["name"])


def _prepare_experiments(
    users_path: str | Path,
    sessions_path: str | Path,
    config: ExperimentConfig,
) -> _PreparedExperiments:
    users = load_users(users_path)
    temporal_split = chronological_split(users)
    country_index = users.index[users[TARGET_COLUMN].isin(SPECIFIC_COUNTRIES)]
    country_split = _filter_split(temporal_split, country_index)
    LOGGER.info("Country experiment split: %s", country_split.counts())

    account = build_account_features(users)
    vocabulary = learn_session_vocabulary(
        sessions_path,
        users.loc[temporal_split.train, "id"],
        top_k=config.top_k_categories,
    )
    session_features = aggregate_sessions(sessions_path, users["id"], vocabulary)
    combined = combine_account_and_sessions(users["id"], account, session_features)

    LOGGER.info("Building ordered session documents and embeddings")
    texts = load_ordered_session_text(
        sessions_path,
        users["id"],
        max_events=config.max_session_events,
    )
    sequence = fit_sequence_representation(
        texts,
        temporal_split.train,
        max_features=config.sequence_features,
        n_components=config.sequence_components,
        n_clusters=config.sequence_clusters,
        min_df=5,
        random_seed=config.random_seed,
    )
    creative = _build_creative_feature_set(combined, sequence)
    return _PreparedExperiments(
        users,
        temporal_split,
        country_split,
        creative,
        texts,
        sequence,
    )


def _build_creative_feature_set(
    combined: FeatureSet,
    sequence: SequenceRepresentation,
) -> FeatureSet:
    frame = combined.frame.copy()
    for column in sequence.embeddings:
        frame[column] = sequence.embeddings[column]
    frame["sequence_cluster"] = sequence.clusters.astype(str)
    return FeatureSet(
        frame,
        combined.categorical_columns + ("sequence_cluster",),
    )


def _ranker_base_features(
    creative: FeatureSet,
    fit_index: pd.Index,
) -> pd.DataFrame:
    frame = pd.DataFrame(index=creative.frame.index)
    numeric_columns = list(ACCOUNT_NUMERIC_COLUMNS)
    numeric_columns.extend(
        column for column in SESSION_SUMMARY_COLUMNS if column in creative.frame
    )
    numeric_columns.extend(
        column
        for column in creative.frame
        if column.startswith("session_type_") and column.endswith("_share")
    )
    numeric_columns.extend(
        column
        for column in creative.frame
        if column.startswith("session_device_") and column.endswith("_share")
    )
    numeric_columns.extend(
        column for column in creative.frame if column.startswith("sequence_svd_")
    )
    for column in dict.fromkeys(numeric_columns):
        values = pd.to_numeric(creative.frame[column], errors="coerce").fillna(0)
        if column.startswith("session_") and not column.endswith("_share"):
            values = np.log1p(np.clip(values, 0, None))
        frame[column] = values.astype("float32")

    for column in creative.categorical_columns:
        fit_values = creative.frame.loc[fit_index, column].astype(str)
        categories = {value: index for index, value in enumerate(sorted(fit_values.unique()))}
        frame[f"category_{column}"] = (
            creative.frame[column].astype(str).map(categories).fillna(-1).astype("float32")
        )
    return frame


def _ranker_matrix(
    base_features: pd.DataFrame,
    users: pd.DataFrame,
    groups: pd.DataFrame,
    affinity: CountryAffinityEncoder,
    index: pd.Index,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    countries = affinity.countries
    country_count = len(countries)
    user_matrix = base_features.loc[index].to_numpy(dtype=np.float32)
    repeated_users = np.repeat(user_matrix, country_count, axis=0)

    affinity_values = affinity.transform(groups, index)
    affinity_flat = affinity_values.reshape(len(index) * country_count, -1)
    country_code = np.tile(np.arange(country_count, dtype=np.float32), len(index))[:, None]
    log_prior = np.tile(
        np.log(np.clip(affinity.priors, 1e-12, None)).astype(np.float32),
        len(index),
    )[:, None]
    language_match = language_country_match(
        users.loc[index, "language"],
        countries,
    ).reshape(len(index) * country_count, 1)

    matrix = np.concatenate(
        [repeated_users, country_code, log_prior, language_match, affinity_flat],
        axis=1,
    )
    actual = users.loc[index, TARGET_COLUMN].astype(str).to_numpy()
    labels = (actual[:, None] == np.asarray(countries)[None, :]).astype("int8").ravel()
    names = [
        *base_features.columns,
        "candidate_country",
        "candidate_log_prior",
        "language_country_match",
        *(f"affinity_{column}" for column in AFFINITY_COLUMNS),
    ]
    return matrix, labels, names


def _run_ranker(
    base_features: pd.DataFrame,
    users: pd.DataFrame,
    groups: pd.DataFrame,
    affinity: CountryAffinityEncoder,
    split: SplitIndices,
    config: ExperimentConfig,
    output_dir: Path,
) -> dict[str, Any]:
    started = perf_counter()
    train_matrix, train_labels, feature_names = _ranker_matrix(
        base_features,
        users,
        groups,
        affinity,
        split.train,
    )
    tune_matrix, tune_labels, _ = _ranker_matrix(
        base_features,
        users,
        groups,
        affinity,
        split.tune,
    )
    group_train = np.full(len(split.train), len(affinity.countries), dtype=int)
    group_tune = np.full(len(split.tune), len(affinity.countries), dtype=int)
    model = LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=config.ranker_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        reg_lambda=2.0,
        colsample_bytree=0.8,
        random_state=config.random_seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        train_matrix,
        train_labels,
        group=group_train,
        eval_set=[(tune_matrix, tune_labels)],
        eval_group=[group_tune],
        eval_at=[1, 5],
        categorical_feature=[feature_names.index("candidate_country")],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
    )
    raw_scores = model.predict(tune_matrix).reshape(len(split.tune), -1)
    probabilities = softmax(raw_scores, axis=1)
    classes = np.asarray(affinity.countries)
    metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        probabilities,
        classes,
    )
    joblib.dump(model, output_dir / "candidate_ranker.joblib")
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "gain": model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("gain", ascending=False)
    importance.to_csv(output_dir / "candidate_ranker_importance.csv", index=False)
    return {
        "name": "candidate_country_lambdarank",
        "family": "lightgbm_lambdarank",
        "duration_seconds": round(perf_counter() - started, 3),
        "best_iteration": int(model.best_iteration_),
        **_diagnostics(metrics, probabilities, classes),
    }


def _country_probability_column(model: CatBoostClassifier, positive: str) -> int:
    classes = np.asarray(model.classes_).astype(str)
    positions = np.flatnonzero(classes == positive)
    if len(positions) != 1:
        raise AssertionError(f"Model does not expose expected class: {positive}")
    return int(positions[0])


def _fit_hierarchical(
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    config: ExperimentConfig,
) -> tuple[CatBoostClassifier, CatBoostClassifier]:
    gate_targets = users[TARGET_COLUMN].eq("US").astype(int)
    gate = CatBoostClassifier(
        iterations=config.catboost_iterations,
        depth=6,
        learning_rate=0.06,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=config.random_seed,
        allow_writing_files=False,
        verbose=False,
    )
    gate.fit(
        features.frame.loc[split.train],
        gate_targets.loc[split.train],
        cat_features=list(features.categorical_columns),
        eval_set=(features.frame.loc[split.tune], gate_targets.loc[split.tune]),
        early_stopping_rounds=15,
        use_best_model=True,
        verbose=False,
    )

    non_us_train = split.train[~users.loc[split.train, TARGET_COLUMN].eq("US")]
    non_us_tune = split.tune[~users.loc[split.tune, TARGET_COLUMN].eq("US")]
    expert = CatBoostClassifier(
        iterations=config.catboost_iterations,
        depth=6,
        learning_rate=0.06,
        loss_function="MultiClass",
        eval_metric="MultiClass",
        random_seed=config.random_seed,
        allow_writing_files=False,
        verbose=False,
    )
    expert.fit(
        features.frame.loc[non_us_train],
        users.loc[non_us_train, TARGET_COLUMN],
        cat_features=list(features.categorical_columns),
        eval_set=(
            features.frame.loc[non_us_tune],
            users.loc[non_us_tune, TARGET_COLUMN],
        ),
        early_stopping_rounds=15,
        use_best_model=True,
        verbose=False,
    )
    return gate, expert


def _hierarchical_probabilities(
    features: pd.DataFrame,
    gate: CatBoostClassifier,
    expert: CatBoostClassifier,
    bias: float,
) -> tuple[np.ndarray, np.ndarray]:
    gate_probabilities = gate.predict_proba(features)[
        :, _country_probability_column(gate, "1")
    ]
    expert_probabilities = expert.predict_proba(features)
    countries = np.asarray(SPECIFIC_COUNTRIES)
    expert_classes = np.asarray(expert.classes_).astype(str)
    us_position = int(np.flatnonzero(countries == "US")[0])
    adjusted_us = expit(logit(np.clip(gate_probabilities, 1e-6, 1 - 1e-6)) + bias)
    probabilities = np.zeros((len(features), len(countries)), dtype=float)
    probabilities[:, us_position] = adjusted_us
    for expert_index, country in enumerate(expert_classes):
        country_position = int(np.flatnonzero(countries == country)[0])
        probabilities[:, country_position] = (
            1 - adjusted_us
        ) * expert_probabilities[:, expert_index]
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, countries


def _select_hierarchical_bias(
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    gate: CatBoostClassifier,
    expert: CatBoostClassifier,
    baseline_metrics: dict[str, float],
) -> tuple[float, np.ndarray, list[dict[str, Any]]]:
    countries = np.asarray(SPECIFIC_COUNTRIES)

    bias_trials: list[dict[str, Any]] = []
    selected: tuple[float, dict[str, Any], np.ndarray] | None = None
    for bias in np.linspace(-3.0, 0.5, 29):
        probabilities, _ = _hierarchical_probabilities(
            features.frame.loc[split.tune],
            gate,
            expert,
            float(bias),
        )
        metrics = evaluate_probabilities(
            users.loc[split.tune, TARGET_COLUMN],
            probabilities,
            countries,
        )
        compact = compact_metrics(metrics)
        eligible = (
            compact["ndcg_at_5"] >= baseline_metrics["ndcg_at_5"] - 0.01
            and compact["top_1_accuracy"] >= baseline_metrics["top_1_accuracy"] - 0.05
        )
        bias_trials.append({"bias": float(bias), "eligible": eligible, **compact})
        if eligible and (
            selected is None
            or (compact["macro_f1"], compact["ndcg_at_5"])
            > (selected[1]["macro_f1"], selected[1]["ndcg_at_5"])
        ):
            selected = (float(bias), compact, probabilities)

    if selected is None:
        selected_bias = 0.0
        selected_probabilities, _ = _hierarchical_probabilities(
            features.frame.loc[split.tune],
            gate,
            expert,
            selected_bias,
        )
    else:
        selected_bias, _, selected_probabilities = selected
    return selected_bias, selected_probabilities, bias_trials


def _run_hierarchical(
    features: FeatureSet,
    users: pd.DataFrame,
    split: SplitIndices,
    baseline_metrics: dict[str, float],
    config: ExperimentConfig,
) -> dict[str, Any]:
    started = perf_counter()
    gate, expert = _fit_hierarchical(features, users, split, config)
    selected_bias, selected_probabilities, bias_trials = _select_hierarchical_bias(
        features,
        users,
        split,
        gate,
        expert,
        baseline_metrics,
    )
    countries = np.asarray(SPECIFIC_COUNTRIES)
    selected_metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        selected_probabilities,
        countries,
    )
    return {
        "name": "hierarchical_us_non_us_catboost",
        "family": "catboost_mixture_of_experts",
        "duration_seconds": round(perf_counter() - started, 3),
        "selected_gate_logit_bias": selected_bias,
        "gate_best_iteration": int(gate.get_best_iteration() + 1),
        "expert_best_iteration": int(expert.get_best_iteration() + 1),
        "bias_trials": bias_trials,
        **_diagnostics(selected_metrics, selected_probabilities, countries),
    }


def _text_frame(
    creative: FeatureSet,
    texts: pd.Series,
) -> tuple[pd.DataFrame, list[str]]:
    columns = [*creative.categorical_columns, *ACCOUNT_NUMERIC_COLUMNS]
    columns.extend(column for column in SESSION_SUMMARY_COLUMNS if column in creative.frame)
    frame = creative.frame.loc[:, columns].copy()
    frame["session_text"] = texts
    return frame, list(creative.categorical_columns)


def _run_catboost_text(
    creative: FeatureSet,
    texts: pd.Series,
    users: pd.DataFrame,
    split: SplitIndices,
    config: ExperimentConfig,
) -> dict[str, Any]:
    started = perf_counter()
    frame, categorical = _text_frame(creative, texts)
    model = CatBoostClassifier(
        iterations=config.catboost_iterations,
        depth=6,
        learning_rate=0.06,
        loss_function="MultiClass",
        eval_metric="MultiClass",
        random_seed=config.random_seed,
        allow_writing_files=False,
        verbose=False,
    )
    try:
        model.fit(
            frame.loc[split.train],
            users.loc[split.train, TARGET_COLUMN],
            cat_features=categorical,
            text_features=["session_text"],
            eval_set=(frame.loc[split.tune], users.loc[split.tune, TARGET_COLUMN]),
            early_stopping_rounds=15,
            use_best_model=True,
            verbose=False,
        )
        probabilities = model.predict_proba(frame.loc[split.tune])
        classes = np.asarray(model.classes_).astype(str)
        metrics = evaluate_probabilities(
            users.loc[split.tune, TARGET_COLUMN],
            probabilities,
            classes,
        )
        return {
            "name": "catboost_ordered_session_text",
            "family": "catboost_text",
            "duration_seconds": round(perf_counter() - started, 3),
            "best_iteration": int(model.get_best_iteration() + 1),
            **_diagnostics(metrics, probabilities, classes),
        }
    except Exception as error:  # CatBoost text support varies by build.
        return {
            "name": "catboost_ordered_session_text",
            "family": "catboost_text",
            "duration_seconds": round(perf_counter() - started, 3),
            "error": f"{type(error).__name__}: {error}",
        }


class _SequenceDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        sequences: np.ndarray,
        lengths: np.ndarray,
        tabular: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.sequences = torch.from_numpy(sequences)
        self.lengths = torch.from_numpy(lengths)
        self.tabular = torch.from_numpy(tabular)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return (
            self.sequences[index],
            self.lengths[index],
            self.tabular[index],
            self.labels[index],
        )


class _JourneyGRU(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        tabular_features: int,
        country_count: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.encoder = nn.GRU(32, 64, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(64 + tabular_features, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, country_count),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        tabular: torch.Tensor,
    ) -> torch.Tensor:
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        return self.classifier(torch.cat([hidden[-1], tabular], dim=1))


def _sequence_vocabulary(
    texts: pd.Series,
    fit_index: pd.Index,
    limit: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts.loc[fit_index]:
        counts.update(str(text).split())
    return {
        token: index + 2
        for index, (token, _) in enumerate(counts.most_common(limit - 2))
    }


def _encode_sequences(
    texts: pd.Series,
    index: pd.Index,
    vocabulary: dict[str, int],
    max_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.zeros((len(index), max_tokens), dtype=np.int64)
    lengths = np.ones(len(index), dtype=np.int64)
    for row, text in enumerate(texts.loc[index]):
        tokens = str(text).split()[-max_tokens:]
        encoded = [vocabulary.get(token, 1) for token in tokens] or [1]
        matrix[row, : len(encoded)] = encoded
        lengths[row] = len(encoded)
    return matrix, lengths


def _run_torch_gru(
    texts: pd.Series,
    base_features: pd.DataFrame,
    users: pd.DataFrame,
    split: SplitIndices,
    config: ExperimentConfig,
    output_dir: Path,
) -> dict[str, Any]:
    started = perf_counter()
    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    vocabulary = _sequence_vocabulary(
        texts,
        split.train,
        config.torch_vocabulary,
    )
    train_sequences, train_lengths = _encode_sequences(
        texts,
        split.train,
        vocabulary,
        config.torch_max_tokens,
    )
    tune_sequences, tune_lengths = _encode_sequences(
        texts,
        split.tune,
        vocabulary,
        config.torch_max_tokens,
    )
    scaler = StandardScaler()
    train_tabular = scaler.fit_transform(base_features.loc[split.train]).astype("float32")
    tune_tabular = scaler.transform(base_features.loc[split.tune]).astype("float32")
    countries = np.asarray(SPECIFIC_COUNTRIES)
    class_lookup = {country: index for index, country in enumerate(countries)}
    train_labels = (
        users.loc[split.train, TARGET_COLUMN].map(class_lookup).to_numpy(dtype=np.int64)
    )
    tune_labels = (
        users.loc[split.tune, TARGET_COLUMN].map(class_lookup).to_numpy(dtype=np.int64)
    )
    train_data = _SequenceDataset(
        train_sequences,
        train_lengths,
        train_tabular,
        train_labels,
    )
    tune_data = _SequenceDataset(
        tune_sequences,
        tune_lengths,
        tune_tabular,
        tune_labels,
    )
    generator = torch.Generator().manual_seed(config.random_seed)
    train_loader = DataLoader(
        train_data,
        batch_size=512,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    tune_loader = DataLoader(tune_data, batch_size=1024, shuffle=False, num_workers=0)
    model = _JourneyGRU(
        len(vocabulary) + 2,
        train_tabular.shape[1],
        len(countries),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    for _ in range(config.torch_epochs):
        for tokens, lengths, tabular, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(tokens, lengths, tabular), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    probability_batches: list[np.ndarray] = []
    with torch.no_grad():
        for tokens, lengths, tabular, _ in tune_loader:
            logits = model(tokens, lengths, tabular)
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(probability_batches)
    metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        probabilities,
        countries,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "scaler": scaler,
            "config": asdict(config),
        },
        output_dir / "journey_gru.pt",
    )
    return {
        "name": "pytorch_journey_gru",
        "family": "pytorch_gru",
        "duration_seconds": round(perf_counter() - started, 3),
        "epochs": config.torch_epochs,
        "vocabulary_size": len(vocabulary) + 2,
        **_diagnostics(metrics, probabilities, countries),
    }


def run_experiments(
    users_path: str | Path,
    sessions_path: str | Path,
    output_dir: str | Path,
    config: ExperimentConfig | None = None,
) -> dict[str, Any]:
    resolved = config or ExperimentConfig()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    prepared = _prepare_experiments(users_path, sessions_path, resolved)
    users = prepared.users
    temporal_split = prepared.temporal_split
    split = prepared.country_split
    texts = prepared.texts
    sequence = prepared.sequence
    creative = prepared.creative_features
    groups = build_affinity_groups(users, sequence.clusters)
    affinity = CountryAffinityEncoder.fit(
        groups,
        users[TARGET_COLUMN],
        split.train,
        SPECIFIC_COUNTRIES,
        smoothing=50,
    )
    base_features = _ranker_base_features(creative, temporal_split.train)

    baseline_model = FrequencyBaseline().fit(users.loc[split.train, TARGET_COLUMN])
    baseline_probabilities = baseline_model.predict_proba(len(split.tune))
    baseline_full_metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        baseline_probabilities,
        baseline_model.classes_,
    )
    baseline = {
        "name": "country_frequency",
        "family": "frequency",
        "duration_seconds": 0.0,
        **_diagnostics(
            baseline_full_metrics,
            baseline_probabilities,
            np.asarray(baseline_model.classes_),
        ),
    }
    experiments = [baseline]

    LOGGER.info("Running candidate-country LambdaRank")
    experiments.append(
        _run_ranker(
            base_features,
            users,
            groups,
            affinity,
            split,
            resolved,
            destination,
        )
    )
    LOGGER.info("Running hierarchical country experts")
    experiments.append(
        _run_hierarchical(
            creative,
            users,
            split,
            baseline["metrics"],
            resolved,
        )
    )
    LOGGER.info("Running CatBoost ordered-session text")
    experiments.append(_run_catboost_text(creative, texts, users, split, resolved))
    LOGGER.info("Running compact PyTorch journey GRU")
    experiments.append(
        _run_torch_gru(
            texts,
            base_features,
            users,
            split,
            resolved,
            destination,
        )
    )

    selected_for_holdout = _select_for_holdout(experiments[1:], baseline["metrics"])

    payload = {
        "selection_policy": {
            "objective": "maximize May macro-F1",
            "guardrails": {
                "ndcg_at_5_drop_max": 0.01,
                "top_1_accuracy_drop_max": 0.05,
                "minimum_macro_f1_gain_for_holdout": 0.01,
            },
        },
        "config": asdict(resolved),
        "split_counts": split.counts(),
        "sequence": sequence_metadata(sequence),
        "experiments": experiments,
        "selected_for_holdout": selected_for_holdout,
    }
    (destination / "creative_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    rows = [
        {
            "name": experiment["name"],
            "family": experiment["family"],
            "duration_seconds": experiment["duration_seconds"],
            **experiment.get("metrics", {}),
            "top_1_class_count": experiment.get("top_1_class_count"),
            "error": experiment.get("error"),
        }
        for experiment in experiments
    ]
    pd.DataFrame(rows).to_csv(destination / "creative_experiment_table.csv", index=False)
    return payload


def run_selected_holdout(
    users_path: str | Path,
    sessions_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate the May-selected hierarchy once on June without reselection."""

    destination = Path(output_dir)
    selection_path = destination / "creative_metrics.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            "Run the May experiment suite before requesting selected holdout evaluation"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_name = selection.get("selected_for_holdout")
    expected_name = "hierarchical_us_non_us_catboost"
    if selected_name != expected_name:
        raise ValueError(
            f"May selection was {selected_name!r}; only {expected_name!r} is supported"
        )
    config = ExperimentConfig(**selection["config"])
    selected_record = next(
        experiment
        for experiment in selection["experiments"]
        if experiment["name"] == selected_name
    )
    selected_bias = float(selected_record["selected_gate_logit_bias"])

    prepared = _prepare_experiments(users_path, sessions_path, config)
    users = prepared.users
    split = prepared.country_split
    features = prepared.creative_features

    baseline_model = FrequencyBaseline().fit(users.loc[split.train, TARGET_COLUMN])
    baseline_tune_probabilities = baseline_model.predict_proba(len(split.tune))
    baseline_tune_metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        baseline_tune_probabilities,
        baseline_model.classes_,
    )

    started = perf_counter()
    gate, expert = _fit_hierarchical(features, users, split, config)
    tune_probabilities, countries = _hierarchical_probabilities(
        features.frame.loc[split.tune],
        gate,
        expert,
        selected_bias,
    )
    reproduced_tune_metrics = evaluate_probabilities(
        users.loc[split.tune, TARGET_COLUMN],
        tune_probabilities,
        countries,
    )
    holdout_probabilities, _ = _hierarchical_probabilities(
        features.frame.loc[split.holdout],
        gate,
        expert,
        selected_bias,
    )
    holdout_metrics = evaluate_probabilities(
        users.loc[split.holdout, TARGET_COLUMN],
        holdout_probabilities,
        countries,
    )
    baseline_holdout_probabilities = baseline_model.predict_proba(len(split.holdout))
    baseline_holdout_metrics = evaluate_probabilities(
        users.loc[split.holdout, TARGET_COLUMN],
        baseline_holdout_probabilities,
        baseline_model.classes_,
    )
    baseline_compact = compact_metrics(baseline_holdout_metrics)
    candidate_compact = compact_metrics(holdout_metrics)
    clears_guardrails = (
        candidate_compact["macro_f1"] >= baseline_compact["macro_f1"] + 0.01
        and candidate_compact["ndcg_at_5"] >= baseline_compact["ndcg_at_5"] - 0.01
        and candidate_compact["top_1_accuracy"]
        >= baseline_compact["top_1_accuracy"] - 0.05
    )

    gate.save_model(destination / "hierarchical_gate.cbm")
    expert.save_model(destination / "hierarchical_non_us_expert.cbm")
    payload = {
        "evaluation_protocol": {
            "model_selected_on": "May 2014",
            "holdout_evaluated_on": "June 2014",
            "selection_frozen_before_holdout": True,
            "selected_model": selected_name,
            "selected_gate_logit_bias": selected_bias,
        },
        "split_counts": split.counts(),
        "duration_seconds": round(perf_counter() - started, 3),
        "baseline": {
            "tuning": _diagnostics(
                baseline_tune_metrics,
                baseline_tune_probabilities,
                np.asarray(baseline_model.classes_),
            ),
            "holdout": _diagnostics(
                baseline_holdout_metrics,
                baseline_holdout_probabilities,
                np.asarray(baseline_model.classes_),
            ),
        },
        "selected_model": {
            "tuning_reproduction": _diagnostics(
                reproduced_tune_metrics,
                tune_probabilities,
                countries,
            ),
            "holdout": _diagnostics(
                holdout_metrics,
                holdout_probabilities,
                countries,
            ),
            "gate_best_iteration": int(gate.get_best_iteration() + 1),
            "expert_best_iteration": int(expert.get_best_iteration() + 1),
        },
        "holdout_guardrails": {
            "minimum_macro_f1_gain": 0.01,
            "maximum_ndcg_at_5_drop": 0.01,
            "maximum_top_1_accuracy_drop": 0.05,
            "cleared": clears_guardrails,
        },
        "model_artifacts": {
            "gate": "hierarchical_gate.cbm",
            "non_us_expert": "hierarchical_non_us_expert.cbm",
            "preprocessing": (
                "Rebuild account, session aggregate, and train-scoped sequence "
                "features with the recorded experiment configuration."
            ),
        },
    }
    (destination / "selected_holdout_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload


def promote_selected_hierarchy(
    users_path: str | Path,
    sessions_path: str | Path,
    experiment_dir: str | Path,
    artifact_dir: str | Path,
) -> dict[str, Any]:
    """Refit the accepted hierarchy on all labels and update the serving bundle."""

    experiments = Path(experiment_dir)
    holdout_path = experiments / "selected_holdout_metrics.json"
    selection_path = experiments / "creative_metrics.json"
    if not holdout_path.is_file() or not selection_path.is_file():
        raise FileNotFoundError(
            "Promotion requires recorded May selection and June holdout evidence"
        )
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not holdout["holdout_guardrails"]["cleared"]:
        raise ValueError("The selected hierarchy did not clear holdout guardrails")
    expected_name = "hierarchical_us_non_us_catboost"
    if selection.get("selected_for_holdout") != expected_name:
        raise ValueError("The recorded May selection is not the supported hierarchy")

    artifact = load_artifact(artifact_dir)
    users = load_users(users_path)
    user_ids = users["id"].astype(str).tolist()
    if user_ids != artifact.feature_store.index.astype(str).tolist():
        raise ValueError("Serving lookup IDs do not align with the supplied users in row order")

    config = ExperimentConfig(**selection["config"])
    texts = load_ordered_session_text(
        sessions_path,
        users["id"],
        max_events=config.max_session_events,
    )
    sequence = fit_sequence_representation(
        texts,
        users.index,
        max_features=config.sequence_features,
        n_components=config.sequence_components,
        n_clusters=config.sequence_clusters,
        min_df=5,
        random_seed=config.random_seed,
    )
    booking_feature_columns = list(
        artifact.metadata.get(
            "booking_feature_columns",
            artifact.metadata["feature_columns"],
        )
    )
    original_frame = artifact.feature_store.loc[user_ids, booking_feature_columns].copy()
    original_frame = original_frame.reset_index(drop=True)
    original_frame.index = users.index
    original_features = FeatureSet(
        original_frame,
        tuple(
            column
            for column in artifact.metadata["categorical_columns"]
            if column in booking_feature_columns
        ),
    )
    creative = _build_creative_feature_set(original_features, sequence)

    country_index = users.index[users[TARGET_COLUMN].isin(SPECIFIC_COUNTRIES)]
    gate_iterations = int(holdout["selected_model"]["gate_best_iteration"])
    expert_iterations = int(holdout["selected_model"]["expert_best_iteration"])
    gate = CatBoostClassifier(
        iterations=gate_iterations,
        depth=6,
        learning_rate=0.06,
        loss_function="Logloss",
        random_seed=config.random_seed,
        allow_writing_files=False,
        verbose=False,
    )
    gate.fit(
        creative.frame.loc[country_index],
        users.loc[country_index, TARGET_COLUMN].eq("US").astype(int),
        cat_features=list(creative.categorical_columns),
        verbose=False,
    )
    non_us_index = country_index[~users.loc[country_index, TARGET_COLUMN].eq("US")]
    expert = CatBoostClassifier(
        iterations=expert_iterations,
        depth=6,
        learning_rate=0.06,
        loss_function="MultiClass",
        random_seed=config.random_seed,
        allow_writing_files=False,
        verbose=False,
    )
    expert.fit(
        creative.frame.loc[non_us_index],
        users.loc[non_us_index, TARGET_COLUMN],
        cat_features=list(creative.categorical_columns),
        verbose=False,
    )
    gate_bias = float(holdout["evaluation_protocol"]["selected_gate_logit_bias"])
    serving_probabilities, serving_classes = _hierarchical_probabilities(
        creative.frame,
        gate,
        expert,
        gate_bias,
    )
    serving_predictions = serving_classes[np.argmax(serving_probabilities, axis=1)]
    serving_labels, serving_counts = np.unique(serving_predictions, return_counts=True)
    serving_top_1_counts = {
        str(label): int(count)
        for label, count in zip(serving_labels, serving_counts, strict=True)
    }
    non_us_positions = np.flatnonzero(serving_predictions != "US")
    sample_user_id = (
        str(users.iloc[int(non_us_positions[0])]["id"])
        if len(non_us_positions)
        else str(users.iloc[0]["id"])
    )

    destination = Path(artifact_dir)
    gate_file = "hierarchical_gate.cbm"
    expert_file = "hierarchical_non_us_expert.cbm"
    gate.save_model(destination / gate_file)
    expert.save_model(destination / expert_file)
    feature_store = creative.frame.reset_index(drop=True).copy()
    feature_store.insert(0, "id", users["id"].reset_index(drop=True))
    temporary_store = destination / "feature_store.promoted.parquet"
    feature_store.to_parquet(temporary_store, index=False, compression="zstd")
    temporary_store.replace(destination / artifact.metadata["feature_store_file"])

    metadata = dict(artifact.metadata)
    metadata.update(
        {
            "model_family": "hierarchical_catboost",
            "model_name": expected_name,
            "model_file": gate_file,
            "non_us_model_file": expert_file,
            "country_gate_logit_bias": gate_bias,
            "selected_best_iteration": gate_iterations,
            "non_us_expert_best_iteration": expert_iterations,
            "feature_scope": "account+sessions+ordered_session_sequence",
            "feature_columns": list(creative.frame.columns),
            "booking_feature_columns": booking_feature_columns,
            "country_feature_columns": list(creative.frame.columns),
            "categorical_columns": list(creative.categorical_columns),
            "numeric_columns": list(creative.numeric_columns),
            "sequence_preprocessing": {
                **sequence_metadata(sequence),
                "fit_scope": "all users after final holdout evaluation",
                "serving_mode": "precomputed target-free feature lookup",
            },
            "sample_user_id": sample_user_id,
            "serving_top_1_prediction_counts": serving_top_1_counts,
        }
    )
    metadata["model_version"] = _version_id(
        {
            "model_name": expected_name,
            "gate_iterations": gate_iterations,
            "expert_iterations": expert_iterations,
            "gate_logit_bias": metadata["country_gate_logit_bias"],
            "feature_columns": metadata["feature_columns"],
            "data_fingerprints": metadata["data_fingerprints"],
        }
    )
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    metrics_path = destination / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics["selected_model"] != expected_name:
        metrics["previous_country_model"] = {
            "name": metrics["selected_model"],
            "tuning_metrics": metrics["selected_tuning_metrics"],
            "holdout_metrics": metrics["selected_holdout_metrics"],
        }
    elif metrics.get("previous_country_model", {}).get("name") == expected_name:
        previous_name = "country_catboost_d6_lr08_l2_3"
        previous_tuning = next(
            experiment["metrics"]
            for experiment in metrics["experiments"]
            if experiment["name"] == previous_name
        )
        previous_holdout = next(
            comparison["detailed_metrics"]
            for comparison in metrics["holdout_comparisons"]
            if comparison["name"] == previous_name
        )
        metrics["previous_country_model"] = {
            "name": previous_name,
            "tuning_metrics": previous_tuning,
            "holdout_metrics": previous_holdout,
        }
    creative_scopes = {
        "candidate_country_lambdarank": "account+sessions+sequence+affinities",
        "hierarchical_us_non_us_catboost": "account+sessions+sequence",
        "catboost_ordered_session_text": "account+sessions+ordered_session_text",
        "pytorch_journey_gru": "account+sessions+ordered_session_sequence",
    }
    metrics["experiments"] = [
        experiment
        for experiment in metrics["experiments"]
        if experiment["name"] not in creative_scopes
    ]
    for experiment in metrics["experiments"]:
        experiment["selected"] = False
    for experiment in selection["experiments"]:
        if experiment["name"] == "country_frequency":
            continue
        record = dict(experiment)
        record.update(
            {
                "feature_scope": creative_scopes[experiment["name"]],
                "evaluation_split": "may_2014_specific_country_tuning",
                "selected": experiment["name"] == expected_name,
            }
        )
        metrics["experiments"].append(record)
    selected_tuning = holdout["selected_model"]["tuning_reproduction"]
    selected_holdout = holdout["selected_model"]["holdout"]
    selected_tuning_full = {
        **selected_tuning["metrics"],
        "per_class": selected_tuning["per_class"],
        "classes": selected_tuning["classes"],
        "confusion_matrix": selected_tuning["confusion_matrix"],
    }
    selected_holdout_full = {
        **selected_holdout["metrics"],
        "per_class": selected_holdout["per_class"],
        "classes": selected_holdout["classes"],
        "confusion_matrix": selected_holdout["confusion_matrix"],
    }
    metrics["holdout_comparisons"] = [
        comparison
        for comparison in metrics["holdout_comparisons"]
        if comparison["name"] != expected_name
    ]
    for comparison in metrics["holdout_comparisons"]:
        comparison["selected_on_tuning"] = False
    metrics["holdout_comparisons"].append(
        {
            "name": expected_name,
            "family": "catboost_mixture_of_experts",
            "feature_scope": "account+sessions+sequence",
            "evaluation_split": "june_2014_specific_country_holdout",
            "duration_seconds": holdout["duration_seconds"],
            "best_iteration": gate_iterations,
            "metrics": selected_holdout["metrics"],
            "detailed_metrics": selected_holdout_full,
            "selected_on_tuning": True,
        }
    )
    metrics.update(
        {
            "selection_metric": "macro_f1_with_ndcg_and_accuracy_guardrails",
            "selection_tie_breaker": "ndcg_at_5",
            "selected_model": expected_name,
            "selected_tuning_metrics": selected_tuning_full,
            "selected_holdout_metrics": selected_holdout_full,
            "creative_selection_policy": selection["selection_policy"],
            "creative_experiments": selection["experiments"],
            "creative_holdout_guardrails": holdout["holdout_guardrails"],
        }
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    run_config_path = destination / "run_config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    run_config["creative_country_promotion"] = {
        "configuration": asdict(config),
        "gate_iterations": gate_iterations,
        "expert_iterations": expert_iterations,
        "gate_logit_bias": metadata["country_gate_logit_bias"],
        "selection_evidence": str(selection_path),
        "holdout_evidence": str(holdout_path),
    }
    run_config_path.write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, required=True)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranker-estimators", type=int, default=300)
    parser.add_argument("--catboost-iterations", type=int, default=75)
    parser.add_argument("--torch-epochs", type=int, default=4)
    parser.add_argument(
        "--selected-holdout",
        action="store_true",
        help="Evaluate the already recorded May-selected hierarchy once on June",
    )
    parser.add_argument(
        "--promote-artifact",
        type=Path,
        help="Refit the accepted hierarchy and update this serving artifact directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.promote_artifact is not None:
        metadata = promote_selected_hierarchy(
            args.users,
            args.sessions,
            args.output,
            args.promote_artifact,
        )
        summary = {
            "artifact": str(args.promote_artifact),
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
        }
    elif args.selected_holdout:
        payload = run_selected_holdout(args.users, args.sessions, args.output)
        summary = {
            "output": str(args.output),
            "selected_model": payload["evaluation_protocol"]["selected_model"],
            "holdout_metrics": payload["selected_model"]["holdout"]["metrics"],
            "holdout_guardrails": payload["holdout_guardrails"],
        }
    else:
        payload = run_experiments(
            args.users,
            args.sessions,
            args.output,
            ExperimentConfig(
                ranker_estimators=args.ranker_estimators,
                catboost_iterations=args.catboost_iterations,
                torch_epochs=args.torch_epochs,
            ),
        )
        summary = {
            "output": str(args.output),
            "selected_for_holdout": payload["selected_for_holdout"],
            "experiments": [
                {
                    "name": experiment["name"],
                    "metrics": experiment.get("metrics"),
                    "error": experiment.get("error"),
                }
                for experiment in payload["experiments"]
            ],
        }
    print(
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    main()
