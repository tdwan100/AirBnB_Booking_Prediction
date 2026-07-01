"""Chronological validation and multiclass ranking metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

TRAIN_END = pd.Timestamp("2014-05-01")
TUNE_END = pd.Timestamp("2014-06-01")


@dataclass(frozen=True)
class SplitIndices:
    """Row indices for fit, model-selection, and one-time holdout partitions."""

    train: pd.Index
    tune: pd.Index
    holdout: pd.Index

    def counts(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "tune": len(self.tune),
            "holdout": len(self.holdout),
        }


@dataclass(frozen=True)
class RollingFold:
    """One expanding-window temporal validation fold."""

    name: str
    train: pd.Index
    validation: pd.Index


def chronological_split(users: pd.DataFrame) -> SplitIndices:
    """Split users by account creation, preserving future-facing validation."""

    created = users["date_account_created"]
    train = users.index[created < TRAIN_END]
    tune = users.index[(created >= TRAIN_END) & (created < TUNE_END)]
    holdout = users.index[created >= TUNE_END]
    split = SplitIndices(train=train, tune=tune, holdout=holdout)

    if min(split.counts().values()) == 0:
        raise ValueError(f"Chronological split contains an empty partition: {split.counts()}")
    combined = train.append(tune).append(holdout)
    if len(combined) != len(users) or not combined.is_unique:
        raise AssertionError("Chronological partitions must cover each user exactly once")
    if created.loc[train].max() >= created.loc[tune].min():
        raise AssertionError("Training dates overlap tuning dates")
    if created.loc[tune].max() >= created.loc[holdout].min():
        raise AssertionError("Tuning dates overlap holdout dates")
    return split


def rolling_month_folds(
    users: pd.DataFrame,
    *,
    holdout_start: pd.Timestamp = TUNE_END,
    max_folds: int = 4,
) -> list[RollingFold]:
    """Build expanding monthly folds strictly before the final holdout."""

    if max_folds < 1:
        raise ValueError("max_folds must be positive")
    created = users["date_account_created"]
    eligible_months = sorted(
        created.loc[created < holdout_start].dt.to_period("M").unique()
    )
    folds: list[RollingFold] = []
    for month in eligible_months:
        start = month.start_time
        end = (month + 1).start_time
        train = users.index[created < start]
        validation = users.index[(created >= start) & (created < end)]
        if len(train) and len(validation):
            folds.append(
                RollingFold(
                    name=str(month),
                    train=train,
                    validation=validation,
                )
            )
    if not folds:
        raise ValueError("No rolling temporal folds can be constructed")
    return folds[-max_folds:]


def calibration_bins(
    y_true: pd.Series | np.ndarray | list[int],
    probabilities: pd.Series | np.ndarray | list[float],
    *,
    bins: int = 10,
) -> list[dict[str, float | int]]:
    """Summarize binary reliability using fixed-width probability bins."""

    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if bins < 2:
        raise ValueError("bins must be at least two")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.digitize(scores, edges[1:-1]), bins - 1)
    output: list[dict[str, float | int]] = []
    for index in range(bins):
        mask = indices == index
        if not mask.any():
            continue
        output.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": int(mask.sum()),
                "mean_probability": float(scores[mask].mean()),
                "observed_rate": float(truth[mask].mean()),
            }
        )
    return output


def expected_calibration_error(
    y_true: pd.Series | np.ndarray | list[int],
    probabilities: pd.Series | np.ndarray | list[float],
    *,
    bins: int = 10,
) -> float:
    """Return weighted absolute calibration error."""

    rows = calibration_bins(y_true, probabilities, bins=bins)
    total = sum(int(row["count"]) for row in rows)
    return float(
        sum(
            int(row["count"])
            * abs(float(row["mean_probability"]) - float(row["observed_rate"]))
            for row in rows
        )
        / total
    )


def ranked_labels(
    probabilities: np.ndarray,
    classes: np.ndarray | list[str] | tuple[str, ...],
    *,
    k: int = 5,
) -> np.ndarray:
    """Return stable, descending top-k class labels for each probability row."""

    matrix = np.asarray(probabilities, dtype=float)
    labels = np.asarray(classes, dtype=str)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Probability columns must match the supplied classes")
    if not 1 <= k <= len(labels):
        raise ValueError("k must be between one and the number of classes")
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :k]
    return labels[order]


def ndcg_at_k(
    y_true: pd.Series | np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str] | tuple[str, ...],
    *,
    k: int = 5,
) -> float:
    """Compute NDCG@k when each user has one relevant destination."""

    truth = np.asarray(y_true, dtype=str)
    ranking = ranked_labels(probabilities, classes, k=k)
    matches = ranking == truth[:, None]
    found = matches.any(axis=1)
    ranks = matches.argmax(axis=1) + 1
    scores = np.where(found, 1.0 / np.log2(ranks + 1), 0.0)
    return float(scores.mean())


def evaluate_probabilities(
    y_true: pd.Series | np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str] | tuple[str, ...],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Calculate aggregate, ranking, and per-class evaluation evidence."""

    truth = np.asarray(y_true, dtype=str)
    matrix = np.asarray(probabilities, dtype=float)
    labels = np.asarray(classes, dtype=str)
    if len(truth) != len(matrix):
        raise ValueError("Targets and probability rows must have equal length")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Probabilities must be finite and non-negative")
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError("Each probability row must sum to one")

    predictions = labels[np.argmax(matrix, axis=1)]
    truth_positions = pd.Categorical(truth, categories=labels).codes
    if (truth_positions < 0).any():
        unknown = sorted(set(truth) - set(labels))
        raise ValueError(f"Targets contain classes absent from probabilities: {unknown}")
    one_hot = np.eye(len(labels), dtype=float)[truth_positions]
    confidence = matrix.max(axis=1)
    correctness = predictions == truth
    precision, recall, class_f1, support = precision_recall_fscore_support(
        truth,
        predictions,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(class_f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    effective_k = min(k, len(labels))
    return {
        "ndcg_at_5": ndcg_at_k(truth, matrix, labels, k=effective_k),
        "top_5_recall": float(
            (ranked_labels(matrix, labels, k=effective_k) == truth[:, None]).any(axis=1).mean()
        ),
        "top_1_accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(
            f1_score(
                truth,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(log_loss(truth, matrix, labels=labels)),
        "multiclass_brier": float(np.mean(np.sum((matrix - one_hot) ** 2, axis=1))),
        "top_label_ece": expected_calibration_error(correctness.astype(int), confidence),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
        "classes": labels.tolist(),
    }


def compact_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Return the scalar fields used in experiment comparisons."""

    return {
        key: float(metrics[key])
        for key in (
            "ndcg_at_5",
            "top_5_recall",
            "top_1_accuracy",
            "macro_f1",
            "log_loss",
            "multiclass_brier",
            "top_label_ece",
        )
        if key in metrics
    }


def evaluate_booking_probabilities(
    y_true: pd.Series | np.ndarray | list[int],
    booking_probabilities: pd.Series | np.ndarray | list[float],
) -> dict[str, float]:
    """Evaluate the separate probability that a user makes any booking."""

    truth = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(booking_probabilities, dtype=float)
    if truth.shape != probabilities.shape:
        raise ValueError("Booking targets and probabilities must have equal shape")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Booking probabilities must be finite and between zero and one")
    predictions = probabilities >= 0.5
    positive_rate = float(truth.mean())
    top_threshold = float(np.quantile(probabilities, 0.9))
    top_positions = probabilities >= top_threshold
    top_rate = float(truth[top_positions].mean())
    return {
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "brier_score": float(brier_score_loss(truth, probabilities)),
        "log_loss": float(log_loss(truth, probabilities, labels=[0, 1])),
        "accuracy_at_0_5": float(accuracy_score(truth, predictions)),
        "precision_at_0_5": float(precision_score(truth, predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(truth, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(truth, predictions, zero_division=0)),
        "expected_calibration_error": expected_calibration_error(truth, probabilities),
        "top_decile_booking_rate": top_rate,
        "top_decile_lift": float(top_rate / positive_rate) if positive_rate else 0.0,
        "booking_rate": positive_rate,
    }


def bootstrap_multiclass_intervals(
    y_true: pd.Series | np.ndarray | list[str],
    probabilities: np.ndarray,
    classes: np.ndarray | list[str] | tuple[str, ...],
    *,
    samples: int = 300,
    random_seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap confidence intervals for aggregate multiclass metrics."""

    truth = np.asarray(y_true, dtype=str)
    matrix = np.asarray(probabilities, dtype=float)
    labels = np.asarray(classes, dtype=str)
    if samples < 20:
        raise ValueError("samples must be at least 20")
    generator = np.random.default_rng(random_seed)
    collected = {
        key: []
        for key in (
            "ndcg_at_5",
            "top_5_recall",
            "top_1_accuracy",
            "macro_f1",
            "log_loss",
            "multiclass_brier",
            "top_label_ece",
        )
    }
    for _ in range(samples):
        positions = generator.integers(0, len(truth), len(truth))
        metrics = evaluate_probabilities(
            truth[positions],
            matrix[positions],
            labels,
        )
        for key in collected:
            collected[key].append(float(metrics[key]))
    return {
        key: {
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
        }
        for key, values in collected.items()
    }


def bootstrap_booking_intervals(
    y_true: pd.Series | np.ndarray | list[int],
    probabilities: pd.Series | np.ndarray | list[float],
    *,
    samples: int = 300,
    random_seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap confidence intervals for binary booking evidence."""

    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if samples < 20:
        raise ValueError("samples must be at least 20")
    generator = np.random.default_rng(random_seed)
    collected = {
        key: []
        for key in (
            "roc_auc",
            "average_precision",
            "brier_score",
            "log_loss",
            "accuracy_at_0_5",
            "top_decile_lift",
        )
    }
    while len(collected["roc_auc"]) < samples:
        positions = generator.integers(0, len(truth), len(truth))
        if np.unique(truth[positions]).size < 2:
            continue
        metrics = evaluate_booking_probabilities(truth[positions], scores[positions])
        for key in collected:
            collected[key].append(float(metrics[key]))
    return {
        key: {
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
        }
        for key, values in collected.items()
    }
