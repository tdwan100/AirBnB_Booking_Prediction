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
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
        "classes": labels.tolist(),
    }


def compact_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Return the scalar fields used in experiment comparisons."""

    return {
        key: float(metrics[key])
        for key in ("ndcg_at_5", "top_1_accuracy", "macro_f1", "log_loss")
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
    return {
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "brier_score": float(brier_score_loss(truth, probabilities)),
        "log_loss": float(log_loss(truth, probabilities, labels=[0, 1])),
        "accuracy_at_0_5": float(accuracy_score(truth, predictions)),
        "booking_rate": float(truth.mean()),
    }
