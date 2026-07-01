from pathlib import Path

import numpy as np

from airbnb_country.baselines import FrequencyBaseline, make_sgd_pipeline
from airbnb_country.data import load_users
from airbnb_country.evaluation import (
    bootstrap_booking_intervals,
    bootstrap_multiclass_intervals,
    chronological_split,
    evaluate_booking_probabilities,
    evaluate_probabilities,
    ndcg_at_k,
    ranked_labels,
    rolling_month_folds,
)
from airbnb_country.features import build_account_features

FIXTURES = Path(__file__).parent / "fixtures"


def test_chronological_split_boundaries() -> None:
    users = load_users(FIXTURES / "users.csv")
    split = chronological_split(users)

    assert split.counts() == {"train": 3, "tune": 2, "holdout": 3}
    assert users.loc[split.train, "date_account_created"].max().month == 4
    assert users.loc[split.tune, "date_account_created"].min().month == 5
    assert users.loc[split.holdout, "date_account_created"].min().month == 6


def test_ranked_labels_are_stable_for_ties() -> None:
    classes = np.array(["AU", "NDF", "US"])
    probabilities = np.array([[0.4, 0.4, 0.2]])

    assert ranked_labels(probabilities, classes, k=2).tolist() == [["AU", "NDF"]]


def test_ndcg_rewards_higher_true_rank() -> None:
    classes = np.array(["AU", "NDF", "US"])
    probabilities = np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1]])
    truth = np.array(["AU", "NDF"])

    expected = (1.0 + 1.0 / np.log2(3)) / 2
    assert np.isclose(ndcg_at_k(truth, probabilities, classes, k=3), expected)


def test_evaluate_probabilities_returns_complete_evidence() -> None:
    classes = np.array(["AU", "NDF", "US"])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    metrics = evaluate_probabilities(classes, probabilities, classes, k=3)

    assert metrics["ndcg_at_5"] == 1.0
    assert metrics["top_1_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["top_5_recall"] == 1.0
    assert metrics["multiclass_brier"] < 0.07
    assert 0 <= metrics["top_label_ece"] <= 1
    assert set(metrics["per_class"]) == set(classes)
    assert len(metrics["confusion_matrix"]) == 3


def test_frequency_and_sgd_baselines_produce_probabilities() -> None:
    users = load_users(FIXTURES / "users.csv")
    features = build_account_features(users)
    baseline = FrequencyBaseline().fit(users["country_destination"])

    frequency_probabilities = baseline.predict_proba(len(users))
    assert frequency_probabilities.shape == (8, 3)
    assert np.allclose(frequency_probabilities.sum(axis=1), 1)

    pipeline = make_sgd_pipeline(features)
    pipeline.fit(features.frame, users["country_destination"])
    sgd_probabilities = pipeline.predict_proba(features.frame)
    assert sgd_probabilities.shape == (8, 3)
    assert np.allclose(sgd_probabilities.sum(axis=1), 1)


def test_booking_probability_metrics_cover_discrimination_and_calibration() -> None:
    metrics = evaluate_booking_probabilities(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert metrics["roc_auc"] == 1.0
    assert metrics["average_precision"] == 1.0
    assert metrics["accuracy_at_0_5"] == 1.0
    assert metrics["brier_score"] < 0.03
    assert metrics["top_decile_lift"] == 2.0
    assert metrics["expected_calibration_error"] < 0.2


def test_rolling_folds_and_bootstrap_intervals() -> None:
    users = load_users(FIXTURES / "users.csv")
    folds = rolling_month_folds(users, max_folds=2)
    assert folds[-1].name == "2014-05"
    assert users.loc[folds[-1].train, "date_account_created"].max().month == 4

    classes = np.array(["FR", "NDF", "US"])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    multiclass = bootstrap_multiclass_intervals(
        classes,
        probabilities,
        classes,
        samples=20,
    )
    binary = bootstrap_booking_intervals(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        samples=20,
    )
    assert multiclass["top_1_accuracy"]["lower_95"] == 1.0
    assert binary["roc_auc"]["lower_95"] == 1.0
