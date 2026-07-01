"""Unit contracts for the optional higher-order country experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airbnb_country.country_experiments import (
    ExperimentConfig,
    _encode_sequences,
    _ranker_matrix,
    _select_for_holdout,
    _sequence_vocabulary,
)
from airbnb_country.creative_features import AFFINITY_COLUMNS, CountryAffinityEncoder
from airbnb_country.data import TARGET_COLUMN


def test_experiment_config_rejects_non_positive_limits() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ExperimentConfig(torch_epochs=0)


def test_candidate_matrix_expands_each_user_over_countries() -> None:
    index = pd.Index([10, 20])
    countries = ("FR", "US")
    users = pd.DataFrame(
        {
            "language": ["fr", "en"],
            TARGET_COLUMN: ["FR", "US"],
        },
        index=index,
    )
    base = pd.DataFrame({"numeric": [1.5, 2.5]}, index=index)
    groups = pd.DataFrame(
        {
            column: ["first", "second"]
            for column in AFFINITY_COLUMNS
        },
        index=index,
    )
    encoder = CountryAffinityEncoder.fit(
        groups,
        users[TARGET_COLUMN],
        index,
        countries,
        smoothing=2,
    )

    matrix, labels, names = _ranker_matrix(
        base,
        users,
        groups,
        encoder,
        index,
    )

    assert matrix.shape == (4, 1 + 3 + len(AFFINITY_COLUMNS))
    assert labels.tolist() == [1, 0, 0, 1]
    assert names[:4] == [
        "numeric",
        "candidate_country",
        "candidate_log_prior",
        "language_country_match",
    ]
    assert matrix[:, names.index("language_country_match")].tolist() == [1, 0, 0, 1]


def test_sequence_vocabulary_and_encoding_are_fit_scoped() -> None:
    texts = pd.Series(
        ["shared train_only", "shared train_only", "tune_only"],
        index=[0, 1, 2],
    )
    vocabulary = _sequence_vocabulary(texts, pd.Index([0, 1]), limit=4)
    matrix, lengths = _encode_sequences(
        texts,
        pd.Index([1, 2]),
        vocabulary,
        max_tokens=2,
    )

    assert "tune_only" not in vocabulary
    assert matrix[0].tolist() == [vocabulary["shared"], vocabulary["train_only"]]
    assert matrix[1].tolist() == [1, 0]
    assert lengths.tolist() == [2, 1]


def test_selection_requires_macro_f1_gain_and_guardrails() -> None:
    baseline = {
        "ndcg_at_5": 0.87,
        "top_1_accuracy": 0.80,
        "macro_f1": 0.09,
        "log_loss": 0.9,
    }
    candidates = [
        {
            "name": "balanced_but_too_inaccurate",
            "metrics": {
                "ndcg_at_5": 0.85,
                "top_1_accuracy": 0.70,
                "macro_f1": 0.40,
                "log_loss": 1.0,
            },
        },
        {
            "name": "guardrailed_gain",
            "metrics": {
                "ndcg_at_5": 0.865,
                "top_1_accuracy": 0.77,
                "macro_f1": 0.14,
                "log_loss": 0.95,
            },
        },
    ]

    assert _select_for_holdout(candidates, baseline) == "guardrailed_gain"
    candidates[1]["metrics"]["macro_f1"] = 0.095
    assert _select_for_holdout(candidates, baseline) is None


def test_candidate_affinities_are_finite() -> None:
    groups = pd.DataFrame(
        {column: ["seen", "unseen"] for column in AFFINITY_COLUMNS},
        index=[0, 1],
    )
    targets = pd.Series(["US", "FR"], index=[0, 1])
    encoder = CountryAffinityEncoder.fit(
        groups,
        targets,
        pd.Index([0]),
        ("FR", "US"),
    )

    transformed = encoder.transform(groups, pd.Index([0, 1]))

    assert np.isfinite(transformed).all()
    assert np.count_nonzero(transformed[1]) == 0
