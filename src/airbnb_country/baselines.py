"""Baseline estimators used to anchor model-development claims."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from airbnb_country.features import FeatureSet


class FrequencyBaseline:
    """Predict the observed fit-partition destination frequencies for every user."""

    def __init__(self) -> None:
        self.classes_: np.ndarray | None = None
        self.probabilities_: np.ndarray | None = None

    def fit(self, y: pd.Series | np.ndarray | list[str]) -> FrequencyBaseline:
        labels = pd.Series(y, dtype="string")
        frequencies = labels.value_counts(normalize=True).sort_index()
        self.classes_ = frequencies.index.to_numpy(dtype=str)
        self.probabilities_ = frequencies.to_numpy(dtype=float)
        return self

    def predict_proba(self, rows: int | pd.DataFrame) -> np.ndarray:
        if self.classes_ is None or self.probabilities_ is None:
            raise RuntimeError("FrequencyBaseline must be fit before prediction")
        count = rows if isinstance(rows, int) else len(rows)
        return np.tile(self.probabilities_, (count, 1))


def make_sgd_pipeline(
    feature_set: FeatureSet,
    *,
    random_seed: int = 42,
) -> Pipeline:
    """Create a sparse one-hot logistic-loss baseline."""

    categorical = list(feature_set.categorical_columns)
    numeric = list(feature_set.numeric_columns)
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ],
        sparse_threshold=0.3,
    )
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-3,
        max_iter=500,
        tol=1e-3,
        random_state=random_seed,
        average=True,
    )
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])
