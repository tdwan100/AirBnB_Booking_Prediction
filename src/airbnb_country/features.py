"""Leakage-safe feature engineering shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from airbnb_country.data import ID_COLUMN, LEAKAGE_COLUMNS, TARGET_COLUMN

MISSING_CATEGORY = "__MISSING__"
UNKNOWN_CATEGORY = "__UNKNOWN__"

RAW_CATEGORICAL_COLUMNS = (
    "gender",
    "signup_method",
    "signup_flow",
    "language",
    "affiliate_channel",
    "affiliate_provider",
    "first_affiliate_tracked",
    "signup_app",
    "first_device_type",
    "first_browser",
)

ACCOUNT_CATEGORICAL_COLUMNS = RAW_CATEGORICAL_COLUMNS + (
    "account_month",
    "account_weekday",
    "first_active_month",
    "first_active_weekday",
    "first_active_hour",
)

ACCOUNT_NUMERIC_COLUMNS = (
    "age_clean",
    "age_missing",
    "age_reported_as_birth_year",
    "account_year",
    "account_day",
    "account_week_of_year",
    "first_active_year",
    "first_active_day",
    "first_active_to_account_days",
)


@dataclass(frozen=True)
class FeatureSet:
    """A model matrix plus its categorical-column contract."""

    frame: pd.DataFrame
    categorical_columns: tuple[str, ...]

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        categorical = set(self.categorical_columns)
        return tuple(column for column in self.frame.columns if column not in categorical)


def _normalize_category(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip()
    normalized = normalized.replace(
        {
            "": MISSING_CATEGORY,
            "-unknown-": UNKNOWN_CATEGORY,
        }
    )
    return normalized.fillna(MISSING_CATEGORY).astype(str)


def clean_age(users: pd.DataFrame) -> pd.DataFrame:
    """Normalize reported age and isolate its data-quality signals.

    Values from 1900 through the account-creation year are interpreted as
    birth years. Values outside the supported adult range 18–100 become
    missing rather than being clipped to misleading boundary values.
    """

    raw_age = pd.to_numeric(users["age"], errors="coerce").astype(float)
    account_year = users["date_account_created"].dt.year.astype(float)
    birth_year_mask = raw_age.ge(1900) & raw_age.le(account_year)
    normalized_age = raw_age.mask(birth_year_mask, account_year - raw_age)
    valid_age = normalized_age.between(18, 100)
    cleaned = normalized_age.where(valid_age)

    return pd.DataFrame(
        {
            "age_clean": cleaned.astype(float),
            "age_missing": cleaned.isna().astype("int8"),
            "age_reported_as_birth_year": birth_year_mask.astype("int8"),
        },
        index=users.index,
    )


def build_account_features(users: pd.DataFrame) -> FeatureSet:
    """Create deterministic account features without IDs, labels, or leakage."""

    forbidden = {ID_COLUMN, TARGET_COLUMN, *LEAKAGE_COLUMNS}
    account_created = users["date_account_created"]
    first_active = users["timestamp_first_active"]

    features = pd.DataFrame(index=users.index)
    for column in RAW_CATEGORICAL_COLUMNS:
        features[column] = _normalize_category(users[column])

    features["account_month"] = _normalize_category(account_created.dt.month)
    features["account_weekday"] = _normalize_category(account_created.dt.dayofweek)
    features["first_active_month"] = _normalize_category(first_active.dt.month)
    features["first_active_weekday"] = _normalize_category(first_active.dt.dayofweek)
    features["first_active_hour"] = _normalize_category(first_active.dt.hour)

    age_features = clean_age(users)
    for column in age_features:
        features[column] = age_features[column]

    features["account_year"] = account_created.dt.year.astype("int16")
    features["account_day"] = account_created.dt.day.astype("int8")
    features["account_week_of_year"] = account_created.dt.isocalendar().week.astype("int16")
    features["first_active_year"] = first_active.dt.year.astype("int16")
    features["first_active_day"] = first_active.dt.day.astype("int8")
    features["first_active_to_account_days"] = (
        account_created.dt.normalize() - first_active.dt.normalize()
    ).dt.days.astype("int16")

    if forbidden.intersection(features.columns):
        raise AssertionError("Forbidden leakage columns entered the account feature matrix")
    if tuple(features.columns) != ACCOUNT_CATEGORICAL_COLUMNS + ACCOUNT_NUMERIC_COLUMNS:
        raise AssertionError("Account feature ordering no longer matches its declared schema")

    return FeatureSet(features, ACCOUNT_CATEGORICAL_COLUMNS)

