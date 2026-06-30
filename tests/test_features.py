from pathlib import Path

import pandas as pd

from airbnb_country.data import load_users
from airbnb_country.features import (
    ACCOUNT_CATEGORICAL_COLUMNS,
    MISSING_CATEGORY,
    build_account_features,
    clean_age,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_clean_age_converts_birth_year_and_rejects_outliers() -> None:
    users = load_users(FIXTURES / "users.csv")
    ages = clean_age(users)

    assert ages.loc[0, "age_clean"] == 34
    assert ages.loc[0, "age_reported_as_birth_year"] == 1
    assert pd.isna(ages.loc[3, "age_clean"])
    assert pd.isna(ages.loc[4, "age_clean"])
    assert pd.isna(ages.loc[7, "age_clean"])
    assert ages.loc[7, "age_reported_as_birth_year"] == 1


def test_account_features_have_stable_leakage_free_schema() -> None:
    users = load_users(FIXTURES / "users.csv")
    feature_set = build_account_features(users)

    assert len(feature_set.frame) == len(users)
    assert feature_set.categorical_columns == ACCOUNT_CATEGORICAL_COLUMNS
    assert "id" not in feature_set.frame
    assert "country_destination" not in feature_set.frame
    assert "date_first_booking" not in feature_set.frame
    assert "timestamp_first_active" not in feature_set.frame
    assert "date_account_created" not in feature_set.frame


def test_account_features_normalize_missing_categories() -> None:
    users = load_users(FIXTURES / "users.csv")
    feature_set = build_account_features(users)

    assert feature_set.frame.loc[6, "first_affiliate_tracked"] == MISSING_CATEGORY
    assert not feature_set.frame[list(feature_set.categorical_columns)].isna().any().any()
    assert feature_set.frame.loc[1, "first_active_to_account_days"] == 0
