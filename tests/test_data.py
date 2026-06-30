from pathlib import Path

import pandas as pd
import pytest

from airbnb_country.data import DataValidationError, load_sessions, load_users

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_users_parses_contract() -> None:
    users = load_users(FIXTURES / "users.csv")

    assert len(users) == 8
    assert users["id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(users["date_account_created"])
    assert pd.api.types.is_datetime64_any_dtype(users["timestamp_first_active"])
    assert users["country_destination"].notna().all()


def test_load_sessions_allows_missing_values() -> None:
    sessions = load_sessions(FIXTURES / "sessions.csv")

    assert len(sessions) == 10
    assert sessions["user_id"].isna().sum() == 1
    assert sessions["secs_elapsed"].isna().sum() == 1


def test_load_users_rejects_duplicate_ids(tmp_path: Path) -> None:
    users = pd.read_csv(FIXTURES / "users.csv")
    users = pd.concat([users, users.iloc[[0]]], ignore_index=True)
    path = tmp_path / "duplicate_users.csv"
    users.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="duplicate user IDs"):
        load_users(path)


def test_load_users_rejects_missing_columns(tmp_path: Path) -> None:
    users = pd.read_csv(FIXTURES / "users.csv").drop(columns=["gender"])
    path = tmp_path / "missing_column.csv"
    users.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="missing required columns"):
        load_users(path)


def test_load_sessions_rejects_negative_elapsed(tmp_path: Path) -> None:
    sessions = pd.read_csv(FIXTURES / "sessions.csv")
    sessions.loc[0, "secs_elapsed"] = -1
    path = tmp_path / "negative_elapsed.csv"
    sessions.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="negative secs_elapsed"):
        load_sessions(path)


def test_load_users_rejects_malformed_dates(tmp_path: Path) -> None:
    users = pd.read_csv(FIXTURES / "users.csv")
    users.loc[0, "date_account_created"] = "not-a-date"
    path = tmp_path / "malformed_date.csv"
    users.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="invalid date_account_created"):
        load_users(path)


def test_load_users_rejects_unknown_target(tmp_path: Path) -> None:
    users = pd.read_csv(FIXTURES / "users.csv")
    users.loc[0, "country_destination"] = "MARS"
    path = tmp_path / "unknown_target.csv"
    users.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="unsupported target labels"):
        load_users(path)


def test_load_sessions_rejects_malformed_elapsed(tmp_path: Path) -> None:
    sessions = pd.read_csv(FIXTURES / "sessions.csv")
    sessions["secs_elapsed"] = sessions["secs_elapsed"].astype("object")
    sessions.loc[0, "secs_elapsed"] = "a while"
    path = tmp_path / "malformed_elapsed.csv"
    sessions.to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="invalid secs_elapsed"):
        load_sessions(path)
