from pathlib import Path

from airbnb_country.data import load_users
from airbnb_country.features import build_account_features
from airbnb_country.sessions import (
    SessionVocabulary,
    aggregate_sessions,
    combine_account_and_sessions,
    learn_session_vocabulary,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_session_vocabulary_is_fit_user_only_and_serializable() -> None:
    users = load_users(FIXTURES / "users.csv")
    fit_ids = users.loc[users["id"].str.startswith("train"), "id"]
    vocabulary = learn_session_vocabulary(FIXTURES / "sessions.csv", fit_ids, top_k=1)

    assert vocabulary.actions == ("book",)
    assert len(vocabulary.action_details) == 1
    assert "iPhone" not in vocabulary.devices
    assert SessionVocabulary.from_dict(vocabulary.to_dict()) == vocabulary


def test_session_aggregation_preserves_users_without_history() -> None:
    users = load_users(FIXTURES / "users.csv")
    vocabulary = learn_session_vocabulary(
        FIXTURES / "sessions.csv",
        users.loc[users["id"].str.startswith("train"), "id"],
        top_k=2,
    )
    aggregated = aggregate_sessions(FIXTURES / "sessions.csv", users["id"], vocabulary)

    assert aggregated.index.tolist() == users["id"].tolist()
    assert aggregated.loc["train_1", "session_present"] == 1
    assert aggregated.loc["train_1", "session_event_count"] == 2
    assert aggregated.loc["tune_1", "session_elapsed_missing_count"] == 1
    assert aggregated.loc["test_2", "session_present"] == 0
    assert aggregated.loc["test_2"].eq(0).all()


def test_combined_features_align_by_user_id() -> None:
    users = load_users(FIXTURES / "users.csv")
    account = build_account_features(users)
    vocabulary = learn_session_vocabulary(FIXTURES / "sessions.csv", users["id"], top_k=2)
    sessions = aggregate_sessions(FIXTURES / "sessions.csv", users["id"], vocabulary)

    combined = combine_account_and_sessions(users["id"], account, sessions)

    assert len(combined.frame) == len(users)
    assert combined.frame.loc[0, "session_event_count"] == 2
    assert combined.frame.loc[6, "session_present"] == 0
    assert combined.categorical_columns == account.categorical_columns
