from pathlib import Path

import numpy as np

from airbnb_country.creative_features import (
    AFFINITY_COLUMNS,
    CountryAffinityEncoder,
    build_affinity_groups,
    fit_sequence_representation,
    language_country_match,
    load_ordered_session_text,
)
from airbnb_country.data import load_users

FIXTURES = Path(__file__).parent / "fixtures"


def test_ordered_session_text_preserves_users_and_missing_history() -> None:
    users = load_users(FIXTURES / "users.csv")
    texts = load_ordered_session_text(
        FIXTURES / "sessions.csv",
        users["id"],
        max_events=10,
    )

    assert texts.index.equals(users.index)
    assert "d_view_search_results_t_click" in texts.loc[0]
    assert texts.loc[6] == "__no_session__"


def test_sequence_and_affinity_features_are_fit_scoped() -> None:
    users = load_users(FIXTURES / "users.csv")
    texts = load_ordered_session_text(FIXTURES / "sessions.csv", users["id"])
    representation = fit_sequence_representation(
        texts,
        users.index[:3],
        max_features=50,
        n_components=2,
        n_clusters=2,
        min_df=1,
    )
    groups = build_affinity_groups(users, representation.clusters)
    countries = ("FR", "US")
    encoder = CountryAffinityEncoder.fit(
        groups,
        users["country_destination"],
        users.index[:3],
        countries,
        smoothing=2,
    )
    affinity = encoder.transform(groups, users.index[3:5])

    assert representation.embeddings.shape == (8, 2)
    assert set(groups.columns) == set(AFFINITY_COLUMNS)
    assert affinity.shape == (2, 2, len(AFFINITY_COLUMNS))
    assert np.isfinite(affinity).all()


def test_language_country_match_uses_country_metadata() -> None:
    matches = language_country_match(
        load_users(FIXTURES / "users.csv")["language"].iloc[:3],
        ("FR", "US"),
    )

    assert matches.tolist() == [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
