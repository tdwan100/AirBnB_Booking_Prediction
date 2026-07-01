"""Higher-order country features for ranking and sequence experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(min(os.cpu_count() or 1, 8)))

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

NO_SESSION_TOKEN = "__no_session__"

AFFINITY_COLUMNS = (
    "language",
    "first_active_hour",
    "account_month",
    "affiliate_channel",
    "affiliate_provider",
    "first_device_type",
    "signup_app",
    "language_x_month",
    "language_x_hour",
    "affiliate_x_device",
    "sequence_cluster",
)

COUNTRY_LANGUAGES = {
    "AU": frozenset({"en"}),
    "CA": frozenset({"en", "fr"}),
    "DE": frozenset({"de"}),
    "ES": frozenset({"es"}),
    "FR": frozenset({"fr"}),
    "GB": frozenset({"en"}),
    "IT": frozenset({"it"}),
    "NL": frozenset({"nl"}),
    "PT": frozenset({"pt"}),
    "US": frozenset({"en"}),
}


def _session_source(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    escaped = source.as_posix().replace("'", "''")
    return f"read_csv_auto('{escaped}', header=true)"


def load_ordered_session_text(
    sessions_path: str | Path,
    user_ids: pd.Series,
    *,
    max_events: int = 500,
) -> pd.Series:
    """Convert each contiguous session journey into an ordered token document."""

    if max_events < 2:
        raise ValueError("max_events must be at least two")
    source = _session_source(sessions_path)
    connection = duckdb.connect()
    try:
        documents = connection.execute(
            f"""
            WITH raw AS (
                SELECT
                    row_number() OVER () AS source_order,
                    user_id,
                    'd_' || regexp_replace(
                        lower(coalesce(cast(action_detail AS VARCHAR),
                                       cast(action AS VARCHAR),
                                       'unknown')),
                        '[^a-z0-9]+',
                        '_',
                        'g'
                    ) || '_t_' || regexp_replace(
                        lower(coalesce(cast(action_type AS VARCHAR), 'unknown')),
                        '[^a-z0-9]+',
                        '_',
                        'g'
                    ) AS token
                FROM {source}
                WHERE user_id IS NOT NULL
            ),
            bounded AS (
                SELECT *,
                    row_number() OVER (
                        PARTITION BY user_id ORDER BY source_order DESC
                    ) AS reverse_position
                FROM raw
            )
            SELECT
                user_id AS id,
                string_agg(token, ' ' ORDER BY source_order) AS session_text
            FROM bounded
            WHERE reverse_position <= {int(max_events)}
            GROUP BY user_id
            """
        ).fetchdf()
    finally:
        connection.close()

    text_by_id = documents.set_index("id")["session_text"]
    aligned = text_by_id.reindex(user_ids.astype(str).tolist()).fillna(NO_SESSION_TOKEN)
    aligned.index = user_ids.index
    aligned.name = "session_text"
    return aligned.astype(str)


@dataclass
class SequenceRepresentation:
    embeddings: pd.DataFrame
    clusters: pd.Series
    vectorizer: TfidfVectorizer
    reducer: TruncatedSVD
    normalizer: Normalizer
    clusterer: KMeans


def fit_sequence_representation(
    texts: pd.Series,
    fit_index: pd.Index,
    *,
    max_features: int = 4000,
    n_components: int = 32,
    n_clusters: int = 24,
    min_df: int = 5,
    random_seed: int = 42,
) -> SequenceRepresentation:
    """Fit chronological TF-IDF bigrams, SVD, and unsupervised journey clusters."""

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\S+\b",
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(texts.loc[fit_index])
    all_matrix = vectorizer.transform(texts)
    max_components = min(train_matrix.shape[0] - 1, train_matrix.shape[1] - 1)
    resolved_components = max(1, min(n_components, max_components))
    reducer = TruncatedSVD(n_components=resolved_components, random_state=random_seed)
    train_embeddings = reducer.fit_transform(train_matrix)
    all_embeddings = reducer.transform(all_matrix)
    normalizer = Normalizer()
    train_embeddings = normalizer.fit_transform(train_embeddings)
    all_embeddings = normalizer.transform(all_embeddings).astype("float32")

    resolved_clusters = max(2, min(n_clusters, len(fit_index)))
    clusterer = KMeans(
        n_clusters=resolved_clusters,
        n_init=10,
        random_state=random_seed,
    )
    clusterer.fit(train_embeddings)
    cluster_values = clusterer.predict(all_embeddings)

    columns = [f"sequence_svd_{index:02d}" for index in range(resolved_components)]
    embeddings = pd.DataFrame(all_embeddings, index=texts.index, columns=columns)
    clusters = pd.Series(
        [f"cluster_{value:02d}" for value in cluster_values],
        index=texts.index,
        name="sequence_cluster",
        dtype="string",
    )
    return SequenceRepresentation(
        embeddings=embeddings,
        clusters=clusters,
        vectorizer=vectorizer,
        reducer=reducer,
        normalizer=normalizer,
        clusterer=clusterer,
    )


def build_affinity_groups(users: pd.DataFrame, sequence_clusters: pd.Series) -> pd.DataFrame:
    """Create interaction keys whose country distributions are learned chronologically."""

    missing = "__missing__"
    groups = pd.DataFrame(index=users.index)
    groups["language"] = users["language"].fillna(missing).astype(str)
    groups["first_active_hour"] = (
        users["timestamp_first_active"].dt.hour.astype("string").fillna(missing)
    )
    groups["account_month"] = (
        users["date_account_created"].dt.month.astype("string").fillna(missing)
    )
    for column in (
        "affiliate_channel",
        "affiliate_provider",
        "first_device_type",
        "signup_app",
    ):
        groups[column] = users[column].fillna(missing).astype(str)
    groups["language_x_month"] = groups["language"] + "|" + groups["account_month"]
    groups["language_x_hour"] = groups["language"] + "|" + groups["first_active_hour"]
    groups["affiliate_x_device"] = (
        groups["affiliate_channel"] + "|" + groups["first_device_type"]
    )
    groups["sequence_cluster"] = sequence_clusters.astype(str)
    return groups.loc[:, list(AFFINITY_COLUMNS)]


@dataclass
class CountryAffinityEncoder:
    countries: tuple[str, ...]
    priors: np.ndarray
    tables: dict[str, pd.DataFrame]
    smoothing: float

    @classmethod
    def fit(
        cls,
        groups: pd.DataFrame,
        targets: pd.Series,
        fit_index: pd.Index,
        countries: tuple[str, ...],
        *,
        smoothing: float = 50.0,
    ) -> CountryAffinityEncoder:
        fit_targets = targets.loc[fit_index]
        priors_series = fit_targets.value_counts(normalize=True).reindex(countries).fillna(0)
        priors = priors_series.to_numpy(dtype=float)
        tables: dict[str, pd.DataFrame] = {}
        for column in AFFINITY_COLUMNS:
            counts = pd.crosstab(groups.loc[fit_index, column], fit_targets)
            counts = counts.reindex(columns=countries, fill_value=0)
            totals = counts.sum(axis=1).to_numpy(dtype=float)[:, None]
            probabilities = (counts.to_numpy(dtype=float) + smoothing * priors) / (
                totals + smoothing
            )
            log_affinity = np.log(np.clip(probabilities, 1e-12, None)) - np.log(
                np.clip(priors, 1e-12, None)
            )
            tables[column] = pd.DataFrame(
                log_affinity.astype("float32"),
                index=counts.index.astype(str),
                columns=countries,
            )
        return cls(countries, priors, tables, smoothing)

    def transform(self, groups: pd.DataFrame, index: pd.Index) -> np.ndarray:
        """Return [users, candidate countries, affinity groups]."""

        output = np.zeros(
            (len(index), len(self.countries), len(AFFINITY_COLUMNS)),
            dtype=np.float32,
        )
        for group_index, column in enumerate(AFFINITY_COLUMNS):
            keys = groups.loc[index, column].astype(str)
            values = self.tables[column].reindex(keys).fillna(0).to_numpy(dtype=np.float32)
            output[:, :, group_index] = values
        return output


def language_country_match(
    languages: pd.Series,
    countries: tuple[str, ...],
) -> np.ndarray:
    values = np.zeros((len(languages), len(countries)), dtype=np.float32)
    normalized = languages.fillna("").astype(str).str.lower().to_numpy()
    for country_index, country in enumerate(countries):
        accepted = COUNTRY_LANGUAGES[country]
        values[:, country_index] = np.isin(normalized, list(accepted))
    return values


def sequence_metadata(representation: SequenceRepresentation) -> dict[str, Any]:
    return {
        "tfidf_vocabulary_size": len(representation.vectorizer.vocabulary_),
        "svd_components": int(representation.embeddings.shape[1]),
        "sequence_clusters": int(representation.clusterer.n_clusters),
        "svd_explained_variance": float(
            representation.reducer.explained_variance_ratio_.sum()
        ),
    }
