"""Memory-bounded DuckDB aggregation of user session behavior."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from airbnb_country.data import DataValidationError
from airbnb_country.features import FeatureSet

SESSION_MISSING_CATEGORY = "__MISSING__"
SESSION_TIMESTAMP_CANDIDATES = (
    "event_timestamp",
    "session_timestamp",
    "timestamp",
    "event_time",
)


@dataclass(frozen=True)
class SessionVocabulary:
    """Bounded categorical values learned from a model's fit partition."""

    actions: tuple[str, ...]
    action_details: tuple[str, ...]
    action_types: tuple[str, ...]
    devices: tuple[str, ...]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "actions": list(self.actions),
            "action_details": list(self.action_details),
            "action_types": list(self.action_types),
            "devices": list(self.devices),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SessionVocabulary:
        return cls(
            actions=tuple(payload["actions"]),
            action_details=tuple(payload["action_details"]),
            action_types=tuple(payload["action_types"]),
            devices=tuple(payload["devices"]),
        )


def _source_sql(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise DataValidationError(f"Input file does not exist: {source}")
    escaped = source.as_posix().replace("'", "''")
    return f"read_csv_auto('{escaped}', header=true)"


def session_timestamp_column(path: str | Path) -> str | None:
    """Return a supported event-time column, if the session schema has one."""

    source = Path(path)
    if not source.is_file():
        raise DataValidationError(f"Input file does not exist: {source}")
    columns = set(pd.read_csv(source, nrows=0).columns)
    return next(
        (column for column in SESSION_TIMESTAMP_CANDIDATES if column in columns),
        None,
    )


def require_timestamped_sessions(path: str | Path) -> str:
    """Require event time before session features may enter a serving model."""

    timestamp = session_timestamp_column(path)
    if timestamp is None:
        raise DataValidationError(
            "Session features require an event timestamp so training can enforce "
            "a pre-booking observation cutoff"
        )
    return timestamp


def _requested_users(user_ids: pd.Series | list[str] | tuple[str, ...]) -> pd.DataFrame:
    values = pd.Series(user_ids, dtype="string", name="id").str.strip()
    if values.isna().any() or values.eq("").any():
        raise DataValidationError("Requested session user IDs cannot be blank")
    if values.duplicated().any():
        raise DataValidationError("Requested session user IDs must be unique")
    return values.to_frame()


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _learn_values(
    connection: duckdb.DuckDBPyConnection,
    source: str,
    column: str,
    limit: int | None,
) -> tuple[str, ...]:
    limit_clause = f"LIMIT {int(limit)}" if limit is not None else ""
    values = connection.execute(
        f"""
        SELECT coalesce(cast(s.{column} AS VARCHAR), '{SESSION_MISSING_CATEGORY}') AS value
        FROM {source} AS s
        INNER JOIN requested_users AS u ON s.user_id = u.id
        GROUP BY value
        ORDER BY count(*) DESC, value ASC
        {limit_clause}
        """
    ).fetchdf()["value"]
    return tuple(values.astype(str))


def learn_session_vocabulary(
    sessions_path: str | Path,
    fit_user_ids: pd.Series | list[str] | tuple[str, ...],
    *,
    top_k: int = 25,
) -> SessionVocabulary:
    """Learn bounded action/detail values without looking outside the fit split."""

    if top_k < 1:
        raise ValueError("top_k must be positive")
    source = _source_sql(sessions_path)
    connection = duckdb.connect()
    connection.register("requested_users", _requested_users(fit_user_ids))
    try:
        return SessionVocabulary(
            actions=_learn_values(connection, source, "action", top_k),
            action_details=_learn_values(connection, source, "action_detail", top_k),
            action_types=_learn_values(connection, source, "action_type", None),
            devices=_learn_values(connection, source, "device_type", None),
        )
    finally:
        connection.close()


def _category_aggregates(
    column: str,
    prefix: str,
    values: tuple[str, ...],
    *,
    include_share: bool,
) -> list[str]:
    expressions: list[str] = []
    normalized = f"coalesce(cast(s.{column} AS VARCHAR), '{SESSION_MISSING_CATEGORY}')"
    for index, value in enumerate(values):
        match = f"{normalized} = {_sql_literal(value)}"
        expressions.append(
            f"count(*) FILTER (WHERE {match}) AS session_{prefix}_{index:02d}_count"
        )
        if include_share:
            expressions.append(
                f"avg(CASE WHEN {match} THEN 1.0 ELSE 0.0 END) "
                f"AS session_{prefix}_{index:02d}_share"
            )

    if values:
        literals = ", ".join(_sql_literal(value) for value in values)
        other_match = f"{normalized} NOT IN ({literals})"
    else:
        other_match = "TRUE"
    expressions.append(
        f"count(*) FILTER (WHERE {other_match}) AS session_{prefix}_other_count"
    )
    if include_share:
        expressions.append(
            f"avg(CASE WHEN {other_match} THEN 1.0 ELSE 0.0 END) "
            f"AS session_{prefix}_other_share"
        )
    return expressions


def aggregate_sessions(
    sessions_path: str | Path,
    user_ids: pd.Series | list[str] | tuple[str, ...],
    vocabulary: SessionVocabulary,
) -> pd.DataFrame:
    """Aggregate sessions for requested IDs and return one numeric row per ID."""

    requested = _requested_users(user_ids)
    source = _source_sql(sessions_path)
    expressions = [
        "1::INTEGER AS session_present",
        "count(*) AS session_event_count",
        "count(secs_elapsed) AS session_elapsed_observed_count",
        "count(*) FILTER (WHERE secs_elapsed IS NULL) AS session_elapsed_missing_count",
        "avg(CASE WHEN secs_elapsed IS NULL THEN 1.0 ELSE 0.0 END) "
        "AS session_elapsed_missing_share",
        "sum(secs_elapsed) AS session_elapsed_sum",
        "avg(secs_elapsed) AS session_elapsed_mean",
        "median(secs_elapsed) AS session_elapsed_median",
        "stddev_pop(secs_elapsed) AS session_elapsed_std",
        "max(secs_elapsed) AS session_elapsed_max",
        "quantile_cont(secs_elapsed, 0.95) AS session_elapsed_p95",
        f"count(DISTINCT coalesce(cast(action AS VARCHAR), '{SESSION_MISSING_CATEGORY}')) "
        "AS session_unique_actions",
        f"count(DISTINCT coalesce(cast(action_detail AS VARCHAR), "
        f"'{SESSION_MISSING_CATEGORY}')) AS session_unique_action_details",
        f"count(DISTINCT coalesce(cast(device_type AS VARCHAR), "
        f"'{SESSION_MISSING_CATEGORY}')) AS session_unique_devices",
    ]
    expressions.extend(
        _category_aggregates("action", "action", vocabulary.actions, include_share=False)
    )
    expressions.extend(
        _category_aggregates(
            "action_detail",
            "detail",
            vocabulary.action_details,
            include_share=False,
        )
    )
    expressions.extend(
        _category_aggregates(
            "action_type",
            "type",
            vocabulary.action_types,
            include_share=True,
        )
    )
    expressions.extend(
        _category_aggregates(
            "device_type",
            "device",
            vocabulary.devices,
            include_share=True,
        )
    )

    connection = duckdb.connect()
    connection.register("requested_users", requested)
    try:
        aggregated = connection.execute(
            f"""
            SELECT s.user_id AS id, {", ".join(expressions)}
            FROM {source} AS s
            INNER JOIN requested_users AS u ON s.user_id = u.id
            WHERE s.user_id IS NOT NULL
            GROUP BY s.user_id
            """
        ).fetchdf()
    finally:
        connection.close()

    aligned = aggregated.set_index("id").reindex(requested["id"].tolist())
    aligned.index.name = "id"
    aligned = aligned.fillna(0)
    return aligned.astype("float32")


def session_event_counts(
    sessions_path: str | Path,
    user_ids: pd.Series | list[str] | tuple[str, ...],
) -> pd.Series:
    """Count observed events for audit cohorts without using them as features."""

    requested = _requested_users(user_ids)
    source = _source_sql(sessions_path)
    connection = duckdb.connect()
    connection.register("requested_users", requested)
    try:
        counts = connection.execute(
            f"""
            SELECT s.user_id AS id, count(*) AS session_event_count
            FROM {source} AS s
            INNER JOIN requested_users AS u ON s.user_id = u.id
            WHERE s.user_id IS NOT NULL
            GROUP BY s.user_id
            """
        ).fetchdf()
    finally:
        connection.close()
    aligned = counts.set_index("id")["session_event_count"].reindex(requested["id"])
    aligned.index = requested.index
    return aligned.fillna(0).astype("int32")


def combine_account_and_sessions(
    user_ids: pd.Series,
    account_features: FeatureSet,
    session_features: pd.DataFrame,
) -> FeatureSet:
    """Align session rows to user order and append them to account features."""

    aligned_sessions = session_features.reindex(user_ids.astype(str).tolist())
    aligned_sessions = aligned_sessions.reset_index(drop=True)
    aligned_sessions.index = account_features.frame.index
    if aligned_sessions.isna().any().any():
        raise DataValidationError("Session feature lookup is missing requested users")

    combined = pd.concat([account_features.frame, aligned_sessions], axis=1)
    if combined.columns.duplicated().any():
        raise AssertionError("Account and session features contain duplicate column names")
    return FeatureSet(combined, account_features.categorical_columns)
