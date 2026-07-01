"""Reproducible exploratory analysis for the supplied Airbnb data."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "airbnb-country-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from airbnb_country.data import TARGET_COLUMN, load_users

NON_COUNTRY_LABELS = frozenset({"NDF", "other"})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _user_summary(users: pd.DataFrame) -> dict[str, Any]:
    age = users["age"]
    booking_lag = (
        users["date_first_booking"] - users["date_account_created"]
    ).dt.days
    return {
        "rows": int(len(users)),
        "columns": int(len(users.columns)),
        "unique_users": int(users["id"].nunique()),
        "duplicate_users": int(users["id"].duplicated().sum()),
        "created_min": users["date_account_created"].min().date().isoformat(),
        "created_max": users["date_account_created"].max().date().isoformat(),
        "target_classes": int(users[TARGET_COLUMN].nunique()),
        "target_distribution": {
            str(label): int(count)
            for label, count in users[TARGET_COLUMN].value_counts().items()
        },
        "age": {
            "present": int(age.notna().sum()),
            "missing": int(age.isna().sum()),
            "below_18": int(age.lt(18).sum()),
            "above_100": int(age.gt(100).sum()),
            "birth_year_like_1900_to_2014": int(age.between(1900, 2014).sum()),
        },
        "leakage_check": {
            "date_first_booking_missing_by_target": {
                str(label): {
                    "missing": int(group["date_first_booking"].isna().sum()),
                    "present": int(group["date_first_booking"].notna().sum()),
                }
                for label, group in users.groupby(TARGET_COLUMN, observed=True)
            }
        },
        "outcome_timing": {
            "booking_before_signup": int(booking_lag.lt(0).sum()),
            "booking_after_365_days": int(booking_lag.gt(365).sum()),
            "booking_lag_median_days": float(booking_lag.median()),
            "booking_lag_p90_days": float(booking_lag.quantile(0.9)),
        },
    }


def _session_summary(
    users: pd.DataFrame,
    sessions_path: Path,
) -> tuple[dict[str, Any], pd.Series]:
    connection = duckdb.connect()
    connection.register(
        "labeled_users",
        users[["id", "date_account_created", TARGET_COLUMN]].assign(
            date_account_created=lambda frame: frame["date_account_created"].dt.date
        ),
    )
    escaped_path = sessions_path.as_posix().replace("'", "''")
    session_source = f"read_csv_auto('{escaped_path}', header=true)"

    summary_row = connection.execute(
        f"""
        SELECT
            count(*) AS events,
            count(DISTINCT user_id) AS unique_session_users,
            count(*) FILTER (WHERE user_id IS NULL) AS null_user_events,
            count(*) FILTER (WHERE secs_elapsed IS NULL) AS null_elapsed_events,
            count(DISTINCT action) AS unique_actions,
            count(DISTINCT action_type) AS unique_action_types,
            count(DISTINCT action_detail) AS unique_action_details,
            count(DISTINCT device_type) AS unique_devices,
            min(secs_elapsed) AS min_elapsed_seconds,
            avg(secs_elapsed) AS mean_elapsed_seconds,
            max(secs_elapsed) AS max_elapsed_seconds
        FROM {session_source}
        """
    ).fetchone()
    columns = [description[0] for description in connection.description]
    raw_summary = dict(zip(columns, summary_row, strict=True))

    matched = connection.execute(
        f"""
        SELECT DISTINCT s.user_id
        FROM {session_source} AS s
        INNER JOIN labeled_users AS u ON s.user_id = u.id
        WHERE s.user_id IS NOT NULL
        """
    ).fetchdf()["user_id"].astype("string")
    connection.close()

    matched_set = set(matched)
    has_sessions = users["id"].isin(matched_set)
    summary = {
        key: (round(float(value), 3) if isinstance(value, float) else int(value))
        for key, value in raw_summary.items()
    }
    summary.update(
        {
            "matched_labeled_users": int(has_sessions.sum()),
            "labeled_user_coverage": round(float(has_sessions.mean()), 6),
            "unmatched_session_users": int(
                raw_summary["unique_session_users"] - has_sessions.sum()
            ),
        }
    )
    return summary, has_sessions


def _save_tables(
    users: pd.DataFrame,
    output_dir: Path,
    has_sessions: pd.Series | None,
) -> None:
    target = (
        users[TARGET_COLUMN]
        .value_counts()
        .rename_axis("country")
        .reset_index(name="users")
        .assign(share=lambda frame: frame["users"] / len(users))
    )
    target.to_csv(output_dir / "target_distribution.csv", index=False)

    booking_lag = (
        users["date_first_booking"] - users["date_account_created"]
    ).dt.days
    language_source = users.loc[
        users["date_account_created"].lt("2014-06-01")
        & ~users[TARGET_COLUMN].isin(NON_COUNTRY_LABELS)
        & booking_lag.between(0, 365),
        ["language", TARGET_COLUMN],
    ].copy()
    language_counts = (
        language_source.groupby(["language", TARGET_COLUMN], observed=True)
        .size()
        .rename("users")
        .reset_index()
    )
    language_totals = language_source.groupby("language", observed=True).size()
    global_rates = language_source[TARGET_COLUMN].value_counts(normalize=True)
    language_counts["language_named_users"] = language_counts["language"].map(
        language_totals
    )
    language_counts["rate_within_language"] = (
        language_counts["users"] / language_counts["language_named_users"]
    )
    language_counts["global_named_rate"] = language_counts[TARGET_COLUMN].map(
        global_rates
    )
    language_counts["lift_vs_global"] = (
        language_counts["rate_within_language"]
        / language_counts["global_named_rate"]
    )
    language_counts.rename(columns={TARGET_COLUMN: "country"}).sort_values(
        ["language_named_users", "language", "users"],
        ascending=[False, True, False],
    ).to_csv(output_dir / "language_destination_rates.csv", index=False)

    missingness = (
        pd.DataFrame(
            {
                "missing": users.isna().sum(),
                "missing_share": users.isna().mean(),
                "unique_non_null": users.nunique(dropna=True),
            }
        )
        .rename_axis("column")
        .reset_index()
        .sort_values(["missing_share", "column"], ascending=[False, True])
    )
    missingness.to_csv(output_dir / "missingness.csv", index=False)

    monthly_source = users.assign(
        month=users["date_account_created"].dt.to_period("M").astype(str)
    )
    if has_sessions is not None:
        monthly_source = monthly_source.assign(has_sessions=has_sessions)
    monthly = (
        monthly_source
        .groupby("month", observed=True)
        .agg(
            users=("id", "size"),
            ndf_share=(TARGET_COLUMN, lambda values: float(values.eq("NDF").mean())),
        )
        .reset_index()
    )
    if has_sessions is not None:
        coverage = monthly_source.groupby("month", observed=True)["has_sessions"].mean()
        monthly["session_coverage"] = monthly["month"].map(coverage)
    monthly.to_csv(output_dir / "monthly_users.csv", index=False)

    if has_sessions is not None:
        session_target = (
            users.assign(has_sessions=has_sessions)
            .groupby(["has_sessions", TARGET_COLUMN], observed=True)
            .size()
            .rename("users")
            .reset_index()
        )
        session_target["share_within_session_group"] = session_target.groupby(
            "has_sessions", observed=True
        )["users"].transform(lambda values: values / values.sum())
        session_target.to_csv(output_dir / "session_target_distribution.csv", index=False)


def _save_plots(users: pd.DataFrame, output_dir: Path, has_sessions: pd.Series | None) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    target = users[TARGET_COLUMN].value_counts().sort_values()
    figure, axis = plt.subplots(figsize=(8, 5))
    target.plot.barh(ax=axis, color="#ff5a5f")
    axis.set(title="First-booking destination distribution", xlabel="Users", ylabel="")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(figures / "target_distribution.png", dpi=150)
    plt.close(figure)

    missing = users.isna().mean().sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    missing.plot.bar(ax=axis, color="#00a699")
    axis.set(title="Input missingness", ylabel="Missing share", xlabel="")
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=55)
    figure.tight_layout()
    figure.savefig(figures / "missingness.png", dpi=150)
    plt.close(figure)

    monthly = users.assign(
        month=users["date_account_created"].dt.to_period("M").dt.to_timestamp()
    )
    monthly_summary = monthly.groupby("month", observed=True).agg(
        users=("id", "size"),
        ndf_share=(TARGET_COLUMN, lambda values: float(values.eq("NDF").mean())),
    )
    figure, left_axis = plt.subplots(figsize=(10, 4.5))
    left_axis.plot(monthly_summary.index, monthly_summary["users"], color="#484848")
    left_axis.set(title="User volume and NDF rate over time", ylabel="Users")
    right_axis = left_axis.twinx()
    right_axis.plot(monthly_summary.index, monthly_summary["ndf_share"], color="#ff5a5f")
    right_axis.set(ylabel="NDF share", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(figures / "temporal_drift.png", dpi=150)
    plt.close(figure)

    if has_sessions is not None:
        coverage = (
            users.assign(
                month=users["date_account_created"].dt.to_period("M").dt.to_timestamp(),
                has_sessions=has_sessions,
            )
            .groupby("month", observed=True)["has_sessions"]
            .mean()
        )
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.plot(coverage.index, coverage, color="#007a87")
        axis.set(title="Session-history coverage over time", ylabel="Coverage", ylim=(0, 1))
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(figures / "session_coverage.png", dpi=150)
        plt.close(figure)


def run_eda(
    users_path: str | Path,
    sessions_path: str | Path | None,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run the full exploratory analysis and return its structured summary."""

    users = load_users(users_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"users": _user_summary(users)}
    has_sessions: pd.Series | None = None
    if sessions_path is not None:
        session_source = Path(sessions_path)
        summary["sessions"], has_sessions = _session_summary(users, session_source)

    _save_tables(users, destination, has_sessions)
    _save_plots(users, destination, has_sessions)
    _write_json(destination / "eda_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, required=True, help="Labeled users CSV")
    parser.add_argument("--sessions", type=Path, help="Optional sessions CSV")
    parser.add_argument("--output", type=Path, required=True, help="Analysis output directory")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_eda(args.users, args.sessions, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
