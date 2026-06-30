"""Validated loading contracts for the supplied user and session CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ID_COLUMN = "id"
TARGET_COLUMN = "country_destination"
LEAKAGE_COLUMNS = ("date_first_booking",)
TARGET_LABELS = ("AU", "CA", "DE", "ES", "FR", "GB", "IT", "NDF", "NL", "PT", "US", "other")

USER_COLUMNS = (
    "id",
    "date_account_created",
    "timestamp_first_active",
    "date_first_booking",
    "gender",
    "age",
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

SESSION_COLUMNS = (
    "user_id",
    "action",
    "action_type",
    "action_detail",
    "device_type",
    "secs_elapsed",
)


class DataValidationError(ValueError):
    """Raised when an input file cannot satisfy the model's data contract."""


def _require_file(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise DataValidationError(f"Input file does not exist: {resolved}")
    return resolved


def _require_columns(
    frame: pd.DataFrame,
    required: tuple[str, ...],
    *,
    source: Path,
) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise DataValidationError(f"{source} is missing required columns: {missing}")


def _parse_required_datetime(
    values: pd.Series,
    *,
    column: str,
    source: Path,
    date_format: str,
) -> pd.Series:
    parsed = pd.to_datetime(values, format=date_format, errors="coerce")
    invalid = parsed.isna()
    if invalid.any():
        examples = values.loc[invalid].astype(str).head(3).tolist()
        raise DataValidationError(
            f"{source} has {int(invalid.sum())} invalid {column} values; examples: {examples}"
        )
    return parsed


def load_users(path: str | Path, *, require_target: bool = True) -> pd.DataFrame:
    """Load users while enforcing the columns and types used by the pipeline."""

    source = _require_file(path)
    dtype = {
        "id": "string",
        "timestamp_first_active": "string",
        "date_first_booking": "string",
        TARGET_COLUMN: "string",
    }
    frame = pd.read_csv(source, dtype=dtype, keep_default_na=True)
    required = USER_COLUMNS + ((TARGET_COLUMN,) if require_target else ())
    _require_columns(frame, required, source=source)

    frame[ID_COLUMN] = frame[ID_COLUMN].str.strip()
    missing_ids = frame[ID_COLUMN].isna() | frame[ID_COLUMN].eq("")
    if missing_ids.any():
        raise DataValidationError(f"{source} contains {int(missing_ids.sum())} blank user IDs")
    duplicates = frame[ID_COLUMN].duplicated(keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, ID_COLUMN].head(3).tolist()
        raise DataValidationError(f"{source} contains duplicate user IDs; examples: {examples}")

    frame["date_account_created"] = _parse_required_datetime(
        frame["date_account_created"],
        column="date_account_created",
        source=source,
        date_format="%Y-%m-%d",
    )
    frame["timestamp_first_active"] = _parse_required_datetime(
        frame["timestamp_first_active"],
        column="timestamp_first_active",
        source=source,
        date_format="%Y%m%d%H%M%S",
    )

    first_booking_raw = frame["date_first_booking"].copy()
    frame["date_first_booking"] = pd.to_datetime(
        first_booking_raw,
        format="%Y-%m-%d",
        errors="coerce",
    )
    invalid_booking = first_booking_raw.notna() & frame["date_first_booking"].isna()
    if invalid_booking.any():
        examples = first_booking_raw.loc[invalid_booking].head(3).tolist()
        raise DataValidationError(
            f"{source} has invalid date_first_booking values; examples: {examples}"
        )

    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    frame["signup_flow"] = pd.to_numeric(frame["signup_flow"], errors="coerce")
    if frame["signup_flow"].isna().any():
        raise DataValidationError(f"{source} contains non-numeric signup_flow values")

    if require_target:
        missing_target = frame[TARGET_COLUMN].isna() | frame[TARGET_COLUMN].str.strip().eq("")
        if missing_target.any():
            raise DataValidationError(f"{source} contains blank target labels")
        unknown = sorted(set(frame[TARGET_COLUMN].unique()) - set(TARGET_LABELS))
        if unknown:
            raise DataValidationError(f"{source} contains unsupported target labels: {unknown}")

    return frame


def load_sessions(path: str | Path) -> pd.DataFrame:
    """Load a session CSV into memory.

    This loader is intended for fixtures and small inference inputs. Production
    aggregation scans the full supplied file with DuckDB.
    """

    source = _require_file(path)
    frame = pd.read_csv(
        source,
        dtype={
            "user_id": "string",
            "action": "string",
            "action_type": "string",
            "action_detail": "string",
            "device_type": "string",
            "secs_elapsed": "string",
        },
    )
    _require_columns(frame, SESSION_COLUMNS, source=source)

    frame["user_id"] = frame["user_id"].str.strip()
    frame.loc[frame["user_id"].eq(""), "user_id"] = pd.NA

    elapsed_raw = frame["secs_elapsed"].copy()
    frame["secs_elapsed"] = pd.to_numeric(elapsed_raw, errors="coerce")
    invalid_elapsed = elapsed_raw.notna() & frame["secs_elapsed"].isna()
    if invalid_elapsed.any():
        examples = elapsed_raw.loc[invalid_elapsed].head(3).tolist()
        raise DataValidationError(f"{source} has invalid secs_elapsed values; examples: {examples}")
    if frame["secs_elapsed"].lt(0).any():
        raise DataValidationError(f"{source} contains negative secs_elapsed values")

    return frame
