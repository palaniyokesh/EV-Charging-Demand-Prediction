"""Data loading, validation, cleaning, and daily time-series aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    CLEANING_REPORT_PATH,
    PROCESSED_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TIMESERIES_DATA_PATH,
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw EV charging session CSV file."""
    return pd.read_csv(path)


def clean_charging_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw charging records and return cleaned DataFrame plus audit summary.

    Cleaning steps:
    1. Record initial shape, missing counts, and duplicate count.
    2. Drop exact duplicate rows.
    3. Standardize string columns (strip whitespace, lowercase Location).
    4. Parse StartDT and EndDT from StartDay+StartTime and EndDay+EndTime.
    5. Repair non-positive Duration values using positive timestamp differences.
    6. Drop remaining unrecoverable rows with non-positive Duration or Demand.
    7. Cast integer/binary/float columns cleanly and sort chronologically.
    """
    raw_rows, raw_cols = df_raw.shape
    missing_before = {col: int(cnt) for col, cnt in df_raw.isna().sum().items()}
    exact_duplicates = int(df_raw.duplicated().sum())

    df = df_raw.drop_duplicates(keep="first").copy()
    rows_after_dedup = len(df)

    # Standardize categorical text
    df["Location"] = df["Location"].astype(str).str.strip().str.lower()

    # Parse precise timestamps (seconds precision from StartDay + StartTime)
    df["StartDT"] = pd.to_datetime(
        df["StartDay"].astype(str).str.strip() + " " + df["StartTime"].astype(str).str.strip(),
        errors="coerce",
    )
    df["EndDT"] = pd.to_datetime(
        df["EndDay"].astype(str).str.strip() + " " + df["EndTime"].astype(str).str.strip(),
        errors="coerce",
    )

    invalid_timestamps = int(df["StartDT"].isna().sum() + df["EndDT"].isna().sum())
    df = df.dropna(subset=["StartDT", "EndDT"]).copy()

    calc_duration_min = (df["EndDT"] - df["StartDT"]).dt.total_seconds() / 60.0
    non_positive_duration_raw = int((df["Duration"] <= 0).sum())
    negative_duration_raw = int((df["Duration"] < 0).sum())

    # Repair Duration <= 0 when timestamp difference is strictly positive
    repair_mask = (df["Duration"] <= 0) & (calc_duration_min > 0)
    repaired_duration_count = int(repair_mask.sum())
    df.loc[repair_mask, "Duration"] = np.maximum(
        1, np.round(calc_duration_min.loc[repair_mask])
    ).astype(int)

    # Drop rows with still non-positive Duration or non-positive Demand
    unrecoverable_mask = (df["Duration"] <= 0) | (df["Demand"] <= 0)
    dropped_unrecoverable = int(unrecoverable_mask.sum())
    df = df.loc[~unrecoverable_mask].copy()

    # Enforce clean dtypes
    int_cols = ["UserID", "ChargerID", "ChargerCompany", "ChargerType", "Duration"]
    for col in int_cols:
        df[col] = df[col].astype(int)
    df["Demand"] = df["Demand"].astype(float)

    # Sort chronologically for deterministic downstream processing and time-series analysis
    df = df.sort_values("StartDT").reset_index(drop=True)

    # Store clean ISO strings for StartDatetime/EndDatetime
    df["StartDatetime"] = df["StartDT"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["EndDatetime"] = df["EndDT"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.drop(columns=["StartDT", "EndDT"])

    summary = {
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "missing_values_before": missing_before,
        "exact_duplicates_removed": exact_duplicates,
        "rows_after_dedup": int(rows_after_dedup),
        "invalid_timestamps_removed": invalid_timestamps,
        "non_positive_duration_raw": non_positive_duration_raw,
        "negative_duration_raw": negative_duration_raw,
        "repaired_duration_count": repaired_duration_count,
        "dropped_unrecoverable_rows": dropped_unrecoverable,
        "cleaned_rows": int(len(df)),
        "unique_users_registered": int(df.loc[df["UserID"] > 0, "UserID"].nunique()),
        "anonymous_sessions": int((df["UserID"] == 0).sum()),
        "unique_chargers": int(df["ChargerID"].nunique()),
        "unique_locations": int(df["Location"].nunique()),
        "date_min": str(df["StartDatetime"].min()),
        "date_max": str(df["StartDatetime"].max()),
        "demand_min": float(df["Demand"].min()),
        "demand_median": float(df["Demand"].median()),
        "demand_mean": float(df["Demand"].mean()),
        "demand_max": float(df["Demand"].max()),
        "duration_min": int(df["Duration"].min()),
        "duration_median": float(df["Duration"].median()),
        "duration_mean": float(df["Duration"].mean()),
        "duration_max": int(df["Duration"].max()),
    }
    return df, summary


def build_daily_timeseries(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned sessions to a continuous daily demand time-series."""
    df = df_clean.copy()
    df["Date"] = pd.to_datetime(df["StartDatetime"]).dt.floor("D")

    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            TotalDemand=("Demand", "sum"),
            MeanDemand=("Demand", "mean"),
            MedianDemand=("Demand", "median"),
            SessionCount=("Demand", "count"),
            TotalDurationMin=("Duration", "sum"),
            FastChargerSessions=("ChargerType", "sum"),
            UniqueChargers=("ChargerID", "nunique"),
        )
        .sort_values("Date")
    )

    # Reindex to continuous calendar days to handle any sparse early gap cleanly
    full_range = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    daily = daily.set_index("Date").reindex(full_range).rename_axis("Date").reset_index()
    for col in ["TotalDemand", "SessionCount", "TotalDurationMin", "FastChargerSessions", "UniqueChargers"]:
        daily[col] = daily[col].fillna(0.0)
    daily["MeanDemand"] = daily["MeanDemand"].fillna(0.0)
    daily["MedianDemand"] = daily["MedianDemand"].fillna(0.0)
    daily["Date"] = daily["Date"].dt.strftime("%Y-%m-%d")
    return daily


def run_data_cleaning() -> tuple[pd.DataFrame, dict]:
    """Execute data cleaning pipeline and persist outputs."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data()
    df_clean, summary = clean_charging_data(df_raw)
    df_clean.to_csv(CLEANED_DATA_PATH, index=False)

    daily_ts = build_daily_timeseries(df_clean)
    daily_ts.to_csv(TIMESERIES_DATA_PATH, index=False)

    with open(CLEANING_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df_clean, summary


if __name__ == "__main__":
    _, audit = run_data_cleaning()
    print(json.dumps(audit, indent=2))
