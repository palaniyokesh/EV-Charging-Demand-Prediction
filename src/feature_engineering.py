"""Feature engineering with leak-free out-of-fold historical encodings."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLEANED_DATA_PATH,
    FEATURE_LOOKUP_PATH,
    FEATURES_DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RANDOM_STATE,
    TARGET_CLF,
    TARGET_REG,
    TEST_SIZE,
)

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES


def assign_time_of_day(hour: pd.Series) -> pd.Series:
    """Map hour of day (0-23) to interpretable time-of-day buckets."""
    conditions = [
        (hour >= 6) & (hour < 12),
        (hour >= 12) & (hour < 18),
        (hour >= 18) & (hour < 24),
    ]
    choices = ["Morning", "Afternoon", "Evening"]
    return pd.Series(np.select(conditions, choices, default="Night"), index=hour.index)


def add_temporal_and_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, cyclical, and user-registration features (zero target leakage)."""
    out = df.copy()
    start_dt = pd.to_datetime(out["StartDatetime"])

    out["StartHour"] = start_dt.dt.hour.astype(int)
    out["StartDayOfWeek"] = start_dt.dt.day_of_week.astype(int)
    out["StartMonth"] = start_dt.dt.month.astype(int)
    out["StartDayOfMonth"] = start_dt.dt.day.astype(int)
    out["IsWeekend"] = (out["StartDayOfWeek"] >= 5).astype(int)
    out["TimeOfDay"] = assign_time_of_day(out["StartHour"])

    out["HourSin"] = np.sin(2.0 * np.pi * out["StartHour"] / 24.0)
    out["HourCos"] = np.cos(2.0 * np.pi * out["StartHour"] / 24.0)
    out["DowSin"] = np.sin(2.0 * np.pi * out["StartDayOfWeek"] / 7.0)
    out["DowCos"] = np.cos(2.0 * np.pi * out["StartDayOfWeek"] / 7.0)

    out["IsRegisteredUser"] = (out["UserID"] > 0).astype(int)
    return out


def _smoothed_target_stats(
    keys: pd.Series,
    target: pd.Series,
    global_mean: float,
    smoothing: float = 10.0,
) -> tuple[dict, dict]:
    """Compute smoothed mean target and session counts per group key."""
    grouped = target.groupby(keys).agg(["count", "sum"])
    smoothed_mean = (grouped["sum"] + smoothing * global_mean) / (grouped["count"] + smoothing)
    return smoothed_mean.to_dict(), grouped["count"].to_dict()


def build_leak_free_features(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Engineer all features with strict train-test isolation and OOF encodings."""
    df = add_temporal_and_user_features(df_clean)

    # Split indices first so no test targets influence threshold or historical encodings.
    # Stratify by Location + ChargerType so regional/charger distributions match cleanly.
    strat_key = df["Location"].astype(str) + "_" + df["ChargerType"].astype(str)
    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=strat_key,
    )

    df["Split"] = "train"
    df.loc[test_idx, "Split"] = "test"

    train_df = df.loc[train_idx]
    global_mean = float(train_df[TARGET_REG].mean())
    median_threshold = float(train_df[TARGET_REG].median())

    # Classification target defined strictly from training median Demand
    df[TARGET_CLF] = (df[TARGET_REG] >= median_threshold).astype(int)

    # Initialize historical columns
    hist_cols = [
        "ChargerHistAvgDemand",
        "ChargerHistSessions",
        "LocationHistAvgDemand",
        "UserHistAvgDemand",
        "UserHistSessions",
    ]
    for col in hist_cols:
        df[col] = np.nan

    # 1. Out-of-fold historical stats inside training set (prevents self-target leakage)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx_arr = np.array(train_idx)

    for tr_sub_pos, val_sub_pos in kf.split(train_idx_arr):
        fold_tr_idx = train_idx_arr[tr_sub_pos]
        fold_val_idx = train_idx_arr[val_sub_pos]

        fold_tr = df.loc[fold_tr_idx]
        fold_val = df.loc[fold_val_idx]
        fold_mean = float(fold_tr[TARGET_REG].mean())

        chg_avg, chg_cnt = _smoothed_target_stats(
            fold_tr["ChargerID"], fold_tr[TARGET_REG], fold_mean, smoothing=10.0
        )
        loc_avg, _ = _smoothed_target_stats(
            fold_tr["Location"], fold_tr[TARGET_REG], fold_mean, smoothing=20.0
        )

        reg_mask_tr = fold_tr["UserID"] > 0
        usr_avg, usr_cnt = _smoothed_target_stats(
            fold_tr.loc[reg_mask_tr, "UserID"],
            fold_tr.loc[reg_mask_tr, TARGET_REG],
            fold_mean,
            smoothing=10.0,
        )

        df.loc[fold_val_idx, "ChargerHistAvgDemand"] = fold_val["ChargerID"].map(chg_avg).fillna(fold_mean)
        df.loc[fold_val_idx, "ChargerHistSessions"] = fold_val["ChargerID"].map(chg_cnt).fillna(0)
        df.loc[fold_val_idx, "LocationHistAvgDemand"] = fold_val["Location"].map(loc_avg).fillna(fold_mean)

        is_reg_val = fold_val["UserID"] > 0
        usr_hist_avg = np.where(
            is_reg_val,
            fold_val["UserID"].map(usr_avg).fillna(fold_mean),
            fold_mean,
        )
        usr_hist_cnt = np.where(
            is_reg_val,
            fold_val["UserID"].map(usr_cnt).fillna(0),
            0,
        )
        df.loc[fold_val_idx, "UserHistAvgDemand"] = usr_hist_avg
        df.loc[fold_val_idx, "UserHistSessions"] = usr_hist_cnt

    # 2. Fit full-train stats for test set and inference lookup
    full_chg_avg, full_chg_cnt = _smoothed_target_stats(
        train_df["ChargerID"], train_df[TARGET_REG], global_mean, smoothing=10.0
    )
    full_loc_avg, full_loc_cnt = _smoothed_target_stats(
        train_df["Location"], train_df[TARGET_REG], global_mean, smoothing=20.0
    )
    reg_mask_full = train_df["UserID"] > 0
    full_usr_avg, full_usr_cnt = _smoothed_target_stats(
        train_df.loc[reg_mask_full, "UserID"],
        train_df.loc[reg_mask_full, TARGET_REG],
        global_mean,
        smoothing=10.0,
    )

    test_df = df.loc[test_idx]
    df.loc[test_idx, "ChargerHistAvgDemand"] = test_df["ChargerID"].map(full_chg_avg).fillna(global_mean)
    df.loc[test_idx, "ChargerHistSessions"] = test_df["ChargerID"].map(full_chg_cnt).fillna(0)
    df.loc[test_idx, "LocationHistAvgDemand"] = test_df["Location"].map(full_loc_avg).fillna(global_mean)

    is_reg_test = test_df["UserID"] > 0
    df.loc[test_idx, "UserHistAvgDemand"] = np.where(
        is_reg_test,
        test_df["UserID"].map(full_usr_avg).fillna(global_mean),
        global_mean,
    )
    df.loc[test_idx, "UserHistSessions"] = np.where(
        is_reg_test,
        test_df["UserID"].map(full_usr_cnt).fillna(0),
        0,
    )

    # Build inference lookup dictionary for the Streamlit dashboard
    loc_charger_defaults = (
        train_df.groupby(["Location", "ChargerType"], as_index=False)
        .agg(
            avg_demand=("Demand", "mean"),
            avg_duration=("Duration", "mean"),
            sessions=("Demand", "count"),
        )
    )
    loc_type_map = {
        f"{row['Location']}|{int(row['ChargerType'])}": {
            "avg_demand": round(float(row["avg_demand"]), 3),
            "avg_duration": round(float(row["avg_duration"]), 1),
            "sessions": int(row["sessions"]),
        }
        for _, row in loc_charger_defaults.iterrows()
    }

    # Typical charger sessions per location+type in train
    charger_summary_by_loc = (
        train_df.groupby("Location")
        .agg(
            avg_charger_sessions=("ChargerID", lambda s: len(s) / max(1, s.nunique())),
        )
    )

    reg_user_avg_sessions = float(
        train_df.loc[reg_mask_full].groupby("UserID").size().mean()
    ) if reg_mask_full.any() else 0.0
    reg_user_avg_demand = float(train_df.loc[reg_mask_full, TARGET_REG].mean()) if reg_mask_full.any() else global_mean

    lookup = {
        "median_demand_threshold": round(median_threshold, 4),
        "global_mean_demand": round(global_mean, 4),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_high_demand_rate": round(float(df.loc[train_idx, TARGET_CLF].mean()), 4),
        "test_high_demand_rate": round(float(df.loc[test_idx, TARGET_CLF].mean()), 4),
        "locations": sorted(df["Location"].unique().tolist()),
        "location_stats": {
            loc: {
                "avg_demand": round(float(full_loc_avg[loc]), 4),
                "sessions": int(full_loc_cnt.get(loc, 0)),
                "avg_charger_sessions": round(float(charger_summary_by_loc.loc[loc, "avg_charger_sessions"]), 1),
            }
            for loc in sorted(df["Location"].unique().tolist())
        },
        "location_chargertype_stats": loc_type_map,
        "registered_user_defaults": {
            "avg_demand": round(reg_user_avg_demand, 4),
            "avg_sessions": round(reg_user_avg_sessions, 1),
        },
        "median_charger_sessions": float(np.median(list(full_chg_cnt.values()))),
        "feature_columns": ALL_MODEL_FEATURES,
    }
    return df, lookup


def run_feature_engineering() -> tuple[pd.DataFrame, dict]:
    """Load cleaned data, build features, and persist dataset + lookup JSON."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(CLEANED_DATA_PATH)
    df_feat, lookup = build_leak_free_features(df_clean)
    df_feat.to_csv(FEATURES_DATA_PATH, index=False)

    with open(FEATURE_LOOKUP_PATH, "w", encoding="utf-8") as f:
        json.dump(lookup, f, indent=2)

    return df_feat, lookup


if __name__ == "__main__":
    df_out, info = run_feature_engineering()
    print("Feature dataset shape:", df_out.shape)
    print("Median threshold:", info["median_demand_threshold"])
    print("Train HighDemand rate:", info["train_high_demand_rate"])
    print("Test HighDemand rate:", info["test_high_demand_rate"])
