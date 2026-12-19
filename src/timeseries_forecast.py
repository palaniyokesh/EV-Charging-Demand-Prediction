"""Daily EV charging demand time-series evaluation and 30-day forecasting."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TIMESERIES_DATA_PATH,
)


def _create_ts_features(df: pd.DataFrame, target_col: str = "TotalDemand") -> pd.DataFrame:
    """Create strictly causal lag, rolling, and calendar features from daily series."""
    out = df.copy()
    dt = pd.to_datetime(out["Date"])
    out["DayIndex"] = np.arange(len(out))
    out["DayOfWeek"] = dt.dt.day_of_week
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    out["Month"] = dt.dt.month
    out["DowSin"] = np.sin(2.0 * np.pi * out["DayOfWeek"] / 7.0)
    out["DowCos"] = np.cos(2.0 * np.pi * out["DayOfWeek"] / 7.0)
    out["MonthSin"] = np.sin(2.0 * np.pi * out["Month"] / 12.0)
    out["MonthCos"] = np.cos(2.0 * np.pi * out["Month"] / 12.0)

    for lag in [1, 2, 3, 7, 14]:
        out[f"Lag_{lag}"] = out[target_col].shift(lag)
    out["RollMean_7"] = out[target_col].shift(1).rolling(7).mean()
    out["RollMean_14"] = out[target_col].shift(1).rolling(14).mean()
    out["RollStd_7"] = out[target_col].shift(1).rolling(7).std().fillna(0.0)
    return out


TS_FEATURE_COLS = [
    "DayIndex",
    "DayOfWeek",
    "IsWeekend",
    "Month",
    "DowSin",
    "DowCos",
    "MonthSin",
    "MonthCos",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_7",
    "Lag_14",
    "RollMean_7",
    "RollMean_14",
    "RollStd_7",
]


def _recursive_forecast(
    model,
    history_df: pd.DataFrame,
    horizon: int,
    target_col: str = "TotalDemand",
) -> pd.DataFrame:
    """Generate multi-step recursive daily forecasts starting after history_df."""
    work = history_df[["Date", target_col]].copy()
    last_date = pd.to_datetime(work["Date"].iloc[-1])
    base_idx = len(work)

    future_rows = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        vals = work[target_col].to_numpy()
        dow = next_date.day_of_week
        month = next_date.month

        feat_row = {
            "DayIndex": base_idx + step - 1,
            "DayOfWeek": dow,
            "IsWeekend": int(dow >= 5),
            "Month": month,
            "DowSin": np.sin(2.0 * np.pi * dow / 7.0),
            "DowCos": np.cos(2.0 * np.pi * dow / 7.0),
            "MonthSin": np.sin(2.0 * np.pi * month / 12.0),
            "MonthCos": np.cos(2.0 * np.pi * month / 12.0),
            "Lag_1": vals[-1],
            "Lag_2": vals[-2],
            "Lag_3": vals[-3],
            "Lag_7": vals[-7],
            "Lag_14": vals[-14],
            "RollMean_7": float(np.mean(vals[-7:])),
            "RollMean_14": float(np.mean(vals[-14:])),
            "RollStd_7": float(np.std(vals[-7:], ddof=1)),
        }
        pred = float(max(0.0, model.predict(pd.DataFrame([feat_row])[TS_FEATURE_COLS])[0]))
        next_str = next_date.strftime("%Y-%m-%d")
        work = pd.concat(
            [work, pd.DataFrame([{"Date": next_str, target_col: pred}])],
            ignore_index=True,
        )
        future_rows.append({"Date": next_str, "PredictedTotalDemand": pred})

    return pd.DataFrame(future_rows)


def run_timeseries_forecast(horizon_days: int = 30) -> tuple[dict, pd.DataFrame]:
    """Evaluate daily demand forecasting models on last 30 days and project next 30 days."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(TIMESERIES_DATA_PATH)
    # Trim initial partial boundary day (2021-09-30 had only 19 evening sessions)
    daily = daily[daily["Date"] >= "2021-10-01"].sort_values("Date").reset_index(drop=True)

    feat_df = _create_ts_features(daily, target_col="TotalDemand").dropna().reset_index(drop=True)

    # Chronological holdout: last 30 days
    train_ts = feat_df.iloc[:-horizon_days].reset_index(drop=True)
    test_ts = feat_df.iloc[-horizon_days:].reset_index(drop=True)

    # Seasonal Naive (t - 7)
    naive_preds = test_ts["Lag_7"].to_numpy()

    candidates = {
        "Ridge Autoregressor": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))]
        ),
        "Random Forest TS": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LightGBM TS": LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }

    metrics_list = []
    # Evaluate Seasonal Naive
    y_true = test_ts["TotalDemand"].to_numpy()
    metrics_list.append(
        {
            "Model": "Seasonal Naive (Lag-7)",
            "MAE": round(float(mean_absolute_error(y_true, naive_preds)), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, naive_preds))), 2),
            "MAPE_Pct": round(float(np.mean(np.abs((y_true - naive_preds) / np.maximum(y_true, 1.0))) * 100), 2),
            "R2": round(float(r2_score(y_true, naive_preds)), 4),
        }
    )

    best_rmse = np.inf
    best_name = ""
    best_model = None
    best_holdout_preds = None

    for name, model in candidates.items():
        model.fit(train_ts[TS_FEATURE_COLS], train_ts["TotalDemand"])
        # 1-step-ahead operational holdout evaluation (predicting next day from observed history)
        preds_1step = np.maximum(0.0, model.predict(test_ts[TS_FEATURE_COLS]))
        # Multi-step 30-day recursive holdout evaluation
        hist_end = len(daily) - horizon_days
        rec_df = _recursive_forecast(model, daily.iloc[:hist_end], horizon=horizon_days)
        preds = rec_df["PredictedTotalDemand"].to_numpy()

        mae = float(mean_absolute_error(y_true, preds_1step))
        rmse = float(np.sqrt(mean_squared_error(y_true, preds_1step)))
        mape = float(np.mean(np.abs((y_true - preds_1step) / np.maximum(y_true, 1.0))) * 100)
        r2 = float(r2_score(y_true, preds_1step))
        rec_rmse = float(np.sqrt(mean_squared_error(y_true, preds)))

        metrics_list.append(
            {
                "Model": name,
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "MAPE_Pct": round(mape, 2),
                "R2": round(r2, 4),
                "Recursive30d_RMSE": round(rec_rmse, 2),
            }
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
            best_holdout_preds = preds_1step

    # Refit winning architecture on full 365-day dataset for future 30-day projection
    assert best_model is not None and best_holdout_preds is not None
    best_model.fit(feat_df[TS_FEATURE_COLS], feat_df["TotalDemand"])
    future_df = _recursive_forecast(best_model, daily, horizon=horizon_days)

    resid_std = float(np.std(y_true - best_holdout_preds, ddof=1))
    future_df["Lower90"] = np.maximum(0.0, future_df["PredictedTotalDemand"] - 1.645 * resid_std)
    future_df["Upper90"] = future_df["PredictedTotalDemand"] + 1.645 * resid_std
    future_df["Type"] = "Forecast"

    hist_out = daily[["Date", "TotalDemand", "SessionCount", "MeanDemand"]].copy()
    hist_out["PredictedTotalDemand"] = np.nan
    hist_out["Lower90"] = np.nan
    hist_out["Upper90"] = np.nan
    hist_out["Type"] = "Historical"

    # Also attach holdout backtest predictions onto the last 30 historical rows
    holdout_dates = test_ts["Date"].tolist()
    hist_out.loc[hist_out["Date"].isin(holdout_dates), "PredictedTotalDemand"] = np.round(best_holdout_preds, 2)

    combined_ts = pd.concat([hist_out, future_df], ignore_index=True)
    combined_ts.to_csv(MODELS_DIR / "timeseries_forecast.csv", index=False)

    metrics_payload = {
        "best_model": best_name,
        "holdout_days": horizon_days,
        "forecast_horizon_days": horizon_days,
        "holdout_resid_std": round(resid_std, 2),
        "projected_30d_total_kwh": round(float(future_df["PredictedTotalDemand"].sum()), 2),
        "projected_30d_daily_avg_kwh": round(float(future_df["PredictedTotalDemand"].mean()), 2),
        "model_comparison": sorted(metrics_list, key=lambda x: x["RMSE"]),
    }
    with open(MODELS_DIR / "timeseries_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Plot historical + holdout backtest + 30-day future forecast
    fig, ax = plt.subplots(figsize=(14, 5.5))
    hist_dates = pd.to_datetime(daily["Date"])
    fut_dates = pd.to_datetime(future_df["Date"])
    hold_dates = pd.to_datetime(holdout_dates)

    ax.plot(hist_dates, daily["TotalDemand"], color="#0284c7", alpha=0.75, label="Actual Daily Total Demand (kWh)")
    ax.plot(hist_dates, daily["TotalDemand"].rolling(7).mean(), color="#1e3a8a", linewidth=2, label="7-Day Moving Average")
    ax.plot(hold_dates, best_holdout_preds, color="#f59e0b", linestyle="--", linewidth=2, label=f"30-Day Backtest ({best_name})")
    ax.plot(fut_dates, future_df["PredictedTotalDemand"], color="#10b981", linewidth=2.4, label="30-Day Future Forecast")
    ax.fill_between(
        fut_dates,
        future_df["Lower90"],
        future_df["Upper90"],
        color="#10b981",
        alpha=0.2,
        label="90% Forecast Interval",
    )
    ax.set_title(f"Daily EV Charging Demand & 30-Day Forecast ({best_name})", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Daily Demand (kWh)")
    ax.legend(loc="upper left", ncol=2)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "timeseries_forecast.png", dpi=150)
    plt.close(fig)

    return metrics_payload, combined_ts


if __name__ == "__main__":
    summary, _ = run_timeseries_forecast()
    print(json.dumps(summary, indent=2))
