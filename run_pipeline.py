"""End-to-end pipeline orchestrator for the EV Charging Demand Prediction project."""

from __future__ import annotations

import json
import time

from src.data_cleaning import run_data_cleaning
from src.eda import run_eda
from src.explainability import run_explainability
from src.feature_engineering import run_feature_engineering
from src.timeseries_forecast import run_timeseries_forecast
from src.train_classification import train_and_evaluate_classification
from src.train_regression import train_and_evaluate_regression


def main() -> None:
    """Execute the full ML workflow from raw CSV to serialized models and insights."""
    t_start = time.perf_counter()

    print("[1/7] Running data cleaning...")
    _, audit = run_data_cleaning()
    print(f"      Cleaned rows: {audit['cleaned_rows']} (removed {audit['exact_duplicates_removed']} dups, {audit['dropped_unrecoverable_rows']} invalid)")

    print("[2/7] Running leak-free feature engineering...")
    _, feat_info = run_feature_engineering()
    print(f"      Train rows: {feat_info['train_rows']}, Test rows: {feat_info['test_rows']}, Median threshold: {feat_info['median_demand_threshold']} kWh")

    print("[3/7] Generating EDA summaries & figures...")
    eda_summary = run_eda()
    print(f"      Total demand: {eda_summary['total_demand_kwh']:,.2f} kWh across {eda_summary['total_sessions']:,} sessions")

    print("[4/7] Training & evaluating regression models...")
    reg_df, _ = train_and_evaluate_regression()
    print(reg_df.to_string(index=False))

    print("[5/7] Training & evaluating classification models + imbalance strategies...")
    clf_df, imb_df, _ = train_and_evaluate_classification()
    print(clf_df.to_string(index=False))
    print("\nImbalance Handling Benchmark:")
    print(imb_df.to_string(index=False))

    print("[6/7] Generating Feature Importance, SHAP & LIME explainability artifacts...")
    xai_summary = run_explainability()
    print(f"      Top SHAP Reg feature: {xai_summary['regression_shap_importance'][0]}")
    print(f"      Top SHAP Clf feature: {xai_summary['classification_shap_importance'][0]}")

    print("[7/7] Running daily time-series demand forecasting...")
    ts_metrics, _ = run_timeseries_forecast()
    print(f"      Best TS model: {ts_metrics['best_model']} | 30-day projected total: {ts_metrics['projected_30d_total_kwh']:,.2f} kWh")

    elapsed = time.perf_counter() - t_start
    print(f"\nEnd-to-end pipeline completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
