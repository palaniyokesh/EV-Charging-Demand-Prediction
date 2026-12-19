# EV Charging Demand Prediction & Usage Pattern Analysis

End-to-end machine learning system and interactive Streamlit dashboard for analyzing electric vehicle (EV) charging session behavior, predicting session energy demand (kWh), classifying high-demand charging sessions, benchmarking class-imbalance techniques, explaining predictions with SHAP and LIME, and forecasting daily network energy load.

## Project Structure

```text
ev-charging-demand-prediction/
├── app.py                              # Interactive 5-tab Streamlit dashboard
├── run_pipeline.py                     # End-to-end training & evaluation orchestrator
├── requirements.txt                    # Python dependencies
├── README.md                           # Setup & usage guide
├── data/
│   ├── raw/ChargingRecords.csv         # Raw EV charging transactions (72,856 rows)
│   └── processed/
│       ├── charging_cleaned.csv        # Cleaned records (72,799 rows)
│       ├── charging_features.csv       # Leak-free engineered features + train/test split
│       └── daily_demand_ts.csv         # Daily aggregated network demand series
├── models/
│   ├── best_regressor.joblib           # Best serialized regression pipeline (LightGBM)
│   ├── best_classifier.joblib          # Best serialized classification pipeline (XGBoost)
│   ├── feature_lookup.json             # Train-only lookup stats & median threshold
│   ├── regression_results.csv          # 6-model regression benchmark
│   ├── classification_results.csv      # 7-model classification benchmark
│   ├── imbalance_results.csv           # ROS / SMOTE / ADASYN benchmark
│   ├── clf_diagnostics.json            # ROC curves & confusion matrix
│   ├── explainability_summary.json     # Feature importance, SHAP & LIME summaries
│   ├── timeseries_metrics.json         # Daily forecast evaluation metrics
│   └── timeseries_forecast.csv         # Historical + 30-day projected demand
├── notebooks/
│   └── 01_ev_charging_end_to_end.ipynb # Interactive notebook walkthrough
├── reports/
│   ├── data_cleaning_summary.json
│   ├── eda_summary.json
│   ├── project_report.md               # Technical project report & findings
│   ├── presentation_outline.md         # Slide-by-slide executive presentation
│   └── figures/                        # High-resolution EDA, model, XAI & forecast plots
└── src/
    ├── __init__.py
    ├── config.py                       # Paths, constants & feature schema
    ├── data_cleaning.py                # Cleaning, timestamp duration repair & daily aggregation
    ├── feature_engineering.py          # Calendar, cyclical & OOF leak-free historical features
    ├── eda.py                          # Exploratory analysis & visualization generation
    ├── train_regression.py             # Linear, DT, RF, GB, XGBoost, LightGBM regressors
    ├── train_classification.py         # LR, DT, RF, KNN, SVM, XGBoost, LightGBM + Imbalance
    ├── explainability.py               # Feature importance, SHAP & LIME
    └── timeseries_forecast.py          # Daily time-series evaluation & 30-day projection
```

## Setup & Installation

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the End-to-End Pipeline

To reproduce all cleaned datasets, engineered features, trained models, evaluation tables, XAI artifacts, time-series forecasts, and figures from scratch:

```bash
python run_pipeline.py
```

## Launching the Streamlit Dashboard

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser to explore:
- **Overview & EDA**: Dynamic KPIs, location/charger-type breakdowns, hourly/weekly trends, and data-quality audit.
- **Demand & Risk Predictor**: Interactive session simulator predicting exact energy demand (kWh), high-demand probability, and live SHAP + LIME explanations.
- **Model Benchmarks**: Regression comparison (MAE, MSE, RMSE, R²), Classification comparison (Accuracy, Precision, Recall, F1, ROC-AUC), ROC curves, and ROS/SMOTE/ADASYN imbalance benchmarks.
- **Explainable AI (SHAP & LIME)**: Global SHAP importance rankings, beeswarm plots, and local LIME explanations.
- **Time-Series Forecast & Insights**: Daily total demand history, 30-day holdout backtest, 30-day recursive forecast with 90% intervals, and business recommendations.
