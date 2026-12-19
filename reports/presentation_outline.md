# EV Charging Demand Prediction & Usage Pattern Analysis — Presentation Deck

## Slide 1: Title & Problem Statement
- **Project**: EV Charging Demand Prediction and Usage Pattern Analysis
- **Domain**: Electric Vehicles (EV) & Sustainable Transportation
- **Objective**: Analyze 72,000+ charging sessions to forecast energy demand (kWh), classify high-demand sessions, uncover usage patterns, explain model decisions with SHAP & LIME, and deploy an interactive Streamlit dashboard.

## Slide 2: Dataset & Data Quality Pipeline
- **Raw Dataset**: `72,856` records across `13` attributes (`2021-09-30` to `2022-09-30`).
- **Cleaning Actions**:
  - Removed `13` exact duplicates.
  - Repaired `691` non-positive `Duration` entries from exact timestamp deltas.
  - Removed `44` unrecoverable records → **`72,799` clean sessions** (`1.27 GWh` total energy).
- **Zero-Leakage Feature Engineering**:
  - Split 80/20 first (`58,239` train / `14,560` test).
  - Derived cyclical time encodings, `TimeOfDay`, `IsWeekend`, `IsRegisteredUser`, and 5-fold Out-of-Fold Bayesian-smoothed historical averages.

## Slide 3: Key Exploratory Data Analysis (EDA) Insights
- **AC vs DC Regimes**: Slow AC chargers (`79.5%` of sessions) average `17.06 kWh` over `181.4 min`; Fast DC chargers (`20.5%`) deliver `18.95 kWh` in just `36.1 min`.
- **Top Locations**: `Public area` leads session count; `apartment` leads cumulative energy volume; `accommodation` shows the highest mean kWh per session.
- **Peak Hours**: Session starts peak at **6:00 PM (18:00)**; average kWh per session peaks at **11:00 PM (23:00)** due to overnight charging.

## Slide 4: Regression — Charging Demand Prediction
- **Best Model**: **LightGBM** (`R² = 0.8896`, `RMSE = 4.4624 kWh`, `MAE = 2.3546 kWh`).
- **Runner-ups**: XGBoost (`R² = 0.8883`), Random Forest (`R² = 0.8848`), Gradient Boosting (`R² = 0.8810`), Decision Tree (`R² = 0.8530`), Linear Regression (`R² = 0.6632`).
- **Takeaway**: Tree ensembles capture non-linear charging power dynamics across slow/fast hardware far better than linear models.

## Slide 5: Classification & Class Imbalance Analysis
- **Target**: `HighDemand >= 14.12 kWh` (training median).
- **Best Model**: **XGBoost** (`ROC-AUC = 0.9826`, `Accuracy = 0.9391`, `F1 = 0.9401`, `Recall = 0.9594`).
- **Imbalance Handling (ROS, SMOTE, ADASYN)**:
  - Median split is naturally balanced (`50.0%`).
  - Benchmarked on imbalanced **Peak Demand (Top 25%, `25.2%` pos)**: Random Oversampling (`0.9453` recall), ADASYN (`0.9320` recall), and SMOTE (`0.9187` recall, `0.8868` F1) improve peak event detection over baseline (`0.8903` recall).

## Slide 6: Explainable AI (SHAP & LIME)
- **Top Global SHAP Drivers**: `Duration`, `ChargerType`, `UserHistAvgDemand`, `ChargerHistAvgDemand`, and historical session counts.
- **Local LIME Explanations**: Provide human-readable threshold rules explaining every individual session prediction inside the dashboard.

## Slide 7: Time-Series Forecasting & Business Recommendations
- **Daily Forecasting**: **Random Forest TS** (`MAE = 490.59 kWh`, `RMSE = 856.79 kWh`) projects **115,571 kWh** over the next 30 days (~`3,852 kWh/day`).
- **Business Value**:
  1. Time-of-use pricing to shift 6 PM peak plug-ins toward overnight capacity.
  2. Targeted DC fast-charger expansion at high-turnover public hubs.
  3. Proactive maintenance scheduling & grid load allocation via 30-day forecasts.

## Slide 8: Live Streamlit Dashboard Demo
- Interactive 5-tab application (`app.py`) integrating global filters, EDA, real-time predictions with live SHAP/LIME, model comparisons, and 30-day load forecasting.
