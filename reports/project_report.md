# EV Charging Demand Prediction & Usage Pattern Analysis — Project Report

## 1. Executive Summary
This project delivers an end-to-end machine learning and analytics pipeline over **72,856 raw EV charging records** spanning **2021-09-30 to 2022-09-30** across **14 location categories**, **2,118 chargers**, and **2,336 registered users** (plus anonymous sessions).

Key outcomes on strictly held-out test data:
- **Regression (Demand in kWh)**: **LightGBM** achieved the highest accuracy with **R² = 0.8896**, **RMSE = 4.4624 kWh**, and **MAE = 2.3546 kWh** across 6 candidate algorithms.
- **Classification (High-Demand >= 14.12 kWh)**: **XGBoost** led all 7 classifiers with **ROC-AUC = 0.9826**, **Accuracy = 0.9391**, **F1-Score = 0.9401**, **Precision = 0.9215**, and **Recall = 0.9594**.
- **Explainable AI (SHAP & LIME)**: Session `Duration`, `ChargerType`, `UserHistAvgDemand`, `ChargerHistAvgDemand`, and historical session counts emerged as the dominant drivers of both continuous energy demand and high-demand classification.
- **Time-Series Forecasting**: **Random Forest TS** achieved the lowest 30-day holdout error (**MAE = 490.59 kWh**, **RMSE = 856.79 kWh**) and projects **115,570.65 kWh** (~**3,852.35 kWh/day**) over the next 30-day planning horizon.

---

## 2. Data Understanding & Cleaning (`src/data_cleaning.py`)
Raw dataset shape: **72,856 rows × 13 columns** (`UserID`, `ChargerID`, `ChargerCompany`, `Location`, `ChargerType`, `StartDay`, `StartTime`, `EndDay`, `EndTime`, `StartDatetime`, `EndDatetime`, `Duration`, `Demand`).

Audit & cleaning actions:
- **Missing values**: `0` missing entries in the raw file.
- **Exact duplicates removed**: `13` rows removed (`72,843` remaining).
- **Duration anomaly detection & repair**: `735` raw rows had `Duration <= 0` (including `17` negative durations). Using exact timestamp deltas `(EndDT - StartDT)` in minutes:
  - `691` sessions with valid positive timestamp deltas were repaired cleanly.
  - `44` unrecoverable rows (with both `Duration <= 0` and timestamp delta `<= 0`) were removed.
- **Final clean dataset**: **72,799 sessions**, delivering **1,269,923.61 kWh** total energy (mean `17.444 kWh`, median `14.10 kWh`, max `97.00 kWh`; mean duration `151.61 min`, median `112.0 min`).

---

## 3. Exploratory Data Analysis (`src/eda.py`)
Key empirical patterns observed across the 72,799 cleaned sessions:
- **Charger Type Bifurcation**:
  - **Slow / AC (`ChargerType = 0`)**: `57,869` sessions (79.5%), averaging `17.057 kWh` over `181.43 minutes` (~5.6 kW effective rate).
  - **Fast / DC (`ChargerType = 1`)**: `14,930` sessions (20.5%), averaging `18.946 kWh` in just `36.06 minutes` (~31.5 kW effective rate).
- **Location Mix**:
  - Highest volume: `public area` (`14,082` sessions raw / highest session count), closely followed by `apartment` (highest cumulative total energy delivered).
  - Highest average demand per session: `accommodation` and `bus garage` / `camping` segments.
- **Temporal Dynamics**:
  - Peak session start volume occurs at **hour 18 (6:00 PM)** as commuters plug in.
  - Peak mean demand per session occurs at **hour 23 (11:00 PM)** due to long overnight charging sessions.
  - Weekends (`18,916` sessions, `17.607 kWh` mean) show slightly higher per-session demand than weekdays (`53,883` sessions, `17.387 kWh` mean).
- **Company Comparison**:
  - `Company 1` accounts for `45,692` sessions (`17.891 kWh` mean, `179.62 min` avg duration) vs `Company 0` with `27,107` sessions (`16.691 kWh` mean, `104.41 min` avg duration).

---

## 4. Leak-Free Feature Engineering (`src/feature_engineering.py`)
To prevent any target or threshold leakage:
1. **Split First**: Stratified 80/20 split (`58,239` train / `14,560` test, `random_state=42`) on `Location + ChargerType` before computing any target statistics.
2. **Classification Target**: `HighDemand = 1` if `Demand >= 14.12 kWh` (training median), resulting in an exact `50.0%` training positive rate and `49.76%` test positive rate.
3. **Temporal & Cyclical Features**: `StartHour`, `StartDayOfWeek`, `StartMonth`, `StartDayOfMonth`, `IsWeekend`, `TimeOfDay` (`Night`, `Morning`, `Afternoon`, `Evening`), and cyclical encodings (`HourSin`, `HourCos`, `DowSin`, `DowCos`).
4. **User Registration Flag**: `IsRegisteredUser = (UserID > 0)` separating `31,529` anonymous sessions (`UserID = 0`) from `2,336` registered accounts.
5. **5-Fold Out-of-Fold (OOF) Smoothed Historical Features**: `ChargerHistAvgDemand`, `ChargerHistSessions`, `LocationHistAvgDemand`, `UserHistAvgDemand`, and `UserHistSessions` computed via 5-fold OOF Bayesian-smoothed encoding inside the training fold and full-train mapping onto the test fold (with `UserID = 0` mapped to neutral global priors).

---

## 5. Model Evaluation & Comparison

### 5.1 Regression — Charging Demand Prediction (`src/train_regression.py`)
| Model | MAE (kWh) | MSE | RMSE (kWh) | R² | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **2.3546** | **19.9126** | **4.4624** | **0.8896** | 1.01 |
| XGBoost | 2.3792 | 20.1422 | 4.4880 | 0.8883 | 2.16 |
| Random Forest | 2.3118 | 20.7836 | 4.5589 | 0.8848 | 10.78 |
| Gradient Boosting | 2.4659 | 21.4688 | 4.6334 | 0.8810 | 25.39 |
| Decision Tree | 2.5837 | 26.5176 | 5.1495 | 0.8530 | 0.58 |
| Linear Regression | 5.2382 | 60.7589 | 7.7948 | 0.6632 | 0.27 |

Non-linear tree ensembles significantly outperform Linear Regression (`R² 0.8896` vs `0.6632`) because energy delivery follows distinct power curves across `ChargerType` (AC vs DC) and `Duration` saturation.

### 5.2 Classification — High-Demand Session Prediction (`src/train_classification.py`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.9391** | 0.9215 | 0.9594 | **0.9401** | **0.9826** | 2.33 |
| LightGBM | 0.9383 | 0.9194 | **0.9602** | 0.9394 | 0.9818 | 1.77 |
| Random Forest | 0.9359 | **0.9220** | 0.9517 | 0.9366 | 0.9790 | 2.25 |
| Decision Tree | 0.9172 | 0.9067 | 0.9292 | 0.9178 | 0.9606 | 0.44 |
| SVM (RBF-Approx) | 0.8825 | 0.8784 | 0.8865 | 0.8825 | 0.9511 | 10.44 |
| Logistic Regression | 0.8605 | 0.8651 | 0.8526 | 0.8588 | 0.9272 | 0.39 |
| KNN | 0.8230 | 0.8130 | 0.8369 | 0.8247 | 0.9058 | 2.12 |

### 5.3 Class Imbalance Audit & Resampling Benchmark
- **Primary Median-Split Target (`HighDemand >= 14.12 kWh`)**: Naturally balanced (`50.0%` positive in train), so SMOTE yields virtually identical performance to no resampling (`F1 = 0.9381` vs `0.9380`).
- **Imbalanced Peak-Demand Tier (`Demand >= 23.20 kWh`, Top 25% — `25.16%` positive)**:
  - **Baseline (No Resampling)**: Recall `0.8903`, Precision `0.8838`, F1 `0.8870`, ROC-AUC `0.9843`
  - **Random Oversampling**: Recall `0.9453`, Precision `0.8246`, F1 `0.8808`, ROC-AUC `0.9843`
  - **SMOTE**: Recall `0.9187`, Precision `0.8570`, F1 `0.8868`, ROC-AUC `0.9837`
  - **ADASYN**: Recall `0.9320`, Precision `0.8419`, F1 `0.8847`, ROC-AUC `0.9835`
  - *Takeaway*: Resampling reliably lifts Peak-Demand recall (+2.8 to +5.5 percentage points) when missed peak events carry high operational cost, with SMOTE preserving the strongest F1 balance (`0.8868`).

---

## 6. Explainable AI (`src/explainability.py`)
Global **SHAP** (`Mean |SHAP|`) across 1,500 held-out test sessions confirms consistent top drivers across both tasks:
1. `Duration` (Reg `8.067 kWh` | Clf `2.925`)
2. `ChargerType` (Reg `3.293 kWh` | Clf `1.235`)
3. `UserHistAvgDemand` (Reg `2.161 kWh` | Clf `1.031`)
4. `ChargerHistAvgDemand` (Reg `0.676 kWh` | Clf `0.309`)
5. `UserHistSessions` / `ChargerHistSessions`

Local **LIME** explanations quantify exact feature threshold contributions per individual session (e.g., showing how `ChargerType > 0` offsets short `Duration` on fast DC stations).

---

## 7. Daily Time-Series Forecasting (`src/timeseries_forecast.py`)
Evaluated on a chronological 30-day holdout (`2022-09-01` to `2022-09-30`, containing a sharp single-day drop to `719.62 kWh` on `2022-09-05`):
- **Random Forest TS** outperformed LightGBM TS, Ridge Autoregressor, and Seasonal Naive (Lag-7) with **MAE = 490.59 kWh** and **RMSE = 856.79 kWh**.
- Refitted on the full 365-day history (`2021-10-01` to `2022-09-30`), the 30-day forward projection estimates **115,570.65 kWh** total demand (~**3,852.35 kWh/day**).
