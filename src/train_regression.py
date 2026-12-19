"""Train and evaluate regression models for EV charging demand (kWh) prediction."""

from __future__ import annotations

import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_REG,
)

FEATURE_COLS = CATEGORICAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer matching the feature schema."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
    )


def get_regression_models() -> dict[str, object]:
    """Return dictionary of candidate regression estimators."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=5,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.06,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=350,
            learning_rate=0.06,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


def train_and_evaluate_regression() -> tuple[pd.DataFrame, Pipeline]:
    """Train all regression models on Split=='train', evaluate on Split=='test'."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_DATA_PATH)
    train_df = df[df["Split"] == "train"].reset_index(drop=True)
    test_df = df[df["Split"] == "test"].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_REG]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_REG]

    models = get_regression_models()
    results = []
    best_r2 = -np.inf
    best_pipeline: Pipeline | None = None
    best_name = ""
    best_preds: np.ndarray | None = None

    for name, estimator in models.items():
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), a_min=0.0, a_max=None)
        elapsed = time.perf_counter() - t0

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "Model": name,
                "MAE": round(mae, 4),
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "R2": round(r2, 4),
                "TrainTimeSec": round(elapsed, 2),
            }
        )
        if r2 > best_r2:
            best_r2 = r2
            best_pipeline = pipe
            best_name = name
            best_preds = preds

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    results_df.to_csv(MODELS_DIR / "regression_results.csv", index=False)

    assert best_pipeline is not None and best_preds is not None
    joblib.dump(best_pipeline, MODELS_DIR / "best_regressor.joblib")

    # Save sample of actual vs predicted for dashboard inspection
    pred_sample = pd.DataFrame(
        {
            "ActualDemand": y_test.values,
            "PredictedDemand": np.round(best_preds, 3),
            "Residual": np.round(y_test.values - best_preds, 3),
            "ChargerType": test_df["ChargerType"].values,
            "Location": test_df["Location"].values,
        }
    )
    pred_sample.to_csv(MODELS_DIR / "reg_test_predictions.csv", index=False)

    # Plot 1: Regression Model Comparison (R2 & RMSE)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=results_df, x="R2", y="Model", hue="Model", legend=False, palette="Blues_r", ax=axes[0])
    axes[0].set_title("Regression Models: R² Score (Higher is Better)", fontweight="bold")
    axes[0].set_xlim(0, 1.0)

    sns.barplot(data=results_df.sort_values("RMSE"), x="RMSE", y="Model", hue="Model", legend=False, palette="Oranges_r", ax=axes[1])
    axes[1].set_title("Regression Models: RMSE in kWh (Lower is Better)", fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Actual vs Predicted & Residuals for best model
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(
        len(pred_sample), size=min(4000, len(pred_sample)), replace=False
    )
    sub = pred_sample.iloc[sample_idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(sub["ActualDemand"], sub["PredictedDemand"], alpha=0.25, s=12, color="#0284c7")
    lim = max(sub["ActualDemand"].max(), sub["PredictedDemand"].max())
    axes[0].plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_title(f"{best_name}: Actual vs Predicted Demand (R² = {best_r2:.4f})", fontweight="bold")
    axes[0].set_xlabel("Actual Demand (kWh)")
    axes[0].set_ylabel("Predicted Demand (kWh)")
    axes[0].legend()

    sns.histplot(pred_sample["Residual"], bins=60, kde=True, color="#7c3aed", ax=axes[1])
    axes[1].axvline(0, color="#ef4444", linestyle="--")
    axes[1].set_title(f"{best_name}: Residual Distribution", fontweight="bold")
    axes[1].set_xlabel("Residual (Actual - Predicted kWh)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    return results_df, best_pipeline


if __name__ == "__main__":
    res_df, _ = train_and_evaluate_regression()
    print(res_df.to_string(index=False))
