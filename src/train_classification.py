"""Train, evaluate, and benchmark classification models and imbalance strategies."""

from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_CLF,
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


def get_classification_models() -> dict[str, object]:
    """Return dictionary of candidate classification estimators."""
    svm_rbf_approx = Pipeline(
        steps=[
            ("nystroem", Nystroem(kernel="rbf", gamma=0.05, n_components=250, random_state=RANDOM_STATE)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_STATE), cv=3)),
        ]
    )
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "SVM": svm_rbf_approx,
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.06,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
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


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute standard binary classification metrics."""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_imbalance_benchmark(
    X_train_t: np.ndarray,
    y_train_median: np.ndarray,
    X_test_t: np.ndarray,
    y_test_median: np.ndarray,
    y_train_reg: np.ndarray,
    y_test_reg: np.ndarray,
) -> pd.DataFrame:
    """Audit class balance on median HighDemand and benchmark ROS/SMOTE/ADASYN on imbalanced PeakDemand (>=75th pct)."""
    # 1. Primary target class balance check
    pos_rate = float(np.mean(y_train_median))

    # 2. Secondary Peak Demand (>= 75th percentile of train Demand) to benchmark imbalance handlers meaningfully
    p75_thresh = float(np.percentile(y_train_reg, 75))
    y_train_peak = (y_train_reg >= p75_thresh).astype(int)
    y_test_peak = (y_test_reg >= p75_thresh).astype(int)

    samplers = {
        "Baseline (No Resampling)": None,
        "Random Oversampling": RandomOverSampler(random_state=RANDOM_STATE),
        "SMOTE": SMOTE(random_state=RANDOM_STATE),
        "ADASYN": ADASYN(random_state=RANDOM_STATE),
    }

    rows = []
    # Also evaluate SMOTE on primary median target to verify stability
    for label, sampler in samplers.items():
        if sampler is None:
            X_res, y_res = X_train_t, y_train_peak
        else:
            X_res, y_res = sampler.fit_resample(X_train_t, y_train_peak)

        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.06,
            num_leaves=47,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test_t)
        y_prob = clf.predict_proba(X_test_t)[:, 1]
        metrics = _evaluate_binary(y_test_peak, y_pred, y_prob)
        rows.append(
            {
                "TargetScenario": f"PeakDemand (>= {p75_thresh:.2f} kWh, {np.mean(y_train_peak)*100:.1f}% pos)",
                "Strategy": label,
                "TrainSamples": int(len(y_res)),
                "TrainPosRate": round(float(np.mean(y_res)), 4),
                **metrics,
            }
        )

    # Also log primary median-split class check
    for label in ["Baseline (No Resampling)", "SMOTE"]:
        if label == "Baseline (No Resampling)":
            X_res, y_res = X_train_t, y_train_median
        else:
            X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_t, y_train_median)
        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.06,
            num_leaves=47,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test_t)
        y_prob = clf.predict_proba(X_test_t)[:, 1]
        metrics = _evaluate_binary(y_test_median, y_pred, y_prob)
        rows.append(
            {
                "TargetScenario": f"HighDemand (>= median, {pos_rate*100:.1f}% pos)",
                "Strategy": label,
                "TrainSamples": int(len(y_res)),
                "TrainPosRate": round(float(np.mean(y_res)), 4),
                **metrics,
            }
        )

    imb_df = pd.DataFrame(rows)
    imb_df.to_csv(MODELS_DIR / "imbalance_results.csv", index=False)

    # Plot imbalance comparison for PeakDemand
    peak_df = imb_df[imb_df["TargetScenario"].str.startswith("PeakDemand")].melt(
        id_vars=["Strategy"],
        value_vars=["Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=peak_df, x="Metric", y="Score", hue="Strategy", palette="viridis", ax=ax)
    ax.set_title("Class Imbalance Handling Comparison (Peak Demand Top-25% Tier)", fontweight="bold")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "imbalance_comparison.png", dpi=150)
    plt.close(fig)

    return imb_df


def train_and_evaluate_classification() -> tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """Train all classification models on Split=='train', evaluate on Split=='test'."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_DATA_PATH)
    train_df = df[df["Split"] == "train"].reset_index(drop=True)
    test_df = df[df["Split"] == "test"].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_CLF].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_CLF].to_numpy()

    models = get_classification_models()
    results = []
    roc_data = {}
    best_auc = -np.inf
    best_pipeline: Pipeline | None = None
    best_name = ""
    best_pred: np.ndarray | None = None

    for name, estimator in models.items():
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        elapsed = time.perf_counter() - t0

        metrics = _evaluate_binary(y_test, y_pred, y_prob)
        results.append({"Model": name, **metrics, "TrainTimeSec": round(elapsed, 2)})

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        # Downsample ROC curve points to ~120 points for lightweight dashboard JSON
        idx = np.linspace(0, len(fpr) - 1, min(120, len(fpr)), dtype=int)
        roc_data[name] = {
            "fpr": np.round(fpr[idx], 4).tolist(),
            "tpr": np.round(tpr[idx], 4).tolist(),
            "auc": metrics["ROC_AUC"],
        }

        if metrics["ROC_AUC"] > best_auc:
            best_auc = metrics["ROC_AUC"]
            best_pipeline = pipe
            best_name = name
            best_pred = y_pred

    results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(MODELS_DIR / "classification_results.csv", index=False)

    assert best_pipeline is not None and best_pred is not None
    joblib.dump(best_pipeline, MODELS_DIR / "best_classifier.joblib")

    cm = confusion_matrix(y_test, best_pred)
    with open(MODELS_DIR / "clf_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "confusion_matrix": cm.tolist(),
                "roc_curves": roc_data,
            },
            f,
            indent=2,
        )

    # Run class imbalance audit & ROS/SMOTE/ADASYN benchmark using fitted preprocessor
    prep_imb = build_preprocessor()
    X_train_t = prep_imb.fit_transform(X_train)
    X_test_t = prep_imb.transform(X_test)
    imb_df = run_imbalance_benchmark(
        X_train_t=X_train_t,
        y_train_median=y_train,
        X_test_t=X_test_t,
        y_test_median=y_test,
        y_train_reg=train_df[TARGET_REG].to_numpy(),
        y_test_reg=test_df[TARGET_REG].to_numpy(),
    )

    # Plot 1: Classification comparison
    sns.set_theme(style="whitegrid")
    melted = results_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("Classification Model Performance Comparison", fontweight="bold")
    ax.set_ylim(0.5, 1.0)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classification_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: ROC Curves & Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, curve in roc_data.items():
        axes[0].plot(curve["fpr"], curve["tpr"], label=f"{name} (AUC={curve['auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6)
    axes[0].set_title("ROC Curves Across Classification Models", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "High (1)"],
        yticklabels=["Normal (0)", "High (1)"],
        ax=axes[1],
    )
    axes[1].set_title(f"{best_name}: Confusion Matrix", fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classification_roc_cm.png", dpi=150)
    plt.close(fig)

    return results_df, imb_df, best_pipeline


if __name__ == "__main__":
    clf_res, imb_res, _ = train_and_evaluate_classification()
    print("=== Classification Results ===")
    print(clf_res.to_string(index=False))
    print("\n=== Imbalance Handling Benchmark ===")
    print(imb_res.to_string(index=False))
