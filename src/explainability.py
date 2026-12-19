"""Explainable AI (XAI) analysis: Feature Importance, SHAP, and LIME."""

from __future__ import annotations

import json

import joblib
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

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


def _clean_feature_names(preprocessor) -> list[str]:
    """Strip ColumnTransformer prefixes for clean display names."""
    raw_names = preprocessor.get_feature_names_out()
    cleaned = []
    for name in raw_names:
        for prefix in ("num__", "cat__", "bin__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        cleaned.append(name)
    return cleaned


def _extract_shap_matrix(shap_values) -> np.ndarray:
    """Normalize SHAP output across versions/models into a 2D (n_samples, n_features) array."""
    if isinstance(shap_values, list):
        # Binary classifier returning [class_0, class_1]
        return np.asarray(shap_values[-1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def _get_tree_importances(model, feature_names: list[str]) -> pd.DataFrame:
    """Extract feature importances from a fitted estimator."""
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        imp = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        imp = np.zeros(len(feature_names), dtype=float)
    total = imp.sum()
    if total > 0:
        imp = imp / total
    return (
        pd.DataFrame({"Feature": feature_names, "Importance": np.round(imp, 5)})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def run_explainability() -> dict:
    """Compute Feature Importance, SHAP global/local explanations, and LIME local explanations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_DATA_PATH)
    train_df = df[df["Split"] == "train"].reset_index(drop=True)
    test_df = df[df["Split"] == "test"].reset_index(drop=True)

    reg_pipe = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf_pipe = joblib.load(MODELS_DIR / "best_classifier.joblib")

    reg_prep = reg_pipe.named_steps["preprocessor"]
    reg_model = reg_pipe.named_steps["model"]
    clf_prep = clf_pipe.named_steps["preprocessor"]
    clf_model = clf_pipe.named_steps["model"]

    reg_names = _clean_feature_names(reg_prep)
    clf_names = _clean_feature_names(clf_prep)

    # 1. Model Feature Importances
    reg_imp_df = _get_tree_importances(reg_model, reg_names)
    clf_imp_df = _get_tree_importances(clf_model, clf_names)

    # 2. SHAP Global Explanations (sample 1,500 test rows for speed & crisp visualization)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(1500, len(test_df))
    sample_idx = rng.choice(len(test_df), size=sample_size, replace=False)
    X_test_sample = test_df.iloc[sample_idx][FEATURE_COLS]

    X_reg_t = reg_prep.transform(X_test_sample)
    X_clf_t = clf_prep.transform(X_test_sample)

    # Regression SHAP
    try:
        reg_explainer = shap.TreeExplainer(reg_model)
        reg_shap_vals = _extract_shap_matrix(reg_explainer.shap_values(X_reg_t))
    except Exception:
        bg_reg = reg_prep.transform(train_df[FEATURE_COLS].sample(100, random_state=RANDOM_STATE))
        reg_explainer = shap.Explainer(reg_model.predict, bg_reg)
        reg_shap_vals = _extract_shap_matrix(reg_explainer(X_reg_t[:300]).values)
        X_reg_t = X_reg_t[:300]

    reg_mean_abs_shap = np.abs(reg_shap_vals).mean(axis=0)
    reg_shap_df = (
        pd.DataFrame({"Feature": reg_names, "MeanAbsSHAP": np.round(reg_mean_abs_shap, 5)})
        .sort_values("MeanAbsSHAP", ascending=False)
        .reset_index(drop=True)
    )

    # Plot SHAP Regression Beeswarm & Bar
    plt.figure(figsize=(10, 6))
    shap.summary_plot(reg_shap_vals, X_reg_t, feature_names=reg_names, max_display=15, show=False)
    plt.title("SHAP Summary (Beeswarm) - Regression Demand Model", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_regression_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(reg_shap_vals, X_reg_t, feature_names=reg_names, plot_type="bar", max_display=15, show=False)
    plt.title("SHAP Mean |Impact| - Regression Demand Model", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_regression_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Classification SHAP
    try:
        clf_explainer = shap.TreeExplainer(clf_model)
        clf_shap_vals = _extract_shap_matrix(clf_explainer.shap_values(X_clf_t))
    except Exception:
        bg_clf = clf_prep.transform(train_df[FEATURE_COLS].sample(100, random_state=RANDOM_STATE))
        clf_explainer = shap.Explainer(lambda x: clf_model.predict_proba(x)[:, 1], bg_clf)
        clf_shap_vals = _extract_shap_matrix(clf_explainer(X_clf_t[:300]).values)
        X_clf_t = X_clf_t[:300]

    clf_mean_abs_shap = np.abs(clf_shap_vals).mean(axis=0)
    clf_shap_df = (
        pd.DataFrame({"Feature": clf_names, "MeanAbsSHAP": np.round(clf_mean_abs_shap, 5)})
        .sort_values("MeanAbsSHAP", ascending=False)
        .reset_index(drop=True)
    )

    plt.figure(figsize=(10, 6))
    shap.summary_plot(clf_shap_vals, X_clf_t, feature_names=clf_names, max_display=15, show=False)
    plt.title("SHAP Summary (Beeswarm) - Classification High-Demand Model", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_classification_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(clf_shap_vals, X_clf_t, feature_names=clf_names, plot_type="bar", max_display=15, show=False)
    plt.title("SHAP Mean |Impact| - Classification High-Demand Model", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_classification_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. LIME Local Explanations on Representative Sessions
    train_sample = train_df[FEATURE_COLS].sample(n=min(8000, len(train_df)), random_state=RANDOM_STATE)
    X_train_reg_t = reg_prep.transform(train_sample)
    X_train_clf_t = clf_prep.transform(train_sample)

    lime_reg_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_reg_t,
        feature_names=reg_names,
        mode="regression",
        random_state=RANDOM_STATE,
    )
    lime_clf_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_clf_t,
        feature_names=clf_names,
        class_names=["Normal Demand", "High Demand"],
        mode="classification",
        random_state=RANDOM_STATE,
    )

    # Pick a high-demand fast-charger session and a normal-demand slow session from test
    high_fast = test_df[(test_df["ChargerType"] == 1) & (test_df[TARGET_CLF] == 1)].iloc[0]
    norm_slow = test_df[(test_df["ChargerType"] == 0) & (test_df[TARGET_CLF] == 0)].iloc[0]
    cases = [("High-Demand Fast Charger", high_fast), ("Normal-Demand Slow Charger", norm_slow)]

    lime_examples = []
    for idx_case, (label, row) in enumerate(cases):
        row_df = pd.DataFrame([row[FEATURE_COLS]])
        row_reg_t = reg_prep.transform(row_df)[0]
        row_clf_t = clf_prep.transform(row_df)[0]

        exp_reg = lime_reg_explainer.explain_instance(
            row_reg_t, reg_model.predict, num_features=10
        )
        exp_clf = lime_clf_explainer.explain_instance(
            row_clf_t, clf_model.predict_proba, num_features=10
        )

        pred_demand = float(reg_pipe.predict(row_df)[0])
        pred_prob = float(clf_pipe.predict_proba(row_df)[0, 1])

        lime_examples.append(
            {
                "case_label": label,
                "actual_demand": float(row[TARGET_REG]),
                "predicted_demand": round(pred_demand, 2),
                "actual_class": int(row[TARGET_CLF]),
                "predicted_high_prob": round(pred_prob, 4),
                "location": str(row["Location"]),
                "charger_type": int(row["ChargerType"]),
                "duration_min": int(row["Duration"]),
                "regression_contributions": [
                    {"rule": r, "weight": round(float(w), 4)} for r, w in exp_reg.as_list()
                ],
                "classification_contributions": [
                    {"rule": r, "weight": round(float(w), 4)} for r, w in exp_clf.as_list()
                ],
            }
        )

        if idx_case == 0:
            # Save crisp horizontal bar charts for the first representative example
            fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
            reg_items = exp_reg.as_list()[::-1]
            reg_labels = [x[0] for x in reg_items]
            reg_weights = [x[1] for x in reg_items]
            colors_r = ["#10b981" if w > 0 else "#ef4444" for w in reg_weights]
            axes[0].barh(reg_labels, reg_weights, color=colors_r)
            axes[0].axvline(0, color="black", linewidth=0.8)
            axes[0].set_title(
                f"LIME Regression ({label})\nActual: {row[TARGET_REG]:.2f} kWh | Pred: {pred_demand:.2f} kWh",
                fontweight="bold",
            )
            axes[0].set_xlabel("Contribution to Predicted Demand (kWh)")

            clf_items = exp_clf.as_list()[::-1]
            clf_labels = [x[0] for x in clf_items]
            clf_weights = [x[1] for x in clf_items]
            colors_c = ["#0284c7" if w > 0 else "#f97316" for w in clf_weights]
            axes[1].barh(clf_labels, clf_weights, color=colors_c)
            axes[1].axvline(0, color="black", linewidth=0.8)
            axes[1].set_title(
                f"LIME Classification ({label})\nP(High Demand) = {pred_prob:.2%}",
                fontweight="bold",
            )
            axes[1].set_xlabel("Contribution to High-Demand Log-Odds/Prob")

            plt.tight_layout()
            fig.savefig(FIGURES_DIR / "lime_local_explanation.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    summary = {
        "regression_feature_importance": reg_imp_df.head(15).to_dict(orient="records"),
        "classification_feature_importance": clf_imp_df.head(15).to_dict(orient="records"),
        "regression_shap_importance": reg_shap_df.head(15).to_dict(orient="records"),
        "classification_shap_importance": clf_shap_df.head(15).to_dict(orient="records"),
        "lime_examples": lime_examples,
    }

    with open(MODELS_DIR / "explainability_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_explainability()
    print("Top 5 Regression SHAP features:")
    for item in out["regression_shap_importance"][:5]:
        print(" ", item)
    print("Top 5 Classification SHAP features:")
    for item in out["classification_shap_importance"][:5]:
        print(" ", item)
