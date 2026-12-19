"""Interactive Streamlit Dashboard for EV Charging Demand Prediction & Pattern Analysis."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import joblib
import lime.lime_tabular
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLEANING_REPORT_PATH,
    EDA_SUMMARY_PATH,
    FEATURE_LOOKUP_PATH,
    FEATURES_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)

FEATURE_COLS = CATEGORICAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES

st.set_page_config(
    page_title="EV Charging Demand Analytics & ML Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(14,165,233,0.08), rgba(16,185,129,0.06));
        border: 1px solid rgba(148,163,184,0.25);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load engineered EV charging sessions dataset."""
    df = pd.read_csv(FEATURES_DATA_PATH)
    df["StartDT"] = pd.to_datetime(df["StartDatetime"])
    df["Date"] = df["StartDT"].dt.date
    df["ChargerTypeLabel"] = df["ChargerType"].map({0: "Slow / AC (0)", 1: "Fast / DC (1)"})
    df["CompanyLabel"] = df["ChargerCompany"].map({0: "Company 0", 1: "Company 1"})
    df["DemandTier"] = df["HighDemand"].map({0: "Normal Demand", 1: "High Demand"})
    return df


@st.cache_data
def load_artifacts() -> dict:
    """Load evaluation tables, lookup tables, diagnostics, and forecast outputs."""
    with open(FEATURE_LOOKUP_PATH, "r", encoding="utf-8") as f:
        lookup = json.load(f)
    with open(CLEANING_REPORT_PATH, "r", encoding="utf-8") as f:
        cleaning_report = json.load(f)
    with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        eda_summary = json.load(f)
    with open(MODELS_DIR / "clf_diagnostics.json", "r", encoding="utf-8") as f:
        clf_diag = json.load(f)
    with open(MODELS_DIR / "explainability_summary.json", "r", encoding="utf-8") as f:
        xai_summary = json.load(f)
    with open(MODELS_DIR / "timeseries_metrics.json", "r", encoding="utf-8") as f:
        ts_metrics = json.load(f)

    return {
        "lookup": lookup,
        "cleaning": cleaning_report,
        "eda": eda_summary,
        "clf_diag": clf_diag,
        "xai": xai_summary,
        "ts_metrics": ts_metrics,
        "reg_results": pd.read_csv(MODELS_DIR / "regression_results.csv"),
        "clf_results": pd.read_csv(MODELS_DIR / "classification_results.csv"),
        "imb_results": pd.read_csv(MODELS_DIR / "imbalance_results.csv"),
        "reg_preds": pd.read_csv(MODELS_DIR / "reg_test_predictions.csv"),
        "ts_forecast": pd.read_csv(MODELS_DIR / "timeseries_forecast.csv"),
    }


@st.cache_resource
def load_models_and_explainers():
    """Load serialized best regression/classification pipelines and live XAI explainers."""
    reg_pipe = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf_pipe = joblib.load(MODELS_DIR / "best_classifier.joblib")

    df = pd.read_csv(FEATURES_DATA_PATH)
    train_sample = df[df["Split"] == "train"][FEATURE_COLS].sample(
        n=min(5000, len(df)), random_state=RANDOM_STATE
    )

    reg_prep = reg_pipe.named_steps["preprocessor"]
    reg_model = reg_pipe.named_steps["model"]
    clf_prep = clf_pipe.named_steps["preprocessor"]
    clf_model = clf_pipe.named_steps["model"]

    def clean_names(prep):
        names = []
        for n in prep.get_feature_names_out():
            for p in ("num__", "cat__", "bin__"):
                if n.startswith(p):
                    n = n[len(p):]
                    break
            names.append(n)
        return names

    reg_names = clean_names(reg_prep)
    clf_names = clean_names(clf_prep)

    reg_shap_exp = shap.TreeExplainer(reg_model)
    clf_shap_exp = shap.TreeExplainer(clf_model)

    lime_reg = lime.lime_tabular.LimeTabularExplainer(
        training_data=reg_prep.transform(train_sample),
        feature_names=reg_names,
        mode="regression",
        random_state=RANDOM_STATE,
    )
    lime_clf = lime.lime_tabular.LimeTabularExplainer(
        training_data=clf_prep.transform(train_sample),
        feature_names=clf_names,
        class_names=["Normal Demand", "High Demand"],
        mode="classification",
        random_state=RANDOM_STATE,
    )

    return {
        "reg_pipe": reg_pipe,
        "clf_pipe": clf_pipe,
        "reg_names": reg_names,
        "clf_names": clf_names,
        "reg_shap_exp": reg_shap_exp,
        "clf_shap_exp": clf_shap_exp,
        "lime_reg": lime_reg,
        "lime_clf": lime_clf,
    }


def _extract_single_shap(shap_vals) -> np.ndarray:
    """Extract 1D SHAP contribution vector for a single sample."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[-1])[0]
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[0, :, -1]
    if arr.ndim == 2:
        return arr[0]
    return arr


def build_feature_row(
    location: str,
    charger_type: int,
    charger_company: int,
    is_registered: int,
    duration_min: int,
    start_date: dt.date,
    start_hour: int,
    lookup: dict,
    charger_hist_avg: float,
    charger_hist_sessions: int,
    user_hist_avg: float,
    user_hist_sessions: int,
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame matching the training schema."""
    dow = start_date.weekday()
    month = start_date.month
    day_of_month = start_date.day
    is_weekend = int(dow >= 5)

    if 6 <= start_hour < 12:
        tod = "Morning"
    elif 12 <= start_hour < 18:
        tod = "Afternoon"
    elif 18 <= start_hour < 24:
        tod = "Evening"
    else:
        tod = "Night"

    loc_avg = float(lookup["location_stats"][location]["avg_demand"])

    row = {
        "Location": location,
        "TimeOfDay": tod,
        "ChargerCompany": int(charger_company),
        "ChargerType": int(charger_type),
        "IsWeekend": is_weekend,
        "IsRegisteredUser": int(is_registered),
        "Duration": int(duration_min),
        "StartHour": int(start_hour),
        "StartDayOfWeek": int(dow),
        "StartMonth": int(month),
        "StartDayOfMonth": int(day_of_month),
        "HourSin": float(np.sin(2.0 * np.pi * start_hour / 24.0)),
        "HourCos": float(np.cos(2.0 * np.pi * start_hour / 24.0)),
        "DowSin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "DowCos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "ChargerHistAvgDemand": float(charger_hist_avg),
        "ChargerHistSessions": int(charger_hist_sessions),
        "LocationHistAvgDemand": loc_avg,
        "UserHistAvgDemand": float(user_hist_avg),
        "UserHistSessions": int(user_hist_sessions),
    }
    return pd.DataFrame([row])[FEATURE_COLS]


def main() -> None:
    df = load_dataset()
    artifacts = load_artifacts()
    models_bundle = load_models_and_explainers()
    lookup = artifacts["lookup"]

    # Sidebar Global Filters
    st.sidebar.title("⚡ EV Charging Analytics")
    st.sidebar.caption("Filter historical sessions across KPIs and EDA charts")

    min_date, max_date = df["Date"].min(), df["Date"].max()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    all_locations = sorted(df["Location"].unique().tolist())
    selected_locations = st.sidebar.multiselect(
        "Location",
        options=all_locations,
        default=all_locations,
    )

    charger_type_choice = st.sidebar.multiselect(
        "Charger Type",
        options=["Slow / AC (0)", "Fast / DC (1)"],
        default=["Slow / AC (0)", "Fast / DC (1)"],
    )

    company_choice = st.sidebar.multiselect(
        "Charger Company",
        options=["Company 0", "Company 1"],
        default=["Company 0", "Company 1"],
    )

    user_filter = st.sidebar.radio(
        "User Type",
        options=["All Users", "Registered Only", "Anonymous Only"],
        index=0,
    )

    # Apply sidebar filters
    mask = (
        (df["Date"] >= start_d)
        & (df["Date"] <= end_d)
        & (df["Location"].isin(selected_locations))
        & (df["ChargerTypeLabel"].isin(charger_type_choice))
        & (df["CompanyLabel"].isin(company_choice))
    )
    if user_filter == "Registered Only":
        mask &= df["IsRegisteredUser"] == 1
    elif user_filter == "Anonymous Only":
        mask &= df["IsRegisteredUser"] == 0

    filtered = df.loc[mask].copy()

    st.sidebar.markdown("---")
    st.sidebar.metric("Filtered Sessions", f"{len(filtered):,}")
    st.sidebar.caption(
        f"High-Demand Threshold (Train Median): **{lookup['median_demand_threshold']:.2f} kWh**"
    )

    # Header
    st.title("EV Charging Demand Prediction & Usage Pattern Analysis")
    st.caption(
        "End-to-End Machine Learning System: Data Cleaning → EDA → Regression & Classification → "
        "Class Imbalance Audit → Explainable AI (SHAP & LIME) → Time-Series Forecasting"
    )

    # Main Tabs
    tab_overview, tab_predict, tab_models, tab_xai, tab_ts = st.tabs(
        [
            "📊 Overview & EDA",
            "🔮 Demand & Risk Predictor",
            "🏆 Model Benchmarks",
            "🧠 Explainable AI (SHAP & LIME)",
            "📈 Time-Series Forecast & Insights",
        ]
    )

    # =========================================================================
    # TAB 1: OVERVIEW & EDA
    # =========================================================================
    with tab_overview:
        if filtered.empty:
            st.warning("No sessions match your current sidebar filters. Please widen your selection.")
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Sessions", f"{len(filtered):,}")
            k2.metric("Total Energy Delivered", f"{filtered['Demand'].sum():,.0f} kWh")
            k3.metric("Mean Demand", f"{filtered['Demand'].mean():.2f} kWh")
            k4.metric("Avg Duration", f"{filtered['Duration'].mean():.1f} min")
            k5.metric("High-Demand Share", f"{filtered['HighDemand'].mean()*100:.1f}%")

            st.markdown("### Charging Demand by Location & Charger Type")
            c1, c2 = st.columns(2)
            with c1:
                loc_agg = (
                    filtered.groupby(["Location", "ChargerTypeLabel"], as_index=False)
                    .agg(TotalDemand=("Demand", "sum"), Sessions=("Demand", "count"), MeanDemand=("Demand", "mean"))
                    .sort_values("TotalDemand", ascending=True)
                )
                fig_loc = px.bar(
                    loc_agg,
                    x="TotalDemand",
                    y="Location",
                    color="ChargerTypeLabel",
                    orientation="h",
                    title="Total Energy Demand (kWh) by Location & Charger Type",
                    labels={"TotalDemand": "Total Demand (kWh)", "ChargerTypeLabel": "Charger Type"},
                    color_discrete_map={"Slow / AC (0)": "#0ea5e9", "Fast / DC (1)": "#10b981"},
                )
                fig_loc.update_layout(height=440, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_loc, width="stretch")

            with c2:
                loc_mean = (
                    filtered.groupby("Location", as_index=False)
                    .agg(MeanDemand=("Demand", "mean"), MeanDuration=("Duration", "mean"), Sessions=("Demand", "count"))
                    .sort_values("MeanDemand", ascending=False)
                )
                fig_scatter = px.scatter(
                    loc_mean,
                    x="MeanDuration",
                    y="MeanDemand",
                    size="Sessions",
                    color="Location",
                    hover_name="Location",
                    title="Location Profile: Mean Duration vs Mean Demand (Size = Sessions)",
                    labels={"MeanDuration": "Mean Duration (min)", "MeanDemand": "Mean Demand (kWh)"},
                )
                fig_scatter.update_layout(height=440, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_scatter, width="stretch")

            st.markdown("### Temporal Usage Patterns")
            t1, t2 = st.columns(2)
            with t1:
                hourly = (
                    filtered.groupby(["StartHour", "ChargerTypeLabel"], as_index=False)
                    .agg(Sessions=("Demand", "count"), MeanDemand=("Demand", "mean"))
                )
                fig_hr = px.line(
                    hourly,
                    x="StartHour",
                    y="Sessions",
                    color="ChargerTypeLabel",
                    markers=True,
                    title="Hourly Session Volume by Charger Type",
                    labels={"StartHour": "Hour of Day (0-23)", "Sessions": "Session Count"},
                    color_discrete_map={"Slow / AC (0)": "#0284c7", "Fast / DC (1)": "#f59e0b"},
                )
                fig_hr.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_hr, width="stretch")

            with t2:
                dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                dow_agg = (
                    filtered.groupby("StartDayOfWeek", as_index=False)
                    .agg(Sessions=("Demand", "count"), MeanDemand=("Demand", "mean"))
                )
                dow_agg["Day"] = dow_agg["StartDayOfWeek"].map(lambda x: dow_names[int(x)])
                fig_dow = px.bar(
                    dow_agg,
                    x="Day",
                    y="MeanDemand",
                    color="Sessions",
                    color_continuous_scale="Teal",
                    title="Day-of-Week Mean Demand & Session Volume",
                    labels={"MeanDemand": "Mean Demand (kWh)", "Day": "Day of Week"},
                )
                fig_dow.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_dow, width="stretch")

            with st.expander("Data Cleaning & Quality Audit Summary"):
                clean = artifacts["cleaning"]
                ca, cb, cc, cd = st.columns(4)
                ca.metric("Raw Records", f"{clean['raw_rows']:,}")
                cb.metric("Duplicates Removed", f"{clean['exact_duplicates_removed']:,}")
                cc.metric("Durations Repaired", f"{clean['repaired_duration_count']:,}")
                cd.metric("Final Clean Records", f"{clean['cleaned_rows']:,}")

    # =========================================================================
    # TAB 2: DEMAND & HIGH-DEMAND PREDICTOR (LIVE + LIVE SHAP/LIME)
    # =========================================================================
    with tab_predict:
        st.subheader("Live Charging Session Predictor (Regression + Classification + XAI)")
        st.write(
            "Configure a charging session below to predict **Expected Energy Demand (kWh)**, "
            "classify whether it is a **High-Demand Session**, and inspect live **SHAP & LIME** explanations."
        )

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            in_location = st.selectbox("Station Location", options=lookup["locations"], index=lookup["locations"].index("hotel") if "hotel" in lookup["locations"] else 0)
            in_ctype_label = st.radio("Charger Type", options=["Slow / AC (0)", "Fast / DC (1)"], horizontal=True)
            in_ctype = 1 if "1" in in_ctype_label else 0
            in_company_label = st.radio("Charger Company", options=["Company 0", "Company 1"], horizontal=True, index=1)
            in_company = 1 if "1" in in_company_label else 0

        with col_in2:
            # Suggest sensible default duration for selected location + charger type
            loc_key = f"{in_location}|{in_ctype}"
            default_dur = int(round(lookup["location_chargertype_stats"].get(loc_key, {}).get("avg_duration", 120)))
            default_dur = max(5, min(720, default_dur))
            in_duration = st.slider("Planned Charging Duration (minutes)", min_value=5, max_value=720, value=default_dur, step=5)
            in_date = st.date_input("Session Date", value=dt.date(2022, 9, 15))
            in_hour = st.slider("Start Hour (0 - 23)", min_value=0, max_value=23, value=19)

        with col_in3:
            in_reg_user = st.checkbox("Registered User Account (UserID > 0)", value=True)
            in_reg_int = int(in_reg_user)
            default_chg_avg = float(
                lookup["location_chargertype_stats"].get(loc_key, {}).get(
                    "avg_demand", lookup["location_stats"][in_location]["avg_demand"]
                )
            )
            default_chg_sess = int(round(lookup["location_stats"][in_location]["avg_charger_sessions"]))
            default_usr_avg = float(lookup["registered_user_defaults"]["avg_demand"]) if in_reg_user else float(lookup["global_mean_demand"])
            default_usr_sess = int(round(lookup["registered_user_defaults"]["avg_sessions"])) if in_reg_user else 0

            with st.expander("Historical Baseline Priors (Auto-populated)", expanded=False):
                chg_hist_avg = st.number_input("Charger Historical Avg Demand (kWh)", min_value=1.0, max_value=100.0, value=round(default_chg_avg, 2))
                chg_hist_sess = st.number_input("Charger Historical Sessions", min_value=0, max_value=5000, value=default_chg_sess)
                usr_hist_avg = st.number_input("User Historical Avg Demand (kWh)", min_value=1.0, max_value=100.0, value=round(default_usr_avg, 2))
                usr_hist_sess = st.number_input("User Historical Sessions", min_value=0, max_value=5000, value=default_usr_sess)

        input_df = build_feature_row(
            location=in_location,
            charger_type=in_ctype,
            charger_company=in_company,
            is_registered=in_reg_int,
            duration_min=in_duration,
            start_date=in_date,
            start_hour=in_hour,
            lookup=lookup,
            charger_hist_avg=chg_hist_avg,
            charger_hist_sessions=chg_hist_sess,
            user_hist_avg=usr_hist_avg,
            user_hist_sessions=usr_hist_sess,
        )

        reg_pipe = models_bundle["reg_pipe"]
        clf_pipe = models_bundle["clf_pipe"]
        pred_kwh = float(max(0.0, reg_pipe.predict(input_df)[0]))
        prob_high = float(clf_pipe.predict_proba(input_df)[0, 1])
        pred_class = "High Demand" if prob_high >= 0.5 else "Normal Demand"
        implied_power = pred_kwh / (in_duration / 60.0)

        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Charging Demand", f"{pred_kwh:.2f} kWh")
        r2.metric("Session Category", pred_class, delta=f"Threshold: ≥ {lookup['median_demand_threshold']:.2f} kWh", delta_color="off")
        r3.metric("P(High Demand)", f"{prob_high*100:.1f}%")
        r4.metric("Implied Charging Power", f"{implied_power:.1f} kW")

        # Live Local Explainability (SHAP + LIME) for this prediction
        st.markdown("#### Why Did the Models Make This Prediction? (Live Local XAI)")
        x_col1, x_col2 = st.columns(2)

        with x_col1:
            x_reg_t = reg_pipe.named_steps["preprocessor"].transform(input_df)
            shap_vec = _extract_single_shap(models_bundle["reg_shap_exp"].shap_values(x_reg_t))
            shap_local_df = (
                pd.DataFrame({"Feature": models_bundle["reg_names"], "SHAP": shap_vec})
                .assign(AbsSHAP=lambda d: d["SHAP"].abs())
                .sort_values("AbsSHAP", ascending=False)
                .head(10)
                .sort_values("SHAP")
            )
            fig_shap_loc = px.bar(
                shap_local_df,
                x="SHAP",
                y="Feature",
                orientation="h",
                color=shap_local_df["SHAP"] > 0,
                color_discrete_map={True: "#10b981", False: "#ef4444"},
                title="Live SHAP Contributions (Regression: kWh vs Baseline)",
                labels={"SHAP": "SHAP Impact (kWh)", "color": "Increases Demand"},
            )
            fig_shap_loc.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_shap_loc, width="stretch")

        with x_col2:
            x_clf_t = clf_pipe.named_steps["preprocessor"].transform(input_df)[0]
            lime_exp = models_bundle["lime_clf"].explain_instance(
                x_clf_t, clf_pipe.named_steps["model"].predict_proba, num_features=10
            )
            lime_items = lime_exp.as_list()[::-1]
            lime_df = pd.DataFrame(lime_items, columns=["Rule", "Weight"])
            fig_lime_loc = px.bar(
                lime_df,
                x="Weight",
                y="Rule",
                orientation="h",
                color=lime_df["Weight"] > 0,
                color_discrete_map={True: "#0284c7", False: "#f97316"},
                title="Live LIME Local Rules (Classification: High Demand)",
                labels={"Weight": "LIME Weight"},
            )
            fig_lime_loc.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_lime_loc, width="stretch")

    # =========================================================================
    # TAB 3: MODEL BENCHMARKS (REGRESSION, CLASSIFICATION, IMBALANCE)
    # =========================================================================
    with tab_models:
        st.subheader("Regression Models — Charging Demand Prediction (kWh)")
        reg_res = artifacts["reg_results"]
        m1, m2 = st.columns([1.15, 1])
        with m1:
            st.dataframe(reg_res, width="stretch", hide_index=True)
            best_reg_row = reg_res.iloc[0]
            st.success(
                f"Best Regressor: **{best_reg_row['Model']}** — R² = **{best_reg_row['R2']:.4f}**, "
                f"RMSE = **{best_reg_row['RMSE']:.4f} kWh**, MAE = **{best_reg_row['MAE']:.4f} kWh**"
            )
        with m2:
            fig_reg_cmp = px.bar(
                reg_res.sort_values("R2"),
                x="R2",
                y="Model",
                orientation="h",
                color="RMSE",
                color_continuous_scale="Teal_r",
                title="Regression R² Score & RMSE Comparison",
            )
            fig_reg_cmp.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_reg_cmp, width="stretch")

        # Actual vs Predicted scatter
        reg_preds = artifacts["reg_preds"].sample(n=min(3000, len(artifacts["reg_preds"])), random_state=RANDOM_STATE)
        reg_preds["ChargerTypeLabel"] = reg_preds["ChargerType"].map({0: "Slow / AC", 1: "Fast / DC"})
        fig_avp = px.scatter(
            reg_preds,
            x="ActualDemand",
            y="PredictedDemand",
            color="ChargerTypeLabel",
            opacity=0.4,
            title="Held-Out Test Set: Actual vs Predicted Demand (Best Regressor)",
            labels={"ActualDemand": "Actual Demand (kWh)", "PredictedDemand": "Predicted Demand (kWh)"},
        )
        max_v = float(max(reg_preds["ActualDemand"].max(), reg_preds["PredictedDemand"].max()))
        fig_avp.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line=dict(color="red", dash="dash"))
        fig_avp.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_avp, width="stretch")

        st.markdown("---")
        st.subheader("Classification Models — High-Demand Session Prediction")
        clf_res = artifacts["clf_results"]
        c_col1, c_col2 = st.columns([1.15, 1])
        with c_col1:
            st.dataframe(clf_res, width="stretch", hide_index=True)
            best_clf_row = clf_res.iloc[0]
            st.success(
                f"Best Classifier: **{best_clf_row['Model']}** — ROC-AUC = **{best_clf_row['ROC_AUC']:.4f}**, "
                f"Accuracy = **{best_clf_row['Accuracy']:.4f}**, F1 = **{best_clf_row['F1_Score']:.4f}**"
            )
        with c_col2:
            fig_roc = go.Figure()
            for model_name, curve in artifacts["clf_diag"]["roc_curves"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=curve["fpr"],
                        y=curve["tpr"],
                        mode="lines",
                        name=f"{model_name} (AUC={curve['auc']:.4f})",
                    )
                )
            fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="gray", dash="dash"))
            fig_roc.update_layout(
                title="ROC Curves Across All 7 Classifiers",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=380,
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_roc, width="stretch")

        st.markdown("#### Class Imbalance Audit & Resampling Benchmark (ROS, SMOTE, ADASYN)")
        st.info(
            f"Primary median-split target (`HighDemand >= {lookup['median_demand_threshold']:.2f} kWh`) is naturally balanced "
            f"({lookup['train_high_demand_rate']*100:.1f}% positive in train). To rigorously evaluate **Random Oversampling, SMOTE, and ADASYN**, "
            "we also benchmarked an imbalanced **Peak-Demand (Top 25%)** tier below."
        )
        st.dataframe(artifacts["imb_results"], width="stretch", hide_index=True)

    # =========================================================================
    # TAB 4: EXPLAINABLE AI (GLOBAL FEATURE IMPORTANCE, SHAP & LIME)
    # =========================================================================
    with tab_xai:
        st.subheader("Global Feature Importance & SHAP Explanations")
        xai = artifacts["xai"]

        x1, x2 = st.columns(2)
        with x1:
            reg_shap_df = pd.DataFrame(xai["regression_shap_importance"]).sort_values("MeanAbsSHAP")
            fig_rs = px.bar(
                reg_shap_df,
                x="MeanAbsSHAP",
                y="Feature",
                orientation="h",
                color="MeanAbsSHAP",
                color_continuous_scale="Blues",
                title="Regression Global SHAP Importance (Mean |SHAP| in kWh)",
            )
            fig_rs.update_layout(height=440, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_rs, width="stretch")

        with x2:
            clf_shap_df = pd.DataFrame(xai["classification_shap_importance"]).sort_values("MeanAbsSHAP")
            fig_cs = px.bar(
                clf_shap_df,
                x="MeanAbsSHAP",
                y="Feature",
                orientation="h",
                color="MeanAbsSHAP",
                color_continuous_scale="Greens",
                title="Classification Global SHAP Importance (Mean |SHAP|)",
            )
            fig_cs.update_layout(height=440, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_cs, width="stretch")

        st.markdown("### SHAP Beeswarm Summary Plots")
        s1, s2 = st.columns(2)
        with s1:
            reg_bee_path = FIGURES_DIR / "shap_regression_summary.png"
            if reg_bee_path.exists():
                st.image(str(reg_bee_path), caption="SHAP Beeswarm — Regression Demand Model", width="stretch")
        with s2:
            clf_bee_path = FIGURES_DIR / "shap_classification_summary.png"
            if clf_bee_path.exists():
                st.image(str(clf_bee_path), caption="SHAP Beeswarm — Classification High-Demand Model", width="stretch")

        st.markdown("### Representative LIME Local Explanations")
        lime_path = FIGURES_DIR / "lime_local_explanation.png"
        if lime_path.exists():
            st.image(str(lime_path), caption="LIME Local Explanation for a Representative High-Demand Fast-Charger Session", width="stretch")

    # =========================================================================
    # TAB 5: TIME-SERIES FORECAST & BUSINESS INSIGHTS
    # =========================================================================
    with tab_ts:
        st.subheader("Daily Network Demand Time-Series & 30-Day Forecast")
        ts_metrics = artifacts["ts_metrics"]
        ts_df = artifacts["ts_forecast"]

        tm1, tm2, tm3, tm4 = st.columns(4)
        tm1.metric("Best TS Model", ts_metrics["best_model"])
        tm2.metric("30-Day Holdout RMSE", f"{ts_metrics['model_comparison'][0]['RMSE']:,.1f} kWh")
        tm3.metric("30-Day Projected Total", f"{ts_metrics['projected_30d_total_kwh']:,.0f} kWh")
        tm4.metric("Projected Daily Avg", f"{ts_metrics['projected_30d_daily_avg_kwh']:,.0f} kWh")

        hist_df = ts_df[ts_df["Type"] == "Historical"].copy()
        fut_df = ts_df[ts_df["Type"] == "Forecast"].copy()

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=hist_df["Date"],
                y=hist_df["TotalDemand"],
                mode="lines",
                name="Historical Daily Demand (kWh)",
                line=dict(color="#0ea5e9", width=1.6),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=hist_df["Date"],
                y=hist_df["TotalDemand"].rolling(7).mean(),
                mode="lines",
                name="7-Day Rolling Mean",
                line=dict(color="#1e3a8a", width=2.4),
            )
        )
        backtest_df = hist_df.dropna(subset=["PredictedTotalDemand"])
        fig_ts.add_trace(
            go.Scatter(
                x=backtest_df["Date"],
                y=backtest_df["PredictedTotalDemand"],
                mode="lines",
                name="30-Day Holdout Backtest",
                line=dict(color="#f59e0b", width=2.2, dash="dash"),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=fut_df["Date"],
                y=fut_df["Upper90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=fut_df["Date"],
                y=fut_df["Lower90"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.2)",
                name="90% Forecast Interval",
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=fut_df["Date"],
                y=fut_df["PredictedTotalDemand"],
                mode="lines+markers",
                name="30-Day Future Forecast",
                line=dict(color="#10b981", width=2.6),
            )
        )
        fig_ts.update_layout(
            title=f"Daily EV Charging Demand & 30-Day Recursive Forecast ({ts_metrics['best_model']})",
            xaxis_title="Date",
            yaxis_title="Total Daily Energy Demand (kWh)",
            height=450,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_ts, width="stretch")

        st.markdown("#### Time-Series Model Comparison (30-Day Chronological Holdout)")
        st.dataframe(pd.DataFrame(ts_metrics["model_comparison"]), width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("Actionable Business Recommendations")
        b1, b2 = st.columns(2)
        with b1:
            st.markdown(
                """
                - **Peak Demand Management**: Session volume peaks in the **evening (17:00–20:00)** while mean kWh per session peaks late at night (**23:00** due to long overnight slow-charging stays). Dynamic time-of-use tariffs can shift discretionary slow loads off peak grid hours.
                - **Infrastructure Expansion**: **Public areas** and **apartments** generate the highest session volume and cumulative energy demand, whereas **fast DC chargers (`ChargerType=1`)** deliver higher average energy (`18.95 kWh`) in just **~36 minutes** compared to **~181 minutes** for slow AC chargers.
                """
            )
        with b2:
            st.markdown(
                """
                - **Charger Utilization & Company Benchmarking**: Company 1 handles ~62.8% of total sessions with significantly longer average dwell times (`179.6 min` vs `104.4 min` for Company 0), highlighting opportunities for idle-fee policies at high-turnover public hubs.
                - **Capacity & Grid Planning**: The 30-day forecast provides daily load visibility (`90%` prediction bands) so operators can schedule preventative charger maintenance on lower-volume weekdays and pre-allocate grid capacity ahead of high-demand cycles.
                """
            )


if __name__ == "__main__":
    main()
