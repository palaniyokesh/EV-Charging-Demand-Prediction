"""Exploratory Data Analysis (EDA) summaries and publication-quality figures."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    EDA_SUMMARY_PATH,
    FEATURES_DATA_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
)

sns.set_theme(style="whitegrid", palette="viridis")


def generate_eda_artifacts(df: pd.DataFrame) -> dict:
    """Compute EDA statistics and save analytical plots to reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Demand & Duration distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["Demand"], bins=50, kde=True, color="#0ea5e9", ax=axes[0])
    axes[0].axvline(df["Demand"].median(), color="#ef4444", linestyle="--", label=f"Median: {df['Demand'].median():.2f} kWh")
    axes[0].set_title("Distribution of Charging Demand (kWh)", fontweight="bold")
    axes[0].set_xlabel("Demand (kWh)")
    axes[0].legend()

    dur_capped = df["Duration"].clip(upper=df["Duration"].quantile(0.99))
    sns.histplot(dur_capped, bins=50, kde=True, color="#10b981", ax=axes[1])
    axes[1].axvline(df["Duration"].median(), color="#ef4444", linestyle="--", label=f"Median: {df['Duration'].median():.0f} min")
    axes[1].set_title("Distribution of Session Duration (Capped at 99th pct)", fontweight="bold")
    axes[1].set_xlabel("Duration (minutes)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_demand_duration_dist.png", dpi=150)
    plt.close(fig)

    # 2. Demand & Volume by Location
    loc_stats = (
        df.groupby("Location", as_index=False)
        .agg(
            Sessions=("Demand", "count"),
            TotalDemand=("Demand", "sum"),
            MeanDemand=("Demand", "mean"),
            MedianDemand=("Demand", "median"),
        )
        .sort_values("TotalDemand", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(data=loc_stats, y="Location", x="Sessions", palette="crest", hue="Location", legend=False, ax=axes[0])
    axes[0].set_title("Charging Sessions by Location", fontweight="bold")
    axes[0].set_xlabel("Number of Sessions")

    sns.barplot(data=loc_stats.sort_values("MeanDemand", ascending=False), y="Location", x="MeanDemand", palette="magma", hue="Location", legend=False, ax=axes[1])
    axes[1].set_title("Mean Demand (kWh) by Location", fontweight="bold")
    axes[1].set_xlabel("Mean Demand (kWh)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_location_patterns.png", dpi=150)
    plt.close(fig)

    # 3. Charger Type & Charger Company Comparison
    plot_df = df.copy()
    plot_df["ChargerTypeLabel"] = plot_df["ChargerType"].map({0: "Slow / AC (0)", 1: "Fast / DC (1)"})
    plot_df["CompanyLabel"] = plot_df["ChargerCompany"].map({0: "Company 0", 1: "Company 1"})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=plot_df, x="ChargerTypeLabel", y="Demand", hue="ChargerTypeLabel", legend=False, palette="Set2", ax=axes[0])
    axes[0].set_title("Demand Distribution by Charger Type", fontweight="bold")
    axes[0].set_xlabel("Charger Type")
    axes[0].set_ylabel("Demand (kWh)")

    sns.boxplot(data=plot_df, x="CompanyLabel", y="Demand", hue="CompanyLabel", legend=False, palette="Set1", ax=axes[1])
    axes[1].set_title("Demand Distribution by Charger Company", fontweight="bold")
    axes[1].set_xlabel("Charger Company")
    axes[1].set_ylabel("Demand (kWh)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_charger_type_company.png", dpi=150)
    plt.close(fig)

    # 4. Temporal Trends (Hourly & Day-of-Week)
    hourly = df.groupby("StartHour", as_index=False).agg(Sessions=("Demand", "count"), MeanDemand=("Demand", "mean"))
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow = df.groupby("StartDayOfWeek", as_index=False).agg(Sessions=("Demand", "count"), MeanDemand=("Demand", "mean"))
    dow["DayName"] = dow["StartDayOfWeek"].map(lambda x: dow_names[int(x)])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_h2 = axes[0].twinx()
    sns.barplot(data=hourly, x="StartHour", y="Sessions", color="#93c5fd", alpha=0.8, ax=axes[0])
    sns.lineplot(data=hourly, x="StartHour", y="MeanDemand", color="#1d4ed8", marker="o", linewidth=2.2, ax=ax_h2)
    axes[0].set_title("Hourly Sessions & Mean Demand", fontweight="bold")
    axes[0].set_xlabel("Start Hour (0-23)")
    axes[0].set_ylabel("Session Count")
    ax_h2.set_ylabel("Mean Demand (kWh)")

    ax_d2 = axes[1].twinx()
    sns.barplot(data=dow, x="DayName", y="Sessions", color="#a7f3d0", alpha=0.85, ax=axes[1])
    sns.lineplot(data=dow, x=range(len(dow)), y="MeanDemand", color="#047857", marker="o", linewidth=2.2, ax=ax_d2)
    axes[1].set_title("Day-of-Week Sessions & Mean Demand", fontweight="bold")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Session Count")
    ax_d2.set_ylabel("Mean Demand (kWh)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_temporal_trends.png", dpi=150)
    plt.close(fig)

    # 5. Correlation Heatmap
    corr_cols = [
        "Demand",
        "Duration",
        "ChargerType",
        "ChargerCompany",
        "IsRegisteredUser",
        "IsWeekend",
        "StartHour",
        "StartMonth",
        "ChargerHistAvgDemand",
        "LocationHistAvgDemand",
        "UserHistAvgDemand",
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    summary = {
        "total_sessions": int(len(df)),
        "total_demand_kwh": round(float(df["Demand"].sum()), 2),
        "mean_demand_kwh": round(float(df["Demand"].mean()), 3),
        "median_demand_kwh": round(float(df["Demand"].median()), 3),
        "mean_duration_min": round(float(df["Duration"].mean()), 2),
        "peak_hour_by_sessions": int(hourly.loc[hourly["Sessions"].idxmax(), "StartHour"]),
        "peak_hour_by_mean_demand": int(hourly.loc[hourly["MeanDemand"].idxmax(), "StartHour"]),
        "top_location_by_sessions": str(loc_stats.sort_values("Sessions", ascending=False).iloc[0]["Location"]),
        "top_location_by_total_demand": str(loc_stats.iloc[0]["Location"]),
        "top_location_by_mean_demand": str(loc_stats.sort_values("MeanDemand", ascending=False).iloc[0]["Location"]),
        "charger_type_stats": (
            df.groupby("ChargerType")
            .agg(sessions=("Demand", "count"), mean_demand=("Demand", "mean"), mean_duration=("Duration", "mean"))
            .round(3)
            .to_dict(orient="index")
        ),
        "company_stats": (
            df.groupby("ChargerCompany")
            .agg(sessions=("Demand", "count"), mean_demand=("Demand", "mean"), mean_duration=("Duration", "mean"))
            .round(3)
            .to_dict(orient="index")
        ),
        "weekend_vs_weekday": (
            df.groupby("IsWeekend")
            .agg(sessions=("Demand", "count"), mean_demand=("Demand", "mean"))
            .round(3)
            .to_dict(orient="index")
        ),
    }

    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_eda() -> dict:
    """Run EDA on the engineered dataset."""
    df = pd.read_csv(FEATURES_DATA_PATH)
    return generate_eda_artifacts(df)


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res, indent=2))
