"""Central configuration for paths, constants, and modeling parameters."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "ChargingRecords.csv"
PROCESSED_DIR = DATA_DIR / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "charging_cleaned.csv"
FEATURES_DATA_PATH = PROCESSED_DIR / "charging_features.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

CLEANING_REPORT_PATH = REPORTS_DIR / "data_cleaning_summary.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
TIMESERIES_DATA_PATH = PROCESSED_DIR / "daily_demand_ts.csv"
FEATURE_LOOKUP_PATH = MODELS_DIR / "feature_lookup.json"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature schema
CATEGORICAL_FEATURES = ["Location", "TimeOfDay"]
BINARY_FEATURES = ["ChargerCompany", "ChargerType", "IsWeekend", "IsRegisteredUser"]
NUMERIC_FEATURES = [
    "Duration",
    "StartHour",
    "StartDayOfWeek",
    "StartMonth",
    "StartDayOfMonth",
    "HourSin",
    "HourCos",
    "DowSin",
    "DowCos",
    "ChargerHistAvgDemand",
    "ChargerHistSessions",
    "LocationHistAvgDemand",
    "UserHistAvgDemand",
    "UserHistSessions",
]

TARGET_REG = "Demand"
TARGET_CLF = "HighDemand"
