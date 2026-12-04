"""Central configuration for the AQI forecasting project.

Everything that is a *decision* in the project report lives here, so that
scripts never hard-code paths, dates or city lists.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so scripts run from anywhere)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_CLEAN = PROJECT_ROOT / "data" / "clean"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

CITY_DAY_FILENAME = "city_day.csv"
CITY_DAY_PATH = DATA_RAW / CITY_DAY_FILENAME
CITY_DAY_SHA256_PATH = DATA_RAW / (CITY_DAY_FILENAME + ".sha256")

# Files we expect inside the Kaggle ZIP (only city_day.csv is used).
EXPECTED_ZIP_MEMBERS = [
    "city_day.csv",
    "city_hour.csv",
    "station_day.csv",
    "station_hour.csv",
    "stations.csv",
]

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Columns and categories
# --------------------------------------------------------------------------
CITY_COL = "City"
DATE_COL = "Date"
AQI_COL = "AQI"
BUCKET_COL = "AQI_Bucket"

EXPECTED_COLUMNS = [
    "City", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO",
    "SO2", "O3", "Benzene", "Toluene", "Xylene", "AQI", "AQI_Bucket",
]
POLLUTANT_COLUMNS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene",
]

# Ordered from cleanest to most polluted. Order matters for "within one
# category" accuracy later on.
CATEGORY_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# CPCB National AQI category upper bounds (report section 1). Used only to
# CHECK that AQI_Bucket agrees with AQI in the raw file.
CPCB_UPPER_BOUNDS = [
    ("Good", 50), ("Satisfactory", 100), ("Moderate", 200),
    ("Poor", 300), ("Very Poor", 400),
]  # anything above 400 is "Severe"

# --------------------------------------------------------------------------
# Finalised decisions from the report
# --------------------------------------------------------------------------
# City rule: keep cities whose FIRST record is before this date (report 5.2, step 4).
CITY_FIRST_RECORD_CUTOFF = "2018-01-01"

EXPECTED_SELECTED_CITIES = [
    "Ahmedabad", "Bengaluru", "Chennai", "Delhi", "Lucknow", "Mumbai",
    "Hyderabad", "Patna", "Gurugram", "Visakhapatnam", "Amritsar",
    "Jorapokhar", "Jaipur", "Thiruvananthapuram", "Amaravati",
    "Brajrajnagar", "Talcher",
]

# Chronological split (report 5.x / 6.2). Applied to the TARGET date.
TRAIN_END = "2018-12-31"
VAL_START, VAL_END = "2019-01-01", "2019-12-31"
TEST_START, TEST_END = "2020-01-01", "2020-07-01"

# Special periods reported separately in the final evaluation.
PRE_LOCKDOWN_PERIOD = ("2020-01-01", "2020-02-29")
LOCKDOWN_PERIOD = ("2020-03-25", "2020-05-31")

# --------------------------------------------------------------------------
# Dataset facts recorded in the report. The audit CHECKS these; it does not
# assume they are true.
# --------------------------------------------------------------------------
EXPECTED_FACTS = {
    "rows": 29531,
    "columns": 16,
    "cities": 26,
    "date_min": "2015-01-01",
    "date_max": "2020-07-01",
    "duplicate_city_date_rows": 0,
    "missing_calendar_dates": 0,
    "missing_aqi": 4681,
    "missing_aqi_bucket": 4681,
    "labelled_rows": 24850,
    "xylene_missing_pct": 61.32,
    "selected_city_count": 17,
}

# Usable-row counts printed in report section 5.5 (planning trial). Reference
# only: the trial assigned rows to splits by ORIGIN date, whereas the project
# specification uses the TARGET date.
REPORT_PLANNING_TRIAL_ROWS = {"train": 12836, "validation": 5837, "test": 2924}
