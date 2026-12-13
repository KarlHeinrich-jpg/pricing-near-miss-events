"""Shared configuration for the UBI near-miss project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MANUSCRIPT = ROOT / "manuscript"

for p in (DATA_PROC, TABLES, FIGURES, MANUSCRIPT / "sections"):
    p.mkdir(parents=True, exist_ok=True)

SEED = 20240613
N_BOOT = 200

# Feature blocks
TRADITIONAL = [
    "insured_age", "insured_age_sq", "car_age", "female", "married",
    "credit_z", "urban", "years_noclaims",
]
CAR_USE_LEVELS = ["Private", "Commute", "Commercial", "Farmer"]

EXPOSURE = [
    "log_miles", "avg_days_week", "weekend_share", "rush_share", "night_share",
]

NEAR_MISS = ["nmi"]
NEAR_MISS_COMPONENTS = ["nmi_accel", "nmi_brake", "nmi_turn"]

ALL_FEATURES = TRADITIONAL + EXPOSURE + NEAR_MISS

CATEGORICAL = ["insured_sex", "marital", "car_use", "region", "territory_grp"]

# Column name maps from the R data frame
RAW_RENAME = {
    "Duration": "duration_days",
    "Insured.age": "insured_age",
    "Insured.sex": "insured_sex",
    "Car.age": "car_age_raw",
    "Marital": "marital",
    "Car.use": "car_use",
    "Credit.score": "credit_score",
    "Region": "region",
    "Annual.miles.drive": "annual_miles_declared",
    "Years.noclaims": "years_noclaims",
    "Territory": "territory",
    "Annual.pct.driven": "annual_pct_driven",
    "Total.miles.driven": "total_miles",
    "Avgdays.week": "avg_days_week",
    "NB_Claim": "nb_claim",
    "AMT_Claim": "amt_claim",
}
