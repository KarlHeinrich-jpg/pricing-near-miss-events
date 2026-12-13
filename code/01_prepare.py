"""01_prepare.py -- load, clean, engineer near-miss features, and split.

The raw file is the public CASdatasets::catelematic13 object saved as .rda.
All train-derived thresholds (winsorisation, scaling, territory grouping)
are estimated on the training split only and then applied to validation/test.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DATA_PROC, DATA_RAW, FIGURES, RAW_RENAME, SEED, TABLES, TRADITIONAL,
)

import rdata  # noqa: E402


def load_raw() -> pd.DataFrame:
    obj = rdata.read_rda(DATA_RAW / "catelematic13.rda")
    df = obj["catelematic13"].copy()
    df = df.rename(columns=RAW_RENAME)
    # Remaining dotted telematics names -> snake_case
    rename = {}
    for c in df.columns:
        new = (c.lower()
               .replace(".", "_")
               .replace("pct_drive_", "pct_")
               .replace("accel_", "accel_")
               .replace("brake_", "brake_")
               .replace("left_turn_intensity", "left_turn_")
               .replace("right_turn_intensity", "right_turn_"))
        rename[c] = new
    df = df.rename(columns=rename)
    df["row_id"] = np.arange(len(df))
    return df


def parse_intensity(col: str) -> float:
    m = re.search(r"(\d+)\s*(?:miles)?$", col.replace("intensity", ""))
    if not m:
        raise ValueError(f"Cannot parse intensity from {col}")
    return float(m.group(1))


def main() -> None:
    df = load_raw()
    n = len(df)

    # --- basic cleaning -------------------------------------------------
    df["car_age"] = df["car_age_raw"].clip(lower=0, upper=40)
    df["duration_days"] = df["duration_days"].clip(lower=1)
    df["exposure_years"] = df["duration_days"] / 365.25
    df["total_miles"] = df["total_miles"].clip(lower=0.01)
    df["age_c"] = (df["insured_age"] - 50.0) / 10.0
    df["insured_age_sq"] = df["age_c"] ** 2
    df["female"] = (df["insured_sex"] == "Female").astype(int)
    df["married"] = (df["marital"] == "Married").astype(int)
    df["urban"] = (df["region"] == "Urban").astype(int)

    # --- split before any data-driven transform -------------------------
    claim_cat = df["nb_claim"].clip(upper=2).astype(int)
    idx = np.arange(n)
    idx_train, idx_rest = train_test_split(
        idx, test_size=0.30, random_state=SEED, stratify=claim_cat
    )
    idx_valid, idx_test = train_test_split(
        idx_rest, test_size=0.50, random_state=SEED,
        stratify=claim_cat.iloc[idx_rest],
    )
    split = np.full(n, "train", dtype=object)
    split[idx_valid] = "valid"
    split[idx_test] = "test"
    df["split"] = split
    tr = df["split"].eq("train")

    # --- train-based transforms -----------------------------------------
    turn_cols = [c for c in df.columns if "turn_" in c and c.split("_")[-1].isdigit()]
    # Turn columns have a handful of impossible values (>100k turns per 1000 miles).
    turn_caps = {c: float(df.loc[tr, c].quantile(0.995)) for c in turn_cols}
    for c, cap in turn_caps.items():
        df[c] = df[c].clip(upper=cap)

    # Group rare territories into the most common territory (avoids a
    # zero-claim "Other" level that would separate in the GLM).
    terr_counts = df.loc[tr, "territory"].value_counts()
    sink = str(terr_counts.index[0])
    keep = set(terr_counts[terr_counts >= 200].index)
    df["territory_grp"] = np.where(df["territory"].isin(keep),
                                   df["territory"].astype(str), sink)

    credit_mu = float(df.loc[tr, "credit_score"].mean())
    credit_sd = float(df.loc[tr, "credit_score"].std())
    df["credit_z"] = (df["credit_score"] - credit_mu) / credit_sd

    # --- exposure / context ---------------------------------------------
    df["log_miles"] = np.log(df["total_miles"])
    df["miles_per_day"] = df["total_miles"] / df["duration_days"]
    df["night_share"] = df[["pct_2hrs", "pct_3hrs", "pct_4hrs"]].sum(axis=1)
    df["rush_share"] = df["pct_rush_am"] + df["pct_rush_pm"]
    df["weekend_share"] = df["pct_wkend"]
    df["weekday_share"] = df["pct_wkday"]

    # --- near-miss construction -----------------------------------------
    accel_cols = sorted([c for c in df.columns if c.startswith("accel_") and c.split("_")[-1].replace("miles", "").isdigit()],
                        key=parse_intensity)
    brake_cols = sorted([c for c in df.columns if c.startswith("brake_") and c.split("_")[-1].replace("miles", "").isdigit()],
                        key=parse_intensity)
    left_cols = sorted([c for c in df.columns if c.startswith("left_turn_")], key=parse_intensity)
    right_cols = sorted([c for c in df.columns if c.startswith("right_turn_")], key=parse_intensity)

    accel_w = np.array([parse_intensity(c) for c in accel_cols]) / 6.0
    brake_w = np.array([parse_intensity(c) for c in brake_cols]) / 6.0
    turn_w = np.array([parse_intensity(c) for c in left_cols]) / 8.0

    A = df[accel_cols].to_numpy(float)
    B = df[brake_cols].to_numpy(float)
    L = df[left_cols].to_numpy(float)
    R = df[right_cols].to_numpy(float)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        df["accel_rate"] = A.sum(1)
        df["brake_rate"] = B.sum(1)
        df["turn_rate"] = L.sum(1) + R.sum(1)
        df["accel_score"] = A @ accel_w
        df["brake_score"] = B @ brake_w
        df["turn_score"] = (L + R) @ turn_w

        # Mean intensity (conditional on at least one event)
        kon = np.array([parse_intensity(c) for c in accel_cols])
        kbr = np.array([parse_intensity(c) for c in brake_cols])
        ktu = np.array([parse_intensity(c) for c in left_cols])
        df["accel_mean_intensity"] = np.where(A.sum(1) > 0, A @ kon / A.sum(1), np.nan)
        df["brake_mean_intensity"] = np.where(B.sum(1) > 0, B @ kbr / B.sum(1), np.nan)
        df["turn_mean_intensity"] = np.where((L + R).sum(1) > 0,
                                             (L + R) @ ktu / (L + R).sum(1), np.nan)

    for src, dst in [("accel_score", "l_accel"), ("brake_score", "l_brake"), ("turn_score", "l_turn")]:
        df[dst] = np.log1p(df[src])

    stats = {}
    for c in ["l_accel", "l_brake", "l_turn"]:
        mu, sd = float(df.loc[tr, c].mean()), float(df.loc[tr, c].std())
        stats[c] = {"mean": mu, "sd": sd}
        df["z_" + c] = (df[c] - mu) / sd
    df["nmi_accel"] = df["z_l_accel"]
    df["nmi_brake"] = df["z_l_brake"]
    df["nmi_turn"] = df["z_l_turn"]
    df["nmi"] = df[["nmi_accel", "nmi_brake", "nmi_turn"]].mean(axis=1)

    q75 = float(df.loc[tr, "brake_score"].quantile(0.75))
    df["high_brake"] = (df["brake_score"] > q75).astype(int)

    # --- outcome helpers ------------------------------------------------
    df["any_claim"] = (df["nb_claim"] > 0).astype(int)
    df["claim_rate"] = df["nb_claim"] / df["exposure_years"]
    df["avg_sev"] = np.where(df["nb_claim"] > 0, df["amt_claim"] / df["nb_claim"], np.nan)
    df["positive_sev"] = (df["amt_claim"] > 0).astype(int)

    # --- save -----------------------------------------------------------
    keep_cols = [
        "row_id", "split",
        # outcomes / exposure
        "nb_claim", "amt_claim", "any_claim", "claim_rate", "avg_sev", "positive_sev",
        "duration_days", "exposure_years", "total_miles", "log_miles", "miles_per_day",
        # traditional
        "insured_age", "age_c", "insured_age_sq", "insured_sex", "female",
        "car_age", "car_age_raw", "marital", "married", "car_use",
        "credit_score", "credit_z", "region", "urban", "territory", "territory_grp",
        "years_noclaims", "annual_miles_declared", "annual_pct_driven",
        # context
        "avg_days_week", "pct_wkday", "pct_wkend", "weekend_share", "weekday_share",
        "pct_rush_am", "pct_rush_pm", "rush_share",
        "pct_2hrs", "pct_3hrs", "pct_4hrs", "night_share",
        "pct_mon", "pct_tue", "pct_wed", "pct_thr", "pct_fri", "pct_sat", "pct_sun",
        # behavior
        "accel_rate", "brake_rate", "turn_rate",
        "accel_score", "brake_score", "turn_score",
        "accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity",
        "l_accel", "l_brake", "l_turn",
        "nmi_accel", "nmi_brake", "nmi_turn", "nmi", "high_brake",
    ] + accel_cols + brake_cols + left_cols + right_cols
    out = df[keep_cols].copy()
    out.to_parquet(DATA_PROC / "model_data.parquet", index=False)

    meta = {
        "n": int(n),
        "n_train": int(tr.sum()),
        "n_valid": int((df["split"] == "valid").sum()),
        "n_test": int((df["split"] == "test").sum()),
        "credit_mean": credit_mu,
        "credit_sd": credit_sd,
        "log_score_stats": stats,
        "brake_high_q75": q75,
        "turn_caps": turn_caps,
        "territory_levels": sorted(df["territory_grp"].unique().tolist()),
        "feature_cols": keep_cols,
    }
    with open(DATA_PROC / "feature_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # --- descriptive table ----------------------------------------------
    desc_vars = {
        "nb_claim": "Number of claims",
        "amt_claim": "Aggregate claim amount (CAD)",
        "exposure_years": "Exposure (policy-years)",
        "total_miles": "Distance driven (miles)",
        "insured_age": "Insured age (years)",
        "car_age": "Vehicle age (years)",
        "credit_score": "Credit score",
        "years_noclaims": "Years without claims",
        "night_share": "Night driving share",
        "rush_share": "Rush-hour driving share",
        "weekend_share": "Weekend driving share",
        "brake_score": "Harsh-braking score",
        "accel_score": "Harsh-acceleration score",
        "turn_score": "Sharp-turn score",
        "nmi": "Near-miss index (NMI)",
    }
    rows = []
    for v, label in desc_vars.items():
        s = out[v]
        rows.append({
            "Variable": label,
            "N": int(s.notna().sum()),
            "Mean": float(s.mean()),
            "SD": float(s.std()),
            "P25": float(s.quantile(0.25)),
            "Median": float(s.median()),
            "P75": float(s.quantile(0.75)),
            "Max": float(s.max()),
        })
    pd.DataFrame(rows).to_csv(TABLES / "table01_descriptives.csv", index=False)

    # Claim-count distribution
    dist = out["nb_claim"].value_counts().sort_index()
    dist_df = pd.DataFrame({
        "Claims": dist.index.astype(int),
        "Policies": dist.values,
        "Share": dist.values / len(out),
    })
    dist_df.to_csv(TABLES / "table02_claim_distribution.csv", index=False)

    print(f"Saved {n} rows -> {DATA_PROC / 'model_data.parquet'}")
    print(f"Splits: train={meta['n_train']}, valid={meta['n_valid']}, test={meta['n_test']}")
    print("Claim distribution:\n", dist_df.to_string(index=False))
    print("\nDescriptives:\n", pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
