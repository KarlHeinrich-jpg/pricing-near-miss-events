"""13_frontier_reestimate.py -- re-estimation check for the fairness frontier.

The static frontier holds the non-NMI coefficients fixed.  Here we fix theta
and re-estimate the remaining frequency coefficients by Poisson ML (severity
and positive-payment components are held at their baseline estimates).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, TABLES  # noqa: E402
from utils import gini  # noqa: E402

warnings.filterwarnings("ignore")

T = ("age_c + insured_age_sq + car_age + female + married + "
     "C(car_use, Treatment(reference='Private')) + credit_z + urban + "
     "years_noclaims + C(territory_grp)")
E = "log_miles + avg_days_week + weekend_share + rush_share + night_share"
GROUPS = ["sex", "region", "car_use", "age_group", "credit_quartile"]


def main():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    pred = pd.read_csv(DATA_PROC / "test_predictions_glm.csv")
    tr = d[d.split == "train"].copy()
    te = d[d.split == "test"].reset_index(drop=True).copy()
    assert np.array_equal(te.row_id.to_numpy(), pred.row_id.to_numpy())
    te["mu_main"] = pred.mu_main.to_numpy()
    te["p_pos"] = pred.p_pos.to_numpy()
    te["sev_main"] = pred.sev_main.to_numpy()
    te["pure_premium"] = pred.pure_premium.to_numpy()
    te["nmi"] = pred.nmi.to_numpy()
    te["age_group"] = pd.cut(te["insured_age"], [15, 25, 35, 50, 65, 110],
                             labels=["16-25", "26-35", "36-50", "51-65", "66+"])
    te["credit_quartile"] = pd.qcut(te["credit_z"], 4,
                                    labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    te["sex"] = te["insured_sex"]
    te["region"] = te["region"]

    rows = []
    for theta in [0.605, 0.975, 1.0]:
        tr["off"] = np.log(tr["exposure_years"]) + theta * tr["nmi"]
        mod = smf.glm("nb_claim ~ " + T + " + " + E, data=tr,
                      family=sm.families.Poisson(), offset=tr["off"]).fit()
        off_te = np.log(te["exposure_years"]) + theta * te["nmi"]
        mu = mod.predict(te, offset=off_te)
        prem = mu * te["p_pos"] * te["sev_main"]
        prem = prem * (te["pure_premium"].sum() / prem.sum())
        te["prem_re"] = prem
        total_lr = te["amt_claim"].sum() / prem.sum()
        gaps = {}
        for g in GROUPS:
            lr = te.groupby(g, observed=True).apply(
                lambda x: x["amt_claim"].sum() / x["prem_re"].sum(), include_groups=False)
            gaps[g] = float((lr / total_lr - 1).abs().max())
        rows.append({
            "Model": f"Re-estimated frequency, theta={theta:.3f}",
            "theta": theta,
            "Gini": gini(te["amt_claim"], prem),
            "Max protected gap": max(gaps[g] for g in GROUPS[:4]),
            "Max all gap": max(gaps.values()),
            **{f"gap_{g}": gaps[g] for g in GROUPS},
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "table29_frontier_reestimate.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
