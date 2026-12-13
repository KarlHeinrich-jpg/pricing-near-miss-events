"""10_robust.py -- alternative near-miss constructions and exposure offsets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import gini, poisson_deviance  # noqa: E402

T = ("age_c + insured_age_sq + car_age + female + married + "
     "C(car_use, Treatment(reference='Private')) + credit_z + urban + "
     "years_noclaims + C(territory_grp)")
E = "log_miles + avg_days_week + weekend_share + rush_share + night_share"


def main():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    d["log_exposure"] = np.log(d["exposure_years"])
    d["log_miles_offset"] = np.log(d["total_miles"] / 1000.0)
    d["car_use"] = pd.Categorical(d["car_use"],
                                 categories=["Private", "Commute", "Commercial", "Farmer"])
    d["territory_grp"] = pd.Categorical(d["territory_grp"],
                                       categories=sorted(d["territory_grp"].astype(str).unique()))
    # Alternative indices, standardised on train
    for c in ["accel_score", "brake_score", "turn_score"]:
        d["l_" + c] = np.log1p(d[c])
    z = lambda s, m, sd: (s - m) / sd
    trm = {c: (d.loc[d.split == "train", "l_" + c].mean(),
               d.loc[d.split == "train", "l_" + c].std())
           for c in ["accel_score", "brake_score", "turn_score"]}
    for c in ["accel_score", "brake_score", "turn_score"]:
        m, s = trm[c]
        d["z_" + c] = (d["l_" + c] - m) / s
    # Unweighted event counts (equal weight per event)
    for c, rate_col in [("accel", "accel_rate"), ("brake", "brake_rate"),
                        ("turn", "turn_rate")]:
        l = np.log1p(d[rate_col])
        m = l[d.split == "train"].mean()
        sd = l[d.split == "train"].std()
        d["zu_" + c] = (l - m) / sd
    d["nmi_unweighted"] = d[["zu_accel", "zu_brake", "zu_turn"]].mean(axis=1)

    # PCA on the three standardised log scores (training loadings)
    Xtr = d.loc[d.split == "train", ["z_accel_score", "z_brake_score", "z_turn_score"]].to_numpy(float)
    cov = np.cov(Xtr, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    pc = vecs[:, np.argmax(vals)]
    if pc.sum() < 0:
        pc = -pc
    d["nmi_pca"] = d[["z_accel_score", "z_brake_score", "z_turn_score"]].to_numpy(float) @ pc

    d["nmi_brake_only"] = d["z_brake_score"]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    y = te["nb_claim"].to_numpy(float)
    rows = []
    specs = {
        "Weighted NMI (main)": d["nmi"],
        "Unweighted event rate": d["nmi_unweighted"],
        "First principal component": d["nmi_pca"],
        "Braking only": d["nmi_brake_only"],
    }
    for name, idx in specs.items():
        tr = d[d.split == "train"].copy()
        te = d[d.split == "test"].copy()
        tr["idx_alt"] = idx[d.split == "train"].to_numpy()
        te["idx_alt"] = idx[d.split == "test"].to_numpy()
        mod = smf.glm("nb_claim ~ " + T + " + " + E + " + idx_alt", data=tr,
                      family=sm.families.Poisson(), offset=tr["log_exposure"]).fit()
        mu = mod.predict(te, offset=te["log_exposure"])
        rows.append({
            "Index": name,
            "IRR per SD": float(np.exp(mod.params["idx_alt"])),
            "Gini": gini(y, mu),
            "Deviance": poisson_deviance(y, mu),
        })
    alt = pd.DataFrame(rows)
    alt.to_csv(TABLES / "tableA5_alt_index.csv", index=False)
    print(alt.round(4).to_string(index=False))

    # Exposure offset robustness
    mod_exp = smf.glm("nb_claim ~ " + T + " + " + E + " + nmi", data=tr,
                      family=sm.families.Poisson(), offset=tr["log_exposure"]).fit()
    mod_mil = smf.glm("nb_claim ~ " + T + " + " + E + " + nmi", data=tr,
                      family=sm.families.Poisson(), offset=tr["log_miles_offset"]).fit()
    rows = []
    for name, mod, off in [("Policy-year offset", mod_exp, te["log_exposure"]),
                           ("Mileage offset", mod_mil, te["log_miles_offset"])]:
        mu = mod.predict(te, offset=off)
        rows.append({
            "Offset": name,
            "NMI IRR": float(np.exp(mod.params["nmi"])),
            "Gini": gini(y, mu),
            "Deviance": poisson_deviance(y, mu),
        })
    off = pd.DataFrame(rows)
    off.to_csv(TABLES / "tableA6_offset.csv", index=False)
    print(off.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
