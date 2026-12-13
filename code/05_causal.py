"""05_causal.py -- double/debiased machine learning and causal forests.

Estimand: the effect of a one-standard-deviation increase in a telematics
signal on the annual claim rate, conditional on traditional rating factors,
driving context, and the other telematics signals.

The data are a synthetic benchmark calibrated to a Canadian UBI portfolio.
Estimates are therefore conditional associations under selection on observables;
we interpret them as confounder-adjusted effects, not as real-world causal
parameters.  Placebo tests, a positive control (mileage), and E-values probe
robustness.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import df_to_booktabs  # noqa: E402

from econml.dml import CausalForestDML, LinearDML  # noqa: E402

warnings.filterwarnings("ignore")

TRAD = ["age_c", "insured_age_sq", "car_age", "female", "married",
        "credit_z", "urban", "years_noclaims"]
CONTEXT = ["log_miles", "avg_days_week", "weekend_share", "rush_share", "night_share"]
BEHAV = ["nmi_accel", "nmi_brake", "nmi_turn"]


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    d["claim_rate"] = d["nb_claim"] / d["exposure_years"]
    cap = d["claim_rate"].quantile(0.999)
    d["claim_rate_w"] = d["claim_rate"].clip(upper=cap)
    return d, cap


def design(d, treatment):
    controls = [c for c in TRAD + CONTEXT + BEHAV if c != treatment]
    if treatment == "nmi":
        # The composite is a linear combination of its components.
        controls = [c for c in controls if c not in BEHAV]
    W = pd.get_dummies(
        d[controls + ["car_use", "territory_grp"]],
        columns=["car_use", "territory_grp"], drop_first=False, dtype=float,
    )
    X = pd.get_dummies(
        d[["age_c", "urban", "female", "credit_z", "log_miles", "car_use"]],
        columns=["car_use"], drop_first=False, dtype=float,
    )
    return W, X


def ate_linear(d, treatment, seed=SEED):
    W, X = design(d, treatment)
    est = LinearDML(
        model_y=HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                              max_leaf_nodes=31, min_samples_leaf=50,
                                              l2_regularization=1.0, random_state=seed),
        model_t=HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                              max_leaf_nodes=31, min_samples_leaf=50,
                                              l2_regularization=1.0, random_state=seed),
        discrete_treatment=bool(d[treatment].nunique() == 2), cv=5, random_state=seed,
    )
    est.fit(d["claim_rate_w"].to_numpy(float), d[treatment].to_numpy(float),
            X=None, W=W.to_numpy(float))
    theta = float(est.ate())
    inf = est.ate_inference()
    lo, hi = inf.conf_int_mean()
    return {"treatment": treatment, "theta": theta, "lo": float(lo), "hi": float(hi),
            "pvalue": float(inf.pvalue()), "n": int(len(d))}


def sequential_controls(d, treatment):
    """Coefficient stability as controls are added."""
    rows = []
    blocks = {
        "None": [],
        "Traditional": TRAD,
        "Traditional + context": TRAD + CONTEXT,
        "Traditional + context + other behaviours":
            TRAD + CONTEXT + [c for c in BEHAV if c != treatment],
    }
    for name, cols in blocks.items():
        cols = [c for c in cols if c != treatment]
        if treatment == "nmi":
            cols = [c for c in cols if c not in BEHAV]
        if cols:
            W = pd.get_dummies(
                d[cols + ["car_use", "territory_grp"]],
                columns=["car_use", "territory_grp"], drop_first=False, dtype=float,
            ).to_numpy(float)
        else:
            W = np.ones((len(d), 1))
        est = LinearDML(
            model_y=HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05,
                                                  max_leaf_nodes=31, min_samples_leaf=50,
                                                  l2_regularization=1.0, random_state=SEED),
            model_t=HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05,
                                                  max_leaf_nodes=31, min_samples_leaf=50,
                                                  l2_regularization=1.0, random_state=SEED),
            discrete_treatment=False, cv=3, random_state=SEED,
        )
        est.fit(d["claim_rate_w"].to_numpy(float), d[treatment].to_numpy(float),
                X=None, W=W)
        theta = float(est.ate())
        rows.append({"controls": name, "theta": theta})
    return pd.DataFrame(rows)


def cate_forest(d, treatment, seed=SEED):
    W, X = design(d, treatment)
    est = CausalForestDML(
        model_y=HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05,
                                              max_leaf_nodes=31, min_samples_leaf=50,
                                              l2_regularization=1.0, random_state=seed),
        model_t=HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05,
                                              max_leaf_nodes=31, min_samples_leaf=50,
                                              l2_regularization=1.0, random_state=seed),
        discrete_treatment=False, n_estimators=500, min_samples_leaf=20,
        cv=5, random_state=seed,
    )
    est.fit(d["claim_rate_w"].to_numpy(float), d[treatment].to_numpy(float),
            X=X.to_numpy(float), W=W.to_numpy(float))
    tau = est.effect(X.to_numpy(float))
    inf = est.effect_inference(X.to_numpy(float)).summary_frame()
    out = pd.DataFrame({
        "cate": tau,
        "lo": inf["ci_lower"].to_numpy(),
        "hi": inf["ci_upper"].to_numpy(),
        "age": d["insured_age"].to_numpy(),
        "urban": d["urban"].to_numpy(),
        "female": d["female"].to_numpy(),
        "credit_z": d["credit_z"].to_numpy(),
        "log_miles": d["log_miles"].to_numpy(),
        "car_use": d["car_use"].astype(str).to_numpy(),
    })
    return est, out


def placebo(d, treatment, n_perm=12, seed=SEED):
    rng = np.random.default_rng(seed)
    W, _ = design(d, treatment)
    W = W.to_numpy(float)
    y = d["claim_rate_w"].to_numpy(float)
    t = d[treatment].to_numpy(float)
    vals = []
    for i in range(n_perm):
        tp = rng.permutation(t)
        est = LinearDML(
            model_y=HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05,
                                                  max_leaf_nodes=31, min_samples_leaf=50,
                                                  l2_regularization=1.0, random_state=seed + i),
            model_t=HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05,
                                                  max_leaf_nodes=31, min_samples_leaf=50,
                                                  l2_regularization=1.0, random_state=seed + i),
            discrete_treatment=False, cv=3, random_state=seed + i,
        )
        est.fit(y, tp, X=None, W=W)
        vals.append(float(est.ate()))
    return np.array(vals)


def evalue(theta, mu):
    """E-value for a risk ratio implied by a one-SD treatment change."""
    rr = 1.0 + theta / mu
    rr = max(rr, 1e-6)
    if rr < 1:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def main():
    d, cap = load()
    mu = float(d["claim_rate"].mean())
    print(f"n={len(d)}, mean claim rate={mu:.4f}, winsor cap={cap:.3f}")

    # Positive control and candidate signals
    treatments = ["nmi_brake", "nmi_accel", "nmi_turn", "nmi", "night_share",
                  "log_miles", "credit_z", "urban"]
    rows = []
    for t in treatments:
        r = ate_linear(d, t)
        r["evalue"] = evalue(r["theta"], mu)
        r["rr_per_sd"] = 1.0 + r["theta"] / mu
        rows.append(r)
        print(f"{t}: theta={r['theta']:.5f} [{r['lo']:.5f}, {r['hi']:.5f}] p={r['pvalue']:.3g}")
    ate = pd.DataFrame(rows)
    ate.to_csv(TABLES / "table11_dml_ate.csv", index=False)

    # Stability
    stab = sequential_controls(d, "nmi_brake")
    stab.to_csv(TABLES / "table12_control_stability.csv", index=False)
    print("Stability:\n", stab.round(5).to_string(index=False))

    # Placebo
    plac = placebo(d, "nmi_brake", n_perm=12)
    pd.DataFrame({"theta_placebo": plac}).to_csv(
        TABLES / "table13_placebo.csv", index=False)
    print(f"Placebo: mean={plac.mean():.5f}, sd={plac.std():.5f}, "
          f"95% interval=[{np.percentile(plac, 2.5):.5f}, {np.percentile(plac, 97.5):.5f}]")

    # Causal forest for the main treatment
    print("Fitting causal forest ...")
    forest, cate = cate_forest(d, "nmi_brake")
    cate.to_csv(DATA_PROC / "cate_brake.csv", index=False)
    groups = []
    for name, mask in [
        ("Age <= 25", cate.age <= 25),
        ("Age 26-50", (cate.age > 25) & (cate.age <= 50)),
        ("Age > 50", cate.age > 50),
        ("Urban", cate.urban == 1),
        ("Rural", cate.urban == 0),
        ("Female", cate.female == 1),
        ("Male", cate.female == 0),
        ("Private", cate.car_use == "Private"),
        ("Commute", cate.car_use == "Commute"),
        ("Commercial", cate.car_use == "Commercial"),
    ]:
        sub = cate[mask]
        if len(sub) < 50:
            continue
        groups.append({
            "group": name, "n": int(len(sub)),
            "cate_mean": float(sub.cate.mean()),
            "cate_lo": float(sub.lo.mean()),
            "cate_hi": float(sub.hi.mean()),
        })
    gdf = pd.DataFrame(groups)
    gdf.to_csv(TABLES / "table14_cate_groups.csv", index=False)
    print(gdf.round(5).to_string(index=False))

    # Save forest ATE
    summary = {
        "forest_ate": float(cate.cate.mean()),
        "forest_ate_lo": float(cate.lo.mean()),
        "forest_ate_hi": float(cate.hi.mean()),
        "claim_rate_winsor_cap": float(cap),
        "mean_claim_rate": mu,
        "placebo_mean": float(plac.mean()),
        "placebo_sd": float(plac.std()),
    }
    with open(DATA_PROC / "causal_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # LaTeX ATE table
    tab = ate.copy()
    tab["theta_per_sd"] = tab["theta"]
    tab["ci"] = tab.apply(lambda r: f"[{r.lo:.4f}, {r.hi:.4f}]", axis=1)
    tab["p"] = tab["pvalue"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    tab = tab[["treatment", "theta_per_sd", "ci", "p", "rr_per_sd", "evalue"]]
    tex = df_to_booktabs(tab.round(4),
                         "Confounder-adjusted effects on the annual claim rate.",
                         "tab:dml_ate",
                         notes="Double/debiased machine learning, 5-fold cross-fitting. "
                               "Effects are per one standard deviation of the treatment.")
    (TABLES / "table11_dml_ate.tex").write_text(tex)


if __name__ == "__main__":
    main()
