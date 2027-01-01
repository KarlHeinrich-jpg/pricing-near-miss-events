"""12_spline_dml.py -- piecewise-linear DML robustness check.

Estimates a flexible conditional association of harsh braking with the claim
rate using a piecewise-linear basis with knots at the 25th and 75th
percentiles of the treatment.  The average marginal effect is the sample mean
of the derivative of the fitted spline.  Nuisance functions are fitted by
gradient boosting with 5-fold cross-fitting.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import df_to_booktabs  # noqa: E402

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    d["claim_rate"] = d["nb_claim"] / d["exposure_years"]
    cap = d["claim_rate"].quantile(0.999)
    d["claim_rate_w"] = d["claim_rate"].clip(upper=cap)
    return d


def design(d):
    TRAD = ["age_c", "insured_age_sq", "car_age", "female", "married",
            "credit_z", "urban", "years_noclaims"]
    CONTEXT = ["log_miles", "avg_days_week", "weekend_share", "rush_share",
               "night_share"]
    BEHAV = ["nmi_accel", "nmi_turn"]
    controls = TRAD + CONTEXT + BEHAV
    W = pd.get_dummies(d[controls + ["car_use", "territory_grp"]],
                       columns=["car_use", "territory_grp"], drop_first=False,
                       dtype=float)
    return W.to_numpy(float)


def main():
    d = load()
    W = design(d)
    y = d["claim_rate_w"].to_numpy(float)
    t = d["nmi_brake"].to_numpy(float)
    k1, k2 = np.quantile(t, [0.25, 0.75])
    B = np.column_stack([t, np.maximum(t - k1, 0.0), np.maximum(t - k2, 0.0)])
    print(f"n={len(d)}, knots=({k1:.3f}, {k2:.3f})")

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    ry = np.zeros_like(y)
    rb = np.zeros_like(B)
    for tr, te in kf.split(W):
        my = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                           max_leaf_nodes=31, min_samples_leaf=50,
                                           l2_regularization=1.0,
                                           random_state=SEED).fit(W[tr], y[tr])
        ry[te] = y[te] - my.predict(W[te])
        for j in range(B.shape[1]):
            mb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                               max_leaf_nodes=31, min_samples_leaf=50,
                                               l2_regularization=1.0,
                                               random_state=SEED).fit(W[tr], B[tr, j])
            rb[te, j] = B[te, j] - mb.predict(W[te])
    ols = sm.OLS(ry, rb).fit(cov_type="HC1")
    gamma = ols.params
    cov = ols.cov_params()
    # average derivative: 1 + I(t>k1)*g2 + I(t>k2)*g3
    g = np.array([1.0, float(np.mean(t > k1)), float(np.mean(t > k2))])
    ate = float(g @ gamma)
    se = float(np.sqrt(g @ cov @ g))
    ci = (ate - 1.96 * se, ate + 1.96 * se)
    # Wald test for the two nonlinear terms
    R = np.array([[0, 1, 0], [0, 0, 1]], float)
    wald = float(R @ gamma @ np.linalg.solve(R @ cov @ R.T, R @ gamma))
    from scipy.stats import chi2
    p_nonlin = float(1 - chi2.cdf(wald, 2))
    out = pd.DataFrame([{
        "Model": "Piecewise-linear DML",
        "Average effect": ate,
        "CI low": ci[0], "CI high": ci[1],
        "p effect": float(2 * (1 - __import__("scipy").stats.norm.cdf(abs(ate / se)))),
        "Nonlinearity Wald": wald, "Nonlinearity p": p_nonlin,
        "Knots": f"{k1:.3f}, {k2:.3f}",
    }])
    out.to_csv(TABLES / "table28_spline_dml.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("gamma", gamma.round(5), "se", ols.bse.round(5))
    with open(DATA_PROC / "spline_dml_summary.txt", "w") as f:
        f.write(f"ate={ate:.6f}\nse={se:.6f}\nlo={ci[0]:.6f}\nhi={ci[1]:.6f}\np_nonlin={p_nonlin:.4f}\n")


if __name__ == "__main__":
    main()
