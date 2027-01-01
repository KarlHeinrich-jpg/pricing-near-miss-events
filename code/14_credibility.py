"""14_credibility.py -- Bühlmann-Straub credibility calibration of k.

For each behaviour, let X_i be the weighted event count over M_i thousand
miles.  Under X_i | lambda_i ~ Poisson(lambda_i M_i) and
E[lambda_i]=mu, Var(lambda_i)=tau^2, the credibility factor is
Z_i = M_i/(M_i + k) with k = mu/tau^2 (in thousand-mile units).
The composite NMI k is estimated by simulation from the window NMI variance.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, TABLES  # noqa: E402


def bs_k(d, score_col):
    M = d["total_miles"].to_numpy(float) / 1000.0
    X = d[score_col].to_numpy(float) * M
    mu = X.sum() / M.sum()
    tau2 = (np.sum((X - mu * M) ** 2) - np.sum(mu * M)) / np.sum(M ** 2)
    tau2 = max(tau2, 0.0)
    k_thousand = mu / tau2 if tau2 > 0 else np.inf
    return mu, tau2, k_thousand * 1000.0


def composite_k(d, stats, days=90, reps=60, seed=1):
    rng = np.random.default_rng(seed)
    miles = d["total_miles"].to_numpy(float) / 1000.0
    counts = np.column_stack([d["accel_score"].to_numpy(float) * miles,
                              d["brake_score"].to_numpy(float) * miles,
                              d["turn_score"].to_numpy(float) * miles])
    miles_actual = d["total_miles"].to_numpy(float)
    vals = []
    for _ in range(reps):
        frac = days / 365.0
        obs = rng.poisson(np.maximum(counts * frac, 0.0))
        mw = np.maximum(miles_actual * frac, 1.0)
        sc = obs / (mw[:, None] / 1000.0)
        z = np.column_stack([
            (np.log1p(sc[:, 0]) - stats["l_accel"]["mean"]) / stats["l_accel"]["sd"],
            (np.log1p(sc[:, 1]) - stats["l_brake"]["mean"]) / stats["l_brake"]["sd"],
            (np.log1p(sc[:, 2]) - stats["l_turn"]["mean"]) / stats["l_turn"]["sd"],
        ])
        vals.append(z.mean(1))
    vals = np.vstack(vals)
    var_within = float(vals.var(axis=0).mean())
    var_total = float(d["nmi"].var())
    between = max(var_total - var_within, 1e-8)
    mw = float((miles_actual * days / 365.0).mean())
    return mw * var_within / between, var_within, var_total


def main():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    tr = d[d.split == "train"]
    te = d[d.split == "test"]
    meta = json.load(open(DATA_PROC / "feature_meta.json"))
    stats = meta["log_score_stats"]
    rows = []
    for name, col in [("Acceleration", "accel_score"), ("Braking", "brake_score"),
                      ("Turning", "turn_score")]:
        mu, tau2, k = bs_k(tr, col)
        rows.append({"Index": name, "Mean rate": mu, "Between variance": tau2,
                     "k_BS (miles)": k, "k_grid (last-year)": np.nan,
                     "k_grid (portfolio)": np.nan})
    kc, var_w, var_t = composite_k(te, stats)
    # grid-optimal k from the dynamic simulation
    def best_k(path):
        if not Path(path).exists():
            return np.nan
        g = pd.read_csv(path)
        return float(g.loc[g.gini_mean.idxmax(), "credibility_k"])
    k_ly = best_k(TABLES / "dynamic_k_grid_last_year.csv")
    k_pf = best_k(TABLES / "dynamic_k_grid_portfolio.csv")
    rows.append({"Index": "Composite NMI", "Mean rate": np.nan,
                 "Between variance": np.nan, "k_BS (miles)": kc,
                 "k_grid (last-year)": k_ly, "k_grid (portfolio)": k_pf})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "table30_credibility.csv", index=False)
    print(out.round(2).to_string(index=False))
    print(f"composite k_BS={kc:.1f} miles; grid last-year={k_ly}, portfolio={k_pf}")


if __name__ == "__main__":
    main()
