"""11_fairness_pricing.py -- fairness-constrained pricing frontier.

A two-parameter family of tariffs is
  log pi_i(theta, phi) = mean(log pi) + phi * (log pi_i^other + theta * NMI_i - mean(log pi))
where theta is the weight on the near-miss index, phi is a compression factor
for the log-premium schedule, and log pi_i^other = log pi_i^base - beta * NMI_i.
Premiums are rescaled to the baseline total (revenue neutrality).

The constrained problem is
  max_{theta, phi} Gini(pi)  s.t.  max_g |LR_g / LR_port - 1| <= delta
where g runs over the protected/quasi-protected attributes sex, region, vehicle
use, and age group. Credit quartile is reported separately as a non-protected
proxy.  We trace the Pareto frontier by grid search.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, TABLES  # noqa: E402
from utils import gini  # noqa: E402

PROTECTED = ["sex", "region", "car_use", "age_group"]
ALL_GROUPS = PROTECTED + ["credit_quartile"]


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    pred = pd.read_csv(DATA_PROC / "test_predictions_glm.csv")
    test = d[d.split == "test"].reset_index(drop=True)
    assert np.array_equal(test.row_id.to_numpy(), pred.row_id.to_numpy())
    df = test[["row_id", "insured_age", "insured_sex", "region", "car_use",
               "credit_z", "nb_claim", "amt_claim", "exposure_years"]].copy()
    for c in ["mu_main", "p_pos", "sev_main", "pure_premium", "nmi"]:
        df[c] = pred[c].to_numpy()
    df["age_group"] = pd.cut(df["insured_age"], [15, 25, 35, 50, 65, 110],
                             labels=["16-25", "26-35", "36-50", "51-65", "66+"])
    df["credit_quartile"] = pd.qcut(df["credit_z"], 4,
                                    labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    df["sex"] = df["insured_sex"]
    coef = pd.read_csv(TABLES / "table04_frequency_coefficients.csv")
    beta = float(coef.loc[coef.Term == "nmi", "Coef"].iloc[0])
    return df, beta


def group_rel_lr(df, prem):
    out = {}
    total_lr = df["amt_claim"].sum() / prem.sum()
    for g in ALL_GROUPS:
        tmp = pd.DataFrame({"g": df[g].astype(str).to_numpy(),
                            "y": df["amt_claim"].to_numpy(),
                            "p": np.asarray(prem, float)})
        lr = tmp.groupby("g").apply(lambda x: x.y.sum() / x.p.sum(), include_groups=False)
        out[g] = lr / total_lr
    return out


def gaps_of(lrs):
    gaps = {g: float(np.max(np.abs(lrs[g].to_numpy() - 1.0))) for g in ALL_GROUPS}
    return gaps


def main():
    df, beta = load()
    y_amt = df["amt_claim"].to_numpy(float)
    y_nb = df["nb_claim"].to_numpy(float)
    base = df["pure_premium"].to_numpy(float)
    base_total = base.sum()
    logprem = np.log(base)
    mu_log = logprem.mean()
    nmi = df["nmi"].to_numpy(float)
    logprem_other = logprem - beta * nmi

    base_lrs = group_rel_lr(df, base)
    base_gaps = gaps_of(base_lrs)
    base_prot = max(base_gaps[g] for g in PROTECTED)
    base_all = max(base_gaps.values())
    base_gini = gini(y_amt, base)
    base_gini_nb = gini(y_nb, base)
    print(f"beta={beta:.4f} n={len(df)} base_gini_amt={base_gini:.4f} "
          f"base_prot_gap={base_prot:.4f} base_all_gap={base_all:.4f}")
    print("base gaps:", {k: round(v, 4) for k, v in base_gaps.items()})

    thetas = np.unique(np.r_[np.linspace(0.0, 1.2, 49), beta])
    phis = np.linspace(0.25, 1.0, 31)
    rows = []
    for th in thetas:
        for ph in phis:
            lp = mu_log + ph * (logprem_other + th * nmi - mu_log)
            prem = np.exp(lp)
            prem = prem * (base_total / prem.sum())
            lrs = group_rel_lr(df, prem)
            gaps = gaps_of(lrs)
            rows.append({
                "theta": th, "phi": ph,
                "gini_amt": gini(y_amt, prem),
                "gini_nb": gini(y_nb, prem),
                "max_gap_prot": max(gaps[g] for g in PROTECTED),
                "max_gap_all": max(gaps.values()),
                **{f"gap_{g}": gaps[g] for g in ALL_GROUPS},
            })
    grid = pd.DataFrame(rows)
    grid.to_csv(TABLES / "table24_fairness_grid.csv", index=False)

    # Pareto frontier over (max protected gap, Gini vs amount)
    gs = grid.sort_values(["max_gap_prot", "gini_amt"], ascending=[True, False])
    frontier = []
    best = -np.inf
    for _, r in gs.iterrows():
        if r.gini_amt > best + 1e-10:
            frontier.append(r)
            best = r.gini_amt
    front = pd.DataFrame(frontier).sort_values("max_gap_prot")
    front.to_csv(TABLES / "table25_fairness_frontier.csv", index=False)

    # Selected frontier points: baseline + tolerance levels
    targets = [0.35, 0.30, 0.25, 0.20, round(float(front.max_gap_prot.min()), 4)]
    sel = [{
        "delta": base_prot, "label": "Baseline", "theta": beta, "phi": 1.0,
        "gini_amt": base_gini, "gini_nb": base_gini_nb,
        "max_gap_prot": base_prot, "max_gap_all": base_all,
        **{f"gap_{g}": base_gaps[g] for g in ALL_GROUPS},
    }]
    for delta in targets:
        feas = grid[grid.max_gap_prot <= delta + 1e-9]
        if len(feas) == 0:
            sel.append({"delta": delta, "label": f"delta={delta:.3f}", "feasible": False})
            continue
        r = feas.loc[feas.gini_amt.idxmax()]
        sel.append({
            "delta": delta, "label": f"delta={delta:.3f}", "theta": r.theta, "phi": r.phi,
            "gini_amt": r.gini_amt, "gini_nb": r.gini_nb,
            "max_gap_prot": r.max_gap_prot, "max_gap_all": r.max_gap_all,
            **{f"gap_{g}": r[f"gap_{g}"] for g in ALL_GROUPS},
        })
    seldf = pd.DataFrame(sel)
    seldf.to_csv(TABLES / "table26_fairness_selected.csv", index=False)
    print(seldf[["label", "theta", "phi", "gini_amt", "max_gap_prot", "max_gap_all"]].round(4).to_string(index=False))

    # Chosen constrained tariff at delta = 0.20
    delta = 0.20
    feas = grid[grid.max_gap_prot <= delta + 1e-9]
    r = feas.loc[feas.gini_amt.idxmax()]
    lp = mu_log + r.phi * (logprem_other + r.theta * nmi - mu_log)
    prem = np.exp(lp); prem = prem * (base_total / prem.sum())
    cur_lrs = group_rel_lr(df, prem)
    rows = []
    for g in ALL_GROUPS:
        for name in base_lrs[g].index:
            rows.append({"attribute": g, "group": name,
                         "relative_lr_baseline": float(base_lrs[g][name]),
                         "relative_lr_constrained": float(cur_lrs[g][name])})
    pd.DataFrame(rows).to_csv(TABLES / "table27_fairness_groups_compare.csv", index=False)
    print(f"chosen delta={delta}: theta={r.theta:.4f} phi={r.phi:.3f} "
          f"gini={r.gini_amt:.4f} gap={r.max_gap_prot:.4f}")

    summary = {
        "beta_nmi": beta,
        "baseline_gini_amt": float(base_gini),
        "baseline_gini_nb": float(base_gini_nb),
        "baseline_max_gap_protected": float(base_prot),
        "baseline_max_gap_all": float(base_all),
        "baseline_gaps": base_gaps,
        "frontier_min_gap_protected": float(front.max_gap_prot.min()),
        "frontier_gini_at_min_gap": float(front.loc[front.max_gap_prot.idxmin(), "gini_amt"]),
        "chosen_delta": delta,
        "chosen_theta": float(r.theta),
        "chosen_phi": float(r.phi),
        "chosen_gini_amt": float(r.gini_amt),
        "chosen_max_gap_protected": float(r.max_gap_prot),
        "chosen_max_gap_all": float(r.max_gap_all),
    }
    with open(DATA_PROC / "fairness_pricing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
