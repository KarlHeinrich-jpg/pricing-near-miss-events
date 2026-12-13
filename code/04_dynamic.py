"""04_dynamic.py -- scoring-window sensitivity and a behaviour-shock simulation.

The dataset is a single policy-year cross-section, so within-year dynamics are
not observed.  We therefore run two explicitly labelled actuarial simulations:

A. Scoring-window sensitivity: how much predictive accuracy is lost when the
   near-miss signal is refreshed every 30/60/90/180 days instead of annually?
B. Behaviour shock: 30% of drivers improve harsh braking by 30% at mid-year.
   Compare a static annual premium with a quarterly-updated premium.

Both simulations use the fitted Poisson model and the observed annual claim
counts; they are Monte Carlo exercises, not estimates of realized dynamics.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import gini  # noqa: E402


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    pred = pd.read_csv(DATA_PROC / "test_predictions_glm.csv")
    meta = json.load(open(DATA_PROC / "feature_meta.json"))
    coef = pd.read_csv(TABLES / "table04_frequency_coefficients.csv")
    beta = float(coef.loc[coef.Term == "nmi", "Coef"].iloc[0])
    stats = meta["log_score_stats"]
    return d, pred, beta, stats


def annual_counts(d):
    miles_k = d["total_miles"].to_numpy(float) / 1000.0
    return np.column_stack([
        d["accel_score"].to_numpy(float) * miles_k,
        d["brake_score"].to_numpy(float) * miles_k,
        d["turn_score"].to_numpy(float) * miles_k,
    ])


def window_nmi(counts, miles, days, stats, rng):
    frac = days / 365.0
    obs = rng.poisson(np.maximum(counts * frac, 0.0))
    miles_w = np.maximum(miles * frac, 1.0)
    scores = obs / (miles_w[:, None] / 1000.0)
    z = np.column_stack([
        (np.log1p(scores[:, 0]) - stats["l_accel"]["mean"]) / stats["l_accel"]["sd"],
        (np.log1p(scores[:, 1]) - stats["l_brake"]["mean"]) / stats["l_brake"]["sd"],
        (np.log1p(scores[:, 2]) - stats["l_turn"]["mean"]) / stats["l_turn"]["sd"],
    ])
    return z.mean(1)


def shrink(nmi_w, prior, miles_w, k):
    z = miles_w / (miles_w + k)
    return z * nmi_w + (1.0 - z) * prior


def simulate_window(d, pred, beta, stats, days, k, reps=100, seed=SEED,
                    prior_mode="last_year"):
    rng = np.random.default_rng(seed)
    counts = annual_counts(d)
    miles = d["total_miles"].to_numpy(float)
    prior = (pred["nmi"].to_numpy(float) if prior_mode == "last_year"
             else np.zeros(len(d)))
    y = pred["nb_claim"].to_numpy(float)
    lp_other = np.log(pred["mu_main"].to_numpy(float)) - beta * prior
    frac = days / 365.0
    miles_w = np.maximum(miles * frac, 1.0)

    ginis, vols, lr_top, lr_bot, cap_share = [], [], [], [], []
    for _ in range(reps):
        n1 = window_nmi(counts, miles, days, stats, rng)
        n2 = window_nmi(counts, miles, days, stats, rng)
        h1 = shrink(n1, prior, miles_w, k)
        h2 = shrink(n2, prior, miles_w, k)
        p1 = np.exp(lp_other + beta * h1)
        p2 = np.exp(lp_other + beta * h2)
        ginis.append(gini(y, p1))
        vols.append(float(np.std(beta * (h2 - h1))))
        q = pd.qcut(pd.Series(p1).rank(method="first"), 5, labels=False)
        for g in [4, 0]:
            m = q == g
            lr = float(y[m].sum() / p1[m].sum())
            (lr_top if g == 4 else lr_bot).append(lr)
        change = np.abs(np.log(p2) - np.log(p1))
        cap = change > np.log(1.15)
        cap_share.append(float(cap.mean()))
    return {
        "window_days": days,
        "prior_mode": prior_mode,
        "credibility_k": k,
        "gini_mean": float(np.mean(ginis)),
        "gini_sd": float(np.std(ginis)),
        "premium_volatility": float(np.mean(vols)),
        "lr_top_quintile": float(np.mean(lr_top)),
        "lr_bottom_quintile": float(np.mean(lr_bot)),
        "share_change_gt_15pct": float(np.mean(cap_share)),
    }


def calibrate_k(d, pred, beta, stats, days=90, reps=40, seed=SEED,
                prior_mode="last_year"):
    ks = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    rows = []
    for i, k in enumerate(ks):
        r = simulate_window(d, pred, beta, stats, days, k, reps=reps,
                            seed=seed + i, prior_mode=prior_mode)
        rows.append(r)
        print(f"  k={k}: gini={r['gini_mean']:.4f} vol={r['premium_volatility']:.4f}")
    out = pd.DataFrame(rows)
    best = out.loc[out.gini_mean.idxmax(), "credibility_k"]
    return float(best), out


def behaviour_shock(d, pred, beta, stats, k, reps=100, seed=SEED,
                    treated_share=0.30, brake_reduction=0.30):
    rng = np.random.default_rng(seed)
    counts = annual_counts(d)
    miles = d["total_miles"].to_numpy(float)
    prior = pred["nmi"].to_numpy(float)
    mu = pred["mu_main"].to_numpy(float)
    lp_other = np.log(mu) - beta * prior
    treated = rng.random(len(d)) < treated_share

    # True NMI after the behaviour change
    brake_new = counts[:, 1] * (1.0 - brake_reduction)
    z_acc = (np.log1p(counts[:, 0] / (miles / 1000.0)) - stats["l_accel"]["mean"]) / stats["l_accel"]["sd"]
    z_brk_old = (np.log1p(counts[:, 1] / (miles / 1000.0)) - stats["l_brake"]["mean"]) / stats["l_brake"]["sd"]
    z_brk_new = (np.log1p(brake_new / (miles / 1000.0)) - stats["l_brake"]["mean"]) / stats["l_brake"]["sd"]
    z_trn = (np.log1p(counts[:, 2] / (miles / 1000.0)) - stats["l_turn"]["mean"]) / stats["l_turn"]["sd"]
    nmi_new = (z_acc + z_brk_new + z_trn) / 3.0
    delta_nmi = np.where(treated, nmi_new - prior, 0.0)
    mu_post = mu * np.exp(beta * delta_nmi)

    static_lr_t, static_lr_u = [], []
    dyn_lr_t, dyn_lr_u = [], []
    vol, vol_t, vol_u = [], [], []
    detect_q = []
    for _ in range(reps):
        # --- monthly event counts -------------------------------------
        monthly_counts = counts / 12.0
        # Poisson draws month by month; behaviour change from month 7
        obs = np.zeros((12, len(d), 3))
        for m in range(12):
            lam = monthly_counts.copy()
            if m >= 6:
                lam[treated, 1] *= (1.0 - brake_reduction)
            obs[m] = rng.poisson(np.maximum(lam, 0.0))

        # --- quarterly premium updates --------------------------------
        prem_dyn = np.zeros((4, len(d)))
        prior_q = prior.copy()
        for q in range(4):
            c = obs[3 * q:3 * q + 3].sum(0)
            miles_q = np.maximum(miles * 3.0 / 12.0, 1.0)
            scores = c / (miles_q[:, None] / 1000.0)
            zq = np.column_stack([
                (np.log1p(scores[:, 0]) - stats["l_accel"]["mean"]) / stats["l_accel"]["sd"],
                (np.log1p(scores[:, 1]) - stats["l_brake"]["mean"]) / stats["l_brake"]["sd"],
                (np.log1p(scores[:, 2]) - stats["l_turn"]["mean"]) / stats["l_turn"]["sd"],
            ])
            nmi_q = zq.mean(1)
            prior_q = shrink(nmi_q, prior_q, miles_q, k)
            prem_dyn[q] = np.exp(lp_other + beta * prior_q)
        prem_static = np.exp(lp_other + beta * prior)

        # --- monthly claims -------------------------------------------
        claims = np.zeros((12, len(d)))
        for m in range(12):
            lam = mu / 12.0
            if m >= 6:
                lam = mu_post / 12.0
            claims[m] = rng.poisson(np.maximum(lam, 0.0))

        post = claims[6:].sum(0)
        # premium charged in months 7-12: quarters 3 and 4 (index 2,3)
        dyn_post = (prem_dyn[2] + prem_dyn[3]) / 4.0
        static_post = prem_static / 2.0
        for mask, sl, dl in [(treated, static_lr_t, dyn_lr_t),
                             (~treated, static_lr_u, dyn_lr_u)]:
            sl.append(float(post[mask].sum() / static_post[mask].sum()))
            dl.append(float(post[mask].sum() / dyn_post[mask].sum()))

        dlog = np.diff(np.log(prem_dyn), axis=0)
        vol.append(float(np.std(dlog)))
        vol_t.append(float(np.std(dlog[:, treated], axis=0).mean()))
        vol_u.append(float(np.std(dlog[:, ~treated], axis=0).mean()))

        # detection: first quarter in which the premium change reaches 50%
        full = beta * delta_nmi[treated]
        cum = np.cumsum(dlog[:, treated], axis=0)
        hit = (cum >= 0.5 * full[None, :])
        first = np.where(hit.any(0), hit.argmax(0) + 1, 4)
        detect_q.append(float(first.mean()))

    return {
        "treated_share": treated_share,
        "brake_reduction": brake_reduction,
        "static_lr_treated": float(np.mean(static_lr_t)),
        "dynamic_lr_treated": float(np.mean(dyn_lr_t)),
        "static_lr_untreated": float(np.mean(static_lr_u)),
        "dynamic_lr_untreated": float(np.mean(dyn_lr_u)),
        "premium_volatility_all": float(np.mean(vol)),
        "premium_volatility_treated": float(np.mean(vol_t)),
        "premium_volatility_untreated": float(np.mean(vol_u)),
        "mean_detection_quarter": float(np.mean(detect_q)),
    }


def main():
    d, pred, beta, stats = load()
    d = d[d.split == "test"].reset_index(drop=True)
    assert np.array_equal(d["row_id"].to_numpy(), pred["row_id"].to_numpy()), \
        "test rows in model_data and predictions are not aligned"
    print(f"beta_NMI = {beta:.4f}; n = {len(d)}")

    k_best = {}
    for mode in ["portfolio", "last_year"]:
        print(f"Calibrating credibility factor ({mode} prior, 90-day window) ...")
        k_mode, k_grid = calibrate_k(d, pred, beta, stats, prior_mode=mode,
                                     seed=SEED if mode == "portfolio" else SEED + 100)
        k_grid.to_csv(TABLES / f"dynamic_k_grid_{mode}.csv", index=False)
        k_best[mode] = k_mode
        print(f"Best k ({mode}) = {k_mode}")

    rows = []
    for mode in ["portfolio", "last_year"]:
        for days in [30, 60, 90, 180, 365]:
            r = simulate_window(d, pred, beta, stats, days, k_best[mode],
                                reps=200, prior_mode=mode)
            rows.append(r)
            print(r)
    win = pd.DataFrame(rows)
    win.to_csv(TABLES / "table08_scoring_windows.csv", index=False)

    print("Behaviour-shock simulation ...")
    shock = behaviour_shock(d, pred, beta, stats, k_best["last_year"], reps=150)
    pd.DataFrame([shock]).to_csv(TABLES / "table09_behaviour_shock.csv", index=False)
    print(shock)

    # Comparison: static vs dynamic in the shock scenario
    comp = pd.DataFrame([
        {"Metric": "Loss ratio, treated", "Static annual": shock["static_lr_treated"],
         "Dynamic quarterly": shock["dynamic_lr_treated"]},
        {"Metric": "Loss ratio, untreated", "Static annual": shock["static_lr_untreated"],
         "Dynamic quarterly": shock["dynamic_lr_untreated"]},
        {"Metric": "Premium volatility", "Static annual": 0.0,
         "Dynamic quarterly": shock["premium_volatility_all"]},
    ])
    comp.to_csv(TABLES / "table10_static_vs_dynamic.csv", index=False)
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
