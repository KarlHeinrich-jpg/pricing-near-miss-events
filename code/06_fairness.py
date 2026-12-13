"""06_fairness.py -- proxy-discrimination and pricing-fairness audit.

Three questions:
1. Do telematics signals encode protected attributes (sex, region, car use,
   young drivers)?  Measured by out-of-fold AUC of group classifiers.
2. Does the near-miss tariff produce group-level loss ratios that deviate from
   the portfolio?  Measured by loss ratios, demographic parity, equalised odds,
   and a disparate-impact ratio.
3. Which premium component drives the gaps?  Measured by a linear decomposition
   of the GLM linear predictor, and by an "unaware" model that removes the
   protected attributes.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import df_to_booktabs  # noqa: E402

import lightgbm as lgb  # noqa: E402

warnings.filterwarnings("ignore")

TELE = ["nmi", "nmi_accel", "nmi_brake", "nmi_turn", "accel_rate", "brake_rate",
        "turn_rate", "accel_mean_intensity", "brake_mean_intensity",
        "turn_mean_intensity", "night_share", "rush_share", "weekend_share",
        "avg_days_week", "log_miles", "pct_2hrs", "pct_3hrs", "pct_4hrs"]
TRAD = ["age_c", "car_age", "years_noclaims", "credit_z"]
CAT = ["car_use", "territory_grp"]


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    pred = pd.read_csv(DATA_PROC / "test_predictions_glm.csv")
    test = d[d.split == "test"].reset_index(drop=True)
    assert np.array_equal(test.row_id.to_numpy(), pred.row_id.to_numpy())
    out = test.copy()
    for c in ["mu_main", "sev_main", "p_pos", "pure_premium"]:
        out[c] = pred[c].to_numpy()
    out["premium"] = out["mu_main"] * out["p_pos"] * out["sev_main"]
    out["log_premium"] = np.log(out["premium"].clip(lower=1e-8))
    out["high_risk"] = (out["premium"] >= out["premium"].quantile(0.90)).astype(int)
    out["age_group"] = pd.cut(out["insured_age"], [15, 25, 35, 50, 65, 110],
                              labels=["16-25", "26-35", "36-50", "51-65", "66+"])
    return d, out


def group_table(df, group_col):
    g = df.groupby(group_col, observed=True).agg(
        n=("nb_claim", "size"),
        exposure=("exposure_years", "sum"),
        claims=("nb_claim", "sum"),
        claim_amount=("amt_claim", "sum"),
        premium=("premium", "sum"),
        high_risk=("high_risk", "mean"),
        any_claim=("any_claim", "mean"),
    ).reset_index()
    port_lr = g.claim_amount.sum() / g.premium.sum()
    g["loss_ratio"] = g.claim_amount / g.premium
    g["premium_per_policy"] = g.premium / g.n
    g["rel_loss_ratio"] = g.loss_ratio / port_lr
    g["share_policies"] = g.n / g.n.sum()
    g["share_premium"] = g.premium / g.premium.sum()
    g["dir"] = g.share_premium / g.share_policies
    return g


def proxy_auc(d, target, features, seed=SEED):
    X = d[features].copy()
    X = pd.get_dummies(X, columns=[c for c in CAT if c in X.columns],
                       drop_first=False, dtype=float)
    y = d[target].to_numpy(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(X, y):
        clf = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=50, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbosity=-1,
        )
        clf.fit(X.iloc[tr], y[tr])
        p = clf.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(np.std(aucs))


def equalized_odds(df, group_col):
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        if len(sub) < 100:
            continue
        tpr = sub.loc[sub.any_claim == 1, "high_risk"].mean()
        fpr = sub.loc[sub.any_claim == 0, "high_risk"].mean()
        rows.append({"group": str(g), "n": len(sub),
                     "selection_rate": sub.high_risk.mean(),
                     "tpr": tpr, "fpr": fpr})
    out = pd.DataFrame(rows)
    if len(out):
        out["dp_diff"] = out.selection_rate - out.selection_rate.mean()
        out["tpr_diff"] = out.tpr - out.tpr.mean()
        out["fpr_diff"] = out.fpr - out.fpr.mean()
    return out


def main():
    d, test = load()
    port_lr = test["amt_claim"].sum() / test["premium"].sum()
    print(f"Portfolio loss ratio: {port_lr:.4f}")

    groups = {
        "sex": test["insured_sex"],
        "region": test["region"],
        "car_use": test["car_use"],
        "age_group": test["age_group"],
        "credit_quartile": pd.qcut(test["credit_z"], 4,
                                   labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"]),
    }
    profiles = []
    for name, series in groups.items():
        tmp = test.copy()
        tmp["_g"] = series
        tab = group_table(tmp, "_g")
        tab.insert(0, "attribute", name)
        tab = tab.rename(columns={"_g": "group"})
        profiles.append(tab)
    prof = pd.concat(profiles, ignore_index=True)
    prof.to_csv(TABLES / "table15_group_profiles.csv", index=False)
    print(prof.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Proxy predictability
    # ------------------------------------------------------------------
    targets = {
        "female": (d["female"] == 1).astype(int),
        "urban": (d["urban"] == 1).astype(int),
        "commercial": (d["car_use"].astype(str) == "Commercial").astype(int),
        "young_<=25": (d["insured_age"] <= 25).astype(int),
        "high_credit": (d["credit_z"] > d["credit_z"].median()).astype(int),
    }
    rows = []
    for name, y in targets.items():
        dd = d.copy()
        dd["_y"] = y
        auc_t, sd_t = proxy_auc(dd, "_y", TELE)
        auc_tc, sd_tc = proxy_auc(dd, "_y", TELE + TRAD + CAT)
        rows.append({"target": name, "telematics_only_auc": auc_t,
                     "telematics_only_sd": sd_t,
                     "telematics_plus_traditional_auc": auc_tc,
                     "plus_sd": sd_tc})
    proxy = pd.DataFrame(rows)
    proxy.to_csv(TABLES / "table16_proxy_auc.csv", index=False)
    print("\nProxy AUC:\n", proxy.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Equalised odds
    # ------------------------------------------------------------------
    eo = []
    for name, series in groups.items():
        tmp = test.copy()
        tmp["_g"] = series
        tab = equalized_odds(tmp, "_g")
        tab.insert(0, "attribute", name)
        tab = tab.rename(columns={"_g": "group"})
        eo.append(tab)
    eodf = pd.concat(eo, ignore_index=True)
    eodf.to_csv(TABLES / "table17_equalized_odds.csv", index=False)

    # ------------------------------------------------------------------
    # Premium decomposition
    # ------------------------------------------------------------------
    coef = pd.read_csv(TABLES / "table04_frequency_coefficients.csv")
    beta = dict(zip(coef.Term, coef.Coef))
    # numeric contributions
    def num(term, col):
        x = test[col].to_numpy(float)
        return beta.get(term, 0.0) * (x - x.mean())

    trad = (num("age_c", "age_c") + num("insured_age_sq", "insured_age_sq")
            + num("car_age", "car_age") + num("female", "female")
            + num("married", "married") + num("credit_z", "credit_z")
            + num("urban", "urban") + num("years_noclaims", "years_noclaims"))
    # categorical contributions
    for level in ["Commute", "Commercial", "Farmer"]:
        term = f"C(car_use, Treatment(reference='Private'))[T.{level}]"
        v = np.where(test["car_use"].astype(str) == level, beta.get(term, 0.0), 0.0)
        trad += v - v.mean()
    terr_terms = {t: v for t, v in beta.items() if t.startswith("C(territory_grp)")}
    terr_contrib = np.zeros(len(test))
    for term, v in terr_terms.items():
        lev = term.split("[T.")[1].rstrip("]")
        vv = np.where(test["territory_grp"].astype(str) == lev, v, 0.0)
        terr_contrib += vv - vv.mean()
    trad += terr_contrib
    context = (num("log_miles", "log_miles") + num("avg_days_week", "avg_days_week")
               + num("weekend_share", "weekend_share")
               + num("rush_share", "rush_share") + num("night_share", "night_share"))
    near = num("nmi", "nmi")
    decomp = pd.DataFrame({
        "traditional": trad, "context": context, "near_miss": near,
        "total": trad + context + near,
    })
    lp = np.log(test["mu_main"].to_numpy()) - np.log(test["exposure_years"].to_numpy())
    lp = lp - lp.mean()
    print("Decomposition check, max abs error:", float(np.max(np.abs(decomp.total - lp))))
    decomp["sex"] = test["insured_sex"].to_numpy()
    decomp["region"] = test["region"].to_numpy()
    decomp["car_use"] = test["car_use"].astype(str).to_numpy()
    decomp["age_group"] = test["age_group"].astype(str).to_numpy()
    dec_rows = []
    for name, col in [("sex", "sex"), ("region", "region"),
                      ("car_use", "car_use"), ("age_group", "age_group")]:
        g = decomp.groupby(col)[["traditional", "context", "near_miss"]].mean().reset_index()
        g.insert(0, "attribute", name)
        g = g.rename(columns={col: "group"})
        dec_rows.append(g)
    dec = pd.concat(dec_rows, ignore_index=True)
    dec.to_csv(TABLES / "table18_premium_decomposition.csv", index=False)
    print("\nDecomposition:\n", dec.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Unaware model: remove sex, region, car use, territory
    # ------------------------------------------------------------------
    train = d[d.split == "train"].copy()
    train["log_exposure"] = np.log(train["exposure_years"])
    rhs = ("age_c + insured_age_sq + car_age + married + credit_z + "
           "years_noclaims + log_miles + avg_days_week + weekend_share + "
           "rush_share + night_share + nmi")
    mod = smf.glm("nb_claim ~ " + rhs, data=train,
                  family=sm.families.Poisson(), offset=train["log_exposure"]).fit()
    test["mu_unaware"] = mod.predict(test, offset=np.log(test["exposure_years"]))
    # Refit severity and positive-payment components without protected attributes
    sev_tr = train[(train.nb_claim > 0) & (train.amt_claim > 0)].copy()
    sev_mod = smf.glm("avg_sev ~ " + rhs, data=sev_tr,
                      family=sm.families.Gamma(link=sm.families.links.Log()),
                      freq_weights=sev_tr["nb_claim"]).fit()
    pos_mod = smf.logit("positive_sev ~ " + rhs, data=sev_tr).fit(disp=0)
    test["sev_unaware"] = sev_mod.predict(test)
    test["p_pos_unaware"] = pos_mod.predict(test)
    test["premium_unaware"] = (test["mu_unaware"] * test["p_pos_unaware"]
                               * test["sev_unaware"])
    una_rows = []
    for name, series in groups.items():
        tmp = test.copy()
        tmp["_g"] = series
        g = tmp.groupby("_g", observed=True).agg(
            n=("nb_claim", "size"), claims=("nb_claim", "sum"),
            claim_amount=("amt_claim", "sum"),
            prem_aware=("premium", "sum"), prem_unaware=("premium_unaware", "sum"),
        ).reset_index()
        g["lr_aware"] = g.claim_amount / g.prem_aware
        g["lr_unaware"] = g.claim_amount / g.prem_unaware
        g.insert(0, "attribute", name)
        g = g.rename(columns={"_g": "group"})
        una_rows.append(g)
    una = pd.concat(una_rows, ignore_index=True)
    una.to_csv(TABLES / "table19_unaware_model.csv", index=False)
    print("\nUnaware model:\n", una.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Fairness summary
    # ------------------------------------------------------------------
    summary = []
    for name, tab in eodf.groupby("attribute"):
        summary.append({
            "attribute": name,
            "demographic_parity_gap": float(tab.selection_rate.max() - tab.selection_rate.min()),
            "tpr_gap": float(tab.tpr.max() - tab.tpr.min()),
            "fpr_gap": float(tab.fpr.max() - tab.fpr.min()),
        })
    for name, tab in prof.groupby("attribute"):
        summary_row = next(s for s in summary if s["attribute"] == name)
        summary_row["loss_ratio_range"] = float(tab.loss_ratio.max() - tab.loss_ratio.min())
        summary_row["dir_range"] = float(tab.dir.max() - tab.dir.min())
    fs = pd.DataFrame(summary)
    fs.to_csv(TABLES / "table20_fairness_summary.csv", index=False)
    print("\nFairness summary:\n", fs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
