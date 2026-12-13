"""02_glm.py -- frequency-severity GLMs and incremental value of telematics.

Models
------
Frequency : Poisson (main), NB2, ZIP
Severity  : Gamma GLM on positive average claim amounts (weighted by claim count)
Two-part  : logit for positive payment + Gamma severity
Pure prem : frequency x P(positive) x severity
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import (  # noqa: E402
    calibration_table, df_to_booktabs, gini, lift_table, mae, poisson_deviance, rmse,
)

warnings.filterwarnings("ignore")

REF = {
    "car_use": "C(car_use, Treatment(reference='Private'))",
    "insured_sex": "female",
    "marital": "married",
    "region": "urban",
}
T = ("age_c + insured_age_sq + car_age + female + married + "
     "C(car_use, Treatment(reference='Private')) + credit_z + urban + "
     "years_noclaims + C(territory_grp)")
E = "log_miles + avg_days_week + weekend_share + rush_share + night_share"
N = "nmi"
NC = "nmi_accel + nmi_brake + nmi_turn"
SPECS = {
    "Traditional": T,
    "Traditional + telematics context": T + " + " + E,
    "Traditional + context + NMI": T + " + " + E + " + " + N,
    "Traditional + context + NMI components": T + " + " + E + " + " + NC,
}
MAIN = "Traditional + context + NMI"


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    d["log_exposure"] = np.log(d["exposure_years"])
    # Keep the full category set so that small subgroups (e.g. rare
    # territories among claimants) do not silently drop design columns.
    d["car_use"] = pd.Categorical(
        d["car_use"], categories=["Private", "Commute", "Commercial", "Farmer"]
    )
    d["territory_grp"] = pd.Categorical(
        d["territory_grp"], categories=sorted(d["territory_grp"].unique())
    )
    return d


def fit_poisson(formula, data):
    return smf.glm(formula, data=data, family=sm.families.Poisson(),
                   offset=data["log_exposure"]).fit()


def predict_glm(res, data, offset=True):
    if offset:
        return res.predict(data, offset=data["log_exposure"])
    return res.predict(data)


def eval_freq(y, mu):
    return {
        "Deviance": poisson_deviance(y, mu),
        "RMSE": rmse(y, mu),
        "MAE": mae(y, mu),
        "Gini": gini(y, mu),
        "Lift10": lift_table(y, mu, 10).iloc[0]["lift"],
        "MeanPred": float(np.mean(mu)),
        "MeanObs": float(np.mean(y)),
    }


def main():
    d = load()
    train, valid, test = d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]
    ytr, yte = train["nb_claim"].to_numpy(float), test["nb_claim"].to_numpy(float)
    exp_te = test["exposure_years"].to_numpy(float)

    # ------------------------------------------------------------------
    # Frequency models
    # ------------------------------------------------------------------
    rows, fits, preds = [], {}, {}
    for name, rhs in SPECS.items():
        res = fit_poisson("nb_claim ~ " + rhs, train)
        mu = predict_glm(res, test)
        preds[name] = mu
        fits[name] = res
        m = eval_freq(yte, mu)
        m.update({"Model": "Poisson", "Features": name, "AIC": res.aic,
                  "Params": len(res.params)})
        rows.append(m)
        print(f"Poisson {name}: dev={m['Deviance']:.3f} gini={m['Gini']:.4f}")

    # NB2 MLE is numerically unstable here because the variance parameter
    # converges to the Poisson boundary. Estimate overdispersion by moments
    # and test it formally instead of reporting a degenerate MLE.
    ytr_f = train["nb_claim"].to_numpy(float)
    yte_f = test["nb_claim"].to_numpy(float)
    mu_pois_tr = fits[MAIN].predict(train, offset=train["log_exposure"])
    mu_pois_tr = np.asarray(mu_pois_tr, float)
    num = float(np.sum(mu_pois_tr ** 2 * ((ytr_f - mu_pois_tr) ** 2 - ytr_f)))
    den = float(np.sum(mu_pois_tr ** 4))
    alpha_mom = max(num / den, 0.0)
    aux = (ytr_f - mu_pois_tr) ** 2 - mu_pois_tr
    disp_test = sm.OLS(aux, sm.add_constant(mu_pois_tr)).fit()
    disp_p = float(disp_test.pvalues[1])

    # ZIP with constant inflation probability
    yv, Xv = dmatrices("nb_claim ~ " + SPECS[MAIN], data=train, return_type="dataframe")
    zip_res = sm.ZeroInflatedPoisson(
        np.asarray(yv, float).ravel(), np.asarray(Xv, float),
        exog_infl=np.ones((len(train), 1)),
        offset=train["log_exposure"].to_numpy(float),
    ).fit(maxiter=400, disp=0, method="bfgs")
    yv_te, Xv_te = dmatrices("nb_claim ~ " + SPECS[MAIN], data=test, return_type="dataframe")
    mu_zip = zip_res.predict(np.asarray(Xv_te, float),
                             exog_infl=np.ones((len(test), 1)),
                             offset=test["log_exposure"].to_numpy(float))
    m = eval_freq(yte, mu_zip)
    m.update({"Model": "ZIP", "Features": MAIN, "AIC": zip_res.aic,
              "Params": len(zip_res.params)})
    rows.append(m)
    print(f"ZIP AIC={zip_res.aic:.1f}; MOM alpha={alpha_mom:.2e}; dispersion p={disp_p:.3f}")

    diag = pd.DataFrame([{
        "alpha_mom": alpha_mom,
        "dispersion_test_p": disp_p,
        "poisson_aic": fits[MAIN].aic,
        "zip_aic": zip_res.aic,
        "n_zero": int((ytr_f == 0).sum()),
        "share_zero": float((ytr_f == 0).mean()),
    }])
    diag.to_csv(TABLES / "glm_diagnostics.csv", index=False)

    freq_metrics = pd.DataFrame(rows)[
        ["Model", "Features", "Deviance", "RMSE", "MAE", "Gini", "Lift10", "AIC", "Params"]
    ]
    freq_metrics.to_csv(TABLES / "table03_frequency_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # Coefficient table for the main Poisson model
    # ------------------------------------------------------------------
    res = fits[MAIN]
    ci = res.conf_int()
    coef = pd.DataFrame({
        "Term": res.params.index,
        "Coef": res.params.values,
        "SE": res.bse.values,
        "IRR": np.exp(res.params.values),
        "CI_low": np.exp(ci[0].values),
        "CI_high": np.exp(ci[1].values),
        "p": res.pvalues.values,
    })
    coef["Signif"] = np.where(coef.p < 0.001, "***",
                       np.where(coef.p < 0.01, "**",
                         np.where(coef.p < 0.05, "*", "")))
    coef.to_csv(TABLES / "table04_frequency_coefficients.csv", index=False)

    # ------------------------------------------------------------------
    # Severity (positive paid claims only)
    # ------------------------------------------------------------------
    sev = train[(train.nb_claim > 0) & (train.amt_claim > 0)].copy()
    sev_te = test[(test.nb_claim > 0) & (test.amt_claim > 0)].copy()
    sev_rows, sev_fits = [], {}
    for name in ["Traditional", "Traditional + telematics context", MAIN]:
        # Territory dummies are omitted from severity: ~3.9k paid claims are
        # too few for 54 territory effects, and rare levels are unobserved.
        rhs = SPECS[name].replace(" + C(territory_grp)", "")
        mod = smf.glm("avg_sev ~ " + rhs, data=sev,
                      family=sm.families.Gamma(link=sm.families.links.Log()),
                      freq_weights=sev["nb_claim"])
        res_s = mod.fit()
        sev_fits[name] = res_s
        pred = res_s.predict(sev_te)
        y = sev_te["amt_claim"].to_numpy(float) / sev_te["nb_claim"].to_numpy(float)
        w = sev_te["nb_claim"].to_numpy(float)
        gamma_dev = float(np.sum(w * ((y - pred) ** 2 / pred ** 2)) / np.sum(w))
        sev_rows.append({
            "Model": "Gamma GLM", "Features": name,
            "GammaDeviance": gamma_dev,
            "RMSE": float(np.sqrt(np.average((y - pred) ** 2, weights=w))),
            "MAE": float(np.average(np.abs(y - pred), weights=w)),
            "MeanObs": float(np.average(y, weights=w)),
            "MeanPred": float(np.average(pred, weights=w)),
            "AIC": res_s.aic,
        })
        print(f"Severity {name}: dev={gamma_dev:.3f}")

    # Two-part positive-payment model. Territory dummies are dropped here:
    # with only ~3.9k claimants they produce quasi-separation.
    pos_rhs = ("age_c + insured_age_sq + car_age + female + married + "
               "C(car_use, Treatment(reference='Private')) + credit_z + urban + "
               "years_noclaims + " + E + " + " + N)
    pos_mod = smf.logit("positive_sev ~ " + pos_rhs, data=sev).fit(disp=0)
    sev["p_pos"] = pos_mod.predict(sev)
    from sklearn.metrics import roc_auc_score
    auc_pos = roc_auc_score(sev["positive_sev"], sev["p_pos"])

    # Predict severity and positive probability for every test policy
    sev_main = sev_fits[MAIN]
    sev_all = sev_main.predict(test)
    p_pos_all = pos_mod.predict(test)
    mu_main = preds[MAIN]
    pure_prem = mu_main * p_pos_all * sev_all
    pure_metrics = {
        "Model": "Two-part pure premium", "Features": MAIN,
        "Gini": gini(test["amt_claim"], pure_prem),
        "RMSE": rmse(test["amt_claim"], pure_prem),
        "MAE": mae(test["amt_claim"], pure_prem),
        "LossRatio": float(test["amt_claim"].sum() / pure_prem.sum()),
    }
    print("Pure premium:", pure_metrics)

    sev_metrics = pd.DataFrame(sev_rows)
    sev_metrics.to_csv(TABLES / "table05_severity_metrics.csv", index=False)
    pd.DataFrame([pure_metrics]).to_csv(TABLES / "table06_pure_premium.csv", index=False)
    pd.DataFrame([{"AUC_positive_payment": auc_pos}]).to_csv(
        TABLES / "metrics_positive_payment.csv", index=False)

    # ------------------------------------------------------------------
    # Repeated splits: is the incremental value stable?
    # ------------------------------------------------------------------
    from sklearn.model_selection import train_test_split
    rep_rows = []
    for seed in range(10):
        tr_idx, te_idx = train_test_split(
            np.arange(len(d)), test_size=0.30, random_state=SEED + seed,
            stratify=d["nb_claim"].clip(upper=2),
        )
        tr_s, te_s = d.iloc[tr_idx].copy(), d.iloc[te_idx].copy()
        for name, rhs in SPECS.items():
            r = fit_poisson("nb_claim ~ " + rhs, tr_s)
            mu = r.predict(te_s, offset=te_s["log_exposure"])
            rep_rows.append({
                "seed": seed, "features": name,
                "deviance": poisson_deviance(te_s["nb_claim"], mu),
                "gini": gini(te_s["nb_claim"], mu),
            })
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(TABLES / "glm_repeated_splits.csv", index=False)
    rep_summary = rep.groupby("features").agg(
        deviance_mean=("deviance", "mean"), deviance_sd=("deviance", "std"),
        gini_mean=("gini", "mean"), gini_sd=("gini", "std"),
    ).reset_index()
    # Paired tests
    tests = []
    base = "Traditional"
    for name in list(SPECS)[1:]:
        a = rep[rep.features == name].sort_values("seed")["gini"].to_numpy()
        b = rep[rep.features == base].sort_values("seed")["gini"].to_numpy()
        stat, p = stats.wilcoxon(a, b)
        tests.append({"comparison": f"{name} vs {base}", "stat": stat, "p": p,
                      "mean_diff_gini": float(np.mean(a - b))})
    pd.DataFrame(tests).to_csv(TABLES / "glm_paired_tests.csv", index=False)

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------
    out = test[["row_id", "nb_claim", "amt_claim", "exposure_years", "total_miles",
                "nmi", "nmi_accel", "nmi_brake", "nmi_turn",
                "insured_age", "female", "urban", "car_use", "credit_z",
                "territory_grp", "high_brake"]].copy()
    for name, mu in preds.items():
        out["mu_" + str(list(SPECS).index(name))] = mu
    out["mu_main"] = mu_main
    out["sev_main"] = sev_all
    out["p_pos"] = p_pos_all
    out["pure_premium"] = pure_prem
    out.to_csv(DATA_PROC / "test_predictions_glm.csv", index=False)

    # Calibration of main model
    cal = calibration_table(yte, mu_main, 10)
    cal.to_csv(TABLES / "glm_calibration_main.csv", index=False)
    lift = lift_table(yte, mu_main, 10)
    lift.to_csv(TABLES / "glm_lift_main.csv", index=False)

    # LaTeX metrics table
    latex = freq_metrics.copy()
    latex["Deviance"] = latex["Deviance"].round(3)
    latex["Gini"] = latex["Gini"].round(4)
    latex["Lift10"] = latex["Lift10"].round(2)
    latex["AIC"] = latex["AIC"].round(1)
    tex = df_to_booktabs(
        latex, "Frequency model comparison on the test sample.",
        "tab:freq_metrics",
        notes="Poisson models use a log-exposure offset. NMI is standardised on the training sample.",
    )
    (TABLES / "table03_frequency_metrics.tex").write_text(tex)

    coef_out = coef.copy()
    for c in ["Coef", "SE", "IRR", "CI_low", "CI_high"]:
        coef_out[c] = coef_out[c].round(3)
    coef_out["p"] = coef_out["p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    tex = df_to_booktabs(
        coef_out[["Term", "Coef", "SE", "IRR", "CI_low", "CI_high", "p", "Signif"]],
        "Poisson frequency model with traditional, telematics, and near-miss variables.",
        "tab:freq_coef",
    )
    (TABLES / "table04_frequency_coefficients.tex").write_text(tex)

    print("\nRepeated-split summary:\n", rep_summary.round(4).to_string(index=False))
    print("\nPaired tests:\n", pd.DataFrame(tests).round(4).to_string(index=False))
    print("\nSaved metrics and predictions.")


if __name__ == "__main__":
    main()
