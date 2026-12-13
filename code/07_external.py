"""07_external.py -- real-data external validation on fretelematic (France).

fretelematic is a small real telematics portfolio (n = 1,177) with a binary
claim indicator.  It is used only to check the sign and significance of the
behaviour-claim association, not to re-estimate the main model.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_RAW, TABLES  # noqa: E402
from utils import df_to_booktabs  # noqa: E402

import rdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")


def load():
    df = rdata.read_rda(DATA_RAW / "fretelematic.rda")["fretelematic"].copy()
    df.columns = [c.lower() for c in df.columns]
    df["claim"] = (df["claim"].astype(str) == "yes").astype(int)
    df["night_share"] = df["total_night_time"] / df["total_time"].clip(lower=1)
    df["log_dist"] = np.log(df["total_distance"].clip(lower=1))
    df["log_time"] = np.log(df["total_time"].clip(lower=1))
    for c in ["braking_score", "acceleration_score", "corner_score", "drive_score"]:
        df[c + "_10"] = df[c] / 10.0
    df["near_miss"] = (
        (df["braking_score"] - df["braking_score"].mean()) / df["braking_score"].std()
        + (df["acceleration_score"] - df["acceleration_score"].mean()) / df["acceleration_score"].std()
        + (df["corner_score"] - df["corner_score"].mean()) / df["corner_score"].std()
    ) / 3.0
    return df


def cv_auc(df, cols):
    X = df[cols].to_numpy(float)
    y = df["claim"].to_numpy(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=20240613)
    aucs = []
    for tr, te in cv.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000)
        clf.fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    df = load()
    print(df.shape, "claim rate", df.claim.mean())

    m0 = smf.logit(
        "claim ~ insured_age + C(insured_gender) + log_dist + log_time", data=df
    ).fit(cov_type="HC1", disp=0)
    m1 = smf.logit(
        "claim ~ insured_age + C(insured_gender) + log_dist + log_time + "
        "braking_score_10 + acceleration_score_10 + corner_score_10 + night_share",
        data=df,
    ).fit(cov_type="HC1", disp=0)
    m2 = smf.logit(
        "claim ~ insured_age + C(insured_gender) + log_dist + log_time + "
        "braking_score_10 + acceleration_score_10 + corner_score_10 + "
        "night_share + drive_score_10",
        data=df,
    ).fit(cov_type="HC1", disp=0)
    m3 = smf.logit(
        "claim ~ insured_age + C(insured_gender) + log_dist + log_time + near_miss",
        data=df,
    ).fit(cov_type="HC1", disp=0)

    rows = []
    for name, model in [("Traditional only", m0), ("Traditional + telematics", m1),
                        ("+ overall driving score", m2), ("+ near-miss composite", m3)]:
        rows.append({
            "Model": name, "AIC": model.aic,
            "PseudoR2": model.prsquared,
            "AUC_in_sample": roc_auc_score(df.claim, model.predict(df)),
        })
    fit = pd.DataFrame(rows)
    # LR tests
    lr1 = 2 * (m1.llf - m0.llf)
    lr2 = 2 * (m2.llf - m1.llf)
    fit["LR_vs_previous"] = [np.nan, lr1, lr2, np.nan]
    fit["LR_p"] = [np.nan, 1 - chi2.cdf(lr1, 4),
                   1 - chi2.cdf(lr2, 1), np.nan]
    fit.to_csv(TABLES / "table21_external_fit.csv", index=False)
    print(fit.round(3).to_string(index=False))

    # Cross-validated AUC
    base_cols = ["insured_age", "log_dist", "log_time"]
    tele_cols = base_cols + ["braking_score_10", "acceleration_score_10",
                             "corner_score_10", "night_share"]
    near_cols = base_cols + ["near_miss"]
    # gender is categorical; add a dummy
    df["male"] = (df["insured_gender"].astype(str) == "M").astype(int)
    base_cols = base_cols + ["male"]
    tele_cols = tele_cols + ["male"]
    near_cols = near_cols + ["male"]
    auc0, sd0 = cv_auc(df, base_cols)
    auc1, sd1 = cv_auc(df, tele_cols)
    auc2, sd2 = cv_auc(df, near_cols)
    aucs = pd.DataFrame([
        {"feature_set": "Traditional", "cv_auc": auc0, "sd": sd0},
        {"feature_set": "Traditional + telematics", "cv_auc": auc1, "sd": sd1},
        {"feature_set": "Traditional + near-miss composite", "cv_auc": auc2, "sd": sd2},
    ])
    aucs.to_csv(TABLES / "table22_external_auc.csv", index=False)
    print(aucs.round(3).to_string(index=False))

    # Coefficient table (m1)
    ci = m1.conf_int()
    coef = pd.DataFrame({
        "Term": m1.params.index, "Coef": m1.params.values, "SE": m1.bse.values,
        "OR": np.exp(m1.params.values), "CI_low": np.exp(ci[0].values),
        "CI_high": np.exp(ci[1].values), "p": m1.pvalues.values,
    })
    coef["Signif"] = np.where(coef.p < 0.001, "***",
                       np.where(coef.p < 0.01, "**",
                         np.where(coef.p < 0.05, "*", "")))
    coef.to_csv(TABLES / "table23_external_coefficients.csv", index=False)
    print(coef.round(3).to_string(index=False))

    tex = df_to_booktabs(
        coef[["Term", "OR", "CI_low", "CI_high", "p", "Signif"]].round(3),
        "Real-data external validation: logistic claim model (France, n = 1,177).",
        "tab:external_coef",
        notes="Heteroskedasticity-robust standard errors. Scores are scaled per 10 points.",
    )
    (TABLES / "table23_external_coefficients.tex").write_text(tex)


if __name__ == "__main__":
    main()
