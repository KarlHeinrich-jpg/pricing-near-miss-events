"""03c_interpret.py -- compact interpretable boosting model + SHAP/ALE.

The full ML model contains many correlated event-rate features; SHAP then
splits credit across them.  This compact model uses the same feature blocks as
the GLM (traditional + driving context + NMI) so that the attribution of the
near-miss index is unambiguous.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import gini, poisson_deviance  # noqa: E402

import lightgbm as lgb  # noqa: E402
import shap  # noqa: E402

NUM = ["age_c", "insured_age_sq", "car_age", "female", "married", "credit_z",
       "urban", "years_noclaims", "log_miles", "avg_days_week", "weekend_share",
       "rush_share", "night_share", "nmi"]
CAT = ["car_use", "territory_grp"]


def ale_1d(pred_log, X, feature, q=20):
    x = X[feature].to_numpy(float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    bins = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    diffs = []
    for k in range(len(edges) - 1):
        m = bins == k
        if m.sum() == 0:
            diffs.append(0.0)
            continue
        XL = X.loc[m].copy()
        XR = X.loc[m].copy()
        XL[feature] = edges[k]
        XR[feature] = edges[k + 1]
        diffs.append(float(np.mean(pred_log(XR) - pred_log(XL))))
    ale = np.concatenate([[0.0], np.cumsum(diffs)])
    return edges, ale - np.mean(ale)


def main():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    for c in ["accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity"]:
        d[c] = d[c].fillna(0.0)
    d["car_use"] = pd.Categorical(d["car_use"],
                                 categories=["Private", "Commute", "Commercial", "Farmer"])
    d["territory_grp"] = pd.Categorical(d["territory_grp"],
                                       categories=sorted(d["territory_grp"].astype(str).unique()))
    tr, va, te = d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]
    Xtr, Xva, Xte = tr[NUM + CAT], va[NUM + CAT], te[NUM + CAT]
    rate = lambda x: (x["nb_claim"].to_numpy(float) / x["exposure_years"].to_numpy(float))
    w = lambda x: x["exposure_years"].to_numpy(float)

    model = lgb.LGBMRegressor(
        objective="poisson", n_estimators=2000, learning_rate=0.03,
        num_leaves=31, min_child_samples=200, feature_fraction=0.8,
        bagging_fraction=0.8, random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    model.fit(Xtr, rate(tr), sample_weight=w(tr),
              eval_set=[(Xva, rate(va))], eval_sample_weight=[w(va)],
              categorical_feature=CAT,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    mu = model.predict(Xte) * w(te)
    factor = va["nb_claim"].sum() / (model.predict(Xva) * w(va)).sum()
    mu *= factor
    y = te["nb_claim"].to_numpy(float)
    print(f"compact LGBM: dev={poisson_deviance(y, mu):.4f}, gini={gini(y, mu):.4f}, "
          f"cal={factor:.3f}, iter={model.best_iteration_}")

    imp = pd.DataFrame({
        "feature": model.feature_name_,
        "gain": model.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    imp.to_csv(TABLES / "lgbm_compact_gain.csv", index=False)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xte), size=min(6000, len(Xte)), replace=False)
    Xs = Xte.iloc[idx].copy()
    sv = shap.TreeExplainer(model).shap_values(Xs)
    if isinstance(sv, list):
        sv = sv[0]
    np.save(DATA_PROC / "shap_compact_values.npy", sv)
    Xs.to_parquet(DATA_PROC / "shap_compact_X.parquet", index=False)
    sh = pd.DataFrame({
        "feature": Xs.columns, "mean_abs_shap": np.abs(sv).mean(0),
    }).sort_values("mean_abs_shap", ascending=False)
    sh.to_csv(TABLES / "lgbm_compact_shap_importance.csv", index=False)
    print(sh.head(10).round(4).to_string(index=False))

    pred_log = lambda df: model.predict(df, raw_score=True)
    rows = []
    for f in ["nmi", "log_miles", "credit_z", "weekend_share"]:
        gx, ale = ale_1d(pred_log, Xte, f, q=20)
        boots = []
        for _ in range(30):
            b = rng.integers(0, len(Xte), len(Xte))
            Xb = Xte.iloc[b].reset_index(drop=True)
            gxb, ab = ale_1d(pred_log, Xb, f, q=20)
            boots.append(ab if len(gxb) == len(gx) else np.interp(gx, gxb, ab))
        lo, hi = np.percentile(np.vstack(boots), [2.5, 97.5], axis=0)
        for j in range(len(gx)):
            rows.append({"feature": f, "x": gx[j], "ale": ale[j],
                         "lo": lo[j], "hi": hi[j]})
    pd.DataFrame(rows).to_csv(TABLES / "lgbm_compact_ale.csv", index=False)
    print("Saved compact SHAP and ALE.")


if __name__ == "__main__":
    main()
