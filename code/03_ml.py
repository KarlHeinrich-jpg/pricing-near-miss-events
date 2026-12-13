"""03_ml.py -- gradient boosting, CANN, SHAP, and ALE.

The frequency target is the claim rate (claims per policy-year).  Poisson
boosting is fitted with exposure weights, which is numerically equivalent to
a count model with a log-exposure offset.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, FIGURES, SEED, TABLES  # noqa: E402
from utils import (  # noqa: E402
    calibration_table, df_to_booktabs, gini, lift_table, mae, poisson_deviance, rmse,
)

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402

warnings.filterwarnings("ignore")

NUM_COLS = [
    "age_c", "insured_age_sq", "car_age", "female", "married", "credit_z",
    "urban", "years_noclaims", "log_miles", "avg_days_week", "weekend_share",
    "rush_share", "night_share", "pct_2hrs", "pct_3hrs", "pct_4hrs",
    "pct_mon", "pct_tue", "pct_wed", "pct_thr", "pct_fri", "pct_sat", "pct_sun",
    "nmi", "nmi_accel", "nmi_brake", "nmi_turn",
    "accel_rate", "brake_rate", "turn_rate",
    "accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity",
    "annual_pct_driven",
]
CAT_COLS = ["car_use", "territory_grp"]


def load():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    d["log_exposure"] = np.log(d["exposure_years"])
    for c in ["accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity"]:
        d[c] = d[c].fillna(0.0)
    d["car_use"] = pd.Categorical(
        d["car_use"], categories=["Private", "Commute", "Commercial", "Farmer"]
    )
    d["territory_grp"] = pd.Categorical(
        d["territory_grp"], categories=sorted(d["territory_grp"].astype(str).unique())
    )
    return d


def design(d):
    X = d[NUM_COLS + CAT_COLS].copy()
    rate = d["nb_claim"].to_numpy(float) / d["exposure_years"].to_numpy(float)
    return X, rate


def metrics(y_count, mu_count):
    y_count = np.asarray(y_count, float)
    mu_count = np.asarray(mu_count, float)
    return {
        "Deviance": poisson_deviance(y_count, mu_count),
        "RMSE": rmse(y_count, mu_count),
        "MAE": mae(y_count, mu_count),
        "Gini": gini(y_count, mu_count),
        "Lift10": lift_table(y_count, mu_count, 10).iloc[0]["lift"],
        "MeanPred": float(np.mean(mu_count)),
    }


# --------------------------------------------------------------------------
# LightGBM
# --------------------------------------------------------------------------
def tune_lgbm(Xtr, ytr, wtr, Xva, yva, wva):
    grid = [
        dict(num_leaves=31, learning_rate=0.05, min_child_samples=100,
             feature_fraction=0.8, bagging_fraction=0.8),
        dict(num_leaves=63, learning_rate=0.03, min_child_samples=200,
             feature_fraction=0.7, bagging_fraction=0.8),
        dict(num_leaves=15, learning_rate=0.05, min_child_samples=100,
             feature_fraction=0.8, bagging_fraction=0.8),
        dict(num_leaves=31, learning_rate=0.03, min_child_samples=300,
             feature_fraction=0.7, bagging_fraction=0.9),
    ]
    best, best_score = None, np.inf
    for i, p in enumerate(grid):
        model = lgb.LGBMRegressor(
            objective="poisson", n_estimators=2500, subsample=p["bagging_fraction"],
            colsample_bytree=p["feature_fraction"], num_leaves=p["num_leaves"],
            learning_rate=p["learning_rate"], min_child_samples=p["min_child_samples"],
            random_state=SEED, n_jobs=-1, verbosity=-1,
        )
        model.fit(
            Xtr, ytr, sample_weight=wtr,
            eval_set=[(Xva, yva)], eval_sample_weight=[wva],
            eval_metric="poisson",
            categorical_feature=CAT_COLS,
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        score = model.best_score_["valid_0"]["poisson"]
        print(f"  lgbm cfg {i}: valid poisson={score:.5f} (best_iter={model.best_iteration_})", flush=True)
        if score < best_score:
            best, best_score = model, score
    return best, best_score


def tune_xgb(Xtr, ytr, wtr, Xva, yva, wva):
    grid = [
        dict(max_depth=3, eta=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8),
        dict(max_depth=5, eta=0.03, min_child_weight=20, subsample=0.8, colsample_bytree=0.8),
        dict(max_depth=5, eta=0.05, min_child_weight=5, subsample=0.9, colsample_bytree=0.9),
    ]
    best, best_score = None, np.inf
    for i, p in enumerate(grid):
        model = xgb.XGBRegressor(
            objective="count:poisson", n_estimators=2500, tree_method="hist",
            random_state=SEED, n_jobs=-1, early_stopping_rounds=100, **p,
        )
        model.fit(Xtr, ytr, sample_weight=wtr,
                  eval_set=[(Xva, yva)], sample_weight_eval_set=[wva], verbose=False)
        score = model.best_score
        print(f"  xgb cfg {i}: valid poisson={score:.5f} (best_iter={model.best_iteration})", flush=True)
        if score < best_score:
            best, best_score = model, score
    return best, best_score


# --------------------------------------------------------------------------
# CANN
# --------------------------------------------------------------------------
def fit_cann(Xtr, ytr, wtr, Xva, yva, wva, epochs=200, seed=SEED):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    mu = Xtr.mean()
    sd = Xtr.std().replace(0, 1)
    Ztr = ((Xtr - mu) / sd).to_numpy(np.float32)
    Zva = ((Xva - mu) / sd).to_numpy(np.float32)

    class Net(nn.Module):
        def __init__(self, p):
            super().__init__()
            self.linear = nn.Linear(p, 1)
            self.net = nn.Sequential(
                nn.Linear(p, 64), nn.ReLU(), nn.Dropout(0.10),
                nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.linear(x) + self.net(x)

    model = Net(Ztr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(np.ascontiguousarray(Ztr, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(ytr, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(wtr, dtype=np.float32)),
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=2048, shuffle=True, drop_last=False)

    def dev(Z, y, w):
        model.eval()
        with torch.no_grad():
            logmu = model(torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32))).squeeze().numpy()
        logmu = np.clip(logmu, -12, 6)
        mu_ = np.exp(logmu)
        return poisson_deviance(y, mu_, w)

    best_state, best_dev, wait = None, np.inf, 0
    for ep in range(epochs):
        model.train()
        for xb, yb, wb in dl:
            opt.zero_grad()
            logmu = model(xb).squeeze()
            logmu = torch.clamp(logmu, -12, 6)
            loss = (wb * (torch.exp(logmu) - yb * logmu)).mean()
            loss.backward()
            opt.step()
        v = dev(Zva, yva, wva)
        if v < best_dev - 1e-6:
            best_dev, wait = v, 0
            best_state = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, (mu, sd), best_dev


def cann_predict(model, scaler, X):
    import torch
    mu, sd = scaler
    Z = ((X - mu) / sd).to_numpy(np.float32)
    with torch.no_grad():
        logmu = model(torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32))).squeeze().numpy()
    return np.exp(np.clip(logmu, -12, 6))


# --------------------------------------------------------------------------
# ALE
# --------------------------------------------------------------------------
def ale_1d(pred_log, X, feature, q=20):
    x = X[feature].to_numpy(float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    if len(edges) < 3:
        return np.array([x.mean()]), np.array([0.0])
    bins = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    diffs, centers = [], []
    for k in range(len(edges) - 1):
        m = bins == k
        if m.sum() == 0:
            continue
        XL = X.loc[m].copy()
        XR = X.loc[m].copy()
        XL[feature] = edges[k]
        XR[feature] = edges[k + 1]
        d = float(np.mean(pred_log(XR) - pred_log(XL)))
        diffs.append(d)
        centers.append((edges[k] + edges[k + 1]) / 2)
    ale = np.concatenate([[0.0], np.cumsum(diffs)])
    ale = ale - np.mean(ale)
    return edges, ale


def main():
    d = load()
    train, valid, test = d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]
    Xtr, rtr = design(train)
    Xva, rva = design(valid)
    Xte, rte = design(test)
    wtr = train["exposure_years"].to_numpy(float)
    wva = valid["exposure_years"].to_numpy(float)
    wte = test["exposure_years"].to_numpy(float)
    yte = test["nb_claim"].to_numpy(float)

    # --- LightGBM -------------------------------------------------------
    print("Tuning LightGBM ...")
    lgbm, lgbm_score = tune_lgbm(Xtr, rtr, wtr, Xva, rva, wva)
    f_lgbm = float(valid["nb_claim"].sum() / (lgbm.predict(Xva) * wva).sum())
    mu_lgbm = lgbm.predict(Xte) * wte * f_lgbm
    m_lgbm = metrics(yte, mu_lgbm)
    print(f"LightGBM calibration factor: {f_lgbm:.4f}")
    print("LightGBM:", {k: round(v, 4) for k, v in m_lgbm.items()})

    # --- XGBoost --------------------------------------------------------
    print("Tuning XGBoost ...")
    cols_ohe = pd.concat([Xtr[CAT_COLS], Xte[CAT_COLS]], axis=0)
    dummies = pd.get_dummies(cols_ohe, columns=CAT_COLS, drop_first=False)
    n_tr = len(Xtr)
    Xtr_x = pd.concat([Xtr[NUM_COLS].reset_index(drop=True),
                       dummies.iloc[:n_tr].reset_index(drop=True)], axis=1)
    Xte_x = pd.concat([Xte[NUM_COLS].reset_index(drop=True),
                       dummies.iloc[n_tr:].reset_index(drop=True)], axis=1)
    Xva_x = pd.concat([Xva[NUM_COLS].reset_index(drop=True),
                       pd.get_dummies(Xva[CAT_COLS], columns=CAT_COLS, drop_first=False)
                       .reindex(columns=dummies.columns, fill_value=0).reset_index(drop=True)], axis=1)
    Xtr_x = Xtr_x.reindex(columns=Xte_x.columns, fill_value=0)
    Xva_x = Xva_x.reindex(columns=Xte_x.columns, fill_value=0)
    xgbm, xgb_score = tune_xgb(Xtr_x, rtr, wtr, Xva_x, rva, wva)
    f_xgb = float(valid["nb_claim"].sum() / (xgbm.predict(Xva_x) * wva).sum())
    mu_xgb = xgbm.predict(Xte_x) * wte * f_xgb
    m_xgb = metrics(yte, mu_xgb)
    print(f"XGBoost calibration factor: {f_xgb:.4f}")
    print("XGBoost:", {k: round(v, 4) for k, v in m_xgb.items()})

    # --- CatBoost (optional) -------------------------------------------
    m_cat = None
    try:
        from catboost import CatBoostRegressor
        cat = CatBoostRegressor(
            loss_function="Poisson", iterations=2500, learning_rate=0.05,
            depth=6, l2_leaf_reg=5.0, random_seed=SEED, verbose=False,
            early_stopping_rounds=100,
        )
        cat.fit(Xtr, rtr, sample_weight=wtr, eval_set=(Xva, rva),
                use_best_model=True, cat_features=CAT_COLS)
        f_cat = float(valid["nb_claim"].sum() / (cat.predict(Xva) * wva).sum())
        mu_cat = cat.predict(Xte) * wte * f_cat
        m_cat = metrics(yte, mu_cat)
        print(f"CatBoost calibration factor: {f_cat:.4f}")
        print("CatBoost:", {k: round(v, 4) for k, v in m_cat.items()})
    except Exception as e:  # pragma: no cover
        print("CatBoost unavailable:", e)

    # --- CANN (optional; run separately to avoid OpenMP contention) -----
    m_cann = None
    try:
        if os.getenv("RUN_CANN", "0") != "1":
            raise RuntimeError("CANN disabled; run 03b_cann.py separately")
        Xtr_c = pd.get_dummies(Xtr, columns=CAT_COLS, drop_first=False)
        Xva_c = pd.get_dummies(Xva, columns=CAT_COLS, drop_first=False).reindex(
            columns=Xtr_c.columns, fill_value=0)
        Xte_c = pd.get_dummies(Xte, columns=CAT_COLS, drop_first=False).reindex(
            columns=Xtr_c.columns, fill_value=0)
        cann, scaler, cann_dev = fit_cann(Xtr_c, rtr, wtr, Xva_c, rva, wva)
        mu_cann = cann_predict(cann, scaler, Xte_c) * wte
        m_cann = metrics(yte, mu_cann)
        print("CANN:", {k: round(v, 4) for k, v in m_cann.items()})
    except Exception as e:  # pragma: no cover
        print("CANN unavailable:", e)
        mu_cann = None

    # --- Tweedie pure premium ------------------------------------------
    lgbm_tw = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.5, n_estimators=3000,
        learning_rate=0.03, num_leaves=31, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
        verbosity=-1,
    )
    ytr_tw = train["amt_claim"].to_numpy(float) / wtr
    yva_tw = valid["amt_claim"].to_numpy(float) / wva
    lgbm_tw.fit(Xtr, ytr_tw, sample_weight=wtr,
                eval_set=[(Xva, yva_tw)], eval_sample_weight=[wva],
                eval_metric="tweedie",
                categorical_feature=CAT_COLS,
                callbacks=[lgb.early_stopping(100, verbose=False)])
    yva_amt = valid["amt_claim"].to_numpy(float)
    f_tw = float(yva_amt.sum() / (lgbm_tw.predict(Xva) * wva).sum())
    mu_tw = lgbm_tw.predict(Xte) * wte * f_tw
    m_tw = metrics(yte, mu_tw)
    m_tw["Gini"] = gini(test["amt_claim"].to_numpy(float), mu_tw)
    print("Tweedie LGBM (amount Gini):", {k: round(v, 4) for k, v in m_tw.items()})

    # --- model comparison ----------------------------------------------
    rows = []
    glm = pd.read_csv(TABLES / "table03_frequency_metrics.csv")
    main_glm = glm[(glm.Model == "Poisson") & (glm.Features == "Traditional + context + NMI")].iloc[0]
    rows.append({"Model": "Poisson GLM", "Deviance": main_glm.Deviance,
                 "RMSE": main_glm.RMSE, "MAE": main_glm.MAE,
                 "Gini": main_glm.Gini, "Lift10": main_glm.Lift10})
    for name, m in [("LightGBM", m_lgbm), ("XGBoost", m_xgb),
                    ("CatBoost", m_cat), ("CANN", m_cann)]:
        if m is not None:
            rows.append({"Model": name, **{k: m[k] for k in
                         ["Deviance", "RMSE", "MAE", "Gini", "Lift10"]}})
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLES / "table07_model_comparison.csv", index=False)
    comp_tex = df_to_booktabs(
        comp.round(4), "Frequency model comparison: GLM versus machine learning.",
        "tab:model_comparison",
        notes="All models are evaluated on the same 15,000-policy test sample.",
    )
    (TABLES / "table07_model_comparison.tex").write_text(comp_tex)

    # --- save predictions ----------------------------------------------
    out = test[["row_id", "nb_claim", "amt_claim", "exposure_years", "nmi",
                "nmi_brake", "nmi_accel", "nmi_turn", "insured_age", "female",
                "urban", "car_use", "credit_z", "high_brake"]].copy()
    out["mu_lgbm"] = mu_lgbm
    out["mu_xgb"] = mu_xgb
    out["mu_tweedie"] = mu_tw
    if m_cat is not None:
        out["mu_cat"] = mu_cat
    if m_cann is not None:
        out["mu_cann"] = mu_cann
    out.to_csv(DATA_PROC / "test_predictions_ml.csv", index=False)

    cal = calibration_table(yte, mu_lgbm, 10)
    cal.to_csv(TABLES / "lgbm_calibration.csv", index=False)

    # --- SHAP -----------------------------------------------------------
    import shap
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xte), size=min(6000, len(Xte)), replace=False)
    Xs = Xte.iloc[idx].copy()
    explainer = shap.TreeExplainer(lgbm)
    sv = explainer.shap_values(Xs)
    if isinstance(sv, list):
        sv = sv[0]
    np.save(DATA_PROC / "shap_values.npy", sv)
    Xs.to_parquet(DATA_PROC / "shap_X.parquet", index=False)
    # gain importance
    imp = pd.DataFrame({
        "feature": lgbm.feature_name_,
        "gain": lgbm.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    imp.to_csv(TABLES / "lgbm_gain_importance.csv", index=False)
    pd.DataFrame({
        "feature": Xs.columns,
        "mean_abs_shap": np.abs(sv).mean(0),
    }).sort_values("mean_abs_shap", ascending=False).to_csv(
        TABLES / "lgbm_shap_importance.csv", index=False)

    # --- ALE with bootstrap --------------------------------------------
    def pred_log_lgbm(df):
        return lgbm.predict(df, raw_score=True)

    ale_rows = []
    features = ["nmi", "nmi_brake", "log_miles", "night_share", "credit_z", "age_c"]
    for f in features:
        gx, ale = ale_1d(pred_log_lgbm, Xte, f, q=20)
        boots = []
        for b in range(30):
            bidx = rng.integers(0, len(Xte), len(Xte))
            Xb = Xte.iloc[bidx].reset_index(drop=True)
            gxb, ab = ale_1d(pred_log_lgbm, Xb, f, q=20)
            boots.append(ab if len(gxb) == len(gx) else np.interp(gx, gxb, ab))
        lo, hi = np.percentile(np.vstack(boots), [2.5, 97.5], axis=0)
        for j in range(len(gx)):
            ale_rows.append({"feature": f, "x": gx[j], "ale": ale[j],
                             "lo": lo[j], "hi": hi[j]})
    pd.DataFrame(ale_rows).to_csv(TABLES / "lgbm_ale.csv", index=False)

    meta = {
        "lgbm_best_score": float(lgbm_score),
        "lgbm_best_iter": int(lgbm.best_iteration_),
        "xgb_best_score": float(xgb_score),
        "xgb_best_iter": int(xgbm.best_iteration) if hasattr(xgbm, "best_iteration") else None,
        "cann_best_dev": float(cann_dev) if m_cann is not None else None,
        "calibration_lgbm": f_lgbm,
        "calibration_xgb": f_xgb,
        "calibration_cat": f_cat if m_cat is not None else None,
        "calibration_tweedie": f_tw,
        "n_train": int(len(train)),
    }
    with open(DATA_PROC / "ml_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("\nModel comparison:\n", comp.round(4).to_string(index=False))
    print("\nSaved SHAP, ALE, predictions.")


if __name__ == "__main__":
    main()
