"""03b_cann.py -- Combined Actuarial Neural Network (CANN) benchmark.

Runs in a separate process with one OpenMP thread to avoid contention with
LightGBM.  The model is mu_i = exposure_i * exp(x_i'b + NN(x_i)).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, SEED, TABLES  # noqa: E402
from utils import gini, lift_table, mae, poisson_deviance, rmse  # noqa: E402

import torch
import torch.nn as nn

torch.set_num_threads(1)
torch.manual_seed(SEED)
np.random.seed(SEED)

NUM = ["age_c", "insured_age_sq", "car_age", "female", "married", "credit_z",
       "urban", "years_noclaims", "log_miles", "avg_days_week", "weekend_share",
       "rush_share", "night_share", "nmi", "nmi_accel", "nmi_brake",
       "nmi_turn", "accel_rate", "brake_rate", "turn_rate",
       "accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity",
       "pct_2hrs", "pct_3hrs", "pct_4hrs", "annual_pct_driven"]
CAT = ["car_use", "territory_grp"]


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


def main():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    for c in ["accel_mean_intensity", "brake_mean_intensity", "turn_mean_intensity"]:
        d[c] = d[c].fillna(0.0)
    d["car_use"] = pd.Categorical(d["car_use"],
                                 categories=["Private", "Commute", "Commercial", "Farmer"])
    d["territory_grp"] = pd.Categorical(d["territory_grp"],
                                       categories=sorted(d["territory_grp"].astype(str).unique()))
    tr, va, te = d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]
    X = pd.get_dummies(d[NUM + CAT], columns=CAT, drop_first=False, dtype=float)
    Xtr = X.loc[tr.index].to_numpy(np.float32)
    Xva = X.loc[va.index].to_numpy(np.float32)
    Xte = X.loc[te.index].to_numpy(np.float32)

    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd

    wtr = tr["exposure_years"].to_numpy(np.float32)
    wva = va["exposure_years"].to_numpy(np.float32)
    wte = te["exposure_years"].to_numpy(np.float32)
    ytr = (tr["nb_claim"].to_numpy(float) / wtr).astype(np.float32)
    yva = (va["nb_claim"].to_numpy(float) / wva).astype(np.float32)
    yte = te["nb_claim"].to_numpy(float)

    model = Net(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(Xtr), torch.from_numpy(ytr), torch.from_numpy(wtr))
    dl = torch.utils.data.DataLoader(ds, batch_size=4096, shuffle=True)

    def predict(Z):
        model.eval()
        with torch.no_grad():
            return np.exp(np.clip(model(torch.from_numpy(Z)).squeeze().numpy(), -12, 6))

    def dev(Z, y, w):
        return poisson_deviance(y, predict(Z), w)

    best, best_dev, wait = None, np.inf, 0
    for ep in range(120):
        model.train()
        for xb, yb, wb in dl:
            opt.zero_grad()
            logmu = torch.clamp(model(xb).squeeze(), -12, 6)
            loss = (wb * (torch.exp(logmu) - yb * logmu)).mean()
            loss.backward()
            opt.step()
        v = dev(Xva, yva, wva)
        if v < best_dev - 1e-6:
            best_dev, wait = v, 0
            best = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 15:
                break
    model.load_state_dict(best)
    pred_rate = predict(Xte)
    factor = float(va["nb_claim"].sum() / (predict(Xva) * wva).sum())
    mu_test = pred_rate * wte * factor
    out = {
        "Model": "CANN",
        "Deviance": poisson_deviance(yte, mu_test),
        "RMSE": rmse(yte, mu_test),
        "MAE": mae(yte, mu_test),
        "Gini": gini(yte, mu_test),
        "Lift10": float(lift_table(yte, mu_test, 10).iloc[0]["lift"]),
        "Calibration": factor,
        "Epochs": ep + 1,
        "ValidDeviance": best_dev,
    }
    pd.DataFrame([out]).to_csv(TABLES / "table07b_cann.csv", index=False)
    np.save(DATA_PROC / "cann_test_rate.npy", pred_rate)
    pd.DataFrame({"row_id": te["row_id"].to_numpy(), "mu_cann": mu_test}).to_csv(
        DATA_PROC / "test_predictions_cann.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
