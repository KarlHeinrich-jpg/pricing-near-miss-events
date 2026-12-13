"""Shared metrics, tables, and plotting helpers."""
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def poisson_deviance(y: np.ndarray, mu: np.ndarray, weight: Optional[np.ndarray] = None) -> float:
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-10, None)
    w = np.ones_like(y) if weight is None else np.asarray(weight, float)
    term = np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu)
    return float(2.0 * np.sum(w * term) / np.sum(w))


def rmse(y: np.ndarray, mu: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(mu, float)) ** 2)))


def mae(y: np.ndarray, mu: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(mu, float))))


def gini(y: np.ndarray, pred: np.ndarray, weight: Optional[np.ndarray] = None) -> float:
    """Normalised Gini index of the Lorenz curve (prediction order)."""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    w = np.ones_like(y) if weight is None else np.asarray(weight, float)
    order = np.argsort(pred, kind="mergesort")
    y, w = y[order], w[order]
    cum_y = np.cumsum(y * w)
    cum_w = np.cumsum(w)
    if cum_y[-1] <= 0:
        return np.nan
    lorenz = np.concatenate([[0.0], cum_y / cum_y[-1]])
    x = np.concatenate([[0.0], cum_w / cum_w[-1]])
    auc = np.trapz(lorenz, x)
    return float(1.0 - 2.0 * auc)


def gini_ci(y, pred, n_boot=200, seed=1):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(gini(np.asarray(y)[idx], np.asarray(pred)[idx]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def lift_table(y, pred, q=10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "pred": np.asarray(pred, float)})
    df["decile"] = pd.qcut(df["pred"].rank(method="first", ascending=False), q, labels=False) + 1
    overall = df["y"].mean()
    out = df.groupby("decile").agg(
        n=("y", "size"), claims=("y", "sum"), mean_claims=("y", "mean"),
        mean_pred=("pred", "mean"),
    ).reset_index()
    out["lift"] = out["mean_claims"] / overall
    out["cum_share_claims"] = out["claims"].cumsum() / out["claims"].sum()
    out["cum_share_policies"] = out["n"].cumsum() / out["n"].sum()
    return out


def calibration_table(y, pred, q=10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "pred": np.asarray(pred, float)})
    df["decile"] = pd.qcut(df["pred"].rank(method="first"), q, labels=False) + 1
    out = df.groupby("decile").agg(
        n=("y", "size"), observed=("y", "mean"), predicted=("pred", "mean"),
    ).reset_index()
    out["se"] = np.sqrt(out["observed"] / out["n"])
    out["ci_lo"] = out["observed"] - 1.96 * out["se"]
    out["ci_hi"] = out["observed"] + 1.96 * out["se"]
    return out


def summary_metrics(y, pred, exposure=None) -> Dict[str, float]:
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    out = {
        "deviance": poisson_deviance(y, pred * exposure if exposure is not None else pred),
        "rmse": rmse(y, pred * exposure if exposure is not None else pred),
        "mae": mae(y, pred * exposure if exposure is not None else pred),
        "gini": gini(y, pred * exposure if exposure is not None else pred),
    }
    return out


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def df_to_booktabs(df: pd.DataFrame, caption: str, label: str,
                   col_spec: Optional[str] = None, notes: str = "",
                   float_format: str = "%.3f") -> str:
    """Return a LaTeX booktabs table string (no surrounding document)."""
    cols = list(df.columns)
    if col_spec is None:
        col_spec = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        " & ".join(str(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(float_format % v if np.isfinite(v) else "--")
            else:
                cells.append(str(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule"]
    if notes:
        lines.append(r"\multicolumn{" + str(len(cols)) + r"}{p{\linewidth}}{\footnotesize " + notes + r"} \\")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Plotting defaults (Yile paper style)
# --------------------------------------------------------------------------
def set_plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.edgecolor": "black",
        "axes.linewidth": 1.1,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "legend.frameon": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stix",
    })


PALETTE = {
    "blue": "#2E86C1",
    "green": "#27AE60",
    "red": "#C0392B",
    "orange": "#E67E22",
    "purple": "#8E44AD",
    "grey": "#7F8C8D",
    "teal": "#16A085",
    "navy": "#1B4F72",
}
