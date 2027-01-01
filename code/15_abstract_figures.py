"""15_abstract_figures.py -- study framework (Figure 1) and graphical abstract.

The two schematic figures are drawn in vector form so that every label stays
editable in the PDF.  Numbers shown in the figures are read from the archived
result tables and asserted against the values reported in the manuscript.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, FIGURES, TABLES  # noqa: E402
from utils import PALETTE, set_plot_style  # noqa: E402

set_plot_style()
plt.rcParams.update({
    "axes.grid": False,
    "font.size": 7,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
})

NAVY = PALETTE["navy"]
BLUE = PALETTE["blue"]
RED = PALETTE["red"]
GREEN = PALETTE["green"]
ORANGE = PALETTE["orange"]
GREY = PALETTE["grey"]
INK = "#1F2428"
MUTED = "#5A6570"
LIGHT_BLUE = "#EBF5FB"
LIGHT_GREY = "#F4F6F7"
LIGHT_ORANGE = "#FDF2E9"
LIGHT_GREEN = "#EAFAF1"
FRAME = "#C3C9CE"


def save(fig, name, dpi=300):
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=dpi, bbox_inches="tight",
                    pad_inches=0.04, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Small drawing helpers (coordinates in inches inside the canvas axes)
# --------------------------------------------------------------------------
def box(ax, x, y, w, h, fc="white", ec=FRAME, lw=0.7, ls="-", r=0.035, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, s, size=6.6, weight="normal", color=INK, ha="left",
          va="center", style="normal", z=5):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
                   ha=ha, va=va, fontstyle=style, zorder=z)


def arrow(ax, x0, y0, x1, y1, color=GREY, lw=0.9, ms=6):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=4,
    ))


def figure_axes(W, H):
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------
# Numbers from archived results (asserted against manuscript values)
# --------------------------------------------------------------------------
def load_numbers():
    freq = pd.read_csv(TABLES / "table03_frequency_metrics.csv")
    gini_trad = float(freq.loc[freq["Features"] == "Traditional", "Gini"].iloc[0])
    gini_ctx = float(freq.loc[freq["Features"] == "Traditional + telematics context", "Gini"].iloc[0])
    gini_nmi = float(freq.loc[freq["Features"] == "Traditional + context + NMI", "Gini"].iloc[0])
    ml = pd.read_csv(TABLES / "table07_model_comparison.csv")
    gini_boost = ml.loc[ml["Model"].isin(["LightGBM", "XGBoost", "CatBoost"]), "Gini"]
    assert abs(gini_trad - 0.346) < 0.001
    assert abs(gini_ctx - 0.537) < 0.001
    assert abs(gini_nmi - 0.565) < 0.001
    assert abs(gini_boost.min() - 0.749) < 0.001
    assert abs(gini_boost.max() - 0.766) < 0.001

    dml = pd.read_csv(TABLES / "table11_dml_ate.csv").set_index("treatment")
    mean_rate = 0.0494  # annual claim rate per policy-year, manuscript Section 2.3
    effects = {k: dml.loc[k, "theta"] / mean_rate for k in
               ["nmi_brake", "nmi_accel", "nmi_turn", "nmi", "credit_z", "urban"]}
    assert abs(effects["nmi_brake"] - 0.22) < 0.01
    assert abs(effects["nmi"] - 0.43) < 0.01
    assert abs(effects["credit_z"] - (-0.26)) < 0.01

    shock = pd.read_csv(TABLES / "table10_static_vs_dynamic.csv").iloc[:, 1:]
    shock.columns = ["static", "dynamic"]
    lr = shock.iloc[0]  # treated
    lr_untreated = shock.iloc[1]
    vol = float(shock.iloc[2]["dynamic"])
    assert abs(lr["static"] - 0.923) < 0.002
    assert abs(lr["dynamic"] - 0.970) < 0.002
    assert abs(vol - 0.021) < 0.001

    summary = json.loads((DATA_PROC / "fairness_pricing_summary.json").read_text())
    reest = pd.read_csv(TABLES / "table29_frontier_reestimate.csv")
    reest_gap = float(reest.loc[reest["theta"] == 0.975, "Max protected gap"].iloc[0])
    assert abs(summary["baseline_max_gap_protected"] - 0.357) < 0.001
    assert abs(summary["chosen_max_gap_protected"] - 0.197) < 0.001
    assert abs(summary["chosen_gini_amt"] - 0.6305) < 0.001
    assert abs(summary["baseline_gini_amt"] - 0.6345) < 0.001
    assert abs(reest_gap - 0.360) < 0.001

    data = pd.read_parquet(DATA_PROC / "model_data.parquet", columns=["nmi", "nb_claim"])
    data["q"] = pd.qcut(data["nmi"], 5, labels=False)
    quint = data.groupby("q")["nb_claim"].mean().to_numpy() * 100
    assert abs(quint[0] - 2.1) < 0.1 and abs(quint[-1] - 7.4) < 0.1

    return {
        "gini": (gini_trad, gini_ctx, gini_nmi),
        "gini_boost": (float(gini_boost.min()), float(gini_boost.max())),
        "dml": dml,
        "dml_pct": effects,
        "mean_rate": mean_rate,
        "lr_treated": lr,
        "lr_untreated": lr_untreated,
        "vol": vol,
        "summary": summary,
        "reest_gap": reest_gap,
        "quint": quint,
    }


# ==========================================================================
# Figure 1: study design and analytical workflow
# ==========================================================================
def framework(n):
    W, H = 7.2, 4.70
    fig, ax = figure_axes(W, H)

    # ---- Row 1: data ------------------------------------------------------
    y1, h1 = 3.92, 0.70
    box(ax, 0.18, y1, 4.78, h1, fc=LIGHT_GREY, ec=GREY, lw=0.7, r=0.04)
    label(ax, 0.30, y1 + 0.52, "Primary data  ·  catelematic13 (synthetic Canadian UBI portfolio, 2013–2016)",
          size=8.4, weight="bold", color=NAVY)
    label(ax, 0.30, y1 + 0.295,
          "100,000 policies · 52 variables: rating factors, exposure, driving context, "
          "binned harsh events", size=7.2, color=INK)
    label(ax, 0.30, y1 + 0.10,
          "Outcomes: claim count and claim amount  ·  stratified 70/15/15 split "
          "(train / validation / test)", size=7.2, color=INK)

    box(ax, 5.08, y1, 1.94, h1, fc=LIGHT_GREY, ec=GREY, lw=0.7, ls=(0, (2.5, 1.5)), r=0.04)
    label(ax, 5.18, y1 + 0.52, "External validation", size=8.2, weight="bold", color=NAVY)
    label(ax, 5.18, y1 + 0.30, "fretelematic (France), n = 1,177", size=7.0, color=INK)
    label(ax, 5.18, y1 + 0.11, "Directional check (Appendix A.8)", size=7.0, color=MUTED)

    # ---- Row 2: near-miss index construction -----------------------------
    y2, h2 = 2.86, 0.90
    box(ax, 0.18, y2, 6.84, h2, fc=LIGHT_BLUE, ec=BLUE, lw=0.8, r=0.04)
    label(ax, 0.30, y2 + h2 - 0.15, "Near-miss index (NMI) construction", size=8.4,
          weight="bold", color=NAVY)

    sy, sh = y2 + 0.06, 0.54
    steps = [
        (0.30, 1.55, "Harsh events by intensity",
         "accel. & braking: 6 bins each\nturning: 5 bins per 1,000 miles"),
        (1.99, 1.55, "Intensity-weighted score",
         r"$S_b = \sum_k (k/k_0)\, N_{b,k}$" "\n"
         r"$k_0$ = 6 (accel., brake), 8 (turn)"),
        (3.68, 1.55, "Log-rate z-score",
         r"$Z_b = [\log(1+S_b)-\mu_b]/\sigma_b$" "\ntraining-sample mean and SD"),
        (5.37, 1.53, "Near-miss index",
         r"$\mathrm{NMI} = \frac{1}{3}(Z_{\mathrm{accel}}+Z_{\mathrm{brake}}+Z_{\mathrm{turn}})$"
         "\nstandard-deviation units"),
    ]
    for i, (x, w, title, body) in enumerate(steps):
        fc = "white" if i < 3 else "#D6EAF8"
        box(ax, x, sy, w, sh, fc=fc, ec=BLUE, lw=0.6, r=0.03, z=3)
        label(ax, x + 0.08, sy + sh - 0.12, title, size=7.4, weight="bold", color=NAVY, z=6)
        label(ax, x + 0.08, sy + 0.18, body, size=6.9, color=INK, va="center", z=6)
        if i < 3:
            nx = steps[i + 1][0]
            arrow(ax, x + w + 0.025, sy + sh / 2, nx - 0.025, sy + sh / 2,
                  color=BLUE, lw=1.0, ms=6)

    # arrow: data -> signal band
    arrow(ax, 3.60, y1 - 0.01, 3.60, y2 + h2 + 0.01, color=GREY, lw=1.1, ms=7)

    # ---- Row 3: four analysis modules -------------------------------------
    y3, h3 = 0.92, 1.70
    gap = 0.14
    cw = (6.84 - 3 * gap) / 4
    xs = [0.18 + i * (cw + gap) for i in range(4)]

    cards = [
        ("1  Risk prediction", BLUE,
         ["Poisson GLM (3 nested blocks)", "LightGBM/XGBoost/CatBoost", "CANN · SHAP · ALE"],
         ["Gini 0.346 → 0.537 → 0.565", "Boosting 0.749–0.766", "NMI IRR 1.83 per SD"]),
        ("2  Confounder-adjusted", PALETTE["purple"],
         ["DML, 5-fold cross-fitting", "Causal forest", "Piecewise-linear DML",
          "Placebo test · E-values"],
         ["Braking +22% per SD", "Composite NMI +43%", "Night driving imprecise"]),
        ("3  Dynamic pricing", GREEN,
         ["Quarterly NMI update", "Bühlmann–Straub credibility", "Scoring windows",
          "30% behaviour shock"],
         ["Loss ratio 0.923 → 0.970", "Premium volatility 2.1%", "Detection lag 1.09 quarters"]),
        ("4  Fairness audit & frontier", RED,
         ["Proxy AUC · group loss ratios", "Unaware tariff · decomposition",
          "Constrained ($\\theta$, $\\phi$) tariff", "Re-estimation check"],
         ["Proxy AUC 0.80–0.86", "Max gap 0.357 → 0.197", "Re-estimated gap 0.360"]),
    ]

    for x, (head, col, bullets, results) in zip(xs, cards):
        box(ax, x, y3, cw, h3, fc="white", ec=FRAME, lw=0.7, r=0.04)
        ax.plot([x + 0.09, x + cw - 0.09], [y3 + h3 - 0.36, y3 + h3 - 0.36],
                color=col, lw=1.3, zorder=4, solid_capstyle="butt")
        label(ax, x + 0.10, y3 + h3 - 0.20, head, size=8.2, weight="bold", color=col)
        by = y3 + h3 - 0.53
        for b in bullets:
            label(ax, x + 0.10, by, "· " + b, size=7.2, color=INK)
            by -= 0.15
        # key results strip
        ky0 = y3 + 0.09
        ky1 = y3 + 0.60
        box(ax, x + 0.08, ky0, cw - 0.16, ky1 - ky0, fc=LIGHT_GREY, ec="none", lw=0, r=0.03, z=3)
        ry = ky1 - 0.125
        for rline in results:
            label(ax, x + 0.14, ry, rline, size=7.4, weight="bold", color=INK, z=6)
            ry -= 0.16

    # bus arrow: signal band -> four modules
    bus_y = 2.76
    ax.plot([3.60, 3.60], [y2 - 0.01, bus_y], color=GREY, lw=1.0, zorder=2)
    ax.plot([xs[0] + cw / 2, xs[-1] + cw / 2], [bus_y, bus_y], color=GREY, lw=1.0, zorder=2)
    for x in xs:
        arrow(ax, x + cw / 2, bus_y, x + cw / 2, y3 + h3 + 0.01, color=GREY, lw=1.0, ms=6)

    # ---- Bottom message ---------------------------------------------------
    box(ax, 0.18, 0.18, 6.84, 0.58, fc=LIGHT_ORANGE, ec="#E8C39E", lw=0.6, r=0.04)
    ax.plot([0.18, 0.18], [0.18, 0.76], color=ORANGE, lw=3.0, zorder=6,
            solid_capstyle="butt")
    label(ax, 0.36, 0.60,
          "Near-miss telematics improves risk ranking and responds to behaviour change, but fairness "
          "is not a one-dimensional reweighting:", size=8.0, weight="bold", color=INK)
    label(ax, 0.36, 0.34,
          "the fixed-model gap reduction (0.357 → 0.197) returns to 0.360 when the remaining "
          "frequency coefficients are re-estimated.", size=8.0, weight="bold", color=INK)

    save(fig, "fig00_framework")


# ==========================================================================
# Graphical abstract
# ==========================================================================
def _mini_axes(fig, x, y, w, h, W, H):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(pad=1.5)
    return ax


def graphical_abstract(n):
    W, H = 7.2, 3.95
    fig, ax = figure_axes(W, H)

    margin = 0.10
    gaps = 0.17
    pw = (W - 2 * margin - 2 * gaps) / 3
    xs = [margin, margin + pw + gaps, margin + 2 * (pw + gaps)]
    py, ph = 0.66, 3.19

    panels = [
        ("1  Data and near-miss signal", LIGHT_BLUE, BLUE),
        ("2  Prediction and confounder-adjusted evidence", LIGHT_GREY, NAVY),
        ("3  Dynamic pricing and fairness caveat", LIGHT_ORANGE, "#B9770E"),
    ]

    for x, (head, fc, col) in zip(xs, panels):
        box(ax, x, py, pw, ph, fc=fc, ec="#D5DBE0", lw=0.6, r=0.05)
        ax.plot([x + 0.12, x + pw - 0.12], [py + ph - 0.34, py + ph - 0.34],
                color=col, lw=1.4, zorder=4)
        label(ax, x + 0.12, py + ph - 0.19, head, size=7.4, weight="bold", color=col)

    # --- Panel 1: data and signal -----------------------------------------
    x = xs[0]
    a1 = _mini_axes(fig, x + 0.26, py + 1.78, pw - 0.44, 0.95, W, H)
    q = np.arange(1, 6)
    a1.plot(q, n["quint"], "-o", color=BLUE, lw=1.5, ms=4, mfc="white", mew=1.2)
    a1.set_xticks(q)
    a1.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    a1.set_ylim(1.0, 8.8)
    a1.set_yticks([2, 4, 6, 8])
    a1.set_xlabel("Near-miss index quintile", labelpad=1.5)
    a1.set_ylabel("Claim rate (%)", labelpad=1.5)
    a1.annotate("2.1%", (1, n["quint"][0]), textcoords="offset points", xytext=(4, -4),
                fontsize=5.6, color=BLUE, fontweight="bold")
    a1.annotate("7.4%", (5, n["quint"][-1]), textcoords="offset points", xytext=(-4, 4),
                fontsize=5.6, color=BLUE, fontweight="bold", ha="right")

    ty = py + 1.38
    label(ax, x + 0.14, ty, "NMI IRR 1.83 per SD (95% CI 1.73–1.94)", size=6.8,
          weight="bold", color=RED)
    ty -= 0.24
    for s in ["100,000 synthetic Canadian UBI policies",
              "Harsh acceleration, braking, and turning",
              "in 6 / 6 / 5 intensity bins per 1,000 miles,",
              "weighted by $k/k_0$, log-transformed and",
              "z-scored into a single near-miss index."]:
        label(ax, x + 0.14, ty, s, size=6.1, color=INK)
        ty -= 0.185

    # --- Panel 2: prediction and DML --------------------------------------
    x = xs[1]
    g = n["gini"]
    a2 = _mini_axes(fig, x + 0.86, py + 2.02, pw - 1.00, 0.74, W, H)
    names = ["Traditional", "+ Context", "+ NMI", "Boosting"]
    vals = [g[0], g[1], g[2], n["gini_boost"][1]]
    cols = ["#AEB6BF", "#85C1E9", BLUE, RED]
    yy = np.arange(4)
    a2.barh(yy, vals, color=cols, height=0.62)
    for yi, v in zip(yy, vals):
        a2.text(v + 0.02, yi, f"{v:.3f}", va="center", fontsize=5.2, color=INK)
    a2.set_yticks(yy)
    a2.set_yticklabels(names)
    a2.invert_yaxis()
    a2.set_xlim(0, 1.02)
    a2.set_xticks([0, 0.5, 1.0])
    a2.set_xlabel("Gini (test sample)", labelpad=1.5)

    a3 = _mini_axes(fig, x + 0.82, py + 0.98, pw - 0.96, 0.62, W, H)
    eff = n["dml_pct"]
    dml = n["dml"]
    rows = [("Braking", "nmi_brake", "+22%"),
            ("Composite NMI", "nmi", "+43%"),
            ("Credit score", "credit_z", "−26%"),
            ("Urban", "urban", "+12%")]
    for i, (nm, key, lab) in enumerate(rows):
        v = eff[key]
        plo = 100 * dml.loc[key, "lo"] / n["mean_rate"]
        phi = 100 * dml.loc[key, "hi"] / n["mean_rate"]
        c = RED if v < 0 else BLUE
        a3.plot([plo, phi], [i, i], color=c, lw=1.1)
        a3.plot(v * 100, i, "o", color=c, ms=3.6)
        off = 5 if v >= 0 else -5
        a3.text(v * 100 + off, i, lab, va="center",
                ha="left" if v >= 0 else "right", fontsize=5.1,
                color=c, fontweight="bold")
    a3.axvline(0, color=INK, lw=0.6)
    a3.set_yticks(range(len(rows)))
    a3.set_yticklabels([r[0] for r in rows])
    a3.invert_yaxis()
    a3.set_xlim(-46, 62)
    a3.set_xticks([-25, 0, 25, 50])
    a3.set_xlabel("DML estimate (% of mean claim rate per SD)", labelpad=1.5,
                  fontsize=5.6)

    ty = py + 0.64
    label(ax, x + 0.14, ty, "Boosting Gini 0.749–0.766; SHAP ranks NMI fourth",
          size=6.0, color=INK)
    label(ax, x + 0.14, ty - 0.20, "Night driving imprecisely estimated (CI spans 0)",
          size=6.0, color=MUTED)

    # --- Panel 3: dynamic pricing and fairness ----------------------------
    x = xs[2]
    a4 = _mini_axes(fig, x + 0.62, py + 2.00, pw - 0.78, 0.76, W, H)
    lr_t, lr_u = n["lr_treated"], n["lr_untreated"]
    for yi, (nm, lr) in enumerate([("Treated", lr_t), ("Untreated", lr_u)]):
        a4.plot([lr["static"], lr["dynamic"]], [yi, yi], color="#AEB6BF", lw=1.3, zorder=1)
        a4.plot(lr["static"], yi, "o", color=GREY, ms=4.4, zorder=3)
        a4.plot(lr["dynamic"], yi, "o", color=BLUE, ms=4.4, zorder=3)
        a4.annotate(f"{lr['static']:.3f} \u2192 {lr['dynamic']:.3f}",
                    (0.902, yi + 0.30), fontsize=5.1, color=INK)
    a4.axvline(1.0, color=INK, lw=0.6, ls="--")
    a4.set_yticks([0, 1])
    a4.set_yticklabels(["Treated", "Untreated"])
    a4.set_ylim(-0.55, 1.75)
    a4.set_xlim(0.90, 1.03)
    a4.set_xticks([0.90, 0.95, 1.00])
    a4.set_xlabel("Loss ratio (1 = break-even)", labelpad=1.5)

    a5 = _mini_axes(fig, x + 0.86, py + 0.95, pw - 1.00, 0.56, W, H)
    s = n["summary"]
    gap_rows = [("Baseline", s["baseline_max_gap_protected"], "#7F8C8D"),
                ("Constrained", s["chosen_max_gap_protected"], GREEN),
                ("Re-estimated", n["reest_gap"], RED)]
    for i, (nm, v, c) in enumerate(gap_rows):
        a5.plot([0, v], [i, i], color=c, lw=1.4)
        a5.plot(v, i, "o", color=c, ms=3.8)
        a5.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=5.2,
                color=c, fontweight="bold")
    a5.set_yticks(range(3))
    a5.set_yticklabels([r[0] for r in gap_rows])
    a5.invert_yaxis()
    a5.set_xlim(0, 0.46)
    a5.set_xticks([0, 0.2, 0.4])
    a5.set_xlabel("Maximum protected-group LR gap", labelpad=1.5)

    ty = py + 0.60
    label(ax, x + 0.14, ty, "Loss ratio 0.923 \u2192 0.970 within one quarter",
          size=6.0, color=INK)
    label(ax, x + 0.14, ty - 0.20,
          "at 2.1% premium volatility; Gini cost 0.004", size=6.0, color=INK)

    # arrows between panels
    for i in range(2):
        ax.add_patch(FancyArrowPatch(
            (xs[i] + pw + 0.025, py + ph / 2), (xs[i + 1] - 0.025, py + ph / 2),
            arrowstyle="-|>", mutation_scale=9, lw=1.2, color=GREY, zorder=6,
        ))

    # ---- Bottom message ---------------------------------------------------
    box(ax, 0.10, 0.08, 7.00, 0.48, fc=NAVY, ec="none", lw=0, r=0.04)
    label(ax, 3.60, 0.32,
          "Near-miss telematics improves risk ranking and responds to behaviour change; "
          "fairness is not a one-dimensional reweighting.",
          size=7.6, weight="bold", color="white", ha="center")

    save(fig, "fig00_graphical_abstract", dpi=400)


if __name__ == "__main__":
    nums = load_numbers()
    framework(nums)
    graphical_abstract(nums)
    print("saved fig00_framework and fig00_graphical_abstract")
