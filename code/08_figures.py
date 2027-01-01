"""08_figures.py -- manuscript figures in the Yile paper style (print size)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROC, FIGURES, TABLES  # noqa: E402
from utils import PALETTE, lift_table, set_plot_style  # noqa: E402

set_plot_style()
plt.rcParams.update({
    "axes.grid": True,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
})

SKILL = Path("/Users/yilewang/.zcode/skills/yile-paper-style/scripts")
sys.path.insert(0, str(SKILL))


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


def panel_label(ax, label, x=-0.14, y=1.08):
    if label:
        ax.text(x, y, label, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="top", ha="left")


def lorenz(y, pred):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    order = np.argsort(pred)
    y = y[order]
    cum = np.cumsum(y) / y.sum()
    x = np.arange(1, len(y) + 1) / len(y)
    return np.r_[0, x], np.r_[0, cum]


# --------------------------------------------------------------------------
# Figure 1: near-miss signal and discrimination
# --------------------------------------------------------------------------
def fig1():
    d = pd.read_parquet(DATA_PROC / "model_data.parquet")
    pred = pd.read_csv(DATA_PROC / "test_predictions_glm.csv")
    ml = pd.read_csv(DATA_PROC / "test_predictions_ml.csv")
    trad_pred = pred["mu_0"].to_numpy(float)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    ax = axes[0]
    d["q"] = pd.qcut(d["nmi"], 5, labels=False)
    g = d.groupby("q").agg(rate=("nb_claim", "mean"), n=("nb_claim", "size"))
    g["se"] = np.sqrt(g.rate * (1 - g.rate) / g.n)
    ax.errorbar(g.index + 1, g.rate * 100, yerr=1.96 * g.se * 100,
                fmt="o-", color=PALETTE["blue"], lw=1.8, ms=5, capsize=3,
                ecolor=PALETTE["blue"])
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Near-miss index quintile")
    ax.set_ylabel("Claim rate (%)")
    ax.set_title("Near-miss gradient")
    panel_label(ax, "(a)")

    ax = axes[1]
    y = pred["nb_claim"].to_numpy(float)
    for name, p, col, ls in [
        ("Traditional GLM", trad_pred, PALETTE["grey"], "--"),
        ("Full GLM", pred["mu_main"], PALETTE["blue"], "-"),
        ("LightGBM", ml["mu_lgbm"], PALETTE["red"], "-."),
    ]:
        x, cum = lorenz(y, p)
        ax.plot(x, cum, color=col, lw=1.8, ls=ls, label=name)
    ax.plot([0, 1], [0, 1], color="black", lw=1.0, ls=":")
    ax.set_xlabel("Cumulative share of policies")
    ax.set_ylabel("Cumulative share of claims")
    ax.set_title("Lorenz curves")
    ax.legend(loc="upper left", fontsize=6)
    panel_label(ax, "(b)")

    ax = axes[2]
    lt_glm = lift_table(y, pred["mu_main"], 10)
    lt_ml = lift_table(y, ml["mu_lgbm"], 10)
    ax.plot(lt_glm.decile, lt_glm.lift, "o-", color=PALETTE["blue"],
            lw=1.8, ms=4.5, label="Full GLM")
    ax.plot(lt_ml.decile, lt_ml.lift, "s--", color=PALETTE["red"],
            lw=1.8, ms=4.5, label="LightGBM")
    ax.axhline(1, color="black", lw=0.9, ls=":")
    ax.set_xlabel("Predicted-risk decile (1 = highest)")
    ax.set_ylabel("Lift")
    ax.set_title("Decile lift")
    ax.legend(loc="upper right", fontsize=6)
    panel_label(ax, "(c)")

    fig.tight_layout(w_pad=1.5)
    save(fig, "fig01_nearmiss")


# --------------------------------------------------------------------------
# Figure 2: SHAP summary
# --------------------------------------------------------------------------
def fig2():
    from shap_plots import summary_combo
    sv = np.load(DATA_PROC / "shap_compact_values.npy")
    X = pd.read_parquet(DATA_PROC / "shap_compact_X.parquet")
    drop = [c for c in ["car_use", "territory_grp"] if c in X.columns]
    keep = [c for c in X.columns if c not in drop]
    idx = [X.columns.get_loc(c) for c in keep]
    fv = X[keep].to_numpy(float)
    summary_combo(sv[:, idx], fv, keep,
                  out_path=FIGURES / "fig02_shap.png",
                  max_display=12, figsize=(7.2, 4.2), base_font=8)


# --------------------------------------------------------------------------
# Figure 3: ALE
# --------------------------------------------------------------------------
def fig3():
    ale = pd.read_csv(TABLES / "lgbm_compact_ale.csv")
    specs = [
        ("nmi", "(a) Near-miss index", "Near-miss index (SD)"),
        ("weekend_share", "(b) Weekend driving", "Weekend driving share"),
        ("log_miles", "(c) Mileage", "Log miles driven"),
        ("credit_z", "(d) Credit score", "Credit score (SD)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    axes = axes.ravel()
    for ax, (f, title, xlab) in zip(axes, specs):
        s = ale[ale.feature == f]
        ax.plot(s.x, s.ale, color=PALETTE["navy"], lw=1.8)
        ax.fill_between(s.x, s.lo, s.hi, color=PALETTE["blue"], alpha=0.20,
                        linewidth=0)
        ax.axhline(0, color="black", lw=0.9, ls=":")
        ax.set_xlabel(xlab)
        ax.set_ylabel("ALE on log claim rate")
        ax.set_title(title)
        panel_label(ax, "")
    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    save(fig, "fig03_ale")


# --------------------------------------------------------------------------
# Figure 4: dynamic pricing
# --------------------------------------------------------------------------
def fig4():
    shock = pd.read_csv(TABLES / "table09_behaviour_shock.csv").iloc[0]
    win = pd.read_csv(TABLES / "table08_scoring_windows.csv")
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.8))

    ax = axes[0]
    static = [shock.static_lr_treated, shock.static_lr_untreated]
    dynamic = [shock.dynamic_lr_treated, shock.dynamic_lr_untreated]
    x = np.arange(2)
    ax.bar(x - 0.17, static, 0.32, color=PALETTE["grey"], label="Static annual")
    ax.bar(x + 0.17, dynamic, 0.32, color=PALETTE["green"], label="Dynamic quarterly")
    ax.axhline(1.0, color="black", lw=0.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["Treated", "Untreated"])
    ax.set_ylabel("Loss ratio (months 7-12)")
    ax.set_title("Response to a 30% braking improvement")
    ax.set_ylim(0, 1.10)
    ax.legend(fontsize=6, loc="lower right")
    for xi, (s, d) in enumerate(zip(static, dynamic)):
        ax.text(xi - 0.17, s + 0.012, f"{s:.3f}", ha="center", fontsize=6.5)
        ax.text(xi + 0.17, d + 0.012, f"{d:.3f}", ha="center", fontsize=6.5)
    panel_label(ax, "(a)")

    ax = axes[1]
    for mode, col, lab in [("portfolio", PALETTE["blue"], "Portfolio prior"),
                           ("last_year", PALETTE["red"], "Last-year prior")]:
        s = win[win.prior_mode == mode].sort_values("window_days")
        ax.plot(s.window_days, s.premium_volatility * 100, "o-", color=col,
                lw=1.8, ms=5, label=lab)
    ax.set_xlabel("Scoring window (days)")
    ax.set_ylabel("Volatility (%)")
    ax.set_title("Volatility vs scoring window")
    ax.legend(fontsize=6, loc="center right")
    panel_label(ax, "(b)")

    ax = axes[2]
    s = win[win.prior_mode == "portfolio"].sort_values("window_days")
    ax.plot(s.window_days, s.lr_top_quintile, "o-", color=PALETTE["blue"],
            lw=1.8, ms=5, label="Top premium quintile")
    ax.plot(s.window_days, s.lr_bottom_quintile, "s--", color=PALETTE["red"],
            lw=1.8, ms=5, label="Bottom premium quintile")
    ax.axhline(1.0, color="black", lw=0.9, ls=":")
    ax.set_xlabel("Scoring window (days)")
    ax.set_ylabel("Loss ratio")
    ax.set_title("Cross-subsidy by premium quintile")
    ax.legend(fontsize=6, loc="center right")
    panel_label(ax, "(c)")

    fig.tight_layout(h_pad=1.6)
    save(fig, "fig04_dynamic")


# --------------------------------------------------------------------------
# Figure 5: causal effects
# --------------------------------------------------------------------------
def fig5():
    ate = pd.read_csv(TABLES / "table11_dml_ate.csv")
    cate = pd.read_csv(TABLES / "table14_cate_groups.csv")
    plac = pd.read_csv(TABLES / "table13_placebo.csv")["theta_placebo"]
    mu = 0.0494
    ate["pct"] = (ate.theta / mu) * 100
    ate["lo_pct"] = (ate.lo / mu) * 100
    ate["hi_pct"] = (ate.hi / mu) * 100
    order = ["nmi_brake", "nmi_accel", "nmi_turn", "nmi",
             "log_miles", "credit_z", "urban"]
    nice = {"nmi_brake": "Harsh braking", "nmi_accel": "Harsh acceleration",
            "nmi_turn": "Sharp turns", "nmi": "Near-miss index",
            "log_miles": "Log mileage", "credit_z": "Credit score",
            "urban": "Urban"}
    ate = ate.set_index("treatment").loc[order].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    ax = axes[0, 0]
    ypos = np.arange(len(ate))[::-1]
    colors = [PALETTE["blue"] if p < 0.05 else PALETTE["grey"] for p in ate.pvalue]
    for i, row in ate.iterrows():
        ax.errorbar(row.pct, ypos[i],
                    xerr=[[row.pct - row.lo_pct], [row.hi_pct - row.pct]],
                    fmt="o", color=colors[i], ecolor=colors[i],
                    elinewidth=1.6, capsize=3, markersize=4.5)
    ax.axvline(0, color="black", lw=1.0, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels([nice[t] for t in ate.treatment])
    ax.set_xlabel("Change in annual claim rate (%)")
    ax.set_title("Confounder-adjusted effects")
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    age = cate[cate.group.str.startswith("Age")].copy().iloc[::-1]
    y = np.arange(len(age))
    ax.errorbar(age.cate_mean, y, xerr=[age.cate_mean - age.cate_lo,
                                        age.cate_hi - age.cate_mean],
                fmt="o", color="none", ecolor=PALETTE["blue"], elinewidth=1.6,
                capsize=3)
    ax.scatter(age.cate_mean, y, color=PALETTE["blue"], s=30, zorder=3)
    ax.axvline(0, color="black", lw=1.0, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(age.group)
    ax.set_xlabel("CATE: claims per policy-year")
    ax.set_title("Effect of harsh braking by age")
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    cu = cate[cate.group.isin(["Private", "Commute", "Commercial"])].copy().iloc[::-1]
    y = np.arange(len(cu))
    ax.errorbar(cu.cate_mean, y, xerr=[cu.cate_mean - cu.cate_lo,
                                       cu.cate_hi - cu.cate_mean],
                fmt="o", color="none", ecolor=PALETTE["green"], elinewidth=1.6,
                capsize=3)
    ax.scatter(cu.cate_mean, y, color=PALETTE["green"], s=30, zorder=3)
    ax.axvline(0, color="black", lw=1.0, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(cu.group)
    ax.set_xlabel("CATE: claims per policy-year")
    ax.set_title("Effect of harsh braking by vehicle use")
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    ax.hist(plac, bins=6, color=PALETTE["grey"], alpha=0.75, edgecolor="black")
    ax.axvline(0, color="black", lw=1.0, ls=":")
    ax.axvline(0.01066, color=PALETTE["red"], lw=1.5, ls="--",
               label="Observed effect")
    ax.set_xlabel("Placebo effect per SD")
    ax.set_ylabel("Frequency")
    ax.set_title("Placebo distribution")
    ax.legend(fontsize=6, loc="upper right")
    panel_label(ax, "(d)")

    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    save(fig, "fig05_causal")


# --------------------------------------------------------------------------
# Figure 6: fairness
# --------------------------------------------------------------------------
def fig6():
    proxy = pd.read_csv(TABLES / "table16_proxy_auc.csv")
    una = pd.read_csv(TABLES / "table19_unaware_model.csv")
    dec = pd.read_csv(TABLES / "table18_premium_decomposition.csv")
    fs = pd.read_csv(TABLES / "table20_fairness_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    ax = axes[0, 0]
    order = ["female", "urban", "commercial", "young_<=25", "high_credit"]
    nice = {"female": "Sex (female)", "urban": "Region (urban)",
            "commercial": "Car use (commercial)", "young_<=25": "Age <= 25",
            "high_credit": "High credit"}
    p = proxy.set_index("target").loc[order].reset_index()
    y = np.arange(len(p))[::-1]
    ax.errorbar(p.telematics_only_auc, y, xerr=1.96 * p.telematics_only_sd,
                fmt="o", color="none", ecolor=PALETTE["purple"],
                elinewidth=1.6, capsize=3)
    ax.scatter(p.telematics_only_auc, y, color=PALETTE["purple"], s=30, zorder=3)
    ax.axvline(0.5, color="black", lw=0.9, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([nice[t] for t in p.target])
    ax.set_xlabel("AUC (telematics features)")
    ax.set_title("Proxy predictability")
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    sel = una[una.attribute.isin(["region", "sex", "age_group"])].copy()
    short = {"region": "Region", "sex": "Sex", "age_group": "Age"}
    sel["label"] = sel.attribute.map(short) + ": " + sel.group.astype(str)
    y = np.arange(len(sel))[::-1]
    ax.scatter(sel.lr_aware, y, color=PALETTE["blue"], s=28, label="Aware", zorder=3)
    ax.scatter(sel.lr_unaware, y, color=PALETTE["orange"], s=28, marker="s",
               label="Unaware", zorder=3)
    for yi, (a, u) in zip(y, zip(sel.lr_aware, sel.lr_unaware)):
        ax.plot([a, u], [yi, yi], color="grey", lw=0.9, zorder=2)
    ax.axvline(1.0, color="black", lw=0.9, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(sel.label, fontsize=6.5)
    ax.set_xlabel("Loss ratio")
    ax.set_title("Aware vs unaware tariff")
    ax.legend(fontsize=6, loc="lower right")
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    s = dec[dec.attribute == "age_group"].copy()
    s["group"] = pd.Categorical(s.group, categories=["16-25", "26-35", "36-50",
                                                     "51-65", "66+"], ordered=True)
    s = s.sort_values("group")
    x = np.arange(len(s))
    width = 0.26
    for k, (col, color, lab) in enumerate([
            ("traditional", PALETTE["grey"], "Traditional"),
            ("context", PALETTE["blue"], "Driving context"),
            ("near_miss", PALETTE["red"], "Near-miss")]):
        ax.bar(x + (k - 1) * width, s[col], color=color, label=lab, width=width)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(s.group)
    ax.set_ylabel("Mean log-premium contribution")
    ax.set_title("Premium decomposition by age")
    ax.legend(fontsize=6, loc="upper right")
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    lab = {"age_group": "Age", "car_use": "Car use", "credit_quartile": "Credit",
           "region": "Region", "sex": "Sex"}
    fs["lab"] = fs.attribute.map(lab)
    x = np.arange(len(fs))
    ax.bar(x - 0.18, fs.tpr_gap, 0.34, color=PALETTE["blue"], label="TPR gap")
    ax.bar(x + 0.18, fs.fpr_gap, 0.34, color=PALETTE["orange"], label="FPR gap")
    ax.set_xticks(x)
    ax.set_xticklabels(fs.lab, rotation=0)
    ax.set_ylabel("Gap")
    ax.set_title("Equalized-odds gaps")
    ax.legend(fontsize=6, loc="upper right")
    panel_label(ax, "(d)")

    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    save(fig, "fig06_fairness")


# --------------------------------------------------------------------------
# Figure 7: external validation
# --------------------------------------------------------------------------
def fig7():
    import rdata
    import statsmodels.formula.api as smf

    df = rdata.read_rda(DATA_PROC.parent / "raw" / "fretelematic.rda")["fretelematic"].copy()
    df.columns = [c.lower() for c in df.columns]
    df["claim"] = (df["claim"].astype(str) == "yes").astype(int)
    df["log_dist"] = np.log(df["total_distance"].clip(lower=1))
    df["log_time"] = np.log(df["total_time"].clip(lower=1))
    df["night_share"] = df["total_night_time"] / df["total_time"].clip(lower=1)
    for c in ["braking_score", "acceleration_score", "corner_score", "drive_score"]:
        df[c + "_10"] = df[c] / 10
    m = smf.logit(
        "claim ~ insured_age + C(insured_gender) + log_dist + log_time + "
        "braking_score_10 + acceleration_score_10 + corner_score_10 + "
        "night_share + drive_score_10", data=df).fit(cov_type="HC1", disp=0)
    terms = ["braking_score_10", "acceleration_score_10", "corner_score_10",
             "night_share", "log_time", "drive_score_10"]
    labels = ["Braking score", "Acceleration score", "Cornering score",
              "Night share", "Log driving time", "Overall driving score"]
    ci = m.conf_int()
    rows = []
    for t, lab in zip(terms, labels):
        rows.append({"term": lab, "or": np.exp(m.params[t]),
                     "lo": np.exp(ci.loc[t, 0]), "hi": np.exp(ci.loc[t, 1]),
                     "p": m.pvalues[t]})
    r = pd.DataFrame(rows).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    y = np.arange(len(r))
    colors = [PALETTE["blue"] if p < 0.05 else PALETTE["grey"] for p in r.p]
    for i, row in r.reset_index(drop=True).iterrows():
        ax.errorbar(row["or"], y[i],
                    xerr=[[row["or"] - row.lo], [row.hi - row["or"]]],
                    fmt="o", color=colors[i], ecolor=colors[i],
                    elinewidth=1.6, capsize=3, markersize=4.5)
    ax.axvline(1.0, color="black", lw=1.0, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels(r.term)
    ax.set_xlabel("Odds ratio (95% CI), log scale")
    ax.set_title("Real-data validation: French telematics portfolio")
    fig.tight_layout()
    save(fig, "fig07_external")



# --------------------------------------------------------------------------
# Figure 8: fairness-constrained pricing frontier
# --------------------------------------------------------------------------
def fig8():
    grid = pd.read_csv(TABLES / "table24_fairness_grid.csv")
    front = pd.read_csv(TABLES / "table25_fairness_frontier.csv")
    sel = pd.read_csv(TABLES / "table26_fairness_selected.csv")
    grp = pd.read_csv(TABLES / "table27_fairness_groups_compare.csv")

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 7.2),
                             gridspec_kw={"height_ratios": [1.0, 1.8]})
    ax = axes[0]
    g = grid[(grid.max_gap_prot <= 0.40) & (grid.gini_amt >= 0.625)]
    ax.scatter(g.max_gap_prot, g.gini_amt, s=7, color=PALETTE["grey"],
               alpha=0.25, linewidths=0, label="Grid")
    f = front[front.max_gap_prot <= 0.40].sort_values("max_gap_prot")
    ax.plot(f.max_gap_prot, f.gini_amt, color=PALETTE["blue"], lw=1.8,
            label="Pareto frontier")
    base = sel[sel.label == "Baseline"].iloc[0]
    con = sel[sel.label == "delta=0.200"].iloc[0]
    ax.scatter([base.max_gap_prot], [base.gini_amt], color=PALETTE["red"],
               s=45, zorder=5, label="Baseline")
    ax.scatter([con.max_gap_prot], [con.gini_amt], color=PALETTE["green"],
               s=45, zorder=5, label="Constrained ($\\delta=0.20$)")
    ax.set_xlim(0.18, 0.37)
    ax.set_ylim(0.629, 0.6355)
    ax.set_xlabel("Maximum protected-group loss-ratio gap")
    ax.set_ylabel("Gini (claim amount)")
    ax.set_title("Accuracy-fairness frontier")
    ax.legend(fontsize=6, loc="lower right")
    panel_label(ax, "(a)")

    ax = axes[1]
    order = [("sex", "Female"), ("sex", "Male"),
             ("region", "Rural"), ("region", "Urban"),
             ("car_use", "Farmer"), ("car_use", "Private"),
             ("car_use", "Commute"), ("car_use", "Commercial"),
             ("age_group", "16-25"), ("age_group", "26-35"),
             ("age_group", "36-50"), ("age_group", "51-65"),
             ("age_group", "66+"),
             ("credit_quartile", "Q1 (low)"), ("credit_quartile", "Q2"),
             ("credit_quartile", "Q3"), ("credit_quartile", "Q4 (high)")]
    lab = {"sex": "Sex", "region": "Region", "car_use": "Use",
           "age_group": "Age", "credit_quartile": "Credit"}
    rows = []
    for attr, name in order:
        r = grp[(grp.attribute == attr) & (grp.group == name)]
        if len(r):
            rows.append((f"{lab[attr]}: {name}", float(r.relative_lr_baseline.iloc[0]),
                         float(r.relative_lr_constrained.iloc[0])))
    y = np.arange(len(rows))[::-1]
    for i, (name, a, b) in enumerate(rows):
        ax.plot([a, b], [y[i], y[i]], color="grey", lw=0.9, zorder=2)
    ax.scatter([r[1] for r in rows], y, color=PALETTE["grey"], s=26,
               label="Baseline", zorder=3)
    ax.scatter([r[2] for r in rows], y, color=PALETTE["blue"], s=26,
               marker="s", label="Constrained", zorder=3)
    ax.axvline(1.0, color="black", lw=0.9, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax.set_xlabel("Relative loss ratio (portfolio = 1)")
    ax.set_title("Group loss ratios under the baseline and constrained tariffs")
    ax.legend(fontsize=6, loc="lower right")
    panel_label(ax, "(b)")
    fig.tight_layout(h_pad=1.6)
    save(fig, "fig08_fairness_frontier")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    print("Figures written to", FIGURES)
