"""09_tables.py -- compact LaTeX tables for the manuscript."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES  # noqa: E402
from utils import df_to_booktabs  # noqa: E402

OUT = TABLES / "manuscript"
OUT.mkdir(exist_ok=True)


def write(df, name, caption, label, notes="", col_spec=None, float_format="%.3f"):
    tex = df_to_booktabs(df, caption, label, col_spec=col_spec,
                         notes=notes, float_format=float_format)
    (OUT / f"{name}.tex").write_text(tex)
    return tex


def main():
    # Table 1: descriptives
    d = pd.read_csv(TABLES / "table01_descriptives.csv")
    d["Mean"] = d["Mean"].map(lambda v: f"{v:,.2f}")
    d["SD"] = d["SD"].map(lambda v: f"{v:,.2f}")
    for c in ["P25", "Median", "P75", "Max"]:
        d[c] = d[c].map(lambda v: f"{v:,.2f}")
    d = d[["Variable", "N", "Mean", "SD", "P25", "Median", "P75"]]
    write(d, "tab01_descriptives",
          "Descriptive statistics for the Canadian telematics portfolio (N = 100,000).",
          "tab:descriptives",
          notes="Monetary amounts are in Canadian dollars; exposure is in policy-years.",
          col_spec="lrrrrrr")

    # Table 2: claim distribution
    c = pd.read_csv(TABLES / "table02_claim_distribution.csv")
    c["Share"] = (c["Share"] * 100).map(lambda v: f"{v:.3f}")
    write(c, "tab02_claims",
          "Distribution of claim counts in the portfolio.",
          "tab:claim_dist",
          notes="Shares are percentages of policies. Mean claims per policy = 0.0449; mean annual claim rate = 0.0494 per policy-year (average exposure 0.860 policy-years).",
          col_spec="rrr")

    # Table 3: model comparison (nested Poisson + boosting)
    glm = pd.read_csv(TABLES / "table03_frequency_metrics.csv")
    glm = glm[glm.Model == "Poisson"].copy()
    glm["Model"] = ["Poisson: traditional", "Poisson: + context", "Poisson: + NMI",
                    "Poisson: + NMI components"][:len(glm)]
    glm = glm[["Model", "Deviance", "RMSE", "MAE", "Gini", "Lift10"]]
    glm.columns = ["Model", "Deviance", "RMSE", "MAE", "Gini", "Top-decile lift"]
    ml = pd.read_csv(TABLES / "table07_model_comparison.csv")
    ml = ml[ml.Model != "Poisson GLM"].copy()
    ml.columns = ["Model", "Deviance", "RMSE", "MAE", "Gini", "Top-decile lift"]
    cann = pd.read_csv(TABLES / "table07b_cann.csv")[
        ["Model", "Deviance", "RMSE", "MAE", "Gini", "Lift10"]].copy()
    cann.columns = ["Model", "Deviance", "RMSE", "MAE", "Gini", "Top-decile lift"]
    m = pd.concat([glm, ml, cann], ignore_index=True)
    write(m, "tab03_models",
          "Frequency model comparison on the held-out test sample (15,000 policies).",
          "tab:model_comparison",
          notes="Poisson deviance and errors are for annual claim counts. Machine-learning models are calibrated to the validation-sample total.",
          col_spec="lrrrrr")

    # Table 4: main coefficients
    coef = pd.read_csv(TABLES / "table04_frequency_coefficients.csv")
    labels = {
        "nmi": "Near-miss index (per SD)",
        "log_miles": "Log mileage",
        "night_share": "Night driving share",
        "rush_share": "Rush-hour driving share",
        "weekend_share": "Weekend driving share",
        "avg_days_week": "Days used per week",
        "credit_z": "Credit score (per SD)",
        "age_c": "Age (per 10 years)",
        "insured_age_sq": "Age squared",
        "female": "Female",
        "married": "Married",
        "urban": "Urban",
        "years_noclaims": "Years without claims",
        "C(car_use, Treatment(reference='Private'))[T.Commute]": "Commute (vs. private)",
        "C(car_use, Treatment(reference='Private'))[T.Commercial]": "Commercial (vs. private)",
        "C(car_use, Treatment(reference='Private'))[T.Farmer]": "Farmer (vs. private)",
    }
    sel = coef[coef.Term.isin(labels)].copy()
    sel["Term"] = sel["Term"].map(labels)
    sel["IRR (95\\% CI)"] = sel.apply(
        lambda r: f"{r.IRR:.3f} ({r.CI_low:.3f}, {r.CI_high:.3f})", axis=1)
    sel["p"] = sel["p"].map(lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}")
    sel = sel[["Term", "IRR (95\\% CI)", "p"]]
    write(sel, "tab04_coef",
          "Poisson frequency model: traditional, telematics-context, and near-miss variables.",
          "tab:coef",
          notes="Incidence-rate ratios (IRR) with 95\\% confidence intervals. The model includes 54 territory fixed effects and a log-exposure offset; the full table is available in the replication package.",
          col_spec="p{5.2cm}p{4.8cm}r")

    # Table 5: severity
    s = pd.read_csv(TABLES / "table05_severity_metrics.csv")
    s["Features"] = s["Features"].map({
        "Traditional": "Traditional",
        "Traditional + telematics context": "+ driving context",
        "Traditional + context + NMI": "+ near-miss index",
    })
    s = s[["Features", "GammaDeviance", "RMSE", "MAE", "MeanObs", "AIC"]]
    s.columns = ["Features", "Gamma deviance", "RMSE", "MAE", "Mean observed", "AIC"]
    write(s, "tab05_severity",
          "Gamma severity models for policies with positive paid claims.",
          "tab:severity",
          notes="The near-miss index improves frequency prediction but not severity prediction.",
          col_spec="lrrrrr")

    # Table 6: dynamic pricing
    dy = pd.read_csv(TABLES / "table10_static_vs_dynamic.csv")
    dy.columns = ["Metric", "Static annual", "Dynamic quarterly"]
    write(dy, "tab06_dynamic",
          "Static versus quarterly-updated pricing after a 30\\% braking improvement.",
          "tab:dynamic",
          notes="Simulation with 150 Monte Carlo replications. Loss ratios cover months 7--12 after the behaviour change.",
          col_spec="lrr")

    # Table 7: DML
    ate = pd.read_csv(TABLES / "table11_dml_ate.csv")
    mu = 0.0494
    names = {"nmi_brake": "Harsh braking", "nmi_accel": "Harsh acceleration",
             "nmi_turn": "Sharp turns", "nmi": "Near-miss index",
             "night_share": "Night driving", "log_miles": "Log mileage",
             "credit_z": "Credit score", "urban": "Urban"}
    ate["Treatment"] = ate["treatment"].map(names)
    ate["Effect"] = ate.apply(lambda r: f"{r.theta:.4f} ({r.lo:.4f}, {r.hi:.4f})", axis=1)
    ate["Change"] = (ate.theta / mu * 100).map(lambda v: f"{v:+.1f}")
    ate["p"] = ate["pvalue"].map(lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}")
    ate["E-value"] = ate["evalue"].map(lambda v: f"{v:.2f}")
    ate = ate[["Treatment", "Effect", "Change", "p", "E-value"]]
    write(ate, "tab07_dml",
          "Confounder-adjusted effects on the annual claim rate (double/debiased machine learning).",
          "tab:dml",
          notes="Effects are per one standard deviation of the treatment, in claims per policy-year, with 95\\% confidence intervals. Change is the effect as a percentage of the mean claim rate (4.94\\%). The night-driving estimate is imprecise and not statistically significant.",
          col_spec="llrlr")

    # Table 8: CATE
    cate = pd.read_csv(TABLES / "table14_cate_groups.csv")
    cate["CATE (95\\% CI)"] = cate.apply(
        lambda r: f"{r.cate_mean:.4f} ({r.cate_lo:.4f}, {r.cate_hi:.4f})", axis=1)
    cate["n"] = cate["n"].map(lambda v: f"{int(v):,}")
    cate = cate[["group", "n", "CATE (95\\% CI)"]]
    cate.columns = ["Group", "N", "CATE (95\\% CI)"]
    write(cate, "tab08_cate",
          "Heterogeneous conditional associations of harsh braking by driver and vehicle-use group.",
          "tab:cate",
          notes="Forest estimates of conditional associations. Confidence intervals are forest-based and are wide in small groups.",
          col_spec="lrl")

    # Table 9: proxy AUC
    px = pd.read_csv(TABLES / "table16_proxy_auc.csv")
    px["Target"] = px["target"].map({
        "female": "Sex (female)", "urban": "Region (urban)",
        "commercial": "Car use (commercial)", "young_<=25": "Age $\\leq$ 25",
        "high_credit": "High credit score"})
    px["Telematics only"] = px.apply(
        lambda r: f"{r.telematics_only_auc:.3f} ({r.telematics_only_sd:.3f})", axis=1)
    px["+ traditional"] = px.apply(
        lambda r: f"{r.telematics_plus_traditional_auc:.3f} ({r.plus_sd:.3f})", axis=1)
    px = px[["Target", "Telematics only", "+ traditional"]]
    write(px, "tab09_proxy",
          "Predictability of protected attributes from telematics signals (out-of-fold AUC).",
          "tab:proxy",
          notes="Mean and standard deviation across five stratified folds. AUC = 0.5 is no better than chance.",
          col_spec="lll")

    # Table 10: group loss ratios
    gp = pd.read_csv(TABLES / "table15_group_profiles.csv")
    keep = gp[gp.attribute.isin(["sex", "region", "car_use", "age_group"])].copy()
    keep["Attribute"] = keep["attribute"].map({
        "sex": "Sex", "region": "Region", "car_use": "Vehicle use",
        "age_group": "Age group"})
    keep["Loss ratio"] = keep["loss_ratio"].map(lambda v: f"{v:.3f}")
    keep["Relative"] = keep["rel_loss_ratio"].map(lambda v: f"{v:.3f}")
    keep["DIR"] = keep["dir"].map(lambda v: f"{v:.3f}")
    keep["Premium"] = keep["premium_per_policy"].map(lambda v: f"{v:,.0f}")
    keep["n"] = keep["n"].map(lambda v: f"{int(v):,}")
    keep = keep[["Attribute", "group", "n", "Loss ratio", "Relative", "DIR", "Premium"]]
    keep.columns = ["Attribute", "Group", "N", "Loss ratio", "Relative LR", "DIR", "Premium per policy"]
    write(keep, "tab10_groups",
          "Group-level pricing outcomes under the full near-miss tariff.",
          "tab:groups",
          notes="Relative LR is the group loss ratio divided by the portfolio loss ratio. DIR is the premium share divided by the policy share. Premium is the pure premium in Canadian dollars.",
          col_spec="llrrrrr")

    # Table 11: external validation
    ext = pd.read_csv(TABLES / "table23_external_coefficients.csv")
    names = {
        "braking_score_10": "Braking score (per 10 points)",
        "acceleration_score_10": "Acceleration score (per 10 points)",
        "corner_score_10": "Cornering score (per 10 points)",
        "night_share": "Night driving share",
        "log_time": "Log driving time",
        "log_dist": "Log distance",
        "insured_age": "Age",
        "C(insured_gender)[T.M]": "Male",
    }
    ext = ext[ext.Term.isin(names)].copy()
    ext["Term"] = ext["Term"].map(names)
    ext["OR (95\\% CI)"] = ext.apply(
        lambda r: f"{r.OR:.3f} ({r.CI_low:.3f}, {r.CI_high:.3f})", axis=1)
    ext["p"] = ext["p"].map(lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}")
    ext = ext[["Term", "OR (95\\% CI)", "p"]]
    write(ext, "tab11_external",
          "Real-data external validation: logistic claim model for the French portfolio (n = 1,177).",
          "tab:external",
          notes="Heteroskedasticity-robust standard errors. The overall driving score enters a separate specification and has OR 0.850 (0.759, 0.951).",
          col_spec="p{6.0cm}p{5.0cm}r")

    # Appendix tables
    win = pd.read_csv(TABLES / "table08_scoring_windows.csv")
    win["Prior"] = win["prior_mode"].map({"portfolio": "Portfolio", "last_year": "Last year"})
    win["Gini"] = win["gini_mean"].map(lambda v: f"{v:.4f}")
    win["Volatility"] = (win["premium_volatility"] * 100).map(lambda v: f"{v:.2f}")
    win["Top quintile"] = win["lr_top_quintile"].map(lambda v: f"{v:.3f}")
    win["Bottom quintile"] = win["lr_bottom_quintile"].map(lambda v: f"{v:.3f}")
    win = win[["window_days", "Prior", "Gini", "Volatility", "Top quintile", "Bottom quintile"]]
    win.columns = ["Window (days)", "Prior", "Gini", "Volatility (\\%)", "LR top quintile", "LR bottom quintile"]
    write(win, "tabA1_windows",
          "Scoring-window sensitivity: rank accuracy, premium volatility, and cross-subsidy.",
          "tab:windows",
          notes="Two hundred Monte Carlo replications per window. Volatility is the standard deviation of the change in log premium between two consecutive windows.",
          col_spec="rlrrrr")

    diag = pd.read_csv(TABLES / "glm_diagnostics.csv")
    diag_out = pd.DataFrame([{
        "NB2 $\\alpha$ (moments)": f"{diag.alpha_mom.iloc[0]:.2e}",
        "Dispersion test p": f"{diag.dispersion_test_p.iloc[0]:.3f}",
        "Poisson AIC": f"{diag.poisson_aic.iloc[0]:,.1f}",
        "ZIP AIC": f"{diag.zip_aic.iloc[0]:,.1f}",
        "Zero share": f"{diag.share_zero.iloc[0]*100:.1f}\\%",
    }])
    write(diag_out, "tabA2_diag",
          "Frequency-model diagnostics.",
          "tab:diag",
          notes="The NB2 variance parameter is at the Poisson boundary; ZIP does not improve AIC.",
          col_spec="lllll")

    stab = pd.read_csv(TABLES / "table12_control_stability.csv")
    stab.columns = ["Control set", "Effect per SD"]
    write(stab, "tabA3_stability",
          "Coefficient stability for harsh braking across control sets.",
          "tab:stability",
          notes="Each row is a separate double/debiased machine-learning fit.",
          col_spec="lr")

    una = pd.read_csv(TABLES / "table19_unaware_model.csv")
    una["Attribute"] = una["attribute"].map({
        "sex": "Sex", "region": "Region", "car_use": "Vehicle use",
        "age_group": "Age group", "credit_quartile": "Credit quartile"})
    una["Aware"] = una["lr_aware"].map(lambda v: f"{v:.3f}")
    una["Unaware"] = una["lr_unaware"].map(lambda v: f"{v:.3f}")
    una = una[["Attribute", "group", "n", "Aware", "Unaware"]]
    una.columns = ["Attribute", "Group", "N", "Loss ratio (aware)", "Loss ratio (unaware)"]
    write(una, "tabA4_unaware",
          "Loss ratios before and after removing protected attributes from all tariff components.",
          "tab:unaware",
          notes="Removing sex, region, vehicle use, and territory does not eliminate the group gaps.",
          col_spec="llrrr")

    alt = pd.read_csv(TABLES / "tableA5_alt_index.csv")
    alt["IRR"] = alt["IRR per SD"].map(lambda v: f"{v:.3f}")
    alt["Gini"] = alt["Gini"].map(lambda v: f"{v:.4f}")
    alt["Deviance"] = alt["Deviance"].map(lambda v: f"{v:.4f}")
    alt = alt[["Index", "IRR", "Gini", "Deviance"]]
    write(alt, "tabA5_alt",
          "Alternative near-miss constructions.",
          "tab:altindex",
          notes="Each row is a separate Poisson model with traditional factors, driving context, and the alternative index.",
          col_spec="lrrr")

    off = pd.read_csv(TABLES / "tableA6_offset.csv")
    off["IRR"] = off["NMI IRR"].map(lambda v: f"{v:.3f}")
    off["Gini"] = off["Gini"].map(lambda v: f"{v:.4f}")
    off["Deviance"] = off["Deviance"].map(lambda v: f"{v:.4f}")
    off = off[["Offset", "IRR", "Gini", "Deviance"]]
    write(off, "tabA6_offset",
          "Exposure-offset robustness.",
          "tab:offset",
          notes="The near-miss incidence-rate ratio and test-sample fit under a policy-year offset and a mileage offset.",
          col_spec="lrrr")


    front = pd.read_csv(TABLES / "table26_fairness_selected.csv")
    front = front[front.label.isin(["Baseline", "delta=0.300", "delta=0.250",
                                    "delta=0.200", "delta=0.193"])].copy()
    front["Scenario"] = front.label.map({
        "Baseline": "Baseline",
        "delta=0.300": "Tolerance 0.30",
        "delta=0.250": "Tolerance 0.25",
        "delta=0.200": "Tolerance 0.20",
        "delta=0.193": "Minimum gap",
    })
    front["theta_s"] = front.theta.map(lambda v: f"{v:.3f}")
    front["phi_s"] = front.phi.map(lambda v: f"{v:.1f}")
    front["gini_s"] = front.gini_amt.map(lambda v: f"{v:.4f}")
    front["maxgap_s"] = front.max_gap_prot.map(lambda v: f"{v:.3f}")
    front["car_s"] = front.gap_car_use.map(lambda v: f"{v:.3f}")
    front["age_s"] = front.gap_age_group.map(lambda v: f"{v:.3f}")
    front["credit_s"] = front.gap_credit_quartile.map(lambda v: f"{v:.3f}")
    front = front[["Scenario", "theta_s", "phi_s", "gini_s", "maxgap_s",
                   "car_s", "age_s", "credit_s"]]
    front.columns = ["Scenario", "$\\theta$", "$\\phi$", "Gini",
                     "Max gap", "Car use", "Age", "Credit"]
    write(front, "tab12_fairness_frontier",
          "Fairness-constrained pricing frontier.",
          "tab:fairness_frontier",
          notes="Gini is computed against claim amounts. Gaps are maximum absolute deviations of relative group loss ratios from one across sex, region, vehicle use, and age group. Credit quartile is reported separately as a non-protected proxy. The constrained tariff at tolerance 0.20 is used in Figure~\ref{fig:fairness_frontier}.",
          col_spec="lrrrrrrr")

    fg = pd.read_csv(TABLES / "table27_fairness_groups_compare.csv")
    fg["Attribute"] = fg.attribute.map({
        "sex": "Sex", "region": "Region", "car_use": "Vehicle use",
        "age_group": "Age group", "credit_quartile": "Credit quartile"})
    fg["Base"] = fg.relative_lr_baseline.map(lambda v: f"{v:.3f}")
    fg["Const"] = fg.relative_lr_constrained.map(lambda v: f"{v:.3f}")
    fg = fg[["Attribute", "group", "Base", "Const"]]
    fg.columns = ["Attribute", "Group", "Baseline", "Constrained"]
    write(fg, "tabA7_fairness_groups",
          "Group relative loss ratios under the baseline and constrained tariffs.",
          "tab:fairness_groups_appendix",
          notes="Relative loss ratio is the group loss ratio divided by the portfolio loss ratio. The constrained tariff corresponds to tolerance 0.20 in Table 12.",
          col_spec="llrr")


    # Table 13: fixed-model frontier vs re-estimated frequency
    sm = pd.read_csv(TABLES / "table26_fairness_selected.csv")
    base = sm[sm.label == "Baseline"].iloc[0]
    con = sm[sm.label == "delta=0.200"].iloc[0]
    re = pd.read_csv(TABLES / "table29_frontier_reestimate.csv")
    re = re[re.theta.round(3) == 0.975].iloc[0]
    rows = [
        ("Fixed-model baseline", base.theta, base.gini_amt, base.max_gap_prot,
         base.gap_car_use, base.gap_age_group, base.gap_credit_quartile),
        ("Fixed-model, $\\theta=0.975$", con.theta, con.gini_amt,
         con.max_gap_prot, con.gap_car_use, con.gap_age_group,
         con.gap_credit_quartile),
        ("Re-estimated, $\\theta=0.975$", re.theta, re.Gini,
         re["Max protected gap"], re.gap_car_use, re.gap_age_group,
         re.gap_credit_quartile),
    ]
    out = pd.DataFrame([{
        "Scenario": r[0],
        "$\\theta$": f"{r[1]:.3f}",
        "Gini": f"{r[2]:.4f}",
        "Max gap": f"{r[3]:.3f}",
        "Car use": f"{r[4]:.3f}",
        "Age": f"{r[5]:.3f}",
        "Credit": f"{r[6]:.3f}",
    } for r in rows])
    write(out, "tab13_reestimate",
          "Fixed-model frontier versus re-estimated frequency model.",
          "tab:fairness_reestimate",
          notes="The first two rows hold the non-NMI coefficients fixed at the baseline estimates; the third row fixes $\\theta=0.975$ and re-estimates the remaining frequency coefficients by Poisson maximum likelihood (severity and positive-payment components are held at their baseline estimates). Gini is against claim amounts; gaps are maximum absolute deviations of relative group loss ratios from one. Sex and region gaps are below 0.10 in all three rows.",
          col_spec="lrrrrrr")

    sp = pd.read_csv(TABLES / "table28_spline_dml.csv")
    sp_out = pd.DataFrame([{
        "Model": sp.Model.iloc[0],
        "Average effect": f"{sp['Average effect'].iloc[0]:.4f}",
        "95\\% CI": f"({sp['CI low'].iloc[0]:.4f}, {sp['CI high'].iloc[0]:.4f})",
        "Nonlinearity p": "$<$0.001" if sp['Nonlinearity p'].iloc[0] < 0.001 else f"{sp['Nonlinearity p'].iloc[0]:.3f}",
        "Knots": sp.Knots.iloc[0],
    }])
    write(sp_out, "tabA9_spline",
          "Piecewise-linear double/debiased machine-learning estimate for harsh braking.",
          "tab:spline_dml",
          notes="Five-fold cross-fitting with gradient-boosted nuisance functions; heteroskedasticity-robust standard errors. The linear DML estimate in Table 8 is 0.0107 (95\\% CI 0.0087--0.0126).",
          col_spec="lrrrl")

    cr = pd.read_csv(TABLES / "table30_credibility.csv")
    cr_out = pd.DataFrame({
        "Index": cr["Index"],
        "Mean": cr["Mean rate"].map(lambda v: "" if pd.isna(v) else f"{v:,.1f}"),
        "Var.": cr["Between variance"].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}"),
        "$k_{\\mathrm{BS}}$": cr["k_BS (miles)"].map(lambda v: f"{v:,.1f}"),
        "Grid (LY)": cr["k_grid (last-year)"].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}"),
        "Grid (PF)": cr["k_grid (portfolio)"].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}"),
    })
    write(cr_out, "tabA10_credibility",
          "B{\\\"u}hlmann--Straub credibility calibration of the scoring-window parameter.",
          "tab:credibility",
          notes="For event rates, $k=\\mu/\\tau^2$ in miles, where $\\mu$ is the mean event rate per 1,000 miles and $\\tau^2$ is the between-policy variance. For the composite NMI, $k$ is estimated by simulation from the 90-day window NMI variance. The grid $k$ minimizes the Gini in the scoring-window simulation; LY = last-year prior, PF = portfolio prior.",
          col_spec="lrrrrr")

    print("Tables written to", OUT)


if __name__ == "__main__":
    main()
