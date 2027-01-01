# Near-Miss Telematics in Usage-Based Insurance: Risk Prediction, Pricing, and Fairness

Replication package for the manuscript *"Near-Miss Telematics in Usage-Based Insurance: Risk Prediction, Pricing, and Fairness"* (target journal: *Risks*, MDPI).

## What the project does

The project builds an intensity-weighted **near-miss index (NMI)** from the public Canadian `catelematic13` telematics portfolio (100,000 policies), then studies the index along four dimensions:

1. **Predictive value** — Poisson, negative-binomial, zero-inflated, Gamma severity, two-part pure premium, LightGBM, XGBoost, CatBoost, and CANN.
2. **Interpretability** — SHAP and accumulated local effects (ALE) for a compact boosting model.
3. **Dynamic pricing** — Monte Carlo scoring-window analysis and a mid-year behaviour-shock simulation.
4. **Causal content and fairness** — double/debiased machine learning (DML), causal forests, placebo tests, E-values, proxy-predictability AUCs, group loss ratios, equalized odds, and an unawareness test.
5. **Fairness-constrained pricing** — constrained reweighting of the near-miss weight and premium compression, tracing the accuracy–fairness frontier, with propositions on the local structure of the frontier and a re-estimation check.
6. **Credibility calibration** — Bühlmann–Straub derivation of the scoring-window parameter and comparison with the grid value.

A small real French telematics portfolio (`fretelematic`, n = 1,177) provides a directional external validation.

## Data

Both datasets are distributed in the `CASdatasets` R package and are stored in `data/raw/`:

- `catelematic13.rda` — synthetic Canadian UBI portfolio (100,000 × 52), generated from a real Co-operators program; see So, Boucher, and Valdez (2021), *Risks* 9(4), 58.
- `fretelematic.rda` — real French motor TPL portfolio (1,177 × 16) with a binary claim indicator.

The files are read with the pure-Python `rdata` package; no R installation is required. The original data are publicly available from the `CASdatasets` GitHub repository (`dutangc/CASdatasets`).

## Environment

Python 3.9 was used. Create a virtual environment and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The manuscript uses the MDPI LaTeX class. The files `mdpi.cls`, `journalnames.tex`, `chicago2.bst`, and the placeholder logo EPS files are in `manuscript/`. Compile with:

```bash
cd manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Reproducing the analysis

Run the scripts from the project root in this order:

| Script | Purpose | Main outputs |
|---|---|---|
| `code/01_prepare.py` | Clean data, build NMI, split 70/15/15 | `data/processed/model_data.parquet`, `results/tables/table01–02` |
| `code/02_glm.py` | Poisson/NB/ZIP, Gamma severity, two-part premium | `table03–06`, `test_predictions_glm.csv` |
| `code/03_ml.py` | LightGBM, XGBoost, CatBoost, Tweedie; SHAP/ALE | `table07`, `lgbm_*`, `shap_values.npy` |
| `code/03b_cann.py` | Combined actuarial neural network | `table07b_cann.csv`, `test_predictions_cann.csv` |
| `code/03c_interpret.py` | Compact interpretable boosting model | `lgbm_compact_*`, `shap_compact_*` |
| `code/04_dynamic.py` | Scoring windows + behaviour shock | `table08–10` |
| `code/05_causal.py` | DML ATEs, causal forest, placebo, E-values | `table11–14`, `cate_brake.csv` |
| `code/06_fairness.py` | Proxy AUC, loss ratios, unawareness, decomposition | `table15–20` |
| `code/07_external.py` | French real-data validation | `table21–23` |
| `code/08_figures.py` | Main manuscript figures (PDF + PNG) | `results/figures/fig01–08` |
| `code/09_tables.py` | Compact LaTeX tables | `results/tables/manuscript/*.tex` |
| `code/10_robust.py` | Alternative NMI constructions and exposure offsets | `tableA5–A6` |
| `code/11_fairness_pricing.py` | Fairness-constrained pricing grid and Pareto frontier | `table24–27`, `fig08` |
| `code/12_spline_dml.py` | Piecewise-linear DML robustness check | `table28` |
| `code/13_frontier_reestimate.py` | Re-estimation check for the frontier | `table29` |
| `code/14_credibility.py` | Bühlmann–Straub calibration of k | `table30` |
| `code/15_abstract_figures.py` | Black-and-white vertical study flowchart (Figure 1) and graphical abstract (uses vendored `code/boxflow.py`) | `results/figures/fig00_framework.*`, `fig00_graphical_abstract.*` |

Example:

```bash
source .venv/bin/activate
python code/01_prepare.py
python code/02_glm.py
python code/03_ml.py
python code/03b_cann.py
python code/03c_interpret.py
python code/04_dynamic.py
python code/05_causal.py
python code/06_fairness.py
python code/07_external.py
python code/08_figures.py
python code/09_tables.py
python code/10_robust.py
python code/11_fairness_pricing.py
python code/12_spline_dml.py
python code/13_frontier_reestimate.py
python code/14_credibility.py
python code/15_abstract_figures.py
```

The random seed is `20240613`. Monte Carlo simulations use 150–200 replications; the DML placebo uses 12 permutations. Runtime is roughly 20–40 minutes on a laptop, dominated by the boosting and DML steps.

## Key results

- The NMI adds **0.028 Gini points** over traditional factors and driving context (0.537 → 0.565); the Poisson IRR is **1.83** per SD. Boosting reaches **0.75–0.77** after validation-sample recalibration (factors 1.29–1.46); CANN reaches 0.61.
- DML: harsh braking is associated with **0.011 more claims per policy-year per SD (+22%)**; the composite index with **+43%**. Night driving is imprecisely estimated; credit score and urban location are strong but non-manipulable proxies. A piecewise-linear DML gives an average effect of 0.0115 and rejects linearity (p<0.001).
- A quarterly-updated premium moves the treated group's loss ratio from **0.923 to 0.970** within about one quarter after a 30% braking improvement, at a cost of **2.1% premium volatility**.
- Telematics predicts region (**AUC 0.80**), age ≤ 25 (**0.82**), and commercial vehicle use (**0.86**). Removing protected attributes does not close group loss-ratio gaps; the rural gap widens from 0.923 to 0.881.
- The French real-data check is directional: the overall driving score has OR **0.850** (0.759–0.951) per 10 points, but the telematics block does not improve cross-validated AUC in the small sample.
- A fixed-model reweighting that raises the near-miss weight from 0.605 to 0.975 reduces the maximum protected-group loss-ratio gap from **0.357 to 0.197** at a Gini cost of **0.004**; a tolerance of 0.30 costs essentially no Gini. Re-estimating the remaining coefficients with the higher weight returns the gap to **0.360** and lowers the Gini to **0.627**, so fairness is not a one-dimensional reweighting.
- The Bühlmann–Straub calibration gives $k\approx68$ miles for the composite NMI, far below the grid value (2,000–10,000 miles); the Gini surface is flat in $k$, so the grid value is a volatility/stability choice.

## Scope and limitations

- `catelematic13` is **synthetic**. Estimates describe the synthetic benchmark, not the insurer's actual policyholders. The manuscript states this explicitly.
- The public data are a **single policy-year cross-section** with no driver identifier. True driver fixed effects, within-year dynamics, and trip-level LSTM/Transformer models are not feasible. The dynamic pricing results are **simulations**, not estimates of realized dynamics.
- The French validation is small and uses aggregate scores; it checks sign and joint significance, not the full near-miss construction.
- The causal estimates rely on **selection on observables**. Placebo tests, control-set stability, a mileage positive control, and E-values probe robustness but do not eliminate unmeasured confounding.

## File map

```
code/                 analysis scripts (01–15, 03b, 03c)
data/raw/             catelematic13.rda, fretelematic.rda, documentation
data/processed/       model_data.parquet, predictions, SHAP arrays
results/figures/      fig00–fig08 (PDF + PNG), including framework and graphical abstract
results/tables/       raw result tables and manuscript LaTeX tables
manuscript/           main.tex, sections, references.bib, MDPI class files, compiled PDF
cover_letter/         cover letter (PDF + LaTeX source)
```

## Citation

If you use this code or these results, please cite the manuscript:

```bibtex
@article{mei2026pricing,
  title   = {Near-Miss Telematics in Usage-Based Insurance: Risk Prediction, Pricing, and Fairness},
  author  = {Mei, Kangcheng and Wang, Yile},
  journal = {Risks},
  year    = {2027},
  note    = {Manuscript submitted for publication}
}
```

See `CITATION.cff` for the machine-readable record.

## License and attribution

The analysis code is released for academic replication. The datasets remain under the terms of the `CASdatasets` package and the original data providers. Please cite So, Boucher, and Valdez (2021) when using `catelematic13`.
