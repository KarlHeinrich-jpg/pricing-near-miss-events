# HANDOFF — Insurance UBI / Near-Miss Telematics Paper

**Snapshot date:** 2027-01-01  
**Project root:** `/Users/yilewang/workspace/10-projects/28-insurance`

---

## 1. Paper identity

- **Title:** *Near-Miss Telematics in Usage-Based Insurance: Risk Prediction, Pricing, and Fairness*
- **Authors:** Kangcheng Mei (first author), Yile Wang (second author, corresponding author)
- **Affiliation:** School of Economics, Beijing Technology and Business University, Beijing, China
- **Emails:** Kangcheng Mei `2501060201@st.btbu.edu.cn`; Yile Wang `2401050128@st.btbu.edu.cn`
- **Target journal:** *Risks* (MDPI), Article
- **Selected Research Topic / Special Issue in the submission form:** *Advances in Risk Management, Insurance and Actuarial Science*
- **Manuscript metadata currently:** 35 pages, `pubyear=2027`, `pubvolume=15`, published date 1 January 2027
- **JEL Classification:** removed (do not add back)
- **GenAI disclosure:** the user explicitly said **not** to add a GenAI statement / not to change that form item; do not touch it unless asked again.

## 2. Current deliverables

### Local files (all current)

- `manuscript/main.pdf` — 33-page compiled PDF (includes new Figure 1 study-framework flowchart)
- `manuscript/main.tex` — LaTeX source
- `manuscript/sections/` — section files
- `manuscript/Definitions/` — latest MDPI template files (mdpi.cls v7.0a, mdpi_chicago.bst, journalnames.tex, logos)
- `manuscript/references.bib` — includes Bühlmann (1967), Bühlmann & Straub (1970)
- `results/figures/fig00_framework.{pdf,png}` — black-and-white vertical study flowchart (Figure 1, research-flowchart kit / boxflow engine)
- `results/figures/fig00_graphical_abstract.{pdf,png}` — black-and-white vertical graphical abstract (separate submission asset; no heading inside image)
- `cover_letter/cover_letter.pdf` — 1-page cover letter
- `cover_letter/cover_letter.tex`

### `submission/` folder (local, gitignored)

- `Risks_manuscript_Mei_Wang.pdf`
- `Risks_cover_letter_Mei_Wang.pdf` / `Risks_cover_letter_Mei_Wang.txt`
- `Risks_graphical_abstract_Mei_Wang.pdf` / `.png` (MDPI graphical abstract, 2204 × 2265 px at 400 dpi; black-and-white vertical flowchart)
- `Risks_manuscript_source_Mei_Wang.zip` (~4.6 MB, MDPI SuSy-ready LaTeX source: single flattened `template.tex` (official template main-file name, all sections and tables inlined, first entry in the zip), `Definitions/` (mdpi.cls v7.0a, 2026-12-15), `figures/`, `references.bib`, `template.bbl`, compiled `template.pdf`)
- `Risks_replication_Mei_Wang.zip` (~52 MB, code + data + results)
- `Risks_submission_Mei_Wang.zip` (~53 MB, full package)
- Staging folders: `Risks_submission_Mei_Wang/`, `manuscript_stage/`, `replication_stage/`, `cover_letter/`

### GitHub

- **Repo:** https://github.com/KarlHeinrich-jpg/pricing-near-miss-events
- **Visibility:** public
- **Account:** `KarlHeinrich-jpg` (Yile Wang)
- **Default branch:** `main`
- **Latest commit:** `1878490` — *Add study framework figure and graphical abstract*
- **Release:** https://github.com/KarlHeinrich-jpg/pricing-near-miss-events/releases/tag/v1.0
  - Release ID: `480224775`
  - Assets: cover letter PDF, manuscript PDF, graphical abstract PDF/PNG, manuscript source ZIP, replication ZIP, full submission ZIP
  - All five original assets were replaced and the graphical abstract PDF/PNG added on 1 January 2027.

The repository contains the root source/data/results; **`submission/` is gitignored** and its ZIPs are only in the release assets and local folder. Do not commit `submission/`.

## 3. Key empirical results (current manuscript)

### Prediction / ML

- Traditional Poisson: Gini **0.346**
- + driving context: Gini **0.537**
- + NMI: Gini **0.565**, NMI IRR **1.83 per SD**
- LightGBM: deviance 0.172, Gini 0.749
- XGBoost: 0.165, Gini 0.766
- CatBoost: 0.164, Gini 0.761
- CANN: 0.222, Gini 0.608
- Boosting calibration factors: 1.46 (LightGBM), 1.35 (XGBoost), 1.29 (CatBoost); compact model 1.24
- A Poisson log-linear recalibration of LightGBM gives slope **1.00**, intercept 0.29 → level shift, not ranking distortion. This is reported in Results 4.1 / Appendix A.1.

### DML / causal language

- **Language policy:** use “conditional association” / “confounder-adjusted association”; avoid “raises” / “causal effect” claims on synthetic data. “Causal forest” as a method name is fine.
- Harsh braking: **+0.0107** claims/policy-year per SD (95% CI 0.0087–0.0126), ~+22%
- Composite NMI: **+0.0211** (+43%)
- Night driving: **0.0639** (95% CI −0.046 to 0.174, p=0.254) — described as imprecise, cannot rule out meaningful effects
- Credit score: −0.0129 (−26%); urban: +0.0061 (+12%)
- E-values: braking 1.73, NMI 2.21, credit 2.05 — described as moderate
- Placebo mean 0.00007 (95% interval −0.0010 to 0.0009)
- Piecewise-linear DML: average effect **0.0115** (0.0094–0.0136); nonlinearity Wald p<0.001; slope 0.002 below first knot, 0.023 above second. Table A9.

### Dynamic pricing

- Static LR treated 0.923 → quarterly-updated 0.970; untreated 0.995 → 0.998
- Premium volatility 2.1%; detection lag 1.09 quarters
- Explicitly framed as a **mechanical illustration of tariff responsiveness, not an evaluation of dynamic pricing**; no adverse selection/moral hazard/strategic gaming modeled.

### Fairness

- Proxy AUC (telematics only): region 0.804, age≤25 0.823, commercial 0.856, high credit 0.703, sex 0.657
- Group relative LRs baseline: Female 0.906, Male 1.079; Rural 0.924, Urban 1.015; Farmer 0.643, Private 1.005, Commute 0.989, Commercial 1.189; 16–25 1.194; 66+ 0.856; credit Q1 1.214, Q3 0.545
- Farmer group n=238, 3 claims — handled explicitly as small-sample unstable
- Unaware tariff does not close gaps; rural gap widens; Farmer LR moves 0.643→0.201 (do not overinterpret magnitude)

### Fairness-constrained pricing frontier (new, 4.6 + Table 12/13 + Fig. 7)

- Fixed-model baseline: max protected gap **0.357**, Gini **0.6345**
- Fixed-model θ=0.975: gap **0.197**, Gini **0.6305** (cost 0.004)
- Tolerance 0.30: θ=0.750, Gini 0.6345 (essentially free)
- Minimum gap 0.193 at θ=1.0; Gini 0.6298
- **Re-estimation check (Table 13):** fix θ=0.975 and re-estimate remaining frequency coefficients by Poisson ML → max gap returns to **0.360**, Gini **0.6269**; credit gap remains 0.455. This is the key caveat: the fairness gain is a **partial-equilibrium fixed-model result**, not a one-dimensional reweighting. **Do not revert to the old headline that θ reweighting alone fixes fairness.**
- Proposition 1: `∂ log RLR_g/∂θ = −φ \tilde N_g`; Proposition 2: local second-order Gini cost under alignment + `G'(β)=0`. Both are fixed-model statements; Appendix A.11 has proofs.

### Credibility calibration (Appendix A.10)

- Bühlmann–Straub `k = μ/τ²`
- Accelerating 12.7 mi, Braking 16.9 mi, Turning 0.3 mi; composite NMI k≈68 mi (simulation)
- Grid k: 2,000 (last-year prior) / 10,000 (portfolio prior)
- Gini surface flat in k → grid k is a stability/volatility choice, not MSE-optimal credibility.

### French validation

- Moved out of main Results into **Appendix A.8** (Table A8 + Figure A1)
- n=1,177, claim rate 13.4%; traditional AUC 0.596 → +telematics 0.609; drive-score OR 0.850 (0.759–0.951), p=0.004; CV AUC 0.573 vs 0.572
- Main text has only a one-sentence pointer to Appendix A.8.

## 4. Code pipeline

Run from project root with `.venv`:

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

Key scripts:

- `01_prepare.py`: clean data, build NMI, 70/15/15 split → `data/processed/model_data.parquet`
- `02_glm.py`: Poisson/NB/ZIP, Gamma severity, two-part pure premium → `table03–06`
- `03_ml.py`: LightGBM/XGBoost/CatBoost/Tweedie; SHAP/ALE → `table07`, `shap_values.npy`
- `03b_cann.py`: CANN → `table07b_cann.csv`
- `03c_interpret.py`: compact model → `lgbm_compact_*`, `shap_compact_*`
- `04_dynamic.py`: scoring windows + behaviour shock → `table08–10`
- `05_causal.py`: DML/causal forest/placebo/E-value → `table11–14`
- `06_fairness.py`: proxy AUC, group LRs, unawareness, decomposition → `table15–20`
- `07_external.py`: French validation → `table21–23`
- `08_figures.py`: all figures, including `fig08_fairness_frontier`
- `09_tables.py`: all manuscript LaTeX tables, including `tab12_fairness_frontier`, `tab13_reestimate`, `tabA7`, `tabA9_spline`, `tabA10_credibility`
- `10_robust.py`: alternative NMI / offset
- `11_fairness_pricing.py`: grid/Pareto frontier → `table24–27`, `fairness_pricing_summary.json`
- `12_spline_dml.py`: piecewise-linear DML → `table28`, `spline_dml_summary.txt`
- `13_frontier_reestimate.py`: re-estimation check → `table29`
- `14_credibility.py`: BS k table → `table30`
- `15_abstract_figures.py`: black-and-white vertical study flowchart (Figure 1, `fig00_framework`) and vertical graphical abstract (`fig00_graphical_abstract`), built with the vendored research-flowchart `boxflow` layout engine (`code/boxflow.py`); Times New Roman embedded, vector PDF + PNG

## 5. Compile / rebuild / push commands

### Compile manuscript

```bash
cd /Users/yilewang/workspace/10-projects/28-insurance/manuscript
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Rebuild submission package and ZIPs

```bash
cd /Users/yilewang/workspace/10-projects/28-insurance
cp manuscript/main.tex manuscript/main.pdf manuscript/main.bbl manuscript/references.bib submission/Risks_submission_Mei_Wang/manuscript/
cp -R manuscript/sections/* submission/Risks_submission_Mei_Wang/manuscript/sections/
# ... sync cover letter, code, data, results similarly (or copy the whole root staging)
cd submission
rm -f Risks_submission_Mei_Wang.zip Risks_manuscript_source_Mei_Wang.zip Risks_replication_Mei_Wang.zip
zip -r -q Risks_submission_Mei_Wang.zip Risks_submission_Mei_Wang
(cd manuscript_stage && zip -r -q ../Risks_manuscript_source_Mei_Wang.zip .)
(cd replication_stage && zip -r -q ../Risks_replication_Mei_Wang.zip .)
cp Risks_submission_Mei_Wang/manuscript/main.pdf Risks_manuscript_Mei_Wang.pdf
cp Risks_submission_Mei_Wang/cover_letter/cover_letter.pdf Risks_cover_letter_Mei_Wang.pdf
```

### Git / GitHub

- Current branch `main`; latest pushed commit `1878490` (working tree then clean; `HANDOFF.md` is local/untracked).
- Push can be flaky; use HTTP/1.1 and retry:

```bash
cd /Users/yilewang/workspace/10-projects/28-insurance
git add -A
git commit -m "..."
GIT_TERMINAL_PROMPT=0 git -c http.version=HTTP/1.1 push origin main
```

- GitHub credentials are in macOS Keychain (`KarlHeinrich-jpg`); no `gh` CLI installed. Git push uses keychain.
- Update release assets via GitHub API (release ID `480224775`) if the manuscript/ZIPs change:
  - list asset IDs: `GET /repos/KarlHeinrich-jpg/pricing-near-miss-events/releases/480224775/assets`
  - delete old asset: `DELETE /repos/.../releases/assets/{id}`
  - upload: `POST https://uploads.github.com/repos/.../releases/480224775/assets?name=...`
  - auth: `curl -u "$user:$pass"` with keychain credential.
- `submission/` is in `.gitignore`; do not commit ZIPs.

## 6. Important decisions / constraints

1. **Synthetic data:** `catelematic13` is synthetic; all causal language must remain “conditional association” / “confounder-adjusted”, not “raises” / “causal effect”. The synthetic benchmark is stated in Data and Methods.
2. **Night driving:** do not call it null/no effect; it is imprecise (CI −0.046 to 0.174). Keep “cannot rule out economically meaningful effects”.
3. **Frontier:** keep the re-estimation caveat prominently (Table 13, Abstract, Intro, Discussion, Conclusion, Cover Letter). The fixed-model frontier is a diagnostic, not a policy recipe.
4. **NMI weighting:** weighted vs unweighted predictive performance is equivalent; weighted version retained for properties. Do not claim weighted predicts better.
5. **French validation:** Appendix A.8 only; abstract/conclusion/main text do not emphasize it.
6. **Dynamic pricing:** explicitly mechanical illustration; no adverse selection/moral hazard/gaming modeled.
7. **JEL:** removed.
8. **GenAI:** per user instruction, do not add/change GenAI disclosure.
9. **Year/volume:** currently 2027 / Volume 15, published date 1 January 2027. If the user wants 2026 / Volume 14, change `\pubyear`, `\pubvolume`, `\datepublished` in `manuscript/main.tex`, `CITATION.cff`, `README.md`, and cover letter date.
10. **Authors:** Kangcheng Mei first, Yile Wang second/corresponding. Author contributions in `main.tex` reflect: K.M. and Y.W. conceived; Y.W. software/formal analysis/data curation/original draft; K.M. validation/investigation/review; both project administration; Y.W. supervision. CRediT checkboxes in MDPI form matched this earlier.

## 7. Open items / suggested next steps

- **MDPI submission:** the form had already been filled with an earlier version. The user needs to replace `manuscript.v1.pdf`, `manuscript.v1.zip`, `coverletter.v1.pdf`, and `supplementary.v1.zip` with the latest files in `submission/`.
- **Data Availability Statement in the form:** manuscript statement now says:
  > The data and code that support the findings of this study are openly available in the GitHub repository “pricing-near-miss-events” at https://github.com/KarlHeinrich-jpg/pricing-near-miss-events (accessed on 13 December 2026). The repository contains Python 3.9 code and LaTeX source and is archived as release v1.0. The raw data are distributed in the CASdatasets R package.
  Update the form if it still has the older template.
- **SuSy metadata fields:** `submission/Risks_susy_metadata.txt` contains the title, authors, affiliation, abstract and keywords to paste into SuSy Steps 1–2 if automatic recognition leaves the fields blank. The source zip uses the official `template.tex` root filename and latest `Definitions/mdpi.cls` (v7.0a, 2026-12-15); the compiled PDF also carries title/author/abstract/keywords in its metadata.
- **MDPI graphical abstract:** upload `submission/Risks_graphical_abstract_Mei_Wang.png` (and `.pdf`) as a separate file; MDPI requires at least 560 × 1100 px (h × w) and no "Graphical Abstract" heading inside the image. The file is not embedded in `main.pdf`, in line with MDPI formatting.
- **Figure numbering after the new Figure 1:** framework = Figure 1, near-miss = Figure 2, SHAP = 3, ALE = 4, dynamic = 5, causal = 6, fairness = 7, frontier = 8; appendix French figure = Figure A1. Hard-coded `Figure~3` references were replaced by `\ref{fig:ale}` and the Table 12 note now uses `\ref{fig:fairness_frontier}`.
- **Optional future work:** group-aware tariff (explicit group-specific multipliers), structural model of contract choice/dynamic pricing, Zenodo DOI for release v1.0, compress appendix if journal length becomes an issue.
- **If editing the paper further:** after changes, recompile, rebuild the three ZIPs, update the release assets, and push to `main`.

## 8. Directory map

```
28-insurance/
├── manuscript/           main.tex, main.pdf, sections/, references.bib, MDPI class files
├── cover_letter/         cover_letter.tex/pdf
├── code/                 01–15 + 03b/03c, config.py, utils.py
├── data/raw/             catelematic13.rda, fretelematic.rda, catelematic13.md
├── data/processed/       model_data.parquet, predictions, SHAP, frontier summary, etc.
├── results/figures/      fig00–fig08 (PDF+PNG), incl. framework and graphical abstract
├── results/tables/       raw result CSVs + manuscript/*.tex
├── submission/           local-only submission ZIPs and staging folders (gitignored)
├── README.md             replication README
├── CITATION.cff          2027 citation metadata
├── LICENSE.txt
└── HANDOFF.md            this file
```
