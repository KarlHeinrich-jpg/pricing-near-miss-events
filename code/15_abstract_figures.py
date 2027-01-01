"""15_abstract_figures.py -- black-and-white vertical study flowchart (Figure 1)
and a vertical graphical abstract, drawn with the research-flowchart kit's
boxflow engine (Times New Roman, measured text widths, vector PDF + PNG,
greyscale-safe).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boxflow  # noqa: E402
from boxflow import Canvas  # noqa: E402
from config import FIGURES  # noqa: E402

# ---------------------------------------------------------------------------
# Fonts: Times New Roman on macOS / Windows / Linux
# ---------------------------------------------------------------------------
_WIN = Path(r"C:\Windows\Fonts")
_MAC = Path("/System/Library/Fonts/Supplemental")


def _first_existing(candidates, fallback):
    for c in candidates:
        if Path(c).exists():
            return str(c)
    return fallback


_TNR_REG = _first_existing(
    [_MAC / "Times New Roman.ttf", _WIN / "times.ttf"],
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf")
_TNR_BOLD = _first_existing(
    [_MAC / "Times New Roman Bold.ttf", _WIN / "timesbd.ttf"],
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf")
_TNR_ITAL = _first_existing(
    [_MAC / "Times New Roman Italic.ttf", _WIN / "timesi.ttf"],
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf")

boxflow.FONTS["en"] = {
    "regular": _TNR_REG,
    "bold": _TNR_BOLD,
    "italic": _TNR_ITAL,
    "latin": _TNR_REG,
}

PAGE_W = 140.0      # mm, matches the MDPI text width (394 pt)
MARGIN = 6.0
FULL_W = PAGE_W - 2 * MARGIN
ARROW_GAP = 6.2


# ---------------------------------------------------------------------------
# Content: study-design flowchart (Figure 1)
# ---------------------------------------------------------------------------
S1 = ("1.  Data",
      "catelematic13 synthetic Canadian UBI portfolio: 100,000 policies, "
      "52 variables (2013–2016); claim count and aggregate claim amount; "
      "stratified 70/15/15 split (train/validation/test). External directional "
      "check: French fretelematic portfolio (n = 1,177), Appendix A.8.")

S2 = ("2.  Near-miss index (NMI) and driving context",
      "Harsh acceleration (6 intensity bins), braking (6 bins), and turning "
      "(5 bins) per 1,000 miles. Events are weighted by intensity k/k0, "
      "log-transformed, z-scored on the training sample, and averaged into the "
      "NMI. Driving context (log mileage, days used, night, rush-hour, and "
      "weekend shares) enters as controls.")

C1 = ("3a.  Risk prediction",
      "Poisson GLM: traditional → + context → + NMI. Gradient boosting "
      "(LightGBM, XGBoost, CatBoost), CANN, SHAP and ALE. Gini 0.346 → 0.537 "
      "→ 0.565; boosting 0.749–0.766; NMI IRR 1.83 per SD.")
C2 = ("3b.  Confounder-adjusted association",
      "DML with 5-fold cross-fitting, causal forest, piecewise-linear DML, "
      "placebo, E-values. Harsh braking +22% per SD; composite NMI +43%; "
      "night driving imprecise; credit and urban are non-manipulable proxies.")
C3 = ("3c.  Dynamic pricing",
      "Quarterly-updated NMI tariff with Bühlmann–Straub credibility; "
      "scoring-window sensitivity; 30% behaviour shock. Treated loss ratio "
      "0.923 → 0.970 within one quarter; premium volatility 2.1%.")
C4 = ("3d.  Fairness audit and frontier",
      "Proxy AUC 0.80–0.86, group loss ratios, unaware tariff, decomposition; "
      "constrained tariff and re-estimation check. Maximum protected gap "
      "0.357 → 0.197 at Gini cost 0.004; re-estimated gap 0.360.")

S4 = ("4.  Key finding",
      "Near-miss telematics improves risk ranking and responds to behaviour "
      "change, but fairness is not a one-dimensional reweighting: the "
      "fixed-model gap reduction returns to 0.360 when the remaining frequency "
      "coefficients are re-estimated.")

GROUP3 = "3.  Four parallel analyses (same data, same near-miss index)"


class StudyFlow(Canvas):
    def __init__(self):
        super().__init__(lang="en", page_w=PAGE_W)

    def _arrow(self, y, label):
        x = MARGIN + 14
        self.arrow([(x, y), (x, y + ARROW_GAP - 0.4)])
        self.arrow_label(x + 1.8, y + ARROW_GAP / 2, label, fs=7.6,
                         italic=True)

    def draw(self):
        x0 = MARGIN
        y = 0.0

        # 1. data
        y += self.box(x0, y, FULL_W, *S1, fs=8.4)
        self._arrow(y, "construct the index")
        y += ARROW_GAP

        # 2. index construction
        y += self.box(x0, y, FULL_W, *S2, fs=8.4)
        self._arrow(y, "estimate four analyses")
        y += ARROW_GAP

        # 3. four parallel analyses in a dashed frame
        def draw3(ix, iy, iw):
            gap = 4.0
            sub_w = (iw - gap) / 2
            h1 = max(self.box(ix, iy, sub_w, *C1, fs=8.0, title_fs=8.1),
                     self.box(ix + sub_w + gap, iy, sub_w, *C2, fs=8.0,
                              title_fs=8.1))
            y2 = iy + h1 + 2.4
            h2 = max(self.box(ix, y2, sub_w, *C3, fs=8.0, title_fs=8.1),
                     self.box(ix + sub_w + gap, y2, sub_w, *C4, fs=8.0,
                              title_fs=8.1))
            return h1 + 2.4 + h2

        y += self.titled_group(draw3, x0, y, FULL_W, GROUP3, fs=9.0, pad=2.6)
        self._arrow(y, "synthesise evidence")
        y += ARROW_GAP

        # 4. key finding band
        y += self.box(x0, y, FULL_W, *S4, fs=8.2, title_fs=8.3,
                      fill="#F2F2F2")
        return y + 1.5


# ---------------------------------------------------------------------------
# Content: vertical graphical abstract (same engine, key evidence only)
# ---------------------------------------------------------------------------
GA = [
    ("1.  Data and near-miss signal",
     "100,000 synthetic Canadian UBI policies; harsh acceleration, braking "
     "and turning in intensity bins per 1,000 miles, weighted and z-scored "
     "into the NMI. Claim rate rises from 2.1% to 7.4% across NMI quintiles "
     "(IRR 1.83 per SD)."),
    ("2.  Prediction",
     "Gini rises from 0.346 (traditional) to 0.537 (+ driving context) and "
     "0.565 (+ NMI); gradient boosting reaches 0.749–0.766. SHAP ranks the "
     "NMI fourth in the compact model."),
    ("3.  Confounder-adjusted evidence",
     "DML with cross-fitting: harsh braking +22% and composite NMI +43% per "
     "SD; night driving is imprecise; credit score and urban location are "
     "non-manipulable proxies (E-values 1.73–2.21)."),
    ("4.  Pricing response",
     "A quarterly-updated tariff moves the treated group's loss ratio from "
     "0.923 to 0.970 within one quarter after a 30% braking improvement, at "
     "2.1% premium volatility."),
    ("5.  Fairness caveat",
     "Telematics predicts protected attributes (AUC 0.80–0.86). In the "
     "fixed-model frontier, raising the near-miss weight cuts the maximum "
     "protected gap from 0.357 to 0.197 at a Gini cost of 0.004, but "
     "re-estimating the remaining coefficients returns the gap to 0.360."),
]

GA_MSG = ("Near-miss telematics is a predictive behavioural signal, but "
          "fairness is not a one-dimensional reweighting.")


class GraphicalAbstract(Canvas):
    def __init__(self):
        super().__init__(lang="en", page_w=PAGE_W)

    def draw(self):
        x0 = MARGIN
        y = 0.0
        gap = 4.6
        for title, body in GA:
            y += self.box(x0, y, FULL_W, title, body, fs=8.4)
            self.arrow([(MARGIN + 14, y), (MARGIN + 14, y + gap - 0.2)])
            y += gap
        y += self.box(x0, y, FULL_W, "Key message", GA_MSG, fs=8.6,
                      title_fs=8.6, fill="#F2F2F2")
        return y + 1.5


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    StudyFlow().render(str(FIGURES / "fig00_framework"))
    GraphicalAbstract().render(str(FIGURES / "fig00_graphical_abstract"))


if __name__ == "__main__":
    main()
