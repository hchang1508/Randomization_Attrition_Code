"""2 x 3 histogram panel for Field, Pande, Papp & Rigol (2013): rows = Treated / Control, columns = outcomes.

Same layout as the BDS figures (../BanerjeeDufloSharma/make_histograms.py): black bars,
percent of respondents in each arm on a square-root scale, common bins and x-axis within a column (y-scale set per outcome), full range.
Each panel shows n (reporters) and the arm's reporting rate (reporters / clients assigned to the arm).

Run:    python make_histograms.py
Output: figures_paper/fppr_outcomes_histograms_by_arm.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_paper"
# (variable, row label, x-axis label, bin width)
OUTCOMES = [("Capital", "Capital", "Business capital (Indian rupees)", 50_000),
            ("Profit", "Profit", "Weekly business profit (Indian rupees)", 2_500),
            ("ln_Q50", "Log income", "Log monthly household income", 0.25)]
TICKS = [0, 1, 5, 15, 30, 50, 75, 100]

# Arial where it is installed; on the cluster, which has no Arial, Nimbus Sans (a Helvetica clone)
plt.rcParams.update({"font.family": ["Arial", "Nimbus Sans", "DejaVu Sans"], "font.size": 11, "text.parse_math": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    df = pd.read_stata(HERE / "data" / "Grace-Period-Data.dta", convert_categoricals=False)
    arm_codes = ((1, "Treated"), (0, "Control"))
    fig, axes = plt.subplots(len(arm_codes), len(OUTCOMES), figsize=(12, 5.4), sharex="col")
    for col, (var, name, xlabel, w) in enumerate(OUTCOMES):
        y = df[var].astype(float)
        lo, hi = np.floor(y.min() / w) * w, np.ceil(y.max() / w) * w + w
        bins = np.arange(lo, hi + w / 2, w)
        arms = [(y[(df.sec_treat == d) & y.notna()], arm) for d, arm in arm_codes]
        n_arm = [(df.sec_treat == d).sum() for d, _ in arm_codes]
        pct = [100 * np.histogram(v, bins)[0] / len(v) for v, _ in arms]
        top = next(t for t in TICKS if t >= max(p.max() for p in pct))
        ticks = [t for t in TICKS if t <= top]
        for row, ((v, arm), p, N) in enumerate(zip(arms, pct, n_arm)):
            ax = axes[row, col]
            ax.bar(bins[:-1], np.sqrt(p), width=w * 0.85, align="edge", color="black")
            ax.set_yticks(np.sqrt(ticks), [str(t) for t in ticks])
            ax.set_ylim(0, np.sqrt(top))
            ax.set_xlim(bins[0], bins[-1])
            ax.yaxis.grid(True, color="0.85", lw=0.6)
            ax.set_axisbelow(True)
            if var != "ln_Q50":
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.tick_params(labelsize=9)
            ax.text(0.98, 0.95, f"n = {len(v)}\nReporting: {100 * len(v) / N:.1f}%", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
            if row == 0:
                ax.set_title(name, fontsize=12)
            if row == len(arms) - 1:
                ax.set_xlabel(xlabel, fontsize=10)
            if col == 0:
                ax.set_ylabel(arm, fontsize=12, rotation=0, ha="right", va="center", labelpad=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.suptitle("Field, Pande, Papp & Rigol (2013): outcomes by arm", fontsize=15, y=0.985)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fppr_outcomes_histograms_by_arm.{ext}", dpi=200)
    print("->", OUT / "fppr_outcomes_histograms_by_arm.png")


if __name__ == "__main__":
    main()
