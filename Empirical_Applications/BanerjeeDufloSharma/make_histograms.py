"""2 x 4 histogram panels for Banerjee, Duflo & Sharma (2021) Table 1 outcomes: rows = Treated / Control,
columns = survey waves. One figure per outcome, same style as the FPPR figure
(../FieldPandePappRigol/make_histograms.py): black bars, percent of respondents in each arm on a square-root
scale, common bins and x-axis across all panels of an outcome, full range. Each panel shows n (respondents) and
the arm's reporting rate (respondents / households assigned to the arm).

Sample: the same as in run_ri.py, the sample of the paper's Table 1: the 988 households with a village-hamlet
code (522 treated, 466 control). A household is a respondent of a wave if its outcome is observed in that wave;
the numbers of respondents (both arms together) are the N of the paper's Table 1, e.g. income and revenues:
814, 875, 869, 885.

Run:    python make_histograms.py
Output: figures_paper/<variable>_histograms_by_wave.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_paper"
# (variable, title, bin width)
OUTCOMES = [("asset_ind_tot", "Asset Index", 0.5),
            ("index_ctotal", "Per Capita Consumption", 1.0),
            ("index_foodsecurity", "Food Security Index", 0.1),
            ("ind_increv_updated", "Income and Revenues", 0.5)]
WAVES = [("el1", "18 months"), ("el2", "3 years"), ("el3", "7 years"), ("el4", "10 years")]
TICKS = [0, 1, 5, 15, 30, 50, 75, 100]

# Arial where it is installed; on the cluster, which has no Arial, Nimbus Sans (a Helvetica clone)
plt.rcParams.update({"font.family": ["Arial", "Nimbus Sans", "DejaVu Sans"], "font.size": 11, "text.parse_math": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    df = pd.read_csv(HERE / "data" / "BDS_Table1_households.csv", dtype={"prano": str, "hhidasperpra": str})
    df = df[df.vil_ham.notna()]
    assert ((df.treatment == 1).sum(), (df.treatment == 0).sum()) == (522, 466), "unexpected sample"
    arms = [(1, "Treated"), (0, "Control")]
    n_arm = {d: int((df.treatment == d).sum()) for d, _ in arms}
    OUT.mkdir(parents=True, exist_ok=True)
    for var, title, w in OUTCOMES:
        cols = [f"{var}_{wave}" for wave, _ in WAVES]
        allv = df[cols].stack().astype(float)
        lo, hi = np.floor(allv.min() / w) * w, np.ceil(allv.max() / w) * w + w
        bins = np.arange(lo, hi + w / 2, w)
        pct = {(wave, d): 100 * np.histogram(v, bins)[0] / len(v)
               for wave, _ in WAVES for d, _ in arms
               for v in [df.loc[df.treatment == d, f"{var}_{wave}"].dropna().astype(float)]}
        top = next(t for t in TICKS if t >= max(p.max() for p in pct.values()))
        ticks = [t for t in TICKS if t <= top]
        fig, axes = plt.subplots(len(arms), len(WAVES), figsize=(13, 5.2), sharey=True, sharex=True)
        for row, (d, arm) in enumerate(arms):
            for col, (wave, wname) in enumerate(WAVES):
                ax = axes[row, col]
                v = df.loc[df.treatment == d, f"{var}_{wave}"].dropna()
                ax.bar(bins[:-1], np.sqrt(pct[(wave, d)]), width=w * 0.85, align="edge", color="black")
                ax.set_yticks(np.sqrt(ticks), [str(t) for t in ticks])
                ax.set_ylim(0, np.sqrt(top))
                ax.set_xlim(bins[0], bins[-1])
                ax.yaxis.grid(True, color="0.85", lw=0.6)
                ax.set_axisbelow(True)
                ax.text(0.98, 0.95, f"n = {len(v)}\nReporting: {100 * len(v) / n_arm[d]:.1f}%",
                        transform=ax.transAxes, ha="right", va="top", fontsize=8)
                if row == 0:
                    ax.set_title(wname, fontsize=12)
                if row == len(arms) - 1:
                    ax.set_xlabel(title, fontsize=10)
                if col == 0:
                    ax.set_ylabel(arm, fontsize=12, rotation=0, ha="right", va="center", labelpad=10)
                else:
                    ax.tick_params(left=False, labelleft=False)
                    ax.spines["left"].set_visible(False)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.suptitle(title, fontsize=15, y=0.985)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{var}_histograms_by_wave.{ext}", dpi=200)
        plt.close(fig)
        print("->", OUT / f"{var}_histograms_by_wave.png")


if __name__ == "__main__":
    main()
