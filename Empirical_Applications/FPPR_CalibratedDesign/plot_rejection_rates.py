"""Rejection rate vs. number of if-reporters, one PNG per (design, method) pair, from results_fixed_<outcome>_<design>.csv.

Rows: Capital, Profit, ln income. x: total number of if-reporters (K in design "treated", 2K in design "both").
Lines (black and white): solid = without, dashed = with the Imbens-Manski correction. Dotted gray line: 5% level.

Run:    python3 -I plot_rejection_rates.py [--lee native|stata]
Output: figures/rejection_<method>_<design>[_stata].png, method in {lee, conditional}, design in {treated, both};
        --lee stata reads results_fixed_<outcome>_<design>_stata.csv (Stata leebounds) instead of the native results.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUTCOMES = [("capital", "Capital"), ("profit", "Profit"), ("log_income", "Log income")]
DESIGNS = {"treated": "Design I",    # if-reporters in the treated group only
           "both": "Design II"}      # equal numbers of if-reporters in the treated and control groups
METHODS = {"lee": (("lee_rate", "lee_im_rate"), "Lee-Bound procedure"),
           "conditional": (("cond_rate", "cond_im_rate"), "Pretest-Conditional Lee-Bound procedure")}
# (label, line style, marker, marker face)
LINES = [("Without Imbens-Manski correction", "-", "o", "black"), ("With Imbens-Manski correction", (0, (6, 3)), "s", "white")]
INK, INK2, GRID = "#1f1f1e", "#5c5c58", "#e6e5e1"

plt.rcParams.update({"font.family": "Arial", "font.size": 11, "text.parse_math": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lee", choices=["native", "stata"], default="native")
    tag = "_stata" if ap.parse_args().lee == "stata" else ""
    OUT.mkdir(exist_ok=True)
    data = {(o, d): pd.read_csv(HERE / f"results_fixed_{o}_{d}{tag}.csv") for o, _ in OUTCOMES for d in DESIGNS}
    for method, (cols, mname) in METHODS.items():
        for design, dname in DESIGNS.items():
            frames = [data[(o, design)] for o, _ in OUTCOMES]
            ymax = max(100 * f[c].max() for f in frames for c in cols)
            top = 10 if ymax <= 9 else 12 if ymax <= 11 else 10 * (int(ymax // 10) + 1)
            fig, axes = plt.subplots(len(OUTCOMES), 1, figsize=(7, 8.4), sharex=True, sharey=True)
            for ax, (outcome, oname), f in zip(axes, OUTCOMES, frames):
                g = f.sort_values("if_reporters_total")
                for c, (lname, ls, marker, face) in zip(cols, LINES):
                    ax.plot(g.if_reporters_total, 100 * g[c], color="black", lw=1.6, ls=ls, marker=marker, ms=4.5,
                            mfc=face, mec="black", mew=1.1, label=lname, zorder=3)
                ax.axhline(5, color="0.3", lw=2.2, ls=(0, (1, 1.5)), zorder=2)
                ax.text(26.6, 5, "5%", va="center", ha="left", fontsize=10, color=INK)
                ax.set_ylim(0, top)
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2 if top <= 12 else 10))
                ax.set_xlim(-0.5, 26.5)
                ax.set_xticks(range(0, 27, 2))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
                ax.yaxis.grid(True, color=GRID, lw=0.8)
                ax.set_axisbelow(True)
                ax.set_title(oname, loc="left", fontsize=12, color=INK)
                ax.set_ylabel("Rejection rate")
            axes[-1].set_xlabel("Number of if-reporters" + (" (treated + control)" if design == "both" else ""))
            handles, labels = axes[0].get_legend_handles_labels()
            fig.suptitle(f"{mname}: {dname}", fontsize=13, color=INK, y=0.99)
            fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.965),
                       fontsize=10)
            fig.tight_layout(rect=(0, 0, 0.97, 0.935))
            path = OUT / f"rejection_{method}_{design}{tag}.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            print("->", path)


if __name__ == "__main__":
    main()
