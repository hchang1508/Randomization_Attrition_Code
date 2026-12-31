"""Computation time of the randomization-based (RI) and normal-based tests against the normal-based p-value, Numerical Evidence 1:
all sharp-null and weak-null designs and all three test statistics pooled.

The replications are grouped by their normal-based p-value (bins below); the figure shows the median time of
each test in each group, on logarithmic axes.

Reads   the same result files as make_tex_table.py
Writes  output_figure/ne1_time_vs_normal_pvalue.pdf, .png   the figure
        output_figure/ne1_time_vs_normal_pvalue.csv         the plotted numbers (one row per bin)

Usage:  python make_time_vs_pvalue_plot.py
"""
import os
import sys

sys.dont_write_bytecode = True      # no __pycache__ folder from importing make_tex_table

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_tex_table import HERE, all_runs

FIGURES = os.path.join(HERE, 'output_figure')
STEM = 'ne1_time_vs_normal_pvalue'
ALPHA = 0.05
# Bin edges of the normal-based p-value: steps of 0.01 up to 0.10 (around the 5% level), wider above.
EDGES = np.r_[np.arange(0, 0.10, 0.01), 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0]
# Black and white: the two tests differ by line style (solid / dashed) and marker, not by colour.
LINE, LINE_NORMAL, INK, MUTED = '#000000', '#000000', '#222222', '#666666'


def binned_times(runs):
    """One row per p-value bin: number of results and quantiles of the RI and normal-based times (seconds)."""
    bins = pd.cut(runs.normal_p.clip(upper=1 - 1e-12), EDGES, right=False)
    groups = runs.groupby(bins, observed=True)
    table = pd.DataFrame(dict(p_from=[b.left for b in groups.groups], p_to=[b.right for b in groups.groups],
                              p_median=groups.normal_p.median().values, n=groups.seconds.size().values,
                              time_q10=groups.seconds.quantile(0.10).values,
                              time_median=groups.seconds.median().values,
                              time_q90=groups.seconds.quantile(0.90).values,
                              normal_time_q10=groups.seconds_normal.quantile(0.10).values,
                              normal_time_median=groups.seconds_normal.median().values,
                              normal_time_q90=groups.seconds_normal.quantile(0.90).values))
    return table


def figure(table):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(table.p_median, table.time_median, color=LINE, linewidth=1.6, linestyle='-', marker='o', markersize=4.5,
            markeredgecolor='white', markeredgewidth=0.8, label='RI')
    ax.plot(table.p_median, table.normal_time_median, color=LINE_NORMAL, linewidth=1.6, linestyle=(0, (5, 3)),
            marker='s', markersize=4.5, markerfacecolor='white', markeredgecolor=LINE_NORMAL, markeredgewidth=1.0,
            label='Normal-based')
    ax.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK, handlelength=3.2)
    ax.axvline(ALPHA, color=MUTED, linewidth=0.8, linestyle=':')
    ax.text(ALPHA * 1.06, 0.96, '5% level', color=MUTED, fontsize=8, va='top', transform=ax.get_xaxis_transform())
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.004, 1.12)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1])
    ax.set_xticklabels(['0.01', '0.02', '0.05', '0.1', '0.2', '0.5', '1'])
    ax.set_ylim(1, 10000)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(['1', '10', '100', '1,000', '10,000'])
    ax.minorticks_off()
    ax.set_xlabel('Normal-based $p$-value', color=INK)
    ax.set_ylabel('Median computation time (seconds)', color=INK)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#999999')
    ax.tick_params(colors=INK, labelsize=9, color='#999999')
    fig.tight_layout()
    return fig


def main():
    table = binned_times(all_runs())
    os.makedirs(FIGURES, exist_ok=True)
    table.to_csv(os.path.join(FIGURES, STEM + '.csv'), index=False)
    fig = figure(table)
    for extension in ('pdf', 'png'):
        path = os.path.join(FIGURES, '%s.%s' % (STEM, extension))
        fig.savefig(path, dpi=300)
        print('->', path)
    print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
