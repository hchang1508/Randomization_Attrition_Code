"""Computation time and agreement of the randomization test (RI) and the normal-based test, Numerical Evidence 1
(sharp-null and weak-null designs): all designs pooled, one row per test statistic.

Reads   $NE1_OUT/ri/*.json        results of Numerical_Evidence1_sharpnull/sim_ri.py
        $NE1_WEAK_OUT/ri/*.json   results of Numerical_Evidence1_weaknull/sim_ri.py
        (one file per design, seed and statistic; `seconds` = RI, `seconds_normal` = normal-based test,
        `rej_RI` and `rej_normal` = decisions at 5% with the direction of monotonicity unknown)
Writes  output_table/ne1_time_agreement.tex   Panel A: time per replication; Panel B: decisions of the two tests

The table needs the results of all replications: it stops if some are missing, unless --partial is given.

Usage:  python make_tex_table.py [--partial]
The output roots default to the scratch folders of the December 2026 runs.
"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = '/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition'
ROOTS = {'sharp-null': os.environ.get('NE1_OUT', os.path.join(SCRATCH, 'Numerical_Evidence1_sharpnull')),
         'weak-null': os.environ.get('NE1_WEAK_OUT', os.path.join(SCRATCH, 'Numerical_Evidence1_weaknull'))}
NAME = 'ne1_time_agreement'
LABEL = 'tab:ne1_time'
CAPTION = 'Computation time and agreement of the randomization-based and asymptotic tests, sharp-null and weak-null designs'
STATISTICS = ['type0', 'type1', 'type2']
N_DESIGNS, N_REPLICATIONS = 18, 1000      # per null (see designs.py in the two folders)


def all_runs():
    """One row per (null, design, seed, statistic); results without a normal p-value are left out."""
    runs = pd.DataFrame([dict(json.load(open(f)), null=null) for null, root in ROOTS.items()
                         for f in glob.glob(os.path.join(root, 'ri', '*.json'))])
    if runs.empty:
        sys.exit('no RI results found under %s' % ', '.join(ROOTS.values()))
    runs = runs[runs.normal_p.notna()].copy()
    runs['rej_normal'] = runs.rej_normal.astype(float)       # undecided (null) -> NaN
    return runs


def summary(runs):
    """One row per statistic: times of the two tests and the 2 x 2 table of their decisions."""
    rows = []
    for statistic in STATISTICS:
        of_statistic = runs[runs.statistic == statistic]
        decided = of_statistic[of_statistic.rej_normal.notna()]
        ri, normal = decided.rej_RI == 1, decided.rej_normal == 1
        rows.append(dict(
            statistic=statistic,
            ri_median=of_statistic.seconds.median(), ri_q99=of_statistic.seconds.quantile(0.99),
            ri_max=of_statistic.seconds.max(),
            normal_median=of_statistic.seconds_normal.median(), normal_q99=of_statistic.seconds_normal.quantile(0.99),
            normal_max=of_statistic.seconds_normal.max(),
            neither=int((~ri & ~normal).sum()), only_normal=int((~ri & normal).sum()),
            only_ri=int((ri & ~normal).sum()), both=int((ri & normal).sum()), total=len(decided),
            agree_percent=100 * (ri == normal).mean()))
    return pd.DataFrame(rows)


def count(value):
    return '{:,.0f}'.format(value).replace(',', '{,}')


def seconds(value):
    return '%.1f' % value if value < 100 else count(value)


def tex_table(table, n_designs):
    """n_designs: number of designs of each null, e.g. {'sharp-null': 18, 'weak-null': 18}."""
    lines = [r'%% Requires \usepackage{booktabs}', r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{%s}' % CAPTION, r'\label{%s}' % LABEL, r'\begin{tabular}{l rrr rrr}', r'\toprule',
             r'\multicolumn{7}{l}{\emph{Panel A: computation time per replication (seconds)}} \\', r'\addlinespace',
             r' & \multicolumn{3}{c}{RI} & \multicolumn{3}{c}{Asymptotic} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
             r'Statistic & Median & 99\% & Max & Median & 99\% & Max \\', r'\midrule']
    for i, row in table.iterrows():
        times = [row[c] for c in ['ri_median', 'ri_q99', 'ri_max', 'normal_median', 'normal_q99', 'normal_max']]
        lines.append(r'$\mathcal{T}^%d$ & ' % i + ' & '.join(map(seconds, times)) + r' \\')
    lines += [r'\midrule', r'\multicolumn{7}{l}{\emph{Panel B: decisions of the two tests (number of replications)}} \\',
              r'\addlinespace', r' & Neither & Only & Only & Both & & Agree \\',
              r'Statistic & rejects & Asymptotic & RI & reject & Total & (\%) \\', r'\midrule']
    for i, row in table.iterrows():
        cells = [row[c] for c in ['neither', 'only_normal', 'only_ri', 'both', 'total']]
        lines.append(r'$\mathcal{T}^%d$ & ' % i + ' & '.join(map(count, cells)) + ' & %.2f' % row.agree_percent + r' \\')
    pooled = 'All %d designs pooled (%s).' % (sum(n_designs.values()),
                                              ' and '.join('%d %s' % (n, null) for null, n in n_designs.items()))
    lines += [r'\bottomrule', r'\end{tabular}', r'\vspace{0.5ex}',
              r'\begin{minipage}{0.85\textwidth}\footnotesize \emph{Notes:} %s RI: our randomization-based test. '
              r'Asymptotic: the corresponding test using asymptotic critical values. '
              r'$\mathcal{T}^0$ and $\mathcal{T}^1$: the test statistics introduced in (\ref{eqn:t0}) and '
              r'(\ref{eqn:t1}). $\mathcal{T}^2$: the test that uses $\mathcal{T}^{2,\geq}$ in (\ref{eqn:t2geq}) '
              r'under the monotone reporting condition and $\mathcal{T}^{2,\leq}$ in (\ref{eqn:t2leq}) under the '
              r'reverse-monotone reporting condition.\end{minipage}' % pooled,
              r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    runs = all_runs()
    expected = len(ROOTS) * N_DESIGNS * N_REPLICATIONS * len(STATISTICS)
    if len(runs) != expected and '--partial' not in sys.argv:
        sys.exit('%d of %d results found: the runs are not complete (use --partial to tabulate what is there)'
                 % (len(runs), expected))
    os.makedirs(os.path.join(HERE, 'output_table'), exist_ok=True)
    text = tex_table(summary(runs), runs.groupby('null', sort=False).design_id.nunique().to_dict())
    path = os.path.join(HERE, 'output_table', NAME + '.tex')
    open(path, 'w').write(text)
    print('->', path)
    print(text)


if __name__ == '__main__':
    main()
