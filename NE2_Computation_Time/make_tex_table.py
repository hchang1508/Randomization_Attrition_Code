"""Computation time and agreement of the randomization test (RI) and the normal-based test, Numerical Evidence 2:
all designs pooled, one row per test statistic.

Reads   $NE2_OUT/ri/*.json        results of Numerical_Evidence2/sim_ri.py
        (one file per design, seed and statistic; `seconds` = RI, `seconds_normal` = normal-based test,
        `rej_RI` and `rej_normal` = decisions at 5% with the direction of monotonicity unknown)
Writes  output_table/ne2_time_agreement.tex   Panel A: time per replication; Panel B: decisions of the two tests

Usage:  python make_tex_table.py
The output root defaults to the scratch folder of the December 2026 runs.
"""
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = '/gpfs/gibbs/scratch/narita/hc654/Randomization_Attrition'
ROOT = os.environ.get('NE2_OUT', os.path.join(SCRATCH, 'Numerical_Evidence2'))
NAME = 'ne2_time_agreement'
LABEL = 'tab:ne2_time'
CAPTION = 'Computation time and agreement of the randomization and normal-based tests'
STATISTICS = ['type0', 'type1', 'type2']


def all_runs():
    """One row per (design, seed, statistic); results without a normal p-value are left out."""
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(ROOT, 'ri', '*.json'))])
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
    lines = [r'%% Requires \usepackage{booktabs}', r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{%s}' % CAPTION, r'\label{%s}' % LABEL, r'\begin{tabular}{l rrr rrr}', r'\toprule',
             r'\multicolumn{7}{l}{\emph{Panel A: computation time per replication (seconds)}} \\', r'\addlinespace',
             r' & \multicolumn{3}{c}{RI} & \multicolumn{3}{c}{Normal} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
             r'Statistic & Median & 99\% & Max & Median & 99\% & Max \\', r'\midrule']
    for i, row in table.iterrows():
        times = [row[c] for c in ['ri_median', 'ri_q99', 'ri_max', 'normal_median', 'normal_q99', 'normal_max']]
        lines.append(r'$\mathcal{T}_%d$ & ' % i + ' & '.join(map(seconds, times)) + r' \\')
    lines += [r'\midrule', r'\multicolumn{7}{l}{\emph{Panel B: decisions of the two tests (number of replications)}} \\',
              r'\addlinespace', r' & Neither & Only & Only & Both & & Agree \\',
              r'Statistic & rejects & Normal & RI & reject & Total & (\%) \\', r'\midrule']
    for i, row in table.iterrows():
        cells = [row[c] for c in ['neither', 'only_normal', 'only_ri', 'both', 'total']]
        lines.append(r'$\mathcal{T}_%d$ & ' % i + ' & '.join(map(count, cells)) + ' & %.2f' % row.agree_percent + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\vspace{0.5ex}',
              r'\begin{minipage}{0.85\textwidth}\footnotesize \emph{Notes:} All %d designs pooled. RI: the '
              r'randomization test. Normal: the same test with the normal-based reference distribution. '
              r'$\mathcal{T}_0$ and $\mathcal{T}_1$: the test statistics introduced in (\ref{eqn:t0}) and '
              r'(\ref{eqn:t1}). $\mathcal{T}_2$: the test that uses $\mathcal{T}^{2,\geq}$ in (\ref{eqn:t2geq}) '
              r'under the monotone reporting condition and $\mathcal{T}^{2,\leq}$ in (\ref{eqn:t2leq}) under the '
              r'reverse monotone reporting condition.\end{minipage}'
              % n_designs, r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    runs = all_runs()
    table = summary(runs)
    os.makedirs(os.path.join(HERE, 'output_table'), exist_ok=True)
    text = tex_table(table, runs.design_id.nunique())
    path = os.path.join(HERE, 'output_table', NAME + '.tex')
    open(path, 'w').write(text)
    print('->', path)
    print(text)


if __name__ == '__main__':
    main()
