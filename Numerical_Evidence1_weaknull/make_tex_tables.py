"""Numerical Evidence 1 (weak null): LaTeX tables comparing the Lee-bound procedures, the randomization
tests (RI) and the same statistics with their normal reference distribution ("Asymptotic" in the tables).

Reads   OUT/lee/<design name>.csv                          (sim_lee.py)
        OUT/ri/<design name>_seed_<seed>_<statistic>.json  (sim_ri.py)  decisions and run times of both tests
        output_table/ne1_weaknull_rejection_rates.csv               saved rates; RI and Normal columns are taken from here
                                                           when OUT/ri is not available (the raw RI results
                                                           were lost with the old scratch file system)
Writes  output_table/ne1_weaknull_table_rejection_kappa015.tex      rejection probabilities, kappa = 0.15
        output_table/ne1_weaknull_table_rejection_kappa050.tex      rejection probabilities, kappa = 0.50
        (the computation-time table is made by NE1_Computation_Time/make_tex_table.py)

The direction of monotonicity is not assumed known: RI rejects only if it rejects under both directions
(r1 >= r0 and r1 <= r0); Normal rejects if its p-value (the larger one of the two directions) is <= 5%.

Usage:  NE1_WEAK_OUT=<output root of the runs> python make_tex_tables.py
"""
import glob
import json
import os

import pandas as pd

from designs import DESIGNS, KAPPAS, N, N_REPLICATIONS, N_TREATED

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('NE1_WEAK_OUT', os.path.join(HERE, 'output'))
TABLES = os.path.join(HERE, 'output_table')
PREFIX = 'ne1_weaknull'                   # file names and LaTeX labels
NULL_NOTE = ('The always-reporters have $y(1)\\sim U[0,1]$ and $y(0)\\sim U[0,1]$, drawn independently, with $y(0)$ '
             'shifted by a constant so that the average treatment effect of the always-reporters is exactly zero in every design')
STATISTICS = ['type0', 'type1', 'type2']
KEYS = ['design_id', 'kappa', 'h', 'c']
LEE_COLUMNS = {'lee': 'Lee', 'lee_im': 'Lee+IM', 'cond_lee': 'Pretest', 'cond_lee_im': 'Pretest+IM'}


# ---------------------------------------------------------------------------- read the results

def all_runs():
    """One row per (design, seed, statistic); results without a normal p-value (old format) are left out."""
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(OUT, 'ri', '*.json'))])
    if runs.empty:
        return runs
    runs = runs[runs.normal_p.notna()].copy()
    runs['rej_normal'] = runs.rej_normal.astype(float)       # undecided (null) -> NaN, left out of the rates
    return runs


def rejection_rates(runs):
    """One row per design: rejection rates of the Lee procedures, RI and Normal (three statistics each)."""
    lee = pd.concat(map(pd.read_csv, glob.glob(os.path.join(OUT, 'lee', '*.csv'))))
    table = lee.groupby(KEYS).agg(n_lee=('seed', 'size'), **{c: ('rej_' + c, 'mean') for c in LEE_COLUMNS})
    designs = pd.DataFrame([d[:4] for d in DESIGNS], columns=KEYS)
    if runs.empty:                    # no raw RI results: RI and Normal columns from the saved rates
        saved = pd.read_csv(os.path.join(TABLES, PREFIX + '_rejection_rates.csv'))
        saved = saved.drop(columns=['n_lee'] + list(LEE_COLUMNS))
        for statistic in STATISTICS:
            saved['n_normal_' + statistic] = saved['n_ri_' + statistic]
        return designs.merge(table.reset_index(), how='left', on=KEYS).merge(
            saved.drop(columns=['kappa', 'h', 'c']), how='left', on='design_id')
    for statistic in STATISTICS:
        by_design = runs[runs.statistic == statistic].groupby(KEYS)
        table['n_ri_' + statistic] = by_design.rej_RI.size()
        table['ri_' + statistic] = by_design.rej_RI.mean()
        table['n_normal_' + statistic] = by_design.rej_normal.count()
        table['normal_' + statistic] = by_design.rej_normal.mean()
    return designs.merge(table.reset_index(), how='left', on=KEYS)


# ---------------------------------------------------------------------------- write the tables

def percent(rate):
    if pd.isna(rate):
        return '--'
    text = '%.1f' % (100 * rate)
    return r'\textbf{%s}' % text if rate > 0.05 else text


def count(value):
    return '{:,.0f}'.format(value).replace(',', '{,}')


def seconds(value):
    return '%.1f' % value if value < 100 else count(value)


def incomplete_cells(rates):
    """Sentence naming the cells of this table with fewer than N_REPLICATIONS replications ('' if none)."""
    cells = []
    for _, row in rates.iterrows():
        for i, statistic in enumerate(STATISTICS):
            for test, name in [('ri', 'RI'), ('normal', 'Asymptotic')]:
                n = row['n_%s_%s' % (test, statistic)]
                if not n == N_REPLICATIONS:
                    cells.append(r'%s $\mathcal{T}^%d$ at $(h,c)=(%.1f,%d)$: %s' % (name, i, row.h, row.c, count(0 if pd.isna(n) else n)))
    return ' Cells with fewer replications: ' + '; '.join(cells) + '.' if cells else ''


def rejection_table(rates, kappa):
    """Rejection probabilities of all procedures for the designs with this kappa."""
    rates = rates[rates.kappa == kappa].sort_values(['h', 'c'])
    columns = list(LEE_COLUMNS) + ['ri_' + s for s in STATISTICS] + ['normal_' + s for s in STATISTICS]
    lines = [r'%% Requires \usepackage{booktabs}', r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Rejection probabilities (\%%) at the 5\%% level under the weak null, $\kappa=%.2f$}' % kappa,
             r'\label{tab:%s_rej_k%d}' % (PREFIX, round(100 * kappa)),
             r'\begin{tabular}{cc cccc ccc ccc}', r'\toprule',
             r' & & \multicolumn{4}{c}{Lee bounds} & \multicolumn{3}{c}{RI} & \multicolumn{3}{c}{Asymptotic} \\',
             r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
             r'$h$ & $c$ & ' + ' & '.join(LEE_COLUMNS.values()) + r' & $\mathcal{T}^0$ & $\mathcal{T}^1$ & $\mathcal{T}^2$ & $\mathcal{T}^0$ & $\mathcal{T}^1$ & $\mathcal{T}^2$ \\',
             r'\midrule']
    for h, block in rates.groupby('h', sort=False):
        if len(lines) > 12:
            lines.append(r'\addlinespace')
        for _, row in block.iterrows():
            lines.append('%.1f & %d & ' % (row.h, row.c) + ' & '.join(percent(row[c]) for c in columns) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\vspace{0.5ex}',
              r'\begin{minipage}{0.95\textwidth}\footnotesize \emph{Notes:} $n=%d$, $n_1=%d$, and %s replications '
              r'per design. $h$ and $c$ index the designs: if-reporters constitute a fraction $h/\sqrt{n}$ of the '
              r'units that would report under treatment, and their treated outcomes are drawn from $U[1,c]$. %s. '
              r'Rejection rates exceeding the nominal 5\%% level are shown in bold. Lee: the test based on the Stata '
              r'command \texttt{leebounds}. Lee+IM: the same test '
              r'with the Imbens--Manski correction. Pretest and Pretest+IM: Lee and Lee+IM, respectively, if a '
              r'pretest at the 5\%% significance level rejects the null of equal attrition rates, and the '
              r'two-sample $t$-test on the outcome otherwise. RI: our randomization-based test. Asymptotic: the '
              r'corresponding test using asymptotic critical values. $\mathcal{T}^0$ and $\mathcal{T}^1$: the test '
              r'statistics introduced in (\ref{eqn:t0}) and (\ref{eqn:t1}). $\mathcal{T}^2$: the test that uses '
              r'$\mathcal{T}^{2,\geq}$ in (\ref{eqn:t2geq}) under the monotone reporting condition and '
              r'$\mathcal{T}^{2,\leq}$ in (\ref{eqn:t2leq}) under the reverse-monotone reporting condition. '
              r'$\mathcal{T}^0$ uses the pretest level $\beta=0.01$; $\mathcal{T}^1$ and $\mathcal{T}^2$ use '
              r'$\beta=0.005$.%s\end{minipage}'
              % (N, N_TREATED, count(N_REPLICATIONS), NULL_NOTE, incomplete_cells(rates)),
              r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    runs = all_runs()
    rates = rejection_rates(runs)
    os.makedirs(TABLES, exist_ok=True)
    files = {}
    for kappa in KAPPAS:
        if (rates[rates.kappa == kappa].n_lee == N_REPLICATIONS).all():
            files['%s_table_rejection_kappa%03d.tex' % (PREFIX, round(100 * kappa))] = rejection_table(rates, kappa)
    for kappa in KAPPAS:
        if '%s_table_rejection_kappa%03d.tex' % (PREFIX, round(100 * kappa)) not in files:
            print('kappa = %.2f: Lee simulations not complete, table not written' % kappa)
    for name, text in files.items():
        open(os.path.join(TABLES, name), 'w').write(text)
        print('->', os.path.join(TABLES, name))
        print(text)
    if runs.empty:
        print('no raw RI results: RI and Normal columns are from the saved rates')
        return
    print('runs: %d, Normal undecided: %d, RI rejects but Normal does not: %d'
          % (len(runs), runs.rej_normal.isna().sum(), (runs.rej_RI > runs.rej_normal).sum()))
    print(rates.filter(regex='^n_').agg(['min', 'max']).to_string())


if __name__ == '__main__':
    main()
