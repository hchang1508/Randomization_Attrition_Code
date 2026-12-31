"""Numerical Evidence 2: LaTeX tables comparing Lee bounds, the randomization tests (RI) and the same
statistics with their normal reference distribution ("Asymptotic" in the tables).

Reads   OUT/lee/<design name>.csv                          (sim_lee.py)
        OUT/ri/<design name>_seed_<seed>_<statistic>.json  (sim_ri.py)  decisions and run times of both tests
        output_table/ne2_rejection_rates.csv               saved rates; RI and Normal columns are taken from here
                                                           when OUT/ri is not available (the raw RI results
                                                           were lost with the old scratch file system)
Writes  output_table/ne2_table_rejection_kappa015.tex      rejection probabilities, kappa = 0.15
        output_table/ne2_table_rejection_kappa050.tex      rejection probabilities, kappa = 0.50
        (the computation-time table is made by NE2_Computation_Time/make_tex_table.py)

The direction of monotonicity is not assumed known: RI rejects only if it rejects under both directions
(r1 >= r0 and r1 <= r0); Normal rejects if its p-value (the larger one of the two directions) is <= 5%.

Usage:  NE2_OUT=<output root of the runs> python make_tex_tables.py
"""
import glob
import json
import os

import pandas as pd

from designs import KAPPAS, N, N_REPLICATIONS, N_TREATED

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('NE2_OUT', os.path.join(HERE, 'output'))
TABLES = os.path.join(HERE, 'output_table')
STATISTICS = ['type0', 'type1', 'type2']
KEYS = ['design_id', 'seed', 'statistic']


# ---------------------------------------------------------------------------- read the results

def all_runs():
    """One row per (design, seed, statistic); results without a normal p-value (old format) are left out."""
    runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(OUT, 'ri', '*.json'))])
    if runs.empty:
        return runs
    runs = runs[runs.normal_p.notna()].copy()
    runs['normal'] = runs.rej_normal.astype(float)           # undecided (null) -> NaN, left out of the rates
    return runs


def rejection_rates(runs):
    """One row per design: rejection rates of Lee, Lee+IM, RI and Normal (three statistics each)."""
    lee = pd.concat(map(pd.read_csv, glob.glob(os.path.join(OUT, 'lee', '*.csv'))))
    table = lee.groupby(['design_id', 'kappa', 'tau']).agg(
        n_lee=('seed', 'size'), lee=('rej_lee', 'mean'), lee_im=('rej_lee_im', 'mean'))
    if runs.empty:                    # no raw RI results: RI and Normal columns from the saved rates
        saved = pd.read_csv(os.path.join(TABLES, 'ne2_rejection_rates.csv'))
        saved = saved.drop(columns=['kappa', 'tau', 'n_lee', 'lee', 'lee_im'])
        return table.reset_index().merge(saved, how='left', on='design_id')
    for statistic in STATISTICS:
        by_design = runs[runs.statistic == statistic].groupby(['design_id', 'kappa', 'tau'])
        table['n_ri_' + statistic] = by_design.rej_RI.size()
        table['ri_' + statistic] = by_design.rej_RI.mean()
        table['n_normal_' + statistic] = by_design.normal.count()
        table['normal_' + statistic] = by_design.normal.mean()
    return table.reset_index()


# ---------------------------------------------------------------------------- write the tables

def percent(rate, bold_if_above_5):
    text = '%.1f' % (100 * rate)
    return r'\textbf{%s}' % text if bold_if_above_5 and rate > 0.05 else text


def count(value):
    return '{:,.0f}'.format(value).replace(',', '{,}')


def seconds(value):
    return '%.1f' % value if value < 100 else count(value)


def rejection_table(rates, kappa):
    """Rejection probabilities of all procedures for the designs with this kappa."""
    columns = ['lee', 'lee_im'] + ['ri_' + s for s in STATISTICS] + ['normal_' + s for s in STATISTICS]
    lines = [r'%% Requires \usepackage{booktabs}', r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Rejection probabilities (\%%) at the 5\%% level, $\kappa=%.2f$}' % kappa,
             r'\label{tab:ne2_rej_k%d}' % round(100 * kappa),
             r'\begin{tabular}{c cc ccc ccc}', r'\toprule',
             r' & \multicolumn{2}{c}{Lee bounds} & \multicolumn{3}{c}{RI} & \multicolumn{3}{c}{Asymptotic} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
             r'$\tau$ & Lee & Lee+IM & $\mathcal{T}^0$ & $\mathcal{T}^1$ & $\mathcal{T}^2$ & $\mathcal{T}^0$ & $\mathcal{T}^1$ & $\mathcal{T}^2$ \\', r'\midrule']
    for _, row in rates[rates.kappa == kappa].sort_values('tau').iterrows():
        null_holds = row.tau == 0
        lines.append('%.1f & ' % row.tau + ' & '.join(percent(row[c], null_holds) for c in columns) + r' \\')
        if null_holds:
            lines.append(r'\addlinespace')
    any_bold = any(row.tau == 0 and row[c] > 0.05 for _, row in rates[rates.kappa == kappa].iterrows() for c in columns)
    lines += [r'\bottomrule', r'\end{tabular}', r'\vspace{0.5ex}',
              r'\begin{minipage}{0.9\textwidth}\footnotesize \emph{Notes:} $n=%d$, $n_1=%d$, and %s replications '
              r'per design. The always-reporters have $y(0)\sim N(0,1)$ and $y(1)=y(0)+\tau$, where $\tau$ is the '
              r'constant treatment effect: the row corresponding to $\tau=0$ reports size, and the remaining '
              r'rows report power.%s Lee: the test based on the Stata command \texttt{leebounds}. Lee+IM: the same '
              r'test with the Imbens--Manski correction. RI: our randomization-based test. Asymptotic: the '
              r'corresponding test using asymptotic critical values. $\mathcal{T}^0$ and $\mathcal{T}^1$: the test '
              r'statistics introduced in (\ref{eqn:t0}) and (\ref{eqn:t1}). '
              r'$\mathcal{T}^2$: the test that uses $\mathcal{T}^{2,\geq}$ in (\ref{eqn:t2geq}) under the monotone '
              r'reporting condition and $\mathcal{T}^{2,\leq}$ in (\ref{eqn:t2leq}) under the reverse-monotone '
              r'reporting condition. $\mathcal{T}^0$ uses the pretest level $\beta=0.01$; $\mathcal{T}^1$ and $\mathcal{T}^2$ use '
              r'$\beta=0.005$.\end{minipage}'
              % (N, N_TREATED, count(N_REPLICATIONS),
                 r' Size entries exceeding the nominal 5\% level are shown in bold.' if any_bold else ''),
              r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    runs = all_runs()
    rates = rejection_rates(runs)
    os.makedirs(TABLES, exist_ok=True)

    assert len(rates) == 22 and (rates.n_lee == N_REPLICATIONS).all(), 'Lee simulations not complete'
    files = {'ne2_table_rejection_kappa%03d.tex' % round(100 * kappa): rejection_table(rates, kappa) for kappa in KAPPAS}
    for name, text in files.items():
        open(os.path.join(TABLES, name), 'w').write(text)
        print('->', os.path.join(TABLES, name))
        print(text)

    if runs.empty:
        print('no raw RI results: RI and Normal columns are from the saved rates')
        return
    print('runs: %d, Normal undecided: %d, RI rejects but Normal does not: %d'
          % (len(runs), runs.normal.isna().sum(), (runs.rej_RI > runs.normal).sum()))
    print(rates.filter(regex='^n_').agg(['min', 'max']).to_string())


if __name__ == '__main__':
    main()
