"""Field, Pande, Papp & Rigol: LaTeX p-value table (rows = the three outcomes).

Reads   output_table/fppr_ri_results.csv    (make_table.py)  our tests: heuristic lower bound on the
                                            randomization p-value, normal-based p-value, decisions at 5%, 10%
        output_table/fppr_ri_pvalue_grid.csv  certified p-value of the randomization test on the 0.01 grid
                                            (smallest level at which it rejects), or, while the search of an
                                            outcome is not finished, the largest level known not to reject.
                                            Filled in by hand from the p-value search (run_ri.py --pvalue-grid,
                                            run_one_na.py status). Shown in the RI column.
        output_table/fppr_lee_stata.csv     (lee_stata.py)   t-test, and Lee / Lee + IM from Stata's leebounds
Writes  output_table/fppr_tests.tex         (needs \\usepackage{booktabs,threeparttable} and the macro \\AR)

Usage:  python make_table.py  and  python lee_stata.py  (first, to refresh the CSVs), then
        python make_tex_tables.py
"""
import os

import pandas as pd

from run_ri import HERE                          # run_ri puts Empirical_Applications on the path

from tex_tables import pvalue_table


def main():
    ours = pd.read_csv(os.path.join(HERE, 'output_table', 'fppr_ri_results.csv'))
    existing = pd.read_csv(os.path.join(HERE, 'output_table', 'fppr_lee_stata.csv')).set_index('label')
    certified = pd.read_csv(os.path.join(HERE, 'output_table', 'fppr_ri_pvalue_grid.csv')).set_index('label')
    text = pvalue_table(
        list(ours.label), [row for _, row in ours.iterrows()], [existing.loc[label] for label in ours.label],
        caption=r'Field, Pande, Papp and Rigol (2013): $p$-values of tests of $\mu_{\AR}=0$',
        label='tab:fppr_pvalues', row_header='Outcome',
        generated_by='make_tex_tables.py from fppr_ri_results.csv, fppr_ri_pvalue_grid.csv and fppr_lee_stata.csv',
        ri_grid=[certified.loc[label] for label in ours.label])
    path = os.path.join(HERE, 'output_table', 'fppr_tests.tex')
    open(path, 'w').write(text)
    print('->', path)
    print(text)


if __name__ == '__main__':
    main()
