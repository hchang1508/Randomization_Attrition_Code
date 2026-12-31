"""Banerjee, Duflo & Sharma: LaTeX p-value tables, one per index (rows = the four endline waves).

Reads   output_table/bds_ri_results.csv     (make_table.py)  our tests: heuristic lower bound on the
                                            randomization p-value, normal-based p-value, decisions at 5%, 10%
        output_table/bds_ri_pvalue_grid.csv certified p-value of the randomization test = smallest level of
                                            the 0.01 grid at which it rejects (p-value search, run_ri.py
                                            --pvalue-grid 0.01). Recorded from the logs of the search jobs:
                                            their output files were lost with the old scratch file system
                                            (Dec 2026), so this file is not rebuilt by make_table.py.
                                            Shown in the RI column.
        output_table/bds_lee_stata.csv      (lee_stata.py)   t-test, and Lee / Lee + IM from Stata's leebounds
Writes  output_table/bds_<index>_pvalues.tex   (need \\usepackage{booktabs,threeparttable} and the macro \\AR)

Usage:  python make_table.py  and  python lee_stata.py  (first, to refresh the CSVs), then
        python make_tex_tables.py
"""
import os

import pandas as pd

from run_ri import HERE, INDICES, WAVES          # run_ri puts Empirical_Applications on the path

from tex_tables import pvalue_table

CAPTION_OBJECT = {'Asset Index': 'asset index', 'Per Capita Consumption': 'per capita consumption',
                  'Food Security Index': 'food security index',
                  'Income and Revenues': 'income and revenues index'}


def main():
    ours = pd.read_csv(os.path.join(HERE, 'output_table', 'bds_ri_results.csv')).set_index('label')
    existing = pd.read_csv(os.path.join(HERE, 'output_table', 'bds_lee_stata.csv')).set_index('label')
    certified = pd.read_csv(os.path.join(HERE, 'output_table', 'bds_ri_pvalue_grid.csv')).set_index('label')
    for index, _ in INDICES:
        waves = [wave for wave, _ in WAVES]
        labels = ['%s, %s' % (index, wave) for wave in waves]
        stem = 'bds_%s_pvalues' % index.lower().replace(' ', '_')
        text = pvalue_table(
            waves, [ours.loc[label] for label in labels], [existing.loc[label] for label in labels],
            caption=r'Banerjee, Duflo and Sharma: $p$-values of tests of $\mu_{\AR}=0$, ' + CAPTION_OBJECT[index],
            label='tab:' + stem, row_header='Wave',
            generated_by='make_tex_tables.py from bds_ri_results.csv, bds_ri_pvalue_grid.csv and bds_lee_stata.csv',
            ri_grid=[certified.loc[label] for label in labels])
        path = os.path.join(HERE, 'output_table', stem + '.tex')
        open(path, 'w').write(text)
        print('->', path)
        print(text)


if __name__ == '__main__':
    main()
