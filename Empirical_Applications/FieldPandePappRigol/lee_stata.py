"""Field, Pande, Papp & Rigol: Lee-bound tests from Stata's `leebounds` and the t-test, for the 3 outcomes.

Same samples as run_ri.py. The tests are described in ../lee_application.py.

Usage:  module load Stata/19;  python lee_stata.py     -> output_table/fppr_lee_stata.csv
"""
import os

from run_ri import CASES, HERE, load_case        # run_ri puts Empirical_Applications on the path

from lee_application import lee_table

if __name__ == '__main__':
    lee_table(load_case, len(CASES), os.path.join(HERE, 'output_table', 'fppr_lee_stata.csv'))
