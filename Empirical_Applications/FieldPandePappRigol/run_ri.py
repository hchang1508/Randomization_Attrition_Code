"""Field, Pande, Papp & Rigol (2013): randomization test under attrition for the 3 outcomes.

Sample: 845 clients (D = sec_treat, the grace-period arm), treated as completely randomized across clients
(FPPR randomized 169 loan groups; clustering is ignored). An outcome is reported (R = 1) when it is not missing.

    case 1   Business capital               (Capital)
    case 2   Weekly business profit         (Profit)
    case 3   Log monthly household income   (ln_Q50)

The tests (type-2 statistic, beta = 0.005, levels 5% and 10%) are described in ../ri_application.py.

Usage:  python run_ri.py <case 1-3> [--n-jobs K] [--na-jobs J] [--skip-step3]
        python run_ri.py <case> --pvalue-grid 0.01 [--n-jobs K] [--na-jobs J]
            -> OUT/ri/<case name>_pvalue_grid_010.json   (smallest grid level at which the test rejects)
            -> OUT/ri/<case name>.json   (see ../ri_application.py for the other files)
        python run_ri.py list
OUT = $FPPR_OUT, or ./output when the variable is not set.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # Empirical_Applications, for `import ri_application`
OUT = os.environ.get('FPPR_OUT', os.path.join(HERE, 'output'))

# (case name, label, column of the data set), in case order 1, 2, 3
CASES = [('capital', 'Business capital', 'Capital'),
         ('profit', 'Weekly business profit', 'Profit'),
         ('log_income', 'Log monthly household income', 'ln_Q50')]


def load_case(case_id):
    """(case name, label, Y, D, R) of case 1, 2, 3."""
    name, label, column = CASES[case_id - 1]
    data = pd.read_stata(os.path.join(HERE, 'data', 'Grace-Period-Data.dta'), convert_categoricals=False)
    D = data.sec_treat.to_numpy(int)
    Y = data[column].to_numpy(float)
    return name, label, Y, D, (~pd.isna(Y)).astype(int)


def main():
    if sys.argv[1:] == ['list']:
        for case_id, (name, label, column) in enumerate(CASES, start=1):
            print('%2d  %-34s %s' % (case_id, name, label))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('case_id', type=int, choices=range(1, len(CASES) + 1))
    parser.add_argument('--n-jobs', type=int, default=2, help='cores of each na process in Step 3')
    parser.add_argument('--na-jobs', type=int, default=1, help='Step 3: na run at once (n-jobs cores each)')
    parser.add_argument('--skip-step3', action='store_true', help='Steps 1-2 only')
    parser.add_argument('--pvalue-grid', type=float, default=None,
                        help='bracket the p-value on this grid of levels (e.g. 0.01) instead of testing at 5%% and 10%%')
    args = parser.parse_args()

    from ri_application import p_value_search, run_case
    name, label, Y, D, R = load_case(args.case_id)
    if args.pvalue_grid is not None:
        p_value_search(name, label, Y, D, R, OUT, grid=args.pvalue_grid, n_jobs=args.n_jobs,
                       na_jobs=args.na_jobs)
        return
    run_case(name, label, Y, D, R, OUT, n_jobs=args.n_jobs, na_jobs=args.na_jobs, skip_step3=args.skip_step3)


if __name__ == '__main__':
    main()
