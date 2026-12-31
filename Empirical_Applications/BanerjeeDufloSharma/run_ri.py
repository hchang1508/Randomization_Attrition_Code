"""Banerjee, Duflo & Sharma: randomization test under attrition for the 16 outcomes of Table 1.

Sample: the 988 households of the data set that have a village-hamlet code (522 treated, 466 control),
treated as completely randomized. This is the sample of the regressions of the paper's Table 1 (village-hamlet
fixed effects): the number of reporters of every outcome equals the N published there (e.g. income and
revenues: 814, 875, 869, 885). The 3 households without a code are left out, as in the paper.
Outcomes: 4 indices x 4 endline waves; an outcome is reported (R = 1) when it is not missing.

    case   index                    waves (cases in this order)
    1-4    Asset Index              18 months, 3 years, 7 years, 10 years
    5-8    Per Capita Consumption   "
    9-12   Food Security Index      "
    13-16  Income and Revenues      "

The tests (type-2 statistic, beta = 0.005, levels 5% and 10%) are described in ../ri_application.py.

Usage:  python run_ri.py <case 1-16> [--n-jobs K] [--na-jobs J] [--skip-step3]
        python run_ri.py <case> --pvalue-grid 0.01 [--n-jobs K] [--na-jobs J]
            -> OUT/ri/<case name>_pvalue_grid_010.json   (smallest grid level at which the test rejects)
            -> OUT/ri/<case name>.json   (see ../ri_application.py for the other files)
        python run_ri.py list
OUT = $BDS_OUT, or ./output when the variable is not set.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # Empirical_Applications, for `import ri_application`
OUT = os.environ.get('BDS_OUT', os.path.join(HERE, 'output'))

INDICES = [('Asset Index', 'asset_ind_tot'),
           ('Per Capita Consumption', 'index_ctotal'),
           ('Food Security Index', 'index_foodsecurity'),
           ('Income and Revenues', 'ind_increv_updated')]
WAVES = [('18 months', '18mo'), ('3 years', '3yr'), ('7 years', '7yr'), ('10 years', '10yr')]

# (case name, label, column of the data set), in case order 1, ..., 16
CASES = [('%s_%s' % (index.lower().replace(' ', '_'), short), '%s, %s' % (index, wave), '%s_el%d' % (stem, k))
         for index, stem in INDICES for k, (wave, short) in enumerate(WAVES, start=1)]


def load_case(case_id):
    """(case name, label, Y, D, R) of case 1, ..., 16."""
    name, label, column = CASES[case_id - 1]
    data = pd.read_csv(os.path.join(HERE, 'data', 'BDS_Table1_households.csv'),
                       dtype={'prano': str, 'hhidasperpra': str})
    data = data[data.vil_ham.notna()]               # the sample of the paper's Table 1 (see above)
    D = data.treatment.to_numpy(int)
    assert (D.sum(), len(D) - D.sum()) == (522, 466), 'unexpected sample'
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
