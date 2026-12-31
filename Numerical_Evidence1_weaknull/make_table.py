"""Numerical Evidence 1 (weak null): collect the simulation outputs into one table of rejection rates (5% level).

Reads   OUT/lee/<design name>.csv                        (sim_lee.py)
        OUT/ri/<design name>_seed_<seed>_<statistic>.json  (sim_ri.py)
Writes  output_table/ne1_weaknull_rejection_rates.csv, one row per design:
        lee, lee_im, cond_lee, cond_lee_im   rejection rates of the Lee-bound procedures
        ri_type0, ri_type1, ri_type2         rejection rates of the randomization tests (direction unknown)
        ri_type*_known_direction             the same tests when the direction r(1) >= r(0) is known
        normal_type*                         rejection rates of the normal-based tests (normal p-value <= 5%)
        seconds_ri_type*, seconds_normal_type*   mean computation time of the two tests (seconds)
        n_lee, n_ri_type*                    number of replications behind each rate

Usage:  NE1_WEAK_OUT=<output root of the runs> python make_table.py
"""
import glob
import json
import os

import pandas as pd

from designs import DESIGNS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('NE1_WEAK_OUT', os.path.join(HERE, 'output'))
KEYS = ['design_id', 'kappa', 'h', 'c']


def lee_rejection_rates():
    files = sorted(glob.glob(os.path.join(OUT, 'lee', '*.csv')))
    if not files:
        return pd.DataFrame(columns=KEYS)
    runs = pd.concat(map(pd.read_csv, files))
    return runs.groupby(KEYS).agg(n_lee=('seed', 'size'),
                                  lee=('rej_lee', 'mean'), lee_im=('rej_lee_im', 'mean'),
                                  cond_lee=('rej_cond_lee', 'mean'), cond_lee_im=('rej_cond_lee_im', 'mean')).reset_index()


def ri_rejection_rates():
    files = glob.glob(os.path.join(OUT, 'ri', '*.json'))
    if not files:
        return pd.DataFrame(columns=KEYS)
    runs = pd.DataFrame([json.load(open(f)) for f in files])
    runs['rej_normal'] = runs.rej_normal.astype(float)      # undecided (null) results are left out of the rate
    rates = runs.groupby(KEYS + ['statistic']).agg(n=('seed', 'size'), unknown=('rej_RI', 'mean'),
                                                   known=('rej_ge', 'mean'), normal=('rej_normal', 'mean'),
                                                   seconds=('seconds', 'mean'),
                                                   seconds_normal=('seconds_normal', 'mean')).unstack('statistic')
    table = pd.DataFrame(index=rates.index)
    for statistic in sorted(runs.statistic.unique()):
        table['n_ri_' + statistic] = rates[('n', statistic)]
        table['ri_' + statistic] = rates[('unknown', statistic)]
        table['ri_%s_known_direction' % statistic] = rates[('known', statistic)]
        table['normal_' + statistic] = rates[('normal', statistic)]
        table['seconds_ri_' + statistic] = rates[('seconds', statistic)]
        table['seconds_normal_' + statistic] = rates[('seconds_normal', statistic)]
    return table.reset_index()


def main():
    designs = pd.DataFrame([(d.design_id, d.kappa, d.h, d.c) for d in DESIGNS], columns=KEYS)
    table = designs.merge(lee_rejection_rates(), how='left', on=KEYS).merge(ri_rejection_rates(), how='left', on=KEYS)
    os.makedirs(os.path.join(HERE, 'output_table'), exist_ok=True)
    path = os.path.join(HERE, 'output_table', 'ne1_weaknull_rejection_rates.csv')
    table.to_csv(path, index=False, float_format='%.4f')
    print(table.to_string(index=False))
    print('->', path)


if __name__ == '__main__':
    main()
