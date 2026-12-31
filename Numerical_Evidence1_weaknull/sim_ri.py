"""Numerical Evidence 1 (weak null): randomization tests under attrition (package RI_attrition, needs Gurobi).

Three test statistics per replication, each with its own Step-1 pretest level beta
(the bound test then runs at level ALPHA - beta):

    type0   no always-reporter balance term,     beta = 0.01
    type1   two-sided balance term,              beta = 0.005
    type2   one-sided balance term,              beta = 0.005

The data are the same as in sim_lee.py: replication `seed` of a design is generate_data(design, seed).

Monotonicity direction. The package's pipeline assumes r(1) >= r(0). Each test is run twice:
    rej_ge   on the data as they are                         (direction r(1) >= r(0), the true one here)
    rej_le   with the arms swapped and the outcomes negated  (direction r(1) <= r(0); the effect keeps its sign)
    rej_RI   = rej_ge * rej_le: the test that does not know the direction rejects only if both reject.
If the Step-1 pretest rules out every number of always-reporters under a direction, the data reject
that direction, which counts as a rejection for it.

Normal-based test (../normal_test.py): the same statistic against its normal reference distribution.
    normal_p        p-value: the largest one over both directions and the kept numbers of always-reporters,
                    plus beta;  rej_normal = 1 if normal_p <= ALPHA
    seconds_normal  its computation time (Steps 1-2 for every kept number, both directions; wall time on
                    --normal-jobs worker processes, most of it in simulations the normal test does not need)
    normal_n_unfinished   kept numbers whose Step-2 solve did not finish within NORMAL_TIME_LIMIT (per
                    direction); if > 0, normal_p is a lower bound and rej_normal is 0 or, if undecided, null
    seconds         computation time of the randomization test (the package's Steps 1-3, both directions)
The package's own normal-based decision (simulated critical value, no p-value) is saved as
rej_normal_package. heuristic_p_lower is the heuristic lower bound on the randomization p-value.

Usage (a finished (design, seed, statistic) is skipped, so an interrupted run can simply be restarted;
a result file written before the normal-based p-value was added counts as unfinished and is redone):
    python sim_ri.py <design_id> <seed> [--statistics type0 type1 type2] [--n-jobs K]
        -> OUT/ri/<design name>_seed_<seed>_<statistic>.json
Step 3 parallelism: with the environment variable RI_NA_JOBS = J > 1 the package runs J numbers of
always-reporters (na) at a time, each in its own process on K cores (J x K cores in total).
OUT = $NE1_WEAK_OUT, or ./output when the variable is not set.
"""
import argparse
import json
import os
import sys
import time

# One numerical-library thread per process: Step 3 runs several na at once, each in its own process, and
# every process would otherwise start a BLAS/OpenMP thread for each core and oversubscribe the node.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # repository root, for `import RI_attrition`
from RI_attrition import RI_attrition

from normal_test import Step2Pool, normal_test_given_direction

from designs import N, generate_data, get_design

ALPHA = 0.05                  # level of the test
N_DRAWS_PRETEST = 10000       # Monte Carlo draws of the Step-1 pretest
N_DRAWS_STEP3 = 1000          # re-randomization draws of Step 3
NORMAL_TIME_LIMIT = 600       # seconds allowed for the Step-2 calls of the normal-based test, per direction

# statistic name -> (balance_type of RI_attrition, pretest level beta)
STATISTICS = {'type0': (0, 0.010),
              'type1': (1, 0.005),
              'type2': (2, 0.005)}

OUT = os.environ.get('NE1_WEAK_OUT', os.path.join(HERE, 'output'))


def ri_test_given_direction(Y, D, R, balance_type, beta, seed, n_jobs):
    """Randomization test assuming r(1) >= r(0).

    Returns (reject, Step-3 p-value or None, normal): `normal` is the decision of the normal-based test,
    the same statistic compared with its asymptotic critical value (Step 2 of the package).
    """
    ri = RI_attrition(n=N, n1=int(D.sum()), direction='r1>=r0')
    ri.y_obs, ri.D, ri.r_obs = Y, D, R
    ri.y_treat = np.sort(Y[(D == 1) & (R == 1)])
    ri.y_control = Y[(D == 0) & (R == 1)]

    ri.balance_type = balance_type
    ri.sig_level = ALPHA
    ri.pretest_sig_level = beta
    ri.num_sim_draws = N_DRAWS_PRETEST
    ri.step3_nsim = N_DRAWS_STEP3
    ri.seed = seed
    ri.n_jobs = n_jobs

    try:
        reject = int(ri.randomization_inference_with_attrition_no_covariates())
    except ValueError as error:
        if 'na_grid empty' not in str(error):
            raise
        reject = 1                       # the pretest rules out this direction altogether
    p_value = ri.step3_p_value           # NaN when Step 3 was not needed
    return reject, (None if np.isnan(p_value) else float(p_value)), int(bool(ri.Asy_Rej))


def run_replication(design, seed, statistic, n_jobs, pool):
    """One statistic on replication `seed` of a design, under both monotonicity directions."""
    balance_type, beta = STATISTICS[statistic]
    _, observed = generate_data(design, seed)
    Y, D, R = observed.Y.values, observed.D.values.astype(float), observed.R.values.astype(float)

    start = time.time()
    print('=== %s, direction r1 >= r0 ===' % statistic, flush=True)
    rej_ge, p_ge, package_ge = ri_test_given_direction(Y, D, R, balance_type, beta, seed, n_jobs)
    print('=== %s, direction r1 <= r0 (arms swapped, outcomes negated) ===' % statistic, flush=True)
    rej_le, p_le, package_le = ri_test_given_direction(-Y, 1 - D, R, balance_type, beta, seed, n_jobs)
    seconds = time.time() - start

    start = time.time()
    print('=== %s, normal-based p-value (Steps 1-2 for every kept na1, both directions) ===' % statistic, flush=True)
    Y0 = np.where(R == 1, Y, 0.0)
    normal_ge, heuristic_ge, _, open_ge = normal_test_given_direction(Y0, D, R, balance_type, beta, ALPHA - beta,
                                                                      N_DRAWS_PRETEST, seed, pool)
    normal_le, heuristic_le, _, open_le = normal_test_given_direction(-Y0, 1 - D, R, balance_type, beta,
                                                                      ALPHA - beta, N_DRAWS_PRETEST, seed, pool)
    normal_p = min(1.0, max(normal_ge, normal_le) + beta)
    # Step-2 calls that hit NORMAL_TIME_LIMIT leave normal_p a lower bound: a non-rejection stands,
    # a rejection cannot be claimed (rej_normal = None).
    n_unfinished = open_ge + open_le
    rej_normal = 0 if normal_p > ALPHA else (1 if n_unfinished == 0 else None)
    seconds_normal = time.time() - start

    return dict(design_id=design.design_id, kappa=design.kappa, h=design.h, c=design.c, seed=seed,
                statistic=statistic, balance_type=balance_type, beta=beta, alpha=ALPHA,
                n_draws_pretest=N_DRAWS_PRETEST, n_draws_step3=N_DRAWS_STEP3,
                na_jobs=int(os.environ.get('RI_NA_JOBS') or 1), n_jobs=n_jobs,
                rej_RI=rej_ge * rej_le, rej_ge=rej_ge, rej_le=rej_le, p_ge=p_ge, p_le=p_le,
                rej_normal=rej_normal, normal_p=normal_p, normal_p_ge=normal_ge, normal_p_le=normal_le,
                normal_n_unfinished=n_unfinished,
                heuristic_p_lower=min(1.0, max(heuristic_ge, heuristic_le) + beta),
                rej_normal_package=package_ge * package_le, rej_normal_package_ge=package_ge,
                rej_normal_package_le=package_le,
                seconds=seconds, seconds_normal=seconds_normal)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('design_id', type=int)
    parser.add_argument('seed', type=int)
    parser.add_argument('--statistics', nargs='+', default=list(STATISTICS), choices=list(STATISTICS))
    parser.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)),
                        help='cores of Step 3; with RI_NA_JOBS > 1, cores of each na process')
    parser.add_argument('--normal-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)),
                        help='worker processes of the normal-based p-value (Step 2 at every kept na1)')
    args = parser.parse_args()

    design = get_design(args.design_id)
    os.makedirs(os.path.join(OUT, 'ri'), exist_ok=True)
    todo = []
    for statistic in args.statistics:
        path = os.path.join(OUT, 'ri', '%s_seed_%d_%s.json' % (design.name, args.seed, statistic))
        if os.path.exists(path) and 'normal_p' in json.load(open(path)):
            print('already done, skipping:', path, flush=True)
            continue
        todo.append((statistic, path))
    # one pool of worker processes for the normal-based p-values of all statistics (idle during the RI test)
    pool = Step2Pool(args.normal_jobs, NORMAL_TIME_LIMIT) if todo else None
    for statistic, path in todo:
        result = run_replication(design, args.seed, statistic, args.n_jobs, pool)
        with open(path, 'w') as f:
            json.dump(result, f)
        print('design %d (%s) seed %d %s: reject = %d (r1>=r0: %d, r1<=r0: %d), %.1f s; '
              'normal p = %.4f, reject = %s, %d na1 unfinished, %.1f s -> %s'
              % (design.design_id, design.name, args.seed, statistic, result['rej_RI'], result['rej_ge'],
                 result['rej_le'], result['seconds'], result['normal_p'], result['rej_normal'],
                 result['normal_n_unfinished'], result['seconds_normal'], path), flush=True)
    if pool is not None:
        pool.close()


if __name__ == '__main__':
    main()
