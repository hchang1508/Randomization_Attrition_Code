"""Normal-based test under attrition: p-value of the statistic of package RI_attrition against its
asymptotic (normal) reference distribution. Used by the sim_ri.py of the Numerical Evidence folders.

For a number na1 of treated always-reporters, the package bounds the observed statistic from below by obs_L
(Step 2). Under the null the statistic is asymptotically  Z^2 + V,  with Z standard normal and V the balance
term of the always-reporters (bounds/V.py):
    balance_type 0   V = 0
    balance_type 1   V = dimA^2 / vA             (two-sided)
    balance_type 2   V = min(dimA, 0)^2 / vA     (one-sided)
where dimA = k / n1 - (na - k) / n0, the number k of treated always-reporters is hypergeometric
(na = na0 + na1 always-reporters among n = n1 + n0 units) and vA is the variance of dimA. The p-value at na1 is
    P(Z^2 + V >= obs_L) = sum_k P(k) * P(Z^2 >= obs_L - V(k)).

The number of always-reporters is unknown: Step 1 keeps every na1 whose pretest p-value exceeds beta, and the
p-value of a monotonicity direction is the largest one over the kept na1. beta is added by the caller.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np
from scipy.stats import hypergeom, norm

from RI_attrition.A_master_continuous_Step1_pretest import Step1_pretest_pvalues
from RI_attrition.IP_subroutines.B_Create_Lower_Bound_Observed import B_Create_Lower_Bound_Observed


def normal_p_value(obs_L, na, n1, n0, balance_type):
    """P(Z^2 + V >= obs_L) with na always-reporters."""
    n = n1 + n0
    low, high = hypergeom.support(n, na, n1)
    k = np.arange(low, high + 1)
    share = na / n
    balance = np.zeros(len(k))
    if balance_type != 0 and share * (1 - share) > 1e-8:        # same degenerate-variance rule as bounds/V.py
        variance = n ** 2 / ((n - 1) * n1 * n0) * share * (1 - share)
        imbalance = k / n1 - (na - k) / n0
        if balance_type == 2:
            imbalance = np.minimum(imbalance, 0.0)
        balance = imbalance ** 2 / variance
    tail = 2 * norm.sf(np.sqrt(np.maximum(0.0, obs_L - balance)))
    return float(hypergeom.pmf(k, n, na, n1) @ tail)


def _step2_one_na1(job):
    """Step 2 of the package at one na1 -> (normal p-value, heuristic randomization p-value)."""
    y_treat, y_control, na1, n1, n0, balance_type, level = job
    na0 = len(y_control)
    obs_L, _, p_heuristic, *_ = B_Create_Lower_Bound_Observed(
        y_treat, y_control, na1, na0, len(y_treat), n1, n0, balance_type, alpha=level, tol=1e-2, output_flag=0)
    return normal_p_value(float(obs_L), na0 + na1, n1, n0, balance_type), float(p_heuristic)


class Step2Pool:
    """Worker processes for the Step-2 calls, with a time limit.

    A Step-2 solve of the package has no time limit and, for a few data sets, does not finish within a day.
    `run` waits at most `time_limit` seconds for a batch of calls; calls still running then are given up
    (their result is None) and the workers are replaced, so that a stuck solve cannot hold up the run.
    """

    def __init__(self, n_workers, time_limit):
        self.n_workers, self.time_limit = max(1, n_workers), time_limit
        self._start()

    def _start(self):
        self.executor = ProcessPoolExecutor(self.n_workers, mp_context=multiprocessing.get_context('spawn'))

    def run(self, jobs):
        futures = [self.executor.submit(_step2_one_na1, job) for job in jobs]
        _, unfinished = wait(futures, timeout=self.time_limit)
        results = [None if future in unfinished else future.result() for future in futures]
        if unfinished:
            self.close()
            self._start()
        return results

    def close(self):
        processes = list(self.executor._processes.values())
        self.executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            process.terminate()


def normal_test_given_direction(Y, D, R, balance_type, beta, level, n_draws_pretest, seed, pool):
    """Normal-based and heuristic p-values assuming r(1) >= r(0): the largest ones over the kept na1.

    Steps 1 and 2 of the package are run for every kept na1 (no early stop) on the workers of `pool`
    (a Step2Pool). Returns (normal p-value, heuristic randomization p-value, number of kept na1, number of
    kept na1 whose Step 2 did not finish within the time limit of the pool). Both p-values are 0 when the
    pretest rules out every na1 (the data reject this direction) and 1 when na1 = 0 is kept (the statistic
    is undefined without treated always-reporters; counted as a non-rejection). When some na1 are
    unfinished, the p-values are the largest ones over the finished na1, hence lower bounds. `level` is
    passed to the package's Step 2 and does not affect the p-values.

    Each Step-2 call usually takes about a second, nearly all of it in the package's simulations of the
    heuristic p-value and of its critical value.
    """
    y_treat = np.sort(Y[(D == 1) & (R == 1)])
    y_control = Y[(D == 0) & (R == 1)]
    n1 = int(D.sum())
    n0 = len(D) - n1
    na0 = len(y_control)
    if na0 == 0:                       # no control reporters: the package does not reject
        return 1.0, 1.0, 0, 0
    grid = np.arange(len(y_treat) + 1)
    kept = grid[Step1_pretest_pvalues(grid, na0, n1 + n0, n1, nsim=n_draws_pretest, seed=seed) > beta]
    if len(kept) == 0:
        return 0.0, 0.0, 0, 0
    if kept[0] == 0:
        return 1.0, 1.0, len(kept), 0
    results = pool.run([(y_treat, y_control, int(na1), n1, n0, balance_type, level) for na1 in kept])
    finished = [r for r in results if r is not None]
    return (max((r[0] for r in finished), default=0.0), max((r[1] for r in finished), default=0.0),
            len(kept), len(results) - len(finished))
