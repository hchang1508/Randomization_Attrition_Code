from numba import njit
import numpy as np

################################################################################
###########The function here prune the number of always reporters grid##########
################################################################################

@njit(cache=True)
def _Step1_pretest_na_grid_fast_njit(na_grid, na0, n, n1, nsim, beta, seed):
    """Kept (un-pruned) na1 values: those with pretest p-value > beta."""
    p_values = _Step1_pretest_pvalues_njit(na_grid, na0, n, n1, nsim, seed)
    return na_grid[p_values > beta]


@njit(cache=True)
def _Step1_pretest_pvalues_njit(na_grid, na0, n, n1, nsim, seed):
    """Pretest p-value for each candidate na1 (one-sided randomization test).

    For each candidate na1 in na_grid, tests whether the treated group could
    plausibly hold that many always-reporters given na0 in control, against the
    null of random assignment. The kept (un-pruned) na1 values are returned.

    Method. Place na0 + na1 always-reporters among n units, n1 of them treated,
    and compare the treated-minus-control always-reporter rate to its permutation
    distribution. The whole grid shares one set of MC draws: a single random
    ordering of the n units gives na1_perm for EVERY candidate at once, since the
    cumulative count of treated units at prefix length na0 + na1 IS na1_perm for
    that na1. So the cost is nsim shuffles total, not nsim * len(grid).

    For each of nsim random orderings we form the prefix treated-count array c
    (c[k] = #treated among the first k+1 units). For candidate na1:
        na1_perm = c[na0 - 1 + na1]      # treated always-reporters
        na0_perm = (na0 + na1) - na1_perm # control always-reporters
    and tally how often the permuted rate gap is <= the observed gap. That tally
    over nsim is the (lower-tail) p-value; na1 is kept iff p-value > beta, so a
    candidate is pruned when its implied treated rate is implausibly small.

    Assumes na0 >= 1 and na0 + max(na_grid) <= n. seed seeds np.random.
    """
    np.random.seed(seed)
    n0 = n - n1
    n_grid = len(na_grid)

    treated = np.zeros(n)
    treated[:n1] = 1.0

    obs = np.empty(n_grid)                            # observed diff per grid point
    for i in range(n_grid):
        obs[i] = na_grid[i] / n1 - na0 / n0

    counts = np.zeros(n_grid)
    for s in range(nsim):
        c = np.cumsum(np.random.permutation(treated)) # prefix #treated, length n
        for i in range(n_grid):
            na1 = na_grid[i]
            na1_perm = c[na0 - 1 + na1]                # #treated among first na0+na1
            na0_perm = (na0 + na1) - na1_perm
            perm_diff = na1_perm / n1 - na0_perm / n0
            if perm_diff <= obs[i]:
                counts[i] += 1.0

    return counts / nsim


def Step1_pretest_na_grid_fast(na_grid, na0, n, n1, nsim=20000, beta=0.005, seed=None):
    """Fast, distribution-equivalent rewrite of Step1_pretest_na_grid.

    Thin wrapper around the @njit core: handles the seed=None case (np.random.seed
    cannot take None inside nopython code) and coerces na_grid to an int array.
    """
    na_grid = np.asarray(na_grid)
    if seed is None:
        seed = np.random.randint(0, 2**31 - 1)
    return _Step1_pretest_na_grid_fast_njit(na_grid, na0, n, n1, nsim, beta, int(seed))


def Step1_pretest_pvalues(na_grid, na0, n, n1, nsim=20000, seed=None):
    """Per-na1 pretest p-values (same draws as Step1_pretest_na_grid_fast with the same seed,
    so ``na_grid[p > beta]`` reproduces its pruning exactly)."""
    na_grid = np.asarray(na_grid)
    if seed is None:
        seed = np.random.randint(0, 2**31 - 1)
    return _Step1_pretest_pvalues_njit(na_grid, na0, n, n1, nsim, int(seed))


################################################################################
# Original (slow) reference implementation, superseded by
# Step1_pretest_na_grid_fast above. Kept for documentation only.
################################################################################

# @njit(cache=True)
# def Step1_pretest_na_grid(na_grid, na0, n, n1, nsim=20000, beta=0.005):
#
#     n_grid = len(na_grid)
#     p_values = np.zeros(n_grid)
#     for i in range(n_grid):
#         na1 = na_grid[i]
#
#         observed_difference = na1/(n1) - na0/(n-n1) #observed difference in the proportion of always reporters between the treated and control groups
#         A=np.zeros((n,1))
#         A[0:na0+na1]=1
#
#         for j in range(nsim):
#             np.random.shuffle(A) #randomly shuffle the labels of always reporters and not always reporters
#             na1_perm = np.sum(A[:n1]) #number of always reporters in the treated group in the permuted data
#             na0_perm = np.sum(A[n1:]) #number of always reporters in the control group in the permuted data
#             permuted_difference = na1_perm/(n1) - na0_perm/(n-n1) #difference in the proportion of always reporters between the treated and control groups in the permuted data
#             if permuted_difference <= observed_difference:
#                 p_values[i] += 1
#
#         p_values[i] = p_values[i] / nsim #p-value for testing if the number of always reporters in the treated group is less than or equal to na1
#
#     pruned_na_grid = na_grid[p_values > beta] #prune the numbers of possible always reporters in the treated group that are rejected by the test
#
#     return pruned_na_grid

