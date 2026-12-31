"""Standardized always-reporter balance statistic (Python port of V.m).

Given the treatment assignment ``D`` of the n_A always-reporters, this returns a
standardized squared imbalance statistic

    A_std = g(dimA)^2 / vA

where
    dimA = (#treated always-reporters)/n1 - (#control always-reporters)/n0
    vA   = the variance of dimA under complete randomization
           = n^2 / (n-1) / (n1*n0) * p(1-p),   p = n_A / n

and g() depends on ``vtype``:
    vtype == 0 : A_std = 0                  (no contribution)
    vtype == 1 : g(dimA) = dimA             (two-sided)
    vtype == 2 : g(dimA) = min(dimA, 0)     (one-sided; only negative imbalance)

If p(1-p) is essentially degenerate (n_A near 0 or near n, so the variance floor
1e-8 binds), A_std is defined to be 0.
"""

import math

import numpy as np
from numba import njit

_VAR_FLOOR = 1e-8


def V(D, n1, n0, vtype):
    """Port of V.m.

    Parameters
    ----------
    D : 1-D array of {0, 1}
        Treatment assignment of the n_A always-reporters (1 = treated).
    n1 : int
        Total number of units assigned to treatment.
    n0 : int
        Total number of units assigned to control.
    vtype : {0, 1, 2}
        Statistic type (``type`` in the MATLAB signature): 0 -> 0,
        1 -> two-sided, 2 -> one-sided (negative imbalance only).

    Returns
    -------
    float
        The standardized statistic A_std.
    """
    D = np.asarray(D, dtype=float)

    nA = len(D)                         # number of always-reporters
    n = n1 + n0

    # p(1-p) with p = nA/n, floored to avoid divide-by-(near)-zero variance.
    p = nA / n
    vA_temp = max(p - p ** 2, _VAR_FLOOR)

    vA = np.maximum(n ** 2 / (n - 1) / (n1 * n0) * vA_temp, 1e-8)     # variance of dimA, floored
    dimA = np.sum(D) / n1 - np.sum(1.0 - D) / n0    # assignment imbalance

    # Degenerate variance (n_A ~ 0 or ~ n): no information -> 0.
    if vA_temp <= _VAR_FLOOR:
        return 0.0

    if vtype == 0:
        return 0.0
    elif vtype == 1:
        return dimA ** 2 / vA
    elif vtype == 2:
        return min(dimA, 0.0) ** 2 / vA
    else:
        raise ValueError("vtype must be 0, 1, or 2 (got %r)" % (vtype,))


@njit(cache=True)
def critical_value(type, n, n1, na1_grid, na0, alpha=0.05,nsim=20000, w=1.0):
    """Critical value of the null statistic for each candidate na1 in na1_grid.

    Returns a 1-D array (one critical value per na1). For type 1 and type 2 the
    null statistic is  Z^2 + V(type), with Z ~ N(0,1) and V simulated over nsim
    random complete-randomization draws; the critical value is its upper-5%
    (0.95) quantile. Since V(type=1) -> chi^2_1 and Z^2 ~ chi^2_1 independently,
    the type-1 statistic -> chi^2_2 (so its 0.95 quantile ~ 5.99).

    V's definition is inlined (numba cannot call the plain-Python V):
        dimA = (#treated always-reporters)/n1 - (#control always-reporters)/n0
        V(type=1) = dimA^2 / vA                  (two-sided imbalance)
        V(type=2) = min(dimA, 0)^2 / vA          (one-sided: negative imbalance)
    """
    G = len(na1_grid)
    cv = np.empty(G)

    if type == 0:
        # The outcome component is a squared studentized statistic, so its null
        # reference distribution is Z^2 (equivalently, chi-square with one df).
        z2 = np.random.standard_normal(nsim) ** 2
        q = np.quantile(z2, 1.0 - alpha)
        for g in range(G):
            cv[g] = q
        return cv
    if type != 1 and type != 2:
        raise ValueError("Invalid type: expected 0, 1, or 2.")

    # ---- type 1 / type 2: simulate Z + V(type) for every na1 in the grid ----
    n0 = n - n1
    # Shared MC draws reused for every na1: the cumulative count of treated units
    # along one random ordering gives k(nA) = #always-reporters in treatment for
    # every nA = na0 + na1 at once; plus one standard normal Z per sim.
    treated = np.zeros(n)
    treated[:n1] = 1.0
    K = np.empty((nsim, G))           # K[s, g] = k(nA) for sim s, na1 g
    Z = np.empty(nsim)               # standard normal per sim
    tmp = np.empty(n)
    for s in range(nsim):
        tmp[:] = treated
        np.random.shuffle(tmp)                       # one randomization draw
        c = np.cumsum(tmp)                           # c[m-1] = #treated in first m
        for g in range(G):
            nA = na0 + na1_grid[g]
            K[s, g] = c[nA - 1]                      # = k(nA)
        Z[s] = np.random.normal(0.0, 1.0)

    for g in range(G):
        nA = na0 + na1_grid[g]
        # V's variance term vA under randomization (inlined from V's definition)
        p = nA / n
        vA_temp = max(p - p ** 2, 1e-8)
        vA = n ** 2 / (n - 1) / (n1 * n0) * vA_temp
        stat = np.empty(nsim)
        for s in range(nsim):
            k = K[s, g]
            dimA = k / n1 - (nA - k) / n0
            if vA_temp <= 1e-8:
                Vsim = 0.0
            elif type == 1:
                Vsim = dimA ** 2 / vA                 # two-sided
            else:                                    # type == 2
                Vsim = min(dimA, 0.0) ** 2 / vA      # one-sided (negative imbalance)
            stat[s] = Z[s] ** 2 + w * Vsim           # Z^2 + w*V(type)  (~ chi^2_2 for type 1, w=1)
        cv[g] = np.quantile(stat, 1.0 - alpha)       # upper-alpha quantile (interpolated)
    return cv
