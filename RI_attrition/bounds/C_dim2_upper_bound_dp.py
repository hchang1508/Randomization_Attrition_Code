"""Exact upper bound on the squared difference-in-means, by dynamic programming.

Paper-facing name for the DP subroutine of Appendix C:

  ``C_dim2_upper_bound_dp`` -- Algorithm 15. Computes the exact extrema
                               ``L*`` and ``U*`` of the difference-in-means over
                               the feasible (ordered) imputations and returns
                               ``max{(L*)^2, (U*)^2}``, the exact upper bound on
                               DIM^2. Tighter than the analytical
                               ``C_dim2_bounds``. Complexity O(na_c * na1).

Only the upper bound is used downstream, so the corresponding lower bound is not
returned. Both DP tables are still needed to produce it: if ``L*`` is large and
negative its square can be the maximum, so the minimum of the difference-in-means
has to be tracked alongside the maximum.

Naming convention: the numba-jitted kernel of a routine carries the routine's
name with a ``_numba`` suffix, so
``C_dim2_upper_bound_dp`` <-> ``C_dim2_upper_bound_dp_numba``.

The DP writes

    DIM(D^A, Y^A) = C + sum_{k=1..q} w_k * Y_{r0+k}

where the first ``na0`` always-reporters have known outcomes (contributing the
constant ``C``) and the remaining ``na1`` treated slots each carry a weight
``w_k = D_a/n_{A,1} - (1 - D_a)/n_{A,0}``. Maximising (minimising) that sum by
choosing which ``na1`` of the ``na_c`` sorted candidates fill the slots is the
classic "pick k of m in order" DP: ``dp[k][m]`` is the best total using ``k``
slots and the first ``m`` candidates.

``C_dim2_upper_bound_dp_numba`` also returns the choice tables ``ch_max`` /
``ch_min`` so a caller can backtrack the arrangements attaining the two extrema;
``C_Bound_Max_T`` (in ``bounds/C_Bound_Max_T.py``) uses them for its candidate arrangements.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def C_dim2_upper_bound_dp_numba(w, Y_AR, C_const, na1, na_c):
    """DP kernel for the exact upper bound on ``(C + sum_k w_k Y_(slot k))^2``.

    ``Y_AR`` must be sorted DESCENDING. Returns
    ``(dim2_upper, ch_max, ch_min)`` where ``dim2_upper`` is
    ``max{(L*)^2, (U*)^2}`` and the two choice tables let a caller backtrack the
    arrangements attaining ``U*`` and ``L*`` respectively.
    """
    # dp[k][m] = best sum picking k slots from the first m candidates
    dp_max = np.full((na1 + 1, na_c + 1), -1e300)
    dp_min = np.full((na1 + 1, na_c + 1), 1e300)
    for m in range(na_c + 1):
        dp_max[0, m] = 0.0
        dp_min[0, m] = 0.0
    ch_max = np.zeros((na1 + 1, na_c + 1), dtype=np.int8)
    ch_min = np.zeros((na1 + 1, na_c + 1), dtype=np.int8)

    for m in range(1, na_c + 1):
        kmax = na1 if na1 < m else m
        wym = Y_AR[m - 1]
        for k in range(1, kmax + 1):
            inc = w[k - 1] * wym
            skip = dp_max[k, m - 1]
            pick = dp_max[k - 1, m - 1] + inc
            if pick >= skip:
                dp_max[k, m] = pick
                ch_max[k, m] = 1
            else:
                dp_max[k, m] = skip
            skip2 = dp_min[k, m - 1]
            pick2 = dp_min[k - 1, m - 1] + inc
            if pick2 <= skip2:
                dp_min[k, m] = pick2
                ch_min[k, m] = 1
            else:
                dp_min[k, m] = skip2

    # U* and L* are the two extremes; only the larger square is reported.
    v1 = (C_const + dp_max[na1, na_c]) ** 2
    v2 = (C_const + dp_min[na1, na_c]) ** 2
    dim2_upper = v1 if v1 > v2 else v2
    return dim2_upper, ch_max, ch_min


@njit(cache=True)
def _slot_weights_and_const(D, Y_control, na0, na1, na1s, na0s):
    """The per-slot weights ``w`` and the known-control constant ``C``.

    ``w[j]`` is the weight of the j-th treated always-reporter slot and ``C``
    is the fixed contribution of the ``na0`` known control always-reporters.
    """
    w = np.empty(na1)
    for j in range(na1):
        w[j] = 0.0
        if na1s > 0.0:
            w[j] += D[na0 + j] / na1s
        if na0s > 0.0:
            w[j] -= (1.0 - D[na0 + j]) / na0s
    C_const = 0.0
    for a in range(na0):
        coefficient = 0.0
        if na1s > 0.0:
            coefficient += D[a] / na1s
        if na0s > 0.0:
            coefficient -= (1.0 - D[a]) / na0s
        C_const += coefficient * Y_control[a]
    return w, C_const


def C_dim2_upper_bound_dp(D, dataset):
    """Paper Algorithm 15. Exact upper bound on the squared difference-in-means.

    Parameters
    ----------
    D : 1-D array of {0, 1}
        Treatment assignment of the ``na`` always-reporters; the first
        ``dataset['na0']`` are the known (control) always-reporters.
    dataset : dict
        Needs ``na0``, ``na_c``, ``Y_AR_candidate``, ``Y_control``.

    Returns
    -------
    float
        ``max{(L*)^2, (U*)^2}`` over the feasible ordered imputations.
    """
    D = np.ascontiguousarray(np.asarray(D, dtype=float))
    na = len(D)
    na0 = dataset['na0']
    na1 = na - na0
    na_c = dataset['na_c']
    Y_AR = np.ascontiguousarray(
        np.sort(np.asarray(dataset['Y_AR_candidate'], dtype=float))[::-1])   # descend
    Y_control = np.ascontiguousarray(np.asarray(dataset['Y_control'], dtype=float))
    na1s = float(D.sum())
    na0s = float((1.0 - D).sum())
    if na1s == 0.0 and na0s == 0.0:
        return float("inf")
    w, C_const = _slot_weights_and_const(D, Y_control, na0, na1, na1s, na0s)
    dim2_upper, _, _ = C_dim2_upper_bound_dp_numba(w, Y_AR, C_const, na1, na_c)
    return float(dim2_upper)
