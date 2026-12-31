"""``C_Bound_Max_T``: solver-free bounds on the max statistic for one assignment.

Port of ``B_Guess_Max_T.m``, extracted from the old ``Step3_helper.py``. For a fixed AR
assignment ``D`` it returns BOTH sides of the Block-2 bracket without touching a
solver:

  * a FEASIBLE (hence lower) bound on ``max T`` -- the best statistic among four
    candidate AR arrangements (the DP-max / DP-min backtracks plus the top-na1 and
    bottom-na1 arrangements);
  * the EXACT maximum of the numerator ``(Ybar1-Ybar0)^2``, from the DP in
    ``C_dim2_upper_bound_dp.py`` (paper Algorithm 15), which the caller combines
    with a variance bound to get an upper bound.

Conventions: ``Y_AR_candidate`` are the treated responders' (candidate AR)
outcomes, ``Y_control`` the control responders' known outcomes.
"""

import numpy as np
from numba import njit

from .V import V
from .C_dim2_upper_bound_dp import C_dim2_upper_bound_dp_numba, _slot_weights_and_const


@njit(cache=True)
def C_Bound_Max_T_numba(D, Y_AR, Y_control, na0, na1, na_c, na1s, na0s, Vs):
    """Numba core of ``C_Bound_Max_T`` (na1 >= 1). ``Y_AR`` must be sorted
    DESCENDING. Returns ``(T_best, Y_best, nU_exact)``; see ``C_Bound_Max_T``.
    """
    # Per-slot weights + the known-control constant, then the DP for the exact
    # upper bound on DIM^2 (paper Algorithm 15, C_dim2_upper_bound_dp). That
    # bound IS the exact max numerator; ch_max / ch_min drive the backtracking.
    w, C_const = _slot_weights_and_const(D, Y_control, na0, na1, na1s, na0s)
    nU_exact, ch_max, ch_min = C_dim2_upper_bound_dp_numba(
        w, Y_AR, C_const, na1, na_c)

    # build the four candidate arrangements, keep the one with the largest T
    na = na0 + na1
    best_T = -1e300
    best_Y = np.empty(na)
    Y = np.empty(na)
    sel = np.empty(na1, dtype=np.int64)
    for cand in range(4):
        for a in range(na0):
            Y[a] = Y_control[a]
        if cand <= 1:                                  # backtrack DP-max / DP-min
            k = na1
            mm = na_c
            while k > 0 and mm > 0:
                c = ch_max[k, mm] if cand == 0 else ch_min[k, mm]
                if c == 1:
                    sel[k - 1] = mm
                    k -= 1
                mm -= 1
            for j in range(na1):
                Y[na0 + j] = Y_AR[sel[j] - 1]
        elif cand == 2:                                # highest na1 (top, descending)
            for j in range(na1):
                Y[na0 + j] = Y_AR[j]
        else:                                          # lowest na1 (bottom, descending)
            for j in range(na1):
                Y[na0 + j] = Y_AR[na_c - na1 + j]

        Y1 = 0.0; Y0 = 0.0; Y1sq = 0.0; Y0sq = 0.0
        for a in range(na):
            ya = Y[a]
            if D[a] == 1.0:
                Y1 += ya; Y1sq += ya * ya
            else:
                Y0 += ya; Y0sq += ya * ya
        Y1 /= na1s; Y0 /= na0s; Y1sq /= na1s; Y0sq /= na0s
        DIM = (Y1 - Y0) ** 2
        VAR = (Y1sq - Y1 * Y1) / na1s + (Y0sq - Y0 * Y0) / na0s
        T = Vs if VAR < 1e-12 else DIM / VAR + Vs
        if T > best_T:
            best_T = T
            for a in range(na):
                best_Y[a] = Y[a]

    return best_T, best_Y, nU_exact


def C_Bound_Max_T(D, dataset, balance_type):
    """Port of ``B_Guess_Max_T.m``.

    Returns ``(T_best, Y_best, nU_exact)``:
      * ``T_best``    -- a *feasible* (hence lower) bound on the max of T+V, the
                         best statistic among four candidate AR arrangements.
      * ``Y_best``    -- the corresponding imputed AR outcomes.
      * ``nU_exact``  -- the *exact* maximum of the numerator ``(Ybar1-Ybar0)^2``
                         over all feasible imputations, via DP on the slot
                         weights. Complexity ``O(na_c * na1)``.
    """
    D = np.ascontiguousarray(np.asarray(D, dtype=float))
    na = len(D)
    na0 = dataset['na0']
    na1 = na - na0
    na_c = dataset['na_c']
    Y_AR = np.ascontiguousarray(
        np.sort(np.asarray(dataset['Y_AR_candidate'], dtype=float))[::-1])     # descend
    Y_control = np.ascontiguousarray(np.asarray(dataset['Y_control'], dtype=float))
    n1 = dataset['n1']
    n0 = dataset['n0']

    na1s = float(D.sum())
    na0s = float((1.0 - D).sum())
    Vs = V(D, n1, n0, balance_type)

    # Special case na == na0 (no treated AR slots to decide): Y is fully known.
    if na1 == 0:
        Y_best = Y_control.copy()
        Y1 = (Y_best @ D) / na1s
        Y0 = (Y_best @ (1.0 - D)) / na0s
        Y1sq = ((Y_best ** 2) @ D) / na1s
        Y0sq = ((Y_best ** 2) @ (1.0 - D)) / na0s
        VAR = (Y1sq - Y1 ** 2) / na1s + (Y0sq - Y0 ** 2) / na0s
        T_best = Vs if VAR < 1e-12 else (Y1 - Y0) ** 2 / VAR + Vs
        return T_best, Y_best, (Y1 - Y0) ** 2

    T_best, Y_best, nU_exact = C_Bound_Max_T_numba(
        D, Y_AR, Y_control, na0, na1, na_c, na1s, na0s, Vs)
    return float(T_best), Y_best, float(nU_exact)
