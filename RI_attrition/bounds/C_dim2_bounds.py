"""Analytical bounds on the NUMERATOR of the studentized statistic.

Paper-facing name for the subroutine of Appendix C (Python port of
``C_create_LU_n.m``):

  ``C_dim2_bounds``  -- Algorithm 13. Bounds the squared difference-in-means
                        (the NUMERATOR of the statistic).

The companion routine for the DENOMINATOR (the variance term) lives in
``C_var_bounds.py``.

The body is the previous ``create_LU_n`` verbatim -- only the name changed.
``create_LU_n`` remains available as an alias so older call sites keep working.

``C_dim2_bounds`` bounds

    ( (1 / n_{A,1}) * sum over treated always-reporters of Y
      - (1 / n_{A,0}) * sum over control always-reporters of Y )^2.

Each group's mean is bounded by assigning the smallest candidate outcomes
(lower) or the largest candidate outcomes (upper) to that group. The two mean
bounds give an interval for the difference, which is then squared (taking the
sign of the interval into account).

The always-reporters are ordered so that the first ``r0`` of them are the KNOWN
always-reporters (aligned with ``Y_control``) and the rest are CANDIDATE
always-reporters (with sorted outcomes ``Y_candidate``).
"""

import numpy as np


def C_dim2_bounds(D, Y_control, Y_candidate, r0):
    """Bounds on the squared-mean term for n_A always-reporters.

    Paper: Algorithm 13, ``C_dim2_bounds``.

    Parameters
    ----------
    D : 1-D array of {0, 1}
        Treatment assignment of the n_A always-reporters (first ``r0`` known).
    Y_control : 1-D array, length r0
        Outcomes of the r0 known always-reporters (observed control group).
    Y_candidate : 1-D array
        INCREASINGLY-SORTED outcomes of the candidate always-reporters.
    r0 : int
        Number of known always-reporters.

    Returns
    -------
    (L_return, U_return) : tuple of float
        Lower and upper bounds on the squared difference of group means.
    """
    D = np.asarray(D, dtype=float)
    Y_control = np.asarray(Y_control, dtype=float)
    Y_candidate = np.sort(np.asarray(Y_candidate, dtype=float)) #increasing
    n_cand = len(Y_candidate)

    na1 = int(np.sum(D))                  # always-reporters assigned to treatment
    na0 = int(np.sum(1.0 - D))            # always-reporters assigned to control

    # With no always-reporters in either group, the difference in means is
    # unidentified; follow the paper's convention and return vacuous bounds.
    if na1 == 0 and na0 == 0:
        return -np.inf, np.inf

    D0 = D[:r0]
    r01 = int(np.sum(D0))                 # known reporters -> treatment
    r00 = int(np.sum(1.0 - D0))           # known reporters -> control

    r11 = na1 - r01                       # treated candidate slots
    r10 = na0 - r00                       # control candidate slots

    sum_treated_known = np.sum(D0 * Y_control)          # known outcomes -> treatment
    sum_control_known = np.sum((1.0 - D0) * Y_control)  # known outcomes -> control

    # ------------------------------------------------------------------
    # Treated-group mean bounds:  L1 <= mean_treated <= U1
    # ------------------------------------------------------------------
    if na1 == 0:
        L1 = 0.0
        U1 = 0.0
    elif r11 != 0:
        L1 = (sum_treated_known + np.sum(Y_candidate[:r11])) / na1            # smallest r11
        U1 = (sum_treated_known + np.sum(Y_candidate[n_cand - r11:])) / na1   # largest r11
    else:
        L1 = sum_treated_known / na1
        U1 = sum_treated_known / na1

    # ------------------------------------------------------------------
    # Control-group mean bounds:  L0 <= mean_control <= U0
    # ------------------------------------------------------------------
    if na0 == 0:
        L0 = 0.0
        U0 = 0.0
    elif r10 != 0:
        L0 = (sum_control_known + np.sum(Y_candidate[:r10])) / na0            # smallest r10
        U0 = (sum_control_known + np.sum(Y_candidate[n_cand - r10:])) / na0   # largest r10
    else:
        L0 = sum_control_known / na0
        U0 = sum_control_known / na0

    # ------------------------------------------------------------------
    # Difference of means, then square respecting the sign of the interval.
    # ------------------------------------------------------------------
    L = L1 - U0
    U = U1 - L0

    if L * U >= 0:            # interval doesn't straddle 0 -> both ends are extremes
        L_return = min(L ** 2, U ** 2)
        U_return = max(L ** 2, U ** 2)
    else:                     # interval straddles 0 -> smallest square is 0
        L_return = 0.0
        U_return = max(L ** 2, U ** 2)

    return L_return, U_return


# Backwards-compatible alias for the pre-rename call sites.
create_LU_n = C_dim2_bounds
