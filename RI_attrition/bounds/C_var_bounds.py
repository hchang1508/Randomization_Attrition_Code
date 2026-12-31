"""Analytical bounds on the DENOMINATOR of the studentized statistic.

Paper-facing name for the subroutine of Appendix C (Python port of
``C_create_LU_d.m``):

  ``C_var_bounds``   -- the variance term (the DENOMINATOR). The paper states
                        this as four separate algorithms,
                        ``C_v1_min`` / ``C_v0_min`` (lower) and
                        ``C_v1_max`` / ``C_v0_max`` (upper); here they remain
                        the four inline loops of a single routine, which also
                        applies the 1/n_{A,1}, 1/n_{A,0} weights that combine
                        them into var_treated/n_{A,1} + var_control/n_{A,0}.

The companion routine for the NUMERATOR (the squared difference-in-means) lives
in ``C_dim2_bounds.py``.

The body is the previous ``create_LU_d`` verbatim -- only the name changed.
``create_LU_d`` remains available as an alias so older call sites keep working.

``C_var_bounds`` bounds

    var_treated / n_{A,1} + var_control / n_{A,0}

where each group's variance is minimised (lower bound) over a contiguous block
of the sorted candidates, and maximised (upper bound) by taking the most extreme
candidates (some smallest + some largest).

The always-reporters are ordered so that the first ``r0`` of them are the KNOWN
always-reporters (aligned with ``Y_control``) and the rest are CANDIDATE
always-reporters (with sorted outcomes ``Y_candidate``).
"""

import numpy as np


def C_var_bounds(D, Y_control, Y_candidate, r0):
    """Bounds on the variance term for n_A always-reporters.

    Paper: Algorithms 16-19 (``C_v1_min``, ``C_v0_min``, ``C_v1_max``,
    ``C_v0_max``) computed inline, then combined with the 1/n_{A,1},
    1/n_{A,0} weights.

    Parameters
    ----------
    D : 1-D array of {0, 1}
        Treatment assignment for the n_A always-reporters. The first ``r0``
        entries are the known always-reporters (aligned with ``Y_control``); the
        remainder are candidates.
    Y_control : 1-D array, length r0
        Outcomes of the known always-reporters (observed control group).
    Y_candidate : 1-D array
        INCREASINGLY-SORTED outcomes of the candidate always-reporters.
    r0 : int
        Number of known always-reporters.

    Returns
    -------
    (L, U) : tuple of float
        Lower and upper bounds on the variance quantity.
    """
    D = np.asarray(D, dtype=float)
    Y_control = np.asarray(Y_control, dtype=float)
    Y_candidate = np.sort(np.asarray(Y_candidate, dtype=float)) #increasing

    D0 = D[:r0]                          # assignment of the known always-reporters
    r01 = int(np.sum(D0))                # treated known always-reporters
    r00 = int(np.sum(1.0 - D0))          # control known always-reporters

    np_ = len(Y_candidate)               # number of candidates

    nA1 = int(np.sum(D))                 # total treated always-reporters
    nA0 = int(np.sum(1.0 - D))           # total control always-reporters

    # Follow the paper's corner-case convention. If neither group exists, the
    # variance term is unidentified and the bounds are vacuous.
    if nA1 == 0 and nA0 == 0:
        return -np.inf, np.inf

    r11 = nA1 - r01                      # treated candidate always-reporters
    r10 = nA0 - r00                      # control candidate always-reporters

    yc_treated = Y_control[D0 == 1]      # known reporters assigned to treatment
    yc_control = Y_control[D0 == 0]      # known reporters assigned to control

    # ------------------------------------------------------------------
    # Lower bound on the variance: minimise over a contiguous window of the
    # sorted candidates (the lowest-spread block).      [paper: C_v1_min]
    # ------------------------------------------------------------------
    min_val1 = np.inf
    for i in range(0, np_ - r11 + 1):
        Y = np.concatenate((Y_candidate[i:i + r11], yc_treated))
        if Y.size == 0:                  # only in degenerate nA1==0 cases (unused)
            continue
        v1 = np.var(Y)                   # population variance == var(Y, 1)
        if v1 < min_val1:
            min_val1 = v1

    # [paper: C_v0_min]
    min_val0 = np.inf
    for i in range(0, np_ - r10 + 1):
        Y = np.concatenate((Y_candidate[i:i + r10], yc_control))
        if Y.size == 0:
            continue
        v0 = np.var(Y)
        if v0 < min_val0:
            min_val0 = v0

    if min_val1 == np.inf:               # loop never ran (r11 > np_)
        min_val1 = 0.0

    # ------------------------------------------------------------------
    # Upper bound on the variance: maximise by taking the i smallest and the
    # (r11 - i) largest candidates (push mass to the extremes). [paper: C_v1_max]
    # ------------------------------------------------------------------
    max_val1 = -np.inf
    for i in range(0, r11 + 1):
        k = r11 - i                      # number taken from the top
        top = Y_candidate[np_ - k:] if k > 0 else Y_candidate[:0]
        Y = np.concatenate((Y_candidate[:i], top, yc_treated))
        if Y.size == 0:
            continue
        v1 = np.var(Y)
        if v1 > max_val1:
            max_val1 = v1

    # [paper: C_v0_max]
    max_val0 = -np.inf
    for i in range(0, r10 + 1):
        k = r10 - i
        top = Y_candidate[np_ - k:] if k > 0 else Y_candidate[:0]
        Y = np.concatenate((Y_candidate[:i], top, yc_control))
        if Y.size == 0:
            continue
        v0 = np.var(Y)
        if v0 > max_val0:
            max_val0 = v0

    if max_val1 == -np.inf:              # loop never ran (r11 < 0)
        max_val1 = 0.0

    # ------------------------------------------------------------------
    # Combine the two groups.
    # ------------------------------------------------------------------
    if nA1 != 0 and nA0 != 0:
        L = min_val1 / nA1 + min_val0 / nA0
        U = max_val1 / nA1 + max_val0 / nA0
    elif nA1 != 0:                       # omit the empty control component
        L = min_val1 / nA1
        U = max_val1 / nA1
    else:                                # omit the empty treated component
        L = min_val0 / nA0
        U = max_val0 / nA0

    return L, U


# Backwards-compatible alias for the pre-rename call sites.
create_LU_d = C_var_bounds
