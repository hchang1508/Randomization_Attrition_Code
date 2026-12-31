"""The PSD variance matrix ``S`` and its square-root factor.

Extracted from the old ``Step3_helper.py``. Two functions:

    _dims_and_S(D)     -> (dims, S)   the weight vector and PSD matrix for which,
                                      at outcome vector ``z``, the statistic's
                                      numerator is ``(dims' z)^2`` and its variance
                                      term is ``z' S z``
    _psd_sqrt_factor(S) -> L          with ``L L' = S`` (Cholesky, eig fallback)

The factor is what lets the ``B_*`` builders next door write the variance as a
second-order cone ``r >= ||L' z||`` instead of a quadratic form. Only those
builders consume either function; the assignment side of the same models lives in
``C_matching_variable_formulation.py``.
"""

import numpy as np


def _dims_and_S(Dcol):
    """Balance-vector ``dims`` and PSD matrix ``S`` (= ``ds`` in the MATLAB).

    For an AR assignment column ``D`` with ``na1s = sum(D)`` treated and
    ``na0s = sum(1-D)`` control always-reporters,

        dims = D/na1s - (1-D)/na0s
        S    = diag(D/na1s^2) + diag((1-D)/na0s^2)
               - (D D')/na1s^3 - ((1-D)(1-D)')/na0s^3

    so that the standardized statistic's numerator is ``(dims' z)^2`` and its
    denominator (the pooled variance term) is ``z' S z``.
    """
    Dcol = np.asarray(Dcol, dtype=float)
    na1s = Dcol.sum()
    na0s = (1.0 - Dcol).sum()
    dims = Dcol / na1s - (1.0 - Dcol) / na0s
    ybar1 = np.outer(Dcol, Dcol) / na1s ** 3
    ybar0 = np.outer(1.0 - Dcol, 1.0 - Dcol) / na0s ** 3
    S = np.diag(Dcol / na1s ** 2) + np.diag((1.0 - Dcol) / na0s ** 2) - ybar1 - ybar0
    S = 0.5 * (S + S.T)
    return dims, S


def _psd_sqrt_factor(S):
    """Return ``L`` with ``L L' = S`` for PSD ``S`` (Cholesky, eig fallback).

    ``L`` is ``na x r`` where ``r`` is the numerical rank; negative eigenvalues
    within tolerance are clipped to 0 (mirrors the MATLAB chol/eig fallback).
    """
    S = 0.5 * (S + S.T)
    tol = 1e-10 * max(1.0, np.linalg.norm(S))
    try:
        return np.linalg.cholesky(S)                 # lower-triangular, S = L L'
    except np.linalg.LinAlgError:
        evals, U = np.linalg.eigh(S)
        evals = np.where((evals < 0) & (evals > -tol), 0.0, evals)
        evals = np.maximum(evals, 0.0)
        pos = evals > tol
        if np.any(pos):
            return U[:, pos] * np.sqrt(evals[pos])   # na x r, (L L') = S
        return np.zeros((S.shape[0], 0))
