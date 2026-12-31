"""``B_Create_Upper_Bound``: SOCP-banding bisection for the max-statistic upper bound.

The two shared model-construction layers it builds on are its neighbours here:
``C_psd_variance_matrix`` (the ``dims`` / ``S = L L'`` cone data) and
``C_matching_variable_formulation`` (the banded assignment description).
"""

import numpy as np

from ..bounds.V import V
from .C_psd_variance_matrix import _dims_and_S, _psd_sqrt_factor
from .C_matching_variable_formulation import _add_assignment_block_banded_prefix


def B_Create_Upper_Bound(D, dataset, U, obs_L, balance_type, output_flag=0, tol=1e-2,
                         time_limit=None, total_time_limit=None, threads=None, L0=None):
    """Tighten the upper bound on the max statistic by SOCP bisection.

    Implements ``Create_Upper_Bound_SOCP``: bisect ``[L, U]`` with ``L`` starting at
    ``V_s`` (a valid lower bound on ``T = DIM^2/VAR + V_s``). At each midpoint ``M``,
    ``T >= M`` is the union of two second-order cones
    ``s*DIM >= sqrt(M - V_s)*sqrt(VAR)``, ``s in {+1,-1}``, tested one sign at a time.
    Feasible for either -> ``L = max(M, T(z*))`` (jump to the realized statistic of
    the returned imputation); infeasible for both -> ``U = M``. Returns ``U`` once
    ``U - L <= tol`` or ``U`` drops to ``obs_L``.

    Each test is MAX-MARGIN rather than zero-objective feasibility: the base model
    (PSD factor, assignment, cone ``r >= sqrt(VAR)``) is built ONCE and each step only
    resets the concave objective ``sign*DIM - sqrt(M-V_s)*r``.

    ``time_limit`` caps one solve; ``total_time_limit`` caps the whole call, with each
    solve additionally capped at the remaining budget. ``U`` is valid at every
    iteration, so stopping early only loosens it.
    """
    import gurobipy as gp
    from gurobipy import GRB
    import time
    import os
    # Opt-in per-step trace (step, L, U, gap, M, feas, secs). DEFAULT OFF.
    _B2_DEBUG = os.environ.get('RI_B2_DEBUG', '0').strip().lower() in ('1', 'true', 'yes', 'on')

    D = np.asarray(D, dtype=float)
    na = len(D)
    na0 = dataset['na0']
    na1 = na - na0
    na_c = dataset['na_c']
    n1 = dataset['n1']
    n0 = dataset['n0']
    Vs = V(D, n1, n0, balance_type)
    Y_AR_desc = np.sort(np.asarray(dataset['Y_AR_candidate'], dtype=float))[::-1]
    Y_control = np.asarray(dataset['Y_control'], dtype=float)

    # na1 == 0: nothing to impute (outcomes fully known). Caller guards this.
    if na1 == 0:
        return U

    t_start = time.perf_counter()   # whole-call budget clock (covers build + bisection)

    # ----- one-time geometry (PSD factorization done ONCE) ------------------
    dims, S = _dims_and_S(D)
    Lfac = _psd_sqrt_factor(S)                 # na x ny, S = Lfac Lfac'  (ONCE)
    ny = Lfac.shape[1]

    # ----- one base model: assignment + cone (both M-independent, built ONCE) --
    # Private Gurobi env per call: Block 2 runs these concurrently on a thread pool
    # and the default env is not thread-safe (sharing it segfaults).
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", output_flag)
    env.start()
    model = gp.Model("B_Create_Upper_Bound_SOCP", env=env)
    if threads is not None:                     # cap intra-solve threads when run in a pool
        model.Params.Threads = threads
    model.Params.BestObjStop = 0.0             # incumbent margin >= 0 -> feasible
    model.Params.BestBdStop = 0.0              # bound proves margin < 0 -> infeasible

    # Prefix/CDF assignment formulation: a totally-unimodular, integral-hull
    # description of the banded monotone selection. The binary prefix variables
    # preserve the exact integer formulation while providing a tighter relaxation.
    z, _y, _band = _add_assignment_block_banded_prefix(
        model, na, na0, na1, na_c, Y_control, Y_AR_desc
    )

    r = model.addMVar(1, lb=0.0, name="r")     # r >= sqrt(VAR); lb=0 is what makes it a cone

    # Both branches below impose the SAME constraint, r >= sqrt(VAR) with VAR = z'Sz.
    # They differ only in how ||.||^2 is written -- same feasible region, different
    # sparsity and solve cost:
    #   'centered' (DEFAULT): VAR written around the group means,
    #       VAR = (1/na1s^2) sum_treated (z_k - zbar1)^2
    #           + (1/na0s^2) sum_control (z_k - zbar0)^2,
    #     with zbar1/zbar0 auxiliary variables pinned by equality constraints (so the
    #     rewrite is exact, not a relaxation). ~2*na quadratic nonzeros; measured
    #     8-12x faster per solve than 'dense' on an exclusive node, identical bounds.
    #   'dense': the whitened w = Lfac'z with ||w||^2 <= r^2. ~na^2 nonzeros. Kept only
    #     to reproduce pre-2026-07 runs.
    # Why both are convex: every term is the SQUARE OF AN AFFINE expression, so the sum
    # is convex, and "<= r^2" with r >= 0 is exactly the second-order cone ||.|| <= r.
    # Do NOT expand the binomial: (z_k - zbar)^2 becomes a bilinear zbar*sum(z), which is
    # indefinite and would force NonConvex=2 for the very same feasible set.
    cone_mode = os.environ.get('RI_B2_CONE', 'centered').strip().lower()
    if ny > 0:
        if cone_mode == 'centered':
            z_list = z.tolist()
            na1s = float(D.sum())
            na0s = float((1.0 - D).sum())

            zbar1 = model.addVar(lb=-GRB.INFINITY, name="zbar1")   # mean of z over treated
            zbar0 = model.addVar(lb=-GRB.INFINITY, name="zbar0")   # mean of z over control
            model.addConstr(na1s * zbar1 == gp.quicksum(z_list[k] for k in range(na)
                                                        if D[k] == 1.0), name="zbar1_def")
            model.addConstr(na0s * zbar0 == gp.quicksum(z_list[k] for k in range(na)
                                                        if D[k] == 0.0), name="zbar0_def")

            inv1 = 1.0 / na1s ** 2
            inv0 = 1.0 / na0s ** 2
            zsz = gp.quicksum((inv1 if D[k] == 1.0 else inv0)
                              * (z_list[k] - (zbar1 if D[k] == 1.0 else zbar0))
                              * (z_list[k] - (zbar1 if D[k] == 1.0 else zbar0))
                              for k in range(na))
            model.addConstr(zsz <= r[0] * r[0], name="cone")       # second-order cone
        else:                                                      # dense (original)
            w = model.addMVar(ny, lb=-GRB.INFINITY, name="w")      # w = Lfac' z (whitened z)
            model.addConstr(w == Lfac.T @ z, name="w_def")
            model.addConstr(w @ w <= r @ r, name="cone")

    dimz = dims @ z                            # DIM (difference in means); numerator is DIM^2

    def socp_feasible(sign, M):
        """SOCP-Feasible(sign, M) via MAX-MARGIN.

        Maximizes ``g = sign*DIM - sqrt(M-V_s)*r`` with ``r >= sqrt(VAR)``;
        ``max g >= 0`` iff ``T >= M`` is attainable on this cone. Returns a state
        in ``{'feasible', 'infeasible', 'unresolved'}`` and the realized statistic
        when a feasible imputation is found. A limit without either a nonnegative
        incumbent or a negative certified upper bound is unresolved.
        """
        k = M - Vs
        if k <= 1e-12 * max(1.0, abs(Vs)):
            return 'feasible', M              # DIM^2 >= k*VAR automatic for k <= 0

        # per-solve cap = min(per-solve limit, time remaining in the whole-loop budget)
        cap = time_limit
        if total_time_limit is not None:
            rem = total_time_limit - (time.perf_counter() - t_start)
            cap = rem if cap is None else min(cap, rem)
        if cap is not None:
            model.Params.TimeLimit = max(cap, 1e-3)

        model.setObjective(sign * dimz - np.sqrt(k) * r[0], GRB.MAXIMIZE)
        _t_solve = time.perf_counter()
        model.optimize()
        socp_feasible.last_secs = time.perf_counter() - _t_solve
        socp_feasible.last_status = model.Status

        # A nonnegative incumbent certifies feasibility. A negative optimal value,
        # or a negative global upper bound, certifies infeasibility. Any other
        # termination (in particular TIME_LIMIT with a nonnegative remaining bound)
        # is unresolved and must not be used to lower the safe upper endpoint U.
        if model.SolCount > 0 and model.ObjVal >= -1e-7:
            zx = np.asarray(z.X)
            dim = float(dims @ zx)
            var = float(zx @ S @ zx)
            T_ach = max(M, (dim * dim / var + Vs) if var > 1e-12 else M)
            return 'feasible', T_ach

        if model.Status == GRB.INFEASIBLE:
            return 'infeasible', -np.inf

        if model.Status == GRB.OPTIMAL and model.ObjVal < -1e-7:
            return 'infeasible', -np.inf

        if np.isfinite(model.ObjBound) and model.ObjBound < -1e-7:
            return 'infeasible', -np.inf

        return 'unresolved', -np.inf

    # ----- bisection on [V_s, U]; stop early once U falls to obs_L or the
    #       total_time_limit budget is spent (U is valid throughout) -----------
    # L0, when given, warm-starts L: a realized statistic <= true max <= U, so it
    # only shrinks the interval.
    socp_feasible.last_secs = 0.0             # default (k<=0 path skips the solve)
    socp_feasible.last_status = None
    L = Vs if L0 is None else min(max(Vs, L0), U)

    if _B2_DEBUG:
        print('    [b2dbg] start na1=%d  L0=%.6f Vs=%.6f  L=%.6f U=%.6f gap=%.6f '
              'tol=%.0e obs_L=%.6f' % (na1, (L0 if L0 is not None else float("nan")),
              Vs, L, U, U - L, tol, obs_L), flush=True)
    _step = 0
    while (U - L) > tol and U > obs_L:
        if total_time_limit is not None and (time.perf_counter() - t_start) >= total_time_limit:
            if _B2_DEBUG:
                print('    [b2dbg] STOP (budget) after %d steps: gap=%.6f (tol=%.0e) '
                      'still %.1fx tol away' % (_step, U - L, tol, (U - L) / tol), flush=True)
            break
        _step += 1
        M = 0.5 * (L + U)
        state, T_ach = socp_feasible(+1.0, M)
        _s1 = socp_feasible.last_secs
        _s2 = 0.0
        if state == 'infeasible':
            state, T_ach = socp_feasible(-1.0, M)
            _s2 = socp_feasible.last_secs
        if state == 'feasible':
            L = min(max(M, T_ach), U)         # jump L to the realized statistic
        elif state == 'infeasible':
            U = M                             # infeasible -> true max < M -> tighten U
        else:
            # The solve hit a limit without resolving feasibility. Keep the current
            # U unchanged: it remains a valid upper bound, whereas U = M would not.
            if _B2_DEBUG:
                print('    [b2dbg] STOP (unresolved solve) at step %d: keeping safe U=%.6f'
                      % (_step, U), flush=True)
            break
        
        if _B2_DEBUG:
            print('    [b2dbg] step %3d  M=%.6f state=%s  L=%.6f U=%.6f  gap=%.6f '
                  '(=%.1fx tol)  solve=%.1fs(+%.1fs)' % (_step, M, state, L, U,
                  U - L, (U - L) / tol, _s1, _s2), flush=True)

    model.dispose()                           # free the private env (and its license seat)
    env.dispose()
    return U
