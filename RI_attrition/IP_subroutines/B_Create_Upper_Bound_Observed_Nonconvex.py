"""NON-CONVEX bisection upper bound for the OBSERVED-assignment max statistic,
selection formulation (no na1 x na_c assignment matrix).

For ``D = [0]*na0 ++ [1]*na1`` every control always-reporter is known
(``= Y_control``) and every treated one is a candidate. The statistic is
symmetric in the selected treated outcomes -- it depends on them only through
their sum ``S1t`` and sum of squares ``S2t`` -- so the banded matching of
``B_Create_Upper_Bound`` collapses to a selection vector ``s in {0,1}^na_c``
with ``sum_i s_i = na1``: ``na_c`` binaries instead of ``na1 * na_c``.

Bisection: ``L`` starts at ``V_s`` (a valid lower bound on ``T = DIM^2/VAR +
V_s``); at each midpoint ``M`` test whether some selection attains ``T >= M``.
Feasible -> ``L = max(M, T(s*))`` (jump to the realized statistic); infeasible
-> ``U = M``. Return ``U`` once ``U - L <= tol`` or ``U`` drops to ``obs_L``.

WHY THIS IS NON-CONVEX
----------------------
Write ``a = M - V_s``, positive at every ``M`` the bisection visits (``L`` starts
at ``V_s``). Both bound directions share ONE expression,

    LHS(s) = DIM^2 + a*S1t^2/na1^3 - a*(S2t/na1^2 + var_0/na0),

and it is CONVEX in ``s``: ``VAR`` is concave in ``s`` (the linear ``S2t`` minus
the square of the linear ``S1t``), and multiplying a concave function by
``-a <= 0`` makes it convex. ``B_Create_Lower_Bound_Observed`` asks ``LHS <= 0``
-- a sublevel set of a convex function, hence convex. This routine asks
``T >= M``, i.e. ``LHS >= 0`` -- the SUPERLEVEL set, the complement of a convex
set. That is reverse-convex, so it needs ``NonConvex = 2`` and spatial
branch-and-bound. The sign of ``a`` is NOT what differs between the two; the
direction of the inequality is.

Branching on the sign of ``DIM`` does not rescue it. ``|DIM| >= sqrt(a*VAR)`` is
a second-order cone only when ``sqrt(VAR)`` is a norm, and in the SELECTION
variables ``VAR`` is concave, not a PSD quadratic form -- so ``r >= sqrt(VAR)``
is itself reverse-convex. The convex route needs the ``z`` (outcome) variables,
where ``VAR = z'Sz`` with ``S`` PSD: see ``B_Create_Upper_Bound_Observed_Convex``. The
trade is exactly the one the selection reduction bought -- ``na_c`` binaries and
a non-convex solve here, ``na1 * na_c`` matching binaries and an SOCP there.

Intended ONLY for the observed assignment (column 0 of ``Dmc``); a re-randomized
``D`` would put known controls in the treated arm and candidates in the control
arm, which the selection reduction does not model.
"""

import numpy as np

from ..bounds.V import V


def B_Create_Upper_Bound_Observed_Nonconvex(D, dataset, U, obs_L, balance_type,
                                            output_flag=0, tol=1e-2, time_limit=None):
    """Selection-formulation analogue of ``B_Create_Upper_Bound`` for the observed
    assignment. Same call signature, so it is a drop-in at the Block-2 observed-draw
    refinement. Returns the tightened upper bound ``U``.
    """
    import gurobipy as gp
    from gurobipy import GRB

    D = np.asarray(D, dtype=float)
    na0 = dataset['na0']
    na_c = dataset['na_c']
    n1 = dataset['n1']
    n0 = dataset['n0']
    Ycand = np.asarray(dataset['Y_AR_candidate'], dtype=float)   # order irrelevant
    Yc = np.asarray(dataset['Y_control'], dtype=float)

    na1 = int(round(float(D.sum())))            # observed: treated AR count
    Vs = V(D, n1, n0, balance_type)

    # na1 == 0: nothing to select (outcomes fully known). Caller guards this.
    if na1 == 0:
        return U

    na1s = float(na1)
    na0s = float(na0)
    S1c = float(Yc.sum())                        # control AR sum (constant)
    S2c = float((Yc ** 2).sum())                 # control AR sum of squares (const)
    ybar0 = S1c / na0s                           # control AR mean (constant)
    var_control = S2c / na0s - ybar0 ** 2        # control AR variance (constant)
    rhs_const = S2c / na0s ** 2 - S1c ** 2 / na0s ** 3   # = var_control / na0

    # ---- base model built ONCE: selection vector + the two scalar sums -----
    # Private Gurobi env per call: the default env is not thread-safe.
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", output_flag)
    env.start()
    model = gp.Model("B_Create_Upper_Bound_Observed_Nonconvex", env=env)
    model.Params.NonConvex = 2                    # T >= M is non-convex in s
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    model.Params.MIPFocus = 1
    model.Params.SolutionLimit = 1
    # Threads / TimeLimit left at Gurobi defaults (all cores; solve to completion)

    s = model.addMVar(na_c, vtype=GRB.BINARY, name="s")
    s1t = model.addVar(lb=-GRB.INFINITY, name="s1t")     # treated AR sum
    s2t = model.addVar(lb=0.0, name="s2t")               # treated AR sum of squares
    model.addConstr(s.sum() == na1, name="card")         # exactly na1 selected
    model.addConstr(s1t == Ycand @ s, name="s1t_def")
    model.addConstr(s2t == (Ycand ** 2) @ s, name="s2t_def")
    model.setObjective(0.0, GRB.MAXIMIZE)

    def selection_feasible(M):
        """Is there a selection of na1 candidates whose statistic ``T >= M``?

        Returns ``(feasible, T_achieved)`` with ``T_achieved`` the realized
        statistic of the returned selection (``>= M``), or ``-inf`` if infeasible.
        """
        a = M - Vs
        if a <= 1e-12 * max(1.0, abs(Vs)):
            return True, M                       # DIM >= a*VAR automatic for a <= 0
        # T >= M  <=>  DIM^2 >= a*VAR, i.e. (non-convex):
        #   dimz^2 + a*S1t^2/na1^3 >= a*(S2t/na1^2 + var_control/na0),  dimz = S1t/na1 - ybar0.
        # The constraint is entered MULTIPLIED BY na1^2 (same feasible set):
        #   (S1t - na1*ybar0)^2 + a*S1t^2/na1 >= a*(S2t + na1^2*var_control/na0).
        # Unscaled, the quadratic coefficients are ~1/na1^2; once na1 >~ 1000 they fall
        # below Gurobi's PSDTol (1e-6), Gurobi "repairs" the constraint to convex by a
        # diagonal adjustment that erases the non-convex term, every midpoint then reads
        # infeasible, and U collapses below the true max (a false Block-3 early reject).
        dimz = s1t - na1s * ybar0                # = na1 * (ybar1 - ybar0)
        qc = model.addConstr(
            dimz * dimz + a * (s1t * s1t / na1s)
            >= a * (s2t + na1s ** 2 * rhs_const), name="quad")
        model.optimize()
        st = model.Status
        feas = st in (GRB.OPTIMAL, GRB.SUBOPTIMAL) or (
            st in (GRB.TIME_LIMIT, GRB.NODE_LIMIT, GRB.ITERATION_LIMIT,
                   GRB.SOLUTION_LIMIT, GRB.INTERRUPTED) and model.SolCount > 0)
        T_ach = -np.inf
        if feas and model.SolCount > 0:          # realized statistic of selection s*
            sx = np.asarray(s.X)
            sel = Ycand[sx > 0.5]
            ybar1 = float(sel.mean())
            var_t = float(sel.var())             # population variance of selected
            VAR = var_t / na1s + var_control / na0s
            T_ach = max(M, ((ybar1 - ybar0) ** 2 / VAR + Vs) if VAR > 1e-12 else M)
        model.remove(qc)                         # rebuilt next step with the new M
        return feas, T_ach

    # ---- bisection on [V_s, U]; stop early once U falls to obs_L -----------
    L = Vs
    while (U - L) > tol and U > obs_L:
        M = 0.5 * (L + U)
        feas, T_ach = selection_feasible(M)
        if feas:
            L = min(max(M, T_ach), U)            # jump L to the realized statistic
        else:
            U = M                                # infeasible -> true max < M
    model.dispose()                              # free the private env (and its license seat)
    env.dispose()
    return U
