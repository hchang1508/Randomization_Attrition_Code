"""CONVEX (SOCP) bisection upper bound for the OBSERVED-assignment max statistic,
using the ``z`` (outcome) variables.

Same problem, interface and return value as
``B_Create_Upper_Bound_Observed_Nonconvex``, so the two are interchangeable at the
Block-2 observed-draw refinement and can be cross-checked against each other.

WHY THIS ONE IS CONVEX
----------------------
The selection formulation writes ``VAR`` in the scalars ``S1t``, ``S2t``, where it
is CONCAVE in the selection, so ``T >= M`` becomes ``convex >= 0`` -- reverse-convex,
and no sign branch repairs it (see the sibling module's header). In the outcome
variables ``z`` the same variance is a PSD quadratic form,

    DIM = dims' z,      VAR = z'Sz,      S = L L'  (``C_psd_variance_matrix``)

so ``sqrt(VAR) = ||L' z||`` is a NORM. Taking the square root of

    T >= M   <=>   DIM^2 >= a*VAR        (a = M - V_s > 0)

then turns the reverse-convex quadratic into ``|DIM| >= sqrt(a)*||L'z||`` -- a union
of TWO second-order cones, one per sign of ``DIM``, each convex. That union is the
only combinatorial residue: each is tested by its own solve, and ``T >= M`` holds
iff either succeeds. No ``NonConvex = 2``, no spatial branch-and-bound.

Each cone is tested in MAX-MARGIN form rather than as a feasibility problem:
maximize the concave margin ``g = sign*DIM - sqrt(a)*r`` subject to ``r >= sqrt(VAR)``;
``max g >= 0`` iff that cone is attainable. ``BestObjStop`` / ``BestBdStop`` let
Gurobi stop as soon as the SIGN of ``max g`` is decided.

COST OF THE TRADE
-----------------
``z`` must be tied to the candidate outcomes by a matching (``na1 * na_c`` binaries
via ``C_matching_variable_formulation``), where the selection formulation needed only
``na_c``. And each bisection step may cost two solves (one per sign) instead of one.
In exchange every solve is convex, which is what makes the runtime predictable --
the non-convex sibling has no time limit and a single infeasibility proof can run
for hours.

Intended ONLY for the observed assignment (``D = [0]*na0 ++ [1]*na1``): ``z[:na0]``
are pinned to the known control outcomes and the remaining slots are filled from the
candidates. ``B_Create_Upper_Bound`` is the general-``D`` version of this same
formulation, with the banded/prefix assignment description and a wall-clock budget.
"""

import numpy as np

from ..bounds.V import V
from .C_psd_variance_matrix import _dims_and_S
from .C_matching_variable_formulation import _add_assignment_block_banded_prefix


def B_Create_Upper_Bound_Observed_Convex(D, dataset, U, obs_L, balance_type,
                                output_flag=0, tol=1e-2, time_limit=None):
    """SOCP analogue of ``B_Create_Upper_Bound_Observed_Nonconvex``.

    Returns the tightened upper bound ``U`` on the maximum statistic over
    imputations of the ``na1`` treated always-reporter slots.
    """
    import gurobipy as gp
    from gurobipy import GRB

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

    dims, S = _dims_and_S(D)                     # DIM = dims'z, VAR = z'Sz (S PSD)
    na1s = float(D.sum())
    na0s = float((1.0 - D).sum())

    # ---- base model built ONCE: assignment + the M-independent cone --------
    # Private Gurobi env per call: the default env is not thread-safe.
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", output_flag)
    env.start()
    model = gp.Model("B_Create_Upper_Bound_Observed_Convex", env=env)
    model.Params.BestObjStop = 0.0               # incumbent margin >= 0 -> feasible
    model.Params.BestBdStop = 0.0                # bound proves margin < 0 -> infeasible
    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    z, _y, _band = _add_assignment_block_banded_prefix(model, na, na0, na1, na_c,
                                                       Y_control, Y_AR_desc)
    r = model.addMVar(1, lb=0.0, name="r")       # r >= sqrt(VAR)

    # Cone in CENTERED form: VAR = sum_treated (z-zbar1)^2/na1s^2
    #                            + sum_control (z-zbar0)^2/na0s^2, identical to z'Sz
    # but ~2*na quadratic nonzeros instead of the dense factor's ~na^2. The mean must
    # stay INSIDE the square -- expanding to -zbar^2 lifts it to a nonconvex bilinear.
    z_list = z.tolist()
    zbar1 = model.addVar(lb=-GRB.INFINITY, name="zbar1")
    zbar0 = model.addVar(lb=-GRB.INFINITY, name="zbar0")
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
    model.addConstr(zsz <= r[0] * r[0], name="cone")   # convex second-order cone
    dimz = dims @ z                              # DIM = dims'z (reused expression)

    def cone_feasible(sign, M):
        """Is the ``sign`` cone attainable, i.e. some z with ``sign*DIM >= sqrt(a)*sqrt(VAR)``?

        Returns ``(feasible, T_achieved)`` with ``T_achieved`` the realized statistic
        of the returned imputation (``>= M``), or ``-inf`` if not.
        """
        a = M - Vs
        if a <= 1e-12 * max(1.0, abs(Vs)):
            return True, M                       # DIM^2 >= a*VAR automatic for a <= 0
        model.setObjective(sign * dimz - np.sqrt(a) * r[0], GRB.MAXIMIZE)
        model.optimize()
        feas = model.SolCount > 0 and model.ObjVal >= -1e-7
        T_ach = -np.inf
        if feas:                                 # realized statistic of the returned z*
            zx = np.asarray(z.X)
            dim = float(dims @ zx)
            var = float(zx @ S @ zx)
            T_ach = max(M, (dim * dim / var + Vs) if var > 1e-12 else M)
        return feas, T_ach

    # ---- bisection on [V_s, U]; stop early once U falls to obs_L -----------
    L = Vs
    while (U - L) > tol and U > obs_L:
        M = 0.5 * (L + U)
        feas, T_ach = cone_feasible(+1.0, M)
        if not feas:                             # the other half of the |DIM| disjunction
            feas, T_ach = cone_feasible(-1.0, M)
        if feas:
            L = min(max(M, T_ach), U)            # jump L to the realized statistic
        else:
            U = M                                # infeasible -> true max < M
    model.dispose()                              # free the private env (license seat)
    env.dispose()
    return U
