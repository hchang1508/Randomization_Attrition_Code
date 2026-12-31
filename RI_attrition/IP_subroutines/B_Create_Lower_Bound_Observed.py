"""Selection-based convex lower bound (no assignment matrix).

The statistic is symmetric in the selected treated outcomes, so a single
selection vector suffices:

    s_i in {0,1} = 1 iff candidate i is a treated always-reporter,   sum_i s_i = na1
    S1t = sum_i s_i Y_i        (treated AR sum)
    S2t = sum_i s_i Y_i^2      (treated AR sum of squares)

Control always-reporters are known (= Y_control), so their sums are constants,
and the convex quadratic constraint is in the two scalars (S1t, S2t):

    (S1t/na1 - ybar0)^2 + (M-Vs)(S1t^2/na1^3) <= (M-Vs)(S2t/na1^2 + S2c/na0^2 - S1c^2/na0^3)

na_c selection binaries replace the na1*(na_c-na1+1) banded ones.
"""

import numpy as np
from numba import njit

from ..bounds.V import V
from ..bounds.V import critical_value
from ..bounds.C_dim2_bounds import C_dim2_bounds
from ..bounds.C_var_bounds import C_var_bounds

def B_Create_Lower_Bound_Observed(Y_AR_candidate, Y_control, na1,na0, na_c,
                                       n1, n0, vtype, alpha=0.05, tol=1e-4, output_flag=0,
                                       seed=None, w=1.0):

    ## First create loose lower and upper bounds

    Dtemp=np.concatenate((np.zeros(na0), np.ones(na1))) #candidate D: na1 treated ARs, na0 control ARs
    L_n, U_n = C_dim2_bounds(Dtemp,  Y_control, Y_AR_candidate, r0=na0) #numerator bounds
    L_d, U_d = C_var_bounds(Dtemp, Y_control, Y_AR_candidate, r0=na0) #denominator bounds
    Vs=V(Dtemp,n1,n0, vtype) #AR count imbalance
    L = L_n / U_d + w*Vs #statistic = outcome + w*V
    U = U_n / L_d + w*Vs

    L, U, p_value_heuristic, asymptotic_based_test,output_Y, ind, optimizer=B_Create_Lower_Bound_Observed_inner(Dtemp, Y_AR_candidate, Y_control, na0, na_c,
                                       n1, n0, L, U, vtype, alpha=alpha, tol=tol, output_flag=output_flag, seed=seed, w=w)

    return L, U, p_value_heuristic, asymptotic_based_test,output_Y, ind, optimizer


def B_Create_Lower_Bound_Observed_inner(D, Y_AR_candidate, Y_control, na0, na_c,
                                       n1, n0, L, U, vtype, alpha=0.05, tol=1e-2, output_flag=0,
                                       seed=None, w=1.0):
    """Selection-based convex solver. Assumes D = [0]*na0 ++ [1]*na1: control ARs
    all known, treated ARs chosen from the na_c candidates.

    If no M is ever feasible, falls back to a random selection with
    ``sum_i s_i = na1`` and sets ``ind = 0``; ``seed`` makes that draw
    reproducible."""
    import gurobipy as gp          # lazy
    from gurobipy import GRB

    D = np.asarray(D, dtype=float)
    na = len(D)
    na1 = na - na0
    Vs = V(D, n1, n0, vtype)
    Ycand = np.asarray(Y_AR_candidate, dtype=float)     # candidate treated outcomes
    Yc = np.asarray(Y_control, dtype=float)

    na1s = float(na1)                                   # = sum(D)
    na0s = float(na0)                                   # = sum(1-D); control all known
    S1c = float(Yc.sum())                               # control AR sum (constant)
    S2c = float((Yc ** 2).sum())                        # control AR sum of squares (const)
    ybar0 = S1c / na0s                                  # control AR mean (constant)

    output_Y = None
    optimizer = None

    # Private Gurobi env per call: the default env is not thread-safe.
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", output_flag)
    env.start()
    model = gp.Model("B_Create_Lower_Bound_Convex_Select", env=env)

    # selection variables and the two treated sums
    s = model.addMVar(na_c, vtype=GRB.BINARY, name="s")
    s1t = model.addVar(lb=-GRB.INFINITY, name="s1t")    # treated AR sum
    s2t = model.addVar(lb=0.0, name="s2t")              # treated AR sum of squares
    model.addConstr(s.sum() == na1, name="card")        # exactly na1 selected
    model.addConstr(s1t == Ycand @ s, name="s1t_def")
    model.addConstr(s2t == (Ycand ** 2) @ s, name="s2t_def")
    model.setObjective(0.0, GRB.MAXIMIZE)

    # constants in the quadratic constraint
    rhs_const = S2c / na0s ** 2 - S1c ** 2 / na0s ** 3   # = e0 - d0

    # binary search over M with the convex quadratic constraint
    while (U - L) >= tol:
        M = (L + U) / 2.0
        a = M - w * Vs                                  # statistic bound: outcome <= M - w*V
        dimz = (1.0 / na1s) * s1t - ybar0               # ybar1 - ybar0
        qc = model.addConstr(
            dimz * dimz + a * (s1t * s1t / na1s ** 3)
            <= a * (s2t / na1s ** 2 + rhs_const),
            name="quad")
        model.optimize()

        if model.Status == GRB.INFEASIBLE:
            if output_flag:
                print("L,U: %.6f,%.6f -> %.6f,%.6f (infeasible)" % (L, U, M, U))
            L = M
        elif model.SolCount > 0:
            # tighten U with the actual statistic T(y) of the returned selection
            sx = np.asarray(s.X)
            S1 = float(Ycand @ sx)
            S2 = float((Ycand ** 2) @ sx)
            ybar1 = S1 / na1s
            var1 = S2 / na1s - ybar1 ** 2
            var0 = S2c / na0s - ybar0 ** 2
            denom = var1 / na1s + var0 / na0s
            Ty = ((ybar1 - ybar0) ** 2 / denom + w * Vs) if denom > 0 else M
            U_new = min(M, Ty)
            if output_flag:
                print("L,U: %.6f,%.6f -> %.6f,%.6f (feasible, T(y)=%.6f)"
                      % (L, U, L, U_new, Ty))
            U = U_new
            # imputed outcomes y in input form: control outcomes ++ selected treated
            output_Y = np.concatenate((Yc, Ycand[sx > 0.5]))
            optimizer = None
            ind = 1
        else:
            st = model.Status
            model.dispose(); env.dispose()      # free the private env before bailing
            raise RuntimeError(
                "Gurobi returned status %d with no solution at M=%g" % (st, M))

        model.remove(qc)                        # rebuilt next iteration with the new M

    model.dispose()                             # free the license seat before the numba RI run
    env.dispose()
    feasible_found = output_Y is not None

    ######### Fallback: no M was feasible, so pick na1 candidates at random ################
    if not feasible_found:
        if seed is not None:
            np.random.seed(seed)
        pick = np.random.choice(na_c, size=na1, replace=False)
        output_Y = np.concatenate((Yc, Ycand[pick]))

    ind = 1 if feasible_found else 0   # 1 only for a verified-feasible selection

    ######### heuristic RI p-value and asymptotic test #####################################
    p_value_heuristic = ri_lower_bound(output_Y, na0, na1, n1+n0, n1, vtype, nsim=20000, w=w)
    asymptotic_based_test = L > critical_value(vtype, n1+n0, n1, np.array([na1]), na0, alpha=alpha,nsim=20000, w=w)[0]

    print('Heuristic p-value: %.6f' % p_value_heuristic)
    print('Asymptotic-based test rejects at level %.4f: %s'
          % (alpha, 'Yes' if asymptotic_based_test else 'No'))
    
    return L, U, p_value_heuristic, asymptotic_based_test,output_Y, ind, optimizer


@njit(cache=True)
def ri_lower_bound(output_Y, na0, na1, n, n1, type, nsim=20000, w=1.0):

    na = na0 + na1                  # total always-reporters (fixed across draws)
    n0 = n - n1

    # ---- V's variance term vA, inlined (numba can't call the plain-Python V) ----
    # na is fixed across draws, so vA and the degeneracy flag are computed once.
    p = na / n
    vA_temp = p - p * p
    degenerate = vA_temp <= 1e-8    # na ~ 0 or ~ n: V carries no information
    vA = n * n / (n - 1) / (n1 * n0) * vA_temp
    if vA < 1e-8:
        vA = 1e-8

    # ---- observed statistic: treated = output_Y[na0:], control = output_Y[:na0] -
    y_control = output_Y[:na0]
    y_treat = output_Y[na0:]
    dimA = na1 / n1 - na0 / n0
    if degenerate or type == 0:
        Vobs = 0.0
    elif type == 1:
        Vobs = dimA * dimA / vA                       # two-sided
    else:                                             # type == 2: negative imbalance
        m = dimA if dimA < 0.0 else 0.0
        Vobs = m * m / vA
    t_obs = (np.mean(y_treat) - np.mean(y_control)) ** 2 \
        / (np.var(y_treat) / na1 + np.var(y_control) / na0) + w * Vobs

    # ---- pad AR outcomes to length n; non-AR units contribute 0 to every sum ----
    output_y_full = np.concatenate((output_Y, np.zeros(n - na)))
    sq_full = output_y_full * output_y_full           # squares, for the variance
    A = np.concatenate((np.ones(na), np.zeros(n - na)))   # 1 = always-reporter

    assignment = np.zeros(n)
    assignment[:n1] = 1
    tsim = np.zeros(nsim)
    for it in range(nsim):
        assignment = np.random.permutation(assignment)    # one randomization draw
        treat = assignment == 1
        ctrl = assignment == 0
        k = np.sum(A[treat])                               # treated AR count
        kc = np.sum(A[ctrl])                               # control AR count
        if k == 0.0 or kc == 0.0:                          # all ARs in one arm: skip
            tsim[it] = 0.0                                 # (degenerate, no signal)
            continue

        # group means / variances from the padded sums (zeros from non-AR cancel):
        #   mean = sum(y)/k,   var = sum(y^2)/k - mean^2   (population, ddof=0)
        s1 = np.sum(output_y_full[treat]); s2 = np.sum(sq_full[treat])
        c1 = np.sum(output_y_full[ctrl]); c2 = np.sum(sq_full[ctrl])
        mean_t = s1 / k; mean_c = c1 / kc
        var_t = s2 / k - mean_t * mean_t
        var_c = c2 / kc - mean_c * mean_c
        denom = var_t / k + var_c / kc

        dimA = k / n1 - kc / n0
        if degenerate or type == 0:
            Vs = 0.0
        elif type == 1:
            Vs = dimA * dimA / vA
        else:
            m = dimA if dimA < 0.0 else 0.0
            Vs = m * m / vA

        if denom <= 0.0:                                   # zero within-group spread
            tsim[it] = w * Vs
        else:
            tsim[it] = (mean_t - mean_c) ** 2 / denom + w * Vs

    p_value = np.sum(tsim >= t_obs) / nsim

    return p_value