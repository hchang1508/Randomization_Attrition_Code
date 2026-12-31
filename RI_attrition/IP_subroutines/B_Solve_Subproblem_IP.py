"""``B_Solve_Subproblem_IP_SOCP``: the Block-3 subproblem solver.

The two shared model-construction layers it builds on are its neighbours here:
``C_psd_variance_matrix`` (the ``dims`` / ``S = L L'`` cone data) and
``C_matching_variable_formulation`` (the assignment description).

This replaced a non-convex MIQCP formulation of the same subproblem (same valid
p-value upper bound, ``NonConvex=2`` + spatial branch-and-bound); that version was
removed in Aug 2026 and is recoverable from git history.
"""

import atexit
import os
import threading

import numpy as np

from .C_psd_variance_matrix import _dims_and_S, _psd_sqrt_factor
from .C_matching_variable_formulation import _add_assignment_block_banded_prefix


def _block3_assignment(model, na, na0, na1, na_c, Y_control, Y_AR_desc):
    """Build Block-3's assignment block and return ``(z, qsq_treat)``.

    The banded prefix/CDF selection (the only formulation used anywhere), plus the
    per-slot squared outcomes Block 3 needs on top of it: ``qsq_treat[a]`` is the
    linear expression for treated slot ``a``'s
    ``z^2 = Y[i_a]^2 = sum_k Y^2[k](y[a,k]-y[a,k-1])``. ``None`` when ``na1 == 0``.
    """
    from gurobipy import quicksum
    z, y, band = _add_assignment_block_banded_prefix(model, na, na0, na1, na_c,
                                                     Y_control, Y_AR_desc)
    Y_AR_sq = np.asarray(Y_AR_desc, dtype=float) ** 2
    qsq_treat = None
    if na1 > 0:
        qsq_treat = [quicksum(Y_AR_sq[k] * (y[(a, k)] - (y[(a, k - 1)] if (a, k - 1) in y else 0.0))
                              for k in band[a])
                     for a in range(na1)]
    return z, qsq_treat


# ---------------------------------------------------------------------------
# Thread-local Gurobi environments
# ---------------------------------------------------------------------------
# Block 3 runs many subproblems concurrently on a ThreadPoolExecutor against a
# floating *token* license (license.ycrc.yale.edu). Creating and disposing a
# fresh ``gp.Env`` per subproblem checks a token out/in for every solve --
# thousands of concurrent license round-trips per task, which thrashes the token
# server and segfaults (the recurring Block-3 "core dumped"). We instead keep one
# env PER WORKER THREAD, created lazily and reused for every subproblem that
# thread runs: each thread stays isolated (Gurobi's default env is not
# thread-safe), but the number of license checkouts drops from ~n_subproblems to
# ~n_jobs. Models are still created and disposed per solve; only the env persists.
_thread_local = threading.local()
_all_envs = []
_all_envs_lock = threading.Lock()


def _get_thread_env():
    """Return a Gurobi ``Env`` unique to the calling thread, created once and reused."""
    env = getattr(_thread_local, "env", None)
    if env is None:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        _thread_local.env = env
        with _all_envs_lock:
            _all_envs.append(env)
    return env


def dispose_thread_envs():
    """Dispose every thread-local Gurobi env created so far (releases token seats).

    Call after a Block-3 ThreadPoolExecutor is torn down -- the worker threads are
    gone but their envs (and license seats) linger until disposed. Safe to call
    repeatedly; also registered at interpreter exit as a backstop.
    """
    with _all_envs_lock:
        envs = list(_all_envs)
        _all_envs.clear()
    for env in envs:
        try:
            env.dispose()
        except Exception:
            pass
    # the current thread's reference is now stale -- clear it so a later solve
    # on this same thread lazily recreates a fresh env.
    if getattr(_thread_local, "env", None) is not None:
        _thread_local.env = None


atexit.register(dispose_thread_envs)


def B_Solve_Subproblem_IP_SOCP(na, t_lower, t_upper, dataset, mc_info, output_flag=0,
                               threads=None, time_limit=None, sub_idx=None, n_sub=None):
    """Algorithm ``B_Solve_Subproblem_IP_SOCP``: subproblem p-value via a mixed-integer SOCP.

    Maximize the number of simulated draws whose statistic can reach ``t_lower``
    under a single imputation ``z`` whose observed statistic is pinned
    ``<= t_upper``. Every simulated indicator is enforced through a CONVEX
    second-order cone with a big-M disjunction rather than a non-convex ``z'Sz``
    quadratic, giving a clean mixed-integer SOCP (no ``NonConvex=2``).

    With ``T = DIM^2/VAR + V`` (``V = N_A`` = balance penalty), ``T_s >= t_lower``
    is ``|DIM_s| >= gamma_s * sqrt(VAR_s)``, ``gamma_s = sqrt(t_lower - V_s)`` -- a
    union of two second-order cones. Per simulation ``s`` (mapping the algorithm's
    ``t_{k-1}=t_lower``, ``t_k=t_upper``, ``N_{A,s}=Vs[s]``, ``UB(s)=t_max_grid[s]``,
    ``DIM2_U(s)=nU[s]``, ``NUM_U(s)=dU[s]``):

      * ``UB(s) <= t_lower``  -> the draw can never reach the threshold: fix I_s=0.
      * ``V_s   >= t_lower``  -> the balance penalty alone clears it (DIM^2/VAR>=0
                                for any z): fix I_s=1.
      * otherwise (ambiguous) -> introduce binaries Z_s^+, Z_s^- with
        ``Z_s^+ + Z_s^- = I_s`` and impose, with ``r_s >= sqrt(VAR_s) = ||L_s' z||``
        (``S_s = L_s L_s'``) and big-M ``M_s = sqrt(DIM2_U_s) + gamma_s sqrt(NUM_U_s)``,

            gamma_s r_s <=  DIM_s + M_s (1 - Z_s^+),
            gamma_s r_s <= -DIM_s + M_s (1 - Z_s^-).

        ``Z_s^+ = 1`` activates the positive cone (``DIM_s >= gamma_s r_s``),
        ``Z_s^- = 1`` the negative one; M_s makes the inactive cone slack (it
        dominates ``gamma_s sqrt(VAR) - DIM`` since ``DIM2_U >= DIM^2`` and
        ``NUM_U >= VAR``). So ``I_s = 1`` iff some cone holds, i.e. ``T_s >= t_lower``.

    The observed pin ``T_obs <= t_upper`` is a non-convex region as a raw quadratic,
    so it is kept in the LINEARIZED-variance convex form: with the auxiliary
    ``qsq[i] = z_i^2`` (constant for controls, linear in the assignment for treated
    slots) and ``c0 = Vs0 - t_upper <= 0``,

        (dims0.z)^2 - (c0/na1s0^3)(D0.z)^2 - (c0/na0s0^3)((1-D0).z)^2
                    + c0 (qcoef0.qsq) <= 0,

    every squared term carrying a non-negative coefficient. ``p_val =
    ObjBound / (nsim)`` is the resulting p-value upper bound.
    """
    import gurobipy as gp
    from gurobipy import GRB

    #################################################################################
    ################Initialization###################################################
    #################################################################################
     
    Y_control = np.asarray(dataset['Y_control'], dtype=float)
    na0 = dataset['na0']
    na1 = na - na0
    na_c = dataset['na_c']
    alpha = dataset['alpha']
    Y_AR_desc = np.sort(np.asarray(dataset['Y_AR_candidate'], dtype=float))[::-1]

    Dmc = mc_info['Dmc']
    nU = mc_info['nU']                    # DIM2_U(s): numerator (DIM^2) upper bound
    dU = mc_info['dU']                    # NUM_U(s):  variance (denominator) upper bound
    Vs_grid = mc_info['Vs']               # N_{A,s}:   balance penalty per draw
    t_max_grid = mc_info['t_max_grid']    # UB(s):     tightened statistic upper bound
    ncols = Dmc.shape[1]                  # = nsim + 1 (col 0 observed)

    #################################################################################
    ################Preprocessing####################################################
    #################################################################################

    # per-column balance vector dims and variance weight qcoef (observed pin only):
    #   VAR(D) = qcoef . qsq - (D.z)^2/na1s^3 - ((1-D).z)^2/na0s^3
    def _dims_qcoef(Dcol):
        Dcol = np.asarray(Dcol, dtype=float)
        na1s = Dcol.sum(); na0s = (1.0 - Dcol).sum()
        dims = Dcol / na1s - (1.0 - Dcol) / na0s
        qcoef = Dcol / na1s ** 2 + (1.0 - Dcol) / na0s ** 2
        return dims, qcoef, na1s, na0s

    #################################################################################
    ################Core IP Step#####################################################
    #################################################################################

    env = _get_thread_env()                   # one env per worker thread; see above
    model = gp.Model("B_Solve_Subproblem_IP_SOCP", env=env)
    try:
        model.Params.OutputFlag = output_flag

        # RI_GUROBI_LOGFILE tees the solver log to a line-buffered file (Gurobi's
        # console log is block-buffered, so under sbatch it appears only at the end).
        # %na/%sub give each worker a distinct file. Opt-in; off in production.
        _logf = os.environ.get('RI_GUROBI_LOGFILE')
        if _logf:
            try:
                _logf = _logf.replace('%na', str(na)).replace('%sub', str(sub_idx))
            except Exception:
                pass
            model.Params.LogFile = _logf
        if threads is not None:             # cap intra-solve threads when run in a pool
            model.Params.Threads = threads
        if time_limit is not None:          # ObjBound stays a valid UB on timeout
            model.Params.TimeLimit = time_limit

    #################################################################################
    ################IP Solver Parameter##############################################
    #################################################################################
        # MIPFocus: 3 (bound focus) is the historical setting. With it, Gurobi 12.0.1 segfaults in
        # its Gomory-cut code on a few subproblems (deterministic; found in Numerical Evidence 1,
        # Dec 2026). RI_B3_MIPFOCUS=0 (balanced) avoids the crash; the p-value bound stays valid.
        model.Params.MIPFocus = int(os.environ.get('RI_B3_MIPFOCUS', '3'))
        model.Params.Heuristics = 0     
        # RI_B3_SYMMETRY (unset = Gurobi default): Gurobi's own symmetry detection, 2 = aggressive.
        if os.environ.get('RI_B3_SYMMETRY'):
            model.Params.Symmetry = int(os.environ['RI_B3_SYMMETRY'])
        model.Params.Cuts = int(os.environ.get('RI_B3_CUTS', '-1'))

        # Stop at the alpha*nsim crossing -- the test only needs the reject/no decision.
        # Reject iff p <= alpha, so a bound <= alpha*nsim already certifies the cell
        # (p_val = ObjBound/nsim <= alpha). RI_B3_NO_EARLYSTOP=1 solves to the true
        # optimum instead (exact count).
        if not os.environ.get('RI_B3_NO_EARLYSTOP'):
            model.Params.BestBdStop = alpha * (ncols - 1)
            
    #####################################################################################
    ################Variants and constrants##############################################
    #####################################################################################
        z, qsq_treat = _block3_assignment(model, na, na0, na1, na_c,
                                          Y_control, Y_AR_desc)

        # qsq[i] = z_i^2: constant for the known controls, linear in the assignment
        # for treated slots.
        qsq = model.addMVar(na, lb=0.0, name="qsq")
        model.addConstr(qsq[:na0] == Y_control ** 2, name="qsq_ctrl")
        for a in range(na1):
            model.addConstr(qsq[na0 + a] == qsq_treat[a], name="qsq_treat[%d]" % a)

    #####################################################################################
    ################EarlyClassification##################################################
    #####################################################################################

        # ---- per-draw three-way classification (sets the I_s bounds) -----------
        I_lb = np.zeros(ncols - 1)
        I_ub = np.zeros(ncols - 1)
        ambiguous = []
        for s in range(1, ncols):
            idx = s - 1
            if t_max_grid[s] <= t_lower:      # UB(s) <= t_{k-1}: cannot reach -> I_s = 0
                I_lb[idx] = 0.0; I_ub[idx] = 0.0
            elif Vs_grid[s] >= t_lower:       # N_{A,s} >= t_{k-1}: clears for any z -> I_s = 1
                I_lb[idx] = 1.0; I_ub[idx] = 1.0
            else:                             # ambiguous -> SOC big-M disjunction below
                I_lb[idx] = 0.0; I_ub[idx] = 1.0
                ambiguous.append(s)

        I = model.addMVar(ncols - 1, vtype=GRB.BINARY, lb=I_lb, ub=I_ub, name="I")

    #####################################################################################
    ################EarlyClassification##################################################
    #####################################################################################
        # ---- observed statistic pinned <= t_upper (convex; c0 = Vs0 - t_upper <= 0)
        D0 = Dmc[:, 0]
        dims0, qcoef0, na1s0, na0s0 = _dims_qcoef(D0)
        c0 = Vs_grid[0] - t_upper
        lin0 = dims0 @ z; T1_0 = D0 @ z; T0_0 = (1.0 - D0) @ z
        model.addConstr(
            lin0 * lin0
            - (c0 / na1s0 ** 3) * (T1_0 * T1_0)
            - (c0 / na0s0 ** 3) * (T0_0 * T0_0)
            + c0 * (qcoef0 @ qsq) <= 0, name="obs_upper")

        # ---- ambiguous draws: |DIM_s| >= gamma_s sqrt(VAR_s), one cone per sign ----
        # RI_B3_CONE picks how r >= sqrt(z'S_s z) is encoded; same feasible region:
        #   'dense' (DEFAULT) -- z'(L_s L_s')z <= r^2. S_psd is rebuilt from the clipped
        #     factor so it is GUARANTEED PSD (Gurobi rejects a slightly-indefinite Q).
        #   'centered' -- S_s is block-diagonal with scaled centering blocks, so
        #     z'S_s z = (1/na1s^2) sum_treated (z_k - zbar1)^2
        #             + (1/na0s^2) sum_control (z_k - zbar0)^2,
        #     ~2*na quadratic terms per cone instead of ~133k. Keep the mean INSIDE the
        #     square; expanding to -zbar^2 lifts it to a nonconvex bilinear form.
        # Unlike Block 2, dense wins here: the indicator disjunction already removes the
        # cone as the bottleneck.
        cone_mode = os.environ.get('RI_B3_CONE', 'dense').strip().lower()
        z_list = z.tolist()
        z_vars = z_list if cone_mode == 'centered' else None

        #####################################################################################
        ################SOCP#################################################################
        #####################################################################################
        # RI_B3_DISJ picks how the on/off selector is enforced; same feasible region.
        # 'indicator' (DEFAULT) is the on/off convex hull -- strictly stronger than ANY
        # static M, measured ~18-40x faster. 'bigM' is the legacy linearization.
        disj_mode = os.environ.get('RI_B3_DISJ', 'indicator').strip().lower()
        for s in ambiguous:
            idx = s - 1
            if cone_mode == 'centered':
                # The centered cone needs neither S_s nor its square-root factor, only dims_s and
                # rank(S_s) = (na1s - 1) + (na0s - 1). Skipping the factor matters at large na: S_s
                # is singular, so the factor is a full na x na eigendecomposition (~30 s at na = 5000)
                # per ambiguous draw.
                Dcol_s = np.asarray(Dmc[:, s], dtype=float)
                na1s_s = Dcol_s.sum(); na0s_s = (1.0 - Dcol_s).sum()
                dims_s = Dcol_s / na1s_s - (1.0 - Dcol_s) / na0s_s
                ny = int(round(max(na1s_s - 1.0, 0.0) + max(na0s_s - 1.0, 0.0)))
            else:
                dims_s, Ss = _dims_and_S(Dmc[:, s])
                Ls = _psd_sqrt_factor(Ss)                   # Ss ~= Ls Ls' (negatives clipped)
                ny = Ls.shape[1]                            # rank; 0 => degenerate (no cone)
            gamma_s = np.sqrt(t_lower - Vs_grid[s])
            M_s = np.sqrt(nU[s]) + gamma_s * np.sqrt(dU[s])

            Zp = model.addMVar(1, vtype=GRB.BINARY, name="Zp_%d" % s)  # positive-cone selector
            Zm = model.addMVar(1, vtype=GRB.BINARY, name="Zm_%d" % s)  # negative-cone selector
            model.addConstr(Zp + Zm == I[idx:idx + 1], name="I_def_%d" % s)

            r = model.addMVar(1, lb=0.0, name="r_%d" % s)             # r >= sqrt(VAR_s)
            if ny > 0:
                if cone_mode == 'centered':
                    Dcol = np.asarray(Dmc[:, s], dtype=float)
                    na1s = float(Dcol.sum())
                    na0s = float((1.0 - Dcol).sum())
                    # group means are the only aux vars (ny>0 => both groups nonempty)
                    zbar1 = model.addVar(lb=-GRB.INFINITY, name="zbar1_%d" % s)
                    zbar0 = model.addVar(lb=-GRB.INFINITY, name="zbar0_%d" % s)
                    model.addConstr(
                        na1s * zbar1 == gp.quicksum(z_vars[k] for k in range(na)
                                                    if Dcol[k] == 1.0),
                        name="zbar1_def_%d" % s)
                    model.addConstr(
                        na0s * zbar0 == gp.quicksum(z_vars[k] for k in range(na)
                                                    if Dcol[k] == 0.0),
                        name="zbar0_def_%d" % s)
                    inv1 = 1.0 / na1s ** 2
                    inv0 = 1.0 / na0s ** 2
                    zsz = gp.quicksum(
                        (inv1 if Dcol[k] == 1.0 else inv0)
                        * (z_vars[k] - (zbar1 if Dcol[k] == 1.0 else zbar0))
                        * (z_vars[k] - (zbar1 if Dcol[k] == 1.0 else zbar0))
                        for k in range(na))
                    model.addConstr(zsz <= r[0] * r[0], name="cone_%d" % s)  # convex SOS
                else:
                    S_psd = Ls @ Ls.T                        # exact PSD form (no aux vars)
                    model.addConstr(z @ S_psd @ z <= r @ r, name="cone_%d" % s)

            #########################################################################################
            ############How to indicator constraint: big-M or Gurobi indicator constraint############
            #########################################################################################
                        
            if disj_mode == 'indicator':
                # Z=1 => gamma_s r <= +/-DIM_s. Needs scalar Vars, not MVar elements.
                Zp_v = Zp.tolist()[0]; Zm_v = Zm.tolist()[0]; r0 = r.tolist()[0]
                dz = gp.quicksum(float(dims_s[k]) * z_list[k] for k in range(na))
                model.addGenConstrIndicator(Zp_v, True, gamma_s * r0 <= dz, name="socp_p_%d" % s)
                model.addGenConstrIndicator(Zm_v, True, gamma_s * r0 <= -dz, name="socp_m_%d" % s)
            else:                                          # bigM (legacy)
                dimz_s = dims_s @ z
                model.addConstr(gamma_s * r[0] <= dimz_s + M_s * (1 - Zp[0]), name="socp_p_%d" % s)
                model.addConstr(gamma_s * r[0] <= -dimz_s + M_s * (1 - Zm[0]), name="socp_m_%d" % s)

        model.setObjective(I.sum(), GRB.MAXIMIZE)
        model.optimize()

        p_val = model.ObjBound / (ncols - 1)
    finally:
        model.dispose()                     # free the model; env is reused by this thread

    # Per-subproblem log, greppable as '[p_sub]'. The na-level p-value is the max.
    if sub_idx is not None:
        print('    [p_sub] na=%d i=%d/%s t=[%.4f,%.4f] p_val=%.6f'
              % (na, sub_idx, str(n_sub), t_lower, t_upper, p_val), flush=True)
    return p_val
