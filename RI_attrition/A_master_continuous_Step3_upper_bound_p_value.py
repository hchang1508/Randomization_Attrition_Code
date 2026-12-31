"""Step 3 of ``randomization_inference_with_attrition_no_covariates``.

Python port of the MATLAB ``B_Upper_Bound_p_Value`` pipeline. Three blocks per ``na``:

  Block 1 : analytic numerator / denominator / balance bounds per Monte-Carlo draw
            -> ``t_max_grid``.
  Block 2 : DP guess (``C_Bound_Max_T``) + two-sided screen + exact bisection
            (``B_Create_Upper_Bound``) -> tightened ``t_max_grid``, ``grid_max``.
  Block 3 : sweep ``[obs_L, grid_max]`` and bound, on each sub-interval, how many
            simulated statistics can exceed the observed one
            (``B_Solve_Subproblem_IP_SOCP``) -> a worst-case p-value.

The driver is TRANSPOSED: Block 1 for every ``na``, then Block 2 for every ``na``,
then Block 3 -- not all three blocks per ``na``. ``dataset`` is shared (one dict);
``mc_info`` is per-``na`` and the three passes mutate it in turn.

Everything the blocks call lives outside this file: the solver-free bound machinery in
``bounds/`` and the Gurobi model builders in ``IP_subroutines/``. Only the Monte-Carlo
draw generator ``_sim_device`` is local.
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# Solves slower than this (seconds) are tagged '[slow]' in the log, so the pathological
# boundary draws are easy to spot.
_SLOW_SOLVE_S = 30.0


def _solver_threads():
    """Gurobi threads per solve from ``RI_SOLVER_THREADS``; None (Gurobi default) if unset."""
    import os
    v = os.environ.get('RI_SOLVER_THREADS')
    return int(v) if v else None


def _workers_and_threads(n_jobs):
    """Split ``n_jobs`` cores into ``(n_workers, threads_per_solve)`` so that
    workers x threads <= n_jobs. Threads come from ``RI_SOLVER_THREADS`` (default 2)."""
    tps = _solver_threads() or 2
    return max(1, n_jobs // tps), tps

from .bounds.V import V
from .bounds.C_dim2_bounds import C_dim2_bounds
from .bounds.C_var_bounds import C_var_bounds
from .bounds.C_Bound_Max_T import C_Bound_Max_T
from .IP_subroutines.B_Create_Upper_Bound import B_Create_Upper_Bound

# Block-3 solver: a CONVEX mixed-integer SOCP. It replaced a non-convex MIQCP of the
# same problem (same valid p-bound = ObjBound/nsim) that needed NonConvex=2 + spatial
# branch-and-bound and could take tens of minutes on a hard sub-interval.
from .IP_subroutines.B_Solve_Subproblem_IP import (
    B_Solve_Subproblem_IP_SOCP as _block3_inner,   # the Block-3 solver
    dispose_thread_envs,                           # free per-thread Gurobi envs
)
from .IP_subroutines.B_Create_Upper_Bound_Observed_Nonconvex import (
    B_Create_Upper_Bound_Observed_Nonconvex)


# ===========================================================================
# Block-3 in-flight tracker (crash diagnostics)
# ===========================================================================
# A segfault inside a Gurobi worker thread leaves NO Python record of WHICH subproblem
# was being solved. Each worker overwrites a tiny per-thread file with its current
# subproblem (SOLVING) and clears it when done; after a crash the files still reading
# 'SOLVING' name the exact concurrent set in flight -- the suspects to re-run. Active
# only when RI_BLOCK3_DIAG_DIR is set (the submit script sets it), else a cheap no-op.
_DIAG_DIR = os.environ.get('RI_BLOCK3_DIAG_DIR') or None
_DIAG_TASK = (os.environ.get('SLURM_ARRAY_TASK_ID')
              or os.environ.get('SLURM_JOB_ID') or 'local')


def _block3_trace(phase, na, i, n_sub, tl, tu):
    if not _DIAG_DIR:
        return
    try:
        import threading
        path = os.path.join(_DIAG_DIR,
                            'inflight_task%s_w%d.txt' % (_DIAG_TASK, threading.get_ident()))
        with open(path, 'w') as f:
            f.write('%-7s na=%d sub=%d/%d t=[%.4f,%.4f]\n'
                    % (phase, na, i, n_sub, tl, tu))
    except Exception:
        pass


# ===========================================================================
# The three blocks (per na)
# ===========================================================================

def _grid_max_from(t_max_grid, alpha):
    """Block 3's search ceiling: the simulated draws' ``(1-alpha)`` worst-case quantile,
    clipped at the observed draw's bound.

    Monotone non-increasing in ``t_max_grid``, so Block 2 can recompute it on partially
    refined bounds: once ``grid_max < obs_L`` the na is guaranteed to early-reject in
    Block 3 regardless of the remaining solves.
    """
    if t_max_grid.size > 1:
        q = np.quantile(t_max_grid[1:], 1.0 - alpha + 0.001)
        return float(min(q, t_max_grid[0]))
    return float(t_max_grid[0])


def step3_block1_raw_bounds(na, dataset, mc_info):
    """Block 1: analytical raw bounds for every Monte-Carlo draw.

    Fills ``mc_info`` with ``nL, nU`` (numerator), ``dL, dU`` (denominator),
    ``Vs`` (balance), and the implied ``t_min_grid`` / ``t_max_grid``.
    """
    na0 = dataset['na0']
    n1 = dataset['n1']
    n0 = dataset['n0']
    balance_type = dataset['type']
    Y_control = dataset['Y_control']
    Y_AR_candidate = dataset['Y_AR_candidate']
    Dmc = mc_info['Dmc']
    ncols = Dmc.shape[1]

    nL = np.zeros(ncols)
    nU = np.zeros(ncols)
    dL = np.zeros(ncols)
    dU = np.zeros(ncols)
    Vs = np.zeros(ncols)
    for i in range(ncols):
        Dcol = Dmc[:, i]
        nL[i], nU[i] = C_dim2_bounds(Dcol, Y_control, Y_AR_candidate, na0)
        dL[i], dU[i] = C_var_bounds(Dcol, Y_control, Y_AR_candidate, na0)
        Vs[i] = V(Dcol, n1, n0, balance_type)

    mc_info['nL'] = nL
    mc_info['nU'] = nU
    mc_info['dL'] = dL
    mc_info['dU'] = dU
    mc_info['Vs'] = Vs
    mc_info['t_min_grid'] = nL / dU + Vs
    # dL == 0 flags that some compatible configuration may have zero variance: take the
    # statistic UB as +inf (including the otherwise ambiguous 0/0) so the draw is
    # conservatively retained as potentially exceeding the observation.
    ratio_upper = np.divide(
        nU,
        dL,
        out=np.full_like(nU, np.inf, dtype=float),
        where=dL > 0.0,
    )
    mc_info['t_max_grid'] = ratio_upper + Vs

    return mc_info


def step3_block2_refine_upper_bounds(na, dataset, mc_info, tol, output_flag=0,
                                     time_limit=None, total_time_limit=None, n_jobs=1,
                                     early_exit=False):
    """Block 2: DP guess + two-sided screen + exact bisection -> tightened bounds.

    ``C_Bound_Max_T`` yields per draw both a feasible LOWER bound (``t_guess``) and a
    valid UPPER bound, so a draw is settled with NO solver call when ``t_guess >= obs_L``
    (surely contributes) or ``t_max_grid < obs_L`` (surely below); only the ambiguous
    remainder gets the exact ``B_Create_Upper_Bound`` bisection. A strong observed signal
    screens out essentially every simulated draw, leaving Block 2 dominated by the DP.

    Stores ``grid_max`` (Block 3's ceiling) plus a per-``na`` p-bound: ``n_above_obs_L``
    of the ``n_sim`` simulated draws have ``t_max_grid >= obs_L``, and ``p_value_ub`` is
    that ratio -- a VALID upper bound on the randomization p-value at this ``na``.
    """
    na0 = dataset['na0']
    alpha = dataset['alpha']
    balance_type = dataset['type']
    Dmc = mc_info['Dmc']
    obs_L = mc_info['L'] + tol
    ncols = Dmc.shape[1]

    dL = mc_info['dL']
    Vs = mc_info['Vs']
    t_max_grid = mc_info['t_max_grid'].copy()

    ##################################################################################################
    #####DP Bound: DP exact-numerator tightening + feasible guess (lower bound) per draw.#############
    ##################################################################################################
     
    t_guess = np.zeros(ncols)
    nU_exact = np.zeros(ncols)
    for i in range(ncols):
        t_guess[i], _, nU_exact[i] = C_Bound_Max_T(Dmc[:, i], dataset, balance_type)
    t_max_dp = np.divide(
        nU_exact,
        dL,
        out=np.full_like(nU_exact, np.inf, dtype=float),
        where=dL > 0.0,
    ) + Vs
    t_max_grid = np.minimum(t_max_grid, t_max_dp)

    # Replace Block 1's loose analytical numerator UB with the DP's EXACT max numerator
    # (the true max of (Ybar1-Ybar0)^2 over feasible ordered imputations), which Block 3
    # consumes later.
    nU_exact = np.minimum(nU_exact, mc_info['nU'])      # never loosen a valid UB
    mc_info['nU'] = nU_exact

    # Refine the observed draw (col 0) exactly, unless na == na0 (nothing to do); the
    # observed assignment uses the selection formulation (no matching matrix).
    #
    # That refine is a non-convex MIQCP with NO time limit -- one hard infeasibility proof
    # can run for hours -- but t_max_grid[0] already holds a VALID DP bound and the MIQCP
    # only tightens it. Since grid_max is monotone non-increasing in t_max_grid, if
    # grid_max < obs_L already on the DP bounds the na early-rejects in Block 3 whatever
    # this solve returns, so skip it and certify from the DP ceiling: lossless on the
    # decision and on the reported p (p=0 either way). Opt-in via RI_BLOCK2_EARLY_EXIT.
    # (A time limit is deliberately NOT passed: a timeout with no incumbent would read as
    # infeasible, push U below the true max, and risk a false reject in Block 3.)
    if na != na0:
        grid_max_dp = _grid_max_from(t_max_grid, alpha)
        if early_exit and grid_max_dp < obs_L:
            print('  na=%d Block 2: DP ceiling grid_max=%.4f < obs_L=%.4f -> na '
                  'rejects; skipping exact observed refine (early-exit)'
                  % (na, grid_max_dp, obs_L), flush=True)
        else:
            t_max_grid[0] = B_Create_Upper_Bound_Observed_Nonconvex(
                Dmc[:, 0], dataset, t_max_grid[0] + tol,
                obs_L, balance_type, output_flag)

    # Screen the simulated draws (cols 1..) with the DP bounds:
    #   t_guess    >= obs_L : surely contributes -> keep the DP upper bound
    #   t_max_grid <  obs_L : surely below obs_L -> keep the DP upper bound
    # Only the ambiguous remainder needs the exact bisection.
    ambiguous = [s for s in range(1, ncols)
                 if t_guess[s] < obs_L <= t_max_grid[s]]
    n_amb = len(ambiguous)

    # Early-exit pre-check (opt-in): refinement can only LOWER t_max_grid, hence grid_max,
    # so if grid_max < obs_L already the whole batch is wasted work ahead of a certain
    # Block-3 early-reject. Valid only in this reject-trending direction -- when
    # grid_max >= obs_L the refinement still tightens what Block 3 consumes.
    skip_pre = bool(early_exit and n_amb and _grid_max_from(t_max_grid, alpha) < obs_L)
    # Parallel split: workers x threads-per-solve <= n_jobs (default 2 threads/problem).
    base_workers, tps = _workers_and_threads(n_jobs)
    print('  na=%d Block 2: %d/%d simulated draws ambiguous -> %s'
          % (na, n_amb, ncols - 1,
             ('skipping all (early-exit: grid_max < obs_L=%.4f, na early-rejects)' % obs_L)
             if skip_pre else
             ('exact SOCP bisection%s'
              % ((' on %d workers x %d threads (within-na)' % (min(base_workers, n_amb), tps))
                 if (n_jobs > 1 and n_amb) else ' (sequential)' if n_amb else ''))),
          flush=True)
    if ambiguous and not skip_pre:
        solve_times = []
        wall0 = time.perf_counter()
        stopped_early = False
        if n_jobs == 1:
            for s in ambiguous:
                t0 = time.perf_counter()
                t_max_grid[s] = B_Create_Upper_Bound(Dmc[:, s], dataset, t_max_grid[s],
                                                     obs_L, balance_type, output_flag,
                                                     time_limit=time_limit,
                                                     total_time_limit=total_time_limit,
                                                     threads=_solver_threads(),
                                                     L0=t_guess[s])
                dt = time.perf_counter() - t0
                solve_times.append(dt)
                print('    %sna=%d Block 2 draw %d: %.1fs'
                      % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, s, dt), flush=True)
                # grid_max only falls as we refine; once below obs_L the Block-3
                # early-reject is fixed and the rest of the batch cannot change it.
                if early_exit and _grid_max_from(t_max_grid, alpha) < obs_L:
                    stopped_early = True
                    print('  na=%d Block 2: grid_max < obs_L=%.4f after %d/%d solves -> '
                          'na will early-reject; stopping early (early-exit)'
                          % (na, obs_L, len(solve_times), n_amb), flush=True)
                    break
        else:
            # Draws are independent (each builds its own model and writes only
            # t_max_grid[s]), and optimize() releases the GIL, so a thread pool overlaps
            # them across cores at `tps` Gurobi threads per solve.
            workers = min(base_workers, len(ambiguous))
            stop = threading.Event()   # set when grid_max drops below obs_L (early-reject fixed)

            def _solve(s):
                if early_exit and stop.is_set():   # picked up after the trigger -> skip the solve
                    return s, None, 0.0
                t0 = time.perf_counter()
                ub = B_Create_Upper_Bound(Dmc[:, s], dataset, t_max_grid[s],
                                          obs_L, balance_type, output_flag,
                                          time_limit=time_limit,
                                          total_time_limit=total_time_limit,
                                          threads=tps, L0=t_guess[s])
                return s, ub, time.perf_counter() - t0

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_solve, s) for s in ambiguous]
                for fut in as_completed(futs):
                    s, ub, dt = fut.result()
                    if ub is None:               # skipped after the early-exit trigger
                        continue
                    t_max_grid[s] = ub
                    solve_times.append(dt)
                    print('    %sna=%d Block 2 draw %d: %.1fs'
                          % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, s, dt), flush=True)
                    if early_exit and _grid_max_from(t_max_grid, alpha) < obs_L:
                        stop.set()
                        n_cancel = sum(1 for f in futs if f.cancel())   # drop queued (unstarted)
                        stopped_early = True
                        print('  na=%d Block 2: grid_max < obs_L=%.4f after %d solves -> '
                              'na will early-reject; cancelled %d pending (<=%d in-flight finish)'
                              % (na, obs_L, len(solve_times), n_cancel, workers - 1), flush=True)
                        break
        if solve_times:
            st = np.asarray(solve_times)
            print('  na=%d Block 2: %d SOCP solves in %.1fs wall (per-solve avg %.2fs, max %.2fs)%s'
                  % (na, st.size, time.perf_counter() - wall0, st.mean(), st.max(),
                     ' [stopped early]' if stopped_early else ''), flush=True)

    mc_info['t_max_grid'] = t_max_grid

    # A simulated draw can exceed the observed statistic only if its tightened UB is
    # >= obs_L, so counting those over the nsim draws is a VALID p-value upper bound.
    n_sim = ncols - 1
    n_above = int(np.sum(t_max_grid[1:] >= obs_L)) if n_sim > 0 else 0
    mc_info['n_sim'] = n_sim
    mc_info['n_above_obs_L'] = n_above
    mc_info['p_value_ub'] = (n_above / n_sim) if n_sim > 0 else 0.0

    grid_max = _grid_max_from(t_max_grid, alpha)
    mc_info['grid_max'] = grid_max
    return mc_info


def step3_block3_subproblems(na, dataset, mc_info, tol, output_flag=0, n_jobs=1,
                             early_exit=True, step=0.01):
    """Block 3: sweep ``[obs_L, grid_max]`` -> worst-case p-value & decision.

    ``grid_max < obs_L`` means the worst-case quantile of the simulated upper bounds is
    already below the observed lower bound: reject at this ``na`` with p = 0. Otherwise
    grid the interval in steps of ``step`` and solve ``B_Solve_Subproblem_IP_SOCP`` on
    each sub-interval; the na-level p-value is the max over sub-intervals and the null is
    rejected iff it is <= alpha. A coarser ``step`` gives a looser but still VALID p-bound
    from far fewer solves -- conservative, never a false reject.

    ``mc_info`` must ALREADY be populated by Block 2: this function runs no solves of its
    own and reads ``'L'`` (``obs_L = L + tol``), ``'grid_max'`` (the sweep ceiling,
    computed there and NOT re-quantiled here), and the draws/tightened bounds the inner
    solver consumes. ``na`` is used only for logging and the returned dict.

    Returns ``{na, reject, p_value, grid_max, obs_L, p_grid}``.
    """
    alpha = dataset['alpha']
    obs_L = mc_info['L'] + tol           # observed lower bound, with slack
    grid_max = mc_info['grid_max']       # pre-quantiled worst-case UB from Block 2

    # Early reject: no simulated draw can reach the observed statistic -> p = 0.
    if grid_max < obs_L:
        result = {'na': na, 'reject': True, 'p_value': 0.0,
                  'grid_max': grid_max, 'obs_L': obs_L, 'p_grid': None}
        print('na=%d: worst-case quantile %.4f < obs_L %.4f -> reject' % (na, grid_max, obs_L))
        return result

    # Uniform grid over [obs_L, grid_max] (closing on grid_max exactly). Sub-intervals are
    # independent -- each builds its own model and writes only its own p_grid slot -- so
    # n_jobs > 1 runs them on a thread pool WITHIN this na; na stay sequential in the caller.
    t_grid = np.append(np.arange(obs_L, grid_max, step), grid_max)
    n_sub = len(t_grid) - 1
    p_grid = np.zeros(n_sub)

    #######################################################
    ##########parallelization parameters###################
    #######################################################

    parallel = n_jobs > 1 and n_sub > 1
    base_workers, tps = _workers_and_threads(n_jobs)   # workers x threads/solve <= n_jobs
    print('  na=%d Block 3: grid [obs_L=%.4f -> grid_max=%.4f] span=%.4f step=%g '
          '-> %d subproblems%s'
          % (na, obs_L, grid_max, grid_max - obs_L, step, n_sub,
             (' on %d workers x %d threads (within-na)' % (min(base_workers, n_sub), tps))
             if parallel else ' (sequential)'), flush=True)
    solve_times = []
    wall0 = time.perf_counter()
    if not parallel:
        for i in range(n_sub):
            t0 = time.perf_counter()
            print('    >> na=%d Block 3 solving subproblem %d/%d t=[%.4f,%.4f]'
                  % (na, i, n_sub, t_grid[i], t_grid[i + 1]), flush=True)  # pinpoints a segfault
            p_grid[i] = _block3_inner(na, t_grid[i], t_grid[i + 1],
                                      dataset, mc_info, output_flag,
                                      threads=_solver_threads(),
                                      sub_idx=i, n_sub=n_sub)
            dt = time.perf_counter() - t0
            solve_times.append(dt)
            print('    %sna=%d Block 3 subproblem %d: %.1fs'
                  % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, i, dt), flush=True)
            if early_exit and p_grid[i] > alpha:    # one cell > alpha fixes fail-to-reject
                print('  na=%d Block 3: subproblem %d p_val=%.4f > alpha=%.4f -> '
                      'fail-to-reject fixed; stopping early (%d/%d solved, sequential)'
                      % (na, i, p_grid[i], alpha, i + 1, n_sub), flush=True)
                break
    else:
        workers = min(base_workers, n_sub)
        stop = threading.Event()   # set when a cell proves p>alpha (fail-to-reject fixed)

        def _solve(i):
            if early_exit and stop.is_set():   # picked up after the trigger -> skip the solve
                return i, None, 0.0
            t0 = time.perf_counter()
            _block3_trace('SOLVING', na, i, n_sub, t_grid[i], t_grid[i + 1])
            p = _block3_inner(na, t_grid[i], t_grid[i + 1],
                              dataset, mc_info, output_flag, threads=tps,
                              sub_idx=i, n_sub=n_sub)
            _block3_trace('done', na, i, n_sub, t_grid[i], t_grid[i + 1])
            return i, p, time.perf_counter() - t0
        done = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_solve, i) for i in range(n_sub)]
                for fut in as_completed(futs):
                    i, p, dt = fut.result()
                    if p is None:               # skipped after the early-exit trigger
                        continue
                    p_grid[i] = p
                    solve_times.append(dt)
                    done += 1
                    print('    %sna=%d Block 3 subproblem %d: %.1fs'
                          % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, i, dt), flush=True)
                    if done % 20 == 0 or done == n_sub:
                        print('  [na=%d Block 3] %d/%d subproblems done'
                              % (na, done, n_sub), flush=True)
                    if early_exit and p > alpha:    # fail-to-reject fixed; stop launching more
                        stop.set()
                        n_cancel = sum(1 for f in futs if f.cancel())   # drop queued (unstarted)
                        print('  na=%d Block 3: subproblem %d p_val=%.4f > alpha=%.4f -> '
                              'fail-to-reject fixed; cancelled %d pending (<=%d in-flight finish)'
                              % (na, i, p, alpha, n_cancel, workers - 1), flush=True)
                        break
        finally:
            # Workers are gone here; dispose their per-thread Gurobi envs so this na's
            # license seats are released before the next na opens a fresh pool.
            dispose_thread_envs()
    if solve_times:
        st = np.asarray(solve_times)
        print('  na=%d Block 3: %d MILP solves in %.1fs wall (per-solve avg %.2fs, max %.2fs)'
              % (na, st.size, time.perf_counter() - wall0, st.mean(), st.max()), flush=True)

    n_solved = len(solve_times)
    p_value = float(np.max(p_grid)) if n_sub else 0.0
    reject = p_value <= alpha
    print('na=%d: solved %d/%d subproblems, worst-case p-value=%.4f -> %s'
          % (na, n_solved, n_sub, p_value, 'reject' if reject else 'fail to reject'), flush=True)
    return {'na': na, 'reject': reject, 'p_value': p_value,
            'grid_max': grid_max, 'obs_L': obs_L, 'p_grid': p_grid}


# Default piecewise schedule: (upper_cutoff, step) bands applied in order from obs_L,
# i.e. [obs_L, 8) -> 0.1 and [8, grid_max] -> 1.0 (a 10x coarsening of the original
# 0.01/0.1/1.0 schedule). Bands are clipped to [obs_L, grid_max] and stitched
# contiguously, so their union still COVERS the interval and the max over cells stays a
# VALID p-bound. Coarser bands only loosen it -- conservative, never a false reject.
_PIECEWISE_SCHEDULE = ((8.0, 0.1), (float('inf'), 1.0))


def _piecewise_t_grid(obs_L, grid_max, schedule=_PIECEWISE_SCHEDULE):
    """Build a non-uniform edge array over ``[obs_L, grid_max]`` from a (cutoff, step)
    schedule: fine bands near ``obs_L``, coarse far out.

    Returns sorted unique edges starting at ``obs_L`` and ending exactly at ``grid_max``,
    so consecutive pairs tile the interval with no gaps.
    """
    segs = []
    a = float(obs_L)
    for cutoff, step in schedule:
        top = min(float(cutoff), grid_max)
        if top > a:
            segs.append(np.arange(a, top, step))   # excludes `top`; next band starts there
            a = top
    edges = np.concatenate(segs) if segs else np.array([float(obs_L)])
    edges = np.append(edges, grid_max)             # close on grid_max exactly
    edges.sort()
    # Tolerance dedup: np.arange's last point can land ~1e-14 below the next cutoff
    # (7.999...991 vs 8.0), so plain np.unique would leave a degenerate sliver cell at
    # every join. Drop any edge within 1e-9 of the one already kept.
    kept = [edges[0]]
    for v in edges[1:]:
        if v - kept[-1] > 1e-9:
            kept.append(v)
    edges = np.asarray(kept)
    if edges.size >= 2:                             # pin exact endpoints
        edges[0] = obs_L
        edges[-1] = grid_max
    return edges[edges >= obs_L]


def step3_block3_subproblems_piecewise(na, dataset, mc_info, tol, output_flag=0, n_jobs=1,
                                       grid_schedule=_PIECEWISE_SCHEDULE, early_exit=True):
    """Block 3 with a NON-UNIFORM grid: fine near ``obs_L``, coarse far out.

    Identical to :func:`step3_block3_subproblems` except the sweep is gridded by
    ``grid_schedule`` (default :data:`_PIECEWISE_SCHEDULE`) instead of a uniform step,
    trading resolution -- and hence power, since coarse bands loosen the p-bound -- for
    far fewer solves in the far-t tail. Aggregation is unchanged: max over cells, reject
    iff that max <= alpha.

    Returns ``{na, reject, p_value, grid_max, obs_L, p_grid, t_grid}``.
    """
    alpha = dataset['alpha']
    obs_L = mc_info['L'] + tol           # observed lower bound, with slack
    grid_max = mc_info['grid_max']       # pre-quantiled worst-case UB from Block 2

    # Early reject: no simulated draw can reach the observed statistic -> p = 0.
    if grid_max < obs_L:
        result = {'na': na, 'reject': True, 'p_value': 0.0,
                  'grid_max': grid_max, 'obs_L': obs_L, 'p_grid': None, 't_grid': None}
        print('na=%d: worst-case quantile %.4f < obs_L %.4f -> reject' % (na, grid_max, obs_L))
        return result

    # Non-uniform grid; sub-intervals are independent, so n_jobs > 1 runs them on a thread
    # pool WITHIN this na (na stay sequential in the caller).
    t_grid = _piecewise_t_grid(obs_L, grid_max, grid_schedule)
    n_sub = len(t_grid) - 1
    p_grid = np.zeros(n_sub)
    parallel = n_jobs > 1 and n_sub > 1
    base_workers, tps = _workers_and_threads(n_jobs)   # workers x threads/solve <= n_jobs
    widths = np.diff(t_grid) if n_sub else np.array([])
    print('  na=%d Block 3 (piecewise): grid [obs_L=%.4f -> grid_max=%.4f] span=%.4f '
          'steps=%s -> %d subproblems%s'
          % (na, obs_L, grid_max, grid_max - obs_L,
             ('[%.4f..%.4f]' % (widths.min(), widths.max())) if n_sub else '[]', n_sub,
             (' on %d workers x %d threads (within-na)' % (min(base_workers, n_sub), tps))
             if parallel else ' (sequential)'), flush=True)
    solve_times = []
    wall0 = time.perf_counter()
    if not parallel:
        for i in range(n_sub):
            t0 = time.perf_counter()
            print('    >> na=%d Block 3 solving subproblem %d/%d t=[%.4f,%.4f]'
                  % (na, i, n_sub, t_grid[i], t_grid[i + 1]), flush=True)  # pinpoints a segfault
            p_grid[i] = _block3_inner(na, t_grid[i], t_grid[i + 1],
                                      dataset, mc_info, output_flag,
                                      threads=_solver_threads(),
                                      sub_idx=i, n_sub=n_sub)
            dt = time.perf_counter() - t0
            solve_times.append(dt)
            print('    %sna=%d Block 3 subproblem %d: %.1fs'
                  % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, i, dt), flush=True)
            if early_exit and p_grid[i] > alpha:    # one cell > alpha fixes fail-to-reject
                print('  na=%d Block 3: subproblem %d p_val=%.4f > alpha=%.4f -> '
                      'fail-to-reject fixed; stopping early (%d/%d solved, sequential)'
                      % (na, i, p_grid[i], alpha, i + 1, n_sub), flush=True)
                break
    else:
        workers = min(base_workers, n_sub)
        stop = threading.Event()   # set when a cell proves p>alpha (fail-to-reject fixed)

        def _solve(i):
            if early_exit and stop.is_set():   # picked up after the trigger -> skip the solve
                return i, None, 0.0
            t0 = time.perf_counter()
            _block3_trace('SOLVING', na, i, n_sub, t_grid[i], t_grid[i + 1])
            p = _block3_inner(na, t_grid[i], t_grid[i + 1],
                              dataset, mc_info, output_flag, threads=tps,
                              sub_idx=i, n_sub=n_sub)
            _block3_trace('done', na, i, n_sub, t_grid[i], t_grid[i + 1])
            return i, p, time.perf_counter() - t0
        done = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_solve, i) for i in range(n_sub)]
                for fut in as_completed(futs):
                    i, p, dt = fut.result()
                    if p is None:               # skipped after the early-exit trigger
                        continue
                    p_grid[i] = p
                    solve_times.append(dt)
                    done += 1
                    print('    %sna=%d Block 3 subproblem %d: %.1fs'
                          % ('[slow] ' if dt >= _SLOW_SOLVE_S else '', na, i, dt), flush=True)
                    if done % 20 == 0 or done == n_sub:
                        print('  [na=%d Block 3] %d/%d subproblems done'
                              % (na, done, n_sub), flush=True)
                    if early_exit and p > alpha:    # fail-to-reject fixed; stop launching more
                        stop.set()
                        n_cancel = sum(1 for f in futs if f.cancel())   # drop queued (unstarted)
                        print('  na=%d Block 3: subproblem %d p_val=%.4f > alpha=%.4f -> '
                              'fail-to-reject fixed; cancelled %d pending (<=%d in-flight finish)'
                              % (na, i, p, alpha, n_cancel, workers - 1), flush=True)
                        break
        finally:
            # Workers are gone here; dispose their per-thread Gurobi envs so this na's
            # license seats are released before the next na opens a fresh pool.
            dispose_thread_envs()
    if solve_times:
        st = np.asarray(solve_times)
        print('  na=%d Block 3 (piecewise): %d MILP solves in %.1fs wall '
              '(per-solve avg %.2fs, max %.2fs)'
              % (na, st.size, time.perf_counter() - wall0, st.mean(), st.max()), flush=True)

    n_solved = len(solve_times)
    p_value = float(np.max(p_grid)) if n_sub else 0.0
    reject = p_value <= alpha
    print('na=%d: solved %d/%d subproblems (piecewise), worst-case p-value=%.4f -> %s'
          % (na, n_solved, n_sub, p_value, 'reject' if reject else 'fail to reject'), flush=True)
    return {'na': na, 'reject': reject, 'p_value': p_value,
            'grid_max': grid_max, 'obs_L': obs_L, 'p_grid': p_grid, 't_grid': t_grid}


# ===========================================================================
# Transposed driver
# ===========================================================================

def _sim_device(na, na0, n1, n, nsim, seed=None):
    """Port of ``B_sim_device`` (+ ``C_gen_assignment``).

    Returns an ``na x (nsim + 1)`` matrix of AR treatment assignments. Column 0 is the
    observed assignment ``[0]*na0 ++ [1]*na1``; columns ``1..nsim`` are complete-
    randomization draws of ``n1`` treated out of ``n``, restricted to the first ``na``
    units (the always-reporters) by symmetry.
    """
    na1 = na - na0
    if seed is not None:
        np.random.seed(seed)
    Dmc = np.zeros((na, nsim + 1))
    Dmc[:na0, 0] = 0.0
    Dmc[na0:, 0] = 1.0
    base = np.concatenate((np.ones(n1), np.zeros(n - n1)))   # one full assignment
    for s in range(nsim):
        perm = np.random.permutation(base)
        Dmc[:, s + 1] = perm[:na]
    return Dmc


def _init_mc_info(na, dataset, obs_L, nsim, seed=None):
    """Build the per-``na`` ``mc_info`` dict (Monte-Carlo draws + observed L)."""
    n1 = dataset['n1']
    n0 = dataset['n0']
    n = n1 + n0
    na0 = dataset['na0']
    Dmc = _sim_device(na, na0, n1, n, nsim, seed=seed)
    return {'na': na, 'Dmc': Dmc, 'L': float(obs_L)}


# ===========================================================================
# na-parallel driver (opt-in: na_jobs > 1)
# ===========================================================================

def _step3_one_na(job):
    """Worker for the na-parallel driver: Blocks 1 -> 2 -> 3 for ONE na, in its own process.

    ``job`` is a dict built by :func:`step3_upper_bound_p_value`. ``mc`` already holds this
    na's Monte-Carlo draws, generated in the parent in the original sequential order, so the
    na sees exactly the draws of a sequential run. Inside the na, Blocks 2 and 3 use their
    usual thread pools with ``n_jobs`` cores (workers x threads/solve <= n_jobs).
    With ``log_dir`` set, everything this na prints goes to ``log_dir/na_<na>.log``.
    """
    import sys
    na, mc, dataset, tol = job['na'], job['mc'], job['dataset'], job['tol']
    log = None
    if job['log_dir']:
        os.makedirs(job['log_dir'], exist_ok=True)
        log = open(os.path.join(job['log_dir'], 'na_%d.log' % na), 'w', buffering=1)
        sys.stdout = sys.stderr = log
    try:
        t0 = time.perf_counter()
        print('na=%d: Blocks 1-3 in process %d, n_jobs=%d (RI_SOLVER_THREADS=%s)'
              % (na, os.getpid(), job['n_jobs'], os.environ.get('RI_SOLVER_THREADS', '(unset)')),
              flush=True)
        step3_block1_raw_bounds(na, dataset, mc)
        step3_block2_refine_upper_bounds(na, dataset, mc, tol, job['output_flag'],
                                         time_limit=job['time_limit'],
                                         total_time_limit=job['total_time_limit'],
                                         n_jobs=job['n_jobs'],
                                         early_exit=job['block2_early_exit'])
        print('  [Block 2 done] na=%d: %d/%d simulated upper bounds >= obs_L=%.4f -> '
              'p-value <= %.4f' % (na, mc['n_above_obs_L'], mc['n_sim'], mc['L'] + tol,
                                   mc['p_value_ub']), flush=True)
        if job['grid_mode'] == 'piecewise':
            res = step3_block3_subproblems_piecewise(na, dataset, mc, tol, job['output_flag'],
                                                     n_jobs=job['n_jobs'],
                                                     early_exit=job['block3_early_exit'])
        else:
            res = step3_block3_subproblems(na, dataset, mc, tol, job['output_flag'],
                                           n_jobs=job['n_jobs'],
                                           early_exit=job['block3_early_exit'],
                                           step=job['block3_step'])
        res['secs'] = time.perf_counter() - t0
        res['block2_p_value_ub'] = mc['p_value_ub']
        print('na=%d finished in %.0fs: %s, worst-case p-value=%.4f'
              % (na, res['secs'], 'reject' if res['reject'] else 'fail to reject',
                 res['p_value']), flush=True)
        return res
    finally:
        if log is not None:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            log.close()


def _step3_na_parallel(na_grid, mc_list, dataset, tol, output_flag, time_limit,
                       total_time_limit, n_jobs, na_jobs, log_dir):
    """Run :func:`_step3_one_na` for every na on ``na_jobs`` processes (``n_jobs`` cores each).

    Cores are set by hand: at most ``na_jobs x n_jobs`` cores are busy. By default every na is
    run to completion (no early stop across na), and results come back in ``na_grid`` order.

    RI_NA_EARLY_STOP=1 (opt-in, DEFAULT OFF so prior runs reproduce exactly): Step 3 rejects
    iff EVERY na rejects, so the first na that fails to reject fixes the overall decision.
    The na still running are then killed and the na not yet started are dropped; the returned
    list holds only the na that finished (grid order). Lossless on the DECISION; the reported
    worst-case p-value becomes the max over the finished na only.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    grid_mode = os.environ.get('RI_BLOCK3_GRID', 'uniform').strip().lower()
    on = ('1', 'true', 'yes', 'on')
    common = dict(dataset=dataset, tol=tol, output_flag=output_flag, time_limit=time_limit,
                  total_time_limit=total_time_limit, n_jobs=n_jobs, log_dir=log_dir,
                  block2_early_exit=os.environ.get('RI_BLOCK2_EARLY_EXIT', '0').strip().lower() in on,
                  grid_mode='piecewise' if grid_mode == 'piecewise' else 'uniform',
                  block3_step=float(os.environ.get('RI_BLOCK3_STEP', '0.01')),
                  block3_early_exit=os.environ.get('RI_BLOCK3_EARLY_EXIT', '0').strip().lower() in on)
    na_early_stop = os.environ.get('RI_NA_EARLY_STOP', '0').strip().lower() in on
    n_na = len(na_grid)
    n_proc = min(na_jobs, n_na)
    print('na-parallel: %d na on %d processes x n_jobs=%d cores each (<= %d cores); '
          'Block 3 grid=%s, early_exit B2=%s B3=%s, stop at first failing na=%s; per-na logs: %s'
          % (n_na, n_proc, n_jobs, n_proc * n_jobs, common['grid_mode'],
             common['block2_early_exit'], common['block3_early_exit'], na_early_stop,
             log_dir or '(console)'),
          flush=True)
    by_na, t0 = {}, time.perf_counter()
    ex = ProcessPoolExecutor(max_workers=n_proc, mp_context=mp.get_context('spawn'))
    stopped = False
    try:
        futs = [ex.submit(_step3_one_na, dict(common, na=na, mc=mc))
                for na, mc in zip(na_grid, mc_list)]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            by_na[r['na']] = r
            print('  [%d/%d na done, %.0fs elapsed] na=%d: %s, worst-case p=%.4f (%.0fs)'
                  % (k, n_na, time.perf_counter() - t0, r['na'],
                     'reject' if r['reject'] else 'FAIL to reject', r['p_value'], r['secs']),
                  flush=True)
            if na_early_stop and not r['reject'] and k < n_na:
                print('  na=%d fails to reject -> overall decision fixed (fail-to-reject); '
                      'stopping the remaining %d na' % (r['na'], n_na - k), flush=True)
                stopped = True
                break
    finally:
        if stopped:
            # Drop the na not yet started, then kill the worker processes (a running Gurobi
            # solve cannot be interrupted from here in any other way).
            workers = list((getattr(ex, '_processes', None) or {}).values())
            ex.shutdown(wait=False, cancel_futures=True)
            for w in workers:
                if w.is_alive():
                    w.terminate()
            for w in workers:
                w.join(timeout=30)
                if w.is_alive():
                    w.kill()
                    w.join(timeout=30)
        else:
            ex.shutdown(wait=True)
    return [by_na[na] for na in na_grid if na in by_na]


def step3_upper_bound_p_value(y_treat, y_control, na0, na_grid, n1, n0,
                              balance_type, alpha, obs_L_grid, nsim=1000,
                              tol=1e-2, seed=None, output_flag=0,
                              time_limit=None, total_time_limit=None, n_jobs=1,
                              na_jobs=1, log_dir=None):
    """Transposed driver: run each block across the whole ``na_grid`` in turn.

    Parameters
    ----------
    y_treat, y_control : 1-D array
        Treated responders' (candidate AR) and control responders' (known AR) outcomes.
    na0 : int
        Number of control always-reporters (known).
    na_grid : iterable of int
        Candidate values of ``na = na0 + na1`` to search (the identified set).
    n1, n0 : int
        Treated / control unit counts.
    balance_type : {0, 1, 2}
        Balance-statistic type.
    alpha : float
        Test level.
    obs_L_grid : mapping ``na -> float``
        Observed-statistic lower bound for each ``na`` (from Step 2).
    nsim : int
        Monte-Carlo re-randomization draws per ``na``.
    tol : float
        Bisection / interval tolerance.
    seed : int or None
        Seed for the Monte-Carlo draws (applied once at the start).
    time_limit : float or None
        Per-solve cap (seconds) on each Block-2 SOCP bisection step.
    total_time_limit : float or None
        Whole-bisection cap (seconds) per Block-2 draw: ``B_Create_Upper_Bound`` returns
        its current (valid) upper bound once the budget is spent, bounding the time any
        one hard draw can take. ``None`` runs each bisection to ``tol`` convergence.
    n_jobs : int
        Cores for the within-na thread pools (Blocks 2 and 3). With ``na_jobs > 1`` this is
        the number of cores EACH na process uses.
    na_jobs : int
        Number of na run at once, each in its own process (Blocks 1 -> 2 -> 3 per na).
        Total cores used <= ``na_jobs x n_jobs``. 1 (default) keeps the transposed,
        one-na-at-a-time driver. Overridden by env ``RI_NA_JOBS``.
    log_dir : str or None
        na-parallel only: write each na's output to ``log_dir/na_<na>.log`` instead of the
        shared console. Overridden by env ``RI_NA_LOG_DIR``.

    In na-parallel mode every na runs to completion, so ``results`` covers the whole grid
    and ``p_value`` is the max over all na (the sequential driver stops at the first
    failing na). With env ``RI_NA_EARLY_STOP=1`` the na-parallel driver also stops at the
    first na that fails to reject (see :func:`_step3_na_parallel`). The decision ``Rej`` is
    the same in all cases.

    Returns
    -------
    Rej : bool
        ``True`` iff the null is rejected at EVERY ``na`` (AND over the grid).
    p_value : float
        Worst-case (max) upper-bound p-value over the grid.
    results : list of dict
        Per-``na`` Block-3 summary dicts in grid order.
    """
    na_grid = [int(x) for x in na_grid]

    # Observability / per-draw time cap, opt-in via env and DEFAULT OFF so prior runs
    # reproduce exactly:
    #   RI_GUROBI_OUTPUT=1       -> stream Gurobi's solver log live.
    #   RI_BLOCK2_TIME_LIMIT=<s> -> whole-bisection cap PER Block-2 draw; on timeout
    #                               B_Create_Upper_Bound returns its current (valid) UB.
    if os.environ.get('RI_GUROBI_OUTPUT', '0').strip().lower() in ('1', 'true', 'yes', 'on'):
        output_flag = 1
    _b2_tl = os.environ.get('RI_BLOCK2_TIME_LIMIT')
    if _b2_tl:
        total_time_limit = float(_b2_tl)
    print('Step 3 knobs: gurobi output_flag=%d  block2 per-draw total_time_limit=%s (s)'
          % (output_flag, total_time_limit), flush=True)

    dataset = {
        'na0': na0,
        'na_c': len(y_treat),
        'n1': n1,
        'n0': n0,
        'Y_control': np.asarray(y_control, dtype=float),
        'Y_AR_candidate': np.asarray(y_treat, dtype=float),
        'type': balance_type,
        'alpha': alpha,
        'nsim': nsim,
    }

    if seed is not None:
        np.random.seed(seed)

    # Init: one mc_info per na (draws + observed L).
    mc_list = [_init_mc_info(na, dataset, obs_L_grid[na], nsim) for na in na_grid]

    # na-parallel (opt-in): each na runs Blocks 1 -> 2 -> 3 in its own process with
    # n_jobs cores. The draws above are already fixed in the sequential order.
    na_jobs = int(os.environ.get('RI_NA_JOBS') or na_jobs or 1)
    log_dir = os.environ.get('RI_NA_LOG_DIR') or log_dir
    if na_jobs > 1:
        results = _step3_na_parallel(na_grid, mc_list, dataset, tol, output_flag, time_limit,
                                     total_time_limit, n_jobs, na_jobs, log_dir)
        Rej = all(r['reject'] for r in results)
        p_value = max((r['p_value'] for r in results), default=0.0)
        failing = [r['na'] for r in results if not r['reject']]
        print('Step 3 overall (na-parallel): %s ; worst-case p-value=%.4f%s'
              % ('reject' if Rej else 'fail to reject', p_value,
                 ('  (failing na: %s)' % failing) if failing else ''), flush=True)
        return Rej, p_value, results

    # Pass 1: Block 1 for all na.
    for na, mc in zip(na_grid, mc_list):
        print('Block 1 (raw bounds): na=%d' % na)
        step3_block1_raw_bounds(na, dataset, mc)

    # Pass 2: Block 2 for all na. Early-exit (opt-in) stops refining an na once
    # grid_max < obs_L, since Block 3 then early-rejects with p=0 regardless -- lossless
    # on the decision AND the reported p. DEFAULT OFF so prior runs reproduce exactly.
    block2_early_exit = (os.environ.get('RI_BLOCK2_EARLY_EXIT', '0').strip().lower()
                         in ('1', 'true', 'yes', 'on'))
    print('Block 2 early_exit=%s (RI_BLOCK2_EARLY_EXIT=%s)'
          % (block2_early_exit, os.environ.get('RI_BLOCK2_EARLY_EXIT', '(unset)')), flush=True)
    n_na = len(na_grid)
    for i, (na, mc) in enumerate(zip(na_grid, mc_list), 1):
        print('Block 2 (refine upper bounds) [na %d/%d]: na=%d' % (i, n_na, na), flush=True)
        step3_block2_refine_upper_bounds(na, dataset, mc, tol, output_flag,
                                         time_limit=time_limit,
                                         total_time_limit=total_time_limit,
                                         n_jobs=n_jobs, early_exit=block2_early_exit)
        print('  [Block 2: %d/%d na done] na=%d: %d/%d simulated upper bounds '
              '>= obs_L=%.4f  ->  p-value <= %.4f'
              % (i, n_na, na, mc['n_above_obs_L'], mc['n_sim'], mc['L'] + tol,
                 mc['p_value_ub']), flush=True)
    print('Block 2 complete: all %d na refined.' % n_na, flush=True)

    # Pass 3: Block 3, ONE na at a time (sub-intervals parallelize within an na, never
    # across na). All three knobs below are read here so an unset env reproduces prior
    # runs exactly:
    #   RI_BLOCK3_GRID=piecewise  -> non-uniform grid; default 'uniform' is the
    #                                historical sweep.
    #   RI_BLOCK3_STEP=<x>        -> uniform-grid edge spacing (default 0.01). Coarser
    #                                trades resolution for far fewer solves and only
    #                                loosens the still-valid p-bound; ignored under
    #                                piecewise, which uses its own band schedule.
    #   RI_BLOCK3_EARLY_EXIT=1    -> stop an na once a cell proves p>alpha (the na
    #                                p-value is the max over cells, so fail-to-reject is
    #                                already fixed). Lossless on the DECISION; the
    #                                reported p becomes the first crossing found.
    grid_mode = os.environ.get('RI_BLOCK3_GRID', 'uniform').strip().lower()
    block3 = (step3_block3_subproblems_piecewise if grid_mode == 'piecewise'
              else step3_block3_subproblems)
    block3_step = float(os.environ.get('RI_BLOCK3_STEP', '0.01'))
    early_exit = (os.environ.get('RI_BLOCK3_EARLY_EXIT', '0').strip().lower()
                  in ('1', 'true', 'yes', 'on'))
    print('Block 3 grid mode: %s (RI_BLOCK3_GRID=%s) | step=%g (RI_BLOCK3_STEP=%s) | '
          'early_exit=%s (RI_BLOCK3_EARLY_EXIT=%s)'
          % (grid_mode, os.environ.get('RI_BLOCK3_GRID', '(unset)'),
             block3_step, os.environ.get('RI_BLOCK3_STEP', '(unset)'),
             early_exit, os.environ.get('RI_BLOCK3_EARLY_EXIT', '(unset)')), flush=True)
    block3_kw = {} if grid_mode == 'piecewise' else {'step': block3_step}
    results = []
    for i, (na, mc) in enumerate(zip(na_grid, mc_list), 1):
        print('Block 3 (subproblems) [na %d/%d]: na=%d' % (i, n_na, na), flush=True)
        res = block3(na, dataset, mc, tol, output_flag, n_jobs=n_jobs,
                     early_exit=early_exit, **block3_kw)
        results.append(res)
        # Step 3 rejects iff EVERY na rejects, so the first failing na fixes the overall
        # decision and the remaining (costly) na can be skipped.
        if not res['reject']:
            print('na=%d fails to reject -> overall decision fixed (fail-to-reject); '
                  'skipping the remaining %d na in Block 3' % (na, n_na - i), flush=True)
            break

    # Aggregate over the PROCESSED na: a short-circuited run ends on the first failing na,
    # so all(...) is correctly False there; a full run processed every na.
    Rej = all(r['reject'] for r in results)
    p_value = max((r['p_value'] for r in results), default=0.0)
    print('Step 3 overall: %s ; worst-case p-value=%.4f'
          % ('reject' if Rej else 'fail to reject', p_value))
    return Rej, p_value, results
