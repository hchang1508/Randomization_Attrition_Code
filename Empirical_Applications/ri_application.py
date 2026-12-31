"""Randomization test under attrition for one outcome of an empirical application (package RI_attrition).

Shared by BanerjeeDufloSharma/run_ri.py and FieldPandePappRigol/run_ri.py. One call of `run_case` handles one
outcome: the type-2 statistic (one-sided balance term), pretest level BETA, test levels LEVELS.

The direction of monotonicity is not assumed known. Everything is computed under both directions
    r1>=r0   the data as they are
    r1<=r0   arms swapped and outcomes negated (the package's pipeline assumes r(1) >= r(0))
and a test rejects only if it rejects under both.

Per direction:
    Step 1   pretest p-value of every candidate number na1 of treated always-reporters; na1 is kept if p > BETA.
             If no na1 is kept, the data reject that direction.
    Step 2   for every kept na1 (no early stop): observed lower bound obs_L of the statistic, heuristic
             randomization p-value, and the normal-based p-value P(Z^2 + balance term >= obs_L).
Across directions and kept na1 (worst case = largest p-value; BETA is added for the pretest):
    heuristic_p_lower   lower bound on the p-value of the randomization test
    normal_p            p-value of the normal-based test; it rejects at level a if normal_p <= a
Randomization test at level a (lowest level first):
    heuristic_p_lower > a           -> fail to reject (Step 3 cannot reject)
    rejected at a lower level       -> reject
    otherwise                       -> Step 3 at level a - BETA under both directions; reject iff both reject.
Step 3 runs the numbers of always-reporters (na) in parallel: `na_jobs` at a time, each in its own process
with `n_jobs` cores.

Outputs under <out>/ (a finished piece is reused, so an interrupted run can simply be restarted):
    ri/<case>_diagnostics.csv                    one row per direction x na1 (Steps 1-2)
    ri/<case>_step3_level_<a>_<direction>.json   one Step-3 run
    ri/<case>.json                               the summary of the outcome
    logs/<case>/step3_level_<a>_<direction>/     Step-3 logs, one file per na

`p_value_search` brackets the p-value of the randomization test on a grid of levels (default 0.01): it finds
the smallest grid level at which the test rejects, by doubling steps upward from the heuristic lower bound and
then bisection. Step-3 runs of `run_case` are reused. Extra outputs:
    ri/<case>_step3_level_<aaa>_<direction>.json   one Step-3 run, <aaa> = level in thousandths (060 = 0.06)
    ri/<case>_pvalue_grid_<ggg>.json               the result, <ggg> = grid in thousandths
"""
import glob
import json
import os
import sys
import time

# One numerical-library thread per process: Step 3 runs several na at once, each in its own process, and
# every process would otherwise start a BLAS/OpenMP thread for each core and oversubscribe the node.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # repository root, for `import RI_attrition`

# Solver settings of the RI_attrition package (same as in the Numerical Evidence runs)
for _name, _value in dict(RI_BLOCK3_GRID='piecewise', RI_B3_DISJ='indicator', RI_B3_CUTS='-1',
                          RI_BLOCK3_EARLY_EXIT='1', RI_BLOCK2_EARLY_EXIT='1', RI_SOLVER_THREADS='2',
                          RI_GUROBI_OUTPUT='0', RI_BLOCK2_TIME_LIMIT='500').items():
    os.environ.setdefault(_name, _value)

from RI_attrition.A_master_continuous_Step1_pretest import Step1_pretest_pvalues                      # noqa: E402
from RI_attrition.A_master_continuous_Step3_upper_bound_p_value import step3_upper_bound_p_value      # noqa: E402
from RI_attrition.IP_subroutines.B_Create_Lower_Bound_Observed import B_Create_Lower_Bound_Observed   # noqa: E402

BALANCE_TYPE = 2              # type-2 statistic: one-sided balance term
BETA = 0.005                  # level of the Step-1 pretest
LEVELS = [0.05, 0.10]         # levels of the test
N_DRAWS_PRETEST = 10000       # Monte Carlo draws of the Step-1 pretest
N_DRAWS_STEP3 = 1000          # re-randomization draws of Step 3
SEED = 0
DIRECTIONS = ['r1>=r0', 'r1<=r0']


def direction_data(Y, D, R, direction):
    """(sorted outcomes of treated reporters, outcomes of control reporters, n1, n0) under a direction."""
    if direction == 'r1<=r0':
        Y, D = -Y, 1 - D
    n1 = int(D.sum())
    return np.sort(Y[(D == 1) & (R == 1)]), Y[(D == 0) & (R == 1)], n1, len(D) - n1


def normal_p_value(obs_L, na, n1, n0):
    """P(Z^2 + V >= obs_L): Z standard normal, V the type-2 balance term of the package (bounds/V.py) when
    the number k of treated always-reporters is hypergeometric (na always-reporters among n = n1 + n0 units)."""
    n = n1 + n0
    low, high = hypergeom.support(n, na, n1)
    k = np.arange(low, high + 1)
    share = na / n
    variance = n ** 2 / ((n - 1) * n1 * n0) * share * (1 - share)
    balance = np.minimum(k / n1 - (na - k) / n0, 0.0) ** 2 / variance if share * (1 - share) > 1e-8 else 0.0 * k
    tail = 2 * norm.sf(np.sqrt(np.maximum(0.0, obs_L - balance)))
    return float(hypergeom.pmf(k, n, na, n1) @ tail)


def steps_1_and_2(Y, D, R, direction):
    """Steps 1-2 under one direction: one row per candidate na1."""
    y_treat, y_control, n1, n0 = direction_data(Y, D, R, direction)
    na0 = len(y_control)
    grid = np.arange(len(y_treat) + 1)
    pretest_p = Step1_pretest_pvalues(grid, na0, n1 + n0, n1, nsim=N_DRAWS_PRETEST, seed=SEED)
    rows = []
    for na1, p1 in zip(grid, pretest_p):
        na1, kept = int(na1), bool(p1 > BETA)
        obs_L, heuristic_p, normal_p = np.nan, np.nan, np.nan
        if kept and na1 == 0:
            # No treated always-reporters: the statistic is undefined. Counted as a non-rejection.
            heuristic_p, normal_p = 1.0, 1.0
        elif kept:
            obs_L, _, heuristic_p, *_ = B_Create_Lower_Bound_Observed(
                y_treat, y_control, na1, na0, len(y_treat), n1, n0, BALANCE_TYPE,
                alpha=LEVELS[0] - BETA, tol=1e-2, output_flag=0)
            obs_L, heuristic_p = float(obs_L), float(heuristic_p)
            normal_p = normal_p_value(obs_L, na0 + na1, n1, n0)
        rows.append(dict(direction=direction, na1=na1, na0=na0, na=na0 + na1, n1=n1, n0=n0, step1_p=float(p1),
                         step1_kept=kept, step2_obs_L=obs_L, step2_heuristic_p=heuristic_p, step2_normal_p=normal_p))
    return rows


def step3(Y, D, R, direction, kept, level, n_jobs, na_jobs, log_dir):
    """Step 3 under one direction at test level `level` (the bound test runs at level - BETA)."""
    if kept.empty:                        # Step 1 rules out every na1: the data reject this direction
        return dict(direction=direction, level=level, reject=True, p_value=None, n_na=0, seconds=0.0)
    if (kept.na1 == 0).any():             # na1 = 0 is kept: non-rejection (Step 2 already says so)
        return dict(direction=direction, level=level, reject=False, p_value=None, n_na=len(kept), seconds=0.0)
    y_treat, y_control, n1, n0 = direction_data(Y, D, R, direction)
    obs_L = {int(row.na): float(row.step2_obs_L) for row in kept.itertuples()}
    start = time.time()
    reject, p_value, _ = step3_upper_bound_p_value(
        y_treat, y_control, len(y_control), sorted(obs_L), n1, n0, BALANCE_TYPE, level - BETA, obs_L,
        nsim=N_DRAWS_STEP3, seed=SEED, n_jobs=n_jobs, na_jobs=na_jobs, log_dir=log_dir if na_jobs > 1 else None)
    return dict(direction=direction, level=level, reject=bool(reject), p_value=float(p_value), n_na=len(obs_L),
                seconds=time.time() - start)


def run_case(case, label, Y, D, R, out, n_jobs=2, na_jobs=1, skip_step3=False):
    """All tests for one outcome. Y: outcomes (any value where R = 0), D: treatment, R: reporting indicator."""
    Y, D, R = np.asarray(Y, float), np.asarray(D, int), np.asarray(R, int)
    Y = np.where(R == 1, Y, 0.0)
    os.makedirs(os.path.join(out, 'ri'), exist_ok=True)
    stem = os.path.join(out, 'ri', case)
    start = time.time()
    print('=== %s (%s): n = %d, treated = %d, reporting rates %.3f (treated) / %.3f (control) ==='
          % (label, case, len(D), D.sum(), R[D == 1].mean(), R[D == 0].mean()), flush=True)

    # Steps 1-2 for every na1, both directions
    if os.path.exists(stem + '_diagnostics.csv'):
        diagnostics = pd.read_csv(stem + '_diagnostics.csv')
        print('Steps 1-2: reusing %s_diagnostics.csv' % stem, flush=True)
    else:
        diagnostics = pd.DataFrame(sum((steps_1_and_2(Y, D, R, direction) for direction in DIRECTIONS), []))
        diagnostics.to_csv(stem + '_diagnostics.csv', index=False)
        print('Steps 1-2 done in %.0f s' % (time.time() - start), flush=True)
    kept = {direction: diagnostics[diagnostics.step1_kept & (diagnostics.direction == direction)]
            for direction in DIRECTIONS}
    # worst case over the kept na1 of a direction; 0 if the data reject the direction
    heuristic_p = {d: (float(k.step2_heuristic_p.max()) if len(k) else 0.0) for d, k in kept.items()}
    normal_p_dir = {d: (float(k.step2_normal_p.max()) if len(k) else 0.0) for d, k in kept.items()}
    heuristic_p_lower = min(1.0, max(heuristic_p.values()) + BETA)
    normal_p = min(1.0, max(normal_p_dir.values()) + BETA)
    for direction in DIRECTIONS:
        k = kept[direction]
        print('  %s: %d na1 kept%s; heuristic p = %.4f, normal p = %.4f'
              % (direction, len(k), ' (%d..%d)' % (k.na1.min(), k.na1.max()) if len(k) else '',
                 heuristic_p[direction], normal_p_dir[direction]), flush=True)
    print('  heuristic lower bound on the p-value = %.4f ; normal-based p-value = %.4f'
          % (heuristic_p_lower, normal_p), flush=True)

    result = dict(case=case, label=label, n=len(D), n_treated=int(D.sum()),
                  report_rate_treated=float(R[D == 1].mean()), report_rate_control=float(R[D == 0].mean()),
                  balance_type=BALANCE_TYPE, beta=BETA, n_draws_pretest=N_DRAWS_PRETEST,
                  n_draws_step3=N_DRAWS_STEP3, n_jobs=n_jobs, na_jobs=na_jobs,
                  n_na1_kept_ge=len(kept['r1>=r0']), n_na1_kept_le=len(kept['r1<=r0']),
                  heuristic_p_ge=heuristic_p['r1>=r0'], heuristic_p_le=heuristic_p['r1<=r0'],
                  heuristic_p_lower=heuristic_p_lower,
                  normal_p_ge=normal_p_dir['r1>=r0'], normal_p_le=normal_p_dir['r1<=r0'], normal_p=normal_p)

    # Step-3 runs on disk at any level (those of p_value_search included). Per direction the decision is
    # monotone in the level: a rejection carries over to higher levels, a non-rejection to lower levels.
    known = {direction: {} for direction in DIRECTIONS}
    for path in glob.glob(glob.escape(stem) + '_step3_level_*.json'):
        run = json.load(open(path))
        known[run['direction']][int(round(1000 * run['level']))] = run

    def implied_run(direction, level):
        """A run on disk at another level that decides `direction` at `level`, or None."""
        m = int(round(1000 * level))
        for other, run in sorted(known[direction].items()):
            if (run['reject'] and other <= m) or (not run['reject'] and other >= m):
                return run
        return None

    # Randomization test, lowest level first
    rejected_below, step3_seconds = False, 0.0
    for level in LEVELS:
        tag = '%02d' % round(100 * level)
        result['heuristic_reject_' + tag] = bool(heuristic_p_lower <= level)
        result['normal_reject_' + tag] = bool(normal_p <= level)
        how, runs = None, []
        if heuristic_p_lower > level:
            ri_reject, how = False, 'heuristic lower bound above the level'
        elif rejected_below:
            ri_reject, how = True, 'rejected at a lower level'
        elif skip_step3:
            ri_reject, how = None, 'Step 3 skipped'
        else:
            # the direction with the larger heuristic p-value first; stop at the first non-rejection
            for direction in sorted(DIRECTIONS, key=lambda d: -heuristic_p[d]):
                name = 'step3_level_%s_%s' % (tag, 'ge' if direction == 'r1>=r0' else 'le')
                path = '%s_%s.json' % (stem, name)
                if os.path.exists(path):
                    run = json.load(open(path))
                elif implied_run(direction, level) is not None:
                    run = dict(implied_run(direction, level))
                    run['note'] = 'decision at level %.3f implied by the Step-3 run at level %.3f' % (level, run['level'])
                    run['seconds'] = 0.0            # its time belongs to the level it was run at
                else:
                    print('  Step 3 at level %.2f, %s: %d na, %d at a time x %d cores'
                          % (level, direction, len(kept[direction]), na_jobs, n_jobs), flush=True)
                    run = step3(Y, D, R, direction, kept[direction], level, n_jobs, na_jobs,
                                os.path.join(out, 'logs', case, name))
                    with open(path, 'w') as f:
                        json.dump(run, f)
                print('  Step 3 at level %.2f, %s: %s (%.0f s)' % (level, direction,
                      'reject' if run['reject'] else 'fail to reject', run['seconds']), flush=True)
                runs.append(run)
                step3_seconds += run['seconds']
                if not run['reject']:
                    break
            ri_reject, how = all(run['reject'] for run in runs), 'Step 3'
        rejected_below = rejected_below or ri_reject is True
        result['ri_reject_' + tag] = ri_reject
        result['ri_decided_by_' + tag] = how
        result['step3_' + tag] = runs
        print('  level %.2f: randomization test %s (%s); heuristic %s; normal-based %s'
              % (level, {True: 'rejects', False: 'fails to reject', None: 'undecided'}[ri_reject], how,
                 'rejects' if result['heuristic_reject_' + tag] else 'fails to reject',
                 'rejects' if result['normal_reject_' + tag] else 'fails to reject'), flush=True)

    result['step3_seconds'] = step3_seconds
    result['seconds'] = time.time() - start
    if not skip_step3:
        with open(stem + '.json', 'w') as f:
            json.dump(result, f, indent=1)
        print('-> %s.json' % stem, flush=True)
    return result


def p_value_search(case, label, Y, D, R, out, grid=0.01, n_jobs=2, na_jobs=1):
    """Smallest level on the grid {grid, 2 grid, ..., 1} at which the randomization test rejects.

    The test rejects at a level iff Step 3 (at level - BETA) rejects under both directions. Per direction the
    decision is monotone in the level, so a rejection carries over to every higher level and a non-rejection to
    every lower level; a direction whose heuristic p-value + BETA exceeds the level cannot reject. Step 3 is
    run only where these rules do not decide. Search: doubling steps upward from the heuristic lower bound
    until a level rejects, then bisection. Levels are handled in thousandths (integers).

    Result (also written to ri/<case>_pvalue_grid_<ggg>.json):
        ri_p_upper          smallest grid level at which the test rejects (None if it never rejects)
        ri_p_nonreject      largest grid level below it at which the test does not reject (0 if none)
    so the test rejects at level a (on the grid) iff a >= ri_p_upper.
    """
    Y, D, R = np.asarray(Y, float), np.asarray(D, int), np.asarray(R, int)
    Y = np.where(R == 1, Y, 0.0)
    os.makedirs(os.path.join(out, 'ri'), exist_ok=True)
    stem = os.path.join(out, 'ri', case)
    start = time.time()
    step = int(round(1000 * grid))
    assert step >= 1 and abs(1000 * grid - step) < 1e-9, 'the grid must be a multiple of 0.001'
    print('=== %s (%s): p-value search on the %.3f grid ===' % (label, case, grid), flush=True)

    if os.path.exists(stem + '_diagnostics.csv'):
        diagnostics = pd.read_csv(stem + '_diagnostics.csv')
    else:
        diagnostics = pd.DataFrame(sum((steps_1_and_2(Y, D, R, direction) for direction in DIRECTIONS), []))
        diagnostics.to_csv(stem + '_diagnostics.csv', index=False)
        print('Steps 1-2 done in %.0f s' % (time.time() - start), flush=True)
    kept = {direction: diagnostics[diagnostics.step1_kept & (diagnostics.direction == direction)]
            for direction in DIRECTIONS}
    heuristic_p = {d: (float(k.step2_heuristic_p.max()) if len(k) else 0.0) for d, k in kept.items()}
    heuristic_p_lower = min(1.0, max(heuristic_p.values()) + BETA)
    print('  heuristic lower bound on the p-value = %.4f' % heuristic_p_lower, flush=True)

    # Step-3 runs already on disk (any level, including those of run_case): {direction: {level in 1/1000: run}}
    known = {direction: {} for direction in DIRECTIONS}
    for path in glob.glob(glob.escape(stem) + '_step3_level_*.json'):
        run = json.load(open(path))
        known[run['direction']][int(round(1000 * run['level']))] = run
    runs_used = []

    def direction_rejects(direction, m, run_step3):
        """Decision of one direction at level m / 1000; None if it needs a Step-3 run and run_step3 is False."""
        if kept[direction].empty:
            return True
        if (kept[direction].na1 == 0).any() or 1000 * (heuristic_p[direction] + BETA) > m + 1e-9:
            return False
        if any(run['reject'] for level, run in known[direction].items() if level <= m):
            return True
        if any(not run['reject'] for level, run in known[direction].items() if level >= m):
            return False
        if not run_step3:
            return None
        suffix = 'ge' if direction == 'r1>=r0' else 'le'
        name = 'step3_level_%03d_%s' % (m, suffix)
        print('  Step 3 at level %.3f, %s: %d na, %d at a time x %d cores'
              % (m / 1000, direction, len(kept[direction]), na_jobs, n_jobs), flush=True)
        run = step3(Y, D, R, direction, kept[direction], m / 1000, n_jobs, na_jobs,
                    os.path.join(out, 'logs', case, name))
        with open('%s_%s.json' % (stem, name), 'w') as f:
            json.dump(run, f)
        known[direction][m] = run
        runs_used.append(run)
        print('  Step 3 at level %.3f, %s: %s (%.0f s)'
              % (m / 1000, direction, 'reject' if run['reject'] else 'fail to reject', run['seconds']), flush=True)
        return run['reject']

    def rejects(k, run_step3=True):
        """Decision of the test at grid level k * grid: the direction with the larger heuristic p-value first."""
        decisions = []
        for direction in sorted(DIRECTIONS, key=lambda d: -heuristic_p[d]):
            decisions.append(direction_rejects(direction, k * step, run_step3))
            if decisions[-1] is False:
                return False
        return None if None in decisions else True

    k_max = 1000 // step
    # lowest grid level at which a rejection is possible: at or above the heuristic bound, and above BETA
    k_min = max(int(np.ceil(1000 * heuristic_p_lower / step - 1e-9)), int(round(1000 * BETA)) // step + 1)
    lo, hi = k_min - 1, None              # lo: highest level known not to reject; hi: lowest known to reject
    for k in range(k_min, k_max + 1):     # what the runs on disk already decide
        decision = rejects(k, run_step3=False)
        if decision is False:
            lo = k
        elif decision is True and hi is None:
            hi = k
    print('  start: no rejection up to %.3f, %s' % (lo * step / 1000, 'rejection at %.3f' % (hi * step / 1000)
                                                     if hi is not None else 'no rejecting level known'), flush=True)
    jump = 1
    while hi is None and lo < k_max:      # doubling steps upward until a level rejects
        k = min(lo + jump, k_max)
        if rejects(k):
            hi = k
        else:
            lo, jump = k, 2 * jump
    while hi is not None and hi - lo > 1:     # bisection
        k = (lo + hi) // 2
        if rejects(k):
            hi = k
        else:
            lo = k

    result = dict(case=case, label=label, grid=grid, beta=BETA, balance_type=BALANCE_TYPE,
                  n_draws_step3=N_DRAWS_STEP3, n_jobs=n_jobs, na_jobs=na_jobs,
                  heuristic_p_lower=heuristic_p_lower,
                  ri_p_upper=hi * step / 1000 if hi is not None else None,
                  ri_p_nonreject=lo * step / 1000,
                  nonreject_decided_by='heuristic lower bound' if lo == k_min - 1 else 'Step 3',
                  step3_runs=runs_used, step3_seconds=sum(run['seconds'] for run in runs_used),
                  seconds=time.time() - start)
    with open('%s_pvalue_grid_%03d.json' % (stem, step), 'w') as f:
        json.dump(result, f, indent=1)
    print('  p-value in (%.3f, %s]: lower bound %.4f, the test rejects at %s and above'
          % (result['ri_p_nonreject'], '%.3f' % result['ri_p_upper'] if hi is not None else '1',
             heuristic_p_lower, 'level %.3f' % result['ri_p_upper'] if hi is not None else 'no level'), flush=True)
    print('-> %s_pvalue_grid_%03d.json (%d new Step-3 runs, %.0f s)'
          % (stem, step, len(runs_used), result['seconds']), flush=True)
    return result


def collect(cases, out, table_path):
    """One row per finished outcome -> CSV at table_path (Step-3 details are dropped)."""
    rows = []
    for case in cases:
        path = os.path.join(out, 'ri', case + '.json')
        if os.path.exists(path):
            result = json.load(open(path))
            rows.append({key: value for key, value in result.items() if not key.startswith('step3_0')
                         and not key.startswith('step3_1')})
            for path in sorted(glob.glob(glob.escape(os.path.join(out, 'ri', case)) + '_pvalue_grid_*.json')):
                search = json.load(open(path))        # p_value_search; the finest grid wins
                rows[-1].update(ri_p_grid=search['grid'], ri_p_upper=search['ri_p_upper'],
                                ri_p_nonreject=search['ri_p_nonreject'])
        else:
            print('not finished:', case)
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    table.to_csv(table_path, index=False, float_format='%.6f')
    if len(table):
        show = ['label', 'heuristic_p_lower', 'normal_p'] + [c for c in table if '_reject_' in c] + ['seconds']
        print(table[show].to_string(index=False))
    print('%d of %d outcomes ->' % (len(table), len(cases)), table_path)
    return table
