"""Step 3 of one outcome at one level and direction for ONE number of always-reporters (na), with the
Block-3 integer programs of that na solved in parallel and saved one by one.

Why (Dec 2026). In the p-value search (ri_application.p_value_search) a level is run with 10 na at a time,
and each na solves its 50-60 Block-3 subproblems one after another. For the FPPR outcomes a few na need 5-20
hours per subproblem, so a level would take weeks, and nothing is saved before the whole level is done.
The subproblems of an na are independent (its p-value is the maximum over them), so here they run `workers`
at a time, and every finished subproblem is written to disk: a job that hits its time limit is simply
resubmitted and goes on where it stopped.

The problem solved is exactly the one of the p-value search: same data, same Step-1/2 results
(ri/<case>_diagnostics.csv), same re-randomization draws (they are generated for all na in the order of the
search, then the one na is picked), same solver settings.

Files under <out>/ri/<case>_step3_level_<aaa>_<ge|le>_na/ :
    na_<na>_inputs.pkl         inputs of Block 3 (after Blocks 1-2)
    na_<na>_sub_<k>.json       one finished subproblem: interval, p-value bound, seconds, where it comes from
    na_<na>_sub_<k>.claim      subproblem k is being solved by the job named in the file
    na_<na>_grid.json          number of subproblems of the na (for `level_status`)
    na_<na>.json               the result for this na: reject, p_value (written when the na is decided)
    level_failed.json          written by the first na that fails to reject: the level is then decided (the
                               test rejects at a level only if every na rejects), and every job of the level
                               leaves, whatever its na. The same holds once the Step-3 file of the level
                               (ri/<case>_step3_level_<aaa>_<ge|le>.json) exists.
Several jobs may be started for the same na: they share the work through the claim files.
With `workers` = 1 and one small job per grid cell (a job array of 2-core tasks), every cell of the na has its
own job. RI_ONE_NA_EXIT_WHEN_IDLE=1 makes a job leave as soon as every unsolved cell is claimed by another
job, so that no cores are held idle (a cell whose job dies then needs a resubmission).
Cells that need more than the 24 h of a day job (added 2026-12-21). A solve cannot be saved and resumed, so
such a cell is listed in na_<na>_reserved.json (the ordinary tasks then leave it alone) and is given
  * one job of its own with a long time limit and more threads (`cell` = k), and/or
  * `pieces` jobs (`cell` = k, `pieces` = P): the interval of the cell is cut into P equal pieces, each piece
    is the same integer program on its narrower interval, saved as na_<na>_sub_<k>_piece_<j>of<P>.json, and
    the cell's bound is the maximum over its pieces (the pieces tile the cell, so this is a valid bound for
    the cell, and it is never larger than the bound of the undivided cell).
Whichever finishes first writes na_<na>_sub_<k>.json; the other jobs of the cell then leave.
Subproblems already solved by the p-value search job are taken from its log of this na
(<out>/logs/<case>/step3_level_<aaa>_<ge|le>/na_<na>.log) when their intervals coincide.

Used through the run_one_na.py of an application folder.
"""
import glob
import json
import os
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import ri_application as app
import RI_attrition.A_master_continuous_Step3_upper_bound_p_value as step3


CLAIM_TOUCH = 300      # seconds between two touches of a job's claim files
CLAIM_STALE = 1500     # a claim not touched for this long is taken over


class _InputsReady(Exception):
    """Raised to leave the package's Step-3 driver once the inputs of the one na are built."""


def block3_inputs(Y, D, R, direction, kept, level, na, workers):
    """Blocks 1-2 for `na`, with the draws of the full run. Returns dict(dataset, mc, tol)."""
    found = {}

    def only_one_na(na_grid, mc_list, dataset, tol, output_flag, time_limit, total_time_limit, n_jobs,
                    na_jobs, log_dir):
        mc = mc_list[na_grid.index(na)]
        step3.step3_block1_raw_bounds(na, dataset, mc)
        step3.step3_block2_refine_upper_bounds(
            na, dataset, mc, tol, output_flag, time_limit=time_limit, total_time_limit=total_time_limit,
            n_jobs=2 * workers, early_exit=os.environ.get('RI_BLOCK2_EARLY_EXIT', '0') == '1')
        found.update(dataset=dataset, mc=mc, tol=tol)
        raise _InputsReady

    package_driver = step3._step3_na_parallel
    step3._step3_na_parallel = only_one_na
    try:
        app.step3(Y, D, R, direction, kept, level, n_jobs=2, na_jobs=2, log_dir=None)   # na_jobs > 1: our driver
    except _InputsReady:
        return found
    finally:
        step3._step3_na_parallel = package_driver
    raise SystemExit('Step 3 was not reached (no na kept, or na1 = 0 kept)')


def import_from_search_log(log, na, t_grid, folder):
    """Subproblems the p-value search job already solved for this na -> na_<na>_sub_<k>.json (if not there)."""
    if not os.path.exists(log):
        return 0
    text = open(log).read()
    seconds = {int(k): float(s) for k, s in re.findall(r'na=%d Block 3 subproblem (\d+): ([\d.]+)s' % na, text)}
    n = 0
    for k, lower, upper, p in re.findall(r'\[p_sub\] na=%d i=(\d+)/\d+ t=\[([\d.]+),([\d.]+)\] p_val=([\d.]+)' % na, text):
        k = int(k)
        path = os.path.join(folder, 'na_%d_sub_%d.json' % (na, k))
        if os.path.exists(path) or k >= len(t_grid) - 1:
            continue
        if abs(float(lower) - t_grid[k]) > 1e-4 or abs(float(upper) - t_grid[k + 1]) > 1e-4:
            print('  log subproblem %d has another interval [%s,%s]: not used' % (k, lower, upper), flush=True)
            continue
        json.dump(dict(na=na, subproblem=k, t_lower=float(t_grid[k]), t_upper=float(t_grid[k + 1]),
                       p_value=float(p), seconds=seconds.get(k), source=log), open(path, 'w'))
        n += 1
    return n


def run_one_na(case, Y, D, R, out, level, direction, na, workers, cell=None, pieces=0):
    """Decide one na at one level and direction. Returns the result dict (also written to na_<na>.json).
    With `cell`, work on that one grid cell only: whole (pieces <= 1) or cut into `pieces` pieces."""
    Y, D, R = np.asarray(Y, float), np.asarray(D, int), np.asarray(R, int)
    Y = np.where(R == 1, Y, 0.0)
    suffix = 'ge' if direction == 'r1>=r0' else 'le'
    name = '%s_step3_level_%03d_%s' % (case, round(1000 * level), suffix)
    folder = os.path.join(out, 'ri', name + '_na')
    os.makedirs(folder, exist_ok=True)
    result_path = os.path.join(folder, 'na_%d.json' % na)
    if os.path.exists(result_path):
        print('already decided:', result_path, flush=True)
        return json.load(open(result_path))
    level_marks = [os.path.join(folder, 'level_failed.json'), os.path.join(out, 'ri', name + '.json')]

    def level_decided():
        return any(os.path.exists(mark) for mark in level_marks)

    if level_decided():
        print('the level is already decided: nothing to do', flush=True)
        return None
    alpha = level - app.BETA
    print('=== %s, level %.3f (bound test at %.3f), %s, na=%d, %d subproblems at a time ==='
          % (case, level, alpha, direction, na, workers), flush=True)

    job = os.environ.get('SLURM_JOB_ID', 'pid%d' % os.getpid())

    def take(claim_path):
        """Claim a piece of work (atomic). False if another live job holds it. A claim not touched for
        CLAIM_STALE seconds, or left by this very job before it was requeued, is taken over."""
        try:
            fresh = time.time() - os.path.getmtime(claim_path) < CLAIM_STALE
            if fresh and open(claim_path).read() != job:
                return False
            os.remove(claim_path)
        except OSError:
            pass
        try:
            os.close(os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        open(claim_path, 'w').write(job)
        return True

    # Blocks 1-2 are done by one job of the na; the others wait for its file.
    inputs_path = os.path.join(folder, 'na_%d_inputs.pkl' % na)
    while not os.path.exists(inputs_path):
        if os.path.exists(result_path):
            print('decided by another job:', result_path, flush=True)
            return json.load(open(result_path))
        if level_decided():
            print('the level was decided by another na: leaving', flush=True)
            return None
        if not take(inputs_path + '.claim'):
            time.sleep(20)
            continue
        building = threading.Event()

        def keep_inputs_claim_alive():
            while not building.wait(CLAIM_TOUCH):
                try:
                    os.utime(inputs_path + '.claim')
                except OSError:
                    pass
        threading.Thread(target=keep_inputs_claim_alive, daemon=True).start()
        diagnostics = pd.read_csv(os.path.join(out, 'ri', case + '_diagnostics.csv'))
        kept = diagnostics[diagnostics.step1_kept & (diagnostics.direction == direction)]
        start = time.time()
        inputs = block3_inputs(Y, D, R, direction, kept, level, na, workers)
        with open(inputs_path + '.tmp', 'wb') as f:
            pickle.dump(inputs, f)
        os.replace(inputs_path + '.tmp', inputs_path)
        building.set()
        os.remove(inputs_path + '.claim')
        print('Blocks 1-2 done in %.0f s' % (time.time() - start), flush=True)
    inputs = pickle.load(open(inputs_path, 'rb'))
    dataset, mc, tol = inputs['dataset'], inputs['mc'], inputs['tol']
    assert abs(dataset['alpha'] - alpha) < 1e-12
    obs_L, grid_max = mc['L'] + tol, mc['grid_max']

    def finish(reject, p_value, note):
        result = dict(case=case, level=level, direction=direction, na=na, reject=bool(reject),
                      p_value=float(p_value), obs_L=obs_L, grid_max=grid_max, note=note)
        json.dump(result, open(result_path, 'w'))
        if not reject and not level_decided():         # one na that fails to reject decides the level
            json.dump(result, open(level_marks[0], 'w'))
        print('na=%d: %s, worst-case p-value=%.4f (%s) -> %s'
              % (na, 'reject' if reject else 'FAIL to reject', p_value, note, result_path), flush=True)
        return result

    if grid_max < obs_L:
        return finish(True, 0.0, 'worst-case quantile below the observed statistic')
    t_grid = step3._piecewise_t_grid(obs_L, grid_max)
    n_sub = len(t_grid) - 1
    if not os.path.exists(os.path.join(folder, 'na_%d_grid.json' % na)):
        json.dump(dict(na=na, n_sub=n_sub, obs_L=obs_L, grid_max=grid_max),
                  open(os.path.join(folder, 'na_%d_grid.json' % na), 'w'))
    log = os.path.join(out, 'logs', case, name[len(case) + 1:], 'na_%d.log' % na)
    imported = import_from_search_log(log, na, t_grid, folder)

    def solved():
        return {json.load(open(f))['subproblem']: json.load(open(f))
                for f in glob.glob(os.path.join(folder, 'na_%d_sub_*.json' % na)) if '_piece_' not in f}

    done = solved()
    print('grid [obs_L=%.4f -> grid_max=%.4f]: %d subproblems, %d already solved (%d taken from the search log)'
          % (obs_L, grid_max, n_sub, len(done), imported), flush=True)
    failed = [s for s in done.values() if s['p_value'] > alpha]
    if failed:
        return finish(False, max(s['p_value'] for s in failed), 'subproblem %d' % failed[0]['subproblem'])

    # Several jobs may work on the same na. A job claims a subproblem before solving it (claim file, created
    # atomically and touched every few minutes); the others leave claimed subproblems alone. A claim that has
    # not been touched for CLAIM_STALE seconds belongs to a job that died and is taken over.
    mine = set()

    def paths(k):
        stem = os.path.join(folder, 'na_%d_sub_%d' % (na, k))
        return stem + '.json', stem + '.claim'

    reserved_path = os.path.join(folder, 'na_%d_reserved.json' % na)
    reserved = set(json.load(open(reserved_path))) if os.path.exists(reserved_path) else set()

    def claim(k):
        result, claim_path = paths(k)
        if k in reserved:                              # this cell has jobs of its own (see the docstring)
            return False
        if os.path.exists(result) or k in mine or not take(claim_path):
            return False
        mine.add(k)
        return True

    def keep_claims_alive():
        while True:
            time.sleep(CLAIM_TOUCH)
            for k in list(mine):
                try:
                    os.utime(paths(k)[1])
                except OSError:
                    pass
    threading.Thread(target=keep_claims_alive, daemon=True).start()

    def save(path, record):
        for attempt in range(120):                     # a solved cell is hours of work: wait out a full or
            try:                                       # unreachable file system (up to two hours) before failing
                json.dump(record, open(path + '.tmp', 'w'))
                os.replace(path + '.tmp', path)
                return
            except OSError as err:
                print('    could not write %s (%s), retrying' % (path, err), flush=True)
                if attempt == 119:
                    raise
                time.sleep(60)

    if cell is not None:
        result = paths(cell)[0]
        lo, hi = float(t_grid[cell]), float(t_grid[cell + 1])
        writing = threading.Event()
        held = set()                                   # claim files of the pieces this job is solving

        def watch():
            # A solve cannot be interrupted: leave the job when the cell or the na is decided elsewhere.
            while True:
                if not writing.is_set() and (os.path.exists(result) or os.path.exists(result_path)
                                             or level_decided()):
                    print('cell %d, its na or the level decided by another job: leaving' % cell, flush=True)
                    os._exit(0)
                for c in list(held):
                    try:
                        os.utime(c)
                    except OSError:
                        pass
                time.sleep(60)
        if os.path.exists(result):
            print('cell %d already solved' % cell, flush=True)
            return None
        threading.Thread(target=watch, daemon=True).start()
        threads = step3._solver_threads()
        # formulation variant of the solve (order constraints on tied outcomes, see the package), if any
        variant = ''.join(', %s=%s' % (key, os.environ[key]) for key in ('RI_TIE_BREAK', 'RI_TIE_BREAK_LAZY')
                          if os.environ.get(key, '0') != '0')
        if pieces <= 1:
            print('cell %d t=[%.4f,%.4f], whole, %s threads%s' % (cell, lo, hi, threads, variant), flush=True)
            start = time.perf_counter()
            # RI_GUROBI_LOGFILE: the solver log of this solve, written line by line (needs the output flag)
            p = step3._block3_inner(na, lo, hi, dataset, mc, 1 if os.environ.get('RI_GUROBI_LOGFILE') else 0,
                                    threads=threads, sub_idx=cell, n_sub=n_sub)
            sub = dict(na=na, subproblem=cell, t_lower=lo, t_upper=hi, p_value=float(p),
                       seconds=time.perf_counter() - start,
                       source='step3_one_na whole-cell job %s, %s threads%s' % (job, threads, variant))
        else:
            edges = np.linspace(lo, hi, pieces + 1)
            stem = os.path.join(folder, 'na_%d_sub_%d_piece_%%dof%d' % (na, cell, pieces))
            while True:
                parts = {j: json.load(open(stem % j + '.json')) for j in range(pieces)
                         if os.path.exists(stem % j + '.json')}
                above = [q for q in parts.values() if q['p_value'] > alpha]
                if above or len(parts) == pieces:
                    break
                todo = [j for j in range(pieces) if j not in parts and take(stem % j + '.claim')]
                if not todo:
                    print('every unsolved piece of cell %d is claimed by another job: leaving' % cell, flush=True)
                    os._exit(0)
                for j in todo[1:]:                     # one piece at a time
                    os.remove(stem % j + '.claim')
                j = todo[0]
                held.add(stem % j + '.claim')
                print('cell %d piece %d/%d t=[%.4f,%.4f]' % (cell, j, pieces, edges[j], edges[j + 1]), flush=True)
                start = time.perf_counter()
                p = step3._block3_inner(na, float(edges[j]), float(edges[j + 1]), dataset, mc, 0, threads=threads,
                                        sub_idx=cell, n_sub=n_sub)
                save(stem % j + '.json', dict(na=na, subproblem=cell, piece=j, pieces=pieces,
                                              t_lower=float(edges[j]), t_upper=float(edges[j + 1]),
                                              p_value=float(p), seconds=time.perf_counter() - start,
                                              source='step3_one_na piece job ' + job))
                held.discard(stem % j + '.claim')
                os.remove(stem % j + '.claim')
                print('  piece %d: p=%.4f, %.0f s' % (j, p, time.perf_counter() - start), flush=True)
            sub = dict(na=na, subproblem=cell, t_lower=lo, t_upper=hi,
                       p_value=max(q['p_value'] for q in parts.values()),
                       seconds=sum(q['seconds'] for q in parts.values()),
                       source='maximum over %d of %d pieces (step3_one_na)' % (len(parts), pieces))
        writing.set()
        if not os.path.exists(result):
            save(result, sub)
        print('  subproblem %d t=[%.4f,%.4f]: p=%.4f, %.0f s' % (cell, lo, hi, sub['p_value'], sub['seconds']),
              flush=True)
        done = solved()
        failed = [x for x in done.values() if x['p_value'] > alpha]
        if failed and not os.path.exists(result_path):
            finish(False, max(x['p_value'] for x in failed), 'subproblem %d' % failed[0]['subproblem'])
        elif len(done) == n_sub and not os.path.exists(result_path):
            finish(True, max(x['p_value'] for x in done.values()), 'all %d subproblems' % n_sub)
        os._exit(0)

    variant = ''.join(', %s=%s' % (key, os.environ[key]) for key in ('RI_TIE_BREAK', 'RI_TIE_BREAK_LAZY')
                      if os.environ.get(key, '0') != '0')
    saving = threading.Lock()

    def leave_when_decided_elsewhere():
        # A solve cannot be interrupted. Leave the job when the level or the na is decided by another job, or
        # when every cell this job is solving has been solved by another one (a job of its own for that cell).
        while True:
            time.sleep(60)
            with saving:
                solved_elsewhere = mine and all(os.path.exists(paths(k)[0]) for k in list(mine))
                if level_decided() or os.path.exists(result_path) or solved_elsewhere:
                    print('decided or solved by another job: leaving', flush=True)
                    os._exit(0)
    threading.Thread(target=leave_when_decided_elsewhere, daemon=True).start()

    def solve(k):
        if not claim(k):
            return None
        start = time.perf_counter()
        p = step3._block3_inner(na, t_grid[k], t_grid[k + 1], dataset, mc, 0, threads=step3._solver_threads(),
                                sub_idx=k, n_sub=n_sub)
        sub = dict(na=na, subproblem=k, t_lower=float(t_grid[k]), t_upper=float(t_grid[k + 1]),
                   p_value=float(p), seconds=time.perf_counter() - start,
                   source='step3_one_na job %s%s' % (job, variant))
        result, claim_path = paths(k)
        with saving:
            if not os.path.exists(result):             # else: solved meanwhile by a job of the cell's own
                save(result, sub)
            mine.discard(k)
        try:
            os.remove(claim_path)
        except OSError:
            pass
        return sub

    while True:
        if os.path.exists(result_path):                # another job decided the na
            print('decided by another job:', result_path, flush=True)
            os._exit(0)
        done = solved()
        failed = [sub for sub in done.values() if sub['p_value'] > alpha]
        if failed:
            finish(False, max(sub['p_value'] for sub in failed), 'subproblem %d' % failed[0]['subproblem'])
            os._exit(0)
        if len(done) == n_sub:
            return finish(True, max(sub['p_value'] for sub in done.values()), 'all %d subproblems' % n_sub)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(solve, k) for k in range(n_sub) if k not in done]
            n_solved = 0
            for future in as_completed(futures):
                sub = future.result()
                if sub is None:                        # solved or claimed by another job
                    continue
                n_solved += 1
                print('  subproblem %d t=[%.4f,%.4f]: p=%.4f, %.0f s (%d/%d solved)'
                      % (sub['subproblem'], sub['t_lower'], sub['t_upper'], sub['p_value'], sub['seconds'],
                         len(solved()), n_sub), flush=True)
                if sub['p_value'] > alpha:
                    # One cell above the level decides the na. The other solves cannot be interrupted: leave.
                    finish(False, sub['p_value'], 'subproblem %d' % sub['subproblem'])
                    os._exit(0)
        if n_solved == 0:                              # the rest is claimed by other jobs
            if os.environ.get('RI_ONE_NA_EXIT_WHEN_IDLE', '0') == '1':
                print('every unsolved subproblem is claimed by another job: leaving', flush=True)
                os._exit(0)
            time.sleep(CLAIM_TOUCH)                    # wait for them


def level_status(case, out, level, direction, write=False):
    """Where one level and direction stands, na by na (printed). With `write`, and once the level is decided
    (one na fails to reject, or all reject), the Step-3 file of the p-value search is written:
    ri/<case>_step3_level_<aaa>_<ge|le>.json, so that `run_ri.py <case> --pvalue-grid` uses it."""
    suffix = 'ge' if direction == 'r1>=r0' else 'le'
    name = '%s_step3_level_%03d_%s' % (case, round(1000 * level), suffix)
    folder = os.path.join(out, 'ri', name + '_na')
    diagnostics = pd.read_csv(os.path.join(out, 'ri', case + '_diagnostics.csv'))
    kept = diagnostics[diagnostics.step1_kept & (diagnostics.direction == direction)]
    rows = []
    for na in sorted(int(x) for x in kept.na):
        row = dict(na=na, state='not started', reject=None, p_value=np.nan, cells=np.nan, solved=0, running=0,
                   max_solved_p=np.nan, cpu_hours=0.0)
        subs = [json.load(open(f)) for f in glob.glob(os.path.join(folder, 'na_%d_sub_*.json' % na))
                if '_piece_' not in f]
        claims = [c for c in glob.glob(os.path.join(folder, 'na_%d_sub_*.claim' % na)) if '_piece_' not in c]
        row.update(solved=len(subs), running=sum(time.time() - os.path.getmtime(c) < CLAIM_STALE for c in claims),
                   cpu_hours=sum(sub['seconds'] or 0 for sub in subs) / 3600)
        if subs:
            row['max_solved_p'] = max(sub['p_value'] for sub in subs)
        if os.path.exists(os.path.join(folder, 'na_%d_grid.json' % na)):
            row.update(cells=json.load(open(os.path.join(folder, 'na_%d_grid.json' % na)))['n_sub'], state='open')
        elif os.path.exists(os.path.join(folder, 'na_%d_inputs.pkl.claim' % na)):
            row['state'] = 'Blocks 1-2'
        # Every cell of the na is solved but its result file is missing (the jobs that solved the last cells
        # each left before the others had saved theirs): with `write`, the result is written here, by the
        # same rule as in run_one_na (reject iff no cell is above level - beta).
        if write and row['cells'] == len(subs) and not os.path.exists(os.path.join(folder, 'na_%d.json' % na)):
            grid = json.load(open(os.path.join(folder, 'na_%d_grid.json' % na)))
            if {sub['subproblem'] for sub in subs} == set(range(grid['n_sub'])):
                p_max = max(sub['p_value'] for sub in subs)
                json.dump(dict(case=case, level=level, direction=direction, na=na,
                               reject=bool(p_max <= level - app.BETA), p_value=float(p_max), obs_L=grid['obs_L'],
                               grid_max=grid['grid_max'], note='all %d subproblems (combined by level_status)'
                               % grid['n_sub']), open(os.path.join(folder, 'na_%d.json' % na), 'w'))
        if os.path.exists(os.path.join(folder, 'na_%d.json' % na)):
            result = json.load(open(os.path.join(folder, 'na_%d.json' % na)))
            row.update(state='reject' if result['reject'] else 'FAIL', reject=result['reject'],
                       p_value=result['p_value'])
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.drop(columns='reject').to_string(index=False, float_format=lambda v: '%.4f' % v))
    n_reject, n_fail = int((table.reject == True).sum()), int((table.reject == False).sum())   # noqa: E712
    print('%s level %.3f %s: %d na, %d reject, %d fail to reject, %d open'
          % (case, level, direction, len(table), n_reject, n_fail, len(table) - n_reject - n_fail))
    decided = n_fail > 0 or n_reject == len(table)
    if decided:
        reject = n_fail == 0
        p_value = float(table.p_value[table.reject.notna()].max())
        print('level decided: %s (largest p-value %.4f)' % ('REJECT' if reject else 'fail to reject', p_value))
        if write:
            path = os.path.join(out, 'ri', name + '.json')
            json.dump(dict(direction=direction, level=level, reject=reject, p_value=p_value, n_na=len(table),
                           seconds=3600 * float(table.cpu_hours.sum()),
                           note='combined from step3_one_na runs (seconds = sum of Block-3 solve times)'),
                      open(path, 'w'))
            print('->', path)
    return table
