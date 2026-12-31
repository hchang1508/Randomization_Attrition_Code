"""Banerjee, Duflo & Sharma: driver of the p-value search of all 16 outcomes, with every Step-3 level run as
many jobs: one task per number of always-reporters (na), which solves the grid cells of that na a few at a
time and saves each one. All the tasks of a pass go in ONE job array (submit_manifest.sh): the cluster limits
the number of submissions per hour and asks for arrays.

What it does, every few minutes, for each outcome:
  1. Steps 1-2 missing (ri/<case>_diagnostics.csv)  -> submit submit_steps12.sh for the outcome.
  2. Ask the p-value search (ri_application.p_value_search, same rules: doubling steps upward from the
     heuristic lower bound, then bisection, on the 0.01 grid) which level and direction it needs next. The
     search itself is not changed: its Step-3 call is intercepted, and it reads the Step-3 files on disk.
  3. For that level and direction, look at every kept na (step3_one_na.level_status):
       - the level is decided (one na fails to reject, or all reject): write its Step-3 file
         ri/<case>_step3_level_<aaa>_<ge|le>.json and go back to 2;
       - otherwise give every undecided na a task (8 cores: Blocks 1-2, then 4 cells at a time on 2 threads
         each), and further tasks, up to TASKS_PER_NA, while it has many unsolved cells.
     A cell that a task has held for more than HARD_AFTER hours gets two jobs of its own with 8 threads, one
     with all order constraints in the model (tie) and one with lazy ones (lazy2); whichever finishes first
     decides the cell. If the cell is still open a day later it gets one 8-thread job on the week partition.
  4. The search needs nothing more: it has written ri/<case>_pvalue_grid_010.json. The decisions at 5% and 10%
     (ri/<case>.json, run_case) then follow from the Step-3 files on disk without a new run.
Nothing is ever cancelled: jobs of a decided level or na leave by themselves (step3_one_na.py).

Usage:  python search_driver.py            # loop until all outcomes are done (submit_driver.sh)
        python search_driver.py --once     # one pass
        python search_driver.py --dry      # one pass, print what would be submitted
        python search_driver.py --status   # where every outcome stands, no submission
State of the hard cells: $BDS_OUT/driver_state.json; manifests of the arrays: $BDS_OUT/manifests/.
Log lines go to stdout.
"""
import collections
import contextlib
import glob
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback

from run_ri import CASES, HERE, OUT, load_case        # run_ri puts Empirical_Applications on the path

import ri_application as app
from step3_one_na import CLAIM_STALE, level_status

GRID = 0.01               # grid of levels of the search
TASKS_PER_NA = 3          # tasks (8 cores, 4 cells at a time) that share the cells of one na
CELLS_PER_TASK = 8        # one more task for every this many unsolved cells of an na
MAX_QUEUED = 1500         # no new tasks while this many driver tasks are pending or running
MAX_SUBMISSIONS = 30      # sbatch calls per hour, far below the limit of the cluster
HARD_AFTER = 3.0          # hours a cell may be held by small tasks before it gets jobs of its own
WEEK_AFTER = 26.0         # hours after which a cell with jobs of its own also gets a week-partition job
PAUSE = 300               # seconds between two passes
STATE_PATH = os.path.join(OUT, 'driver_state.json')
MANIFESTS = os.path.join(OUT, 'manifests')
DRY = '--dry' in sys.argv or '--status' in sys.argv
QUIET = '--status' in sys.argv


def log(*parts):
    print(time.strftime('%m-%d %H:%M'), *parts, flush=True)


class _Needed(Exception):
    """Raised in place of a Step-3 run: the search needs this (direction, level in thousandths)."""


def next_needed(case_id):
    """(direction, level in thousandths) the search of this outcome needs next; None when it is finished
    (it has then written its result file)."""
    name, label, Y, D, R = load_case(case_id)

    def intercepted(Y_, D_, R_, direction, kept, level, n_jobs, na_jobs, log_dir):
        raise _Needed(direction, int(round(1000 * level)))

    package_step3, app.step3 = app.step3, intercepted
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            app.p_value_search(name, label, Y, D, R, OUT, grid=GRID, n_jobs=2, na_jobs=10)
        return None
    except _Needed as needed:
        return needed.args
    finally:
        app.step3 = package_step3


def queue_counts():
    """Pending or running tasks of this user: Counter over (case id, level in thousandths, 'ge'|'le', na,
    cell or '-'), from the manifests of the arrays (and from the job names of the first, one-job-per-na
    submissions of 2026-12-27), plus the plain count of every job name."""
    out = subprocess.run(['squeue', '-u', os.environ['USER'], '-h', '-r', '-o', '%j %K'], capture_output=True,
                         text=True, check=True).stdout
    tasks, names, manifests = collections.Counter(), collections.Counter(), {}
    for line in out.splitlines():
        job_name, index = (line.split() + ['N/A'])[:2]
        names[job_name] += 1
        old = re.match(r'b(\d+)_(\d{3})([gl])_(\d+)$', job_name)
        if old:
            tasks[(int(old.group(1)), int(old.group(2)), 'ge' if old.group(3) == 'g' else 'le', int(old.group(4)), '-')] += 1
        elif job_name.startswith('bm_') and index.isdigit():
            if job_name not in manifests:
                path = os.path.join(MANIFESTS, job_name + '.txt')
                manifests[job_name] = open(path).read().splitlines() if os.path.exists(path) else []
            if int(index) <= len(manifests[job_name]):
                case_id, level, suffix, na, cell = manifests[job_name][int(index) - 1].split()[:5]
                tasks[(int(case_id), int(round(1000 * float(level))), suffix, int(na), cell)] += 1
    return tasks, names


def submit_manifest(lines, week=False):
    """One job array for these manifest lines (see submit_manifest.sh)."""
    if not lines:
        return
    if DRY:
        if not QUIET:
            log('would submit one %sarray of %d tasks, e.g. %s' % ('week ' if week else '', len(lines), lines[0]))
        return
    recent = [t for t in SUBMITTED if time.time() - t < 3600]
    if len(recent) >= MAX_SUBMISSIONS:
        log('submission budget of this hour used up: %d tasks wait for the next pass' % len(lines))
        return
    os.makedirs(MANIFESTS, exist_ok=True)
    job_name = 'bm_%s%s' % (time.strftime('%m%d_%H%M%S'), '_w' if week else '')
    path = os.path.join(MANIFESTS, job_name + '.txt')
    open(path, 'w').write('\n'.join(lines) + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_')) or k == 'SLURM_CONF'}
    env.update(MANIFEST=path, SLURM_EXPORT_ENV='ALL')
    options = ['--partition=week', '--time=7-00:00:00'] if week else []
    done = subprocess.run(['sbatch', '--parsable', '--job-name=' + job_name, '--array=1-%d' % len(lines), *options,
                           'submit_manifest.sh'], env=env, cwd=HERE, capture_output=True, text=True)
    SUBMITTED.append(time.time())
    if done.returncode:
        os.remove(path)
        log('sbatch FAILED for %s (%d tasks): %s' % (job_name, len(lines), done.stderr.strip().splitlines()[-1:]))
    else:
        log('submitted %s: %d tasks -> job %s' % (job_name, len(lines), done.stdout.strip()))


SUBMITTED = []            # times of the sbatch calls of this process


def work_on_level(case_id, name, direction, m, tasks, state, budget, day_lines, week_lines):
    """One level and direction of one outcome. Returns True when the level is decided (its file is written).
    Work to submit is appended to day_lines / week_lines (manifest lines)."""
    suffix = 'ge' if direction == 'r1>=r0' else 'le'
    level = m / 1000
    stem = '%s_step3_level_%03d_%s' % (name, m, suffix)
    folder = os.path.join(OUT, 'ri', stem + '_na')
    with contextlib.redirect_stdout(io.StringIO()):
        table = level_status(name, OUT, level, direction, write=not DRY)
    n_reject, n_fail = int((table.reject == True).sum()), int((table.reject == False).sum())   # noqa: E712
    if n_fail or n_reject == len(table):
        log('%-30s level %.3f %s DECIDED: %s (%d na, %d reject, %d fail)'
            % (name, level, suffix, 'fail to reject' if n_fail else 'REJECT', len(table), n_reject, n_fail))
        return not DRY
    open_rows = table[table.reject.isna()]
    log('%-30s level %.3f %s: %d na, %d reject, %d open; cells solved %d of %s known'
        % (name, level, suffix, len(table), n_reject, len(open_rows), int(open_rows.solved.sum()),
           '%d' % open_rows.cells.sum() if open_rows.cells.notna().any() else '0'))
    head = '%d %.3f %s' % (case_id, level, suffix)
    now = time.time()
    for row in open_rows.itertuples():
        na = int(row.na)
        label = '%s level %.3f %s na %d' % (name, level, suffix, na)
        stem_na = os.path.join(folder, 'na_%d' % na)
        reserved = set(json.load(open(stem_na + '_reserved.json'))) if os.path.exists(stem_na + '_reserved.json') else set()
        if row.cells != row.cells:                            # grid not known yet: one task builds the inputs
            want = 1
        else:
            solved = {int(re.search(r'_sub_(\d+)\.json$', f).group(1)) for f in glob.glob(stem_na + '_sub_*.json')
                      if '_piece_' not in f}
            unsolved = [k for k in range(int(row.cells)) if k not in solved]
            free = len([k for k in unsolved if k not in reserved])
            want = min(-(-free // CELLS_PER_TASK), TASKS_PER_NA)
            # cells held for a long time by the ordinary tasks -> jobs of their own
            for k in unsolved:
                cell = state.setdefault('%s/%d' % (stem_na, k), {})
                claim = '%s_sub_%d.claim' % (stem_na, k)
                held = os.path.exists(claim) and now - os.path.getmtime(claim) < CLAIM_STALE
                if held and 'first_held' not in cell:
                    cell['first_held'] = now
                own = tasks.get((case_id, m, suffix, na, str(k)), 0)
                if 'first_held' in cell and 'own_jobs' not in cell and now - cell['first_held'] > 3600 * HARD_AFTER:
                    log('  %s cell %d held for %.1f h: two 8-thread jobs of its own (tie, lazy2)'
                        % (label, k, (now - cell['first_held']) / 3600))
                    day_lines += ['%s %d %d 8 %s' % (head, na, k, variant) for variant in ('tie', 'lazy2')]
                    if not DRY:
                        json.dump(sorted(reserved | {k}), open(stem_na + '_reserved.json', 'w'))
                        reserved.add(k)
                        cell['own_jobs'] = now
                elif 'own_jobs' in cell and 'week_job' not in cell and now - cell['own_jobs'] > 3600 * WEEK_AFTER:
                    log('  %s cell %d still open %.0f h after its own jobs: one 8-thread week job (tie)'
                        % (label, k, (now - cell['own_jobs']) / 3600))
                    week_lines.append('%s %d %d 8 tie' % (head, na, k))
                    if not DRY:
                        cell['week_job'] = now
                elif 'week_job' in cell and not own and now - cell['week_job'] > 1800:
                    log('  WARNING %s cell %d: reserved, unsolved and no job of its own in the queue' % (label, k))
        need = min(want - tasks.get((case_id, m, suffix, na, '-'), 0), budget[0])
        if need > 0:
            budget[0] -= need
            day_lines += ['%s %d - 2 lazy2' % (head, na)] * need
    return False


def finish_outcome(case_id):
    """Decisions at 5% and 10% of a finished search (ri/<case>.json), from the Step-3 files on disk."""
    name, label, Y, D, R = load_case(case_id)
    if os.path.exists(os.path.join(OUT, 'ri', name + '.json')) or DRY:
        return

    def no_new_run(*args, **kwargs):
        raise RuntimeError('the decision at 5%/10% is not implied by the Step-3 files of the search')

    package_step3, app.step3 = app.step3, no_new_run
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = app.run_case(name, label, Y, D, R, OUT, n_jobs=2, na_jobs=10)
    finally:
        app.step3 = package_step3
    log('%-30s main result written: reject at 5%% = %s, at 10%% = %s'
        % (name, result['ri_reject_05'], result['ri_reject_10']))


def one_pass(state):
    """Returns the number of outcomes whose search is finished."""
    tasks, names = queue_counts()
    in_queue = sum(tasks.values())
    budget = [max(0, MAX_QUEUED - in_queue)]
    log('--- pass: %d driver tasks in the queue ---' % in_queue)
    finished, missing_steps12, day_lines, week_lines = 0, [], [], []
    for case_id, (name, label, column) in enumerate(CASES, start=1):
        try:
            search_file = os.path.join(OUT, 'ri', '%s_pvalue_grid_%03d.json' % (name, round(1000 * GRID)))
            if os.path.exists(search_file):
                result = json.load(open(search_file))
                finish_outcome(case_id)
                finished += 1
                if QUIET or '--once' in sys.argv:
                    log('%-30s FINISHED: p-value in (%.2f, %s]' % (name, result['ri_p_nonreject'], result['ri_p_upper']))
                continue
            if not os.path.exists(os.path.join(OUT, 'ri', name + '_diagnostics.csv')):
                missing_steps12.append(case_id)
                log('%-30s Steps 1-2 not done yet' % name)
                continue
            for _ in range(60):                               # a decided level leads straight to the next one
                needed = next_needed(case_id)
                if needed is None:
                    result = json.load(open(search_file))
                    log('%-30s FINISHED: p-value in (%.2f, %s]' % (name, result['ri_p_nonreject'], result['ri_p_upper']))
                    finish_outcome(case_id)
                    finished += 1
                    break
                if not work_on_level(case_id, name, needed[0], needed[1], tasks, state, budget, day_lines,
                                     week_lines):
                    break
        except Exception:
            log('ERROR in', name)
            traceback.print_exc()
            sys.stderr.flush()
    submit_manifest(day_lines)
    submit_manifest(week_lines, week=True)
    if missing_steps12 and not names.get('bds_s12', 0) and not DRY:
        log('Steps 1-2 missing and no bds_s12 job in the queue for cases', missing_steps12,
            '-> submit by hand: sbatch --array=%s submit_steps12.sh' % ','.join(map(str, missing_steps12)))
    return finished


def main():
    os.makedirs(os.path.join(OUT, 'ri'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'logs', 'one_na'), exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
        finished = one_pass(state)
        if not DRY:
            json.dump(state, open(STATE_PATH + '.tmp', 'w'))
            os.replace(STATE_PATH + '.tmp', STATE_PATH)
        if finished == len(CASES):
            log('all %d outcomes finished' % len(CASES))
            return
        if DRY or '--once' in sys.argv:
            return
        time.sleep(PAUSE)


if __name__ == '__main__':
    main()
