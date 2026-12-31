"""Fixed-population version of the FPPR-calibrated Lee simulation: the population is the actual FPPR sample.

Design "treated" (no resampling):
  * If-reporters: the K treated clients with the largest observed outcome. Fixed, each used once; they report only
    when treated (their value is that observed value).
  * Always-reporters: every other client who reported, treated or control, with their actual value, identical under
    both assignments (zero effect).
  * Never-reporters: the clients whose outcome is missing.
Design "both": as "treated", plus K control clients who are actually missing become if-reporters too (they did not
report because they were assigned to control). The i-th of them gets the treated value of the i-th largest treated
if-reporter, so there are 2K if-reporters. They are the first K control missings in data order, so K is capped at
the number of control clients missing the outcome.

h is defined by (if-reporters) / (potential reporters) = h / sqrt(N): h = K sqrt(N) / R in design "treated" and
h = 2K sqrt(N) / (R + K) in design "both", where R is the number of observed reporters (the K control if-reporters
are potential reporters who are missing in the data).
K grid: every K with h <= --h-max (default 2), or --k explicitly.
Only the assignment is redrawn: complete randomization of 420 of 845 clients. Each draw runs
sign-adaptive Lee (fractional trimming; rejection by the Lee CI and by the Imbens-Manski CI) and conditional Lee (reporting-rate pretest, then complete-case
comparison or Lee). The tests and the assignment generator (mulberry32, partial Fisher-Yates) are those of the
former simulate.py / simulate.mjs.

Lee bounds come from either this script's own implementation (--lee native, default; fractional trimming,
analytic plug-in SEs) or Stata's leebounds package (--lee stata; Tauchmann 2014, analytic SEs), run on the
same assignment draws. For both, a draw rejects when 0 lies outside [lower - 1.96 se, upper + 1.96 se], and, with the
Imbens-Manski correction, outside the Imbens-Manski interval (Stata: leebounds' cieffect interval). Conditional Lee uses the same
reporting-rate pretest and complete-case test in both cases; only the Lee step differs.

A draw in which the two arms have exactly the same reporting rate has nothing to trim. The native implementation
handles it through its formula (no trimming, the standard error keeps the term for the estimated reporting rates);
leebounds stops on such a draw, and the Stata path then uses Lee's analytic variance at trimming share 0
(lee_no_trimming). With 420 treated and 425 control clients equal rates need 84m and 85m reporters for an integer m,
i.e. 676 or 845 reporters in total, which no design of this folder can produce: the case never occurs here.

Stata is driven through pystata (Stata 18.5 BE by default; see --stata-utilities / --stata-edition).

Usage:  python3 -I simulate_fixed.py [OUTCOME] [--design treated|both] [--h-max H | --k K [K ...]] [--reps R]
                                     [--lee native|stata]
Output: results_fixed_<outcome>_<design>.csv (native) or ..._stata.csv, one row per K and rule.
"""
import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "FieldPandePappRigol" / "data" / "Grace-Period-Data.dta"
N, NT = 845, 420
NC = N - NT
Z = 1.959963984540054
M32 = np.uint64(0xFFFFFFFF)


def mulberry32(seed, count, start=0):
    """Draws start..start+count-1 of the JS `random(seed)` stream, vectorized (state k = seed + k * 0x6D2B79F5)."""
    k = np.arange(start + 1, start + count + 1, dtype=np.uint64)
    s = ((np.uint64(seed) + k * np.uint64(0x6D2B79F5)) & M32).astype(np.uint32)
    x = (s ^ (s >> np.uint32(15))) * (s | np.uint32(1))
    x = x ^ (x + (x ^ (x >> np.uint32(7))) * (x | np.uint32(61)))
    return (x ^ (x >> np.uint32(14))).astype(np.float64) / 2.0 ** 32


def seqsum(a):
    """Left-to-right sum, matching a JS accumulation loop (np.sum is pairwise)."""
    return float(np.cumsum(a)[-1]) if len(a) else 0.0


def bound(high, low, n_high, n_low, upper):
    """Lee (2009) bound with fractional trimming: the high arm keeps exactly len(low) * n_high / n_low reporters
    (the boundary observation at fractional weight). Returns (estimate, se) of the lower bound (upper=False, high arm
    trimmed from above) or the upper bound (upper=True, trimmed from below), as high-arm minus low-arm means."""
    keep = len(low) * n_high / n_low
    length = math.ceil(keep)
    cut = high[len(high) - length] if upper else high[length - 1]
    ys = high[::-1] if upper else high
    w = np.minimum(1.0, np.maximum(0.0, keep - np.arange(len(high))))
    r = ys - cut
    retained, s, sq = seqsum(w), seqsum(w * r), seqsum(w * (r * r))
    low_mean = seqsum(low) / len(low)
    low_sq = seqsum(low * low)
    high_mean = cut + s / retained
    reporting = len(low) / n_low
    # Linearize the trimmed mean with its retained mass set by the lower reporting rate.
    high_var = (sq / n_high - (s / n_high) ** 2) / n_high
    low_var = ((low_sq / len(low) - low_mean ** 2) / len(low)
               + (high_mean - cut) ** 2 * (1 - reporting) / len(low))
    se = math.sqrt(max(0.0, high_var / reporting ** 2 + low_var))
    return high_mean - low_mean, se


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def im_critical(width, se_max, level=0.95):
    """Imbens-Manski (2004) critical value: c solving Phi(c + width / se_max) - Phi(-c) = level on [0, 10], as in
    imbens_manski() of old_code/bds_attrition_analysis.py and fppr_compare_methods.py (bisection instead of brentq)."""
    d = max(width, 0.0) / se_max if se_max > 0 else 0.0
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if norm_cdf(mid + d) - norm_cdf(-mid) < level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def complete_case_reject(t, c):
    def moments(v):
        mean = seqsum(v) / len(v)
        return mean, (seqsum(v * v) / len(v) - mean * mean) / len(v)
    tm, tv = moments(t)
    cm, cv = moments(c)
    return abs(tm - cm) > Z * math.sqrt(max(0.0, tv + cv))


def simulate(y, if_reporter, ids, seed, reps, conditional):
    u = mulberry32(seed, reps * NT).reshape(reps, NT)
    jumps = (np.arange(NT) + np.floor(u * (N - np.arange(NT)))).astype(np.int64).tolist()
    order = list(range(N))
    keys = ("reject", "reject_im", "control_lower", "control_upper", "treated_lower", "treated_upper")
    res = dict.fromkeys(keys, 0)
    control_trims = equal_rates = pretest_passes = cc_rejections = 0
    for rep in range(reps):
        for i, j in enumerate(jumps[rep]):
            order[i], order[j] = order[j], order[i]
        treated = np.zeros(N, bool)
        treated[order[:NT]] = True
        tu = treated[ids]
        t, c = y[tu], y[~tu & ~if_reporter]
        if conditional:
            rt, rc = len(t) / NT, len(c) / NC
            if abs(rt - rc) <= Z * math.sqrt(rt * (1 - rt) / NT + rc * (1 - rc) / NC):
                pretest_passes += 1
                cc_rejections += int(complete_case_reject(t, c))
                continue
        gap = len(t) * NC - len(c) * NT
        reverse = gap < 0
        control_trims += reverse
        equal_rates += gap == 0
        high, low = (c, t) if reverse else (t, c)
        n_high, n_low = (NC, NT) if reverse else (NT, NC)
        e_lo, se_lo = bound(high, low, n_high, n_low, False)
        e_hi, se_hi = bound(high, low, n_high, n_low, True)
        # Lee CI [L - z se_L, U + z se_U]; Imbens-Manski CI [L - c se_L, U + c se_U]. Reject when 0 is outside.
        # positive / negative refer to the treated-minus-control effect (high minus low is flipped when reverse).
        for key, crit in (("reject", Z), ("reject_im", im_critical(e_hi - e_lo, max(se_lo, se_hi)))):
            ci_lo, ci_hi = e_lo - crit * se_lo, e_hi + crit * se_hi
            positive = ci_hi <= 0 if reverse else ci_lo >= 0
            negative = ci_lo >= 0 if reverse else ci_hi <= 0
            res[key] += positive or negative
            if key == "reject":
                res["control_lower" if reverse else "treated_lower"] += positive
                res["control_upper" if reverse else "treated_upper"] += negative
    return dict(res, controlTrims=control_trims, equalRates=equal_rates, pretestPasses=pretest_passes,
                completeCaseRejections=cc_rejections)


COLUMNS = {"capital": "Capital", "profit": "Profit", "income": "Income", "log_income": "ln_Q50"}
SEED = 670001
STATA_UTILITIES = "/Applications/Stata/utilities"   # Stata 18.5 BE; pystata ships in <Stata dir>/utilities
STATA_EDITION = "be"
CHUNK = 2000   # assignment draws per .dta handed to Stata (one variable per draw; Stata BE allows 2,048 variables)
_stata = None

STATA_DO = r"""
version 17
set more off
tempname h
postfile `h' long draw double(lb ub se_lb se_ub cil ciu trim) str10 trimmed int rc using out.dta, replace
local offset 0
forvalues f = 1/NFILES {
    use pop`f'.dta, clear
    quietly ds a*
    local nd : word count `r(varlist)'
    forvalues r = 1/`nd' {
        quietly {
            gen byte D = a`r'
            gen byte S = !missing(y) & (isif == 0 | D == 1)
            gen double yo = y if S
            capture leebounds yo D, select(S) cieffect
            local rc = _rc
            if `rc' == 0 {
                matrix b = e(b)
                matrix V = e(V)
                post `h' (`offset' + `r') (b[1, colnumb(b, "lower")]) (b[1, colnumb(b, "upper")]) ///
                    (sqrt(V[colnumb(V, "lower"), colnumb(V, "lower")])) ///
                    (sqrt(V[colnumb(V, "upper"), colnumb(V, "upper")])) ///
                    (e(cilower)) (e(ciupper)) (e(trim)) ("`e(trimmed)'") (0)
            }
            else post `h' (`offset' + `r') (.) (.) (.) (.) (.) (.) (.) ("") (`rc')
            drop D S yo
        }
    }
    local offset = `offset' + `nd'
}
postclose `h'
"""


def assignments(seed, reps):
    """Treated indicators (reps x N): the same draws simulate() makes (mulberry32 + partial Fisher-Yates, carried
    over between repetitions)."""
    u = mulberry32(seed, reps * NT).reshape(reps, NT)
    jumps = (np.arange(NT) + np.floor(u * (N - np.arange(NT)))).astype(np.int64).tolist()
    order = list(range(N))
    A = np.zeros((reps, N), np.int8)
    for rep in range(reps):
        for i, j in enumerate(jumps[rep]):
            order[i], order[j] = order[j], order[i]
        A[rep, order[:NT]] = 1
    return A


def pretest_and_complete_case(y, if_reporter, ids, A):
    """Per draw: does the reporting-rate pretest fail to reject, and does the complete-case test reject?"""
    passes, cc = np.zeros(len(A), bool), np.zeros(len(A), bool)
    for r, treated in enumerate(A.astype(bool)):
        tu = treated[ids]
        t, c = y[tu], y[~tu & ~if_reporter]
        rt, rc = len(t) / NT, len(c) / NC
        if abs(rt - rc) <= Z * math.sqrt(rt * (1 - rt) / NT + rc * (1 - rc) / NC):
            passes[r] = True
            cc[r] = complete_case_reject(t, c)
    return passes, cc


def lee_no_trimming(y, d, s):
    """Lee bounds for a draw whose two arms have exactly the same reporting rate (trimming share 0), on which
    leebounds stops with return code 498 ("selection proportion exactly equal for both groups, no bounds computed").
    y, d, s: outcome, treatment and reporting indicators of all units.

    Both bounds equal the difference in means of the reported outcomes. The standard errors are leebounds'
    analytic ones (Lee 2009, Proposition 3) at trimming share 0 with the treated arm as the trimmed arm:
        V(bound) = V(mean of the treated reporters)
                   + [(threshold - mean of the treated reporters)^2 V_q + Var(Y | control, S=1) / P(S=1, D=0)] / n,
        V_q = P(S=0|D=1)/P(S=1|D=1) / P(D=1) + P(S=0|D=0)/P(S=1|D=0) / P(D=0)   (variance of the trimming share),
    threshold = the largest reported treated outcome for the lower bound, the smallest for the upper bound.
    The Imbens-Manski interval uses leebounds' critical value (grid search with step 0.001).
    Returns (lb, ub, se_lb, se_ub, cil, ciu). The same function is used in the Numerical Evidence sim_lee.py.
    """
    d, s = np.asarray(d).astype(bool), np.asarray(s).astype(bool)
    n = len(d)
    treated, control = np.asarray(y, float)[d & s], np.asarray(y, float)[~d & s]
    v_q = (d & ~s).sum() / len(treated) / d.mean() + (~d & ~s).sum() / len(control) / (1 - d.mean())
    v_mean_treated = treated.var(ddof=0) / len(treated)       # as in leebounds (no degrees-of-freedom correction)
    v_control = control.var(ddof=1) / (len(control) / n)
    difference = treated.mean() - control.mean()
    se_lb = math.sqrt(v_mean_treated + ((treated.max() - treated.mean()) ** 2 * v_q + v_control) / n)
    se_ub = math.sqrt(v_mean_treated + ((treated.min() - treated.mean()) ** 2 * v_q + v_control) / n)
    grid = np.arange(1.6448536269514722, Z + 1e-12, 0.001)   # one-sided to two-sided 5% normal quantile
    coverage = np.array([norm_cdf(c) - norm_cdf(-c) for c in grid])
    c = float(grid[np.argmin((coverage - 0.95) ** 2)])
    return difference, difference, se_lb, se_ub, difference - c * se_lb, difference + c * se_ub


def stata_session(utilities=STATA_UTILITIES, edition=STATA_EDITION):
    """Start Stata once per process through pystata."""
    global _stata
    if _stata is None:
        sys.path.append(utilities)
        from pystata import config
        config.init(edition, splash=False)
        from pystata import stata
        _stata = stata
    return _stata


def stata_leebounds(y, if_reporter, ids, A, utilities=STATA_UTILITIES, edition=STATA_EDITION):
    """Run Stata's leebounds (Tauchmann 2014; analytic SEs, cieffect) on every assignment draw in A."""
    y_unit = np.full(N, np.nan)
    y_unit[ids] = y
    if_unit = np.zeros(N, np.int8)
    if_unit[ids] = if_reporter
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        nfiles = 0
        for start in range(0, len(A), CHUNK):
            nfiles += 1
            block = A[start:start + CHUNK]
            d = pd.DataFrame(block.T, columns=[f"a{j + 1}" for j in range(len(block))])
            d.insert(0, "isif", if_unit)
            d.insert(0, "y", y_unit)
            d.to_stata(tmp / f"pop{nfiles}.dta", write_index=False)
        (tmp / "run.do").write_text(STATA_DO.replace("NFILES", str(nfiles)))
        stata = stata_session(utilities, edition)
        stata.run(f'quietly cd "{tmp}"', quietly=True)
        stata.run("do run.do", quietly=True)
        out = pd.read_stata(tmp / "out.dta").sort_values("draw").reset_index(drop=True)
    # Draws with exactly equal reporting rates in the two arms (leebounds return code 498): Lee's analytic
    # variance at trimming share 0 (lee_no_trimming), instead of stopping the run.
    for r in np.flatnonzero((out.rc == 498).to_numpy()):
        d = A[r].astype(bool)
        s = ~np.isnan(y_unit) & ((if_unit == 0) | d)
        out.loc[r, ["lb", "ub", "se_lb", "se_ub", "cil", "ciu"]] = lee_no_trimming(y_unit, d, s)
        out.loc[r, ["trim", "trimmed", "rc"]] = [0.0, "treatment", 0]
    if len(out) != len(A) or (out.rc != 0).any():
        raise RuntimeError(f"leebounds failed on {(out.rc != 0).sum()} draws (rc {out.rc.unique()})")
    return out


def population(column, k, design="treated"):
    """Sorted outcomes of the potential reporters, their if-reporter flags and unit ids (never-reporters take the
    remaining ids up to N), the treated if-reporters' values, and the number of observed reporters."""
    df = pd.read_stata(DATA, convert_categoricals=False)
    yv = df[column].astype(np.float32).astype(np.float64).to_numpy().copy()
    rep = ~np.isnan(yv)
    treated = (df.sec_treat == 1).to_numpy()
    # K largest treated values (ties broken by data order, stable sort)
    t_idx = np.flatnonzero(treated & rep)
    top = t_idx[np.argsort(-yv[t_idx], kind="stable")[:k]]
    is_if = np.zeros(len(df), bool)
    is_if[top] = True
    potential = rep.copy()
    if design == "both":
        c_miss = np.flatnonzero(~treated & ~rep)
        if k > len(c_miss):
            raise ValueError(f"K = {k} exceeds the {len(c_miss)} control clients missing {column}")
        extra = c_miss[:k]
        yv[extra] = yv[top]            # i-th control if-reporter copies the i-th largest treated value
        is_if[extra] = True
        potential[extra] = True
    units = np.flatnonzero(potential)
    order = units[np.argsort(yv[units], kind="stable")]   # simulate() needs y sorted ascending
    return yv[order], is_if[order], np.arange(len(order)), np.sort(yv[top]), int(rep.sum())


def h_of(k, n_obs, design):
    """h with (if-reporters) / (potential reporters) = h / sqrt(N)."""
    if design == "both":
        return 2 * k * math.sqrt(N) / (n_obs + k)
    return k * math.sqrt(N) / n_obs


def control_missing(column):
    df = pd.read_stata(DATA, convert_categoricals=False)
    return int((df[column].isna() & (df.sec_treat == 0)).sum())


def ci(k, n):
    p = k / n
    s = 1.96 * np.sqrt(p * (1 - p) / n)
    return p, p - s, p + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outcome", nargs="?", default="capital", choices=list(COLUMNS))
    ap.add_argument("--design", choices=["treated", "both"], default="treated",
                    help="treated: K treated if-reporters; both: plus K control if-reporters (2K in total)")
    ap.add_argument("--k", type=int, nargs="+", help="explicit K values (overrides --h-max)")
    ap.add_argument("--h-max", type=float, default=2.0, help="run every K with h <= this (default 2)")
    ap.add_argument("--reps", type=int, default=25000)
    ap.add_argument("--lee", choices=["native", "stata"], default="native",
                    help="native: this script's Lee bounds (fractional trimming); stata: Stata's "
                         "leebounds on the same draws (Imbens-Manski = its cieffect CI)")
    ap.add_argument("--suffix", default="", help="appended to the output file name (e.g. for test runs)")
    ap.add_argument("--stata-utilities", default=STATA_UTILITIES, help="Stata's utilities folder (holds pystata)")
    ap.add_argument("--stata-edition", default=STATA_EDITION, choices=["be", "se", "mp"])
    a = ap.parse_args()
    column = COLUMNS[a.outcome]
    n_obs = population(column, 0)[4]
    ks = a.k
    if ks is None:
        ks = []
        while h_of(len(ks), n_obs, a.design) <= a.h_max + 1e-9:
            ks.append(len(ks))
        if a.design == "both":
            cap = control_missing(column)
            if ks[-1] > cap:
                print(f"design both: K capped at {cap} (control clients missing {column}); h-grid went to {ks[-1]}")
                ks = [k for k in ks if k <= cap]
    rows = []

    def record(k, n_pot, if_vals, rule, lee_rej, ctrl_trims, ctrl_lower, cond_rej, passes, cc,
               lee_im_rej=None, cond_im_rej=None):
        h = h_of(k, n_obs, a.design)
        n_if = k * (2 if a.design == "both" else 1)
        rows.append(dict(outcome=a.outcome, design=a.design, h=h, if_reporters_treated=k, if_reporters_total=n_if,
                         always_reporters=n_pot - n_if, never_reporters=N - n_pot, trim_rule=rule, draws=a.reps,
                         lee_reject=lee_rej, lee_rate=lee_rej / a.reps, control_trims=ctrl_trims,
                         control_lower=ctrl_lower, cond_reject=cond_rej, cond_rate=cond_rej / a.reps,
                         lee_im_reject=lee_im_rej, lee_im_rate=None if lee_im_rej is None else lee_im_rej / a.reps,
                         cond_im_reject=cond_im_rej,
                         cond_im_rate=None if cond_im_rej is None else cond_im_rej / a.reps,
                         pretest_nonrejections=passes, complete_case_rejections=cc,
                         if_reporter_values=";".join(f"{v:.10g}" for v in if_vals)))
        lp, ll, lu = ci(lee_rej, a.reps)
        cp, cl, cu = ci(cond_rej, a.reps)
        print(f"{a.outcome} {a.design} K={k:2} h={h:.3f} {rule:14}  Lee {100*lp:5.2f}% [{100*ll:.2f}, {100*lu:.2f}]"
              f"{'*' if ll > .05 else ' '}  conditional {100*cp:5.2f}% [{100*cl:.2f}, {100*cu:.2f}]"
              f"{'*' if cl > .05 else ' '}  ctrl trimmed {100*ctrl_trims/a.reps:4.1f}%"
              f"  pretest nonrej {100*passes/a.reps:4.1f}%"
              + ("" if lee_im_rej is None else
                 f"  | IM: Lee {100*lee_im_rej/a.reps:5.2f}%  conditional {100*cond_im_rej/a.reps:5.2f}%"), flush=True)

    for k in ks:
        y, is_if, ids, if_vals, _ = population(column, k, a.design)
        if a.lee == "stata":
            A = assignments(SEED, a.reps)
            st = stata_leebounds(y, is_if, ids, A, a.stata_utilities, a.stata_edition)
            passes, cc = pretest_and_complete_case(y, is_if, ids, A)
            ctrl = (st.trimmed == "control").to_numpy()
            positive = (st.lb - Z * st.se_lb > 0).to_numpy()
            lee_rej = positive | (st.ub + Z * st.se_ub < 0).to_numpy()     # leebounds' CI for the bounds
            im_rej = ((st.cil > 0) | (st.ciu < 0)).to_numpy()              # leebounds' cieffect (Imbens-Manski) CI
            record(k, len(y), if_vals, "stata", int(lee_rej.sum()), int(ctrl.sum()), int((ctrl & positive).sum()),
                   int(np.where(passes, cc, lee_rej).sum()), int(passes.sum()), int(cc.sum()),
                   int(im_rej.sum()), int(np.where(passes, cc, im_rej).sum()))
            continue
        lee = simulate(y, is_if, ids, SEED, a.reps, conditional=False)
        cond = simulate(y, is_if, ids, SEED, a.reps, conditional=True)
        record(k, len(y), if_vals, "fractional", int(lee["reject"]), int(lee["controlTrims"]),
               int(lee["control_lower"]), int(cond["reject"] + cond["completeCaseRejections"]),
               int(cond["pretestPasses"]), int(cond["completeCaseRejections"]),
               int(lee["reject_im"]), int(cond["reject_im"] + cond["completeCaseRejections"]))
    out = HERE / f"results_fixed_{a.outcome}_{a.design}{'_stata' if a.lee == 'stata' else ''}{a.suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
