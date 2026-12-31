"""Numerical Evidence 1 (weak null): Lee-bound tests of H0 "no effect on always-reporters" at level ALPHA.

Four procedures per replication:

    lee          Lee bounds, no Imbens-Manski correction:
                 reject if 0 is outside [lower - z se_lower, upper + z se_upper], z = Phi^{-1}(1 - ALPHA/2).
    lee_im       Lee bounds with the Imbens-Manski correction:
                 reject if 0 is outside the Imbens-Manski confidence interval of Stata's `leebounds, cieffect`.
    cond_lee     Conditional procedure. First pretest "equal reporting rates in the two arms" with a
    cond_lee_im  two-sample t-test at level ATTRITION_PRETEST_LEVEL.
                   - pretest rejects         -> use the Lee-bound test (`lee` or `lee_im`);
                   - pretest does not reject -> ignore attrition: two-sample t-test of the reported
                                                outcomes with the normal critical value z.

Lee bounds, their standard errors and the Imbens-Manski interval all come from Stata's `leebounds`.

Usage (a design whose output file exists is skipped):
    python sim_lee.py <design_id>     # one design (1-18) -> OUT/lee/<design name>.csv, one row per replication
    python sim_lee.py all             # all designs, one after another
OUT = $NE1_WEAK_OUT, or ./output when the variable is not set.
Stata: $EBROOTSTATA (cluster: module load Stata/19, edition mp), else /Applications/Stata (Mac, edition be).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from designs import DESIGNS, N_REPLICATIONS, generate_data, get_design

ALPHA = 0.05                      # level of every test
ATTRITION_PRETEST_LEVEL = 0.05    # level of the differential-attrition pretest in the conditional procedure

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('NE1_WEAK_OUT', os.path.join(HERE, 'output'))
STATA_HOME = os.environ.get('EBROOTSTATA', '/Applications/Stata')
STATA_EDITION = 'mp' if 'EBROOTSTATA' in os.environ else 'be'


def start_stata():
    """Start Stata inside this Python process and return the pystata interface."""
    sys.path.append(os.path.join(STATA_HOME, 'utilities'))
    from pystata import config
    config.init(STATA_EDITION, splash=False)
    from pystata import stata
    return stata


def two_sample_t_statistic(treated, control):
    """t-statistic of the difference in means (treated - control), unequal variances."""
    difference = treated.mean() - control.mean()
    std_error = np.sqrt(treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control))
    return difference / std_error


def lee_bounds_no_trimming(observed):
    """Lee bounds when the two arms have exactly the same reporting rate (trimming share 0), where
    `leebounds` stops ("selection proportion exactly equal for both groups, no bounds computed").

    Both bounds equal the difference in means of the reported outcomes. Their standard errors are the
    analytic ones of `leebounds` (Lee 2009, Proposition 3) evaluated at trimming share q = 0, with the
    treated arm as the trimmed arm (what `leebounds` does whenever the treated arm does not report less):
        V(bound) = V(mean of the treated reporters)
                   + [ (threshold - mean of the treated reporters)^2 * V_q + Var(Y | control, R=1) / P(R=1, D=0) ] / n
    where V_q = P(R=0|D=1)/P(R=1|D=1) / P(D=1) + P(R=0|D=0)/P(R=1|D=0) / P(D=0) is the variance of the estimated
    trimming share, and the trimming threshold is the largest reported treated outcome for the lower bound
    and the smallest for the upper bound. The term in q itself vanishes; the term in V_q does not, so these
    standard errors are larger than the two-sample one and differ between the two bounds.
    The Imbens-Manski interval is built from them exactly as in `leebounds, cieffect`.
    Returns (lower, upper, se_lower, se_upper, im_ci_lower, im_ci_upper).
    """
    n = len(observed)
    D, R = observed.D.to_numpy(), observed.R.to_numpy()
    treated = observed.Y[(D == 1) & (R == 1)].to_numpy(dtype=float)
    control = observed.Y[(D == 0) & (R == 1)].to_numpy(dtype=float)
    share_treated = (D == 1).mean()
    odds_treated = ((D == 1) & (R == 0)).sum() / ((D == 1) & (R == 1)).sum()
    odds_control = ((D == 0) & (R == 0)).sum() / ((D == 0) & (R == 1)).sum()
    v_q = odds_treated / share_treated + odds_control / (1 - share_treated)
    v_mean_treated = treated.var(ddof=0) / len(treated)          # as in leebounds (no degrees-of-freedom correction)
    v_control = control.var(ddof=1) / (len(control) / n)
    difference = treated.mean() - control.mean()
    se_lower = np.sqrt(v_mean_treated + ((treated.max() - treated.mean()) ** 2 * v_q + v_control) / n)
    se_upper = np.sqrt(v_mean_treated + ((treated.min() - treated.mean()) ** 2 * v_q + v_control) / n)
    # Imbens-Manski critical value: the grid search of leebounds (step 0.001 between the one- and two-sided
    # normal quantiles); with equal bounds it is the two-sided quantile up to the grid.
    grid = np.arange(norm.ppf(1 - ALPHA), norm.ppf(1 - ALPHA / 2) + 1e-12, 0.001)
    coverage = norm.cdf(grid + 0.0 / max(se_lower, se_upper)) - norm.cdf(-grid)
    c = grid[np.argmin((coverage - (1 - ALPHA)) ** 2)]
    return difference, difference, se_lower, se_upper, difference - c * se_lower, difference + c * se_upper



def lee_bounds(stata, observed):
    """Lee bounds from Stata: `leebounds y d, cieffect level(100 (1 - ALPHA))`.

    Returns (lower, upper, se_lower, se_upper, im_ci_lower, im_ci_upper). The Imbens-Manski interval
    is NaN if Stata cannot compute it. If the two arms have exactly the same reporting rate there is
    nothing to trim and `leebounds` stops with an error: see lee_bounds_no_trimming.
    """
    stata.pdataframe_to_data(observed.rename(columns={'Y': 'y', 'D': 'd'})[['y', 'd']], force=True)
    try:
        stata.run('leebounds y d, cieffect level(%g)' % (100 * (1 - ALPHA)), quietly=True)
    except SystemError:
        return lee_bounds_no_trimming(observed)

    e = stata.get_ereturn()
    lower, upper = e['e(b)'][0]
    se_lower, se_upper = np.sqrt(np.diag(e['e(V)']))
    return lower, upper, se_lower, se_upper, e.get('e(cilower)', np.nan), e.get('e(ciupper)', np.nan)


def run_replication(stata, design, seed):
    """All four procedures on replication `seed` of a design. Returns one row of results."""
    _, observed = generate_data(design, seed)
    z = norm.ppf(1 - ALPHA / 2)

    # Lee-bound tests, without and with the Imbens-Manski correction.
    lower, upper, se_lower, se_upper, im_ci_lower, im_ci_upper = lee_bounds(stata, observed)
    rej_lee = int(lower - z * se_lower > 0 or upper + z * se_upper < 0)
    rej_lee_im = int(im_ci_lower > 0 or im_ci_upper < 0) if np.isfinite(im_ci_lower) else np.nan

    # Pretest for differential attrition: two-sample t-test of the reporting indicator R.
    attrition_t = two_sample_t_statistic(observed.R[observed.D == 1], observed.R[observed.D == 0])
    attrition_differs = int(abs(attrition_t) > norm.ppf(1 - ATTRITION_PRETEST_LEVEL / 2))

    # Test that ignores attrition: two-sample t-test of the reported outcomes, normal critical value.
    reported = observed[observed.R == 1]
    outcome_t = two_sample_t_statistic(reported.Y[reported.D == 1], reported.Y[reported.D == 0])
    rej_t_test = int(abs(outcome_t) > z)

    # Conditional procedure: Lee bounds if the pretest finds differential attrition, t-test otherwise.
    rej_cond_lee = rej_lee if attrition_differs else rej_t_test
    rej_cond_lee_im = rej_lee_im if attrition_differs else rej_t_test

    return dict(design_id=design.design_id, kappa=design.kappa, h=design.h, c=design.c, seed=seed,
                lee_lower=lower, lee_upper=upper, se_lower=se_lower, se_upper=se_upper,
                im_ci_lower=im_ci_lower, im_ci_upper=im_ci_upper,
                attrition_t=attrition_t, attrition_differs=attrition_differs, outcome_t=outcome_t,
                rej_t_test=rej_t_test, rej_lee=rej_lee, rej_lee_im=rej_lee_im,
                rej_cond_lee=rej_cond_lee, rej_cond_lee_im=rej_cond_lee_im)


def run_design(stata, design, n_replications=N_REPLICATIONS):
    """All replications of one design -> OUT/lee/<design name>.csv."""
    path = os.path.join(OUT, 'lee', design.name + '.csv')
    if os.path.exists(path):
        print('design %d already done: %s' % (design.design_id, path), flush=True)
        return
    results = pd.DataFrame([run_replication(stata, design, seed) for seed in range(n_replications)])
    results.to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)          # the file appears only once the design is complete
    rates = results[['rej_lee', 'rej_lee_im', 'rej_cond_lee', 'rej_cond_lee_im']].mean()
    print('design %d (%s) done. Rejection rates: %s' % (design.design_id, design.name, rates.round(3).to_dict()), flush=True)


def main():
    designs = DESIGNS if sys.argv[1] == 'all' else [get_design(int(sys.argv[1]))]
    n_replications = int(sys.argv[2]) if len(sys.argv) > 2 else N_REPLICATIONS    # fewer only for quick tests
    os.makedirs(os.path.join(OUT, 'lee'), exist_ok=True)
    stata = start_stata()
    for design in designs:
        run_design(stata, design, n_replications)


if __name__ == '__main__':
    main()
