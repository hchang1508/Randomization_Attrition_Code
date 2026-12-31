"""Lee-bound tests of the empirical applications from Stata's `leebounds` (Tauchmann 2014).
Used by the lee_stata.py of each application.

For each outcome (Y missing = not reported, D = treatment):
    leebounds y d, cieffect          bounds, analytic standard errors, Imbens-Manski interval for the effect
    lee_p      p-value of the Lee test: the smallest level a at which 0 is outside
               [lower - z(1 - a/2) se_lower, upper + z(1 - a/2) se_upper]
    lee_im_p   p-value with the Imbens-Manski correction: the smallest level at which 0 is outside the
               `cieffect` interval of leebounds. With 0 below the lower bound, that is the level a with
               critical value c = lower / se_lower, 1 - a = Phi(c + (upper - lower) / max(se)) - Phi(-c);
               the script checks this formula against leebounds' intervals at 5% and 10%.
    *_reject_05, *_reject_10         decisions at 5% and 10%, from leebounds' own intervals at those levels
Also the t-test of the reported outcomes (Welch standard error, normal reference), as in the tables.

Stata: $EBROOTSTATA (cluster: module load Stata/19, edition mp), else /Applications/Stata (Mac, edition be).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

STATA_HOME = os.environ.get('EBROOTSTATA', '/Applications/Stata')
STATA_EDITION = 'mp' if 'EBROOTSTATA' in os.environ else 'be'
LEVELS = [0.05, 0.10]


def start_stata():
    sys.path.append(os.path.join(STATA_HOME, 'utilities'))
    from pystata import config
    config.init(STATA_EDITION, splash=False)
    from pystata import stata
    return stata


def leebounds(stata, level):
    """(lower, upper, se_lower, se_upper, im_ci_lower, im_ci_upper) at confidence level 1 - `level`."""
    stata.run('leebounds y d, cieffect level(%g)' % round(100 * (1 - level), 2), quietly=True)
    e = stata.get_ereturn()
    lower, upper = e['e(b)'][0]
    se_lower, se_upper = np.sqrt(np.diag(e['e(V)']))
    return lower, upper, se_lower, se_upper, e['e(cilower)'], e['e(ciupper)']


def p_values(lower, upper, se_lower, se_upper):
    """(Lee p-value, Lee + Imbens-Manski p-value) from the bounds and their standard errors."""
    if lower <= 0 <= upper:
        return 1.0, 1.0
    c = lower / se_lower if lower > 0 else -upper / se_upper      # critical value at which the interval ends at 0
    gap = (upper - lower) / max(se_lower, se_upper)
    return 2 * norm.sf(c), 1 - (norm.cdf(c + gap) - norm.cdf(-c))


def lee_table(load_case, n_cases, path):
    """Run all cases (load_case(case_id) -> name, label, Y, D, R) and write one row per case to `path`."""
    stata = start_stata()
    rows = []
    for case_id in range(1, n_cases + 1):
        name, label, Y, D, R = load_case(case_id)
        stata.pdataframe_to_data(pd.DataFrame({'y': Y, 'd': D}), force=True)
        lower, upper, se_lower, se_upper, _, _ = leebounds(stata, 0.05)
        lee_p, lee_im_p = p_values(lower, upper, se_lower, se_upper)
        row = dict(case=name, label=label, n=len(D), n_treated=int(D.sum()),
                   lee_lower=lower, lee_upper=upper, se_lower=se_lower, se_upper=se_upper,
                   lee_p=lee_p, lee_im_p=lee_im_p)
        for level in LEVELS:
            z = norm.ppf(1 - level / 2)
            *_, ci_lower, ci_upper = leebounds(stata, level)
            tag = '%02d' % round(100 * level)
            row['lee_reject_' + tag] = bool(lower - z * se_lower > 0 or upper + z * se_upper < 0)
            row['lee_im_ci_lower_' + tag], row['lee_im_ci_upper_' + tag] = ci_lower, ci_upper
            row['lee_im_reject_' + tag] = bool(ci_lower > 0 or ci_upper < 0)
            # check of the formula behind lee_im_p: the Imbens-Manski critical value c at this level solves
            # Phi(c + (upper - lower) / max(se)) - Phi(-c) = 1 - level, and must reproduce leebounds' interval
            # (leebounds solves for c numerically, to about 1e-4)
            c = brentq(lambda c: norm.cdf(c + (upper - lower) / max(se_lower, se_upper)) - norm.cdf(-c) - (1 - level), 0, 10)
            assert abs((lower - ci_lower) / se_lower - c) < 1e-3 and abs((ci_upper - upper) / se_upper - c) < 1e-3, name
        treated, control = Y[(D == 1) & (R == 1)], Y[(D == 0) & (R == 1)]
        t = (treated.mean() - control.mean()) / np.sqrt(treated.var(ddof=1) / len(treated)
                                                        + control.var(ddof=1) / len(control))
        row.update(t=t, t_p=2 * norm.sf(abs(t)))
        for level in LEVELS:
            row['t_reject_%02d' % round(100 * level)] = bool(row['t_p'] <= level)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    print(table[['label', 'lee_lower', 'lee_upper', 'se_lower', 'se_upper', 't_p', 'lee_p', 'lee_im_p',
                 'lee_reject_05', 'lee_reject_10', 'lee_im_reject_05', 'lee_im_reject_10']].to_string(index=False))
    print('->', path)
    return table
