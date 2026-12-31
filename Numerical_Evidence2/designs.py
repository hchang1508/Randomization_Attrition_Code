"""Numerical Evidence 2: simulation designs and data-generating process.

Sample: n = 500 units, balanced complete randomization (pi = 0.5) with n1 = 250 treated.

Unit types (monotonicity holds with direction r(1) >= r(0)):
    never-reporters   share kappa of all units     r(1) = r(0) = 0
    if-reporters      5% of all units              r(1) = 1, r(0) = 0
    always-reporters  the remaining units          r(1) = r(0) = 1

Potential outcomes, for every unit:
    y(0) ~ N(0, 1)
    y(1) = y(0) + tau        (constant treatment effect tau; tau = 0 is the size check)

Grid: kappa in {0.15, 0.5} x tau in {0, 0.1, 0.2, ..., 1} = 22 designs,
each repeated N_REPLICATIONS = 1000 times. Replication `seed` of a design is fully
determined by np.random.default_rng(seed), so every method sees the same data.
"""
from collections import namedtuple
from itertools import product

import numpy as np
import pandas as pd

N = 500                  # sample size
N_TREATED = 250          # number of treated units
N_REPLICATIONS = 1000    # Monte Carlo replications per design (seeds 0, ..., 999)

KAPPAS = [0.15, 0.50]                                           # share of never-reporters
IF_REPORTER_SHARE = 0.05                                        # share of if-reporters (of all units)
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # constant treatment effect (0 = null holds)

Design = namedtuple('Design', ['design_id', 'kappa', 'tau', 'name'])

DESIGNS = [Design(i, kappa, tau, 'kappa_%.2f_tau_%.1f' % (kappa, tau))
           for i, (kappa, tau) in enumerate(product(KAPPAS, TAUS), start=1)]


def get_design(design_id):
    """The design with this id (1, ..., 22)."""
    return DESIGNS[design_id - 1]


def type_counts(design):
    """Numbers of (never-, if-, always-) reporters in a design."""
    n_never = int(round(design.kappa * N))
    n_if = int(round(IF_REPORTER_SHARE * N))
    n_always = N - n_never - n_if
    return n_never, n_if, n_always


def generate_data(design, seed):
    """One replication of a design.

    Returns two DataFrames with one row per unit:
        potential: y1, y0, r1, r0   (potential outcomes and potential reporting)
        observed:  Y, D, R          (Y is NaN when the unit does not report)
    """
    rng = np.random.default_rng(seed)
    n_never, n_if, n_always = type_counts(design)

    y0 = rng.normal(0, 1, N)
    y1 = y0 + design.tau

    # Units are stored in the order [if-reporters, always-reporters, never-reporters].
    r1 = np.r_[np.ones(n_if, int), np.ones(n_always, int), np.zeros(n_never, int)]
    r0 = np.r_[np.zeros(n_if, int), np.ones(n_always, int), np.zeros(n_never, int)]

    # Complete randomization: exactly N_TREATED units are treated.
    D = rng.permutation(np.r_[np.ones(N_TREATED, int), np.zeros(N - N_TREATED, int)])
    R = np.where(D == 1, r1, r0)
    Y = np.where(R == 1, np.where(D == 1, y1, y0), np.nan)

    potential = pd.DataFrame({'y1': y1, 'y0': y0, 'r1': r1, 'r0': r0})
    observed = pd.DataFrame({'Y': Y, 'D': D, 'R': R})
    return potential, observed


if __name__ == '__main__':
    print('%-3s %-20s %6s %4s %7s' % ('id', 'design', 'never', 'if', 'always'))
    for design in DESIGNS:
        print('%-3d %-20s %6d %4d %7d' % ((design.design_id, design.name) + type_counts(design)))
