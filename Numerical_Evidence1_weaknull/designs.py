"""Numerical Evidence 1 (weak null): simulation designs and data-generating process.

Sample: n = 500 units, balanced complete randomization with n1 = 250 treated.

Unit types (monotonicity holds with direction r(1) >= r(0)):
    never-reporters   share kappa of all units             r(1) = r(0) = 0
    if-reporters      share h / sqrt(n) of the reporters   r(1) = 1, r(0) = 0
    always-reporters  the remaining units                  r(1) = r(0) = 1
("reporters" = all units that are not never-reporters.)

Potential outcomes:
    always-reporters  y(1) ~ U[0, 1] and y(0) ~ U[0, 1], drawn independently; y(0) is then shifted by a
                      constant so that the always-reporters' average treatment effect (AR-ATE) is exactly
                      zero in the sample. The weak null holds; the sharp null y(1) = y(0) does not.
    if-reporters      y(1) ~ U[1, c]
    The other potential outcomes (y(0) of if-reporters, both outcomes of never-reporters) are never
    observed; they are drawn from U[0, 1].

Grid: kappa in {0.15, 0.5} x h in {1, 1.5, 2} x c in {2, 5, 7} = 18 designs,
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

KAPPAS = [0.15, 0.50]        # share of never-reporters
HS = [1.0, 1.5, 2.0]         # if-reporters are a share h / sqrt(n) of the reporters
CS = [2, 5, 7]               # if-reporters' treated outcomes are U[1, c]

Design = namedtuple('Design', ['design_id', 'kappa', 'h', 'c', 'name'])

DESIGNS = [Design(i, kappa, h, c, 'kappa_%.2f_h_%.1f_c_%d' % (kappa, h, c))
           for i, (kappa, h, c) in enumerate(product(KAPPAS, HS, CS), start=1)]


def get_design(design_id):
    """The design with this id (1, ..., 18)."""
    return DESIGNS[design_id - 1]


def type_counts(design):
    """Numbers of (never-, if-, always-) reporters in a design."""
    n_never = int(round(design.kappa * N))
    n_if = int(round(design.h / np.sqrt(N) * (N - n_never)))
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

    # Units are stored in the order [if-reporters, always-reporters, never-reporters].
    y0 = rng.uniform(0, 1, N)
    y1 = rng.uniform(0, 1, N)
    y1[:n_if] = rng.uniform(1, design.c, n_if)
    always = slice(n_if, n_if + n_always)
    y0[always] += y1[always].mean() - y0[always].mean()      # recenter y(0): AR-ATE = 0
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
    print('%-3s %-24s %6s %4s %7s' % ('id', 'design', 'never', 'if', 'always'))
    for design in DESIGNS:
        print('%-3d %-24s %6d %4d %7d' % ((design.design_id, design.name) + type_counts(design)))
