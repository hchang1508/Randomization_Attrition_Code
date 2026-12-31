"""Step 2 of ``randomization_inference_with_attrition_no_covariates``.

For each surviving ``na1`` in the (pretest-pruned) grid, refine the lower bound
with ``B_Create_Lower_Bound_Observed`` and attach the two test decisions, then
aggregate across the identified set: the null is rejected only if it is rejected
at EVERY ``na1``, so both the heuristic randomization decision and the
asymptotic-based decision are logical ANDs over the grid. The search runs in
ascending ``na1`` order and stops early once both aggregates have failed (neither
can recover). ``na1 = 0`` surviving the pretest is treated conservatively as a
non-rejection for both tests (overall fail-to-reject; Step 3 is then skipped).
"""
from .IP_subroutines.B_Create_Lower_Bound_Observed import B_Create_Lower_Bound_Observed


def step2_heuristic_decision_and_asymptotics(y_treat, y_control, na0, na_grid,
                                             n1, n0, balance_type, level):
    """Bound + test each ``na1`` in the grid; aggregate the two decisions.

    Parameters
    ----------
    y_treat, y_control : 1-D arrays
        Observed treated-responder (candidate) and control-responder outcomes.
    na0 : int
        Number of control always-reporters (known).
    na_grid : iterable of int
        Pruned candidate values of ``na1`` to search (ascending).
    n1, n0 : int
        Treated / control unit counts.
    balance_type : {0, 1, 2}
        Balance-statistic type (``vtype``) passed through to the solver.
    level : float
        Bonferroni-adjusted test level (``sig_level - pretest_sig_level``).

    Returns
    -------
    Rej : bool
        Heuristic randomization test rejects overall (rejects at every ``na1``).
    Asy_Rej : bool
        Asymptotic-based test rejects overall (rejects at every ``na1``).
    records : list of (na1, p_value_heuristic, asymptotic_based_test)
        Per-``na1`` results in the order evaluated (the search may stop early).
    obs_L_grid : dict ``na1 -> float``
        Observed-statistic lower bound for each evaluated ``na1`` (>= 1), as
        consumed by Step 3's ``obs_L_grid`` argument.
    """
    na_c = len(y_treat)                  # candidate always-reporters (treated responders)
    Rej = True
    Asy_Rej = True
    records = []
    obs_L_grid = {}

    for na1 in map(int, na_grid):
        # na1 = 0 (no treated always-reporters) leaves the solver undefined. Rather than
        # drop it from the identified set -- which would make the AND over na1 easier to
        # pass (anti-conservative) -- treat it as a non-rejection for BOTH tests. Both
        # aggregates are then False and can never recover, so stop here.
        if na1 == 0:
            Rej = False
            Asy_Rej = False
            records.append((na1, 1.0, False))
            print('na1=0 in the identified set: no treated always-reporters -> '
                  'both tests fail to reject; stop searching')
            break

        L, _, p_value_heuristic, asymptotic_based_test, *_ = B_Create_Lower_Bound_Observed(
            y_treat, y_control, na1, na0, na_c,
            n1, n0, balance_type, alpha=level, tol=1e-2, output_flag=0)
        obs_L_grid[na1] = L

        # Both tests reject the overall null only if they reject at EVERY na1 in
        # the set, so each is the AND over na1 of its per-na1 rejection.
        heur_reject = p_value_heuristic <= level
        Rej = Rej and heur_reject
        Asy_Rej = Asy_Rej and bool(asymptotic_based_test)
        records.append((na1, p_value_heuristic, bool(asymptotic_based_test)))
        print('na1=%d: heuristic p-value=%.4f -> %s ; asymptotic -> %s'
              % (na1, p_value_heuristic,
                 'reject' if heur_reject else 'fail to reject',
                 'reject' if asymptotic_based_test else 'fail to reject'))

        # Once both aggregates have failed they can never recover -> stop early.
        if not Rej and not Asy_Rej:
            print('na1=%d: both tests fail to reject; stop searching' % na1)
            break

    return Rej, Asy_Rej, records, obs_L_grid
