"""Matching-variable formulations for the AR imputation (Gurobi model builders).

Extracted from the old ``Step3_helper.py``. All three builders describe the SAME
combinatorial object -- an injective, monotone (descending) selection of ``na1``
of the ``na_c`` candidate AR outcomes into the treated AR slots -- and all return
the shared continuous outcome vector ``z`` (controls fixed, treated slots
imputed) that the callers' objectives / cones are written in terms of. They
differ only in how the selection is encoded:

_add_assignment_block                dense ``na1 x na_c`` binary assignment matrix
_add_assignment_block_banded         same, but only the in-band binaries created
_add_assignment_block_banded_prefix  banded CUMULATIVE (CDF) description; totally
                                     unimodular with binary ``y`` variables

Callers: ``IP_subroutines/B_Create_Upper_Bound.py`` (banding bisection) and
``IP_subroutines/B_Solve_Subproblem_IP.py`` (Block-3 subproblem SOCP).

Conventions match the rest of the package: ``Y_AR_desc`` are the treated
responders' (candidate AR) outcomes sorted DESCENDING, ``Y_control`` the control
responders' known outcomes.
"""

import numpy as np


def _add_assignment_block(model, na, na0, na1, na_c, Y_control, Y_AR_desc):
    """Add the z (continuous) and x (binary assignment) variables plus the five
    shared linear constraints common to ``B_Create_Upper_Bound`` and
    ``B_Solve_Subproblem_IP_SOCP``. Returns ``(z, x)`` (``x`` is ``None`` if
    ``na1 == 0``).

    z layout: ``z[:na0]`` are the known control AR outcomes (fixed by bounds),
    ``z[na0:]`` the na1 imputed treated AR outcomes (bounded by the smallest /
    largest na1 candidates). ``x[a, i] = 1`` iff treated slot ``a`` takes
    candidate ``i``.
    """
    from gurobipy import GRB

    # z bounds: controls fixed; treated slots within [smallest na1, largest na1].
    z_lb = np.concatenate((Y_control, Y_AR_desc[na_c - na1:] if na1 > 0 else np.array([])))
    z_ub = np.concatenate((Y_control, Y_AR_desc[:na1] if na1 > 0 else np.array([])))
    z = model.addMVar(na, lb=z_lb, ub=z_ub, name="z")

    if na1 == 0:
        return z, None

    x = model.addMVar((na1, na_c), vtype=GRB.BINARY, name="x")

    # 2. assignment definition: z[na0+a] = sum_i Y_AR_desc[i] * x[a, i]
    model.addConstr(x @ Y_AR_desc == z[na0:na0 + na1], name="assign_def")
    # 3. monotonicity of the (descending) imputed treated outcomes
    if na1 >= 2:
        model.addConstr(z[na0:na0 + na1 - 1] >= z[na0 + 1:na0 + na1], name="mono")
    # 4. each candidate used at most once
    model.addConstr(x.sum(axis=0) <= 1, name="at_most_once")
    # 5. each slot filled by exactly one candidate
    model.addConstr(x.sum(axis=1) == 1, name="exactly_one")
    return z, x


def _add_assignment_block_banded(model, na, na0, na1, na_c, Y_control, Y_AR_desc):
    """Banded (sparse) analogue of ``_add_assignment_block`` for the banding
    bisection (``B_Create_Upper_Bound``).

    Creates ONLY the in-band assignment binaries ``x[a, i]`` for candidate ``i``
    in ``[a, a + slack]`` (``slack = na_c - na1``), instead of the full
    ``na1 x na_c`` matrix with the out-of-band entries forced to zero by a ``band``
    constraint. The feasible set is identical (those entries are 0 in the
    dense+band model), but the model carries ``~na1*(slack+1)`` binaries instead
    of ``na1*na_c`` -- a large saving in build + presolve + memory when ``na_c``
    is big and the band is narrow. Returns ``(z, x)`` with ``x`` a dict
    ``{(a, i): Var}`` (``None`` if ``na1 == 0``).

    Only ``B_Create_Upper_Bound`` should use this -- the Block-3 inner solver does
    NOT band, so its matching genuinely needs the full ``na1 x na_c`` matrix.
    """
    from gurobipy import GRB, quicksum

    z_lb = np.concatenate((Y_control, Y_AR_desc[na_c - na1:] if na1 > 0 else np.array([])))
    z_ub = np.concatenate((Y_control, Y_AR_desc[:na1] if na1 > 0 else np.array([])))
    z = model.addMVar(na, lb=z_lb, ub=z_ub, name="z")
    if na1 == 0:
        return z, None

    slack = na_c - na1
    if slack < 0:
        raise ValueError("na_c (%d) < na1 (%d)" % (na_c, na1))
    band = {a: range(a, min(na_c - 1, a + slack) + 1) for a in range(na1)}
    x = {(a, i): model.addVar(vtype=GRB.BINARY, name="x[%d,%d]" % (a, i))
         for a in range(na1) for i in band[a]}

    # 2./5. assignment definition + each slot filled by exactly one candidate
    for a in range(na1):
        model.addConstr(quicksum(Y_AR_desc[i] * x[a, i] for i in band[a]) == z[na0 + a],
                        name="assign_def[%d]" % a)
        model.addConstr(quicksum(x[a, i] for i in band[a]) == 1, name="exactly_one[%d]" % a)

    # 4. each candidate used at most once (only candidates reachable by >= 2 slots bind)
    slots_for = {}
    for a in range(na1):
        for i in band[a]:
            slots_for.setdefault(i, []).append(a)
    for i, slots in slots_for.items():
        if len(slots) > 1:
            model.addConstr(quicksum(x[a, i] for a in slots) <= 1, name="at_most_once[%d]" % i)

    # 3. monotonicity of the (descending) imputed treated outcomes
    if na1 >= 2:
        model.addConstr(z[na0:na0 + na1 - 1] >= z[na0 + 1:na0 + na1], name="mono")
    return z, x


def _add_assignment_block_banded_prefix(model, na, na0, na1, na_c, Y_control, Y_AR_desc):
    """Prefix / CDF (formulation ``b``) analogue of ``_add_assignment_block_banded``.

    Encodes the same combinatorial object as the other two builders -- a choice of
    ``na1`` of the ``na_c`` descending candidates for the treated AR slots, with
    STRICTLY INCREASING candidate indices across slots -- but through CUMULATIVE
    variables rather than an assignment matrix. The cumulative variables ``y`` are
    always declared binary.

    Notation: slot ``a`` (``0 <= a < na1``) takes candidate index
    ``i_a`` (``0 <= i_a < na_c``), and ``slack = na_c - na1``.

    Variables
    ---------
    z : gurobipy MVar, shape ``(na,)``, CONTINUOUS
        The outcome vector the callers' objective and cones are written in -- the
        only variable they touch, and identical in meaning across all three
        builders.
          * ``z[:na0]``  -- the known control AR outcomes, pinned by ``lb == ub``.
          * ``z[na0+a]`` -- the outcome imputed into treated slot ``a``, bounded by
            the widest values its band permits,
            ``[Y_AR_desc[na_c-na1+a], Y_AR_desc[a]]``.

    y : dict ``{(a, k): gurobipy Var}``, each binary
        The CDF of slot ``a``'s candidate index:

            y[a, k] = sum_{j <= k} x[a, j] = 1{ i_a <= k }

        Created only for ``k in band[a]``; below the band the local ``yv`` helper
        supplies the boundary value ``y[a, k] := 0`` for ``k < a``.

    band : dict ``{a: [k, ...]}``
        The candidate indices slot ``a`` may take, ``[a, a+slack]``. This is not a
        heuristic window: strict increase forces ``i_a >= a`` (``a`` picks must fit
        below it) and ``i_a <= a+slack`` (``na1-1-a`` picks must fit above it), so
        the band is exactly the feasible index set and nothing is cut off.

    The assignment matrix of the binary builders is the first difference of the CDF,
    and remains available to callers that need it (e.g. Block 3's
    ``qsq = x @ Y_AR^2``) from the returned ``(y, band)``:

        x[a, k] = y[a, k] - y[a, k-1]        (1 iff slot ``a`` takes candidate ``k``)

    Constraints
    -----------
    ``cdf_top[a]``     ``y[a, a+slack] = 1``
        Slot ``a``'s index certainly lies at or below the top of its band. Combined
        with the boundary ``y[a, a-1] = 0``, the differences telescope to
        ``sum_k x[a, k] = 1`` -- so this IS the "exactly one candidate per slot"
        condition, spelled cumulatively.

    ``cdf_mono[a,k]``  ``y[a, k] - y[a, k-1] >= 0``
        The CDF is non-decreasing in ``k``, equivalently ``x[a, k] >= 0``. With
        ``cdf_top`` it makes ``x[a, .]`` a distribution over the band.

    ``dom[a,k]``       ``y[a+1, k] <= y[a, k-1]``
        Dominance, i.e. strict increase: if slot ``a+1`` has landed by ``k``, then
        slot ``a`` landed by ``k-1``, so ``i_a < i_{a+1}``. This one family REPLACES
        two constraints of the binary builders -- ``at_most_once`` (no candidate
        reused, since indices are distinct) and ``mono`` (descending ``z``, free
        because ``Y_AR_desc`` is sorted descending).

    ``assign_def[a]``  ``z[na0+a] = sum_k Y_AR_desc[k] * (y[a,k] - y[a,k-1])``
        Links the selection to the outcome vector. This is the SAME linear image of
        the selection that the binary builders produce, which is why callers' cones
        and objectives need no change when they switch formulation.

    Returns
    -------
    (z, y, band)
        ``y`` and ``band`` are ``None`` when ``na1 == 0``.
    """
    from gurobipy import GRB, quicksum

    z_lb = np.concatenate((Y_control, Y_AR_desc[na_c - na1:] if na1 > 0 else np.array([])))
    z_ub = np.concatenate((Y_control, Y_AR_desc[:na1] if na1 > 0 else np.array([])))
    z = model.addMVar(na, lb=z_lb, ub=z_ub, name="z")
    if na1 == 0:
        return z, None, None

    slack = na_c - na1
    if slack < 0:
        raise ValueError("na_c (%d) < na1 (%d)" % (na_c, na1))
    band = {a: list(range(a, min(na_c - 1, a + slack) + 1)) for a in range(na1)}

    # The binary CDF variables y[a,k] = 1{ i_a <= k }.
    y = {(a, k): model.addVar(vtype=GRB.BINARY, name="y[%d,%d]" % (a, k))
         for a in range(na1) for k in band[a]}

    def yv(a, k):
        """``y[a,k]``, with the below-band boundary ``y[a,k] = 0`` for ``k < a``."""
        return y[(a, k)] if (a, k) in y else 0.0

    for a in range(na1):
        ks = band[a]
        # exactly one candidate per slot, as the top of the CDF
        model.addConstr(y[(a, ks[-1])] == 1.0, name="cdf_top[%d]" % a)
        # CDF non-decreasing, i.e. x[a,k] >= 0
        for k in ks:
            model.addConstr(y[(a, k)] - yv(a, k - 1) >= 0.0, name="cdf_mono[%d,%d]" % (a, k))
        # the imputed outcome for this slot
        model.addConstr(
            quicksum(Y_AR_desc[k] * (y[(a, k)] - yv(a, k - 1)) for k in ks) == z[na0 + a],
            name="assign_def[%d]" % a)

    # Strict increase i_a < i_{a+1}, which also gives injectivity and monotone z.
    # Skip the top k of band(a+1): there both sides are pinned to 1 by cdf_top.
    for a in range(na1 - 1):
        for k in band[a + 1][:-1]:
            model.addConstr(yv(a + 1, k) <= yv(a, k - 1), name="dom[%d,%d]" % (a, k))

    # Tie breaking (RI_TIE_BREAK=1; off by default; added 2026-12-22). Candidates with EQUAL outcomes are
    # interchangeable: which of them are selected changes neither z nor anything computed from it, but the
    # solver sees every such choice as a different solution (with 79 tied zeros and 5 of them left out,
    # about 22 million copies of each solution). Within a run of tied candidates the selected ones are
    # therefore required to be the first ones: for Y[k] == Y[k+1],
    #     x[a, k+1] <= x[a-1, k]   (a >= 1),      x[0, k+1] = 0,       x[a, k] = y[a, k] - y[a, k-1],
    # "slot a takes the second of a tied pair only if slot a-1 takes the first" (with strictly increasing
    # indices, candidate k can only be taken by slot a-1 when slot a is on k+1). Any selection can be
    # rearranged into this form without changing z and without leaving the bands, so the set of attainable
    # z, and with it every bound, is unchanged.
    import os
    # RI_TIE_BREAK_LAZY=1|2|3 keeps these rows out of the relaxation (Gurobi's Lazy attribute): 1 = added only
    # when an integer solution violates them, 2 = also when a node's relaxation does, 3 = as 2 and from the root.
    if os.environ.get('RI_TIE_BREAK', '0') == '1':
        lazy = int(os.environ.get('RI_TIE_BREAK_LAZY', '0'))
        ties = []
        for a in range(na1):
            for k1 in band[a]:
                k = k1 - 1
                if k < 0 or Y_AR_desc[k] != Y_AR_desc[k1]:
                    continue
                taken_before = (yv(a - 1, k) - yv(a - 1, k - 1)) if a >= 1 else 0.0
                con = model.addConstr(y[(a, k1)] - yv(a, k) <= taken_before, name="tie[%d,%d]" % (a, k1))
                if lazy:
                    ties.append(con)
        if lazy:                                       # Lazy can only be set once the rows exist
            model.update()
            for con in ties:
                con.Lazy = lazy

    return z, y, band
