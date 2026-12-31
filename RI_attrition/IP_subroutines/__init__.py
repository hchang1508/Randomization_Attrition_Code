"""IP_subroutines: integer/conic-program subroutines for the RI_attrition bounds.

Everything Gurobi-backed lives here; the solver-free bound machinery it calls
(``V``, the analytic ``C_dim2_bounds``, the exact DP, ``C_Bound_Max_T``) lives in
``bounds/``.

Model-construction layer, shared by the solvers below:
  - C_psd_variance_matrix            ``dims`` / ``S = L L'``: the quadratic forms the
                                    objective and cones are written in
  - C_matching_variable_formulation the AR assignment description (dense binary,
                                    banded binary, banded prefix/CDF)

Solver entry points used by Steps 2-3:
  - B_Create_Lower_Bound_Observed
  - B_Create_Upper_Bound
  - B_Create_Upper_Bound_Observed_Nonconvex  observed-draw UB, selection vars
  - B_Create_Upper_Bound_Observed_Convex     same bound, z vars + SOCP
  - B_Solve_Subproblem_IP_SOCP               Block-3 subproblem MISOCP
"""

from .B_Create_Lower_Bound_Observed import B_Create_Lower_Bound_Observed
from .B_Create_Upper_Bound import B_Create_Upper_Bound
from .B_Create_Upper_Bound_Observed_Convex import B_Create_Upper_Bound_Observed_Convex
from .B_Create_Upper_Bound_Observed_Nonconvex import B_Create_Upper_Bound_Observed_Nonconvex
from .B_Solve_Subproblem_IP import B_Solve_Subproblem_IP_SOCP

__all__ = [
    "B_Create_Lower_Bound_Observed",
    "B_Create_Upper_Bound",
    "B_Create_Upper_Bound_Observed_Convex",
    "B_Create_Upper_Bound_Observed_Nonconvex",
    "B_Solve_Subproblem_IP_SOCP",
]
