"""bounds: solver-free bound machinery for the RI_attrition pipeline.

Everything here is pure numpy/numba -- no Gurobi, no license needed. These are the
routines that BOUND the statistic analytically or combinatorially; the programs
that OPTIMIZE over imputations live in ``IP_subroutines/``.

  - V                            : balance penalty ``V_s`` (and ``critical_value``)
  - C_dim2_bounds                : L/U bound builder for the numerator
                                   (squared difference-in-means)
  - C_var_bounds                 : L/U bound builder for the denominator
                                   (variance term). Both are named after the
                                   paper's Appendix C algorithms; the old
                                   create_LU_n / create_LU_d names remain as
                                   aliases.
  - C_dim2_upper_bound_dp        : exact DP for the max numerator (Algorithm 15)
  - C_Bound_Max_T                : feasible (lower) bound on max T + the exact DP
                                   numerator, used by Step-3 Block 2
"""

from .C_dim2_bounds import (
    C_dim2_bounds,
    create_LU_n,   # alias of C_dim2_bounds
)
from .C_var_bounds import (
    C_var_bounds,
    create_LU_d,   # alias of C_var_bounds
)
from .C_Bound_Max_T import C_Bound_Max_T
from .V import V

__all__ = ["C_dim2_bounds", "C_var_bounds", "create_LU_n", "create_LU_d",
           "C_Bound_Max_T", "V"]
