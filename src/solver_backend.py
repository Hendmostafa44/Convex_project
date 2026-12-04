"""Optional CVXPY import plus a SciPy/HiGHS LP fallback.

The project is written for CVXPY (as required by the course brief).  CVXPY is
imported lazily and *optionally*: if it is not installed the LP stages are
solved with ``scipy.optimize.linprog`` (HiGHS) so that the pipeline still
produces real, reproducible numbers.  Whenever the fallback is used, the DCP
status is reported as "not run" -- it is never invented.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog

try:  # pragma: no cover - depends on the environment
    import cvxpy as cp
    HAS_CVXPY = True
    CVXPY_VERSION = cp.__version__
except Exception:  # ImportError or a broken installation
    cp = None
    HAS_CVXPY = False
    CVXPY_VERSION = None


def solve_lp_scipy(cost, lower, upper, daily_limit):
    """min cost.x  s.t. lower <= x <= upper, sum(x) <= daily_limit  (HiGHS)."""
    res = linprog(c=np.asarray(cost, float),
                  A_ub=np.ones((1, len(cost))), b_ub=[daily_limit],
                  bounds=list(zip(lower, upper)), method="highs")
    status = "optimal" if res.status == 0 else f"scipy_status_{res.status}"
    return (res.x if res.x is not None else None), status


def max_violation(x, lower, upper, daily_limit):
    """Largest violation of the three constraint families (0 if feasible)."""
    x = np.asarray(x, float)
    return float(max(0.0, np.max(lower - x), np.max(x - upper), x.sum() - daily_limit))
