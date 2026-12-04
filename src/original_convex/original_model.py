"""Person 2 -- Original convex model (faithful port of original_convex/Untitled14.ipynb).

    minimise   sum_t p_t x_t
    subject to 0.90 c_t <= x_t <= 1.50 c_t   (t = 0..23)
               sum_t x_t <= E_daily

Linear objective + affine constraints  =>  a linear program (convex).
"""
from __future__ import annotations
import numpy as np

from src import solver_backend as sb
from src.model_result import ModelResult
from src.data_processing.preprocessing import ModelData


def build_cvxpy_problem(data: ModelData):
    """Build the CVXPY problem exactly as in the Person 2 notebook."""
    cp = sb.cp
    x = cp.Variable(len(data.c), nonneg=True)
    objective = cp.Minimize(cp.sum(cp.multiply(data.p, x)))
    constraints = [x >= data.lower, x <= data.upper, cp.sum(x) <= data.daily_limit]
    return x, objective, cp.Problem(objective, constraints)


def solve_original(data: ModelData) -> ModelResult:
    dcp, note = None, "CVXPY not installed: DCP check not run"
    if sb.HAS_CVXPY:
        x_var, objective, problem = build_cvxpy_problem(data)
        dcp = bool(problem.is_dcp())
        note = f"CVXPY {sb.CVXPY_VERSION} problem.is_dcp()"
        problem.solve()
        x, status, solver = x_var.value, problem.status, f"CVXPY {sb.CVXPY_VERSION}"
    else:
        x, status = sb.solve_lp_scipy(data.p, data.lower, data.upper, data.daily_limit)
        solver = "SciPy linprog (HiGHS) fallback"
    x = np.asarray(x, float)
    obj = float(np.dot(data.p, x))
    return ModelResult(
        key="original", label="Original Convex",
        objective_formula="sum_t p_t x_t", x=x, objective_value=obj,
        tariff_cost=obj, total_consumption=float(x.sum()), status=status, solver=solver,
        dcp_cvxpy=dcp, dcp_note=note, curvature="affine (convex and concave)",
        max_violation=sb.max_violation(x, data.lower, data.upper, data.daily_limit))
