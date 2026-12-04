"""Person 5 -- Restored convex model (convex envelope / secant replacement).

Non-convex component in Person 4's model:  g_t(x) = p_t * sqrt(x)   (concave).

Restoration
-----------
On the box [L_t, U_t] = [0.90 c_t, 1.50 c_t] that the constraints already impose,
replace g_t by its *convex envelope*, i.e. the largest convex function lying below
g_t on that interval.  For a concave function on an interval this is exactly the
chord (secant) through the two end points:

    h_t(x) = p_t * ( sqrt(L_t) + s_t (x - L_t) ),   s_t = (sqrt(U_t) - sqrt(L_t)) / (U_t - L_t)

* h_t is affine, hence convex (and concave); a sum of affine functions is affine,
  so the restored objective  H(x) = sum_t h_t(x)  is convex  => convex problem (LP).
* h_t <= g_t on [L_t, U_t] and h_t = g_t at both end points, so
  H(x) <= G(x) for every feasible x  (H is a valid lower bound on the Person-4 objective).
* The decision variables x_t and ALL constraints of Person 4 are unchanged, so the
  feasible set is the same polyhedron.  The objective remains "minimise a price-weighted
  function of hourly consumption", with the same hourly prices p_t.

This is the "piecewise-linear approximation" option listed in the course brief,
using one segment per hour (which is the tightest convex under-estimator).
"""
from __future__ import annotations
import numpy as np

from src import solver_backend as sb
from src.model_result import ModelResult
from src.data_processing.preprocessing import ModelData


def secant_parameters(data: ModelData):
    """Return (slope s_t, intercept term) so that h_t(x) = p_t*(s_t*x + b_t)."""
    sL, sU = np.sqrt(data.lower), np.sqrt(data.upper)
    s = (sU - sL) / (data.upper - data.lower)
    b = sL - s * data.lower
    return s, b


def restored_term(data: ModelData, x):
    """Per-hour restored cost terms h_t(x_t)."""
    s, b = secant_parameters(data)
    return data.p * (s * np.asarray(x, float) + b)


def restored_objective_value(data: ModelData, x) -> float:
    return float(np.sum(restored_term(data, x)))


def build_cvxpy_problem(data: ModelData):
    cp = sb.cp
    s, b = secant_parameters(data)
    x = cp.Variable(len(data.c), nonneg=True)
    objective = cp.Minimize(cp.sum(cp.multiply(data.p * s, x)) + float(np.sum(data.p * b)))
    constraints = [x >= data.lower, x <= data.upper, cp.sum(x) <= data.daily_limit]
    return x, objective, cp.Problem(objective, constraints)


def validation_metrics(data: ModelData, n: int = 50000, seed: int = 1) -> dict:
    """Numerical checks of the properties claimed in the module docstring."""
    from src.non_convex.non_convex_model import sample_feasible_points
    pts = sample_feasible_points(data, n, seed)
    G = np.sum(data.p * np.sqrt(pts), axis=1)
    H = np.array([restored_objective_value(data, r) for r in pts])
    s, b = secant_parameters(data)
    xs = np.linspace(data.lower, data.upper, 2001)           # (2001, 24) grid per hour
    gap_curve = data.p * (np.sqrt(xs) - (s * xs + b))         # g_t - h_t >= 0
    return {
        "lower_bound_holds_on_samples": bool(np.all(H <= G + 1e-12)),
        "min_gap_G_minus_H_samples": float((G - H).min()),
        "max_gap_G_minus_H_samples": float((G - H).max()),
        "per_hour_gap_nonnegative": bool(gap_curve.min() >= -1e-12),
        "per_hour_max_gap": gap_curve.max(axis=0),
        "endpoints_exact": bool(np.allclose(data.p * (s * data.lower + b), data.p * np.sqrt(data.lower))
                                and np.allclose(data.p * (s * data.upper + b), data.p * np.sqrt(data.upper))),
    }


def solve_restored(data: ModelData) -> ModelResult:
    dcp, note = None, "CVXPY not installed: DCP check not run"
    s, b = secant_parameters(data)
    if sb.HAS_CVXPY:
        x_var, objective, problem = build_cvxpy_problem(data)
        dcp = bool(problem.is_dcp())
        if not dcp:
            raise RuntimeError("Restored problem is NOT DCP -- restoration failed")
        note = f"CVXPY {sb.CVXPY_VERSION} problem.is_dcp()"
        problem.solve()
        x, status, solver = np.asarray(x_var.value, float), problem.status, f"CVXPY {sb.CVXPY_VERSION}"
        if status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"Restored problem did not solve: {status}")
    else:
        # Same LP, solved with HiGHS: min sum_t p_t s_t x_t + const
        x, status = sb.solve_lp_scipy(data.p * s, data.lower, data.upper, data.daily_limit)
        x = np.asarray(x, float)
        solver = "SciPy linprog (HiGHS) fallback"
    return ModelResult(
        key="restored", label="Restored Convex",
        objective_formula="sum_t p_t (sqrt(L_t) + s_t (x_t - L_t))", x=x,
        objective_value=restored_objective_value(data, x),
        tariff_cost=float(np.dot(data.p, x)), total_consumption=float(x.sum()),
        status=status, solver=solver, dcp_cvxpy=dcp, dcp_note=note,
        curvature="affine (convex and concave)",
        max_violation=sb.max_violation(x, data.lower, data.upper, data.daily_limit),
        extras={"validation": validation_metrics(data)})
