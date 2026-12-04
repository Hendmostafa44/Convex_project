"""Person 4 -- Non-convex model (faithful port of non_convex/non_convex.ipynb).

    minimise   sum_t p_t sqrt(x_t)            <- non-linear pricing p_t * sqrt(x_t)
    subject to 0.90 c_t <= x_t <= 1.50 c_t,   sum_t x_t <= E_daily

For p_t > 0 each term p_t*sqrt(x_t) is *concave*, so the objective is concave and
we MINIMISE it: this violates the convex-optimisation requirement
("minimise a convex function over a convex set").  CVXPY's DCP rules therefore
reject the problem, and it cannot be handed to a DCP solver as written.

Bug fixed while porting: the Person 4 notebook uses ``TOTAL_DAILY_LIMIT`` without
defining it (it was only defined in Person 2's notebook), so the notebook raises
a NameError in a fresh session.  Here it comes from the shared data layer.

Reference solution (not a solver output)
----------------------------------------
Because every p_t > 0 and sqrt is increasing, the objective is strictly
increasing in every x_t.  The lower-bound vector x = 0.90 c is feasible
(sum = 23.56 <= E_daily) and is componentwise <= every feasible point, hence it
is the GLOBAL minimiser.  ``sampling_check`` verifies this numerically.
"""
from __future__ import annotations
import numpy as np

from src import solver_backend as sb
from src.model_result import ModelResult
from src.data_processing.preprocessing import ModelData


def build_cvxpy_problem(data: ModelData):
    cp = sb.cp
    x = cp.Variable(len(data.c), nonneg=True)
    objective = cp.Minimize(cp.sum(cp.multiply(data.p, cp.sqrt(x))))
    constraints = [x >= data.lower, x <= data.upper, cp.sum(x) <= data.daily_limit]
    return x, objective, cp.Problem(objective, constraints)


def objective_value(data: ModelData, x) -> float:
    return float(np.sum(data.p * np.sqrt(np.asarray(x, float))))


def analytic_minimiser(data: ModelData) -> np.ndarray:
    """Global minimiser (see module docstring); requires lower to be feasible."""
    if data.lower.sum() > data.daily_limit + 1e-12:
        raise ValueError("lower-bound vector infeasible; analytic argument does not apply")
    return data.lower.copy()


def sample_feasible_points(data: ModelData, n: int, seed: int = 0) -> np.ndarray:
    """Random feasible points: uniform in the box, scaled back toward `lower` until
    sum(x) <= E_daily.  Used only for sanity checks, never as 'results'."""
    rng = np.random.default_rng(seed)
    pts = data.lower + rng.random((n, len(data.c))) * (data.upper - data.lower)
    excess = pts.sum(axis=1) - data.daily_limit
    room = pts.sum(axis=1) - data.lower.sum()
    lam = np.where(excess > 0, 1 - excess / room, 1.0)       # shrink toward lower
    return data.lower + (pts - data.lower) * lam[:, None]


def sampling_check(data: ModelData, n: int = 50000, seed: int = 0) -> dict:
    pts = sample_feasible_points(data, n, seed)
    vals = np.sum(data.p * np.sqrt(pts), axis=1)
    best = objective_value(data, analytic_minimiser(data))
    return {"n_samples": n, "min_sampled_objective": float(vals.min()),
            "analytic_minimum": best, "no_sample_beats_analytic": bool(vals.min() >= best - 1e-12)}


def solve_non_convex(data: ModelData) -> ModelResult:
    dcp, note = None, "CVXPY not installed: DCP check not run"
    extras = {}
    if sb.HAS_CVXPY:
        _, objective, problem = build_cvxpy_problem(data)
        dcp = bool(problem.is_dcp())
        extras = {"objective_is_convex": bool(objective.expr.is_convex()),
                  "objective_is_concave": bool(objective.expr.is_concave())}
        note = f"CVXPY {sb.CVXPY_VERSION} problem.is_dcp() (solve() would raise DCPError)"
    x = analytic_minimiser(data)
    extras["sampling_check"] = sampling_check(data)
    return ModelResult(
        key="non_convex", label="Non-Convex",
        objective_formula="sum_t p_t sqrt(x_t)", x=x,
        objective_value=objective_value(data, x),
        tariff_cost=float(np.dot(data.p, x)), total_consumption=float(x.sum()),
        status="not solvable by DCP solver; global minimiser derived analytically",
        solver="analytical (monotonicity) -- not a CVXPY/solver output",
        dcp_cvxpy=dcp, dcp_note=note, curvature="concave (minimised => non-convex problem)",
        max_violation=sb.max_violation(x, data.lower, data.upper, data.daily_limit),
        extras=extras)
