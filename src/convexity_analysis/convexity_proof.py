"""Convexity analysis (Hessian + numerical tests) for the three objectives.

NOTE: the repository contained no code from the convexity-analysis member
(Person 3); this module implements the analysis required by the course brief
("Hessian matrix or CVXPY features").  It does NOT replace CVXPY's DCP check:
those results are reported separately and only when CVXPY is installed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.data_processing.preprocessing import ModelData
from src.restored_convex import restored_model as rm


def hessian_original(data, x):      # f = p.x  -> H = 0
    return np.zeros((len(x), len(x)))

def hessian_non_convex(data, x):    # f = sum p sqrt(x) -> H = diag(-p / (4 x^{3/2}))
    return np.diag(-data.p / (4.0 * np.asarray(x) ** 1.5))

def hessian_restored(data, x):      # affine -> H = 0
    return np.zeros((len(x), len(x)))


def min_max_eigenvalue(H):
    w = np.linalg.eigvalsh(H)
    return float(w.min()), float(w.max())


def classify_from_hessian(H, tol=1e-12) -> str:
    lo, hi = min_max_eigenvalue(H)
    if abs(lo) <= tol and abs(hi) <= tol:
        return "affine (H = 0: convex and concave)"
    if lo >= -tol:
        return "convex (H positive semidefinite)"
    if hi <= tol:
        return "concave (H negative semidefinite)"
    return "indefinite (neither)"


def objective_functions(data):
    return {
        "Original Convex": lambda x: float(np.dot(data.p, x)),
        "Non-Convex": lambda x: float(np.sum(data.p * np.sqrt(x))),
        "Restored Convex": lambda x: rm.restored_objective_value(data, x),
    }


def midpoint_convexity_test(f, data: ModelData, n=20000, seed=0):
    """Check f(lam a + (1-lam) b) <= lam f(a) + (1-lam) f(b) on random feasible-box pairs.
    Returns (n_violations, worst_violation).  A finite test can DISPROVE convexity but
    never prove it; the proof is the Hessian argument."""
    rng = np.random.default_rng(seed)
    A = data.lower + rng.random((n, 24)) * (data.upper - data.lower)
    B = data.lower + rng.random((n, 24)) * (data.upper - data.lower)
    lam = rng.random(n)
    viol, worst = 0, 0.0
    for a, b, l in zip(A, B, lam):
        d = f(l * a + (1 - l) * b) - (l * f(a) + (1 - l) * f(b))
        if d > 1e-10:
            viol += 1
            worst = max(worst, d)
    return viol, worst


def feasible_set_is_polyhedron(data: ModelData) -> bool:
    """All constraints are affine inequalities: x >= L, x <= U, 1.x <= E  => convex polyhedron."""
    return True  # structural fact; documented in the report (Section 'Constraints').


def run_convexity_analysis(data: ModelData) -> pd.DataFrame:
    x_ref = 0.5 * (data.lower + data.upper)          # interior reference point
    hess = {"Original Convex": hessian_original, "Non-Convex": hessian_non_convex,
            "Restored Convex": hessian_restored}
    rows = []
    for name, f in objective_functions(data).items():
        H = hess[name](data, x_ref)
        lo, hi = min_max_eigenvalue(H)
        v, w = midpoint_convexity_test(f, data)
        rows.append({"model": name,
                     "hessian_min_eigenvalue": lo, "hessian_max_eigenvalue": hi,
                     "curvature_from_hessian": classify_from_hessian(H),
                     "midpoint_convexity_violations_of_20000": v,
                     "worst_violation": w,
                     "objective_convex": (classify_from_hessian(H).startswith(("convex", "affine"))),
                     "feasible_set_convex_polyhedron": feasible_set_is_polyhedron(data)})
    return pd.DataFrame(rows)


# =====================================================================================
#  Verification of the convex envelope and of the common minimiser (Person 5 claims)
# =====================================================================================
def envelope_gap_closed_form(data: ModelData, x):
    """Exact gap  g_t(x) - h_t(x) = p_t (sqrt(x)-sqrt(L)) (sqrt(U)-sqrt(x)) / (sqrt(L)+sqrt(U))  (x in [L_t,U_t]).

    Derivation: the secant slope is (sqrt U - sqrt L)/(U - L) = 1/(sqrt L + sqrt U).  With u = sqrt x, a = sqrt L,
    b = sqrt U:  u - a - (u^2 - a^2)/(a + b) = (u - a)(b - u)/(a + b) >= 0 on [a, b].  Zero iff x in {L, U}.
    """
    sL, sU = np.sqrt(data.lower), np.sqrt(data.upper)
    u = np.sqrt(x)
    return data.p * (u - sL) * (sU - u) / (sL + sU)


def max_gap_closed_form(data: ModelData):
    """Maximum of the gap over [L_t,U_t]: attained at sqrt(x) = (a+b)/2 with value p (b-a)^2 / (4 (a+b))."""
    sL, sU = np.sqrt(data.lower), np.sqrt(data.upper)
    return data.p * (sU - sL) ** 2 / (4.0 * (sL + sU))


def symbolic_envelope_identity():
    """SymPy proof of the gap identity (None if SymPy is not installed)."""
    try:
        import sympy as sp
    except Exception:
        return None
    a, b, u = sp.symbols("a b u", positive=True)          # a = sqrt L, b = sqrt U, u = sqrt x
    slope = (b - a) / (b**2 - a**2)                         # secant slope in x
    gap = u - (a + slope * (u**2 - a**2))                   # sqrt(x) - chord(x)
    identity = sp.simplify(gap - (u - a) * (b - u) / (a + b)) == 0
    slope_ok = sp.simplify(slope - 1 / (a + b)) == 0
    # maximiser of (u-a)(b-u)/(a+b) in u is (a+b)/2 with value (b-a)^2/(4(a+b))
    umax = sp.solve(sp.diff((u - a) * (b - u) / (a + b), u), u)[0]
    max_ok = sp.simplify(umax - (a + b) / 2) == 0 and sp.simplify(((umax - a) * (b - umax) / (a + b)) - (b - a) ** 2 / (4 * (a + b))) == 0
    return bool(identity and slope_ok and max_ok)


def verify_envelope(data: ModelData, n_grid=4001) -> dict:
    """Numerical + closed-form verification that h_t is the convex envelope of g_t on [L_t, U_t]."""
    s, b = rm.secant_parameters(data)
    xs = np.linspace(data.lower, data.upper, n_grid)               # (n_grid, 24)
    g = data.p * np.sqrt(xs)
    h = data.p * (s * xs + b)
    gap = g - h
    formula_err = float(np.abs(gap - envelope_gap_closed_form(data, xs)).max())
    maxgap_err = float(np.abs(gap.max(axis=0) - max_gap_closed_form(data)).max())
    # greatest convex minorant = lower boundary of the convex hull of the graph (Quickhull)
    from src.visualization.convex_hull import envelope_vs_secant
    hull = envelope_vs_secant(data)
    # convexity of h on the grid (second differences) and concavity of g (second differences)
    d2h = np.diff(h, 2, axis=0); d2g = np.diff(g, 2, axis=0)
    return {
        "gap_nonnegative_on_grid": bool(gap.min() >= -1e-12),
        "gap_zero_at_both_endpoints": bool(np.abs(gap[0]).max() < 1e-12 and np.abs(gap[-1]).max() < 1e-12),
        "gap_equals_closed_form_max_abs_err": formula_err,
        "max_gap_equals_closed_form_max_abs_err": maxgap_err,
        "h_second_differences_max_abs": float(np.abs(d2h).max()),     # ~0: affine
        "g_second_differences_max": float(d2g.max()),                  # < 0: strictly concave
        "hull_lower_boundary_vs_secant_max_abs_dev": hull["max_abs_deviation_hull_vs_secant"],
        "hull_lower_boundary_is_chord_all_hours": hull["lower_hull_is_two_point_chord_all_hours"],
        "secant_slopes_positive": bool((s > 0).all()),
        "symbolic_identity_sympy": symbolic_envelope_identity(),
    }


def verify_common_minimiser(data: ModelData, n_samples=50000, seed=3) -> dict:
    """Checks of the hypotheses of the 'common minimiser' proposition (see the report):
       (H1) L is feasible (sum L <= E); (H2) every objective is strictly increasing in every x_t
       (p_t > 0 and restored slopes s_t > 0) => L is the unique minimiser of f, g and h on X."""
    from src.non_convex.non_convex_model import sample_feasible_points
    from src.original_convex.original_model import solve_original
    from src.restored_convex.restored_model import solve_restored
    s, _ = rm.secant_parameters(data)
    pts = sample_feasible_points(data, n_samples, seed)
    fs = objective_functions(data)
    strict = {}
    for name, f in fs.items():
        v0 = f(data.lower)
        vals = np.array([f(r) for r in pts])
        not_L = np.abs(pts - data.lower).max(axis=1) > 1e-9
        strict[name] = bool((vals[not_L] > v0).all())
    xo, xr = solve_original(data).x, solve_restored(data).x
    return {
        "H1_lower_bounds_feasible": bool(data.lower.sum() <= data.daily_limit),
        "H1_slack_kWh": float(data.daily_limit - data.lower.sum()),
        "H2_prices_positive": bool((data.p > 0).all()),
        "H2_secant_slopes_positive": bool((s > 0).all()),
        "strictly_worse_than_L_at_every_sampled_feasible_point": strict,
        "LP_original_equals_L_max_abs_dev": float(np.abs(xo - data.lower).max()),
        "LP_restored_equals_L_max_abs_dev": float(np.abs(xr - data.lower).max()),
    }


def verification_table(data: ModelData) -> pd.DataFrame:
    env, com = verify_envelope(data), verify_common_minimiser(data)
    rows = [("envelope", k, v) for k, v in env.items()] + [("common_minimiser", k, v) for k, v in com.items()]
    return pd.DataFrame(rows, columns=["group", "check", "value"])
