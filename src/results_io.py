"""Collect the three stage results into the comparison tables saved under results/."""
from __future__ import annotations
import numpy as np
import pandas as pd

from src import config
from src.data_processing.preprocessing import ModelData
from src.convexity_analysis.dcp_rules import engine_dcp_status

ORDER = ["original", "non_convex", "restored"]
COLS = ["Original Convex", "Non-Convex", "Restored Convex"]

# DCP outputs recorded in the team's own notebooks (Google Colab, CVXPY 1.6.7).
NOTEBOOK_DCP = {"original": "True (Untitled14.ipynb cell 12)",
                "non_convex": "False (non_convex.ipynb cell 7)",
                "restored": "n/a (no notebook run)"}


def _dcp_text(r):
    if r.dcp_cvxpy is None:
        return "NOT RUN (cvxpy not installed)"
    return str(r.dcp_cvxpy)


def comparison_table(data: ModelData, results: dict, convexity: pd.DataFrame) -> pd.DataFrame:
    R = [results[k] for k in ORDER]
    conv = convexity.set_index("model")
    base_cost = float(np.dot(data.p, data.c))
    eng = engine_dcp_status(data)
    rows = [
        ("Objective formulation", [r.objective_formula for r in R]),
        ("Objective value (as formulated)", [f"{r.objective_value:.6f}" for r in R]),
        ("Total electricity cost, sum p_t x_t (price units)", [f"{r.tariff_cost:.6f}" for r in R]),
        ("Total consumption (kWh/day)", [f"{r.total_consumption:.6f}" for r in R]),
        ("Typical-day baseline cost, sum p_t c_t (price units)", [f"{base_cost:.6f}"] * 3),
        ("Cost saving vs baseline (%)", [f"{100*(base_cost-r.tariff_cost)/base_cost:.3f}" for r in R]),
        ("Peak-hour consumption (kWh)", [f"{r.x.max():.6f}" for r in R]),
        ("Daily-limit usage (% of E_daily)", [f"{100*r.total_consumption/data.daily_limit:.3f}" for r in R]),
        ("Max constraint violation", [f"{r.max_violation:.2e}" for r in R]),
        ("Solver / method", [r.solver for r in R]),
        ("Solver status", [r.status for r in R]),
        ("DCP status (CVXPY, this run)", [_dcp_text(r) for r in R]),
        ("DCP status (independent rule engine, NOT CVXPY)", [f"{eng[k]['dcp']} ({eng[k]['objective_curvature']} objective)" for k in ORDER]),
        ("DCP status recorded in team notebooks", [NOTEBOOK_DCP[k] for k in ORDER]),
        ("Objective curvature (Hessian analysis, executed)", [conv.loc[c, "curvature_from_hessian"] for c in COLS]),
        ("Objective convex? (Hessian analysis)", [str(bool(conv.loc[c, "objective_convex"])) for c in COLS]),
        ("Feasible set convex polyhedron?", [str(bool(conv.loc[c, "feasible_set_convex_polyhedron"])) for c in COLS]),
    ]
    return pd.DataFrame([[m, *v] for m, v in rows], columns=["Metric", *COLS])


def hourly_table(data: ModelData, results: dict) -> pd.DataFrame:
    df = pd.DataFrame({"hour": data.hours, "price": data.p, "baseline_consumption_kwh": data.c,
                       "lower_bound_kwh": data.lower, "upper_bound_kwh": data.upper})
    for k, col in zip(ORDER, ["original_x_kwh", "non_convex_x_kwh", "restored_x_kwh"]):
        df[col] = results[k].x
    return df


def save_all(data, results, convexity, verification=None) -> dict:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comp = comparison_table(data, results, convexity)
    comp.to_csv(config.RESULTS_DIR / "optimization_results.csv", index=False)
    hourly_table(data, results).to_csv(config.RESULTS_DIR / "hourly_results.csv", index=False)
    convexity.to_csv(config.RESULTS_DIR / "convexity_checks.csv", index=False)
    if verification is not None:
        verification.to_csv(config.RESULTS_DIR / "verification_summary.csv", index=False)
    return {"comparison": comp}
