"""Run the complete Energy Consumption Optimization pipeline with one command:

    python main.py                  # models + checks + figures + tables"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, solver_backend as sb
from src.data_processing.preprocessing import load_model_data, rebuild_from_raw
from src.original_convex.original_model import solve_original
from src.non_convex.non_convex_model import solve_non_convex
from src.restored_convex.restored_model import solve_restored
from src.convexity_analysis.convexity_proof import run_convexity_analysis, verification_table
from src.convexity_analysis.dcp_rules import engine_dcp_status
from src import results_io
from src.visualization import plots, convex_hull


def run() -> dict:
    print(f"CVXPY available: {sb.HAS_CVXPY}" + (f" (v{sb.CVXPY_VERSION})" if sb.HAS_CVXPY else
          "  -> LP stages use the SciPy/HiGHS fallback; DCP status will be reported as NOT RUN"))
    data = load_model_data()
    print(f"[1] data validated: {len(data.hourly):,} hourly rows, 24-h profile, E_daily = {data.daily_limit:.4f} kWh")
    raw = rebuild_from_raw()
    print(f"    Person 1 pipeline re-run on raw UCI file: {raw['status']} ({raw['detail']})")

    results = {"original": solve_original(data),
               "non_convex": solve_non_convex(data),
               "restored": solve_restored(data)}
    for r in results.values():
        print(f"[2-4] {r.label:16s} objective={r.objective_value:.6f}  tariff cost={r.tariff_cost:.6f}  "
              f"sum x={r.total_consumption:.4f}  status={r.status}  DCP(cvxpy)={r.dcp_cvxpy}")

    convexity = run_convexity_analysis(data)
    verification = verification_table(data)
    eng = engine_dcp_status(data)
    print("      independent DCP-rule engine (NOT CVXPY): " + ", ".join(f"{k}={v['dcp']}" for k, v in eng.items()))
    tables = results_io.save_all(data, results, convexity, verification)
    print("[5-6] saved results/optimization_results.csv, hourly_results.csv, convexity_checks.csv, verification_summary.csv")

    fig_paths = plots.generate_all(data, results)
    hull_info = convex_hull.generate_all(data)
    print(f"[7-8] wrote {len(fig_paths)} result figures + {len(hull_info['figures'])} hull figures to {config.FIGURES_DIR}")
    print(f"      hull vs secant max deviation = {hull_info['max_abs_deviation_hull_vs_secant']:.2e}")

    return {"data": data, "results": results, "convexity": convexity, "tables": tables, "hull": hull_info,
            "verification": verification}


if __name__ == "__main__":
    run()
