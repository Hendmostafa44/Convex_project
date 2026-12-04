"""Executable quality checks.  Each check is really run; results go to results/quality_checks.csv.

Status values: PASS, FAIL, SKIPPED (with the reason).  A check that cannot run (e.g. CVXPY's DCP
test when CVXPY is not installed) is reported SKIPPED -- never PASS.

    python tests/run_quality_checks.py
"""
from __future__ import annotations
import importlib, subprocess, sys, tempfile, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src import config, solver_backend as sb

rows = []


def check(name, fn):
    try:
        out = fn()
        if isinstance(out, tuple) and out[0] == "SKIPPED":
            rows.append((name, "SKIPPED", out[1]))
        else:
            ok = out is None or (isinstance(out, (bool, np.bool_)) and bool(out))
            rows.append((name, "PASS" if ok else "FAIL", "" if ok else str(out)))
    except Exception as e:  # noqa
        rows.append((name, "FAIL", f"{type(e).__name__}: {e}"))
    print(f"{rows[-1][1]:8s} {name} {rows[-1][2]}")


# ---- 1 files
REQUIRED = ["main.py", "preprocessing.py", "requirements.txt", "README.md", "data/hourly_energy.csv", "data/energy_day_24h.csv",
            "src/data_processing/preprocessing.py", "src/original_convex/original_model.py",
            "src/convexity_analysis/convexity_proof.py", "src/non_convex/non_convex_model.py",
            "src/restored_convex/restored_model.py", "src/visualization/plots.py", "src/visualization/convex_hull.py",
            "results/optimization_results.csv", "report/Final_Report.docx", "report/Final_Report.pdf", "report/Presentation.pptx",
            "original_convex/Untitled14.ipynb", "non_convex/non_convex.ipynb"]
check("1 required files exist", lambda: [f for f in REQUIRED if not (ROOT / f).exists()] or True)

# ---- 2 imports
MODS = ["src.config", "src.solver_backend", "src.data_processing.preprocessing", "src.original_convex.original_model",
        "src.non_convex.non_convex_model", "src.restored_convex.restored_model", "src.convexity_analysis.convexity_proof",
        "src.results_io", "src.visualization.plots", "src.visualization.convex_hull"]
check("2 all modules import", lambda: [m for m in MODS if not importlib.import_module(m)] or True)

from src.data_processing.preprocessing import load_model_data, validate, load_hourly
from src.original_convex.original_model import solve_original
from src.non_convex.non_convex_model import solve_non_convex, sampling_check
from src.restored_convex.restored_model import solve_restored, validation_metrics
from src.convexity_analysis.convexity_proof import run_convexity_analysis

data = load_model_data()
res = {"original": solve_original(data), "non_convex": solve_non_convex(data), "restored": solve_restored(data)}

# ---- Person 1 script (repo-root preprocessing.py)
def person1_logic():
    """Run Person 1's functions on a tiny SYNTHETIC file in the UCI raw format (logic test only;
    no project result is derived from it)."""
    from src.data_processing.preprocessing import load_person1_module
    p1 = load_person1_module()
    lines = ["Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"]
    for day_i, day in enumerate(["16/12/2006", "17/12/2006"]):
        for h in range(24):
            for m in range(60):
                kw = (h + 1) * 0.1 * (day_i + 1)            # constant kW within an hour
                v = "?" if (day_i == 1 and h == 5 and m == 30) else f"{kw:.3f}"   # one missing minute
                lines.append(f"{day};{h:02d}:{m:02d}:00;{v};0.1;240;1;0;0;0")
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "raw.txt"; f.write_text("\n".join(lines))
        hourly = p1.to_hourly(p1.load_data(str(f)))
        day = p1.typical_day(hourly)
    errs = []
    if len(hourly) != 47: errs.append(f"expected 47 complete hours, got {len(hourly)}")
    if not np.isclose(hourly.iloc[0]["consumption_kwh"], 0.1): errs.append("hour-0 kWh wrong")
    if not np.isclose(day.loc[day.hour == 0, "consumption_kwh"].iloc[0], 0.15): errs.append("typical-day mean wrong")
    if not np.isclose(day.loc[day.hour == 5, "consumption_kwh"].iloc[0], 0.6): errs.append("incomplete hour not dropped")
    if list(day["price"].iloc[[0, 6, 17, 23]]) != [1.0, 1.5, 2.5, 1.0]: errs.append("tariff wrong")
    return errs or True
check("3a Person 1 script logic (synthetic UCI-format fixture: hourly kWh, missing-minute hour dropped, tariff, typical day)", person1_logic)
def raw_rerun():
    from src.data_processing.preprocessing import rebuild_from_raw
    r = rebuild_from_raw()
    if r["status"] == "SKIPPED":
        return ("SKIPPED", r["detail"])
    return r["status"] == "PASS" or r["detail"]
check("3b re-run Person 1 pipeline on raw UCI file and compare with processed CSVs", raw_rerun)

# ---- 3-5 data
check("3 datasets load and validate", lambda: [k for k, v in validate(load_hourly(), data.day).items() if not v] or True)
check("4 no missing / invalid values", lambda: (not data.hourly.isnull().any().any() and (data.c > 0).all() and (data.p > 0).all()) or "bad values")
check("5 decision-variable dimensions (24)", lambda: all(r.x.shape == (24,) for r in res.values()) and len(data.c) == len(data.p) == 24)

# ---- 6 constraints
check("6 constraints respected (all stages)", lambda: all(r.max_violation <= 1e-8 for r in res.values()) or {k: r.max_violation for k, r in res.items()})

# ---- 7 original
check("7 original model optimal and matches Person 2 notebook (41.93359809514604, tol 1e-6)",
      lambda: (res["original"].status == "optimal" and abs(res["original"].objective_value - 41.93359809514604) < 1e-6) or res["original"].objective_value)

# ---- 8/9/10 DCP + curvature
conv = run_convexity_analysis(data).set_index("model")
check("8a non-convex objective concave by Hessian (executed)", lambda: conv.loc["Non-Convex", "curvature_from_hessian"].startswith("concave"))
check("8b non-convex is non-DCP according to CVXPY",
      lambda: ("SKIPPED", "CVXPY not installed") if not sb.HAS_CVXPY else (res["non_convex"].dcp_cvxpy is False))
check("9a restored objective affine/convex by Hessian (executed)", lambda: conv.loc["Restored Convex", "objective_convex"] == True)
check("9b restored problem is DCP according to CVXPY",
      lambda: ("SKIPPED", "CVXPY not installed -- run `python tests/run_quality_checks.py` with CVXPY installed") if not sb.HAS_CVXPY else (res["restored"].dcp_cvxpy is True))
check("10 restored problem solved (status optimal)", lambda: res["restored"].status in ("optimal", "optimal_inaccurate") or res["restored"].status)
check("10b restored objective <= non-convex objective on 50,000 feasible samples; tight at optimum",
      lambda: validation_metrics(data)["lower_bound_holds_on_samples"] and abs(res["restored"].objective_value - res["non_convex"].objective_value) < 1e-9)
check("10c no sampled feasible point beats analytic non-convex minimum", lambda: sampling_check(data)["no_sample_beats_analytic"])

# ---- independent DCP rule engine (NOT CVXPY) -------------------------------------------------
from src.convexity_analysis.dcp_rules import engine_dcp_status
eng = engine_dcp_status(data)
check("8c rule engine (NOT CVXPY) reproduces the CVXPY outputs recorded in the notebooks: original True, non-convex False",
      lambda: (eng["original"]["dcp"] is True and eng["non_convex"]["dcp"] is False) or eng)
check("9c rule engine (NOT CVXPY) classifies the restored problem as DCP (affine objective, affine constraints)",
      lambda: (eng["restored"]["dcp"] is True and eng["restored"]["objective_curvature"] == "affine") or eng["restored"])

# ---- smoke test of the real CVXPY code paths with a STUB (NOT CVXPY) ---------------------------
def stub_smoke():
    sys.path.insert(0, str(ROOT / "tests"))
    import cvxpy_stub
    saved = (sb.cp, sb.HAS_CVXPY, sb.CVXPY_VERSION)
    sb.cp, sb.HAS_CVXPY, sb.CVXPY_VERSION = cvxpy_stub, True, cvxpy_stub.__version__
    try:
        o, n, r = solve_original(data), solve_non_convex(data), solve_restored(data)
    finally:
        sb.cp, sb.HAS_CVXPY, sb.CVXPY_VERSION = saved
    errs = []
    if not (o.dcp_cvxpy is True and r.dcp_cvxpy is True and n.dcp_cvxpy is False): errs.append("dcp flags")
    if not (np.allclose(o.x, res["original"].x, atol=1e-7) and np.allclose(r.x, res["restored"].x, atol=1e-7)): errs.append("x differs from HiGHS path")
    if not (n.extras.get("objective_is_convex") is False and n.extras.get("objective_is_concave") is True): errs.append("convex/concave flags")
    return errs or True
check("9d project CVXPY code paths (build_cvxpy_problem/solve_*) execute against a STUB (smoke test only; NOT a CVXPY verification)", stub_smoke)

# ---- envelope and common-minimiser verification --------------------------------------------------
from src.convexity_analysis.convexity_proof import verify_envelope, verify_common_minimiser
env = verify_envelope(data); com = verify_common_minimiser(data)
check("4a envelope: gap g-h >= 0 on the interval, zero at both end points, h affine, g strictly concave",
      lambda: (env["gap_nonnegative_on_grid"] and env["gap_zero_at_both_endpoints"] and env["h_second_differences_max_abs"] < 1e-12 and env["g_second_differences_max"] < 0) or env)
check("4b envelope: numerical gap equals the closed form p(sqrt x-sqrt L)(sqrt U-sqrt x)/(sqrt L+sqrt U) (err < 1e-12)",
      lambda: env["gap_equals_closed_form_max_abs_err"] < 1e-12 or env["gap_equals_closed_form_max_abs_err"])
check("4c envelope: lower hull of the graph equals the secant in all 24 hours (Quickhull)",
      lambda: env["hull_lower_boundary_is_chord_all_hours"] and env["hull_lower_boundary_vs_secant_max_abs_dev"] < 1e-12)
check("4d envelope: SymPy proves the gap identity, secant slope 1/(sqrt L+sqrt U) and the maximiser",
      lambda: ("SKIPPED", "sympy not installed") if env["symbolic_identity_sympy"] is None else bool(env["symbolic_identity_sympy"]))
check("5a common minimiser: hypotheses H1 (sum L <= E) and H2 (p_t>0, s_t>0) hold",
      lambda: com["H1_lower_bounds_feasible"] and com["H2_prices_positive"] and com["H2_secant_slopes_positive"])
check("5b common minimiser: all three objectives strictly larger than at x=L at every sampled feasible point x!=L; LP optima equal L",
      lambda: all(com["strictly_worse_than_L_at_every_sampled_feasible_point"].values()) and com["LP_original_equals_L_max_abs_dev"] < 1e-9 and com["LP_restored_equals_L_max_abs_dev"] < 1e-9)

# ---- 6: figures are driven by the actual optimisation results -----------------------------------
def figure_data_checks():
    import copy
    from src.visualization import plots, convex_hull, style
    import matplotlib.pyplot as plt
    hourly = pd.read_csv(config.RESULTS_DIR / "hourly_results.csv")
    comp = pd.read_csv(config.RESULTS_DIR / "optimization_results.csv").set_index("Metric")
    captured = {}
    orig_save = style.save
    style.save = lambda fig, path: captured.setdefault(Path(path).name, fig) and path
    try:
        def run(results):
            captured.clear()
            with tempfile.TemporaryDirectory() as td:
                plots.generate_all(data, results, Path(td))
                convex_hull.generate_all(data, Path(td))
            return dict(captured)
        figs = run(res)
        plt.close("all")
        errs = []
        L = lambda ax: [np.asarray(l.get_ydata(), float) for l in ax.lines]
        H = lambda ax: [p.get_height() for p in ax.patches]
        # 11 hourly schedules == hourly_results.csv
        ys = L(figs["11_optimized_hourly_consumption.png"].axes[0])
        for y, col in zip(ys[:4], ["baseline_consumption_kwh", "original_x_kwh", "non_convex_x_kwh", "restored_x_kwh"]):
            if not np.allclose(y, hourly[col], atol=1e-9): errs.append(f"fig11 {col}")
        # 09 cost bars == CSV
        a0, a1 = figs["09_cost_comparison.png"].axes[:2]
        tar = [float(comp.loc["Typical-day baseline cost, sum p_t x_t".replace("x_t", "c_t").replace("sum p_t c_t", "sum p_t c_t") + " (price units)", "Original Convex"])] if False else None
        tariff = [float(comp.loc["Total electricity cost, sum p_t x_t (price units)", c]) for c in ["Original Convex", "Non-Convex", "Restored Convex"]]
        base = float(comp.loc["Typical-day baseline cost, sum p_t c_t (price units)", "Original Convex"])
        if not np.allclose(H(a0), [base] + tariff, atol=1e-5): errs.append("fig09 tariff bars")
        objs = [float(comp.loc["Objective value (as formulated)", c]) for c in ["Original Convex", "Non-Convex", "Restored Convex"]]
        if not np.allclose(H(a1), objs, atol=1e-5): errs.append("fig09 objective bars")
        # 10 consumption bars
        cons = [float(comp.loc["Total consumption (kWh/day)", c]) for c in ["Original Convex", "Non-Convex", "Restored Convex"]]
        if not np.allclose(H(figs["10_consumption_comparison.png"].axes[0]), [data.c.sum()] + cons, atol=1e-5): errs.append("fig10")
        # 12 total objective bars
        if not np.allclose(H(figs["12_objective_function_comparison.png"].axes[1]), objs, atol=1e-5): errs.append("fig12 totals")
        # 04-06 optimum markers = (total consumption, objective value) and hour-20 x*
        for fn, key, col in [("04_original_cost_vs_consumption.png", "original", "Original Convex"),
                             ("05_nonconvex_cost_vs_consumption.png", "non_convex", "Non-Convex"),
                             ("06_restored_cost_vs_consumption.png", "restored", "Restored Convex")]:
            ax = figs[fn].axes[1]
            mk = [l for l in ax.lines if l.get_marker() == "o"][0]
            if not (np.isclose(mk.get_xdata()[0], float(comp.loc["Total consumption (kWh/day)", col]), atol=1e-5) and
                    np.isclose(mk.get_ydata()[0], float(comp.loc["Objective value (as formulated)", col]), atol=1e-5)): errs.append(f"{fn} optimum marker")
        # 02, 03 data profiles
        m = data.hourly.groupby("hour")["consumption_kwh"].mean().to_numpy()
        if not np.allclose(L(figs["02_hourly_load_profile.png"].axes[0])[0], m): errs.append("fig02")
        if not np.allclose(L(figs["03_electricity_price_profile.png"].axes[0])[0][:24], data.p): errs.append("fig03")
        # 07 per-hour max gap bars == closed form
        from src.convexity_analysis.convexity_proof import max_gap_closed_form
        if not np.allclose(H(figs["07_recovered_function.png"].axes[2]), max_gap_closed_form(data), atol=1e-6): errs.append("fig07 gap bars")
        # 13 hull scatter has the 24 data points (c_t, p_t sqrt c_t)
        off = np.vstack([c.get_offsets() for c in figs["13_convex_hull_dataset.png"].axes[0].collections if len(c.get_offsets())])
        ref = convex_hull.dataset_points(data)
        if not np.allclose(off[np.lexsort(off.T)], ref[np.lexsort(ref.T)]): errs.append("fig13 points")
        # PERTURBATION: change the results; the figures must follow (proves they are driven by the result objects)
        pert = copy.deepcopy(res)
        pert["non_convex"].x = pert["non_convex"].x * 1.05
        pert["non_convex"].total_consumption = float(pert["non_convex"].x.sum())
        pert["non_convex"].objective_value = pert["non_convex"].objective_value + 1.0
        pert["non_convex"].tariff_cost = float(np.dot(data.p, pert["non_convex"].x))
        plt.close("all")
        fp = run(pert)
        ys = L(fp["11_optimized_hourly_consumption.png"].axes[0])
        if not np.allclose(ys[2], hourly["non_convex_x_kwh"] * 1.05): errs.append("perturbation fig11")
        if not np.isclose(H(fp["10_consumption_comparison.png"].axes[0])[2], pert["non_convex"].total_consumption): errs.append("perturbation fig10")
        if not np.isclose(H(fp["12_objective_function_comparison.png"].axes[0])[24], (data.p * np.sqrt(pert["non_convex"].x))[0]): errs.append("perturbation fig12")
    finally:
        style.save = orig_save
        plt.close("all")
    return errs or True
check("6 figures are driven by the actual results: plotted data == CSV values, and perturbing the result objects changes the figures", figure_data_checks)

# ---- 7: report / PDF / deck consistency ---------------------------------------------------------
def docs_consistency():
    import json, re
    from pptx import Presentation
    comp = pd.read_csv(config.RESULTS_DIR / "optimization_results.csv").set_index("Metric")
    g = lambda r, c="Original Convex": comp.loc[r, c]
    toks = {"obj_o": g("Objective value (as formulated)"), "obj_n": g("Objective value (as formulated)", "Non-Convex"),
            "obj_r": g("Objective value (as formulated)", "Restored Convex"),
            "cost": g("Total electricity cost, sum p_t x_t (price units)"), "cons": g("Total consumption (kWh/day)"),
            "base": g("Typical-day baseline cost, sum p_t c_t (price units)")}
    docx_md = subprocess.run(["pandoc", str(ROOT / "report/Final_Report.docx"), "-t", "markdown", "--wrap=none"], capture_output=True, text=True).stdout
    pdf_txt = subprocess.run(["pdftotext", str(ROOT / "report/Final_Report.pdf"), "-"], capture_output=True, text=True).stdout
    prs = Presentation(ROOT / "report/Presentation.pptx")
    ppt = []
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame: ppt.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                ppt += [c.text for r in sh.table.rows for c in r.cells]
    ppt = "\n".join(ppt)
    errs = []
    for name, t in toks.items():
        for doc, txt in (("docx", docx_md), ("pdf", pdf_txt), ("pptx", ppt)):
            if name == "base" and doc == "pptx": txt = txt + ""   # base appears in a slide note
            if t not in txt: errs.append(f"{doc} missing {name}={t}")
    for doc, txt in (("docx", docx_md), ("pdf", pdf_txt), ("pptx", ppt)):
        if "@@" in txt: errs.append(f"{doc} has unresolved placeholder")
    # equations: same three objectives in report and deck
    for frag in [r"\sum_{t = 0}^{23}p_{t}\sqrt{x_{t}}", r"s_{t} = \frac{\sqrt{U_{t}} - \sqrt{L_{t}}}{U_{t} - L_{t}}", r"p_{t}x_{t}"]:
        if frag.replace(" ", "") not in docx_md.replace(" ", ""): errs.append(f"docx equation fragment {frag}")
    for frag in ["Σ pₜ √xₜ", "Σ pₜ xₜ", "secant"]:
        if frag not in ppt: errs.append(f"pptx fragment {frag}")
    # conclusions: identical schedule + DCP status honesty, in all three documents
    if "same optimal schedule" not in docx_md.replace("\n", " "): errs.append("docx conclusion: same schedule")
    if "coincide" not in ppt: errs.append("pptx conclusion: schedules coincide")
    dcp_row = comp.loc["DCP status (CVXPY, this run)"].iloc[0]
    if str(dcp_row).startswith("NOT RUN"):
        for doc, txt in (("docx", docx_md), ("pdf", pdf_txt)):
            if "not executed" not in txt.replace("\n", " ") and "not run" not in txt.lower(): errs.append(f"{doc} does not disclose CVXPY not run")
        if "not run" not in ppt.lower(): errs.append("pptx does not disclose CVXPY not run")
    # figure numbering
    if len(re.findall(r"Figure 15", pdf_txt)) < 1: errs.append("pdf lacks Figure 15")
    return errs or True
check("7 report (DOCX+PDF) and deck agree with results CSV: numbers, equations, conclusions, CVXPY-status disclosure", docs_consistency)

# ---- 11 figures
def figs():
    from PIL import Image
    files = sorted((config.FIGURES_DIR).glob("*.png"))
    if len(files) < 15:
        return f"only {len(files)} figures"
    bad = []
    for f in files:
        a = np.asarray(Image.open(f).convert("L"), float)
        if a.std() < 5 or min(a.shape) < 400:
            bad.append(f.name)
    return bad or True
check("11 figures exist (15), are large and non-blank", figs)

# ---- 12 hull
def hull():
    from src.visualization import convex_hull as ch
    from scipy.spatial import ConvexHull
    h = ConvexHull(ch.dataset_points(data)); info = ch.envelope_vs_secant(data)
    return len(h.vertices) >= 3 and info["lower_hull_is_two_point_chord_all_hours"] and info["max_abs_deviation_hull_vs_secant"] < 1e-9
check("12 convex hull computed; lower hull equals restored secant for all 24 hours", hull)

# ---- 13 CSV
def csv():
    d = pd.read_csv(config.RESULTS_DIR / "optimization_results.csv")
    return list(d.columns) == ["Metric", "Original Convex", "Non-Convex", "Restored Convex"] and len(d) >= 10 and not d.isnull().any().any()
check("13 optimization_results.csv well-formed", csv)

# ---- 14-16 documents
def docx_ok():
    from docx import Document
    d = Document(ROOT / "report/Final_Report.docx")
    h = [p.text for p in d.paragraphs if p.style.name == "Heading 1"]
    return len(h) >= 21 and len(d.inline_shapes) >= 15 and len(d.tables) >= 5 or f"{len(h)} headings"
check("14 DOCX opens; >=21 sections, >=15 figures, >=5 tables", docx_ok)
def pdf_ok():
    out = subprocess.run(["pdfinfo", str(ROOT / "report/Final_Report.pdf")], capture_output=True, text=True).stdout
    pages = int([l for l in out.splitlines() if l.startswith("Pages")][0].split()[1])
    txt = subprocess.run(["pdftotext", str(ROOT / "report/Final_Report.pdf"), "-"], capture_output=True, text=True).stdout
    return pages >= 15 and "Restoration of Convexity" in txt
check("15 PDF valid and contains report text", pdf_ok)
def pptx_ok():
    from pptx import Presentation
    p = Presentation(ROOT / "report/Presentation.pptx")
    return len(p.slides) == 19 or f"{len(p.slides)} slides"
check("16 PPTX opens with 19 slides", pptx_ok)

# ---- 17 full pipeline from another cwd
def pipeline():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, str(ROOT / "main.py")], cwd=td, capture_output=True, text=True)
    return r.returncode == 0 or r.stderr[-400:]
check("17 `python main.py` runs end-to-end from a different working directory", pipeline)

df = pd.DataFrame(rows, columns=["check", "status", "detail"])
df.to_csv(config.RESULTS_DIR / "quality_checks.csv", index=False)
print("\nSummary:", df["status"].value_counts().to_dict())
sys.exit(1 if (df["status"] == "FAIL").any() else 0)
