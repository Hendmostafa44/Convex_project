"""All required result figures (Person 6).  Every figure is drawn from the real data
and the actual model results; nothing is simulated or hand-drawn.

Important distinction used in the captions:
  * a curve of an *objective function* is evaluated from its formula;
  * an *empirical* scatter of data points is just data;
  * neither a curve nor a scatter plot is a proof of convexity -- the proofs are the
    Hessian / DCP arguments (see convexity_analysis/convexity_proof.py).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.data_processing.preprocessing import ModelData
from src.restored_convex import restored_model as rm
from src.visualization import style
from src.visualization.style import COLORS, TIER_COLORS

REP_HOUR = 20  # evening peak hour (highest price tier and highest mean load)


def _tiers(ax, data, alpha=0.25):
    for h, p in zip(data.hours, data.p):
        ax.axvspan(h - 0.5, h + 0.5, color=TIER_COLORS[float(p)], alpha=alpha, lw=0)


def _stage_functions(data, t):
    """Per-hour cost term of each stage as callables of x (kWh) for hour index t."""
    p, L, U = data.p[t], data.lower[t], data.upper[t]
    s, b = rm.secant_parameters(data)
    return {"original": lambda x: p * x,
            "non_convex": lambda x: p * np.sqrt(x),
            "restored": lambda x: p * (s[t] * x + b[t])}, (L, U, p)


def _daily_slice(data, s_grid):
    """Objective along the ray x = s*c (uniform scaling of the typical day)."""
    s, b = rm.secant_parameters(data)
    E = s_grid * data.c.sum()
    orig = s_grid * np.sum(data.p * data.c)
    nonc = np.sqrt(s_grid) * np.sum(data.p * np.sqrt(data.c))
    rest = np.array([np.sum(data.p * (s * (g * data.c) + b)) for g in s_grid])
    return E, {"original": orig, "non_convex": nonc, "restored": rest}


# ---------------------------------------------------------------- 1-3 data figures
def fig_dataset(data, out):
    h = data.hourly
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    daily = h.set_index("datetime")["consumption_kwh"].resample("D").mean()
    ax.plot(daily.index, daily.values, lw=0.6, color=COLORS["original"])
    ax.set_title("Dataset: daily mean of hourly consumption (Dec 2006 - Nov 2010)")
    ax.set_xlabel("Date"); ax.set_ylabel("Mean hourly consumption (kWh)")
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(h["consumption_kwh"], bins=80, color=COLORS["original"], alpha=0.85)
    ax2.set_title(f"Distribution of hourly consumption (n = {len(h):,})")
    ax2.set_xlabel("Hourly consumption (kWh)"); ax2.set_ylabel("Number of hourly records")
    ax3 = fig.add_subplot(gs[1, 1])
    groups = [h.loc[h["hour"] == k, "consumption_kwh"].values for k in range(24)]
    ax3.boxplot(groups, positions=range(24), widths=0.6, showfliers=False,
                patch_artist=True, boxprops=dict(facecolor="#BFDBFE"))
    ax3.set_title("Consumption by hour of day (box = IQR, no outliers shown)")
    ax3.set_xlabel("Hour of day"); ax3.set_ylabel("Hourly consumption (kWh)")
    ax3.set_xticks(range(0, 24, 2)); ax3.set_xticklabels(range(0, 24, 2))
    fig.tight_layout()
    return style.save(fig, out / "01_dataset_visualization.png")


def fig_load_profile(data, out):
    h = data.hourly
    g = h.groupby("hour")["consumption_kwh"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    _tiers(ax, data)
    ax.plot(g.index, g["mean"], "o-", color=COLORS["original"], lw=2, label="Mean hourly consumption")
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COLORS["original"],
                    alpha=0.15, label="±1 std across days")
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(24)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Consumption (kWh per hour)")
    ax.set_title("Typical hourly load profile (shading = price tier)")
    ax.legend(loc="upper left")
    return style.save(fig, out / "02_hourly_load_profile.png")


def fig_price_profile(data, out):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.step(np.append(data.hours, 24), np.append(data.p, data.p[-1]), where="post",
            color=COLORS["accent"], lw=2.5, label="Assumed time-of-use price")
    for p, lab in [(1.0, "off-peak 1.0"), (1.5, "mid 1.5"), (2.5, "peak 2.5")]:
        ax.axhline(p, color=TIER_COLORS[p], lw=6, alpha=0.5, zorder=0)
    ax.set_xticks(range(0, 25, 2)); ax.set_ylim(0.5, 3.0)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Price (price units per kWh)")
    ax.set_title("Assumed hourly electricity price (off-peak 23-06, mid 06-17, peak 17-23)")
    ax.legend()
    return style.save(fig, out / "03_electricity_price_profile.png")


# ---------------------------------------------------------------- 4-6 cost vs consumption
def _cost_vs_consumption(data, results, key, title, out, fname):
    t = REP_HOUR
    funcs, (L, U, p) = _stage_functions(data, t)
    f = funcs[key]
    col = COLORS[key]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    xs_full = np.linspace(0.02, 1.8 * U, 400)
    xs = np.linspace(L, U, 200)
    if key != "restored":
        ax.plot(xs_full, f(xs_full), color=col, alpha=0.35, lw=1.5, ls="--", label="function outside box")
    else:
        ax.plot(xs, funcs["non_convex"](xs), color=COLORS["non_convex"], alpha=0.5, lw=1.5, ls="--",
                label="non-convex term p·√x (reference)")
    ax.plot(xs, f(xs), color=col, lw=3, label=f"hour {t} cost term on feasible box [L, U]")
    xo = results[key].x[t]
    ax.plot([xo], [f(np.array([xo]))[0]], "o", color="black", ms=9, label=f"optimum x* = {xo:.3f} kWh")
    ax.axvspan(L, U, color=col, alpha=0.08)
    ax.set_xlabel(f"Consumption $x_{{{t}}}$ in hour {t} (kWh)"); ax.set_ylabel("Hourly cost term (price units)")
    ax.set_title(f"Hourly cost term, hour {t} (p = {p:g})"); ax.legend(loc="upper left", fontsize=9)
    ax = axes[1]
    s_grid = np.linspace(0.9, 1.5, 100)
    E, vals = _daily_slice(data, s_grid)
    ax.plot(E, vals[key], color=col, lw=3, label="daily objective along x = s·c (s = 0.9...1.5)")
    ax.axvline(data.daily_limit, color=COLORS["limit"], ls=":", lw=2, label=f"daily limit {data.daily_limit:.2f} kWh")
    ax.axvspan(data.daily_limit, E.max(), color="gray", alpha=0.15, label="infeasible (limit exceeded)")
    ax.plot([results[key].total_consumption], [results[key].objective_value], "o", color="black", ms=9,
            label="optimum")
    ax.set_xlabel("Total daily consumption (kWh)"); ax.set_ylabel("Daily objective value (price units)")
    ax.set_title("Daily objective vs total consumption (1-D slice)"); ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(0.5, -0.02, "A slice of the objective along a line illustrates its shape; the convexity proof is the Hessian argument.",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    return style.save(fig, out / fname)


def fig_cost_original(data, results, out):
    return _cost_vs_consumption(data, results, "original", "Original convex model: cost vs consumption (linear: convex)", out, "04_original_cost_vs_consumption.png")

def fig_cost_nonconvex(data, results, out):
    return _cost_vs_consumption(data, results, "non_convex", "Non-convex model: cost vs consumption (p·√x: concave)", out, "05_nonconvex_cost_vs_consumption.png")

def fig_cost_restored(data, results, out):
    return _cost_vs_consumption(data, results, "restored", "Restored convex model: cost vs consumption (secant: affine)", out, "06_restored_cost_vs_consumption.png")


# ---------------------------------------------------------------- 7 overlay
def fig_three_model_overlay(data, results, out):
    t = REP_HOUR
    funcs, (L, U, p) = _stage_functions(data, t)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    xs = np.linspace(L, U, 200)
    xw = np.linspace(0.02, 1.8 * U, 400)
    names = {"original": "Original  p·x", "non_convex": "Non-convex  p·√x", "restored": "Restored  secant of p·√x (on [L, U])"}
    for k in ["original", "non_convex"]:
        ax.plot(xw, funcs[k](xw), lw=1.5, ls="--", color=COLORS[k], alpha=0.4)
        ax.plot(xs, funcs[k](xs), lw=3.2, color=COLORS[k], label=names[k])
    ax.plot(xs, funcs["restored"](xs), lw=2.5, ls="--", color=COLORS["restored"], label=names["restored"])
    ax.axvspan(L, U, color="gray", alpha=0.08, label="feasible box [0.9c, 1.5c]")
    ax.set_xlabel(f"Consumption in hour {t} (kWh)"); ax.set_ylabel("Hourly cost term (price units)")
    ax.set_title(f"Three stages, hour {t}: wide view (thin dashed = outside the box)"); ax.legend(fontsize=9, loc="upper left")
    ax = axes[1]
    s_grid = np.linspace(0.9, 1.5, 100)
    E, vals = _daily_slice(data, s_grid)
    for k in ["original", "non_convex", "restored"]:
        ax.plot(E, vals[k], lw=3 if k != "restored" else 2.5, ls="-" if k != "restored" else "--",
                color=COLORS[k], label=names[k].split(" (")[0])
    ax.axvline(data.daily_limit, color=COLORS["limit"], ls=":", lw=2, label="daily limit")
    ax.set_xlabel("Total daily consumption (kWh)"); ax.set_ylabel("Daily objective (price units)")
    ax.set_title("Daily objective along x = s·c"); ax.legend(fontsize=9)
    fig.suptitle("Original vs non-convex vs restored convex objective", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return style.save(fig, out / "08_three_model_comparison.png")


# ---------------------------------------------------------------- 8-10 result comparisons
def fig_cost_comparison(data, results, out):
    base = float(np.dot(data.p, data.c))
    labels = ["Baseline\n(typical day)", "Original\nconvex", "Non-convex", "Restored\nconvex"]
    tariff = [base] + [results[k].tariff_cost for k in ["original", "non_convex", "restored"]]
    objs = [results[k].objective_value for k in ["original", "non_convex", "restored"]]
    cols = [COLORS["baseline"], COLORS["original"], COLORS["non_convex"], COLORS["restored"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    b = axes[0].bar(labels, tariff, color=cols)
    axes[0].bar_label(b, fmt="%.3f", padding=3)
    axes[0].set_ylabel("Tariff cost  Σ p_t x_t  (price units/day)")
    axes[0].set_title("Real electricity cost of each schedule"); axes[0].set_ylim(0, max(tariff) * 1.15)
    b = axes[1].bar(labels[1:], objs, color=cols[1:])
    axes[1].bar_label(b, fmt="%.3f", padding=3)
    axes[1].set_ylabel("Objective value as formulated (price units)")
    axes[1].set_title("Model objective values (different functions!)"); axes[1].set_ylim(0, max(objs) * 1.2)
    fig.suptitle("Cost comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return style.save(fig, out / "09_cost_comparison.png")


def fig_consumption_comparison(data, results, out):
    labels = ["Baseline\n(typical day)", "Original\nconvex", "Non-convex", "Restored\nconvex"]
    vals = [data.c.sum()] + [results[k].total_consumption for k in ["original", "non_convex", "restored"]]
    cols = [COLORS["baseline"], COLORS["original"], COLORS["non_convex"], COLORS["restored"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b = ax.bar(labels, vals, color=cols); ax.bar_label(b, fmt="%.3f", padding=3)
    ax.axhline(data.daily_limit, color=COLORS["limit"], ls=":", lw=2, label=f"daily limit E = {data.daily_limit:.3f} kWh")
    ax.axhline(data.lower.sum(), color=COLORS["accent"], ls="--", lw=1.5, label=f"Σ lower bounds = {data.lower.sum():.3f} kWh")
    ax.set_ylabel("Total daily consumption (kWh)"); ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("Total daily consumption by model"); ax.legend(loc="upper right", ncol=1, fontsize=9)
    return style.save(fig, out / "10_consumption_comparison.png")


def fig_hourly_comparison(data, results, out):
    fig, ax = plt.subplots(figsize=(12, 5.8))
    _tiers(ax, data, alpha=0.18)
    ax.plot(data.hours, data.c, "s-", color=COLORS["baseline"], lw=2, label="Baseline typical day c_t")
    ax.plot(data.hours, results["original"].x, "o-", color=COLORS["original"], lw=3, ms=8, label="Original convex x*")
    ax.plot(data.hours, results["non_convex"].x, "^--", color=COLORS["non_convex"], lw=2, ms=7, label="Non-convex x*")
    ax.plot(data.hours, results["restored"].x, "x:", color=COLORS["restored"], lw=2, ms=9, label="Restored convex x*")
    ax.fill_between(data.hours, data.lower, data.upper, color="gray", alpha=0.08, label="feasible band [0.9c, 1.5c]")
    spread = max(np.abs(results["original"].x - results[k].x).max() for k in ["non_convex", "restored"])
    ax.text(0.99, 0.04, f"max |x*_original − x*_other| = {spread:.2e} kWh\n(the three optimal schedules coincide)",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="gray"))
    ax.set_xticks(range(24)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Optimised consumption (kWh per hour)")
    ax.set_title("Optimised hourly consumption: original vs non-convex vs restored"); ax.legend(loc="upper center", ncol=3, fontsize=9)
    ax.set_ylim(bottom=0, top=max(data.upper) * 1.12)
    return style.save(fig, out / "11_optimized_hourly_consumption.png")


# ---------------------------------------------------------------- 11 objective comparison
def fig_objective_comparison(data, results, out):
    # each model's contribution is evaluated at ITS OWN optimised schedule (results[key].x)
    s, b = rm.secant_parameters(data)
    o = data.p * results["original"].x
    n = data.p * np.sqrt(results["non_convex"].x)
    r = data.p * (s * results["restored"].x + b)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [3, 1]})
    w = 0.27
    ax = axes[0]
    ax.bar(data.hours - w, o, w, color=COLORS["original"], label="Original  p_t x_t")
    ax.bar(data.hours, n, w, color=COLORS["non_convex"], label="Non-convex  p_t √x_t")
    ax.bar(data.hours + w, r, w, color=COLORS["restored"], label="Restored  p_t(√L_t + s_t(x_t − L_t))")
    ax.set_xticks(range(24)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Hourly objective term at x* (price units)")
    ax.set_title("Objective contribution per hour at each model's own optimum"); ax.legend(fontsize=9)
    ax = axes[1]
    tot = [o.sum(), n.sum(), r.sum()]
    bars = ax.bar(["Original", "Non-\nconvex", "Restored"], tot, color=[COLORS["original"], COLORS["non_convex"], COLORS["restored"]])
    ax.bar_label(bars, fmt="%.3f", padding=3); ax.set_ylim(0, max(tot) * 1.2)
    ax.set_ylabel("Total objective (price units)"); ax.set_title("Total objective")
    fig.suptitle("Objective function comparison (each model at its own optimum)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return style.save(fig, out / "12_objective_function_comparison.png")


# ---------------------------------------------------------------- 12 recovered function
def fig_recovered_function(data, results, out):
    t = REP_HOUR
    funcs, (L, U, p) = _stage_functions(data, t)
    xs = np.linspace(L, U, 300)
    g, h = funcs["non_convex"](xs), funcs["restored"](xs)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    ax.plot(xs, g, color=COLORS["non_convex"], lw=3, label="Non-convex  g(x) = p·√x  (concave)")
    ax.plot(xs, h, color=COLORS["restored"], lw=3, ls="--", label="Recovered convex  h(x) = secant (affine)")
    ax.fill_between(xs, h, g, color="gray", alpha=0.35, label="gap g − h ≥ 0")
    ax.plot([L, U], [p * np.sqrt(L), p * np.sqrt(U)], "ko", ms=8, label="end points (h = g)")
    ax.set_xlabel(f"Consumption in hour {t} (kWh)"); ax.set_ylabel("Hourly cost term (price units)")
    ax.set_title(f"Recovered function, hour {t} (p = {p:g})"); ax.legend(fontsize=9, loc="lower right")
    ax = axes[1]
    ax.plot(xs, g - h, color="black", lw=2.5)
    ax.fill_between(xs, 0, g - h, color="gray", alpha=0.3)
    ax.set_xlabel(f"Consumption in hour {t} (kWh)"); ax.set_ylabel("g(x) − h(x)  (price units)")
    ax.set_title("Magnified gap: zero at both end points"); ax.set_ylim(bottom=0)
    ax = axes[2]
    gap = rm.validation_metrics(data, n=2000)["per_hour_max_gap"]
    ax.bar(data.hours, gap, color=[TIER_COLORS[float(v)] for v in data.p], edgecolor="gray")
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day"); ax.set_ylabel("max over [L,U] of (g − h)  (price units)")
    ax.set_title("Largest approximation gap per hour")
    fig.suptitle("Recovered function: convex envelope of the non-convex term", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return style.save(fig, out / "07_recovered_function.png")


def generate_all(data: ModelData, results: dict, out=None) -> list:
    """Generate every required figure and return the list of written paths."""
    style.apply_style()
    out = out or config.FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths = [fig_dataset(data, out), fig_load_profile(data, out), fig_price_profile(data, out),
             fig_cost_original(data, results, out), fig_cost_nonconvex(data, results, out),
             fig_cost_restored(data, results, out), fig_three_model_overlay(data, results, out),
             fig_cost_comparison(data, results, out), fig_consumption_comparison(data, results, out),
             fig_hourly_comparison(data, results, out), fig_objective_comparison(data, results, out),
             fig_recovered_function(data, results, out)]
    return paths
