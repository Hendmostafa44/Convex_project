"""Convex-hull analysis and figures (Person 6, consistent with Person 3 and Person 5).

Three DIFFERENT convexity notions are used in this project -- do not confuse them:

 1. Convex hull of a finite point set  (geometry of data):   smallest convex polygon
    containing the points.  Every finite point set has one; it says nothing about
    whether an optimisation objective is convex.
 2. Convexity of a function f  (analysis):   f(lam a + (1-lam) b) <= lam f(a) + (1-lam) f(b).
    Proved with Hessians / DCP rules, not with scatter plots.
 3. Convexity of the feasible region  (geometry of constraints):   here the polyhedron
    {L <= x <= U, 1.x <= E}, which is convex because all constraints are affine.

How the hull *is* used rigorously here:  the convex envelope of a function g on an
interval is the lower boundary of the convex hull of the graph of g.  For the concave
g(x) = p*sqrt(x) that lower boundary is the chord -- exactly the restored function of
Person 5.  ``envelope_vs_secant`` verifies this numerically for all 24 hours.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, HalfspaceIntersection

from src import config
from src.data_processing.preprocessing import ModelData
from src.restored_convex import restored_model as rm
from src.visualization import style
from src.visualization.style import COLORS, TIER_COLORS


def dataset_points(data: ModelData) -> np.ndarray:
    """(c_t, p_t*sqrt(c_t)) for the 24 typical hours -- the same variables Person 4 used."""
    return np.column_stack([data.c, data.p * np.sqrt(data.c)])


def lower_hull_of_graph(x, y):
    """Lower boundary of the convex hull of the points (x_i, y_i), as sorted vertices."""
    pts = np.column_stack([x, y])
    hull = ConvexHull(pts)
    v = pts[hull.vertices]
    v = v[np.argsort(v[:, 0])]
    # keep the lower chain: vertices on or below the chord joining the extreme points
    a, b = v[0], v[-1]
    t = (v[:, 0] - a[0]) / (b[0] - a[0])
    chord = a[1] + t * (b[1] - a[1])
    return v[v[:, 1] <= chord + 1e-12]


def envelope_vs_secant(data: ModelData, n_pts=400) -> dict:
    """Numerically check: lower hull of graph(p*sqrt) on [L,U] == secant used in the restored model."""
    s, b = rm.secant_parameters(data)
    worst = 0.0
    n_lower_vertices = []
    for t in range(24):
        xs = np.linspace(data.lower[t], data.upper[t], n_pts)
        lh = lower_hull_of_graph(xs, data.p[t] * np.sqrt(xs))
        sec = data.p[t] * (s[t] * lh[:, 0] + b[t])
        worst = max(worst, float(np.abs(lh[:, 1] - sec).max()))
        n_lower_vertices.append(len(lh))
    return {"max_abs_deviation_hull_vs_secant": worst, "lower_hull_vertices_per_hour": n_lower_vertices,
            "lower_hull_is_two_point_chord_all_hours": all(n == 2 for n in n_lower_vertices)}


def fig_dataset_hull(data, out):
    pts = dataset_points(data)
    hull = ConvexHull(pts)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for p in sorted(set(data.p)):
        m = data.p == p
        ax.scatter(pts[m, 0], pts[m, 1], s=70, color=TIER_COLORS[float(p)], edgecolor="black", zorder=3,
                   label=f"hour data, price {p:g}")
    for simplex in hull.simplices:
        ax.plot(pts[simplex, 0], pts[simplex, 1], "-", color=COLORS["non_convex"], lw=2.2, zorder=2)
    ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color=COLORS["non_convex"], alpha=0.07)
    ax.plot([], [], "-", color=COLORS["non_convex"], lw=2.2, label="convex hull boundary")
    for i in hull.vertices:
        ax.annotate(f"h{data.hours[i]}", pts[i], textcoords="offset points", xytext=(6, 5), fontsize=9)
    ax.set_xlabel("Typical hourly consumption c_t (kWh)"); ax.set_ylabel("Modified cost p_t·√c_t (price units·√kWh)")
    ax.set_title("Convex hull of the 24 data points (c_t, p_t·√c_t)")
    ax.legend(loc="upper left", fontsize=9)
    ax.text(0.98, 0.03, f"{len(hull.vertices)} of 24 points are hull vertices.\nHull of DATA ≠ convexity of the objective.",
            transform=ax.transAxes, ha="right", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="gray"))
    return style.save(fig, out / "13_convex_hull_dataset.png"), len(hull.vertices)


def fig_envelope_hull(data, out, t=20):
    xs = np.linspace(data.lower[t], data.upper[t], 120)
    ys = data.p[t] * np.sqrt(xs)
    pts = np.column_stack([xs, ys])
    hull = ConvexHull(pts)
    poly = pts[hull.vertices]
    cen = poly.mean(axis=0)
    poly = poly[np.argsort(np.arctan2(poly[:, 1] - cen[1], poly[:, 0] - cen[0]))]
    lh = lower_hull_of_graph(xs, ys)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.fill(poly[:, 0], poly[:, 1], color=COLORS["restored"], alpha=0.12, label="convex hull of the graph points")
    ax.plot(xs, ys, color=COLORS["non_convex"], lw=3, label="graph of g(x) = p·√x (concave)")
    ax.plot(lh[:, 0], lh[:, 1], "o--", color=COLORS["restored"], lw=3, ms=9,
            label="lower hull boundary = convex envelope = restored h(x)")
    ax.set_xlabel(f"Consumption x in hour {t} (kWh)"); ax.set_ylabel("Cost term (price units)")
    ax.set_title(f"Hull of the graph of the non-convex term (hour {t}): lower boundary is the recovered function")
    ax.title.set_fontsize(11.5)
    ax.legend(loc="lower right", fontsize=9)
    return style.save(fig, out / "14_convex_hull_envelope.png")


def slice_fixed_point(data, i=19, j=20, frac_free=0.6):
    """Fix the 22 other hours at L_t + theta (U_t - L_t) so that the daily-limit constraint
    BINDS inside the (x_i, x_j) slice: the two chosen hours may use `frac_free` of their combined
    box widths before the limit is reached.  Returns (x_fixed, theta, cap)."""
    w = data.upper - data.lower
    mask = np.ones(24, bool); mask[[i, j]] = False
    spare = data.daily_limit - data.lower.sum() - frac_free * (w[i] + w[j])
    theta = spare / w[mask].sum()
    if not 0 <= theta <= 1:
        raise ValueError("cannot construct binding slice")
    x = data.lower + theta * w
    cap = data.daily_limit - x[mask].sum()      # x_i + x_j <= cap
    return x, theta, cap


def feasible_slice_vertices(data, i=19, j=20):
    """Vertices of the 2-D slice of the feasible polyhedron in (x_i, x_j)."""
    _, theta, cap = slice_fixed_point(data, i, j)
    H = np.array([[-1, 0, data.lower[i]], [1, 0, -data.upper[i]],
                  [0, -1, data.lower[j]], [0, 1, -data.upper[j]],
                  [1, 1, -cap]], float)
    interior = np.array([data.lower[i] + 1e-3, data.lower[j] + 1e-3])
    hs = HalfspaceIntersection(H, interior)
    v = hs.intersections
    c = v.mean(axis=0)
    return v[np.argsort(np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]))], cap


def fig_feasible_region(data, out, i=19, j=20):
    v, cap = feasible_slice_vertices(data, i, j)
    theta = slice_fixed_point(data, i, j)[1]
    gx = np.linspace(data.lower[i] * 0.9, data.upper[i] * 1.02, 200)
    gy = np.linspace(data.lower[j] * 0.9, data.upper[j] * 1.02, 200)
    X, Y = np.meshgrid(gx, gy)
    Z = data.p[i] * np.sqrt(X) + data.p[j] * np.sqrt(Y)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    cs = ax.contour(X, Y, Z, levels=12, cmap="Reds", alpha=0.7)
    ax.clabel(cs, fontsize=8, fmt="%.2f")
    ax.fill(v[:, 0], v[:, 1], color=COLORS["original"], alpha=0.25, label="feasible region (convex polygon)")
    ax.plot(np.append(v[:, 0], v[0, 0]), np.append(v[:, 1], v[0, 1]), "-", color=COLORS["original"], lw=2.5)
    ax.plot(v[:, 0], v[:, 1], "o", color=COLORS["original"], ms=8, label="polygon vertices")
    ax.plot([data.lower[i]], [data.lower[j]], "*", color="black", ms=18,
            label="minimiser of the concave objective (a vertex)")
    ax.set_xlim(gx[0], gx[-1]); ax.set_ylim(gy[0], gy[-1])
    ax.set_xlabel(f"$x_{{{i}}}$ (kWh)"); ax.set_ylabel(f"$x_{{{j}}}$ (kWh)")
    ax.set_title(f"Feasible-region slice in ($x_{{{i}}}$, $x_{{{j}}}$) with daily limit binding, and\n"
                 f"contours of the concave objective (red); other hours at L + {theta:.2f}(U − L)")
    ax.legend(loc="upper right", fontsize=9)
    return style.save(fig, out / "15_feasible_region_slice.png")


def generate_all(data: ModelData, out=None) -> dict:
    style.apply_style()
    out = out or config.FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    p1, n_vertices = fig_dataset_hull(data, out)
    p2 = fig_envelope_hull(data, out)
    p3 = fig_feasible_region(data, out)
    info = envelope_vs_secant(data)
    info.update({"dataset_hull_vertices": n_vertices, "figures": [p1, p2, p3]})
    return info
