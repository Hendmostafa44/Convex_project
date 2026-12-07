import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from src.common import RESULTS, day, c, L, U, p
from src.restored_convex.restored_model import s, b

T = 20


def dataset_hull():
    # مطابق لـ notebook Person 4 (cell 11): النقط = (الاستهلاك ، modified_cost)
    points = np.column_stack([day["consumption_kwh"], day["price"] * np.sqrt(day["consumption_kwh"])])
    hull = ConvexHull(points)
    plt.figure(figsize=(8, 5))
    plt.scatter(points[:, 0], points[:, 1], label="Data Points")
    for simplex in hull.simplices:
        plt.plot(points[simplex, 0], points[simplex, 1], "r-")
    plt.xlabel("Original Consumption (kWh)")
    plt.ylabel("Modified Cost")
    plt.title("Convex Hull of Modified Energy Data")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS / "12_convex_hull_data.png", dpi=100)
    plt.close()
    return len(hull.vertices)


def hull_hour_vs_consumption():
    # مطابق لـ notebook Person 5 (cell 25): النقط = (الساعة ، الاستهلاك)
    points = np.column_stack((day["hour"].to_numpy(), c))
    hull = ConvexHull(points)
    hull_points = points[hull.vertices]
    hull_points = np.vstack([hull_points, hull_points[0]])      # نقفل المضلّع
    plt.figure(figsize=(9, 5))
    plt.scatter(points[:, 0], points[:, 1], label="Energy Consumption Data")
    plt.plot(hull_points[:, 0], hull_points[:, 1], "r--", label="Convex Hull")
    plt.fill(hull_points[:, 0], hull_points[:, 1], alpha=0.15)
    plt.xlabel("Hour")
    plt.ylabel("Consumption (kWh)")
    plt.title("Convex Hull of Energy Consumption Data")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS / "13_convex_hull_hour_vs_consumption.png", dpi=100)
    plt.close()


def envelope_hull():
    # hull لرسم الدالة p*sqrt(x): الحد العلوي = المنحنى ، والحد السفلي = الوتر (الدالة المستعادة)
    xs = np.linspace(L[T], U[T], 100)
    pts = np.column_stack([xs, p[T] * np.sqrt(xs)])
    hull = ConvexHull(pts)
    plt.figure(figsize=(9, 6))
    plt.plot(xs, pts[:, 1], "#DC2626", label="p*sqrt(x)")
    plt.plot(xs, p[T] * (s[T] * xs + b[T]), "g--", label="secant = lower hull")
    plt.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color="green", alpha=0.1)
    plt.xlabel("Consumption in hour 20 (kWh)")
    plt.ylabel("Cost")
    plt.title("Convex Hull of the Graph of p*sqrt(x)")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS / "14_convex_hull_envelope.png", dpi=100)
    plt.close()
