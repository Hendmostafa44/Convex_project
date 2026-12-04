"""Shared Matplotlib style so all figures look consistent."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"original": "#2563EB", "non_convex": "#DC2626", "restored": "#059669",
          "baseline": "#6B7280", "accent": "#D97706", "limit": "#111827"}
TIER_COLORS = {1.0: "#93C5FD", 1.5: "#FDE68A", 2.5: "#FCA5A5"}
DPI = 200


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 11, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.labelsize": 11, "legend.fontsize": 10,
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.bbox": "tight",
    })


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
