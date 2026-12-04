"""Project-wide paths and modelling constants (single source of truth).

All paths are built with ``pathlib`` relative to this file, so the project can
be launched from any working directory.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

HOURLY_CSV = DATA_DIR / "hourly_energy.csv"        # processed full hourly series (Person 1)
DAY_PROFILE_CSV = DATA_DIR / "energy_day_24h.csv"  # typical 24-hour day (Person 1)
MODIFIED_DAY_CSV = PROJECT_ROOT / "non_convex" / "modified_energy_day_24h.csv"  # Person 4

# Constraint parameters, identical to the Person 2 / Person 4 notebooks.
MIN_FRACTION = 0.90   # x_t >= 0.90 * c_t   (essential devices)
MAX_FRACTION = 1.50   # x_t <= 1.50 * c_t   (maximum hourly load)
N_HOURS = 24
