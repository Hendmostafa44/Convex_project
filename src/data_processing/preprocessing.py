"""Data layer: load, validate and package Person 1's processed dataset.

Person 1's own script is the repository-root ``preprocessing.py`` (kept unchanged).  It turns the raw UCI
file ``household_power_consumption.txt`` into ``hourly_energy.csv`` and ``energy_day_24h.csv``.  The raw
file is NOT part of the repository, so by default this module:

  * loads the processed files, re-derives the typical 24-hour profile from the full hourly series
    (and checks it equals Person 1's ``energy_day_24h.csv``), computes the daily limit exactly as the
    Person 2 notebook did, and validates everything (including that timestamps are on the hour and that
    the price column follows Person 1's ``get_price`` tariff);
  * offers ``rebuild_from_raw`` which re-runs Person 1's script on the raw file *if it is present* and
    compares the result with the processed files (otherwise it reports "SKIPPED").
"""
from __future__ import annotations
import importlib.util
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from src import config


@dataclass
class ModelData:
    hourly: pd.DataFrame     # full processed hourly series (34,085 rows)
    day: pd.DataFrame        # typical 24-hour day (24 rows)
    hours: np.ndarray        # 0..23
    c: np.ndarray            # typical consumption per hour (kWh)
    p: np.ndarray            # price per kWh per hour (assumed ToU tariff)
    lower: np.ndarray        # MIN_FRACTION * c  (essential load)
    upper: np.ndarray        # MAX_FRACTION * c  (maximum hourly load)
    daily_limit: float       # E_daily (kWh)


PERSON1_SCRIPT = config.PROJECT_ROOT / "preprocessing.py"
RAW_NAME = "household_power_consumption.txt"


def load_person1_module():
    """Import Person 1's repository-root ``preprocessing.py`` by path (it stays unmodified)."""
    spec = importlib.util.spec_from_file_location("person1_preprocessing", PERSON1_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_raw_file():
    for d in (config.PROJECT_ROOT, config.DATA_DIR):
        if (d / RAW_NAME).exists():
            return d / RAW_NAME
    return None


def rebuild_from_raw(raw_path=None) -> dict:
    """Re-run Person 1's pipeline on the raw UCI file and compare with the processed CSVs.
    Returns {"status": "PASS"|"FAIL"|"SKIPPED", "detail": str}.  Never writes into data/."""
    raw_path = Path(raw_path) if raw_path else find_raw_file()
    if raw_path is None or not Path(raw_path).exists():
        return {"status": "SKIPPED", "detail": f"raw file {RAW_NAME} not in the repository"}
    p1 = load_person1_module()
    hourly = p1.to_hourly(p1.load_data(str(raw_path)))
    day = p1.typical_day(hourly)
    ref_h = load_hourly().set_index("datetime")
    same_idx = hourly.index.equals(ref_h.index)
    same_val = same_idx and np.allclose(hourly["consumption_kwh"], ref_h["consumption_kwh"], atol=1e-9)
    ref_d = pd.read_csv(config.DAY_PROFILE_CSV)
    same_day = np.allclose(day["consumption_kwh"], ref_d["consumption_kwh"], atol=1e-9)
    ok = bool(same_idx and same_val and same_day)
    return {"status": "PASS" if ok else "FAIL", "detail": f"rows={len(hourly)} index_equal={same_idx} values_equal={same_val} day_equal={same_day}"}


def load_hourly() -> pd.DataFrame:
    return pd.read_csv(config.HOURLY_CSV, parse_dates=["datetime"])


def derive_day_profile(hourly: pd.DataFrame) -> pd.DataFrame:
    """Average consumption and price per hour of day (same as Person 2 notebook)."""
    return (hourly.groupby("hour")
            .agg(consumption_kwh=("consumption_kwh", "mean"), price=("price", "mean"))
            .reset_index())


def compute_daily_limit(hourly: pd.DataFrame) -> float:
    """Mean over calendar days of the daily sum of hourly kWh (Person 2 definition)."""
    return float(hourly.groupby(hourly["datetime"].dt.date)["consumption_kwh"].sum().mean())


def validate(hourly: pd.DataFrame, day: pd.DataFrame) -> dict:
    """Return a dict of named boolean checks about the data (all must be True)."""
    derived = derive_day_profile(hourly)
    checks = {
        "hourly_has_required_columns": {"datetime", "consumption_kwh", "hour", "price"} <= set(hourly.columns),
        "hourly_no_missing_values": int(hourly.isnull().sum().sum()) == 0,
        "hourly_no_duplicate_timestamps": not hourly["datetime"].duplicated().any(),
        "hourly_consumption_positive": bool((hourly["consumption_kwh"] > 0).all()),
        "hourly_price_positive": bool((hourly["price"] > 0).all()),
        "hour_column_matches_datetime": bool((hourly["datetime"].dt.hour == hourly["hour"]).all()),
        "timestamps_on_the_hour": bool(((hourly["datetime"].dt.minute == 0) & (hourly["datetime"].dt.second == 0)).all()),
        "timestamps_sorted_ascending": bool(hourly["datetime"].is_monotonic_increasing),
        "price_matches_person1_get_price": bool((hourly["hour"].map(load_person1_module().get_price) == hourly["price"]).all()),
        "day_profile_has_24_rows": len(day) == config.N_HOURS,
        "day_profile_hours_0_to_23": list(day["hour"]) == list(range(24)),
        "day_profile_no_missing_values": int(day.isnull().sum().sum()) == 0,
        "day_profile_matches_hourly_mean": bool(
            np.allclose(derived["consumption_kwh"], day["consumption_kwh"], atol=1e-9)
            and np.allclose(derived["price"], day["price"])),
    }
    return checks


def load_model_data() -> ModelData:
    hourly = load_hourly()
    day = pd.read_csv(config.DAY_PROFILE_CSV)
    checks = validate(hourly, day)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise ValueError(f"Dataset validation failed: {failed}")
    c = day["consumption_kwh"].to_numpy(float)
    p = day["price"].to_numpy(float)
    return ModelData(hourly=hourly, day=day, hours=day["hour"].to_numpy(int), c=c, p=p,
                     lower=config.MIN_FRACTION * c, upper=config.MAX_FRACTION * c,
                     daily_limit=compute_daily_limit(hourly))
