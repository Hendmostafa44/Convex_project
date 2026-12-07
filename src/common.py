
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # فولدر المشروع (فوق src)
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

day = pd.read_csv(ROOT / "data" / "energy_day_24h.csv")                        # اليوم النموذجي (24 ساعة)
hourly = pd.read_csv(ROOT / "data" / "hourly_energy.csv", parse_dates=["datetime"])  # كل الساعات

c = day["consumption_kwh"].values   # الاستهلاك العادي لكل ساعة (kWh)
p = day["price"].values             # السعر لكل ساعة
L = 0.9 * c                         # أقل استهلاك مسموح (الأجهزة الأساسية)
U = 1.5 * c                         # أقصى حمل في الساعة
E = hourly.groupby(hourly["datetime"].dt.date)["consumption_kwh"].sum().mean()  # الحد اليومي
