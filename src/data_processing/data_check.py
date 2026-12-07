import pandas as pd
from src.common import ROOT


def check():
    # ---- من notebook Person 4 (cell 0): الداتا الساعية ----
    df = pd.read_csv(ROOT / "data" / "hourly_energy.csv")
    print("Dataset shape:")
    print(df.shape)
    print("\nColumn names:")
    print(df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nConsumption statistics:")
    print(df["consumption_kwh"].describe())
    print("\nPrice statistics:")
    print(df["price"].describe())

    # ---- من notebook Person 4 (cell 1): اليوم النموذجي ----
    day_df = pd.read_csv(ROOT / "data" / "energy_day_24h.csv")
    print("\nDataset shape:", day_df.shape)
    print("\nFirst rows:")
    print(day_df.head())
    print("\nLast rows:")
    print(day_df.tail())
    print("\nMissing values:")
    print(day_df.isnull().sum())
    print("\nHour range:")
    print(day_df["hour"].min(), "to", day_df["hour"].max())


if __name__ == "__main__":
    check()
